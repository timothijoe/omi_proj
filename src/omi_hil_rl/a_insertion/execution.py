"""Pure action ownership/freshness rules; cannot publish or connect to hardware."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json
import numpy as np
from .contracts import ActionCodec
from .timing import check_host_timing
from attention_insertion.geometry.se3 import as_transform

REQUIRED_CHECKS=('manual_takeover','receiver_fault_and_timeout','six_axis_action_mapping','real_data_contract','calibration_pair','exposure_timing','checkpoint_shadow_review','home_and_gripper')


def verify_execution_qualification(checkpoint,qualification,cfg,profile_sha256):
    if not cfg.training_ready:raise ValueError('system is not qualified for training/execution')
    if qualification is None:raise ValueError('explicit execution qualification record required')
    d=json.loads(Path(qualification).read_text())
    if d.get('schema')!='omi-a-execution-qualification-v1':raise ValueError('wrong execution qualification schema')
    if d.get('contract')!=cfg.fingerprint or d.get('profile_sha256')!=profile_sha256:raise ValueError('execution qualification contract/profile mismatch')
    if d.get('checkpoint_sha256')!=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest():raise ValueError('execution qualification checkpoint mismatch')
    if any(d.get('checks',{}).get(k) is not True for k in REQUIRED_CHECKS):raise ValueError('required execution checks are incomplete')
    return d

def verify_iql_trial(run, checkpoint, qualification, run_id, checkpoint_hash):
    """Use one canonical single-use permit per trial of a fixed lateral IQL policy."""
    permit = Path(qualification['operator_confirmation'])
    record = json.loads(permit.read_bytes())
    grant_path = Path(qualification['iql_operator_grant'])
    grant_bytes = grant_path.read_bytes()
    grant = json.loads(grant_bytes)
    grant_hash = hashlib.sha256(grant_bytes).hexdigest()
    slot = record.get('attempt_in_batch')
    limit = grant.get('max_attempts')
    if (type(slot) is not int or type(limit) is not int or not 1 <= slot <= limit
            or grant.get('checkpoint_sha256') != checkpoint_hash
            or Path(grant['checkpoint']).resolve() != Path(checkpoint).resolve()
            or grant.get('run_id') != run_id or grant.get('physical_start_only') is not True
            or grant.get('assistant_start_authorized') is not False):
        raise ValueError('IQL trial outside operator grant')
    directory = Path(run).resolve() / 'iql_trials' / checkpoint_hash
    if permit != directory / f'permit_{slot:02d}.json':
        raise ValueError('IQL trial permit must use its canonical slot')
    expected = dict(run_id=run_id, checkpoint_sha256=checkpoint_hash, max_episodes=1,
                    physical_start_only=True, assistant_start_authorized=False,
                    batch_grant_sha256=grant_hash, attempt_in_batch=slot)
    canonical = json.dumps(expected, sort_keys=True, separators=(',', ':')).encode()
    if permit.read_bytes() != canonical or qualification.get('operator_confirmation_sha256') != hashlib.sha256(canonical).hexdigest():
        raise ValueError('IQL trial permit content mismatch')
    replay = qualification['evidence']['six_axis_action_mapping']
    if replay.get('checkpoint_sha256') != checkpoint_hash or not replay.get('results'):
        raise ValueError('IQL trial needs replay evidence for these weights')
    return directory / f'permit_{slot:02d}.used'


class EpisodePermit:
    """Count distinct active episodes against the checkpoint-bound operator permission."""
    def __init__(self,confirmation,digest,run_id,*,slot_receipt=None):
        path=Path(confirmation)
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=digest:
            raise ValueError('operator confirmation changed')
        record=json.loads(payload)
        if record.get('run_id',run_id)!=run_id:
            raise ValueError('operator confirmation belongs to another run')
        limit=record.get('max_episodes')
        if limit is not None and (type(limit) is not int or limit<1):
            raise ValueError('unsupported explicit episode limit')
        self.receipt=path.with_name(path.name+'.'+digest+'.used') if limit is not None else None
        if slot_receipt is not None:self.receipt=slot_receipt
        if self.receipt is not None and self.receipt.exists():
            raise ValueError('single episode permission already consumed')
        self.limit=limit
        self.started=0
        self.in_episode=False
        self.used=False
        self.finished=False

    def observe(self,phase):
        if self.receipt is None:return
        if phase=='idle':
            self.in_episode=False
            self.finished=self.used
        elif phase=='active' and not self.in_episode and not self.used:
            receipt=self.receipt if self.started==0 else self.receipt.with_suffix(f'.used.{self.started+1}')
            with receipt.open('x') as f:f.write('active\n')
            self.started+=1
            self.in_episode=True
            self.used=self.started==self.limit

    def buttons(self,events):
        if not self.used:return events
        return [event for event in events if event[0]!=315]


@dataclass(frozen=True)
class Proposal:
    normalized_a:np.ndarray
    sequence:int
    anchor_ns:int
    generation:int
    grasp_version:int
    force_version:int
    policy_version:int


class ExecutionGate:
    """Discard stale/model-generation results; manual ownership always wins."""
    def __init__(self,cfg,arm):
        self.cfg=cfg;self.arm=arm;self.codec=ActionCodec(cfg);self.phase='idle';self.last_control_ns=None
        self.manual=False;self.home_active=False;self.generation=0;self.owner='stopped';self.last_sequence=-1
        self.grasp_version=None;self.force_version=None;self.observer_lost=False;self.await_new_idle=False;self.terminal_request_ns=None;self.controller_blocked=False

    def control(self,value,now_ns):
        phase=value.get('phase','idle')
        health=value.get('robot_feedback')
        blocked=bool(health is not None and (not health.get('available') or health.get('control_fault') or health.get('control_armed') is False))
        if blocked!=self.controller_blocked:self.generation+=1
        if blocked:self.await_new_idle=True
        self.controller_blocked=blocked
        if phase!=self.phase or value.get('stop_motion'):
            self.generation+=1
        self.phase=phase;self.last_control_ns=int(now_ns)
        if phase=='idle' and self.terminal_request_ns is not None and value.get('timestamp_ns',now_ns)>=self.terminal_request_ns:self.terminal_request_ns=None
        if self.await_new_idle and phase=='idle' and not blocked:self.await_new_idle=False

    def request_terminal(self,now_ns):
        self.terminal_request_ns=int(now_ns);self.generation+=1

    def operator(self,*,manual,home_active=False):
        if bool(manual)!=self.manual or bool(home_active)!=self.home_active:self.generation+=1
        self.manual=bool(manual);self.home_active=bool(home_active)

    def update_versions(self,grasp,force):
        pair=(int(grasp),int(force))
        if pair!=(self.grasp_version,self.force_version):self.generation+=1
        self.grasp_version,self.force_version=pair

    def healthy_observer(self,now_ns):
        fresh=self.last_control_ns is not None and 0<=now_ns-self.last_control_ns<=800_000_000
        if not fresh:
            if not self.observer_lost:self.generation+=1
            self.observer_lost=True;self.await_new_idle=True
        elif self.observer_lost:self.observer_lost=False
        return fresh and not self.await_new_idle

    def neutral_rearm_allowed(self,now_ns):
        # Zero-only recovery must remain possible while the fault heartbeat
        # blocks every motion owner. The receiver independently rechecks RT.
        return (self.phase=='idle' and not self.manual and not self.home_active
                and self.last_control_ns is not None
                and 0<=now_ns-self.last_control_ns<=800_000_000)

    def selected_owner(self,now_ns):
        if self.controller_blocked or self.terminal_request_ns is not None or not self.healthy_observer(now_ns) or self.phase in ('preparing','estimating','taring','ending','review'):
            self.owner='stopped'
        elif self.home_active and self.phase=='idle':self.owner='home'
        elif self.manual:self.owner='human'
        elif self.phase=='active':self.owner='policy'
        else:self.owner='stopped'
        return self.owner

    def propose(self,action,metadata,policy_version):
        a=np.asarray(action,float)
        self.codec.physical(a)  # shape, finite and bounds, without silent clipping
        return Proposal(a.copy(),int(metadata['sequence']),int(metadata['anchor_ns']),self.generation,
                        int(metadata['grasp_version']),int(metadata['force_version']),int(policy_version))

    def policy_wire(self,proposal,metadata,now_ns):
        if self.selected_owner(now_ns)!='policy':raise ValueError('policy does not own motion')
        if proposal.generation!=self.generation:raise ValueError('policy proposal belongs to an older ownership generation')
        if proposal.sequence<=self.last_sequence:raise ValueError('duplicate/out-of-order policy observation')
        if (proposal.grasp_version,proposal.force_version)!=(self.grasp_version,self.force_version):raise ValueError('calibration changed during inference')
        if proposal.sequence!=metadata['sequence'] or proposal.anchor_ns!=metadata['anchor_ns']:raise ValueError('proposal/observation mismatch')
        if not 0<=now_ns-proposal.anchor_ns<=200_000_000:raise ValueError('policy observation stale')
        check_host_timing(anchor_ns=proposal.anchor_ns,camera_ns=metadata['camera_ns'],feedback_ns=metadata['feedback_ns'],camera_valid=[True]*3,grasp_version=proposal.grasp_version,expected_grasp_version=self.grasp_version)
        if max(now_ns-v for v in metadata['camera_ns'])>200_000_000 or now_ns-metadata['feedback_ns']>150_000_000:raise ValueError('current sensor age exceeds execution limit')
        fractions=metadata.get('roi_valid_fraction')
        if fractions is not None and (len(fractions)!=3 or min(fractions)<.5):raise ValueError('policy ROI mostly outside image')
        if metadata.get('control_fault'):raise ValueError('receiver control fault')
        q=np.asarray(metadata.get('reference_joint_deg'),float)
        if q.shape!=(7,) or not np.isfinite(q).all():raise ValueError('exact receiver reference joints required')
        T=as_transform(metadata['T_E_A']);wire,_=self.codec.command(proposal.normalized_a,self.arm.tcp(q),T)
        self.last_sequence=proposal.sequence
        return np.asarray(wire,float)

    def manual_wire(self,wire,now_ns):
        if self.selected_owner(now_ns) not in ('human','home'):raise ValueError('manual input does not own motion')
        v=np.asarray(wire,float)
        if v.shape!=(6,) or not np.isfinite(v).all():raise ValueError('invalid manual input')
        return v.copy()


def release_stop_channel(previous,current):
    """Stop the outgoing owner's channel, including neutral human takeover.

    The receiver intentionally ignores a zero from an inactive channel; a
    neutral manual message alone cannot cancel a still-active policy hold.
    """
    if previous in ('human','home') and current not in ('human','home'):return 'human'
    if previous=='policy' and current!='policy':return 'policy'
    return None


def validate_actor_descendant(index_path,initial_policy_sha256,cfg,backbone_sha256,*,allowed):
    if not allowed:raise ValueError('online policy descendant loading is not qualified')
    index_path=Path(index_path).resolve();d=json.loads(index_path.read_text())
    if d.get('schema')!='omi-a-online-actor-index-v1' or d.get('contract')!=cfg.fingerprint:raise ValueError('online actor index contract mismatch')
    if d.get('initial_policy_sha256')!=initial_policy_sha256 or d.get('backbone_sha256')!=backbone_sha256:raise ValueError('online actor lineage/backbone mismatch')
    path=(index_path.parent/d['path']).resolve()
    if index_path.parent not in path.parents:raise ValueError('actor path escapes learner output')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=d.get('sha256'):raise ValueError('online actor hash mismatch')
    return path,d
