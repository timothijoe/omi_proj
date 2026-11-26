"""Independent Gym wrapper around the unchanged Isaac RPC environment."""
from collections import deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
from . import VERSION
from .reference import ReferenceConfig, ReferenceProvider, tcp_pose, log_rotation
from ..isaac_intervention import Gate


class HierarchicalEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, client, transfer, reference=ReferenceConfig(), predictor=None, contact='none', seed_start=100000, trace=None, intervention='none', reference_input='path', target_schedule=None, reset_distribution=None):
        if reference_input not in ('path','goal-only'):raise ValueError('unknown reference input')
        self.reference_input=reference_input
        from .randomization import validate_reset_distribution
        if reset_distribution is not None and target_schedule is not None:raise ValueError('choose a reset distribution or target schedule')
        self.reset_distribution=validate_reset_distribution(reset_distribution) if reset_distribution is not None else None
        if self.reset_distribution is not None:
            if not client.metadata.get('reset_capabilities',{}).get('initial_pose'):
                raise ValueError('reset distribution requires initial-pose worker capability')
            registered=client.metadata.get('execution_config',{}).get('socket_pose_randomization',{})
            for key in ('dx_mm','dy_mm','yaw_deg'):
                limit=registered.get('yaw_deg' if key=='yaw_deg' else 'translation_mm',0.)
                if max(abs(v) for v in self.reset_distribution['socket_pose'][key])>limit:
                    raise ValueError('reset distribution exceeds worker socket range')
        self.target_schedule=json.loads(json.dumps(target_schedule)) if target_schedule is not None else None
        if self.target_schedule is not None:
            if not isinstance(self.target_schedule,list) or not self.target_schedule:raise ValueError('nonempty target list required')
            for p in self.target_schedule:
                if set(p)!={'dx_mm','dy_mm','yaw_deg'} or not all(np.isfinite(float(v)) for v in p.values()):
                    raise ValueError('invalid scheduled socket pose')
        if intervention not in ('none', 'scripted'):
            raise ValueError('unknown intervention mode')
        if intervention == 'scripted' and not client.metadata.get('execution_config', {}).get('recovery_controller'):
            raise ValueError('scripted hierarchy requires the staged recovery worker')
        self.intervention = intervention
        self.gate = None
        if contact not in ('none','wrist-wrench'): raise ValueError('unknown contact observation')
        if contact=='wrist-wrench' and not client.metadata.get('execution_config',{}).get('wrist_wrench'):
            raise ValueError('wrist-wrench requires explicit sensor-enabled worker')
        self.client, self.contact = client, contact
        self.transfer = Path(transfer)
        content=(self.transfer/'transfer.json').read_bytes()
        packet=json.loads(content)
        digest=hashlib.sha256(content).hexdigest()
        if client.metadata['transfer_sha256'] != digest: raise ValueError('transfer mismatch')
        # This prototype assumes a fixed tool-to-module relation. Free grasp
        # requires measured slip and separate sensor/geometry contracts.
        if packet.get('free_bodies'): raise ValueError('v1 requires fixed module attachment')
        self.provider=ReferenceProvider(packet['manifest'],reference,predictor)
        self.action_space=gym.spaces.Box(-1.,1.,(6,),np.float32)
        self.observation_space=gym.spaces.Dict({
            'reference':gym.spaces.Box(-np.inf,np.inf,(reference.points*6+9,),np.float32),
            'history':gym.spaces.Box(-np.inf,np.inf,(4*19,),np.float32)})
        self.next_seed=seed_start
        self.trace=Path(trace).open('x') if trace else None
        self.schema=dict(version=VERSION,reference_points=reference.points,history_slots=4,
            observations='TCP-relative path / 1cm, rotation / 0.1rad; goal, progress, plan age, validity; motion/action/contact history',
            action='unchanged normalized world-TCP translation and rotation-vector delta; full direct action, retreat allowed',
            proprioception='simulated TCP feedback',contact=contact,
            contact_semantics='ideal compensated virtual wrist Fx,Fy,Fz / 10N; Tx,Ty,Tz / 1Nm; validity; no tactile',
            transfer_sha256=digest,execution_config=client.metadata.get('execution_config'),
            reward='unchanged worker task truth; never recomputed from noisy reference')
        if reference_input=='goal-only':self.schema['reference_input']='goal-only-zero-waypoints-v1'
        self.config=dict(schema=self.schema,reference=asdict(reference),
            system1_checkpoint_sha256=getattr(predictor,'checkpoint_sha256',None))
        if intervention == 'scripted':
            self.config['intervention'] = dict(version='hierarchical-scripted-takeover-v1', mode='scripted',
                gate='isaac_intervention.Gate', source='privileged rule; not human',
                initial_alignment=True, hold_through_recovery=True, evaluation='policy only')
        if self.target_schedule is not None:
            self.config['target_schedule']=dict(version='seed-modulo-target-list-v1',poses=self.target_schedule)
        if self.reset_distribution is not None:self.config['reset_distribution']=self.reset_distribution
        self.closed=False
        self.finished=True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None: seed=self.next_seed
        self.next_seed=max(self.next_seed,int(seed)+1)
        options=options or {}
        unknown=set(options)-{'socket_pose','initial_pose'}
        if unknown: raise ValueError('unknown reset options')
        if self.reset_distribution is not None:
            from .randomization import sample_reset
            sampled=sample_reset(seed,self.reset_distribution)
            options={**sampled,**options}
        if options.get('initial_pose') is not None:
            if not self.client.metadata.get('reset_capabilities',{}).get('initial_pose'):
                raise ValueError('worker does not support explicit initial poses')
            from omi_shapeforge.sim.initial_pose import validate_initial_pose
            options=dict(options,initial_pose=validate_initial_pose(options['initial_pose']))
        if 'socket_pose' not in options and self.target_schedule is not None:
            options=dict(options,socket_pose=self.target_schedule[int(seed)%len(self.target_schedule)])
        self.images,self.info=self.client.reset(seed,**options)
        self.seed_used,self.step_number=int(seed),0
        self.provider.reset(seed)
        self.gate = Gate() if self.intervention == 'scripted' else None
        self.episode_stats = dict(policy_steps=0, intervention_steps=0, demonstration_steps=0,
                                  takeover_events=0, handoff_events=0)
        self.last_source = 'policy'
        self.history=deque([np.zeros(19,np.float32) for _ in range(4)],maxlen=4)
        self.current=tcp_pose(self.info)
        self.provider.observe(0,self.images,self.info)
        self.finished=False
        obs=self._observation()
        self._record('reset',None,0.,False,False)
        return obs,self._info()

    def _observation(self):
        if self.reference_input=='goal-only':
            reference=np.zeros(self.provider.config.points*6+9,np.float32)
            reference[-9:]=self.provider.goal_features(self.current,self.step_number)
        else:reference=self.provider.features(self.current,self.step_number)
        obs=dict(reference=reference,history=np.concatenate(self.history))
        if not self.observation_space.contains(obs) or any(not np.isfinite(x).all() for x in obs.values()):
            raise ValueError('nonfinite or malformed hierarchical observation')
        return obs

    def _info(self):
        # SB3 Monitor reserves "episode" for a summary dict. The worker uses an
        # integer episode ID; exposing it under that key corrupts SB3 logging.
        return dict({k:v for k,v in self.info.items() if k!='episode'},
                    worker_episode=self.info.get('episode'),
                    system1=self.provider.audit(self.step_number),system0_action='direct',
                    episode_seed=self.seed_used,episode_step=self.step_number,
                    intervention_stats=dict(self.episode_stats))

    def _record(self,event,action,reward,terminated,truncated):
        if self.trace:
            row=dict(event=event,seed=self.seed_used,step=self.step_number,action=None if action is None else action.tolist(),
                reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),system1=self.provider.audit(self.step_number),
                success=bool(self.info.get('is_success',False)),depth_mm=self.info.get('insertion_depth_mm'),
                teacher_requests=self.info.get('teacher_requests',0),wrist_wrench=self.info.get('wrist_wrench'),
                wrist_wrench_valid=self.info.get('wrist_wrench_valid',False),
                policy_action=self.info.get('policy_action'),action_source=self.info.get('action_source'),
                ownership_event=self.info.get('ownership_event'),
                intervention_audit=self.info.get('intervention_audit'),intervention_stats=dict(self.episode_stats),
                socket_pose=self.info.get('socket_pose'),initial_pose=self.info.get('initial_pose'),recovery_stage=self.info.get('recovery_stage'),
                recovery_completed=self.info.get('recovery_completed',0),failure=self.info.get('failure'))
            self.trace.write(json.dumps(row)+'\n');self.trace.flush()

    def step(self, action, *, source='policy'):
        if self.finished: raise RuntimeError('reset required')
        action=np.asarray(action,np.float32)
        if not self.action_space.contains(action): raise ValueError('invalid six-dimensional action')
        if source not in ('policy', 'scripted_demonstration') or (self.gate is not None and source != 'policy'):
            raise ValueError('invalid externally supplied action source')
        proposal=action.copy()
        audit=dict(reasons=[],teacher=None)
        if self.gate is not None:
            action,source,audit=self.gate.choose(self.client,self.info,proposal)
            action=np.asarray(action,np.float32)
            if not self.action_space.contains(action):raise ValueError('teacher supplied an invalid action')
        before=self.current
        self.images,reward,terminated,truncated,self.info=self.client.step(action)
        executed=np.asarray(self.info['executed_action'],np.float32)
        if not np.array_equal(action,executed): raise RuntimeError('unexpected action replacement')
        self.episode_stats[{'policy':'policy_steps','scripted_intervention':'intervention_steps',
                            'scripted_demonstration':'demonstration_steps'}[source]]+=1
        ownership_event=None
        if source=='scripted_intervention' and self.last_source!='scripted_intervention':
            self.episode_stats['takeover_events']+=1
            ownership_event='takeover'
        if source=='policy' and self.last_source=='scripted_intervention':
            self.episode_stats['handoff_events']+=1
            ownership_event='handoff'
        self.last_source=source
        self.info.update(policy_action=None if source=='scripted_demonstration' else proposal.tolist(),
                         action_source=source,intervention_audit=audit,ownership_event=ownership_event)
        self.step_number+=1
        self.current=tcp_pose(self.info)
        displacement=before[:3,:3].T@(self.current[:3,3]-before[:3,3])/.001
        rotation=log_rotation(before[:3,:3].T@self.current[:3,:3])/.01
        contact=np.zeros(7)
        if self.contact=='wrist-wrench' and self.info['wrist_wrench_valid']:
            contact=np.r_[np.asarray(self.info['wrist_wrench'])/np.array([10.]*3+[1.]*3),1.]
        self.history.append(np.r_[displacement,rotation,action,contact].astype(np.float32))
        self.provider.observe(self.step_number,self.images,self.info)
        self.finished=bool(terminated or truncated)
        self._record('step',action,reward,terminated,truncated)
        return self._observation(),reward,terminated,truncated,self._info()

    def close(self):
        if not self.closed:
            if self.trace: self.trace.close()
            self.client.close();self.closed=True
