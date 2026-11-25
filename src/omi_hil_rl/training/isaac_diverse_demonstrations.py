"""Causal perturbed demonstrations; setup prefix is never a BC target."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from omi_hil_rl.hil.exchange import EpisodeSpool, atomic_json
from omi_hil_rl.hil.observation_storage import FrameWriter
from .isaac_client import IsaacClient
from .isaac_rule_feedback import record_info
from .shapeforge_config import sha256
from .shapeforge_train import action_from_actor
from omi_hil_rl.hil.networks import load_actor


class Setup:
    """Move through ordinary actions; never reset, teleport, or change task goal."""
    def __init__(self, manifest, scenario):
        self.manifest=manifest;self.scenario=scenario
        rotation=np.asarray(manifest['socket_to_world']['rotation'])
        self.axis=-rotation[:,1];self.outside=np.asarray(manifest['preinsert_tcp_position'])
        self.offset=rotation[:,0]*scenario.get('x_mm',0)/1000+rotation[:,2]*scenario.get('z_mm',0)/1000
        self.phase='done' if scenario['kind']=='normal' else 'offset_outside'
        self.previous=np.zeros(6)
        self.scale=np.array([.001/np.sqrt(3)]*3+[np.pi/180/np.sqrt(3)]*3)
        self.blocked=False

    def action(self, info):
        if self.phase=='offset_outside':target=self.outside+self.offset
        elif self.phase=='approach_offset':target=self.outside+self.offset+self.axis*.004
        else:target=np.asarray(self.manifest['seated_tcp_position'])-self.axis*((self.manifest['shoulder_depth_mm']-3.)/1000)+self.offset
        current=np.asarray(info['tcp_rotation']);desired=np.asarray(self.manifest['goal_tcp_rotation'])
        rotation_error=.5*sum(np.cross(current[:,i],desired[:,i]) for i in range(3))
        delta=np.r_[target-info['tcp_position'],rotation_error]
        requested=np.clip(delta/self.scale,-.85,.85)
        action=self.previous+np.clip(requested-self.previous,-.3,.3)
        if self.phase=='push_offset':action=np.clip(action,-.05,.05)
        return action.astype(np.float32),target

    def observe(self, info, target, action):
        self.previous=np.asarray(action)
        if self.phase=='offset_outside' and np.linalg.norm(target-info['tcp_position'])<.00008:
            self.phase='done' if self.scenario['kind']=='alignment' else 'approach_offset';self.previous=np.zeros(6)
        elif self.phase=='approach_offset' and np.linalg.norm(target-info['tcp_position'])<.00008:
            self.phase='push_offset';self.previous=np.zeros(6)
        elif self.phase=='push_offset':
            if info.get('recovery_required') and info['step_any_module_contact'] and info['insertion_depth_mm']<2.:
                self.blocked=True;self.phase='done'
            elif info['insertion_depth_mm']>=2.:
                raise RuntimeError('offset was not blocked before 2 mm')


def rollout(env, manifest, scenario, *, max_steps, directory, contract=None, actor=None, device='cuda',async_recording=False):
    # Evaluation uses the identical setup and keeps teacher queries strictly zero.
    obs,info=env.reset(scenario['seed']);setup=Setup(manifest,scenario)
    identity=info['episode'];goal=np.asarray(info['task_goal_position']);rows=[];supervised_from=None
    directory.mkdir(parents=True,exist_ok=False)
    spool=None;setup_error=None
    if actor is None:
        episode=scenario['id']
        spool=EpisodeSpool(directory.parent.parent,episode,contract,origin='scripted_demo',policy_version=-1,
                           frame_writer=FrameWriter(directory.parent.parent/'frames'/episode))
        if async_recording:
            from omi_shapeforge.sim.async_episode_spool import AsyncEpisodeSpool
            spool=AsyncEpisodeSpool(spool)
    try:
        for step in range(max_steps):
            is_setup=setup.phase!='done'
            before_phase=setup.phase
            if is_setup:
                action,target=setup.action(info);audit=dict(setup_phase=setup.phase)
            elif actor is None:
                if supervised_from is None:supervised_from=step
                action,audit=env.teacher()
            else:
                if supervised_from is None:supervised_from=step
                action=action_from_actor(actor,obs,device,True);audit={}
            audit.update(demonstration_role='setup' if is_setup else 'expert' if actor is None else 'policy',
                         physical_episode=identity,environment_step=info['step'])
            nxt,reward,term,trunc,after=env.step(action)
            np.testing.assert_array_equal(np.asarray(after['executed_action'],np.float32),action)
            np.testing.assert_array_equal(after['task_goal_position'],goal)
            assert after['episode']==identity and after['step']==step+1
            if actor is not None:assert after['teacher_requests']==0 and not after['recovery_active']
            if spool:
                spool.append(obs,nxt,reward,term,trunc,record_info(scenario['id'],step,'scripted',action,info,after,audit,-1))
            row=dict(after,action_source='scripted_setup' if is_setup else 'scripted_expert' if actor is None else 'policy',
                     setup_phase=before_phase,command_audit=audit,reward=reward)
            rows.append(row)
            with (directory/'trajectory.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            if is_setup and not term and not trunc:
                try:setup.observe(after,target,action)
                except RuntimeError as exc:setup_error=str(exc)
            obs,info=nxt,after
            if step%100==0:print(scenario['id'],step,info['insertion_depth_mm'],setup.phase,info['recovery_stage'],flush=True)
            if term or trunc or setup_error:break
        accepted=bool(info['is_success'] and not info['failed'] and setup.phase=='done' and not setup_error)
        if scenario['kind']=='recovery' and actor is None:
            accepted=accepted and setup.blocked and info['recovery_completed']>=1
        if spool:spool.finish(accepted,reason=None if accepted else 'failed_or_missing_required_behaviour')
        active_steps=len(rows)-supervised_from if supervised_from is not None else 0
        result=dict(scenario,success=accepted,steps=len(rows),reset_count=1,
            supervised_from_step=supervised_from if actor is None else None,control_from_step=supervised_from,
            expert_steps=active_steps if actor is None else 0,policy_steps=active_steps if actor is not None else 0,
            setup_steps=supervised_from if supervised_from is not None else len(rows),
            initialization_valid=setup.phase=='done' and supervised_from is not None,
            final_depth_mm=info['insertion_depth_mm'],failure=setup_error or info.get('failure') or ('timeout' if info['truncated'] else None),
            recovery_attempts=info['recovery_attempts'],recovery_completed=info['recovery_completed'],
            blocked=setup.blocked,teacher_requests=info['teacher_requests'],
            max_mean_force_N=max(x['contact_force_mean_N'] for x in rows),
            max_substep_force_N=max(x['step_peak_contact_force_N'] for x in rows))
        if spool and accepted:
            result.update(episode=scenario['id'],ready_sha256=sha256(spool.directory/'ready.json'),
                          sample_sha256=[sha256(spool.directory/f'{i:06d}.npz') for i in range(spool.count)])
        if async_recording and spool:result['recording']=spool.statistics
        atomic_json(directory/'report.json',result)
        print('CASE_DONE',scenario['id'],accepted,len(rows),info.get('failure'),flush=True)
        return result
    except BaseException:
        if spool and not (spool.directory/'ready.json').exists() and not getattr(spool,'closed',False):spool.finish(False,reason='collector_exception')
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--socket',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=4)
    p.add_argument('--evaluate',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--async-recording',action='store_true',help='Bounded background writes; finish drains all durable records')
    a=p.parse_args()
    torch.set_num_threads(2)
    c=json.loads((a.run/'contract.json').read_text());protocol=json.loads((a.run/'protocol.json').read_text())
    manifest=json.loads((Path(protocol['transfer'])/'transfer.json').read_text())['manifest']
    plan=json.loads(a.plan.read_text());out=a.output or a.run/'demonstrations'
    if not a.evaluate:(out/'frames').mkdir(parents=True,exist_ok=True)
    env=IsaacClient(a.socket,c['config']['transfer_sha256'],c['execution_config'])
    actor=load_actor(a.evaluate,c,'cuda')[0] if a.evaluate else None
    if actor is not None:actor.eval()
    attempts=[];episodes=[]
    receipt=out/'shards'/f'{a.shard}.json';receipt.parent.mkdir(parents=True,exist_ok=True)
    try:
        for index,slot in enumerate(plan['slots']):
            if index%a.shards!=a.shard:continue
            for candidate in slot['candidates']:
                result=rollout(env,manifest,candidate,max_steps=protocol['max_steps'],
                    directory=out/'cases'/candidate['id'],contract=c,actor=actor,async_recording=a.async_recording)
                attempts.append(result)
                if result['success']:episodes.append(result)
                atomic_json(receipt,dict(contract=c,attempts=attempts,episodes=episodes))
                if result['success'] or actor is not None:break
            if actor is None and not result['success']:raise RuntimeError('preregistered demonstration slot exhausted')
    finally:env.close()


if __name__=='__main__':main()
