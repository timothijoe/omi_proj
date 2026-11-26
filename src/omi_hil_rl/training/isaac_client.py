"""Numpy/Gym boundary to the isolated Isaac process; no Isaac imports in learner."""
from pathlib import Path
import hashlib,json,socket
import numpy as np
from omi_shapeforge.sim.isaac_ipc import send,receive
from omi_hil_rl.hil.config import HILConfig


def make_contract(transfer,worker_metadata,max_steps=350):
    transfer=Path(transfer).resolve();digest=hashlib.sha256((transfer/'transfer.json').read_bytes()).hexdigest()
    if worker_metadata['transfer_sha256']!=digest or not worker_metadata['rendered']:
        raise ValueError('Isaac source identity or live RGB validation failed')
    execution=worker_metadata.get('execution_config')
    if execution is not None and execution['max_steps']!=max_steps:
        raise ValueError('worker and learner horizons differ')
    contract=HILConfig(wrist_camera='required',episode_seconds=max_steps/10).replay_contract()
    contract.update(observation_contract='shapeforge-isaac-dualrgb-fisheye-roi-v1',
        action_contract=worker_metadata.get('action_contract','isaac-world-tcp-normalized-delta-dls-servo-v1'),reward_contract='isaac-terminal-potential-xyz-angle-v1',
        config=dict(transport='isaac',wrist_camera='required',rule_feedback=True,episode_seconds=max_steps/10,
            transfer=str(transfer),transfer_sha256=digest),
        accepted_action_sources=['policy','scripted_intervention'],feedback_provenance='privileged rule, not a human operator',
        observation_projection=worker_metadata['projection'],wrist_roi=worker_metadata['wrist_roi'],
        wrist_sampling=worker_metadata['wrist_sampling'],physics_dt=worker_metadata['physics_dt'],control_dt=.1,
        padding={'state':'zero; no privileged state in policy','tactile':'zero; no tactile input'},
        source_assets=worker_metadata['current_assets'],physical_accuracy_validated=False,
        force_stop_N=10.,teacher_approach='gentle last-2mm; target overtravel 0.03mm',
        evaluation='policy only; no teacher or teacher action limiter; failure dominates success')
    if execution is not None:
        contract['execution_config']=execution
        contract['teacher_approach']=dict(minimum_step_mm=execution['teacher_min_step_mm'],
            target_overtravel_mm=execution['target_overtravel_mm'],applies_only_to_teacher=True)
        if execution.get('insertion_assessment'):
            contract['reward_contract']='isaac-staged-contact-terminal-potential-v2'
            contract['task_assessment']=execution['insertion_assessment']
            contract['force_stop_N']=None
            contract['evaluation']='policy only; phase-qualified entry and persistent contact assessment; no teacher action limiter'
            if execution.get('recovery_controller'):
                contract['intervention_contract']='isaac-staged-recovery-ownership-v1'
                contract['recovery_controller']=execution['recovery_controller']
            if execution.get('entry_guidance'):
                contract['intervention_contract']='isaac-qualified-entry-recovery-ownership-v2'
    return contract


class IsaacClient:
    def __init__(self,path,expected_transfer_sha256=None,expected_execution_config=None):
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.settimeout(1800);self.sock.connect(str(path))
        response,_=self.request('hello');self.metadata=response['metadata']
        if expected_transfer_sha256 and self.metadata['transfer_sha256']!=expected_transfer_sha256:
            self.close();raise ValueError('worker scene mismatch')
        if expected_execution_config is not None and self.metadata.get('execution_config')!=expected_execution_config:
            self.close();raise ValueError('worker execution configuration mismatch')
        if not self.metadata['rendered']:self.close();raise ValueError('training requires actual rendered RGB')
    def request(self,command,**kwargs):
        send(self.sock,dict(command=command,**kwargs));reply,arrays=receive(self.sock)
        if not reply.get('ok'):raise RuntimeError(reply.get('error','Isaac request failed'))
        return reply,arrays
    def reset(self,seed,*,socket_pose=None,initial_pose=None):
        options={} if socket_pose is None else dict(socket_pose=socket_pose)
        if initial_pose is not None:options['initial_pose']=initial_pose
        reply,obs=self.request('reset',seed=int(seed),**options);return obs,reply['info']
    def teacher(self):
        reply,_=self.request('teacher');return np.asarray(reply['action'],np.float32),reply['audit']
    def step(self,action):
        reply,obs=self.request('step',action=np.asarray(action,dtype=float).tolist());info=reply['info']
        return obs,reply['reward'],bool(info['terminated']),bool(info['truncated']),info
    def close(self):self.sock.close()
