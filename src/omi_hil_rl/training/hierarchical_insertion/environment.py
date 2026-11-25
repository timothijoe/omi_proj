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


class HierarchicalEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, client, transfer, reference=ReferenceConfig(), predictor=None, contact='none', seed_start=100000, trace=None):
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
        self.config=dict(schema=self.schema,reference=asdict(reference),
            system1_checkpoint_sha256=getattr(predictor,'checkpoint_sha256',None))
        self.closed=False
        self.finished=True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None: seed=self.next_seed
        self.next_seed=max(self.next_seed,int(seed)+1)
        options=options or {}
        unknown=set(options)-{'socket_pose'}
        if unknown: raise ValueError('unknown reset options')
        self.images,self.info=self.client.reset(seed,**options)
        self.seed_used,self.step_number=int(seed),0
        self.provider.reset(seed)
        self.history=deque([np.zeros(19,np.float32) for _ in range(4)],maxlen=4)
        self.current=tcp_pose(self.info)
        self.provider.observe(0,self.images,self.info)
        self.finished=False
        obs=self._observation()
        self._record('reset',None,0.,False,False)
        return obs,self._info()

    def _observation(self):
        obs=dict(reference=self.provider.features(self.current,self.step_number),history=np.concatenate(self.history))
        if not self.observation_space.contains(obs) or any(not np.isfinite(x).all() for x in obs.values()):
            raise ValueError('nonfinite or malformed hierarchical observation')
        return obs

    def _info(self):
        return dict(self.info,system1=self.provider.audit(self.step_number),system0_action='direct')

    def _record(self,event,action,reward,terminated,truncated):
        if self.trace:
            row=dict(event=event,seed=self.seed_used,step=self.step_number,action=None if action is None else action.tolist(),
                reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),system1=self.provider.audit(self.step_number),
                success=bool(self.info.get('is_success',False)),depth_mm=self.info.get('insertion_depth_mm'),
                teacher_requests=self.info.get('teacher_requests',0),wrist_wrench=self.info.get('wrist_wrench'),
                wrist_wrench_valid=self.info.get('wrist_wrench_valid',False))
            self.trace.write(json.dumps(row)+'\n');self.trace.flush()

    def step(self, action):
        if self.finished: raise RuntimeError('reset required')
        action=np.asarray(action,np.float32)
        if not self.action_space.contains(action): raise ValueError('invalid six-dimensional action')
        before=self.current
        self.images,reward,terminated,truncated,self.info=self.client.step(action)
        executed=np.asarray(self.info['executed_action'],np.float32)
        if not np.array_equal(action,executed): raise RuntimeError('unexpected action replacement')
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
