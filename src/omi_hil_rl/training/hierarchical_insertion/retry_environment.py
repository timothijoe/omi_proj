"""Independent retry curriculum: local actions, live GT references, no online teacher."""
from collections import deque
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
from .reference import ReferenceProvider,ReferenceConfig,tcp_pose,log_rotation,pose

class RetryEnv(gym.Env):
 metadata={}
 def __init__(self,client,transfer,seed_start=610000,trace=None,blocked_probability=.5,max_policy_steps=1200):
  self.client=client;self.manifest=json.loads((Path(transfer)/'transfer.json').read_text())['manifest']
  if not client.metadata['execution_config'].get('policy_retry',{}).get('teacher_disabled'):raise ValueError('retry worker required')
  self.provider=ReferenceProvider(self.manifest,ReferenceConfig(points=32));self.next_seed=seed_start
  self.blocked_probability=blocked_probability;self.max_policy_steps=max_policy_steps
  self.action_space=gym.spaces.Box(-1.,1.,(6,),np.float32)
  self.observation_space=gym.spaces.Dict(reference=gym.spaces.Box(-np.inf,np.inf,(201,),np.float32),history=gym.spaces.Box(-np.inf,np.inf,(76,),np.float32),retry=gym.spaces.Box(-np.inf,np.inf,(4,),np.float32))
  self.scale=np.array([.001/np.sqrt(3)]*3+[np.pi/180/np.sqrt(3)]*3)
  self.audit_stage="unspecified";self.demonstrating=False
  self.trace=Path(trace).open('x') if trace else None
  self.contract=dict(version='local-tcp-policy-retry-v1',action='TCP-local translation/rotation increments, each vector norm <=1 before rotation to world',observation='201 reference, 76 local movement/executed-action/wrench history, 4 retry status',teacher='disabled during RL/evaluation; offline bootstrap separate',preparation='blocked curriculum begins after physically executed bounded misaligned approach; preparation is not policy success/recovery',reference='live GT every 5 steps; never a scripted retreat reference',reward='terminal +/-10/5, goal-progress potential, time and load costs; no retreat milestone bonus')
 def _record(self,event,**kw):
  if self.trace:self.trace.write(json.dumps(dict(event=event,stage=self.audit_stage,seed=self.seed,**kw))+'\n');self.trace.flush()
 def reset(self,*,seed=None,options=None):
  super().reset(seed=seed);self.seed=self.next_seed if seed is None else int(seed);self.next_seed=max(self.next_seed,self.seed+1);rng=np.random.default_rng(self.seed^20261128);options=options or {}
  blocked=options.get('blocked',rng.random()<self.blocked_probability)
  socket=options.get('socket_pose',dict(dx_mm=float(rng.uniform(-3,3)),dy_mm=float(rng.uniform(-3,3)),yaw_deg=float(rng.uniform(-5,5))))
  spec=options.get('initial_pose',dict(gap_mm=5. if blocked else float(rng.uniform(8,15)),lateral_mm=float(rng.choice([-1,1])*rng.uniform(.20,.25)) if blocked else float(rng.uniform(-1,1)),vertical_mm=0.,pitch_deg=0.,yaw_deg=0.))
  self.images,self.info=self.client.reset(self.seed,socket_pose=socket,initial_pose=spec);self.reset_audit=self.info.copy()
  self.preparation_steps=0;self.axis=-np.array(self.info['socket_to_world']['rotation'])[:,1]
  if blocked:
   # Reproduce an unqualified entrance approach physically, without altering physics state.
   while not self.info.get('retry_pending'):
    tcp=tcp_pose(self.info);start=tcp_pose(self.reset_audit);error=start[:3,3]-tcp[:3,3];side=error-self.axis*(error@self.axis)
    rot=log_rotation(start[:3,:3]@tcp[:3,:3].T)
    action=np.r_[(side+self.axis*.0002)/self.scale[:3],rot/self.scale[3:]]
    for sl in [slice(0,3),slice(3,6)]:action[sl]/=max(1.,float(np.linalg.norm(action[sl]))/.6)
    action=action.astype(np.float32)
    self.images,_,term,trunc,self.info=self.client.step(action);self.preparation_steps+=1
    self._record('preparation',action=action.tolist(),info=self.info)
    if term or trunc or self.preparation_steps>180:raise RuntimeError('blocked-reset preparation failed: '+str(self.info.get('failure')))
  self.step_number=0;self.current=tcp_pose(self.info);self.provider.reset(self.seed);self.provider.observe(0,{},self.info)
  self.history=deque([np.zeros(19,np.float32) for _ in range(4)],maxlen=4);self.initial_pending=bool(self.info.get('retry_pending'));self.finished=False
  self.initial_misses=self.info.get('entry_misses',0);self.initial_exits=self.info.get('retry_exits',0);self.saw_pending=self.initial_pending;self.minimum_depth=self.info['insertion_depth_mm'];self.backward_steps=0;self.guard_steps=0
  self._record('reset',blocked=blocked,preparation_steps=self.preparation_steps,info=self.info,initial_reset=self.reset_audit)
  return self._obs(),self._info()
 def _obs(self):
  retry=np.array([float(self.info.get('retry_pending',False)),float(self.info.get('entry_qualified',False)),self.info['insertion_depth_mm']/50.,float(self.info.get('action_guard',{}).get('force_latched',False))],np.float32)
  return dict(reference=self.provider.features(self.current,self.step_number),history=np.concatenate(self.history),retry=retry)
 def _potential(self,info):
  axis=self.axis;entry=self.provider.active['entry'][:3,3];goal=self.provider.active['goal'][:3,3];p=np.array(info['tcp_position']);d=p-goal;lateral=d-axis*(d@axis)
  return -10*float(np.linalg.norm(d))-.5*info['alignment_angle_rad']-.1*min(float(np.linalg.norm(lateral))*1000,5.)
 def _info(self):
  return dict({k:v for k,v in self.info.items() if k!='episode'},episode_seed=self.seed,episode_step=self.step_number,worker_episode=self.info.get('episode'),initial_pending=self.initial_pending,preparation_steps=self.preparation_steps)
 def step(self,action):
  if self.finished:raise RuntimeError('reset required')
  proposal=np.asarray(action,np.float32);local=proposal.copy()
  if not self.action_space.contains(proposal):raise ValueError('invalid local action')
  for sl in [slice(0,3),slice(3,6)]:local[sl]/=max(1.,float(np.linalg.norm(local[sl])))
  before=self.current.copy();old=self.info;phi=self._potential(old);world=np.r_[before[:3,:3]@local[:3],before[:3,:3]@local[3:]].astype(np.float32)
  try:self.images,_,term,trunc,self.info=self.client.step(world)
  except RuntimeError as exc:
   if not str(exc).startswith('IKError:'):raise
   self.step_number+=1;self.finished=True
   self.info.update(is_success=False,failed=True,failure='ik_action_rejected',retry_success=False,
                    rejected_action=proposal.tolist(),executed_action=None,world_executed_action=None,
                    action_accepted=False,action_source='policy',guard_policy_steps=self.guard_steps,
                    backward_policy_steps=self.backward_steps,minimum_policy_depth_mm=self.minimum_depth)
   self._record('rejected_action',proposal_local=proposal.tolist(),requested_world=world.tolist(),reward=-5.,terminated=True,truncated=False,info=self.info,error=str(exc))
   return self._obs(),-5.,True,False,self._info()
  self.step_number+=1;self.current=tcp_pose(self.info)
  actual=np.array(self.info['executed_action'],np.float32);executed=np.r_[before[:3,:3].T@actual[:3],before[:3,:3].T@actual[3:]].astype(np.float32)
  self.saw_pending|=bool(self.info.get('retry_pending'));self.minimum_depth=min(self.minimum_depth,self.info['insertion_depth_mm']);self.backward_steps+=int(self.info['insertion_depth_mm']<old['insertion_depth_mm']-1e-4);self.guard_steps+=int(self.info.get('action_guard',{}).get('modified',False))
  movement=before[:3,:3].T@(self.current[:3,3]-before[:3,3])/.001;turn=log_rotation(before[:3,:3].T@self.current[:3,:3])/.01
  contact=np.r_[np.array(self.info['wrist_wrench'])/np.array([10.]*3+[1.]*3),float(self.info['wrist_wrench_valid'])]
  self.history.append(np.r_[movement,turn,executed,contact].astype(np.float32));self.provider.observe(self.step_number,{},self.info)
  trunc=trunc or (self.step_number>=self.max_policy_steps and not term)
  after=self._potential(self.info);success=bool(self.info['is_success']);failure=bool(self.info.get('failed'))
  force=self.info['contact_force_mean_N'];limit=self.info.get('active_mean_force_limit_N',5.)
  reward=(10. if success else -5. if failure else 0.)+.995*(0. if term else after)-phi-.003-.01*max(0.,force/limit-1.)
  self.info.update(executed_action=executed.tolist(),world_executed_action=actual.tolist(),policy_action=proposal.tolist(),action_source='offline_scripted_demonstration' if self.demonstrating else 'policy',policy_steps=self.step_number,retry_success=bool(success and self.saw_pending and self.info.get('retry_exits',0)>self.initial_exits),backward_policy_steps=self.backward_steps,guard_policy_steps=self.guard_steps,minimum_policy_depth_mm=self.minimum_depth)
  if trunc:self.info['failure']='timeout'
  self.finished=bool(term or trunc);self._record('step',proposal_local=proposal.tolist(),requested_world=world.tolist(),reward=reward,terminated=bool(term),truncated=bool(trunc),info=self.info,reference=self.provider.audit(self.step_number))
  assert self.info['teacher_requests']==0
  return self._obs(),float(reward),bool(term),bool(trunc),self._info()
 def demonstration_action(self):
  # Offline bootstrap only; never called by RL or policy evaluation.
  current=self.current;entry=self.provider.active['entry'];goal=self.provider.active['goal'];axis=self.axis
  if self.info.get('retry_pending'):
   desired=-axis*.00025;rot=np.zeros(3)
  else:
   delta=np.asarray(self.info.get('task_goal_position',goal[:3,3]))-current[:3,3];lateral=delta-axis*(delta@axis);rot=log_rotation(goal[:3,:3]@current[:3,:3].T)
   advance=0. if self.info['lateral_error_mm']>.09 or self.info['alignment_angle_rad']>.0012 else min(.00025,max(0.,float(delta@axis)))
   desired=lateral+axis*advance
  local=np.r_[current[:3,:3].T@desired/self.scale[:3],current[:3,:3].T@rot/self.scale[3:]]
  for sl in [slice(0,3),slice(3,6)]:local[sl]/=max(1.,float(np.linalg.norm(local[sl]))/.65)
  return local.astype(np.float32)
 def close(self):
  if self.trace:self.trace.close()
  self.client.close()
