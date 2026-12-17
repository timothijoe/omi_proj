import numpy as np
import gymnasium as gym
from omi_hil_rl.training.hierarchical_insertion.residual_retry import combine_action,ResidualRetryEnv,LIMITS

class Base:
 def predict(self,obs,deterministic):
  assert len(obs['retry'])==4
  return np.array([.5,0,0,0,0,0],np.float32),None
class Env(gym.Env):
 def __init__(self):
  self.observation_space=gym.spaces.Dict(retry=gym.spaces.Box(-1,1,(5,),np.float32));self.action_space=gym.spaces.Box(-1,1,(6,),np.float32);self.records=[]
 def reset(self,**kwargs):return {'retry':np.zeros(5,np.float32)},{}
 def _record(self,*args,**kw):self.records.append(kw)
 def step(self,a):
  self.action=a.copy();guard=dict(proposal_world=a.tolist(),executed_world=[0]*6,modified=True)
  return {'retry':np.zeros(5,np.float32)},.25,False,False,dict(action_guard=guard,world_executed_action=[0]*6)
def test_zero_exact_and_correction_bound():
 rng=np.random.default_rng(9)
 for _ in range(100):
  base=rng.uniform(-1,1,6).astype(np.float32);a=rng.uniform(-1,1,6).astype(np.float32)
  np.testing.assert_array_equal(combine_action(base,np.zeros(6)),base)
  assert np.all(abs(combine_action(base,a)-base)<=LIMITS+1e-7)
def test_guard_penalty_matches_physical_removal_without_ending_episode():
 e=Env();w=ResidualRetryEnv(e,Base());o,_=w.reset();o,r,t,tr,info=w.step(np.zeros(6,np.float32))
 np.testing.assert_array_equal(e.action,[.5,0,0,0,0,0]);assert 0<info['guard_penalty']<.01 and r<.25 and not t and not tr
 assert o['guard_feedback'][-1]==1
 o,_=w.reset();np.testing.assert_array_equal(o['guard_feedback'],np.zeros(7))
