"""Bounded SAC correction around frozen BC, with explicit guard-effect feedback."""
import gymnasium as gym
import numpy as np

LIMITS=np.array([.05]*3+[.005]*3,np.float32)

def combine_action(base,residual):
    base=np.asarray(base,np.float32);residual=np.asarray(residual,np.float32)
    if base.shape!=(6,) or residual.shape!=(6,) or not np.isfinite(np.r_[base,residual]).all() or np.any(abs(residual)>1):
        raise ValueError('finite bounded six-dimensional residual required')
    return np.clip(base+LIMITS*residual,-1,1).astype(np.float32)

class ResidualRetryEnv(gym.Wrapper):
    def __init__(self,env,base_policy,guard_cost=.01):
        super().__init__(env);self.base_policy=base_policy;self.guard_cost=guard_cost
        spaces=dict(env.observation_space.spaces)
        spaces['base_action']=gym.spaces.Box(-1,1,(6,),np.float32)
        spaces['guard_feedback']=gym.spaces.Box(-np.inf,np.inf,(7,),np.float32)
        self.observation_space=gym.spaces.Dict(spaces);self.action_space=gym.spaces.Box(-1,1,(6,),np.float32)
        self.feedback=np.zeros(7,np.float32)
    def _augment(self,obs):
        original={k:(v[:4] if k=='retry' else v) for k,v in obs.items()}
        self.base_action=np.asarray(self.base_policy.predict(original,deterministic=True)[0],np.float32)
        return dict(obs,base_action=self.base_action.copy(),guard_feedback=self.feedback.copy())
    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs);self.feedback=np.zeros(7,np.float32);return self._augment(obs),info
    def step(self,residual):
        residual=np.asarray(residual,np.float32);base=self.base_action.copy();combined=combine_action(base,residual)
        obs,reward,term,trunc,info=self.env.step(combined)
        guard=info.get('action_guard',{});penalty=0.
        if info.get('action_accepted',True) and info.get('world_executed_action') is not None:
            requested=np.asarray(guard['proposal_world'],float);executed=np.asarray(guard['executed_world'],float)
            removed=requested-executed
            amount=min(1.,float(np.linalg.norm(removed)/np.sqrt(6)))
            self.feedback=np.r_[removed,float(guard.get('modified',False))].astype(np.float32)
            penalty=self.guard_cost*amount
        else:self.feedback=np.zeros(7,np.float32)
        reward-=penalty
        info.update(residual_action=residual.tolist(),frozen_base_action=base.tolist(),combined_requested_action=combined.tolist(),guard_penalty=penalty)
        self.env._record('residual_transition',base_action=base.tolist(),residual_action=residual.tolist(),combined_action=combined.tolist(),reward=reward,guard_penalty=penalty,terminated=term,truncated=trunc,info=info,guard_feedback=self.feedback.tolist())
        return self._augment(obs),float(reward),term,trunc,info
