"""Finite-budget retry task: an exhausted task budget is a real terminal failure."""
import gymnasium as gym
import numpy as np
from .failure_curriculum import FailureCurriculumEnv

class FiniteRetryEnv(FailureCurriculumEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.observation_space.spaces['retry']=gym.spaces.Box(-np.inf,np.inf,(5,),np.float32)
        self.contract=dict(self.contract,version='local-tcp-finite-retry-v2',remaining_time='fifth retry coordinate, fraction of policy budget remaining',timeout='at full 1200 policy decisions unsuccessful task is terminal, failure penalty -5; no time-limit bootstrap')
    def _obs(self):
        obs=super()._obs();obs['retry']=np.r_[obs['retry'],max(0.,1.-self.step_number/self.max_policy_steps)].astype(np.float32);return obs
    def step(self,action):
        obs,reward,term,trunc,info=super().step(action)
        if trunc and not term:
            # Original shaping used gamma*Phi(next); terminal potential must be zero.
            correction=-5.-.995*self._potential(self.info)
            reward+=correction;term=True;trunc=False
            self.info.update(failed=True,terminated=True,truncated=False,failure='task_time_budget_exhausted')
            info.update(self._info());info['TimeLimit.truncated']=False
            if self.audit_stage=='sac_training':self.outcomes[-1]['failure']='task_time_budget_exhausted'
            self._record('finite_timeout_terminal',reward=reward,reward_correction=correction,terminated=True,truncated=False,info=self.info)
        info['TimeLimit.truncated']=False
        return obs,reward,term,trunc,info
