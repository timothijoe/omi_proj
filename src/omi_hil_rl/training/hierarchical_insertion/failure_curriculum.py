"""Episode-level difficulty updates; never changes outcomes, rewards or safety."""
from collections import deque
import numpy as np
from .retry_environment import RetryEnv

class FailureCurriculum:
    def __init__(self):
        self.level=1;self.recent=deque(maxlen=6);self.completed=0
    def observe(self,success):
        self.recent.append(not bool(success));self.completed+=1
        old=self.level
        if len(self.recent)==6 and self.completed%3==0:
            rate=sum(self.recent)/6
            if rate<.30:self.level=min(3,self.level+1)
            elif rate>.40:self.level=max(0,self.level-1)
        return dict(completed=self.completed,recent_failures=sum(self.recent),recent_cases=len(self.recent),old_level=old,new_level=self.level)

class FailureCurriculumEnv(RetryEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.curriculum=FailureCurriculum();self.training_episode=0;self.outcomes=[]
    def reset(self,*,seed=None,options=None):
        seed=self.next_seed if seed is None else int(seed);opts=dict(options or {})
        if self.audit_stage=='sac_training':
            slot=self.training_episode%3;self.training_episode+=1
            self.current_kind=['blocked','normal','challenge'][slot];self.current_level=self.curriculum.level if slot==2 else 0
            opts['blocked']=slot==0
        else:
            self.current_kind=opts.pop('kind','blocked' if opts.get('blocked') else 'normal')
            self.current_level=int(opts.pop('difficulty',0));opts['blocked']=self.current_kind=='blocked'
        if self.current_kind=='challenge':
            rng=np.random.default_rng(seed^0xFA110);level=self.current_level
            opts['initial_pose']=dict(gap_mm=float(rng.uniform(8,15)),lateral_mm=float(rng.uniform(-1,1)*(1+level)),vertical_mm=float(rng.uniform(-.25,.25)*level),pitch_deg=float(rng.uniform(-1,1)*level),yaw_deg=float(rng.uniform(-1,1)*level))
        obs,info=super().reset(seed=seed,options=opts)
        self._record('curriculum_reset',kind=self.current_kind,difficulty=self.current_level)
        return obs,info
    def step(self,action):
        obs,reward,term,trunc,info=super().step(action)
        if term or trunc:
            row=dict(seed=self.seed,kind=self.current_kind,difficulty=self.current_level,success=bool(info['is_success']),retry_success=bool(info.get('retry_success')),failure=info.get('failure'),steps=self.step_number,guard_steps=self.guard_steps,preparation_steps=self.preparation_steps)
            if self.audit_stage=='sac_training':
                row['curriculum_update']=self.curriculum.observe(row['success']);self.outcomes.append(row)
            self._record('episode_outcome',outcome=row)
        return obs,reward,term,trunc,info
