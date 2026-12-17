"""Episode/grasp state, monotonic deadlines and bounded reward components."""
from dataclasses import dataclass
from enum import Enum
import hashlib,json
import numpy as np
from attention_insertion.geometry.se3 import as_transform

class Phase(str,Enum):
    IDLE='idle'; ACTIVE='active'; REVIEW='review'; ESTIMATING='estimating'; TARING='taring'

@dataclass(frozen=True)
class Boundary:
    reason:str
    terminated:bool
    truncated:bool

class Session:
    def __init__(self,config,T_E_A):
        self.config=config;self.phase=Phase.IDLE;self.T_E_A=as_transform(T_E_A).copy()
        self.grasp_version=0;self.deadline=None;self.events=[];self.previous_grasp=None

    def start(self,now,*,observation_ready):
        if self.phase!=Phase.IDLE or not observation_ready:raise RuntimeError('not ready for explicit Start')
        self.phase=Phase.ACTIVE;self.deadline=float(now)+self.config.episode_seconds

    def boundary(self,now,*,success_time=None,manual_failure=False):
        if self.phase!=Phase.ACTIVE:return None
        # Failure key wins; success must have happened before the original deadline.
        if manual_failure:b=Boundary('manual_failure',True,False)
        elif success_time is not None and self.deadline-self.config.episode_seconds<=success_time<self.deadline:b=Boundary('success',True,False)
        elif now>=self.deadline:b=Boundary('timeout',False,True)
        else:return None
        self.phase=Phase.REVIEW;return b

    def review_finished(self):
        if self.phase!=Phase.REVIEW:raise RuntimeError('no finished episode')
        self.phase=Phase.IDLE

    def request_estimate(self):
        if self.phase!=Phase.IDLE:raise RuntimeError('estimate is available between episodes after stopping')
        self.phase=Phase.ESTIMATING

    def finish_estimate(self,candidate,*,quality_passed,review_images=None):
        if self.phase!=Phase.ESTIMATING:raise RuntimeError('no estimate requested')
        try:
            T=as_transform(candidate).copy() if quality_passed else None
        except ValueError:
            self.phase=Phase.IDLE
            raise
        if T is not None:
            self.previous_grasp=self.T_E_A.copy();self.T_E_A=T;self.grasp_version+=1
        self.events.append(dict(event='grasp_estimate',accepted=T is not None,version=self.grasp_version,
                                review_images=review_images,T_E_A=self.T_E_A.tolist()))
        self.phase=Phase.IDLE
        return T is not None

class Reward:
    """Contact event is bounded per episode. Force is a cost, never success truth."""
    def __init__(self,cfg):self.cfg=cfg;self.reset()
    def reset(self):self.touch_awarded=False;self.touch_count=0
    @property
    def version(self):
        names=['success_reward','failure_reward','time_cost_per_second','contact_bonus','contact_confirm_steps','force_cost','force_threshold_n']
        return hashlib.sha256(json.dumps({n:getattr(self.cfg,n) for n in names},sort_keys=True).encode()).hexdigest()
    def compute(self,*,dt,boundary=None,contact=None,contact_valid=False,force_a=None,force_trusted=False):
        if not np.isfinite(dt) or dt<=0:raise ValueError('invalid transition duration')
        parts={'time':-self.cfg.time_cost_per_second*dt,'success':0.,'failure':0.,'contact_event':0.,'force':0.}
        if boundary is not None:
            if boundary.reason=='success':parts['success']=self.cfg.success_reward
            elif boundary.reason=='manual_failure':parts['failure']=self.cfg.failure_reward
        self.touch_count=self.touch_count+1 if contact_valid and bool(contact) else 0
        if not self.touch_awarded and self.touch_count>=self.cfg.contact_confirm_steps:
            self.touch_awarded=True;parts['contact_event']=self.cfg.contact_bonus
        if force_a is not None and force_trusted and self.cfg.force_cost:
            f=np.asarray(force_a,float)
            if f.shape!=(3,) or not np.isfinite(f).all():raise ValueError('invalid trusted force')
            excess=max(0.,np.linalg.norm(f)-self.cfg.force_threshold_n)/self.cfg.force_threshold_n
            parts['force']=-self.cfg.force_cost*min(excess,5.)**2*dt
        return float(sum(parts.values())),parts
