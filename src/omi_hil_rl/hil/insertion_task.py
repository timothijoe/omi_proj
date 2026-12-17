"""Configurable insertion task assessment; no ROS, Isaac or privileged APIs.

Adapters must provide measurements in the declared units and force convention.
These defaults are an exploratory simulation profile, not real-robot limits.
"""
from collections import deque
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class InsertionAssessmentConfig:
    version: str = 'entry-strict-interior-tolerant-v1'
    control_dt: float = .1
    entry_start_mm: float = 1.
    entry_complete_mm: float = 5.
    entry_deadline_mm: float = 6.
    entry_lateral_mm: float = .15
    entry_angle_rad: float = .003
    entry_good_samples: int = 3
    entry_point_limit_mm: float = .08
    interior_point_limit_mm: float = .15
    geometric_overlap_limit_mm: float = .1
    entry_mean_force_N: float = 5.
    interior_mean_force_N: float = 20.
    catastrophic_mean_force_N: float = 50.
    entry_force_samples: int = 3
    interior_force_samples: int = 5
    stall_samples: int = 10
    stall_progress_mm: float = .05
    seat_depth_tolerance_mm: float = .1
    seat_lateral_mm: float = .25
    seat_angle_rad: float = .005
    seat_motion_mm: float = .03
    seat_samples: int = 3
    force_signal_kind: str = 'simulation_contact_impulse_norm_sum_mean'
    recoverable_entry: bool = False
    retry_release_depth_mm: float = -1.

    def __post_init__(self):
        for name in ('entry_good_samples','entry_force_samples','interior_force_samples','stall_samples','seat_samples'):
            if type(getattr(self,name)) is not int:raise ValueError('sample counts must be integers')
        if type(self.recoverable_entry) is not bool:
            raise ValueError('recoverable_entry must be boolean')
        if not math.isfinite(self.retry_release_depth_mm) or self.retry_release_depth_mm >= 0:
            raise ValueError('retry release requires withdrawal outside the mouth')
        numeric=[v for k,v in asdict(self).items() if k not in ('version','force_signal_kind','recoverable_entry','retry_release_depth_mm')]
        if not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in numeric):
            raise ValueError('finite positive assessment parameters required')
        if not self.entry_start_mm < self.entry_complete_mm < self.entry_deadline_mm:
            raise ValueError('invalid entrance qualification interval')
        if self.entry_mean_force_N >= self.interior_mean_force_N:
            raise ValueError('entrance force criterion must be stricter')
        if self.catastrophic_mean_force_N <= self.interior_mean_force_N:
            raise ValueError('catastrophic load must exceed interior threshold')


class InsertionAssessment:
    def __init__(self, seated_depth_mm, config=None):
        self.config=config or InsertionAssessmentConfig()
        self.seated_depth_mm=float(seated_depth_mm)
        self.reset()

    def reset(self):
        self.inside=False
        self.entry_good=0
        self.force_high=0
        self.load_phase=None
        self.stable=0
        self.depths=deque(maxlen=self.config.stall_samples)
        self.failure_result=None
        self.retry_pending=False
        self.entry_misses=0
        self.retry_exits=0

    def update(self, measurement, *, withdrawing=False):
        c=self.config
        if measurement['force_signal_kind'] != c.force_signal_kind:
            raise ValueError('force measurement convention differs from task contract')
        if self.failure_result is not None:return dict(self.failure_result)
        fields=('insertion_depth_mm','lateral_error_mm','alignment_angle_rad',
                'contact_force_mean_N','step_peak_penetration_mm','control_box_overlap_mm')
        if not all(math.isfinite(float(measurement[k])) for k in fields):
            self.failure_result=dict(contact_phase='invalid',failed=True,failure_reason='nonfinite_measurement',
                        is_success=False,recovery_required=False,stable_samples=0,entry_qualified=False)
            return dict(self.failure_result)
        depth,lateral,angle,force,point,overlap=(float(measurement[k]) for k in fields)
        previous=self.depths[-1] if self.depths else None
        if self.retry_pending and depth < c.retry_release_depth_mm:
            self.retry_pending=False
            self.retry_exits+=1
            self.inside=False
            self.entry_good=0
        if depth < c.entry_start_mm:
            self.inside=False
            self.entry_good=0
        aligned=lateral<c.entry_lateral_mm and angle<c.entry_angle_rad
        if not self.inside and not withdrawing and not self.retry_pending:
            if depth<c.entry_start_mm or not aligned:
                self.entry_good=0
            elif depth<=c.entry_complete_mm:
                self.entry_good+=1
            if depth>=c.entry_complete_mm and self.entry_good>=c.entry_good_samples:
                self.inside=True
        phase='withdrawal' if withdrawing else 'interior' if self.inside else 'entrance'
        load_phase='interior' if self.inside else 'entrance'
        if load_phase!=self.load_phase:
            self.force_high=0
            self.load_phase=load_phase
        mean_limit=c.interior_mean_force_N if self.inside else c.entry_mean_force_N
        point_limit=c.interior_point_limit_mm if self.inside else c.entry_point_limit_mm
        self.force_high=self.force_high+1 if force>mean_limit else 0
        self.depths.append(depth)
        stalled=(len(self.depths)==c.stall_samples and max(self.depths)-min(self.depths)<c.stall_progress_mm)
        contact=bool(measurement.get('step_any_module_contact',False))
        reason=None
        if overlap>c.geometric_overlap_limit_mm:reason='geometric_overlap'
        elif point>point_limit:reason='large_contact_point_penetration'
        elif force>c.catastrophic_mean_force_N:reason='large_mean_contact_load'
        elif not c.recoverable_entry and self.force_high >= (c.interior_force_samples if self.inside else c.entry_force_samples):reason='persistent_contact_load'
        elif not c.recoverable_entry and not withdrawing and not self.inside and depth>c.entry_deadline_mm:reason='entrance_not_qualified'
        elif self.inside and (lateral>.8 or angle>.05):reason='lost_guidance_pose'
        if (c.recoverable_entry and not reason and not withdrawing and not self.inside
                and (depth>=c.entry_complete_mm or (stalled and contact and depth>c.retry_release_depth_mm))
                and not self.retry_pending):
            self.retry_pending=True
            self.entry_misses+=1
        recover=(not withdrawing and not reason and
                 (self.retry_pending or (stalled and contact and depth<self.seated_depth_mm-.1) or force>mean_limit))
        settled=(self.inside and not withdrawing and not self.retry_pending and
                 abs(depth-self.seated_depth_mm)<c.seat_depth_tolerance_mm and
                 lateral<c.seat_lateral_mm and angle<c.seat_angle_rad and
                 bool(measurement.get('step_any_shoulder_contact',False)) and
                 previous is not None and abs(depth-previous)<c.seat_motion_mm)
        self.stable=self.stable+1 if settled and not reason else 0
        result=dict(contact_phase=phase,entry_qualified=self.inside,entry_good_samples=self.entry_good,
            active_mean_force_limit_N=mean_limit,active_point_penetration_limit_mm=point_limit,
            force_high_samples=self.force_high,recovery_required=bool(recover),stalled=bool(stalled),
            is_success=self.stable>=c.seat_samples,stable_samples=self.stable,
            failed=reason is not None,failure_reason=reason,
            legacy_point_guard_would_stop=point>.05,
            legacy_force_guard_would_stop=float(measurement.get('contact_force_N',0.))>10.)
        if c.recoverable_entry:
            result.update(retry_pending=self.retry_pending,entry_misses=self.entry_misses,retry_exits=self.retry_exits)
        if reason:self.failure_result=dict(result)
        return result
