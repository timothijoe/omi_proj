"""Versioned, hardware-independent observation/action/learning contract."""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path

STATE_FIELDS = (
    ('wrench_a',6,'N,Nm'), ('twist_a',6,'m/s,rad/s'),
    ('tracking_error_a',6,'m,rad'), ('start_error_a',6,'m,rad'),
    ('socket_error_a',6,'m,rad'), ('q',7,'rad'), ('qd',7,'rad/s'),
    ('gravity_a',3,'m/s2'), ('previous_action_a',6,'m,rad'),
    ('gripper_aperture',1,'m'), ('gripper_effort',1,'SDK units'),
    ('contact_score',1,'unitless'), ('force_trusted',1,'boolean'),
)
STATE_DIM = sum(x[1] for x in STATE_FIELDS)
SCHEMA = 'omi-a-insertion-v1'

@dataclass(frozen=True)
class Config:
    schema: str = SCHEMA
    hz: int = 10
    episode_seconds: float = 30.
    image_size: int = 128
    history: int = 10
    state_hz: int = 20
    state_dim: int = STATE_DIM
    tactile_channels: int = 5
    tactile_hw: tuple = (16,24)
    # Encoding support includes TCP rotation's translation at the offset A point.
    # Human mouse speed is configured separately; this does not limit its input.
    action_translation_m: float = .003
    action_rotation_rad: float = math.pi/360
    feature_dim: int = 256
    critics: int = 4
    hidden_dim: int = 256
    gamma: float = .995
    tau: float = .005
    learning_rate: float = 3e-4
    batch_size: int = 128
    demo_fraction: float = .5
    updates_per_transition: int = 4
    actor_update_every: int = 2
    actor_warmup_updates: int = 0
    actor_learning_rate_scale: float = 1.
    actor_log_std_max: float = 0.
    bc_regularization: float = .1
    encoder_bc_regularization: float = 0.
    policy_reference_coefficient: float = 0.
    freeze_encoder: bool = False
    initial_alpha: float = .01
    max_replay_transitions: int = 100000
    success_reward: float = 10.
    failure_reward: float = -1.
    time_cost_per_second: float = .01
    contact_bonus: float = 0.   # enable only after on-site label validation
    contact_confirm_steps: int = 3
    force_cost: float = 0.      # threshold/weight chosen from new demonstrations
    force_threshold_n: float = 20. # inactive unless force_cost>0; not a protection limit
    training_ready: bool = False # live timing/force/grasp workflow not yet validated
    a_frame_definition: str = 'front_metal_upper_midpoint_v1'
    force_processing: str = 'joint_residual_friction_tare_v1'

    @classmethod
    def from_file(cls,path):
        data=json.loads(Path(path).read_text())
        if data.get('schema')!='omi-a-insertion-config-file-v1':raise ValueError('unsupported config file')
        return cls(**data['config'])

    def __post_init__(self):
        if self.schema!=SCHEMA or self.state_dim!=STATE_DIM:
            raise ValueError('unsupported observation contract')
        if self.force_processing!='joint_residual_friction_tare_v1':raise ValueError('unsupported force processing contract')
        if self.a_frame_definition not in ('front_metal_upper_midpoint_v1','legacy_insertion_center_v1'):
            raise ValueError('unsupported A origin definition')
        for name in ['hz','state_hz','image_size','history','tactile_channels','feature_dim','critics','hidden_dim','batch_size','updates_per_transition','actor_update_every','max_replay_transitions','contact_confirm_steps']:
            if type(getattr(self,name)) is not int or getattr(self,name)<1:raise ValueError(name)
        if self.critics<2:raise ValueError('at least two independent critics required')
        if type(self.freeze_encoder) is not bool:raise ValueError('freeze_encoder must be boolean')
        if type(self.actor_warmup_updates) is not int or self.actor_warmup_updates<0:raise ValueError('actor_warmup_updates')
        if isinstance(self.actor_log_std_max,bool) or not math.isfinite(self.actor_log_std_max) or not -5<=self.actor_log_std_max<=0:raise ValueError('actor_log_std_max')
        if self.tactile_channels!=5 or tuple(self.tactile_hw)!=(16,24):raise ValueError('unsupported v1 tactile layout')
        # JSON writes tuples as lists; normalize before strict checkpoint/config
        # comparisons without changing the JSON observation-contract digest.
        object.__setattr__(self,'tactile_hw',tuple(self.tactile_hw))
        for name in ['episode_seconds','action_translation_m','action_rotation_rad','learning_rate','actor_learning_rate_scale','initial_alpha','force_threshold_n']:
            x=getattr(self,name)
            if not math.isfinite(x) or x<=0:raise ValueError(name)
        if not 0<self.gamma<1 or not 0<self.tau<=1 or not 0<=self.demo_fraction<=1:raise ValueError('invalid learning ratios')
        for name in ['bc_regularization','encoder_bc_regularization','policy_reference_coefficient','time_cost_per_second','contact_bonus','force_cost']:
            if isinstance(getattr(self,name),bool) or not math.isfinite(getattr(self,name)) or getattr(self,name)<0:raise ValueError(name)

    def document(self):
        return dict(asdict(self),camera_order=['wrist','head_left','head_right'],
                    rgb='uint8 [3,3,H,W], RGB; rectified/undistorted; no overlays',
                    tactile='float32 [2,5,16,24]: deformation_x/y,shear_x/y,depth; SDK local units',
                    action_frame='A_reference; SE3 increment per policy period',
                    action_units='metres,rotation-vector radians; per-axis limits',
                    state_fields=[dict(name=n,dimensions=d,unit=u) for n,d,u in STATE_FIELDS])

    @property
    def fingerprint(self):
        doc=self.document()
        keys=['schema','hz','state_hz','episode_seconds','image_size','history','state_dim','tactile_channels','tactile_hw','action_translation_m','action_rotation_rad','camera_order','rgb','tactile','action_frame','action_units','state_fields','a_frame_definition','force_processing']
        return hashlib.sha256(json.dumps({k:doc[k] for k in keys},sort_keys=True).encode()).hexdigest()
