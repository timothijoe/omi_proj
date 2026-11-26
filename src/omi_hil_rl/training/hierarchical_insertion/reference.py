"""Causal System1 references and noisy/delayed observation experiments."""
from dataclasses import asdict, dataclass
from collections import deque
import numpy as np


def pose(position, rotation):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rotation, position
    if not np.isfinite(t).all() or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-4) or np.linalg.det(t[:3,:3]) < .999:
        raise ValueError('invalid rigid pose')
    return t


def exp_rotation(v):
    v = np.asarray(v, float)
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = v / angle
    k = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*(k@k)


def log_rotation(r):
    c = np.clip((np.trace(r)-1)/2, -1., 1.)
    theta = np.arccos(c)
    v = np.array([r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]])
    if theta < 1e-7:
        return v/2
    if np.pi-theta < 1e-5:
        _, vectors = np.linalg.eigh((r+r.T)/2)
        axis = vectors[:,-1]
        if axis@v < 0: axis = -axis
        return axis*theta
    return v*theta/(2*np.sin(theta))


def tcp_pose(info):
    return pose(info['tcp_position'], info['tcp_rotation'])


def socket_pose(info, manifest):
    value = info.get('socket_to_world', manifest['socket_to_world'])
    result = pose(value['position_m'], value['rotation'])
    if 'socket_to_world' not in info and 'socket_pose' in info:
        change=info['socket_pose']
        result[:3,3] += np.array([change['dx_mm'],change['dy_mm'],0.])/1000
        result[:3,:3] = exp_rotation([0.,0.,np.deg2rad(change['yaw_deg'])])@result[:3,:3]
    return result


def relative_vector(current, target):
    local = np.linalg.inv(current)@target
    return np.r_[local[:3,3]/.01, log_rotation(local[:3,:3])/.1]


@dataclass(frozen=True)
class ReferenceConfig:
    mode: str = 'gt'
    points: int = 8
    spacing_mm: float = .5
    update_steps: int = 5
    delay_steps: int = 0
    translation_noise_mm: float = 0.
    rotation_noise_deg: float = 0.
    episode_bias_mm: float = 0.
    episode_bias_deg: float = 0.

    def __post_init__(self):
        if self.mode not in ('gt', 'noisy', 'learned'):
            raise ValueError('unknown System1 mode')
        for key in ('points','update_steps','delay_steps'):
            value = getattr(self,key)
            if type(value) is not int or value < (0 if key=='delay_steps' else 1):
                raise ValueError('invalid '+key)
        if self.points < 2 or self.points > 64: raise ValueError('points must be 2..64')
        for key in ('spacing_mm','translation_noise_mm','rotation_noise_deg','episode_bias_mm','episode_bias_deg'):
            value = getattr(self,key)
            if not np.isfinite(value) or value < 0 or (key=='spacing_mm' and value==0):
                raise ValueError('invalid '+key)
        if self.mode == 'gt' and any((self.translation_noise_mm,self.rotation_noise_deg,self.episode_bias_mm,self.episode_bias_deg)):
            raise ValueError('noise requires noisy or learned mode')


class ReferenceProvider:
    """System1 proposes geometry, never chooses retreat or calls a teacher.

    Learned predictor receives images and measured TCP only, never task truth.
    Delayed predictions are transformed at capture time, not delivery time.
    """
    def __init__(self, manifest, config=ReferenceConfig(), predictor=None):
        self.config, self.predictor = config, predictor
        if (config.mode == 'learned') != (predictor is not None):
            raise ValueError('learned mode requires exactly one predictor')
        nominal = socket_pose({}, manifest)
        self.local_entry = np.linalg.inv(nominal)@pose(manifest['preinsert_tcp_position'], manifest['goal_tcp_rotation'])
        self.local_goal = np.linalg.inv(nominal)@pose(manifest['seated_tcp_position'], manifest['goal_tcp_rotation'])
        self.manifest = manifest

    def reset(self, seed):
        self.rng = np.random.default_rng(int(seed)^0x5100)
        self.bias_p = self.rng.normal(0,self.config.episode_bias_mm/1000,3)
        self.bias_r = self.rng.normal(0,np.deg2rad(self.config.episode_bias_deg),3)
        self.queue, self.active, self.version = deque(), None, 0

    def observe(self, step, images, info):
        cfg = self.config
        if step % cfg.update_steps == 0:
            current = tcp_pose(info)
            if cfg.mode == 'learned':
                estimate = self.predictor(images, current)
            else:
                estimate = socket_pose(info,self.manifest).copy()
            estimate = pose(estimate[:3,3],estimate[:3,:3])
            estimate[:3,3] += self.bias_p + self.rng.normal(0,cfg.translation_noise_mm/1000,3)
            estimate[:3,:3] = exp_rotation(self.bias_r+self.rng.normal(0,np.deg2rad(cfg.rotation_noise_deg),3))@estimate[:3,:3]
            self.version += 1
            self.queue.append(dict(version=self.version, capture_step=step, ready_step=step+cfg.delay_steps,
                start=current, entry=estimate@self.local_entry, goal=estimate@self.local_goal))
        while self.queue and self.queue[0]['ready_step'] <= step:
            self.active = self.queue.popleft()
        return self.active

    def features(self, current, step):
        cfg, plan = self.config, self.active
        if plan is None:
            return np.zeros(cfg.points*6+9, np.float32)
        entry, goal, start = plan['entry'], plan['goal'], plan['start']
        axis = goal[:3,3]-entry[:3,3]
        length = np.linalg.norm(axis)
        if length < 1e-8: raise ValueError('empty insertion path')
        axis /= length
        progress = (current[:3,3]-entry[:3,3])@axis
        # Before the entry plane, preview a smooth approach. Within the channel,
        # project on the insertion axis. Reversing is allowed: no monotone index.
        if progress < 0:
            segment = entry[:3,3]-start[:3,3]
            distance = np.linalg.norm(segment)
            fraction = np.clip((current[:3,3]-start[:3,3])@segment/max(distance**2,1e-12),0,1)
            points=[]
            turn=log_rotation(start[:3,:3].T@entry[:3,:3])
            for i in range(cfg.points):
                f=np.clip(fraction+(i+1)*cfg.spacing_mm/1000/max(distance,1e-9),0,1)
                smooth=f*f*(3-2*f)
                points.append(pose(start[:3,3]+f*segment,start[:3,:3]@exp_rotation(smooth*turn)))
        else:
            points=[pose(entry[:3,3]+axis*np.clip(progress+(i+1)*cfg.spacing_mm/1000,0,length),goal[:3,:3]) for i in range(cfg.points)]
        return np.r_[np.concatenate([relative_vector(current,p) for p in points]),
            relative_vector(current,goal),progress/length,(step-plan['capture_step'])*.1,1.].astype(np.float32)

    def goal_features(self, current, step):
        """Common target/progress context, without constructing any waypoints."""
        plan=self.active
        if plan is None:return np.zeros(9,np.float32)
        axis=plan['goal'][:3,3]-plan['entry'][:3,3];length=np.linalg.norm(axis)
        if length<1e-8:raise ValueError('empty insertion path')
        axis/=length
        progress=(current[:3,3]-plan['entry'][:3,3])@axis
        return np.r_[relative_vector(current,plan['goal']),progress/length,
                     (step-plan['capture_step'])*.1,1.].astype(np.float32)

    def audit(self, step):
        p=self.active
        return dict(mode=self.config.mode, plan_version=p['version'] if p else None,
            capture_step=p['capture_step'] if p else None, age_steps=step-p['capture_step'] if p else None,
            valid=p is not None, retreat_owner='system0')
