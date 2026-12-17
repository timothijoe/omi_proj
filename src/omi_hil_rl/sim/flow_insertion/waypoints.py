"""Five poses per policy call, with receding-horizon execution in the six-axis fixture."""
import gymnasium as gym
import numpy as np

from .pose import ANGULAR_STEP

SERVO_TICKS = 10
WAYPOINTS = 5
SERVO_DT = .01
DECISION_DT = SERVO_TICKS * SERVO_DT
OFFSETS = np.arange(1, WAYPOINTS + 1) * SERVO_TICKS
COLUMNS = ("cross_mm", "height_mm", "insertion_depth_mm", "rx_deg", "ry_deg", "rz_deg")
# x/z and angles are absolute fixture coordinates; depth is encoded as each segment's advance.
SCALE = np.array([4., 4., 10., 10., 10., 10.])


def fixture_pose(obs):
    """Tip deviations from the nominal insertion line; intrinsic XYZ joint angles."""
    obs = np.asarray(obs, dtype=np.float64)
    return np.concatenate((-2 * obs[..., :2], 50 - 50 * obs[..., 2:3], 2 * obs[..., 15:18]), axis=-1)


def encode_plan(start, poses):
    encoded = np.array(poses, dtype=np.float64, copy=True)
    encoded[..., 2] = np.diff(encoded[..., 2], axis=-1, prepend=np.asarray(start)[..., 2:3])
    return (encoded / SCALE).astype(np.float32)


def decode_plan(start, flat_action):
    plan = np.asarray(flat_action).reshape(WAYPOINTS, 6) * SCALE
    plan[:, 2] = start[2] + np.cumsum(plan[:, 2])
    return plan


def demonstration_windows(data, episodes):
    """Use actual recorded states at +10..+50 ticks; hold the final pose after completion."""
    observations, plans = [], []
    cursor = 0
    for ep in episodes:
        end = cursor + ep["steps"]
        obs = data["obs"][cursor:end]
        nxt = data["next_obs"][cursor:end]
        ends = data["terminated"][cursor:end].ravel()
        if (not ep["success"] or len(obs) != ep["steps"] or not len(obs) or
                not ends[-1] or np.any(ends[:-1]) or not np.array_equal(obs[1:], nxt[:-1])):
            raise ValueError("incomplete or discontinuous demonstration")
        poses = fixture_pose(np.concatenate((obs[:1], nxt)))
        indices = np.arange(len(obs))[:, None] + OFFSETS
        targets = poses[np.minimum(indices, len(obs))]
        normalized = encode_plan(poses[:-1], targets)
        if np.max(np.abs(normalized)) > 1 or not np.isfinite(normalized).all():
            raise ValueError("waypoints exceed the prediction contract")
        observations.append(obs)
        plans.append(normalized.reshape(len(obs), -1))
        cursor = end
    if cursor != len(data["obs"]):
        raise ValueError("unused demonstration rows")
    return np.concatenate(observations), np.concatenate(plans)


class WaypointInsertionEnv(gym.Wrapper):
    """Track the first waypoint for 100 ms, or until terminal. No policy calls in the servo loop."""
    def __init__(self, env):
        super().__init__(env)
        actual_dt = env.base.substeps * env.base.model.opt.timestep
        if not np.isclose(actual_dt, SERVO_DT):
            raise ValueError("expected 10 ms fixture servo ticks")
        self.action_space = gym.spaces.Box(-1., 1., (WAYPOINTS * 6,), np.float32)
        self.servo_scale = np.r_[env.base.increment * 1000, np.full(3, np.degrees(ANGULAR_STEP))]
        self.steps = 0

    def reset(self, **kwargs):
        self.steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if self.env.base.done or not self.action_space.contains(action):
            raise ValueError("active episode and 30 normalized waypoint coordinates required")
        start = fixture_pose(self.env.observation())
        plan = decode_plan(start, action)
        actual = start
        elapsed = self.env.steps
        samples = []
        total = peak = 0.
        for i in range(1, SERVO_TICKS + 1):
            target = start + (plan[0] - start) * (i / SERVO_TICKS)
            command = np.clip((target - actual) / self.servo_scale, -1., 1.)
            obs, reward, terminated, truncated, info = self.env.step(command)
            actual = fixture_pose(obs)
            samples.append(actual.tolist())
            total += reward
            peak = max(peak, info["penetration_mm"])
            if terminated or truncated:
                break
        self.steps += 1
        info.update(penetration_mm=peak, decision_start_s=elapsed * SERVO_DT,
                    servo_ticks=len(samples), start_pose=start.tolist(),
                    planned_poses=plan.tolist(), measured_poses=samples)
        return obs, total, terminated, truncated, info
