"""Three-axis MuJoCo control of a rigidly held module, in a fixed socket frame."""
import gymnasium as gym
import mujoco
import numpy as np

from .scene import AXES


class LocalInsertionEnv(gym.Env):
    # Coordinates are cross-slide, height, axial travel. At 33 mm travel the tip reaches the mouth.
    goal = np.array([0., 0., .083])
    increment = np.array([.0005, .0005, .001])
    horizon = 130
    dwell = 3
    substeps = 50

    def __init__(self, scene, reward_mode="dense", terminal_timeout=False):
        if reward_mode not in ("dense", "terminal"):
            raise ValueError("invalid insertion reward mode")
        self.reward_mode = reward_mode
        self.terminal_timeout = terminal_timeout or reward_mode == "terminal"
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(name).id for name in AXES]
        self.q = self.model.jnt_qposadr[joints]
        self.v = self.model.jnt_dofadr[joints]
        self.ctrl = [self.model.actuator(name).id for name in (*AXES[:2], "drive")]
        self.pads = [self.model.joint(f"pad_slide_{i}").qposadr[0] for i in range(7)]
        self.action_space = gym.spaces.Box(-1., 1., (3,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (15,), np.float32)
        self.done = True
        self.score_at_deadline = False
        self.retention_m = 0.

    def observation(self):
        error = (self.goal - self.data.qpos[self.q]) / [.002, .002, .05]
        return np.r_[error, self.data.qvel[self.v] / .1,
                     self.data.qpos[self.pads] / .00015, min(self.held, self.dwell) / self.dwell,
                     np.tanh((self.goal[2] - self.data.qpos[self.q[2]]) / .001)].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        q = self.np_random.uniform([-.002, -.002, .001], [.002, .002, .025])
        self.data.qpos[self.q] = q
        self.data.ctrl[self.ctrl] = q
        mujoco.mj_forward(self.model, self.data)
        self.held, self.steps, self.done = 0, 0, False
        self.penetration_failure = False
        self.seated_once = False
        return self.observation(), {"initial_slide_m": q.tolist()}

    def expert(self):
        error = self.goal - self.data.qpos[self.q]
        action = np.clip(error / self.increment, -.95, .95)
        if np.linalg.norm(error[:2]) > .0002:
            action[2] = 0.
        return action.astype(np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("reset required")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("expected three finite normalized commands")
        before = self.data.qpos[self.q].copy()
        self.data.ctrl[self.ctrl] = np.clip(before + action * self.increment,
                                            [-.004, -.004, 0.], [.004, .004, .084])
        penetration = 0.
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            if self.data.ncon:
                penetration = max(penetration, float(-self.data.contact.dist.min()))
        if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):
            raise FloatingPointError("MuJoCo numerical warning or nonfinite state")
        self.steps += 1
        after = self.data.qpos[self.q]
        error = self.goal - after
        lateral = np.linalg.norm(error[:2])
        settled = abs(error[2]) < .00035 and lateral < .00025
        self.held = self.held + 1 if settled else 0
        failed = penetration > .00015
        success = self.held >= self.dwell and not failed
        timeout = self.steps >= self.horizon and not (success or failed)
        term = bool(success or failed or (timeout and self.terminal_timeout))
        trunc = bool(timeout and not self.terminal_timeout)
        if self.score_at_deadline:
            # A seating-at-deadline task: later actions and disturbances may undo an early seat.
            self.penetration_failure |= bool(failed)
            term, trunc = self.steps >= self.horizon, False
            failed = self.penetration_failure
            self.seated_once |= self.held >= self.dwell
            retained = self.held >= self.dwell
            if self.retention_m:
                retained = self.seated_once and error[2] <= self.retention_m and lateral < .00025
            success = term and retained and not failed
            timeout = term and not (success or failed)
        self.done = term or trunc
        reward = float(success)
        if self.reward_mode == "dense":
            # Potential difference uses measured travel and alignment, in mm.
            progress = (abs(self.goal[2] - before[2]) - abs(error[2]) +
                        2 * (np.linalg.norm(before[:2]) - lateral)) * 1000
            reward = progress - .02 + 5 * success - 5 * failed
        return self.observation(), float(reward), term, trunc, {
            "success": bool(success), "failure": "penetration" if failed else "timeout" if timeout else None,
            "depth_mm": float(after[2] * 1000 - 33), "lateral_mm": float(lateral * 1000),
            "penetration_mm": penetration * 1000}
