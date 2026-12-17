"""Optional tip-pivot angular servos and reset distribution for the local flow fixture."""
from pathlib import Path
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from .environment import LocalInsertionEnv

ANGLE_JOINTS = ("tip_rx", "tip_ry", "tip_rz")
ANGULAR_STEP = np.radians(.75)


def add_tip_servos(scene, tip_y):
    tree = ET.parse(scene)
    module = tree.find(".//body[@name='sim_module']")
    pivot = f"0 {tip_y:.17g} 0"
    for name, axis in zip(ANGLE_JOINTS, ("1 0 0", "0 1 0", "0 0 1")):
        ET.SubElement(module, "joint", name=name, type="hinge", pos=pivot,
                      axis=axis, range="-.18 .18", damping=".003")
        ET.SubElement(tree.find("actuator"), "position", name=name, joint=name,
                      kp="2", kv=".015", forcerange="-.12 .12")
    ET.SubElement(module, "site", name="test_tip", pos=pivot, size=".0001")
    tree.write(scene, encoding="utf-8", xml_declaration=True)


class PoseInsertionEnv(gym.Env):
    def __init__(self, scene, angle_deg, lateral_mm, reward_mode="dense", terminal_timeout=False):
        if not 0 < angle_deg <= 10 or not 0 < lateral_mm <= 4:
            raise ValueError("angle must be in (0,10] degrees and lateral range in (0,4] mm")
        self.base = LocalInsertionEnv(scene, reward_mode, terminal_timeout)
        self.angle_deg, self.lateral_mm = angle_deg, lateral_mm
        model = self.base.model
        self.qids = [model.joint(n).qposadr[0] for n in ANGLE_JOINTS]
        self.vids = [model.joint(n).dofadr[0] for n in ANGLE_JOINTS]
        self.aids = [model.actuator(n).id for n in ANGLE_JOINTS]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (21,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (6,), np.float32)

    @property
    def steps(self):
        return self.base.steps

    def observation(self):
        data = self.base.data
        return np.r_[self.base.observation(), data.qpos[self.qids] / np.radians(2.),
                     data.qvel[self.vids] / np.radians(50.)].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        _, info = self.base.reset(seed=seed)
        data = self.base.data
        q = np.array(info["initial_slide_m"])
        q[:2] *= self.lateral_mm / 2.
        data.qpos[self.base.q] = q
        data.ctrl[self.base.ctrl] = q
        angle_rng = np.random.default_rng([seed, 1749]) if seed is not None else self.np_random
        angles = angle_rng.uniform(-1., 1., 3) * self.angle_deg
        data.qpos[self.qids] = np.radians(angles)
        data.ctrl[self.aids] = np.radians(angles)
        mujoco.mj_forward(self.base.model, data)
        if data.ncon and data.contact.dist.min() < -1e-8:
            raise ValueError("initial pose intersects the socket")
        return self.observation(), dict(initial_slide_m=q.tolist(), initial_xyz_deg=angles.tolist())

    def expert(self):
        rotation = self.base.data.qpos[self.qids]
        translation = self.base.expert()
        if np.linalg.norm(rotation) > np.radians(.12):
            translation[2] = 0.
        return np.r_[translation, np.clip(-rotation / ANGULAR_STEP, -1., 1.)].astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if self.base.done or not self.action_space.contains(action):
            raise ValueError("active episode and six finite normalized commands required")
        data = self.base.data
        data.ctrl[self.aids] = np.clip(data.qpos[self.qids] + ANGULAR_STEP * action[3:], -.18, .18)
        _, reward, term, trunc, info = self.base.step(action[:3])
        if term or trunc:
            mujoco.mj_forward(self.base.model, data)
            cosine = (data.site("test_tip").xmat.reshape(3, 3).trace() - 1) / 2
            info["final_angle_deg"] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        return self.observation(), reward, term, trunc, info


def run_environment(scene: Path, config):
    reward = config.get("reward_mode", "dense")
    terminal_timeout = config.get("terminal_timeout", False)
    if config.get("angle_deg", 0):
        env = PoseInsertionEnv(scene, config["angle_deg"], config["lateral_mm"], reward, terminal_timeout)
        if config.get("five_waypoints", False):
            from .waypoints import WaypointInsertionEnv
            return WaypointInsertionEnv(env)
        return env
    if config.get("five_waypoints", False):
        raise ValueError("five-waypoint control requires the six-axis fixture")
    return LocalInsertionEnv(scene, reward, terminal_timeout)
