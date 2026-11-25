"""Versioned reward experiment; physics, observations and success stay unchanged."""
from dataclasses import dataclass
import numpy as np

from omi_shapeforge.sim.contact_env import ContactInsertionEnv
from .shapeforge_config import ShapeForgeConfig


def potential_reward(before, after, *, terminated, success, gamma=.995):
    terminal = 1. if success else -1. if terminated else 0.
    return terminal + gamma * (0. if terminated else after) - before - .001


@dataclass(frozen=True)
class StudyConfig:
    base: ShapeForgeConfig
    gamma: float = .995

    def replay_contract(self):
        c=self.base.replay_contract()
        c.update(reward_contract='shapeforge-contact-terminal-potential-xyz-angle-v2',
                 reward_discount=self.gamma, reward_potential='-10 * tcp_distance_m - 0.5 * module_angle_rad',
                 accepted_action_sources=['policy','scripted_intervention'],
                 intervention_source='privileged rule takeover during training only; no human labels')
        return c


class StudyEnv(ContactInsertionEnv):
    def __init__(self, config):
        self.study=config
        super().__init__(config.base.scene_dir,max_steps=config.base.max_steps)

    def potential(self):
        # Never included in the padded policy observation.
        return -10*float(np.linalg.norm(self._error()[:3])) - .5*self.measurements()['alignment_angle_rad']

    def step(self,action):
        before=self.potential()
        obs,old,terminated,truncated,info=super().step(action)
        after=self.potential()
        # Failure has priority if success geometry and a penetration failure
        # happen on the same control sample.
        success=bool(info['is_success'] and info['failure'] is None)
        reward=potential_reward(before,after,terminated=terminated,success=success,gamma=self.study.gamma)
        info.update(is_success=success,reward_terms=dict(old_reward=old,potential_before=before,
                    potential_after=after,discount=self.study.gamma,terminal_component=1 if success else -1 if terminated else 0))
        return obs,float(reward),terminated,truncated,info
