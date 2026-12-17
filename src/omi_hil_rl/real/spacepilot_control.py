"""SpacePilot velocity mapping and enable gate; no device/ROS side effects."""
from dataclasses import dataclass
import math

import numpy as np

from omi_hil_rl.hardware.spacepilot_pose import filtered, select_axes

DEFAULT_ENABLE_BUTTON = 19  # User-reported physical key 3 on current device setup.


class MotionSchedule:
    """Immediate zero/nonzero edges, otherwise wall-clock cadence without catch-up."""
    def __init__(self, rate=10.):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Positive finite command rate required')
        self.period = 1. / rate
        self.reset()

    def reset(self):
        self.moving = False
        self.next_command = 0.

    def due(self, now, action):
        return now >= self.next_command or bool(np.any(action)) != self.moving

    def sent(self, now, action):
        self.moving = bool(np.any(action))
        self.next_command = now + self.period


@dataclass
class SpacePilotMapping:
    rate: float = 10.0
    speed_mm_s: float = 10.0
    rotation_deg_s: float = 10.0
    scale: float = 1.0
    translation_scale: float = 1.0
    rotation_scale: float = 1.0
    deadzone: float = 18.0
    mode: str = 'all'
    dominant: bool = False
    signs: tuple = (1, 1, 1, 1, 1, 1)

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.rate, self.speed_mm_s, self.rotation_deg_s)):
            raise ValueError('Rate and speeds must be finite and positive')
        if not all(math.isfinite(v) and v >= 0 for v in
                   (self.scale, self.translation_scale, self.rotation_scale)):
            raise ValueError('Scales must be finite and nonnegative')
        if not math.isfinite(self.deadzone) or not 0 <= self.deadzone < 350:
            raise ValueError('Deadzone must be in [0, 350)')
        if self.mode not in ('translation', 'rotation', 'all'):
            raise ValueError('Unknown motion mode')
        if len(self.signs) != 6 or any(v not in (-1, 1) for v in self.signs):
            raise ValueError('Six signs, each -1 or 1, required')
        if not all(math.isfinite(v) for v in (self.linear_speed, self.angular_speed)):
            raise ValueError('Scaled speed overflow')
        self.axis = None

    @property
    def linear_speed(self):
        return self.speed_mm_s * self.scale * self.translation_scale / 1000.0

    @property
    def angular_speed(self):
        return math.radians(self.rotation_deg_s) * self.scale * self.rotation_scale

    def reset(self):
        self.axis = None

    def action(self, raw):
        """raw is already map_motion output: X-forward/Y-left/Z-up, not pose."""
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            raise ValueError('Expected six finite SpacePilot axes')
        values = [filtered(v, self.deadzone) * sign for v, sign in zip(raw, self.signs)]
        # Disabled groups must not win dominant-axis selection.
        if self.linear_speed == 0:
            values[:3] = [0.] * 3
        if self.angular_speed == 0:
            values[3:] = [0.] * 3
        values, self.axis = select_axes(values, self.mode, self.dominant, self.axis)
        action = np.asarray(values)
        for part, speed in ((action[:3], self.linear_speed),
                            (action[3:], self.angular_speed)):
            part *= speed / self.rate / max(1., np.linalg.norm(part))
        return action


class EnableGate:
    """A fresh press is required after device reset or control-loop stall."""
    def __init__(self, button=DEFAULT_ENABLE_BUTTON, mode='hold'):
        if button < 0 or mode not in ('hold', 'toggle'):
            raise ValueError('Invalid enable button/mode')
        self.button, self.mode = button, mode
        self.reset()

    def reset(self):
        self.motion_inhibited = False
        self.last_nonzero_axes = None
        self.axes_since = None
        self.held = False
        self.enabled = False

    def on_button(self, number, pressed):
        if number != self.button:
            return
        if not pressed:
            self.motion_inhibited = False
            self.last_nonzero_axes = None
            self.axes_since = None
        if self.mode == 'hold':
            self.enabled = bool(pressed)
        elif pressed and not self.held:
            self.enabled = not self.enabled
        self.held = bool(pressed)


def selected_action(driver, gate, mapping, now):
    if not driver.connected or not driver.name:
        gate.reset()
        mode = 'disconnected'
    elif not gate.enabled:
        mode = 'idle'
    elif gate.motion_inhibited:
        mode = 'release_required'
    elif not 0 <= now - driver.last_motion <= .15:
        # Keep manual ownership while suppressing motion until the enable is released.
        if getattr(driver, 'hold_motion', False) and gate.last_nonzero_axes is not None:
            gate.motion_inhibited = True
        mode = 'stale'
    else:
        action = mapping.action(driver.raw)
        if getattr(driver, 'hold_motion', False) and np.any(action):
            axes = tuple(driver.raw)
            if axes != gate.last_nonzero_axes:
                gate.last_nonzero_axes = axes
                gate.axes_since = now
            # Also bound identical nonzero samples retransmitted with fresh timestamps.
            if now - gate.axes_since >= .5:
                gate.motion_inhibited = True
                mapping.reset()
                return 'release_required', np.zeros(6)
        else:
            gate.last_nonzero_axes = None
        return 'human', action
    mapping.reset()
    return mode, np.zeros(6)
