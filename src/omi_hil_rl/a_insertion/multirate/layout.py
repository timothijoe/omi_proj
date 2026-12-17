"""Shared native feedback packing for archive export and observer-side shadows."""
from bisect import bisect_left

import numpy as np

from . import PERIOD_NS, STATE_DIM

PITCH_INPUT = 'measured_A_elevation_5deg_delta_500ms_v1'


def pitch_features(pitch_deg, anchors):
    """Batch counterpart to the streaming five-tick pitch history."""
    angles = np.asarray(pitch_deg, dtype=float)
    stamps = np.asarray(anchors, dtype=np.int64)
    if angles.ndim != 1 or angles.shape != stamps.shape or not np.isfinite(angles).all() or (np.abs(angles)>90).any():
        raise ValueError('invalid measured A-axis elevation series')
    result = np.zeros((len(angles), 2), np.float32)
    result[:, 0] = angles / 5.
    for i in range(5, len(angles)):
        gaps = np.diff(stamps[i-5:i+1])
        if stamps[i]-stamps[i-5] == 500_000_000 and np.all(np.abs(gaps-100_000_000)<=50_000_000):
            result[i, 1] = angles[i] - angles[i-5]
    return result


FIELDS = (
    ('wrench_a', slice(0,6)),
    ('twist_a', slice(6,12)),
    ('tracking_error_a', slice(12,18)),
    ('previous_action_a', slice(18,24)),
    ('force_trusted', slice(24,25)),
)


def native_vector(fields, wrench_valid=True):
    values = np.zeros(STATE_DIM, np.float32)
    mask = np.zeros(STATE_DIM, bool)
    for name, columns in FIELDS:
        if name in fields and (name != 'wrench_a' or wrench_valid):
            values[columns] = fields[name]
            mask[columns] = True
    if not np.isfinite(values).all():
        raise ValueError('non-finite feedback')
    return values, mask


def window_slot(stamp, received, anchors, slots, lag):
    """Assign original samples to (anchor - 100ms, anchor], using real arrival time."""
    i = bisect_left(anchors, stamp)
    if i == len(anchors) or received > anchors[i] + lag:
        return None
    offset = stamp - (anchors[i] - PERIOD_NS)
    if not 0 < offset <= PERIOD_NS:
        return None
    return i, (offset * slots - 1) // PERIOD_NS


def average_present(total, count):
    # Tactile counts are per channel and broadcast over spatial positions.
    divisor = count.reshape(count.shape + (1,) * (total.ndim - count.ndim))
    return np.divide(total, np.maximum(divisor, 1), out=total)


class WrenchCoverage:
    """Which wrench values are reproducible after starting with only a recorded direction?

    A latched friction sign at rest depends on the unknown last turning point.
    Bound the possible extreme at the first audited frame by the deadband.
    When both trajectories yield the same sign the correction is determined.
    """
    def __init__(self, audit, friction):
        from attention_insertion.geometry.joint_friction import PositionDirection
        self.start = audit['feedback_ns']
        self.bounds = []
        if friction is None:
            return
        sign = np.asarray(audit['force_quality']['direction'])
        q = np.asarray(audit['q_deg'])
        deadband = friction.direction.deadband
        for extreme in (q - deadband * (sign <= 0), q + deadband * (sign >= 0)):
            bound = PositionDirection(deadband, sign.copy())
            bound.extreme = extreme
            self.bounds.append(bound)

    def update(self, stamp, q):
        if stamp < self.start:
            return False
        if not self.bounds:
            return True
        low, high = self.bounds
        return np.array_equal(low.step(q), high.step(q))
