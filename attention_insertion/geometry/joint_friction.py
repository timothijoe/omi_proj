"""Joint friction left in fb_ext_torque: direction memory + viscous term.

Observed on the colleague's 2026-11-03 sessions: at rest a joint keeps a torque
that depends on the direction it last moved (static friction stays loaded),
and while moving the controller's own friction compensation leaves a residual.
Per joint j:

    tau_friction_j(t) = h_j * s_j(t) + v_j * qd_j(t)

s_j is the joint's current direction, held while the joint is still: from
position with a small deadband (preferred), or from measured / reference
velocity beyond a threshold. Motion start, stop
and reversal produce short spikes this model does not describe; transition_mask
flags them instead.
"""
import numpy as np

FRICTION_SCHEMA = 'attention-joint-friction-v1'


def direction_series(velocity, threshold, initial=None):
    """(n, 7) held sign of the last |velocity| > threshold; `initial` before any motion (default 0)."""
    velocity = np.asarray(velocity, float)
    out = np.empty_like(velocity)
    current = np.zeros(velocity.shape[1]) if initial is None else np.array(initial, float)
    for i, v in enumerate(velocity):
        moving = np.abs(v) > threshold
        current[moving] = np.sign(v[moving])
        out[i] = current
    return out


class PositionDirection:
    """Joint direction from position: flips once a joint has moved deadband_deg back from its
    last turning point. Unlike a velocity threshold it catches slow or jerky reversals and
    ignores velocity noise at rest (2026-11-04 recording: best at 0.02-0.05 deg)."""

    def __init__(self, deadband_deg=.03, initial=None):
        self.deadband = deadband_deg
        self.current = None if initial is None else np.array(initial, float)
        self.extreme = None

    def step(self, q_deg):
        x = np.asarray(q_deg, float)
        if self.extreme is None:
            self.extreme = x.copy()
            self.current = np.zeros(len(x)) if self.current is None else self.current
        up = (x > self.extreme + self.deadband) & (self.current <= 0)
        down = (x < self.extreme - self.deadband) & (self.current >= 0)
        self.current[up], self.current[down] = 1., -1.
        self.extreme = np.where(self.current > 0, np.maximum(self.extreme, x),
                                np.where(self.current < 0, np.minimum(self.extreme, x), self.extreme))
        self.extreme[up | down] = x[up | down]
        return self.current.copy()


def position_direction_series(q_deg, deadband_deg=.03, initial=None):
    """(n, 7) PositionDirection over a whole recording."""
    tracker = PositionDirection(deadband_deg, initial)
    return np.array([tracker.step(x) for x in np.asarray(q_deg, float)])


def reference_velocity(t_s, reference_deg):
    """deg/s from the receiver's reference joints (piecewise constant; central differences)."""
    return np.gradient(np.asarray(reference_deg, float), np.asarray(t_s, float), axis=0)


def fit_friction(direction, qd, tau, mask=None):
    """Per-joint least squares tau ~ b + h*s + v*qd over `mask` rows; returns dict of 7-vectors."""
    direction, qd, tau = (np.asarray(a, float) for a in (direction, qd, tau))
    mask = np.ones(len(tau), bool) if mask is None else np.asarray(mask, bool)
    b, h, v, rms_before, rms_after = (np.zeros(7) for _ in range(5))
    for j in range(7):
        A = np.c_[np.ones(mask.sum()), direction[mask, j], qd[mask, j]]
        x = np.linalg.lstsq(A, tau[mask, j], rcond=None)[0]
        b[j], h[j], v[j] = x
        rms_before[j] = np.std(tau[mask, j])
        rms_after[j] = np.std(tau[mask, j] - A @ x)
    return dict(offset_nm=b.tolist(), direction_nm=h.tolist(), viscous_nm_per_dps=v.tolist(),
                rms_before_nm=rms_before.tolist(), rms_after_nm=rms_after.tolist(), samples=int(mask.sum()))


def friction_torque(params, direction, qd):
    """Predicted friction torque (n, 7); the fitted offset is left out (a tare handles it)."""
    return (np.asarray(direction, float) * np.asarray(params['direction_nm']) +
            np.asarray(qd, float) * np.asarray(params['viscous_nm_per_dps']))


def transition_mask(t_s, direction, moving, before_s=.1, after_s=.4):
    """True near motion start/stop and direction flips, where the friction model is not trusted."""
    t_s = np.asarray(t_s, float)
    moving = np.asarray(moving, bool)
    change = np.zeros(len(t_s), bool)
    change[1:] = (np.diff(moving.astype(int)) != 0) | np.any(np.diff(direction, axis=0) != 0, axis=1)
    out = np.zeros(len(t_s), bool)
    for i in np.flatnonzero(change):
        out |= (t_s >= t_s[i] - before_s) & (t_s <= t_s[i] + after_s)
    return out


class FrictionCompensator:
    """Streaming friction removal for one feedback message at a time (call in arrival order).

    step() returns the friction torque to subtract and why this sample's force should not
    be trusted: within settle_s after a direction flip or a start/stop (spikes the model
    does not describe), or when the receiver reference and the measured joints are more
    than tracking_limit_deg apart (the impedance spring is then pulling hard, e.g. a
    joint held at its limit on 2026-11-04: 7 deg, 40 Nm).
    """

    def __init__(self, document, settle_s=.4, moving_dps=.3, tracking_limit_deg=1.):
        if document.get('schema') != FRICTION_SCHEMA:
            raise ValueError('unsupported joint-friction schema')
        self.document = document
        self.h = np.asarray(document['direction_nm'], float)
        self.v = np.asarray(document['viscous_nm_per_dps'], float)
        self.direction = PositionDirection(document['deadband_deg'])
        self.settle_ns, self.moving_dps, self.tracking_limit = settle_s * 1e9, moving_dps, tracking_limit_deg
        self.last_s, self.last_moving, self.change_ns = None, None, None

    def step(self, q_deg, qd, t_ns, reference_deg=None):
        s = self.direction.step(q_deg)
        moving = bool(np.abs(qd).max() > self.moving_dps)
        if self.last_s is not None and ((s != self.last_s).any() or moving != self.last_moving):
            self.change_ns = t_ns
        self.last_s, self.last_moving = s, moving
        reasons = []
        if self.change_ns is not None and t_ns - self.change_ns < self.settle_ns:
            reasons.append('motion_transition')
        tracking = None
        if reference_deg is not None:
            tracking = float(np.abs(np.subtract(reference_deg, q_deg)).max())
            if tracking > self.tracking_limit:
                reasons.append('tracking_error')
        return self.h * s + self.v * np.asarray(qd, float), dict(
            direction=s.tolist(), untrusted_reasons=reasons, tracking_error_deg=tracking)


def friction_document(fit, arm, source, note=''):
    """Parameters from friction_analysis (position direction) as a reusable file."""
    return dict(schema=FRICTION_SCHEMA, arm=arm, direction_source='position', deadband_deg=fit['deadband_deg'],
                direction_nm=fit['direction_nm'], viscous_nm_per_dps=fit['viscous_nm_per_dps'],
                fitted_on=source, note=note or 'Valid for the controller joint impedance (K, D) used when recorded.')
