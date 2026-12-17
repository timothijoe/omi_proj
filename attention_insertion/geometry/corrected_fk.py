"""Calibrated software FK for one arm, from the colleague's marvin_stereo package.

The SDK's own FK is the nominal MDH model (checked on 2026-11-03: SDK FK equals
marvin_stereo's nominal FK to 1e-6 mm), so SDK BASE == '<arm>_arm_mdh_parent',
the same frame StereoRobot.predict() returns. The corrected model differs from
it by ~5-10 mm / ~1 deg at the module head; use it for every absolute pose.

Joint inputs are raw SDK degrees; the joint offsets are already folded into the
corrected MDH, so never add them again.
"""
import numpy as np

from .se3 import as_transform, sdk_xyzabc_to_transform, so3_log

DEFAULT_TOOL_XYZABC = [5.0, 0.0, 200.0, -180.0, -90.0, 0.0]
POSE_MODEL = 'marvin_stereo_corrected_fk'


class CorrectedArm:
    """Flange/TCP pose and TCP Jacobian of one arm, metres, SDK BASE axes."""

    def __init__(self, arm='left', tool_xyzabc=DEFAULT_TOOL_XYZABC, model=None):
        if arm not in ('left', 'right'):
            raise ValueError("arm must be 'left' or 'right'")
        bundled_model = model is None
        if model is None:
            try:
                from marvin_stereo import StereoRobot
            except ImportError as error:
                raise ImportError('install marvin_pro2_vision with pip --no-deps') from error
            model = StereoRobot()
        self.model, self.arm = model, arm
        self.tool_xyzabc = [float(v) for v in tool_xyzabc]
        self.T_F_E = sdk_xyzabc_to_transform(self.tool_xyzabc)
        self.bundle_id = getattr(model, 'bundle_id', None)
        # Only the standard, validated marvin_stereo FK uses this MDH convention.
        # Injected models retain their own tcp() central differences.
        self._mdh = None
        if bundled_model and arm in model.fk_correction:
            rows = np.asarray(model.fk_correction[arm]['corrected_mdh_mm_deg'])
            a, alpha, d, theta = rows.T
            self._mdh = (a / 1000., np.cos(np.radians(alpha)), np.sin(np.radians(alpha)), d, theta)

    def flange(self, q_deg):
        return as_transform(self.model.fk(list(map(float, q_deg)), arm=self.arm, units='m')['T'])

    def tcp(self, q_deg):
        return self.flange(q_deg) @ self.T_F_E

    def jacobian(self, q_deg, step_rad=1e-6):
        """6x7 central-difference Jacobian at the TCP: rows [v m/rad; w rad/rad], BASE axes.

        Same layout as the SDK Jacobian, so J @ radians(qd) is the TCP twist and
        J^T w = tau maps a TCP wrench (BASE axes) to joint torques.
        """
        q = np.asarray(q_deg, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('expected seven finite joint angles in degrees')
        offsets = np.eye(7) * np.degrees(step_rad)
        plus = q + offsets
        minus = q - offsets
        if self._mdh is None:
            pairs = zip(map(self.tcp, plus), map(self.tcp, minus))
        else:
            # Evaluate the same 14 TCP poses together. The seventh joint is
            # followed by a fixed flange row, then the configured TCP offset.
            a, ca, sa, d, theta = self._mdh
            angles = np.radians(np.pad(np.vstack((plus, minus)), ((0, 0), (0, 1))) + theta)
            ct, st = np.cos(angles), np.sin(angles)
            links = np.zeros((14, 8, 4, 4))
            links[:, :, 0, 0] = ct
            links[:, :, 0, 1] = -st
            links[:, :, 0, 3] = a
            links[:, :, 1, 0] = ca * st
            links[:, :, 1, 1] = ca * ct
            links[:, :, 1, 2] = -sa
            links[:, :, 1, 3] = -d * sa / 1000.
            links[:, :, 2, 0] = sa * st
            links[:, :, 2, 1] = sa * ct
            links[:, :, 2, 2] = ca
            links[:, :, 2, 3] = d * ca / 1000.
            links[:, :, 3, 3] = 1.
            poses = links[:, 0]
            for i in range(1, 8):
                poses = poses @ links[:, i]
            poses = poses @ self.T_F_E
            pairs = zip(poses[:7], poses[7:])
        J = np.empty((6, 7))
        for j, (Tp, Tm) in enumerate(pairs):
            J[:3, j] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * step_rad)
            J[3:, j] = so3_log(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * step_rad)
        return J


def wrench_from_joint_torque(jacobian, joint_torque, cond_limit=1e6):
    """Least-squares J^T w = tau -> TCP wrench [F N, T N·m] in BASE axes.

    Same rule as the receiver's estimate: reject (None) when the row-normalised
    Jacobian condition number exceeds cond_limit; never return zeros instead.
    """
    J = np.asarray(jacobian, dtype=float)
    tau = np.asarray(joint_torque, dtype=float)
    if J.shape != (6, 7) or tau.shape != (7,):
        return None, dict(reason='bad_shape')
    if not (np.isfinite(J).all() and np.isfinite(tau).all()):
        return None, dict(reason='nonfinite_input')
    norms = np.linalg.norm(J, axis=1)
    if np.any(norms == 0):
        return None, dict(reason='zero_jacobian_row')
    cond = float(np.linalg.cond(J / norms[:, None]))
    wrench, *_ = np.linalg.lstsq(J.T, tau, rcond=None)
    details = dict(jacobian_cond=cond, fit_residual_nm=float(np.linalg.norm(J.T @ wrench - tau)))
    if not np.isfinite(cond) or cond > cond_limit:
        return None, dict(details, reason='ill_conditioned_jacobian')
    if not np.isfinite(wrench).all():
        return None, dict(details, reason='nonfinite_wrench')
    return wrench, dict(details, reason='ok')
