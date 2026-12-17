"""Identify the real payload (gripper + camera + cables + grasped module) for the controller's tool_dyna.

The controller subtracts the gravity of the configured payload (m0 at p0 in the flange frame)
from the joint torques. What is left in fb_ext_torque at rest, with s = the (unverified) sign
convention of fb_ext_torque and g the gravity vector in BASE, is

    tau = s * J_F^T [ (m - m0) g ;  R_BF (m p - m0 p0) x g ]  +  beta        (beta: joint offsets)

J_F / R_BF: flange Jacobian / rotation (corrected FK, no tool). With the SIGNED gravity
direction u = s * g/|g| known, this is linear in a = |g|(m - m0) and h = |g|(m p - m0 p0):

    tau = J_F^T [ a u ;  (R_BF h) x u ] + beta

u comes from taking the grasped module out at a fixed pose: the torque change is
s * J_F^T [ m_mod g ; (R_BF r) x m_mod g ] with m_mod > 0, so its force part points along u
regardless of s, and its size gives the module mass as a sanity check.
Result: m = m0 + a/|g|, p = (h/|g| + m0 p0) / m, in the flange frame (tool_dyna uses mm).
"""
import numpy as np

GRAVITY = 9.80665


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def gravity_direction(pairs, arm):
    """pairs: [(with_module, without_module)] snapshots at the same pose -> (unit u, module mass kg, details)."""
    forces, masses, details = [], [], []
    for on, off in pairs:
        if np.abs(np.subtract(on['q_deg'], off['q_deg'])).max() > .2:
            raise ValueError('module on/off records are not at the same pose (> 0.2 deg apart)')
        J = arm.jacobian(on['q_deg'])
        dtau = np.subtract(on['ext_torque'], off['ext_torque'])
        w, *_ = np.linalg.lstsq(J.T, dtau, rcond=None)     # wrench at the flange, BASE axes
        forces.append(w[:3])
        details.append(dict(force_n=w[:3].tolist(), moment_nm=w[3:].tolist(),
                            fit_residual_nm=float(np.linalg.norm(J.T @ w - dtau))))
    F = np.mean(forces, axis=0)
    u = F / np.linalg.norm(F)
    spread = max(float(np.degrees(np.arccos(np.clip(f @ u / np.linalg.norm(f), -1, 1)))) for f in forces)
    return u, float(np.linalg.norm(F) / GRAVITY), dict(pairs=details, direction_spread_deg=spread)


def identify_payload(poses, arm, u, m0, p0_m):
    """poses: snapshots {q_deg, ext_torque} (module grasped as in use). -> dict with m, p (flange, m), diagnostics."""
    rows, rhs, dirs = [], [], []
    for pose in poses:
        J = arm.jacobian(pose['q_deg'])
        R = arm.flange(pose['q_deg'])[:3, :3]
        # [a | h | beta]: force part a*u, moment part (R h) x u = -[u]x R h
        A = np.hstack([J[:3].T @ u[:, None], J[3:].T @ (-_skew(u) @ R), np.eye(7)])
        rows.append(A)
        rhs.append(np.asarray(pose['ext_torque'], float))
        dirs.append(R.T @ u)                                # gravity direction seen from the flange
    A, b = np.vstack(rows), np.concatenate(rhs)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    a, h, beta = x[0], x[1:4], x[4:]
    m = m0 + a / GRAVITY
    p = (h / GRAVITY + m0 * np.asarray(p0_m, float)) / m
    residual = b - A @ x
    offsets_only = b - np.tile(np.mean(np.reshape(b, (-1, 7)), axis=0), len(poses))
    D = np.array(dirs)
    span = float(np.degrees(np.max(np.arccos(np.clip(D @ D.T, -1, 1)))))
    sv = np.linalg.svd(D - D.mean(0), compute_uv=False)
    singular = np.linalg.svd(A, compute_uv=False)
    return dict(mass_kg=float(m), com_flange_m=p.tolist(), joint_offset_nm=beta.tolist(),
                rms_after_nm=float(np.sqrt(np.mean(residual ** 2))),
                rms_offsets_only_nm=float(np.sqrt(np.mean(offsets_only ** 2))),
                per_pose_max_nm=np.abs(residual.reshape(-1, 7)).max(1).tolist(),
                gravity_span_deg=span, gravity_spread_2nd_axis=float(sv[1] / max(sv[0], 1e-12)) if len(sv) > 1 else 0.,
                condition=float(singular[0] / max(singular[-1], 1e-300)), poses=len(poses))


def predicted_residual(J, R_BF, u, m, p_m, m0, p0_m, beta=None):
    """Forward model (for tests): joint torque left by configured (m0, p0) when the truth is (m, p)."""
    a = GRAVITY * (m - m0)
    h = GRAVITY * (m * np.asarray(p_m, float) - m0 * np.asarray(p0_m, float))
    tau = J.T @ np.r_[a * u, np.cross(R_BF @ h, u)]
    return tau if beta is None else tau + beta


def refine_direction(poses, arm, u_module, min_residual_n=2., max_angle_deg=30.):
    """Use the payload's own gravity residual for the direction (more precise) and the module only for
    its sign. Falls back to the module direction when the residual is too small or disagrees."""
    from .payload import fit_payload
    fit = fit_payload(poses, arm)
    G = np.asarray(fit['G_base_n'], float)
    size = float(np.linalg.norm(G))
    if size < min_residual_n:
        return u_module, dict(source='module', residual_n=size)
    g = G / size
    if g @ u_module < 0:
        g = -g
    angle = float(np.degrees(np.arccos(np.clip(g @ u_module, -1, 1))))
    if angle > max_angle_deg:
        return u_module, dict(source='module', residual_n=size, angle_to_module_deg=angle,
                              note='residual direction disagrees with the module; kept the module direction')
    return g, dict(source='payload_residual', residual_n=size, angle_to_module_deg=angle)
