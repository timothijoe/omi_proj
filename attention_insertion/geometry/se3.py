"""Minimal SE(3) helpers; 4x4 homogeneous matrices, metres unless named otherwise."""
import numpy as np

# Precompute the bounds of the two fixed-target allclose checks used for poses.
_BOTTOM_ROW = np.array([0., 0., 0., 1.])
_IDENTITY_3 = np.eye(3)
_BOTTOM_TOLERANCE = 1e-9 + 1e-5 * _BOTTOM_ROW
_ORTHOGONALITY_TOLERANCE = 1e-6 + 1e-5 * _IDENTITY_3


def as_transform(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('expected a finite 4x4 transform')
    if not (np.abs(T[3] - _BOTTOM_ROW) <= _BOTTOM_TOLERANCE).all():
        raise ValueError('bottom row must be [0, 0, 0, 1]')
    R = T[:3, :3]
    if not (np.abs(R.T @ R - _IDENTITY_3) <= _ORTHOGONALITY_TOLERANCE).all() or abs(np.linalg.det(R) - 1.) > 1e-6:
        raise ValueError('rotation must be proper orthonormal')
    return T


def inverse(T):
    T = as_transform(T)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def mm_to_m(T_mm):
    """SDK poses carry translation in millimetres."""
    T = np.array(as_transform(T_mm))
    T[:3, 3] /= 1000.
    return T


def sdk_xyzabc_to_transform(xyzabc_mm_deg):
    """SDK convention: [x,y,z mm, A,B,C deg], R = Rz(C) Ry(B) Rx(A); returns metres."""
    v = np.asarray(xyzabc_mm_deg, dtype=float)
    if v.shape != (6,) or not np.isfinite(v).all():
        raise ValueError('expected six finite values')
    a, b, c = np.radians(v[3:])
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    T = np.eye(4)
    T[:3, :3] = [[cc*cb, cc*sb*sa - sc*ca, cc*sb*ca + sc*sa],
                 [sc*cb, sc*sb*sa + cc*ca, sc*sb*ca - cc*sa],
                 [-sb, cb*sa, cb*ca]]
    T[:3, 3] = v[:3] / 1000.
    return T


def skew(v):
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def so3_exp(rotvec):
    w = np.asarray(rotvec, dtype=float)
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-9:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(theta) / theta * K + (1 - np.cos(theta)) / theta**2 * K @ K


def so3_log(R):
    R = np.asarray(R, dtype=float)
    cos = np.clip((np.trace(R) - 1) / 2, -1., 1.)
    theta = float(np.arccos(cos))
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-9:
        return 0.5 * vee
    if np.pi - theta < 1e-6:
        # Near pi the antisymmetric part vanishes; take the axis from R + I.
        M = R + np.eye(3)
        axis = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
        return theta * axis / np.linalg.norm(axis)
    return theta / (2 * np.sin(theta)) * vee


def se3_log(T):
    """Inverse of se3_exp: 4x4 -> body twist [v (m), w (rad)]."""
    T = as_transform(T)
    w = so3_log(T[:3, :3])
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-9:
        V_inv = np.eye(3) - 0.5 * K
    else:
        V_inv = (np.eye(3) - 0.5 * K
                 + (1 / theta**2 - (1 + np.cos(theta)) / (2 * theta * np.sin(theta))) * K @ K)
    return np.r_[V_inv @ T[:3, 3], w]


def se3_exp(twist):
    """twist = [v (m), w (rad)] in the body frame -> 4x4; pure w keeps the origin fixed."""
    xi = np.asarray(twist, dtype=float)
    if xi.shape != (6,) or not np.isfinite(xi).all():
        raise ValueError('expected a finite six-vector twist')
    v, w = xi[:3], xi[3:]
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-9:
        V = np.eye(3) + 0.5 * K
    else:
        V = (np.eye(3) + (1 - np.cos(theta)) / theta**2 * K
             + (theta - np.sin(theta)) / theta**3 * K @ K)
    T = np.eye(4)
    T[:3, :3] = so3_exp(w)
    T[:3, 3] = V @ v
    return T


def sdk_abc_from_rotation(R):
    """Inverse of sdk_xyzabc_to_transform's rotation: [A, B, C] degrees, R = Rz(C) Ry(B) Rx(A)."""
    R = np.asarray(R, dtype=float)
    cb = np.hypot(R[0, 0], R[1, 0])
    b = np.arctan2(-R[2, 0], cb)
    if cb > 1e-10:
        a, c = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:
        a, c = np.arctan2(-R[1, 2], R[1, 1]), 0.
    return np.degrees([a, b, c])
