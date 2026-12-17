"""Contact frame from stereo-picked points on the grasped module.

Each capture holds joints (raw SDK deg) and named points triangulated by
StereoRobot.predict in the arm's MDH parent (= SDK BASE). With the corrected
FK every point is moved into the TCP frame E; a rigidly grasped module gives
the same E-frame point in every capture, so the spread across captures checks
the whole chain (stereo + corrected FK + grasp stability).

A origin = 'head' point; z = unit(head - tail), i.e. pointing in the insertion
direction from the module's rear toward its tip.
"""
import numpy as np

from ..geometry.se3 import inverse


def points_in_tcp(captures, arm_model):
    """{name: (n, 3) metres in E} from captures [{q_deg, points: {name: xyz_m}}]."""
    out = {}
    for capture in captures:
        T_E_B = inverse(arm_model.tcp(capture['q_deg']))
        for name, xyz in capture['points'].items():
            out.setdefault(name, []).append((T_E_B @ np.r_[np.asarray(xyz, float), 1.])[:3])
    return {name: np.array(values) for name, values in out.items()}


def summarize(points_e):
    return {name: dict(mean_mm=(p.mean(0) * 1000).round(3).tolist(), count=len(p),
                       max_dev_mm=float(np.max(np.linalg.norm(p - p.mean(0), axis=1)) * 1000))
            for name, p in points_e.items()}


def head_and_axis(points_e, head='head', tail='tail', min_length_mm=5.):
    """A origin (mm, E) and insertion axis (unit, E) from averaged points."""
    if head not in points_e:
        raise ValueError(f'no "{head}" point picked')
    origin = points_e[head].mean(0)
    if tail not in points_e:
        return origin * 1000, None
    axis = origin - points_e[tail].mean(0)
    length = np.linalg.norm(axis) * 1000
    if length < min_length_mm:
        raise ValueError(f'head and tail are only {length:.1f} mm apart; pick points farther apart')
    return origin * 1000, axis / np.linalg.norm(axis)


def fit_model_points(points_e, model_points, min_points=3):
    """Rigid T_E_A from clicked points with known A-frame coordinates (Kabsch).

    points_e: {name: (n, 3) metres in E}; model_points: {name: (3,) metres in A}.
    Returns (T_E_A, {name: residual_mm}) or None when fewer than min_points match.
    """
    names = [n for n in model_points if n in points_e]
    if len(names) < min_points:
        return None
    P = np.array([model_points[n] for n in names])
    Q = np.array([points_e[n].mean(0) for n in names])
    pc, qc = P.mean(0), Q.mean(0)
    if np.linalg.matrix_rank(P - pc, tol=1e-4) < 2:
        raise ValueError('picked model points are (nearly) collinear; add a point off that line')
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1., 1., np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, qc - R @ pc
    residual = {n: float(np.linalg.norm(R @ model_points[n] + T[:3, 3] - points_e[n].mean(0)) * 1000) for n in names}
    return T, residual
