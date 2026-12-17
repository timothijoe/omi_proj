"""Remove the gripper + module gravity residual from the joint-torque wrench.

The controller subtracts its own tool model (tool_dyna, ruler-measured) from
fb_ext_torque; what is left in free space is the error of that model plus joint
torque offsets. Being gravity, it is a constant force G in BASE axes applied at
a fixed point c of the TCP frame E, so

    tau_residual(q) = J(q)^T [G; (R_BE(q) c) x G] + beta        (7 joint offsets beta)

G, c and beta are fitted from static poses with the module grasped, and the
predicted residual is subtracted before the torque -> wrench solve. A per-episode
tare (free space, just before contact) removes what the fit leaves at that pose.

Joint-space on purpose: offsets live in the joints, and the wrench solve stays
the one in corrected_fk.
"""
import numpy as np

PAYLOAD_SCHEMA = 'attention-payload-v1'
GRAVITY = 9.80665


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def predicted_torque(J, R_BE, G, c_e, beta=None):
    """Joint torque (7,) of force G (N, BASE) acting at c_e (m, TCP frame)."""
    G = np.asarray(G, float)
    wrench = np.r_[G, np.cross(R_BE @ np.asarray(c_e, float), G)]
    tau = np.asarray(J, float).T @ wrench
    return tau if beta is None else tau + np.asarray(beta, float)


def fit_payload(poses, arm, joint_offsets=True):
    """poses: [{q_deg, ext_torque}] (static, same grasp) -> fit dict.

    Linear in (G, beta) for fixed c and in (c, beta) for fixed G; solved by
    alternating least squares from c = 0 (numpy only: the ROS environment puts
    an older system numpy first, which breaks scipy).
    """
    if len(poses) < 3:
        raise ValueError('need at least 3 static poses')
    Js = [np.asarray(arm.jacobian(p['q_deg'])) for p in poses]
    Rs = [arm.tcp(p['q_deg'])[:3, :3] for p in poses]
    tau = np.array([p['ext_torque'] for p in poses], float)
    nb = 7 if joint_offsets else 0
    offsets = np.eye(7)[:, :nb]
    G, c, beta = np.zeros(3), np.zeros(3), np.zeros(7)
    for _ in range(500):
        # (R c) x G = [R c]x G = -[G]x R c: linear in G for fixed c, and in c for fixed G
        A = np.vstack([np.hstack([J[:3].T + J[3:].T @ _skew(R @ c), offsets]) for J, R in zip(Js, Rs)])
        x = np.linalg.lstsq(A, tau.ravel(), rcond=None)[0]
        G = x[:3]
        A = np.vstack([np.hstack([J[3:].T @ (-_skew(G)) @ R, offsets]) for J, R in zip(Js, Rs)])
        rhs = np.concatenate([t - J[:3].T @ G for J, t in zip(Js, tau)])
        x = np.linalg.lstsq(A, rhs, rcond=None)[0]
        step = np.linalg.norm(x[:3] - c)
        c, beta = x[:3], (x[3:] if nb else np.zeros(7))
        if step < 1e-10:
            break
    per_pose = np.array([predicted_torque(J, R, G, c, beta) - t for J, R, t in zip(Js, Rs, tau)])
    jac = np.vstack([np.hstack([J[:3].T + J[3:].T @ _skew(R @ c), -J[3:].T @ _skew(G) @ R, offsets])
                     for J, R in zip(Js, Rs)])
    singular = np.linalg.svd(jac, compute_uv=False)
    # Gravity direction seen from E: c needs it to span at least two directions.
    dirs = np.array([R.T @ G for R in Rs])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    span = float(np.degrees(np.max(np.arccos(np.clip(dirs @ dirs.T, -1, 1)))))
    return dict(G_base_n=G.tolist(), mass_residual_kg=float(np.linalg.norm(G) / GRAVITY),
                com_tcp_m=c.tolist(), joint_offset_nm=beta.tolist(), joint_offsets_fitted=bool(nb),
                rms_raw_nm=float(np.sqrt(np.mean(tau ** 2))),
                rms_offsets_only_nm=float(np.sqrt(np.mean((tau - tau.mean(0)) ** 2))),
                rms_after_nm=float(np.sqrt(np.mean(per_pose ** 2))),
                per_pose_max_nm=np.abs(per_pose).max(1).tolist(),
                per_joint_rms_nm=np.sqrt(np.mean(per_pose ** 2, 0)).tolist(),
                gravity_direction_span_deg=span, poses=len(poses),
                condition=float(singular[0] / max(singular[-1], 1e-300)))


class PayloadModel:
    """Predicted free-space residual from a payload document; optional joint tare on top."""

    def __init__(self, document, arm):
        if document.get('schema') != PAYLOAD_SCHEMA:
            raise ValueError('unsupported payload schema')
        if document['arm'] != arm.arm or not np.allclose(document['tool_xyzabc'], arm.tool_xyzabc, atol=1e-6):
            raise ValueError('payload was fitted for another arm or TCP')
        self.document, self.arm = document, arm
        fit = document['fit']
        self.G, self.c = np.array(fit['G_base_n']), np.array(fit['com_tcp_m'])
        self.beta = np.array(fit['joint_offset_nm'])
        self.tare_nm = np.zeros(7)

    def controller_tool_matches(self, controller_tool):
        """The residual depends on the controller's own tool model; None means unknown."""
        expected = self.document.get('controller_tool_dyna')
        if controller_tool is None or expected is None:
            return None
        return bool(np.allclose(controller_tool['tool_dyna'], expected, atol=1e-6))

    def residual(self, q_deg, J=None):
        J = self.arm.jacobian(q_deg) if J is None else J
        return predicted_torque(J, self.arm.tcp(q_deg)[:3, :3], self.G, self.c, self.beta) + self.tare_nm

    def compensate(self, q_deg, tau, J=None):
        return np.asarray(tau, float) - self.residual(q_deg, J)

    def tare(self, samples):
        """samples: [(q_deg, ext_torque)] in free space, still. Sets and returns the joint tare."""
        self.tare_nm = np.zeros(7)
        left = np.array([self.compensate(q, t) for q, t in samples])
        self.tare_nm = left.mean(0)
        return dict(tare_nm=self.tare_nm.tolist(), samples=len(samples),
                    std_nm=left.std(0).tolist() if len(samples) > 1 else None)
