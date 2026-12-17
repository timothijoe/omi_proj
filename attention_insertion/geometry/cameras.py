"""Cameras in the same frame tree as A: BASE = left_arm_mdh_parent, corrected FK.

  head stereo (KS2A418-D)  fixed in BASE      marvin_stereo bundle (observation_from_mdh_T)
  wrist mono (Daimon)      on the left flange local/vendor/wrist_mono_20261105 (T_flange_camera;
                                              recalibrated after the remount, 65 boards; 20261103 kept)
  RealSense                not in this tree   its 2026-10-17/20 hand-eye used the receiver's nominal
                                              TCP and ROS base_link; it needs a new calibration

The wrist calibration was made with the same corrected MDH as marvin_stereo; load_wrist_camera
checks that table against the arm model so the two chains cannot silently diverge.
Points: metres; camera axes follow OpenCV (x right, y down, z forward).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .se3 import inverse

WRIST_DIR = Path(__file__).resolve().parents[2] / 'local/vendor/wrist_mono_20261105'
UNDISTORT_HFOV_DEG = 110.     # the bundle's default undistortion field of view


class WristCamera:
    """Left wrist camera: fisheye intrinsics (raw 1920x1080 pixels) and flange extrinsics."""

    def __init__(self, document, arm_model):
        self.document, self.arm = document, arm_model
        cam, ext = document['camera'], document['extrinsics']
        if ext['arm'] != arm_model.arm:
            raise ValueError(f"wrist camera is calibrated on the {ext['arm']} arm")
        self.K, self.D = np.array(cam['K'], float), np.array(cam['D'], float)
        self.image_size = tuple(cam['image_size'])
        self.T_F_C = np.array(ext['T_flange_camera'], float)
        self.approved = bool(document['quality'].get('approved'))

    def pose_base(self, q_deg):
        """T_B_C at joints q (raw SDK degrees)."""
        return self.arm.flange(q_deg) @ self.T_F_C

    def pose_in_a(self, T_E_A):
        """T_A_C: fixed for one grasp, because camera, TCP and grasped module all ride on the flange."""
        return inverse(np.asarray(T_E_A, float)) @ inverse(self.arm.T_F_E) @ self.T_F_C

    def project(self, points_camera_m):
        """Raw-image pixels (n, 2) of camera-frame points; points behind the camera give NaN."""
        import cv2
        p = np.asarray(points_camera_m, float).reshape(-1, 3)
        uv = cv2.fisheye.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)[0]
        uv = uv.reshape(-1, 2)
        uv[p[:, 2] <= 0] = np.nan
        return uv

    def project_base_points(self, points_base_m, q_deg):
        T_C_B = inverse(self.pose_base(q_deg))
        p = np.asarray(points_base_m, float).reshape(-1, 3)
        return self.project((T_C_B[:3, :3] @ p.T).T + T_C_B[:3, 3])

    def undistorted(self, horizontal_fov_deg=UNDISTORT_HFOV_DEG):
        """The same camera as an ideal pinhole on the undistorted image (see undistort)."""
        return UndistortedWristCamera(self, horizontal_fov_deg)

    def undistort(self, image, horizontal_fov_deg=UNDISTORT_HFOV_DEG):
        return self.undistorted(horizontal_fov_deg).undistort(image)



class UndistortedWristCamera:
    """Raw fisheye -> rectilinear pinhole image, identical to the calibration bundle's
    wrist_calibration.Calibration.undistort / preview_K (2026-11-05, 1.1.0): f = (w/2) / tan(fov/2)
    (672.2 px at 110 deg, about the raw centre focal length 656-661 px), principal point at the image
    centre ((w-1)/2, (h-1)/2), R = identity, so the optical frame and T_F_C are unchanged.
    The colleague's recommendation (2026-11-06): work on undistorted wrist images from now on."""

    D = None

    def __init__(self, raw_camera, horizontal_fov_deg=UNDISTORT_HFOV_DEG):
        if not 60 <= horizontal_fov_deg <= 140:
            raise ValueError('horizontal FOV must be 60..140 deg')
        self.raw, self.fov = raw_camera, float(horizontal_fov_deg)
        w, h = raw_camera.image_size
        f = w / (2 * np.tan(np.radians(self.fov) / 2))
        self.K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]], float)
        self.image_size, self.T_F_C, self.arm = raw_camera.image_size, raw_camera.T_F_C, raw_camera.arm
        self.approved = raw_camera.approved
        self._maps = None

    def project(self, points_camera_m):
        p = np.asarray(points_camera_m, float).reshape(-1, 3)
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = (self.K @ p.T).T
            uv = uv[:, :2] / uv[:, 2:]
        uv[p[:, 2] <= 0] = np.nan
        return uv

    def project_base_points(self, points_base_m, q_deg):
        T_C_B = inverse(self.raw.pose_base(q_deg))
        p = np.asarray(points_base_m, float).reshape(-1, 3)
        return self.project((T_C_B[:3, :3] @ p.T).T + T_C_B[:3, 3])

    def undistort(self, image):
        import cv2
        if image.shape[1::-1] != tuple(self.image_size):
            raise ValueError(f'expected a raw {self.image_size[0]}x{self.image_size[1]} wrist image')
        if self._maps is None:
            self._maps = cv2.fisheye.initUndistortRectifyMap(self.raw.K, self.raw.D, np.eye(3), self.K,
                                                             tuple(self.image_size), cv2.CV_16SC2)
        return cv2.remap(image, *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def load_wrist_camera(arm_model, directory=WRIST_DIR, extrinsic_override=None):
    """extrinsic_override: JSON with T_flange_camera replacing the bundle's (e.g. after the camera was remounted)."""
    directory = Path(directory)
    raw = (directory / 'calibration.json').read_bytes()
    expected = json.loads((directory / 'manifest.json').read_text())['sha256']['calibration.json']
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError('wrist calibration.json does not match its manifest')
    document = json.loads(raw)
    if document['extrinsics']['arm'] != arm_model.arm:
        raise ValueError(f"wrist camera is calibrated on the {document['extrinsics']['arm']} arm")
    mdh = document['robot']['arms'][arm_model.arm]['corrected_mdh_mm_deg']
    ours = arm_model.model.fk_correction[arm_model.arm]['corrected_mdh_mm_deg']
    if not np.allclose(np.array(mdh, float), np.array(ours, float), atol=1e-9):
        raise RuntimeError('wrist camera was calibrated with a different corrected FK than the arm model')
    camera = WristCamera(document, arm_model)
    if extrinsic_override:
        override = json.loads(Path(extrinsic_override).read_text())
        if override.get('schema') != 'attention-wrist-extrinsic-override-v1' or override.get('arm') != arm_model.arm:
            raise ValueError(f'{extrinsic_override}: not a wrist extrinsic override for the {arm_model.arm} arm')
        camera.T_F_C = np.array(override['T_flange_camera'], float)
        camera.approved = False
    return camera


def head_stereo_pose_base(stereo_model, arm='left'):
    """Approximate T_B_C of the head stereo observation frame.

    marvin_stereo maps BASE to its observation frame with an affine matrix (about 1 % scale /
    shear, 'shared_gaussian_affine') plus a learned correction field, so this is the nearest
    rigid transform: good for where the camera is and looks (about 1 cm at 1 m), not for
    metric 3D. Use StereoRobot.predict() for 3D points; it returns BASE directly.
    """
    M = np.array(stereo_model.arms[arm]['observation_from_mdh_T'], float)
    U, _, Vt = np.linalg.svd(M[:3, :3])
    R = U @ np.diag([1., 1., np.linalg.det(U @ Vt)]) @ Vt
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, M[:3, 3]
    return inverse(T)


def head_stereo_project(stereo_model, points_base_m, arm='left', iterations=20):
    """BASE points (n, 3) -> rectified pixels (n, 4) [uL, vL, uR, vR] of the head stereo pair.

    Exact inverse of StereoRobot.predict: BASE -> observation (affine) -> undo the learned
    correction field (fixed-point iteration) -> the two rectified projection matrices.
    """
    p = np.asarray(points_base_m, float).reshape(-1, 3)
    M = np.asarray(stereo_model.arms[arm]['observation_from_mdh_T'], float)
    corrected = p @ M[:3,:3].T + M[:3,3]
    camera = corrected.copy()
    centers = np.asarray(stereo_model.kernel_centers, float)
    coefficients = np.asarray(stereo_model.kernel_coefficients, float)
    for _ in range(iterations):
        d = centers[None,:,:] - camera[:,None,:]
        w = np.exp(-.5 * np.sum(d*d,axis=2) / stereo_model.kernel_length**2)
        camera = corrected - w @ coefficients
    pixels=[]
    for projection in stereo_model.projections:
        h=np.c_[camera,np.ones(len(camera))] @ np.asarray(projection,float).T
        with np.errstate(divide='ignore',invalid='ignore'):pixels.append(h[:,:2]/h[:,2:])
    out=np.c_[pixels[0],pixels[1]]
    out[~(camera[:,2]>0)]=np.nan
    return out
