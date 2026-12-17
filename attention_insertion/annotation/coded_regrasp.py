"""Opt-in initializer for a newly mounted 10 mm DICT_4X4_50 ID4 marker."""
import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .regrasp import RegraspEstimator


def native_cells(gray, quad):
    """Estimate cell brightness by fitting the projected grid in native pixels."""
    low = np.floor(quad.min(0) - 6).astype(int)
    high = np.ceil(quad.max(0) + 7).astype(int)
    if (low < 0).any() or (high > gray.shape[::-1]).any():
        raise ValueError('marker patch outside image')
    width, height = high - low
    if min(width,height)<8 or max(width,height)>512:
        raise ValueError('invalid decoded marker extent')
    scale = 4
    grid = np.float32([[0, 0], [6, 0], [6, 6], [0, 6]])
    inverse = cv2.getPerspectiveTransform(np.float32(quad-low), grid)
    yy, xx = np.mgrid[:height*scale, :width*scale]
    xy = np.stack(((xx+.5)/scale-.5, (yy+.5)/scale-.5), axis=-1).astype('float32')
    uv = cv2.perspectiveTransform(xy, inverse)
    inside = np.all((uv >= 0) & (uv < 6), axis=2)
    labels = np.where(inside, np.floor(uv[:, :, 0]) + 6*np.floor(uv[:, :, 1]), 36)
    masks = [np.float32(labels == i) for i in range(37)]
    patch = gray[low[1]:high[1], low[0]:high[0]]
    # Use the same pixels for every blur candidate, including a thin paper margin.
    footprint = cv2.resize(np.float32(inside), (width, height), interpolation=cv2.INTER_AREA)
    valid = cv2.dilate(np.uint8(footprint > .5), np.ones((3,3), np.uint8)).astype(bool)
    fits = []
    for sigma in (.4, .6, .8, 1., 1.2):
        columns = [cv2.resize(cv2.GaussianBlur(mask, (0,0), sigma*scale),
                              (width,height), interpolation=cv2.INTER_AREA)[valid] for mask in masks]
        matrix = np.stack(columns, axis=1)
        z, _, rank, sv = np.linalg.lstsq(matrix, patch[valid], rcond=None)
        if rank < 37 or sv[0]/sv[-1] > 15:
            continue
        rms = float(np.sqrt(np.mean((matrix@z-patch[valid])**2)))
        fits.append((rms, sigma, z[:36].reshape(6,6)))
    if not fits:
        raise ValueError('marker cell intensities underdetermined')
    return min(fits, key=lambda item: item[0])


class CodedRegraspEstimator(RegraspEstimator):
    @staticmethod
    def _initial_templates():
        return {}

    def __init__(self, profile):
        super().__init__(profile)
        path = self.proj.profile_path.parent / self.proj.profile['files']['module_marker.json']['path']
        marker = json.loads(path.read_text())
        if (marker.get('dictionary'),marker.get('id'),marker.get('side_mm')) != ('DICT_4X4_50',4,10.):
            raise ValueError('coded ID4 initializer requires the measured 10 mm ID4 mount')
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, 'generateImageMarker'):
            self.pattern = cv2.aruco.generateImageMarker(dictionary, 4, 120)
        else:
            self.pattern = cv2.aruco.drawMarker(dictionary, 4, 120)

    def _localize(self, image, name, pred, *, perspective=False):
        low = np.floor(pred.min(axis=0)-4)
        wh = (np.ceil(pred.max(axis=0)+4)-low+1).astype(int)
        if min(wh)<8 or max(wh)>512:
            raise ValueError(f'{name}: invalid projected marker size')
        canonical = [1,2,3,0]  # fitter supplies BL, TL, TR, BR
        points = pred-low
        transform = cv2.getPerspectiveTransform(np.float32([[0,0],[119,0],[119,119],[0,119]]),
                                                 np.float32(points[canonical]))
        template = cv2.warpPerspective(self.pattern, transform, tuple(wh), borderValue=255)
        self.reference[name] = template,points
        quad, confidence = super()._localize(image,name,pred,perspective=perspective)
        rms, sigma, levels = native_cells(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),quad[canonical])
        levels = np.uint8(np.rint(np.clip(levels,0,255)))
        inner = levels[1:5,1:5]
        threshold,_ = cv2.threshold(inner.copy(),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        dark, light = inner[inner<=threshold], inner[inner>threshold]
        if not len(dark) or not len(light):
            raise ValueError(f'{name}: insufficient code contrast')
        split = (float(dark.max())+float(light.min()))/2
        bits = levels>split
        if not np.array_equal(bits, self.pattern[10::20,10::20]>0):
            raise ValueError(f'{name}: wrong marker bits, orientation or border')
        margin = float(levels[bits].min())-float(levels[~bits].max())
        if margin < 10:
            raise ValueError(f'{name}: insufficient marker contrast')
        return quad, dict(confidence, cell_fit_rms=rms, blur_sigma_px=sigma, cell_margin=margin)

    def _body_search_pose(self, triangulated, observed, project):
        center = self.marker.mean(0)
        def pose(x):
            T = triangulated.copy()
            T[:3,:3] = triangulated[:3,:3]@Rotation.from_rotvec(x[:3]).as_matrix()
            T[:3,3] += x[3:]/1000+(triangulated[:3,:3]-T[:3,:3])@center
            return T
        def residual(x):
            return np.concatenate([(project(pose(x),self.marker,name)-quad).ravel()
                                   for name,quad in observed.items()])
        bounds = np.r_[np.full(3,np.deg2rad(8)),np.full(3,8.)]
        fit = least_squares(residual,np.zeros(6),bounds=(-bounds,bounds),loss='soft_l1')
        if not fit.success or np.any(abs(fit.x)>.98*bounds):
            raise ValueError('joint marker initialization reached its boundary')
        self.triangulated_geometry=triangulated@self.proj.T_A_geometry
        return pose(fit.x)

    def _estimate_single(self, images, q_deg, prior_T_E_A, *, wrist_perspective=False):
        result=super()._estimate_single(images,q_deg,prior_T_E_A,wrist_perspective=wrist_perspective)
        # Preserve both original solver bounds in the same geometry frame.
        final=np.asarray(result['T_E_A'])@self.proj.T_A_geometry
        origin=self.triangulated_geometry
        angle=Rotation.from_matrix(origin[:3,:3].T@final[:3,:3]).as_rotvec()
        shift=final[:3,3]-origin[:3,3]
        if np.any(abs(angle)>=.98*np.deg2rad(8)) or np.any(abs(shift)>=.98*.020):
            result.update(quality_passed=False,near_search_boundary=True,
                          reason='final pose reached original triangulation search bounds')
        return result
