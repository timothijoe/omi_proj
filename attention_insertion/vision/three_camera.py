"""Frozen three-camera projection and clean RGB crops for the current grasp.

No fitting, camera access or robot connection. All images are OpenCV BGR inputs;
model arrays are RGB uint8, with a saved pixel-to-input transform for each crop.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ..annotation.marker_a import marker_object_points
from ..geometry.cameras import head_stereo_project, load_wrist_camera
from ..geometry.corrected_fk import CorrectedArm
from ..geometry.roi import region_corners_a
from ..geometry.se3 import as_transform, inverse
from ..interfaces.sdk_feedback import load_contact_frame

REPO = Path(__file__).resolve().parents[2]
FROZEN_PROFILE = REPO/'local/insertion_v2/projection_20261110/profile.json'
REFINED_PROFILE = REPO/'local/insertion_v2/projection_20261110/refined/profile.json'
DEFAULT_PROFILE = REPO/'local/insertion_v2/projection_20261111/front_upper_A/profile.json'
CAMERAS = ('wrist', 'left', 'right')


def square_crop(image, uv, size=128, padding=12, shift_inside=False):
    """Square pixel crop, zero padded outside the frame, then resize without stretching.

    T_input_from_image follows OpenCV pixel-centre coordinates, not box edges.
    Rejects invisible/invalid regions instead of manufacturing a valid observation.
    """
    uv = np.asarray(uv, float)
    if size < 1 or padding < 0 or not np.isfinite(uv).all():
        raise ValueError('crop requires finite projections, positive size and nonnegative padding')
    lo, hi = uv.min(0), uv.max(0)
    side = max(1, int(np.ceil(np.max(hi-lo)))+1+2*padding)
    x, y = np.floor((lo+hi)/2-(side-1)/2).astype(int)
    h, w = image.shape[:2]
    if shift_inside:
        if side<=w:x=int(np.clip(x,0,w-side))
        if side<=h:y=int(np.clip(y,0,h-side))
    x0, y0, x1, y1 = max(x,0), max(y,0), min(x+side,w), min(y+side,h)
    if x0 >= x1 or y0 >= y1 or side > 4*max(w,h):
        raise ValueError('projected crop is outside the frame or unreasonably large')
    crop = np.zeros((side,side,3),np.uint8)
    crop[y0-y:y1-y,x0-x:x1-x] = image[y0:y1,x0:x1]
    scale = size/side
    T = np.array([[scale,0,(.5-x)*scale-.5],
                  [0,scale,(.5-y)*scale-.5],[0,0,1.]])
    rgb = cv2.cvtColor(cv2.resize(crop,(size,size),interpolation=cv2.INTER_AREA if size<side else cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    return rgb, dict(box_xyxy=[int(x),int(y),int(x+side),int(y+side)],
                     valid_fraction=(x1-x0)*(y1-y0)/side**2,
                     T_input_from_image=T.tolist(), image_size=[w,h],input_size=[size,size])


class ThreeCameraProjector:
    """One T_B_A, fixed wrist hand-eye, one shared head correction for both eyes."""

    def __init__(self, profile=DEFAULT_PROFILE):
        self.profile_path = Path(profile).resolve()
        self.profile = json.loads(self.profile_path.read_text())
        if self.profile.get('schema') != 'attention-three-camera-profile-v1':
            raise ValueError('unsupported three-camera profile')
        self.crop_padding_px = self.profile.get('crop_padding_px',12)
        if type(self.crop_padding_px) is not int or not 0<=self.crop_padding_px<=512:
            raise ValueError('crop padding must be an integer pixel margin in [0, 512]')
        self.crop_shift_inside = self.profile.get('crop_shift_inside',False)
        if type(self.crop_shift_inside) is not bool:raise ValueError('crop shift flag must be boolean')
        files = {}
        for name,entry in self.profile['files'].items():
            path = self.profile_path.parent/entry['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError(f'profile snapshot hash mismatch: {name}')
            files[name] = path
        for path,expected in self.profile['calibration_hashes'].items():
            if hashlib.sha256((REPO/path).read_bytes()).hexdigest() != expected:
                raise ValueError(f'camera calibration changed since profile validation: {path}')
        self.contact = load_contact_frame(files['contact_frame.json'])
        self.T_E_A = self.contact['T_E_A']
        self.T_A_M = as_transform(json.loads(files['module_marker.json'].read_text())['T_A_M'])
        self.T_geometry_A = as_transform(self.profile.get('T_geometry_A',np.eye(4)))
        self.T_A_geometry = inverse(self.T_geometry_A)
        self.a_frame = self.profile.get('a_frame',dict(id='legacy_insertion_center_v1',description='Insertion envelope centre on frontmost plane'))
        self.D = as_transform(json.loads(files['head_translation.json'].read_text())['T_base_residual'])
        self.D_base = self.D.copy()
        self.head_fk_residual_mm = None
        self.arm = CorrectedArm(self.profile['arm'],self.contact['tcp']['tool_xyzabc'])
        self.wrist = load_wrist_camera(self.arm).undistorted(self.profile['wrist_fov_deg'])
        self.T_Cw_A = inverse(self.wrist.T_F_C)@self.arm.T_F_E@self.T_E_A
        self.paths = [(p['name'],np.array(p['points_mm'],float)/1000,tuple(p['bgr']))
                      for p in json.loads(files['outline.json'].read_text())['paths']]
        marker = marker_object_points(.01)@self.T_A_M[:3,:3].T+self.T_A_M[:3,3]
        self.paths.append(('marker',np.r_[marker,marker[:1]],(255,255,0)))
        self.module_points = np.concatenate([p for _,p,_ in self.paths])
        # Preserve the physical ROI while changing coordinate origin.
        self.region_points = self.geometry_points_to_a(region_corners_a(*(np.array(self.profile['insertion_region_mm'])/1000)))

    def set_head_fk_residual_mm(self, residual_mm=None):
        """Apply a bounded base-frame head-camera translation residual (mm) without mutating profile.json."""
        self.D = self.D_base.copy()
        if residual_mm is None:
            self.head_fk_residual_mm = None
            return
        v = np.asarray(residual_mm, float).reshape(3)
        if not np.isfinite(v).all():
            raise ValueError('expected finite 3-element head_fk_residual_mm')
        self.D[:3, 3] = self.D_base[:3, 3] + v / 1000.0
        self.head_fk_residual_mm = v.tolist()

    def geometry_points_to_a(self, points):
        p=np.asarray(points,float)
        return p@self.T_A_geometry[:3,:3].T+self.T_A_geometry[:3,3]

    def project(self, points_a, q_deg):
        q = np.asarray(q_deg,float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('expected seven finite raw SDK joint angles in degrees')
        p = np.asarray(points_a,float).reshape(-1,3)
        BA = self.arm.tcp(q)@self.T_E_A
        B = self.D@BA
        head = head_stereo_project(self.arm.model,p@B[:3,:3].T+B[:3,3])
        wrist = self.wrist.project(p@self.T_Cw_A[:3,:3].T+self.T_Cw_A[:3,3])
        return {'wrist':wrist,'left':head[:,:2],'right':head[:,2:]}

    def prepare(self, images, q_deg, size=128):
        """Returns clean module/insertion RGB arrays, visual overlays, and metadata.

        images must contain wrist UNDISTORTED 110-degree, head RECTIFIED left/right.
        Caller supplies corresponding joints; this function does not synchronize streams.
        """
        for name, expected in [('wrist',(1920,1080)),('left',(1280,960)),('right',(1280,960))]:
            im = images[name]
            if not isinstance(im,np.ndarray) or im.dtype != np.uint8 or im.shape != (expected[1],expected[0],3):
                raise ValueError(f'{name}: expected uint8 BGR {expected}')
        arrays = {}; crops = {}
        for label,points in [('module',self.module_points),('insertion',self.region_points)]:
            uv = self.project(points,q_deg); rows=[]; crops[label]={}
            for name in CAMERAS:
                rgb,record = square_crop(images[name],uv[name],size,padding=self.crop_padding_px,shift_inside=self.crop_shift_inside)
                rows.append(rgb);crops[label][name]=record
            arrays[label+'_rgb'] = np.stack(rows)
        drawn = {n:im.copy() for n,im in images.items()}
        polylines = {n:{} for n in CAMERAS}
        # All displayed paths share one pose. The display marker may differ from
        # the fixed module ROI, so project the current paths separately from the crops.
        frame_points=np.r_[np.zeros((1,3)),np.eye(3)*.008]
        display_points=np.concatenate([points for _,points,_ in self.paths]+[frame_points])
        display_uv=self.project(display_points,q_deg)
        start=0
        for label,points,color in self.paths:
            for name in CAMERAS:
                uv=display_uv[name][start:start+len(points)]
                polylines[name][label]=uv.tolist()
                if np.isfinite(uv).all():
                    cv2.polylines(drawn[name],[np.round(uv).astype(np.int32)],False,color,1,cv2.LINE_AA)
            start+=len(points)
        frame_uv={name:display_uv[name][start:] for name in CAMERAS}
        for name in CAMERAS:
            uv=frame_uv[name]
            if not np.isfinite(uv).all():continue
            origin=tuple(np.round(uv[0]).astype(int))
            for k,(axis,color) in enumerate([('x',(0,0,255)),('y',(0,210,0)),('z',(255,100,0))],1):
                end=tuple(np.round(uv[k]).astype(int))
                cv2.arrowedLine(drawn[name],origin,end,(15,15,15),3,cv2.LINE_AA,tipLength=.22)
                cv2.arrowedLine(drawn[name],origin,end,color,1,cv2.LINE_AA,tipLength=.22)
                if np.linalg.norm(uv[k]-uv[0])>=5:
                    label=(end[0]+3,end[1]-3)
                    cv2.putText(drawn[name],axis,label,cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),3,cv2.LINE_AA)
                    cv2.putText(drawn[name],axis,label,cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)
            cv2.circle(drawn[name],origin,4,(0,0,0),2,cv2.LINE_AA)
            cv2.drawMarker(drawn[name],origin,(255,255,255),cv2.MARKER_CROSS,9,1,cv2.LINE_AA)
            label=(origin[0]+6,origin[1]+14)
            cv2.putText(drawn[name],'A',label,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(drawn[name],'A',label,cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        metadata = dict(schema='attention-three-camera-observation-v1',camera_order=list(CAMERAS),
                        q_deg=np.asarray(q_deg).tolist(),T_B_A=(self.arm.tcp(q_deg)@self.T_E_A).tolist(),
                        T_head_correction=self.D.tolist(),profile=str(self.profile_path),
                        profile_sha256=hashlib.sha256(self.profile_path.read_bytes()).hexdigest(),
                        status=self.profile['status'],grasp_scope=self.profile['grasp_scope'],
                        color_order='RGB',dtype='uint8',shape=list(arrays['module_rgb'].shape),
                        crops=crops,polylines=polylines,a_frame=self.a_frame,
                        a_origin_px={n:uv[0].tolist() for n,uv in frame_uv.items()},
                        a_axes_px={n:uv[1:].tolist() for n,uv in frame_uv.items()},a_axis_length_m=.008,
                        time_alignment='Caller must supply matching images/joints; no synchronization is inferred.')
        return arrays,drawn,metadata
