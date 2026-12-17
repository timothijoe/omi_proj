"""Rectified stereo disparity, validity, metric conversion and RGB alignment.

SGBM is an explicit interface-validation backend, not a replacement silently
claiming to be an earlier learned stereo implementation. External adapters can
provide native left-image disparity pixels and an explicit validity mask.
"""
from dataclasses import asdict, dataclass
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import cv2
import numpy as np

PREFIX='/camera/camera'


@dataclass(frozen=True)
class FeatureConfig:
    num_disparities: int=128
    block_size: int=5
    lr_tolerance_px: float=1.
    min_depth_m: float=.15
    max_depth_m: float=3.
    output_size: int=128
    minimum_coverage: float=.1

    def validate(self):
        if (self.num_disparities<16 or self.num_disparities%16 or self.block_size<3
                or self.block_size%2==0 or self.lr_tolerance_px<=0
                or not 0<self.min_depth_m<self.max_depth_m or self.output_size<8
                or not 0<self.minimum_coverage<=1):
            raise ValueError('invalid stereo feature configuration')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def validate_result(disparity,valid,shape):
    disparity=np.asarray(disparity,dtype=np.float32)
    valid=np.asarray(valid,dtype=bool)
    if disparity.shape!=shape or valid.shape!=shape:
        raise ValueError('backend must return native HxW left-view disparity and validity')
    valid=valid & np.isfinite(disparity) & (disparity>0)
    return np.where(valid,disparity,0.).astype(np.float32),valid


class SGBMValidationBackend:
    def __init__(self,config):
        config.validate();self.config=config
        common=dict(numDisparities=config.num_disparities,blockSize=config.block_size,
                    P1=8*config.block_size**2,P2=32*config.block_size**2,
                    disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,
                    speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.left=cv2.StereoSGBM_create(minDisparity=0,**common)
        self.right=cv2.StereoSGBM_create(minDisparity=-config.num_disparities,**common)
        self.identity=dict(name='opencv_sgbm_validation_only',opencv=cv2.__version__,
                           config=asdict(config),legacy_algorithm_match=False)

    def compute(self,left,right):
        left,right=np.asarray(left),np.asarray(right)
        if left.dtype!=np.uint8 or right.dtype!=np.uint8 or left.ndim!=2 or left.shape!=right.shape:
            raise ValueError('expected equal-size rectified mono8 images')
        if left.shape[1]<=self.config.num_disparities+self.config.block_size:
            raise ValueError('image width too small for disparity range')
        dl=self.left.compute(left,right).astype(np.float32)/16.
        dr=self.right.compute(right,left).astype(np.float32)/16.
        y,x=np.indices(left.shape)
        xr=np.rint(x-dl).astype(np.int32)
        inside=(xr>=0)&(xr<left.shape[1])
        sampled=dr[y,np.clip(xr,0,left.shape[1]-1)]
        valid=(dl>0)&inside&(sampled<0)&(sampled>-self.config.num_disparities)
        valid &= np.abs(dl+sampled)<=self.config.lr_tolerance_px
        return validate_result(dl,valid,left.shape)


class ExternalBackend:
    def __init__(self,factory,options):
        module,name=factory.split(':',1)
        constructor=getattr(importlib.import_module(module),name)
        self.backend=constructor(**options)
        if not hasattr(self.backend,'identity'):
            raise ValueError('external backend must expose identity including algorithm/weight hashes')
        path=inspect.getsourcefile(constructor)
        self.identity=dict(name='external_adapter',factory=factory,options=options,
            implementation=self.backend.identity,
            adapter_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None)

    def compute(self,left,right):
        result=self.backend.compute(left,right)
        if not isinstance(result,dict) or not {'disparity_px','valid_mask'}<=set(result):
            raise ValueError('external backend must return disparity_px and valid_mask')
        return validate_result(result['disparity_px'],result['valid_mask'],left.shape)


def calibration_geometry(calibration):
    data=calibration['calibration']
    left=data[PREFIX+'/infra1/camera_info'];right=data[PREFIX+'/infra2/camera_info']
    color=data[PREFIX+'/color/camera_info']
    pl=np.asarray(left['p'],float).reshape(3,4);pr=np.asarray(right['p'],float).reshape(3,4)
    if not np.isclose(pl[0,0],pr[0,0],rtol=1e-5) or pl[0,0]<=0:
        raise ValueError('rectified stereo focal lengths disagree')
    fb=float(pl[0,3]-pr[0,3])
    if fb<=0 or not np.isclose(fb/pl[0,0],calibration['baseline_m'],rtol=.01):
        raise ValueError('invalid/mismatched stereo projection baseline')
    if color['distortion_model'] not in ('plumb_bob','rational_polynomial'):
        raise ValueError('unsupported color distortion model')
    return dict(left=left,color=color,pl=pl,fb=fb,cx_offset=float(pl[0,2]-pr[0,2]),
                depth_to_left=data[PREFIX+'/extrinsics/depth_to_infra1'],
                depth_to_color=data[PREFIX+'/extrinsics/depth_to_color'])


def disparity_to_color_depth(disparity,valid,calibration,config):
    """Project rectified left optical points into raw RGB with a nearest-z buffer."""
    config.validate();g=calibration_geometry(calibration)
    left=g['left'];shape=(left['height'],left['width'])
    disparity,valid=validate_result(disparity,valid,shape)
    corrected=disparity-g['cx_offset'];valid &= corrected>0
    depth=np.zeros(shape,np.float32);depth[valid]=g['fb']/corrected[valid]
    valid &= (depth>=config.min_depth_m)&(depth<=config.max_depth_m)
    y,x=np.nonzero(valid);z=depth[y,x].astype(float)
    p=g['pl']
    rect=np.column_stack(((x-p[0,2])*z/p[0,0],(y-p[1,2])*z/p[1,1],z))
    rectification=np.asarray(left['r'],float).reshape(3,3)
    points=rect@rectification
    ext=g['depth_to_left'];r=np.asarray(ext['rotation']).reshape(3,3,order='F');t=np.asarray(ext['translation'])
    points=(points-t)@r
    ext=g['depth_to_color'];r=np.asarray(ext['rotation']).reshape(3,3,order='F');t=np.asarray(ext['translation'])
    points=points@r.T+t
    color=g['color'];height,width=color['height'],color['width']
    result=np.full(height*width,np.inf,np.float32)
    keep=points[:,2]>0;points=points[keep]
    if len(points):
        intrinsics=np.asarray(color['k']).reshape(3,3)
        distortion=np.asarray(color['d'])
        if not distortion.any() and intrinsics[0,1]==0 and intrinsics[1,0]==0:
            # projectPoints also allocates an unused 2N x 15 Jacobian. With
            # zero distortion the same projection needs only these two columns.
            inv_z=1./points[:,2]
            pixels=np.column_stack((intrinsics[0,0]*(points[:,0]*inv_z)+intrinsics[0,2],
                                    intrinsics[1,1]*(points[:,1]*inv_z)+intrinsics[1,2]))
        else:
            pixels,_=cv2.projectPoints(points,np.zeros(3),np.zeros(3),intrinsics,distortion)
        pixels=np.rint(pixels.reshape(-1,2)).astype(np.int32)
        keep=(pixels[:,0]>=0)&(pixels[:,0]<width)&(pixels[:,1]>=0)&(pixels[:,1]<height)
        linear=pixels[keep,1]*width+pixels[keep,0]
        np.minimum.at(result,linear,points[keep,2].astype(np.float32))
    result=result.reshape(height,width)
    mask=np.isfinite(result)&(result>=config.min_depth_m)&(result<=config.max_depth_m)
    return np.where(mask,result,0.),mask


def color_roi_features(depth,valid,roi,config):
    """Same crop bounds as baseline RGB; validity-weighted area resizing."""
    h,w=depth.shape
    cx,cy,fraction=roi
    side=max(1,int(round(min(w,h)*fraction)))
    if not 0<fraction<=1 or not 0<=cx<=1 or not 0<=cy<=1:
        raise ValueError('invalid normalized RGB ROI')
    left=max(0,min(w-side,int(round(w*cx))-side//2))
    top=max(0,min(h-side,int(round(h*cy))-side//2))
    depth=depth[top:top+side,left:left+side];valid=valid[top:top+side,left:left+side]
    inverse=np.zeros_like(depth,dtype=np.float32)
    inverse[valid]=config.min_depth_m/depth[valid]
    size=(config.output_size,config.output_size)
    coverage=cv2.resize(valid.astype(np.float32),size,interpolation=cv2.INTER_AREA)
    weighted=cv2.resize(inverse,size,interpolation=cv2.INTER_AREA)
    value=weighted/np.maximum(coverage,1e-8)
    keep=coverage>=config.minimum_coverage
    return np.stack((np.where(keep,np.clip(value,0.,1.),0.),np.where(keep,coverage,0.))).astype(np.float32)


def compute_features(left,right,calibration,backend,config,roi):
    disparity,valid=backend.compute(left,right)
    depth,projected=disparity_to_color_depth(disparity,valid,calibration,config)
    feature=color_roi_features(depth,projected,roi,config)
    return feature,dict(native_valid_fraction=float(valid.mean()),
        color_valid_fraction=float(projected.mean()),roi_valid_fraction=float((feature[1]>0).mean()))
