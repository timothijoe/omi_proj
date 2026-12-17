"""Known-size fixed tag observations in raw fisheye images; no device access."""
import cv2
import numpy as np


def square_points(side_m):
    if not np.isfinite(side_m) or side_m<=0:raise ValueError('positive marker side required')
    s=float(side_m)/2
    return np.array([[-s,s,0],[s,s,0],[s,-s,0],[-s,-s,0]],np.float64)


def april_detector():
    aruco=cv2.aruco;new=hasattr(aruco,'ArucoDetector')
    params=aruco.DetectorParameters() if new else aruco.DetectorParameters_create()
    params.cornerRefinementMethod=aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate=.008
    dictionary=aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
    if new:return aruco.ArucoDetector(dictionary,params).detectMarkers
    return lambda gray:aruco.detectMarkers(gray,dictionary,parameters=params)


def fisheye_square_poses(corners,side_m,K,D):
    """IPPE candidates from undistorted rays, scored in ORIGINAL raw pixels.

    Does not crop/warp the camera image. Rays can lie outside a smaller preview.
    Candidate translations are metres in the physical camera optical frame.
    """
    c=np.asarray(corners,np.float64);K=np.asarray(K,np.float64);D=np.asarray(D,np.float64)
    if c.shape!=(4,2) or K.shape!=(3,3) or D.size!=4 or not all(np.isfinite(v).all() for v in [c,K,D]):raise ValueError('finite four corners and fisheye K/D required')
    if K[0,0]<=0 or K[1,1]<=0:raise ValueError('positive focal lengths required')
    obj=square_points(side_m)
    rays=cv2.fisheye.undistortPoints(c.reshape(-1,1,2),K,D.reshape(4,1)).reshape(-1,2)
    result=cv2.solvePnPGeneric(obj,rays,np.eye(3),None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    poses=[]
    if not result[0]:raise ValueError('square pose solution unavailable')
    for rv,tv in zip(result[1],result[2]):
        R=cv2.Rodrigues(rv)[0];translation=tv.reshape(3);xyz=obj@R.T+translation
        if not np.isfinite(xyz).all() or np.min(xyz[:,2])<=0:continue
        projected=cv2.fisheye.projectPoints(xyz.reshape(-1,1,3),np.zeros(3),np.zeros(3),K,D.reshape(4,1))[0].reshape(-1,2)
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=translation
        poses.append(dict(T_C_M=T,raw_reprojection_rms_px=float(np.sqrt(np.mean(np.sum((projected-c)**2,axis=1))))))
    if not poses:raise ValueError('marker is behind camera or pose invalid')
    return sorted(poses,key=lambda row:row['raw_reprojection_rms_px'])
