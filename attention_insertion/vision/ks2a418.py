"""KINGSEN KS2A418-D stereo camera: one 2560x960 MJPG frame, left eye | right eye.

Rectification uses the colleague's calibration (marvin_stereo raw_pinhole K/D,
R1/R2, P1/P2), so pixels picked on rectified images can go straight into
StereoRobot.predict(pixel_domain='rectified').
"""
import time

import numpy as np

DEVICE = '/dev/v4l/by-id/usb-KINGSEN_KS2A418-D-video-index0'
EYE_SIZE = (1280, 960)


def split(frame):
    if frame.shape[:2] != (EYE_SIZE[1], 2 * EYE_SIZE[0]):
        raise ValueError(f'expected a {2 * EYE_SIZE[0]}x{EYE_SIZE[1]} side-by-side frame, got {frame.shape}')
    return frame[:, :EYE_SIZE[0]], frame[:, EYE_SIZE[0]:]


class StereoCapture:
    def __init__(self, device=DEVICE, warmup_frames=10, exposure=None, brightness=None):
        """exposure / brightness: V4L2 values to set (None = leave the camera as it is).

        The device keeps them after this process exits. 2026-11-05 the camera was at manual exposure
        80000 / brightness 39 with 37 % of pixels saturated; 2500 / 0 kept the module readable."""
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f'cannot open {device}')
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2 * EYE_SIZE[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, EYE_SIZE[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if exposure is not None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)      # V4L2 manual
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        if brightness is not None:
            self.cap.set(cv2.CAP_PROP_BRIGHTNESS, float(brightness))
        for _ in range(warmup_frames):
            self.cap.read()

    def read(self, flush=5):
        """Freshest composite frame and its host time; older buffered frames are dropped."""
        for _ in range(flush):
            self.cap.grab()
        ok, frame = self.cap.read()
        stamp = time.time_ns()
        if not ok:
            raise RuntimeError('stereo frame read failed')
        split(frame)
        return frame, stamp

    def close(self):
        self.cap.release()


class Rectifier:
    def __init__(self, model):
        import cv2
        self.cv2 = cv2
        raw = model.raw
        if list(raw['image_size']) != list(EYE_SIZE):
            raise ValueError('calibration image size does not match the KS2A418-D eye size')
        self.maps = {}
        for index, eye in ((1, 'left'), (2, 'right')):
            self.maps[eye] = cv2.initUndistortRectifyMap(
                np.array(raw[f'{eye}_K']), np.array(raw[f'{eye}_D']), np.array(raw[f'rectify_R{index}']),
                np.array(raw[f'rectify_P{index}']), EYE_SIZE, cv2.CV_32FC1)

    def __call__(self, composite):
        left, right = split(composite)
        return tuple(self.cv2.remap(image, *self.maps[eye], self.cv2.INTER_LINEAR)
                     for eye, image in (('left', left), ('right', right)))
