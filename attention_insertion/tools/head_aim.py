"""Live head-stereo preview for re-aiming the camera: left eye (raw, not rectified) with a centre
cross and lines every 5 deg of tilt. Nothing is moved, nothing is saved unless 's' is pressed.

2026-11-06: the insertion area sat at the top edge (module at v ~112 of 960, ~9 deg above the
centre); aim so the socket and the module are around the centre line.

  python -m attention_insertion.tools.head_aim [--exposure 2500 --brightness 0]
  keys: q quit, s save the current frame to local/insertion_v2/head_aim_<time>.png
"""
import argparse
import datetime
import sys

import numpy as np

from ..vision.ks2a418 import DEVICE, StereoCapture

FOCAL_PX = 2716.5  # rectified left eye focal length (marvin_stereo 1.1.0; 2253 in 1.0.1); for aiming only


def main(argv=None):
    import cv2
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--exposure', type=int, default=2500)
    p.add_argument('--brightness', type=int, default=0)
    p.add_argument('--scale', type=float, default=.6, help='display scale of the 1280 x 960 left eye')
    args = p.parse_args(argv)
    cam = StereoCapture(DEVICE, exposure=args.exposure, brightness=args.brightness)
    try:
        while True:
            frame, _ = cam.read(flush=1)
            left = frame[:, :frame.shape[1] // 2].copy()
            h, w = left.shape[:2]
            cx, cy = w // 2, h // 2
            cv2.line(left, (cx, 0), (cx, h), (0, 255, 255), 2)
            cv2.line(left, (0, cy), (w, cy), (0, 255, 255), 2)
            for deg in (-10, -5, 5, 10):
                v = int(cy - FOCAL_PX * np.tan(np.radians(deg)))
                if 0 <= v < h:
                    cv2.line(left, (0, v), (w, v), (0, 160, 255), 1)
                    cv2.putText(left, f'{deg:+d} deg', (10, v - 6), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 160, 255), 2)
            view = cv2.resize(left, None, fx=args.scale, fy=args.scale)
            cv2.imshow('head stereo left - q quit, s save', view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                path = f"local/insertion_v2/head_aim_{datetime.datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(path, frame)
                print('saved', path)
    finally:
        cam.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    sys.exit(main())
