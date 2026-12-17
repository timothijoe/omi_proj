"""Publish the KS2A418-D head stereo as-is: one side-by-side 2560x960 MJPG frame per message.

Original JPEG bytes, with optional decoded-image inspection; sensor_msgs/CompressedImage(format='jpeg') on /omi/head_stereo/jpeg,
header stamp = host time right after the frame was read (not exposure time),
frame_id 'ks2a418_side_by_side' (left eye | right eye, unrectified). Never moves the robot.

  source scripts/env_ros.sh
  .venv/bin/python -m attention_insertion.vision.head_stereo_node [--duration 10]
"""
import argparse
import json
import sys
import time
from .jpeg import is_complete_jpeg

TOPIC = '/omi/head_stereo/jpeg'
FRAME_ID = 'ks2a418_side_by_side'


def stereo_image_fault(payload):
    """Recognize the observed full-eye, eight-column periodic corruption."""
    import cv2
    import numpy as np
    gray = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (960, 2560):
        return 'invalid_stereo_image'
    for name, half in zip(('left','right'), np.hsplit(gray, 2)):
        rows = half[::32].astype(np.int16)
        adjacent = np.abs(rows[:, 1:] - rows[:, :-1]).mean(axis=1)
        repeated = np.abs(rows[:, 8:] - rows[:, :-8]).mean(axis=1)
        if np.mean((adjacent > 65) & (repeated < .16 * adjacent)) >= .8:
            return name + '_periodic_stripes'
    return None


def open_raw(device, width=2560, height=960,exposure=None,brightness=None):
    import cv2
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open {device}')
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)     # hand back the MJPG buffer itself
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,1);cap.set(cv2.CAP_PROP_EXPOSURE,float(exposure))
    if brightness is not None:cap.set(cv2.CAP_PROP_BRIGHTNESS,float(brightness))
    return cap


def main(argv=None):
    from .ks2a418 import DEVICE
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--device', default=DEVICE)
    p.add_argument('--duration', type=float, help='stop after this many seconds')
    p.add_argument('--exposure',type=float,help='V4L2 manual exposure; unchanged if omitted')
    p.add_argument('--brightness',type=float,help='V4L2 brightness; unchanged if omitted')
    p.add_argument('--inspect-stripes',action='store_true',help='reject the observed periodic corruption in either eye')
    args = p.parse_args(argv)

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    cap = open_raw(args.device,exposure=args.exposure,brightness=args.brightness)
    rclpy.init(args=[])
    node = rclpy.create_node('omi_head_stereo')
    pub = node.create_publisher(CompressedImage, TOPIC, QoSProfile(depth=32, reliability=ReliabilityPolicy.RELIABLE))
    rejected = node.create_publisher(CompressedImage, '/omi/head_stereo/rejected_jpeg', 2)
    status = node.create_publisher(String, '/omi/head_stereo/status', 2)
    start = last_status = time.monotonic()
    count = failures = dropped_incomplete = dropped_image = 0
    try:
        while rclpy.ok():
            ok, buf = cap.read()
            stamp = time.time_ns()
            now = time.monotonic()
            payload = buf.tobytes() if ok and buf is not None else b''
            if not is_complete_jpeg(payload):
                failures += 1
                dropped_incomplete += 1
                if payload:
                    bad = CompressedImage(format='jpeg', data=payload)
                    bad.header.frame_id = FRAME_ID+'_incomplete'
                    bad.header.stamp.sec, bad.header.stamp.nanosec = divmod(stamp, 10**9)
                    rejected.publish(bad)  # preserve original rejected bytes in raw MCAP
                if failures > 30:
                    raise RuntimeError('head stereo: 30 consecutive bad frames')
                continue
            failures = 0
            if args.inspect_stripes:
                fault = stereo_image_fault(payload)
                if fault:
                    dropped_image += 1
                    if now - last_status >= 1:
                        status.publish(String(data=json.dumps(dict(published=count, image_fault=fault,
                                                                   dropped_image=dropped_image, dropped_incomplete=dropped_incomplete))))
                        node.get_logger().warning('head stereo: '+fault)
                        last_status = now
                    if args.duration and now - start >= args.duration:
                        break
                    continue
            msg = CompressedImage(format='jpeg', data=payload)
            msg.header.frame_id = FRAME_ID
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
            pub.publish(msg)
            count += 1
            if now - last_status >= 1:
                status.publish(String(data=json.dumps(dict(published=count, fps=count / (now - start),
                                                           last_bytes=int(buf.size), dropped_incomplete=dropped_incomplete, dropped_image=dropped_image,
                                                           timestamp_kind='host_after_read'))))
                last_status = now
            if args.duration and now - start >= args.duration:
                break
    finally:
        cap.release()
        node.destroy_node()
        rclpy.try_shutdown()
    print(f'published {count} frames')


if __name__ == '__main__':
    sys.exit(main())
