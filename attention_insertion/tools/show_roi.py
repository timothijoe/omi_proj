"""Draw A and the region around it in the wrist and head-stereo images; never moves the robot.

Reads joints (receiver topic by default), grabs one head-stereo frame and one wrist frame,
projects A's axes, the region box and the measured module outline (magenta, --module)
through the shared frame tree, and writes
DIR/{wrist_raw,head_left_rect,head_right_rect}_roi.png plus DIR/roi.json.

  source scripts/env_ros.sh
  python -m attention_insertion.tools.show_roi local/roi/20261104_a \\
      [--contact-frame local/grasps/<grasp>/contact_frame.json] [--region 15 20 40]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..geometry.cameras import head_stereo_project, load_wrist_camera
from ..geometry.corrected_fk import CorrectedArm
from ..geometry.module import DEFAULT_MODULE, box_corners, load_module
from ..geometry.roi import box_edges, region_corners_a, roi_in_cameras
from ..interfaces.sdk_feedback import load_contact_frame

DEFAULT_CONTACT = Path(__file__).resolve().parents[1] / 'configs/contact_frame.assumed_module_head.json'
AXES = dict(x=(0, 0, 255), y=(0, 200, 0), z=(255, 0, 0))     # BGR: x red, y green, z blue (insertion)


def draw(image, project, T_B_A, corners_a, axis_m=.03, thickness=2, module=None):
    """Overlay A's axes, the region box and (optionally) the module outline; project maps BASE points (n, 3) -> pixels (n, 2)."""
    import cv2
    out = image.copy()
    to_b = lambda p: (T_B_A[:3, :3] @ np.asarray(p, float).T).T + T_B_A[:3, 3]
    boxes = [(corners_a, (0, 220, 255))]
    if module is not None:
        boxes += [(box_corners(lo, hi), (255, 0, 255)) for lo, hi in module['segments'].values()]
    for corners, color in boxes:
        for edge in box_edges(corners):
            uv = project(to_b(edge))
            uv = uv[np.isfinite(uv).all(1)].astype(np.int32)
            if len(uv) > 1:
                cv2.polylines(out, [uv.reshape(-1, 1, 2)], False, color, thickness)
    origin = project(to_b([[0., 0., 0.]]))[0]
    for k, (name, color) in enumerate(AXES.items()):
        tip = project(to_b([np.eye(3)[k] * axis_m]))[0]
        if np.isfinite(origin).all() and np.isfinite(tip).all():
            cv2.arrowedLine(out, tuple(map(int, origin)), tuple(map(int, tip)), color, thickness + 1, tipLength=.2)
    if np.isfinite(origin).all():
        cv2.circle(out, tuple(map(int, origin)), 6, (255, 255, 255), -1)
        cv2.circle(out, tuple(map(int, origin)), 6, (0, 0, 0), 2)
    return out


def read_joints(args):
    if args.joints == 'manual':
        return dict(q_deg=list(args.q_deg), source='manual'), None
    if args.joints == 'topic':
        from ..interfaces.feedback_joints import FeedbackJoints
        reader = FeedbackJoints('left', domain_id=args.ros_domain_id)
    else:
        from ..interfaces.sdk_readonly import ReadonlyLink
        reader = ReadonlyLink('left')
    return reader.snapshot(), reader


def main(argv=None):
    import cv2
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('output', help='new directory')
    p.add_argument('--contact-frame', default=str(DEFAULT_CONTACT))
    p.add_argument('--joints', default='topic', choices=('topic', 'sdk', 'manual'))
    p.add_argument('--q-deg', type=float, nargs=7)
    p.add_argument('--ros-domain-id', type=int, default=115)
    p.add_argument('--region', type=float, nargs=3, default=[15., 20., 40.], metavar=('HALF_WIDTH', 'BACK', 'FRONT'),
                   help='region box around A in mm: half width, behind A, ahead of A')
    p.add_argument('--module', default=str(DEFAULT_MODULE), help='module geometry drawn in magenta (A frame)')
    p.add_argument('--no-module', action='store_true')
    p.add_argument('--head-exposure', type=float, help='set head-stereo V4L2 manual exposure (e.g. 2500)')
    p.add_argument('--head-brightness', type=float, help='set head-stereo V4L2 brightness (e.g. 0)')
    p.add_argument('--wrist-extrinsic', help='override T_flange_camera (attention-wrist-extrinsic-override-v1 JSON)')
    p.add_argument('--no-wrist', action='store_true')
    p.add_argument('--no-head', action='store_true')
    args = p.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    contact = load_contact_frame(args.contact_frame)
    import marvin_stereo
    stereo = marvin_stereo.StereoRobot()
    arm = CorrectedArm('left', contact['tcp']['tool_xyzabc'], stereo)
    wrist = None if args.no_wrist else load_wrist_camera(arm, extrinsic_override=args.wrist_extrinsic)
    corners = region_corners_a(*(np.array(args.region) / 1000))
    module = None if args.no_module else load_module(args.module)
    images = {}
    before, reader = read_joints(args)
    try:
        if not args.no_head:
            from ..vision.ks2a418 import DEVICE, Rectifier, StereoCapture
            cam = StereoCapture(DEVICE, exposure=args.head_exposure, brightness=args.head_brightness)
            try:
                frame, _ = cam.read()
            finally:
                cam.close()
            images['head_left_rect'], images['head_right_rect'] = Rectifier(stereo)(frame)
        if wrist is not None:
            from ..vision.daimon_wrist import WristCapture
            cap = WristCapture()
            try:
                images['wrist_raw'], _ = cap.read()
            finally:
                cap.close()
        after = reader.snapshot() if reader is not None else before
    finally:
        if reader is not None:
            reader.close()
    motion = float(np.abs(np.subtract(before['q_deg'], after['q_deg'])).max())
    if motion > .02:
        raise SystemExit(f'arm moved {motion:.3f} deg while grabbing images; hold it still and retry')
    q = before['q_deg']
    T_B_A = arm.tcp(q) @ contact['T_E_A']
    rois = roi_in_cameras(T_B_A, q, wrist, None if args.no_head else stereo, corners)
    projectors = {}
    if wrist is not None:
        projectors['wrist_raw'] = lambda pts: wrist.project_base_points(pts, q)
    if not args.no_head:
        projectors['head_left_rect'] = lambda pts: head_stereo_project(stereo, pts)[:, :2]
        projectors['head_right_rect'] = lambda pts: head_stereo_project(stereo, pts)[:, 2:]
    if wrist is not None and 'wrist_raw' in images:
        # 2026-11-06: the undistorted (110 deg pinhole, calibration bundle's) wrist view is the one to look at
        uw = wrist.undistorted()
        images['wrist_undistorted'] = uw.undistort(images['wrist_raw'])
        rois['wrist_undistorted'] = roi_in_cameras(T_B_A, q, uw, None, corners)['wrist_raw']
        projectors['wrist_undistorted'] = lambda pts: uw.project_base_points(pts, q)
        if module is not None:
            from ..annotation.wrist_a import module_center_px, overlay_zoom
            cv2.imwrite(str(out / 'wrist_undistorted_zoom.png'),
                        overlay_zoom(images['wrist_undistorted'], uw, arm.T_F_E, [(contact['T_E_A'], module, (255, 0, 255))],
                                     module_center_px(uw, arm.T_F_E, contact['T_E_A'])))
    for name, image in images.items():
        cv2.imwrite(str(out / f'{name}.png'), image)     # unannotated, for picking / refitting
        drawn = draw(image, projectors[name], T_B_A, corners, thickness=3 if name.startswith('wrist') else 2, module=module)
        box = rois[name]['box_px']
        if box:
            cv2.rectangle(drawn, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 255, 0), 2)
        cv2.imwrite(str(out / f'{name}_roi.png'), drawn)
    record = dict(schema='attention-roi-v1', q_deg=q, joint_motion_deg=motion, contact_frame=str(args.contact_frame),
                  region_mm=args.region, module=None if module is None else str(args.module),
                  T_B_A=T_B_A.tolist(), cameras=rois,
                  wrist_calibration_approved=None if wrist is None else wrist.approved)
    (out / 'roi.json').write_text(json.dumps(record, indent=1))
    for name, r in rois.items():
        print(f"{name:16s} A at {np.round(r['a_px'], 1)}  box {np.round(r['box_px'], 0) if r['box_px'] else None}  "
              f"corners inside {r['corners_inside']:.0%}")
    print('wrote', out)


if __name__ == '__main__':
    sys.exit(main())
