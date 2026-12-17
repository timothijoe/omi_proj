"""Measure T_E_A with the KS2A418-D stereo camera and the corrected FK.

Never moves the robot. Move it yourself between captures (different poses make
the consistency check meaningful); the module must stay in the same grasp.

  # 1. each capture: one stereo frame + joints. Default: the running receiver's
  #    /tj/info/sdk_feedback (teleop stays up; source scripts/env_ros.sh first).
  #    Receiver stopped: --joints sdk (read-only SDK link).
  python -m attention_insertion.annotation.measure_contact_frame capture SESSION_DIR
  # 2. click 'head' (module tip) and 'tail' (a point further back along the module)
  python -m attention_insertion.annotation.measure_contact_frame pick SESSION_DIR
  # 3. average in the TCP frame and write the contact-frame file
  python -m attention_insertion.annotation.measure_contact_frame solve SESSION_DIR --output FILE

Per grasp, all three in one guided run (writes GRASP_DIR/contact_frame.json; --reference
compares with an earlier grasp):
  python -m attention_insertion.annotation.measure_contact_frame grasp local/grasps/20261104_g01 \
      --reference local/grasps/20261104_g00/contact_frame.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..geometry.corrected_fk import POSE_MODEL, CorrectedArm
from .contact_frame import (DEFAULT_TOOL_XYZABC, contact_document, contact_transform, describe,
                            write_document)
from .stereo_contact import fit_model_points, head_and_axis, points_in_tcp, summarize
from ..geometry.module import DEFAULT_MODULE, load_module

MAX_JOINT_MOTION_DEG = 0.01


def stereo_model():
    from marvin_stereo import StereoRobot
    return StereoRobot()


class ManualJoints:
    def __init__(self, q_deg):
        if not q_deg or len(q_deg) != 7:
            raise SystemExit('--q-deg needs seven values with --joints manual')
        self.q = list(q_deg)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def snapshot(self):
        return dict(q_deg=self.q, source='manual', spread_deg=None)


def joint_reader(args):
    if args.joints == 'manual':
        return ManualJoints(args.q_deg)
    if args.joints == 'topic':
        from ..interfaces.feedback_joints import FeedbackJoints
        return FeedbackJoints(args.arm, domain_id=args.ros_domain_id)
    from ..interfaces.sdk_readonly import ReadonlyLink
    return ReadonlyLink(args.arm, args.robot_ip)


def cmd_capture(args):
    import cv2
    from ..vision.ks2a418 import DEVICE, Rectifier, StereoCapture
    session = Path(args.session)
    session.mkdir(parents=True, exist_ok=True)
    model = stereo_model()
    camera = StereoCapture(args.device or DEVICE, exposure=getattr(args, 'head_exposure', None),
                           brightness=getattr(args, 'head_brightness', None))
    try:
        with joint_reader(args) as joints:
            before = joints.snapshot()
            frame, stamp = camera.read()
            after = joints.snapshot()
    finally:
        camera.close()
    motion = float(np.max(np.abs(np.subtract(before['q_deg'], after['q_deg']))))
    if motion > MAX_JOINT_MOTION_DEG:
        raise SystemExit(f'arm moved {motion:.4f} deg during capture; hold it still and retry')
    if before.get('tcp') != after.get('tcp'):
        raise SystemExit('receiver TCP changed during capture')
    index = len(sorted(session.glob('capture_*')))
    target = session / f'capture_{index:03d}'
    target.mkdir()
    left, right = Rectifier(model)(frame)
    cv2.imwrite(str(target / 'composite.png'), frame)
    cv2.imwrite(str(target / 'left_rect.png'), left)
    cv2.imwrite(str(target / 'right_rect.png'), right)
    meta = dict(schema='attention-stereo-capture-v1', host_ns=stamp, arm=args.arm,
                q_deg=list(np.mean([before['q_deg'], after['q_deg']], axis=0)), joints_before=before,
                joints_after=after, joint_motion_deg=motion, receiver_tcp=before.get('tcp'),
                device=args.device or DEVICE,
                calibration_bundle=model.bundle_id, pixel_domain='rectified')
    (target / 'capture.json').write_text(json.dumps(meta, indent=1))
    print(f'saved {target}  (joint motion during capture {motion:.5f} deg)')


def refine_right_u(left_gray, right_gray, uL, vL, uR, half=10, search=12):
    """NCC along the rectified row; returns (u, score) or (None, 0) near the border."""
    import cv2
    x, y, u0 = int(round(uL)), int(round(vL)), int(round(uR))
    h, w = left_gray.shape
    if not (half <= x < w - half and half <= y < h - half and half + search <= u0 < w - half - search):
        return None, 0.
    template = left_gray[y - half:y + half + 1, x - half:x + half + 1]
    strip = right_gray[y - half:y + half + 1, u0 - search - half:u0 + search + half + 1]
    score = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)[0]
    k = int(np.argmax(score))
    offset = 0.
    if 0 < k < len(score) - 1:
        a, b, c = score[k - 1], score[k], score[k + 1]
        denominator = a - 2 * b + c
        offset = 0.5 * (a - c) / denominator if denominator < 0 else 0.
    # Keep the left click's sub-pixel phase: template centre is at round(uL).
    return u0 - search + k + offset + (uL - x), float(score[k])


class Picker:
    SCALE = 0.625
    ZOOM, ZOOM_HALF = 4, 40

    def __init__(self, capture_dir, names, model, arm):
        import base64
        import tkinter as tk
        import cv2
        self.cv2, self.tk, self.b64 = cv2, tk, base64
        self.dir, self.names, self.model, self.arm = capture_dir, list(names), model, arm
        self.images = dict(left=cv2.imread(str(capture_dir / 'left_rect.png')),
                           right=cv2.imread(str(capture_dir / 'right_rect.png')))
        self.gray = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in self.images.items()}
        path = capture_dir / 'points.json'
        self.result = json.loads(path.read_text()) if path.exists() else {}
        self.root = tk.Tk()
        self.root.title(f'{capture_dir.name}: 左图点选，右图在同一行点选，Enter 确认，r 重做，n 跳过，Esc 保存退出')
        h, w = self.images['left'].shape[:2]
        self.size = (int(w * self.SCALE), int(h * self.SCALE))
        self.canvas = {}
        for col, eye in enumerate(('left', 'right')):
            c = tk.Canvas(self.root, width=self.size[0], height=self.size[1], cursor='crosshair')
            c.grid(row=0, column=col)
            c.bind('<Button-1>', lambda e, eye=eye: self.click(eye, e.x / self.SCALE, e.y / self.SCALE))
            self.canvas[eye] = c
        side = 2 * self.ZOOM_HALF * self.ZOOM
        self.zoom = tk.Canvas(self.root, width=side, height=side, cursor='crosshair')
        self.zoom.grid(row=1, column=0, sticky='w')
        self.zoom.bind('<Button-1>', self.zoom_click)
        self.status = tk.Label(self.root, justify='left', anchor='nw', font=('Monospace', 11))
        self.status.grid(row=1, column=1, sticky='nw')
        for key, fn in (('<Return>', self.accept), ('r', self.redo), ('n', self.skip), ('<Escape>', self.quit)):
            self.root.bind(key, lambda e, fn=fn: fn())
        self.photos = {eye: self.photo(cv2.resize(img, self.size)) for eye, img in self.images.items()}
        self.start_point()

    def photo(self, bgr):
        ok, png = self.cv2.imencode('.png', bgr)
        return self.tk.PhotoImage(data=self.b64.b64encode(png.tobytes()))

    def start_point(self):
        if not self.names:
            return self.quit()
        self.name, self.px, self.active, self.answer = self.names[0], {}, 'left', None
        self.draw()

    def click(self, eye, u, v):
        if eye == 'left':
            self.px = dict(left=[u, v])
            self.active, self.answer = 'left', None
        elif 'left' in self.px:
            uL, vL = self.px['left']
            refined, score = refine_right_u(self.gray['left'], self.gray['right'], uL, vL, u)
            self.px['right'] = [refined if refined is not None and score > .6 else u, vL]
            self.ncc = score
            self.active = 'right'
            self.solve()
        self.draw()

    def zoom_click(self, event):
        if self.active not in self.px:
            return
        u0, v0 = self.zoom_origin
        u, v = u0 + event.x / self.ZOOM, v0 + event.y / self.ZOOM
        if self.active == 'left':
            self.px['left'] = [u, v]
            if 'right' in self.px:
                self.px['right'][1] = v
        else:
            self.px['right'][0] = u  # rectified: the right point stays on the left point's row
        if 'right' in self.px:
            self.solve()
        self.draw()

    def solve(self):
        from marvin_stereo import CalibrationError
        uL, vL = self.px['left']
        uR, vR = self.px['right']
        try:
            r = self.model.predict([uL, vL, uR, vR], arm=self.arm, pixel_domain='rectified', units='m')
            self.answer = dict(pixels=[uL, vL, uR, vR], xyz_m=r['xyz'], frame=r['frame'],
                               camera_xyz_m=r['camera_xyz_m'], reprojection_error_px=r['reprojection_error_px'],
                               within_calibration_volume=r['within_calibration_volume'], ncc=self.ncc)
        except CalibrationError as error:
            self.answer = dict(error=str(error))

    def draw(self):
        for eye, c in self.canvas.items():
            c.delete('all')
            c.create_image(0, 0, anchor='nw', image=self.photos[eye])
            if eye == 'right' and 'left' in self.px:
                y = self.px['left'][1] * self.SCALE
                c.create_line(0, y, self.size[0], y, fill='yellow')
            for name, saved in self.result.items():
                u, v = saved['pixels'][0:2] if eye == 'left' else saved['pixels'][2:4]
                c.create_text(u * self.SCALE, v * self.SCALE - 12, text=name, fill='cyan')
                c.create_oval(u * self.SCALE - 3, v * self.SCALE - 3, u * self.SCALE + 3, v * self.SCALE + 3,
                              outline='cyan')
            if eye in self.px:
                u, v = self.px[eye]
                c.create_oval(u * self.SCALE - 5, v * self.SCALE - 5, u * self.SCALE + 5, v * self.SCALE + 5,
                              outline='red', width=2)
        self.zoom.delete('all')
        if self.active in self.px:
            u, v = self.px[self.active]
            h, w = self.gray['left'].shape
            u0 = int(np.clip(round(u) - self.ZOOM_HALF, 0, w - 2 * self.ZOOM_HALF))
            v0 = int(np.clip(round(v) - self.ZOOM_HALF, 0, h - 2 * self.ZOOM_HALF))
            self.zoom_origin = (u0 - .5, v0 - .5)  # pixel centres sit at integer coordinates
            patch = self.images[self.active][v0:v0 + 2 * self.ZOOM_HALF, u0:u0 + 2 * self.ZOOM_HALF]
            self.zoom_photo = self.photo(self.cv2.resize(patch, None, fx=self.ZOOM, fy=self.ZOOM,
                                                         interpolation=self.cv2.INTER_NEAREST))
            self.zoom.create_image(0, 0, anchor='nw', image=self.zoom_photo)
            x, y = (u - self.zoom_origin[0]) * self.ZOOM, (v - self.zoom_origin[1]) * self.ZOOM
            self.zoom.create_line(x - 12, y, x + 12, y, fill='red')
            self.zoom.create_line(x, y - 12, x, y + 12, fill='red')
        lines = [f'当前点: {self.name}   放大窗显示: {self.active} 眼（点放大窗可微调）']
        if 'left' not in self.px:
            lines.append('1) 在左图点这个点')
        elif 'right' not in self.px:
            lines.append('2) 在右图黄线附近点同一个点（自动模板匹配细化 u）')
        elif self.answer and 'error' in self.answer:
            lines.append('无效: ' + self.answer['error'])
        elif self.answer:
            a = self.answer
            lines += [f'xyz (MDH 父系/BASE) mm: {np.round(np.array(a["xyz_m"]) * 1000, 2).tolist()}',
                      f'重投影误差 {a["reprojection_error_px"]:.3f} px   NCC {a["ncc"]:.2f}   '
                      f'标定体积内 {a["within_calibration_volume"]}', 'Enter 确认  r 重做  n 跳过']
        lines.append('已保存: ' + ', '.join(self.result) if self.result else '已保存: 无')
        self.status.config(text='\n'.join(lines))

    def accept(self):
        if self.answer and 'error' not in self.answer:
            self.result[self.name] = self.answer
            (self.dir / 'points.json').write_text(json.dumps(self.result, indent=1))
            self.names.pop(0)
            self.start_point()

    def redo(self):
        self.px, self.active, self.answer = {}, 'left', None
        self.draw()

    def skip(self):
        self.names.pop(0)
        self.start_point()

    def quit(self):
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def captures_in(session):
    return sorted(p for p in Path(session).glob('capture_*') if (p / 'capture.json').exists())


def cmd_pick(args):
    model = stereo_model()
    for capture in captures_in(args.session):
        if args.only and capture.name not in args.only:
            continue
        done = json.loads((capture / 'points.json').read_text()) if (capture / 'points.json').exists() else {}
        names = [n for n in args.points if args.redo or n not in done]
        if names:
            arm = json.loads((capture / 'capture.json').read_text())['arm']
            Picker(capture, names, model, arm).run()


def load_session(session):
    captures = []
    for capture in captures_in(session):
        meta = json.loads((capture / 'capture.json').read_text())
        path = capture / 'points.json'
        points = json.loads(path.read_text()) if path.exists() else {}
        captures.append(dict(name=capture.name, q_deg=meta['q_deg'], arm=meta['arm'],
                             receiver_tcp=meta.get('receiver_tcp'),
                             points={k: v['xyz_m'] for k, v in points.items()}))
    return captures


def cmd_solve(args):
    captures = [c for c in load_session(args.session) if c['points']]
    if not captures:
        raise SystemExit('no picked points in ' + args.session)
    arms = {c['arm'] for c in captures}
    if len(arms) != 1:
        raise SystemExit('captures mix arms: ' + str(arms))
    for c in captures:
        tcp = c['receiver_tcp']
        if tcp and not np.allclose(tcp['tool_xyzabc'], args.tool_xyzabc, atol=1e-6):
            raise SystemExit(f'{c["name"]}: receiver TCP {tcp["tool_xyzabc"]} != --tool-xyzabc {args.tool_xyzabc}')
    arm = CorrectedArm(arms.pop(), args.tool_xyzabc)
    points = points_in_tcp(captures, arm)
    stats = summarize(points)
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    module_path = getattr(args, 'module', None) or str(DEFAULT_MODULE)
    fit = fit_model_points(points, load_module(module_path)['keypoints'])
    if fit is not None:
        # Known module points: full pose, A exactly as defined in the module file (label face down).
        T_E_A, residual = fit
        print('模型点拟合残差 mm：', json.dumps({k: round(v, 2) for k, v in residual.items()}, ensure_ascii=False))
        inputs = dict(session=str(Path(args.session).resolve()), captures=[c['name'] for c in captures],
                      pose_model=POSE_MODEL, calibration_bundle=arm.bundle_id, points_in_tcp=stats,
                      method='module_keypoint_fit', module=module_path,
                      residual_mm={k: round(v, 3) for k, v in residual.items()})
        note = args.note or (f'双目点选模块已知点 + 修正 FK，刚体拟合 {len(residual)} 点，'
                             f'残差最大 {max(residual.values()):.2f} mm；{len(captures)} 组采集。')
    else:
        origin_mm, axis = head_and_axis(points)
        if axis is None:
            if args.z_axis is None:
                raise SystemExit('no "tail" point: pick one, or pass --z-axis in TCP coordinates')
            axis = np.asarray(args.z_axis, float)
        T_E_A = contact_transform(origin_mm, axis, measured_in='tcp', tool_xyzabc=args.tool_xyzabc)
        inputs = dict(session=str(Path(args.session).resolve()), captures=[c['name'] for c in captures],
                      pose_model=POSE_MODEL, calibration_bundle=arm.bundle_id, points_in_tcp=stats,
                      method='head_tail', origin_tcp_mm=np.round(origin_mm, 3).tolist(),
                      z_axis_tcp=np.round(axis, 6).tolist())
        note = args.note or ('双目点选 + 修正 FK；原点是模块头可见表面点，不是几何中心。'
                             f'{len(captures)} 组采集。')
    document = contact_document(T_E_A, tool_xyzabc=args.tool_xyzabc, calib_mode='measure',
                                source='stereo_points_corrected_fk', inputs=inputs, grasp_id=args.grasp_id,
                                note=note)
    print(json.dumps(describe(T_E_A, args.tool_xyzabc), indent=1, ensure_ascii=False))
    if getattr(args, 'reference', None):
        print(json.dumps(compare_contact(T_E_A, args.reference), ensure_ascii=False))
    if args.output:
        print('wrote', write_document(args.output, document, args.overwrite))
    return stats


MAX_POINT_SPREAD_MM = 1.5


def compare_contact(T_E_A, reference_path):
    """How far this grasp's A is from another grasp's (origin mm, z-axis deg), both in E."""
    from ..interfaces.sdk_feedback import load_contact_frame
    ref = load_contact_frame(reference_path)['T_E_A']
    d = float(np.linalg.norm(T_E_A[:3, 3] - ref[:3, 3]) * 1000)
    angle = float(np.degrees(np.arccos(np.clip(T_E_A[:3, 2] @ ref[:3, 2], -1, 1))))
    return dict(reference=str(reference_path), origin_shift_mm=round(d, 3), z_axis_change_deg=round(angle, 3))


def cmd_grasp(args):
    """Guided per-grasp measurement: captures at a few poses, click points, solve."""
    grasp = Path(args.grasp_dir)
    output = grasp / 'contact_frame.json'
    if output.exists() and not args.overwrite:
        raise SystemExit(f'{output} exists; pass --overwrite or use a new grasp directory')
    print('每次拍照前把手臂停稳。拍一张就能算 A；想检查一致性或模块有没有滑动，就多拍几张，两张之间把夹爪转 10-30°。')
    while True:
        n = len(captures_in(grasp))
        answer = input(f'已拍 {n} 张。Enter = 拍一张，d = 拍完了（至少 {args.min_captures} 张），q = 放弃 > ').strip().lower()
        if answer == 'q':
            raise SystemExit('放弃，已拍的照片保留在 ' + str(grasp))
        if answer == 'd':
            if n >= args.min_captures:
                break
            print(f'至少要 {args.min_captures} 张')
            continue
        try:
            cmd_capture(argparse.Namespace(session=str(grasp), arm=args.arm, joints=args.joints, q_deg=None,
                                           robot_ip=args.robot_ip, device=args.device, ros_domain_id=args.ros_domain_id,
                                           head_exposure=args.head_exposure, head_brightness=args.head_brightness))
        except (SystemExit, RuntimeError) as exc:
            print('这张没拍成：', exc)
    names = list(load_module(args.module)['keypoints']) if args.module else ['head', 'tail']
    if args.module:
        print('依次点选模块已知点（左/右 = 从模块后方朝插口看；看不到的按 n 跳过，至少 3 个且不在一条线上）：')
        print('  front_top_*：插入段上壳最前沿的左/右角；step_top_*：后部加高块前沿的上表面左/右角；')
        print('  rear_top_*：后端面（黑色橡胶）上沿的左/右角；rear_center：后端面中心')
    cmd_pick(argparse.Namespace(session=str(grasp), points=names, only=None, redo=False))
    stats = cmd_solve(argparse.Namespace(session=str(grasp), output=str(output), overwrite=args.overwrite,
                                         tool_xyzabc=args.tool_xyzabc, z_axis=None, grasp_id=grasp.name,
                                         note=args.note, reference=args.reference, module=args.module))
    worst = max(v['max_dev_mm'] for v in stats.values())
    if worst > MAX_POINT_SPREAD_MM:
        print(f'注意：同一个点在不同照片里最多差 {worst:.2f} mm（> {MAX_POINT_SPREAD_MM} mm）。'
              f'可能是点得不准或模块在夹爪里滑了；可用 pick --redo 重点，再 solve --overwrite。')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('capture', help='one stereo frame + joints; robot is never commanded')
    p.add_argument('session')
    p.add_argument('--arm', default='left', choices=('left', 'right'))
    p.add_argument('--joints', default='topic', choices=('topic', 'sdk', 'manual'),
                   help='topic: running receiver feedback; sdk: read-only SDK04 link (receiver stopped); '
                        'manual: --q-deg')
    p.add_argument('--ros-domain-id', type=int, default=115, help='receiver ROS domain (topic joints)')
    p.add_argument('--q-deg', type=float, nargs=7)
    p.add_argument('--robot-ip', default='192.168.14.190')
    p.add_argument('--device')
    p.add_argument('--head-exposure', type=float, help='set head-stereo V4L2 manual exposure (e.g. 2500)')
    p.add_argument('--head-brightness', type=float, help='set head-stereo V4L2 brightness (e.g. 0)')
    p.set_defaults(fn=cmd_capture)
    p = sub.add_parser('pick', help='click points on rectified pairs')
    p.add_argument('session')
    p.add_argument('--points', nargs='+', default=['head', 'tail'])
    p.add_argument('--only', nargs='*', help='capture directory names to (re)pick')
    p.add_argument('--redo', action='store_true', help='re-pick points already saved')
    p.set_defaults(fn=cmd_pick)
    p = sub.add_parser('solve', help='average in TCP frame and build T_E_A')
    p.add_argument('session')
    p.add_argument('--output')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--tool-xyzabc', type=float, nargs=6, default=DEFAULT_TOOL_XYZABC)
    p.add_argument('--z-axis', type=float, nargs=3, help='TCP-frame insertion axis if no tail point')
    p.add_argument('--grasp-id')
    p.add_argument('--note')
    p.add_argument('--reference', help='earlier contact_frame.json to compare with')
    p.add_argument('--module', default=str(DEFAULT_MODULE), help='keypoints used when >= 3 are picked')
    p.set_defaults(fn=cmd_solve)
    p = sub.add_parser('grasp', help='per grasp: guided captures, click points, solve -> GRASP_DIR/contact_frame.json')
    p.add_argument('grasp_dir')
    p.add_argument('--arm', default='left', choices=('left', 'right'))
    p.add_argument('--joints', default='topic', choices=('topic', 'sdk'))
    p.add_argument('--ros-domain-id', type=int, default=115)
    p.add_argument('--robot-ip', default='192.168.14.190')
    p.add_argument('--device')
    p.add_argument('--head-exposure', type=float, help='set head-stereo V4L2 manual exposure (e.g. 2500)')
    p.add_argument('--head-brightness', type=float, help='set head-stereo V4L2 brightness (e.g. 0)')
    p.add_argument('--min-captures', type=int, default=1,
                   help='1 is enough for A; more poses (rotate 10-30 deg between) check consistency and slip')
    p.add_argument('--tool-xyzabc', type=float, nargs=6, default=DEFAULT_TOOL_XYZABC)
    p.add_argument('--reference', help='earlier grasp contact_frame.json to compare with')
    p.add_argument('--module', default=str(DEFAULT_MODULE),
                   help='module geometry with keypoints to click; empty string = old head/tail picking')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--note')
    p.set_defaults(fn=cmd_grasp)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
