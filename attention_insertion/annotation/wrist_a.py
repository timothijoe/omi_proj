"""Per-episode A from the wrist camera: click module keypoints on one raw wrist frame -> T_E_A.

The wrist camera, the TCP and the grasped module all ride on the flange, so the module's pose
in the wrist image depends only on the grasp: no joint angles, no receiver, robot never moved.
T_C_A = inv(T_F_C) @ T_F_E @ T_E_A; the clicks fix T_E_A by fisheye reprojection least squares,
with a weak prior on the previous/assumed T_E_A (the grasp changes by millimetres, not centimetres)
so 4-6 points are enough. The camera looks roughly along the insertion axis, so z_A (how far
the module sticks out) is the weakest direction; solve() reports a 1-sigma per axis.

The clicks are the 'detector'; later a keypoint/SAM detector can feed the same solve().

Clicks: keypoints (e.g. the front corners) and '<edge>_<n>' points anywhere along a module edge.

  python -m attention_insertion.annotation.wrist_a measure local/grasps/ep_<time> \
      [--prior local/grasps/.../contact_frame.json] [--image wrist_raw.png | --source topic]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..geometry.cameras import WRIST_DIR, load_wrist_camera
from ..geometry.module import DEFAULT_MODULE, box_corners, load_module
from ..geometry.roi import box_edges
from ..geometry.se3 import inverse, so3_exp
from .contact_frame import DEFAULT_TOOL_XYZABC, contact_document, describe, write_document

# Keypoints a wrist view from behind/above the module sees (module file names).
# The silver body shows no visible step from the wrist (2026-11-05), so the default is the two front
# corners plus two clicks anywhere on each silver side edge (front segment top edges, module 'edges').
# front_step_top_* is not used: from the wrist it lies ~3 px from front_top_*.
WRIST_POINTS = ('front_top_left', 'front_top_right', 'left_edge_1', 'left_edge_2', 'right_edge_1', 'right_edge_2',
                'silver_end_left', 'silver_end_right')
CLICK_SIGMA_PX = 1.5
MAX_RESIDUAL_PX, MAX_SHIFT_DEG, MAX_SHIFT_MM = 6., 10., 20.   # warn above these (re-click / slipped module)
PRIOR_SIGMA_MM, PRIOR_SIGMA_DEG = 10., 5.


def perturb(T, delta):
    """T @ exp(delta) with delta = (rotvec rad, translation m) in T's own frame."""
    D = np.eye(4)
    D[:3, :3], D[:3, 3] = so3_exp(delta[:3]), delta[3:]
    return T @ D


def model_target(name, module):
    """('point', (3,)) for a keypoint, ('edge', (2, 3)) for '<edge>_<n>' clicks on a module edge, or None."""
    if name in module['keypoints']:
        return 'point', module['keypoints'][name]
    base = name.rsplit('_', 1)[0]
    if base in module.get('edges', {}):
        return 'edge', module['edges'][base]
    return None


def edge_distance(uv, polyline):
    """Pixel distance from uv to a projected (curved, fisheye) edge polyline."""
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    t = np.clip(np.einsum('ij,ij->i', uv - a, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - uv, axis=1)))


def solve(pixels, module, camera, T_F_E, T_E_A_prior, click_sigma_px=CLICK_SIGMA_PX,
          prior_sigma_mm=PRIOR_SIGMA_MM, prior_sigma_deg=PRIOR_SIGMA_DEG):
    """T_E_A from raw wrist clicks {name: (u, v)}: module keypoints (2 residuals each) and
    '<edge>_<n>' clicks anywhere on a module edge (1 residual: distance to the projected edge).

    Returns dict(T_E_A, residual_px {name: px}, sigma_a {x/y/z mm, rx/ry/rz deg}, shift_from_prior).
    """
    targets = {n: model_target(n, module) for n in pixels}
    targets = {n: t for n, t in targets.items() if t is not None}
    n_res = sum(2 if kind == 'point' else 1 for kind, _ in targets.values())
    if not any(kind == 'point' for kind, _ in targets.values()) or n_res < 6:
        raise ValueError('need at least one keypoint and 6 constraints (a keypoint counts 2, an edge click 1)')
    T_C_E = inverse(camera.T_F_C) @ T_F_E
    prior_scale = np.r_[[np.radians(prior_sigma_deg)] * 3, [prior_sigma_mm / 1000] * 3]
    samples = np.linspace(0, 1, 60)[:, None]

    def errors(delta):
        T_C_A = T_C_E @ perturb(T_E_A_prior, delta)
        to_c = lambda p: (T_C_A[:3, :3] @ np.asarray(p, float).reshape(-1, 3).T).T + T_C_A[:3, 3]
        out = {}
        for n, (kind, m) in targets.items():
            uv = np.asarray(pixels[n], float)
            if kind == 'point':
                out[n] = camera.project(to_c(m))[0] - uv
            else:
                line = camera.project(to_c(m[0] + samples * (m[1] - m[0])))
                line = line[np.isfinite(line).all(1)]
                out[n] = np.array([edge_distance(uv, line) if len(line) > 1 else 1e3])
        return out

    def residual(delta):
        r = np.concatenate(list(errors(delta).values())) / click_sigma_px
        return np.r_[np.nan_to_num(r, nan=1e3), delta / prior_scale]

    x, J = levenberg_marquardt(residual, prior_scale)
    cov = np.linalg.inv(J.T @ J)
    sigma = np.sqrt(np.diag(cov))
    T = perturb(T_E_A_prior, x)
    return dict(T_E_A=T, residual_px={n: float(np.linalg.norm(e)) for n, e in errors(x).items()},
                sigma_a=dict(zip(('rx_deg', 'ry_deg', 'rz_deg'), np.degrees(sigma[:3]).round(3).tolist()))
                | dict(zip(('x_mm', 'y_mm', 'z_mm'), (sigma[3:] * 1000).round(3).tolist())),
                shift_from_prior=dict(rot_deg=float(np.degrees(np.linalg.norm(x[:3]))),
                                      translation_a_mm=(x[3:] * 1000).round(3).tolist()))


def levenberg_marquardt(residual, scale, iterations=100):
    """Minimise |residual(x)|^2 from x = 0; numeric Jacobian. Returns (x, Jacobian at x).

    numpy only: scripts/env_ros.sh puts the system numpy 1.26 ahead of the venv's, and the venv's
    SciPy then fails to import (np.long), so SciPy is not used here.
    """
    x = np.zeros(len(scale))
    r = residual(x)
    lam = 1e-3

    def jacobian(x, r):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            step = np.zeros(len(x))
            step[k] = 1e-6 * scale[k]
            J[:, k] = (residual(x + step) - r) / step[k]
        return J

    for _ in range(iterations):
        J = jacobian(x, r)
        A, g = J.T @ J, J.T @ r
        while True:
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            r_new = residual(x + dx)
            if r_new @ r_new < r @ r:
                x, r, lam = x + dx, r_new, max(lam / 10, 1e-9)
                break
            lam *= 10
            if lam > 1e9:
                return x, J
        if np.all(np.abs(dx) < 1e-9 * scale):
            break
    return x, jacobian(x, r)


def overlay(image, camera, T_F_E, T_E_A, module, color=(255, 0, 255), thickness=2, pixels=None):
    """Draw the module outline (and clicked points) at T_E_A on a raw wrist image."""
    import cv2
    out = image.copy()
    T_C_A = inverse(camera.T_F_C) @ T_F_E @ T_E_A
    to_c = lambda p: (T_C_A[:3, :3] @ np.asarray(p, float).T).T + T_C_A[:3, 3]
    for lo, hi in module['segments'].values():
        for edge in box_edges(box_corners(lo, hi)):
            uv = camera.project(to_c(edge))
            uv = uv[np.isfinite(uv).all(1)].astype(np.int32)
            if len(uv) > 1:
                cv2.polylines(out, [uv.reshape(-1, 1, 2)], False, color, thickness)
    for name, p in module['keypoints'].items():
        u, v = camera.project(to_c([p]))[0]
        if np.isfinite([u, v]).all():
            cv2.drawMarker(out, (int(u), int(v)), color, cv2.MARKER_TILTED_CROSS, 10, 1)
    for name, (u, v) in (pixels or {}).items():
        cv2.circle(out, (int(round(u)), int(round(v))), 4, (0, 255, 255), 1)
    return out


def box_faces(lo, hi):
    """[(key, (4, 3) corners in order, outward normal)] of an axis-aligned box. key = (axis, side,
    plane position): coplanar faces of touching boxes share it, so their seam is not an outline."""
    faces = []
    for axis in range(3):
        a, b = [k for k in range(3) if k != axis]
        for side, value in ((-1, lo[axis]), (1, hi[axis])):
            quad = np.zeros((4, 3))
            for i, (sa, sb) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                quad[i, axis] = value
                quad[i, a] = (lo[a], hi[a])[sa]
                quad[i, b] = (lo[b], hi[b])[sb]
            n = np.zeros(3)
            n[axis] = side
            faces.append(((axis, side, round(float(value) * 1e5)), quad, n))
    return faces


def outline_mask(camera, T_C_A, module, to_zoom, shape):
    """Visible outline of the module in the zoomed crop: render each camera-facing box face, far to
    near (painter's order; the segments are disjoint boxes), with an id per surface plane, then mark
    pixels where the visible surface changes - silhouette, creases and steps, no hidden or seam lines."""
    import cv2
    ids = np.zeros(shape, np.uint16)
    planes = {}
    faces = []
    for lo, hi in module['segments'].values():
        for key, quad, n in box_faces(lo, hi):
            qc = (T_C_A[:3, :3] @ quad.T).T + T_C_A[:3, 3]
            if (T_C_A[:3, :3] @ n) @ qc.mean(0) >= 0:          # facing away from the camera
                continue
            faces.append((float(np.linalg.norm(qc.mean(0))), planes.setdefault(key, len(planes) + 1), qc))
    t = np.linspace(0, 1, 24, endpoint=False)[:, None]
    for _, pid, qc in sorted(faces, key=lambda f: -f[0]):
        ring = np.concatenate([qc[i] + t * (qc[(i + 1) % 4] - qc[i]) for i in range(4)])
        uv = camera.project(ring)
        if not np.isfinite(uv).all():
            continue
        cv2.fillPoly(ids, [to_zoom(uv).reshape(-1, 1, 2)], int(pid), cv2.LINE_8, shift=4)
    edge = np.zeros(shape, bool)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:, :] |= ids[1:, :] != ids[:-1, :]
    return edge


def overlay_zoom(image, camera, T_F_E, outlines, center, half=(110, 90), factor=4, pixels=None):
    """Crop around center, upscale, then draw the module's visible outline 1 px wide (1/factor raw px),
    so it does not hide the edge it is checked against (2026-11-06: the 2 px raw box wireframe was
    too wide, and the hidden / seam edges of the touching boxes looked like extra recesses).

    outlines: [(T_E_A, module, BGR colour)]; pixels: clicked points (yellow circles).
    """
    import cv2
    h, w = image.shape[:2]
    u0 = int(np.clip(center[0] - half[0], 0, w - 2 * half[0]))
    v0 = int(np.clip(center[1] - half[1], 0, h - 2 * half[1]))
    out = cv2.resize(image[v0:v0 + 2 * half[1], u0:u0 + 2 * half[0]], None, fx=factor, fy=factor,
                     interpolation=cv2.INTER_CUBIC)
    # raw pixel centre u -> zoomed (u - u0 + 0.5) * factor - 0.5; drawing takes 1/16 px fixed point
    to_zoom = lambda uv: np.round(((uv - [u0, v0] + .5) * factor - .5) * 16).astype(np.int32)
    for T_E_A, module, color in outlines:
        T_C_A = inverse(camera.T_F_C) @ T_F_E @ T_E_A
        out[outline_mask(camera, T_C_A, module, to_zoom, out.shape[:2])] = color
    for u, v in (pixels or {}).values():
        c = to_zoom(np.array([u, v]))
        cv2.circle(out, tuple(int(x) for x in c), 3 * 16, (0, 255, 255), 1, cv2.LINE_AA, shift=4)
    return out


def module_center_px(camera, T_F_E, T_E_A):
    """Raw pixel of the middle of the module (A frame (0, 4, -38) mm)."""
    T = inverse(camera.T_F_C) @ T_F_E @ T_E_A
    return camera.project([T[:3, :3] @ [0, .004, -.038] + T[:3, 3]])[0]


def grab_image(source):
    if source == 'camera':
        from ..vision.daimon_wrist import WristCapture
        cap = WristCapture()
        try:
            return cap.read()[0]
        finally:
            cap.close()
    return grab_topic(source)


def grab_topic(topic, timeout_s=10.):
    """One raw JPEG from wrist_live --publish-jpeg (use while the recorder owns the camera)."""
    import cv2
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CompressedImage
    rclpy.init()
    node, got = Node('wrist_a_grab'), []
    node.create_subscription(CompressedImage, topic, lambda m: got.append(bytes(m.data)), 1)
    try:
        import time
        deadline = time.monotonic() + timeout_s
        while not got and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not got:
        raise SystemExit(f'no frame on {topic} in {timeout_s:.0f} s (is wrist_live --publish-jpeg running?)')
    return cv2.imdecode(np.frombuffer(got[0], np.uint8), cv2.IMREAD_COLOR)


class Picker:
    """Click keypoints on a 2x crop of the raw image around the prior module outline."""
    ZOOM = 2.

    def __init__(self, image, guide, names, module_points_px):
        import base64
        import tkinter as tk
        import cv2
        self.cv2, self.tk, self.b64 = cv2, tk, base64
        self.names, self.result, self.current = list(names), {}, None
        pts = np.array([p for p in module_points_px.values() if np.isfinite(p).all()])
        h, w = image.shape[:2]
        cu, cv = pts.mean(0) if len(pts) else (w / 2, h / 2)
        self.half = (300, 210)
        self.u0 = int(np.clip(cu - self.half[0], 0, w - 2 * self.half[0]))
        self.v0 = int(np.clip(cv - self.half[1], 0, h - 2 * self.half[1]))
        crop = lambda im: im[self.v0:self.v0 + 2 * self.half[1], self.u0:self.u0 + 2 * self.half[0]]
        self.views = [cv2.resize(crop(im), None, fx=self.ZOOM, fy=self.ZOOM, interpolation=cv2.INTER_CUBIC)
                      for im in (image, guide)]
        self.show_guide = False
        self.hint = module_points_px
        self.root = tk.Tk()
        self.root.title('腕部点 A：点当前点，Enter 确认，n 跳过，r 重做，g 切换先验外形，Esc 结束')
        self.canvas = tk.Canvas(self.root, width=self.views[0].shape[1], height=self.views[0].shape[0],
                                cursor='crosshair')
        self.canvas.pack()
        self.canvas.bind('<Button-1>', self.click)
        self.status = tk.Label(self.root, justify='left', anchor='w', font=('Monospace', 12))
        self.status.pack(fill='x')
        for key, fn in (('<Return>', self.accept), ('n', self.skip), ('r', self.redo),
                        ('g', self.toggle), ('<Escape>', self.quit)):
            self.root.bind(key, lambda e, fn=fn: fn())
        self.photos = [self.photo(v) for v in self.views]
        self.draw()

    def photo(self, bgr):
        ok, png = self.cv2.imencode('.png', bgr)
        return self.tk.PhotoImage(data=self.b64.b64encode(png.tobytes()))

    def to_view(self, u, v):
        return (u - self.u0) * self.ZOOM, (v - self.v0) * self.ZOOM

    def click(self, event):
        if self.names:
            self.current = [self.u0 + event.x / self.ZOOM, self.v0 + event.y / self.ZOOM]
            self.draw()

    def accept(self):
        if self.names and self.current:
            self.result[self.names.pop(0)] = self.current
            self.current = None
            self.draw()

    def skip(self):
        if self.names:
            self.names.pop(0)
            self.current = None
            self.draw()

    def redo(self):
        self.current = None
        self.draw()

    def toggle(self):
        self.show_guide = not self.show_guide
        self.draw()

    def quit(self):
        self.root.destroy()

    def draw(self):
        c = self.canvas
        c.delete('all')
        c.create_image(0, 0, anchor='nw', image=self.photos[int(self.show_guide)])
        for name, (u, v) in self.result.items():
            x, y = self.to_view(u, v)
            c.create_oval(x - 4, y - 4, x + 4, y + 4, outline='cyan', width=2)
            c.create_text(x, y - 14, text=name, fill='cyan')
        if self.names and self.names[0] in self.hint and np.isfinite(self.hint[self.names[0]]).all():
            x, y = self.to_view(*self.hint[self.names[0]])
            c.create_rectangle(x - 10, y - 10, x + 10, y + 10, outline='magenta', dash=(3, 3))
        if self.current:
            x, y = self.to_view(*self.current)
            c.create_line(x - 12, y, x + 12, y, fill='red', width=2)
            c.create_line(x, y - 12, x, y + 12, fill='red', width=2)
        if self.names:
            text = f'当前点：{self.names[0]}（品红虚框 = 先验位置，仅供参考）  剩余 {len(self.names)}'
        else:
            text = '点完了，Esc 结束'
        self.status.config(text=text + f'\n已点：{", ".join(self.result) or "无"}   g = 显示/隐藏先验外形')

    def run(self):
        self.root.mainloop()
        return self.result


def cmd_measure(args):
    import cv2
    from ..interfaces.sdk_feedback import load_contact_frame
    out = Path(args.grasp_dir)
    target = out / 'contact_frame.json'
    if target.exists() and not args.overwrite:
        raise SystemExit(f'{target} exists; pass --overwrite or use a new directory')
    out.mkdir(parents=True, exist_ok=True)
    module = load_module(args.module)
    from ..geometry.corrected_fk import CorrectedArm
    arm = CorrectedArm('left', args.tool_xyzabc)   # only T_F_E and the MDH check; joints are not needed
    camera = load_wrist_camera(arm, args.wrist_calibration)
    prior = load_contact_frame(args.prior)['T_E_A']
    image = cv2.imread(args.image) if args.image else grab_image(args.source)
    if image is None:
        raise SystemExit('no wrist image')
    cv2.imwrite(str(out / 'wrist_raw.png'), image)
    T_F_E = arm.T_F_E
    T_C_A = inverse(camera.T_F_C) @ T_F_E @ prior
    hint = {n: camera.project([(T_C_A[:3, :3] @ p) + T_C_A[:3, 3]])[0] for n, p in module['keypoints'].items()}
    for name, (a, b) in module.get('edges', {}).items():     # suggested spots at 1/3 and 2/3 along the edge
        for k, f in ((1, 1 / 3), (2, 2 / 3)):
            hint[f'{name}_{k}'] = camera.project([T_C_A[:3, :3] @ (a + f * (b - a)) + T_C_A[:3, 3]])[0]
    path = out / 'wrist_points.json'
    if path.exists() and not args.repick:
        pixels = json.loads(path.read_text())['pixels']
    else:
        guide = overlay(image, camera, T_F_E, prior, module, thickness=1)
        print('在腕部图上依次点模块已知点（左/右 = 从模块后方朝插口看，左 = +x_A）；看不清按 n 跳过，至少 3 个：')
        print('  front_top_*：模块最前沿（银色梯形最上边）的左/右角；')
        print('  left_edge_1/2、right_edge_1/2：银色上表面左/右侧边上任意两处（取上半段，两点相隔远一些），不必对准某个角')
        print('  silver_end_*：银色结束、黑色开始那条交界线的左/右端（距前沿 70.5 mm）')
        pixels = Picker(image, guide, [n for n in args.points if model_target(n, module)], hint).run()
        path.write_text(json.dumps(dict(schema='attention-wrist-points-v1', pixel_domain='raw',
                                        image='wrist_raw.png', pixels=pixels), indent=1))
    r = solve(pixels, module, camera, T_F_E, prior,
              prior_sigma_mm=args.prior_sigma_mm, prior_sigma_deg=args.prior_sigma_deg)
    T = r['T_E_A']
    print('重投影残差 px：', {k: round(v, 2) for k, v in r['residual_px'].items()})
    print('1σ 不确定度（A 系）：', r['sigma_a'])
    print('相对先验：', r['shift_from_prior'])
    shift = r['shift_from_prior']
    if (max(r['residual_px'].values()) > MAX_RESIDUAL_PX or shift['rot_deg'] > MAX_SHIFT_DEG
            or np.linalg.norm(shift['translation_a_mm']) > MAX_SHIFT_MM):
        print(f'注意：残差 > {MAX_RESIDUAL_PX} px 或相对先验变化 > {MAX_SHIFT_DEG}° / {MAX_SHIFT_MM} mm，'
              '可能点错了点或模块在夹爪里明显滑动；看 wrist_check.png，必要时加 --repick 重点')
    cv2.imwrite(str(out / 'wrist_check.png'),
                overlay(overlay(image, camera, T_F_E, prior, module, (0, 200, 255), 1), camera, T_F_E, T, module,
                        pixels=pixels))
    cv2.imwrite(str(out / 'wrist_check_zoom.png'),
                overlay_zoom(image, camera, T_F_E, [(T, module, (255, 0, 255))], module_center_px(camera, T_F_E, T),
                             pixels=pixels))
    inputs = dict(method='wrist_keypoint_pnp', image=str((out / 'wrist_raw.png').resolve()),
                  points=str(path.resolve()), prior=str(args.prior), module=args.module,
                  wrist_calibration=str(args.wrist_calibration),
                  residual_px={k: round(v, 3) for k, v in r['residual_px'].items()},
                  sigma_a=r['sigma_a'], shift_from_prior=r['shift_from_prior'],
                  prior_sigma=dict(mm=args.prior_sigma_mm, deg=args.prior_sigma_deg))
    note = args.note or (f'腕部单目点选 {len(r["residual_px"])} 个模块已知点 + 先验，'
                         f'残差最大 {max(r["residual_px"].values()):.2f} px；z_A 1σ {r["sigma_a"]["z_mm"]:.1f} mm。')
    doc = contact_document(T, tool_xyzabc=args.tool_xyzabc, calib_mode='measure', source='wrist_keypoints',
                           inputs=inputs, grasp_id=out.name, note=note)
    print(json.dumps(describe(T, args.tool_xyzabc), indent=1, ensure_ascii=False))
    print('wrote', write_document(target, doc, args.overwrite), ' 检查图：', out / 'wrist_check.png',
          '（橙 = 先验，品红 = 新 A，黄圈 = 点击）；细线放大图：', out / 'wrist_check_zoom.png')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('measure', help='grab/load a wrist frame, click keypoints, write GRASP_DIR/contact_frame.json')
    m.add_argument('grasp_dir')
    m.add_argument('--prior', default='local/grasps/v2_20261105_111118/contact_frame_keypoints.json',
                   help='contact_frame.json to start from (previous grasp)')
    m.add_argument('--image', help='existing raw 1920x1080 wrist image instead of grabbing one')
    m.add_argument('--source', default='camera',
                   help="'camera' (direct; stop wrist_live first) or a CompressedImage topic, "
                        "e.g. /omi/wrist/color/jpeg")
    m.add_argument('--points', nargs='+', default=list(WRIST_POINTS))
    m.add_argument('--repick', action='store_true', help='ignore saved wrist_points.json')
    m.add_argument('--module', default=str(DEFAULT_MODULE))
    m.add_argument('--wrist-calibration', default=str(WRIST_DIR))
    m.add_argument('--tool-xyzabc', type=float, nargs=6, default=DEFAULT_TOOL_XYZABC)
    m.add_argument('--prior-sigma-mm', type=float, default=PRIOR_SIGMA_MM)
    m.add_argument('--prior-sigma-deg', type=float, default=PRIOR_SIGMA_DEG)
    m.add_argument('--overwrite', action='store_true')
    m.add_argument('--note')
    m.set_defaults(fn=cmd_measure)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
