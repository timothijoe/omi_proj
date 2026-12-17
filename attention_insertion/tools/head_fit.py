"""How far the head-stereo chain puts the module from where the wrist chain (marker A) does.

Uses an existing show-a directory (roi.json: q, T_B_A from the wrist chain; head_*_rect.png: raw
rectified frames). The module's visible outline is projected into both rectified images through the
stereo model; a base-frame offset delta of the module is searched so the outline lies on image edges
in both eyes at once (chamfer distance to Canny edges, truncated). delta = head chain - wrist chain
at this spot; with a few spots it becomes a local correction of the head calibration.

  python -m attention_insertion.tools.head_fit local/roi/v2_<time>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..annotation.wrist_a import outline_mask
from ..geometry.cameras import head_stereo_pose_base, head_stereo_project
from ..geometry.module import load_module
from ..geometry.se3 import inverse

TRUNC_PX = 6.
EYES = ('head_left_rect', 'head_right_rect')


class HeadEye:
    """Camera-like adapter for outline_mask: 'camera frame' = the rigid approximation of the stereo
    observation frame (for back-face culling and depth order only); project() goes through the exact
    stereo model (affine + correction field + rectified projection)."""

    def __init__(self, stereo, eye, T_B_C):
        self.stereo, self.eye, self.T_B_C = stereo, eye, T_B_C

    def project(self, p_c):
        p = np.asarray(p_c, float).reshape(-1, 3)
        pb = (self.T_B_C[:3, :3] @ p.T).T + self.T_B_C[:3, 3]
        uv = head_stereo_project(self.stereo, pb)
        return uv[:, :2] if self.eye == 0 else uv[:, 2:]


def outline_pixels(stereo, eye, T_B_A, module, shape, T_B_C):
    cam = HeadEye(stereo, eye, T_B_C)
    to_px = lambda uv: np.round(np.asarray(uv) * 16).astype(np.int32)
    mask = outline_mask(cam, inverse(T_B_C) @ T_B_A, module, to_px, shape)
    v, u = np.nonzero(mask)
    return np.c_[u, v]


def chamfer(dts, stereo, T_B_A, module, delta, T_B_C, shapes):
    T = T_B_A.copy()
    T[:3, 3] = T[:3, 3] + delta
    costs = []
    for eye, dt in enumerate(dts):
        px = outline_pixels(stereo, eye, T, module, shapes[eye], T_B_C)
        costs.append(np.minimum(dt[px[:, 1], px[:, 0]], TRUNC_PX).mean() if len(px) else TRUNC_PX)
    return float(np.mean(costs)), costs


def zoom_overlay(image, px_sets, colors, box, factor=4):
    import cv2
    u0, v0, u1, v1 = box
    out = cv2.resize(image[v0:v1, u0:u1], None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    for px, color in zip(px_sets, colors):
        m = (px[:, 0] >= u0) & (px[:, 0] < u1) & (px[:, 1] >= v0) & (px[:, 1] < v1)
        for u, v in px[m]:
            out[(v - v0) * factor + factor // 2, (u - u0) * factor + factor // 2] = color
    return out


def main(argv=None):
    import cv2
    import marvin_stereo
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('roi_dir')
    p.add_argument('--module')
    p.add_argument('--range-mm', type=float, default=8.)
    args = p.parse_args(argv)
    d = Path(args.roi_dir)
    roi = json.loads((d / 'roi.json').read_text())
    T_B_A = np.array(roi['T_B_A'], float)
    module = load_module(args.module) if args.module else load_module()
    stereo = marvin_stereo.StereoRobot()
    T_B_C = head_stereo_pose_base(stereo)
    images = [cv2.imread(str(d / f'{e}.png')) for e in EYES]
    shapes = [im.shape[:2] for im in images]
    dts = []
    for im in images:
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.), 30, 90)
        dts.append(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3))
    base, base_eyes = chamfer(dts, stereo, T_B_A, module, np.zeros(3), T_B_C, shapes)
    # coarse grid then shrinking pattern search over the base-frame offset (mm)
    best, best_cost = np.zeros(3), base
    for step in (4., 2., 1., .5, .25):
        improved = True
        while improved:
            improved = False
            for axis in range(3):
                for sgn in (-1, 1):
                    cand = best.copy()
                    cand[axis] += sgn * step / 1000
                    if np.abs(cand).max() * 1000 > args.range_mm:
                        continue
                    c, _ = chamfer(dts, stereo, T_B_A, module, cand, T_B_C, shapes)
                    if c < best_cost - 1e-4:
                        best, best_cost, improved = cand, c, True
    _, eyes = chamfer(dts, stereo, T_B_A, module, best, T_B_C, shapes)
    R_CB = inverse(T_B_C)[:3, :3]
    R_AB = T_B_A[:3, :3].T
    print(f'轮廓到边缘平均距离：腕部 A 原样 {base:.2f} px（左 {base_eyes[0]:.2f}，右 {base_eyes[1]:.2f}）'
          f' → 最佳平移后 {best_cost:.2f} px（左 {eyes[0]:.2f}，右 {eyes[1]:.2f}）')
    print('头部链相对腕部链的偏移 delta（mm）：基座系', (best * 1000).round(2).tolist(),
          '；头部相机系（x 右 y 下 z 前）', (R_CB @ best * 1000).round(2).tolist(),
          '；A 系', (R_AB @ best * 1000).round(2).tolist())
    T_fit = T_B_A.copy()
    T_fit[:3, 3] += best
    for eye, (name, im) in enumerate(zip(EYES, images)):
        before = outline_pixels(stereo, eye, T_B_A, module, shapes[eye], T_B_C)
        after = outline_pixels(stereo, eye, T_fit, module, shapes[eye], T_B_C)
        both = np.r_[before, after]
        lo, hi = both.min(0) - 25, both.max(0) + 25
        box = (max(lo[0], 0), max(lo[1], 0), min(hi[0], im.shape[1]), min(hi[1], im.shape[0]))
        cv2.imwrite(str(d / f'{name}_fit_zoom.png'), zoom_overlay(im, [before, after], [(255, 0, 255), (0, 255, 0)], box))
    result = dict(delta_base_mm=(best * 1000).round(3).tolist(), delta_head_camera_mm=(R_CB @ best * 1000).round(3).tolist(),
                  delta_a_mm=(R_AB @ best * 1000).round(3).tolist(), chamfer_px=dict(wrist_a=round(base, 3), fitted=round(best_cost, 3)),
                  q_deg=roi['q_deg'], contact_frame=roi['contact_frame'])
    (d / 'head_fit.json').write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print('图：', d / 'head_left_rect_fit_zoom.png', d / 'head_right_rect_fit_zoom.png', '（品红 = 腕部 A，绿 = 头部边缘拟合）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
