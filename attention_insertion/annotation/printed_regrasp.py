"""Estimate grid geometry/blur and each cell brightness without supplying any codeword."""
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
from .coded_regrasp import CodedRegraspEstimator
from .regrasp import RegraspEstimator
from .module_side_check import (
    LOCAL_SEARCH_PX,
    FRONT_TOLERANCE_PX,
    audit_wrist_outer_sides,
    consistent_sides,
    discrepant_front,
    extract_head_metal_side,
    extract_wrist_outer_side,
    front_errors,
    initialize_yaw,
    moderate_front,
    wrist_silhouettes,
    yaw_pose,
)
from scipy.special import ndtr
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Precompute all 200 DICT_4X4_50 candidate 6x6 patterns (50 IDs x 4 rotations) once.
_ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_ARUCO_RENDER = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
_CANDIDATE_PATTERNS = []
_CANDIDATE_META = []
for _cid in range(50):
    _base6 = (_ARUCO_RENDER(_ARUCO_DICT, _cid, 60)[5::10, 5::10] > 0).astype(np.float64)
    for _rot in range(4):
        _CANDIDATE_PATTERNS.append(np.rot90(_base6, _rot).ravel())
        _CANDIDATE_META.append((_cid, _rot))
_CANDIDATE_PATTERNS = np.asarray(_CANDIDATE_PATTERNS, dtype=np.float64)  # (200, 36)
def fit_grid(image,quad):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    base=np.array(quad[[1,2,3,0]],float)
    lo=np.floor(base.min(0)-2).astype(int);hi=np.ceil(base.max(0)+3).astype(int)
    if np.any(lo<0) or np.any(hi>gray.shape[1::-1]) or np.max(hi-lo)>512:
        raise ValueError('marker lattice outside supported image area')
    xx,yy=np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]))
    pts=np.stack([xx,yy],-1).astype('float32')
    target=np.float32([[0,0],[6,0],[6,6],[0,6]])
    def coords(c):return cv2.perspectiveTransform(pts,cv2.getPerspectiveTransform(np.float32(c),target)).astype(float)
    grid=coords(base)
    active=np.all((grid>-.35)&(grid<6.35),axis=-1)
    pixels=gray[yy[active],xx[active]].astype(float)
    bounds=np.arange(7)
    def predict(theta,ret=False):
        xy=coords(base+theta[:8].reshape(4,2))[active]
        w=[np.diff(ndtr((bounds[None,:]-xy[:,j,None])/theta[8+j]),axis=1) for j in range(2)]
        A=(w[1][:,:,None]*w[0][:,None,:]).reshape(len(pixels),36);A=np.column_stack([A,1-A.sum(1)])
        z,_,_,sv=np.linalg.lstsq(A,pixels,rcond=None)
        if ret:return z[:36].reshape(6,6),float(sv[0]/sv[-1])
        return np.r_[A@z-pixels,theta[:8]*7]
    start=np.r_[np.zeros(8),.18,.23];mx=np.r_[np.full(8,2.),.5,.5];mn=np.r_[np.full(8,-2.),.07,.07]
    def jac(th):
        v=predict(th);step=.005
        return np.column_stack([(predict(th+s)-v)/step for s in np.eye(10)*step])
    f=least_squares(predict,start,jac=jac,bounds=(mn,mx),max_nfev=35,loss='soft_l1',f_scale=10)
    z,cond=predict(f.x,True)
    return z,dict(rms=float(np.mean(f.fun[:-8]**2)**.5),condition=cond,corner_delta=np.round(f.x[:8],2).tolist(),blur=np.round(f.x[8:],2).tolist())


def measured_corners(est,img,quad,*,search_radius=3):
 gx,gy=est._gradients(img);ls=[]
 for i in range(4):
  v=quad[(i+1)%4]-quad[i];n=np.array([v[1],-v[0]])/np.linalg.norm(v);u=quad[i]+np.linspace(.17,.83,22)[:,None]*v
  valid,pts=est._edge_points(gx,gy,u,np.tile(n,(len(u),1)),search_radius,True)
  if valid.sum()<5:raise ValueError('edge point count')
  a=pts[valid];m=a.mean(0);_,_,vh=np.linalg.svd(a-m)
  if np.sqrt(((a-m)@vh[-1]) .dot((a-m)@vh[-1])/len(a))>.8:raise ValueError('edge shape')
  ls.append([*vh[-1],-vh[-1]@m])
 a=np.cross(np.roll(ls,1,axis=0),ls);res=a[:,:2]/a[:,2,None]
 if np.max(np.linalg.norm(res-quad,axis=1))>3:raise ValueError('unstable corners')
 return res


def brightness_features(z):
    # Center and normalize from black rim and upper brightness quantile, without the code.
    rim=np.ones((6,6),bool);rim[1:-1,1:-1]=False
    black=np.median(z[rim]);white=np.percentile(z,90)
    v=(z-black)/max(white-black,1)
    vv=np.pad(v,1,mode='constant',constant_values=1)
    return np.stack([vv[j:j+6,i:i+6] for j in range(3) for i in range(3)]+[np.ones_like(v)],axis=2)


def exact_dictionary(levels):
    values=np.rint(np.clip(levels,0,255)).astype(int)
    intensity=np.unique(values)
    d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    solutions=[]
    for i in range(1,len(intensity)):
        margin=int(intensity[i]-intensity[i-1])
        if margin<10:continue
        cells=values>=intensity[i]
        if cells[[0,-1]].any() or cells[:,[0,-1]].any():continue
        result,ident,rotation=d.identify(cells[1:5,1:5].astype('uint8'),0.)
        if result:solutions.append((int(ident),int(rotation),margin))
    if len(solutions)!=1 or solutions[0][:2]!=(4,0):raise ValueError('no unique exact upright code: '+repr(solutions))
    return solutions[0][2]


def forward_decode_dictionary(image, quad):
    """Code-blind forward generative verification over all 200 (50x4) DICT_4X4_50 patterns.

    Step 1: Fit marker corner adjustments and anisotropic Gaussian PSF blur in native pixels
            using 36 unconstrained cell levels (zero codeword prior).
    Step 2: Using the fitted physical blur matrix A, evaluate every one of the 200 (id, rot)
            dictionary patterns under a shared affine illumination plane [inside, ext, x, y]
            requiring positive white-over-black contrast. Accept only if upright ID=4 (4, 0)
            is uniquely best with strong R^2, contrast, and separation from the runner-up.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64) if image.ndim == 3 else image.astype(np.float64)
    base = np.array(quad[[1, 2, 3, 0]], float)
    lo = np.floor(base.min(0) - 3).astype(int)
    hi = np.ceil(base.max(0) + 4).astype(int)
    if np.any(lo < 0) or np.any(hi > gray.shape[1::-1]) or np.max(hi - lo) > 512:
        raise ValueError('marker lattice outside supported image area')
    xx, yy = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
    pts = np.stack([xx, yy], -1).astype('float32')
    target = np.float32([[0, 0], [6, 0], [6, 6], [0, 6]])

    def coords(c):
        return cv2.perspectiveTransform(pts, cv2.getPerspectiveTransform(np.float32(c), target)).astype(float)

    grid = coords(base)
    active = np.all((grid > -0.45) & (grid < 6.45), axis=-1)
    if int(active.sum()) < 64:
        raise ValueError('insufficient native marker pixels')
    pixels = gray[yy[active], xx[active]]
    px_x = (grid[active, 0] - 3.0) / 3.0
    px_y = (grid[active, 1] - 3.0) / 3.0
    bounds = np.arange(7)

    def build_a(theta):
        xy = coords(base + theta[:8].reshape(4, 2))[active]
        w = [np.diff(ndtr((bounds[None, :] - xy[:, j, None]) / theta[8 + j]), axis=1) for j in range(2)]
        a36 = (w[1][:, :, None] * w[0][:, None, :]).reshape(len(pixels), 36)
        ext = np.clip(1.0 - a36.sum(1), 0.0, 1.0)
        return a36, ext

    def residual(theta):
        a36, ext = build_a(theta)
        mat = np.column_stack([a36, ext])
        z, _, _, _ = np.linalg.lstsq(mat, pixels, rcond=None)
        return np.r_[mat @ z - pixels, theta[:8] * 4.0]

    start = np.r_[np.zeros(8), 0.22, 0.30]
    mn = np.r_[np.full(8, -2.5), 0.05, 0.05]
    mx = np.r_[np.full(8, 2.5), 0.90, 0.90]

    def jac(th):
        v = residual(th)
        step = 0.01
        return np.column_stack([(residual(th + s) - v) / step for s in np.eye(10) * step])

    fit = least_squares(
        residual, start, jac=jac, bounds=(mn, mx), max_nfev=18, ftol=1e-3, xtol=1e-3, loss='soft_l1', f_scale=10
    )
    a36, ext = build_a(fit.x)
    inside = 1.0 - ext

    # Project out shared background + linear illumination plane [inside, ext, x, y]
    sub = np.column_stack([inside, ext, px_x, px_y])
    q_mat, _ = np.linalg.qr(sub)
    y_perp = pixels - q_mat @ (q_mat.T @ pixels)
    y_norm2 = float(np.dot(y_perp, y_perp))
    if y_norm2 < 1e-6:
        raise ValueError('no unique exact upright code: flat signal')

    m_all = a36 @ _CANDIDATE_PATTERNS.T  # (N, 200)
    m_perp = m_all - q_mat @ (q_mat.T @ m_all)
    denom = np.sum(m_perp * m_perp, axis=0)
    numer = m_perp.T @ y_perp
    contrast = numer / np.maximum(denom, 1e-12)
    sse = np.where(contrast > 0.0, y_norm2 - (numer * numer) / np.maximum(denom, 1e-12), y_norm2)
    rms = np.sqrt(np.maximum(sse, 0.0) / len(pixels))
    r2 = 1.0 - sse / y_norm2
    order = np.argsort(rms)
    best_i, second_i = int(order[0]), int(order[1])
    best_meta = _CANDIDATE_META[best_i]
    rms_ratio = float(rms[second_i] / max(float(rms[best_i]), 1e-6))
    r2_gap = float(r2[best_i] - r2[second_i])
    best_contrast = float(contrast[best_i])
    best_r2 = float(r2[best_i])

    if (best_meta != (4, 0) or best_contrast < 30.0 or best_r2 < 0.50
            or rms_ratio < 1.07 or r2_gap < 0.06):
        raise ValueError(
            f'no unique exact upright code: best={best_meta} r2={best_r2:.3f} '
            f'gap={r2_gap:.3f} ratio={rms_ratio:.3f} contrast={best_contrast:.1f}'
        )

    refined_quad = (base + fit.x[:8].reshape(4, 2))[[3, 0, 1, 2]]
    return refined_quad, dict(
        decode_r2=best_r2,
        decode_r2_gap=r2_gap,
        decode_rms_ratio=rms_ratio,
        decode_contrast=best_contrast,
        cell_fit_rms=float(rms[best_i]),
        cell_margin=int(round(best_contrast)),
        decode_blur=np.round(fit.x[8:], 3).tolist(),
        corner_delta=np.round(fit.x[:8], 2).tolist(),
    )


class PrintedRegraspEstimator(CodedRegraspEstimator):
    """Use a verified printed reference for localization, independently decode all 200 dictionary codes."""
    def __init__(self,profile,settings,*,verify_long_sides=False):
        super().__init__(profile)
        self.verify_long_sides=verify_long_sides
        self._long_side_images=None
        self._silhouette_observations=[]
        self.shift=float(settings['right_y_px'])
        path=Path(settings['reference']['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=settings['reference']['sha256']:
            raise ValueError('printed reference hash mismatch')
        if not np.isfinite(self.shift):raise ValueError('invalid stereo shift')
        with np.load(path,allow_pickle=False) as data:
            self.printed={n:(data[n+'_patch'],data[n+'_corners']) for n in ('wrist','left','right')}
            self.weights=data['weights']
        if self.weights.shape!=(10,) or not np.isfinite(self.weights).all():raise ValueError('invalid photometric response')

    def _additional_side_observations(self):
        return self._silhouette_observations

    def _body_search_pose(self,triangulated,observed,project):
        pose=super()._body_search_pose(triangulated,observed,project)
        if self._long_side_images is None:
            return pose
        def project_side(t,p,camera):
            return project(t,self.proj.geometry_points_to_a(p),camera)
        if self._moderate_front:
            return self._side_seed.copy()
        pose,self._long_side_yaw=initialize_yaw(self._long_side_images,pose,project_side,self.marker.mean(0))
        return pose

    def estimate(self,images,q_deg,prior_T_E_A):
        if not self.verify_long_sides:
            return super().estimate(images,q_deg,prior_T_E_A)
        return self._estimate_multistage_icp(images,q_deg,prior_T_E_A)

    def _marker_seed_9dof(self, triangulated, observed, project, *, sigma_fk_mm=1.8, max_fk_mm=4.5):
        """Consistent 9-DoF marker anchor seed (6-DoF T_E_A + bounded 3-DoF head FK residual).

        Prevents a legal (<4.0 mm) head-vs-arm residual from being amplified 2.5-3.5x along the
        oblique wrist camera ray into a false >8 mm 6-DoF boundary rejection before multistage ICP,
        while strictly enforcing the exact same +/-8 deg, +/-8 mm, and +/-max_fk_mm bounds.
        """
        center = self.marker.mean(0)

        def pose9(x):
            T = triangulated.copy()
            T[:3, :3] = triangulated[:3, :3] @ Rotation.from_rotvec(x[:3]).as_matrix()
            T[:3, 3] += x[3:6] / 1000.0 + (triangulated[:3, :3] - T[:3, :3]) @ center
            return T, x[6:9] / 1000.0

        def residual9(x):
            T, dt = pose9(x)
            reproj = np.concatenate([
                (project(T, self.marker, name, dt) - quad).ravel()
                for name, quad in observed.items()
            ])
            return np.r_[reproj, x[6:9] / float(sigma_fk_mm)]

        bounds = np.r_[np.full(3, np.deg2rad(8.0)), np.full(3, 8.0), np.full(3, float(max_fk_mm))]
        fit = least_squares(residual9, np.zeros(9), bounds=(-bounds, bounds), loss='soft_l1')
        if not fit.success or np.any(abs(fit.x) > 0.98 * bounds):
            raise ValueError('joint marker initialization reached its boundary')
        self.triangulated_geometry = triangulated @ self.proj.T_A_geometry
        return pose9(fit.x)

    def _estimate_multistage_icp(self,images,q_deg,prior_T_E_A):
        """Coarse-to-fine three-view polarity-aware ICP over full 40 mm metal sides + marker + cap + rear_B."""
        from ..geometry.se3 import inverse, as_transform
        tic = time.perf_counter()
        prior = as_transform(prior_T_E_A).copy()
        self.proj.T_E_A = prior
        self.proj.T_Cw_A = self.C @ prior
        BE = self.proj.arm.tcp(q_deg)
        prediction = self.proj.project(self.marker, q_deg)

        def project(T, p, cam, dt_head_b=None):
            if cam == 'wrist':
                W = self.C @ T
                return self.proj.wrist.project(p @ W[:3, :3].T + W[:3, 3])
            B = self.proj.D @ BE @ T
            pts_b = p @ B[:3, :3].T + B[:3, 3]
            if dt_head_b is not None:
                pts_b = pts_b + dt_head_b
            u = self._head_project(pts_b)
            return u[:, :2] if cam == 'left' else u[:, 2:]

        def project_geom(T, p_geom, cam, dt_head_b=None):
            return project(T, self.proj.geometry_points_to_a(p_geom), cam, dt_head_b)

        observed = {}
        confidence = {}
        for name in ('wrist', 'left', 'right'):
            observed[name], confidence[name] = self._localize(images[name], name, prediction[name])

        # 1. Marker triangulation & consistent 9-DoF marker-only anchor seed
        pc = np.r_[observed['left'].mean(0), observed['right'].mean(0)]
        b_xyz = np.asarray(self.proj.arm.model.predict(pc)['xyz'])
        Di = inverse(self.proj.D)
        Ei = inverse(BE)
        pe = Ei[:3, :3] @ (Di[:3, :3] @ b_xyz + Di[:3, 3]) + Ei[:3, 3]
        T_tri = prior.copy()
        T_tri[:3, 3] = pe - T_tri[:3, :3] @ self.marker.mean(0)
        sigma_fk_mm = 1.8
        max_fk_mm = 4.5
        T_marker, dt_head_init = self._marker_seed_9dof(
            T_tri, observed, project, sigma_fk_mm=sigma_fk_mm, max_fk_mm=max_fk_mm,
        )
        tri_geom = T_tri @ self.proj.T_A_geometry

        grays = {n: cv2.cvtColor(images[n], cv2.COLOR_BGR2GRAY).astype(np.float32) for n in ('wrist', 'left', 'right')}
        grads = {n: self._gradients(images[n]) for n in ('wrist', 'left', 'right')}
        marker_obs = []
        marker_modes = {}
        edge_straightness = {}
        for name in ('wrist', 'left', 'right'):
            gx, gy = grads[name]
            quad = observed[name]
            start_len = len(marker_obs)
            try:
                for k in range(4):
                    a, b = quad[k], quad[(k + 1) % 4]
                    v = b - a
                    normal = np.array([v[1], -v[0]]) / np.linalg.norm(v)
                    uv = a + np.linspace(0.2, 0.8, 18)[:, None] * v
                    valid, pts = self._edge_points(gx, gy, uv, np.tile(normal, (len(uv), 1)), 3, True)
                    pts = pts[valid]
                    if len(pts) < 5:
                        raise ValueError(f'{name}: insufficient black border {k}')
                    centered = pts - pts.mean(0)
                    _, _, vh = np.linalg.svd(centered)
                    straight = float(np.sqrt(np.mean((centered @ vh[-1]) ** 2)))
                    edge_straightness[f'{name}/{k}'] = straight
                    if straight > 0.8:
                        raise ValueError(f'{name}: nonstraight or ambiguous marker border {k}: {straight:.2f}px')
                    marker_obs.append(dict(name=name, part=f'marker{k}', a=self.marker[k], b=self.marker[(k + 1) % 4], pixels=pts))
                marker_modes[name] = 'physical-black-border'
            except ValueError:
                if name == 'wrist' or confidence[name]['ecc'] < 0.88:
                    raise
                del marker_obs[start_len:]
                marker_obs.append(dict(name=name, part='marker_corners', p=self.marker, pixels=quad))
                marker_modes[name] = 'strong-full-pattern-corners'

        other_features = [f for f in self.features if not f[0].startswith('main')]
        z_side = np.linspace(-6.0, -44.0, 26)
        side_geom = {}
        for sign in (-1, 1):
            pts_g = np.column_stack((np.full_like(z_side, sign * 9.1), np.full_like(z_side, 4.75), z_side)) * 0.001
            bot_g = np.column_stack((np.full_like(z_side, sign * 9.1), np.full_like(z_side, -3.75), z_side)) * 0.001
            mid_g = pts_g.copy()
            mid_g[:, 0] = 0.0
            side_geom[sign] = (pts_g, bot_g, mid_g, self.proj.geometry_points_to_a(pts_g))

        # 2. Three-stage coarse-to-fine reprojected ICP over all three views.
        # Softly decouple a bounded head-camera FK/mount residual translation dt_head_b (m, base frame)
        # so wrist-rigid T_E_A is never dragged off the module front edge by far-workspace FK extrapolation,
        # while head stereo still locks wrist optical-axis depth cleanly via the zero-mean Gaussian prior.
        T_curr = T_marker.copy()
        dt_head_curr = dt_head_init.copy()
        stages = (
            (11.0, 9.0, 5.0, 1.5, 35),
            (5.0, 5.0, 4.0, 1.2, 45),
            (2.75, 3.0, 3.5, 1.0, 65),
        )
        final_fit = None
        final_parts = None
        for w_rad, h_rad, c_rad, l_tol, max_nfev in stages:
            obs = list(marker_obs)
            for name in ('wrist', 'left', 'right'):
                gray = grays[name]
                for sign in (-1, 1):
                    pts_g, bot_g, mid_g, pts_a = side_geom[sign]
                    uv = project_geom(T_curr, pts_g, name, dt_head_curr)
                    mid_uv = project_geom(T_curr, mid_g, name, dt_head_curr)
                    if name != 'wrist':
                        # Skip head-camera top-edge fitting on a side whose 3D vertical metal wall
                        # faces the camera (>2.5 px outward projection): the top corner is an interior
                        # metal-to-metal crease rather than the high-contrast outer occluding silhouette.
                        tvec = uv[-1] - uv[0]
                        tlen = float(np.linalg.norm(tvec))
                        if tlen >= 4.0:
                            out_n = np.array([-tvec[1], tvec[0]], dtype=np.float64) / tlen
                            if out_n @ (uv.mean(0) - mid_uv.mean(0)) < 0:
                                out_n = -out_n
                            uv_bot = project_geom(T_curr, bot_g, name, dt_head_curr)
                            if float(np.median(((uv_bot - uv) * out_n).sum(axis=1))) > 2.5:
                                continue
                    res = (
                        extract_wrist_outer_side(gray, uv, mid_uv, z_side, w_rad, line_tol=l_tol)
                        if name == 'wrist'
                        else extract_head_metal_side(gray, uv, mid_uv, z_side, h_rad, line_tol=l_tol)
                    )
                    if res is not None:
                        mask, edge_px, normal, _ = res
                        obs.append(dict(
                            name=name,
                            part=f'main{sign}',
                            p=pts_a[mask],
                            pixels=edge_px[mask],
                            normal=np.tile(normal, (int(mask.sum()), 1)),
                        ))
                gx, gy = grads[name]
                for part, p_a, direction in other_features:
                    u = project(T_curr, p_a, name, dt_head_curr)
                    d = project(T_curr, p_a + direction, name, dt_head_curr) - u
                    nrm = np.c_[-d[:, 1], d[:, 0]]
                    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
                    valid, pixels = self._edge_points(gx, gy, u, nrm, c_rad)
                    if valid.sum() >= 4:
                        obs.append(dict(name=name, part=part, p=p_a[valid], pixels=pixels[valid], normal=nrm[valid]))

            T_base_geom = T_curr @ self.proj.T_A_geometry
            dt_head_base = dt_head_curr.copy()

            def pose_fn(z):
                T_cand = T_base_geom.copy()
                T_cand[:3, :3] = T_base_geom[:3, :3] @ Rotation.from_rotvec(z[:3]).as_matrix()
                T_cand[:3, 3] += z[3:6] / 1000.0
                dt_cand = dt_head_base + z[6:9] / 1000.0
                return T_cand @ self.proj.T_geometry_A, dt_cand

            def parts_fn(z):
                T_cand, dt_cand = pose_fn(z)
                r = {}
                for o in obs:
                    if o['part'] == 'marker_corners':
                        res = (project(T_cand, o['p'], o['name'], dt_cand) - o['pixels']).ravel()
                    elif o['part'].startswith('marker'):
                        u = project(T_cand, np.array([o['a'], o['b']]), o['name'], dt_cand)
                        d = u[1] - u[0]
                        v = o['pixels'] - u[0]
                        res = (d[0] * v[:, 1] - d[1] * v[:, 0]) / np.linalg.norm(d)
                    else:
                        res = np.sum((project(T_cand, o['p'], o['name'], dt_cand) - o['pixels']) * o['normal'], 1)
                    r[f"{o['name']}/{o['part']}"] = res
                return r

            def residual_fn(z):
                T_cand, dt_cand = pose_fn(z)
                d_geom = T_cand @ self.proj.T_A_geometry
                d_rot = Rotation.from_matrix(tri_geom[:3, :3].T @ d_geom[:3, :3]).as_rotvec()
                d_tr = (d_geom[:3, 3] - tri_geom[:3, 3]) * 1000.0
                r = []
                for key, v in parts_fn(z).items():
                    if key.startswith('wrist/main'):
                        sigma = 0.50
                    elif '/main' in key:
                        sigma = 0.85
                    elif '/marker' in key:
                        sigma = 0.75
                    elif 'rear_B' in key:
                        sigma = 0.85
                    else:
                        sigma = 1.20
                    wt = 2.0 if 'marker_corners' in key else 1.0
                    r.extend(v / sigma / np.sqrt(len(v)) * wt)
                return np.r_[r, d_rot / np.radians(8.0), d_tr / 8.0, (dt_cand * 1000.0) / sigma_fk_mm]

            dt_lo = -max_fk_mm - dt_head_base * 1000.0
            dt_hi = max_fk_mm - dt_head_base * 1000.0
            lo_b = np.r_[np.full(3, -np.radians(8.0)), np.full(3, -20.0), dt_lo]
            hi_b = np.r_[np.full(3, np.radians(8.0)), np.full(3, 20.0), dt_hi]
            fit = least_squares(
                residual_fn, np.zeros(9), bounds=(lo_b, hi_b),
                x_scale='jac', loss='soft_l1', f_scale=1.0, max_nfev=max_nfev,
            )
            T_curr, dt_head_curr = pose_fn(fit.x)
            final_fit = fit
            final_parts = parts_fn(fit.x)

        # 3. Quality checks, triangulation bounds, independent wrist metal outer-border audit & held-out tail check
        T = T_curr
        head_fk_res_mm = dt_head_curr * 1000.0
        head_fk_res_norm_mm = float(np.linalg.norm(head_fk_res_mm))
        final_geom = T @ self.proj.T_A_geometry
        angle_from_tri = Rotation.from_matrix(tri_geom[:3, :3].T @ final_geom[:3, :3]).as_rotvec()
        shift_from_tri = final_geom[:3, 3] - tri_geom[:3, 3]
        near_bound = bool(
            np.any(abs(angle_from_tri) >= 0.98 * np.deg2rad(8.0))
            or np.any(abs(shift_from_tri) >= 0.98 * 0.020)
            or np.any(abs(head_fk_res_mm) >= 0.98 * max_fk_mm)
        )

        marker_rms, body_rms, body_count = {}, {}, {}
        for name in ('wrist', 'left', 'right'):
            mv = [v for k, v in final_parts.items() if k.startswith(f'{name}/marker')]
            bv = [v for k, v in final_parts.items() if k.startswith(f'{name}/') and '/marker' not in k]
            marker_rms[name] = float(np.sqrt(np.mean(np.concatenate(mv) ** 2)))
            body_rms[name] = float(np.sqrt(np.mean(np.concatenate(bv) ** 2))) if bv else float('inf')
            body_count[name] = len(bv)

        wrist_audit = audit_wrist_outer_sides(grays['wrist'], T, project_geom, search_radius=8.0, line_tol=1.25)
        wrist_front_vals = [abs(v) for k, v in wrist_audit.items() if k.startswith('front/')]
        wrist_mid_vals = [abs(v) for k, v in wrist_audit.items() if k.startswith('mid/')]
        wrist_sides_ok = (
            len(wrist_mid_vals) == 2
            and max(wrist_mid_vals) <= 2.0
            and (not wrist_front_vals or max(wrist_front_vals) <= 2.0)
        )

        delta_mm = (T[:3, 3] - prior[:3, 3]) * 1000.0
        passed = bool(
            final_fit.success
            and not near_bound
            and np.linalg.norm(delta_mm) < 30.0
            and head_fk_res_norm_mm < 5.0
            and wrist_sides_ok
            and all(
                body_count[n] >= 2
                and body_rms[n] < 2.0
                and marker_rms[n] < (1.7 if n == 'wrist' else 2.0)
                for n in marker_rms
            )
        )
        if passed:
            reason = 'ok'
        elif not wrist_sides_ok:
            reason = f'腕部金属外侧边贴合超限: { {k: round(v, 2) for k, v in wrist_audit.items()} }'
        elif head_fk_res_norm_mm >= 5.0:
            reason = f'头目与腕目跨视角FK残差超限: {head_fk_res_norm_mm:.2f} mm'
        elif near_bound:
            reason = 'final pose reached original triangulation search bounds'
        else:
            reason = 'physical-edge fit, coverage or search range failed quality checks'

        # Held-out black bottom edge audit (identical contract to RegraspEstimator)
        holdout = {}
        x_tail = np.linspace(-3.5, 3.5, 17)
        p_tail = self.proj.geometry_points_to_a(np.c_[x_tail, np.full_like(x_tail, -2.35), np.full_like(x_tail, -75.9)] / 1000.0)
        for name in ('wrist', 'left', 'right'):
            gx, gy = grads[name]
            u = project(T, p_tail, name)
            d = project(T, p_tail + [0.001, 0.0, 0.0], name) - u
            nrm = np.c_[-d[:, 1], d[:, 0]]
            nrm /= np.linalg.norm(nrm, axis=1)[:, None]
            valid, pixels = self._edge_points(gx, gy, u, nrm, 4)
            disp = np.sum((pixels - u) * nrm, 1)[valid]
            holdout[name] = {
                'n': len(disp),
                'median_abs_offset_px': float(np.median(abs(disp))) if len(disp) else None,
                'used_for_fit': False,
                'occlusion_not_inferred': True,
            }
        review_warnings = [
            {'wrist': '腕部', 'left': '头左', 'right': '头右'}[n]
            + f'：黑色端面下沿附近边缘偏差约 {v["median_abs_offset_px"]:.1f} px；请结合遮挡情况查看原图'
            for n, v in holdout.items() if v['n'] >= 6 and v['median_abs_offset_px'] > 2.5
        ]
        return dict(
            quality_scope='localized marker and polarity-verified metal outer borders; tail visibility needs visual review',
            appearance_reference=self.appearance_reference,
            review_warnings=review_warnings,
            T_E_A=T.tolist(),
            quality_passed=passed,
            method='shared-3d-physical-edges-v3',
            marker_rms_px=marker_rms,
            body_rms_px=body_rms,
            body_groups_per_view=body_count,
            wrist_outer_audit_px=wrist_audit,
            edge_group_rms_px={k: float(np.sqrt(np.mean(v * v))) for k, v in final_parts.items()},
            marker_edge_straightness_px=edge_straightness,
            marker_observation_mode=marker_modes,
            held_out_tail=holdout,
            confidence=confidence,
            delta_translation_tcp_mm=delta_mm.tolist(),
            delta_rotation_a_deg=np.degrees(Rotation.from_matrix(prior[:3, :3].T @ T[:3, :3]).as_rotvec()).tolist(),
            head_fk_residual_mm=head_fk_res_mm.tolist(),
            head_fk_residual_norm_mm=head_fk_res_norm_mm,
            near_search_boundary=near_bound,
            elapsed_seconds=time.perf_counter() - tic,
            geometry_or_head_mapping_refitted=False,
            reason=reason,
        )

    def _localize(self,image,name,pred,**kwargs):
        self.reference[name]=self.printed[name]
        quad0,confidence=RegraspEstimator._localize(self,image,name,pred,**kwargs)
        if name=='wrist':
            try:
                quad=measured_corners(self,image,quad0)
            except ValueError as exc:
                if str(exc) not in ('edge shape','unstable corners'):
                    raise ValueError(f'{name}: {exc}') from exc
                refined_q,_=forward_decode_dictionary(image,quad0)
                try:
                    refined=measured_corners(self,image,refined_q)
                except ValueError as grid_error:
                    if str(grid_error) not in ('edge shape','unstable corners'):
                        raise
                    refined=measured_corners(self,image,refined_q,search_radius=1.5)
                if not np.isfinite(refined).all() or max(np.linalg.norm(refined-quad0,axis=1))>3:
                    raise ValueError('wrist: refined corners outside original search bound') from exc
                quad=refined
                confidence=dict(confidence,wrist_grid_initialized_after=str(exc))
            try:
                _,dec=forward_decode_dictionary(image,quad)
            except ValueError as exc:
                raise ValueError(f'{name}: {exc}') from exc
            return quad,dict(confidence,**dec)
        # Head views: decode via code-blind forward generative model on ECC quad first (immune to shadow pull).
        try:
            refined_q,dec=forward_decode_dictionary(image,quad0)
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from exc
        try:
            mc=measured_corners(self,image,refined_q,search_radius=2.5)
            quad=mc if float(np.max(np.linalg.norm(mc-refined_q,axis=1)))<=1.8 else refined_q
        except ValueError:
            quad=refined_q
        return quad,dict(confidence,**dec)

    def calibration_images(self,images):
        right=images['right']
        matrix=np.float32([[1,0,0],[0,1,self.shift]])
        return dict(images,right=cv2.warpAffine(right,matrix,right.shape[1::-1],flags=cv2.INTER_CUBIC))

    def prepare_burst(self,records,q_deg,prior):
        """Rectify paired raw frames and median-combine only a stationary visible marker."""
        from ..vision.ks2a418 import Rectifier
        from ..geometry.se3 import inverse,as_transform
        if len(records)!=8:raise ValueError('eight distinct stationary samples required')
        joints=np.asarray([r['q_deg'] for r in records],float)
        if joints.shape!=(8,7) or not np.isfinite(joints).all() or np.max(np.ptp(np.vstack([joints,q_deg]),axis=0))>.02:
            raise ValueError('robot moved during marker capture')
        stamps=np.array([[r['head_ns'],r['wrist_ns']] for r in records],dtype=np.int64)
        if (np.any(np.diff(stamps,axis=0)<=0) or np.max(np.ptp(stamps,axis=1))>100_000_000
                or np.max(stamps[-1]-stamps[0])>5_000_000_000):
            raise ValueError('invalid camera sequence during marker capture')
        self.proj.T_E_A=as_transform(prior)
        self.proj.T_Cw_A=self.C@self.proj.T_E_A
        pred=self.proj.project(self.marker,q_deg)
        rectifier=Rectifier(self.proj.arm.model)
        frames={n:[] for n in pred}
        corners={n:[] for n in pred}
        for row in records:
            def decode(name):
                buf=np.fromfile(row[name],np.uint8)
                im=cv2.imdecode(buf,cv2.IMREAD_COLOR)
                if im is None:raise ValueError('invalid saved camera JPEG')
                return im
            left,right=rectifier(decode('head'))
            images=dict(left=left,right=right,wrist=self.proj.wrist.undistort(decode('wrist')))
            for name,img in images.items():
                self.reference[name]=self.printed[name]
                quad,_=RegraspEstimator._localize(self,img,name,pred[name])
                corners[name].append(quad)
                frames[name].append(img)
        spans={n:float(np.linalg.norm(np.ptp(pts,axis=0),axis=1).max()) for n,pts in corners.items()}
        if max(spans.values())>=1:raise ValueError(f'marker moved during static capture: {spans}')
        # Eight uint8 samples: select middle order statistics without a float64 stack.
        images={}
        for n,items in frames.items():
            stack=np.stack(items,axis=-1)
            stack.partition((3,4),axis=-1)
            images[n]=np.rint((stack[...,3].astype(np.uint16)+stack[...,4])*.5).astype(np.uint8)
        return self.calibration_images(images),spans
