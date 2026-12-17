"""Build the T_E_A contact-frame file from manual measurements.

E is the receiver TCP. A's origin and z axis can be given in the TCP frame or in
the flange frame (converted through tool_xyzabc). x/y complete a right-handed
frame by a fixed rule: x is the projection of a hint axis (default TCP x)
orthogonal to z, y = z × x.
"""
import datetime
import json
import subprocess
from pathlib import Path

import numpy as np

from ..geometry.se3 import inverse, sdk_xyzabc_to_transform
from ..interfaces.sdk_feedback import CONTACT_SCHEMA

# Receiver TCP used by start_common_live.sh / start_observation_live.sh.
DEFAULT_TOOL_XYZABC = [5.0, 0.0, 200.0, -180.0, -90.0, 0.0]
PARALLEL_LIMIT = 0.95


def unit(v, name):
    v = np.asarray(v, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-9:
        raise ValueError(f'{name} must be a finite nonzero 3-vector')
    return v / np.linalg.norm(v)


def frame_from_axis(origin_m, z_axis, x_hint=(1., 0., 0.), fallback_hint=(0., 1., 0.)):
    """4x4 with given origin and z; x from hint projected orthogonal to z."""
    z = unit(z_axis, 'z axis')
    hint = unit(x_hint, 'x hint')
    if abs(hint @ z) > PARALLEL_LIMIT:
        hint = unit(fallback_hint, 'fallback hint')
    x = unit(hint - (hint @ z) * z, 'x axis')
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = np.asarray(origin_m, dtype=float)
    return T


def contact_transform(position_mm, z_axis, *, measured_in='tcp', tool_xyzabc=DEFAULT_TOOL_XYZABC,
                      x_hint=None):
    """Return T_E_A (metres). Inputs are expressed in the measured_in frame."""
    if measured_in not in ('tcp', 'flange'):
        raise ValueError("measured_in must be 'tcp' or 'flange'")
    p = np.asarray(position_mm, dtype=float) / 1000.
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('position must be three finite values')
    if measured_in == 'tcp':
        return frame_from_axis(p, z_axis, x_hint if x_hint is not None else (1., 0., 0.))
    T_E_F = inverse(sdk_xyzabc_to_transform(tool_xyzabc))
    R = T_E_F[:3, :3]
    # Express everything in E first, so the x/y rule is always relative to TCP axes.
    origin_e = (T_E_F @ np.r_[p, 1.])[:3]
    hint = R @ unit(x_hint, 'x hint') if x_hint is not None else (1., 0., 0.)
    return frame_from_axis(origin_e, R @ unit(z_axis, 'z axis'), hint)


def describe(T_E_A, tool_xyzabc=DEFAULT_TOOL_XYZABC):
    T_F_A = sdk_xyzabc_to_transform(tool_xyzabc) @ T_E_A
    z = T_E_A[:3, 2]
    return dict(origin_in_tcp_mm=(T_E_A[:3, 3] * 1000).round(3).tolist(),
                origin_in_flange_mm=(T_F_A[:3, 3] * 1000).round(3).tolist(),
                axes_in_tcp=dict(x=T_E_A[:3, 0].round(6).tolist(), y=T_E_A[:3, 1].round(6).tolist(),
                                 z=z.round(6).tolist()),
                z_angle_to_tcp_z_deg=float(np.degrees(np.arccos(np.clip(z[2], -1., 1.)))))


def insertion_axis_in_tcp(T_B_E_start, T_B_E_end, min_travel_mm=2.0):
    """Unit TCP-frame direction of the TCP displacement between two SDK poses (mm)."""
    T0, T1 = np.asarray(T_B_E_start, float), np.asarray(T_B_E_end, float)
    delta = T1[:3, 3] - T0[:3, 3]
    travel = float(np.linalg.norm(delta))
    if travel < min_travel_mm:
        raise ValueError(f'TCP moved only {travel:.2f} mm; need >= {min_travel_mm} mm')
    return T0[:3, :3].T @ delta / travel, travel


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def contact_document(T_E_A, *, tool_xyzabc, calib_mode, source, inputs, grasp_id=None, note=''):
    return dict(schema=CONTACT_SCHEMA, T_E_A=np.asarray(T_E_A).tolist(),
                tcp=dict(calib_mode=calib_mode, tool_xyzabc=list(map(float, tool_xyzabc))),
                source=source, inputs=inputs, grasp_id=grasp_id, note=note,
                created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                code_commit=git_commit(), summary=describe(np.asarray(T_E_A), tool_xyzabc))


def write_document(path, document, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f'{path} exists; pass --overwrite to replace it')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=1))
    return path
