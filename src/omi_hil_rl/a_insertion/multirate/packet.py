"""Native-rate inputs on observer packets. No command or SDK access."""
import numpy as np

from . import PERIOD_NS, SCHEMA, STATE_DIM
from .layout import PITCH_INPUT, WrenchCoverage
from .shadow import make_tick, snapshot

NATIVE_FIELDS = {
    'native_state': ((10, STATE_DIM), np.float32),
    'native_state_mask': ((10, STATE_DIM), np.bool_),
    'native_touch': ((3, 2, 5, 16, 24), np.float32),
    'native_touch_mask': ((3, 2, 5), np.bool_),
}


def check_native(obs, meta):
    keys = set(obs).intersection(NATIVE_FIELDS)
    if not keys and 'native_schema' not in meta:
        return
    if meta.get('native_schema') != SCHEMA or keys != NATIVE_FIELDS.keys():
        raise ValueError('incomplete native observation')
    for key, (shape, dtype) in NATIVE_FIELDS.items():
        value = obs[key]
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError('invalid native observation field ' + key)
    for key in ('episode_id','tare_id'):
        if not isinstance(meta.get(key),str) or not meta[key]:
            raise ValueError('missing native observation identity ' + key)


class NativePacketSource:
    def __init__(self):
        self.context = self.last = self.coverage = None

    def build(self, app, obs, audit, episode_id):
        force = audit['force_quality']
        if not force['tare_applied'] or not force['tare_id']:
            raise ValueError('a current force tare is required for native packets')
        anchor = audit['anchor_ns']
        context = (app.run_id, episode_id, audit['grasp_version'], force['force_version'], force['tare_id'])
        worker = snapshot(app.assembler, audit, app.run_id)
        if context != self.context or anchor != self.last + PERIOD_NS:
            self.coverage = WrenchCoverage(audit, worker.force.friction)
        try:
            tick = make_tick(worker, audit, self.coverage)
        except (ValueError, RuntimeError):
            self.context = None
            raise
        self.context, self.last = context, anchor
        return dict(obs, **dict(zip(NATIVE_FIELDS,tick))), dict(native_schema=SCHEMA,episode_id=episode_id,tare_id=force['tare_id'])


def matches_active(meta, control):
    return (meta.get('native_schema') == SCHEMA and control.get('phase') == 'active'
            and bool(control.get('episode_id')) and meta['episode_id'] == control['episode_id']
            and meta['grasp_version'] == control.get('grasp_version')
            and meta['force_version'] == control.get('force_version')
            and meta['tare_id'] == control.get('tare_id'))


def packet_action(policy, obs, meta):
    check_native(obs, meta)
    if meta.get('native_schema') != SCHEMA:
        raise ValueError('missing native tick')
    context = (meta['run_id'], meta['episode_id'], meta['grasp_version'], meta['force_version'], meta['tare_id'])
    if getattr(policy, 'contract', {}).get('pitch_input') == PITCH_INPUT:
        from ..rewards import SLICES
        from attention_insertion.geometry.se3 import as_transform
        joints = SLICES['q']
        q = obs['state'][-1, joints]
        if not obs['state_mask'][-1, joints].all() or not np.isfinite(q).all():
            raise ValueError('measured joint state missing for A-axis elevation')
        transform = policy.pitch_arm.tcp(np.rad2deg(q.astype(float))) @ as_transform(meta['T_E_A'])
        pitch = float(np.degrees(np.arcsin(np.clip(transform[2, 2], -1., 1.))))
        return policy.step(context,meta['anchor_ns'],meta['camera_ns'],obs['rgb'],
                           *(obs[k] for k in NATIVE_FIELDS),pitch_deg=pitch)
    return policy.step(context,meta['anchor_ns'],meta['camera_ns'],obs['rgb'],*(obs[k] for k in NATIVE_FIELDS))
