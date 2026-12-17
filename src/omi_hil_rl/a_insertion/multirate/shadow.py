"""Opt-in observer-side shadow. Snapshots already received sensors, never publishes commands."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
import time

import numpy as np

from attention_insertion.geometry.se3 import inverse
from ..streams import Sample, Store
from . import PERIOD_NS, STATE_DIM
from .layout import WrenchCoverage, average_present, native_vector, window_slot


def snapshot(assembler, audit, run_id):
    """Freeze just the causal 100ms of inputs; heavy FK/CNN work runs in another thread."""
    anchor = audit['anchor_ns']
    lo = anchor - PERIOD_NS
    worker = copy(assembler)
    worker.force = copy(assembler.force)
    worker.low_cache = OrderedDict()
    worker.store = Store()
    topics = ['feedback', *(f'tactile_{s}_{f}' for s in 'ab' for f in ('deformation','shear','depth'))]
    with assembler.store.lock:
        for key in topics:
            worker.store.data[key] = assembler.store.between(key,lo,anchor)
        commands = []
        for sample in assembler.store.data.get('commands', ()):
            if sample.stamp_ns > anchor or sample.received_ns > anchor + assembler.timing.common_lag_ns:
                continue
            if run_id not in sample.value['command_id']:
                sample = Sample(sample.stamp_ns, sample.received_ns, dict(sample.value, action_source='unowned'))
            commands.append(sample)
        worker.store.data['commands'] = commands
    return worker


def make_tick(worker, audit, coverage):
    anchor = audit['anchor_ns']
    if audit['grasp_version']!=worker.grasp_version or audit['force_quality']['force_version']!=worker.force.version:
        raise ValueError('stale shadow grasp or tare')
    state = np.zeros((10,STATE_DIM),np.float32)
    sc = np.zeros(state.shape,np.uint16)
    touch = np.zeros((3,2,5,16,24),np.float32)
    tc = np.zeros(touch.shape[:-2],np.uint16)
    def slot(sample,size):
        return window_slot(sample.stamp_ns,sample.received_ns,[anchor],size,worker.timing.common_lag_ns)
    seen=set()
    for sample in worker.store.data['feedback']:
        ident=sample.value.get('rt_frame', sample.stamp_ns)
        loc=slot(sample,10)
        if loc is None or ident in seen or sample.stamp_ns<worker.history_start_ns:
            continue
        seen.add(ident)
        fields,_,_=worker._raw(sample)
        certain = coverage.update(sample.stamp_ns, sample.value['q_deg'])
        tared = bool((sample.value.get('_force') or {}).get('tare_applied'))
        values,mask=native_vector(fields, certain and tared)
        state[loc[1]]+=values
        sc[loc[1]]+=mask
    for finger,side in enumerate('ab'):
        for field,channel,width in [('deformation',0,2),('shear',2,2),('depth',4,1)]:
            stamps=set()
            for sample in worker.store.data[f'tactile_{side}_{field}']:
                loc=slot(sample,3)
                if loc is None or sample.stamp_ns in stamps or sample.stamp_ns<worker.history_start_ns:
                    continue
                stamps.add(sample.stamp_ns)
                value=np.asarray(sample.value).reshape(16,24,width).transpose(2,0,1)
                if np.isfinite(value).all():
                    key=(loc[1],finger,slice(channel,channel+width))
                    touch[key]+=value
                    tc[key]+=1
    return average_present(state,sc),sc>0,average_present(touch,tc),tc>0


class ObserverShadow:
    def __init__(self, checkpoint, device, app):
        from .model import CachedPolicy
        self.policy=CachedPolicy.load(checkpoint,device)
        contract=self.policy.contract
        scale=[app.cfg.action_translation_m]*3+[app.cfg.action_rotation_rad]*3
        if (contract['profile_sha256']!=app.info['profile_sha256'] or
                contract['timing_sha256']!=app.assembler.timing.sha256 or contract['action_scale']!=scale):
            raise ValueError('shadow checkpoint incompatible with observer profile, timing or action scale')
        self.log=(app.root/f'multirate_shadow_{time.time_ns()}.jsonl').open('x', buffering=1)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='a-bc-shadow')
        self.pending=None
        self.seen=None
        self.skipped=0
        self.coverage=None

    def _infer(self,worker,context,audit,rgb):
        anchor=audit['anchor_ns']
        started = time.perf_counter_ns()
        result=dict(context=context,anchor_ns=anchor)
        try:
            if context != self.policy.context or self.policy.last is None or anchor-self.policy.last > PERIOD_NS*1.5:
                self.coverage = WrenchCoverage(audit, worker.force.friction)
            tick=make_tick(worker,audit,self.coverage)
            pitch=np.degrees(np.arcsin(np.clip(audit['T_B_A'][2][2],-1.,1.))) if self.policy.model.pitch_input else None
            pred=self.policy.step(context,anchor,audit['camera_ns'],rgb,*tick,pitch_deg=pitch)
            result['normalized_a']=pred.tolist()
            result['physical_a']=(pred*self.policy.contract['action_scale']).tolist()
            grasp = np.asarray(audit['T_E_A'])
            tcp_reference = np.asarray(audit['force_quality']['T_B_A_ref']) @ inverse(grasp)
            wire, _ = worker.codec.command(pred, tcp_reference, grasp)
            result['projected_tcp_mm_abc_deg'] = wire.tolist()
        except (ValueError,RuntimeError) as exc:
            self.policy.reset()
            result['rejected']=str(exc)
        result['finished_ns']=time.time_ns()
        result['assembly_and_inference_ms']=(time.perf_counter_ns()-started)/1e6
        self.log.write(json.dumps(result)+'\n')

    def observe(self,app,active,frame):
        if self.pending is not None and self.pending.done():
            self.pending.result()
            self.pending=None
        if active is None or frame is None:
            return
        obs,audit,_=frame
        context=(app.run_id,active['id'],audit['grasp_version'],audit['force_quality']['tare_id'])
        key=(context,audit['anchor_ns'])
        if key==self.seen:
            return
        self.seen=key
        if self.pending is not None:
            self.skipped+=1
            return
        worker=snapshot(app.assembler,audit,app.run_id)
        self.pending=self.pool.submit(self._infer,worker,context,audit,obs['rgb'])

    def close(self):
        self.pool.shutdown(wait=True)
        try:
            if self.pending is not None:
                self.pending.result()
        finally:
            self.log.write(json.dumps(dict(closed=True,skipped_busy=self.skipped))+'\n')
            self.log.close()
