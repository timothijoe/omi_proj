"""Export one tick per row, with independently timed sensor samples and causal masks.

The RGB pixels are the original three rectified A-region crops at the recorded
anchors. Raw MCAP is used for feedback, receipts and tactile fields. No ROS
nodes, devices or publishers are constructed.
"""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
import json
from pathlib import Path
import tempfile

import numpy as np
from attention_insertion.geometry.joint_friction import PositionDirection
from ..config import Config
from ..streams import Assembler, Sample, Store
from . import PERIOD_NS, SCHEMA, STATE_DIM
from .files import digest, new_directory
from .layout import WrenchCoverage, native_vector, window_slot, average_present


def read(path):
    return json.loads(path.read_text())


def tactile_array(msg, width):
    shape = (16, 24, width)
    if (msg.height, msg.width) != shape[:2] or msg.encoding != f'32FC{width}':
        raise ValueError('unexpected tactile field layout')
    raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(16, msg.step)
    dtype = '>f4' if msg.is_bigendian else '<f4'
    return np.ascontiguousarray(raw[:, :24*width*4]).view(dtype).reshape(shape).transpose(2, 0, 1)


def bag_window(bags, start, end):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    touch_topics = {f'/omi/tactile_grid24x16/{side}/{name}': (finger, channel, width)
                    for finger, side in enumerate('ab')
                    for name, channel, width in [('deformation', 0, 2), ('shear', 2, 2), ('depth', 4, 1)]}
    sdk, receipt = '/tj/info/sdk_feedback', '/omi/action/receipt'
    for bag in bags:
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'),
                    rosbag2_py.ConverterOptions('', ''))
        reader.set_filter(rosbag2_py.StorageFilter(topics=[sdk, receipt, *touch_topics]))
        reader.seek(int(start))
        while reader.has_next():
            topic, raw, received = reader.read_next()
            if received > end:
                break
            if topic in touch_topics:
                msg = deserialize_message(raw, Image)
                stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
                f, c, width = touch_topics[topic]
                yield 'touch', stamp, received, (f, c, tactile_array(msg, width))
            else:
                row = json.loads(deserialize_message(raw, String).data)
                if topic == sdk:
                    yield 'feedback', row['host_ns'], received, row
                elif row.get('accepted') and row.get('status') in ('queue_accepted', 'velocity_zero_stopped'):
                    yield 'command', row['timestamp_ns'], received, row


class NativeState:
    """Replay the collection-time A-frame estimators from the bound grasp and tare."""
    def __init__(self, run, info, cfg, audit):
        self.asm = Assembler(cfg, info['profile'], force_profile=info['force_pipeline']['profile'],
                             timing_profile=info['timing_profile']['path'])
        self.asm.accepted_sources = ('human', 'policy')
        self.asm.T_E_A = np.asarray(audit['T_E_A'])
        self.asm.grasp_version = audit['grasp_version']
        self.first = audit['force_quality']
        tare = None
        if self.first['tare_id'] is not None:
            tare = read(run/'force'/'tares'/(self.first['tare_id']+'.json'))['result']
            if (tare['grasp_version'] != self.asm.grasp_version or
                    tare['force_profile_sha256'] != self.asm.force.profile_sha256 or
                    not np.allclose(tare['joint_offset_nm'], self.first['tare_tau_nm'])):
                raise ValueError('tare does not match recorded grasp / force contract')
        self.asm.force.tare = tare
        self.asm.force.version = self.first['force_version']
        self.seeded = False
        self.coverage = WrenchCoverage(audit, self.asm.force.friction)
        self.cfg = cfg

    def sample(self, stamp, received, fb):
        a = self.asm
        if a.last_feedback_message_ns is not None and stamp <= a.last_feedback_message_ns:
            return None
        # Before the first audited feedback frame, the pre-window friction
        # direction is unknown. Never use a later archived sign for an earlier tick.
        is_seed = stamp == self.first['host_ns']
        if is_seed and a.force.friction is not None:
            direction = np.asarray(self.first['direction'])
            q = np.asarray(fb['q_deg'])
            lo = PositionDirection(a.force.friction.direction.deadband, direction.copy())
            lo.extreme = q - lo.deadband*(direction <= 0)
            a.force.friction.direction = lo
        a.ingest_feedback(fb, received)
        s = a.store.at('feedback', stamp)
        if a.feedback_unavailable_reason or s is None or s.stamp_ns != stamp:
            self.seeded = False
            return None
        if is_seed:
            self.seeded = True
        fields_now, _, _ = a._raw(s)
        certain = self.seeded and a.force.tare is not None
        certain = self.coverage.update(stamp, fb['q_deg']) and certain
        return native_vector(fields_now, certain)


def verify_interval_labels(assembler, feedback, commands, transitions, supported, actions):
    """Check the 200 Hz rotation composition and action ownership from receiver timestamps."""
    assembler.store = Store()
    assembler.store.data['commands'] = [Sample(r['timestamp_ns'], rx, r) for rx, r in commands]
    assembler.store.data['feedback'] = [Sample(stamp, rx, value)
                                        for stamp, rx, value in sorted(feedback, key=lambda item: item[0])]
    for i, row in enumerate(transitions):
        if not supported[i]:
            continue
        label, audit = assembler.interval_action(row['start_ns'], row['end_ns'])
        if (audit['command_ids'] != row['audit']['command_ids'] or
                audit['pure_human'] != row['audit']['pure_human'] or
                not np.allclose(label, actions[i], atol=2e-6, rtol=1e-6)):
            raise ValueError(f'action label reconstruction mismatch at decision {i}')


def reconstruct_native(run, info, cfg, tr, audit, anchors, supplement):
    """Reconstruct timed input channels without assigning rewards or episode eligibility."""
    first = audit[0]
    lag = info['timing_profile']['document']['common_lag_ns']
    state = np.zeros((len(tr),10,STATE_DIM),np.float32)
    counts = np.zeros(state.shape,np.uint16)
    touch = np.zeros((len(tr),3,2,5,16,24),np.float32)
    touch_counts = np.zeros(touch.shape[:-2],np.uint16)
    observed = {r['feedback_ns']:r for r in audit}
    seen_feedback = set()
    referenced_ids = {c['id'] for t in tr for c in t['audit'].get('commands', [])}
    feedback, receipts = [], {cid:r for cid,r in supplement.items() if cid in referenced_ids}
    seen_touch = set()
    for kind, stamp, rx, v in bag_window(sorted((run/'raw_bag').glob('*.mcap')),
                                         anchors[0]-300_000_000, tr[-1]['end_ns']+lag):
        if kind=='feedback':
            identity = v.get('rt_frame', stamp)
            if identity not in seen_feedback:
                feedback.append((stamp,rx,v))
                seen_feedback.add(identity)
        elif kind=='command':
            receipts[v['command_id']] = (rx,v)
        else:
            f,c,arr=v
            slot=window_slot(stamp,rx,anchors,3,lag)
            identity=(f,c,stamp)
            if slot is not None and identity not in seen_touch and np.isfinite(arr).all():
                seen_touch.add(identity)
                i,j=slot
                touch[i,j,f,c:c+len(arr)] += arr
                touch_counts[i,j,f,c:c+len(arr)] += 1

    commands=sorted(receipts.values(),key=lambda item:item[1]['timestamp_ns'])
    stamps=[r['timestamp_ns'] for _,r in commands]
    native=NativeState(run, info, cfg, first)
    asm=native.asm
    if asm.timing.sha256 != info['timing_profile']['sha256'] or digest(Path(info['profile'])) != info['profile_sha256']:
        asm.close()
        raise ValueError('calibration or timing profile hash mismatch')
    parity=[]
    source_counts = np.zeros((len(tr), 10), np.uint16)
    try:
        # Keep reception/source time separately. Receipt information used for
        # a feedback row must have arrived by its decision deadline.
        for stamp,rx,fb in sorted(feedback,key=lambda item:item[1]):
            slot=window_slot(stamp,rx,anchors,10,lag)
            deadline=anchors[slot[0]]+lag if slot is not None else stamp
            j=bisect_right(stamps,stamp)-1
            while j>=0 and commands[j][0]>deadline:
                j-=1
            asm.store.data.pop('commands',None)
            if j>=0:
                crx,cmd=commands[j]
                if info['run_id'] in cmd['command_id'] and ':home:' not in cmd['command_id']:
                    asm.ingest_receipt(cmd,crx)
            result=native.sample(stamp,rx,fb)
            if result is None or slot is None:
                continue
            v,m=result
            state[slot]+=v
            counts[slot]+=m
            source_counts[slot]+=1
            if stamp in observed and m[:6].all():
                parity.append(float(np.max(abs(v[:6]-np.asarray(observed[stamp]['force_quality']['wrench_a'])))))
    finally:
        asm.close()

    return state, counts, touch, touch_counts, source_counts, parity, asm, feedback, commands, receipts


def export_episode(run, entry, output, supplement, reviewed_ids=()):
    info = read(run/'run.json')
    cfg = Config(**{f.name:info['config'][f.name] for f in fields(Config) if f.name in info['config']})
    if cfg.hz != 10 or cfg.image_size != 128 or (info.get('evaluation_only') and entry['id'] not in reviewed_ids):
        raise ValueError('expected 10 Hz training collection with 128 px A crops')
    episode = run/'episodes'/entry['id']
    tr = read(episode/'transitions.json')
    audit = read(episode/'observation_audit.json')[:-1]
    anchors = np.array([r['anchor_ns'] for r in audit], np.int64)
    if not len(tr) or not np.array_equal(anchors,[t['start_ns'] for t in tr]) or not np.all(np.diff(anchors)==PERIOD_NS):
        raise ValueError('unexpected decision clock')
    first = audit[0]
    if any(r['grasp_version'] != first['grasp_version'] or r['force_quality']['tare_id'] != first['force_quality']['tare_id']
           or not np.allclose(r['T_E_A'], first['T_E_A']) for r in audit):
        raise ValueError('grasp/tare changed during episode')
    state, counts, touch, touch_counts, source_counts, parity, asm, feedback, commands, receipts = reconstruct_native(
        run, info, cfg, tr, audit, anchors, supplement)
    with np.load(episode/'episode.npz',allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']))
        rgb=z['observation_rgb'][:-1]
        actions=z['actions']
    if rgb.shape!=(len(tr),3,3,128,128) or meta['episode_id']!=episode.name or meta['grasp_version']!=first['grasp_version']:
        raise ValueError('episode identity / RGB layout mismatch')
    camera_ns=np.asarray([r['camera_ns'] for r in audit])
    if (camera_ns>anchors[:,None]).any() or not all(r['exposure_alignment_qualified'] for r in audit):
        raise ValueError('unqualified camera timestamps')
    nominal=np.asarray([r['audit']['physical_nominal_a'] for r in tr])
    scale=np.array([cfg.action_translation_m]*3+[cfg.action_rotation_rad]*3)
    if not np.allclose(actions*scale, nominal, atol=1e-8,rtol=1e-5):
        raise ValueError('A action labels disagree with command integration')
    receipt_ok=[]
    for row in tr:
        ok=bool(row['valid'] and row['audit']['commands'])
        for cmd in row['audit']['commands']:
            found=receipts.get(cmd['id'])
            if found is None:
                ok=False
            elif found[1]['action_source']!=cmd['source'] or not np.array_equal(found[1]['wire_action'],cmd['wire']):
                raise ValueError('receipt provenance mismatch')
        receipt_ok.append(ok)
    verify_interval_labels(asm, feedback, commands, tr, receipt_ok, actions)
    average_present(state, counts)
    average_present(touch, touch_counts)
    tare_id = first['force_quality']['tare_id']
    if tare_id is None and (not source_counts.any() or counts[:,:,:6].any() or
                            any(r['force_quality'].get('tare_applied') for r in audit)):
        raise ValueError(f'{episode.name}: inconsistent untared recording')
    if tare_id is not None and (not parity or max(parity)>.02):
        raise ValueError(f'{episode.name}: reconstructed A wrench disagrees with stored anchors: {max(parity,default=None)}')
    target=output/(episode.name+'.npz')
    with tempfile.NamedTemporaryFile(dir=output,suffix='.npz') as tmp:
        np.savez(tmp, rgb=rgb, camera_ns=camera_ns, state=state,state_count=counts,touch=touch,touch_count=touch_counts,
                 anchors=anchors,actions=actions,receipt_ok=np.asarray(receipt_ok),
                 pitch_deg=np.degrees(np.arcsin(np.clip(np.asarray([r['T_B_A'][2][2] for r in audit]),-1.,1.))),
                 human=np.asarray([r['audit']['pure_human'] for r in tr]),
                 policy=np.asarray([r['audit']['command_sources']==['policy'] for r in tr]),
                 feedback_count=source_counts,grasp=meta['grasp_version'],tare_id=tare_id or '',
                 success=meta['success'],id=episode.name,schema=SCHEMA)
        tmp.flush()
        # Atomic link will not replace an existing episode.
        target.hardlink_to(tmp.name)
    return dict(id=episode.name,grasp=meta['grasp_version'],ticks=len(tr),accepted=sum(receipt_ok),
                wrench_checks=len(parity),max_wrench_diff=max(parity,default=None),feedback_samples=int(counts[:,:,24].sum()),
                wrench_coverage=float((counts[:,:,0]>0).mean()),tactile_samples_per_field=touch_counts.sum(axis=(0,1)).tolist(),
                sha256=digest(target))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--reviewed-episodes',type=Path,help='explicit run-bound list of archived episode IDs approved for offline analysis/training')
    args=p.parse_args()
    run=args.run.resolve()
    rows=[r for r in read(run/'episodes.json') if r.get('rl_episode_exported')]
    reviewed_ids=()
    if args.reviewed_episodes:
        selection=read(args.reviewed_episodes)
        reviewed_ids=tuple(selection['episodes'])
        if selection['run_id']!=read(run/'run.json')['run_id'] or not reviewed_ids or len(set(reviewed_ids))!=len(reviewed_ids):
            raise ValueError('invalid reviewed episode selection')
        if set(reviewed_ids)-{row['id'] for row in rows}:
            raise ValueError('reviewed episode absent or invalid')
        rows=[row for row in rows if row['id'] in reviewed_ids]
    if not rows:
        raise ValueError('no exported episodes')
    missing_ids=set()
    # Held commands may start before a bag window. The separate operator-side
    # audit carries the receiver timestamp and exact wire command.
    for entry in rows:
        folder=run/'episodes'/entry['id']
        tr=read(folder/'transitions.json')
        missing_ids.update(c['id'] for t in tr[:5] for c in t['audit']['commands'])
    supplemental={}
    if (run/'audit.jsonl').exists():
        with (run/'audit.jsonl').open('rb') as f:
            for line in f:
                if line.startswith(b'{"kind": "receipt"'):
                    event=json.loads(line)
                    r=event['value']
                    if r['command_id'] in missing_ids and r.get('accepted') and r.get('status') in ('queue_accepted','velocity_zero_stopped'):
                        supplemental[r['command_id']]=(event['received_ns'],r)
    with new_directory(args.output) as output:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(export_episode,run,row,output,supplemental,reviewed_ids) for row in rows]
            reports=[job.result() for job in futures]
        info=read(run/'run.json')
        manifest=dict(schema=SCHEMA,run_id=info['run_id'],profile_sha256=info['profile_sha256'],
                      timing_sha256=info['timing_profile']['sha256'],action_scale=[info['config']['action_translation_m']]*3+
                      [info['config']['action_rotation_rad']]*3,episodes=reports)
        if args.reviewed_episodes:
            manifest['review_sha256']=digest(args.reviewed_episodes)
            manifest['evaluation_source']=bool(info.get('evaluation_only'))
        (output/'dataset.json').write_text(json.dumps(manifest,indent=2))
    print('exported',len(reports),'episodes',sum(r['ticks'] for r in reports),'ticks')


if __name__=='__main__':
    main()
