"""Lossless stereo sidecar bags, calibration and causal links to HIL actions.

Images stay in a separate rosbag process, outside the robot control loop. The
existing policy observation/action contract is unchanged. Offline indexes point
to exact SQLite message rows; unmatched/late frames never become valid pairs.
"""
import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import sqlite3
import time
import threading
import uuid

import numpy as np

from .exchange import atomic_json

PREFIX = '/camera/camera'
IMAGES = {side: PREFIX + '/' + side + '/image_rect_raw' for side in ('infra1', 'infra2')}
INFO = [PREFIX + '/' + side + '/camera_info' for side in ('color', 'infra1', 'infra2')]
EXTRINSICS = [PREFIX + '/extrinsics/depth_to_' + side for side in ('color', 'infra1', 'infra2')]
METADATA = [PREFIX + '/' + side + '/metadata' for side in ('color', 'infra1', 'infra2')]
REQUIRED = [*IMAGES.values(), PREFIX+'/color/image_raw', *INFO, *EXTRINSICS]
TOPICS = [*REQUIRED, *METADATA, '/tf', '/tf_static', '/parameter_events',
          '/omi/action/command_trace', '/omi/action/receipt', '/omi/action/manual_decision',
          '/tj/info/eef_left', '/omi/wrist/color/image_roi', '/omi/wrist/metadata',
          *[f'/omi/tactile_grid24x16/{s}/{k}' for s in 'ab'
            for k in ('deformation', 'shear', 'depth', 'metadata', 'status')]]
VERSION = 'omi-stereo-sidecar-v1'
MAX_AGE_NS = 50_000_000
NATIVE_STEREO_WH = (1280, 720)


def require_native_stereo(calibration, size=NATIVE_STEREO_WH):
    for topic in IMAGES.values():
        profile = calibration['image_profiles'][topic]
        if (profile['width'], profile['height']) != tuple(size):
            raise ValueError('new stereo capture requires native '+str(tuple(size))+
                             '; actual '+str((profile['width'], profile['height']))+
                             '; restart observation with --stereo (1280x720x30); no resizing is allowed')
        info = calibration.get('calibration', {}).get(topic.replace('/image_rect_raw','/camera_info'))
        if info and (info['width'], info['height']) != tuple(size):
            raise ValueError('stereo camera_info resolution does not match native frames')


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


class HeaderHistory:
    """Bounded provenance for history built while waiting for the start button."""
    def __init__(self):
        self.values, self.epoch = {}, None

    def update(self, reference, status):
        epoch = status.get('epoch')
        if epoch != self.epoch or (self.values and reference <= max(self.values)):
            self.values.clear()
        self.epoch = epoch
        self.values[reference] = dict(status.get('source_headers', {}))
        self.values = {t: v for t, v in self.values.items() if t >= reference-900_000_000}
        return [self.values.get(reference-(9-slot)*100_000_000) for slot in range(10)]


def header_ns(message):
    return message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec


def preflight(node, timeout=20.):
    """Require live equal-stamp left/right images and nondegenerate calibration."""
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from sensor_msgs.msg import Image, CameraInfo
    from realsense2_camera_msgs.msg import Extrinsics
    from rosidl_runtime_py.convert import message_to_ordereddict
    sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    image_topics = [*IMAGES.values(), PREFIX+'/color/image_raw']
    latest, stamps, subscriptions = {}, {t: set() for t in image_topics}, []
    def receive(topic, message):
        latest[topic] = message
        if topic in stamps:
            stamps[topic].add(header_ns(message))
            if len(stamps[topic]) > 60:
                stamps[topic].remove(min(stamps[topic]))
    try:
        for topic in REQUIRED:
            kind = CameraInfo if topic in INFO else Extrinsics if topic in EXTRINSICS else Image
            subscriptions.append(node.create_subscription(kind, topic,
                lambda message, topic=topic: receive(topic, message),
                latched if topic in EXTRINSICS else sensor))
        until = time.monotonic()+timeout
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.05)
            if (all(t in latest for t in REQUIRED) and all(len(s) >= 5 for s in stamps.values())
                    and stamps[IMAGES['infra1']] & stamps[IMAGES['infra2']]):
                break
        else:
            raise RuntimeError('stereo preflight failed; missing='+str([t for t in REQUIRED if t not in latest])+
                               '; equal_stamp_pairs='+str(len(stamps[IMAGES['infra1']] & stamps[IMAGES['infra2']])))
        for topic in INFO:
            info = latest[topic]
            if info.width <= 0 or info.height <= 0 or info.k[0] <= 0 or info.k[4] <= 0:
                raise ValueError('invalid camera intrinsics: '+topic)
        left, right = (latest[IMAGES[s]] for s in ('infra1', 'infra2'))
        if (left.width, left.height, left.encoding) != (right.width, right.height, right.encoding):
            raise ValueError('left/right image profiles disagree')
        baseline = np.linalg.norm(np.asarray(latest[EXTRINSICS[2]].translation)-
                                  np.asarray(latest[EXTRINSICS[1]].translation))
        if not np.isfinite(baseline) or baseline <= 0:
            raise ValueError('invalid stereo baseline')
        return dict(schema=VERSION, baseline_m=float(baseline),
                    calibration={t: message_to_ordereddict(latest[t]) for t in INFO+EXTRINSICS},
                    image_profiles={t: dict(width=latest[t].width, height=latest[t].height,
                                            encoding=latest[t].encoding, frame_id=latest[t].header.frame_id)
                                    for t in IMAGES.values()},
                    color_image_profile=dict(width=latest[PREFIX+'/color/image_raw'].width,
                        height=latest[PREFIX+'/color/image_raw'].height,encoding='rgb8'),
                    frame_rates_hz={topic:float(1e9/np.median(np.diff(sorted(values))))
                                    for topic,values in stamps.items()},
                    pairing='identical_source_header_ns; not merely nearest received frames')
    finally:
        for subscription in subscriptions:
            node.destroy_subscription(subscription)


def write_qos(path):
    import yaml
    overrides = {}
    for topic in TOPICS:
        transient = topic in EXTRINSICS or topic == '/tf_static'
        overrides[topic] = dict(history='keep_last', depth=100,
            reliability='reliable' if transient else 'best_effort',
            durability='transient_local' if transient else 'volatile')
    Path(path).write_text(yaml.safe_dump(overrides))


def snapshot_cache_bytes(calibration):
    """About 2.5s raw history, rounded up; rosbag has two bounded buffers."""
    profiles = dict(calibration['image_profiles'])
    profiles[PREFIX+'/color/image_raw'] = calibration['color_image_profile']
    rate = 2_000_000  # Wrist ROI, tactile, metadata and ROS serialization margin.
    for topic, profile in profiles.items():
        channels = 3 if profile['encoding'] in ('rgb8','bgr8') else 1
        fps = calibration['frame_rates_hz'][topic]
        rate += profile['width']*profile['height']*channels*fps
    quantum = 16*1024*1024
    return max(quantum, int(np.ceil(rate*2.5/quantum))*quantum)


def index_rows(directory, frames, profiles=None):
    """Pure index builder; frame references identify original CDR bytes."""
    path = Path(directory)/'stereo_index.sqlite3'
    if path.exists():
        raise ValueError('use a new index path')
    with closing(sqlite3.connect(path)) as db:
        db.executescript('''
            CREATE TABLE frames(side TEXT, stamp INTEGER, received INTEGER,
              bag_file TEXT, message_id INTEGER, width INTEGER, height INTEGER,
              encoding TEXT, frame_id TEXT, calibration_match INTEGER);
            CREATE INDEX frame_stamp ON frames(side,stamp);
            CREATE TABLE pairs(stamp INTEGER PRIMARY KEY, left_message INTEGER,
              right_message INTEGER, left_file TEXT, right_file TEXT,
              left_received INTEGER, right_received INTEGER);
        ''')
        with db:
            def checked_frames():
                for frame in frames:
                    profile = (profiles or {}).get(IMAGES[frame[0]])
                    valid = profile is None or all(frame[i] == profile[key] for i, key in
                        ((5, 'width'), (6, 'height'), (7, 'encoding'), (8, 'frame_id')))
                    yield (*frame, int(valid))
            db.executemany('INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?,?)', checked_frames())
            db.execute('''INSERT INTO pairs SELECT l.stamp,l.message_id,r.message_id,
                l.bag_file,r.bag_file,l.received,r.received FROM frames l JOIN frames r
                ON l.stamp=r.stamp AND l.side='infra1' AND r.side='infra2'
                WHERE l.stamp>0 AND l.width=r.width AND l.height=r.height
                AND l.encoding=r.encoding
                AND l.calibration_match=1 AND r.calibration_match=1
                AND (SELECT COUNT(*) FROM frames WHERE side='infra1' AND stamp=l.stamp)=1
                AND (SELECT COUNT(*) FROM frames WHERE side='infra2' AND stamp=r.stamp)=1''')
        counts = dict(db.execute('SELECT side,COUNT(*) FROM frames GROUP BY side'))
        paired = db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]
        return dict(frame_counts=counts, pairs=paired,
                    unmatched_or_ambiguous={s: counts.get(s, 0)-paired for s in IMAGES})


def payload_decoder(directory):
    """Decode losslessly compressed ROS CDR, retaining ordinary sqlite indexes."""
    path = Path(directory)/'raw/metadata.yaml'
    if path.exists():
        import yaml
        metadata = yaml.safe_load(path.read_text())['rosbag2_bagfile_information']
        mode = str(metadata.get('compression_mode') or '').lower()
        kind = str(metadata.get('compression_format') or '').lower()
        if mode == 'message':
            if kind != 'zstd':raise ValueError('unsupported stereo compression: '+str(kind))
            import zstandard
            decoder = zstandard.ZstdDecompressor()
            return lambda data: decoder.decompress(data,max_output_size=64*1024*1024)
        if mode not in ('','none'):
            raise ValueError('unsupported stereo compression mode: '+str(mode))
    return lambda data: data


def bag_frames(directory):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    directory = Path(directory)
    decode = payload_decoder(directory)
    inverse = {topic: side for side, topic in IMAGES.items()}
    for path in sorted((directory/'raw').glob('*.db3')):
        with closing(sqlite3.connect(f'file:{path}?mode=ro', uri=True)) as db:
            query = '''SELECT t.name,m.id,m.timestamp,m.data FROM messages m
                       JOIN topics t ON t.id=m.topic_id WHERE t.name IN (?,?) ORDER BY m.id'''
            for topic, ident, received, data in db.execute(query, tuple(inverse)):
                message = deserialize_message(decode(data), Image)
                yield (inverse[topic], header_ns(message), received, str(path.relative_to(directory)),
                       ident, message.width, message.height, message.encoding, message.header.frame_id)


def choose_pair(stamps, pairs, rgb_stamp, command_ns, max_age_ns=MAX_AGE_NS):
    """Causal in source time AND recorded availability, with explicit age budget."""
    if not rgb_stamp:
        return None, 'missing_rgb_header'
    i = bisect_right(stamps, rgb_stamp)-1
    if i < 0 or rgb_stamp-stamps[i] > max_age_ns:
        return None, 'missing_or_old_stereo_pair'
    pair = pairs[stamps[i]]
    if max(pair['left_received'], pair['right_received']) > command_ns:
        return None, 'pair_received_after_command'
    return stamps[i], None


def link_actions(directory, collection, *, started_ns, stopped_ns):
    """Ten-slot stereo references follow the exact recorded RGB history slots."""
    directory, collection = Path(directory), Path(collection)
    with closing(sqlite3.connect(directory/'stereo_index.sqlite3')) as db:
        db.row_factory = sqlite3.Row
        pairs = {row['stamp']: dict(row) for row in db.execute('SELECT * FROM pairs ORDER BY stamp')}
    stamps = sorted(pairs)
    counters = Counter()
    with (directory/'action_windows.jsonl').open('x') as out:
        for episode in sorted(collection.glob('periodic_episodes/*')):
            observations = {}
            for path in sorted((episode/'observations').glob('*.npz')):
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(str(z['metadata']))
                observations[meta['observation_reference_ns']] = meta
            for path in sorted(episode.glob('[0-9]*.npz')):
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(str(z['metadata']))
                sent = meta['command_send_ns']
                if not started_ns <= sent <= stopped_ns:
                    continue
                reference = meta['observation_reference_ns']
                status = meta.get('observation_status', {})
                history_mask = status.get('history_mask', [False]*10)
                selected, reasons = [], []
                for slot in range(10):
                    observation = (observations.get(reference-(9-slot)*100_000_000, {})
                                   if reference is not None else {})
                    rgb = observation.get('source_headers', {}).get('rgb')
                    history_headers = status.get('history_source_headers', [])
                    if rgb is None and len(history_headers) == 10:
                        rgb = (history_headers[slot] or {}).get('rgb')
                    pair, reason = choose_pair(stamps, pairs, rgb, sent)
                    if not history_mask[slot]:
                        pair, reason = None, 'missing_original_history_slot'
                    selected.append(pair)
                    reasons.append(reason)
                valid = all(x is not None for x in selected)
                counters['actions'] += 1
                counters['complete_stereo_windows'] += int(valid)
                counters['current_stereo_available'] += int(selected[-1] is not None)
                out.write(json.dumps(dict(episode=episode.name, tick=int(path.stem),
                    command_id=meta['command_id'], action_file=str(path.relative_to(collection)),
                    action_source=meta['action_source'], normalized_action=meta['normalized_action'],
                    observation_reference_ns=reference, command_send_ns=sent,
                    stereo_history_header_ns=selected, stereo_history_mask=[p is not None for p in selected],
                    complete_stereo_window=valid, reasons=reasons))+'\n')
    return dict(counters)


def read_pair(directory, stamp):
    """Load exact lossless left/right Images; no ROS publishing or device use."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    from omi_hil_rl.real.ros_topics import decode_image_message
    directory = Path(directory)
    if (directory/'DATA_DELETED.json').exists():
        raise ValueError('this low-resolution stereo source was deleted at user request')
    decode = payload_decoder(directory)
    with closing(sqlite3.connect(directory/'stereo_index.sqlite3')) as db:
        db.row_factory = sqlite3.Row
        pair = db.execute('SELECT * FROM pairs WHERE stamp=?', (stamp,)).fetchone()
    if pair is None:
        raise ValueError('no unique stereo pair at this source timestamp')
    values = []
    for side in ('left', 'right'):
        with closing(sqlite3.connect(f'file:{directory/pair[side+"_file"]}?mode=ro', uri=True)) as db:
            payload = db.execute('SELECT data FROM messages WHERE id=?', (pair[side+'_message'],)).fetchone()[0]
        message = deserialize_message(decode(payload), Image)
        if header_ns(message) != stamp:
            raise ValueError('stereo index/payload timestamp mismatch')
        values.append(decode_image_message(message))
    return tuple(values)


def read_action_window(directory, entry):
    """Reconstruct a new-model BC sample from original bytes without rerecording.

    Callers still split/filter by original episode, as in the current BC path.
    Missing stereo windows are rejected rather than fabricated or zero-filled.
    """
    from .observation_storage import ObservationReader
    directory = Path(directory)
    if not entry['complete_stereo_window'] or not all(entry['stereo_history_mask']):
        raise ValueError('incomplete stereo history; exclude this sample')
    session = json.loads((directory/'stereo_recording.json').read_text())
    collection = directory/session['collection_relative_path']
    metadata, observation = ObservationReader().read(collection/entry['action_file'])
    if metadata['command_id'] != entry['command_id']:
        raise ValueError('action window/source command mismatch')
    frames = [read_pair(directory, stamp) for stamp in entry['stereo_history_header_ns']]
    observation.update(stereo_left=np.stack([pair[0] for pair in frames]),
                       stereo_right=np.stack([pair[1] for pair in frames]))
    return dict(episode=entry['episode'], command_id=entry['command_id'],
                observation=observation,
                action=np.asarray(metadata['normalized_action'], np.float32))


class SnapshotServiceClient:
    """Keep snapshot acknowledgments independent of sensor/audit callbacks."""
    def __init__(self,owner,service_type,service_name):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        self.node=rclpy.create_node('omi_snapshot_client_'+uuid.uuid4().hex[:12],
            context=owner.context,enable_rosout=False)
        self.client=self.node.create_client(service_type,service_name)
        self.executor=SingleThreadedExecutor(context=owner.context)
        self.executor.add_node(self.node)
        self.stop_event=threading.Event();self.error=None
        self.thread=threading.Thread(target=self._spin,name='stereo-snapshot-replies',daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            while not self.stop_event.is_set() and self.node.context.ok():
                self.executor.spin_once(timeout_sec=.05)
        except Exception as exc:
            if not self.stop_event.is_set() and self.node.context.ok():self.error=repr(exc)

    def check(self):
        if self.error is not None:raise RuntimeError('snapshot reply executor failed: '+self.error)

    def wait_for_service(self,timeout_sec):
        self.check();return self.client.wait_for_service(timeout_sec=timeout_sec)

    def call_async(self,request):
        self.check();return self.client.call_async(request)

    def close(self):
        self.stop_event.set();self.executor.wake();self.thread.join(timeout=2.)
        if self.thread.is_alive():raise RuntimeError('snapshot reply executor did not stop')
        self.executor.shutdown(timeout_sec=2.)
        self.node.destroy_node()


class StereoRecording:
    def __init__(self, node, collection, *, directory=None, episode_only=False,
                 required_ir_size=None, topics=None, compression=None):
        from .demo import RawBag
        self.node, self.collection = node, Path(collection)
        ident = datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        self.directory = Path(directory) if directory is not None else self.collection/'stereo_recordings'/ident
        self.directory.mkdir(parents=True, exist_ok=False)
        self.started_ns = node.get_clock().now().nanoseconds
        self.recorder, self.closed = None, False
        self.heartbeats, self.subscriptions, self.armed = {}, [], False
        self.log_position, self.log_tail, self.subscribed = 0, '', set()
        self.episode_only, self.active, self.ending_deadline = episode_only, False, None
        self.snapshot_client, self.pending_snapshot = None, None
        self.snapshot_events, self.next_snapshot = [], 0.
        self.snapshot_failure = None
        try:
            from rclpy.qos import qos_profile_sensor_data
            from realsense2_camera_msgs.msg import Metadata
            for topic in METADATA:
                self.subscriptions.append(node.create_subscription(Metadata, topic,
                    lambda message, topic=topic: self.heartbeats.__setitem__(topic, time.monotonic()),
                    qos_profile_sensor_data))
            calibration = preflight(node)
            if required_ir_size is not None:
                require_native_stereo(calibration, required_ir_size)
            atomic_json(self.directory/'calibration.json', calibration)
            write_qos(self.directory/'qos.yaml')
            cache_bytes = snapshot_cache_bytes(calibration) if episode_only else 8*1024*1024
            if episode_only:
                available = next(int(line.split()[1])*1024 for line in
                    Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
                if available < 2*cache_bytes+512*1024*1024:
                    raise RuntimeError('insufficient RAM for bounded stereo prehistory buffers')
            recorder_name = 'omi_stereo_'+uuid.uuid4().hex[:12]
            self.recorder = RawBag(self.directory, TOPICS if topics is None else topics, qos_overrides=self.directory/'qos.yaml',
                                   max_cache_size=cache_bytes, snapshot_mode=episode_only,
                                   node_name=recorder_name, compression=compression)
            self.manifest = dict(schema=VERSION, collection_relative_path=os.path.relpath(self.collection, self.directory),
                started_ns=self.started_ns, closed=False, topics=TOPICS if topics is None else topics,
                compression=compression or 'none',
                image_pairing='exact_positive_source_header_ns; ambiguous duplicates excluded',
                action_alignment='causal_to_original_rgb_header_and_command_send; ten_slot_history',
                max_source_age_ns=MAX_AGE_NS, timestamps='ROS header and rosbag receive time; no clock offset correction',
                model_contract_changed=False, calibration_file='calibration.json', raw_bag='raw',
                recording_scope='episode_snapshots' if episode_only else 'continuous_probe',
                ram_buffer_bytes=cache_bytes, max_ram_buffer_bytes=2*cache_bytes,
                active_snapshot_interval_seconds=1., post_episode_seconds=1.)
            atomic_json(self.directory/'stereo_recording.json', self.manifest)
            self.wait_recorded()
            self.armed = True
            if episode_only:
                from rosbag2_interfaces.srv import Snapshot
                self.snapshot_type = Snapshot
                self.snapshot_client = SnapshotServiceClient(node,Snapshot,'/'+recorder_name+'/snapshot')
                if not self.snapshot_client.wait_for_service(timeout_sec=10.):
                    raise RuntimeError('stereo snapshot service unavailable')
                # Keep latched calibration before a long idle can evict it.
                import rclpy
                until = time.monotonic()+.25
                while time.monotonic() < until:
                    rclpy.spin_once(node, timeout_sec=.02)
                self._request_snapshot('calibration')
                self._wait_snapshot()
        except BaseException as exc:
            try:
                if self.recorder is not None:
                    self.recorder.close()
            finally:
                manifest = getattr(self, 'manifest', dict(schema=VERSION, started_ns=self.started_ns))
                manifest.update(closed=True, startup_failed=True, error=repr(exc),
                                stopped_ns=node.get_clock().now().nanoseconds)
                atomic_json(self.directory/'stereo_recording.json', manifest)
                for subscription in self.subscriptions:
                    node.destroy_subscription(subscription)
                if self.snapshot_client is not None:
                    self.snapshot_client.close()
            raise

    def _poll_snapshot(self):
        check=getattr(self.snapshot_client,'check',None)
        if check is not None:check()
        if self.pending_snapshot is None:
            return
        if self.pending_snapshot.done():
            result = self.pending_snapshot.result()
            if result is None or not result.success:
                raise RuntimeError('stereo snapshot request failed')
            self.pending_snapshot = None
        elif time.monotonic()-self.pending_started > 2.:
            raise RuntimeError('stereo snapshot service stalled; stopped before buffer history is lost')

    def _request_snapshot(self, reason):
        self._poll_snapshot()
        if self.pending_snapshot is not None:
            return False
        self.pending_started = time.monotonic()
        self.pending_snapshot = self.snapshot_client.call_async(self.snapshot_type.Request())
        self.snapshot_events.append(dict(reason=reason,requested_ns=self.node.get_clock().now().nanoseconds))
        self.next_snapshot = time.monotonic()+1.
        return True

    def _wait_snapshot(self):
        import rclpy
        while self.pending_snapshot is not None:
            rclpy.spin_once(self.node, timeout_sec=.02)
            self._poll_snapshot()

    def begin_episode(self, episode):
        if not self.episode_only:
            return
        self.active, self.ending_deadline = True, None
        self._request_snapshot('episode_start:'+episode)

    def end_episode(self, episode):
        if not self.episode_only:
            return
        self.ending_deadline = time.monotonic()+1.
        self._request_snapshot('episode_stop:'+episode)

    def _snapshot_tick(self):
        self._poll_snapshot()
        now = time.monotonic()
        if self.ending_deadline is not None and now >= self.ending_deadline:
            if self._request_snapshot('post_episode'):
                self.active, self.ending_deadline = False, None
        elif self.active and now >= self.next_snapshot:
            self._request_snapshot('active')

    def drain_tick(self):
        """Flush posthistory while stopped without interrupting audit saving."""
        if self.episode_only and self.snapshot_failure is None:
            try:
                self._snapshot_tick()
            except Exception as exc:
                self.snapshot_failure = repr(exc)

    def wait_recorded(self, timeout=20.):
        until = time.monotonic()+timeout
        while time.monotonic() < until:
            self.check()
            # Never open a live rosbag SQLite DB: even read locks can make the
            # recorder's topic-discovery thread fail with SQLITE_BUSY. Confirm
            # its own subscriptions here; validate stored messages after close.
            if all(t in self.subscribed for t in REQUIRED+METADATA) and all(t in self.heartbeats for t in METADATA):
                print('STEREO_RECORDING_READY: '+str(self.directory), flush=True)
                return
            # Spin only during readiness, before collection can begin.
            import rclpy
            rclpy.spin_once(self.node, timeout_sec=.05)
        raise RuntimeError('stereo raw bag missing required topics; inspect '+str(self.directory/'rosbag.log'))

    def check(self):
        if getattr(self, 'snapshot_failure', None) is not None:
            raise RuntimeError('stereo snapshot failed during stopped-command drain: '+self.snapshot_failure)
        self.recorder.check()
        path = self.directory/'rosbag.log'
        if path.exists():
            with path.open() as stream:
                stream.seek(self.log_position)
                text = self.log_tail+stream.read()
                self.log_position = stream.tell()
            self.subscribed.update(re.findall(r"Subscribed to topic '([^']+)'", text))
            if '[ERROR]' in text:
                raise RuntimeError('stereo rosbag reported an error; inspect '+str(path))
            self.log_tail = text[-512:]
        if self.armed:
            missing = [t for t in METADATA if time.monotonic()-self.heartbeats.get(t, 0) > 1.]
            if missing:
                raise RuntimeError('stereo/color stream metadata silent for 1s: '+str(missing))
        if shutil.disk_usage(self.directory).free < 1_000_000_000:
            raise RuntimeError('stereo recording: less than 1GB free disk space')
        if self.episode_only:
            self._snapshot_tick()

    def close(self):
        if self.closed:
            return
        self.closed = True
        stopped_ns = self.node.get_clock().now().nanoseconds
        try:
            if self.episode_only:
                import rclpy
                while self.ending_deadline is not None and time.monotonic() < self.ending_deadline:
                    rclpy.spin_once(self.node, timeout_sec=.02)
                    self._poll_snapshot()
                self._wait_snapshot()
                if self.active:
                    self._request_snapshot('close_active_episode')
                    self._wait_snapshot()
                atomic_json(self.directory/'snapshot_events.json', self.snapshot_events)
            self.recorder.close()
            coverage = json.loads((self.directory/'raw_recording.json').read_text())
            missing = [t for t in REQUIRED+METADATA if not coverage.get('message_counts', {}).get(t)]
            calibration = json.loads((self.directory/'calibration.json').read_text())
            summary = index_rows(self.directory, bag_frames(self.directory), calibration['image_profiles'])
            summary.update(link_actions(self.directory, self.collection,
                                        started_ns=self.started_ns, stopped_ns=stopped_ns))
            self.manifest.update(closed=True, stopped_ns=stopped_ns, summary=summary,
                                 missing_required_topics=missing,
                                 raw_recorder_returncode=coverage.get('recorder_returncode'))
            files = [*sorted((self.directory/'raw').glob('*.db3')),
                     self.directory/'raw/metadata.yaml', self.directory/'calibration.json',
                     self.directory/'stereo_index.sqlite3', self.directory/'action_windows.jsonl']
            self.manifest['file_sha256'] = {str(p.relative_to(self.directory)): file_digest(p)
                                            for p in files if p.is_file()}
            atomic_json(self.directory/'stereo_recording.json', self.manifest)
            if missing or not summary['pairs']:
                raise RuntimeError('stereo recording incomplete: '+str(missing))
        except BaseException as exc:
            try:
                self.recorder.close()
            finally:
                self.manifest.update(closed=True, stopped_ns=stopped_ns, error=repr(exc))
                atomic_json(self.directory/'stereo_recording.json', self.manifest)
            raise
        finally:
            for subscription in self.subscriptions:
                self.node.destroy_subscription(subscription)
            if self.snapshot_client is not None:
                self.snapshot_client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe-seconds', type=float, default=10.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.probe_seconds <= 120:
        parser.error('probe-seconds must be in (0,120]')
    import rclpy
    rclpy.init()
    node = rclpy.create_node('omi_stereo_recording_probe', enable_rosout=False)
    recording = None
    try:
        # The probe has no action publisher and no connection to the robot SDK.
        recording = StereoRecording(node, args.output, directory=args.output,
                                    required_ir_size=NATIVE_STEREO_WH)
        until = time.monotonic()+args.probe_seconds
        while time.monotonic() < until:
            recording.check()
            rclpy.spin_once(node, timeout_sec=.05)
    finally:
        try:
            if recording is not None:
                recording.close()
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
