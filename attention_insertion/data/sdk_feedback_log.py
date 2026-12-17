"""Raw /tj/info/sdk_feedback log: one JSON line per received message.

Each line is {"receive_ns": host receive time, "msg": original message}.
The message is stored unchanged so A-frame features can be recomputed later
(new T_E_A, confirmed sign convention) without re-collecting.
"""
import json
from pathlib import Path

import numpy as np

from ..interfaces.sdk_feedback import a_frame_sample

LOG_NAME = 'sdk_feedback.jsonl'
META_NAME = 'sdk_feedback_meta.json'


class FeedbackLogWriter:
    def __init__(self, directory, meta):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / META_NAME).write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        self.file = open(self.directory / LOG_NAME, 'w', encoding='utf-8')
        self.count = self.invalid = 0
        self.first_ns = self.last_ns = None

    def write(self, receive_ns, payload):
        """payload: the message's JSON text, stored verbatim (not re-encoded)."""
        msg = json.loads(payload)
        self.file.write('{"receive_ns":%d,"msg":%s}\n' % (receive_ns, payload))
        self.count += 1
        self.invalid += not msg.get('valid', False)
        self.first_ns = receive_ns if self.first_ns is None else self.first_ns
        self.last_ns = receive_ns

    def flush(self):
        self.file.flush()

    def summary(self):
        span = (self.last_ns - self.first_ns) / 1e9 if self.count > 1 else 0.
        return dict(messages=self.count, invalid=self.invalid, seconds=span,
                    rate_hz=(self.count - 1) / span if span > 0 else None)

    def close(self):
        self.file.close()
        meta = json.loads((self.directory / META_NAME).read_text())
        meta['summary'] = self.summary()
        (self.directory / META_NAME).write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def read_log(directory):
    with open(Path(directory) / LOG_NAME, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def a_frame_series(records, contact, arm_model=None, payload=None, friction=None):
    """Offline A-frame conversion of a raw log; invalid samples stay NaN with a reason."""
    n = len(records)
    out = dict(receive_ns=np.zeros(n, np.int64), rt_frame=np.full(n, -1, np.int64),
               wrench_a=np.full((n, 6), np.nan), T_B_A=np.full((n, 4, 4), np.nan),
               valid=np.zeros(n, bool), reason=[])
    for i, record in enumerate(records):
        sample = a_frame_sample(record["msg"], contact, arm_model, payload, friction)
        out['receive_ns'][i] = record['receive_ns']
        if sample.get('rt_frame') is not None:
            out['rt_frame'][i] = sample['rt_frame']
        out['valid'][i] = sample['valid']
        out['reason'].append(sample['reason'])
        if sample['valid']:
            out['wrench_a'][i] = sample['wrench_a']
            out['T_B_A'][i] = sample['T_B_A']
    return out
