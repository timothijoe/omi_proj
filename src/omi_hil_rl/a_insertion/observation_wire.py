"""Versioned local observer/actor packets. No pickle, ROS, SDK or optimization."""
from io import BytesIO
import json,zipfile
import numpy as np
from .contracts import validate_observation
from .replay import OBS_KEYS
from .multirate.packet import NATIVE_FIELDS, check_native

SCHEMA='omi-a-observation-packet-v1'
MAX_BYTES=4_000_000


def encode_packet(obs,metadata,cfg):
    validate_observation(obs,cfg);meta=dict(metadata,schema=SCHEMA,contract=cfg.fingerprint)
    check_native(obs,meta)
    keys=[*OBS_KEYS,*(k for k in NATIVE_FIELDS if k in obs)]
    b=BytesIO();np.savez(b,**{k:obs[k] for k in keys},metadata=json.dumps(meta))
    data=b.getvalue()
    if len(data)>MAX_BYTES:raise ValueError('observation packet exceeds size bound')
    return data


def decode_packet(data,cfg):
    if not 0<len(data)<=MAX_BYTES:raise ValueError('invalid observation packet size')
    try:
        with zipfile.ZipFile(BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist())>MAX_BYTES:raise ValueError('uncompressed observation packet too large')
        with np.load(BytesIO(data),allow_pickle=False) as f:
            meta=json.loads(str(f['metadata']));obs={k:f[k].copy() for k in [*OBS_KEYS,*(k for k in NATIVE_FIELDS if k in f)]}
    except (zipfile.BadZipFile,OSError,EOFError,KeyError,TypeError) as exc:raise ValueError('malformed observation packet: '+str(exc)) from exc
    if meta.get('schema')!=SCHEMA or meta.get('contract')!=cfg.fingerprint:raise ValueError('observation packet contract mismatch')
    validate_observation(obs,cfg)
    for k in ['anchor_ns','produced_ns','grasp_version','force_version','sequence']:
        if type(meta.get(k)) is not int or meta[k]<0:raise ValueError('invalid packet metadata '+k)
    check_native(obs,meta)
    return obs,meta
