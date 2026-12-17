"""Expiring, one-use authorization for fixed tiny A-axis commissioning only.

Not a learned policy. The standard actor/checkpoint qualification path remains
unchanged. This module cannot connect to ROS/SDK or publish anything by itself.
"""
from pathlib import Path
import json,time
import numpy as np

SCHEMA='omi-a-bounded-commissioning-v1'
STEP_M=.00003
MAX_COMMANDS=60
MAX_SECONDS=30.

def verify_authorization(path,info,cfg,now_ns=None):
    now=time.time_ns() if now_ns is None else int(now_ns)
    d=json.loads(Path(path).read_text())
    if d.get('schema')!=SCHEMA or d.get('operator_watching_confirmed') is not True:raise ValueError('fresh explicit commissioning authorization required')
    if d.get('operator_confirmed_no_contact') is not True:raise ValueError('operator-confirmed no-contact workspace required')
    issued=d.get('issued_ns');expires=d.get('expires_ns')
    if type(issued) is not int or type(expires) is not int or not issued<=now<=expires or not 0<expires-issued<=900_000_000_000:raise ValueError('commissioning authorization expired or invalid')
    if info.get('mode')!='hardware_commissioning':raise ValueError('dedicated commissioning recording run required')
    if not info.get('timing_profile',{}).get('qualified'):raise ValueError('qualified camera timing required for commissioning')
    if d.get('contract')!=cfg.fingerprint or d.get('profile_sha256')!=info.get('profile_sha256') or d.get('timing_profile_sha256')!=info['timing_profile'].get('sha256'):raise ValueError('commissioning authorization contract/profile mismatch')
    if d.get('run_id')!=info.get('run_id'):raise ValueError('commissioning authorization belongs to another run')
    n=d.get('max_commands');seconds=d.get('max_duration_s')
    if type(n) is not int or not 1<=n<=MAX_COMMANDS:raise ValueError('commissioning command budget exceeds fixed limit')
    if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not 0<seconds<=MAX_SECONDS:raise ValueError('commissioning duration exceeds fixed limit')
    if cfg.hz!=10 or STEP_M/cfg.action_translation_m>.05:raise ValueError('unsupported commissioning action contract')
    return d

def consume_authorization(path,output):
    # Retain the original approval and a receipt; never delete or silently reuse it.
    receipt=Path(str(path)+'.used.json')
    try:
        with receipt.open('x') as stream:json.dump(dict(output=str(output),consumed_ns=time.time_ns()),stream)
    except FileExistsError:raise ValueError('commissioning authorization already used') from None

class FixedCommissioningPolicy:
    def __init__(self,cfg,authorization):
        self.cfg=cfg;self.version=0;self.maximum=min(MAX_COMMANDS,int(authorization['max_commands']));self.used=0;self.aborted=False
    def abort(self):self.aborted=True
    def act(self,observation,*,deterministic=True):
        action=np.zeros(6,np.float32)
        if not self.aborted and self.used<self.maximum:
            action[2]=STEP_M/self.cfg.action_translation_m;self.used+=1
        return action
