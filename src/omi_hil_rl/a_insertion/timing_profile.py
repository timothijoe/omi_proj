"""Explicit timestamp calibration slot. Defaults are unqualified host timing.
A measured profile can correct source stamps; setting nonzero delays never
qualifies data automatically. This module does not estimate/guess real delays.
"""
from pathlib import Path
import hashlib,json
from attention_insertion.vision.three_camera import REPO

DEFAULT_TIMING_PROFILE=REPO/'configs/a_insertion_timing_v1.json'

class TimingProfile:
    def __init__(self,path=DEFAULT_TIMING_PROFILE,*,camera_profile_sha256=None):
        self.path=Path(path).resolve();raw=self.path.read_bytes();self.sha256=hashlib.sha256(raw).hexdigest();self.document=json.loads(raw)
        d=self.document
        if d.get('schema')!='omi-a-timing-profile-v1':raise ValueError('unsupported timing profile')
        self.common_lag_ns=d['common_lag_ns'];self.feedback_delay_ns=d['feedback_delay_ns'];self.camera_delay_ns=d['camera_delay_ns']
        for value in [self.common_lag_ns,self.feedback_delay_ns,*self.camera_delay_ns.values()]:
            if type(value) is not int or not 0<=value<=500_000_000:raise ValueError('timing delays must be bounded integer nanoseconds')
        if set(self.camera_delay_ns)!={'head','wrist'}:raise ValueError('both physical camera streams required')
        self.camera_selection_margin_ns=d.get('camera_selection_margin_ns',dict(head=0,wrist=0))
        if set(self.camera_selection_margin_ns)!={'head','wrist'}:raise ValueError('both camera selection margins required')
        for value in self.camera_selection_margin_ns.values():
            if type(value) is not int or not 0<=value<=500_000_000:raise ValueError('camera selection margins must be bounded integer nanoseconds')
        self.camera_delay_bounds_ns=d.get('camera_delay_bounds_ns')
        if self.camera_delay_bounds_ns is not None:
            if set(self.camera_delay_bounds_ns)!={'head','wrist'}:raise ValueError('both camera delay bounds required')
            for name,bounds in self.camera_delay_bounds_ns.items():
                if not isinstance(bounds,list) or len(bounds)!=2 or any(type(v) is not int or not 0<=v<=500_000_000 for v in bounds):raise ValueError('invalid camera delay bounds')
                if not bounds[0]<=self.camera_delay_ns[name]<=bounds[1]:raise ValueError('camera delay outside declared bounds')
                if self.camera_selection_margin_ns[name]<self.camera_delay_ns[name]-bounds[0]:raise ValueError('camera selection margin does not cover delay uncertainty')
        if self.common_lag_ns<max([self.feedback_delay_ns,*self.camera_delay_ns.values()]):raise ValueError('common observation lag is shorter than camera delay')
        self.qualified=d.get('qualified') is True
        if self.qualified:
            if d.get('camera_profile_sha256')!=camera_profile_sha256:raise ValueError('timing calibration belongs to another camera profile')
            proof=d.get('evidence') or {}
            if not isinstance(proof.get('path'),str) or not proof['path']:raise ValueError('timing evidence missing')
            p=REPO/proof['path']
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=proof.get('sha256'):raise ValueError('timing evidence missing or hash mismatch')
            evidence=json.loads(p.read_text())
            if evidence.get('exposure_and_action_alignment_validated') is not True or str(evidence.get('source','')).startswith('SYNTHETIC'):raise ValueError('timing evidence is not an actual alignment qualification')
    def anchor(self,now_ns):return int(now_ns)-self.common_lag_ns
    def camera_stamp(self,name,header_ns):return int(header_ns)-self.camera_delay_ns[name]
    def camera_query_stamp(self,name,anchor_ns):return int(anchor_ns)-self.camera_selection_margin_ns[name]
    def feedback_stamp(self,header_ns):return int(header_ns)-self.feedback_delay_ns
    @property
    def terminal_guard_ns(self):
        # Camera host-age gate is 150ms. Add the largest declared extra delay
        # beyond the point correction and 20ms scheduling margin.
        extra=max(self.camera_delay_bounds_ns[n][1]-self.camera_delay_ns[n] for n in self.camera_delay_ns) if self.camera_delay_bounds_ns else 0
        return 150_000_000+extra+20_000_000
    def terminal_source_check(self,audit,stop_ns):
        bounds=self.camera_delay_bounds_ns or {n:[d,d] for n,d in self.camera_delay_ns.items()}
        stamps={'wrist':audit['camera_ns'][0],'head':audit['camera_ns'][1]}
        oldest={n:stamp-(bounds[n][1]-self.camera_delay_ns[n]) for n,stamp in stamps.items()}
        return dict(accepted_stop_ns=int(stop_ns),estimated_oldest_camera_after_stop_ms={n:(stamp-stop_ns)/1e6 for n,stamp in oldest.items()},
                    all_after_stop=all(stamp>stop_ns for stamp in oldest.values()),feedback_after_stop=audit['feedback_ns']>stop_ns,
                    basis='Declared camera delay bounds and actual accepted stop; not hardware exposure timestamps')
    def manifest(self):return dict(path=str(self.path),sha256=self.sha256,document=self.document,qualified=self.qualified)
