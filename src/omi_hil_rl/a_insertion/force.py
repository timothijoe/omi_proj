"""Sequential joint-torque compensation and explicit, versioned free-space tare.
No SDK, motion, automatic contact inference or training. All raw values retained.
"""
from pathlib import Path
import copy,hashlib,json,threading
from functools import wraps
import numpy as np
from attention_insertion.geometry.joint_friction import FrictionCompensator
from attention_insertion.geometry.payload import PayloadModel
from attention_insertion.vision.three_camera import REPO

DEFAULT_FORCE_PROFILE=REPO/'configs/a_insertion_force_v1.json'

def _locked(fn):
    @wraps(fn)
    def wrapped(self,*args,**kwargs):
        with self.lock:return fn(self,*args,**kwargs)
    return wrapped

class ForcePipeline:
    def __init__(self,arm,*,profile=DEFAULT_FORCE_PROFILE,friction=None,payload=None):
        self.lock=threading.RLock();self.latest=None
        self.arm=arm;self.profile_path=Path(profile).resolve();self.document=json.loads(self.profile_path.read_text())
        if self.document.get('schema')!='omi-a-force-profile-v1':raise ValueError('unsupported force profile')
        self.profile_sha256=hashlib.sha256(self.profile_path.read_bytes()).hexdigest();self.parameters={}
        def load(kind,override):
            entry=self.document.get(kind)
            if override is None and not entry:return None
            path=Path(override).resolve() if override else (REPO/entry['path']).resolve()
            raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
            if override is None and digest!=entry['sha256']:raise ValueError(kind+' parameter hash mismatch')
            self.parameters[kind]=dict(path=str(path),sha256=digest,document=json.loads(raw),override=override is not None)
            return self.parameters[kind]['document']
        self.friction_document=load('friction',friction);payload_doc=load('payload',payload)
        if self.friction_document:
            for key in ['direction_nm','viscous_nm_per_dps']:
                value=np.asarray(self.friction_document[key],float)
                if value.shape!=(7,) or not np.isfinite(value).all():raise ValueError('invalid friction vector '+key)
        if self.friction_document and self.friction_document.get('arm')!=arm.arm:raise ValueError('friction arm mismatch')
        self.friction=FrictionCompensator(self.friction_document) if self.friction_document else None
        self.payload=PayloadModel(payload_doc,arm) if payload_doc else None
        self.version=0;self.tare=None;self.invalid_reason='not_tared';self.last_stamp=None;self.last_tool=None

    def manifest(self):
        return dict(schema='omi-a-force-manifest-v1',method='joint_residual_friction_tare_v1',profile=str(self.profile_path),
                    profile_sha256=self.profile_sha256,profile_document=self.document,parameters=copy.deepcopy(self.parameters),
                    field_qualified=False,qualification_note='Candidate compensation; current controller dynamic/sign/scale validation pending',
                    no_additional_lowpass=True)

    @_locked
    def invalidate(self,reason,*,reset_direction=False):
        self.version+=1;self.tare=None;self.invalid_reason=reason
        if reset_direction:
            self.last_stamp=None
            if self.friction_document:self.friction=FrictionCompensator(self.friction_document)

    @_locked
    def process(self,feedback,velocity):
        stamp=int(feedback['host_ns']);q=np.asarray(feedback['q_deg'],float);raw=np.asarray(feedback['ext_torque'],float)
        if q.shape!=(7,) or raw.shape!=(7,) or not np.isfinite(np.r_[q,raw]).all():raise ValueError('nonfinite/bad joint force input')
        if self.last_stamp is not None and stamp<=self.last_stamp:raise ValueError('out-of-order force feedback')
        reasons=[]
        if self.last_stamp is not None and stamp-self.last_stamp>250_000_000:
            self.invalidate('feedback_gap',reset_direction=True);reasons.append('feedback_gap')
        tool=feedback.get('controller_tool');dyna=tool.get('tool_dyna') if isinstance(tool,dict) else None
        tool_key=json.dumps(dyna) if dyna is not None and np.asarray(dyna).shape==(10,) and np.isfinite(np.asarray(dyna,float)).all() else None
        if self.last_stamp is not None and tool_key!=self.last_tool:self.invalidate('controller_tool_changed',reset_direction=True)
        self.last_stamp=stamp;self.last_tool=tool_key
        friction_tau=np.zeros(7);friction_state={};direction=np.zeros(7)
        if self.friction is not None:
            # Position direction must advance even while the derivative warms up.
            friction_tau,friction_state=self.friction.step(q,[0.]*7 if velocity is None else velocity,stamp,feedback.get('reference_joint_deg'))
            direction=np.asarray(friction_state['direction']);reasons.extend(friction_state['untrusted_reasons'])
            if np.any(direction==0):reasons.append('direction_uninitialized')
        if velocity is None:reasons.append('velocity_unavailable')
        if feedback.get('reference_joint_deg') is None:reasons.append('reference_unavailable')
        if tool is None:reasons.append('controller_tool_unavailable')
        residual=np.zeros(7);payload_applied=False
        if self.payload is not None:
            match=self.payload.controller_tool_matches(tool)
            if match is not True:reasons.append('payload_tool_unverified' if match is None else 'payload_tool_mismatch')
            else:residual=self.payload.residual(q);payload_applied=True
        if friction_tau.shape!=(7,) or residual.shape!=(7,) or not np.isfinite(np.r_[friction_tau,residual]).all():raise ValueError('invalid compensation torque')
        before_tare=raw-friction_tau-residual
        tare_tau=np.zeros(7)
        if self.tare is None:reasons.append(self.invalid_reason)
        else:
            if tool_key!=self.tare['tool_key']:reasons.append('tare_tool_mismatch')
            else:
                # A validity boundary must not create a force discontinuity.
                tare_tau=np.asarray(self.tare['joint_offset_nm'])
                if np.max(abs(q-np.array(self.tare['q_deg'])))>self.document['tare_max_joint_delta_deg']:reasons.append('tare_pose_range_exceeded')
            if any(self.tare['direction_unknown']):reasons.append('direction_unknown_at_tare')
        # Loading a candidate/performing tare is not a field calibration.
        reasons.append('parameters_not_field_qualified')
        corrected=before_tare-tare_tau
        result=dict(raw_tau_nm=raw.tolist(),friction_tau_nm=friction_tau.tolist(),payload_residual_tau_nm=residual.tolist(),
                    pre_tare_tau_nm=before_tare.tolist(),tare_tau_nm=tare_tau.tolist(),corrected_tau_nm=corrected.tolist(),
                    direction=direction.tolist(),friction_quality=friction_state,untrusted_reasons=list(dict.fromkeys(reasons)),force_trusted=False,
                    friction_compensated=self.friction is not None,payload_compensated=payload_applied,
                    tare_applied=bool(self.tare is not None and 'tare_tool_mismatch' not in reasons),
                    tare_id=None if self.tare is None else self.tare['id'],force_version=self.version,force_profile_sha256=self.profile_sha256,
                    controller_tool_key=tool_key)
        self.latest=result
        return result

    @_locked
    def make_tare(self,samples,*,confirmed_free_space,grasp_version):
        if not confirmed_free_space:raise ValueError('explicit no-contact confirmation required')
        cfg=self.document
        if len(samples)<cfg['tare_min_samples']:raise ValueError('not enough new force samples')
        stamps=np.array([s.stamp_ns for s in samples]);span=(stamps[-1]-stamps[0])/1e9
        if span<cfg['tare_seconds']*.9 or np.any(np.diff(stamps)<=0) or np.max(np.diff(stamps))>100_000_000:raise ValueError('incomplete/irregular tare interval')
        rows=[s.value for s in samples]
        for row in rows:
            tool=row.get('tool_xyzabc')
            if row.get('calib_mode')!='measure' or tool is None or np.asarray(tool).shape!=(6,) or not np.allclose(tool,self.arm.tool_xyzabc,atol=1e-6):raise ValueError('tare TCP mismatch')
        q=np.array([r['q_deg'] for r in rows])
        if np.max(np.ptp(q,axis=0))>.02:raise ValueError('robot moved during tare')
        states=[r.get('_force') for r in rows]
        if any(s is None for s in states):raise ValueError('missing force processing metadata')
        if any(s['force_version']!=self.version for s in states):raise ValueError('force state changed during tare')
        tools={s['controller_tool_key'] for s in states}
        if len(tools)!=1 or None in tools:raise ValueError('unknown/changed controller tool during tare')
        if any(any(x in s['untrusted_reasons'] for x in ['payload_tool_mismatch','payload_tool_unverified']) for s in states):raise ValueError('payload tool mismatch')
        if any('motion_transition' in s['untrusted_reasons'] or 'tracking_error' in s['untrusted_reasons'] for s in states):raise ValueError('force not settled during tare')
        velocities=[r.get('_derived_qd') for r in rows]
        if any(v is None for v in velocities) or np.max(abs(np.array(velocities)))>.3:raise ValueError('velocity unavailable/not still during tare')
        tau=np.array([s['pre_tare_tau_nm'] for s in states])
        if not np.isfinite(tau).all():raise ValueError('nonfinite tare baseline')
        std=tau.std(0)
        if np.max(std)>cfg['tare_max_std_nm']:raise ValueError('force baseline not stable during tare')
        self.version+=1
        value=dict(schema='omi-a-joint-tare-v1',id='tare_'+str(int(stamps[-1])),created_ns=int(stamps[-1]),
                   joint_offset_nm=tau.mean(0).tolist(),std_nm=std.tolist(),samples=len(rows),duration_s=span,
                   q_deg=q.mean(0).tolist(),tool_key=next(iter(tools)),grasp_version=int(grasp_version),
                   force_profile_sha256=self.profile_sha256,force_version=self.version,operator_confirmed_free_space=True,
                   direction_unknown=(np.array(states[-1]['direction'])==0).tolist() if self.friction else [False]*7,
                   field_qualified=False)
        self.tare=value;self.invalid_reason=None
        return copy.deepcopy(value)

    @_locked
    def status(self):
        return dict(friction_configured=self.friction is not None,payload_configured=self.payload is not None,
                    parameter_status='candidate_pending_field_validation',force_profile_sha256=self.profile_sha256,
                    force_version=self.version,tare_id=None if self.tare is None else self.tare['id'],
                    tare_valid=bool(self.tare is not None and self.latest is not None and self.latest['force_version']==self.version and self.latest['tare_applied'] and 'tare_pose_range_exceeded' not in self.latest['untrusted_reasons']),tare_invalid_reason=self.invalid_reason,field_qualified=False)
