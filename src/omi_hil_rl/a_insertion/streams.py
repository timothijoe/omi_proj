"""Persistent causal sensor cache and A-frame observation assembler, ROS independent."""
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json,threading
import numpy as np
import cv2
from attention_insertion.vision.three_camera import ThreeCameraProjector,square_crop
from attention_insertion.vision.ks2a418 import Rectifier
from attention_insertion.vision.jpeg import is_complete_jpeg
from attention_insertion.geometry.se3 import inverse
from attention_insertion.interfaces.sdk_feedback import a_frame_sample
from attention_insertion.geometry.joint_friction import FrictionCompensator
from attention_insertion.geometry.payload import PayloadModel
from .contracts import geometric_state,pack_state,ActionCodec
from .force import ForcePipeline,DEFAULT_FORCE_PROFILE
from .timing_profile import TimingProfile,DEFAULT_TIMING_PROFILE
from .timing import check_host_timing

@dataclass(frozen=True)
class Sample:
    stamp_ns:int
    received_ns:int
    value:object

class ActionBoundsError(ValueError):
    def __init__(self,message,audit):super().__init__(message);self.audit=audit

class Store:
    def __init__(self,capacity=256):self.capacity=capacity;self.data={};self.lock=threading.RLock()
    def put(self,name,stamp,value,received=None):
        if stamp<=0:raise ValueError('positive source/host timestamp required')
        s=Sample(int(stamp),int(received or stamp),value)
        with self.lock:
            row=self.data.setdefault(name,[]);i=bisect_right([x.stamp_ns for x in row],s.stamp_ns);row.insert(i,s)
            if len(row)>self.capacity:del row[:len(row)-self.capacity]
        return s
    def at(self,name,stamp):
        with self.lock:
            row=self.data.get(name,[]);i=bisect_right([x.stamp_ns for x in row],stamp)
            return row[i-1] if i else None
    def latest(self,name):
        with self.lock:return self.data.get(name,[None])[-1]
    def between(self,name,lo,hi):
        with self.lock:return [s for s in self.data.get(name,[]) if lo<s.stamp_ns<=hi]

class Assembler:
    def __init__(self,cfg,profile,*,friction=None,payload=None,force_profile=DEFAULT_FORCE_PROFILE,timing_profile=DEFAULT_TIMING_PROFILE):
        self.accepted_sources=('human',)
        self.cfg=cfg;self.projector=ThreeCameraProjector(profile);self.store=Store();self.codec=ActionCodec(cfg)
        if self.projector.a_frame['id']!=cfg.a_frame_definition:
            raise ValueError('A origin definition differs between observation config and camera profile')
        import hashlib
        self.timing=TimingProfile(timing_profile,camera_profile_sha256=hashlib.sha256(self.projector.profile_path.read_bytes()).hexdigest())
        self.rectifier=Rectifier(self.projector.arm.model);self.decode_cache=OrderedDict();self.low_cache=OrderedDict()
        self.image_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='observation-images')
        self.prefetched_anchor=None
        self.prefetch_future=None
        self.wrist_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='observation-wrist')
        self.force=ForcePipeline(self.projector.arm,profile=force_profile,friction=friction,payload=payload)
        self.friction=self.force.friction;self.payload=self.force.payload
        self.T_E_A=self.projector.T_E_A.copy();self.grasp_version=0;self.T_B_A0=None;self.head_fk_residual_mm=None
        self.history_start_ns=0
        self.feedback_unavailable_reason=None;self.last_feedback_message_ns=None;self.latest_controller_feedback={}
        self.latest_receipt=None;self.receipts={};self.errors={};self.tactile_metadata={}

    def anchor(self,now_ns):return self.timing.anchor(now_ns)

    def ingest_image(self,name,header_ns,payload,received):
        if not is_complete_jpeg(payload):
            key='incomplete_jpeg_'+name
            self.errors[key]=self.errors.get(key,0)+1
            return False
        self.store.put(name,self.timing.camera_stamp(name,header_ns),payload,received)
        return True

    def set_grasp(self,T,version,*,preserve_new_tare=False,head_fk_residual_mm=None):
        if preserve_new_tare and (self.force.tare is None or self.force.tare['grasp_version']!=version):raise ValueError('new tare does not belong to candidate grasp')
        changed=version!=self.grasp_version or not np.allclose(T,self.T_E_A,atol=1e-12,rtol=0)
        self.T_E_A=np.array(T,float).copy();self.grasp_version=version
        self.projector.T_E_A=self.T_E_A
        self.projector.T_Cw_A=inverse(self.projector.wrist.T_F_C)@self.projector.arm.T_F_E@self.T_E_A
        if head_fk_residual_mm is not None:
            self.head_fk_residual_mm=[float(x) for x in np.asarray(head_fk_residual_mm,float).reshape(3)]
            if hasattr(self.projector,'set_head_fk_residual_mm'):
                self.projector.set_head_fk_residual_mm(self.head_fk_residual_mm)
        if changed and not preserve_new_tare:self.force.invalidate('grasp_changed')
        self.low_cache.clear()
        self.reset_history(__import__('time').time_ns())

    def tare_force(self,samples,*,confirmed_free_space,candidate_T_E_A=None,candidate_version=None,candidate_head_fk_residual_mm=None):
        if self.feedback_unavailable_reason is not None:raise ValueError(self.feedback_unavailable_reason)
        candidate=None
        if candidate_T_E_A is not None:
            from attention_insertion.geometry.se3 import as_transform
            candidate=as_transform(candidate_T_E_A).copy()
            if candidate_version!=self.grasp_version+1:raise ValueError('candidate grasp version is not next')
        with self.force.lock:
            result=self.force.make_tare(samples,confirmed_free_space=confirmed_free_space,grasp_version=self.grasp_version if candidate is None else candidate_version)
            if candidate is not None:
                self.set_grasp(candidate,candidate_version,preserve_new_tare=True,head_fk_residual_mm=candidate_head_fk_residual_mm)
            self.low_cache.clear();self.reset_history(samples[-1].stamp_ns+1)
            return result

    def reset_history(self,stamp):
        self.history_start_ns=max(self.history_start_ns,int(stamp));self.low_cache.clear()

    def ingest_feedback(self,feedback,received):
        if feedback.get('arm','A') not in ('A','left'):raise ValueError('expected left/A arm feedback')
        header_stamp=int(feedback.get('host_ns',received));stamp=self.timing.feedback_stamp(header_stamp);q=feedback.get('q_deg')
        if self.last_feedback_message_ns is not None and stamp<self.last_feedback_message_ns:return
        self.last_feedback_message_ns=stamp
        self.latest_controller_feedback=dict(feedback)
        state=feedback.get('controller_state')
        reason=None
        if state is not None:
            if not isinstance(state,dict) or any(type(state.get(k)) is not int for k in ('cur','cmd','err')):
                reason='malformed_controller_state'
            elif state['err']!=0 or state['cur'] not in (1,2,3,11):
                reason=f"controller_not_ready: mode={state['cur']}, err={state['err']}"
        if reason or feedback.get('control_fault') or feedback.get('control_armed') is False:
            self._feedback_unavailable(reason or 'receiver_control_fault',stamp)
            return
        if q is None:
            self._feedback_unavailable(str(feedback.get('reason','missing_joint_feedback')),stamp)
            return
        self.feedback_unavailable_reason=None
        f=dict(feedback,host_ns=stamp,header_host_ns=header_stamp);previous=self.store.at('feedback',stamp-50_000_000)
        velocity=None
        if previous is not None:
            dt=(stamp-previous.stamp_ns)/1e9
            if .03<=dt<=.2:
                delta=(np.array(q)-previous.value['q_deg']+180)%360-180;velocity=delta/dt
        f['_derived_qd']=None if velocity is None else velocity.tolist()
        if f.get('ext_torque') is not None:
            f['_force']=self.force.process(dict(f,host_ns=stamp),velocity)
        else:f['_force']=None
        self.store.put('feedback',stamp,f,received)

    def _feedback_unavailable(self,reason,stamp):
        if self.feedback_unavailable_reason is None:
            self.force.invalidate('feedback_unavailable',reset_direction=True)
            self.reset_history(stamp)
        self.feedback_unavailable_reason=reason

    def feedback_status(self,anchor):
        sample=self.store.at('feedback',anchor)
        age=None if sample is None else (anchor-sample.stamp_ns)/1e6
        fresh=sample is not None and 0<=age<=50
        if sample is None or (age is not None and age>250):
            self._feedback_unavailable('robot_feedback_stale',anchor)
        latest=self.latest_controller_feedback
        fault=latest.get('control_fault')
        if fault is None and self.feedback_unavailable_reason and latest.get('controller_state') is not None:
            fault=dict(reason=self.feedback_unavailable_reason)
        return dict(available=fresh and self.feedback_unavailable_reason is None,age_ms=age,
                    reason=self.feedback_unavailable_reason if self.feedback_unavailable_reason else None if fresh else 'robot_feedback_not_fresh',
                    control_fault=fault,controller_state=latest.get('controller_state'),
                    control_armed=latest.get('control_armed'))

    def ingest_receipt(self,receipt,received):
        cid=receipt.get('command_id');stamp=int(receipt.get('timestamp_ns',received))
        if not cid:return
        if receipt.get('status') in ('queue_accepted','velocity_zero_stopped') and receipt.get('accepted'):
            self.receipts[cid]=dict(receipt);self.store.put('commands',stamp,dict(receipt),received);self.latest_receipt=receipt
        elif receipt.get('finished'):
            self.store.put('command_outcomes',stamp,dict(receipt),received)
        if len(self.receipts)>4096:self.receipts.pop(next(iter(self.receipts)))

    def reference_for(self,receipt):
        if receipt.get('reference_joint_deg') is None:raise ValueError('receiver lacks exact accepted-command reference; rebuild/restart receiver before recording')
        return self.projector.arm.tcp(receipt['reference_joint_deg'])

    def accepted_stop_stamp(self,event_ns,through_ns):
        commands=[s for s in self.store.between('commands',0,through_ns)
                  if s.value.get('action_source') in self.accepted_sources and ':home:' not in s.value.get('command_id','')]
        last_nonzero=max((s.stamp_ns for s in commands if any(s.value['wire_action'])),default=0)
        zeros=[s.stamp_ns for s in commands if not any(s.value['wire_action']) and s.stamp_ns>=last_nonzero]
        if not zeros:raise ValueError('waiting for actual accepted stop command')
        return max(int(event_ns),min(zeros))

    def previous_action(self,stamp):
        s=self.store.at('commands',stamp)
        if s is None:return None
        r=s.value
        if r.get('action_source') not in self.accepted_sources or ':home:' in r['command_id']:return None
        try:return self.codec.physical_from_receiver_command(r['wire_action'],self.reference_for(r),self.T_E_A)
        except ValueError:return None

    def _raw(self,s):
        key=(s.stamp_ns,self.grasp_version,self.force.version)
        if key in self.low_cache:return self.low_cache[key]
        f=s.value;tcp=f.get('tool_xyzabc')
        if f.get('calib_mode')!=self.projector.contact['tcp']['calib_mode'] or tcp is None or not np.allclose(tcp,self.projector.arm.tool_xyzabc,atol=1e-6):raise ValueError('receiver TCP mismatch')
        q=f['q_deg'];qd=f.get('_derived_qd') if s.stamp_ns-self.history_start_ns>=50_000_000 else None;F=dict(f)
        force=f.get('_force')
        if force is not None and force['force_version']!=self.force.version:raise ValueError('warming force history after tare/grasp change')
        F['qd']=qd
        if force is not None:F['ext_torque']=force['corrected_tau_nm']
        contact=dict(self.projector.contact,T_E_A=self.T_E_A)
        sample=a_frame_sample(F,contact,self.projector.arm,
                              raw_joint_torque=None if force is None else force['raw_tau_nm'])
        if force is not None:
            sample.update(force)
            sample.setdefault('raw_wrench_a',None)
            sample['compensated_wrench_a']=sample.get('wrench_a')
        sample['force_trusted']=False
        BA=self.projector.arm.tcp(q)@self.T_E_A
        ref=self.projector.arm.tcp(f.get('reference_joint_deg',q))@self.T_E_A
        fields=geometric_state(BA,ref,self.T_B_A0 if self.T_B_A0 is not None else BA,q,qd if qd is not None else [0]*7)
        if qd is None:fields.pop('qd',None)
        if sample.get('valid'):
            fields['wrench_a']=sample['wrench_a']
            if sample.get('twist_a') is not None:fields['twist_a']=sample['twist_a']
        fields['force_trusted']=[float(bool(sample.get('force_trusted')))]
        previous=self.previous_action(s.stamp_ns)
        if previous is not None:fields['previous_action_a']=previous
        self.low_cache[key]=(fields,BA,sample)
        while len(self.low_cache)>256:self.low_cache.popitem(last=False)
        return self.low_cache[key]

    def begin_episode(self,anchor):
        fb=self.store.at('feedback',anchor)
        if fb is None:raise ValueError('no robot feedback')
        self.T_B_A0=self.projector.arm.tcp(fb.value['q_deg'])@self.T_E_A;self.low_cache.clear()

    def close(self):
        self.image_worker.shutdown(wait=True)
        self.wrist_worker.shutdown(wait=True)

    def _camera_samples(self,anchor):
        h=self.store.at('head',self.timing.camera_query_stamp('head',anchor));w=self.store.at('wrist',self.timing.camera_query_stamp('wrist',anchor))
        if h is None or w is None:raise ValueError('waiting for both head and wrist JPEG streams')
        return w,h

    def _decode_images(self,w,h):
        def decode(sample, transform, name):
            image=cv2.imdecode(np.frombuffer(sample.value,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('bad JPEG '+name)
            return transform(image)

        # Only the outer image worker owns the cache. Decode the independent
        # wrist frame concurrently when both selected timestamps are new.
        hk=('head',h.stamp_ns)
        wk=('wrist',w.stamp_ns)
        wrist_future=None
        if wk not in self.decode_cache and hk not in self.decode_cache:
            wrist_future=self.wrist_worker.submit(decode,w,self.projector.wrist.undistort,'wrist')
        head=self.decode_cache.get(hk)
        wrist=self.decode_cache.get(wk)
        try:
            if head is None:
                head=decode(h,self.rectifier,'head')
        finally:
            if wrist_future is not None:
                wrist=wrist_future.result()
        if wrist is None:
            wrist=decode(w,self.projector.wrist.undistort,'wrist')
        self.decode_cache[hk]=head
        self.decode_cache[wk]=wrist
        left,right=head
        while len(self.decode_cache)>8:
            self.decode_cache.popitem(last=False)
        return {'left':left,'right':right,'wrist':wrist}

    def prefetch_images(self,anchor):
        """Decode provisional candidates on spare time. assemble() always selects again."""
        if anchor==self.prefetched_anchor or (self.prefetch_future is not None and not self.prefetch_future.done()):
            return
        try:
            w,h=self._camera_samples(anchor)
        except ValueError:
            return
        self.prefetched_anchor=anchor
        self.prefetch_future=self.image_worker.submit(self._decode_images,w,h)

    def images(self,anchor):
        w,h=self._camera_samples(anchor)
        return self.image_worker.submit(self._decode_images,w,h).result(),w,h

    def assemble(self,anchor):
        if self.feedback_unavailable_reason is not None:raise ValueError(self.feedback_unavailable_reason)
        w,h=self._camera_samples(anchor);fb=self.store.at('feedback',anchor)
        if fb is None:raise ValueError('waiting for SDK feedback')
        check_host_timing(anchor_ns=anchor,camera_ns=[w.stamp_ns,h.stamp_ns,h.stamp_ns],feedback_ns=fb.stamp_ns,camera_valid=[True]*3,grasp_version=self.grasp_version,expected_grasp_version=self.grasp_version)
        states=[];masks=[];feedback_stamps=[]
        # Decode the selected immutable frames while assembling the same anchor's
        # feedback history. Join on failure too, so stale work cannot accumulate.
        decoded=self.image_worker.submit(self._decode_images,w,h)
        try:
            for i in range(self.cfg.history-1,-1,-1):
                t=anchor-int(i*1e9/self.cfg.state_hz);sample=self.store.at('feedback',t)
                if t<self.history_start_ns:raise ValueError('warming fresh history after Home/grasp/episode boundary')
                if sample is None or t-sample.stamp_ns>50_000_000:raise ValueError('warming/fresh low-dimensional history unavailable')
                fields,_,_=self._raw(sample);x,m=pack_state(fields);states.append(x);masks.append(m);feedback_stamps.append(sample.stamp_ns)
        finally:
            images=decoded.result()
        if self.feedback_unavailable_reason is not None:raise ValueError(self.feedback_unavailable_reason)
        if anchor-int((self.cfg.history-1)*1e9/self.cfg.state_hz)<self.history_start_ns:
            raise ValueError('warming fresh history after Home/grasp/episode boundary')
        q=fb.value['q_deg'];uv=self.projector.project(self.projector.region_points,q);rgb=[];crops={}
        for name in ['wrist','left','right']:
            x,crops[name]=square_crop(images[name],uv[name],self.cfg.image_size,padding=self.projector.crop_padding_px,shift_inside=self.projector.crop_shift_inside);rgb.append(x.transpose(2,0,1))
        tactile=np.zeros((2,5,16,24),np.float32);tm=np.zeros((2,5),bool);tactile_stamps={}
        for side,idx in [('a',0),('b',1)]:
            for field,ch,count in [('deformation',0,2),('shear',2,2),('depth',4,1)]:
                s=self.store.at('tactile_'+side+'_'+field,anchor)
                if s is None or anchor-s.stamp_ns>150_000_000:continue
                value=np.asarray(s.value,np.float32);expected=(16,24,2) if count==2 else (16,24)
                if value.shape!=expected or not np.isfinite(value).all():continue
                tactile[idx,ch:ch+count]=value.transpose(2,0,1) if count==2 else value[None];tm[idx,ch:ch+count]=True;tactile_stamps[side+'_'+field]=s.stamp_ns
        obs=dict(rgb=np.stack(rgb),state=np.stack(states),state_mask=np.stack(masks),tactile=tactile,tactile_mask=tm)
        fields,BA,force=self._raw(fb)
        audit=dict(anchor_ns=int(anchor),camera_ns=[w.stamp_ns,h.stamp_ns,h.stamp_ns],feedback_ns=fb.stamp_ns,history_feedback_ns=feedback_stamps,
                   tactile_ns=tactile_stamps,crops=crops,T_B_A=BA.tolist(),T_E_A=self.T_E_A.tolist(),grasp_version=self.grasp_version,
                   force_quality=force,velocity_source='causal joint-position difference over >=50ms; native qd retained in raw feedback',
                   timing_profile_sha256=self.timing.sha256,exposure_alignment_qualified=self.timing.qualified,timestamp_kind='profile-corrected timestamps' if self.timing.qualified else 'host timestamps; exposure delay not yet calibrated',q_deg=q,
                   reference_joint_deg=fb.value.get('reference_joint_deg'),control_fault=fb.value.get('control_fault'))
        return obs,audit,images

    def interval_action(self,start,end):
        """Integrate accepted human BASE intents, preserve 200Hz rotation convention.
        Actual robot displacement is never used as a command label.
        """
        if end<=start:raise ValueError('nonpositive interval')
        initial=self.store.at('commands',start)
        if initial is None:raise ValueError('no accepted command before interval')
        changes=self.store.between('commands',start,end);outcomes=self.store.between('command_outcomes',start,end)
        if any(s.value.get('status')=='queue_cancelled' or (not s.value.get('accepted') and s.value.get('status')!='queue_replaced') for s in outcomes):raise ValueError('controller rejected/cancelled motion')
        fb=self.store.at('feedback',start)
        if fb is None:raise ValueError('no command anchor feedback')
        E0=self.projector.arm.tcp(fb.value['reference_joint_deg']);E=E0.copy();refs=[];commands=[]
        schedule=[initial]+changes
        from attention_insertion.geometry.se3 import sdk_xyzabc_to_transform,se3_log
        for i,s in enumerate(schedule):
            r=s.value;lo=max(start,s.stamp_ns);hi=changes[i].stamp_ns if i<len(changes) else end
            if hi<=lo:continue
            if r.get('action_source') not in self.accepted_sources or ':home:' in r['command_id']:raise ValueError('non-human/Home or unowned command in this run')
            self.reference_for(r) # exact reference provenance required, even for held zero
            rate=1/float(r.get('nominal_duration_s',.1));duration=(hi-lo)/1e9;wire=np.asarray(r['wire_action'],float)
            if any(wire) and hi-s.stamp_ns>250_000_000:raise ValueError('stale nonzero command beyond receiver timeout')
            E[:3,3]+=wire[:3]/1000*rate*duration
            ticks=max(1,int(np.ceil(duration*200)));small=sdk_xyzabc_to_transform(np.r_[np.zeros(3),wire[3:]*rate*duration/ticks])[:3,:3]
            E[:3,:3]=np.linalg.matrix_power(small,ticks)@E[:3,:3]
            refs.append(r['command_id']);commands.append(dict(id=r['command_id'],wire=wire.tolist(),duration_s=duration,source=r['action_source']))
        physical=se3_log(inverse(E0@self.T_E_A)@(E@self.T_E_A))/((end-start)/1e9*self.cfg.hz)
        sources={c['source'] for c in commands};human_fraction=sum(c['duration_s'] for c in commands if c['source']=='human')/((end-start)/1e9)
        audit=dict(command_ids=refs,commands=commands,command_sources=sorted(sources),pure_human=sources=={'human'},human_fraction=human_fraction,physical_nominal_a=physical.tolist(),label='accepted intent rate-equivalent, not measured displacement')
        try:normalized=self.codec.normalized(physical)
        except ValueError as e:raise ActionBoundsError(str(e),dict(audit,error_kind='draft_action_bounds')) from e
        return normalized,audit
