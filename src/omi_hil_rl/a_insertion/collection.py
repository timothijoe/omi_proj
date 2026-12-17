"""Human demonstration coordinator. No action publisher or SDK access.
A separate existing manual sender consumes stop/phase events and owns motion.
"""
from pathlib import Path
from dataclasses import asdict
from collections import deque
import copy,hashlib,json,os,subprocess,threading,time,uuid
import numpy as np
import cv2
from .session import Session,Phase,Reward,Boundary
from .replay import Episode,OBS_KEYS
from .data import save_episode
from attention_insertion.vision.three_camera import REPO
from attention_insertion.geometry.se3 import as_transform


def dump(path,value):
    path=Path(path);temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n');os.replace(temp,path)

class Collection:
    def __init__(self,cfg,assembler,root,*,replay=False,synthetic=False,recording_enabled=True,require_raw_bag=False,require_tactile=False,stop_callback=None,online=False,commissioning=False,appearance_reference=None,evaluation_only=False,marker_mount=None):
        self.cfg=cfg;self.assembler=assembler;self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        self.replay=bool(replay);self.run_id='run_'+uuid.uuid4().hex[:12];self.session=Session(cfg,assembler.T_E_A)
        self.synthetic=bool(synthetic);self.online=bool(online);self.commissioning=bool(commissioning)
        self.evaluation_only=bool(evaluation_only)
        if self.evaluation_only and not online:raise ValueError('evaluation recording requires online mode')
        if commissioning and (not online or replay or synthetic or not recording_enabled):raise ValueError('commissioning requires a dedicated real online recorder')
        if online and hasattr(assembler,'accepted_sources'):assembler.accepted_sources=('human','policy')
        self.recording_enabled=bool(recording_enabled and not replay)
        self.require_raw_bag=bool(require_raw_bag and self.recording_enabled)
        self.require_tactile=bool(require_tactile and self.recording_enabled)
        self.stop_callback=stop_callback or (lambda event:None);self.commands=deque();self.lock=threading.Lock()
        self.sender={};self.sender_ns=0;self.status={'phase':'idle','ready':False};self.preview={};self.errors=[];self.last_view=0
        self.grasp_requires_calibration=False;self.grasp_change_generation=0;self.last_calibration_request_ns=0
        self.recorder=None;self.pending_start=None;self._audit_buffer=deque(maxlen=2000);self._audit_signatures={}
        self.jobs=None;self.pending_end=None;self.current=None;self.completed=[];self.shutdown=False
        self.info=dict(schema='omi-a-insertion-collection-v1',run_id=self.run_id,mode='hardware_commissioning' if commissioning else 'synthetic_integration' if synthetic else 'replay_view_only' if replay else 'human_intervention_rl' if online else 'human_demonstration' if recording_enabled else 'live_preview_only',
                       operator_topic=f'/omi/a_insertion/{self.run_id}/operator',control_topic=f'/omi/a_insertion/{self.run_id}/control',observation_topic=f'/omi/a_insertion/{self.run_id}/observations',
                       profile=str(assembler.projector.profile_path),profile_sha256=hashlib.sha256(assembler.projector.profile_path.read_bytes()).hexdigest(),config=cfg.document(),motion_publisher=False)
        if marker_mount is not None:
            if appearance_reference is not None:
                raise ValueError('new coded mount cannot use an old appearance reference')
            self.info['marker_mount']=self._snapshot_marker_mount(marker_mount)
            self.grasp_requires_calibration=True
        if appearance_reference is not None:
            payload=Path(appearance_reference).read_bytes();reference=json.loads(payload)
            if reference.get('schema')!='attention-marker-appearance-reference-v1' or reference.get('profile_sha256')!=self.info['profile_sha256']:
                raise ValueError('regrasp appearance reference schema/camera profile mismatch')
            snapshot=self.root/'regrasp_appearance_reference.json';snapshot.write_bytes(payload)
            self.info['regrasp_appearance_reference']=dict(path=str(snapshot.resolve()),sha256=hashlib.sha256(payload).hexdigest(),source=str(Path(appearance_reference).resolve()))
        if hasattr(assembler,'timing'):
            self.info['timing_profile']=assembler.timing.manifest();dump(self.root/'timing_profile.json',self.info['timing_profile'])
        self.info['raw_recording_required']=self.require_raw_bag
        self.info['evaluation_only']=self.evaluation_only
        if self.require_raw_bag:self.info.update(raw_recording_mode='episode_window',recorder_service='/a_insertion_recorder_'+self.run_id)
        self.info['initial_tactile_required']=self.require_tactile
        self.info['a_frame']=getattr(assembler.projector,'a_frame',dict(id=cfg.a_frame_definition))
        self.status['a_frame']=self.info['a_frame']
        if hasattr(assembler,'force'):
            self.info['force_pipeline']=assembler.force.manifest()
            (self.root/'force').mkdir();dump(self.root/'force/manifest.json',self.info['force_pipeline'])
        self.pointer=REPO/'local/a_insertion/current_grasp.json'
        if marker_mount is not None:
            self.pointer=self.pointer.with_name('current_grasp_'+self.info['marker_mount']['sha256']+'.json')
        if not replay and not synthetic and self.pointer.exists():
            old=json.loads(self.pointer.read_text())
            if old.get('profile_sha256')==self.info['profile_sha256']:
                self.session.T_E_A=as_transform(old['T_E_A']).copy()
                _hres=old.get('head_fk_residual_mm')
                self.assembler.set_grasp(self.session.T_E_A,0,**({'head_fk_residual_mm':_hres} if _hres is not None else {}))
                self.info['initial_grasp_source']=str(self.pointer)
        dump(self.root/'run.json',self.info);self._save_grasp('initial')
        self.audit_path=self.root/'audit.jsonl'

    def _snapshot_marker_mount(self, source):
        """Replace the physical sticker for calibration/drawing, preserving the policy crop."""
        projector=self.assembler.projector
        payload=Path(source).read_bytes()
        marker=json.loads(payload)
        if (marker.get('schema')!='attention-module-marker-v1' or
                (marker.get('dictionary'),marker.get('id'),marker.get('side_mm'))!=('DICT_4X4_50',4,10.)
                or marker.get('a_frame_id')!=projector.a_frame['id']):
            raise ValueError('incompatible coded mount geometry')
        transform=as_transform(marker['T_A_M'])
        snapshot=self.root/'marker_mount.json'
        snapshot.write_bytes(payload)
        sha=hashlib.sha256(payload).hexdigest()
        profile=copy.deepcopy(projector.profile)
        for entry in profile['files'].values():
            entry['path']=str((projector.profile_path.parent/entry['path']).resolve())
        profile['files']['module_marker.json']=dict(path=snapshot.name,sha256=sha)
        profile['marker_initializer']='coded_id4'
        printed=marker.get('printed_reference')
        if printed:
            source_path=Path(source).resolve().parent/printed['path']
            raw=source_path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=printed['sha256']:
                raise ValueError('printed ID4 appearance hash mismatch')
            if marker.get('observation_profile_sha256')!=self.info['profile_sha256']:
                raise ValueError('stereo correction belongs to another observation profile')
            if self.recording_enabled and not self.evaluation_only:
                self._verify_printed_field_result(source,sha)
            dest=self.root/'printed_reference.npz'
            dest.write_bytes(raw)
            profile.update(marker_initializer='printed_id4',printed_settings=dict(
                right_y_px=marker['right_y_px'],reference=dict(path=str(dest.resolve()),sha256=printed['sha256'])))

        path=self.root/'calibration_profile.json'
        dump(path,profile)
        from attention_insertion.annotation.marker_a import marker_object_points
        points=marker_object_points(.01)@transform[:3,:3].T+transform[:3,3]
        # module_points is the precomputed training ROI envelope. Only the
        # display polyline uses the actual regenerated marker corners.
        projector.paths=[(label,np.r_[points,points[:1]] if label=='marker' else xy,color)
                         for label,xy,color in projector.paths]
        return dict(source=str(Path(source).resolve()),sha256=sha,static_burst=bool(printed),profile=str(path.resolve()),
                    profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def _verify_printed_field_result(self, source, mount_sha):
        # The actual preview must have used this exact mount (including the
        # offset and appearance hash), and committed the paired visual/tare result.
        path=Path(source).with_suffix('.field.json')
        proof=json.loads(path.read_text())
        if proof.get('schema')!='omi-printed-marker-field-v1' or proof.get('mount_sha256')!=mount_sha:
            raise ValueError('printed marker field verification missing or inconsistent')
        def checked(key):
            record=proof[key]
            raw=Path(record['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=record['sha256']:
                raise ValueError('changed printed marker field evidence: '+key)
            return json.loads(raw)
        info=checked('run')
        pose=checked('result')
        status=checked('accepted_status')
        cal=status.get('last_calibration') or {}
        force=status.get('force_pipeline') or {}
        if (info.get('marker_mount',{}).get('sha256')!=mount_sha or
                info.get('profile_sha256')!=self.info['profile_sha256'] or
                status.get('run_id')!=info.get('run_id') or not cal.get('accepted') or
                not force.get('tare_valid') or not cal.get('tare_id') or cal['tare_id']!=force.get('tare_id') or
                not pose.get('quality_passed') or not pose.get('static_corner_span_px') or
                pose.get('T_E_A')!=status.get('last_estimate',{}).get('T_E_A')):
            raise ValueError('printed marker needs field-accepted geometry and zero')
        self.info['printed_field_evidence']=dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def audit(self,kind,value,stamp=None):
        row={'kind':kind,'received_ns':int(stamp or time.time_ns()),'value':value}
        with self.lock:
            encoded=json.dumps(row,ensure_ascii=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n'
            streaming=kind in ('sdk_feedback','receipt','operator','tactile_metadata_a','tactile_metadata_b')
            if streaming and self.current is None and self.pending_end is None and self.pending_start is None:
                self._audit_buffer.append(encoded)
                if kind=='operator':
                    if not value.get('buttons') and not value.get('gripper_command'):return
                elif kind=='sdk_feedback':
                    signature=json.dumps({k:value.get(k) for k in ('controller_state','control_fault','control_armed','reason')},sort_keys=True)
                    if self._audit_signatures.get(kind)==signature:return
                    self._audit_signatures[kind]=signature
                    encoded=json.dumps(dict(kind='idle_controller_status',received_ns=row['received_ns'],value=json.loads(signature)),ensure_ascii=False)+'\n'
                else:return
            with self.audit_path.open('a') as f:f.write(encoded)

    def enqueue(self,event,*,physical_button=False):
        if event == 'start' and (self.online or self.info.get('physical_start_only')) and not physical_button:
            raise PermissionError('回合只能由操作者亲自按数字1开始，网页/远程Start已禁用')
        if event not in ('start','success','failure','estimate','rollback','gripper_change','tare','calibrate'):raise ValueError('unsupported operator event')
        with self.lock:self.commands.append((event,time.time_ns(),time.monotonic()))

    def operator(self,value,received):
        if value.get('run_id')!=self.run_id:return
        old_home=self.sender.get('home_active',False);old_gate=bool(self.sender.get('gate_enabled'))
        self.sender=dict(value);self.sender_ns=received;self.status['operator_controls']=value.get('controls',{});self.audit('operator',value,received)
        command=value.get('gripper_command')
        legacy_grip='gripper_enabled' not in value and any(b['code'] in (304,305) and b.get('pressed') and not b.get('initial') for b in value.get('buttons',[]))
        if command and command.get('status')=='submitted' or legacy_grip:self.enqueue('gripper_change')
        if old_home!=bool(value.get('home_active')) and hasattr(self.assembler,'reset_history'):self.assembler.reset_history(received)
        if not old_home and value.get('home_active') and hasattr(self.assembler,'force'):self.assembler.force.invalidate('home_started')
        if self.current is not None and self.session.phase==Phase.ACTIVE and value.get('gate_enabled'):
            self.current['human_intervened']=True
            if not old_gate:self.current['takeovers']+=1
        for b in value.get('buttons',[]):
            if not b.get('pressed') or b.get('initial'):continue
            event={315:'start',308:'success',307:'failure',65538:'calibrate'}.get(b['code'])
            if event and value.get('connected'):self.enqueue(event,physical_button=True)
            # Older human senders expose button events only. New frontends
            # report actual submissions so disabled/busy-dropped keys cannot
            # invalidate a physically unchanged grasp.

    def _gripper_changed(self,stamp):
        self.grasp_requires_calibration=True;self.grasp_change_generation+=1
        self.status.update(ready=False,grasp_requires_calibration=True,ready_reason='夹爪已调整，请按数字2重新估计A并清零')
        if hasattr(self.assembler,'reset_history'):self.assembler.reset_history(stamp)
        if hasattr(self.assembler,'force'):self.assembler.force.invalidate('gripper_changed')
        self.audit('grasp_calibration_invalidated',dict(reason='gripper_changed',stamp_ns=stamp))

    def _control(self,phase=None,stop=False):
        current='ending' if self.pending_end else 'preparing' if self.pending_start is not None else self.session.phase.value
        health=self.assembler.feedback_status(self.observation_anchor(time.time_ns())) if hasattr(self.assembler,'feedback_status') else None
        native={}
        if getattr(self,'native_source',None) is not None:
            force=self.assembler.force.status()
            native=dict(episode_id=self.current['id'] if self.current is not None else None,
                        force_version=force['force_version'],tare_id=force['tare_id'])
        self.stop_callback(dict(**native,run_id=self.run_id,phase=phase or current,stop_motion=stop,timestamp_ns=time.time_ns(),
            grasp_requires_calibration=self.grasp_requires_calibration,grasp_version=self.session.grasp_version,
            last_calibration_request_ns=self.last_calibration_request_ns,robot_feedback=health))

    def _save_grasp(self,source):
        p=self.root/'grasps';p.mkdir(exist_ok=True)
        value=dict(schema='attention-contact-frame-v1',T_E_A=self.session.T_E_A.tolist(),tcp=self.assembler.projector.contact['tcp'],
                   source=source,grasp_version=self.session.grasp_version,run_id=self.run_id,profile_sha256=self.info['profile_sha256'],
                   a_frame_id=self.cfg.a_frame_definition)
        if 'marker_mount' in self.info:value['marker_mount_sha256']=self.info['marker_mount']['sha256']
        if getattr(self.assembler,'head_fk_residual_mm',None) is not None:value['head_fk_residual_mm']=list(self.assembler.head_fk_residual_mm)
        dump(p/f'grasp_{self.session.grasp_version:04d}.json',value)
        if not self.replay and not self.synthetic and source!='initial':
            self.pointer.parent.mkdir(parents=True,exist_ok=True);dump(self.pointer,value)

    def observation_anchor(self,now_ns):
        return self.assembler.anchor(now_ns) if hasattr(self.assembler,'anchor') else now_ns-60_000_000

    def tare_ready(self):
        """Force-conditioned runs require a valid tare, including after Home."""
        required=(getattr(self,'multirate_shadow',None) is not None or getattr(self,'native_source',None) is not None or
                  (self.online and self.cfg.freeze_encoder and self.cfg.policy_reference_coefficient>0))
        if not required:return True
        force=getattr(self.assembler,'force',None)
        return bool(force is not None and force.status().get('tare_valid'))

    def _start(self,stamp,mono,*,prepared=False):
        if self.session.phase!=Phase.IDLE:raise ValueError('finish calibration/previous episode first')
        if self.sender.get('between_episodes'):raise ValueError('当前为回合外人工模式，不能开始新回合')
        if self.sender.get('gripper_only'):raise ValueError('当前仅启用夹爪按键，任务回合已禁用')
        if self.grasp_requires_calibration:raise ValueError('夹爪已调整，必须先按数字2重新估计A并清零')
        if not self.tare_ready():raise ValueError('当前零点无效，请先按数字2完成联合校准')
        if self.sender.get('gripper_busy'):raise ValueError('等待夹爪开合完成后再开始')
        if not self.recording_enabled:raise ValueError('view-only run does not generate real demonstrations')
        if self.require_raw_bag and not self.raw_health()['alive']:raise ValueError('waiting for original-data recorder')
        if stamp-self.sender_ns>700_000_000 or not self.sender.get('connected'):raise ValueError('waiting for tagged demo-mouse heartbeat')
        if self.sender.get('home_active') or self.sender.get('gate_enabled'):raise ValueError('release motion button and finish Home before Start')
        r=self.assembler.latest_receipt
        if r is None:raise ValueError('waiting for accepted tagged manual command')
        self.assembler.reference_for(r)
        anchor=self.observation_anchor(stamp)
        if hasattr(self.assembler,'feedback_status'):
            health=self.assembler.feedback_status(anchor)
            if not health['available'] or health['control_fault']:raise ValueError('receiver feedback unavailable or control fault pending manual neutral')
        if self.recorder is not None and not prepared:
            if self.pending_start is not None:raise ValueError('recording is already preparing')
            self.pending_start=(time.monotonic(),stamp);self.recorder.want_recording(True)
            with self.lock:
                with self.audit_path.open('a') as f:f.writelines(self._audit_buffer)
                self._audit_buffer.clear()
            self._control('preparing',True);return
        if self.recorder is not None and not self.recorder.status()['start_ready']:raise ValueError('raw recorder has not confirmed recording')
        self.assembler.begin_episode(anchor);obs,audit,images=self.assembler.assemble(anchor)
        if self.recorder is not None:
            earliest=min(audit['camera_ns']+audit['history_feedback_ns']+[audit['feedback_ns']])
            if earliest<=self.recorder.status()['recording_since_ns']:raise ValueError('initial sources precede raw recording window')
        if self.require_tactile and not obs['tactile_mask'][:,:4].all():raise ValueError('waiting for both fingers deformation/shear fields')
        self.session.start(mono,observation_ready=True)
        self.errors.clear()
        self.current=dict(id=uuid.uuid4().hex,observations=[obs],audits=[audit],transitions=[],started_ns=stamp,last_anchor=anchor,latest_images=images,
                          next_anchor=anchor+int(1e9/self.cfg.hz),grasp_version=self.session.grasp_version,human_intervened=False,takeovers=0,policy_version=self.sender.get('policy_version'),policy_checkpoint_sha256=self.sender.get('policy_checkpoint_sha256'))
        if self.recorder is not None:self.current['raw_loss_generation']=self.recorder.loss_generation
        self._control();self.audit('episode_start',{'id':self.current['id'],'anchor_ns':anchor})

    def _append(self,anchor):
        row=self.current
        obs,audit,images=self.assembler.assemble(anchor)
        if audit['feedback_ns']<=row['audits'][-1]['feedback_ns']:raise ValueError('next feedback does not follow previous observation')
        try:
            a,command=self.assembler.interval_action(row['last_anchor'],anchor)
            valid=True
        except ValueError as exc:
            a=np.zeros(6,np.float32);command=dict(getattr(exc,'audit',{}),error=str(exc));valid=False
        row['transitions'].append(dict(action=a.tolist(),valid=valid,human=bool(command.get('pure_human',True)),audit=command,start_ns=row['last_anchor'],end_ns=anchor))
        row['observations'].append(obs);row['audits'].append(audit);row['last_anchor']=anchor;row['latest_images']=images

    def _end(self,boundary,stamp):
        if self.pending_end is not None:return
        self.pending_end=(boundary,stamp,time.monotonic());self._control('ending',True)
        self.audit('episode_boundary',dict(reason=boundary.reason,event_ns=stamp))

    def _finish(self):
        boundary,stamp,_=self.pending_end;row=self.current
        timing=getattr(self.assembler,'timing',None)
        strict_sources=bool(timing is not None and timing.camera_delay_bounds_ns is not None)
        terminal_check=None
        # Capture a real post-stop response; no fabricated terminal frame.
        terminal_captured=False
        try:
            available=self.observation_anchor(time.time_ns())
            if strict_sources:
                stop=self.assembler.accepted_stop_stamp(stamp,available)
                if available<stop+timing.terminal_guard_ns:raise ValueError('waiting for post-stop camera exposure range')
                terminal_anchor=min(available,stop+500_000_000)
                _,terminal_audit,_=self.assembler.assemble(terminal_anchor)
                terminal_check=timing.terminal_source_check(terminal_audit,stop)
                if not terminal_check['all_after_stop'] or not terminal_check['feedback_after_stop']:raise ValueError('terminal sources may precede accepted stop')
            else:terminal_anchor=min(available,stamp+80_000_000)
            if terminal_anchor<=stamp:raise ValueError('post-stop observation not available yet')
            period=int(1e9/self.cfg.hz)
            # Fill the REAL buffered samples at the regular cadence before the
            # final frame. A late success key must not create one 250ms jump.
            while row['last_anchor']+period<terminal_anchor-15_000_000:
                self._append(row['last_anchor']+period)
            if terminal_anchor>row['last_anchor']+15_000_000:self._append(terminal_anchor)
            terminal_captured=row['last_anchor']>stamp
        except Exception as e:
            if strict_sources and time.monotonic()-self.pending_end[2]<2.:
                self.status['ending_wait_reason']=str(e)
                return
            self.errors.append('terminal observation: '+str(e))
        self.status.pop('ending_wait_reason',None)
        p=self.root/'episodes'/row['id'];p.mkdir(parents=True)
        transitions=row['transitions'];n=len(transitions);observations={k:np.stack([o[k] for o in row['observations']]) for k in OBS_KEYS}
        actions=np.array([t['action'] for t in transitions],np.float32).reshape(n,6);valid=np.array([t['valid'] for t in transitions],bool)
        rewards=np.zeros(n,np.float32);terminated=np.zeros(n,bool);truncated=np.zeros(n,bool)
        if n:
            terminated[-1]=boundary.terminated;truncated[-1]=boundary.truncated
            r=Reward(self.cfg)
            for i,t in enumerate(transitions):rewards[i],_=r.compute(dt=(t['end_ns']-t['start_ns'])/1e9,boundary=boundary if i==n-1 else None)
        meta=dict(episode_id=row['id'],source='hardware_commissioning' if self.commissioning else 'SYNTHETIC_ROS_INTEGRATION' if self.synthetic else 'online_rl' if self.online else 'human_demo',contract=self.cfg.fingerprint,reward_version=Reward(self.cfg).version,
                  grasp_version=row['grasp_version'],calibration_version=self.info['profile_sha256'],success=boundary.reason=='success',outcome=boundary.reason,human_intervened=row.get('human_intervened',False),takeovers=row.get('takeovers',0),policy_version=row.get('policy_version'),policy_checkpoint_sha256=row.get('policy_checkpoint_sha256'),
                  timestamps_ns=[a['anchor_ns'] for a in row['audits']],command_ids=['+'.join(t['audit'].get('command_ids',[])) for t in transitions],
                  command_accepted=valid.tolist(),run_id=self.run_id,raw_audit=str(self.audit_path),terminal_event_ns=stamp,
                  post_stop_terminal_capture=terminal_captured,live_exposure_delay_qualified=bool(getattr(getattr(self.assembler,'timing',None),'qualified',False)),
                  post_stop_source_bounds_checked=strict_sources,terminal_source_check=terminal_check,
                  force_profile_sha256=self.info.get('force_pipeline',{}).get('profile_sha256'),
                  timing_profile_sha256=self.info.get('timing_profile',{}).get('sha256'),
                  force_versions=[a.get('force_quality',{}).get('force_version') for a in row['audits']],
                  tare_ids=[a.get('force_quality',{}).get('tare_id') for a in row['audits']])
        if 'marker_mount' in self.info:meta['marker_mount_sha256']=self.info['marker_mount']['sha256']
        if self.evaluation_only:meta.update(training_excluded=True,evaluation_only=True,exclusion_reason='fixed-policy evaluation; not training outcomes')
        # Always preserve raw model inputs and invalid intervals; export RL only when fully paired.
        np.savez_compressed(p/'recorded_frames.npz',**{'observation_'+k:v for k,v in observations.items()},actions=actions,action_valid=valid,metadata=json.dumps(meta))
        dump(p/'observation_audit.json',row['audits']);dump(p/'transitions.json',transitions)
        exported=False;export_error=None if terminal_captured else 'missing valid post-stop terminal observation'
        if row.get('raw_recording_fault'):export_error='raw recording continuity lost'
        if n and valid.all() and terminal_captured and not row.get('raw_recording_fault'):
            try:save_episode(p/'episode.npz',Episode(observations,actions,rewards,terminated,truncated,np.array([t.get('human',True) for t in transitions],bool),meta),self.cfg);exported=True
            except Exception as e:export_error=str(e)
        native_ticks=row.get('native_ticks')
        if n and native_ticks:
            try:
                from .multirate import STATE_DIM as _NATIVE_STATE_DIM
                anchors_arr=np.array([int(a['anchor_ns']) for a in row['audits'][:n]],dtype=np.int64)
                n_state=np.zeros((n,10,_NATIVE_STATE_DIM),dtype=np.float32)
                n_scnt=np.zeros((n,10,_NATIVE_STATE_DIM),dtype=np.uint16)
                n_touch=np.zeros((n,3,2,5,16,24),dtype=np.float32)
                n_tcnt=np.zeros((n,3,2,5),dtype=np.uint16)
                pkt_present=np.zeros(n,dtype=bool)
                for idx_t,anc in enumerate(anchors_arr):
                    tick_data=native_ticks.get(int(anc))
                    if tick_data is not None:
                        ns_v,ns_m,nt_v,nt_m=tick_data
                        n_state[idx_t]=ns_v;n_scnt[idx_t]=ns_m.astype(np.uint16)
                        n_touch[idx_t]=nt_v;n_tcnt[idx_t]=nt_m.astype(np.uint16)
                        pkt_present[idx_t]=True
                hum_arr=np.array([bool(t.get('audit',{}).get('pure_human',t.get('human',False))) for t in transitions],dtype=bool)
                pol_arr=np.array([not bool(t.get('human',False)) for t in transitions],dtype=bool)
                tmp_native=p/'native_episode.pending.npz'
                np.savez(tmp_native,rgb=observations['rgb'][:n],state=n_state,state_count=n_scnt,
                         touch=n_touch,touch_count=n_tcnt,anchors=anchors_arr,actions=actions,
                         receipt_ok=valid,human=hum_arr,policy=pol_arr,pkt_present=pkt_present,
                         success=np.array(boundary.reason=='success',dtype=bool),metadata=json.dumps(meta))
                os.replace(tmp_native,p/'native_episode.npz')
            except Exception as e:
                self.audit('native_episode_export_error',dict(episode_id=row['id'],error=str(e)))
        summary=dict(id=row['id'],outcome=boundary.reason,transitions=n,valid_transitions=int(valid.sum()),rl_episode_exported=exported,export_error=export_error,directory=str(p))
        dump(p/'summary.json',summary);self.completed.append(summary);dump(self.root/'episodes.json',self.completed)
        if self.recorder is not None:self.recorder.want_recording(False)
        self.current=None;self.pending_end=None;self.session.review_finished();self._control('idle');self.audit('episode_saved',summary)
        if hasattr(self.assembler,'reset_history'):self.assembler.reset_history(time.time_ns())

    def _tare(self):
        if self.session.phase!=Phase.IDLE:raise ValueError('tare is only available between episodes')
        if self.sender.get('gate_enabled') or self.sender.get('home_active'):raise ValueError('release motion gate and stop Home before tare')
        if not hasattr(self.assembler,'force'):raise ValueError('force pipeline unavailable')
        anchor=self.status.get('replay_anchor_ns',0) if self.replay else time.time_ns()
        latest=self.assembler.store.at('feedback',anchor)
        if latest is None or anchor-latest.stamp_ns>250_000_000:raise ValueError('fresh robot feedback required for tare')
        self.session.phase=Phase.TARING;self.status.update(ready=False,capture_ready=False);self._control('taring',True)
        self.jobs=dict(state='taring',start_ns=anchor,since=time.monotonic(),grasp_change_generation=self.grasp_change_generation)
        self.audit('tare_requested',dict(operator_confirmed_free_space=True,replay=self.replay))

    def _poll_tare(self):
        j=self.jobs
        if not j or j['state']!='taring':return
        try:
            if j.get('grasp_change_generation',self.grasp_change_generation)!=self.grasp_change_generation:raise ValueError('夹爪在校准期间变化，请夹稳后重新按数字2')
            if self.sender.get('gate_enabled') or self.sender.get('home_active'):raise ValueError('manual/Home motion requested during tare')
            anchor=self.status.get('replay_anchor_ns',0) if self.replay else self.observation_anchor(time.time_ns())
            samples=self.assembler.store.between('feedback',j['start_ns'],anchor)
            duration=self.assembler.force.document['tare_seconds']
            if len(samples)<self.assembler.force.document['tare_min_samples'] or samples[-1].stamp_ns-samples[0].stamp_ns<duration*1e9:
                if time.monotonic()-j['since']>4:raise ValueError('waiting for continuous static force feedback timed out')
                return
            if anchor-samples[-1].stamp_ns>100_000_000:raise ValueError('force feedback became stale during tare')
            candidate=j.get('candidate_result')
            _cand_kw={'candidate_T_E_A':candidate['T_E_A'],'candidate_version':self.session.grasp_version+1} if candidate else {}
            if candidate and candidate.get('head_fk_residual_mm') is not None:_cand_kw['candidate_head_fk_residual_mm']=candidate['head_fk_residual_mm']
            result=self.assembler.tare_force(samples,confirmed_free_space=True,**_cand_kw)
            if candidate:
                self.session.phase=Phase.ESTIMATING
                accepted=self.session.finish_estimate(candidate['T_E_A'],quality_passed=True,review_images=str(j['path']/'result'))
                self._save_grasp('combined_visual_estimate_and_explicit_tare')
                self.grasp_requires_calibration=False
                review=str((j['path']/'result').relative_to(self.root)) if (j['path']/'result/review_wrist.jpg').exists() else None
                self.status['last_estimate']=dict(candidate,accepted=accepted,review=review)
                self.status['last_calibration']=dict(accepted=True,grasp_version=self.session.grasp_version,tare_id=result['id'],reason='视觉估计与清零均通过')
                self.audit('combined_calibration_accepted',self.status['last_calibration'])
            p=self.root/'force'/'tares';p.mkdir(parents=True,exist_ok=True)
            dump(p/(result['id']+'.json'),dict(result=result,feedback=[s.value for s in samples]))
            self.status['last_tare']=dict(accepted=True,result=result,replay=self.replay)
            self.audit('tare_accepted',self.status['last_tare'])
        except ValueError as e:
            if j.get('candidate_result'):
                self.session.phase=Phase.ESTIMATING;self.session.finish_estimate(None,quality_passed=False)
                self.status['last_calibration']=dict(accepted=False,reason='清零未通过：'+str(e))
                self.audit('combined_calibration_failed',self.status['last_calibration'])
            self.status['last_tare']=dict(accepted=False,reason=str(e),replay=self.replay)
            self.audit('tare_failed',self.status['last_tare'])
        self.session.phase=Phase.IDLE;self.jobs=None;self._control('idle')

    def _estimate(self,*,combined=False):
        if self.session.phase!=Phase.IDLE:raise ValueError('finish current episode before re-estimation')
        if self.sender.get('gripper_busy'):raise ValueError('等待夹爪开合完成后再校准')
        if not self.replay and (self.sender.get('gate_enabled') or self.sender.get('home_active')):raise ValueError('stop manual/Home motion first')
        anchor=self.status.get('replay_anchor_ns',0) if self.replay else self.observation_anchor(time.time_ns())
        if hasattr(self.assembler,'feedback_status') and not self.assembler.feedback_status(anchor)['available']:
            reason='机器人反馈已断开或过期，请恢复接收端后再校准'
            if combined:self.status['last_calibration']=dict(accepted=False,reason=reason)
            raise ValueError(reason)
        self.session.request_estimate();self.status.update(ready=False,capture_ready=False);self._control('estimating',True)
        if combined:
            self.status['last_calibration']=dict(accepted=None,reason='正在检查视觉估计，随后采集无接触零点')
            self.audit('combined_calibration_requested',dict(operator_confirmed_free_space=True))
        self.errors.clear()
        self.last_calibration_request_ns=time.time_ns()
        self.jobs={'state':'waiting_static','requested_ns':self.last_calibration_request_ns,'since':time.monotonic(),'combined':combined,'grasp_change_generation':self.grasp_change_generation}

    def _poll_estimate(self):
        j=self.jobs
        if not j or j['state']=='taring':return
        if j.get('grasp_change_generation',self.grasp_change_generation)!=self.grasp_change_generation:
            if j.get('process') and j['process'].poll() is None:j['process'].terminate()
            self._estimate_failed('夹爪在校准期间变化，请夹稳后重新按数字2');return
        if j['state']=='waiting_static':
            anchor=self.observation_anchor(time.time_ns()) if not self.replay else self.status.get('replay_anchor_ns',0)
            samples=self.assembler.store.between('feedback',anchor-350_000_000,anchor)
            if len(samples)<5 or np.max(np.ptp(np.array([s.value['q_deg'] for s in samples]),axis=0))>.02:
                if time.monotonic()-j['since']>6:self._estimate_failed('waiting for stable robot feedback timed out')
                return
            try:_,audit,images=self.assembler.assemble(anchor)
            except ValueError as e:
                if time.monotonic()-j['since']>6:self._estimate_failed(str(e))
                return
            mount=self.info.get('marker_mount')
            burst=mount is not None and mount.get('static_burst')
            if burst:
                if time.monotonic()-j['since']>8:
                    self._estimate_failed('stationary capture timed out');return
                records=j.setdefault('burst',[])
                if records and anchor-records[-1]['anchor_ns']<300_000_000:return
                _,w,h=self.assembler.images(anchor)
                if min(w.received_ns,h.received_ns)<j['requested_ns']:return
                records.append(dict(anchor_ns=anchor,head_ns=h.stamp_ns,wrist_ns=w.stamp_ns,
                                    head=h.value,wrist=w.value,q_deg=audit['q_deg']))
                if len(records)<8:return
            path=self.root/'calibration'/uuid.uuid4().hex;path.mkdir(parents=True)
            files={}
            for name,im in images.items():f=path/(name+'.png');cv2.imwrite(str(f),im);files[name]=str(f.resolve())
            request=dict(images=files,q_deg=audit['q_deg'],profile=self.info['profile'],T_E_A=self.session.T_E_A.tolist())
            if burst:
                request['static_burst']=[]
                for i,row in enumerate(j.pop('burst')):
                    for n in ('head','wrist'):
                        f=path/f'{i}_{n}.jpg'
                        f.write_bytes(row[n]);row[n]=str(f.resolve())
                    request['static_burst'].append(row)
            if mount:request.update(profile=mount['profile'],profile_sha256=mount['profile_sha256'])
            reference=self.info.get('regrasp_appearance_reference')
            if reference:request.update(appearance_reference=reference['path'],appearance_reference_sha256=reference['sha256'])
            dump(path/'request.json',request);env=os.environ.copy();env['PYTHONPATH']=str(REPO/'src')+':'+str(REPO)
            if burst:env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            log=(path/'worker.log').open('w');command=[str(REPO/'.venv/bin/python'),'-m','attention_insertion.annotation.regrasp','--request',str((path/'request.json').resolve()),'--output',str((path/'result').resolve())]
            j.update(state='running',process=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT),log=log,path=path)
        elif j['state']=='running':
            if j['process'].poll() is None:
                if time.monotonic()-j['since']>15:j['process'].terminate();self._estimate_failed('estimation worker timed out')
                return
            j['log'].close();result_path=j['path']/'result/result.json'
            if not result_path.exists():self._estimate_failed('estimation worker failed; see worker.log');return
            result=json.loads(result_path.read_text())
            if j.get('combined'):
                if not result.get('quality_passed'):
                    self._estimate_failed('视觉估计未通过：'+result.get('reason','unknown'));return
                # Prepare only: neither the active pose nor its zero changes yet.
                try:as_transform(result['T_E_A'])
                except (ValueError,KeyError) as e:
                    self._estimate_failed('视觉候选格式错误：'+str(e));return
                anchor=self.status.get('replay_anchor_ns',0) if self.replay else time.time_ns()
                self.session.phase=Phase.TARING
                j.update(state='taring',start_ns=anchor,since=time.monotonic(),candidate_result=result)
                self.status['last_calibration']=dict(accepted=None,reason='视觉估计通过，正在采集约1秒无接触零点')
                self._control('taring',True);return
            accepted=self.session.finish_estimate(result.get('T_E_A'),quality_passed=result.get('quality_passed',False),review_images=str(j['path']/'result'))
            _hres=result.get('head_fk_residual_mm') if accepted else None
            self.assembler.set_grasp(self.session.T_E_A,self.session.grasp_version,**({'head_fk_residual_mm':_hres} if _hres is not None else {}))
            if accepted:self._save_grasp('one_static_three_view_estimate')
            review=str((j['path']/'result').relative_to(self.root)) if (j['path']/'result/review_wrist.jpg').exists() else None
            self.status['last_estimate']=dict(result,accepted=accepted,review=review)
            self.jobs=None;self._control('idle');self.audit('grasp_estimate',self.status['last_estimate'])

    def _estimate_failed(self,reason):
        if self.jobs and self.jobs.get('log') and not self.jobs['log'].closed:self.jobs['log'].close()
        if self.jobs and self.jobs.get('combined'):
            self.status['last_calibration']=dict(accepted=False,reason=reason);self.audit('combined_calibration_failed',self.status['last_calibration'])
        self.session.finish_estimate(None,quality_passed=False);self.status['last_estimate']={'accepted':False,'reason':reason};self.jobs=None;self._control('idle')

    def _stop_unpaused_recorder(self):
        # Bound idle disk growth even if rosbag pause/query services fail.
        health=self.raw_health()
        if health.get('alive'):
            import signal
            try:os.kill(health['pid'],signal.SIGTERM)
            except ProcessLookupError:return
            self.audit('raw_recorder_stopped',dict(reason='pause could not be confirmed',pid=health['pid']))
            self.errors.append('原始录制暂停未确认，已正常停止录制器；重新启动观测后再开始')

    def _poll_recording(self,now_ns,mono):
        if self.recorder is None:return
        self.recorder.poll();state=self.recorder.status()
        if state.get('pause_overdue') and self.current is None and self.pending_start is None:
            self._stop_unpaused_recorder()
        if self.pending_start is not None:
            began,_=self.pending_start
            invalid=(mono-began>6 or state['error'] is not None or self.grasp_requires_calibration
                     or not self.tare_ready() or self.sender.get('gate_enabled') or self.sender.get('home_active') or self.sender.get('gripper_busy'))
            if invalid:
                self.pending_start=None;self.recorder.want_recording(False)
                self.audit('recording_start_cancelled',dict(reason=state['error'] or 'start preparation interrupted/timed out'))
                self.errors.append('录制准备未通过，请确认空闲后重新按1');self._control('idle',True)
            elif state['start_ready']:
                self.pending_start=None
                try:self._start(now_ns,mono,prepared=True)
                except Exception as exc:
                    self.recorder.want_recording(False);self.errors.append(str(exc));self.audit('recording_start_failed',dict(error=str(exc)))
                    self._control('idle',True)
        if self.current is not None and (not state['recording'] or self.recorder.loss_generation!=self.current.get('raw_loss_generation')):
            self.current['raw_recording_fault']=True
            if self.session.phase==Phase.ACTIVE:
                self.session.phase=Phase.REVIEW;self._end(Boundary('fault',False,True),now_ns)
        self.status['recording_preparing']=self.pending_start is not None

    def tick(self,now_ns=None,mono=None):
        now_ns=int(now_ns or time.time_ns());mono=time.monotonic() if mono is None else mono
        while True:
            with self.lock:item=self.commands.popleft() if self.commands else None
            if item is None:break
            event,stamp,event_mono=item
            try:
                if self.pending_start is not None and event!='start':
                    self.pending_start=None
                    if self.recorder is not None:self.recorder.want_recording(False)
                if event=='start':self._start(stamp,event_mono)
                elif event in ('success','failure') and self.session.phase==Phase.ACTIVE:
                    boundary=self.session.boundary(mono,success_time=event_mono if event=='success' else None,manual_failure=event=='failure')
                    if boundary:self._end(boundary,stamp)
                elif event=='calibrate':self._estimate(combined=True)
                elif event=='estimate':self._estimate()
                elif event=='tare':self._tare()
                elif event=='gripper_change':
                    if not self.grasp_requires_calibration:self._gripper_changed(stamp)
                    if self.session.phase==Phase.ACTIVE:
                        self.audit('episode_fault',dict(cause='gripper_changed_during_episode'),stamp)
                        self.session.phase=Phase.REVIEW;self._end(Boundary('fault',False,True),stamp)
                elif event=='rollback':
                    if self.session.phase!=Phase.IDLE or self.session.previous_grasp is None:raise ValueError('no previous between-episode grasp available')
                    old=self.session.previous_grasp.copy();self.session.request_estimate();self.session.finish_estimate(old,quality_passed=True);self.assembler.set_grasp(self.session.T_E_A,self.session.grasp_version);self._save_grasp('rollback')
            except Exception as e:self.errors.append(str(e));self.audit('operator_error',{'event':event,'error':str(e)})
        self._poll_recording(now_ns,mono)
        health=self.assembler.feedback_status(self.observation_anchor(now_ns)) if hasattr(self.assembler,'feedback_status') else None
        if self.session.phase==Phase.ACTIVE:
            if health and (not health['available'] or health['control_fault']):
                self.audit('episode_fault',dict(cause='receiver_feedback_unavailable',health=health),now_ns)
                self.session.phase=Phase.REVIEW;self._end(Boundary('fault',False,True),now_ns)
            boundary=self.session.boundary(mono) if self.session.phase==Phase.ACTIVE else None
            if boundary:self._end(boundary,now_ns)
            elif self.pending_end is not None:pass
            elif now_ns-self.sender_ns>700_000_000 or not self.sender.get('connected') or (self.require_raw_bag and not self.raw_health()['alive']):
                self.audit('episode_fault',dict(cause='operator_or_recorder_unavailable',
                    operator_connected=self.sender.get('connected'),operator_age_ms=(now_ns-self.sender_ns)/1e6,
                    input_status=self.sender.get('input_status'),raw_recording=self.raw_health()),now_ns)
                self.session.phase=Phase.REVIEW;self._end(Boundary('fault',False,True),now_ns)
            else:
                row=self.current
                if self.observation_anchor(now_ns)>=row['next_anchor']:
                    try:self._append(row['next_anchor']);row['next_anchor']+=int(1e9/self.cfg.hz)
                    except Exception as e:
                        self.audit('episode_fault',dict(cause='observation_append_failed',error=str(e)),now_ns)
                        self.errors.append(str(e));self.session.phase=Phase.REVIEW;self._end(Boundary('fault',False,True),now_ns)
        if self.pending_end and mono-self.pending_end[2]>max(.16,getattr(getattr(self.assembler,'timing',None),'common_lag_ns',60_000_000)/1e9+.10):self._finish()
        self._poll_tare()
        self._poll_estimate()
        self.status.update(phase='ending' if self.pending_end else 'preparing' if self.pending_start is not None else self.session.phase.value,mode=self.info['mode'],run_id=self.run_id,
                           evaluation_only=self.evaluation_only,
                           grasp_version=self.session.grasp_version,episodes=self.completed[-10:],errors=self.errors[-5:],estimating=None if not self.jobs else self.jobs['state'],
                           remaining_s=max(0.,self.session.deadline-mono) if self.session.phase==Phase.ACTIVE else None,
                           sender_connected=bool(now_ns-self.sender_ns<700_000_000 and self.sender.get('connected')),
                           raw_recording=self.raw_health(),
                           grasp_requires_calibration=self.grasp_requires_calibration,gripper_busy=bool(self.sender.get('gripper_busy')),
                           friction_configured=self.assembler.friction is not None,exposure_delay_qualified=bool(getattr(getattr(self.assembler,'timing',None),'qualified',False)))
        if health:self.status['robot_feedback']=health
        if hasattr(self.assembler,'force'):self.status['force_pipeline']=self.assembler.force.status()
        self.status['can_rollback']=self.session.phase==Phase.IDLE and self.session.previous_grasp is not None
        self._control()
        return self.status

    def raw_health(self):
        if not self.require_raw_bag:return {'required':False,'alive':False}
        try:
            data=json.loads((self.root/'raw_recording.json').read_text());pid=int(data['pid'])
            argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            alive=str(self.root/'raw_bag').encode() in argv and b'record' in argv
            return dict(required=True,alive=bool(alive),pid=pid,**(self.recorder.status() if self.recorder is not None else {}))
        except (OSError,ValueError,KeyError):return {'required':True,'alive':False}
