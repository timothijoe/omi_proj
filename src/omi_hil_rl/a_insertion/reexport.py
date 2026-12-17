"""Offline real-data camera alignment and crop re-export. No ROS nodes or SDK.

Joint/state/tactile samples and accepted actions keep their original timeline.
Only real recorded JPEGs are selected, decoded and cropped again. A candidate
timing profile remains unqualified, including in the exported episode metadata.
"""
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass,fields
from pathlib import Path
import argparse,copy,hashlib,json,shutil
import cv2
import numpy as np
from attention_insertion.geometry.se3 import inverse
from attention_insertion.vision.three_camera import ThreeCameraProjector,square_crop
from attention_insertion.vision.jpeg import is_complete_jpeg
from .config import Config,STATE_FIELDS
from .data import load_episode,save_episode
from .replay import Episode,OBS_KEYS
from .streams import Assembler,Store
from .timing import check_host_timing
from .timing_profile import TimingProfile


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def check_crop_only_geometry(old_profile,new_profile):
    if old_profile['calibration_hashes']!=new_profile['calibration_hashes'] or {k:v['sha256'] for k,v in old_profile['files'].items()}!={k:v['sha256'] for k,v in new_profile['files'].items()}:raise ValueError('camera geometry changed; this exporter handles crop changes only')
    for key in ['arm','wrist_fov_deg','insertion_region_mm','T_geometry_A','a_frame']:
        if old_profile.get(key)!=new_profile.get(key):raise ValueError('projection geometry changed: '+key)


def original_camera_headers(audit,timing):
    return dict(head=audit['camera_ns'][1]+timing.camera_delay_ns['head'],
                wrist=audit['camera_ns'][0]+timing.camera_delay_ns['wrist'])


@dataclass(frozen=True)
class CameraFrame:
    header_ns:int
    received_ns:int
    payload:bytes


class FrameIndex:
    def __init__(self,frames):
        self.by_header={}
        for frame in frames:
            if frame.header_ns<=0 or frame.received_ns<=0:raise ValueError('positive recorded camera timestamps required')
            old=self.by_header.get(frame.header_ns)
            if old is not None and old.payload!=frame.payload:raise ValueError('conflicting JPEGs share one source timestamp')
            if old is None or frame.received_ns<old.received_ns:self.by_header[frame.header_ns]=frame
        self.frames=sorted(self.by_header.values(),key=lambda f:f.header_ns)
        self.stamps=[f.header_ns for f in self.frames]
        self.complete={f.header_ns:is_complete_jpeg(f.payload) for f in self.frames}
    def select(self,name,anchor,timing):
        latest_header=timing.camera_query_stamp(name,anchor)+timing.camera_delay_ns[name]
        index=bisect_right(self.stamps,latest_header)-1
        available_by=anchor+timing.common_lag_ns
        while index>=0:
            frame=self.frames[index]
            if frame.received_ns<=available_by and self.complete[frame.header_ns]:return frame
            index-=1
        raise ValueError('no causally available recorded JPEG: '+name)


def frame_proof(name,frame,anchor,timing):
    delay=timing.camera_delay_ns[name]
    bounds=([delay,delay] if timing.camera_delay_bounds_ns is None
            else timing.camera_delay_bounds_ns[name])
    estimated_range=[frame.header_ns-bounds[1],frame.header_ns-bounds[0]]
    return dict(header_ns=frame.header_ns,recorded_ns=frame.received_ns,
                corrected_ns=timing.camera_stamp(name,frame.header_ns),
                estimated_exposure_range_ns=estimated_range,
                range_not_after_anchor=estimated_range[1]<=anchor,
                available_by_decision=frame.received_ns<=anchor+timing.common_lag_ns,
                jpeg_sha256=hashlib.sha256(frame.payload).hexdigest(),jpeg_complete=is_complete_jpeg(frame.payload))


def terminal_camera_check(camera_proofs,stop_ns):
    if set(camera_proofs)!={'head','wrist'}:raise ValueError('both physical camera proofs required')
    margins={name:(proof['estimated_exposure_range_ns'][0]-stop_ns)/1e6
             for name,proof in camera_proofs.items()}
    return dict(accepted_stop_ns=stop_ns,estimated_oldest_camera_after_stop_ms=margins,
                all_after_stop=all(value>0 for value in margins.values()),
                basis='Declared delay sensitivity bounds; exposure qualification remains separate')


def read_window(bags,lo,hi):
    # Imports only serializers/storage. Never initializes rclpy or a device.
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    camera_names={'/omi/head_stereo/jpeg':'head','/omi/wrist/color/jpeg':'wrist'}
    topics=list(camera_names)+['/tj/info/sdk_feedback','/omi/action/receipt']
    cameras={'head':[],'wrist':[]};feedback={};receipts=[]
    for bag in bags:
        reader=rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(bag),storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
        reader.set_filter(rosbag2_py.StorageFilter(topics=topics));reader.seek(lo)
        while reader.has_next():
            topic,raw,received=reader.read_next()
            if received>hi:break
            if received<lo:continue
            if topic in camera_names:
                msg=deserialize_message(raw,CompressedImage);stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
                cameras[camera_names[topic]].append(CameraFrame(stamp,received,bytes(msg.data)))
            else:
                value=json.loads(deserialize_message(raw,String).data)
                if topic=='/tj/info/sdk_feedback':feedback[value['host_ns']]=(received,value)
                else:receipts.append((received,value))
        del reader
    return {n:FrameIndex(fs) for n,fs in cameras.items()},feedback,receipts


def decode_images(selected,projector,rectifier,cache,*,allow_incomplete_legacy=False):
    images={}
    for name,frame in selected.items():
        if not allow_incomplete_legacy and not is_complete_jpeg(frame.payload):raise ValueError('incomplete recorded JPEG')
        key=(name,frame.header_ns)
        if key not in cache:
            im=cv2.imdecode(np.frombuffer(frame.payload,np.uint8),cv2.IMREAD_COLOR)
            if im is None:raise ValueError('bad recorded JPEG')
            cache[key]=rectifier(im) if name=='head' else projector.wrist.undistort(im)
            while len(cache)>6:cache.popitem(last=False)
        if name=='head':images.update(dict(zip(['left','right'],cache[key])))
        else:images['wrist']=cache[key]
    return images


def export_run(source,output,profile,timing_path):
    from attention_insertion.vision.ks2a418 import Rectifier
    source=Path(source).resolve();output=Path(output).resolve();profile=Path(profile).resolve()
    if output.exists():raise FileExistsError('preserve prior export; choose a new output directory')
    source_info=json.loads((source/'run.json').read_text())
    if source_info.get('mode')!='human_demonstration' or source_info.get('offline_only'):raise ValueError('a real original collection run is required')
    if not json.loads((source/'status.json').read_text()).get('closed'):raise ValueError('close source run before re-export')
    if not (source/'raw_bag/metadata.yaml').is_file():raise ValueError('closed original MCAP metadata required')
    cfg=Config(**{f.name:source_info['config'][f.name] for f in fields(Config) if f.name in source_info['config']})
    if cfg.training_ready:raise ValueError('review re-export must keep system training gate closed')
    old=ThreeCameraProjector(source_info['profile']);new=ThreeCameraProjector(profile)
    if file_hash(old.profile_path)!=source_info.get('profile_sha256'):raise ValueError('original camera profile snapshot changed')
    source_timing=TimingProfile(source_info['timing_profile']['path'],camera_profile_sha256=source_info['profile_sha256'])
    if source_timing.sha256!=source_info['timing_profile']['sha256']:raise ValueError('original timing profile snapshot changed')
    timing=TimingProfile(timing_path,camera_profile_sha256=file_hash(profile))
    if timing.feedback_delay_ns or source_timing.feedback_delay_ns:raise ValueError('this export preserves recorded joint/state timing; feedback delay must be zero')
    if timing.document.get('camera_profile_sha256')!=file_hash(profile):raise ValueError('timing/camera profile mismatch')
    check_crop_only_geometry(old.profile,new.profile)
    bags=sorted((source/'raw_bag').glob('*.mcap'))
    candidates=[]
    for path in (source/'episodes').glob('*/episode.npz'):
        episode=load_episode(path,cfg)
        if episode.metadata.get('success') and episode.metadata.get('source')=='human_demo' and episode.human.all():
            if episode.metadata['calibration_version']!=source_info['profile_sha256'] or episode.metadata.get('timing_profile_sha256')!=source_timing.sha256:raise ValueError('original episode/profile provenance mismatch')
            candidates.append((path,episode))
    candidates.sort(key=lambda row:row[1].metadata['timestamps_ns'][0])
    if not candidates:raise ValueError('no real successful demonstrations')
    output.mkdir(parents=True);camera_dir=output/'camera_profile';camera_dir.mkdir()
    shutil.copy2(profile,camera_dir/'profile.json')
    for entry in new.profile['files'].values():
        relative=Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('camera snapshot entries must be local files')
        target=camera_dir/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(profile.parent/relative,target)
    shutil.copy2(timing_path,output/'timing_profile.json')
    (output/'raw_bag').symlink_to(source/'raw_bag',target_is_directory=True)
    info=copy.deepcopy(source_info)
    info.update(offline_only=True,observer_pid=None,motion_publisher=False,dashboard=None,
                source_run=str(source),source_run_sha256=file_hash(source/'run.json'),
                profile=str(camera_dir/'profile.json'),profile_sha256=file_hash(profile),
                timing_profile=timing.manifest(),reexport_complete=False,
                reexport_role='REAL_RECORDED_DATA_OFFLINE_REVIEW',training_started=False,
                camera_jpeg_completeness_checked=True,
                exporter_sha256=file_hash(__file__))
    dump(output/'run.json',info);results=[]
    rectifier=Rectifier(old.arm.model)
    for source_file,episode in candidates:
        parent_hash=file_hash(source_file);audits=json.loads(source_file.with_name('observation_audit.json').read_text())
        transitions=json.loads(source_file.with_name('transitions.json').read_text());meta=copy.deepcopy(episode.metadata)
        anchors=meta['timestamps_ns'];indices,feedback,receipts=read_window(bags,anchors[0]-700_000_000,anchors[-1]+timing.common_lag_ns+250_000_000)
        assembler=Assembler(cfg,profile,timing_profile=timing_path);assembler.store=Store(capacity=10000)
        assembler.T_E_A=np.array(audits[0]['T_E_A'])
        for stamp,(received,value) in sorted(feedback.items()):assembler.store.put('feedback',stamp,value,received)
        for received,receipt in sorted(receipts,key=lambda row:row[1].get('timestamp_ns',row[0])):assembler.ingest_receipt(receipt,received)
        accepted={r['command_id']:r for _,r in receipts if r.get('accepted') and r.get('status') in ('queue_accepted','velocity_zero_stopped')}
        error=0.
        for i,transition in enumerate(transitions):
            action,provenance=assembler.interval_action(transition['start_ns'],transition['end_ns'])
            error=max(error,float(np.max(abs(action-episode.actions[i]))))
            if any(cid not in accepted for cid in provenance['command_ids']):raise ValueError('missing original accepted-command receipt')
        if error>2e-6:raise ValueError('accepted action reconstruction mismatch')
        cache=OrderedDict();new_rgb=[];new_audits=[];proofs=[];old_pixel_error=0;changed=dict(head=0,wrist=0);legacy_incomplete=dict(head=set(),wrist=set())
        q_offset=sum(size for name,size,_ in STATE_FIELDS[:5])
        for i,(anchor,audit) in enumerate(zip(anchors,audits)):
            for j,stamp in enumerate(audit['history_feedback_ns']):
                if stamp not in feedback:raise ValueError('missing original SDK history frame')
                expected=anchor-int((cfg.history-1-j)*1e9/cfg.state_hz)
                if not 0<=expected-stamp<=50_000_000:raise ValueError('noncausal original joint history')
                q=np.radians(feedback[stamp][1]['q_deg']).astype(np.float32)
                if not np.array_equal(q,episode.observations['state'][i,j,q_offset:q_offset+7]):raise ValueError('joint history mismatch')
            selected={name:index.select(name,anchor,timing) for name,index in indices.items()}
            headers=original_camera_headers(audit,source_timing)
            old_selected={name:indices[name].by_header[stamp] for name,stamp in headers.items()}
            for name,frame in old_selected.items():
                if not is_complete_jpeg(frame.payload):legacy_incomplete[name].add(frame.header_ns)
            # Historical permissive decoding is allowed only to reproduce and
            # verify old RGB exactly. Candidate selection above requires complete JPEGs.
            original_images=decode_images(old_selected,old,rectifier,cache,allow_incomplete_legacy=True)
            for p in [old,new]:p.T_E_A=np.array(audit['T_E_A']);p.T_Cw_A=inverse(p.wrist.T_F_C)@p.arm.T_F_E@p.T_E_A
            uv=old.project(old.region_points,audit['q_deg']);reconstructed=[]
            for name in ['wrist','left','right']:
                rgb,_=square_crop(original_images[name],uv[name],cfg.image_size,padding=old.crop_padding_px,shift_inside=old.crop_shift_inside);reconstructed.append(rgb.transpose(2,0,1))
            old_pixel_error=max(old_pixel_error,int(np.max(abs(np.stack(reconstructed).astype(np.int16)-episode.observations['rgb'][i].astype(np.int16)))))
            images=decode_images(selected,new,rectifier,cache);crops={};rgbs=[]
            for name in ['wrist','left','right']:
                rgb,crops[name]=square_crop(images[name],uv[name],cfg.image_size,padding=new.crop_padding_px,shift_inside=new.crop_shift_inside);rgbs.append(rgb.transpose(2,0,1))
            proof={name:frame_proof(name,frame,anchor,timing) for name,frame in selected.items()}
            if any(not p['range_not_after_anchor'] or not p['available_by_decision'] for p in proof.values()):raise ValueError('noncausal camera selection')
            camera_ns=[proof['wrist']['corrected_ns'],proof['head']['corrected_ns'],proof['head']['corrected_ns']]
            check_host_timing(anchor_ns=anchor,camera_ns=camera_ns,feedback_ns=audit['feedback_ns'],camera_valid=[True]*3,grasp_version=meta['grasp_version'],expected_grasp_version=meta['grasp_version'])
            row=copy.deepcopy(audit);row.update(camera_ns=camera_ns,camera_header_ns=[selected['wrist'].header_ns,selected['head'].header_ns,selected['head'].header_ns],crops=crops,timing_profile_sha256=timing.sha256,exposure_alignment_qualified=timing.qualified,timestamp_kind='candidate-corrected timestamps; declared sensitivity bounds, unqualified' if not timing.qualified else 'profile-corrected timestamps',source_camera_proof=proof)
            for name in changed:changed[name]+=int(selected[name].header_ns!=old_selected[name].header_ns)
            new_audits.append(row);new_rgb.append(np.stack(rgbs));proofs.append(proof)
        if old_pixel_error:raise ValueError('original RGB cannot be reproduced exactly')
        end=anchors[-1];event=meta['terminal_event_ns']
        manual=[r for r in accepted.values() if r.get('action_source')=='human' and ':home:' not in r['command_id'] and r['timestamp_ns']<=end]
        last_nonzero=max([r['timestamp_ns'] for r in manual if any(r['wire_action'])],default=anchors[0])
        zeros=[r for r in manual if not any(r['wire_action']) and r['timestamp_ns']>=last_nonzero]
        if not zeros:raise ValueError('no real accepted zero before terminal sample')
        stop=max(event,min(r['timestamp_ns'] for r in zeros));terminal=terminal_camera_check(proofs[-1],stop)
        terminal['feedback_after_stop']=audits[-1]['feedback_ns']>stop
        if not terminal['all_after_stop'] or not terminal['feedback_after_stop']:raise ValueError('terminal sources are not after the real stop under declared delay bounds')
        observations={key:value.copy() for key,value in episode.observations.items() if key in OBS_KEYS};observations['rgb']=np.stack(new_rgb)
        for key in ['visual_cache_backbone_sha256','visual_cache_contract']:meta.pop(key,None)
        meta.update(calibration_version=file_hash(profile),timing_profile_sha256=timing.sha256,
                    live_exposure_delay_qualified=timing.qualified,post_stop_terminal_capture=True,
                    reexport_parent=str(source_file),reexport_parent_sha256=parent_hash,
                    reexport_role='REAL_RECORDED_DATA_OFFLINE_REVIEW',reexport_changes=['real JPEG source selection','versioned ROI crop'],
                    terminal_source_check=terminal,offline_only=True,
                    legacy_incomplete_jpeg_headers={k:sorted(v) for k,v in legacy_incomplete.items()},
                    camera_jpeg_completeness_checked=True)
        exported=Episode(observations,episode.actions.copy(),episode.rewards.copy(),episode.terminated.copy(),episode.truncated.copy(),episode.human.copy(),meta)
        target=output/'episodes'/source_file.parent.name;target.mkdir(parents=True)
        save_episode(target/'episode.npz',exported,cfg)
        np.savez_compressed(target/'recorded_frames.npz',**{'observation_'+k:v for k,v in observations.items()},actions=exported.actions,action_valid=np.ones(len(exported.actions),bool),metadata=json.dumps(meta))
        dump(target/'observation_audit.json',new_audits);dump(target/'transitions.json',transitions)
        summary=dict(id=source_file.parent.name,outcome=meta['outcome'],transitions=len(exported.actions),valid_transitions=len(exported.actions),rl_episode_exported=True,export_error=None,directory=str(target),offline_only=True)
        dump(target/'summary.json',summary)
        result=dict(id=source_file.parent.name,actions=len(exported.actions),observations=len(observations['rgb']),original_rgb_max_difference=old_pixel_error,accepted_action_max_difference=error,changed_camera_frames=changed,terminal=terminal,live_exposure_delay_qualified=timing.qualified,parent_sha256_unchanged=file_hash(source_file)==parent_hash,
                    legacy_incomplete_jpeg_headers={k:sorted(v) for k,v in legacy_incomplete.items()},
                    candidate_jpegs_complete=True,
                    preserved_arrays={key:np.array_equal(getattr(exported,key),getattr(episode,key)) for key in ['actions','rewards','terminated','truncated','human']},preserved_state_and_tactile=all(np.array_equal(observations[k],episode.observations[k]) for k in OBS_KEYS if k!='rgb'))
        results.append(result);print(json.dumps(result,ensure_ascii=False),flush=True)
    info['reexport_complete']=True;dump(output/'run.json',info)
    report=dict(schema='omi-a-offline-reexport-report-v1',source=str(source),output=str(output),profile_sha256=file_hash(profile),timing_profile_sha256=timing.sha256,offline_only=True,training_started=False,timing_qualified=timing.qualified,episodes=results)
    dump(output/'reexport_report.json',report);return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',type=Path,required=True);p.add_argument('--timing-profile',type=Path,required=True);a=p.parse_args(argv)
    export_run(a.run,a.output,a.profile,a.timing_profile)

if __name__=='__main__':main()
