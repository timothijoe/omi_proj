"""Read-only collection audit before training. No ROS, SDK, torch or updates."""
from dataclasses import fields
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from .config import Config
from .data import load_episode


def audit_run(directory):
    root=Path(directory);run=json.loads((root/'run.json').read_text());cfg=Config(**{f.name:run.get('config',{})[f.name] for f in fields(Config) if f.name in run.get('config',{})})
    report=dict(schema='omi-a-insertion-run-audit-v1',directory=str(root),mode=run.get('mode'),contract=cfg.fingerprint,
                episodes=[],real_successes=0,real_exported=0,synthetic_episodes=0,blocking=[],warnings=[])
    if run.get('mode')!='human_demonstration':report['blocking'].append('run_is_not_real_human_collection')
    if not cfg.training_ready:report['blocking'].append('system_training_gate_not_qualified')
    if run.get('offline_only'):
        if not run.get('reexport_complete'):report['blocking'].append('offline_reexport_incomplete')
        parent=Path(run.get('source_run',''))/'run.json'
        if not parent.is_file() or hashlib.sha256(parent.read_bytes()).hexdigest()!=run.get('source_run_sha256'):report['blocking'].append('offline_source_run_provenance_invalid')
    if not (root/'raw_bag').is_dir():report['warnings'].append('raw_bag_missing')
    for summary_file in sorted((root/'episodes').glob('*/summary.json')):
        p=summary_file.parent;summary=json.loads(summary_file.read_text());item=dict(id=p.name,outcome=summary.get('outcome'),errors=[],warnings=[],transitions=summary.get('transitions',0))
        raw=p/'recorded_frames.npz'
        if not raw.exists():item['errors'].append('raw_model_inputs_missing');report['episodes'].append(item);continue
        with np.load(raw,allow_pickle=False) as f:
            meta=json.loads(str(f['metadata']));item['source']=meta.get('source');item['grasp_version']=meta.get('grasp_version')
            item['shape_rgb']=list(f['observation_rgb'].shape);item['valid_actions']=int(f['action_valid'].sum())
            if len(f['observation_rgb'])!=len(f['actions'])+1:item['errors'].append('not_N_plus_1')
        synthetic=str(meta.get('source','')).startswith('SYNTHETIC')
        parent_file=None
        if run.get('offline_only'):
            value=meta.get('reexport_parent');parent_file=Path(value) if isinstance(value,str) and value else None
            if parent_file is None or not parent_file.is_file():item['errors'].append('offline_reexport_parent_missing')
            elif hashlib.sha256(parent_file.read_bytes()).hexdigest()!=meta.get('reexport_parent_sha256'):item['errors'].append('offline_reexport_parent_hash_mismatch')
            if meta.get('calibration_version')!=run.get('profile_sha256'):item['errors'].append('offline_camera_profile_mismatch')
            if meta.get('timing_profile_sha256')!=run.get('timing_profile',{}).get('sha256'):item['errors'].append('offline_timing_profile_mismatch')
        if synthetic:report['synthetic_episodes']+=1;item['warnings'].append('synthetic_never_counts_as_demonstration')
        if not meta.get('post_stop_terminal_capture'):item['errors'].append('post_stop_terminal_observation_missing')
        if meta.get('post_stop_source_bounds_checked'):
            terminal=meta.get('terminal_source_check') or {}
            if not terminal.get('all_after_stop') or not terminal.get('feedback_after_stop'):item['errors'].append('terminal_source_bounds_not_after_stop')
        if not meta.get('live_exposure_delay_qualified'):item['warnings'].append('exposure_action_timing_unqualified')
        audits_path=p/'observation_audit.json';trans_path=p/'transitions.json'
        audits=json.loads(audits_path.read_text()) if audits_path.exists() else []
        transitions=json.loads(trans_path.read_text()) if trans_path.exists() else []
        if len(audits)!=item['transitions']+1:item['errors'].append('observation_audit_count_mismatch')
        if len(transitions)!=item['transitions']:item['errors'].append('transition_audit_count_mismatch')
        maxima=np.zeros(6);invalid_reasons={}
        for t in transitions:
            physical=t.get('audit',{}).get('physical_nominal_a')
            if physical is not None:maxima=np.maximum(maxima,np.abs(physical))
            if not t.get('valid'):
                reason=t.get('audit',{}).get('error_kind') or t.get('audit',{}).get('error','unknown_interval')
                invalid_reasons[reason]=invalid_reasons.get(reason,0)+1
        item['max_abs_action_a_si']=maxima.tolist();item['invalid_reasons']=invalid_reasons
        if invalid_reasons:item['errors'].append('invalid_action_intervals')
        versions={x.get('grasp_version') for x in audits};force_versions={x.get('force_quality',{}).get('force_version') for x in audits};tares={x.get('force_quality',{}).get('tare_id') for x in audits}
        if len(versions)>1 or versions and next(iter(versions))!=meta.get('grasp_version'):item['errors'].append('mixed_grasp_versions')
        if len(force_versions)>1 or len(tares)>1:item['errors'].append('mixed_force_calibration_versions')
        item['tare_ids']=list(tares);item['force_versions']=list(force_versions)
        if None in tares:item['warnings'].append('force_not_tared_or_legacy_force_metadata')
        for a in audits:
            stamp=a.get('anchor_ns');cams=a.get('camera_ns');feedback=a.get('feedback_ns')
            if stamp is not None and cams and (max(cams)>stamp or max(stamp-v for v in cams)>150_000_000 or max(cams)-min(cams)>75_000_000):item['errors'].append('camera_host_timing_gate_failed')
            if stamp is not None and feedback is not None and not 0<=stamp-feedback<=50_000_000:item['errors'].append('robot_host_timing_gate_failed')
            if run.get('offline_only'):
                proofs=a.get('source_camera_proof',{})
                if set(proofs)!={'head','wrist'}:item['errors'].append('offline_camera_proof_missing')
                else:
                    timing=run.get('timing_profile',{}).get('document',{});delays=timing.get('camera_delay_ns',{});bounds=timing.get('camera_delay_bounds_ns',{})
                    for name,proof in proofs.items():
                        if proof.get('jpeg_complete') is False or (run.get('camera_jpeg_completeness_checked') and proof.get('jpeg_complete') is not True):item['errors'].append('offline_camera_jpeg_incomplete')
                        try:
                            header=proof['header_ns'];delay=delays[name];lo,hi=bounds.get(name,[delay,delay]);exposure=[header-hi,header-lo]
                            if proof['corrected_ns']!=header-delay or proof['estimated_exposure_range_ns']!=exposure or exposure[1]>stamp or proof['recorded_ns']>stamp+timing['common_lag_ns']:item['errors'].append('offline_camera_time_proof_invalid')
                        except (KeyError,TypeError,ValueError):item['errors'].append('offline_camera_time_proof_invalid')
        if run.get('offline_only') and audits:
            stop=meta.get('terminal_source_check',{}).get('accepted_stop_ns')
            proofs=audits[-1].get('source_camera_proof',{})
            if stop is None or len(proofs)!=2 or any(p.get('estimated_exposure_range_ns',[0])[0]<=stop for p in proofs.values()) or audits[-1].get('feedback_ns',0)<=stop:item['errors'].append('offline_terminal_not_after_stop')
        item['errors']=list(dict.fromkeys(item['errors']))
        if (p/'episode.npz').exists() and not synthetic:
            try:episode=load_episode(p/'episode.npz',cfg)
            except ValueError as e:item['errors'].append('episode_contract:'+str(e))
            else:
                if run.get('offline_only') and parent_file is not None and parent_file.is_file():
                    try:parent_episode=load_episode(parent_file,cfg)
                    except (OSError,ValueError,KeyError):item['errors'].append('offline_parent_episode_invalid')
                    else:
                        preserved=all(np.array_equal(getattr(episode,k),getattr(parent_episode,k)) for k in ['actions','rewards','terminated','truncated','human'])
                        preserved=preserved and all(np.array_equal(episode.observations[k],parent_episode.observations[k]) for k in ['state','state_mask','tactile','tactile_mask'])
                        preserved=preserved and episode.metadata['timestamps_ns']==parent_episode.metadata['timestamps_ns']
                        item['original_actions_state_tactile_preserved']=bool(preserved)
                        if not preserved:item['errors'].append('offline_reexport_changed_recorded_labels_or_state')
                if not item['errors']:
                    report['real_exported']+=1
                    if episode.metadata.get('success'):report['real_successes']+=1
        elif not synthetic:item['errors'].append('no_trainable_episode_export')
        if not synthetic and item['errors']:report['blocking'].append('episode_invalid:'+p.name)
        if not synthetic and not meta.get('live_exposure_delay_qualified'):report['blocking'].append('real_exposure_action_timing_unqualified')
        report['episodes'].append(item)
    if report['real_successes']<3:report['blocking'].append('fewer_than_three_valid_real_successes')
    if report['real_successes']<10:report['warnings'].append('planned_10_to_20_demonstrations_not_yet_reached')
    report['blocking']=list(dict.fromkeys(report['blocking']));report['ready_for_training']=not report['blocking']
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--strict',action='store_true');args=p.parse_args(argv)
    result=audit_run(args.run);payload=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:
        if args.output.exists():p.error('audit output already exists; preserve prior reports')
        args.output.write_text(payload)
    print(payload,end='')
    if args.strict and not result['ready_for_training']:raise SystemExit(1)

if __name__=='__main__':main()
