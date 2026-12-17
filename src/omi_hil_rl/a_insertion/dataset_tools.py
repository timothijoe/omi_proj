"""Offline BC corpus preparation and held-out evaluation. No ROS, SDK or training."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from .config import Config
from .data import load_episode

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def episode_files(directory):
    root=Path(directory)
    return sorted(set(root.glob('*/episode.npz'))|set(root.glob('episodes/*/episode.npz')))

def prepare_corpus(runs,output,cfg,*,latest=None,minimum=3):
    output=Path(output)
    if output.exists():raise FileExistsError('preserve previous corpus; output must be new')
    if latest is not None and latest<1 or minimum<3:raise ValueError('invalid corpus count')
    selected=[];excluded=[];identities=set()
    for directory in runs:
        root=Path(directory).resolve();info=json.loads((root/'run.json').read_text())
        if info.get('mode')!='human_demonstration':raise ValueError('BC corpus requires real human collection/re-export runs')
        from .audit import audit_run
        audit=audit_run(root);errors_by_id={row['id']:row['errors'] for row in audit['episodes']}
        global_errors=[r for r in audit['blocking'] if r not in ('system_training_gate_not_qualified','fewer_than_three_valid_real_successes') and not r.startswith('episode_invalid:')]
        if global_errors:raise ValueError('source run provenance/alignment audit failed: '+str(global_errors))
        if not info.get('timing_profile',{}).get('qualified'):raise ValueError('source run timing profile remains unqualified')
        if not info.get('offline_only') and not json.loads((root/'status.json').read_text()).get('closed'):raise ValueError('close the human collection before preparing a corpus')
        for path in episode_files(root):
            e=load_episode(path,cfg);m=e.metadata;eid=m['episode_id']
            if not m.get('success') or m.get('source')!='human_demo' or not e.human.all():
                excluded.append(dict(id=eid,path=str(path),reason='not_a_successful_pure_human_demonstration'));continue
            if eid in identities:raise ValueError('same physical episode supplied more than once: '+eid)
            identities.add(eid)
            if errors_by_id.get(path.parent.name):raise ValueError('episode audit failed: '+eid)
            if m['calibration_version']!=info['profile_sha256'] or m.get('timing_profile_sha256')!=info['timing_profile']['sha256']:raise ValueError('episode/run camera or timing profile mismatch: '+eid)
            if not m.get('live_exposure_delay_qualified') or not m.get('timing_profile_sha256'):raise ValueError('real alignment remains unqualified: '+eid)
            proof=m.get('terminal_source_check') or {}
            if not m.get('post_stop_terminal_capture') or not proof.get('all_after_stop') or not proof.get('feedback_after_stop'):raise ValueError('missing actual post-stop source evidence: '+eid)
            audits=json.loads(path.with_name('observation_audit.json').read_text())
            if len(audits)!=len(e.actions)+1:raise ValueError('audit/observation count mismatch: '+eid)
            grasps={a['grasp_version'] for a in audits};forces={a['force_quality']['force_version'] for a in audits};tares={a['force_quality'].get('tare_id') for a in audits}
            if len(grasps)!=1 or len(forces)!=1 or len(tares)!=1:raise ValueError('mixed calibration within episode: '+eid)
            warnings=[]
            if None in tares:warnings.append('force_not_tared_candidate_input_only')
            if any('direction_unknown_at_tare' in a['force_quality'].get('untrusted_reasons',[]) for a in audits):warnings.append('friction_direction_unknown_at_tare')
            selected.append(dict(id=eid,path=str(path.resolve()),sha256=sha(path),source_run=str(root),source_run_sha256=sha(root/'run.json'),start_ns=m['timestamps_ns'][0],actions=len(e.actions),calibration_version=m['calibration_version'],timing_profile_sha256=m['timing_profile_sha256'],tare_ids=list(tares),warnings=warnings))
    selected.sort(key=lambda r:(r['start_ns'],r['id']))
    if latest is not None:
        excluded.extend(dict(id=r['id'],path=r['path'],reason='older_than_requested_latest_subset') for r in selected[:-latest])
        selected=selected[-latest:]
    if len({r['calibration_version'] for r in selected})>1 or len({r['timing_profile_sha256'] for r in selected})>1:raise ValueError('mixed camera/timing profiles; explicitly re-export first')
    output.mkdir(parents=True);episodes=output/'episodes';episodes.mkdir()
    for i,r in enumerate(selected):
        target=episodes/f'{i+1:04d}_{r["id"]}';target.mkdir();(target/'episode.npz').symlink_to(r['path'])
        (target/'source.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    report=dict(schema='omi-a-bc-corpus-v1',role='REAL_BC_CORPUS_REVIEW_ONLY',episodes=selected,excluded=excluded,real_successes=len(selected),actions=sum(r['actions'] for r in selected),data_contract_usable=len(selected)>=minimum,minimum_software_count=minimum,recommended_collection_count=10,training_started=False,system_training_ready=False,source_files_modified=False,prepared_ns=time.time_ns())
    (output/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    disabled=replace(cfg,training_ready=False)
    (output/'config_training_disabled.json').write_text(json.dumps(dict(schema='omi-a-insertion-config-file-v1',config=asdict(disabled),notes={'training_gate':'Preparation never enables training. Finish the separate system/data review first.'}),ensure_ascii=False,indent=2)+'\n')
    return report

def action_metrics(predicted,target,cfg):
    predicted=np.asarray(predicted);target=np.asarray(target)
    if predicted.shape!=target.shape or predicted.ndim!=2 or predicted.shape[1]!=6 or not len(target) or not np.isfinite(predicted).all() or not np.isfinite(target).all():raise ValueError('invalid action prediction matrix')
    error=predicted-target;scale=np.r_[np.full(3,cfg.action_translation_m*1000),np.full(3,np.degrees(cfg.action_rotation_rad))]
    mse=float(np.mean(error**2));baseline=float(np.mean(target**2))
    return dict(normalized_action_mse=mse,zero_action_baseline_mse=baseline,improvement_over_zero_fraction=1-mse/baseline if baseline else None,
                per_axis_rmse_mm_deg=(np.sqrt(np.mean(error**2,axis=0))*scale).tolist(),per_axis_abs_error_p95_mm_deg=(np.percentile(abs(error),95,axis=0)*scale).tolist(),
                axis_order=['x','y','z','rx','ry','rz'],units=['mm','mm','mm','deg','deg','deg'])

def evaluate(checkpoint,episodes,training_report,output,*,device='cpu',split='validation'):
    # Importing this module or preparing a corpus never constructs torch models.
    from .runtime import Policy
    import torch
    output=Path(output)
    if output.exists():raise FileExistsError('evaluation output must be new')
    torch.set_num_threads(2);policy=Policy.load(checkpoint,device=device)
    if policy.version+policy.bc_updates<=0:raise ValueError('evaluation requires a trained BC/SAC checkpoint')
    training=json.loads(Path(training_report).read_text())
    allowed=set(training['validation_episodes'] if split=='validation' else training['train_episodes']) if split!='all' else None
    predictions=[];targets=[];evaluated=[];latencies=[]
    for path in episode_files(episodes):
        e=load_episode(path,policy.cfg)
        if allowed is not None and e.metadata['episode_id'] not in allowed:continue
        for i in range(len(e.actions)):
            begin=time.perf_counter_ns();predictions.append(policy.act({k:v[i] for k,v in e.observations.items()},deterministic=True));latencies.append((time.perf_counter_ns()-begin)/1e6)
        targets.extend(e.actions);evaluated.append(e.metadata['episode_id'])
    if not targets:raise ValueError('no episodes in requested split')
    if allowed is not None and set(evaluated)!=allowed:raise ValueError('requested whole-episode split is incomplete')
    metrics=action_metrics(predictions,targets,policy.cfg)
    report=dict(role='OFFLINE_HUMAN_ACCEPTED_ACTION_IMITATION_EVALUATION',checkpoint_sha256=sha(checkpoint),split=split,episode_ids=evaluated,transitions=len(targets),metrics=metrics,
                inference_ms_p50=float(np.percentile(latencies,50)),inference_ms_p95=float(np.percentile(latencies,95)),bc_updates=policy.bc_updates,sac_updates=policy.version,training_stage=policy.training_stage,
                robot_connected=False,motion_publisher=False,training_started=False,note='Action imitation error is not autonomous insertion success rate. Targets are real accepted intents, not measured robot displacement.')
    output.mkdir(parents=True);(output/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(output/'predictions.npz',predicted=np.array(predictions),target=np.array(targets),inference_ms=np.array(latencies))
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare');prepare.add_argument('--run',action='append',type=Path,required=True);prepare.add_argument('--output',type=Path,required=True);prepare.add_argument('--config',type=Path);prepare.add_argument('--latest',type=int);prepare.add_argument('--minimum',type=int,default=3)
    evaluation=sub.add_parser('evaluate');evaluation.add_argument('--checkpoint',type=Path,required=True);evaluation.add_argument('--episodes',type=Path,required=True);evaluation.add_argument('--training-report',type=Path,required=True);evaluation.add_argument('--output',type=Path,required=True);evaluation.add_argument('--device',default='cpu');evaluation.add_argument('--split',choices=['validation','training','all'],default='validation')
    args=p.parse_args(argv)
    if args.command=='prepare':result=prepare_corpus(args.run,args.output,Config.from_file(args.config) if args.config else Config(),latest=args.latest,minimum=args.minimum)
    else:result=evaluate(args.checkpoint,args.episodes,args.training_report,args.output,device=args.device,split=args.split)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
