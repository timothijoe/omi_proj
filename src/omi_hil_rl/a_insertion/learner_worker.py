"""Explicitly started closed-episode SAC worker. No ROS, SDK or motion.
No training is started by importing this module, observer, or actor.
"""
from pathlib import Path
import argparse,hashlib,json,os,time,zipfile,signal
from contextlib import contextmanager
from .config import Config
from .replay import Replay
from .data import load_episode,cache_visual_features,cache_reference_actions
from .runtime import UpdateBudget


@contextmanager
def deferred_stop_signals():
    """Finish an in-progress update instead of serializing a half Adam step."""
    state={'requested':False}
    def stop(*_):state['requested']=True
    previous={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        for s in previous:signal.signal(s,stop)
        yield state
    finally:
        for s,handler in previous.items():signal.signal(s,handler)


def admit_episode(path,cfg,*,demonstration):
    e=load_episode(path,cfg)
    if e.metadata.get('training_excluded'):raise ValueError('evaluation-only episode cannot enter learner')
    if str(e.metadata.get('source','')).startswith('SYNTHETIC'):raise ValueError('synthetic episodes are not real training data')
    if not e.metadata.get('live_exposure_delay_qualified') or not e.metadata.get('timing_profile_sha256'):raise ValueError('episode exposure/action timing is not qualified')
    expected='human_demo' if demonstration else 'online_rl'
    if e.metadata.get('source')!=expected:raise ValueError('episode source mismatch')
    if demonstration and (not e.metadata.get('success') or not bool(e.human.all())):raise ValueError('demonstration must be a successful all-human episode')
    return e


def validate_protected_start_source(learner,online_run,seed_runs,resume_state=None):
    """An initial protected BC branch starts a new, empty online pool."""
    if (learner.candidate_metadata or {}).get('method')!='protected_bc_start_v1':return
    if learner.updates:
        if resume_state is None:raise ValueError('protected continuation requires explicit resume-state accounting')
        return
    if seed_runs:raise ValueError('protected BC fresh start cannot import historical online seeds')
    expected=learner.candidate_metadata.get('provenance',{}).get('fresh_online_run')
    if not expected or Path(expected).resolve()!=Path(online_run).resolve():
        raise ValueError('protected BC fresh start requires its declared new online run')
    if list((Path(online_run)/'episodes').glob('*/episode.npz')):
        raise ValueError('protected BC fresh start requires an empty online pool')


def validate_update_mode(learner,max_updates,*,critic_only=False,allow_actor_updates=False):
    if critic_only and allow_actor_updates:raise ValueError('conflicting update modes')
    if critic_only and (not learner.cfg.freeze_encoder or max_updates<=learner.updates):
        raise ValueError('critic-only mode requires a frozen encoder and a finite higher update cap')
    protected=(learner.candidate_metadata or {}).get('method')=='protected_bc_start_v1'
    may_update_actor=not max_updates or max_updates>max(learner.updates,learner.cfg.actor_warmup_updates)
    if protected and learner.actor_updates==0 and may_update_actor and not critic_only and not allow_actor_updates:
        raise ValueError('first Actor updates require explicit --allow-actor-updates; use --critic-only to preserve BC')


def closed_seed_sources(directories,target_run):
    """Archived online episodes repopulate replay without issuing update debt."""
    rows=[];seen=set()
    for directory in directories:
        root=Path(directory).resolve()
        if root in seen:raise ValueError('duplicate seed run')
        seen.add(root);info=json.loads((root/'run.json').read_text())
        if info.get('evaluation_only'):raise ValueError('evaluation-only run cannot seed training')
        if info.get('mode')!='human_intervention_rl' or info.get('offline_only') or info.get('run_id')==target_run.get('run_id'):
            raise ValueError('seed requires a different original online run')
        if not json.loads((root/'status.json').read_text()).get('closed'):raise ValueError('close seed run before resuming')
        if info.get('profile_sha256')!=target_run.get('profile_sha256') or info.get('timing_profile',{}).get('sha256')!=target_run.get('timing_profile',{}).get('sha256'):
            raise ValueError('seed camera/timing profile mismatch')
        if info.get('raw_recording_required') and not (root/'raw_bag/metadata.yaml').is_file():raise ValueError('seed raw recording not finalized')
        rows.extend(dict(path=path,run_id=info['run_id']) for path in sorted((root/'episodes').glob('*/episode.npz')))
    return rows


class ClosedEpisodeUpdates:
    """An episode-late learner with bounded update debt and pure injectable I/O."""
    def __init__(self,cfg,learner,replay,*,max_pending=None,critic_only=False):
        if type(critic_only) is not bool:raise ValueError('critic_only must be an explicit boolean')
        if critic_only and not cfg.freeze_encoder:raise ValueError('critic-only engine requires frozen encoder')
        self.cfg=cfg;self.learner=learner;self.replay=replay;self.seen=set()
        self.critic_only=critic_only
        capacity=max_pending or int(2*cfg.hz*cfg.episode_seconds*cfg.updates_per_transition)
        self.budget=UpdateBudget(cfg.updates_per_transition,max_pending=capacity);self.last_metrics={};self.seeded=0
        self.base_updates=learner.updates;self.records={};self.episode_ids=set()
        self.demo_records=[e.metadata.get('source_record') for e,d in getattr(replay,'episodes',[]) if d]
    def _record(self,key,episode,provenance,credited):
        episode_id=getattr(episode,'metadata',{}).get('episode_id',str(key))
        if episode_id in self.episode_ids:raise ValueError('duplicate physical episode under a different path')
        return dict(provenance or {},path=str(key),episode_id=episode_id,
                    transitions=len(episode.actions),credited_updates=credited)
    def add_seed(self,key,episode,*,provenance=None):
        if key in self.seen:return False
        record=self._record(key,episode,provenance,0)
        self.replay.add(episode,demonstration=False);self.seen.add(key);self.seeded+=1
        self.records[key]=record;self.episode_ids.add(record['episode_id']);return True
    def add_online(self,key,episode,*,provenance=None):
        if key in self.seen:return False
        record=self._record(key,episode,provenance,len(episode.actions)*self.cfg.updates_per_transition)
        self.replay.add(episode,demonstration=False);self.seen.add(key);self.budget.observe(len(episode.actions))
        self.records[key]=record;self.episode_ids.add(record['episode_id']);return True
    def step(self,maximum=1):
        n=self.budget.claim(maximum)
        for _ in range(n):
            batch=self.replay.sample()
            self.last_metrics=self.learner.update(batch,critic_only=True) if self.critic_only else self.learner.update(batch)
        return n
    def status(self):
        return dict(episodes=len(self.seen),learner_updates=self.learner.updates,pending=self.budget.pending,
                    update_mode='critic_only' if self.critic_only else 'actor_and_critic',
                    seeded_online_episodes=self.seeded,new_online_episodes=len(self.seen)-self.seeded,
                    actor_updates=getattr(self.learner,'actor_updates',None),actor_warmup_remaining=max(0,self.cfg.actor_warmup_updates-self.learner.updates),
                    dropped_credits=self.budget.dropped,completed_updates=self.budget.completed,metrics=self.last_metrics,
                    offline_actor_updates=getattr(self.learner,'offline_actor_updates',0),
                    budget_base_updates=self.base_updates,accepted_episode_ids=sorted(self.episode_ids),
                    execution_restriction=getattr(self.learner,'execution_restriction',None))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--config',type=Path,required=True);p.add_argument('--demos',type=Path,required=True)
    p.add_argument('--online-run',type=Path,required=True);p.add_argument('--initial-learner',type=Path,required=True);p.add_argument('--initial-policy',type=Path,required=True)
    p.add_argument('--backbone',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--max-updates',type=int,default=0);p.add_argument('--snapshot-every',type=int,default=250)
    p.add_argument('--initialize-from-bc',action='store_true',help='explicit BC-only migration of warmup, actor LR scale, exploration std bound and BC regularization; no geometry/reward/architecture changes')
    p.add_argument('--seed-online-run',type=Path,action='append',default=[],help='closed prior online replay; no repeated update credits')
    p.add_argument('--resume-state',type=Path,help='checkpoint-bound replay order, sampler RNG and remaining update credits')
    p.add_argument('--wait-for-new-episode',action='store_true',help='hold restored update credits until a completed episode from this live run is admitted')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--critic-only',action='store_true',help='freeze Actor and temperature beyond warmup too; requires frozen encoder and finite update cap')
    modes.add_argument('--allow-actor-updates',action='store_true',help='explicitly permit first protected Actor updates or leave a recorded critic-only phase; not permission to execute new weights')
    args=p.parse_args(argv);cfg=Config.from_file(args.config)
    if not cfg.training_ready:p.error('Training remains disabled until all required system/data checks pass')
    if args.output.exists():p.error('output must be new')
    demos=[]
    for f in sorted(set(args.demos.glob('*/episode.npz'))|set(args.demos.glob('episodes/*/episode.npz'))):
        episode=admit_episode(f,cfg,demonstration=True)
        episode.metadata['source_record']=dict(episode_id=episode.metadata['episode_id'],
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),transitions=len(episode.actions))
        demos.append(episode)
    if len(demos)<3:p.error('at least three qualified real successful demonstrations required')
    run=json.loads((args.online_run/'run.json').read_text())
    if run.get('evaluation_only'):p.error('evaluation-only run cannot feed a learner')
    if run.get('mode')!='human_intervention_rl':p.error('online source is not an actual RL recording run')
    seed_inputs=closed_seed_sources(args.seed_online_run,run)
    # Imports/optimizer construction occur only after both data and explicit gate checks.
    import torch
    from .learning import Learner
    from .runtime import save_policy,validate_policy_pair
    from .collection import dump
    learner=Learner(cfg,device=args.device,backbone_path=args.backbone);learner.load(args.initial_learner,initialize_from_bc=args.initialize_from_bc)
    try:validate_update_mode(learner,args.max_updates,critic_only=args.critic_only,allow_actor_updates=args.allow_actor_updates)
    except ValueError as exc:p.error(str(exc))
    try:validate_protected_start_source(learner,args.online_run,args.seed_online_run,args.resume_state)
    except ValueError as exc:p.error(str(exc))
    initial=torch.load(args.initial_policy,map_location='cpu',weights_only=True)
    if initial.get('synthetic') or initial.get('schema')!='omi-a-insertion-policy-v1' or initial['contract']!=cfg.fingerprint:p.error('initial actor is not the qualified real policy')
    if int(initial.get('learner_updates',0))+int(initial.get('bc_updates',0))<=0:p.error('initial actor has no BC/SAC training updates')
    try:validate_policy_pair(learner,initial,initialize_from_bc=args.initialize_from_bc)
    except ValueError as exc:p.error(str(exc))
    replay=Replay(cfg,reward_version=demos[0].metadata['reward_version'])
    for e in demos:
        cache_visual_features(learner.encoder,e);cache_reference_actions(learner,e);replay.add(e,demonstration=True)
    from .worker_resume import read_resume_state,order_seed_records,restore_engine_state,save_resume_state
    resume=read_resume_state(args.resume_state,learner,args.initial_learner,args.initial_policy) if args.resume_state else None
    restored_live_paths=set()
    if resume:
        episodes_dir=(args.online_run/'episodes').resolve()
        for record in resume['records']:
            path=Path(record['path']).resolve()
            if path.parent.parent!=episodes_dir or path.name!='episode.npz':continue
            if path.parent.name!=record['episode_id']:raise ValueError('live resume episode path/ID mismatch')
            seed_inputs.append(dict(path=path,run_id=run['run_id']))
            restored_live_paths.add(str(path))
    engine=ClosedEpisodeUpdates(cfg,learner,replay,critic_only=args.critic_only);seed_records=[];seed_ids=set();loaded_seeds=[]
    for row in seed_inputs:
        path=row['path'];e=admit_episode(path,cfg,demonstration=False)
        if e.metadata.get('run_id')!=row['run_id'] or e.metadata['episode_id'] in seed_ids:raise ValueError('seed provenance or duplicate physical episode')
        seed_ids.add(e.metadata['episode_id'])
        loaded_seeds.append((row,e,hashlib.sha256(path.read_bytes()).hexdigest()))
    if resume:loaded_seeds=order_seed_records(loaded_seeds,resume)
    for row,e,digest in loaded_seeds:
        path=row['path'];cache_visual_features(learner.encoder,e);cache_reference_actions(learner,e)
        engine.add_seed(str(path.resolve()),e,provenance=dict(sha256=digest))
        seed_records.append(dict(path=str(path),episode_id=e.metadata['episode_id'],sha256=digest,updates_credited=0))
    if resume:restore_engine_state(engine,resume,allow_actor_enable=args.allow_actor_updates)
    args.output.mkdir(parents=True)
    initial_hash=hashlib.sha256(args.initial_policy.read_bytes()).hexdigest();initial_learner_hash=hashlib.sha256(args.initial_learner.read_bytes()).hexdigest()
    started_ns=time.time_ns()
    dump(args.output/'manifest.json',dict(role='EXPLICIT_REAL_SAC_WORKER',started_ns=started_ns,device=args.device,config=cfg.document(),initial_policy_sha256=initial_hash,initial_learner_sha256=initial_learner_hash,initialization=learner.initialization,seeded_online=seed_records,resume_state=None if args.resume_state is None else str(args.resume_state),robot_sdk_connected=False,motion_publisher=False,update_mode='critic_only' if args.critic_only else 'actor_and_critic',max_updates=args.max_updates,explicit_actor_update_opt_in=args.allow_actor_updates,wait_for_new_episode=args.wait_for_new_episode))
    last_scan=last_snapshot=0.;seen_paths=restored_live_paths;errors={}
    def snapshot():
        version=learner.updates;model=args.output/f'actor_{version:08d}.pt';full=args.output/f'learner_{version:08d}.pt'
        if not model.exists():save_policy(learner,model)
        if not full.exists():
            temp=full.with_suffix('.pt.pending');learner.save(temp);os.replace(temp,full)
        resume_path=args.output/f'resume_{version:08d}.json'
        save_resume_state(engine,full,model,resume_path)
        dump(args.output/'latest_actor.json',dict(schema='omi-a-online-actor-index-v1',path=model.name,sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
             contract=cfg.fingerprint,backbone_sha256=learner.encoder.backbone_hash,initial_policy_sha256=initial_hash,initial_learner_sha256=initial_learner_hash,learner_updates=version,actor_updates=learner.actor_updates,
             offline_actor_updates=learner.offline_actor_updates,execution_restriction=learner.execution_restriction,
             resume_state=resume_path.name))
    snapshot()
    failure=None
    with deferred_stop_signals() as stop:
        try:
            while not stop['requested'] and (not args.max_updates or learner.updates<args.max_updates):
                now=time.monotonic()
                if now-last_scan>.5:
                    for f in sorted((args.online_run/'episodes').glob('*/episode.npz')):
                        if stop['requested']:break
                        key=str(f.resolve())
                        if key in seen_paths:continue
                        try:
                            e=admit_episode(f,cfg,demonstration=False)
                            if e.metadata.get('run_id')!=run['run_id']:raise ValueError('online episode belongs to a different run')
                            cache_visual_features(learner.encoder,e);cache_reference_actions(learner,e)
                            engine.add_online(key,e,provenance=dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
                        except (ValueError,OSError,EOFError,KeyError,zipfile.BadZipFile) as ex:errors[key]=str(ex);continue
                        seen_paths.add(key);errors.pop(key,None)
                    last_scan=now
                if stop['requested']:break
                if (not args.wait_for_new_episode or len(engine.records)>engine.seeded) and engine.step(1):
                    if learner.updates%args.snapshot_every==0 or engine.budget.pending==0:snapshot();last_snapshot=now
                else:time.sleep(.05)
                dump(args.output/'status.json',dict(engine.status(),started_ns=started_ns,device=args.device,input_errors=errors,closed=False))
        except BaseException as exc:
            failure=repr(exc);raise
        finally:
            if failure is None:snapshot()
            dump(args.output/'status.json',dict(engine.status(),started_ns=started_ns,device=args.device,input_errors=errors,closed=True,failure=failure))

if __name__=='__main__':main()
