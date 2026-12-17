"""Read-only A-insertion session monitor. No ROS, torch, SDK or publishers."""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,math,threading,time,zipfile
from pathlib import Path
from urllib.parse import urlparse
import numpy as np


def read_json(path,errors):
    path=Path(path)
    try:
        def reject(value):raise ValueError('nonfinite JSON: '+value)
        value=json.loads(path.read_text(),parse_constant=reject)
        if not isinstance(value,dict):raise ValueError('expected JSON object')
        return value
    except FileNotFoundError:return None
    except (OSError,ValueError) as exc:
        errors.append(dict(path=str(path),error=str(exc)));return None


def role_status(directory,now,errors,stale_seconds):
    if not directory:return dict(state='UNKNOWN',data={},age_s=None)
    path=Path(directory)/'status.json';data=read_json(path,errors)
    if data is None:return dict(state='UNKNOWN',data={},age_s=None)
    age=now-path.stat().st_mtime
    state='FAILED' if data.get('failure') else 'CLOSED' if data.get('closed') else 'CLOCK_AHEAD' if age<-1 else 'STALE' if age>stale_seconds else 'LIVE'
    return dict(state=state,data=data,age_s=age,source=str(path))


class AInsertionMonitor:
    def __init__(self,target_file,*,stale_seconds=5.):
        self.target_file=Path(target_file).resolve();self.stale_seconds=stale_seconds
        self.lock=threading.Lock();self.cache={};self.metric_points=[];self.last_metric=None;self.last_run=None;self.last_learner=None

    def snapshot(self,now=None):
        with self.lock:return self._snapshot(time.time() if now is None else now)

    def _snapshot(self,now):
        errors=[];target=read_json(self.target_file,errors)
        if not target or target.get('schema')!='omi-a-monitor-target-v1':raise ValueError('invalid monitor target configuration')
        run=Path(target['run']).resolve()
        if not run.is_dir():raise ValueError('monitor run does not exist')
        if str(run)!=self.last_run:
            self.cache.clear();self.metric_points=[];self.last_metric=None;self.last_run=str(run)
        if target.get('learner')!=self.last_learner:
            self.metric_points=[];self.last_metric=None;self.last_learner=target.get('learner')
        info=read_json(run/'run.json',errors) or {};observer=role_status(run,now,errors,self.stale_seconds)
        actor=role_status(target.get('actor'),now,errors,self.stale_seconds)
        last_policy=role_status(target.get('policy_actor',target.get('actor')),now,errors,self.stale_seconds)
        learner=role_status(target.get('learner'),now,errors,self.stale_seconds)
        index=read_json(Path(target['learner'])/'latest_actor.json',errors) if target.get('learner') else None
        manifest=read_json(Path(target['learner'])/'manifest.json',errors) if target.get('learner') else None
        episodes=[];run_roots=[run]
        for name in target.get('history_runs',[]):
            source=Path(name).resolve()
            if source not in run_roots:run_roots.append(source)
        # Read every persisted summary, never status.json's last-ten window.
        for summary_path in sorted(path for source in run_roots for path in (source/'episodes').glob('*/summary.json')):
            episode_path=summary_path.with_name('episode.npz')
            try:key=(summary_path.stat().st_mtime_ns,episode_path.stat().st_mtime_ns if episode_path.exists() else None)
            except OSError as exc:errors.append(dict(path=str(summary_path),error=str(exc)));continue
            cached=self.cache.get(str(summary_path))
            if cached and cached[0]==key:
                row,issues=cached[1],cached[2];errors.extend(issues);episodes.append(row);continue
            issues=[];summary=read_json(summary_path,issues)
            if not summary:errors.extend(issues);continue
            metadata={};reward=None
            if episode_path.exists():
                try:
                    # Only metadata/reward members are loaded, never image arrays.
                    with np.load(episode_path,allow_pickle=False) as data:
                        metadata=json.loads(str(data['metadata']))
                        if 'rewards' in data:reward=float(np.asarray(data['rewards']).sum())
                    if reward is not None and not math.isfinite(reward):raise ValueError('nonfinite episode reward')
                except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile) as exc:issues.append(dict(path=str(episode_path),error=str(exc)));reward=None
            stamps=metadata.get('timestamps_ns',[]);outcome=summary.get('outcome','unknown')
            row=dict(id=summary.get('id',summary_path.parent.name),outcome=outcome,
                source_run=str(summary_path.parent.parent.parent),
                transitions=summary.get('transitions',0),valid_transitions=summary.get('valid_transitions',0),
                exported=bool(summary.get('rl_episode_exported',False) and episode_path.exists() and not issues),export_error=summary.get('export_error'),
                human_intervened=metadata.get('human_intervened'),takeovers=metadata.get('takeovers'),
                policy_version=metadata.get('policy_version'),reward=reward,
                start_ns=stamps[0] if stamps else summary_path.stat().st_mtime_ns,
                duration_s=(stamps[-1]-stamps[0])/1e9 if len(stamps)>1 else None)
            self.cache[str(summary_path)]=(key,row,issues);errors.extend(issues);episodes.append(row)
        unique={}
        for row in episodes:
            if row['id'] in unique:
                errors.append(dict(path=row['source_run'],error='duplicate physical episode excluded from counts: '+row['id']));continue
            unique[row['id']]=row
        episodes=sorted(unique.values(),key=lambda row:row['start_ns'])
        counts=Counter(row['outcome'] for row in episodes);completed=len(episodes)
        outcomes=dict(completed=completed,success=counts['success'],not_success=completed-counts['success'],
            manual_failure=counts['manual_failure'],timeout=counts['timeout'],fault=counts['fault'],
            other=sum(n for k,n in counts.items() if k not in ('success','manual_failure','timeout','fault')),
            success_fraction=counts['success']/completed if completed else None,
            intervention_episodes=sum(row['human_intervened'] is True for row in episodes),
            takeovers=sum(row['takeovers'] or 0 for row in episodes),
            exported=sum(bool(row['exported']) for row in episodes),
            transitions=sum(row['valid_transitions'] for row in episodes))
        ls=learner['data'];metric=ls.get('metrics',{}).get('critic_loss');update=ls.get('learner_updates')
        actor_updates=ls.get('actor_updates');counter_source='recorded'
        settings=(manifest or {}).get('config',{});warmup=settings.get('actor_warmup_updates',0)
        if actor_updates is None and isinstance(update,int) and isinstance(settings.get('actor_update_every'),int) and settings['actor_update_every']>0:
            every=settings['actor_update_every'];actor_updates=max(0,update//every-warmup//every);counter_source='reconstructed_legacy_config'
        if isinstance(metric,(int,float)) and math.isfinite(metric) and (str(target.get('learner')),update)!=self.last_metric:
            self.metric_points.append(dict(update=update,critic_loss=metric,observed_ns=int(now*1e9)))
            self.metric_points=self.metric_points[-2000:];self.last_metric=(str(target.get('learner')),update)
        manual_only=actor['data'].get('role')=='MANUAL_ONLY_EXECUTION'
        active_loaded=None if manual_only or actor['state']!='LIVE' or actor['data'].get('role')!='A_POLICY_EXECUTION' else actor['data'].get('loaded_policy_version',0)
        return dict(schema='omi-a-training-monitor-v1',now_ns=int(now*1e9),run=str(run),run_id=info.get('run_id'),
            label=target.get('label','本轮在线回合'),note=target.get('note',''),dashboard=info.get('dashboard','http://127.0.0.1:8771/'),
            observer=observer,actor=actor,learner=learner,manual_only=manual_only,errors=errors,source_runs=[str(p) for p in run_roots],
            outcomes=outcomes,episodes=episodes,metrics_history=self.metric_points.copy(),
            weights=dict(trained=update,published=(index or {}).get('learner_updates'),loaded=active_loaded,
                actor_updates=actor_updates,actor_updates_source=counter_source,
                offline_actor_updates=ls.get('offline_actor_updates',0),
                loaded_offline_actor_updates=None if active_loaded is None else actor['data'].get('loaded_offline_actor_updates',0),
                actor_warmup_remaining=ls.get('actor_warmup_remaining',max(0,warmup-update) if isinstance(update,int) else None),
                last_loaded=last_policy['data'].get('loaded_policy_version'),
                published_checkpoint=(index or {}).get('path')),
            training_demo_episodes=target.get('training_demo_episodes'),heldout_episodes=target.get('heldout_episodes'))


def handler_for(monitor):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlparse(self.path).path;assets=Path(__file__).with_name('static')
            try:
                if path=='/':payload=(assets/'monitor.html').read_bytes();kind='text/html; charset=utf-8'
                elif path=='/monitor.js':payload=(assets/'monitor.js').read_bytes();kind='text/javascript; charset=utf-8'
                elif path=='/monitor.css':
                    payload=(Path(__file__).parents[1]/'hil/static/training_monitor.css').read_bytes();kind='text/css; charset=utf-8'
                elif path=='/api/state':payload=json.dumps(monitor.snapshot(),ensure_ascii=False,allow_nan=False).encode();kind='application/json; charset=utf-8'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
            except (OSError,ValueError,KeyError) as exc:self.send_error(503,str(exc))
        def do_POST(self):self.send_error(405,'Read-only monitor')
        def log_message(self,*_):pass
    return Handler


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target-file',type=Path,required=True);p.add_argument('--port',type=int,default=8772);p.add_argument('--stale-seconds',type=float,default=5.)
    args=p.parse_args(argv)
    if not 1<=args.port<=65535 or not 0<args.stale_seconds<float('inf'):p.error('invalid port/stale-seconds')
    monitor=AInsertionMonitor(args.target_file,stale_seconds=args.stale_seconds);monitor.snapshot()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(monitor));print(f'A INSERTION MONITOR · READ ONLY http://127.0.0.1:{args.port}/',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
