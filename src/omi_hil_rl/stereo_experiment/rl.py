"""Asynchronous native-stereo HIL RL, isolated from legacy RGB runs.

Only explicit --execute --enable-policy enables robot output. Preview uses no
publishers and no Learner. Fast runs continuously while Menu is held, and
complete geometry is recorded in both observations of each admitted transition.
"""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import signal
import sys
import time

import cv2
import numpy as np
import torch

from omi_hil_rl.hil.async_training import AsyncActor,LearnerProcess,checkpoint_probe,remaining_episode_budget
from omi_hil_rl.hil.exchange import atomic_json,owner_lock
from omi_hil_rl.hil.periodic_control import run_periodic
from omi_hil_rl.hil.stereo_recording import HeaderHistory,IMAGES,StereoRecording,file_digest,header_ns,preflight,require_native_stereo
from omi_hil_rl.hil.telemetry import TelemetryWriter
from omi_hil_rl.hil.shutdown import interpreter_path
from omi_hil_rl.real.operator_input import add_input_arguments,options_from_args
from .collect_native import require_native_rgb
from .disparity import ExternalBackend,FeatureConfig
from .fast_adaptation import SERIALIZED
from .live import NativePairs,same_calibration
from .rl_networks import VERSION,StereoSAC,load_actor
from .rl_prepare import load_session,read_options
from .rl_transport import StereoObservationBridge,StereoActionPipeline


def wait_for_stereo_policy(pipeline,idle,*,timeout=20.,clock=time.monotonic):
    deadline=clock()+timeout
    while clock()<deadline:
        idle()
        candidate=pipeline.take()
        if candidate is not None:
            obs=candidate[0]
            if (obs['history_mask'].all() and
                    (obs['stereo_geometry'][:,1].sum(axis=(1,2))>0).all()):
                return candidate
        time.sleep(.001)
    raise RuntimeError('Stereo policy not ready: no fresh complete-history candidate within warmup; inspect perception timing')


class StereoRLActor(AsyncActor):
    archive_loaded_checkpoints=False

    def __init__(self,*args,bridge,training=True,recording=None,**kwargs):
        super().__init__(*args,**kwargs);self.bridge=bridge;self.training_enabled=training
        self.recording=recording;self.recording_draining=False

    def state(self,phase,**details):
        self.recording_draining=phase in ('SAVING','EPISODE_RECORDED')
        if not self.training_enabled and phase=='EPISODE_RECORDED':self.completed+=1
        details.update(stereo=True,learner_enabled=self.training_enabled,replay_writes=self.training_enabled,
            perception=self.bridge.summary(),observation_reference='perception availability; camera capture reference recorded separately')
        super().state(phase,**details)

    def load(self,expected=None):
        self.transport.stop();self.close_pipeline();self.transport.reset_requires_release=True;self.state('LOADING')
        def work():
            actor,version,recipe=load_actor(self.run/'actor.pt',self.config.replay_contract(),self.device)
            if self.recipe is not None and recipe!=self.recipe:raise ValueError('stereo recipe changed during task')
            if self.version is not None and version<=self.version:return None
            probe,kind=checkpoint_probe(self.run,self.config,self.transport)
            with torch.inference_mode():
                action=actor.sample({k:torch.as_tensor(v,device=self.device)[None] for k,v in probe.items()},True)[0]
            if not torch.isfinite(action).all() or (action.abs()>1).any():raise ValueError('invalid stereo RL probe')
            if self.training_enabled:
                from omi_hil_rl.hil.checkpoint_archive import archive_loaded_policy
                archive_loaded_policy(self.run,actor,version,recipe,self.config.replay_contract(),
                    complete_episodes=self.completed,model_version=VERSION)
            return actor,version,recipe,kind
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(work)
            while not future.done():self.idle();time.sleep(.005)
            candidate=future.result()
        if candidate is not None:
            self.actor,self.version,self.recipe,self.last_checkpoint_probe_kind=candidate
            print('STEREO_RL_POLICY_LOADED:',self.version,flush=True)
        self.last_reload_check=self.completed;actor=self.actor
        def infer(observation):
            with torch.inference_mode():
                return actor.sample({k:torch.as_tensor(v,device=self.device)[None] for k,v in observation.items()},True)[0][0].cpu().numpy()
        def unavailable(reason):
            self.bridge.stop_expired_policy(reason)
        self.pipeline=StereoActionPipeline(infer,self.bridge,unavailable);self.transport.policy_pipeline=self.pipeline
        print('STEREO_POLICY_WARMING: 等待新鲜双目策略候选；松开Menu，看到READY后再按数字1。',flush=True)
        self.state('LOADING',stereo_policy_warming=True)
        wait_for_stereo_policy(self.pipeline,self.idle)
        print('STEREO_POLICY_READY: 双目和策略已就绪，按数字1开始。',flush=True)
        self.transport.buttons.previous['start']=True
        self.state('WAIT_START')

    def periodic_monitor_start(self,episode,started):
        if self.recording is not None:self.recording.begin_episode(episode)

    def periodic_monitor_end(self,episode):
        if self.recording is not None:self.recording.end_episode(episode)

    def run_episodes(self,episodes):
        if self.training_enabled:
            session=json.loads((self.run/'async_session.json').read_text())
            episodes=remaining_episode_budget(self.run,session,episodes)
            self.completed=sum(bool(json.loads(p.read_text()).get('training_ready')) for p in self.run.glob('periodic_episodes/*/audit.json'))
        if episodes<1:print('EPISODE_LIMIT_REACHED',flush=True);return
        return run_periodic(self,episodes,training=self.training_enabled)


def build_bridge(transport,run):
    current=preflight(transport.node);require_native_stereo(current);require_native_rgb(current)
    expected=json.loads((run/'perception/calibration.json').read_text());same_calibration(expected,current)
    settings=json.loads((run/'perception/settings.json').read_text());identity=settings['identity']
    options=dict(settings['backend']['options']);options['checkpoint']=str(run/'perception/fast.pt')
    if file_digest(options['checkpoint'])!=identity['checkpoint_sha256'] or file_digest(SERIALIZED)!=identity['serialized_sha256']:
        raise ValueError('pinned Fast implementation/weights mismatch')
    backend=ExternalBackend(settings['backend']['factory'],options);features=FeatureConfig(**settings['features'])
    transport.observation_driven=True;transport.runtime.latest_mode=True;transport.stereo_header_history=HeaderHistory()
    transport.arbitration_mode='immediate';pairs=NativePairs();subscriptions=[]
    from sensor_msgs.msg import Image
    from rclpy.qos import qos_profile_sensor_data
    from omi_hil_rl.real.ros_topics import decode_image_message
    def receive(side,message):pairs.ingest(side,header_ns(message),transport.node.get_clock().now().nanoseconds,decode_image_message(message))
    for side,topic in [('left',IMAGES['infra1']),('right',IMAGES['infra2'])]:
        subscriptions.append(transport.node.create_subscription(Image,topic,lambda message,side=side:receive(side,message),qos_profile_sensor_data))
    bridge=StereoObservationBridge(transport,pairs,backend,current,features,settings['roi'])
    return bridge,subscriptions,current


def learner_main(args,options,config):
    from omi_hil_rl.hil.learner import run_learner
    from omi_hil_rl.hil.shutdown import graceful_stop
    torch.set_num_threads(2)
    with graceful_stop() as stop:
        result=run_learner(args.run,config,agent_class=StereoSAC,batch_size=options['batch_size'],
            min_online=options['min_online'],min_demo=options['min_demo'],publish_every=options['publish_every'],
            device=args.learner_device,should_stop=stop,update_delay=options['learner_update_delay'],
            max_updates_per_transition=options['max_updates_per_transition'],updates=args.updates)
    print(json.dumps(result),flush=True)


def learner_command(args,run):
    return [interpreter_path(args.learner_python),'-m','omi_hil_rl.stereo_experiment.rl','--learner',
        '--settings',str(args.settings.resolve()),'--run',str(run),'--learner-device',args.learner_device]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings',type=Path,required=True);parser.add_argument('--run',type=Path)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--enable-policy',action='store_true')
    parser.add_argument('--learner',action='store_true',help=argparse.SUPPRESS);parser.add_argument('--updates',type=int)
    parser.add_argument('--episodes',type=int);parser.add_argument('--inference-only',action='store_true')
    parser.add_argument('--evaluation-exploration-std',type=float,default=0.,
        help='fixed evaluation only; 0 disables exploration, .05 matches original online trials')
    parser.add_argument('--read-only-seconds',type=float,default=10.)
    parser.add_argument('--actor-device',choices=('cuda','cpu'),default='cuda');parser.add_argument('--learner-device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--learner-python',type=Path,default=Path('local/cuda-env/bin/python'))
    parser.add_argument('--rgb-max-age-ms',type=float,default=500.);parser.add_argument('--gamepad',default='/dev/input/js0')
    parser.add_argument('--home-button-code',type=int,default=314);add_input_arguments(parser)
    from omi_hil_rl.real.gamepad_gripper import add_gripper_arguments,calibration_from_args,GamepadGripper
    add_gripper_arguments(parser);root=Path(__file__).resolve().parents[3]
    parser.set_defaults(gripper_server='192.168.14.11:55551',gripper_calibration=root/'tutorials/gripper_limits.json',
        gripper_sdk_root=root/'local/vendor/optical_module_pu/source/OpticalModule_PU/daimon_stuff/dm_gripper_py')
    parser.add_argument('--no-gripper',action='store_true')
    args=parser.parse_args()
    if (not math.isfinite(args.evaluation_exploration_std) or args.evaluation_exploration_std<0 or
            args.evaluation_exploration_std>0 and not args.inference_only):
        parser.error('evaluation exploration requires --inference-only and a finite nonnegative std')
    if args.execute!=args.enable_policy:parser.error('motion requires both --execute and --enable-policy')
    if not math.isfinite(args.read_only_seconds) or args.read_only_seconds<=0 or args.episodes is not None and args.episodes<1:
        parser.error('finite positive durations/counts required')
    options=read_options(args.settings);args.run=(args.run or Path(options['run'])).resolve()
    session,config=load_session(args.run)
    hold=args.run/'training_hold.json'
    if (args.learner or (args.execute and not args.inference_only)) and hold.exists():
        parser.error('Training blocked by reward-integrity audit: '+str(hold)+
                     '; use a validated recovery task. Fixed inference-only evaluation remains available.')
    if args.learner:return learner_main(args,options,config)
    if args.actor_device!='cuda' or not torch.cuda.is_available():parser.error('Fast perception requires CUDA')
    torch.set_num_threads(2);cv2.setNumThreads(2)
    episodes=args.episodes or options['episodes'];training=args.execute and not args.inference_only
    source=args.run;working=source
    # Preview/fixed evaluation never overwrite task state or consume RL slots.
    if not training:
        working=(Path('local/policy_evaluations')/datetime.now().strftime('stereo_rl_'+('eval' if args.execute else 'preview')+'_%Y%m%d_%H%M%S_%f')).resolve()
    worker=bridge=transport=actor=recording=None;subscriptions=[];error=None;killed=False
    args.gripper=None;args.tag_follow_enabled=False;args.log_buttons=True;args.arbitration_mode='immediate'
    if args.no_gripper:args.gripper_server=None
    calibration=calibration_from_args(args,parser) if args.execute else None
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    interrupted=False
    def interrupt(*_):
        nonlocal interrupted
        if not interrupted:interrupted=True;raise KeyboardInterrupt
    handlers={sig:signal.signal(sig,interrupt) for sig in (signal.SIGINT,signal.SIGTERM)}
    with ExitStack() as locks:
        try:
            locks.enter_context(owner_lock(source,'actor'))
            if training:
                with owner_lock(source,'learner'):pass
            else:locks.enter_context(owner_lock(source,'learner'))
            if not training:
                working.mkdir(parents=True,exist_ok=False)
                for name in ('actor.pt','config.json','recipe.json','dataset.json','async_session.json'):
                    shutil.copy2(source/name,working/name)
                shutil.copytree(source/'perception',working/'perception')
                atomic_json(working/'evaluation_session.json',dict(source=str(source),actor_sha256=file_digest(working/'actor.pt'),
                    learner_enabled=False,replay_writes=False,exploration_std=args.evaluation_exploration_std,
                    mode='stereo_rl_fixed' if args.execute else 'read_only'))
            recipe=json.loads((source/'recipe.json').read_text())
            if args.execute:
                from omi_hil_rl.hil.alternating import make_transport
                args.gripper=GamepadGripper(args,calibration,True);transport=make_transport(config,recipe,args)
            else:
                from omi_hil_rl.hil.ros_transport import RosTransport
                transport=RosTransport(config,recipe['base_contract'],execute=False,input_options=options_from_args(args),rgb_max_age_ms=args.rgb_max_age_ms)
                if transport.publisher is not None:raise RuntimeError('preview created a publisher')
            bridge,subscriptions,live_cal=build_bridge(transport,working)
            atomic_json(working/'calibration_live.json',live_cal)
            if not args.execute:
                began=time.monotonic();last=None;valid=0;missing=0
                while time.monotonic()-began<args.read_only_seconds:
                    transport._pump()
                    if transport.latest is not None and transport.latest[1]!=last:
                        last=transport.latest[1]
                        if transport.latest_status.get('stereo_available'):valid+=1
                        else:missing+=1
                    time.sleep(.001)
                report=dict(bridge.summary(),complete_stereo_observations=valid,explicit_missing_observations=missing,
                    robot_publishers_created=0,learner_enabled=False,perception_continues_during_human=True)
                atomic_json(working/'preview_report.json',report);print('STEREO_RL_PREVIEW:',json.dumps(report),flush=True)
                if not valid:raise RuntimeError('no complete stereo observations; inspect preview before execution')
                return
            if training:
                command=learner_command(args,source)
                worker=LearnerProcess(command,source/'learner.log')
            actor=StereoRLActor(working,config,transport,bridge=bridge,training=training,
                reload_episodes=options['reload_every_episodes'],device=args.actor_device,policy=True,
                exploration_noise_std=options['exploration_noise_std'] if training else args.evaluation_exploration_std,
                exploration_noise_clip=options['exploration_noise_clip'])
            if training and options.get('record_stereo',False):
                recording=StereoRecording(transport.node,working,episode_only=True,required_ir_size=(1280,720),compression='zstd')
                actor.recording=recording
                recording.manifest.update(model_contract_changed=True,policy_observation_contract=config.replay_contract()['observation_contract'])
                atomic_json(recording.directory/'stereo_recording.json',recording.manifest)
                current_session=json.loads((source/'async_session.json').read_text())
                current_session.setdefault('stereo_recordings',[]).append(str(recording.directory.relative_to(source)))
                atomic_json(source/'async_session.json',current_session)
            def health():
                if worker is not None:worker.check()
                if recording is not None:
                    if actor.recording_draining or getattr(transport,'tag_follow_inhibit',False):recording.drain_tick()
                    else:recording.check()
            if worker is not None:worker.start()
            transport.health_check=health
            telemetry=locks.enter_context(TelemetryWriter(working,'actor'))
            actor.telemetry=transport.telemetry=telemetry
            print('STEREO_HIL_RL:' if training else 'STEREO_FIXED_EVAL:',source,
                '; Fast frozen; Menu immediate takeover;',
                'learner/replay ON' if training else f'learner/replay OFF; exploration std={args.evaluation_exploration_std}',flush=True)
            actor.run_episodes(episodes)
        except KeyboardInterrupt:print('STEREO_RL_STOP_REQUESTED: stopping output and saving...',flush=True)
        except Exception as exc:error=repr(exc);raise
        finally:
            cleanup_errors=[]
            def cleanup(label,callback):
                try:return callback()
                except Exception as exc:
                    cleanup_errors.append(label+': '+repr(exc));print('CLEANUP_ERROR:',cleanup_errors[-1],flush=True)
            try:
                if transport is not None and args.execute:cleanup('stop outputs',transport.stop)
                if actor is not None:cleanup('close action pipeline',actor.close_pipeline)
                if worker is not None:killed=bool(cleanup('close learner',worker.close))
                if transport is not None:transport.health_check=None
                if recording is not None:
                    print('STEREO_RECORDING_SAVING: waiting for native stereo indexing/hash...',flush=True)
                    cleanup('close native recording',recording.close)
                if bridge is not None:
                    cleanup('save perception summary',lambda:atomic_json(working/'perception_summary.json',bridge.summary()))
                    cleanup('close perception pipeline',bridge.close)
                if transport is not None:
                    for subscription in subscriptions:cleanup('destroy native subscription',lambda subscription=subscription:transport.node.destroy_subscription(subscription))
                    cleanup('close transport',transport.close)
                if actor is not None:cleanup('write closed state',lambda:actor.state('CLOSED',error=error,
                    learner_forced_kill=killed,cleanup_errors=cleanup_errors))
            finally:
                if rclpy.ok():rclpy.shutdown()
                for sig,handler in handlers.items():signal.signal(sig,handler)
            if cleanup_errors and error is None:raise RuntimeError('stereo RL shutdown incomplete: '+'; '.join(cleanup_errors))


if __name__=='__main__':main()
