"""Fixed native-stereo BC evaluation; read-only preview unless explicitly enabled.

Reuses the existing routed receiver, SpacePilot arbitration, Home/gripper,
episode control and audit writer. No Learner or training replay is constructed.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import shutil
import signal
import time

import numpy as np
import torch
import cv2

from omi_hil_rl.hil.config import HILConfig
from omi_hil_rl.hil.exchange import atomic_json,owner_lock
from omi_hil_rl.hil.observation_storage import ObservationReader
from omi_hil_rl.hil.policy_evaluation import FixedEvaluationActor
from omi_hil_rl.hil.stereo_recording import HeaderHistory,IMAGES,file_digest,header_ns,preflight,require_native_stereo
from omi_hil_rl.real.operator_input import add_input_arguments,options_from_args
from .collect_native import require_native_rgb
from .dataset import read_settings
from .disparity import ExternalBackend,FeatureConfig
from .fast_adaptation import SERIALIZED
from .live import NativePairs,StereoPipeline,same_calibration
from .model import VERSION,restore


def snapshot(settings,mode,output):
    source=Path(settings['training']['outputs'][mode]).resolve()
    dataset=Path(settings['dataset_output']).resolve()
    if not (source/'report.json').is_file():raise ValueError('finish offline training/report before fixed evaluation')
    checkpoint=torch.load(source/'actor.pt',map_location='cpu',weights_only=True)
    manifest=json.loads((dataset/'dataset.json').read_text())
    if (checkpoint.get('version')!=VERSION or checkpoint.get('training_method')!='stereo_behavior_cloning' or
        checkpoint.get('mode')!=mode or not manifest.get('complete') or
        checkpoint['dataset_fingerprint']!=manifest['fingerprint']):
        raise ValueError('trained stereo checkpoint and complete feature dataset must match')
    if settings['backend']['kind']!='external':raise ValueError('live evaluation requires the verified native Fast backend')
    backend=manifest['identity']['backend']
    if (backend['factory']!=settings['backend']['factory'] or backend['options']!=settings['backend']['options'] or
        manifest['identity']['features']!=settings['features']):
        raise ValueError('live and offline geometry settings differ')
    identity=backend['implementation']
    fast=Path(settings['backend']['options']['checkpoint']).resolve()
    if file_digest(fast)!=identity['checkpoint_sha256'] or file_digest(SERIALIZED)!=identity['serialized_sha256']:
        raise ValueError('Fast weights/serialized architecture changed after geometry preparation')
    config=HILConfig(**checkpoint['base_identity']['contract']['config'])
    if (config.transport!='ros' or checkpoint['base_identity']['recipe']['encoder']!='current9stack' or
        config.replay_contract()!=checkpoint['base_identity']['contract']):
        raise ValueError('stereo base action/observation contract mismatch')
    if output.exists() or source==output or source in output.parents or output in source.parents:
        raise ValueError('use a new evaluation output outside source model directories')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'actor.pt',output/'actor.pt');shutil.copy2(fast,output/'fast_checkpoint.pt')
    if file_digest(output/'actor.pt')!=file_digest(source/'actor.pt') or file_digest(output/'fast_checkpoint.pt')!=identity['checkpoint_sha256']:
        raise ValueError('checkpoint changed while making evaluation snapshot')
    atomic_json(output/'config.json',checkpoint['base_identity']['contract']['config'])
    atomic_json(output/'recipe.json',checkpoint['base_identity']['recipe'])
    atomic_json(output/'settings_stereo.json',settings)
    atomic_json(output/'evaluation_session.json',dict(schema='omi-fixed-stereo-bc-evaluation-v1',
        source=str(source),mode=mode,policy_version=checkpoint['updates'],selected_epoch=checkpoint['epoch'],
        learner_enabled=False,replay_writes=False,exploration_noise_std=0.,
        base_contract=config.replay_contract(),additional_input_contract=dict(stereo_geometry=checkpoint['geometry_shape']),
        dataset_fingerprint=manifest['fingerprint'],actor_sha256=file_digest(output/'actor.pt'),
        fast_sha256=identity['checkpoint_sha256'],backend=backend,features=settings['features']))
    (output/'episode_notes.csv').write_text('episode_id,operator,result,assistance_reason,failure_stage,start_or_grip_change,video,notes\n')
    return checkpoint,manifest,config


def probe(model,dataset_dir,manifest):
    record=next(r for r in manifest['records'] if r['split']=='training')
    if file_digest(record['source_file'])!=record['source_sha256']:raise ValueError('numerical probe source changed')
    _,obs=ObservationReader().read(record['source_file'])
    frames=[]
    for name in record['frames']:
        path=dataset_dir/name
        if file_digest(path)!=manifest['frame_sha256'][name]:raise ValueError('numerical probe geometry changed')
        with np.load(path) as a:frames.append(a['stereo_geometry'].copy())
    obs['stereo_geometry']=np.stack(frames)
    with torch.inference_mode():prediction=model({k:torch.as_tensor(v,device='cuda')[None] for k,v in obs.items()})
    if prediction.shape!=(1,6) or not torch.isfinite(prediction).all() or (prediction.abs()>1).any():
        raise ValueError('invalid stereo BC numerical probe')


class StereoActor(FixedEvaluationActor):
    def __init__(self,run,config,transport,model,checkpoint,factory):
        super().__init__(run,config,transport,device='cuda',policy=True,exploration_noise_std=0.)
        self.model_ready=model;self.checkpoint=checkpoint;self.factory=factory

    def close_pipeline(self):
        try:
            if self.pipeline is not None:atomic_json(self.run/'stereo_runtime_summary.json',self.pipeline.summary())
        finally:super().close_pipeline()

    def load(self,expected=None):
        if self.actor is not None:raise RuntimeError('fixed stereo evaluation cannot reload weights')
        self.transport.stop();self.close_pipeline();self.transport.reset_requires_release=True
        self.actor=self.model_ready;self.version=self.checkpoint['updates'];self.recipe=self.checkpoint['base_identity']['recipe']
        self.pipeline=self.factory();self.transport.policy_pipeline=self.pipeline
        self.transport.buttons.previous['start']=True
        print(f'STEREO_POLICY_LOADED: mode={self.checkpoint["mode"]}; epoch={self.checkpoint["epoch"]}; updates={self.version}',flush=True)
        self.state('WAIT_START',stereo_mode=self.checkpoint['mode'],checkpoint_epoch=self.checkpoint['epoch'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--mode',choices=('stereo','rgb_control'),default='stereo')
    parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--enable-policy',action='store_true')
    parser.add_argument('--read-only-seconds',type=float,default=10.)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--gamepad',default='/dev/input/js0');parser.add_argument('--rgb-max-age-ms',type=float,default=500.)
    parser.add_argument('--home-button-code',type=int,default=314)
    add_input_arguments(parser)
    from omi_hil_rl.real.gamepad_gripper import add_gripper_arguments,calibration_from_args,GamepadGripper
    add_gripper_arguments(parser)
    root=Path(__file__).resolve().parents[3]
    parser.set_defaults(gripper_server='192.168.14.11:55551',
        gripper_sdk_root=root/'local/vendor/optical_module_pu/source/OpticalModule_PU/daimon_stuff/dm_gripper_py',
        gripper_calibration=root/'tutorials/gripper_limits.json')
    parser.add_argument('--no-gripper',action='store_true')
    args=parser.parse_args()
    if args.execute!=args.enable_policy:parser.error('robot evaluation requires BOTH --execute and --enable-policy')
    if args.episodes<1 or not 0<args.read_only_seconds<3600:parser.error('positive episode/preview counts required')
    if not torch.cuda.is_available():parser.error('native Fast and stereo BC require CUDA; no backend fallback')
    settings=read_settings(args.config);source=Path(settings['training']['outputs'][args.mode]).resolve()
    output=(args.output or Path('local/policy_evaluations')/datetime.now().strftime('stereo_'+args.mode+'_%Y%m%d_%H%M%S_%f')).resolve()
    torch.set_num_threads(2);cv2.setNumThreads(2)
    args.gripper=None;args.tag_follow_enabled=False;args.arbitration_mode='immediate';args.log_buttons=True
    if args.no_gripper:args.gripper_server=None
    calibration_args=calibration_from_args(args,parser) if args.execute else None
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from omi_hil_rl.real.ros_topics import decode_image_message
    # Keep ROS valid until the existing transport has sent its final stops.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    handlers={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    interrupted=False
    def interrupt(*_):
        nonlocal interrupted
        if not interrupted:
            interrupted=True;raise KeyboardInterrupt
    for sig in handlers:signal.signal(sig,interrupt)
    transport=actor=pipeline=None;subscriptions=[];error=None
    with ExitStack() as locks:
        try:
            locks.enter_context(owner_lock(source,'actor'));locks.enter_context(owner_lock(source,'learner'))
            checkpoint,dataset,config=snapshot(settings,args.mode,output)
            model=restore(checkpoint).cuda().eval();probe(model,Path(settings['dataset_output']).resolve(),dataset)
            if args.execute:
                from omi_hil_rl.hil.alternating import make_transport
                args.gripper=GamepadGripper(args,calibration_args,True)
                transport=make_transport(config,checkpoint['base_identity']['recipe'],args)
            else:
                from omi_hil_rl.hil.ros_transport import RosTransport
                transport=RosTransport(config,checkpoint['base_identity']['recipe']['base_contract'],execute=False,
                    rgb_max_age_ms=args.rgb_max_age_ms,input_options=options_from_args(args),home_button_code=None)
                if transport.publisher is not None or transport.trace_publisher is not None:
                    raise RuntimeError('read-only preview must not create action publishers')
            transport.observation_driven=True;transport.runtime.latest_mode=True;transport.stereo_header_history=HeaderHistory()
            current_calibration=preflight(transport.node);require_native_stereo(current_calibration);require_native_rgb(current_calibration)
            expected=json.loads((Path(settings['capture_dirs'][0])/'calibration.json').read_text())
            same_calibration(expected,current_calibration);atomic_json(output/'calibration_live.json',current_calibration)
            pairs=NativePairs()
            def receive(side,message):
                pairs.ingest(side,header_ns(message),transport.node.get_clock().now().nanoseconds,decode_image_message(message))
            for side,topic in [('left',IMAGES['infra1']),('right',IMAGES['infra2'])]:
                subscriptions.append(transport.node.create_subscription(Image,topic,
                    lambda message,side=side:receive(side,message),qos_profile_sensor_data))
            options=dict(settings['backend'].get('options',{}));options['checkpoint']=str(output/'fast_checkpoint.pt')
            backend=ExternalBackend(settings['backend']['factory'],options);features=FeatureConfig(**settings['features'])
            roi=checkpoint['base_identity']['recipe']['base_contract']['rgb_roi']
            def headers(stamp):
                if transport.latest is not None and transport.latest[1]==stamp:
                    return transport.latest_status.get('history_source_headers')
                return None
            def unavailable(reason):
                print('STEREO_WAIT:',reason,flush=True)
                # Main thread only. Manual takeover remains owned by the existing transport.
                if args.execute and getattr(transport,'tag_follow_episode_active',False) and transport.last_owner=='policy':
                    transport.stop()
            def infer(obs):
                with torch.inference_mode():
                    return model({k:torch.as_tensor(v,device='cuda')[None] for k,v in obs.items()})[0].cpu().numpy()
            def factory():
                return StereoPipeline(pairs,backend,current_calibration,features,roi,infer,headers,
                    lambda:transport.node.get_clock().now().nanoseconds,output=output,on_unavailable=unavailable)
            print('STEREO_FIXED_EVAL:',args.mode,'; source epoch',checkpoint['epoch'],'; learner=OFF; replay=OFF; exploration=OFF;',output,flush=True)
            if args.execute:
                actor=StereoActor(output,config,transport,model,checkpoint,factory)
                actor.run_episodes(args.episodes)
            else:
                pipeline=factory();transport.policy_pipeline=pipeline
                began=time.monotonic();count=0
                while time.monotonic()-began<args.read_only_seconds:
                    transport._pump();result=pipeline.take()
                    if result is not None:
                        count+=1
                        if count<=3 or count%10==0:print('STEREO_PREVIEW:',count,'candidate',result[2].tolist(),'total_inference_ms',round(result[3],2),flush=True)
                    time.sleep(.001)
                summary=dict(pipeline.summary(),read_only=True,robot_publishers_created=0,preview_candidates=count)
                atomic_json(output/'preview_report.json',summary);print('STEREO_PREVIEW_RESULT:',json.dumps(summary),flush=True)
                if not count:raise RuntimeError('no fresh stereo candidates produced; inspect preview report before robot evaluation')
        except KeyboardInterrupt:print('STEREO_EVAL_STOP_REQUESTED',flush=True)
        except Exception as exc:
            error=repr(exc);raise
        finally:
            try:
                if transport is not None and args.execute:transport.stop()
                if actor is not None:
                    if actor.pipeline is not None:atomic_json(output/'stereo_runtime_summary.json',actor.pipeline.summary())
                    actor.close_pipeline();actor.state('CLOSED',error=error,stereo_mode=args.mode)
                if pipeline is not None:pipeline.close()
                if transport is not None:
                    transport.policy_pipeline=None
                    for subscription in subscriptions:transport.node.destroy_subscription(subscription)
                    transport.close()
            finally:
                if rclpy.ok():rclpy.shutdown()
                for sig,handler in handlers.items():signal.signal(sig,handler)


if __name__=='__main__':main()
