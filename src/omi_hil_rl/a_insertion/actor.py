"""New A-frame policy frontend. Shadow by default; never opens robot SDK.
Execution needs an explicitly qualified real checkpoint/run and --execute.
Only this frontend owns manual/policy publishers and the SpacePilot in RL mode.
"""
from dataclasses import fields
from pathlib import Path
from array import array
from types import SimpleNamespace
import argparse,hashlib,json,os,time,uuid,signal
import numpy as np
from .config import Config
from .execution import EpisodePermit,ExecutionGate,verify_execution_qualification,release_stop_channel,validate_actor_descendant
from .observation_wire import decode_packet
from .multirate.packet import matches_active, packet_action
from .collection import dump
from attention_insertion.geometry.corrected_fk import CorrectedArm
from omi_hil_rl.real.operator_input import SpacePilotInput,load_button_profile
from omi_hil_rl.real.spacepilot_control import EnableGate,SpacePilotMapping,selected_action
from omi_hil_rl.real.sdk_action import output_action
from omi_hil_rl.real.gamepad_home import ALTERNATE_HOME_BUTTON, GamepadHome
from .buttons import BUTTON_PROFILE
from omi_hil_rl.real.gamepad_gripper import add_gripper_arguments,calibration_from_args,GamepadGripper
from attention_insertion.vision.three_camera import REPO


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path);ap.add_argument('--device',default='cpu');ap.add_argument('--domain',type=int,default=115);ap.add_argument('--duration',type=float)
    ap.add_argument('--execute',action='store_true');ap.add_argument('--qualification',type=Path);ap.add_argument('--probe-shadow',action='store_true',help='zero-action software interface probe, never executable')
    ap.add_argument('--multirate-bc',action='store_true',help='use fixed native-rate BC weights on same-episode native packets')
    ap.add_argument('--manual-only',action='store_true',help='human Menu/Home/gripper only; no model/learned motion; --no-gripper skips gripper SDK')
    grip_modes=ap.add_mutually_exclusive_group()
    grip_modes.add_argument('--open-gripper-only',action='store_true',help='manual-only maintenance: route only the physical gripper-open button')
    grip_modes.add_argument('--gripper-only',action='store_true',help='manual-only maintenance: route only the physical gripper buttons')
    ap.add_argument('--commissioning-plan',type=Path,help='expiring one-use authorization for fixed <=1.8mm A-z hardware commissioning, no learned model')
    ap.add_argument('--policy-index',type=Path,help='qualified online actor lineage index; reload only between episodes');ap.add_argument('--deterministic',action='store_true');ap.add_argument('--explore',action='store_true',help='enable bounded stochastic residual exploration for stereo_spatial_residual_rl');ap.add_argument('--anti-stall',action='store_true',help='enable gentle low-force anti-stall micro-search when policy stalls in static friction deadzone');ap.add_argument('--force-guard',action='store_true',help='enable multiplicative high-force/tactile-slip compliance guard and chunk anti-windup');ap.add_argument('--spacepilot-map',type=Path,default=BUTTON_PROFILE)
    add_gripper_arguments(ap);ap.add_argument('--no-gripper',action='store_true')
    ap.set_defaults(gripper_server='192.168.14.11:55551',gripper_sdk_root=REPO/'local/vendor/optical_module_pu/source/OpticalModule_PU/daimon_stuff/dm_gripper_py',gripper_calibration=REPO/'tutorials/gripper_limits.json')
    ap.add_argument('--between-episodes',action='store_true',help='manual-only recovery: physical Home, gripper, cancel and calibration keys')
    args=ap.parse_args(argv)
    if args.between_episodes and (not args.manual_only or args.open_gripper_only or args.gripper_only):
        ap.error('--between-episodes requires --manual-only and is incompatible with gripper-only modes')
    if (args.open_gripper_only or args.gripper_only) and (not args.manual_only or args.no_gripper):
        ap.error('gripper-only modes require --manual-only with the gripper enabled')
    info=json.loads((args.run/'run.json').read_text());cfg=Config(**{f.name:info['config'][f.name] for f in fields(Config) if f.name in info['config']})
    if args.output.exists():ap.error('output already exists')
    slot_receipt=None
    qualification=None
    commissioning=args.commissioning_plan is not None
    if args.multirate_bc and (not args.checkpoint or not info.get('native_packets') or args.manual_only or commissioning or args.probe_shadow):
        ap.error('multirate BC requires a fixed checkpoint and native-packet observer')
    if args.manual_only:
        if not args.execute or args.checkpoint or args.qualification or args.policy_index or args.probe_shadow or commissioning:
            ap.error('manual-only requires --execute without a checkpoint, policy qualification, updates, probe or commissioning')
        if info.get('offline_only') or info.get('mode') not in ('human_demonstration','human_intervention_rl'):
            ap.error('manual-only requires a live real collection run')
    commissioning_authorization=None
    if commissioning:
        if not args.execute or args.checkpoint or args.policy_index or args.probe_shadow or args.qualification:ap.error('commissioning requires --execute and only its dedicated bounded authorization; no checkpoint or learned updates')
        from .commissioning import verify_authorization,FixedCommissioningPolicy
        try:commissioning_authorization=verify_authorization(args.commissioning_plan,info,cfg)
        except (ValueError,OSError) as e:ap.error(str(e))
        args.duration=min(args.duration or commissioning_authorization['max_duration_s'],commissioning_authorization['max_duration_s'])
    if args.probe_shadow and args.policy_index:ap.error('probe cannot load learned updates')
    if args.execute and not commissioning and not args.manual_only:
        if args.probe_shadow or not args.checkpoint:ap.error('execution requires a real qualified checkpoint')
        if info.get('mode')!='human_intervention_rl':ap.error('execution requires an online recording run')
        if not info.get('timing_profile',{}).get('qualified'):ap.error('actual observer exposure/action timing remains unqualified')
        try:qualification=verify_execution_qualification(args.checkpoint,args.qualification,cfg,info['profile_sha256'])
        except ValueError as e:ap.error(str(e))
        if args.policy_index and qualification.get('allow_protected_bc'):
            ap.error('protected BC execution requires a fixed, individually qualified checkpoint')
        if qualification.get('timing_profile_sha256')!=info['timing_profile']['sha256']:ap.error('execution timing qualification mismatch')
    if not commissioning and not args.manual_only and not args.probe_shadow and args.checkpoint is None:ap.error('--checkpoint or --probe-shadow required')
    if args.multirate_bc:
        from .multirate.model import CachedPolicy
        import torch
        torch.set_num_threads(3)
        checkpoint_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        policy=CachedPolicy.load(args.checkpoint,args.device)
        contract=policy.contract
        role=contract.get('role')
        stereo_roles=('stereo_spatial_bc','stereo_spatial_residual_rl')
        if args.policy_index and role!='stereo_spatial_residual_rl':
            ap.error('multirate policy-index hot-reload is only supported for stereo_spatial_residual_rl')
        if role=='offline_native_sac_candidate' and args.execute:
            ap.error('offline native SAC candidates are shadow-only')
        if (role not in ('offline_bc','offline_native_sac_candidate','offline_lateral_iql_candidate','offline_six_axis_iql_candidate',*stereo_roles) or contract.get('profile_sha256')!=info['profile_sha256']
                or contract.get('timing_sha256')!=info['timing_profile']['sha256']
                or contract.get('camera_order')!=['wrist','head_left','head_right']
                or contract.get('action_scale')!=[cfg.action_translation_m]*3+[cfg.action_rotation_rad]*3):
            ap.error('multirate checkpoint does not match this observation/action contract')
        if role=='stereo_spatial_residual_rl' and hasattr(policy,'deterministic_residual'):
            policy.deterministic_residual = bool(args.deterministic or not args.explore or not args.execute)
        if role in stereo_roles and hasattr(policy,'anti_stall_enabled'):
            policy.anti_stall_enabled = bool(args.anti_stall and args.execute)
        if role in stereo_roles and hasattr(policy,'force_guard_enabled'):
            policy.force_guard_enabled = bool(args.force_guard and args.execute)
        if args.execute and (not info.get('physical_start_only') or not info.get('raw_recording_required')
                or not qualification.get('operator_confirmation') or qualification.get('multirate_bc') is not True or args.no_gripper):
            ap.error('multirate execution requires physical Start, raw recording, gripper and a checkpoint-bound trial permit')
        if args.execute:
            record=json.loads(Path(qualification['operator_confirmation']).read_text())
            max_ep=record.get('max_episodes')
            valid_limit=(type(max_ep) is int and max_ep>=1) if role in stereo_roles else (max_ep==1)
            if not valid_limit or record.get('run_id')!=info['run_id'] or record.get('checkpoint_sha256')!=checkpoint_hash:
                ap.error('multirate trial permit must bind episodes to this run and these weights')
            if role in ('offline_lateral_iql_candidate','offline_six_axis_iql_candidate'):
                from .execution import verify_iql_trial
                try:slot_receipt=verify_iql_trial(args.run,args.checkpoint,qualification,info['run_id'],checkpoint_hash)
                except (KeyError,OSError,TypeError,ValueError) as e:ap.error(f'invalid IQL trial qualification: {e}')
        if role not in stereo_roles:
            policy.version=0
            policy.training_stage='multirate_bc' if role=='offline_bc' else role
        stereo_base_sha=torch.load(args.checkpoint,map_location='cpu',weights_only=True).get('base_checkpoint_sha256',checkpoint_hash) if role in stereo_roles else None
        policy.warm_up()
    elif commissioning:
        policy=FixedCommissioningPolicy(cfg,commissioning_authorization);checkpoint_hash=None
    elif args.manual_only:
        # Deliberately no act method: any unintended inference fails closed.
        policy=SimpleNamespace(cfg=cfg,version=0,training_stage='manual_only');checkpoint_hash=None
    elif args.probe_shadow:
        policy=SimpleNamespace(cfg=cfg,version=0,act=lambda obs,**kw:np.zeros(6,np.float32));checkpoint_hash=None
    else:
        from .runtime import Policy
        policy=Policy.load(args.checkpoint,device=args.device,for_execution=args.execute,candidate_approval=qualification)
        if policy.cfg.fingerprint!=cfg.fingerprint:ap.error('checkpoint and observation contract differ')
        checkpoint_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        if args.execute and args.device.startswith('cuda'):
            policy.warm_up()
    permit=None
    if qualification and qualification.get('operator_confirmation'):
        permit=EpisodePermit(qualification['operator_confirmation'],
            qualification['operator_confirmation_sha256'],info['run_id'],slot_receipt=slot_receipt)
    args.output.mkdir(parents=True)
    if commissioning:
        from .commissioning import consume_authorization
        try:consume_authorization(args.commissioning_plan,args.output)
        except ValueError as e:ap.error(str(e))
    report=dict(role='MANUAL_ONLY_EXECUTION' if args.manual_only else 'FIXED_BOUNDED_HARDWARE_COMMISSIONING' if commissioning else 'A_POLICY_EXECUTION' if args.execute else 'ZERO_PROBE_SHADOW' if args.probe_shadow else 'POLICY_SHADOW',
       run_id=info['run_id'],checkpoint_sha256=checkpoint_hash,model_training_stage=getattr(policy,'training_stage','fixed_commissioning' if commissioning else 'probe'),
       bc_updates=getattr(policy,'bc_updates',0),loaded_policy_version=policy.version,loaded_actor_updates=getattr(policy,'actor_updates',0),loaded_offline_actor_updates=getattr(policy,'offline_actor_updates',0),robot_sdk_connected=False,motion_publisher=bool(args.execute),training_started=False,packets=0,predictions=0,rejected_proposals=0,stale_observation_stops=0,published=0,errors=[])
    dump(args.output/'manifest.json',report)
    import rclpy
    from std_msgs.msg import String,UInt8MultiArray,Float64MultiArray,MultiArrayDimension
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=[],domain_id=args.domain,signal_handler_options=SignalHandlerOptions.NO);node=rclpy.create_node('a_insertion_actor_'+uuid.uuid4().hex[:8]);latest={};control={};gate=ExecutionGate(cfg,CorrectedArm())
    pad=home=gripper=manual_pub=policy_pub=operator_pub=None;mapping=display=enable=human_mapping=None;sender_id=uuid.uuid4().hex[:10];command_count=0;last_owner='stopped';last_used_packet=-1;resume_policy_after_ns=0
    def observation(message):
        try:
            obs,meta=decode_packet(bytes(message.data),cfg)
            if meta.get('run_id')!=info['run_id'] or meta.get('profile_sha256')!=info['profile_sha256']:raise ValueError('packet belongs to another run/profile')
            if (args.execute or args.multirate_bc) and meta.get('timing_profile_sha256')!=info['timing_profile']['sha256']:raise ValueError('packet timing profile differs from execution qualification')
            if latest and meta['sequence']<=latest['meta']['sequence']:return
            latest.update(obs=obs,meta=meta);report['packets']+=1
        except (ValueError,KeyError) as e:report['errors']=(report['errors']+[str(e)])[-10:]
    def event(message):
        value=json.loads(message.data)
        if value.get('run_id')==info['run_id']:
            if permit:permit.observe(value.get('phase'))
            if args.execute or value.get('phase') in ('preparing','estimating','taring','ending','review'):gate.control(value,time.time_ns())
            control.update(value)
            if value.get('stop_motion'):control['stop_requested']=True
    node.create_subscription(UInt8MultiArray,info['observation_topic'],observation,1)
    node.create_subscription(String,info['control_topic'],event,10)
    routes=None
    def initialize_live_interfaces():
        nonlocal routes,manual_pub,policy_pub,operator_pub,pad,home,gripper,mapping,display,enable,human_mapping
        from omi_hil_rl.real.receiver_preflight import inspect_receiver
        routes=inspect_receiver('/omi/sdk04_test/manual_decision',require_connected=True,require_manual_receipts=True,
            expected_manual_rate=cfg.hz,expected_delta_frame='base',allow_anonymous_subscriptions=True,allow_passive_recorders=True)
        for topic in [routes['manual_topic'],routes['policy_topic']]:
            if node.count_publishers(topic):raise RuntimeError('another motion publisher already owns '+topic)
        manual_pub=node.create_publisher(Float64MultiArray,routes['manual_topic'],1);policy_pub=node.create_publisher(Float64MultiArray,routes['policy_topic'],1)
        operator_pub=node.create_publisher(String,info['operator_topic'],10)
        mapping,profile=load_button_profile(args.spacepilot_map)
        active_buttons=mapping
        if args.open_gripper_only or args.gripper_only:
            keys=(305,) if args.open_gripper_only else (304,305)
            active_buttons={key:mapping[key] for key in keys}
        if args.between_episodes:
            keys=(314,307,65538) if args.no_gripper else (314,307,65538,304,305)
            if ALTERNATE_HOME_BUTTON in mapping:keys=(*keys,ALTERNATE_HOME_BUTTON)
            active_buttons={key:mapping[key] for key in keys}
        pad=SpacePilotInput(active_buttons,hold_motion=True)
        controls=json.loads(args.spacepilot_map.read_text())['physical_labels'];display={str(k):controls.get(str(v),str(v)) for k,v in active_buttons.items()}
        enable=EnableGate(mapping[311],mode='hold');human_mapping=SpacePilotMapping(rate=cfg.hz,speed_mm_s=10.,rotation_deg_s=10.,translation_scale=2.,rotation_scale=.5)
        home=GamepadHome(node,button_code=314,require_rb=False,
                         alternate_button_code=ALTERNATE_HOME_BUTTON if ALTERNATE_HOME_BUTTON in active_buttons else None)
        if not commissioning and not args.no_gripper:
            gripper=GamepadGripper(args,calibration_from_args(args,ap),True)
            gripper.start()
    def publish(wire,source,context=None):
        nonlocal command_count
        if not args.execute:return
        command_count+=1;context=context or ('manual' if source=='human' else 'policy')
        command_id=f'hil:{context}:{info["run_id"]}:{sender_id}:v{policy.version}:{command_count}'
        message=Float64MultiArray(data=np.asarray(wire,float).tolist());message.layout.dim=[MultiArrayDimension(label=command_id,size=6,stride=6)]
        target=manual_pub if source=='human' else policy_pub
        if target is not None:target.publish(message);report['published']+=1
        return command_id
    start=time.monotonic();next_tick=start;last_save=start;stopped_sent=False;last_index_poll=0.;loaded_policy_hash=checkpoint_hash;last_operator_publish=0.;regrasp_baseline=None;grip_finished_after_ns=None
    trace=(args.output/'proposals.jsonl').open('w');rejected_trace=(args.output/'rejections.jsonl').open('w');manual_trace=(args.output/'manual_commands.jsonl').open('w');neutral_initialized=False;last_neutral=0.
    input_trace=(args.output/'input_diagnostics.jsonl').open('w');last_input_signature=None
    stale_trace=(args.output/'stale_stops.jsonl').open('w')
    old_term=signal.getsignal(signal.SIGTERM)
    def request_stop(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,request_stop)
    try:
        if args.execute:initialize_live_interfaces()
        while rclpy.ok() and (not args.duration or time.monotonic()-start<args.duration):
            rclpy.spin_once(node,timeout_sec=.005);now=time.monotonic()
            if commissioning and time.time_ns()>commissioning_authorization['expires_ns']:raise RuntimeError('commissioning authorization expired')
            if control.pop('stop_requested',False):
                publish(np.zeros(6),'human' if last_owner in ('human','home') else 'policy');stopped_sent=True;next_tick=now
            if now<next_tick:continue
            next_tick=now+.005;stamp=time.time_ns();manual_wire=np.zeros(6);home_wire=None
            if args.execute:
                # Poll the sole physical input owner; never leave an old press armed.
                connected=pad.poll()
                input_status=dict(connected=connected,input_error=pad.error,
                    daemon_connected=pad.driver.connected,device_name=pad.driver.name,
                    driver_message=getattr(pad.driver,'message',''),generation=getattr(pad,'generation',None),
                    query_ms=getattr(getattr(pad.driver,'lib',None),'last_query_ms',None),
                    query_return=getattr(getattr(pad.driver,'lib',None),'last_query_return',None))
                signature=(connected,pad.error,pad.driver.connected,pad.driver.name)
                input_changed=signature!=last_input_signature
                if input_changed:
                    input_trace.write(json.dumps(dict(timestamp_ns=time.time_ns(),phase=gate.phase,**input_status),ensure_ascii=False)+'\n');input_trace.flush()
                    last_input_signature=signature
                if not connected:
                    # Stop locally, without waiting for the observer heartbeat.
                    # Reconnection must not revive policy motion in this episode.
                    if not gate.await_new_idle:gate.generation+=1
                    gate.await_new_idle=True
                # poll() timestamps newly read motion with its own clock.
                # Compare against a post-poll time, otherwise fresh input looks
                # future-dated and selected_action discards it as stale.
                now=time.monotonic();stamp=time.time_ns()
                if any(c==311 and not i for c,v,i in pad.button_events):gate.generation+=1
                for code,pressed,initial in pad.button_events:
                    if code==311 and not initial:enable.on_button(mapping[311],pressed)
                if commissioning and any(c==311 and p and not i for c,p,i in pad.button_events):policy.abort()
                if not connected:enable.reset()
                if gate.phase in ('preparing','estimating','taring','ending','review') or not gate.healthy_observer(stamp):enable.reset();human_mapping.reset()
                driver=pad.driver;mode,physical=selected_action(driver,enable,human_mapping,now)
                manual_wire=np.asarray(output_action(physical,'sdk-x-forward-z-left'))
                if commissioning:manual_wire=np.zeros(6)
                gripper_enabled=gripper is not None
                home_keys=(314,ALTERNATE_HOME_BUTTON)
                home_press=any(pad.buttons.get(k) for k in home_keys) or any(c in home_keys and p and not i for c,p,i in pad.button_events)
                allowed_grip=not commissioning and gripper_enabled and gate.grasp_version is not None and gate.phase=='idle' and not enable.enabled and home.future is None and home.plan is None and not home_press and gate.healthy_observer(stamp)
                gripper_command=gripper.tick(connected if allowed_grip else False,pad.buttons if allowed_grip else {},pad.button_events if allowed_grip else ()) if gripper is not None else None
                pending_grip=getattr(gripper,'pending',None);gripper_busy=bool(pending_grip is not None and not pending_grip.done())
                if gripper_command and gripper_command.get('status')=='submitted':regrasp_baseline=gate.grasp_version;grip_finished_after_ns=None
                if regrasp_baseline is not None and not gripper_busy and grip_finished_after_ns is None:grip_finished_after_ns=time.time_ns()
                events=[e for e in pad.button_events if allowed_grip or e[0] not in (304,305)]
                if permit:events=permit.buttons(events)
                if any(c in (307,308) and v and not i for c,v,i in events):gate.request_terminal(stamp)
                cancelled=pad.buttons.get(307) or any(c==307 and p and not i for c,p,i in events)
                if not commissioning and gate.phase=='idle' and gate.healthy_observer(stamp) and not cancelled and not gripper_busy and not enable.enabled:
                    home_result=home.tick(connected,pad.buttons,events)
                    if home_result is not None:home_wire=np.asarray(home_result[2])
                else:home.tick(False,{},())
                home_active=home.future is not None or home.plan is not None
                gate.operator(manual=enable.enabled,home_active=home_active)
                if connected and not enable.enabled and not home_active and gate.neutral_rearm_allowed(stamp) and (not neutral_initialized or gate.controller_blocked or latest and latest['meta'].get('control_fault')) and now-last_neutral>.2:
                    publish(np.zeros(6),'human');neutral_initialized=True;last_neutral=now;stopped_sent=True
                if events or gripper_command or input_changed or now-last_operator_publish>=.2:
                    operator_pub.publish(String(data=json.dumps(dict(run_id=info['run_id'],connected=connected,gate_enabled=enable.enabled,home_active=home_active,
                        timestamp_ns=stamp,controls=display,policy_version=policy.version,policy_checkpoint_sha256=loaded_policy_hash,
                        gripper_enabled=gripper_enabled,gripper_busy=gripper_busy,gripper_command=gripper_command,
                        gripper_only=args.open_gripper_only or args.gripper_only,
                        between_episodes=bool(args.between_episodes or (permit and permit.finished)),
                        input_status=input_status,
                        buttons=[dict(code=int(c),pressed=bool(p),initial=bool(i)) for c,p,i in events]))));last_operator_publish=now
                if any(node.count_publishers(t)>1 for t in [routes['manual_topic'],routes['policy_topic']]):raise RuntimeError('competing motion publisher detected')
            else:
                # Simulated ownership only, with no input or action publisher.
                gate.control(dict(phase='idle'),stamp) if gate.last_control_ns is None else None
                if control.get('phase') in ('preparing','estimating','taring','ending','review'):gate.control(control,stamp)
                else:gate.control(dict(phase='active'),stamp)
            if args.policy_index and now-last_index_poll>1 and (not args.execute or gate.phase=='idle' and not gate.manual and not gate.home_active):
                last_index_poll=now
                try:
                    allowed=not args.execute or bool(qualification.get('allow_online_descendants'))
                    if args.multirate_bc and getattr(policy,'training_stage','')=='stereo_spatial_residual_rl':
                        from .multirate.residual_rlpd import validate_stereo_descendant
                        path,index=validate_stereo_descendant(
                            args.policy_index,stereo_base_sha,info['profile_sha256'],info['timing_profile']['sha256'],
                            [cfg.action_translation_m]*3+[cfg.action_rotation_rad]*3,allowed=allowed)
                        if index['sha256']!=loaded_policy_hash:
                            replacement=type(policy).load(
                                path,device=args.device,
                                deterministic_residual=bool(args.deterministic or not args.explore or not args.execute),
                                anti_stall_enabled=bool(args.anti_stall and args.execute),
                                force_guard_enabled=bool(args.force_guard and args.execute))
                            if replacement.version!=index['learner_updates']:raise ValueError('online residual actor update version mismatch')
                            replacement.warm_up()
                            policy=replacement;loaded_policy_hash=index['sha256'];gate.generation+=1
                            report.update(loaded_policy_version=policy.version,loaded_actor_updates=index.get('actor_updates',0),
                                model_training_stage=policy.training_stage)
                    else:
                        path,index=validate_actor_descendant(args.policy_index,checkpoint_hash,cfg,policy.encoder.backbone_hash,allowed=allowed)
                        if index['sha256']!=loaded_policy_hash:
                            from .runtime import Policy
                            replacement=Policy.load(path,device=args.device,for_execution=args.execute,candidate_approval=qualification,lineage=index)
                            if replacement.version!=index['learner_updates']:raise ValueError('online actor update version mismatch')
                            policy=replacement;loaded_policy_hash=index['sha256'];gate.generation+=1
                            report.update(loaded_policy_version=policy.version,loaded_actor_updates=getattr(policy,'actor_updates',0),
                                loaded_offline_actor_updates=getattr(policy,'offline_actor_updates',0),
                                model_training_stage=getattr(policy,'training_stage','unknown'))
                except (ValueError,OSError,KeyError) as e:report['errors']=(report['errors']+[str(e)])[-10:]
            owner=gate.selected_owner(stamp)
            if args.execute and not connected:owner=gate.owner='stopped'
            if (args.manual_only or (permit and permit.finished)) and owner=='policy':owner=gate.owner='stopped'
            if regrasp_baseline is not None and grip_finished_after_ns is not None and latest and latest['meta']['grasp_version']>regrasp_baseline and control.get('grasp_requires_calibration') is False and control.get('last_calibration_request_ns',0)>grip_finished_after_ns:
                regrasp_baseline=None
            if args.execute and owner=='policy' and (regrasp_baseline is not None or control.get('grasp_requires_calibration') or gripper_busy):owner=gate.owner='stopped'
            if args.multirate_bc and owner=='policy' and (not latest or not matches_active(latest['meta'],control)):
                owner=gate.owner='stopped'
            if latest:gate.update_versions(latest['meta']['grasp_version'],latest['meta']['force_version'])
            stop_channel=release_stop_channel(last_owner,owner)
            if stop_channel:
                publish(np.zeros(6),stop_channel);stopped_sent=True
                if stop_channel=='human':resume_policy_after_ns=stamp+int(1e9/cfg.hz)
            if owner in ('human','home'):
                wire=gate.manual_wire(home_wire if home_wire is not None else manual_wire,stamp)
                command_id=publish(wire,'human','home' if owner=='home' else None)
                manual_trace.write(json.dumps(dict(timestamp_ns=time.time_ns(),owner=owner,selection=mode,
                    sample_age_ms=(time.monotonic()-driver.last_motion)*1000,raw=list(driver.raw),
                    device_raw=list(getattr(driver,'device_raw',driver.raw)),wire=wire.tolist(),command_id=command_id))+'\n')
                stopped_sent=False;next_tick=now+1/cfg.hz
            elif owner=='policy' and stamp>=resume_policy_after_ns and latest and latest['meta']['sequence']!=last_used_packet:
                if last_owner in ('human','home'):
                    publish(np.zeros(6),'human');last_used_packet=latest['meta']['sequence']
                else:
                    # The observer already limits packet production to cfg.hz.
                    # Process each new sequence immediately; an independent
                    # actor period adds phase-dependent sensor age. Keep the
                    # fast input/control poll and the separate human rate.
                    meta=latest['meta'];last_used_packet=meta['sequence'];began=time.time_ns()
                    if args.multirate_bc:
                        try:
                            action=packet_action(policy,latest['obs'],meta)
                        except ValueError as exc:
                            policy.reset()
                            report['rejected_proposals']+=1
                            report['errors']=(report['errors']+[str(exc)])[-10:]
                            rejected_trace.write(json.dumps(dict(sequence=meta['sequence'],reason=str(exc),
                                timestamp_ns=time.time_ns(),published_nonzero=False))+'\n')
                            publish(np.zeros(6),'policy');stopped_sent=True
                            last_owner=owner
                            continue
                    else:
                        action=policy.act(latest['obs'],deterministic=args.deterministic or not args.execute)
                    proposal=gate.propose(action,meta,policy.version)
                    if args.execute:
                        connected=pad.poll()
                        if any(c==311 and not i for c,v,i in pad.button_events):gate.generation+=1
                        for code,pressed,initial in pad.button_events:
                            if code==311 and not initial:enable.on_button(mapping[311],pressed)
                        if commissioning and any(c==311 and p and not i for c,p,i in pad.button_events):policy.abort()
                        if not connected:enable.reset()
                        if any(c in (307,308) and v and not i for c,v,i in pad.button_events):gate.request_terminal(time.time_ns())
                        gate.operator(manual=enable.enabled,home_active=home.future is not None or home.plan is not None)
                        if pad.button_events:
                            operator_pub.publish(String(data=json.dumps(dict(run_id=info['run_id'],connected=connected,gate_enabled=enable.enabled,home_active=gate.home_active,
                                timestamp_ns=time.time_ns(),controls=display,policy_version=policy.version,policy_checkpoint_sha256=loaded_policy_hash,
                                gripper_enabled=gripper_enabled,gripper_busy=gripper_busy,
                                buttons=[dict(code=int(c),pressed=bool(v),initial=bool(i)) for c,v,i in (permit.buttons(pad.button_events) if permit else pad.button_events) if c not in (304,305)]))))
                    # Drain new terminal/control events received during inference.
                    for _ in range(16):rclpy.spin_once(node,timeout_sec=0.)
                    try:
                        if permit and permit.finished:raise ValueError('single episode permission consumed')
                        if time.time_ns()-began>100_000_000:raise ValueError('policy inference deadline exceeded')
                        if args.multirate_bc and not matches_active(meta,control):raise ValueError('native episode or tare changed during inference')
                        wire=gate.policy_wire(proposal,meta,time.time_ns())
                        command_id=publish(wire,'policy');report['predictions']+=1;stopped_sent=False
                        completed_ns=time.time_ns()
                        trace.write(json.dumps(dict(anchor_ns=meta['anchor_ns'],sequence=meta['sequence'],policy_version=policy.version,
                            completed_ns=completed_ns,compute_and_guard_ms=(completed_ns-began)/1e6,
                            normalized_a=np.asarray(action).tolist(),wire=wire.tolist(),command_id=command_id,published=bool(args.execute),execution_confirmed=False))+'\n')
                    except ValueError as e:
                        rejected_at=time.time_ns();report['rejected_proposals']+=1
                        rejected_trace.write(json.dumps(dict(sequence=meta['sequence'],reason=str(e),timestamp_ns=rejected_at,
                            compute_and_guard_ms=(rejected_at-began)/1e6,anchor_age_ms=(rejected_at-meta['anchor_ns'])/1e6,
                            camera_age_ms=[(rejected_at-v)/1e6 for v in meta['camera_ns']],feedback_age_ms=(rejected_at-meta['feedback_ns'])/1e6,
                            published_nonzero=False))+'\n')
                        report['errors']=(report['errors']+[str(e)])[-10:];publish(np.zeros(6),'policy');stopped_sent=True
            elif owner=='stopped' or not latest or time.time_ns()-latest['meta']['anchor_ns']>200_000_000:
                if not stopped_sent:
                    zero_id=publish(np.zeros(6),'human' if last_owner in ('human','home') else 'policy')
                    if owner=='policy' and latest:
                        report['stale_observation_stops']+=1
                        observed_ns=time.time_ns()
                        stale_trace.write(json.dumps(dict(timestamp_ns=observed_ns,command_id=zero_id,
                            sequence=latest['meta']['sequence'],anchor_ns=latest['meta']['anchor_ns'],
                            anchor_age_ms=(observed_ns-latest['meta']['anchor_ns'])/1e6,
                            published=bool(args.execute)))+'\n')
                    stopped_sent=True
            last_owner=owner
            if now-last_save>1:
                if pad is not None:
                    report.update(gripper_enabled=gripper_enabled,gripper_buttons_ready=bool(allowed_grip and connected and not gripper_busy))
                    report['input_status']=dict(daemon_connected=pad.driver.connected,device_name=pad.driver.name,
                        motion_events=pad.driver.events,button_events=pad.driver.button_events,
                        last_button=pad.driver.last_button,input_error=pad.error,
                        last_motion_age_s=None if not pad.driver.last_motion else time.monotonic()-pad.driver.last_motion)
                dump(args.output/'status.json',dict(report,owner=owner,phase=gate.phase,closed=False));trace.flush();rejected_trace.flush();manual_trace.flush();stale_trace.flush();last_save=now
    except KeyboardInterrupt:pass
    except Exception as exc:
        report['failure']=repr(exc);report['errors']=(report['errors']+[repr(exc)])[-10:]
        raise
    finally:
        publish(np.zeros(6),'policy')
        if last_owner in ('human','home'):publish(np.zeros(6),'human')
        if operator_pub is not None:operator_pub.publish(String(data=json.dumps(dict(run_id=info['run_id'],connected=False,gate_enabled=False,home_active=False,buttons=[]))))
        if pad:pad.close()
        if gripper:gripper.close()
        if commissioning:report.update(commissioning_commands_used=policy.used,commissioning_aborted_by_manual=policy.aborted,maximum_planned_translation_m=.00003*policy.maximum,learned_model_used=False)
        trace.close();rejected_trace.close();manual_trace.close();input_trace.close();stale_trace.close();dump(args.output/'status.json',dict(report,closed=True));node.destroy_node();rclpy.try_shutdown();signal.signal(signal.SIGTERM,old_term)

if __name__=='__main__':main()
