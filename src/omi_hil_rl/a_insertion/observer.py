"""Persistent three-camera human-demo observer and local dashboard.
No SDK connection and no robot action publisher. The tagged manual sender owns
motion and consumes per-run stop/phase events. --preview-only never publishes.
"""
import argparse,copy,json,threading,time,os,signal
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,unquote
import cv2,numpy as np
from array import array
from concurrent.futures import ThreadPoolExecutor
from .observation_wire import encode_packet
from .config import Config
from .streams import Assembler
from .force import DEFAULT_FORCE_PROFILE
from .timing_profile import DEFAULT_TIMING_PROFILE
from .collection import Collection,dump
from attention_insertion.vision.three_camera import DEFAULT_PROFILE


def render_preview(projector,obs,audit,images):
    previews={}
    q=audit['q_deg'];_,drawn,_=projector.prepare(images,q)
    uv=projector.project(np.r_[projector.module_points,projector.region_points],q)
    for i,name in enumerate(['wrist','left','right']):
        im=images[name];low=np.maximum(np.floor(uv[name].min(0)-15).astype(int),0);high=np.minimum(np.ceil(uv[name].max(0)+15).astype(int),im.shape[1::-1]);x,y=low;X,Y=high
        for label,source in [('overlay',drawn[name]),('raw',im)]:
            crop=source[y:Y,x:X]
            if not crop.size:continue
            scale=min(500/crop.shape[1],600/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            previews[name+'_'+label]=cv2.imencode('.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes()
        model=cv2.cvtColor(obs['rgb'][i].transpose(1,2,0),cv2.COLOR_RGB2BGR)
        previews[name+'_model']=cv2.imencode('.jpg',model,[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
    return previews


def refresh(app,anchor,frame=None,*,render_now=True):
    try:
        obs,audit,images=app.assembler.assemble(anchor) if frame is None else frame
        app.status.update(capture_ready=True,overlay_available=True,force_only_preview=False,source_age_ms=dict(wrist=(anchor-audit['camera_ns'][0])/1e6,head=(anchor-audit['camera_ns'][1])/1e6,feedback=(anchor-audit['feedback_ns'])/1e6),
                          tactile_valid_channels=obs['tactile_mask'].sum(-1).tolist(),
                          force_trusted=bool(audit['force_quality'].get('force_trusted')),
                          capture_error=None,capture_error_code=None,force_sample=dict(audit['force_quality'],host_ns=audit['feedback_ns'],grasp_version=app.session.grasp_version))
        if render_now:
            app.preview.update(render_preview(app.assembler.projector,obs,audit,images))
        health=app.assembler.feedback_status(anchor)
        app.status['robot_feedback']=health
        r=app.assembler.latest_receipt
        app.status['receiver_reference_metadata']=bool(r is not None and r.get('reference_joint_deg') is not None)
        app.status['ready']=bool(app.recording_enabled and app.status.get('sender_connected') and app.status['receiver_reference_metadata'] and not app.sender.get('home_active') and not app.sender.get('gate_enabled') and app.session.phase.value=='idle')
        if not health['available'] or health['control_fault']:app.status['ready']=False
        if app.grasp_requires_calibration or app.sender.get('gripper_busy') or app.pending_start is not None:app.status['ready']=False
        if not app.tare_ready():app.status['ready']=False
        if app.sender.get('gripper_only') or app.sender.get('between_episodes'):app.status['ready']=False
        if app.recorder is not None and (not app.recorder.status()['confirmed'] or app.recorder.status()['error']):app.status['ready']=False
        if app.require_raw_bag and not app.raw_health()['alive']:app.status['ready']=False
        if app.require_tactile and not obs['tactile_mask'][:,:4].all():app.status['ready']=False
        reasons=[]
        if app.pending_start is not None:reasons.append('正在开启录制并准备回合，请保持按键松开')
        elif app.recorder is not None and not app.recorder.status()['confirmed']:reasons.append('等待原始录制器状态确认')
        elif not app.recording_enabled:reasons.append('当前为查看模式')
        elif app.sender.get('gripper_busy'):reasons.append('等待夹爪开合完成')
        elif app.sender.get('between_episodes'):reasons.append('回合外人工模式：可按实体Home，不能开始新回合')
        elif app.sender.get('gripper_only'):reasons.append('当前仅启用夹爪按键，任务回合已禁用')
        elif app.grasp_requires_calibration:reasons.append('夹爪已调整，请按数字2重新估计A并清零')
        elif health['control_fault']:reasons.append('接收端已暂停动作，先松开运动启用键恢复')
        elif not app.status.get('sender_connected'):reasons.append('等待示范鼠标连接')
        elif not app.status['receiver_reference_metadata']:reasons.append('接收端回执信息需要更新')
        elif app.sender.get('home_active'):reasons.append('等待 Home 完成')
        elif app.sender.get('gate_enabled'):reasons.append('请松开运动启用键后开始')
        elif not app.tare_ready():reasons.append('当前零点无效，请先按数字2完成联合校准')
        elif app.require_raw_bag and not app.raw_health()['alive']:reasons.append('等待原始数据记录器')
        elif app.require_tactile and not obs['tactile_mask'][:,:4].all():reasons.append('等待双指形变与剪切数据')
        elif app.session.phase.value!='idle':reasons.append('当前回合或重估尚未结束')
        app.status['ready_reason']='；'.join(reasons) or '可以开始'
    except Exception as e:
        health=app.assembler.feedback_status(anchor)
        message=str(e)
        if health['control_fault']:message='控制器/接收端故障，已禁止开始：'+str(health['control_fault'].get('reason',health['control_fault']))
        elif not health['available']:message='机器人反馈已断开或过期；当前仅显示相机原图，A叠图与力值已停用'
        app.status['robot_feedback']=health
        ages={}
        for topic in ['wrist','head','feedback']:
            sample=app.assembler.store.at(topic,anchor)
            ages[topic]=None if sample is None else (anchor-sample.stamp_ns)/1e6
        app.status['source_age_ms']=ages
        app.status.update(capture_ready=False,overlay_available=False,force_only_preview=False,ready=False,capture_error=message,ready_reason=message,capture_error_code=str(e),force_sample=None)
        for source in ['head','wrist']:
            sample=app.assembler.store.at(source,anchor)
            if sample is None or anchor-sample.stamp_ns>250_000_000:continue
            im=cv2.imdecode(np.frombuffer(sample.value,np.uint8),cv2.IMREAD_COLOR)
            if im is None:continue
            frames=dict(zip(['left','right'],app.assembler.rectifier(im))) if source=='head' else {'wrist':app.assembler.projector.wrist.undistort(im)}
            for name,image in frames.items():
                scale=min(500/image.shape[1],400/image.shape[0]);image=cv2.resize(image,None,fx=scale,fy=scale)
                data=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()
                app.preview[name+'_raw']=data;app.preview[name+'_overlay']=data;app.preview.pop(name+'_model',None)
        # Force inspection remains available before cameras/history are ready.
        fb=app.assembler.store.at('feedback',anchor)
        if health['available'] and not health['control_fault'] and fb is not None and 0<=anchor-fb.stamp_ns<=50_000_000:
            try:
                _,_,force=app.assembler._raw(fb)
                app.status['force_sample']=dict(force,host_ns=fb.stamp_ns,grasp_version=app.session.grasp_version,force_only_preview=True)
                app.status['force_only_preview']=True
            except ValueError:pass
        counts=[]
        for side in ['a','b']:
            available=0
            for field,width in [('deformation',2),('shear',2),('depth',1)]:
                sample=app.assembler.store.at(f'tactile_{side}_{field}',anchor)
                if sample is not None and anchor-sample.stamp_ns<=150_000_000:available+=width
            counts.append(available)
        app.status['tactile_valid_channels']=counts


def observation_payload(app,observation,audit,sequence):
    metadata={k:audit[k] for k in ('anchor_ns','camera_ns','feedback_ns','T_E_A','reference_joint_deg','control_fault','grasp_version')}
    metadata.update(timing_profile_sha256=app.assembler.timing.sha256,produced_ns=time.time_ns(),sequence=sequence,
                    force_version=audit['force_quality']['force_version'],profile_sha256=app.info['profile_sha256'],
                    run_id=app.run_id,roi_valid_fraction=[audit['crops'][n]['valid_fraction'] for n in ('wrist','left','right')])
    if getattr(app,'native_source',None) is not None and app.current is not None and app.session.phase.value=='active':
        observation,extra=app.native_source.build(app,observation,audit,app.current['id'])
        metadata.update(extra)
        # Cache exact native-rate tick for atomic post-episode export to Phase-2 online Residual RLPD.
        app.current.setdefault('native_ticks',{})[int(audit['anchor_ns'])]=(
            observation['native_state'],observation['native_state_mask'],
            observation['native_touch'],observation['native_touch_mask'],
        )
    return encode_packet(observation,metadata,app.cfg)


def serve(app,port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup();self.connection.settimeout(3.)
        def log_message(self,*args):pass
        def reply(self,code,payload,kind):
            self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(payload)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        def do_GET(self):
            path=unquote(urlparse(self.path).path)
            if path=='/':return self.reply(200,(Path(__file__).parent/'static/collection.html').read_bytes(),'text/html; charset=utf-8')
            if path=='/status':return self.reply(200,getattr(app,'public_json',b'{}'),'application/json; charset=utf-8')
            if path.startswith('/image/'):
                data=app.preview.get(path[7:])
                return self.reply(200,data,'image/jpeg') if data else self.reply(404,b'waiting','text/plain')
            if path.startswith('/artifact/'):
                target=(app.root/path[10:]).resolve()
                if app.root.resolve() in target.parents and target.suffix.lower() in ('.jpg','.png') and target.is_file():return self.reply(200,target.read_bytes(),'image/png' if target.suffix=='.png' else 'image/jpeg')
            return self.reply(404,b'not found','text/plain')
        def do_POST(self):
            if self.path!='/event':return self.reply(404,b'not found','text/plain')
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1024:raise ValueError('invalid request size')
                value=json.loads(self.rfile.read(size));app.enqueue(value['event'])
                self.reply(202,b'{"queued":true}','application/json')
            except PermissionError as e:self.reply(403,json.dumps({'error':str(e)},ensure_ascii=False).encode(),'application/json')
            except Exception as e:self.reply(400,json.dumps({'error':str(e)}).encode(),'application/json')
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.daemon_threads=True;threading.Thread(target=server.serve_forever,daemon=True).start();return server


def replay_provider(app,directory):
    d=Path(directory);cap=json.loads((d/'capture.json').read_text());pair=d/'pair_00'
    head=cv2.imread(str(pair/'head_raw_composite.png'));wrist=cv2.imread(str(pair/'wrist_raw.png'))
    if head is None or wrist is None:raise ValueError('replay requires original raw head/wrist images')
    head=cv2.imencode('.jpg',head,[cv2.IMWRITE_JPEG_QUALITY,96])[1].tobytes();wrist=cv2.imencode('.jpg',wrist,[cv2.IMWRITE_JPEG_QUALITY,96])[1].tobytes()
    app.status['replay_source']=str(d);app.status['replay_original_timestamp']=cap['created']
    while not app.shutdown:
        now=time.time_ns();q=cap['q_deg'];fb=dict(schema='omi-sdk04-feedback-v1',host_ns=now,q_deg=q,reference_joint_deg=q,qd=[0.]*7,
            ext_torque=cap['joints_before']['ext_torque'],calib_mode='measure',tool_xyzabc=app.assembler.projector.arm.tool_xyzabc,
            controller_tool=cap['joints_before'].get('controller_tool'),replay_fixture=True)
        app.assembler.ingest_feedback(fb,now)
        app.assembler.store.put('head',now,head);app.assembler.store.put('wrist',now,wrist)
        app.status['replay_anchor_ns']=now-60_000_000
        time.sleep(.02)


def observation_loop(app,observation_pub,running):
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='observation-preview') as worker:
        _observe(app,observation_pub,running,worker)


def _observe(app,observation_pub,running,worker):
    if observation_pub is not None:
        from std_msgs.msg import UInt8MultiArray
    assembler=app.assembler
    cfg=app.cfg
    last_render=last_save=last_packet=0.;last_anchor=-1
    packet_sequence=app.status.get('observation_packet_sequence',0)
    pending_preview=None
    preview_episode=None
    while running() and not app.shutdown:
        app.tick();now=time.monotonic()
        packet_requested=(observation_pub is not None and observation_pub.get_subscription_count()
                          and app.session.phase.value not in ('estimating','taring','ending'))
        active=app.current if app.session.phase.value=='active' and app.pending_end is None else None
        frame=None
        if active is not None:
            frame=(active['observations'][-1],active['audits'][-1],active['latest_images'])
        if getattr(app,'multirate_shadow',None) is not None:
            app.multirate_shadow.observe(app,active,frame)
        packet_due=(active['last_anchor']>last_anchor if active is not None else now-last_packet>=1/cfg.hz)
        if packet_requested and packet_due and app.pending_end is None:
            anchor=active['last_anchor'] if active is not None else assembler.anchor(time.time_ns())
            try:
                if active is not None and assembler.anchor(time.time_ns())>=active['next_anchor']:
                    raise ValueError('recording is catching up to current observation')
                observation,audit,_=frame if frame is not None else assembler.assemble(anchor)
                if (assembler.feedback_unavailable_reason or anchor-int((cfg.history-1)*1e9/cfg.state_hz)<assembler.history_start_ns
                        or audit['grasp_version']!=assembler.grasp_version
                        or audit['force_quality']['force_version']!=assembler.force.version):
                    raise ValueError('feedback or calibration changed after assembly')
                packet_sequence+=1
                payload=observation_payload(app,observation,audit,packet_sequence)
                observation_pub.publish(UInt8MultiArray(data=array('B',payload)))
                app.status['observation_packet_sequence']=packet_sequence
                app.status['observation_packet_error']=None
            except ValueError as e:app.status['observation_packet_error']=str(e)
            last_anchor=anchor
            last_packet=now
        if pending_preview is not None and pending_preview.done():
            try:
                rendered=pending_preview.result()
                if active is not None and active is preview_episode:
                    app.preview.update(rendered)
            except Exception as e:app.errors.append('preview: '+str(e))
            pending_preview=preview_episode=None
        if now-last_render>.5 and app.session.phase.value not in ('estimating','taring') and app.pending_end is None:
            anchor=active['last_anchor'] if active is not None else (
                app.status.get('replay_anchor_ns',0) if app.replay else assembler.anchor(time.time_ns()))
            try:
                refresh(app,anchor,frame,render_now=frame is None)
                if frame is not None and pending_preview is None and app.status.get('capture_ready'):
                    # Calibration transforms are replaced on regrasp. Keep this frame's
                    # projection together with its immutable images until rendering ends.
                    pending_preview=worker.submit(render_preview,copy.copy(assembler.projector),*frame)
                    preview_episode=active
            except Exception as e:app.errors.append('preview: '+str(e))
            last_render=now
        app.status.update(recording_enabled=app.recording_enabled,current_grasp_file=str(app.root/'grasps'/f'grasp_{app.session.grasp_version:04d}.json'))
        app.public_json=json.dumps(app.status,ensure_ascii=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)).encode()
        if now-last_save>1:dump(app.root/'status.json',app.status);last_save=now
        # Wake for the next packet if its period ends before the housekeeping
        # poll. After an overrun the loop selects one current anchor, never a backlog.
        delay=min(.01,max(0.,last_packet+1/cfg.hz-time.monotonic())) if packet_requested else .01
        if active is not None:
            remaining=(active['next_anchor']-assembler.anchor(time.time_ns()))/1e9
            # Decode frames already available just before the recording deadline.
            # A later arrival is selected normally when the fixed anchor becomes due.
            if 0.<remaining<=.020:
                assembler.prefetch_images(active['next_anchor'])
            delay=min(.01,max(0.,remaining))
        time.sleep(delay)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',type=Path,default=DEFAULT_PROFILE)
    p.add_argument('--config',type=Path);p.add_argument('--port',type=int,default=8767);p.add_argument('--domain',type=int,default=115);p.add_argument('--duration',type=float)
    p.add_argument('--initial-grasp',type=Path,help='seed an explicit grasp matching the camera profile');p.add_argument('--replay',type=Path);p.add_argument('--preview-only',action='store_true');p.add_argument('--friction',type=Path);p.add_argument('--payload',type=Path)
    p.add_argument('--force-profile',type=Path,default=DEFAULT_FORCE_PROFILE);p.add_argument('--timing-profile',type=Path,default=DEFAULT_TIMING_PROFILE)
    p.add_argument('--marker-mount',type=Path,help='measured coded marker installation for regrasp; keeps the qualified observation crop')
    p.add_argument('--regrasp-reference',type=Path,help='explicit versioned marker appearance; fixed geometry and quality thresholds unchanged')
    p.add_argument('--online',action='store_true',help='record accepted policy/human actions; does not start a policy or learner')
    p.add_argument('--evaluation-only',action='store_true',help='fixed-policy evaluation; saved episodes are excluded from training')
    p.add_argument('--commissioning',action='store_true',help='dedicated fixed bounded hardware commissioning; never a training source')
    p.add_argument('--require-raw-bag',action='store_true')
    p.add_argument('--allow-missing-tactile',action='store_true',help='explicitly allow RGB/robot-only collection')
    p.add_argument('--synthetic-fixture',action='store_true',help='software ROS integration only; requires isolated domain 190')
    p.add_argument('--physical-start-only',action='store_true',help='restrict demonstration Start to the physical operator button')
    p.add_argument('--native-packets',action='store_true',help='include A-frame native feedback and touch during active episodes')
    p.add_argument('--multirate-shadow',type=Path,help='record offline-BC shadow predictions on active collection ticks')
    p.add_argument('--multirate-shadow-device',default='cpu')
    args=p.parse_args(argv)
    if args.online and (args.replay or args.preview_only):p.error('online recording cannot use replay/preview')
    if args.commissioning and not args.online:p.error('commissioning requires --online recording')
    if args.evaluation_only and not args.online:p.error('evaluation-only requires --online recording')
    if args.synthetic_fixture and args.domain!=190:p.error('synthetic fixture is restricted to isolated ROS domain 190')
    cfg=Config.from_file(args.config) if args.config else Config();assembler=Assembler(cfg,args.profile,friction=args.friction,payload=args.payload,force_profile=args.force_profile,timing_profile=args.timing_profile)
    app=Collection(cfg,assembler,args.output,replay=bool(args.replay),synthetic=args.synthetic_fixture,recording_enabled=not args.preview_only,require_raw_bag=args.require_raw_bag,require_tactile=not args.allow_missing_tactile,online=args.online,commissioning=args.commissioning,appearance_reference=args.regrasp_reference,evaluation_only=args.evaluation_only,marker_mount=args.marker_mount)
    if args.physical_start_only:
        app.info['physical_start_only'] = True
    if args.initial_grasp:
        from attention_insertion.interfaces.sdk_feedback import load_contact_frame
        value=load_contact_frame(args.initial_grasp)
        if args.marker_mount and value.get('marker_mount_sha256')!=app.info['marker_mount']['sha256']:
            raise ValueError('initial grasp belongs to a different marker mount')
        if value.get('profile_sha256')!=app.info['profile_sha256'] or value['tcp']!=assembler.projector.contact['tcp']:raise ValueError('initial grasp profile/TCP mismatch')
        app.session.T_E_A=np.array(value['T_E_A'])
        _hres=value.get('head_fk_residual_mm')
        assembler.set_grasp(app.session.T_E_A,0,**({'head_fk_residual_mm':_hres} if _hres is not None else {}))
        app.info['initial_grasp_source']=str(args.initial_grasp);app._save_grasp('initial')
    ros=node=executor=server=None
    previous_signals={}
    def stop_reading(*_):app.shutdown=True
    for sig in (signal.SIGINT,signal.SIGTERM):
        previous_signals[sig]=signal.getsignal(sig);signal.signal(sig,stop_reading)
    try:
        if args.native_packets:
            from .multirate.packet import NativePacketSource
            app.native_source=NativePacketSource()
            app.info['native_packets']=True
        if args.multirate_shadow:
            from .multirate.shadow import ObserverShadow
            app.multirate_shadow=ObserverShadow(args.multirate_shadow,args.multirate_shadow_device,app)
        if not args.replay:
            import rclpy as ros
            from rclpy.qos import QoSProfile,ReliabilityPolicy
            from sensor_msgs.msg import CompressedImage,Image
            from std_msgs.msg import String,UInt8MultiArray
            from rclpy.signals import SignalHandlerOptions
            ros.init(args=[],domain_id=args.domain,signal_handler_options=SignalHandlerOptions.NO);node=ros.create_node('a_insertion_demo_observer')
            observation_pub=node.create_publisher(UInt8MultiArray,app.info['observation_topic'],1)
            qos=QoSProfile(depth=32,reliability=ReliabilityPolicy.RELIABLE)
            if not args.preview_only:
                publisher=node.create_publisher(String,app.info['control_topic'],10)
                app.stop_callback=lambda value:publisher.publish(String(data=json.dumps(value)))
            def jpeg(msg,name):
                received=time.time_ns();stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
                if not 0<stamp<=received+50_000_000:app.errors.append('invalid camera host timestamp '+name);return
                if not assembler.ingest_image(name,stamp,bytes(msg.data),received):
                    app.status['rejected_camera_frames']=dict(assembler.errors)
                    app.audit('incomplete_camera_jpeg',dict(camera=name,header_ns=stamp,bytes=len(msg.data)),received)
            def feedback(msg):
                received=time.time_ns();value=json.loads(msg.data);app.audit('sdk_feedback',value,received)
                try:assembler.ingest_feedback(value,received)
                except Exception as e:app.errors.append('feedback: '+str(e))
            def receipt(msg):
                received=time.time_ns();value=json.loads(msg.data);app.audit('receipt',value,received);assembler.ingest_receipt(value,received)
            def tactile(msg,side,field):
                received=time.time_ns();stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
                channels=1 if field=='depth' else 2;dtype=np.dtype('>f4' if msg.is_bigendian else '<f4')
                try:
                    if msg.encoding!=('32FC1' if field=='depth' else '32FC2'):raise ValueError('unexpected numeric field encoding '+msg.encoding)
                    row=np.frombuffer(bytes(msg.data),dtype=np.uint8).reshape(msg.height,msg.step)
                    value=np.ascontiguousarray(row[:,:msg.width*channels*4]).view(dtype).reshape(msg.height,msg.width,channels)
                    if channels==1:value=value[:,:,0]
                    assembler.store.put(f'tactile_{side}_{field}',stamp,value.astype(np.float32),received)
                except Exception as e:app.errors.append('tactile: '+str(e))
            node.create_subscription(CompressedImage,'/omi/head_stereo/jpeg',lambda m:jpeg(m,'head'),qos)
            node.create_subscription(CompressedImage,'/omi/wrist/color/jpeg',lambda m:jpeg(m,'wrist'),qos)
            node.create_subscription(String,'/tj/info/sdk_feedback',feedback,qos)
            node.create_subscription(String,'/omi/action/receipt',receipt,qos)
            node.create_subscription(String,app.info['operator_topic'],lambda m:app.operator(json.loads(m.data),time.time_ns()),10)
            for side in ['a','b']:
                for field in ['deformation','shear','depth']:
                    node.create_subscription(Image,f'/omi/tactile_grid24x16/{side}/{field}',lambda m,s=side,f=field:tactile(m,s,f),qos)
                node.create_subscription(String,f'/omi/tactile_grid24x16/{side}/metadata',lambda m,s=side:app.audit('tactile_metadata_'+s,json.loads(m.data)),qos)
            if app.require_raw_bag:
                from .recording import ros_recorder
                app.recorder=ros_recorder(node,app.info['recorder_service'])
            executor=ros.executors.SingleThreadedExecutor();executor.add_node(node)
            def spin():
                while not app.shutdown and ros.ok():executor.spin_once(timeout_sec=.05)
            threading.Thread(target=spin,daemon=True).start()
        else:threading.Thread(target=replay_provider,args=(app,args.replay),daemon=True).start()
        server=serve(app,args.port);app.info['dashboard']=f'http://127.0.0.1:{server.server_address[1]}';app.info['observer_pid']=os.getpid()
        dump(app.root/'run.json',app.info);print('DASHBOARD',app.info['dashboard'],'RUN',app.root,flush=True)
        start=time.monotonic()
        observation_loop(app,None if args.replay else observation_pub,lambda:(
            (ros is None or ros.ok()) and (not args.duration or time.monotonic()-start<args.duration)))
    except KeyboardInterrupt:pass
    finally:
        if app.session.phase.value=='active':
            app.session.phase=__import__('omi_hil_rl.a_insertion.session',fromlist=['Phase']).Phase.REVIEW
            app._end(__import__('omi_hil_rl.a_insertion.session',fromlist=['Boundary']).Boundary('fault',False,True),time.time_ns())
        if app.pending_end:
            app._control('ending',True);time.sleep(.18)
            try:app._finish()
            except Exception as e:app.errors.append('shutdown export: '+str(e))
        if app.jobs and app.jobs.get('process') and app.jobs['process'].poll() is None:app.jobs['process'].terminate()
        if app.preview:
            previews=app.root/'last_preview';previews.mkdir(exist_ok=True)
            for name,data in app.preview.items():(previews/(name+'.jpg')).write_bytes(data)
        app.shutdown=True
        if server is not None:server.shutdown();server.server_close()
        dump(app.root/'status.json',dict(app.status,closed=True,errors=app.errors[-10:]))
        if executor is not None:executor.shutdown()
        if getattr(app,'multirate_shadow',None) is not None:
            app.multirate_shadow.close()
        assembler.close()
        if node is not None:node.destroy_node()
        if ros is not None:ros.try_shutdown()
        for sig,old in previous_signals.items():signal.signal(sig,old)

if __name__=='__main__':main()
