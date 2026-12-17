"""Export three-camera overlays and clean RGB inputs, offline or by read-only capture.

Replay: python -m attention_insertion.tools.three_camera OUTPUT --capture CAPTURE_DIR
Live:   python -m attention_insertion.tools.three_camera OUTPUT --live
Live mode subscribes to the existing receiver; never opens robot SDK or sends motion.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from ..vision.three_camera import CAMERAS, DEFAULT_PROFILE, ThreeCameraProjector


def check_tcp(projector, snapshot):
    tcp = snapshot.get('tcp',{})
    if not tcp and snapshot.get('source')=='sdk04_readonly':
        tcp={'calib_mode':'measure','tool_xyzabc':snapshot.get('controller_tool',{}).get('tool_kine',[])}
    expected = projector.contact['tcp']
    tool=np.asarray(tcp.get('tool_xyzabc',[]),float)
    if tcp.get('calib_mode') != expected['calib_mode'] or tool.shape!=(6,) or not np.allclose(tool,expected['tool_xyzabc'],atol=1e-6):
        raise ValueError('receiver/capture TCP differs from the grasp profile')


def replay(args, projector):
    folder = Path(args.capture)
    capture = json.loads((folder/'capture.json').read_text())
    if capture['state'] != 'captured_static':
        raise ValueError('capture was not accepted as static')
    grasp = folder/'grasp_reference_fixed.json'
    if not grasp.exists():
        grasp = folder/'wrist_estimation/contact_frame.json'
    if not np.array_equal(json.loads(grasp.read_text())['T_E_A'],projector.T_E_A):
        raise ValueError('capture has a different grasp from the profile')
    check_tcp(projector,capture['joints_before'])
    pair = capture['pairs'][args.pair]
    images = {name:cv2.imread(str(folder/f'pair_{args.pair:02d}'/file)) for name,file in
              [('wrist','wrist_undistorted.png'),('left','head_left_rect.png'),('right','head_right_rect.png')]}
    return images,capture['q_deg'],dict(source='saved_static_capture',capture=str(folder.resolve()),
                                       pair=args.pair,host_receive_delta_ms=pair['receive_delta_ms'],
                                       max_joint_range_deg=capture['max_joint_range_deg'])


def live(args, projector):
    from ..interfaces.feedback_joints import FeedbackJoints
    from ..vision.ks2a418 import DEVICE, StereoCapture, Rectifier
    from ..vision.daimon_wrist import WristCapture
    head = wrist = reader = None
    try:
        reader=FeedbackJoints('left',domain_id=args.ros_domain_id)
        before=reader.snapshot(samples=10)
        check_tcp(projector,before)
        head=StereoCapture(DEVICE,exposure=2500,brightness=0)
        wrist=WristCapture()
        for _ in range(3):
            wrist.read()
        with ThreadPoolExecutor(max_workers=2) as pool:
            a=pool.submit(head.read,2);b=pool.submit(wrist.read)
            hf,ht=a.result();wf,wt=b.result()
        after=reader.snapshot(samples=10)
        check_tcp(projector,after)
        motion=float(np.max(np.abs(np.subtract(before['q_deg'],after['q_deg']))))
        if motion>.02 or max(before['spread_deg'],after['spread_deg'])>.02:
            raise ValueError(f'robot was not static during capture ({motion:.4f} deg); stop and retry')
        left,right=Rectifier(projector.arm.model)(hf)
        images={'wrist':projector.wrist.undistort(wf),'left':left,'right':right}
        q=np.mean([before['q_deg'],after['q_deg']],axis=0)
        return images,q,dict(source='readonly_cameras_and_receiver_topic',host_receive_delta_ms=abs(ht-wt)/1e6,
                             head_receive_ns=int(ht),wrist_receive_ns=int(wt),joint_motion_deg=motion,
                             hardware_exposure_synchronized=False,robot_motion_commands_sent=False,
                             tcp=before['tcp'],joints_before=before,joints_after=after)
    finally:
        if wrist is not None:wrist.close()
        if head is not None:head.close()
        if reader is not None:reader.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('output',type=Path)
    p.add_argument('--profile',type=Path,default=DEFAULT_PROFILE)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--capture',type=Path,help='saved static validation directory')
    group.add_argument('--live',action='store_true',help='read cameras and existing receiver topic once')
    p.add_argument('--pair',type=int,default=0)
    p.add_argument('--size',type=int,default=128,help='RGB crop width/height; no model normalization applied')
    p.add_argument('--ros-domain-id',type=int,default=115)
    args=p.parse_args(argv)
    if args.size<1:p.error('--size must be positive')
    if args.pair<0:p.error('--pair must be nonnegative')
    if args.output.exists():p.error('output must be a new directory')
    projector=ThreeCameraProjector(args.profile)
    images,q,source=replay(args,projector) if args.capture else live(args,projector)
    arrays,drawn,record=projector.prepare(images,q,args.size)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'model_inputs.npz',**arrays)
    for name in CAMERAS:
        cv2.imwrite(str(args.output/f'{name}.png'),images[name])
        cv2.imwrite(str(args.output/f'{name}_overlay.png'),drawn[name])
        for label in ['module','insertion']:
            rgb=arrays[label+'_rgb'][CAMERAS.index(name)]
            cv2.imwrite(str(args.output/f'{name}_{label}_rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    record['capture']=source
    (args.output/'observation.json').write_text(json.dumps(record,indent=2)+'\n')
    print('wrote',args.output,'| RGB arrays:',{k:list(v.shape) for k,v in arrays.items()})


if __name__=='__main__':
    main()
