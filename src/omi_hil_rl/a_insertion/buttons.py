"""Preview-only calibration key bridge. Publishes operator events, never motion.
Formal collection uses the same profile through the original tagged mouse sender.
"""
from pathlib import Path
import argparse,json,time,os,urllib.request
from urllib.parse import urlparse
from attention_insertion.vision.three_camera import REPO
from omi_hil_rl.real.operator_input import SpacePilotInput,load_button_profile

CALIBRATE_BUTTON=65538
BUTTON_PROFILE=REPO/'configs/a_insertion_spacepilot_v1.json'

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--run',type=Path,required=True);p.add_argument('--profile',type=Path,default=BUTTON_PROFILE);p.add_argument('--domain',type=int,default=115);args=p.parse_args(argv)
    info=json.loads((args.run/'run.json').read_text())
    if info.get('mode')!='live_preview_only':raise ValueError('button-only bridge is restricted to actual live preview; use mouse in collection mode')
    dashboard=info.get('dashboard','');parsed=urlparse(dashboard)
    if parsed.scheme!='http' or parsed.hostname!='127.0.0.1':raise ValueError('preview dashboard must be local HTTP')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    mapping,_=load_button_profile(args.profile)
    if CALIBRATE_BUTTON not in mapping:raise ValueError('calibration key is not configured')
    profile=json.loads(args.profile.read_text());controls={str(k):profile.get('physical_labels',{}).get(str(v),str(v)) for k,v in mapping.items()}
    import rclpy
    from std_msgs.msg import String
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=[],domain_id=args.domain,signal_handler_options=SignalHandlerOptions.NO);node=rclpy.create_node('a_insertion_preview_keys')
    publisher=node.create_publisher(String,info['operator_topic'],10);pad=SpacePilotInput({CALIBRATE_BUTTON:mapping[CALIBRATE_BUTTON]});last=0.
    (args.run/'button_bridge.json').write_text(json.dumps(dict(pid=os.getpid(),mode='buttons_only_live_preview',profile=str(args.profile),motion_publisher=False),indent=2)+'\n')
    print('BUTTONS ONLY: key 2 confirms no contact, estimates A and tares. No motion/Home/gripper publisher.',flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=0.)
            if node.count_publishers('/omi/sdk04_test/manual_decision') or node.count_publishers('/omi/action/decision'):
                print('A motion sender appeared; exiting preview key bridge to avoid duplicate input owners.',flush=True);break
            connected=pad.poll();now=time.monotonic()
            if pad.button_events or now-last>=.2:
                payload=dict(run_id=info['run_id'],connected=connected,gate_enabled=False,home_active=False,buttons_only=True,
                             timestamp_ns=node.get_clock().now().nanoseconds,controls=controls,
                             buttons=[])
                publisher.publish(String(data=json.dumps(payload)));last=now
                for c,v,i in pad.button_events:
                    if v and not i:
                        request=urllib.request.Request(dashboard+'/event',data=b'{"event":"calibrate"}',headers={'Content-Type':'application/json'})
                        with opener.open(request,timeout=3) as response:status=response.status
                        event=dict(code=int(c),pressed=True,initial=False,host_ns=time.time_ns(),http_status=status)
                        with (args.run/'button_bridge_events.jsonl').open('a') as log:log.write(json.dumps(event)+'\n')
                        print('CALIBRATION KEY -> local one-button calibration',status,flush=True)
            time.sleep(.01)
    except KeyboardInterrupt:pass
    finally:
        pad.close();node.destroy_node();rclpy.try_shutdown()

if __name__=='__main__':main()
