"""Read-only live view of the contact-point wrench.

Subscribes /tj/info/sdk_feedback, converts with a T_E_A file (pose, Jacobian and
wrench from the calibrated corrected FK unless --nominal-fk) and publishes
/attention/wrench_a (WrenchStamped, frame attention_a) plus a JSON stream.
Creates no action publisher and never touches the SDK.

  python3 -m attention_insertion.tools.wrench_a_live --contact-frame FILE
  # gripper + module gravity residual removed, tared on the first second (free space!)
  python3 -m attention_insertion.tools.wrench_a_live --contact-frame FILE --payload payload.json --tare-samples 100
"""
import argparse
import json

import numpy as np

from ..geometry.corrected_fk import CorrectedArm
from ..geometry.joint_friction import FrictionCompensator
from ..geometry.payload import PayloadModel
from ..interfaces.sdk_feedback import a_frame_sample, load_contact_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--contact-frame', required=True, help='T_E_A JSON (attention-contact-frame-v1)')
    parser.add_argument('--print-every', type=int, default=0, help='print every Nth valid sample; 0=off')
    parser.add_argument('--nominal-fk', action='store_true',
                        help="use the receiver's nominal SDK FK instead of the calibrated corrected FK")
    parser.add_argument('--arm', default='left', choices=('left', 'right'))
    parser.add_argument('--payload', help='payload fit (tools.payload_fit) to subtract')
    parser.add_argument('--friction', help='joint friction file (friction_analysis writes DIR/joint_friction.json)')
    parser.add_argument('--tare-samples', type=int, default=0,
                        help='joint tare from the first N messages; the module must touch nothing then')
    args = parser.parse_args()
    contact = load_contact_frame(args.contact_frame)
    arm_model = None if args.nominal_fk else CorrectedArm(args.arm, contact['tcp']['tool_xyzabc'])
    if (args.payload or args.friction) and arm_model is None:
        parser.error('--payload/--friction need the corrected FK (drop --nominal-fk)')
    friction = FrictionCompensator(json.loads(open(args.friction).read())) if args.friction else None
    payload = PayloadModel(json.loads(open(args.payload).read()), arm_model) if args.payload else None
    if args.tare_samples and payload is None:
        parser.error('--tare-samples needs --payload')
    tare = []

    import rclpy
    from geometry_msgs.msg import WrenchStamped
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node('attention_wrench_a_live')
    wrench_pub = node.create_publisher(WrenchStamped, '/attention/wrench_a', 10)
    sample_pub = node.create_publisher(String, '/attention/wrench_a_sample', 10)
    count = [0]

    def on_feedback(msg):
        feedback = json.loads(msg.data)
        if len(tare) < args.tare_samples:
            if feedback.get('q_deg') is not None and feedback.get('ext_torque') is not None:
                tau = feedback['ext_torque']
                if friction is not None:     # keep the friction state running and tare what it leaves
                    tau = list(np.subtract(tau, friction.step(feedback['q_deg'], feedback.get('qd') or [0.] * 7,
                                                              feedback.get('host_ns') or 0,
                                                              feedback.get('reference_joint_deg'))[0]))
                tare.append((feedback['q_deg'], tau))
                if len(tare) == args.tare_samples:
                    print('tare:', json.dumps(payload.tare(tare)), flush=True)
            return
        sample = a_frame_sample(feedback, contact, arm_model, payload, friction)
        sample_pub.publish(String(data=json.dumps(sample)))
        if not sample['valid']:
            node.get_logger().warn('invalid A sample: ' + sample['reason'], throttle_duration_sec=2.0)
            return
        out = WrenchStamped()
        out.header.stamp = node.get_clock().now().to_msg()
        out.header.frame_id = 'attention_a'
        f, t = sample['wrench_a'][:3], sample['wrench_a'][3:]
        out.wrench.force.x, out.wrench.force.y, out.wrench.force.z = f
        out.wrench.torque.x, out.wrench.torque.y, out.wrench.torque.z = t
        wrench_pub.publish(out)
        count[0] += 1
        if args.print_every and count[0] % args.print_every == 0:
            print('F_A=[%+.2f %+.2f %+.2f] N  T_A=[%+.3f %+.3f %+.3f] N·m' % (*f, *t), flush=True)

    node.create_subscription(String, '/tj/info/sdk_feedback', on_feedback, 10)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
