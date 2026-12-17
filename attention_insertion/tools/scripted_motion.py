"""Send a clean, scripted back-and-forth motion to the receiver in place of the 3D mouse.

Publishes on the 3D mouse's topic, at the mouse's rate and in its format (per-message
increments [x y z rx ry rz] in mm / deg, receiver frame), so the receiver runs unchanged.
Each stroke: smooth (raised-cosine) acceleration, constant speed, smooth deceleration, pause;
strokes alternate +A / -A so the arm ends where it started. During the constant-speed part
every message is identical, which removes hand / device noise from the input.

THIS MOVES THE ROBOT. Stop the 3D mouse node first (only one manual publisher is allowed);
start the receiver as usual. Ctrl+C sends zeros and stops.

  source scripts/env_ros.sh
  python -m attention_insertion.tools.scripted_motion --axis y --rate 200     # receiver: manual_command_rate:=200.0
  python -m attention_insertion.tools.scripted_motion --axis y --dry-run      # print the profile only
x points toward the socket in the current setup; prefer y or z.
"""
import argparse
import math
import sys
import time

AXES = dict(x=0, y=1, z=2, rx=3, ry=4, rz=5)
TOPIC = '/omi/sdk04_test/manual_decision'


def velocity_profile(amplitude, speed, ramp_s, pause_s, cycles, rate):
    """Per-message velocity samples (unit/s): +A stroke, pause, -A stroke, pause, ... cycles times.

    A raised-cosine ramp of length ramp_s covers speed * ramp_s / 2 of distance, so the
    constant part is sized to make each stroke exactly `amplitude` (in the receiver's
    piecewise-constant integration at `rate`)."""
    dt = 1. / rate
    n_ramp = max(1, round(ramp_s * rate))
    ramp = [speed * .5 * (1 - math.cos(math.pi * (i + .5) / n_ramp)) for i in range(n_ramp)]
    ramp_distance = sum(ramp) * dt
    if 2 * ramp_distance > amplitude:
        raise ValueError('amplitude too small for this speed and ramp')
    n_const = round((amplitude - 2 * ramp_distance) / (speed * dt))
    stroke = ramp + [speed] * n_const + ramp[::-1]
    pause = [0.] * round(pause_s * rate)
    out = []
    for _ in range(cycles):
        out += stroke + pause + [-v for v in stroke] + pause
    return out


def receiver_parameter(node, name, service='/delta_ctrl_node/get_parameters', timeout=3.):
    """Read one parameter of the running receiver, or None."""
    import rclpy
    from rcl_interfaces.srv import GetParameters
    client = node.create_client(GetParameters, service)
    if not client.wait_for_service(timeout_sec=timeout):
        return None
    from rclpy.executors import SingleThreadedExecutor
    future = client.call_async(GetParameters.Request(names=[name]))
    executor = SingleThreadedExecutor(context=node.context)
    executor.add_node(node)
    executor.spin_until_future_complete(future, timeout_sec=timeout)
    executor.remove_node(node)
    if not future.done() or not future.result().values:
        return None
    value = future.result().values[0]
    return value.double_value if value.type == 3 else (float(value.integer_value) if value.type == 2 else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--axis', default='y', choices=list(AXES),
                   help='receiver frame axis; x points toward the socket at the current setup (2026-11-04)')
    p.add_argument('--reverse', action='store_true', help='first stroke in the negative direction')
    p.add_argument('--amplitude', type=float, default=20., help='mm (x/y/z) or deg (rx/ry/rz) per stroke')
    p.add_argument('--speed', type=float, default=8., help='mm/s or deg/s at constant speed')
    p.add_argument('--ramp', type=float, default=.6, help='s of smooth acceleration / deceleration')
    p.add_argument('--pause', type=float, default=1., help='s standing still between strokes')
    p.add_argument('--cycles', type=int, default=3, help='there-and-back cycles')
    p.add_argument('--rate', type=float, default=10., help='Hz; must equal the receiver manual_command_rate')
    p.add_argument('--topic', default=TOPIC)
    p.add_argument('--ros-domain-id', type=int, default=115)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    limit = 40. if args.axis in ('x', 'y', 'z') else 15.
    if not (0 < args.amplitude <= limit and 0 < args.speed <= 20.):
        p.error(f'keep amplitude within (0, {limit}] and speed within (0, 20]')
    v = velocity_profile(args.amplitude, args.speed, args.ramp, args.pause, args.cycles, args.rate)
    if args.reverse:
        v = [-x for x in v]
    unit = 'mm' if args.axis in ('x', 'y', 'z') else 'deg'
    total = sum(v) / args.rate
    first = '-' if args.reverse else '+'
    print(f'{args.axis}: {args.cycles} x ({first}{args.amplitude:g} then back) {unit} at {args.speed:g} {unit}/s, '
          f'{len(v)} messages at {args.rate:g} Hz = {len(v) / args.rate:.1f} s; net displacement {total:+.3f} {unit}')
    if args.dry_run:
        return
    import rclpy
    from std_msgs.msg import Float64MultiArray
    context = rclpy.Context()
    rclpy.init(context=context, domain_id=args.ros_domain_id)
    node = rclpy.create_node('attention_scripted_motion', context=context)
    pub = node.create_publisher(Float64MultiArray, args.topic, 10)
    zero = Float64MultiArray(data=[0.] * 6)
    try:
        deadline = time.monotonic() + 5.
        while pub.get_subscription_count() < 1 and time.monotonic() < deadline:
            time.sleep(.05)                                     # DDS discovery runs in the background
        if pub.get_subscription_count() < 1:
            raise SystemExit(f'no receiver subscribed to {args.topic} (ROS domain {args.ros_domain_id})')
        if node.count_publishers(args.topic) > 1:
            raise SystemExit('another publisher (the 3D mouse node?) is on the topic; stop it first')
        receiver_rate = receiver_parameter(node, 'manual_command_rate')
        if receiver_rate is None:
            raise SystemExit('cannot read the receiver manual_command_rate (/delta_ctrl_node); is it running?')
        if abs(receiver_rate - args.rate) > 1e-6:
            raise SystemExit(f'receiver manual_command_rate is {receiver_rate:g} Hz but --rate is {args.rate:g} Hz: '
                             f'speed would be off by x{receiver_rate / args.rate:g}. Restart the receiver with '
                             f'manual_command_rate:={args.rate:.1f} or use --rate {receiver_rate:g}')
        print(f'接收端 manual_command_rate = {receiver_rate:g} Hz，与发送频率一致。')
        input('机器人将按上面的轨迹运动。确认周围安全、手在急停旁，按回车开始（Ctrl+C 取消）：')
        start = time.perf_counter()
        for i, speed in enumerate(v):
            data = [0.] * 6
            data[AXES[args.axis]] = speed / args.rate          # per-message increment
            pub.publish(Float64MultiArray(data=data))
            target = start + (i + 1) / args.rate
            while True:                                         # absolute schedule: no drift
                left = target - time.perf_counter()
                if left <= 0:
                    break
                time.sleep(min(left, .002))
        print('完成。')
    except KeyboardInterrupt:
        print('\n已中断，发送停止。')
    finally:
        for _ in range(3):
            pub.publish(zero)
            time.sleep(.02)
        node.destroy_node()
        rclpy.shutdown(context=context)


if __name__ == '__main__':
    sys.exit(main())
