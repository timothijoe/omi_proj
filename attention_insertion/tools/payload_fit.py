"""Fit the gripper + module gravity residual from static poses (see geometry.payload).

Never moves the robot: you hold the arm still at each pose (teleop, module in
the grasp, nothing touching it), then record. Vary the gripper orientation
widely (tilt and roll by tens of degrees); position matters much less.

  source scripts/env_ros.sh                       # topic joints, receiver running
  python -m attention_insertion.tools.payload_fit record SESSION_DIR   # once per pose
  python -m attention_insertion.tools.payload_fit fit SESSION_DIR --output payload.json

Identify the real payload for the controller's tool_dyna (geometry.payload_ident):
  payload_fit record DIR                      # 8-10 poses, gripper pointing in very different directions
  payload_fit record DIR --kind module_on     # at one still pose: with the module grasped ...
  payload_fit record DIR --kind module_off    # ... then with the module taken out (arm not moved)
  payload_fit ident DIR                       # -> mass + COM (flange, mm) and the receiver argument
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..annotation.contact_frame import DEFAULT_TOOL_XYZABC
from ..geometry.corrected_fk import POSE_MODEL, CorrectedArm
from ..geometry.payload import PAYLOAD_SCHEMA, fit_payload

POSE_SCHEMA = 'attention-payload-pose-v1'
# Stillness: joint positions are the real test; fb_vel at rest is noisy (peaks ~0.1 deg/s over 100
# frames, 2026-11-04), so the velocity limit only rejects obvious motion (same as friction_protocol).
MAX_SPREAD_DEG = .02
MAX_QD = .3  # fb_vel, deg/s (unit unverified)


def joint_reader(args):
    if args.joints == 'topic':
        from ..interfaces.feedback_joints import FeedbackJoints
        return FeedbackJoints(args.arm, domain_id=args.ros_domain_id)
    from ..interfaces.sdk_readonly import ReadonlyLink
    return ReadonlyLink(args.arm, args.robot_ip)


def check_static(snap):
    if snap.get('ext_torque') is None:
        return 'no joint torque in the feedback'
    if snap['spread_deg'] > MAX_SPREAD_DEG:
        return f'joints moved {snap["spread_deg"]:.4f} deg while recording'
    if snap.get('qd_max_abs') is not None and snap['qd_max_abs'] > MAX_QD:
        return f'joint velocity {snap["qd_max_abs"]:.3f} while recording'
    return None


def cmd_record(args):
    with joint_reader(args) as joints:
        snap = joints.snapshot(args.samples)
    problem = check_static(snap)
    if problem:
        raise SystemExit(problem + '; hold the arm still and retry')
    session = Path(args.session)
    session.mkdir(parents=True, exist_ok=True)
    path = session / f'pose_{len(sorted(session.glob("pose_*.json"))):03d}.json'
    path.write_text(json.dumps(dict(snap, schema=POSE_SCHEMA, note=args.note, kind=args.kind), indent=1))
    print(f'saved {path}  tau={np.round(snap["ext_torque"], 3).tolist()} N·m  '
          f'std max {max(snap["ext_torque_std"]):.3f}')


def load_poses(session):
    poses = [json.loads(p.read_text()) for p in sorted(Path(session).glob('pose_*.json'))]
    if any(p.get('schema') != POSE_SCHEMA for p in poses):
        raise SystemExit('unexpected file in ' + str(session))
    return poses


def single(poses, key, describe):
    values = {json.dumps(describe(p), sort_keys=True) for p in poses}
    if len(values) != 1:
        raise SystemExit(f'poses differ in {key}: {sorted(values)}')
    return json.loads(values.pop())


def cmd_fit(args):
    poses = load_poses(args.session)
    arm_name = single(poses, 'arm', lambda p: p['arm'])
    tool = single(poses, 'controller tool', lambda p: p.get('controller_tool'))
    tcp = single(poses, 'receiver TCP', lambda p: p.get('tcp'))
    if tcp and not np.allclose(tcp['tool_xyzabc'], args.tool_xyzabc, atol=1e-6):
        raise SystemExit(f'receiver TCP {tcp["tool_xyzabc"]} != --tool-xyzabc {args.tool_xyzabc}')
    arm = CorrectedArm(arm_name, args.tool_xyzabc)
    fit = fit_payload(poses, arm, joint_offsets=not args.no_joint_offsets)
    print(json.dumps(fit, indent=1))
    warnings = []
    if fit['gravity_direction_span_deg'] < 45:
        warnings.append(f'gravity direction in the gripper frame spans only '
                        f'{fit["gravity_direction_span_deg"]:.0f} deg; tilt/roll the gripper more')
    if fit['poses'] < 8:
        warnings.append(f'{fit["poses"]} poses; 8 or more recommended')
    for w in warnings:
        print('WARNING:', w)
    document = dict(schema=PAYLOAD_SCHEMA, arm=arm_name, tool_xyzabc=args.tool_xyzabc, pose_model=POSE_MODEL,
                    calibration_bundle=arm.bundle_id, controller_tool_dyna=tool['tool_dyna'] if tool else None,
                    grasp_id=args.grasp_id, session=str(Path(args.session).resolve()), fit=fit, warnings=warnings,
                    note=args.note or 'Free-space gravity residual of gripper + grasped module; '
                                      'valid for this controller tool_dyna, TCP and grasp.')
    if args.output:
        out = Path(args.output)
        if out.exists() and not args.overwrite:
            raise SystemExit(f'{out} exists; pass --overwrite')
        out.write_text(json.dumps(document, indent=1, ensure_ascii=False))
        print('wrote', out)


MIN_SPAN_DEG, MIN_SECOND_AXIS = 60., .3


def cmd_ident(args):
    from ..geometry.payload_ident import gravity_direction, identify_payload, refine_direction
    records = load_poses(args.session)
    kinds = [r.get('kind') or 'pose' for r in records]
    arm_name = single(records, 'arm', lambda r: r['arm'])
    tool = single(records, 'controller tool', lambda r: r.get('controller_tool'))
    if not tool:
        raise SystemExit('records carry no controller tool_dyna; record with the receiver feedback (topic joints)')
    m0, p0 = tool['tool_dyna'][0], np.array(tool['tool_dyna'][1:4]) / 1000.
    pairs, last_on = [], None
    for r, k in zip(records, kinds):
        if k == 'module_on':
            last_on = r
        elif k == 'module_off':
            if last_on is None:
                raise SystemExit('module_off without a preceding module_on record')
            pairs.append((last_on, r))
            last_on = None
    if not pairs:
        raise SystemExit('need at least one module_on / module_off pair (same pose) for the gravity direction')
    poses = [r for r, k in zip(records, kinds) if k in ('pose', 'module_on')]
    arm = CorrectedArm(arm_name, [0.] * 6)                    # flange: tool_dyna lives in the flange frame
    u, module_kg, gd = gravity_direction(pairs, arm)
    print(f'gravity direction (signed, BASE) {np.round(u, 3)}; module mass from on/off {module_kg * 1000:.0f} g; '
          f'pairs agree within {gd["direction_spread_deg"]:.1f} deg')
    u, how = refine_direction(poses, arm, u)
    print(f'direction used: {how["source"]} (residual {how["residual_n"]:.1f} N'
          + (f', {how["angle_to_module_deg"]:.1f} deg from the module direction)' if 'angle_to_module_deg' in how else ')'))
    gd['direction_used'] = how
    fit = identify_payload(poses, arm, u, m0, p0)
    com_mm = np.array(fit['com_flange_m']) * 1000
    print(f'configured: {m0:.3f} kg at {np.round(p0 * 1000, 1)} mm')
    print(f'identified: {fit["mass_kg"]:.3f} kg at {np.round(com_mm, 1)} mm (flange frame)')
    print(f'fit residual {fit["rms_after_nm"]:.3f} N·m (offsets only {fit["rms_offsets_only_nm"]:.3f}); '
          f'gravity seen from the flange spans {fit["gravity_span_deg"]:.0f} deg, 2nd axis {fit["gravity_spread_2nd_axis"]:.2f}; '
          f'{fit["poses"]} poses')
    problems = []
    if fit['gravity_span_deg'] < MIN_SPAN_DEG or fit['gravity_spread_2nd_axis'] < MIN_SECOND_AXIS:
        problems.append(f'orientations too similar (need span >= {MIN_SPAN_DEG:.0f} deg and 2nd axis >= {MIN_SECOND_AXIS}); '
                        f'add poses with the gripper pointing other ways')
    if not .02 < module_kg < 1.:
        problems.append(f'module mass {module_kg * 1000:.0f} g is implausible: check the on/off pair (same pose, arm still)')
    if not 0 < fit['mass_kg'] < 8 or np.linalg.norm(com_mm) > 300:
        problems.append('payload outside a plausible range')
    for msg in problems:
        print('PROBLEM:', msg)
    tool_dyna = [round(fit['mass_kg'], 3)] + [round(v, 1) for v in com_mm] + [0.] * 6
    arg = "'tool_dynamic_params:=[" + ','.join(f'{v:.3f}' if i == 0 else f'{v:.1f}' for i, v in enumerate(tool_dyna)) + "]'"
    print('receiver argument:', arg)
    doc = dict(schema='attention-payload-ident-v1', arm=arm_name, configured_tool_dyna=tool['tool_dyna'],
               identified_tool_dyna=tool_dyna, receiver_argument=arg, gravity_direction_base=u.tolist(),
               module_mass_kg=module_kg, gravity_details=gd, fit=fit, problems=problems,
               session=str(Path(args.session).resolve()),
               note='inertia left 0; COM in the flange frame, mm; valid for this gripper, camera, cabling and grasp')
    out = Path(args.output or Path(args.session) / 'payload_ident.json')
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    print('wrote', out)
    if problems:
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('record', help='average joints/torques at one still pose; robot is never commanded')
    p.add_argument('session')
    p.add_argument('--arm', default='left', choices=('left', 'right'))
    p.add_argument('--joints', default='topic', choices=('topic', 'sdk'))
    p.add_argument('--ros-domain-id', type=int, default=115)
    p.add_argument('--robot-ip', default='192.168.14.190')
    p.add_argument('--samples', type=int, default=100, help='feedback frames to average (100 Hz topic)')
    p.add_argument('--note')
    p.add_argument('--kind', default='pose', choices=('pose', 'module_on', 'module_off'),
                   help='module_on / module_off: same still pose, with and without the grasped module')
    p.set_defaults(fn=cmd_record)
    q = sub.add_parser('ident', help='identify mass + COM for tool_dyna (needs a module_on/module_off pair)')
    q.add_argument('session')
    q.add_argument('--output')
    q.set_defaults(fn=cmd_ident)
    p = sub.add_parser('fit', help='fit G, COM and joint offsets; write the payload file')
    p.add_argument('session')
    p.add_argument('--output')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--tool-xyzabc', type=float, nargs=6, default=DEFAULT_TOOL_XYZABC)
    p.add_argument('--no-joint-offsets', action='store_true')
    p.add_argument('--grasp-id')
    p.add_argument('--note')
    p.set_defaults(fn=cmd_fit)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
