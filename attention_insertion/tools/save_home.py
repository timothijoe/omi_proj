"""Record the current left-arm joint angles as the Home pose; never moves the robot.

Reads /tj/info/sdk_feedback (the receiver must be running), refuses if the arm is moving,
writes OUT_DIR/home_<time>.json and updates OUT_DIR/home.json (the previous home.json is kept
as its own timestamped file). The receiver uses it on its next start via home_joints_deg.

  python -m attention_insertion.tools.save_home [--out-dir local/insertion_v2/home] [--note TEXT]
"""
import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import numpy as np

MAX_MOTION_DEG = .05


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--out-dir', default='local/insertion_v2/home')
    p.add_argument('--ros-domain-id', type=int, default=115)
    p.add_argument('--note', default='')
    args = p.parse_args(argv)
    from ..interfaces.feedback_joints import FeedbackJoints
    reader = FeedbackJoints('left', domain_id=args.ros_domain_id)
    try:
        first = reader.snapshot()
        second = reader.snapshot()
    finally:
        reader.close()
    motion = float(np.abs(np.subtract(first['q_deg'], second['q_deg'])).max())
    if motion > MAX_MOTION_DEG:
        raise SystemExit(f'arm moved {motion:.3f} deg while reading; hold it still and retry')
    q = [round(float(v), 6) for v in second['q_deg']]
    now = datetime.datetime.now().astimezone()
    record = dict(schema='insertion-v2-home-v1', q_deg=q, created=now.isoformat(timespec='seconds'),
                  source='/tj/info/sdk_feedback', note=args.note)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamped = out / f"home_{now.strftime('%Y%m%d_%H%M%S')}.json"
    stamped.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    shutil.copyfile(stamped, out / 'home.json')
    print('Home q_deg:', q)
    print('wrote', stamped, 'and', out / 'home.json', '(restart the receiver to use it)')


if __name__ == '__main__':
    sys.exit(main())
