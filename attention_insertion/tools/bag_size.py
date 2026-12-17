"""Per-topic message count, rate and serialized size of rosbag2 recordings; never touches devices.

  .venv/bin/python -m attention_insertion.tools.bag_size BAG_DIR [BAG_DIR ...]
"""
import argparse
import collections
import json
import sys
from pathlib import Path


def topic_sizes(bag_dir):
    import rosbag2_py
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id=''), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    stats = collections.defaultdict(lambda: [0, 0, None, None])     # count, bytes, first_ns, last_ns
    while reader.has_next():
        topic, data, t = reader.read_next()
        s = stats[topic]
        s[0] += 1
        s[1] += len(data)
        s[2] = t if s[2] is None else s[2]
        s[3] = t
    return types, dict(stats)


def disk_bytes(bag_dir):
    return sum(f.stat().st_size for f in Path(bag_dir).rglob('*') if f.is_file())


def summarize(bag_dir):
    types, stats = topic_sizes(bag_dir)
    t0 = min(s[2] for s in stats.values())
    t1 = max(s[3] for s in stats.values())
    seconds = max((t1 - t0) / 1e9, 1e-9)
    rows = sorted(((topic, types.get(topic, '?'), s[0], s[0] / seconds, s[1] / seconds / 1e6) for topic, s in stats.items()),
                  key=lambda r: -r[4])
    return dict(bag=str(bag_dir), seconds=seconds, serialized_mb_s=sum(r[4] for r in rows),
                disk_mb=disk_bytes(bag_dir) / 1e6, disk_mb_s=disk_bytes(bag_dir) / 1e6 / seconds,
                topics=[dict(topic=r[0], type=r[1], count=r[2], hz=round(r[3], 2), mb_s=round(r[4], 3)) for r in rows])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('bags', nargs='+')
    p.add_argument('--json', help='also write the summaries here')
    args = p.parse_args(argv)
    out = []
    for bag in args.bags:
        s = summarize(bag)
        out.append(s)
        print(f"\n{s['bag']}  {s['seconds']:.1f} s  serialized {s['serialized_mb_s']:.1f} MB/s  "
              f"on disk {s['disk_mb']:.0f} MB = {s['disk_mb_s']:.1f} MB/s")
        for r in s['topics']:
            print(f"  {r['mb_s']:9.3f} MB/s  {r['hz']:7.1f} Hz  {r['count']:6d}  {r['topic']}  [{r['type']}]")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    sys.exit(main())
