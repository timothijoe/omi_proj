"""Remove idle periods from a CLOSED stereo bag, preserving CDR bytes and IDs.

Only --replace deletes anything, and only after the replacement passes payload,
index, calibration and action-window checks. Original episode/BC files are never
rewritten. A failed staging copy leaves the original capture intact.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sqlite3
import uuid

from .exchange import atomic_json, owner_lock, sync_directory
from .stereo_recording import EXTRINSICS, file_digest


def merged_windows(windows):
    result = []
    for start, end in sorted(windows):
        if end < start:
            raise ValueError('inverted capture window')
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def action_plan(capture, *, pre_seconds=2., post_seconds=1.):
    groups, needed = defaultdict(list), set()
    with (capture/'action_windows.jsonl').open() as stream:
        for line in stream:
            entry = json.loads(line)
            groups[entry['episode']].append(entry['command_send_ns'])
            needed.update(t for t in entry['stereo_history_header_ns'] if t is not None)
    if not groups or pre_seconds < 1. or post_seconds < .3:
        raise ValueError('need actions, at least 1s prehistory and 0.3s posthistory')
    with closing(sqlite3.connect(capture/'stereo_index.sqlite3')) as db:
        db.row_factory = sqlite3.Row
        pairs = {r['stamp']: dict(r) for r in db.execute('SELECT * FROM pairs') if r['stamp'] in needed}
    if set(pairs) != needed:
        raise ValueError('source action references missing stereo pairs')
    intervals = merged_windows((min(times)-int(pre_seconds*1e9), max(times)+int(post_seconds*1e9))
                               for times in groups.values())
    return dict(episodes=len(groups), windows=intervals,
                retained_window_seconds=sum(end-start for start, end in intervals)/1e9,
                pre_seconds=pre_seconds, post_seconds=post_seconds), pairs


def copy_bag(source, destination, metadata, windows, required_ids):
    """Copy only selected rows, retain primary keys, then compare every CDR byte."""
    import yaml
    with closing(sqlite3.connect(f'file:{source}?mode=ro', uri=True)) as src, \
            closing(sqlite3.connect(destination, uri=True)) as dst:
        dst.execute('PRAGMA journal_mode=OFF')
        dst.execute('PRAGMA synchronous=OFF')
        tables = src.execute("SELECT name,sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        for name, sql in tables:
            dst.execute(sql)
            if name not in ('messages', 'metadata'):
                rows = src.execute('SELECT * FROM "'+name+'"').fetchall()
                if rows:
                    dst.executemany('INSERT INTO "'+name+'" VALUES('+','.join('?' for _ in rows[0])+')', rows)
        insert = 'INSERT OR IGNORE INTO messages(id,topic_id,timestamp,data) VALUES(?,?,?,?)'
        for i, (start, end) in enumerate(windows, 1):
            dst.executemany(insert, src.execute(
                'SELECT id,topic_id,timestamp,data FROM messages WHERE timestamp>=? AND timestamp<=?', (start, end)))
            dst.commit()
            print(f'COMPACT_COPY: {i}/{len(windows)} windows', flush=True)
        static_ids = [row[0] for row in src.execute('SELECT id,name FROM topics')
                      if row[1] in (*EXTRINSICS, '/tf_static', '/parameter_events')]
        if static_ids:
            marks = ','.join('?' for _ in static_ids)
            dst.executemany(insert, src.execute(
                f'SELECT id,topic_id,timestamp,data FROM messages WHERE topic_id IN ({marks})', static_ids))
        # Direct references take precedence over the buffer-size estimate.
        rescued = 0
        for ident in sorted(required_ids):
            if dst.execute('SELECT 1 FROM messages WHERE id=?', (ident,)).fetchone() is None:
                row = src.execute('SELECT id,topic_id,timestamp,data FROM messages WHERE id=?', (ident,)).fetchone()
                if row is None:
                    raise ValueError('required source message missing')
                dst.execute(insert, row)
                rescued += 1
        dst.commit()
        for (sql,) in src.execute("SELECT sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"):
            dst.execute(sql)
        dst.commit()
        counts = dict(dst.execute('SELECT t.name,COUNT(*) FROM messages m JOIN topics t ON t.id=m.topic_id GROUP BY t.name'))
        first, last, total = dst.execute('SELECT MIN(timestamp),MAX(timestamp),COUNT(*) FROM messages').fetchone()
        updated = deepcopy(metadata)
        updated['message_count'] = total
        updated['starting_time'] = dict(nanoseconds_since_epoch=first)
        updated['duration'] = dict(nanoseconds=last-first)
        updated['relative_file_paths'] = [destination.name]
        updated['files'] = [dict(path=destination.name, starting_time=updated['starting_time'],
                                 duration=updated['duration'], message_count=total)]
        for topic in updated['topics_with_message_count']:
            topic['message_count'] = counts.get(topic['topic_metadata']['name'], 0)
        dst.execute('INSERT INTO metadata(id,metadata_version,metadata) VALUES(1,?,?)',
                    (updated['version'], yaml.safe_dump(updated, sort_keys=False)))
        dst.commit()
        dst.execute('ATTACH DATABASE ? AS original', (f'file:{source}?mode=ro',))
        changed = dst.execute('''SELECT COUNT(*) FROM messages m LEFT JOIN original.messages o ON o.id=m.id
            WHERE o.id IS NULL OR m.topic_id!=o.topic_id OR m.timestamp!=o.timestamp OR m.data!=o.data''').fetchone()[0]
        if changed:
            raise ValueError('retained messages changed payload, timestamp or ID')
        dst.execute('DETACH DATABASE original')
        if dst.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
            raise ValueError('compacted SQLite integrity check failed')
    return updated, counts, dict(messages_byte_verified=total, critical_messages_rescued=rescued)


def compact(capture, *, replace=False, pre_seconds=2., post_seconds=1.):
    import yaml
    capture = Path(capture).resolve()
    manifest = json.loads((capture/'stereo_recording.json').read_text())
    if not manifest.get('closed') or manifest.get('error') or manifest.get('compaction'):
        raise ValueError('expected a closed, healthy, uncompacted capture')
    collection = (capture/manifest['collection_relative_path']).resolve()
    if not capture.is_relative_to(collection) or capture.is_symlink():
        raise ValueError('expected a capture inside its owning collection')
    with owner_lock(collection, 'actor'), owner_lock(capture, 'compact'):
        bags = list((capture/'raw').glob('*.db3'))
        if len(bags) != 1 or any((capture/'raw').glob('*-wal')):
            raise ValueError('this compactor requires one closed SQLite bag without WAL')
        original = bags[0]
        plan, pairs = action_plan(capture, pre_seconds=pre_seconds, post_seconds=post_seconds)
        expected_relative = 'raw/'+original.name
        if any(p[k] != expected_relative for p in pairs.values() for k in ('left_file', 'right_file')):
            raise ValueError('unexpected external or multi-file stereo references')
        required_ids = {p[k] for p in pairs.values() for k in ('left_message', 'right_message')}
        if shutil.disk_usage(capture).free < original.stat().st_size*.2+2_000_000_000:
            raise RuntimeError('insufficient free space for a validated staging copy')
        ident = uuid.uuid4().hex
        staging = capture.with_name(capture.name+'.compact-'+ident)
        staging.mkdir()
        raw = staging/'raw';raw.mkdir()
        excluded = {'raw','stereo_index.sqlite3','stereo_recording.json','raw_recording.json'}
        for p in capture.iterdir():
            if p.name in excluded or p.name.endswith('.lock'):
                continue
            if p.is_dir():
                shutil.copytree(p, staging/p.name)
            else:
                shutil.copy2(p, staging/p.name)
        metadata = yaml.safe_load((capture/'raw/metadata.yaml').read_text())['rosbag2_bagfile_information']
        new_metadata, counts, verified = copy_bag(original, raw/original.name, metadata, plan['windows'], required_ids)
        (raw/'metadata.yaml').write_text(yaml.safe_dump(dict(rosbag2_bagfile_information=new_metadata), sort_keys=False))
        # Message IDs stay unchanged, so all existing references can be kept.
        shutil.copy2(capture/'stereo_index.sqlite3', staging/'stereo_index.sqlite3')
        with closing(sqlite3.connect(staging/'stereo_index.sqlite3')) as db:
            db.execute('ATTACH DATABASE ? AS kept', (str(raw/original.name),))
            with db:
                db.execute('DELETE FROM frames WHERE message_id NOT IN (SELECT id FROM kept.messages)')
                db.execute('''DELETE FROM pairs WHERE left_message NOT IN (SELECT id FROM kept.messages)
                              OR right_message NOT IN (SELECT id FROM kept.messages)''')
            for stamp, old in pairs.items():
                db.row_factory = sqlite3.Row
                row = db.execute('SELECT * FROM pairs WHERE stamp=?', (stamp,)).fetchone()
                if row is None or dict(row) != old:
                    raise ValueError('an action-referenced stereo pair changed')
            frame_counts = dict(db.execute('SELECT side,COUNT(*) FROM frames GROUP BY side'))
            pair_count = db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]
            db.execute('DETACH DATABASE kept')
            if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('compacted stereo index failed integrity check')
            db.execute('VACUUM')
        if file_digest(capture/'action_windows.jsonl') != file_digest(staging/'action_windows.jsonl'):
            raise ValueError('action windows changed')
        if file_digest(capture/'calibration.json') != file_digest(staging/'calibration.json'):
            raise ValueError('calibration changed')
        summary = dict(manifest['summary'], frame_counts=frame_counts, pairs=pair_count,
                       unmatched_or_ambiguous={side: n-pair_count for side,n in frame_counts.items()})
        old_bytes, new_bytes = original.stat().st_size, (raw/original.name).stat().st_size
        report = dict(schema='omi-stereo-compaction-v1', **plan, **verified,
                      original_bytes=old_bytes, compacted_bytes=new_bytes, freed_bytes=old_bytes-new_bytes,
                      action_referenced_pairs_preserved=len(pairs),
                      original_bag_sha256=manifest.get('file_sha256',{}).get(expected_relative),
                      action_windows_unchanged=True, calibration_unchanged=True,
                      original_episode_and_bc_files_untouched=True)
        updated = dict(manifest, summary=summary, compaction=report)
        updated['file_sha256'] = {str(p.relative_to(staging)):file_digest(p) for p in
            (raw/original.name, raw/'metadata.yaml', staging/'calibration.json',
             staging/'stereo_index.sqlite3', staging/'action_windows.jsonl')}
        atomic_json(staging/'stereo_recording.json', updated)
        coverage = json.loads((capture/'raw_recording.json').read_text())
        coverage.update(message_counts=counts,
                        requested_without_messages=[t for t in coverage['requested_topics'] if not counts.get(t)],
                        compaction=report)
        atomic_json(staging/'raw_recording.json', coverage)
        atomic_json(staging/'compaction_verification.json', report)
        # Flush replacement files before publishing their directory.
        for p in staging.rglob('*'):
            if not p.is_file():
                continue
            with p.open('rb') as stream:
                os.fsync(stream.fileno())
        sync_directory(raw)
        if not replace:
            return dict(report, candidate=str(staging), original_deleted=False)
        backup = capture.with_name(capture.name+'.replaced-'+ident)
        capture.rename(backup)
        try:
            staging.rename(capture)
        except BaseException:
            backup.rename(capture)
            raise
        sync_directory(capture.parent)
        # Explicit --replace authorizes deletion only of the validated old copy.
        shutil.rmtree(backup)
        sync_directory(capture.parent)
        return dict(report, capture=str(capture), original_deleted=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--replace',action='store_true',help='replace validated capture and delete the old idle-filled copy')
    args=parser.parse_args()
    print(json.dumps(compact(args.capture,replace=args.replace),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
