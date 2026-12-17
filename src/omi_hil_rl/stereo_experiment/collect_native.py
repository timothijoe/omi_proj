"""Guided ten-minute native stereo dataset from existing ROS cameras.

No robot publishers, live camera ownership, or policy objects. Each clip opens
its recorder only after Enter and closes it before the next preparation pause.
"""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sqlite3
import time

from omi_hil_rl.hil.exchange import atomic_json
from omi_hil_rl.hil.stereo_recording import (StereoRecording, preflight, require_native_stereo,
    REQUIRED, METADATA, file_digest)

GUIDANCE=[
    '缓慢靠近和退开，覆盖模块尚未接触插口时的不同距离。',
    '左右小幅变化，保持模块和插口始终在工作窗口内。',
    '上下小幅变化，包含几种不同起点。',
    '加入轻微倾斜，同时保持插口和模块前端清晰可见。',
    '重点覆盖光模块细长部分与夹爪之间的深度层次。',
    '重点覆盖接近插口但尚未插入的细小间隙和偏差。',
    '混合靠近、退开、偏移、倾斜，补充前面较少出现的姿态。',
    '混合动作，包含正常遮挡和重新显露模块的过程。',
    '独立验证段：换起点做同类变化，不用于梯度训练。',
    '最终测试段：再次换起点，保留到选模完成后评估。',
]


def build_plan(seconds=60.):
    if not 0<seconds<=120:raise ValueError('clip duration must be in (0,120] seconds')
    return [dict(name=f'{i+1:02d}_'+('train' if i<8 else 'validation' if i==8 else 'test'),
                 split='train' if i<8 else 'validation' if i==8 else 'test',
                 seconds=seconds,guidance=text) for i,text in enumerate(GUIDANCE)]


def estimate_bytes(seconds,calibration):
    profiles=list(calibration['image_profiles'].values())+[calibration['color_image_profile']]
    # Raw mono8 stereo, RGB8, plus bounded metadata/serialization margin.
    return int(seconds*(sum(p['width']*p['height']*(3 if p['encoding'] in ('rgb8','bgr8') else 1)*30
                            for p in profiles)*1.15+1_000_000))


def require_native_rgb(calibration):
    p=calibration['color_image_profile']
    if (p['width'],p['height'])!=(640,480):
        raise ValueError('this stereo-only ablation keeps RGB640x480; restart observation with --native-geometry')


def record_clip(node,root,item,min_pair_hz=24.):
    import rclpy
    directory=root/item['name'];recording=None;error=None;active_start=active_end=None
    try:
        recording=StereoRecording(node,root,directory=directory,required_ir_size=(1280,720),
            topics=[*REQUIRED,*METADATA,'/tf_static'],compression='zstd')
        # Constructor confirms subscriptions before declaring active recording.
        active_start=node.get_clock().now().nanoseconds
        # Recheck every clip in case another process changed the RGB profile.
        import json
        require_native_rgb(json.loads((directory/'calibration.json').read_text()))
        print('RECORDING_STARTED:',item['name'],flush=True)
        started=time.monotonic();next_print=started+10
        while time.monotonic()-started<item['seconds']:
            recording.check();rclpy.spin_once(node,timeout_sec=.02)
            if time.monotonic()>=next_print:
                print(f"{item['name']}: {time.monotonic()-started:.0f}/{item['seconds']:.0f}秒",flush=True)
                next_print+=10
        active_end=node.get_clock().now().nanoseconds
    except BaseException as exc:
        error=repr(exc);raise
    finally:
        if recording is not None:
            if active_end is None:active_end=node.get_clock().now().nanoseconds
            try:recording.close()
            finally:
                atomic_json(directory/'active_interval.json',dict(start_ns=active_start,end_ns=active_end,
                    split=item['split'],error=error,requested_seconds=item['seconds'],training_index_must_use_this_interval=True))
    with sqlite3.connect('file:'+str(directory/'stereo_index.sqlite3')+'?mode=ro',uri=True) as db:
        count,first,last=db.execute('SELECT COUNT(*),MIN(stamp),MAX(stamp) FROM pairs WHERE left_received>=? AND left_received<=?',
                                   (active_start,active_end)).fetchone()
    span=(last-first)/1e9 if count>1 else 0
    rgb_count=0
    for bag in (directory/'raw').glob('*.db3'):
        with sqlite3.connect('file:'+str(bag)+'?mode=ro',uri=True) as db:
            rgb_count+=db.execute('SELECT COUNT(*) FROM messages m JOIN topics t ON t.id=m.topic_id '
                'WHERE t.name=? AND m.timestamp>=? AND m.timestamp<=?',
                ('/camera/camera/color/image_raw',active_start,active_end)).fetchone()[0]
    complete=(span>=max(0,item['seconds']-.75) and count>=item['seconds']*min_pair_hz
              and rgb_count>=item['seconds']*min_pair_hz)
    result=dict(item,pairs=count,rgb_frames=rgb_count,observed_span_s=span,pair_hz=(count-1)/span if span else 0.,
                minimum_pair_and_rgb_hz=min_pair_hz,status='captured' if complete else 'needs_review',
                directory=str(directory),calibration_sha256=file_digest(directory/'calibration.json'))
    atomic_json(directory/'geometry_clip.json',result)
    if not complete:
        raise RuntimeError(f'clip duration/frame rate insufficient: {count} stereo pairs, {rgb_count} RGB, span {span:.2f}s; retained for review')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--seconds-per-clip',type=float,default=60.)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--scene-note',default='',help='Physical setup note retained in the dataset manifest')
    args=parser.parse_args();plan=build_plan(args.seconds_per_clip)
    if args.dry_run:
        import json
        print(json.dumps(dict(native_ir=[1280,720,30],baseline_rgb=[640,480,30],lossless_compression='zstd message',plan=plan,total_recording_seconds=sum(r['seconds'] for r in plan),
            waiting_records_images=False,robot_publishers=0),ensure_ascii=False,indent=2));return
    if not args.check_only and not __import__('sys').stdin.isatty():
        parser.error('run in an interactive terminal: each clip starts only after Enter')
    import rclpy
    rclpy.init();node=rclpy.create_node('omi_native_stereo_geometry_collection',enable_rosout=False)
    root=args.output or Path('local/stereo_geometry_datasets')/datetime.now().strftime('native1280_%Y%m%d_%H%M%S')
    manifest=None
    try:
        calibration=preflight(node);require_native_stereo(calibration);require_native_rgb(calibration)
        if args.check_only:
            print('NATIVE_STEREO_READY: IR1280x720 + baseline RGB640x480; pairs/calibration verified',flush=True);return
        root=root.resolve()
        if root.exists():raise ValueError('use a new capture output; existing data is never overwritten')
        estimated=estimate_bytes(sum(r['seconds'] for r in plan),calibration)
        if shutil.disk_usage(Path.cwd()).free<estimated+5_000_000_000:
            raise RuntimeError('insufficient disk space for the full native recording plan')
        root.mkdir(parents=True,exist_ok=False)
        manifest=dict(schema='omi-native-stereo-geometry-dataset-v1',status='planned',native_ir_wh=[1280,720],
            scene_note=args.scene_note,
            baseline_rgb_wh=[640,480],compression='lossless zstd message',
            fps=30,plan=plan,clips=[],estimated_uncompressed_upper_budget_bytes=estimated,
            split_unit='whole independent clip; no frame-level random split',
            format='ROS CDR images losslessly in sqlite3; calibration and exact stereo source-header index',
            purpose='Fast stereo refinement, not BC action demonstrations',robot_publishers=0,
            no_device_depth=True,no_camera_ownership=True,waiting_records_images=False)
        atomic_json(root/'manifest.json',manifest)
        print('输出：',root,'；未压缩预算约',round(estimated/1e9),'GB，使用无损zstd，实际占用取决于画面。',flush=True)
        print('10段×60秒；固定相机、抓法和工作台。各段开头结尾短暂停稳。此入口不控制机器人。',flush=True)
        for i,item in enumerate(plan):
            print(f"\n[{i+1}/10] {item['name']}：{item['guidance']}",flush=True)
            input('准备好后按回车；准备期间不录制图像：')
            manifest.update(status='recording',active_clip=item['name']);atomic_json(root/'manifest.json',manifest)
            result=record_clip(node,root,item);manifest['clips'].append(result)
            manifest.update(status='between_clips');manifest.pop('active_clip',None)
            atomic_json(root/'manifest.json',manifest)
            print('已保存',result['pairs'],'对，',round(result['pair_hz'],1),'Hz；等待下一段，不继续写图像。',flush=True)
        manifest['status']='captured_pending_review';atomic_json(root/'manifest.json',manifest)
        print('十分钟采集完成，保留原图与标定；接下来先检查模块局部质量再生成教师标签。',flush=True)
    except BaseException as exc:
        if manifest is not None:
            manifest.update(status='interrupted' if isinstance(exc,(KeyboardInterrupt,EOFError)) else 'needs_review',error=repr(exc))
            atomic_json(root/'manifest.json',manifest)
        raise
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
