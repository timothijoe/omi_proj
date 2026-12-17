"""Prepare and refine Fast from whole-clip native1280 geometry captures."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys
import time

import cv2
import numpy as np
import torch

from omi_hil_rl.hil.exchange import atomic_json
from omi_hil_rl.hil.stereo_recording import file_digest, read_pair, require_native_stereo
from . import fast_adaptation as adaptation
from .collect_native import require_native_rgb


def prepare(source,output,fps):
    if not 0<fps<=5:raise ValueError('sampling fps must be in (0,5]')
    manifest=adaptation.document(source/'manifest.json')
    if manifest['status']!='captured_pending_review' or len(manifest['clips'])!=10:
        raise ValueError('expected ten completed capture clips')
    target=output/'dataset';target.mkdir(parents=True,exist_ok=False);(target/'images').mkdir()
    records=[];clips={};seen=set();calibration=None
    for clip in manifest['clips']:
        directory=source/clip['name'];interval=adaptation.document(directory/'active_interval.json')
        cal=adaptation.document(directory/'calibration.json')
        require_native_stereo(cal);require_native_rgb(cal)
        if (clip['status']!='captured' or interval['error'] is not None or
            file_digest(directory/'calibration.json')!=clip['calibration_sha256']):
            raise ValueError('incomplete clip or changed calibration')
        intrinsic=cal['calibration']['/camera/camera/infra1/camera_info']['p']
        if calibration is not None:
            original=calibration['calibration']['/camera/camera/infra1/camera_info']['p']
            if intrinsic!=original or calibration['baseline_m']!=cal['baseline_m']:
                raise ValueError('camera geometry changed between clips')
        else:calibration=cal
        with sqlite3.connect('file:'+str(directory/'stereo_index.sqlite3')+'?mode=ro',uri=True) as db:
            stamps=[p[0] for p in db.execute('SELECT stamp FROM pairs WHERE left_received BETWEEN ? AND ? '
                         'AND right_received BETWEEN ? AND ? ORDER BY stamp',
                         (interval['start_ns'],interval['end_ns'],interval['start_ns'],interval['end_ns']))]
        selected=[];last=None
        for stamp in stamps:
            if last is None or stamp-last>=round(1e9/fps):
                selected.append(stamp);last=stamp
        if not selected or set(selected)&seen:raise ValueError('empty clip or cross-clip overlap')
        seen.update(selected)
        clips[clip['name']]=dict(split=clip['split'],calibration_sha256=clip['calibration_sha256'],
                                interval_sha256=file_digest(directory/'active_interval.json'),
                                index_sha256=file_digest(directory/'stereo_index.sqlite3'))
        for stamp in selected:
            left,right=read_pair(directory,stamp)
            if left.shape!=(720,1280) or right.shape!=left.shape:raise ValueError('native image dimensions changed')
            ident=len(records);path=target/'images'/f'{ident:05d}.npz'
            np.savez_compressed(path,left=left,right=right,stamp=np.int64(stamp))
            records.append(dict(id=ident,episode=clip['name'],stamp=stamp,split=clip['split'],
                                image=str(path.relative_to(target)),image_sha256=file_digest(path)))
        print('EXTRACTED',clip['name'],len(selected),'native pairs',flush=True)
    counts=dict(Counter(c['split'] for c in clips.values()))
    if counts!={'train':8,'validation':1,'test':1}:raise ValueError('expected fixed 8/1/1 clip split')
    result=dict(schema='omi-fast-native1280-adaptation-v1',complete=True,capture=str(source.resolve()),
                source_manifest_sha256=file_digest(source/'manifest.json'),clips=clips,
                fps_max=fps,sampling='source-header spacing >= 1/fps; both received inside active interval',
                crop_xywh=[448,128,384,320],task_xyxy=[500,195,700,448],shape=[720,1280],resize=False,
                task_definition='fixed diagnostic rectangle selected from training-only previews before teacher inference; includes background and occlusion',
                region_metrics_xyxy={'module_upper':[510,260,655,340],'module_lower':[510,320,670,390],
                                     'gripper':[500,335,690,448],'socket':[580,200,675,265]},
                assignment={k:v['split'] for k,v in clips.items()},episodes=counts,
                frames=dict(Counter(r['split'] for r in records)),records=records,
                baseline=str(adaptation.BASE),baseline_sha256=file_digest(adaptation.BASE),
                serialized_sha256=file_digest(adaptation.SERIALIZED),calibration=calibration,
                fx=calibration['calibration']['/camera/camera/infra1/camera_info']['p'][0],
                baseline_m=calibration['baseline_m'],
                validation_policy='whole capture clips; test metrics loaded only after validation model selection',
                original_30fps_bags_preserved=True,robot_publishers=0,policy_training=False)
    adaptation.configure_geometry(result)
    atomic_json(target/'dataset.json',result)
    protected=[adaptation.BASE,adaptation.SERIALIZED,
        adaptation.ROOT/'local/rl_training/insertion_bc_20261028_01/actor.pt',
        adaptation.ROOT/'local/rl_training/insertion_rl_20261028_01/actor.pt',
        adaptation.ROOT/'local/rl_training/insertion_rl_20261028_01/learner.pt',
        adaptation.ROOT/'local/rl_training/insertion_rl_20261028_01/checkpoints/update_000038742/actor.pt',
        adaptation.ROOT/'local/rl_training/insertion_rl_20261028_01/checkpoints/update_000038742/learner.pt']
    atomic_json(output/'source_protection.json',{str(p):file_digest(p) for p in protected if p.exists()})
    atomic_json(output/'progress.json',dict(status='prepared',frames=result['frames']))
    print('PREPARED',result['frames'],flush=True)


def render(output):
    from .fast_adaptation_report import color
    directory=output/'dataset';manifest=adaptation.document(directory/'dataset.json')
    result=adaptation.document(output/'student/report.json')
    if result['status']!='complete':raise ValueError('finish model selection before opening test images')
    target=output/'comparison';target.mkdir(exist_ok=False)
    rows=[r for r in manifest['records'] if r['split']=='test']
    model=adaptation.load_fast();predictions={};times={}
    crop=tuple(manifest['crop_xywh']);x,y,w,h=crop
    for name,checkpoint in [('previous',adaptation.BASE),('adapted',output/'student/best.pt')]:
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['state_dict'],strict=True)
        predictions[name]=[];elapsed=[]
        for row in rows:
            left,right=adaptation.image_pair(directory,row,crop)
            torch.cuda.synchronize();start=time.perf_counter()
            p=adaptation.predict(model,left,right)
            torch.cuda.synchronize();elapsed.append((time.perf_counter()-start)*1000)
            predictions[name].append(p)
        times[name]=dict(median_ms=float(np.median(elapsed[3:])),p95_ms=float(np.percentile(elapsed[3:],95)),
                         scope='loaded native ROI -> upload -> single pass -> download; no camera/LR check/policy')
    regions=manifest['region_metrics_xyxy'];accum={};per_frame=[];panels=[];video=[]
    for i,row in enumerate(rows):
        left,right=adaptation.image_pair(directory,row,crop)
        with np.load(directory/'labels'/f"{row['id']:05d}.npz") as a:
            teacher=a['disparity_px'][y:y+h,x:x+w];lr_valid=a['valid_mask'][y:y+h,x:x+w]
        xx=np.indices(teacher.shape)[1]
        valid=lr_valid&(teacher>0)&(teacher<128)&(xx-teacher>=0)&np.isfinite(teacher)
        gradient=np.maximum(abs(np.diff(teacher,axis=0,prepend=teacher[:1])),abs(np.diff(teacher,axis=1,prepend=teacher[:,:1])))
        edges=cv2.dilate((gradient>1).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        metrics={}
        for name,(a,b,c,d) in regions.items():
            region=np.zeros(teacher.shape,bool);region[b-y:d-y,a-x:c-x]=True
            selections={'accepted':region&valid,'edges':region&valid&edges,
                        'excluded_raw_diagnostic':region&~valid&np.isfinite(teacher)&(teacher>0)}
            metrics[name]={'teacher_valid_fraction':float(valid[region].mean())}
            for mode,mask in selections.items():
                n=int(mask.sum())
                if not n:continue
                sums=[float(abs(predictions[k][i]-teacher)[mask].sum()) for k in ('previous','adapted')]
                total=accum.setdefault(name,{}).setdefault(mode,[0.,0.,0])
                total[0]+=sums[0];total[1]+=sums[1];total[2]+=n
                metrics[name][mode]=dict(previous_mae_px=sums[0]/n,adapted_mae_px=sums[1]/n,pixels=n)
        per_frame.append(dict(id=row['id'],stamp=row['stamp'],episode=row['episode'],regions=metrics))
        header=np.full((52,4*w,3),24,np.uint8)
        for j,label in enumerate(('Left IR','Full native teacher','Previous Fast ROI','Adapted Fast ROI')):
            cv2.putText(header,label,(j*w+8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1)
        cv2.putText(header,f"held-out {row['episode']} | {row['stamp']} | raw above, same teacher mask below",(8,46),cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1)
        raw=np.concatenate((cv2.cvtColor(left,cv2.COLOR_GRAY2BGR),color(teacher),
                            color(predictions['previous'][i]),color(predictions['adapted'][i])),axis=1)
        masked=np.concatenate((cv2.cvtColor(left,cv2.COLOR_GRAY2BGR),color(teacher,valid),
                               color(predictions['previous'][i],valid),color(predictions['adapted'][i],valid)),axis=1)
        panels.append(np.concatenate((header,raw,masked),axis=0));video.append(np.concatenate((header,masked),axis=0))
    summary={name:{mode:dict(previous_mae_px=a/n,adapted_mae_px=b/n,pixels=n)
                        for mode,(a,b,n) in modes.items()} for name,modes in accum.items()}
    atomic_json(target/'region_diagnostics.json',dict(regions=summary,region_boxes=regions,
        excluded_warning='raw teacher output in excluded areas is not trusted supervision or physical ground truth',
        fixed_rectangles_include_background=True,frames=per_frame))
    worsened={name:[mode for mode in ('accepted','edges') if mode in values and
                    values[mode]['adapted_mae_px']>values[mode]['previous_mae_px']]
              for name,values in summary.items()}
    atomic_json(target/'local_change_summary.json',dict(
        accepted_or_edges_worsened={k:v for k,v in worsened.items() if v},
        excluded_raw_diagnostic_worsened={name:values['excluded_raw_diagnostic']
            for name,values in summary.items() if 'excluded_raw_diagnostic' in values and
            values['excluded_raw_diagnostic']['adapted_mae_px']>values['excluded_raw_diagnostic']['previous_mae_px']},
        worsened_frame_fractions={name:float(np.mean([
            v['regions'][name]['accepted']['adapted_mae_px']>v['regions'][name]['accepted']['previous_mae_px']
            for v in per_frame])) for name in regions},
        test_not_used_to_change_training_or_checkpoint=True,default_backend_checkpoint_changed=False))
    atomic_json(target/'latency.json',times)
    for j,i in enumerate(np.linspace(0,len(rows)-1,6).round().astype(int)):
        cv2.imwrite(str(target/f'heldout_{j+1:02d}.jpg'),panels[i])
    cv2.imwrite(str(target/'comparison.jpg'),panels[len(rows)//2])
    # Diagnostic calibrated point clouds from the same held-out frame and pixels.
    mid=len(rows)//2;left,_=adaptation.image_pair(directory,rows[mid],crop)
    with np.load(directory/'labels'/f"{rows[mid]['id']:05d}.npz") as a:
        teacher=a['disparity_px'][y:y+h,x:x+w];common=a['valid_mask'][y:y+h,x:x+w].copy()
    calibration=manifest['calibration']['calibration'];pl=np.asarray(calibration['/camera/camera/infra1/camera_info']['p']).reshape(3,4)
    pr=np.asarray(calibration['/camera/camera/infra2/camera_info']['p']).reshape(3,4)
    fb=pl[0,3]-pr[0,3];offset=pl[0,2]-pr[0,2];yy,xx=np.indices(teacher.shape)
    arrays=[teacher,predictions['previous'][mid],predictions['adapted'][mid]];depths=[]
    for d in arrays:
        good=np.isfinite(d)&(d>offset)&(xx-d>=0);depth=np.zeros_like(d)
        np.divide(fb,d-offset,out=depth,where=good);common&=good&(depth>=.15)&(depth<=3.)
        depths.append(depth)
    sys.path.insert(0,str(adaptation.IMPORT/'scripts'))
    from stereo_ir_pointcloud import viewer
    for name,depth in zip(('teacher','previous','adapted'),depths):
        points=np.stack(((xx+x-pl[0,2])/pl[0,0]*depth,(yy+y-pl[1,2])/pl[1,1]*depth,depth),axis=-1)[common].astype(np.float32)
        path=target/f'cloud_{name}.html';viewer(path,points,left[common])
        path.write_text(path.read_text().replace('红外双目 → OpenCV SGBM → 点云（未读取设备深度）',
            f'{name}: native Fast comparison; calibrated common-pixel cloud; not independent ground truth'))
    # Fixed 5fps playback grid repeats the sampled frames using source time.
    import subprocess
    from imageio_ffmpeg import get_ffmpeg_exe
    height,width=video[0].shape[:2];temporary=target/'comparison_tmp.mp4'
    writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),5,(width,height))
    if not writer.isOpened():raise RuntimeError('video encoder unavailable')
    stamps=np.array([r['stamp'] for r in rows],np.int64)
    try:
        for stamp in range(int(stamps[0]),int(stamps[-1])+1,200_000_000):
            index=max(0,int(np.searchsorted(stamps,stamp,side='right'))-1);writer.write(video[index])
    finally:writer.release()
    subprocess.run([get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-i',str(temporary),
        '-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target/'comparison.mp4')],check=True)
    temporary.unlink()
    capture=cv2.VideoCapture(str(target/'comparison.mp4'))
    video_info=dict(opened=capture.isOpened(),frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        fps=capture.get(cv2.CAP_PROP_FPS),width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    video_info['first_frame_decodable']=capture.read()[0];capture.release()
    if not video_info['opened'] or not video_info['first_frame_decodable'] or video_info['frames']<1:
        raise RuntimeError('rendered video could not be decoded')
    atomic_json(target/'video_verification.json',video_info)
    protected=adaptation.document(output/'source_protection.json')
    verified={p:file_digest(Path(p))==digest for p,digest in protected.items()}
    if not all(verified.values()):raise ValueError('protected source changed')
    atomic_json(target/'source_protection_verification.json',verified)
    table=''
    for name,values in summary.items():
        a=values['accepted'];edge=values.get('edges',{})
        coverage=np.mean([v['regions'][name]['teacher_valid_fraction'] for v in per_frame])
        table+=f'<tr><td>{name}</td><td>{a["previous_mae_px"]:.4f}</td><td>{a["adapted_mae_px"]:.4f}</td><td>{edge.get("previous_mae_px",0):.4f} → {edge.get("adapted_mae_px",0):.4f}</td><td>{coverage:.1%}</td></tr>'
    page=f'''<meta charset="utf-8"><title>原生1280 Fast微调对照</title>
<style>body{{max-width:1540px;margin:24px auto;padding:0 20px;font:16px sans-serif;line-height:1.7;background:#171b21;color:#eee}}img,video{{max-width:100%}}td,th{{padding:8px;border:1px solid #666}}table{{border-collapse:collapse}}a{{color:#7cc4ff}}</style>
<h1>原生1280×720：Fast微调前后</h1>
<p>每秒抽一对，训练{manifest['frames']['train']}、验证{manifest['frames']['validation']}、测试{manifest['frames']['test']}对；整段8/1/1划分。原30fps录包保留。局部窗口384×320，原生像素不缩放。</p>
<p>从Previous Fast继续训练三轮，选中第{result['best_epoch']}轮。测试段在选模后才用于指标。以下为对FoundationStereo教师的差异，教师不是物理真值；矩形诊断区域含背景和遮挡，不是物体分割。</p>
<table><tr><th>诊断区域</th><th>旧Fast MAE/px</th><th>新Fast MAE/px</th><th>教师边缘 旧→新/px</th><th>教师有效覆盖</th></tr>{table}</table>
<p>上排原始输出；下排三者用相同教师有效掩码。被教师掩码排除的区域另记于<a href="region_diagnostics.json">局部与边界诊断</a>，不能把这些区域当作已验证准确。</p>
<img src="comparison.jpg"><video controls preload="metadata" poster="comparison.jpg" src="comparison.mp4"></video>
<p>同一帧、共同有效像素点云：<a href="cloud_teacher.html">教师</a> · <a href="cloud_previous.html">旧Fast</a> · <a href="cloud_adapted.html">新Fast</a>。</p>
<p><a href="../student/report.json">完整训练和测试报告</a> · <a href="local_change_summary.json">局部退化检查</a> · <a href="latency.json">推理耗时</a> · <a href="source_protection_verification.json">原模型保护核对</a></p>
<p>局部平均改善不等于所有帧或边界改善；排除区域与原始教师的差异及逐帧退化比例见局部退化检查。该区教师不可靠，不能据此判断真实误差。</p>
<p>只微调视差模型，未改变机器人策略、BC/RL权重、奖励或控制参数。</p>'''
    for i in range(1,7):page+=f'<img loading="lazy" src="heldout_{i:02d}.jpg">'
    (target/'index.html').write_text(page)
    atomic_json(output/'progress.json',dict(status='complete',report=str(target/'index.html')))
    print('REPORT',target/'index.html',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','labels','train','render'))
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fps',type=float,default=1.)
    args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(2)
    if args.stage=='prepare':
        if args.source is None:parser.error('prepare requires --source')
        prepare(args.source.resolve(),args.output.resolve(),args.fps)
    elif args.stage=='render':render(args.output.resolve())
    else:getattr(adaptation,args.stage)(args.output.resolve())


if __name__=='__main__':main()
