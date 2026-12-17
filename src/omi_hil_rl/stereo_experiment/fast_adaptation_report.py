"""Same-frame visual report for the completed native-resolution experiment."""
import html
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

from omi_hil_rl.hil.exchange import atomic_json
from .fast_adaptation import (BASE, CROP, TASK, IMPORT, document, image_pair,
    load_fast, predict, task_mask, file_digest)


def color(disparity,mask=None):
    value=np.nan_to_num(disparity,nan=0,posinf=0,neginf=0)
    rgb=cv2.applyColorMap(np.uint8(np.clip((value-16)/64,0,1)*255),cv2.COLORMAP_TURBO)
    invalid=~np.isfinite(disparity)|(disparity<=0)
    if mask is not None:invalid|=~mask
    rgb[invalid]=0
    return rgb


def panel(left,d,mask,before,after,title):
    x,y,w,h=CROP
    parts=[cv2.cvtColor(left,cv2.COLOR_GRAY2BGR),
           color(d,mask),color(before,mask),color(after,mask)]
    header=np.full((60,w*4,3),24,np.uint8)
    for i,name in enumerate(('Left IR | native pixels','Teacher | same valid mask','Previous Fast | same mask','Adapted Fast | same mask')):
        cv2.putText(header,name,(i*w+8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1)
    cv2.putText(header,title,(8,49),cv2.FONT_HERSHEY_SIMPLEX,.45,(220,220,220),1)
    a,b,c,e=TASK;a-=x;c-=x;b-=y;e-=y
    zooms=[]
    for part in parts:
        zoom=part[b:e,a:c]
        zoom_width=round(230*zoom.shape[1]/zoom.shape[0])
        resized=cv2.resize(zoom,(zoom_width,230),interpolation=cv2.INTER_NEAREST)
        canvas=np.full((230,w,3),24,np.uint8)
        start=(w-zoom_width)//2;canvas[:,start:start+zoom_width]=resized
        zooms.append(canvas)
    frame=np.concatenate((header,np.concatenate(parts,axis=1),np.concatenate(zooms,axis=1)),axis=0)
    return frame


def render(out):
    directory=out/'dataset';manifest=document(directory/'dataset.json')
    result=document(out/'student/report.json');rows=[r for r in manifest['records'] if r['split']=='test']
    rows.sort(key=lambda row:(row['stamp'],row['episode']))
    target=out/'comparison';target.mkdir(exist_ok=False)
    model=load_fast();before=[];after=[];selected=torch.load(out/'student/best.pt',map_location='cpu',weights_only=False)
    latency={}
    for name,checkpoint,storage in [('previous',BASE,before),('adapted',out/'student/best.pt',after)]:
        state=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(state['state_dict'],strict=True)
        samples=[]
        for i,row in enumerate(rows):
            left,right=image_pair(directory,row,CROP)
            torch.cuda.synchronize();start=time.perf_counter();prediction=predict(model,left,right)
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            storage.append(prediction)
            if i>=3:samples.append(elapsed)
        latency[name]=dict(median_ms=float(np.median(samples)),p95_ms=float(np.percentile(samples,95)),
            scope='CPU crop already loaded -> CUDA input -> model -> CPU prediction; no camera/file I/O/render')
    atomic_json(target/'checkpoint_identity.json',dict(previous=str(BASE),previous_sha256=file_digest(BASE),
        adapted=str(out/'student/best.pt'),adapted_sha256=file_digest(out/'student/best.pt'),
        selected_epoch=selected['epoch'],both_restored_strictly=True))
    frames=[];task=task_mask(crop=CROP);per_frame=[];regions={}
    for i,row in enumerate(rows):
        left,_=image_pair(directory,row,CROP)
        with np.load(directory/'labels'/f"{row['id']:05d}.npz") as a:
            x,y,w,h=CROP;d=a['disparity_px'][y:y+h,x:x+w];mask=a['valid_mask'][y:y+h,x:x+w]
            xx=np.indices(d.shape)[1];mask=mask&(d>0)&(d<128)&(xx-d>=0)
        old_error=float(abs(before[i]-d)[mask&task].mean());new_error=float(abs(after[i]-d)[mask&task].mean())
        gradient=np.maximum(abs(np.diff(d,axis=0,prepend=d[:1])),abs(np.diff(d,axis=1,prepend=d[:,:1])))
        edges=cv2.dilate((gradient>1).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        for name,region in [('task_edges',task&edges),('task_surface',task&~edges)]:
            valid=mask&region
            previous=abs(before[i]-d)[valid];adapted=abs(after[i]-d)[valid]
            totals=regions.setdefault(name,[0.,0.,0])
            totals[0]+=float(previous.sum());totals[1]+=float(adapted.sum());totals[2]+=int(valid.sum())
        title=f"held-out {row['episode'][:8]} | source {row['stamp']} | task MAE {old_error:.3f} -> {new_error:.3f} px"
        frame=panel(left,d,mask,before[i],after[i],title)
        frames.append(frame)
        per_frame.append(dict(id=row['id'],episode=row['episode'],stamp=row['stamp'],
            previous_task_mae_px=old_error,adapted_task_mae_px=new_error))
    # Deterministic evenly spaced frames, not selected for visual improvement.
    chosen=np.linspace(0,len(rows)-1,6).round().astype(int)
    cv2.imwrite(str(target/'comparison.png'),frames[len(frames)//2])
    cv2.imwrite(str(target/'contact_sheet.jpg'),np.concatenate([frames[i] for i in chosen],axis=0))
    for j,i in enumerate(chosen):cv2.imwrite(str(target/f'heldout_{j+1:02d}.png'),frames[i])
    mid=len(rows)//2;row=rows[mid];left,_=image_pair(directory,row,CROP)
    with np.load(directory/'labels'/f"{row['id']:05d}.npz") as a:
        x,y,w,h=CROP;d=a['disparity_px'][y:y+h,x:x+w];mask=a['valid_mask'][y:y+h,x:x+w]
        mask=mask&(d>0)&(d<128)&(np.indices(d.shape)[1]-d>=0)
    def error_map(prediction):
        value=cv2.applyColorMap(np.uint8(np.clip(abs(prediction-d)/3,0,1)*255),cv2.COLORMAP_INFERNO)
        value[~mask]=0
        return value
    errors=np.concatenate((cv2.cvtColor(left,cv2.COLOR_GRAY2BGR),color(d,mask),error_map(before[mid]),error_map(after[mid])),axis=1)
    cv2.imwrite(str(target/'common_mask_errors.png'),errors)
    # Native left-IR calibrated clouds, all methods shown on the same valid pixels.
    # These are diagnostics, not object poses or independent metric validation.
    import sys
    sys.path.insert(0,str(IMPORT/'scripts'))
    from stereo_ir_pointcloud import viewer
    calibration=manifest['calibration']['calibration']
    pl=np.array(calibration['/camera/camera/infra1/camera_info']['p']).reshape(3,4)
    pr=np.array(calibration['/camera/camera/infra2/camera_info']['p']).reshape(3,4)
    fb=pl[0,3]-pr[0,3];offset=pl[0,2]-pr[0,2]
    disparity_arrays=[d,before[mid],after[mid]];depths=[];common=mask.copy()
    for disparity in disparity_arrays:
        valid=np.isfinite(disparity)&(disparity>offset)
        depth=np.zeros_like(disparity);np.divide(fb,disparity-offset,out=depth,where=valid)
        common&=valid&(depth>=.15)&(depth<=3.)&(np.indices(d.shape)[1]-disparity>=0)
        depths.append(depth)
    yy,xx=np.indices(d.shape);cloud_paths=[]
    for name,depth,disparity in zip(('teacher','previous','adapted'),depths,disparity_arrays):
        points=np.stack(((xx+CROP[0]-pl[0,2])/pl[0,0]*depth,
                         (yy+CROP[1]-pl[1,2])/pl[1,1]*depth,depth),axis=-1)[common].astype(np.float32)
        if not np.allclose(depth[common]*(disparity[common]-offset),fb,rtol=1e-5):
            raise AssertionError('metric disparity/depth conversion failed')
        path=target/f'cloud_{name}.html';viewer(path,points,left[common])
        page=path.read_text().replace('红外双目 → OpenCV SGBM → 点云（未读取设备深度）',
            f'{name}：标定反投影，三种模型共同有效像素；非独立真实精度')
        path.write_text(page);cloud_paths.append(path.name)
    atomic_json(target/'cloud_verification.json',dict(points_per_method=int(common.sum()),same_native_frame=row['stamp'],
        common_pixel_mask=True,metric_formula_verified=True,independent_accuracy_verified=False))
    # Preserve the 5fps display clock from source stamps within each episode.
    height,width=frames[0].shape[:2]
    temporary=target/'comparison_tmp.mp4'
    writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),5,(width,height))
    if not writer.isOpened():raise RuntimeError('video encoder unavailable')
    expected_video_frames=0
    try:
        for episode in sorted({r['episode'] for r in rows}):
            indices=[i for i,r in enumerate(rows) if r['episode']==episode]
            stamps=np.array([rows[i]['stamp'] for i in indices],np.int64)
            for stamp in range(int(stamps[0]),int(stamps[-1])+1,200_000_000):
                index=max(0,int(np.searchsorted(stamps,stamp,side='right'))-1)
                writer.write(frames[indices[index]])
                expected_video_frames+=1
    finally:writer.release()
    from imageio_ffmpeg import get_ffmpeg_exe
    subprocess.run([get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-i',str(temporary),
        '-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target/'comparison.mp4')],check=True)
    temporary.unlink()
    capture=cv2.VideoCapture(str(target/'comparison.mp4'))
    try:
        encoded_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(capture.get(cv2.CAP_PROP_FPS))
        if encoded_frames!=expected_video_frames or abs(fps-5)>1e-6:
            raise AssertionError('video frame count or timing changed during encoding')
    finally:capture.release()
    atomic_json(target/'video_verification.json',dict(frames=encoded_frames,fps=fps,
        width=width,height=height,source_clock='5fps from timestamps within each held-out episode',
        no_cross_episode_time_interpolation=True))
    atomic_json(target/'per_frame.json',per_frame);atomic_json(target/'latency.json',latency)
    diagnostics={name:dict(previous_mae_px=a/n,adapted_mae_px=b/n,pixels=n)
                 for name,(a,b,n) in regions.items() if n}
    diagnostics['worsened_frame_fraction']=float(np.mean([r['adapted_task_mae_px']>r['previous_task_mae_px'] for r in per_frame]))
    diagnostics['edge_definition']='teacher disparity gradient >1px, dilated 3x3, same teacher-valid task pixels; not physical ground truth'
    atomic_json(target/'edge_diagnostics.json',diagnostics)
    # Also run the selected model on full native 640x480 frames for visual scope inspection.
    full=[]
    for name,checkpoint in [('previous',BASE),('adapted',out/'student/best.pt')]:
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True)
        left,right=image_pair(directory,rows[len(rows)//2])
        full.append(predict(model,left,right))
    context=np.concatenate((cv2.cvtColor(left,cv2.COLOR_GRAY2BGR),color(full[0]),color(full[1])),axis=1)
    cv2.imwrite(str(target/'full_native640.png'),context)
    np.savez_compressed(target/'full_native640_predictions.npz',previous=full[0],adapted=full[1],
        stamp=np.int64(rows[len(rows)//2]['stamp']))
    # Old 1280x720 single snapshot: qualitative retention check, not a matched resolution experiment.
    original=IMPORT/'local/stereo_pointcloud/rgb_comparison_02/capture.npz'
    old_outputs=[]
    with np.load(original) as a:
        ox,oy,ow,oh=(448,128,384,320);old_l=a['left'][oy:oy+oh,ox:ox+ow];old_r=a['right'][oy:oy+oh,ox:ox+ow]
    for checkpoint in (BASE,out/'student/best.pt'):
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True)
        old_outputs.append(predict(model,old_l,old_r))
    cv2.imwrite(str(target/'old1280_single_snapshot.png'),np.concatenate((cv2.cvtColor(old_l,cv2.COLOR_GRAY2BGR),
        color(old_outputs[0]),color(old_outputs[1])),axis=1))
    delta=abs(old_outputs[0]-old_outputs[1]);atomic_json(target/'old_snapshot_check.json',dict(
        source=str(original),source_sha256=file_digest(original),prediction_difference_median_px=float(np.median(delta)),
        limitation='No independent old-scene teacher evaluation; different scene/profile, not resolution-only ablation'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history=document(out/'student/history.json')
    fig,ax=plt.subplots(figsize=(7,4));ax.plot([0]+[r['epoch'] for r in history],
        [result['baseline_validation']['task']['mae_px']]+[r['validation']['task']['mae_px'] for r in history],marker='o')
    ax.set(xlabel='Epoch (0 = previous Fast)',ylabel='Validation task MAE to teacher (pixels)',title='Native 640x480 adaptation')
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(target/'validation_curve.png',dpi=150);plt.close(fig)
    rows_html=''
    for name in ('roi','task'):
        a=result['baseline_test'][name];b=result['selected_test'][name]
        rows_html+=f"<tr><td>{'裁剪区域（全部）' if name=='roi' else '插口/模块关注区域'}</td><td>{a['mae_px']:.4f}</td><td>{b['mae_px']:.4f}</td><td>{100*a['bad1_fraction']:.2f}% → {100*b['bad1_fraction']:.2f}%</td></tr>"
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Fast 新分辨率微调对比</title>
<style>body{{max-width:1300px;margin:30px auto;padding:0 20px;font-family:sans-serif;line-height:1.7;color:#222}}img,video{{max-width:100%}}video{{display:block;width:100%;aspect-ratio:1536/610;background:#111}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:8px 18px}}.note{{background:#fff5d8;padding:14px}}a{{color:#1565c0}}</style>
<h1>Fast：640×480 新数据微调前后</h1>
<p>旧模型＝迁移来的 fast_finetune_01/best.pt。新模型＝从该权重继续微调，验证集选中 epoch {result['best_epoch']}。
原始640×480，双目同裁剪384×320，不放大图像。训练18回合1535帧，验证2回合134帧，最终测试2回合153帧。</p>
<p class="note">指标衡量与 FoundationStereo 教师的一致性，不是独立真实精度，也不是插入成功率。三者使用相同教师有效掩码与16–80 px色阶，近处偏红；黑色为共同不评价区域，不能据此认为这些区域的预测正确。下排放大插口/模块关注区域。测试回合未参与训练或选模。</p>
<table><tr><th>留出测试数据</th><th>旧模型 MAE / px</th><th>新模型 MAE / px</th><th>差异&gt;1 px 比例（旧→新）</th></tr>{rows_html}</table>
<p>完成3轮、{result['steps']-result['skipped_updates']}次有效优化，跳过{result['skipped_updates']}次；选中第{result['best_epoch']}轮。原模型保留，未开始BC策略训练或RL。</p>
<h2>留出回合同帧对照</h2><p>从左到右：原左IR、教师有效视差、旧Fast、新Fast。截图按时间均匀选取。</p>
<img src="comparison.png"><video controls playsinline preload="metadata" poster="comparison.png" src="comparison.mp4"></video>
<p><a href="comparison.mp4">直接打开对照视频</a></p>
<p><a href="contact_sheet.jpg">查看六帧完整对比图</a> · <a href="per_frame.json">逐帧指标</a> · <a href="../student/report.json">完整数值报告</a></p>
<h2>相同有效像素上的差异</h2><p>从左到右：原IR、教师有效视差、旧Fast对教师的绝对差、新Fast对教师的绝对差。后两图同色阶0–3 px，亮色表示差异大，黑色包括教师无效区域；不将无效区域计入误差。</p><img src="common_mask_errors.png">
<p>另存<a href="edge_diagnostics.json">教师边缘/表面区域诊断</a>，避免只看全区域平均；教师边缘不是独立物理真值。</p>
<p>同帧、共同有效像素的可旋转点云：<a href="cloud_teacher.html">教师</a> · <a href="cloud_previous.html">旧Fast</a> · <a href="cloud_adapted.html">新Fast</a>。使用当前相机标定反投影，几何外观仍不等于真实间隙精度。</p>
<h2>原生640×480全图推理</h2><p>从左到右：原左IR、旧Fast、新Fast。训练只监督了局部裁剪，图外改善不作保证；上表指标对应同裁剪评估。</p><img src="full_native640.png">
<h2>验证曲线</h2><img src="validation_curve.png">
<h2>旧1280×720静态样例检查</h2><p>从左到右：原左IR裁剪、旧Fast、新Fast。此图来自另一场景/采集时刻，仅检查原输入上的表现变化，不能据此分离分辨率影响，也不能代表旧数据集完整回归测试。</p><img src="old1280_single_snapshot.png">
<p>局部输入到CPU结果耗时（不含采集/读盘/显示）：旧模型中位{latency['previous']['median_ms']:.1f} ms，新模型{latency['adapted']['median_ms']:.1f} ms。与先前仅网络计时范围不同。</p>
<p>所有输出在独立实验目录。原策略、模型、评测不覆盖；未训练策略或几何latent。</p></html>'''
    (target/'index.html').write_text(text)
    atomic_json(out/'progress.json',dict(status='complete',report=str(target/'index.html')))
    print('REPORT',target/'index.html',flush=True)
