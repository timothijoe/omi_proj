"""Same saved high-resolution pair, native and half-resolution diagnostic.

Half-resolution is 640x360 with identical FOV, not a reproduction of the native
640x480 device profile. This single-frame probe cannot isolate that profile.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from omi_hil_rl.hil.exchange import atomic_json
from .fast_adaptation import IMPORT,TEACHER,BASE,document,file_digest,lr_mask,load_fast,predict
from .fast_adaptation_report import color

CROP_HIGH=(448,128,384,320)
TASK_HIGH=(112,47,287,242)


def source():
    path=IMPORT/'local/stereo_pointcloud/rgb_comparison_02/capture.npz'
    with np.load(path) as a:left,right=a['left'].copy(),a['right'].copy()
    return path,left,right


def teacher(root):
    output=root/'resolution_probe_01';output.mkdir(exist_ok=False)
    path,left,right=source()
    sys.path.insert(0,str(IMPORT/'scripts'))
    from run_foundation_stereo_comparison import load_model
    model,_=load_model(TEACHER);model.args.max_disp=416
    for scale in (1.,.5):
        images=[cv2.resize(a,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale!=1 else a for a in (left,right)]
        d=predict(model,*images,teacher=True)
        dr=predict(model,images[1][:,::-1],images[0][:,::-1],teacher=True)[:,::-1].copy()
        mask,_=lr_mask(d,dr,threshold=scale)
        # Identical 1-original-high-pixel tolerance across scales.
        np.savez_compressed(output/('native.npz' if scale==1 else 'half.npz'),teacher=d,mask=mask,left=images[0],right=images[1])
    atomic_json(output/'source.json',dict(source=str(path),source_sha256=file_digest(path),
        shapes=[[720,1280],[360,640]],resize='INTER_AREA, exactly half, unchanged field of view',
        teacher_iters=32,teacher_max_disp=416,lr_threshold_high_pixel_equivalent=1.,
        limitations='one old static scene; half image is not native 640x480 capture profile'))


def students(root):
    output=root/'resolution_probe_01';model=load_fast();results={};arrays={}
    for mode,scale in (('native',1.),('half',.5)):
        with np.load(output/(mode+'.npz')) as a:values={k:a[k].copy() for k in a.files}
        x,y,w,h=[round(a*scale) for a in CROP_HIGH]
        l,r=[values[k][y:y+h,x:x+w] for k in ('left','right')]
        predictions=[]
        for checkpoint in (BASE,root/'student/best.pt'):
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True)
            predictions.append(predict(model,l,r))
        d=values['teacher'][y:y+h,x:x+w];mask=values['mask'][y:y+h,x:x+w]
        mask&=(d>0)&(d<128*scale)&(np.indices(d.shape)[1]-d>=0)
        up=lambda a,method=cv2.INTER_LINEAR:cv2.resize(a,(384,320),interpolation=method)
        d_high=up(d/scale);mask_high=up(mask.astype(np.uint8),cv2.INTER_NEAREST).astype(bool)
        arrays[mode]=dict(left=up(l,cv2.INTER_NEAREST),teacher=d_high,mask=mask_high,
            previous=up(predictions[0]/scale),adapted=up(predictions[1]/scale))
        results[mode]={}
        for name,p in zip(('previous','adapted'),predictions):
            yy,xx=np.indices(d.shape);a,b,c,e=[a*scale for a in TASK_HIGH]
            valid=mask&(xx>=a)&(xx<c)&(yy>=b)&(yy<e)
            err=abs(p-d)[valid]/scale
            results[mode][name]=dict(task_mae_high_pixel_equivalent=float(err.mean()),pixels=int(valid.sum()))
    common=arrays['native']['mask']&arrays['half']['mask']
    yy,xx=np.indices(common.shape);a,b,c,e=TASK_HIGH;common&=(xx>=a)&(xx<c)&(yy>=b)&(yy<e)
    results['common_task_pixels']=int(common.sum())
    for mode in ('native','half'):
        results[mode]['same_common_pixels']={key:float(abs(arrays[mode][key]-arrays[mode]['teacher'])[common].mean())
                                             for key in ('previous','adapted')}
    results['teacher_native_vs_half_common_mae_high_px']=float(abs(arrays['native']['teacher']-arrays['half']['teacher'])[common].mean())
    images=[]
    for mode in ('native','half'):
        a=arrays[mode];header=np.full((45,1536,3),24,np.uint8)
        title=('Native 1280x720' if mode=='native' else 'Same image downsampled to 640x360 | disparity x2 for display')
        cv2.putText(header,title,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1)
        for i,title in enumerate(('Left IR','Full teacher','Previous Fast','Adapted Fast')):
            cv2.putText(header,title,(i*384+8,39),cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1)
        image=np.concatenate((cv2.cvtColor(a['left'],cv2.COLOR_GRAY2BGR),*[color(a[k]) for k in ('teacher','previous','adapted')]),1)
        images.append(np.concatenate((header,image)))
    cv2.imwrite(str(output/'same_frame_resolution.png'),np.concatenate(images))
    results['limitations']=['one static old-scene sample; not a dataset-wide conclusion',
        '640x360 is synthetic, not native 640x480; actual profiles and scene differ',
        'teacher is also affected by downsampling; no independent ground truth',
        'all metrics expressed in original high-resolution pixel units',
        'no training or checkpoint selection based on this post-hoc diagnostic']
    atomic_json(output/'results.json',results)
    (output/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>同原图分辨率初查</title>
<style>body{max-width:1500px;margin:30px auto;padding:0 15px;font-family:sans-serif;line-height:1.7}img{max-width:100%}</style>
<h1>固定同一原图，原生分辨率与降采样初查</h1><p>上排1280×720，下排同图缩小为640×360，物理视野不变；局部裁剪对应同一画面区域。
下排视差乘2后显示，统一为原高分辨率像素尺度，不把数值自然变小当改善。</p>
<p>这不等于重新采集原生640×480，只有一张旧场景图。教师本身也受降采样影响；此检查不能确证当前问题由分辨率单独造成。</p>
<img src="same_frame_resolution.png"><p><a href="results.json">同有效像素的数值结果与限制</a>。</p></html>''')
    print(results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('teacher','students'))
    parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);globals()[args.stage](args.run.resolve())
