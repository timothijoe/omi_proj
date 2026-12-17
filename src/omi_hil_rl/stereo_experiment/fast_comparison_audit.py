"""Audit raw versus common-mask displays without changing models or old reports."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from omi_hil_rl.hil.exchange import atomic_json
from .fast_adaptation import (BASE,CROP,TASK,document,file_digest,image_pair,load_fast,predict,task_mask)
from .fast_adaptation_report import color


def display(left,teacher,mask,previous,adapted,mode,title):
    if mode not in ('raw','common'):raise ValueError('explicit display mode required')
    applied=mask if mode=='common' else None
    images=[cv2.cvtColor(left,cv2.COLOR_GRAY2BGR),
            *[color(d,applied) for d in (teacher,previous,adapted)]]
    w,h=CROP[2:];header=np.full((58,4*w,3),24,np.uint8)
    for i,name in enumerate(('Left IR',f'Teacher | {mode}',f'Previous Fast | {mode}',f'Adapted Fast | {mode}')):
        cv2.putText(header,name,(i*w+6,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1)
    cv2.putText(header,title,(6,48),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1)
    a,b,c,d=TASK;a-=CROP[0];c-=CROP[0];b-=CROP[1];d-=CROP[1]
    zooms=[]
    for image in images:
        crop=image[b:d,a:c];width=round(230*crop.shape[1]/crop.shape[0])
        canvas=np.full((230,w,3),24,np.uint8);start=(w-width)//2
        canvas[:,start:start+width]=cv2.resize(crop,(width,230),interpolation=cv2.INTER_NEAREST)
        zooms.append(canvas)
    return np.concatenate((header,np.concatenate(images,1),np.concatenate(zooms,1)))


def audit(root,output):
    output.mkdir(exist_ok=False)
    directory=root/'dataset';manifest=document(directory/'dataset.json')
    rows=sorted((r for r in manifest['records'] if r['split']=='test'),key=lambda r:r['stamp'])
    protected={str(path):file_digest(path) for path in (BASE,root/'student/best.pt',root/'student/report.json')}
    model=load_fast();predictions=[]
    for checkpoint in (BASE,root/'student/best.pt'):
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True)
        arrays=[]
        for row in rows:
            arrays.append(predict(model,*image_pair(directory,row,CROP)))
        predictions.append(arrays)
    chosen=set(np.linspace(0,len(rows)-1,6).round().astype(int).tolist()+[len(rows)//2])
    errors={};counts={};task=task_mask(crop=CROP);frame_files=[]
    for i,row in enumerate(rows):
        x,y,w,h=CROP
        with np.load(directory/'labels'/f"{row['id']:05d}.npz") as a:
            teacher=a['disparity_px'][y:y+h,x:x+w].copy();mask=a['valid_mask'][y:y+h,x:x+w].copy()
        native_valid=mask.copy();mask&=(teacher>0)&(teacher<128)&(np.indices(teacher.shape)[1]-teacher>=0)
        gradient=np.maximum(abs(np.diff(teacher,axis=0,prepend=teacher[:1])),abs(np.diff(teacher,axis=1,prepend=teacher[:,:1])))
        edges=cv2.dilate((gradient>1).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        regions={'task':task,'teacher_edges_in_task':task&edges,'whole_crop':np.ones_like(mask)}
        for name,region in regions.items():
            count=counts.setdefault(name,dict(total=0,accepted=0,rejected=0))
            count['total']+=int(region.sum());count['accepted']+=int((region&mask).sum());count['rejected']+=int((region&~mask).sum())
            for state,select in [('accepted',region&mask),('excluded_raw_teacher_diagnostic',region&~mask&(teacher>0)&np.isfinite(teacher))]:
                for method,prediction in zip(('previous','adapted'),(p[i] for p in predictions)):
                    key=f'{name}/{state}/{method}'
                    errors.setdefault(key,[]).append(abs(prediction-teacher)[select])
        if i in chosen:
            left,_=image_pair(directory,row,CROP)
            title=f"held-out {row['episode'][:8]} | {row['stamp']} | identical 16-80px color scale"
            raw=display(left,teacher,mask,predictions[0][i],predictions[1][i],'raw',title)
            common=display(left,teacher,mask,predictions[0][i],predictions[1][i],'common',title)
            prefix='representative' if i==len(rows)//2 else f'frame_{i:03d}'
            cv2.imwrite(str(output/(prefix+'_raw.png')),raw)
            cv2.imwrite(str(output/(prefix+'_common.png')),common)
            np.savez_compressed(output/(prefix+'_arrays.npz'),teacher=teacher,teacher_lr_mask=native_valid,
                scoring_mask=mask,previous=predictions[0][i],adapted=predictions[1][i],stamp=np.int64(row['stamp']))
            if prefix!='representative':frame_files.append(prefix)
    statistics={}
    for key,arrays in errors.items():
        v=np.concatenate(arrays)
        statistics[key]=dict(pixels=len(v),mae_px=float(v.mean()),p50_px=float(np.median(v)),
            p95_px=float(np.percentile(v,95)),p99_px=float(np.percentile(v,99)),
            over1_fraction=float((v>1).mean()),over3_fraction=float((v>3).mean())) if len(v) else dict(pixels=0)
    for count in counts.values():count['excluded_fraction']=count['rejected']/count['total']
    report=dict(test_frames=len(rows),display_problem='legacy teacher was LR masked while Fast outputs were unmasked',
        masks=counts,statistics=statistics,
        excluded_region_warning='raw teacher output in excluded regions is not trusted supervision or ground truth; discrepancies are diagnostic only',
        cause_not_identified='resolution, scene, crop/context, training distribution and teacher validity are not isolated by these comparisons',
        checkpoint_hashes=protected,models_and_original_report_unchanged=all(file_digest(Path(p))==s for p,s in protected.items()),
        no_training=True,no_robot_actions=True)
    atomic_json(output/'audit.json',report)
    gallery=''.join(f'<details><summary>固定抽帧 {prefix}</summary><p>三者原始输出</p><img src="{prefix}_raw.png"><p>三者使用相同教师掩码</p><img src="{prefix}_common.png"></details>' for prefix in frame_files)
    percent=100*counts['task']['excluded_fraction'];edge_percent=100*counts['teacher_edges_in_task']['excluded_fraction']
    (output/'index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>双目对比显示核查</title>
<style>body{{max-width:1400px;margin:30px auto;padding:0 20px;font-family:sans-serif;line-height:1.7}}img{{max-width:100%}}.note{{padding:15px;background:#fff2d5}}details{{margin:20px 0}}</style>
<h1>同帧对照：分开看原始输出和相同掩码</h1>
<p class="note">原报告把教师无效区域涂黑，但Fast列显示了全部预测，视觉比较不对称。本页保留原报告，使用相同模型和数据重新显示；没有重新训练或改变指标。</p>
<p>最终测试153帧中，关注区域有{percent:.2f}%像素未进入原误差指标；按教师视差梯度定义的关注区边缘，有{edge_percent:.2f}%未进入指标。无效区域常位于遮挡和边界，不能用有效像素平均差异说明这些区域已经做好。</p>
<h2>三者都显示原始预测</h2><p>都不套用左右一致性掩码。教师原始输出也可能出错，尤其是原来被筛掉的区域；这张图用于比较外观，不能把所有教师像素当真值。</p><img src="representative_raw.png">
<h2>三者都套用相同教师有效掩码</h2><p>黑色位置完全相同，对应原数值指标的评价范围。余下差异是真实输出差异，不能用显示问题解释掉。</p><img src="representative_common.png">
<p>列顺序：原左IR、教师、旧Fast、新Fast；统一16–80px色阶，放大保持原宽高比。教师完整原图推理，Fast局部窗口推理的上下文差别仍存在。</p>
<h2>其余固定抽帧</h2>{gallery}<p><a href="audit.json">覆盖率与误差分位数</a>。被排除区域只报告与原始教师的差异诊断，不是精度指标。</p></html>''')
    print({k:v for k,v in report.items() if k in ('masks','models_and_original_report_unchanged')},flush=True)
    write_focus(root,output)


def write_focus(root,output):
    """Read-only pixel/box inspector; semantic boxes are explicit candidates."""
    with np.load(output/'representative_arrays.npz') as a:
        values={k:a[k].copy() for k in a.files}
    manifest=document(root/'dataset/dataset.json')
    row=next(r for r in manifest['records'] if r['stamp']==int(values['stamp']))
    left,_=image_pair(root/'dataset',row,CROP)
    x,y,w,h=CROP
    with np.load(root/'comparison/full_native640_predictions.npz') as a:
        if int(a['stamp'])!=row['stamp']:raise ValueError('full/crop source frame mismatch')
        values['adapted_full']=a['adapted'][y:y+h,x:x+w].copy()
    def binary(a):return base64.b64encode(np.asarray(a,dtype='<f4').tobytes()).decode()
    def png(a):return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',a)[1].tobytes()).decode()
    names=('teacher','previous','adapted','adapted_full')
    payload=dict(width=w,height=h,offset=[x,y],fb=manifest['fx']*manifest['baseline_m'],
        arrays={name:binary(values[name]) for name in names},mask=binary(values['scoring_mask']),
        images=[png(cv2.cvtColor(left,cv2.COLOR_GRAY2BGR)),*[png(color(values[name])) for name in names[:3]]])
    boxes=[('插口正面参考框',[303,171,319,179]),('金属件上段候选框',[305,195,317,200]),
           ('金属件中段候选框',[307,203,318,213]),('夹爪侧面参考框',[294,220,301,232])]
    statistics=[]
    for label,(a,b,c,d) in boxes:
        sl=np.s_[b-y:d-y,a-x:c-x]
        statistics.append(dict(label=label,native_xyxy=[a,b,c,d],semantic_label_confirmed=False,
            teacher_valid_fraction=float(values['scoring_mask'][sl].mean()),
            median_camera_Z_mm={name:float(np.median(payload['fb']/values[name][sl])*1000) for name in names}))
    atomic_json(output/'module_focus.json',dict(frame=row,regions=statistics,
        camera_Z_not_insertion_axis_gap=True,teacher_not_independent_ground_truth=True,
        candidate_boxes_require_visual_confirmation=True,full_frame_inference_only_context_diagnostic=True))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>模块局部深度核查</title>
<style>body{max-width:1560px;margin:25px auto;padding:0 15px;font-family:sans-serif;line-height:1.7}.note{background:#fff0db;padding:15px}.views{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}canvas{width:100%;image-rendering:pixelated;cursor:crosshair}button{margin:5px;padding:8px}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}#crop{font-size:18px}label{display:block}input{width:180px}</style>
<h1>模块、夹爪与插口：同帧局部深度核查</h1>
<p class="note">这些框是人工排查候选区域，不是已确认的物体分割。请在原IR中核对，或直接在任意图上拖出你指的模块区域。
表格报告未经LR筛选的原始预测中位相机Z，以及教师有效像素比例。教师不是独立真值；相机Z不是插入轴间隙。</p>
<p>四列依次是原IR、教师原始预测、旧Fast、新Fast。点击或拖动可在四图中联动选框；放大仅改变显示，不重新推理。</p>
<label>显示放大 <input id="zoom" type="range" min="1" max="4" step="1" value="1"></label>
<div style="overflow:auto"><div class="views" id="views"><canvas width="384" height="320"></canvas><canvas width="384" height="320"></canvas><canvas width="384" height="320"></canvas><canvas width="384" height="320"></canvas></div></div>
<div id="buttons"></div><p id="crop"></p><table><thead><tr><th>预测来源</th><th>中位相机Z / mm</th><th>同框对教师绝对差均值 / px（只计教师有效像素）</th></tr></thead><tbody id="result"></tbody></table>
<p>“新Fast全图”是同一权重在完整640×480上的推理，只用于观察上下文影响；它没有参与原选模或替代原指标。框内可能混入背景或不同表面，请据原IR缩小区域。</p>
<h2>数值为何不能替代局部检查</h2><p>原关注区85×115像素同时包含模块、夹爪、插口和周围表面。细长结构只占其中一小部分，局部明显错误可能被平均值掩盖。LR有效区平均改善也不能证明被筛除的边界已经正确。</p>
<p><a href="index.html">返回统一显示的对比</a> · <a href="module_focus.json">固定候选框数值</a></p>
<script>const P=PAYLOAD,boxes=BOXES;
function decode(s){const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return new Float32Array(a.buffer)}
const arrays=Object.fromEntries(Object.entries(P.arrays).map(([k,v])=>[k,decode(v)])),mask=decode(P.mask),canvases=[...document.querySelectorAll('canvas')],images=P.images.map(src=>{const im=new Image();im.src=src;return im});
let rectangle=[305,195,317,200],start=null;
const median=a=>{a.sort((a,b)=>a-b);const n=a.length;return n?(a[(n-1)>>1]+a[n>>1])/2:NaN};
function redraw(){canvases.forEach((c,i)=>{const t=c.getContext('2d');t.drawImage(images[i],0,0);t.strokeStyle='#ff3030';t.lineWidth=1;t.strokeRect(rectangle[0]-P.offset[0]+.5,rectangle[1]-P.offset[1]+.5,rectangle[2]-rectangle[0],rectangle[3]-rectangle[1])});}
function update(){const [a,b,c,d]=rectangle,indices=[];for(let y=b;y<d;y++)for(let x=a;x<c;x++)indices.push((y-P.offset[1])*P.width+x-P.offset[0]);
 const accepted=indices.filter(i=>mask[i]>0),fraction=100*accepted.length/indices.length;
 document.getElementById('crop').textContent=`原图坐标 [${rectangle.join(', ')}]；${indices.length}像素；教师有效率 ${fraction.toFixed(1)}%`;
 const names={teacher:'教师（参考，非真值）',previous:'旧Fast（局部）',adapted:'新Fast（局部）',adapted_full:'新Fast全图（上下文诊断）'};
 document.getElementById('result').innerHTML=Object.entries(arrays).map(([key,arr])=>{const z=indices.map(i=>1000*P.fb/arr[i]).filter(v=>Number.isFinite(v)&&v>0),e=accepted.map(i=>Math.abs(arr[i]-arrays.teacher[i]));return `<tr><td>${names[key]}</td><td>${median(z).toFixed(1)}</td><td>${e.length?(e.reduce((a,b)=>a+b,0)/e.length).toFixed(3):'无有效像素'}</td></tr>`}).join('');redraw();}
function position(c,e){const r=c.getBoundingClientRect();return [Math.max(0,Math.min(P.width-1,Math.floor((e.clientX-r.left)/r.width*P.width)))+P.offset[0],Math.max(0,Math.min(P.height-1,Math.floor((e.clientY-r.top)/r.height*P.height)))+P.offset[1]]}
canvases.forEach(c=>{c.onpointerdown=e=>{start=position(c,e);c.setPointerCapture(e.pointerId)};c.onpointerup=e=>{if(!start)return;const q=position(c,e);rectangle=[Math.min(start[0],q[0]),Math.min(start[1],q[1]),Math.max(start[0],q[0])+1,Math.max(start[1],q[1])+1];start=null;update()}});
boxes.forEach(([name,box])=>{const b=document.createElement('button');b.textContent=name;b.onclick=()=>{rectangle=box.slice();update()};document.getElementById('buttons').append(b)});
document.getElementById('zoom').oninput=e=>{document.getElementById('views').style.width=(Number(e.target.value)*100)+'%';redraw()};
Promise.all(images.map(im=>im.decode())).then(update);
</script></html>'''
    page=page.replace('PAYLOAD',json.dumps(payload)).replace('BOXES',json.dumps(boxes,ensure_ascii=False))
    (output/'module_focus.html').write_text(page)
    index=output/'index.html';text=index.read_text();marker='<h2>三者都显示原始预测</h2>'
    text=text.replace(marker,'<p><a href="module_focus.html">模块局部深度核查：可拖框读取教师、旧Fast、新Fast的深度</a></p>'+marker)
    index.write_text(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(2)
    audit(args.run.resolve(),args.output.resolve())
