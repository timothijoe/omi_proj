"""Offline adaptation of the migrated Fast model to recorded native 640x480 IR.

Each command runs one model family in its own process. No live camera or robot
objects are created. Source bags and migrated weights remain read-only.
"""
import os
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
os.environ.setdefault('XFORMERS_DISABLED', '1')
import argparse
from collections import defaultdict, Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from omi_hil_rl.hil.exchange import atomic_json, atomic_torch
from omi_hil_rl.hil.stereo_recording import file_digest

ROOT = Path(__file__).resolve().parents[3]
IMPORT = ROOT/'local/stereo_import_20261026/omi_handoff'
CAPTURE = ROOT/'local/rl_episodes/insertion_20261028_01/stereo_recordings/20261028_101140_0374f9d9'
BASE = IMPORT/'local/stereo_student/fast_finetune_01/best.pt'
SERIALIZED = IMPORT/'local/pretrained/fast_foundation_stereo_23_36_37/model_best_bp2_serialize.pth'
TEACHER = IMPORT/'local/pretrained/foundation_stereo_large'
# Native new-camera pixels: same crop in both eyes, no image rescaling.
CROP = (128, 96, 384, 320)
TASK = (270, 140, 355, 255)  # left IR xyxy; fixed before generating labels
SHAPE = (480, 640)


def document(path):
    return json.loads(Path(path).read_text())


def configure_geometry(manifest):
    """Use explicit native pixels from a prepared dataset, including native1280."""
    global CROP, TASK, SHAPE
    shape=tuple(manifest['shape']);crop=tuple(manifest['crop_xywh']);task=tuple(manifest['task_xyxy'])
    if shape not in ((480,640),(720,1280)) or manifest['resize'] is not False:
        raise ValueError('unsupported native geometry or image resize')
    x,y,w,h=crop;a,b,c,d=task
    if not (0<=x<=a<c<=x+w<=shape[1] and 0<=y<=b<d<=y+h<=shape[0]):
        raise ValueError('task must fit inside the native stereo crop')
    CROP,TASK,SHAPE=crop,task,shape


def task_mask(shape=None, crop=None):
    shape=SHAPE if shape is None else shape
    y, x = np.indices(shape)
    a, b, c, d = TASK
    value = (x >= a) & (x < c) & (y >= b) & (y < d)
    if crop:
        a, b, c, d = crop
        value = value[b:b+d, a:a+c]
    return value


def lr_mask(left, right, threshold=1.):
    y, x = np.indices(left.shape, dtype=np.float32)
    position = x-left
    sampled = cv2.remap(right, position, y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    residual = abs(left-sampled)
    valid = (np.isfinite(left) & (left > 0) & (position >= 0) &
             (position <= left.shape[1]-1) & np.isfinite(sampled) & (sampled > 0))
    return valid & (residual <= threshold), residual


def split_episodes(episodes, bc_index):
    bc_train = {e['source_episode'] for e in bc_index['episodes'] if e['split'] == 'training'}
    bc_val = sorted({e['source_episode'] for e in bc_index['episodes'] if e['split'] == 'validation'})
    if len(bc_val) != 2 or not set(bc_val+list(bc_train)) <= set(episodes):
        raise ValueError('expected original BC split and recorded episodes')
    additional = sorted(set(episodes)-bc_train-set(bc_val))
    random.Random(42).shuffle(additional)
    if len(additional) < 2:
        raise ValueError('need additional holdout originals')
    assignment = {name: 'train' for name in episodes}
    assignment[bc_val[0]] = assignment[additional[0]] = 'validation'
    assignment[bc_val[1]] = assignment[additional[1]] = 'test'
    return assignment


def prepare(out, fps=5.):
    from omi_hil_rl.hil.stereo_recording import read_pair
    target = out/'dataset'
    target.mkdir(exist_ok=False)
    (target/'images').mkdir()
    entries = [json.loads(line) for line in (CAPTURE/'action_windows.jsonl').read_text().splitlines()]
    episodes = defaultdict(list)
    for entry in entries:
        stamp = entry['stereo_history_header_ns'][-1]
        if stamp is not None:
            episodes[entry['episode']].append(stamp)
    bc_index = document(ROOT/'local/rl_training/insertion_bc_20261028_01/dataset.json')
    assignment = split_episodes(episodes, bc_index)
    selected = []
    for episode in sorted(episodes):
        last = None
        for stamp in sorted(set(episodes[episode])):
            if last is None or stamp-last >= round(1e9/fps):
                selected.append(dict(episode=episode,stamp=stamp,split=assignment[episode]))
                last = stamp
    if len({r['stamp'] for r in selected}) != len(selected):
        raise ValueError('stereo frame shared between originals')
    rows = []
    for i, row in enumerate(selected):
        left, right = read_pair(CAPTURE, row['stamp'])
        if left.shape != (480,640) or right.shape != left.shape:
            raise ValueError('unexpected native camera resolution')
        path = target/'images'/f'{i:05d}.npz'
        np.savez_compressed(path, left=left, right=right, stamp=np.int64(row['stamp']))
        rows.append(dict(row,id=i,image=str(path.relative_to(target)),image_sha256=file_digest(path)))
        if i % 100 == 0:
            print('EXTRACT', i+1, len(selected), flush=True)
    calibration = document(CAPTURE/'calibration.json')
    profile = calibration['calibration']['/camera/camera/infra1/camera_info']
    result = dict(schema='omi-fast-native640-adaptation-v1',complete=True,
        capture=str(CAPTURE),fps_max=fps,sampling='current action-linked source header; spacing at least 1/fps within each original',
        crop_xywh=CROP,task_xyxy=TASK,resize=False,shape=[480,640],assignment=assignment,
        frames=dict(Counter(row['split'] for row in rows)),
        episodes=dict(Counter(assignment.values())),records=rows,
        baseline=str(BASE),baseline_sha256=file_digest(BASE),serialized_sha256=file_digest(SERIALIZED),
        calibration=calibration,fx=profile['p'][0],baseline_m=calibration['baseline_m'],
        source_windows_sha256=file_digest(CAPTURE/'action_windows.jsonl'),
        validation_policy='original BC validation episodes excluded from all adaptation training; whole originals disjoint',
        additional_data='failed collection episodes allowed; diagnostic probes and archived static sample excluded from training')
    atomic_json(target/'dataset.json',result)
    print({k:result[k] for k in ('frames','episodes')},flush=True)


def load_fast(checkpoint=BASE):
    repo=IMPORT/'local/vendor/Fast-FoundationStereo'
    existing=sys.modules.get('core.foundation_stereo')
    if existing and not str(existing.__file__).startswith(str(repo)):
        raise RuntimeError('teacher and student require separate processes')
    sys.path.insert(0,str(repo))
    import core.foundation_stereo  # register trusted original serialized classes
    model=torch.load(SERIALIZED,map_location='cpu',weights_only=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(state['state_dict'],strict=True)
    model.args.max_disp=128;model.args.valid_iters=8
    return model.cuda().eval()


def image_pair(directory,row,crop=None):
    path=directory/row['image']
    if file_digest(path)!=row['image_sha256']:
        raise ValueError('input content changed')
    with np.load(path) as a:
        if int(a['stamp'])!=row['stamp']:
            raise ValueError('input frame identity changed')
        left,right=a['left'].copy(),a['right'].copy()
    if crop:
        x,y,w,h=crop;left=left[y:y+h,x:x+w];right=right[y:y+h,x:x+w]
    return left,right


def tensors(left,right):
    return [torch.as_tensor(np.ascontiguousarray(a),device='cuda').float()[:,None].repeat(1,3,1,1)
            for a in (left,right)]


@torch.inference_mode()
def predict(model,left,right,teacher=False):
    from core.utils.utils import InputPadder
    a,b=tensors(left[None],right[None]);pad=InputPadder(a.shape,divis_by=32,force_square=False)
    a,b=pad.pad(a,b)
    with torch.autocast('cuda',dtype=torch.float16):
        if teacher:
            p=model.run_hierachical(a,b,iters=32,test_mode=True,small_ratio=.5)
        else:
            p=model(a,b,iters=8,test_mode=True,optimize_build_volume='pytorch1')
    p=pad.unpad(p.float())[0,0].cpu().numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError('nonfinite model output')
    return p


def labels(out):
    directory=out/'dataset';manifest=document(directory/'dataset.json')
    configure_geometry(manifest)
    target=directory/'labels';target.mkdir(exist_ok=True)
    # Source migration loader strictly loads the complete teacher; no pretrained downloads.
    sys.path.insert(0,str(IMPORT/'scripts'))
    from run_foundation_stereo_comparison import load_model
    model,_=load_model(TEACHER);model.args.max_disp=416
    provenance=dict(teacher='FoundationStereo ViT-Large full hierarchical, FP16,32iters,416maxdisp',
        weights_sha256=file_digest(TEACHER/'model_best_bp2.pth'),
        dataset_sha256=file_digest(directory/'dataset.json'),lr_threshold_px=1.,
        torch=torch.__version__,code_sha256=file_digest(Path(__file__)))
    provenance_path=directory/'teacher_provenance.json'
    if provenance_path.exists() and document(provenance_path)!=provenance:
        raise ValueError('teacher provenance changed; use a new experiment')
    atomic_json(provenance_path,provenance)
    started=time.monotonic();coverage=[];hashes={}
    for i,row in enumerate(manifest['records']):
        path=target/f"{row['id']:05d}.npz"
        if not path.exists():
            left,right=image_pair(directory,row)
            d=predict(model,left,right,True)
            dr=predict(model,right[:,::-1],left[:,::-1],True)[:,::-1].copy()
            valid,residual=lr_mask(d,dr)
            with path.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream,disparity_px=d.astype(np.float32),valid_mask=valid,
                    lr_residual_px=residual.astype(np.float32),stamp=np.int64(row['stamp']))
            path.with_suffix('.tmp').replace(path)
        with np.load(path) as a:
            d,mask,residual=a['disparity_px'],a['valid_mask'],a['lr_residual_px']
            if (int(a['stamp'])!=row['stamp'] or d.shape!=SHAPE or mask.dtype!=bool
                or not np.isfinite(d[mask]).all() or not (d[mask]>0).all()
                or not (residual[mask]<=1).all()):
                raise ValueError('invalid teacher label')
            coverage.append(float(mask[task_mask()].mean()))
        hashes[path.name]=file_digest(path)
        if i%10==0 or i==len(manifest['records'])-1:
            progress=dict(status='labeling',completed=i+1,total=len(manifest['records']),
                          elapsed_s=time.monotonic()-started)
            atomic_json(out/'progress.json',progress);print(progress,flush=True)
    atomic_json(directory/'teacher_verification.json',dict(complete=True,frames=len(hashes),sha256=hashes,
        minimum_task_valid_fraction=min(coverage),median_task_valid_fraction=float(np.median(coverage)),
        independent_ground_truth=False))
    atomic_json(out/'progress.json',dict(status='labels_complete',frames=len(hashes)))


def load_split(directory,manifest,split):
    verified=document(directory/'teacher_verification.json')
    if not verified['complete'] or verified['frames']!=len(manifest['records']):
        raise ValueError('incomplete teacher dataset')
    items=[];x,y,w,h=CROP
    for row in manifest['records']:
        if row['split']!=split:continue
        left,right=image_pair(directory,row,CROP)
        path=directory/'labels'/f"{row['id']:05d}.npz"
        if file_digest(path)!=verified['sha256'][path.name]:raise ValueError('teacher label changed')
        with np.load(path) as a:
            d=a['disparity_px'][y:y+h,x:x+w].copy();mask=a['valid_mask'][y:y+h,x:x+w].copy()
        xx=np.indices(d.shape)[1];mask &= np.isfinite(d)&(d>0)&(d<128)&(xx-d>=0)
        if mask.sum()<1000 or (mask&task_mask(crop=CROP)).sum()<100:
            raise ValueError('insufficient supervision; inspect rather than silently exclude')
        d[~mask]=0
        items.append((left,right,d,mask,row))
    return items


def batches(items,batch_size,indices=None):
    indices=range(len(items)) if indices is None else indices
    for start in range(0,len(indices),batch_size):
        selected=[items[i] for i in indices[start:start+batch_size]]
        arrays=[np.stack([item[k] for item in selected]) for k in range(4)]
        a,b=tensors(*arrays[:2])
        yield a,b,torch.as_tensor(arrays[2],device='cuda')[:,None],torch.as_tensor(arrays[3],device='cuda')[:,None]


def sequence_loss(predictions,target,mask,task):
    weights=torch.where(task,4.,1.)*mask
    return sum(.8**(len(predictions)-i-1)*
        (F.smooth_l1_loss(p.float(),target,reduction='none',beta=1.)*weights).sum()/weights.sum().clamp_min(1)
        for i,p in enumerate(predictions))


@torch.inference_mode()
def evaluate(model,items,batch_size=2):
    total=np.zeros((2,4),np.float64);frame=[];task=torch.as_tensor(task_mask(crop=CROP),device='cuda')[None,None]
    model.eval()
    for a,b,d,mask in batches(items,batch_size):
        with torch.autocast('cuda',dtype=torch.float16):
            p=model(a,b,iters=8,test_mode=True,optimize_build_volume='pytorch1').float()
        if not torch.isfinite(p).all():raise FloatingPointError('nonfinite evaluation')
        e=abs(p-d)
        for j,m in enumerate((mask,mask&task)):
            v=e[m];total[j]+=[float(v.sum()),v.numel(),int((v>1).sum()),int((v>3).sum())]
        frame.extend([float(e[i][mask[i]&task[0]].mean()) for i in range(len(a))])
    result={}
    for name,(s,n,b1,b3) in zip(('roi','task'),total):
        result[name]=dict(mae_px=s/n,bad1_fraction=b1/n,bad3_fraction=b3/n,pixels=int(n))
    result['frame_task_mae_px']=frame
    return result


def train(out):
    directory=out/'dataset';manifest=document(directory/'dataset.json')
    configure_geometry(manifest)
    if file_digest(BASE)!=manifest['baseline_sha256'] or file_digest(SERIALIZED)!=manifest['serialized_sha256']:
        raise ValueError('source model changed')
    target=out/'student';target.mkdir(exist_ok=False)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=load_fast();model.requires_grad_(True);model.eval()
    training=load_split(directory,manifest,'train');validation=load_split(directory,manifest,'validation')
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',init_scale=128)
    config=dict(source=str(BASE),source_sha256=file_digest(BASE),initialization='continue migrated already-finetuned Fast',
        dataset_sha256=file_digest(directory/'dataset.json'),teacher_verification_sha256=file_digest(directory/'teacher_verification.json'),
        crop_xywh=CROP,task_xyxy=TASK,max_disp=128,iters=8,epochs=3,batch_size=2,
        learning_rate=1e-5,weight_decay=1e-4,seed=42,gradient_clip=1,initial_grad_scale=128,
        augmentation='none',selection='validation task MAE, including epoch0',
        mode='all weights trainable; eval keeps BatchNorm statistics fixed',
        code_sha256=file_digest(Path(__file__)),torch=torch.__version__,frames=manifest['frames'],episodes=manifest['episodes'])
    atomic_json(target/'config.json',config)
    baseline=evaluate(model,validation);atomic_json(target/'baseline_validation.json',baseline)
    best=baseline['task']['mae_px'];best_epoch=0
    def save(name,epoch,score):
        atomic_torch(target/name,dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),epoch=epoch,validation_task_mae_px=score,config=config))
    save('best.pt',0,best);initial_bn={k:v.clone() for k,v in model.named_buffers() if 'running_' in k or 'num_batches_tracked' in k}
    history=[];steps=skipped=0;start=time.monotonic()
    task=torch.as_tensor(task_mask(crop=CROP),device='cuda')[None,None]
    print('BASELINE_VALIDATION',baseline['task'],flush=True)
    for epoch in range(1,4):
        model.eval();losses=[];indices=np.random.default_rng(42+epoch).permutation(len(training)).tolist()
        for a,b,d,mask in batches(training,2,indices):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                _,predictions=model(a,b,iters=8,test_mode=False,optimize_build_volume='pytorch1')
                loss=sequence_loss(predictions,d,mask,task)
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old=scaler.get_scale();scaler.step(optimizer);scaler.update()
            skipped+=int(scaler.get_scale()<old);steps+=1;losses.append(float(loss.detach()))
            if skipped>max(10,steps*.1):raise FloatingPointError('too many nonfinite skipped gradients')
            if steps%25==0:
                state=dict(status='training',epoch=epoch,steps=steps,skipped=skipped,loss=float(np.mean(losses[-25:])),
                    gradient_norm=float(norm),grad_scale=scaler.get_scale(),elapsed_s=time.monotonic()-start)
                atomic_json(out/'progress.json',state);print(state,flush=True)
        score=evaluate(model,validation)
        if score['task']['mae_px']<best:
            best=score['task']['mae_px'];best_epoch=epoch;save('best.pt',epoch,best)
        save('last.pt',epoch,score['task']['mae_px'])
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation=score,best_epoch=best_epoch))
        atomic_json(target/'history.json',history);print('EPOCH',epoch,'VAL',score['task'],flush=True)
    bn_fixed=all(torch.equal(v,dict(model.named_buffers())[k]) for k,v in initial_bn.items())
    if not bn_fixed:raise AssertionError('BatchNorm statistics changed')
    chosen=torch.load(target/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(chosen['state_dict'],strict=True)
    selected_validation=evaluate(model,validation)
    # Test labels are first loaded after checkpoint selection and the fixed budget.
    test=load_split(directory,manifest,'test');selected_test=evaluate(model,test)
    old=torch.load(BASE,map_location='cpu',weights_only=False);model.load_state_dict(old['state_dict'],strict=True)
    baseline_test=evaluate(model,test)
    different=any(not torch.equal(old['state_dict'][k],v) for k,v in chosen['state_dict'].items())
    report=dict(status='complete',best_epoch=best_epoch,steps=steps,skipped_updates=skipped,
        baseline_validation=baseline,selected_validation=selected_validation,
        baseline_test=baseline_test,selected_test=selected_test,
        task_mae_relative_improvement=1-selected_test['task']['mae_px']/baseline_test['task']['mae_px'],
        weights_changed=different,batchnorm_statistics_unchanged=bn_fixed,
        source_weights_unchanged=file_digest(BASE)==manifest['baseline_sha256'],
        independent_ground_truth=False,robot_actions=0,policy_or_latent_training=False,
        source=f'same recorded {SHAPE[1]}x{SHAPE[0]} frames, same mask and native crop',
        limitations=['Teacher agreement is not absolute geometric accuracy or insertion success',
                    'Temporal frames are correlated; holdout is whole episodes from the same session',
                    'Old 1280x720 sample is a different scene, not a controlled resolution ablation'])
    atomic_json(target/'report.json',report);atomic_json(out/'progress.json',dict(status='training_complete',best_epoch=best_epoch))
    print('RESULT',json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','labels','train','render'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(2)
    out=args.output.resolve()
    if args.stage=='render':
        from .fast_adaptation_report import render
        render(out)
    else:
        globals()[args.stage](out)


if __name__=='__main__':
    main()
