"""Offline BC for multirate A-frame insertion. Never imports a controller or ROS."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from . import SCHEMA, WINDOW
from .model import MultiratePolicy, last_sample
from .files import digest, new_directory


def validate_plan(plan,manifest):
    by_id={entry['id']: entry for entry in manifest['episodes']}
    owners={}
    seen=set()
    if manifest['schema']!=SCHEMA or not plan.get('training') or not plan.get('held'):
        raise ValueError('training and held groups required')
    for split,episodes in plan.items():
        if split not in ('training','held','known_cases'):
            raise ValueError('unknown split')
        for eid,entry in episodes.items():
            grasp=by_id[eid]['grasp']
            if (eid in seen or grasp!=entry['grasp'] or owners.setdefault(grasp,split)!=split
                    or len(entry['phases'])!=by_id[eid]['ticks']):
                raise ValueError('split leaks a grasp, has duplicate episodes, or misaligned phases')
            seen.add(eid)
    return by_id


def history_index(length,device):
    idx=torch.arange(length,device=device)[:,None]+torch.arange(1-WINDOW,1,device=device)[None]
    return idx.clamp_min(0),idx>=0


def moments(model,states,sm,touches,tm):
    def stats(v,m,dims,floor):
        count=m.sum(dims).clamp_min(1)
        mean=torch.where(m,v,0).sum(dims)/count
        broadcast=mean if len(dims)==2 else mean[...,None,None]
        var=torch.where(m,(v-broadcast).square(),0).sum(dims)/count
        return mean,var.sqrt().maximum(torch.as_tensor(floor,device=v.device))
    # The first six channels are N/Nm, then m/s, rad/s, m, rad, m, rad and a bool.
    floors=[1]*3+[.1]*3+[.01]*3+[.1]*3+[.001]*3+[.01]*3+[.0005]*3+[.005]*3+[1]
    mu,std=stats(states,sm,(0,1),floors)
    mu[-1]=0.
    std[-1]=1.
    model.state_mean.copy_(mu)
    model.state_std.copy_(std)
    mu,std=stats(touches,tm[...,None,None].expand_as(touches),(0,1,4,5),.01)
    model.touch_mean.copy_(mu)
    model.touch_std.copy_(std)


def make_cache(root,plan,manifest,model,device):
    by_id=validate_plan(plan,manifest)
    tensors={k:[] for k in ('maps','state','sm','touch','tm','target','idx','valid')}
    spans={}
    group=[]
    phase=[]
    training=[]
    offset=0
    for split, episodes in plan.items():
        for eid,entry in episodes.items():
            path=root/(eid+'.npz')
            if digest(path)!=by_id[eid]['sha256']:
                raise ValueError(f'episode hash mismatch: {eid}')
            with np.load(path,allow_pickle=False) as z:
                if str(z['schema'])!=SCHEMA or str(z['id'])!=eid or int(z['grasp'])!=entry['grasp']:
                    raise ValueError('episode schema or identity mismatch')
                rgb=torch.from_numpy(z['rgb'])
                n=len(rgb)
                maps=torch.cat([model.maps(chunk.to(device)) for chunk in rgb.split(32)])
                parts=dict(maps=maps,state=torch.from_numpy(z['state']),sm=torch.from_numpy(z['state_count']>0),
                           touch=torch.from_numpy(z['touch']),tm=torch.from_numpy(z['touch_count']>0),
                           target=torch.from_numpy(z['actions']).float())
                idx,valid=history_index(n,device)
                parts.update(idx=idx+offset,valid=valid)
                labels=np.array(entry['phases'])
                allow=z['receipt_ok']
                human=z['human']
                if np.any((labels!='') & ~allow) or np.any((labels!='') & (labels!='approach') & ~human):
                    raise ValueError(f'supervision provenance mismatch: {eid}')
                if np.any((labels=='approach') & ~z['policy']):
                    raise ValueError('selected policy prefix includes a human transition')
                if not np.isfinite(z['actions']).all() or np.max(np.abs(z['actions']))>1.00001:
                    raise ValueError('invalid normalized action target')
            for key,value in parts.items():
                tensors[key].append(value.to(device))
            spans[eid]=(split,offset,offset+n)
            group.extend([entry['grasp']]*n)
            phase.extend(labels)
            training.extend([split=='training']*n)
            offset+=n
    cache={k:torch.cat(parts) for k,parts in tensors.items()}
    train=np.array(training)
    phase=np.array(phase)
    group=np.array(group)
    selected=train & (phase!='')
    if not selected.any():
        raise ValueError('no eligible training targets')
    # Balance physical phases and grasp contributions, rather than counting a long hold many times.
    weights=np.zeros(offset)
    for label in np.unique(phase[selected]):
        m=selected & (phase==label)
        groups=np.unique(group[m])
        for grasp in groups:
            g=m & (group==grasp)
            weights[g]=1/(len(groups)*g.sum())
    return cache,spans,torch.from_numpy(weights).float().to(device),phase,train


def predict(model,cache,indices):
    windows=cache['idx'][indices]
    mask=cache['valid'][indices]
    flat,remap=torch.unique(windows.flatten(),return_inverse=True)
    vis=model.project(cache['maps'][flat])
    sm=cache['sm'][flat]
    tm=cache['tm'][indices]
    low=model.state_features(cache['state'][flat],sm)
    return model.action(vis[remap].reshape(len(indices),WINDOW,384),low[remap].reshape(len(indices),WINDOW,128),
                        cache['touch'][indices],tm,mask,cache['pitch_features'][indices] if model.pitch_input else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','split','output','backbone'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--seed',type=int,default=23)
    p.add_argument('--last-only',action='store_true',help='retain only the last valid robot feedback bin per channel; keep all touch bins')
    p.add_argument('--single-image',action='store_true',help='matched control using only the current three-view RGB tick')
    p.add_argument('--human-only',action='store_true',help='exclude every policy prefix; preserve the draw/update budget')
    args=p.parse_args()
    if min(args.epochs,args.batch)<=0:
        raise ValueError('positive training budget required')
    with new_directory(args.output) as output:
        train(args, output)


def train(args, output):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device=torch.device(args.device)
    model=MultiratePolicy().to(device)
    model.single_image = args.single_image
    model.state_last_only = args.last_only
    weights=torch.load(args.backbone,map_location='cpu',weights_only=True)
    model.backbone.load_state_dict({k:v for k,v in weights.items() if not k.startswith('fc.')})
    plan=json.loads(args.split.read_text())
    manifest=json.loads((args.data/'dataset.json').read_text())
    cache,spans,w,phases,train=make_cache(args.data,plan,manifest,model,device)
    t=torch.as_tensor(train,device=device)
    sm,tm=cache['sm'][t],cache['tm'][t]
    if args.last_only:
        sm=last_sample(sm,1)
    moments(model,cache['state'][t],sm,cache['touch'][t],tm)
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.0005,weight_decay=.001)
    budget=int((w>0).sum())
    if args.human_only:
        w[torch.as_tensor(phases=='approach',device=device)] = 0
        if not w.any():
            raise ValueError('no human-only supervision')
    rng=torch.Generator(device=device).manual_seed(args.seed)
    losses=[]
    model.train()
    for epoch in range(args.epochs):
        loss_sum=0.
        draws=torch.multinomial(w,budget,replacement=True,generator=rng)
        for idx in draws.split(args.batch):
            prediction=predict(model,cache,idx)
            loss=nn.functional.mse_loss(prediction,cache['target'][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            loss_sum+=float(loss.detach())*len(idx)
        losses.append(loss_sum/budget)
        print(f'epoch {epoch+1} weighted BC loss {losses[-1]:.6f}',flush=True)
    ckpt=output/'policy.pt'
    contract={k:manifest[k] for k in ('action_scale','profile_sha256','timing_sha256')}
    contract.update(camera_order=['wrist','head_left','head_right'],last_only=args.last_only,human_only=args.human_only,single_image=args.single_image,role='offline_bc')
    torch.save(dict(schema=SCHEMA,contract=contract,model=model.cpu().state_dict(),backbone_sha256=digest(args.backbone),
                    split_sha256=digest(args.split),dataset_sha256=digest(args.data/'dataset.json')),ckpt)
    model.to(device).eval()
    scores={}
    with torch.inference_mode():
        for eid,(split,start,end) in spans.items():
            idx=torch.arange(start,end,device=device)
            predicted=torch.cat([predict(model,cache,b) for b in idx.split(args.batch)])
            np.save(output/(eid+'.npy'),predicted.cpu().numpy())
            m=torch.tensor(phases[start:end]!='',device=device)
            scores[eid]=dict(split=split,selected=int(m.sum()))
            if m.any():
                err=predicted[m]-cache['target'][idx][m]
                scores[eid].update(mae=err.abs().mean(0).tolist(),mse=float(err.square().mean()))
    result=dict(schema=SCHEMA,sha256=digest(ckpt),seed=args.seed,epochs=args.epochs,batch=args.batch,
                updates=args.epochs*((budget+args.batch-1)//args.batch),training_phases=dict(Counter(phases[w.cpu().numpy()>0])),
                loss=losses,scores=scores)
    (output/'training.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
