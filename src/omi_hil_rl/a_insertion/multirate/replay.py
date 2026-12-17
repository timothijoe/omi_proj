"""Verify a frozen checkpoint over real episode-bound streaming ticks, without any ROS or SDK."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import SCHEMA, WINDOW
from .model import CachedPolicy
from .files import digest
from .layout import pitch_features


def replay_dataset(data,checkpoint,device,predictions=None):
    runtime=CachedPolicy.load(checkpoint,device)
    model=runtime.model
    manifest=json.loads((data/'dataset.json').read_text())
    if manifest['schema']!=SCHEMA or any(runtime.contract[k]!=manifest[k] for k in
                                         ('profile_sha256','timing_sha256','action_scale')):
        raise ValueError('checkpoint and dataset contracts differ')
    reports=[]
    for rec in manifest['episodes']:
        path=data/(rec['id']+'.npz')
        if digest(path)!=rec['sha256']:
            raise ValueError('episode digest mismatch')
        with np.load(path,allow_pickle=False) as store:
            d={k:store[k] for k in store.files}
        context=(manifest['run_id'],rec['id'],int(d['grasp']),str(d['tare_id']))
        normalized=[]
        diff=[]
        sm=d['state_count']>0
        tm=d['touch_count']>0
        pose = None
        if model.pitch_input:
            if 'pitch_deg' not in d:
                raise ValueError('re-export the original run to include measured pitch')
            pose = pitch_features(d['pitch_deg'], d['anchors'])
        for i,anchor in enumerate(d['anchors']):
            action=runtime.step(context,int(anchor),d['camera_ns'][i],d['rgb'][i],d['state'][i],sm[i],d['touch'][i],tm[i],pitch_deg=d['pitch_deg'][i] if pose is not None else None)
            normalized.append(action)
            if i in (0, 1, WINDOW-1, WINDOW, len(sm)//2, len(sm)-1):
                sl=slice(max(0,i+1-WINDOW),i+1)
                tensor=lambda v:torch.as_tensor(v,device=device).unsqueeze(0)
                mask=tensor(sm[sl])
                with torch.inference_mode():
                    reference=model(tensor(d['rgb'][sl]),tensor(d['state'][sl]),mask,tensor(d['touch'][i]),
                                    tensor(tm[i]),torch.ones((1,len(mask[0])),dtype=torch.bool,device=device),
                                    tensor(pose[i]) if pose is not None else None)[0].cpu().numpy()
                diff.append(float(np.max(abs(reference-action))))
        actions=np.stack(normalized)
        if max(diff)>.001 or np.max(np.abs(actions))>1.000001:
            raise ValueError(f"stream/window disagreement in {rec['id']}: {max(diff)}")
        row = dict(id=rec['id'], ticks=len(sm), paired_checks=len(diff), max_normalized_diff=max(diff))
        if predictions is not None:
            batch = np.load(predictions / (rec['id'] + '.npy'), allow_pickle=False)
            if batch.shape != actions.shape or not np.isfinite(batch).all():
                raise ValueError('invalid comparison predictions')
            row['max_saved_prediction_diff'] = float(np.max(np.abs(batch-actions)))
        reports.append(row)
    return dict(schema=SCHEMA,role='offline_cached_replay',checkpoint_sha256=digest(checkpoint),episodes=reports)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--compare-predictions',type=Path,
                   help='also measure differences against saved predictions from the training device')
    args=p.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    torch.set_num_threads(4)
    report=replay_dataset(args.data,args.checkpoint,args.device,args.compare_predictions)
    with args.report.open('x') as stream:
        json.dump(report,stream,indent=2)
    print('verified',sum(r['ticks'] for r in report['episodes']),'ticks')


if __name__=='__main__':
    main()
