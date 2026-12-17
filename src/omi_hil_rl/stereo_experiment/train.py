"""Offline paired BC experiment; outputs never replace legacy HIL checkpoints."""
import argparse
from pathlib import Path

import numpy as np
import torch

from omi_hil_rl.hil.behavior_cloning import metrics
from omi_hil_rl.hil.exchange import atomic_json,atomic_torch
from omi_hil_rl.hil.stereo_recording import file_digest
from .dataset import load_dataset,read_settings
from .model import StereoResidualPolicy,state_dict_checkpoint,restore


@torch.inference_mode()
def predict(model,observations,batch_size,device):
    result=[]
    for start in range(0,len(observations['state']),batch_size):
        batch={k:torch.as_tensor(v[start:start+batch_size],device=device) for k,v in observations.items()}
        result.append(model(batch).cpu().numpy())
    return np.concatenate(result)


def train(settings,mode,*,device=None,epochs=None):
    options=settings['training'];device=device or options['device'];epochs=epochs or options['epochs']
    output=Path(options['outputs'][mode]).resolve();source=Path(settings['base_bc_run']).resolve()
    dataset_dir=Path(settings['dataset_output']).resolve()
    if output.exists() or any(output==p or p in output.parents for p in (source,dataset_dir)):
        raise ValueError('use a NEW isolated training output')
    if epochs<1 or options['batch_size']<1:raise ValueError('positive training counts required')
    torch.set_num_threads(2);torch.manual_seed(options['seed']);np.random.seed(options['seed'])
    manifest,data=load_dataset(dataset_dir)
    if file_digest(source/'actor.pt')!=manifest['base_checkpoint_sha256']:
        raise ValueError('training source differs from the cache base BC checkpoint')
    base=torch.load(source/'actor.pt',map_location='cpu',weights_only=True)
    norm=manifest['geometry_normalization']
    model=StereoResidualPolicy(base,geometry_mean=norm['mean'],geometry_std=norm['std'],
        mode=mode,size=manifest['geometry_shape'][-1]).to(device)
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'settings.json',settings);atomic_json(output/'dataset_identity.json',dict(
        fingerprint=manifest['fingerprint'],base_checkpoint_sha256=manifest['base_checkpoint_sha256'],
        samples=manifest['samples'],original_episodes=manifest['original_episodes'],
        dataset=str(dataset_dir),input_ablation=mode))
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=options['learning_rate'])
    obs,target,_=data['training'];val_obs,val_target,_=data['validation']
    scale=np.asarray(manifest['base_contract']['physical_action_scale'])
    before=metrics(predict(model,val_obs,options['batch_size'],device),val_target,scale)
    frozen={k:v.detach().cpu().clone() for k,v in model.named_parameters() if not v.requires_grad}
    updates=0;history=[];best=before['mse'];best_epoch=0
    initial=state_dict_checkpoint(model,base,manifest,updates=0,epoch=0)
    atomic_torch(output/'initial.pt',initial)
    # Continuing from a validation-selected BC can overfit. The unchanged
    # initialization is an eligible candidate in BOTH matched-budget arms.
    atomic_torch(output/'actor.pt',initial)
    for epoch in range(1,epochs+1):
        order=np.random.permutation(len(target));losses=[];model.train()
        for start in range(0,len(order),options['batch_size']):
            ix=order[start:start+options['batch_size']]
            batch={k:torch.as_tensor(v[ix],device=device) for k,v in obs.items()}
            labels=torch.as_tensor(target[ix],device=device)
            loss=(model(batch)-labels).square().mean()
            if not torch.isfinite(loss):raise ValueError('nonfinite stereo BC loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.,error_if_nonfinite=True)
            optimizer.step();updates+=1;losses.append(float(loss.detach()))
        model.eval()
        validation=metrics(predict(model,val_obs,options['batch_size'],device),val_target,scale)
        state=state_dict_checkpoint(model,base,manifest,updates=updates,epoch=epoch)
        atomic_torch(output/'last_actor.pt',state)
        row=dict(epoch=epoch,updates=updates,training_batch_mse=float(np.mean(losses)),validation=validation)
        history.append(row);atomic_json(output/'history.json',history);print(row,flush=True)
        if validation['mse']<best:
            best=validation['mse'];best_epoch=epoch;atomic_torch(output/'actor.pt',state)
        # Fixed epoch budget across the two arms; select using the same rule.
    chosen=torch.load(output/'actor.pt',map_location='cpu',weights_only=True)
    selected=restore(chosen).to(device)
    report=dict(mode=mode,best_epoch=best_epoch,updates_executed=updates,epochs_executed=epochs,
        samples=manifest['samples'],before=before,initialization='same BC source; zero-initialized residual projection',
        selection='held-out original-episode normalized action MSE, including epoch0',
        matched_data=True,geometry_backend=manifest['identity']['backend'],
        frozen_parameters_unchanged=all(torch.equal(frozen[k],v.detach().cpu()) for k,v in model.named_parameters() if k in frozen),
        robot_publishers_created=0,live_evaluation_implemented=False,legacy_models_modified=False)
    for split,(observations,labels,ids) in data.items():
        prediction=predict(selected,observations,options['batch_size'],device)
        report[split]=metrics(prediction,labels,scale)
        np.savez_compressed(output/(split+'_predictions.npz'),prediction=prediction,target=labels,sample_ids=np.asarray(ids))
    atomic_json(output/'report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--mode',choices=('stereo','rgb_control'),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--epochs',type=int)
    args=parser.parse_args()
    print(train(read_settings(args.config),args.mode,device=args.device,epochs=args.epochs))


if __name__=='__main__':main()
