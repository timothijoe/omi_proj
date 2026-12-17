"""Initialize an isolated stereo SAC task from the exact trained stereo BC.

The new pool starts empty: old RGB experiences and held-out BC originals are
never relabelled as stereo RL. New human interventions provide the demo stream.
"""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import shutil
import uuid

import numpy as np
import torch

from omi_hil_rl.hil.exchange import atomic_json,publish,sync_directory
from omi_hil_rl.hil.observation_storage import ObservationReader
from omi_hil_rl.hil.stereo_recording import file_digest
from omi_hil_rl.training.cached_replay import CachedDualReplay,GIB
from .dataset import read_settings
from .model import VERSION as BC_VERSION,restore as restore_bc
from .rl_networks import StereoConfig,StereoSAC,actor_from_bc


def read_options(path):
    options=json.loads(Path(path).read_text())
    if options.get('schema')!='omi-native-stereo-rl-settings-v1':raise ValueError('expected explicit stereo RL settings')
    if options['image_augmentation']:raise ValueError('unaligned RGB crop is not allowed in this stereo RL task')
    return options


def load_session(run):
    run=Path(run);session=json.loads((run/'async_session.json').read_text())
    if session.get('mode')!='async_stereo_hil_v1':raise ValueError('not a stereo RL task')
    config=StereoConfig(json.loads((run/'config.json').read_text()),session['geometry_size'])
    if config.replay_contract()!=session['contract']:raise ValueError('stereo task contract changed')
    return session,config


def prepare(options,device='cpu'):
    run=Path(options['run']).resolve()
    if run.exists():raise ValueError('new stereo RL output required; never prepare an existing task')
    settings=read_settings(options['bc_experiment_config'])
    source=Path(settings['training']['outputs']['stereo']).resolve()
    if not (source/'report.json').exists():raise ValueError('finish stereo BC training first')
    state=torch.load(source/'actor.pt',map_location='cpu',weights_only=True)
    if state.get('version')!=BC_VERSION or state.get('mode')!='stereo':raise ValueError('actual stereo BC required')
    dataset=json.loads((Path(settings['dataset_output'])/'dataset.json').read_text())
    if not dataset['complete'] or dataset['fingerprint']!=state['dataset_fingerprint']:raise ValueError('BC and geometry dataset mismatch')
    fast=Path(settings['backend']['options']['checkpoint']).resolve();identity=dataset['identity']['backend']['implementation']
    if file_digest(fast)!=identity['checkpoint_sha256']:raise ValueError('Fast changed after BC preparation')
    config=StereoConfig(state['base_identity']['contract']['config'],state['geometry_shape'][-1])
    np.random.seed(options['seed']);torch.manual_seed(options['seed']);torch.set_num_threads(2)
    actor,recipe,converted=actor_from_bc(state,config,device)
    agent=StereoSAC(recipe,config.replay_contract(),device=device,freeze_encoder=True,
        critic_warmup_updates=options['critic_warmup_updates'],bc_weight=options['bc_weight'],
        actor_learning_rate=options['actor_learning_rate'],learning_rate=options['critic_learning_rate'],
        encoder_learning_rate=options['encoder_learning_rate'],train_tactile_encoder=options['train_tactile_encoder'],
        train_fusion_layer=options['train_fusion_layer'],train_geometry_encoder=options['train_geometry_encoder'],
        gamma=options['discount'],tau=options['target_tau'],critic_actor_ratio=options['critic_actor_ratio'],image_augmentation=False)
    provenance=dict(path=str(source/'actor.pt'),sha256=file_digest(source/'actor.pt'),bc_version=state['updates'],bc_epoch=state['epoch'])
    agent.initialize_bc(converted,provenance=provenance)
    for name,value in actor.state_dict().items():
        if not torch.equal(value.cpu(),agent.actor.state_dict()[name].cpu()):raise ValueError('BC transfer changed '+name)
    baseline=restore_bc(state).to(device).eval();reader=ObservationReader();errors=[]
    records=[r for r in dataset['records'] if r['split']=='training']
    for i in np.linspace(0,len(records)-1,3).round().astype(int):
        record=records[i];_,obs=reader.read(record['source_file']);frames=[]
        for name in record['frames']:
            path=Path(settings['dataset_output'])/name
            if file_digest(path)!=dataset['frame_sha256'][name]:raise ValueError('probe geometry changed')
            with np.load(path) as f:frames.append(f['stereo_geometry'].copy())
        obs['stereo_geometry']=np.stack(frames)
        with torch.inference_mode():
            tensors={k:torch.as_tensor(v,device=device)[None] for k,v in obs.items()}
            expected=baseline(tensors);actual=agent.actor.sample(tensors,True)[0]
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        errors.append(float(abs(expected-actual).max()))
    run.parent.mkdir(parents=True,exist_ok=True)
    staging=run.with_name('.'+run.name+'.'+uuid.uuid4().hex+'.initializing');staging.mkdir()
    (staging/'perception').mkdir();shutil.copy2(fast,staging/'perception/fast.pt')
    calibration=Path(settings['capture_dirs'][0])/'calibration.json'
    shutil.copy2(calibration,staging/'perception/calibration.json')
    perception=deepcopy(settings['backend']);perception['options']['checkpoint']=str(run/'perception/fast.pt')
    atomic_json(staging/'perception/settings.json',dict(backend=perception,features=settings['features'],
        roi=state['base_identity']['recipe']['base_contract']['rgb_roi'],identity=identity))
    replay=CachedDualReplay(staging/'replay',config.replay_contract(),cache_bytes=int(options['cache_target_gib']*GIB),
        memory_limit_bytes=int(options['cache_limit_gib']*GIB),sources=())
    try:replay.seal_seed()
    finally:replay.close()
    atomic_json(staging/'config.json',config.replay_contract()['config']);atomic_json(staging/'recipe.json',recipe)
    atomic_json(staging/'settings_stereo_rl.json',options)
    atomic_json(staging/'dataset.json',dict(episodes=[],training_data_policy='new_session_only',
        note='BC weights transferred exactly; fresh stereo human/online experience only; no validation originals imported'))
    publish(staging,agent)
    verification=dict(initial_actor_exact=True,probe_max_abs_error=max(errors),source_bc=provenance,
        rl_updates=0,initial_demonstrations=0,initial_online=0,critic_warmup_updates=options['critic_warmup_updates'],
        fast_frozen=True,visual_features_frozen=True,geometry_trainable_after_warmup=options['train_geometry_encoder'],
        startup='at least min_online fresh steps and min_demo fresh human steps; no old RGB replay',
        no_robot_publishers=True,source_bc_sha256=file_digest(source/'actor.pt'),fast_sha256=file_digest(fast))
    atomic_json(staging/'bc_initialization.json',verification)
    atomic_json(staging/'async_state.json',dict(phase='PREPARED',policy_version=0,complete_episodes=0,policy_enabled=False))
    atomic_json(staging/'async_session.json',dict(mode='async_stereo_hil_v1',contract=config.replay_contract(),
        geometry_size=config.geometry_size,control_mode='periodic_training_v1',max_total_episodes=options['max_total_episodes'],
        replay_backend='omi-cached-dual-replay-v1',training_data_policy='new_session_only',seed=str(source),
        policy_selection='latest_validated_not_best',reset_actions_in_replay=False))
    staging.rename(run);sync_directory(run.parent)
    from omi_hil_rl.hil.checkpoint_archive import archive_loaded_policy
    archive_loaded_policy(run,agent.actor,0,recipe,config.replay_contract(),complete_episodes=0,model_version=agent.model_version)
    return verification


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--settings',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args();print(json.dumps(prepare(read_options(args.settings),args.device),indent=2),flush=True)


if __name__=='__main__':main()
