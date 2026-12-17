"""Separate matched-data stereo index/cache, preserving baseline splits/labels."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import uuid

import cv2
import numpy as np
import torch

from omi_hil_rl.hil.exchange import atomic_json
from omi_hil_rl.hil.observation_storage import ObservationReader
from omi_hil_rl.hil.stereo_recording import read_pair,file_digest
from omi_hil_rl.hil.networks import VERSION as BASE_VERSION
from .disparity import FeatureConfig,SGBMValidationBackend,ExternalBackend,canonical_hash,compute_features

VERSION='omi-stereo-bc-dataset-v1'


def resolve(path):
    return Path(path).resolve()


def read_settings(path):
    document=json.loads(Path(path).read_text())
    if document.get('schema')!='omi-stereo-bc-experiment-v1':
        raise ValueError('expected stereo experiment settings, not legacy HIL settings')
    if document.get('retired'):
        raise ValueError('this low-resolution stereo experiment is retired; use a new native1280 capture/config')
    return document


def prepare(settings, *, max_frames=None):
    """max_frames creates an explicitly incomplete smoke cache, never training data."""
    source=resolve(settings['base_bc_run']);output=resolve(settings['dataset_output'])
    captures=[resolve(p) for p in settings['capture_dirs']]
    if output.exists() or any(output==p or p in output.parents for p in [source,*captures]):
        raise ValueError('use a NEW experiment output outside all source directories')
    if max_frames is not None and max_frames<1:raise ValueError('max_frames must be positive')
    index=json.loads((source/'dataset.json').read_text());recipe=json.loads((source/'recipe.json').read_text())
    bc=torch.load(source/'actor.pt',map_location='cpu',weights_only=True)
    if (bc.get('training_method')!='behavior_cloning' or bc['version']!=BASE_VERSION or bc['recipe']!=recipe):
        raise ValueError('expected matching fixed BC checkpoint/recipe')
    contract=bc['contract'];feature_config=FeatureConfig(**settings.get('features',{}));feature_config.validate()
    backend_config=settings['backend']
    if backend_config['kind']=='sgbm_validation':backend=SGBMValidationBackend(feature_config)
    elif backend_config['kind']=='external':backend=ExternalBackend(backend_config['factory'],backend_config.get('options',{}))
    else:raise ValueError('unknown disparity backend; no silent fallback')
    roi=recipe['base_contract']['rgb_roi']
    links={};calibrations={};capture_sources=[]
    for capture in captures:
        manifest=json.loads((capture/'stereo_recording.json').read_text())
        if not manifest.get('closed') or manifest.get('error'):raise ValueError('stereo capture not closed/healthy')
        calibration=json.loads((capture/'calibration.json').read_text());calibrations[str(capture)]=calibration
        capture_sources.append(dict(path=str(capture),calibration_sha256=file_digest(capture/'calibration.json'),
                                    index_sha256=file_digest(capture/'stereo_index.sqlite3'),
                                    windows_sha256=file_digest(capture/'action_windows.jsonl')))
        for line in (capture/'action_windows.jsonl').open():
            entry=json.loads(line);key=entry['command_id']
            if key in links:raise ValueError('duplicate source command across captures')
            links[key]=(capture,entry)
    records=[];needed=defaultdict(set);split_stamps=defaultdict(set);excluded=Counter();groups=defaultdict(set)
    for entry in index['episodes']:
        if not entry.get('original_episode_success'):raise ValueError('BC source must select successful originals')
        path=Path(entry['path'])
        if file_digest(path/'ready.json')!=entry['manifest_sha256']:raise ValueError('source BC manifest changed')
        for step,expected in enumerate(entry['sample_sha256']):
            sample=path/f'{step:06d}.npz'
            if file_digest(sample)!=expected:raise ValueError('source BC sample changed')
            with np.load(sample,allow_pickle=False) as archive:
                metadata=json.loads(str(archive['metadata']));action=archive['executed_action'].copy()
            command=metadata['command_audit']['command_id']
            found=links.get(command)
            if found is None:excluded['no_recorded_stereo']+=1;continue
            capture,link=found
            if not link['complete_stereo_window']:
                excluded['incomplete_stereo_window']+=1;continue
            if link['episode']!=entry['source_episode'] or not np.array_equal(action,np.asarray(link['normalized_action'],np.float32)):
                raise ValueError('stereo source/BC action identity mismatch')
            stamps=link['stereo_history_header_ns']
            if len(stamps)!=10 or any(stamp is None for stamp in stamps):raise ValueError('invalid ten-slot stereo reference')
            needed[str(capture)].update(stamps)
            split_stamps[entry['split']].update((str(capture),stamp) for stamp in stamps)
            groups[entry['split']].add(entry['source_episode'])
            records.append(dict(source_file=str(sample),source_sha256=expected,
                source_episode=entry['source_episode'],split=entry['split'],command_id=command,
                capture=str(capture),stamps=stamps,action=action.tolist()))
    if not records or not groups['training'] or not groups['validation']:
        raise ValueError('need stereo-matched training and validation originals')
    if groups['training']&groups['validation'] or split_stamps['training']&split_stamps['validation']:
        raise ValueError('original episode or stereo frame leakage across split')
    output.parent.mkdir(parents=True,exist_ok=True)
    work=output.with_name('.'+output.name+'.'+uuid.uuid4().hex+'.staging');work.mkdir()
    (work/'frames').mkdir()
    identity=dict(backend=backend.identity,features=asdict(feature_config),rgb_roi=roi,captures=capture_sources,
        base_checkpoint_sha256=file_digest(source/'actor.pt'),base_index_sha256=file_digest(source/'dataset.json'),
        implementation_sha256={name:file_digest(Path(__file__).with_name(name)) for name in ('dataset.py','disparity.py')})
    fingerprint=canonical_hash(identity)
    frame_files={};frame_hashes={};quality=[];total=sum(len(v) for v in needed.values());processed=0
    norm_weight=norm_sum=norm_square=0.
    for capture_name,stamps in sorted(needed.items()):
        capture=Path(capture_name);calibration=calibrations[capture_name]
        prefix=canonical_hash(capture_name)[:12]
        for stamp in sorted(stamps):
            relative=f'frames/{prefix}_{stamp}.npz';frame_files[(capture_name,stamp)]=relative
            if max_frames is not None and processed>=max_frames:continue
            left,right=read_pair(capture,stamp)
            feature,stats=compute_features(left,right,calibration,backend,feature_config,roi)
            if not np.isfinite(feature).all():raise ValueError('nonfinite stereo feature')
            np.savez_compressed(work/relative,stereo_geometry=feature,
                metadata=np.asarray(json.dumps(dict(stamp=stamp,fingerprint=fingerprint,quality=stats))))
            frame_hashes[relative]=file_digest(work/relative)
            if (capture_name,stamp) in split_stamps['training']:
                weight=feature[1].astype(np.float64);value=feature[0].astype(np.float64)
                norm_weight+=float(weight.sum());norm_sum+=float((value*weight).sum())
                norm_square+=float((value*value*weight).sum())
            quality.append(stats);processed+=1
            if processed==1 or processed%50==0 or processed==total:
                print(f'STEREO_CACHE: {processed}/{total}',flush=True)
    for record in records:
        capture=record.pop('capture');stamps=record.pop('stamps')
        record['frames']=[frame_files[(capture,stamp)] for stamp in stamps]
    complete=processed==total
    if complete and norm_weight<=0:raise ValueError('no valid geometry in training frames; inspect disparity before training')
    geometry_mean=norm_sum/norm_weight if norm_weight else 0.
    geometry_std=max(float(np.sqrt(max(0.,norm_square/norm_weight-geometry_mean**2))),1e-3) if norm_weight else 1.
    counts=dict(Counter(record['split'] for record in records))
    manifest=dict(schema=VERSION,complete=complete,fingerprint=fingerprint,
        base_bc_run=str(source),base_checkpoint_sha256=file_digest(source/'actor.pt'),
        base_index_sha256=file_digest(source/'dataset.json'),base_recipe=recipe,base_contract=contract,
        geometry_shape=[10,2,feature_config.output_size,feature_config.output_size],
        geometry_channels=['min_depth_m_times_inverse_depth_in_RGB_optical_frame','valid_area_coverage'],
        geometry_scale='fixed metric normalization, not validation-fitted statistics',
        identity=identity,records=records,samples=counts,
        frame_sha256=frame_hashes,
        geometry_normalization=dict(mean=geometry_mean,std=geometry_std,
            source='unique training stereo frames, valid-coverage weighted; validation excluded'),
        original_episodes={key:sorted(value) for key,value in groups.items()},
        excluded=dict(excluded),unique_stereo_frames=total,cached_stereo_frames=processed,
        matched_data_required_for_rgb_control=True,
        input_contract='new stereo experiment contract; legacy loaders must reject this checkpoint')
    atomic_json(work/'dataset.json',manifest)
    summary=dict(complete=complete,samples=counts,original_episodes={k:len(v) for k,v in groups.items()},
                 unique_stereo_frames=total,cached_stereo_frames=processed,excluded=dict(excluded),
                 median_quality={k:float(np.median([q[k] for q in quality])) for k in quality[0]} if quality else {})
    atomic_json(work/'preparation_report.json',summary)
    work.rename(output)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def load_dataset(directory):
    directory=resolve(directory)
    if (directory/'DATA_DELETED.json').exists():
        raise ValueError('low-resolution stereo cache was retired and deleted at user request')
    manifest=json.loads((directory/'dataset.json').read_text())
    if manifest.get('schema')!=VERSION or not manifest.get('complete'):
        raise ValueError('need complete stereo cache; smoke/partial outputs cannot train')
    source=Path(manifest['base_bc_run'])
    if file_digest(source/'actor.pt')!=manifest['base_checkpoint_sha256']:
        raise ValueError('base BC checkpoint changed')
    records=manifest['records'];specs=manifest['base_contract']['observations'];data={}
    reader=ObservationReader();frame_cache={}
    for split in ('training','validation'):
        selected=[record for record in records if record['split']==split];n=len(selected)
        obs={k:np.empty((n,*spec['shape']),dtype=spec['dtype']) for k,spec in specs.items()}
        obs['stereo_geometry']=np.empty((n,*manifest['geometry_shape']),np.float32)
        targets=np.empty((n,6),np.float32);ids=[]
        for i,record in enumerate(selected):
            sample=Path(record['source_file'])
            if file_digest(sample)!=record['source_sha256']:raise ValueError('source sample changed')
            metadata,values=reader.read(sample)
            if metadata['command_audit']['command_id']!=record['command_id']:raise ValueError('source command changed')
            for key in specs:obs[key][i]=values[key]
            for slot,name in enumerate(record['frames']):
                if name not in frame_cache:
                    if file_digest(directory/name)!=manifest['frame_sha256'][name]:
                        raise ValueError('stereo cache content changed')
                    with np.load(directory/name,allow_pickle=False) as frame:
                        meta=json.loads(str(frame['metadata']))
                        if meta['fingerprint']!=manifest['fingerprint']:raise ValueError('stereo cache fingerprint mismatch')
                        frame_cache[name]=frame['stereo_geometry'].copy()
                        feature=frame_cache[name]
                        if (list(feature.shape)!=manifest['geometry_shape'][1:] or not np.isfinite(feature).all()
                                or feature[1].min()<0 or feature[1].max()>1):
                            raise ValueError('invalid cached stereo feature')
                obs['stereo_geometry'][i,slot]=frame_cache[name]
            targets[i]=record['action'];ids.append(record['command_id'])
        data[split]=(obs,targets,ids)
    return manifest,data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--max-frames',type=int,help='partial smoke output only; cannot be used for training')
    args=parser.parse_args();cv2.setNumThreads(2);torch.set_num_threads(2)
    prepare(read_settings(args.config),max_frames=args.max_frames)


if __name__=='__main__':main()
