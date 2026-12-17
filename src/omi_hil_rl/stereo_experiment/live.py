"""Native stereo provenance and fixed-policy inference; no robot publishers.

The ROS/main thread owns pairing and stop decisions. One existing LatestPolicy
worker owns Fast, geometry caching and action inference. Both policy arms use
the same Fast workload; rgb_control masks geometry inside its model.
"""
from collections import OrderedDict
import json
from pathlib import Path
import threading
import time

import numpy as np

from omi_hil_rl.hil.policy_pipeline import LatestPolicy,SKIP_RESULT
from .disparity import compute_features


class NativePairs:
    def __init__(self,capacity=90):
        self.capacity=capacity;self.frames={'left':OrderedDict(),'right':OrderedDict()}
        self.ambiguous=set()

    def ingest(self,side,stamp,received,image):
        if side not in self.frames or stamp<=0 or received<=0:
            raise ValueError('invalid native stereo provenance')
        if image.shape!=(720,1280) or image.dtype!=np.uint8:
            raise ValueError('expected native1280 mono8; never resize live IR')
        target=self.frames[side]
        if stamp in target:self.ambiguous.add(stamp)
        target[stamp]=(received,image.copy())
        while len(target)>self.capacity:target.popitem(last=False)
        retained=set(self.frames['left'])|set(self.frames['right'])
        self.ambiguous.intersection_update(retained)

    def select(self,rgb_stamp,cutoff,max_age_ns=50_000_000):
        candidates=[stamp for stamp in self.frames['left'] if stamp<=rgb_stamp and
                    rgb_stamp-stamp<=max_age_ns and stamp in self.frames['right'] and stamp not in self.ambiguous and
                    max(self.frames['left'][stamp][0],self.frames['right'][stamp][0])<=cutoff]
        if not candidates:return None
        stamp=max(candidates)
        return stamp,self.frames['left'][stamp][1],self.frames['right'][stamp][1]

    def bracketed(self,rgb_stamp,cutoff):
        # A later complete pair means the FIFO camera streams have delivered
        # the nearest earlier pair too. Do not first pick a provisional older
        # IR frame and then recompute the same RGB history slot next tick.
        return any(stamp>=rgb_stamp and stamp in self.frames['right'] and stamp not in self.ambiguous and
                   max(self.frames['left'][stamp][0],self.frames['right'][stamp][0])<=cutoff
                   for stamp in self.frames['left'])


def same_calibration(expected,actual):
    """Ignore live message headers, require the geometry used for training."""
    if expected['image_profiles']!=actual['image_profiles'] or expected['color_image_profile']!=actual['color_image_profile']:
        raise ValueError('live camera profiles differ from training')
    if not np.isclose(expected['baseline_m'],actual['baseline_m'],rtol=1e-5,atol=1e-7):
        raise ValueError('live stereo baseline differs from training')
    for topic,source in expected['calibration'].items():
        target=actual['calibration'].get(topic)
        if target is None:raise ValueError('missing live calibration: '+topic)
        for key in ('width','height','distortion_model'):
            if key in source and target.get(key)!=source[key]:raise ValueError('live calibration mismatch: '+topic+'/'+key)
        for key in ('k','p','r','d','rotation','translation'):
            if key in source and not np.allclose(source[key],target[key],rtol=1e-5,atol=1e-7):
                raise ValueError('live calibration mismatch: '+topic+'/'+key)


class StereoPipeline:
    def __init__(self,pairs,backend,calibration,features,roi,infer,headers,now_ns,*,
                 output=None,on_unavailable=lambda reason:None,max_candidate_age_ms=200,
                 max_rgb_age_ms=500,minimum_roi_valid_fraction=.1,feature_builder=None):
        self.pairs,self.backend,self.calibration=pairs,backend,calibration
        self.features,self.roi,self.infer_action=features,roi,infer
        self.headers,self.now_ns=headers,now_ns;self.on_unavailable=on_unavailable
        self.max_candidate_age_ns=int(max_candidate_age_ms*1e6);self.max_rgb_age_ns=int(max_rgb_age_ms*1e6)
        self.minimum_roi_valid_fraction=minimum_roi_valid_fraction
        self.feature_builder=feature_builder or (lambda left,right:compute_features(left,right,calibration,backend,features,roi)[0])
        self.cache=OrderedDict();self.lock=threading.Lock();self.status='warming';self.rejections=0
        self.feature_count=0;self.candidate_count=0;self.windows=OrderedDict();self.last_stamps=None
        self.cache_only_jobs=0
        self.output=Path(output) if output is not None else None;self.log=None
        if self.output is not None:
            (self.output/'geometry_frames').mkdir(exist_ok=False)
            self.log=(self.output/'geometry_windows.jsonl').open('x')
        self.pipeline=LatestPolicy(self._infer,consume_results=True)

    def _unavailable(self,reason,*,invalidate=True):
        self.rejections+=1
        if invalidate:self.pipeline.invalidate()
        changed=reason!=self.status;self.status=reason
        if changed:self.on_unavailable(reason)

    def offer(self,observation,stamp):
        """Main thread only; preserve the base observation and exact frame IDs."""
        if self.last_stamps==stamp:return
        now=self.now_ns();history=self.headers(stamp)
        if not 0<=now-stamp<=self.max_candidate_age_ns:
            self._unavailable('old_observation');return
        mask=observation['history_mask'].astype(bool)
        if history is None or len(history)!=10 or not mask[-1]:
            self._unavailable('missing_rgb_history');return
        current=(history[-1] or {}).get('rgb')
        if current is None or not 0<=now-current<=self.max_rgb_age_ns:
            self._unavailable('old_or_missing_current_rgb');return
        if self.pairs.select(current,now) is None:
            self._unavailable('missing_causal_stereo_history');return
        if not self.pairs.bracketed(current,now):
            self.status='awaiting_pair_bracket';return  # retry this exact observation on the next callback
        refs=np.zeros(10,np.int64);seed=np.zeros((10,2,self.features.output_size,self.features.output_size),np.float32)
        missing=OrderedDict()
        for slot,valid in enumerate(mask):
            if not valid:continue
            rgb=(history[slot] or {}).get('rgb')
            selected=None if rgb is None else self.pairs.select(rgb,now)
            if selected is None:
                self._unavailable('missing_causal_stereo_history');return
            header,left,right=selected;refs[slot]=header
            with self.lock:cached=self.cache.get(header)
            if cached is None:missing[header]=(left,right)
            else:seed[slot]=cached
        data=dict(observation,stereo_geometry=seed,
            _stereo_left=np.stack([v[0] for v in missing.values()]) if missing else np.empty((0,720,1280),np.uint8),
            _stereo_right=np.stack([v[1] for v in missing.values()]) if missing else np.empty((0,720,1280),np.uint8),
            _stereo_missing=np.array(list(missing),np.int64),_stereo_refs=refs,
            _stereo_reference=np.array(stamp,np.int64))
        with self.lock:
            self.windows[stamp]=dict(rgb_stamp=current,stereo_stamps=refs.tolist())
            while len(self.windows)>128:self.windows.popitem(last=False)
        self.last_stamps=stamp;self.status='offered';self.pipeline.offer(data,stamp)

    def _infer(self,observation):
        """Worker only. Remove private IR arrays before candidate audit storage."""
        started=time.monotonic();new_frames=0
        left=observation.pop('_stereo_left');right=observation.pop('_stereo_right')
        missing=observation.pop('_stereo_missing');refs=observation.pop('_stereo_refs')
        reference=int(observation.pop('_stereo_reference'));seed=observation['stereo_geometry']
        local={}
        def out_of_time():
            if self.now_ns()-reference<=self.max_candidate_age_ns:return False
            self.cache_only_jobs+=1
            self.last_timing=dict(new_geometry_frames=new_frames,
                feature_ms=(time.monotonic()-started)*1000,policy_ms=0.,
                total_ms=(time.monotonic()-started)*1000,cache_only=True)
            return True
        # Current geometry first. Keep completed features when a cold history
        # cannot fit the deadline; resume the newest pending window instead of
        # spending >1s completing an obsolete ten-frame candidate.
        for i in reversed(range(len(missing))):
            if out_of_time():return SKIP_RESULT
            value=missing[i]
            header=int(value)
            with self.lock:feature=self.cache.get(header)
            if feature is None:
                new_frames+=1
                feature=np.asarray(self.feature_builder(left[i],right[i]),np.float32)
                expected=(2,self.features.output_size,self.features.output_size)
                if feature.shape!=expected or not np.isfinite(feature).all() or feature[1].min()<0 or feature[1].max()>1:
                    raise ValueError('invalid live Fast geometry')
                with self.lock:
                    self.cache[header]=feature.copy();self.feature_count+=1
                    while len(self.cache)>128:self.cache.popitem(last=False)
                if self.output is not None:
                    np.savez_compressed(self.output/'geometry_frames'/f'{header}.npz',stereo_geometry=feature,stamp=np.int64(header))
            local[header]=feature
            if out_of_time():return SKIP_RESULT
        for slot,header in enumerate(refs):
            if int(header) in local:seed[slot]=local[int(header)]
        coverage=float((seed[-1,1]>0).mean())
        if coverage<self.minimum_roi_valid_fraction:
            raise ValueError(f'current geometry ROI valid fraction {coverage:.3f} below {self.minimum_roi_valid_fraction}')
        model_start=time.monotonic();action=self.infer_action(observation);ended=time.monotonic()
        self.candidate_count+=1
        if self.log is not None:
            self.log.write(json.dumps(dict(observation_reference_ns=reference,stereo_history_header_ns=refs.tolist(),
                current_roi_valid_fraction=coverage,computed_ros_ns=self.now_ns(),candidate_only=True))+'\n');self.log.flush()
        self.last_timing=dict(new_geometry_frames=new_frames,feature_ms=(model_start-started)*1000,
                              policy_ms=(ended-model_start)*1000,total_ms=(ended-started)*1000)
        return action

    def invalidate(self):
        self.pipeline.invalidate();self.last_stamps=None

    def check(self):self.pipeline.check()

    def _fresh(self,stamp):
        now=self.now_ns()
        with self.lock:info=self.windows.get(stamp)
        return (info is not None and 0<=now-stamp<=self.max_candidate_age_ns and
                0<=now-info['rgb_stamp']<=self.max_rgb_age_ns)

    def take(self):
        result=self.pipeline.take()
        if result is not None and not self._fresh(result[1]):
            # take() already discards this completed result. Keep the fresh
            # pending snapshot/worker generation so cold-cache warmup can catch
            # up; invalidating it here repeatedly starves a >200ms warmup.
            self._unavailable('expired_stereo_candidate',invalidate=False);return None
        if result is not None:self.status='ready'
        return result

    def get(self,stamp):
        result=self.pipeline.get(stamp)
        return result if result is not None and self._fresh(stamp) else None

    def close(self):
        self.pipeline.close()
        if self.log is not None:self.log.close()

    def summary(self):
        return dict(status=self.status,geometry_frames=self.feature_count,policy_candidates=self.candidate_count,
                    cache_only_jobs=self.cache_only_jobs,
                    rejected_offers=self.rejections,max_candidate_age_ms=self.max_candidate_age_ns/1e6,
                    max_current_rgb_age_ms=self.max_rgb_age_ns/1e6,last_timing=getattr(self,'last_timing',None))
