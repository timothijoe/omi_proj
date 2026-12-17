"""Native 1280x720 recording, fixed native-pixel Fast ROI inference.

The pretrained/previous fine-tuned Fast is preserved. No images are resized.
Outside the ROI is invalid, not a fabricated full-frame depth prediction.
"""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from omi_hil_rl.hil.exchange import atomic_json
from omi_hil_rl.hil.stereo_recording import file_digest
from .fast_adaptation import BASE, IMPORT, SERIALIZED, load_fast, lr_mask, predict

NATIVE_WH=(1280,720)
DEFAULT_CROP=(448,128,384,320)


def native_crops(left,right,crop=DEFAULT_CROP):
    if left.shape!=(720,1280) or right.shape!=left.shape or left.dtype!=np.uint8 or right.dtype!=np.uint8:
        raise ValueError('Fast native path requires rectified mono8 1280x720 in both eyes; no resizing/fallback')
    x,y,w,h=map(int,crop)
    if len(crop)!=4 or x<0 or y<0 or w<160 or h<64 or x+w>1280 or y+h>720:
        raise ValueError('invalid native stereo ROI')
    return left[y:y+h,x:x+w],right[y:y+h,x:x+w]


class FastNativeROIBackend:
    def __init__(self,checkpoint=None,crop_xywh=DEFAULT_CROP,lr_check=True):
        self.crop=tuple(crop_xywh);self.lr_check=bool(lr_check)
        self.checkpoint=Path(checkpoint).resolve() if checkpoint else BASE
        self.model=load_fast(self.checkpoint)
        self.identity=dict(name='fast_native1280_roi',
            native_size_wh=list(NATIVE_WH),crop_xywh=list(self.crop),resize=False,
            checkpoint=str(self.checkpoint),checkpoint_sha256=file_digest(self.checkpoint),
            serialized_sha256=file_digest(SERIALIZED),max_disp=128,iters=8,
            lr_check=self.lr_check,lr_threshold_px=1.,outside_roi='invalid; zero disparity',
            source_precision='FP16 autocast',implementation_sha256=file_digest(Path(__file__)))

    def infer_roi(self,left,right):
        a,b=native_crops(left,right,self.crop)
        disparity=predict(self.model,a,b)
        xx=np.indices(disparity.shape)[1]
        valid=np.isfinite(disparity)&(disparity>0)&(disparity<128)&(xx-disparity>=0)
        if self.lr_check:
            reverse=predict(self.model,b[:,::-1],a[:,::-1])[:,::-1].copy()
            consistent,_=lr_mask(disparity,reverse,1.)
            valid&=consistent
        return disparity,valid

    def compute(self,left,right):
        disparity,valid=self.infer_roi(left,right)
        x,y,w,h=self.crop
        full=np.zeros(left.shape,np.float32);mask=np.zeros(left.shape,bool)
        full[y:y+h,x:x+w]=np.where(valid,disparity,0.)
        mask[y:y+h,x:x+w]=valid
        return dict(disparity_px=full,valid_mask=mask)


def benchmark(output,repeats=30):
    output.mkdir(parents=True,exist_ok=False)
    source=IMPORT/'local/stereo_pointcloud/rgb_comparison_02'
    with np.load(source/'capture.npz') as a:left,right=a['left'],a['right']
    backend=FastNativeROIBackend();original=backend.checkpoint.read_bytes()
    results={}
    for checked in (False,True):
        backend.lr_check=checked;times=[]
        for i in range(3+repeats):
            torch.cuda.synchronize();start=time.perf_counter()
            disparity,valid=backend.infer_roi(left,right)
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            if i>=3:times.append(elapsed)
        results['left_right_checked' if checked else 'single_pass']=dict(
            median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
            valid_fraction=float(valid.mean()),repeats=repeats)
    backend.lr_check=True
    full=backend.compute(left,right)
    x,y,w,h=backend.crop
    assert full['disparity_px'].shape==(720,1280) and full['valid_mask'].shape==(720,1280)
    assert not full['valid_mask'][:y].any() and not full['valid_mask'][:,:x].any()
    np.savez_compressed(output/'native_roi_sample.npz',**full)
    # A shape/profile error must never silently become an upsampled input.
    try:backend.compute(left[:480,:640],right[:480,:640])
    except ValueError:rejected=True
    else:raise AssertionError('low-resolution frame accepted')
    report=dict(identity=backend.identity,results=results,input_shape=list(left.shape),
        network_input_shape=[h,w],no_image_resize=True,low_resolution_rejected=rejected,
        checkpoint_unchanged=backend.checkpoint.read_bytes()==original,
        timing_scope='ROI crop + CPU->GPU + eager network + CPU result; excludes camera/file I/O, RGB projection and policy',
        single_pass_warning='geometric validity only; no left-right confidence test',
        live_rate_verified=False,robot_actions=0)
    atomic_json(output/'report.json',report);print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--repeats',type=int,default=30)
    args=parser.parse_args()
    if args.repeats<1:parser.error('repeats must be positive')
    torch.set_num_threads(4);cv2.setNumThreads(2);benchmark(args.output.resolve(),args.repeats)
