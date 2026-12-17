"""Fit a timestamp-lag CANDIDATE from observed/predicted image trajectories.
Input trajectories must refer to the same feature. For wrist timing, use a
world-fixed feature (e.g. socket), not the module fixed to the wrist camera.
This tool never qualifies a camera profile or invents real measurement data.
"""
from pathlib import Path
import argparse,json
import numpy as np


def estimate_lag(predicted_ns,predicted_uv,observed_ns,observed_uv,*,maximum_ms=250,step_ms=1):
    pt=np.asarray(predicted_ns,np.int64);ot=np.asarray(observed_ns,np.int64);p=np.asarray(predicted_uv,float);o=np.asarray(observed_uv,float)
    if p.shape!=(len(pt),2) or o.shape!=(len(ot),2) or len(pt)<30 or len(ot)<30:raise ValueError('need enough matching two-dimensional trajectories')
    if not np.isfinite(p).all() or not np.isfinite(o).all() or np.any(np.diff(pt)<=0) or np.any(np.diff(ot)<=0):raise ValueError('invalid/noncausal trajectory')
    if maximum_ms<1 or step_ms<=0:raise ValueError('invalid lag search range')
    origin=min(pt[0],ot[0]);tp=(pt-origin)/1e9;to=(ot-origin)/1e9
    displacement=float(np.linalg.norm(np.ptp(p,axis=0)));velocity=np.diff(p,axis=0)/np.diff(tp)[:,None]
    if displacement<5 or np.linalg.norm(velocity.std(0))<1:raise ValueError('insufficient motion/reversals: constant drift is confounded with spatial bias')
    keep=(to>=tp[0]+maximum_ms/1000)&(to<=tp[-1]);to=to[keep];o=o[keep]
    if len(to)<30 or np.ptp(to)<2:raise ValueError('insufficient common time coverage')
    train=np.arange(len(to))%2==0;held=~train
    def shifted(lag):return np.c_[np.interp(to-lag,tp,p[:,0]),np.interp(to-lag,tp,p[:,1])]
    def rms(error):return float(np.sqrt(np.mean(np.sum(error*error,axis=1))))
    candidates=np.arange(0,maximum_ms+step_ms*.5,step_ms);scores=[];biases=[]
    for ms in candidates:
        pred=shifted(ms/1000);bias=np.median(o[train]-pred[train],axis=0)
        errors=np.linalg.norm(pred[train]+bias-o[train],axis=1);keep_error=errors<=np.percentile(errors,95)
        scores.append(rms((pred[train]+bias-o[train])[keep_error]));biases.append(bias)
    best=int(np.argmin(scores));pred=shifted(candidates[best]/1000);zero=shifted(0);zero_bias=np.median(o[train]-zero[train],axis=0)
    near=candidates[np.array(scores)<=scores[best]*1.1+.05]
    return dict(role='TIMING_OFFSET_CANDIDATE_ONLY',qualified=False,candidate_delay_ms=float(candidates[best]),spatial_bias_px=biases[best].tolist(),
       training_rms_px=float(scores[best]),held_out_rms_px=rms(pred[held]+biases[best]-o[held]),held_out_zero_delay_rms_px=rms(zero[held]+zero_bias-o[held]),
       near_best_span_ms=float(np.ptp(near)),search_boundary=bool(best in (0,len(candidates)-1)),motion_displacement_px=displacement,
       observed_points=len(to),search_ms=candidates.tolist(),training_rms_curve_px=scores,
       note='Interleaved held-out frames check fit consistency; independent speed/trajectory and physical feature checks are still required. Does not set qualified=true.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--maximum-ms',type=int,default=250);a=p.parse_args(argv)
    if a.output.exists():p.error('output exists')
    d=json.loads(a.input.read_text());r=estimate_lag(d['predicted_ns'],d['predicted_uv'],d['observed_ns'],d['observed_uv'],maximum_ms=a.maximum_ms)
    a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ('search_ms','training_rms_curve_px')},indent=2))

if __name__=='__main__':main()
