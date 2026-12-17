"""Explicit offline reward relabeling. Raw observations/actions/outcomes stay intact."""
import copy
import numpy as np
from .config import STATE_FIELDS
from .session import Reward,Boundary
from .replay import Episode

SLICES={};offset=0
for name,width,_ in STATE_FIELDS:
    SLICES[name]=slice(offset,offset+width);offset+=width


def force_report(episodes):
    """Summarize trusted successful-data loads; never silently activates thresholds."""
    rows=[];total=0
    for e in episodes:
        if not e.metadata.get('success'):continue
        state=e.observations['state'][:,-1];mask=e.observations['state_mask'][:,-1];total+=len(state)
        valid=mask[:,SLICES['wrench_a']].all(-1)&mask[:,SLICES['force_trusted']].all(-1)&(state[:,SLICES['force_trusted']][:,0]>.5)
        rows.extend(state[valid,SLICES['wrench_a']])
    if not rows:return {'trusted_samples':0,'total_successful_samples':total,'thresholds_activated':False}
    a=np.asarray(rows)
    return {'trusted_samples':len(a),'total_successful_samples':total,'absolute_wrench_quantiles':{str(q):np.quantile(abs(a),q,axis=0).tolist() for q in [.5,.9,.95,.99]},'thresholds_activated':False,
            'note':'Dataset statistics only; not independent force calibration or automatic safety limits.'}


def relabel(episode,cfg):
    episode.validate(cfg);reason=episode.metadata.get('outcome')
    if reason not in ('success','manual_failure','timeout','fault'):raise ValueError('explicit recorded outcome required before relabeling')
    r=Reward(cfg);values=[];components=[];t=episode.metadata['timestamps_ns']
    for i in range(len(episode.actions)):
        x=episode.observations['state'][i+1,-1];m=episode.observations['state_mask'][i+1,-1]
        contact=x[SLICES['contact_score']][0]>=.5
        trusted=bool(m[SLICES['force_trusted']].all() and x[SLICES['force_trusted']][0]>.5 and m[SLICES['wrench_a']].all())
        boundary=Boundary(reason,bool(episode.terminated[i]),bool(episode.truncated[i])) if i==len(episode.actions)-1 else None
        value,parts=r.compute(dt=(t[i+1]-t[i])/1e9,boundary=boundary,contact=contact,
                              contact_valid=bool(m[SLICES['contact_score']].all()),
                              force_a=x[SLICES['wrench_a']][:3],force_trusted=trusted)
        values.append(value);components.append(parts)
    meta=copy.deepcopy(episode.metadata);meta['previous_reward_version']=meta['reward_version'];meta['reward_version']=r.version;meta['reward_components']=components
    return Episode(episode.observations,episode.actions,np.array(values,np.float32),episode.terminated,episode.truncated,episode.human,meta)
