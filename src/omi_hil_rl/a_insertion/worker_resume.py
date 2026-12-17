"""Explicit checkpoint-bound replay/credit continuation; no worker or hardware launch."""
import copy
import hashlib
import json
from pathlib import Path


def _digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _identity(record):
    if (not isinstance(record,dict) or not record.get('episode_id')
            or not isinstance(record.get('sha256'),str) or len(record['sha256'])!=64
            or type(record.get('transitions')) is not int or record['transitions']<1):
        raise ValueError('resume input provenance missing or malformed')
    return record['episode_id'],record['sha256'],record['transitions']


def _validate(state,learner):
    if state.get('schema')!='omi-a-worker-resume-v1' or state.get('contract')!=learner.cfg.fingerprint:
        raise ValueError('resume schema/contract mismatch')
    if state.get('update_mode') not in (None,'critic_only','actor_and_critic'):
        raise ValueError('unknown resume update mode')
    if (type(state.get('learner_updates')) is not int or type(state.get('actor_updates')) is not int
            or state.get('learner_updates')!=learner.updates or state.get('actor_updates')!=learner.actor_updates):
        raise ValueError('resume checkpoint counter mismatch')
    budget=state['budget']
    for k in ['base_updates','accepted','pending','completed','dropped','maximum','ratio']:
        if type(budget.get(k)) is not int or budget[k]<0:raise ValueError('invalid resume budget')
    if budget['ratio']!=learner.cfg.updates_per_transition or budget['maximum']<1 or budget['pending']>budget['maximum']:
        raise ValueError('resume update ratio/capacity mismatch')
    if budget['base_updates']+budget['completed']!=learner.updates:
        raise ValueError('resume completed-credit counter mismatch')
    records=state['records'];identities=[_identity(r) for r in records]
    if len({x[0] for x in identities})!=len(identities):raise ValueError('duplicate resume episode')
    accepted=0
    for r in records:
        n=r.get('credited_updates')
        if type(n) is not int or n not in (0,r['transitions']*budget['ratio']):raise ValueError('invalid episode credit')
        if n:accepted+=r['transitions']
    if accepted!=budget['accepted'] or accepted*budget['ratio']!=budget['completed']+budget['pending']+budget['dropped']:
        raise ValueError('resume credit conservation failed')
    demos=[_identity(r) for r in state['demonstrations']]
    if len({x[0] for x in demos})!=len(demos):raise ValueError('duplicate resume demonstration')


def read_resume_state(path,learner,learner_path,actor_path):
    state=json.loads(Path(path).read_text());_validate(state,learner)
    if state.get('learner_sha256')!=_digest(learner_path) or state.get('actor_sha256')!=_digest(actor_path):
        raise ValueError('resume checkpoint hash mismatch')
    return state


def order_seed_records(loaded,state):
    by_id={episode.metadata['episode_id']:(row,episode,digest) for row,episode,digest in loaded}
    if len(by_id)!=len(loaded) or set(by_id)!={r['episode_id'] for r in state['records']}:
        raise ValueError('resume seeds do not exactly match credited input ledger')
    ordered=[]
    for record in state['records']:
        row,episode,digest=by_id[record['episode_id']]
        if _identity(record)!=(episode.metadata['episode_id'],digest,len(episode.actions)):
            raise ValueError('resume seed hash/length mismatch')
        ordered.append((row,episode,digest))
    return ordered


def restore_engine_state(engine,state,*,allow_actor_enable=False):
    if type(allow_actor_enable) is not bool:raise ValueError('explicit boolean Actor authorization required')
    _validate(state,engine.learner)
    if (state.get('update_mode')=='critic_only' and not getattr(engine,'critic_only',False)
            and not allow_actor_enable):
        raise ValueError('leaving critic-only resume requires explicit Actor authorization')
    if [_identity(r) for r in engine.demo_records]!=[_identity(r) for r in state['demonstrations']]:
        raise ValueError('resume demonstration data/order changed')
    current=list(engine.records.values())
    if [_identity(r) for r in current]!=[_identity(r) for r in state['records']]:
        raise ValueError('resume replay order/provenance mismatch')
    budget=state['budget']
    if budget['maximum']!=engine.budget.maximum:raise ValueError('resume capacity changed')
    # Validate sampler state on a copy before changing the live engine.
    sampler=copy.deepcopy(engine.replay.rng)
    try:sampler.bit_generator.state=state['replay_rng_state']
    except (ValueError,KeyError,TypeError) as exc:raise ValueError('invalid replay RNG state') from exc
    engine.replay.rng.bit_generator.state=sampler.bit_generator.state
    for k in ['accepted','pending','completed','dropped']:setattr(engine.budget,k,budget[k])
    engine.base_updates=budget['base_updates']
    for (key,record),old in zip(engine.records.items(),state['records']):record['credited_updates']=old['credited_updates']


def save_resume_state(engine,learner_path,actor_path,output):
    b=engine.budget;l=engine.learner
    state=dict(schema='omi-a-worker-resume-v1',contract=l.cfg.fingerprint,
        update_mode='critic_only' if getattr(engine,'critic_only',False) else 'actor_and_critic',
        learner_updates=l.updates,actor_updates=l.actor_updates,
        learner_sha256=_digest(learner_path),actor_sha256=_digest(actor_path),
        budget=dict(base_updates=engine.base_updates,accepted=b.accepted,pending=b.pending,
                    completed=b.completed,dropped=b.dropped,maximum=b.maximum,ratio=b.ratio),
        demonstrations=engine.demo_records,records=list(engine.records.values()),
        replay_rng_state=engine.replay.rng.bit_generator.state)
    _validate(state,l)
    from .collection import dump
    dump(output,state)
    return state
