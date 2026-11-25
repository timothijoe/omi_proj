"""Reward objectives, source provenance and rule takeover semantics."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from omi_hil_rl.hil.config import HILConfig
from omi_hil_rl.hil.networks import SAC,VERSION
from omi_hil_rl.training.contact_study_env import potential_reward,StudyConfig
from omi_hil_rl.training.contact_intervention_study import Takeover,intervention_batch
from omi_hil_rl.training.shapeforge_config import ShapeForgeConfig
from omi_hil_rl.training.transition_replay import TransitionReplay,CONTRACT_KEYS
from omi_hil_rl.training.read_only_study_replay import ReadOnlyStudyReplay


def test_potential_shaping_preserves_success_over_early_failure_and_stalling():
    gamma=.995
    def discounted(phi,terminal,success):
        rewards=[potential_reward(phi[i],phi[i+1],terminated=terminal and i==len(phi)-2,
            success=success and i==len(phi)-2,gamma=gamma) for i in range(len(phi)-1)]
        return np.dot(gamma**np.arange(len(rewards)),rewards)
    success=discounted(np.linspace(-.56,0,176),True,True)
    early_failure=discounted([-.56,-.57],True,False)
    wait=discounted([-.56]*351,False,False)
    assert success>wait>early_failure
    assert potential_reward(-.5,-.5,terminated=False,success=False)>potential_reward(-.5,-.6,terminated=False,success=False)
    # True terminals zero the potential; truncation retains it for bootstrap.
    assert potential_reward(-.5,-.2,terminated=True,success=False)!=potential_reward(-.5,-.2,terminated=False,success=False)


def test_scripted_intervention_survives_reopen_overwrite_and_samples_executed_action(tmp_path):
    cfg=StudyConfig(ShapeForgeConfig('unused','scene','manifest',task='sim-contact-insertion-v1'))
    c=cfg.replay_contract();obs={k:np.zeros(v['shape'],dtype=v['dtype']) for k,v in c['observations'].items()}
    obs['history_mask'][-1]=1;obs['camera_mask'][-1]=1
    def record(step,source,action):
        return dict({k:c[k] for k in CONTRACT_KEYS},episode='one',step=step,observation_time_ns=1+step*100000000,
            next_observation_time_ns=1+(step+1)*100000000,observation=obs,next_observation=obs,
            executed_action=np.full(6,action,np.float32),action_source=source,reward=.1,terminated=False,truncated=False)
    with TransitionReplay(tmp_path/'replay',c,2,prefetch=False) as r:
        r.append(record(0,'scripted_intervention',-.25));r.append(record(1,'policy',.75))
        assert r.metadata(0)['action_source']=='scripted_intervention'
        assert r.buffer.stream_counts()['demonstration']==0
        np.testing.assert_allclose(intervention_batch(r,4).actions.numpy(),-.25)
        with pytest.raises(BlockingIOError):ReadOnlyStudyReplay(tmp_path/'replay',c)
    before={f.name:f.read_bytes() for f in (tmp_path/'replay').iterdir() if f.is_file()}
    with ReadOnlyStudyReplay(tmp_path/'replay',c) as a,ReadOnlyStudyReplay(tmp_path/'replay',c) as b:
        assert a.size()==b.size()==2
        np.testing.assert_allclose(intervention_batch(a,2).actions.numpy(),-.25)
        assert b.sample(3).actions.shape==(3,6)
    assert before=={f.name:f.read_bytes() for f in (tmp_path/'replay').iterdir() if f.is_file()}
    with TransitionReplay.reopen(tmp_path/'replay',expected_contract=c,prefetch=False) as r:
        assert r.metadata(0)['action_source']=='scripted_intervention'
        r.append(record(2,'policy',.5))
        assert intervention_batch(r,1) is None
    c['config']['transport']='ros'
    with TransitionReplay(tmp_path/'real',c,2,prefetch=False) as r:
        with pytest.raises(ValueError,match='action_source'):r.append(record(0,'scripted_intervention',0))


def test_takeover_hysteresis_uses_explicit_source_and_releases():
    metrics=dict(insertion_depth_mm=-5,lateral_error_mm=.4,alignment_angle_rad=.0001,contact_force_N=0)
    env=SimpleNamespace(measurements=lambda:metrics)
    gate=Takeover()
    # Stub only the expert's command; exercise arbitration state and thresholds.
    gate.teacher=SimpleNamespace(reset=lambda:None,previous=np.zeros(6),act=lambda env:(np.zeros(6),{'phase':'align'}))
    _,source,_=gate.choose(env,np.ones(6)*.1)
    assert source=='scripted_intervention'
    metrics['lateral_error_mm']=.05
    for _ in range(10):action,source,_=gate.choose(env,np.ones(6)*.1)
    assert source=='policy'
    np.testing.assert_allclose(action,.1)


def test_sac_rotation_anchor_is_applied_and_survives_checkpoint():
    torch.set_num_threads(1);torch.manual_seed(8)
    recipe={'encoder':'synthetic-test'};contract=HILConfig().replay_contract()
    weights=[1,1,1,10,10,10]
    agent=SAC(recipe,contract,freeze_encoder=True,bc_weight=1,critic_actor_ratio=1,bc_axis_weights=weights)
    agent.initialize_bc(dict(version=VERSION,recipe=recipe,contract=contract,actor=agent.actor.state_dict()))
    obs={'state':torch.zeros(2,10,14),'tactile':torch.zeros(2,10,10,16,24)}
    labels=torch.tensor([[0.,0,0,.8,.8,.8]]*2)
    with torch.no_grad():expected=float(((agent.actor.sample(obs,True)[0]-labels).square()*torch.tensor(weights)).mean())
    batch=SimpleNamespace(observations=obs,next_observations=obs,actions=labels,rewards=torch.zeros(2,1),dones=torch.ones(2,1))
    metrics=agent.update(batch,demonstration_batch=batch)
    assert metrics['bc_loss']==pytest.approx(expected,rel=1e-5)
    restored=SAC.restore(agent.checkpoint(),expected_contract=contract)
    assert restored.bc_axis_weights==weights
    with pytest.raises(ValueError,match='axis weights'):SAC(recipe,contract,bc_axis_weights=[1]*5)
