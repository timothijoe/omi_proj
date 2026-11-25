"""Scripted origins stay out of human replay; split and batch semantics survive."""
import json

import numpy as np
import pytest
import torch

from omi_hil_rl.hil.config import HILConfig
from omi_hil_rl.hil.exchange import EpisodeSpool, read_episode
from omi_hil_rl.hil.observation_storage import FrameWriter
from omi_hil_rl.training.shapeforge_config import ShapeForgeConfig, sha256
from omi_hil_rl.training.scripted_demonstrations import ScriptedDemonstrations, mixed_batch
from omi_hil_rl.training.transition_replay import TransitionReplay


def make_data(root, success=True):
    contract = ShapeForgeConfig("unused", "scene", "manifest", 1).replay_contract()
    obs = {k: np.zeros(v["shape"], dtype=v["dtype"]) for k, v in contract["observations"].items()}
    obs["history_mask"][-1] = 1
    obs["camera_mask"][-1] = 1
    root.mkdir(exist_ok=True)
    rows=[]
    for index, split in enumerate(("training", "validation", "test")):
        name=f"rule_{index:06d}"
        spool=EpisodeSpool(root,name,contract,origin="scripted_demo",policy_version=-1,
                           frame_writer=FrameWriter(root/f"frames_{index}"))
        spool.append(obs,obs,float(success),True,False,dict(episode=name,step=0,
            observation_time_ns=1,next_observation_time_ns=100_000_001,action_source="scripted",
            command_status="accepted_simulation_servo_target",executed_action=np.ones(6,np.float32)*.25,
            is_success=success))
        if not success:
            with pytest.raises(ValueError, match="only successful"):
                spool.finish(True)
        spool.finish(success)
        if success:
            rows.append(dict(episode=name,split=split,ready_sha256=sha256(spool.directory/"ready.json"),
                             sample_sha256=[sha256(spool.directory/"000000.npz")]))
    (root/"dataset.json").write_text(json.dumps(dict(version="shapeforge-scripted-demonstrations-v1",contract=contract,episodes=rows)))
    return contract


def test_scripted_provenance_split_mixing_and_human_replay_rejection(tmp_path):
    contract=make_data(tmp_path/"dataset")
    train=ScriptedDemonstrations(tmp_path/"dataset",contract)
    validation=ScriptedDemonstrations(tmp_path/"dataset",contract,split="validation")
    assert set(train.episode_ids).isdisjoint(validation.episode_ids)
    batch=train.sample(2)
    combined=mixed_batch(batch,train.sample(3))
    assert combined.actions.shape==(5,6) and combined.dones.sum()==5
    assert not combined.observations["state"].any()
    with TransitionReplay(tmp_path/"ordinary_replay",contract,2,prefetch=False) as replay:
        with pytest.raises(ValueError,match="action_source"):
            replay.append(train.records[0])
        assert replay.buffer.size()==0
        assert replay.buffer.stream_counts()["demonstration"]==0


def test_failure_cannot_become_rule_demo_and_real_contract_cannot_use_origin(tmp_path):
    contract=make_data(tmp_path/"failed",success=False)
    assert len(list((tmp_path/"failed").glob("episodes/*/discarded.json")))==3
    assert not list((tmp_path/"failed").glob("episodes/*/ready.json"))
    with pytest.raises(ValueError,match="no successful"):
        ScriptedDemonstrations(tmp_path/"failed",contract)
    with pytest.raises(ValueError,match="isolated"):
        EpisodeSpool(tmp_path,"fake",HILConfig().replay_contract(),origin="scripted_demo")


def test_mutated_demonstrations_and_overlapping_splits_are_rejected(tmp_path):
    contract=make_data(tmp_path/"dataset")
    path=tmp_path/"dataset"/"dataset.json"
    data=json.loads(path.read_text());data["episodes"].append(data["episodes"][0])
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="overlapping"):
        ScriptedDemonstrations(tmp_path/"dataset",contract)
    data["episodes"].pop();path.write_text(json.dumps(data))
    sample=tmp_path/"dataset"/"episodes"/"rule_000000"/"000000.npz"
    sample.write_bytes(sample.read_bytes()+b"changed")
    with pytest.raises(ValueError,match="transition changed"):
        ScriptedDemonstrations(tmp_path/"dataset",contract)


def test_lazy_demonstrations_match_eager_without_retaining_windows(tmp_path):
    c=make_data(tmp_path/'data')
    eager=ScriptedDemonstrations(tmp_path/'data',c)
    lazy=ScriptedDemonstrations(tmp_path/'data',c,lazy=True)
    assert lazy.episode_ids==eager.episode_ids and len(lazy)==len(eager)
    left,right=eager.batch([0]),lazy.batch([0])
    assert torch.equal(left.actions,right.actions)
    for key in left.observations:assert torch.equal(left.observations[key],right.observations[key])
    assert not isinstance(lazy.records,list)


def test_setup_prefix_is_audited_but_not_used_as_expert_action(tmp_path):
    root=tmp_path/'data';root.mkdir()
    c=ShapeForgeConfig('unused','scene','manifest',2).replay_contract()
    obs={k:np.zeros(v['shape'],dtype=v['dtype']) for k,v in c['observations'].items()}
    spool=EpisodeSpool(root,'case',c,origin='scripted_demo',policy_version=-1)
    for step,role in enumerate(['setup','expert']):
        spool.append(obs,obs,0.,step==1,False,dict(episode='case',step=step,action_source='scripted',
            command_status='accepted',executed_action=np.ones(6,np.float32)*(1 if step==0 else .1),
            is_success=step==1,observation_time_ns=1+step*100_000_000,next_observation_time_ns=1+(step+1)*100_000_000,
            command_audit=dict(demonstration_role=role)))
    spool.finish(True)
    item=dict(episode='case',split='training',supervised_from_step=1,
              ready_sha256=sha256(spool.directory/'ready.json'),sample_sha256=[sha256(spool.directory/f'{i:06d}.npz') for i in range(2)])
    manifest=dict(version='shapeforge-scripted-demonstrations-v2',contract=c,episodes=[item])
    (root/'dataset.json').write_text(json.dumps(manifest))
    for lazy in [False,True]:
        data=ScriptedDemonstrations(root,c,lazy=lazy);assert len(data)==1
        np.testing.assert_allclose(data.records[0]['executed_action'],.1)
    item['supervised_from_step']=0;(root/'dataset.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='role'):ScriptedDemonstrations(root,c,lazy=True)
