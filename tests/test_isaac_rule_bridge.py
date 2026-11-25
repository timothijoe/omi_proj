import copy,json,socket
import numpy as np
import pytest

from omi_hil_rl.training.isaac_client import make_contract
from omi_hil_rl.training.sim_feedback_contract import supported_rule_simulation
from omi_hil_rl.training.transition_replay import TransitionReplay,CONTRACT_KEYS
from omi_hil_rl.hil.exchange import EpisodeSpool
from omi_shapeforge.sim.isaac_ipc import send,receive


def contract(tmp_path):
    import hashlib
    source=tmp_path/'source';source.mkdir();(source/'transfer.json').write_text('{}')
    metadata=dict(transfer_sha256=hashlib.sha256(b'{}').hexdigest(),rendered=True,projection={},wrist_roi=[766,566,1155,955],
        wrist_sampling='test',physics_dt=.0002,current_assets=['WG-DAIMON-OBS-r10','OM-001/V4 r08'])
    return make_contract(source,metadata)


def test_isaac_rules_require_explicit_contract_and_remain_nonhuman(tmp_path):
    c=contract(tmp_path);assert supported_rule_simulation(c)
    obs={k:np.zeros(s['shape'],dtype=s['dtype']) for k,s in c['observations'].items()}
    row={k:c[k] for k in CONTRACT_KEYS};row.update(episode='online_1',step=0,observation_time_ns=1,next_observation_time_ns=100_000_001,
        observation=obs,next_observation=obs,executed_action=np.zeros(6,np.float32),action_source='scripted_intervention',
        reward=.1,terminated=False,truncated=True,episode_success=False)
    with TransitionReplay(tmp_path/'replay',c,2,prefetch=False) as replay:
        replay.append(row);assert replay.metadata(0)['action_source']=='scripted_intervention'
        assert not replay.buffer.human_mask[0];assert replay.buffer.online_mask[0]
        assert replay.buffer.sample(1).dones.item()==0.,'time limit must bootstrap'
    with TransitionReplay.reopen(tmp_path/'replay',expected_contract=c,prefetch=False) as replay:
        assert replay.metadata(0)['action_source']=='scripted_intervention'
    for transport in ['ros','fake','unknown']:
        bad=copy.deepcopy(c);bad['config']['transport']=transport
        assert not supported_rule_simulation(bad)
        with pytest.raises(ValueError,match='isolated'):EpisodeSpool(tmp_path,f'bad_{transport}',bad,origin='scripted_demo')
    bad=copy.deepcopy(c);bad['config']['rule_feedback']=False
    assert not supported_rule_simulation(bad)


def test_numpy_rpc_roundtrip_without_pickle():
    left,right=socket.socketpair()
    try:
        arrays={'rgb':np.arange(27,dtype=np.uint8).reshape(3,3,3),'action':np.arange(6,dtype=np.float32)}
        send(left,{'command':'step','ok':True},arrays);metadata,actual=receive(right)
        assert metadata=={'command':'step','ok':True}
        for key in arrays:np.testing.assert_array_equal(actual[key],arrays[key]);assert actual[key].dtype==arrays[key].dtype
    finally:left.close();right.close()


def test_runtime_recipe_is_bound_and_horizon_mismatch_rejected(tmp_path):
    c=contract(tmp_path)
    meta=dict(transfer_sha256=c['config']['transfer_sha256'],rendered=True,
        projection={},wrist_roi=c['wrist_roi'],wrist_sampling='test',physics_dt=.0001,
        current_assets=c['source_assets'],execution_config=dict(max_steps=600,
            physics_dt=.0001,teacher_min_step_mm=.05,target_overtravel_mm=.1))
    with pytest.raises(ValueError,match='horizons differ'):
        make_contract(tmp_path/'source',meta,350)
    new=make_contract(tmp_path/'source',meta,600)
    assert new['execution_config']==meta['execution_config']
    assert new['teacher_approach']['target_overtravel_mm']==.1
    assert new['teacher_approach']['applies_only_to_teacher']


def test_staged_assessment_has_a_distinct_reward_contract(tmp_path):
    from dataclasses import asdict
    from omi_hil_rl.hil.insertion_task import InsertionAssessmentConfig
    old=contract(tmp_path)
    meta=dict(transfer_sha256=old['config']['transfer_sha256'],rendered=True,projection={},
        wrist_roi=old['wrist_roi'],wrist_sampling='test',physics_dt=.0002,current_assets=old['source_assets'],
        execution_config=dict(max_steps=350,teacher_min_step_mm=.05,target_overtravel_mm=.1,
                              insertion_assessment=asdict(InsertionAssessmentConfig())))
    new=make_contract(tmp_path/'source',meta)
    assert new['reward_contract'] != old['reward_contract']
    assert new['force_stop_N'] is None
    assert new['task_assessment']['entry_mean_force_N'] < new['task_assessment']['interior_mean_force_N']


def test_recovery_execution_recipe_is_distinct_from_previous_staged_worker(tmp_path):
    old=contract(tmp_path)
    meta=dict(transfer_sha256=old['config']['transfer_sha256'],rendered=True,projection={},
        wrist_roi=old['wrist_roi'],wrist_sampling='test',physics_dt=.0002,current_assets=old['source_assets'],
        execution_config=dict(max_steps=350,teacher_min_step_mm=.05,target_overtravel_mm=.1,
            insertion_assessment={'version':'entry-strict-interior-tolerant-v1'},
            recovery_controller={'version':'retreat-align-reenter-v1','max_attempts':2,'phase_max_steps':450}))
    new=make_contract(tmp_path/'source',meta)
    assert new['intervention_contract']=='isaac-staged-recovery-ownership-v1'
    assert new['execution_config']['recovery_controller']==new['recovery_controller']
    assert 'recovery_controller' not in old
