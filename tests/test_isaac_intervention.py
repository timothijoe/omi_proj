from types import SimpleNamespace
import pytest
from omi_hil_rl.training.isaac_intervention import Gate


def state(**changes):
    value = dict(insertion_depth_mm=10., lateral_error_mm=.01, alignment_angle_rad=.001,
                 contact_force_N=0., contact_force_mean_N=0., active_mean_force_limit_N=20.)
    value.update(changes)
    return value


def client(staged=True):
    return SimpleNamespace(metadata=dict(execution_config=dict(recovery_controller={'version': 'test'}) if staged else {}),
                           teacher=lambda: ('rule', {'privileged_state': True}))


def test_gate_holds_through_retreat_alignment_and_reentry():
    gate = Gate(); env = client()
    for _ in range(8):assert gate.choose(env, state(), 'proposal')[1] == 'scripted_intervention'
    assert gate.choose(env, state(), 'proposal')[1] == 'policy'
    assert gate.choose(env, state(recovery_required=True), 'proposal')[1] == 'scripted_intervention'
    for stage in ('retreat', 'align_outside', 'reinsert'):
        for _ in range(10):
            action, source, audit = gate.choose(env, state(recovery_active=True, recovery_stage=stage), 'proposal')
            assert source == 'scripted_intervention'
            assert 'recovery_in_progress' in audit['reasons']
    assert gate.choose(env, state(recovery_active=False, recovery_completed=1), 'proposal')[1] == 'policy'


def test_staged_interior_force_and_stall_use_task_assessment():
    gate = Gate(); env = client()
    for _ in range(30):
        result = gate.choose(env, state(contact_force_N=17., contact_force_mean_N=6.), 'proposal')
    assert result[1] == 'policy'
    assert gate.choose(env, state(recovery_required=True), 'proposal')[1] == 'scripted_intervention'


def test_legacy_force_gate_is_preserved():
    gate = Gate(); env = client(False)
    for _ in range(30):result = gate.choose(env, state(contact_force_N=7.), 'proposal')
    assert result[1] == 'scripted_intervention' and 'force' in result[2]['reasons']


@pytest.mark.parametrize('flag', ['terminated', 'truncated', 'failed'])
def test_finished_episode_cannot_be_arbitrated(flag):
    with pytest.raises(RuntimeError):Gate().choose(client(), state(**{flag: True}), 'proposal')


def test_strict_entry_holds_until_qualified_and_catches_small_error():
    env=client();env.metadata['execution_config']['entry_guidance']=dict(lateral_takeover_mm=.1,angle_takeover_rad=.0015)
    gate=Gate()
    for _ in range(15):
        assert gate.choose(env,state(insertion_depth_mm=2.,entry_qualified=False),'p')[1]=='scripted_intervention'
    assert gate.choose(env,state(entry_qualified=True),'p')[1]=='policy'
    result=gate.choose(env,state(insertion_depth_mm=3.,entry_qualified=False,lateral_error_mm=.13),'p')
    assert result[1]=='scripted_intervention' and 'lateral' in result[2]['reasons']
