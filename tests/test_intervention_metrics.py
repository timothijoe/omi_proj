import pytest

from omi_hil_rl.hil.intervention_metrics import summarize_interventions


def episode(sources, *, success=False, truncated=False, complete=True):
    return [dict(episode='test', step=i, action_source=source,
                 terminated=complete and not truncated and i == len(sources)-1,
                 truncated=truncated and i == len(sources)-1,
                 is_success=success and i == len(sources)-1)
            for i, source in enumerate(sources)]


def test_handback_can_be_followed_by_task_failure():
    result=summarize_interventions(episode(['policy','scripted_intervention','scripted_intervention','policy']))
    assert result['event_outcomes']=={'returned_to_policy':1}
    assert result['intervention_steps']==2 and result['policy_steps']==2
    assert result['noninitial_events']==1 and not result['episode_success']


def test_initial_human_block_and_terminal_rule_success_are_distinct():
    result=summarize_interventions(episode(['human','human','policy','scripted_intervention'],success=True))
    assert result['initial_events']==1 and result['noninitial_events']==1
    assert result['event_outcomes']=={'returned_to_policy':1,'task_success_while_intervening':1}
    assert result['episode_success']


def test_truncated_and_open_interventions_are_not_success():
    for truncated,complete,expected in [(True,True,'episode_ended_without_success_or_handback'),
                                      (False,False,'open')]:
        result=summarize_interventions(episode(['policy','human'],truncated=truncated,complete=complete))
        assert result['event_outcomes']=={expected:1}
        assert not result['episode_success']


def test_explicit_simulator_field_adapter_and_provider_change():
    rows=episode(['human','scripted_intervention'],success=True)
    for row in rows:
        row['source']=row.pop('action_source');row['episode_success']=row.pop('is_success')
    result=summarize_interventions(rows,source_key='source',success_key='episode_success')
    assert result['event_outcomes']['transferred_to_other_intervention']==1
    assert result['episode_success']


def test_mixed_episodes_or_hidden_terminal_boundaries_are_rejected():
    rows=episode(['policy','human']);rows[0]['episode']='other'
    with pytest.raises(ValueError,match='one episode'):summarize_interventions(rows)
    rows=episode(['policy','human']);rows[0]['terminated']=True
    with pytest.raises(ValueError,match='terminal boundary'):summarize_interventions(rows)
    with pytest.raises(ValueError,match='unknown action source'):
        summarize_interventions(episode(['unlabelled']))
