import pytest
from omi_hil_rl.hil.insertion_task import InsertionAssessment,InsertionAssessmentConfig


def measurement(depth, **changes):
    row=dict(insertion_depth_mm=depth,lateral_error_mm=.01,alignment_angle_rad=.0001,
             contact_force_mean_N=0.,contact_force_N=0.,step_peak_penetration_mm=0.,
             control_box_overlap_mm=0.,step_any_module_contact=False,step_any_shoulder_contact=False,
             force_signal_kind='simulation_contact_impulse_norm_sum_mean')
    row.update(changes)
    return row


def enter(task):
    return [task.update(measurement(d)) for d in (1.,2.,3.,4.,5.)][-1]


def test_misaligned_entry_cannot_be_bypassed_by_deep_position():
    task=InsertionAssessment(51.28)
    for depth in (1.,2.,3.,4.,5.):
        row=task.update(measurement(depth,lateral_error_mm=.4))
        assert not row['entry_qualified'] and not row['is_success']
    row=task.update(measurement(6.2,lateral_error_mm=.4))
    assert row['failed'] and row['failure_reason']=='entrance_not_qualified'
    for _ in range(4):assert task.update(measurement(20.))['failed']


def test_internal_small_contact_and_point_wave_are_not_terminal():
    task=InsertionAssessment(51.28);assert enter(task)['entry_qualified']
    row=task.update(measurement(20.,step_peak_penetration_mm=.0513,
                               contact_force_N=15.,contact_force_mean_N=.2))
    assert not row['failed'] and not row['is_success']
    assert row['legacy_point_guard_would_stop'] and row['legacy_force_guard_would_stop']


def test_real_overlap_and_persistent_load_remain_failures():
    task=InsertionAssessment(51.28);enter(task)
    row=task.update(measurement(20.,control_box_overlap_mm=.11))
    assert row['failure_reason']=='geometric_overlap'
    task.reset();enter(task)
    for index in range(5):
        row=task.update(measurement(20.+index*.1,contact_force_mean_N=25.))
        assert row['failed']==(index==4)


def test_blocked_contact_requests_recovery_without_success():
    task=InsertionAssessment(51.28)
    for _ in range(10):
        row=task.update(measurement(0.,lateral_error_mm=1.,step_any_module_contact=True,
                                   step_peak_penetration_mm=.056))
    assert row['recovery_required'] and not row['failed'] and not row['is_success']
    row=task.update(measurement(-5.))
    assert not row['entry_qualified'] and not row['is_success']
    assert enter(task)['entry_qualified']


def test_seating_requires_qualification_contact_and_stability():
    task=InsertionAssessment(51.28);enter(task)
    for d in (51.28,51.28,51.28,51.28):
        row=task.update(measurement(d,step_any_shoulder_contact=True,step_peak_penetration_mm=.0513))
    assert row['is_success'] and not row['failed']
    task.reset()
    assert task.update(measurement(51.28,step_any_shoulder_contact=True))['failed']


def test_no_contact_or_withdrawal_is_not_insertion_success():
    task=InsertionAssessment(51.28);enter(task)
    for _ in range(5):assert not task.update(measurement(51.28))['is_success']
    for _ in range(5):assert not task.update(measurement(-5.),withdrawing=True)['is_success']


def test_force_definition_is_explicit():
    task=InsertionAssessment(51.28)
    with pytest.raises(ValueError,match='convention'):
        task.update(measurement(0.,force_signal_kind='uncalibrated_other_sensor'))


def test_entrance_and_interior_use_distinct_limits():
    task=InsertionAssessment(51.28)
    assert task.update(measurement(2.,step_peak_penetration_mm=.09))['failed']
    task.reset();enter(task)
    assert not task.update(measurement(20.,step_peak_penetration_mm=.09))['failed']
    task.reset()
    for i in range(3):row=task.update(measurement(2.+i*.1,contact_force_mean_N=6.))
    assert row['failure_reason']=='persistent_contact_load'
    task.reset();enter(task)
    for i in range(6):assert not task.update(measurement(20.+i*.1,contact_force_mean_N=6.))['failed']


def test_load_duration_counter_restarts_when_phase_changes():
    task=InsertionAssessment(51.28);enter(task)
    for depth in (1.3,1.2,1.1,1.01):
        assert not task.update(measurement(depth,contact_force_mean_N=25.),withdrawing=True)['failed']
    row=task.update(measurement(.99,contact_force_mean_N=6.),withdrawing=True)
    assert not row['failed'] and row['force_high_samples']==1


def test_good_samples_must_be_observed_within_entrance_interval():
    task=InsertionAssessment(51.28)
    for depth in (5.2,5.4,5.6):
        assert not task.update(measurement(depth))['entry_qualified']
    assert task.update(measurement(6.1))['failed']
