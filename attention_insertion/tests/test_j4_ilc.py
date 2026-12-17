"""Hardware-free checks of the J4 learning table against a plant with lag and an angle-locked ripple."""
import numpy as np
import pytest

from attention_insertion.tools import j4_ilc as ilc
from attention_insertion.tools import j4_sweep as sweep

Q0 = -97.8
SPEED = 4.


def ripple(angle, direction):
    """Deviation at orders 2, 4 and 8 of the 3.6 deg motor revolution, larger going negative."""
    phase = 2 * np.pi * angle / ilc.MOTOR_REV_DEG
    scale = np.where(direction < 0, 1.5, 1.)
    return scale * (.02 * np.sin(2 * phase + .3) + .008 * np.sin(4 * phase) + .006 * np.cos(8 * phase))


def plant(target, correction, lag_s=.1, rate=ilc.RATE):
    """The arm follows the sent target one lag later, plus the ripple at the angle it is at."""
    lag = int(lag_s * rate)
    sent = target + correction
    q = np.r_[np.full(lag, sent[0]), sent[:-lag]]
    v = np.gradient(target)
    direction = np.r_[np.full(lag, 1.), np.where(v < 0, -1., 1.)[:-lag]]
    return q + ripple(q, direction)


def path(speed=SPEED):
    return np.array(sweep.offsets(10., speed, .6, 1., 3))


def rms(target, q):
    return np.mean([ilc.deviation(target, q, first, last).std() for _, first, last in ilc.segments(target)])


def run(table, offsets, speed=SPEED):
    target = Q0 + offsets
    correction = sweep.table_corrections(table, Q0, offsets, speed) if table else np.zeros(len(offsets))
    return target, plant(target, correction)


def test_learning_converges_with_lag():
    offsets, table = path(), None
    errors = []
    for _ in range(4):
        target, q = run(table, offsets)
        errors.append(rms(target, q))
        table = ilc.learn(target, q, previous=table)
    target, q = run(table, offsets)
    errors.append(rms(target, q))
    assert errors[-1] < .25 * errors[0]
    assert errors[1] < errors[0]


def test_correction_is_zero_when_standing_and_follows_ramps():
    offsets, table = path(), None
    target, q = run(None, offsets)
    table = ilc.learn(target, q)
    correction = sweep.table_corrections(table, Q0, offsets, SPEED)
    standing = np.abs(np.gradient(offsets)) < 1e-9
    assert np.all(correction[standing] == 0.)
    assert np.abs(correction).max() > .005


def test_table_refused_when_too_large():
    offsets = path()
    target, q = run(None, offsets)
    table = ilc.learn(target, q)
    for entry in table['directions'].values():
        entry['correction_deg'] = [.5] * len(entry['correction_deg'])
    with pytest.raises(sweep.Abort):
        sweep.table_corrections(table, Q0, offsets, SPEED)


def test_learned_correction_stays_within_limit():
    offsets = path()
    target = Q0 + offsets
    table = ilc.learn(target, plant(target, np.zeros(len(offsets))) * 1.)
    for entry in table['directions'].values():
        assert np.abs(entry['correction_deg']).max() <= ilc.MAX_CORRECTION


class Recorder:
    last_return = 0

    def __init__(self):
        self.sent = []

    def set_joint_cmd_pose(self, arm, joints):
        self.sent.append(list(joints))
        return True

    def subscribe(self):
        return dict(states=[dict(err_code=0)])

    def load_feedback(self, index):
        return dict(q_deg=list(self.sent[-1]))


def test_stream_adds_correction_but_logs_ideal_target():
    q0 = [80., -60., -65., -97., -30., -2., 11.]
    now = [0.]

    def sleep(seconds):
        now[0] += max(seconds, 1e-4)
    robot, log = Recorder(), []
    sweep.stream(robot, q0, [0., 0.], log.append, clock=lambda: now[0], sleep=sleep, correction=[.01, .02])
    assert robot.sent[1][sweep.JOINT] == pytest.approx(-96.98)
    assert log[1]['target_deg'][sweep.JOINT] == -97.
    assert log[1]['sent_deg'][sweep.JOINT] == pytest.approx(-96.98)
