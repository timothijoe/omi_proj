"""Hardware-free checks of the J4 sweep: path shape, range refusal and the abort conditions."""
import pytest

from attention_insertion.tools import j4_sweep as sweep


Q0 = [80., -60., -65., -97., -30., -2., 11.]


class Robot:
    """Follows the command exactly unless told otherwise."""
    last_return = 0

    def __init__(self, err=0, reject_at=None, follow=lambda target: list(target)):
        self.err, self.reject_at, self.follow = err, reject_at, follow
        self.targets = []

    def set_joint_cmd_pose(self, arm, joints):
        assert arm == 'A'
        if len(self.targets) == self.reject_at:
            return False
        self.targets.append(list(joints))
        return True

    def subscribe(self):
        return dict(states=[dict(err_code=self.err)])

    def load_feedback(self, index):
        assert index == 0
        return dict(q_deg=self.follow(self.targets[-1]))


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 1e-4)


def run(robot, path, clock=None):
    clock = clock or Clock()
    log = []
    sweep.stream(robot, Q0, path, log.append, clock=clock, sleep=clock.sleep)
    return log


def test_path_goes_negative_first_and_returns():
    path = sweep.offsets(10., 4., .6, 1., 3)
    assert min(path) == pytest.approx(-10., abs=1e-6)
    assert max(path) <= 1e-6
    assert path[-1] == pytest.approx(0., abs=1e-6)
    first_moving = next(p for p in path if abs(p) > 1e-9)
    assert first_moving < 0
    assert max(abs(b - a) for a, b in zip(path, path[1:])) * sweep.RATE <= 4. + 1e-6


def test_only_j4_is_commanded():
    robot = Robot()
    log = run(robot, sweep.offsets(5., 4., .6, .2, 1))
    assert len(log) == len(robot.targets)
    for target in robot.targets:
        assert [v for k, v in enumerate(target) if k != sweep.JOINT] == \
            [v for k, v in enumerate(Q0) if k != sweep.JOINT]


def test_range_refused_near_limit():
    sweep.check_range(Q0, 10., (-170., 170.))
    with pytest.raises(sweep.Abort):
        sweep.check_range(Q0, 10., (-110., 170.))


def test_limits_read_from_controller_ini(tmp_path):
    ini = tmp_path / 'robot.ini'
    ini.write_text('[R.A0.L3.BASIC]\nLimitNeg=-150\nLimitPos=20\n')
    assert sweep.joint_limits(ini) == (-150., 20.)


@pytest.mark.parametrize('robot', [
    Robot(err=102),
    Robot(reject_at=3),
    Robot(follow=lambda t: [v + (4. if k == sweep.JOINT else 0.) for k, v in enumerate(t)]),
    Robot(follow=lambda t: [v + (2. if k == 0 else 0.) for k, v in enumerate(t)]),
])
def test_abort_conditions(robot):
    with pytest.raises(sweep.Abort):
        run(robot, [0.] * 10)


def test_late_loop_aborts():
    clock = Clock()

    class Slow(Robot):
        def subscribe(self):
            clock.now += .2
            return super().subscribe()
    with pytest.raises(sweep.Abort):
        run(Slow(), [0.] * 10, clock)
