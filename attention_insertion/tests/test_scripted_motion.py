"""Scripted motion profile: exact stroke length, returns to start, smooth ramps; no robot."""
import numpy as np
import pytest

from attention_insertion.tools.scripted_motion import velocity_profile


def test_profile_strokes_match_amplitude_and_return_to_start():
    rate = 10.
    v = np.array(velocity_profile(20., 8., .6, 1., 3, rate))
    position = np.cumsum(v) / rate
    assert position[-1] == pytest.approx(0., abs=1e-9)
    assert position.max() == pytest.approx(20., abs=.5)          # within one message of travel
    assert np.abs(np.diff(v)).max() < 8. * .5                    # ramps, no speed jumps
    constant = v[np.isclose(np.abs(v), 8.)]
    assert len(constant) > 10                                    # identical messages at constant speed


def test_profile_rejects_too_short_strokes():
    with pytest.raises(ValueError):
        velocity_profile(1., 8., 1., 1., 1, 10.)
