import numpy as np
import pytest

from adas.controllers import NO_LEAD
from adas.safety import safe_policy


def throttle(obs):
    return np.array([0.0, 1.0])


def obs(speed, gap, rel):
    return np.array([0, 0, speed / 30, 0, 0, 0, gap / 120, rel / 15], dtype=np.float32)


def test_leaves_free_road_alone():
    free = np.array([0, 0, 0.5, 0, 0, 0, 1.0, 0], dtype=np.float32)
    assert safe_policy(throttle)(free)[1] == 1.0


def test_brakes_hard_when_close_and_closing():
    assert safe_policy(throttle)(obs(20, 10, -15))[1] == -1.0


def test_far_lead_at_same_speed_keeps_throttle():
    assert safe_policy(throttle)(obs(10, 100, 0))[1] == 1.0


def test_never_raises_a_braking_request():
    def brake(o):
        return np.array([0.0, -1.0])

    for gap in (5, 30, 100):
        assert safe_policy(brake)(obs(20, gap, -5))[1] == -1.0


def test_steering_is_untouched():
    def steer(o):
        return np.array([0.7, 1.0])

    assert safe_policy(steer)(obs(20, 10, -15))[0] == 0.7


def test_does_not_mutate_policy_output():
    out = np.array([0.0, 1.0])
    safe_policy(lambda o: out)(obs(20, 10, -15))
    assert out[1] == 1.0


def test_smaller_gap_never_allows_more_throttle():
    f = safe_policy(throttle)
    cmds = [f(obs(15, g, -3))[1] for g in (10, 20, 40, 80)]
    assert cmds == sorted(cmds)


def test_stopped_car_behind_stopped_lead_with_room_can_creep():
    assert safe_policy(throttle)(obs(0, 50, 0))[1] > 0


def test_command_stays_in_range():
    f = safe_policy(throttle)
    for speed in (0, 5, 20, 30):
        for gap in (1, 10, 60):
            assert -1.0 <= f(obs(speed, gap, -5))[1] <= 1.0


# Safe behaviour expected from the other ADAS agent's files. Strict xfail while they are
# unchanged: when one is fixed, the test errors and the mark should be removed.
import pytest  # noqa: E402

from adas import mpc  # noqa: E402

NAN_OBS = np.full(8, np.nan, dtype=np.float32)


def test_mpc_brakes_on_nan_observation():
    out = mpc.policy(NAN_OBS)
    assert np.all(np.isfinite(out)) and out[1] <= 0.0


def test_filter_brakes_on_nan_gap():
    o = np.array([0, 0, 0.5, 0, 0, 0, np.nan, 0], dtype=np.float32)
    assert safe_policy(throttle)(o)[1] <= 0.0


def test_filter_rejects_zero_brake_when_built():
    with pytest.raises(ValueError):
        safe_policy(throttle, brake=0.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_observation_brakes_and_hides_the_bad_values_from_the_driver(bad):
    def checks(o):
        assert np.all(np.isfinite(o)), "driver must not see a bad value"
        return np.array([0.3, 1.0])

    o = obs(20, 50, 0)
    o[6] = bad
    action = safe_policy(checks)(o)
    assert action[0] == 0.3 and action[1] < 0  # keeps steering, but brakes

@pytest.mark.parametrize("bad", [dict(brake=0.0), dict(brake=-1.0), dict(alpha=0.0), dict(min_gap=-1.0)])
def test_rejects_bad_arguments(bad):
    with pytest.raises(ValueError):
        safe_policy(throttle, **bad)


def test_filter_and_driver_agree_on_when_a_lead_is_seen():
    o = obs(20, 120, -15)
    o[6] = NO_LEAD
    assert safe_policy(throttle)(o)[1] == 1.0
