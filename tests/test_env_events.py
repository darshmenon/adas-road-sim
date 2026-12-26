import numpy as np
import pytest

from adas.env import CAR_LENGTH, DT, AdasEnv, Scenario
from adas.road import Road


def road():
    return Road([(1000.0, 0.0)])


def run(env, seconds, action=(0.0, 0.0)):
    for _ in range(int(round(seconds / DT))):
        env.step(np.array(action))


def make(**kw):
    env = AdasEnv(Scenario(road=road(), **kw))
    env.reset(seed=0)
    return env


def test_no_lead_without_events():
    env = make()
    assert env.gap is None
    run(env, 1.0)
    assert env.gap is None


def test_lead_keeps_speed_before_event():
    env = make(lead_gap=50.0, lead_speed=10.0, lead_events=[(2.0, -5.0, 0.0)])
    run(env, 1.0)
    assert env.lead_v == pytest.approx(10.0)


def test_lead_brakes_after_event_start():
    env = make(lead_gap=50.0, lead_speed=10.0, lead_events=[(1.0, -5.0, 0.0)])
    run(env, 2.0)  # one second of braking at 5 m/s^2
    assert env.lead_v == pytest.approx(5.0, abs=0.3)


def test_lead_stops_at_min_speed_and_stays():
    env = make(lead_gap=50.0, lead_speed=10.0, lead_events=[(0.0, -5.0, 0.0)])
    run(env, 4.0)
    assert env.lead_v == 0.0
    s = env.lead_s
    run(env, 1.0)
    assert env.lead_s == s


def test_lead_stops_at_nonzero_min_speed():
    env = make(lead_gap=50.0, lead_speed=10.0, lead_events=[(0.0, -5.0, 4.0)])
    run(env, 4.0)
    assert env.lead_v == pytest.approx(4.0)


def test_initial_gap_is_bumper_to_bumper():
    env = make(lead_gap=30.0, lead_speed=10.0)
    assert env.gap == pytest.approx(30.0)
    assert env.lead_s == pytest.approx(30.0 + CAR_LENGTH)


def test_cut_in_absent_before_trigger_time():
    env = make(cut_in=(1.0, 15.0, 8.0))
    run(env, 0.9)
    assert env.gap is None


def test_cut_in_appears_at_trigger_time_with_gap_and_speed():
    env = make(ego_speed=0.0, cut_in=(1.0, 15.0, 8.0))
    run(env, 1.0 + DT)
    assert env.gap is not None
    assert env.lead_v == pytest.approx(8.0)
    # the lead moved one step after the car appeared only if the event had already fired
    assert env.gap == pytest.approx(15.0, abs=8.0 * DT + 1e-6)


def test_cut_in_happens_only_once():
    env = make(ego_speed=0.0, cut_in=(1.0, 15.0, 8.0))
    run(env, 1.5)
    s = env.lead_s
    run(env, 1.0)
    assert env.lead_s == pytest.approx(s + 8.0 * 1.0, abs=8.0 * DT)


def test_observation_sees_cut_in_gap():
    env = make(ego_speed=0.0, cut_in=(0.5, 20.0, 5.0))
    run(env, 0.5 + DT)
    obs = env._obs()
    assert obs[6] == pytest.approx(20.0 / 120.0, abs=0.01)


def test_collision_flagged_when_ego_reaches_stopped_lead():
    env = make(ego_speed=10.0, lead_gap=5.0, lead_speed=0.0)
    info = None
    for _ in range(100):
        *_, terminated, _, info = (*env.step(np.array([0.0, 0.0])),)
        if terminated:
            break
    assert info["collision"]


def test_zero_speed_limit_does_not_crash_reward():
    env = make(set_speed=10.0, speed_limits=[(0.0, 0.0)])
    _, reward, *_ = env.step(np.array([0.0, 0.0]))
    assert np.isfinite(reward)


def test_speed_limits_given_out_of_order_still_apply_by_position():
    env = make(speed_limits=[(300.0, 22.0), (100.0, 14.0)])
    assert env.speed_limit is None
    env.s = 150.0
    assert env.speed_limit == 14.0
    env.s = 350.0
    assert env.speed_limit == 22.0


def test_speed_limits_sorted_once_per_reset():
    env = make(speed_limits=[(300.0, 22.0), (100.0, 14.0)])
    assert env._limits == [(100.0, 14.0), (300.0, 22.0)]
