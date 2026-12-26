from dataclasses import replace

import numpy as np
import pytest

from adas.controllers import aeb_needed, lane_change_policy, policy
from adas.env import DT, AdasEnv, Scenario, with_weather
from adas.evaluate import evaluate, evaluate_robust, run_scenario
from adas.lane_change import LANE_CHANGE_SCENARIOS, LaneChangeEnv, run_lane_change
from adas.scenarios import MIN_DISTANCE, SCENARIOS


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario_is_fixed_and_long_enough(name):
    a, b = SCENARIOS[name](), SCENARIOS[name]()
    assert a.name == name
    assert np.array_equal(a.road.curv, b.road.curv)
    assert a.road.length > a.duration * a.set_speed
    assert name in MIN_DISTANCE


@pytest.mark.parametrize("name", ["cruise_slow_lead", "lead_hard_brake", "cut_in",
                                  "stopped_vehicle", "pedestrian_crossing"])
def test_avoidable_with_late_reaction(name):
    """Full braking 0.5 s after the sensor first shows a closing lead avoids a crash."""
    env = AdasEnv(SCENARIOS[name]())
    obs, info = env.reset()
    seen_for, done = 0, False
    while not done:
        if obs[7] < -0.01:
            seen_for += 1
        action = [0.0, -1.0] if seen_for > 10 else [0.0, 0.0]
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    assert not info["collision"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_baseline_passes(name):
    result = evaluate(policy, [name])[name]
    assert result["pass"], result


def test_parking_is_not_a_pass():
    results = evaluate(lambda obs: [0.0, -1.0])
    assert not any(r["pass"] for r in results.values())


def test_doing_nothing_crashes_into_stopped_vehicle():
    assert evaluate(lambda obs: [0.0, 0.0], ["stopped_vehicle"])["stopped_vehicle"]["collision"]


def test_aeb_trigger():
    assert aeb_needed(25.0, 30.0, 0.0)
    assert not aeb_needed(25.0, 100.0, 25.0)


def test_action_range():
    action = policy(np.array([0.4, 0.1, 0.8, 0.1, 0.5, 0.5, 0.05, -1.0], dtype=np.float32))
    assert action.shape == (2,)
    assert np.all(np.abs(action) <= 1.0)
    assert action[1] == -1.0


def _rollout(scenario, action, steps, seed=0):
    env = AdasEnv(scenario)
    obs, info = env.reset(seed=seed)
    observations = [obs]
    for _ in range(steps):
        obs, _, _, _, info = env.step(action)
        observations.append(obs)
    return np.array(observations), info


def test_perturbations_are_off_by_default():
    sc = Scenario()
    assert sc.lat_noise == sc.heading_noise == sc.gap_noise == sc.speed_noise == 0.0
    assert sc.actuator_lag == sc.reaction_delay == 0.0
    assert sc.pedestrian is None and sc.speed_limits == []
    env = AdasEnv()
    assert env.observation_space.shape == (8,) and env.action_space.shape == (2,)


def test_noise_is_seeded():
    sc = replace(SCENARIOS["cruise_slow_lead"](), gap_noise=1.0, lat_noise=0.1)
    a, b = (_rollout(sc, [0.0, 0.0], 20, seed=3)[0] for _ in range(2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _rollout(sc, [0.0, 0.0], 20, seed=4)[0])


def test_reaction_delay_and_actuator_lag():
    base = SCENARIOS["straight_lane_keep"]()
    _, info = _rollout(replace(base, reaction_delay=0.5), [0.0, -1.0], 10)
    assert info["speed"] == base.ego_speed
    _, info = _rollout(replace(base, reaction_delay=0.5), [0.0, -1.0], 11)
    assert info["speed"] == pytest.approx(base.ego_speed - 8.0 * DT)
    _, info = _rollout(replace(base, actuator_lag=0.2), [0.0, -1.0], 1)
    assert base.ego_speed - 8.0 * DT < info["speed"] < base.ego_speed


def test_weather():
    base = SCENARIOS["stopped_vehicle"]()
    wet = with_weather(base, "night_rain")
    assert wet.max_brake < base.max_brake and wet.sensor_range < base.sensor_range
    assert with_weather(wet, "rain").sensor_range == wet.sensor_range
    _, dry = _rollout(base, [0.0, -1.0], 20)
    _, rain = _rollout(with_weather(base, "rain"), [0.0, -1.0], 20)
    assert rain["speed"] > dry["speed"]


def test_night_rain_stopped_vehicle_is_beyond_the_sensor():
    """Known failure: full braking on first sight still crashes (62 m needed, 50 m seen)."""
    env = AdasEnv(with_weather(SCENARIOS["stopped_vehicle"](), "night_rain"))
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step([0.0, -1.0 if obs[6] < 0.999 else 0.0])
        done = terminated or truncated
    assert info["collision"]


def test_pedestrian_is_reported_only_in_the_lane():
    env = AdasEnv(SCENARIOS["pedestrian_crossing"]())
    obs, info = env.reset()
    seen, done = [], False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
        if obs[6] < 0.999:
            seen.append(info["pedestrian"][1])
    assert seen and max(np.abs(seen)) < env.road.lane_width / 2
    assert info["pedestrian"][1] > env.road.lane_width / 2  # crossed, and the car moved on
    assert evaluate(lambda o: [0.0, 0.0], ["pedestrian_crossing"])[
        "pedestrian_crossing"]["collision"]


def test_speed_limit_lowers_the_set_speed():
    env = AdasEnv(SCENARIOS["speed_limit_change"]())
    env.reset()
    for s, expected in ((0.0, 25.0), (250.0, 13.9), (400.0, 13.9), (500.0, 13.9), (600.0, 22.2)):
        env.s = s
        assert env.target_speed == expected
    # keeping the initial speed through the zone is a fail
    result = run_scenario(lambda o: [0.0, 0.0], "speed_limit_change")
    assert not result["pass"] and result["limit_excess"] > 10.0


@pytest.mark.parametrize("name", LANE_CHANGE_SCENARIOS)
def test_lane_change_passes(name):
    result = run_lane_change(lane_change_policy, name)
    assert result["pass"], result


def test_lane_change_needs_the_blind_spot_check():
    def blind(obs):
        obs = np.array(obs)
        obs[11] = 0.0  # pretend the left lane is empty
        return lane_change_policy(obs)

    env = LaneChangeEnv(LANE_CHANGE_SCENARIOS["lane_change_blind_spot"]())
    assert env.reset()[0].shape == (12,)
    result = run_lane_change(blind, "lane_change_blind_spot")
    assert result["unsafe_entry"] and not result["pass"]
    assert not run_lane_change(lambda o: [0.0, 0.0], "lane_change_clear")["pass"]


def test_robust_report_covers_every_seed():
    out = evaluate_robust(policy, lane_change_policy, ["cut_in", "lane_change_clear"],
                          seeds=2, levels=["clean", "combined"])
    assert list(out) == ["clean", "combined"]
    assert all(len(runs) == 2 for by_name in out.values() for runs in by_name.values())
