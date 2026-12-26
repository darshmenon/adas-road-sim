"""Pin the known failing cases in docs/known_failures.md.

If one of these fails, behaviour changed: update the numbers and the doc, and say
whether it got better or worse.
"""
import pytest

from adas.controllers import policy
from adas.env import SIGN_RANGE, AdasEnv
from adas.evaluate import perturb, run_scenario
from adas.scenarios import SCENARIOS

# group D: rain, pedestrian_crossing, seeds 0-99, rule-based driver. Minimum gap to the
# crossing line in metres (negative means the car passed the line) for each failing seed.
NEAR_MISS_MARGINS = {11: -0.036, 28: -0.081, 79: -0.052}


def test_pedestrian_near_miss_margins_in_rain():
    margins = {}
    for seed in range(100):
        sc = perturb(SCENARIOS["pedestrian_crossing"](), "rain", seed)
        r = run_scenario(policy, "pedestrian_crossing", sc, seed)
        if not r["pass"]:
            margins[seed] = r["min_gap"]
    assert set(margins) == set(NEAR_MISS_MARGINS), "different seeds fail: better or worse?"
    for seed, expected in NEAR_MISS_MARGINS.items():
        assert margins[seed] == pytest.approx(expected, abs=0.02)


def test_speed_limit_sign_is_read_within_sensor_range_only():
    """Group B is a controller issue: the env shows the sign at min(SIGN_RANGE, sensor range)."""
    sign_s, limit = 300.0, 13.9
    for sensor, in_view in ((120.0, SIGN_RANGE), (50.0, 50.0)):
        sc = perturb(SCENARIOS["speed_limit_change"](), "clean", 0)
        sc.sensor_range = sensor
        env = AdasEnv(sc)
        env.reset(seed=0)
        env.s = sign_s - in_view - 1.0
        assert env.target_speed == sc.set_speed
        env.s = sign_s - in_view + 1.0
        assert env.target_speed == limit


# Tests that should pass once groups B and D are fixed. They fail today, so they are
# marked xfail(strict=True): a fix turns them into an error that says to remove the mark.
def speed_at_sign(level, seed=0, sign_s=300.0):
    sc = perturb(SCENARIOS["speed_limit_change"](), level, seed)
    env = AdasEnv(sc)
    obs, _ = env.reset(seed=seed)
    while env.s < sign_s and env.t < sc.duration:
        obs, *_ = env.step(policy(obs))
    return env.v


@pytest.mark.xfail(strict=True, reason="group B: still about 1.7 m/s over at the sign in night_rain")
def test_group_b_at_or_under_limit_at_sign_in_night_rain():
    assert speed_at_sign("night_rain") <= 13.9 + 0.1


def test_group_b_clean_weather_reference():
    """Not xfail: in clean weather the car is nearly at the limit at the sign."""
    assert speed_at_sign("clean") <= 13.9 + 0.5


@pytest.mark.xfail(strict=True, reason="group D: near misses, the pedestrian is seen too late")
@pytest.mark.parametrize("seed", sorted(NEAR_MISS_MARGINS))
def test_group_d_stops_before_the_crossing_in_rain(seed):
    sc = perturb(SCENARIOS["pedestrian_crossing"](), "rain", seed)
    result = run_scenario(policy, "pedestrian_crossing", sc, seed)
    assert not result["collision"]


# group D under combined noise, lag, delay and rain: 7 of seeds 0-29 collide (see
# docs/verification.md). Margins at the time of writing are in metres.
COMBINED_FAILS = {5: -0.23, 11: -0.31, 13: -0.11, 19: -0.28, 25: -0.06, 28: -0.33, 29: -0.21}


@pytest.mark.xfail(strict=True, reason="group D: pedestrian collisions in the combined level")
@pytest.mark.parametrize("seed", sorted(COMBINED_FAILS))
def test_group_d_no_collision_in_combined_level(seed):
    sc = perturb(SCENARIOS["pedestrian_crossing"](), "combined", seed)
    assert not run_scenario(policy, "pedestrian_crossing", sc, seed)["collision"]


def test_group_d_combined_failing_set_is_unchanged():
    """Not xfail: fails if the set of colliding seeds or a margin moves, better or worse."""
    found = {}
    for seed in range(30):
        sc = perturb(SCENARIOS["pedestrian_crossing"](), "combined", seed)
        r = run_scenario(policy, "pedestrian_crossing", sc, seed)
        if not r["pass"]:
            found[seed] = r["min_gap"]
    assert set(found) == set(COMBINED_FAILS)
    for seed, expected in COMBINED_FAILS.items():
        assert found[seed] == pytest.approx(expected, abs=0.03)


# CPNC-50-style fixture: a child runs out from behind an obstruction 30 m before the
# crossing at 1.4 m/s (about 5 km/h) with the car at 50 km/h. The env only reports the
# child once it is inside the lane, so braking from then is too late (brake threat number
# above 1 at first sight), but stopping from a sight at the kerb would be feasible
# (about 0.4). It should pass once a pedestrian track is added (docs/rosnav_ideas.md).
def cpnc_like():
    from dataclasses import replace
    return replace(SCENARIOS["pedestrian_crossing"](), pedestrian=(150.0, 30.0, 1.4))


def test_cpnc_like_is_late_sight_not_impossible():
    r = run_scenario(policy, "pedestrian_crossing", cpnc_like(), 0)
    assert r["btn"] > 1.0        # braking from first sight in the lane cannot avoid it
    assert 13.9 ** 2 / (2 * 30.0) / 8.0 < 0.5   # but it is avoidable from kerb sight


@pytest.mark.xfail(strict=True, reason="group D: the child is only seen once in the lane")
def test_cpnc_like_child_from_behind_obstruction_no_collision():
    assert not run_scenario(policy, "pedestrian_crossing", cpnc_like(), 0)["collision"]


def test_group_c_lane_keeping_under_half_second_delay():
    sc = perturb(SCENARIOS["curved_lane_keep"](), "delay_0.5s", 0)
    r = run_scenario(policy, "curved_lane_keep", sc, 0)
    assert r["max_lateral_error"] <= 0.85 and r["pass"]


def test_group_b_overspeed_braking_option_reaches_the_limit_at_the_sign():
    """The opt-in over-speed braking floor fixes B (the default policy still fails, above)."""
    from adas.controllers import overspeed_policy
    sc = perturb(SCENARIOS["speed_limit_change"](), "night_rain", 0)
    env = AdasEnv(sc)
    obs, _ = env.reset(seed=0)
    while env.s < 300.0:
        obs, *_ = env.step(overspeed_policy(obs))
    assert env.v <= 13.9 + 1.0       # inside the scenario's own tolerance; the floor tapers off near the limit
    assert env.v < 15.6              # the default policy is at 15.6 here
    assert run_scenario(overspeed_policy, "speed_limit_change", sc, 0)["pass"]


@pytest.mark.parametrize("walk_speed", [0.0, -1.5])   # walking along the kerb, and retreating
def test_lateral_or_retreating_pedestrian_causes_no_false_braking(walk_speed):
    """Board request 13. Today the pedestrian is only in the observation once it is inside the
    lane, so a pedestrian that never enters it cannot cause braking. This pins that at zero,
    so the false-brake count is a real baseline for when a pedestrian track is added."""
    from dataclasses import replace
    sc = replace(SCENARIOS["pedestrian_crossing"](), pedestrian=(150.0, 45.0, walk_speed))
    base = run_scenario(policy, "pedestrian_crossing", replace(sc, pedestrian=None), 0)
    r = run_scenario(policy, "pedestrian_crossing", sc, 0)
    assert r["pass"] and not r["collision"]
    assert r["max_decel"] <= base["max_decel"] + 0.01
