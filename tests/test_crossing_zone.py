"""Opt-in caution zone before a crossing: a known lower target speed in a marked zone."""
from dataclasses import replace

import pytest

from adas.controllers import policy
from adas.env import AdasEnv
from adas.evaluate import perturb, run_scenario
from adas.scenarios import SCENARIOS

ZONE = [(100.0, 170.0, 12.0)]
RAIN_FAILS = [11, 28, 79]                     # group D in rain
COMBINED_FAILS = [5, 11, 13, 19, 25, 28, 29]  # group D at the combined level


def scenario(level, seed, zone=None):
    sc = perturb(SCENARIOS["pedestrian_crossing"](), level, seed)
    return replace(sc, caution_zones=zone) if zone else sc


def test_zone_is_off_by_default_and_lowers_the_target_in_view():
    env = AdasEnv(scenario("clean", 0))
    env.reset(seed=0)
    assert env.target_speed == 13.9
    zoned = AdasEnv(scenario("clean", 0, ZONE))
    zoned.reset(seed=0)
    zoned.s = 50.0            # the start is 50 m ahead, inside the 100 m view
    assert zoned.target_speed == 12.0
    zoned.s = 175.0           # past the zone
    assert zoned.target_speed == 13.9


def test_zone_is_advice_not_a_speed_limit_violation():
    r = run_scenario(policy, "pedestrian_crossing", scenario("clean", 0, [(100.0, 170.0, 5.0)]), 0)
    assert r["limit_excess"] == 0.0


@pytest.mark.parametrize("level,seeds", [("rain", RAIN_FAILS), ("combined", COMBINED_FAILS)])
def test_entering_the_zone_slower_lowers_brake_threat_and_avoids_the_failures(level, seeds):
    for seed in seeds:
        before = run_scenario(policy, "pedestrian_crossing", scenario(level, seed), seed)
        after = run_scenario(policy, "pedestrian_crossing", scenario(level, seed, ZONE), seed)
        assert not before["pass"] and before["btn"] > 0.9
        assert after["pass"] and after["btn"] < before["btn"] and after["btn"] < 0.8
