from dataclasses import replace

import pytest

from adas.controllers import policy
from adas.evaluate import perturb, run_scenario
from adas.scenarios import SCENARIOS


def tracked(**changes):
    return replace(SCENARIOS["pedestrian_crossing"](), pedestrian_track=True, **changes)


@pytest.mark.parametrize("seed", [5, 11, 13, 19, 25, 28, 29])
def test_early_warning_avoids_the_combined_level_collisions(seed):
    sc = perturb(tracked(), "combined", seed)
    assert not run_scenario(policy, "pedestrian_crossing", sc, seed)["collision"]


def test_early_warning_stops_for_a_child_running_out():
    sc = tracked(pedestrian=(150.0, 30.0, 1.4))
    assert not run_scenario(policy, "pedestrian_crossing", sc, 0)["collision"]
