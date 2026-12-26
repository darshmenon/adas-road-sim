import numpy as np

from adas.controllers import policy
from adas.sweep import cases, impact_speed


def coast(obs):
    return np.array([0.0, 0.0])


def test_coasting_hits_a_stationary_car_at_test_speed():
    assert abs(impact_speed(coast, cases()["CCRs 50"]) - 50) < 1


def test_rules_stop_for_a_stationary_car():
    assert impact_speed(policy, cases()["CCRs 50"]) is None
