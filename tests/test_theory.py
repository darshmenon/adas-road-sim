import numpy as np
import pytest

from adas.controllers import policy
from adas.dynamics import LF, LR, lateral_step
from adas.env import AdasEnv, Scenario
from adas.road import Road
from adas.theory import (dynamic_delay_margin, kinematic_delay_margin, simulated_delay_limit,
                         steady_offset, steady_yaw_gain,
                         understeer_policy)


def test_small_steady_turn_matches_the_understeer_formula():
    v, steer, vy, r = 20.0, 0.01, 0.0, 0.0
    for _ in range(200):
        vy, r = lateral_step(vy, r, v, steer, 8.0, 0.05)
    assert r / steer == pytest.approx(steady_yaw_gain(v), rel=0.01)
    assert steady_yaw_gain(v) < v / (LF + LR)  # understeer: turns less than kinematic


def test_low_grip_limits_the_turn():
    def yaw_rate(grip):
        vy, r = 0.0, 0.0
        for _ in range(200):
            vy, r = lateral_step(vy, r, 25.0, 0.2, grip, 0.05)
        return r

    assert np.isfinite(yaw_rate(2.0)) and abs(yaw_rate(2.0)) * 25.0 <= 2.0 * 1.2


def test_kinematic_delay_margin_is_close_to_the_simulator():
    assert kinematic_delay_margin() == pytest.approx(simulated_delay_limit(20.0), abs=0.1)


def test_tyre_delay_margin_is_close_to_the_simulator():
    assert dynamic_delay_margin(20.0) == pytest.approx(
        simulated_delay_limit(20.0, tyres=True), abs=0.1)


def test_predicted_offset_and_its_correction_on_a_constant_curve():
    def final_offset(driver):
        road = Road([(50, 0.0), (1500, 0.006)])
        env = AdasEnv(Scenario(road=road, ego_speed=20.0, set_speed=20.0, tyres=True))
        obs, info = env.reset(seed=0)
        while env.s < 900:
            obs, _, _, _, info = env.step(driver(obs))
        return info["d"]

    assert final_offset(policy) == pytest.approx(steady_offset(20.0, 0.006), abs=0.1)
    assert abs(final_offset(understeer_policy)) < 0.15
