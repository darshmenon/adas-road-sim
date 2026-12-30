from dataclasses import replace

import numpy as np

from adas.controllers import policy
from adas.env import AdasEnv
from adas.evaluate import run_scenario
from adas.mpc import policy as predictive
from adas.safety import safe_policy
from adas.scenarios import SCENARIOS


def test_slow_walker_who_would_not_be_hit_does_not_stop_the_car():
    sc = replace(SCENARIOS["pedestrian_crossing"](), pedestrian=(150.0, 60.0, 0.5))
    off = run_scenario(policy, "pedestrian_crossing", sc, 0)
    on = run_scenario(policy, "pedestrian_crossing", replace(sc, pedestrian_track=True), 0)
    assert not off["collision"] and not on["collision"]
    assert on["distance"] > off["distance"] - 20.0


def test_losing_the_lead_reading_on_a_curve_keeps_the_car_in_its_lane():
    for driver in (safe_policy(policy), predictive):
        env = AdasEnv(SCENARIOS["curved_lane_keep"]())
        obs, info = env.reset(seed=0)
        while env.s < 260.0:
            if env.s > 110.0:
                obs = np.array([*obs[:6], np.nan, obs[7]], dtype=np.float32)
            obs, _, terminated, _, info = env.step(driver(obs))
            assert not terminated, f"left the lane at {env.s:.0f} m"
            if info["speed"] < 0.5:
                break
