import numpy as np

from adas.mpc import policy


def obs(d=0.0, speed=20.0, gap=120.0, rel=0.0):
    return np.array([d / 3.5, 0, speed / 30, 0, 0, 0, gap / 120, rel / 15], dtype=np.float32)


def test_centred_on_free_road_holds_course():
    assert np.abs(policy(obs())).max() < 0.05


def test_steers_back_to_centre():
    assert policy(obs(d=0.8))[0] < 0 < policy(obs(d=-0.8))[0]


def test_brakes_for_stopped_lead():
    assert policy(obs(gap=40.0, rel=-15.0))[1] < -0.3
