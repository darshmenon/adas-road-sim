import numpy as np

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
