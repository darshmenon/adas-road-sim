import numpy as np
import pytest

pytest.importorskip("torch")

from adas.env import AdasEnv
from adas.train import load_policy, random_scenario, train


def test_random_scenarios_start_without_collision():
    rng = np.random.default_rng(0)
    env = AdasEnv()
    for _ in range(50):
        env.scenario = random_scenario(rng)
        env.reset(seed=0)
        assert env.gap is None or env.gap > 0


def test_train_save_load(tmp_path):
    path = train(steps=256, out=tmp_path / "p.pt", n_envs=4, horizon=64)
    assert path.exists()
    action = load_policy(path)(np.zeros(8, dtype=np.float32))
    assert action.shape == (2,)
    assert np.all(np.abs(action) <= 1.0)
