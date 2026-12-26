import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from adas import lanes
from adas.controllers import policy as baseline_policy
from adas.env import AdasEnv, Scenario
from adas.road import Road


def _view(d=0.0, psi=0.0, curvature=0.0, seed=0):
    road = Road([(200.0, curvature)])
    return lanes.render(road, 10.0, d, psi, np.random.default_rng(seed))


def _paint_column(image, row=24):
    """Brightness-weighted column of the right-hand (solid) line on one row."""
    half = image[row, lanes.WIDTH // 2:].astype(float)
    weight = np.clip(half - np.median(image[row]) - 30.0, 0.0, None)
    return lanes.WIDTH // 2 + float((weight * np.arange(len(weight))).sum() / weight.sum())


def test_render_shape_and_geometry():
    image = _view()
    assert image.shape == (lanes.HEIGHT, lanes.WIDTH) and image.dtype == np.uint8
    # moving left puts the right line further right in the image; yawing left does too
    assert _paint_column(_view(d=0.5)) > _paint_column(image) + 3
    assert _paint_column(_view(psi=0.08)) > _paint_column(image) + 3


def test_dataset_is_reproducible_and_in_range():
    images, targets = lanes.make_dataset(30, seed=3, batch=8)
    again, _ = lanes.make_dataset(30, seed=3, batch=8)
    assert np.array_equal(images, again)
    assert np.all(np.abs(targets) <= [1.6, 0.2, 0.008 + 1e-6])


def test_render_past_road_end():
    road = Road([(50.0, 0.005)])
    image = lanes.render(road, road.length, 0.0, 0.0, np.random.default_rng(0))
    assert image[20:].std() > 10.0


def test_camera_policy_does_not_use_true_lane_state():
    env = AdasEnv(Scenario(init_offset=0.8))
    obs, _ = env.reset(seed=0)
    model = lanes.LaneNet().eval()
    for p in model.parameters():
        torch.nn.init.zeros_(p)          # predicts d = psi = curvature = 0
    action = lanes.camera_policy(model, env)(obs)
    expected = obs.copy()
    expected[[0, 1, 4, 5]] = 0.0
    assert np.allclose(action, baseline_policy(expected))
    assert not np.allclose(action, baseline_policy(obs))


def test_train_save_load(tmp_path):
    path = lanes.train(n=64, epochs=1, out=tmp_path / "l.pt", batch=32, val_n=16)
    assert lanes.predict(lanes.load_model(path), _view()).shape == (3,)
