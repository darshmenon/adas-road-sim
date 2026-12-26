"""Camera-based lane keeping: a synthetic pinhole camera, a small CNN that reads
lateral offset, heading error and curvature from the image, and a policy that
steers on those predictions instead of the true values.

    python -m adas.lanes train      # generate data, train, save runs/lanes.pt, evaluate
    python -m adas.lanes eval       # closed loop on held-out random roads

The camera renders lane markings only (no lead vehicle).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from .controllers import policy as baseline_policy
from .env import AdasEnv, Scenario
from .road import random_road

WIDTH, HEIGHT = 96, 48
FOCAL = WIDTH / 2 / np.tan(np.radians(35.0))   # 70 deg horizontal field of view
CAM_HEIGHT = 1.3     # m
HORIZON = 8.0        # image row of the horizon
LINE_WIDTH = 0.18    # m
VIEW = 60.0          # m of road drawn ahead
SUPERSAMPLE = 2

SCALE = np.array([1.0, 0.1, 0.006], dtype=np.float32)   # d (m), psi (rad), curvature (1/m)
MODEL_PATH = Path(__file__).resolve().parents[1] / "runs" / "lanes.pt"
TRAIN_SEED, EVAL_SEED = 1, 10_000
MIN_AVAILABLE_GB = 2.0


def _centreline(road, stations):
    """x, y, heading at arc lengths; beyond the road end the last arc is continued."""
    idx = np.clip(np.round(stations / road.ds).astype(int), 0, len(road.curv) - 1)
    x, y, h = road.x[idx].copy(), road.y[idx].copy(), road.heading[idx].copy()
    over = stations > road.length
    if over.any():
        ext, k = stations[over] - road.length, road.curv[-1]
        h0 = road.heading[-1]
        h[over] = h0 + k * ext
        x[over] = road.x[-1] + np.cos(h0 + 0.5 * k * ext) * ext
        y[over] = road.y[-1] + np.sin(h0 + 0.5 * k * ext) * ext
    return x, y, h


def render(road, s, d, psi, rng):
    """Grayscale uint8 (HEIGHT, WIDTH) view from the ego pose, with random lighting and noise."""
    ex, ey, eh = road.pose(s, d)
    heading = eh + psi
    cos, sin = np.cos(heading), np.sin(heading)

    ground = rng.uniform(35.0, 120.0)
    paint = ground + rng.uniform(60.0, 130.0)
    sky = rng.uniform(80.0, 220.0)
    horizon = HORIZON + rng.uniform(-0.5, 0.5)            # small pitch jitter

    big = (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE)
    img = Image.new("L", big, int(ground))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, big[0], int(horizon * SUPERSAMPLE)], fill=int(sky))

    stations = np.arange(s - 1.0, s + VIEW, 1.0)
    x, y, h = _centreline(road, np.maximum(stations, 0.0))
    half = road.lane_width / 2
    for offset, dashed in ((half, True), (-half, False)):
        edges = []
        for side in (LINE_WIDTH / 2, -LINE_WIDTH / 2):
            dx = x - np.sin(h) * (offset + side) - ex
            dy = y + np.cos(h) * (offset + side) - ey
            forward, left = dx * cos + dy * sin, dy * cos - dx * sin
            z = np.maximum(forward, 1e-3)
            u = (WIDTH / 2 - FOCAL * left / z) * SUPERSAMPLE
            v = (horizon + FOCAL * CAM_HEIGHT / z) * SUPERSAMPLE
            edges.append((forward, np.stack([u, v], axis=1)))
        (fa, a), (fb, b) = edges
        for i in range(len(stations) - 1):
            if dashed and (stations[i] % 9.0) >= 5.0:
                continue
            if min(fa[i], fa[i + 1], fb[i], fb[i + 1]) < 1.0:
                continue
            draw.polygon([tuple(a[i]), tuple(a[i + 1]), tuple(b[i + 1]), tuple(b[i])],
                         fill=int(min(paint, 255)))

    out = np.asarray(img.resize((WIDTH, HEIGHT), Image.BOX), dtype=np.float32)
    shade = 1.0 + rng.uniform(-0.25, 0.25) * np.linspace(-1.0, 1.0, WIDTH, dtype=np.float32)
    out = out * shade * rng.uniform(0.7, 1.2)
    out += rng.normal(0.0, rng.uniform(2.0, 12.0), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_dataset(n, seed, batch=1000):
    """Images (n, HEIGHT, WIDTH) uint8 and targets (n, 3) float32 = d, psi, curvature."""
    rng = np.random.default_rng(seed)
    images = np.empty((n, HEIGHT, WIDTH), dtype=np.uint8)
    targets = np.empty((n, 3), dtype=np.float32)
    for start in range(0, n, batch):
        road = None
        for i in range(start, min(start + batch, n)):
            if road is None or i % 20 == 0:
                road = random_road(rng)
            s = rng.uniform(0.0, road.length)
            # half the samples near the lane centre, where closed loop driving happens
            near = rng.random() < 0.5
            d = rng.uniform(-0.4, 0.4) if near else rng.uniform(-1.6, 1.6)
            psi = rng.uniform(-0.04, 0.04) if near else rng.uniform(-0.2, 0.2)
            images[i] = render(road, s, d, psi, rng)
            targets[i] = d, psi, road.curvature(s)
    return images, targets


class LaneNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers, channels = [], 1
        for out in (16, 32, 48, 64):
            layers += [nn.Conv2d(channels, out, 3, stride=2, padding=1), nn.ReLU()]
            channels = out
        self.net = nn.Sequential(*layers, nn.Flatten(),
                                 nn.Linear(64 * 3 * 6, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, images):
        """images (B, HEIGHT, WIDTH) uint8 -> (B, 3) scaled d, psi, curvature."""
        x = images.float().unsqueeze(1)
        x = x - x.mean(dim=(2, 3), keepdim=True)
        x = x / (x.std(dim=(2, 3), keepdim=True) + 1.0)
        return self.net(x)


@torch.no_grad()
def predict(model, image):
    """One image -> numpy d (m), psi (rad), curvature (1/m)."""
    return model(torch.from_numpy(image[None])).numpy()[0] * SCALE


def camera_policy(model, env, seed=0, log=None):
    """policy(obs) using d, psi and curvature estimated from a rendered image of env.

    The true values in obs are overwritten before the baseline controller sees them;
    env state is only used to render the camera image (and to fill `log`).
    """
    rng = np.random.default_rng(seed)

    def policy(obs):
        image = render(env.road, env.s, env.d, env.psi, rng)
        d, psi, curvature = predict(model, image)
        if log is not None:
            log.append((d - env.d, psi - env.psi, curvature - env.road.curvature(env.s)))
        seen = np.array(obs, dtype=np.float32)
        seen[0] = d / env.road.lane_width
        seen[1] = psi / 0.5
        seen[4] = seen[5] = curvature / 0.01
        return baseline_policy(seen)

    return policy


def drive(env, policy, seed):
    """One episode; lateral error over time and whether the lane was left."""
    obs, info = env.reset(seed=seed)
    lateral, done = [info["d"]], False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
        lateral.append(info["d"])
    return np.abs(lateral), info


def evaluate_closed_loop(model, roads=20, seed=EVAL_SEED):
    """Camera policy and true-state baseline on the same held-out random roads."""
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-0.5, 0.5, roads)
    results = {}
    for name in ("camera", "true_state"):
        lateral, errors, off, distance, worst = [], [], 0, [], []
        for i, offset in enumerate(offsets):
            env = AdasEnv(Scenario(init_offset=float(offset)))
            policy = (camera_policy(model, env, seed + i, errors) if name == "camera"
                      else baseline_policy)
            lat, info = drive(env, policy, seed + i)
            lateral.append(lat)
            worst.append(lat.max())
            off += bool(info["off_lane"])
            distance.append(info["s"])
        lateral = np.concatenate(lateral)
        results[name] = {
            "roads": roads, "off_lane": off, "mean_distance": float(np.mean(distance)),
            "mean_lateral": float(lateral.mean()), "p95_lateral": float(np.percentile(lateral, 95)),
            "max_lateral": float(max(worst)), "roads_over_0.85m": int(sum(w > 0.85 for w in worst)),
        }
        if errors:
            e = np.abs(errors)
            results[name]["estimate_mae"] = dict(zip(("d_m", "psi_rad", "curv_1pm"),
                                                     e.mean(0).tolist()))
    return results


def available_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def train(n=40_000, epochs=30, out=MODEL_PATH, batch=128, max_minutes=8.0, val_n=2000, seed=TRAIN_SEED):
    torch.manual_seed(seed)
    start = time.time()
    images, targets = make_dataset(n, seed)
    val_images, val_targets = make_dataset(val_n, seed + 1)
    print(f"data: {n} images in {time.time() - start:.0f} s", flush=True)
    x, y = torch.from_numpy(images), torch.from_numpy(targets / SCALE)
    model = LaneNet()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for epoch in range(epochs):
        elapsed = (time.time() - start) / 60
        if elapsed > max_minutes:
            print(f"time limit reached after {epoch} epochs")
            break
        # cosine decay on whichever of epochs or time runs out first
        progress = max(epoch / epochs, elapsed / max_minutes)
        for group in opt.param_groups:
            group["lr"] = 1e-3 * (1 + np.cos(np.pi * progress)) + 2e-5
        total = 0.0
        for idx in torch.randperm(n).split(batch):
            loss = nn.functional.smooth_l1_loss(model(x[idx]), y[idx], beta=0.3)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        with torch.no_grad():
            pred = np.concatenate([model(b).numpy() for b in
                                   torch.from_numpy(val_images).split(batch)]) * SCALE
        mae = np.abs(pred - val_targets).mean(0)
        print(f"epoch {epoch + 1}: loss {total / n:.4f}  val MAE d {mae[0]:.3f} m  "
              f"psi {mae[1]:.4f} rad  curv {mae[2]:.5f} 1/m", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"saved {out} ({(time.time() - start) / 60:.1f} min)")
    return out


def load_model(path=MODEL_PATH):
    model = LaneNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate camera lane keeping.")
    parser.add_argument("command", choices=["train", "eval"])
    parser.add_argument("--images", type=int, default=40_000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--roads", type=int, default=20)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    torch.set_num_threads(2)

    if args.command == "train":
        free = available_gb()
        if free < MIN_AVAILABLE_GB:
            raise SystemExit(f"not training: only {free:.2f} GB available, "
                             f"need {MIN_AVAILABLE_GB} GB")
        train(n=args.images, epochs=args.epochs, out=args.model)
    for name, result in evaluate_closed_loop(load_model(args.model), args.roads).items():
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})


if __name__ == "__main__":
    main()
