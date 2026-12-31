"""Compact PPO for AdasEnv on CPU, single process.

    python -m adas.train --steps 1000000            # train, save runs/ppo.pt
    from adas.train import load_policy              # policy(obs) -> [steer, accel]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import AdasEnv, Scenario, with_weather

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "runs" / "ppo.pt"
OBS_DIM, ACT_DIM = 8, 2
REWARD_SCALE = 0.1
GAMMA, LAM, CLIP = 0.99, 0.95, 0.2


def degrade(sc, rng):
    """Random reaction delay, actuator lag, sensor noise and weather on a scenario."""
    sc.reaction_delay = float(rng.choice([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]))
    sc.actuator_lag = float(rng.uniform(0.0, 0.3))
    level = rng.uniform()
    sc.lat_noise, sc.heading_noise = 0.1 * level, 0.02 * level
    sc.gap_noise, sc.speed_noise = 2.0 * level, 1.0 * level
    if rng.random() < 0.3:
        sc = with_weather(sc, "rain")
    return sc


def random_scenario(rng, robust=False):
    """Random road (chosen by the env), lead speed, gap, braking and cut-ins."""
    set_speed = rng.uniform(15.0, 30.0)
    ego = max(0.0, set_speed + rng.uniform(-8.0, 3.0))
    sc = Scenario(set_speed=set_speed, ego_speed=ego, init_offset=rng.uniform(-0.6, 0.6))
    kind = rng.choice(["free", "lead", "stopped", "cut_in"], p=[0.2, 0.55, 0.1, 0.15])
    if kind == "lead":
        sc.lead_speed = rng.uniform(5.0, 28.0)
        closing = max(ego - sc.lead_speed, 0.0)
        sc.lead_gap = rng.uniform(10.0, 90.0) + closing ** 2 / 8.0
        if rng.random() < 0.7:
            min_speed = 0.0 if rng.random() < 0.5 else rng.uniform(0.0, sc.lead_speed)
            sc.lead_events = [(rng.uniform(2.0, 18.0), -rng.uniform(1.0, 6.0), min_speed)]
    elif kind == "stopped":
        sc.lead_speed = 0.0
        sc.lead_gap = ego ** 2 / 8.0 + rng.uniform(15.0, 100.0)
    elif kind == "cut_in":
        speed = max(0.0, ego - rng.uniform(-3.0, 8.0))
        sc.cut_in = (rng.uniform(2.0, 15.0), rng.uniform(12.0, 45.0), speed)
    return degrade(sc, rng) if robust else sc


class ActorCritic(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        # fixed input gains: lane offset and lead gap are small in raw units
        self.register_buffer("scale", torch.tensor([2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0]))

        def mlp(out, gain):
            layers = [nn.Linear(OBS_DIM, hidden), nn.Tanh(),
                      nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out)]
            for layer in layers[::2]:
                nn.init.orthogonal_(layer.weight, np.sqrt(2.0))
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(layers[-1].weight, gain)
            return nn.Sequential(*layers)

        self.actor = mlp(ACT_DIM, 0.01)
        self.critic = mlp(1, 1.0)
        # small steering noise, otherwise the untrained car leaves the lane at once
        self.log_std = nn.Parameter(torch.tensor([-2.0, -0.7]))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs * self.scale), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs * self.scale).squeeze(-1)


def _policy_from(model):
    def policy(obs):
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32)) * model.scale
            return np.clip(model.actor(x).numpy(), -1.0, 1.0)
    return policy


def load_policy(path=DEFAULT_PATH):
    """Deterministic policy(obs) -> np.array([steer, accel]) from a checkpoint."""
    model = ActorCritic()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return _policy_from(model)


def assess(policy, episodes=100, seed=10_000, robust=False):
    """Deterministic rollouts on a fixed set of random scenarios."""
    rng = np.random.default_rng(seed)
    env = AdasEnv()
    crashes = off = steps = 0
    offset = speed = ret = 0.0
    for ep in range(episodes):
        env.scenario = random_scenario(rng, robust)
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, r, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            steps += 1
            ret += r
            offset += abs(info["d"])
            speed += info["speed"]
        crashes += info["collision"]
        off += info["off_lane"]
    return {"return": ret / episodes, "collision": crashes / episodes, "off_lane": off / episodes,
            "seconds": steps * 0.05 / episodes, "abs_d_m": offset / steps,
            "speed_mps": speed / steps}


def train(steps=1_000_000, out=DEFAULT_PATH, seed=0, n_envs=16, horizon=128, log_every=10,
          max_minutes=None, robust=False, init=None):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    model = ActorCritic()
    if init:
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5)
    envs = [AdasEnv() for _ in range(n_envs)]

    def reset(i, env_seed=None):
        envs[i].scenario = random_scenario(rng, robust)
        return envs[i].reset(seed=env_seed)[0]

    obs = np.stack([reset(i, seed + i) for i in range(n_envs)])
    batch = n_envs * horizon
    updates = max(1, steps // batch)
    O = torch.zeros(horizon, n_envs, OBS_DIM)
    A = torch.zeros(horizon, n_envs, ACT_DIM)
    LP, V, R, D = (torch.zeros(horizon, n_envs) for _ in range(4))
    ends = []  # (collision, off_lane, length) of recent episodes
    length = np.zeros(n_envs, dtype=int)
    start = time.time()

    for update in range(updates):
        lr = 1e-3 * (1.0 - 0.9 * update / updates)
        opt.param_groups[0]["lr"] = lr
        for t in range(horizon):
            O[t] = torch.from_numpy(obs)
            with torch.no_grad():
                dist = model.dist(O[t])
                A[t] = dist.sample()
                LP[t] = dist.log_prob(A[t]).sum(-1)
                V[t] = model.value(O[t])
            actions = A[t].numpy()
            cut = []  # time-limit ends: bootstrap from the final state's value
            for i, env in enumerate(envs):
                o, r, terminated, truncated, info = env.step(actions[i])
                R[t, i] = r * REWARD_SCALE
                D[t, i] = float(terminated or truncated)
                length[i] += 1
                if truncated and not terminated:
                    cut.append((i, o))
                if terminated or truncated:
                    ends.append((info["collision"], info["off_lane"], length[i]))
                    length[i] = 0
                    o = reset(i)
                obs[i] = o
            if cut:
                with torch.no_grad():
                    final = model.value(torch.from_numpy(np.stack([o for _, o in cut])))
                for (i, _), v in zip(cut, final):
                    R[t, i] += GAMMA * v

        with torch.no_grad():
            next_v = model.value(torch.from_numpy(obs))
        adv = torch.zeros(n_envs)
        ADV = torch.zeros_like(R)
        for t in reversed(range(horizon)):
            alive = 1.0 - D[t]
            delta = R[t] + GAMMA * next_v * alive - V[t]
            adv = delta + GAMMA * LAM * alive * adv
            ADV[t], next_v = adv, V[t]

        b_obs, b_act = O.reshape(batch, OBS_DIM), A.reshape(batch, ACT_DIM)
        b_lp, b_adv, b_ret = LP.reshape(-1), ADV.reshape(-1), (ADV + V).reshape(-1)
        for _ in range(8):
            for idx in torch.randperm(batch).split(256):
                dist = model.dist(b_obs[idx])
                ratio = (dist.log_prob(b_act[idx]).sum(-1) - b_lp[idx]).exp()
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                vf = (model.value(b_obs[idx]) - b_ret[idx]).pow(2).mean()
                loss = pg + 0.5 * vf - 0.002 * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            with torch.no_grad():
                model.log_std.clamp_(-3.0, 0.0)

        out_of_time = max_minutes is not None and time.time() - start > max_minutes * 60
        if (update + 1) % log_every == 0 or update == updates - 1 or out_of_time:
            torch.save(model.state_dict(), out)
            if log_every <= updates and ends:
                c, o, n = np.mean(np.array(ends, dtype=float), axis=0)
                print(f"steps {(update + 1) * batch:>8}  episodes {len(ends):4d}  "
                      f"len {n * 0.05:5.1f}s  collision {c:.2f}  off_lane {o:.2f}  "
                      f"reward/step {R.mean() / REWARD_SCALE:.3f}  "
                      f"t {time.time() - start:.0f}s", flush=True)
            ends = []
        if out_of_time:
            break
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--out", help="default runs/ppo.pt, or runs/ppo_robust.pt with --robust")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=9.0)
    p.add_argument("--episodes", type=int, default=100, help="assessment episodes (0: skip)")
    p.add_argument("--robust", action="store_true",
                   help="train and assess with random delay, lag, noise and rain")
    p.add_argument("--init", help="checkpoint to start from")
    args = p.parse_args()
    args.out = args.out or str(DEFAULT_PATH.with_name("ppo_robust.pt") if args.robust else DEFAULT_PATH)

    torch.set_num_threads(2)
    if args.episodes:
        torch.manual_seed(args.seed)
        print("untrained", assess(_policy_from(ActorCritic()), args.episodes, robust=args.robust))
    path = train(args.steps, args.out, args.seed, max_minutes=args.max_minutes,
                 robust=args.robust, init=args.init)
    print("saved", path)
    if args.episodes:
        print("trained  ", assess(load_policy(path), args.episodes, robust=args.robust))


if __name__ == "__main__":
    main()
