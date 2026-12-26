#!/usr/bin/env python3
"""Render one episode to a GIF, e.g. scripts/render_demo.py --scenario cut_in"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adas.env import Scenario  # noqa: E402
from adas.render import render_episode  # noqa: E402
from adas.scenarios import SCENARIOS  # noqa: E402


def coast(obs):
    """No steering, no pedals."""
    return [0.0, 0.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="cut_in", choices=["random", *SCENARIOS])
    parser.add_argument("--policy", default="baseline", choices=["baseline", "coast"])
    parser.add_argument("--out", help="default: renders/<scenario>_<policy>.gif")
    parser.add_argument("--seed", type=int, default=0, help="road of the random scenario")
    parser.add_argument("--stride", type=int, default=4, help="simulation steps per frame")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1")

    if args.policy == "baseline":
        from adas.controllers import policy
    else:
        policy = coast
    scenario = Scenario() if args.scenario == "random" else SCENARIOS[args.scenario]()
    out = Path(args.out or f"renders/{args.scenario}_{args.policy}.gif")
    out.parent.mkdir(parents=True, exist_ok=True)

    info = render_episode(scenario, policy, out, seed=args.seed, stride=args.stride)
    outcome = ("collision" if info["collision"] else
               "off lane" if info["off_lane"] else "completed")
    print(f"{out}: {outcome} at t={info['t']:.1f} s, distance {info['s']:.0f} m")


if __name__ == "__main__":
    main()
