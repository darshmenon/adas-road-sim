"""Run a policy on the fixed scenarios and report metrics.

A scenario passes if there is no collision, the lane is never left, the lateral
error stays within MAX_LATERAL, speed limits are kept within LIMIT_TOLERANCE and
the ego covers the scenario's minimum distance. Lane changes (lane_change.py)
must end in the left lane without entering it in front of or beside a vehicle.

    python -m adas.evaluate [scenario ...]
    python -m adas.evaluate --robust [--seeds N] [scenario ...]

--robust reports the pass rate per perturbation level. Seed 0 uses the scenario
as written; other seeds draw new sensor noise and jitter the initial conditions.
"""
import argparse
from dataclasses import replace

import numpy as np

from .env import DT, AdasEnv, with_weather
from .lane_change import LANE_CHANGE_SCENARIOS, run_lane_change
from .scenarios import MIN_DISTANCE, SCENARIOS

MAX_LATERAL = 0.85   # m, a 1.8 m wide car touches the marking of a 3.5 m lane
LIMIT_TOLERANCE = 1.0  # m/s over a posted limit

NOISE_LOW = dict(lat_noise=0.03, heading_noise=0.005, gap_noise=0.5, speed_noise=0.3)
NOISE_HIGH = dict(lat_noise=0.10, heading_noise=0.02, gap_noise=2.0, speed_noise=1.0)
# level: (Scenario overrides, weather preset)
LEVELS = {
    "clean": ({}, None),
    "noise_low": (NOISE_LOW, None),
    "noise_high": (NOISE_HIGH, None),
    "lag_0.2s": (dict(actuator_lag=0.2), None),
    "lag_0.5s": (dict(actuator_lag=0.5), None),
    "delay_0.2s": (dict(reaction_delay=0.2), None),
    "delay_0.5s": (dict(reaction_delay=0.5), None),
    "rain": ({}, "rain"),
    "night": ({}, "night"),
    "night_rain": ({}, "night_rain"),
    "combined": (dict(actuator_lag=0.2, reaction_delay=0.2, **NOISE_LOW), "rain"),
}


def run_scenario(policy, name, scenario=None, seed=0):
    env = AdasEnv(scenario or SCENARIOS[name]())
    obs, info = env.reset(seed=seed)
    max_lat, max_decel, limit_excess = abs(info["d"]), 0.0, 0.0
    min_ttc = info["ttc"]
    min_gap = np.inf if info["gap"] is None else info["gap"]
    speed_errors = []
    done = False
    while not done:
        speed = info["speed"]
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
        max_lat = max(max_lat, abs(info["d"]))
        max_decel = max(max_decel, (speed - info["speed"]) / DT)
        min_ttc = min(min_ttc, info["ttc"])
        # target is the set speed, or the lead's speed while following a slower lead
        target = env.target_speed
        if info["speed_limit"] is not None:
            limit_excess = max(limit_excess, info["speed"] - info["speed_limit"])
        if info["gap"] is not None:
            min_gap = min(min_gap, info["gap"])
            if info["gap"] < 10.0 + 2.0 * info["speed"]:
                target = min(target, info["lead_speed"])
        speed_errors.append(abs(info["speed"] - target))
    return {
        "pass": bool(not info["collision"] and not info["off_lane"]
                     and max_lat <= MAX_LATERAL and limit_excess <= LIMIT_TOLERANCE
                     and info["s"] >= MIN_DISTANCE[name]),
        "collision": bool(info["collision"]),
        "off_lane": bool(info["off_lane"]),
        "max_lateral_error": float(max_lat),
        "min_ttc": float(min_ttc),          # inf: never closing on a lead
        "min_gap": float(min_gap),          # inf: never had a lead
        "mean_speed_error": float(np.mean(speed_errors)),
        "max_decel": float(max_decel),
        "distance": float(info["s"]),
        "limit_excess": float(limit_excess),
    }


def evaluate(policy, scenario_names=None):
    """policy(obs) -> [steer, accel]. Returns {scenario name: metrics dict}."""
    names = list(SCENARIOS) if scenario_names is None else scenario_names
    return {name: run_scenario(policy, name) for name in names}


def format_table(results):
    head = (f"{'scenario':<20}{'pass':>5}{'coll':>5}{'off':>5}{'lat m':>7}{'ttc s':>7}"
            f"{'gap m':>7}{'v err':>7}{'decel':>7}{'dist m':>8}")
    rows = [head]
    for name, r in results.items():
        flag = {k: "yes" if r[k] else "no" for k in ("pass", "collision", "off_lane")}
        rows.append(
            f"{name:<20}{flag['pass']:>5}{flag['collision']:>5}{flag['off_lane']:>5}"
            f"{r['max_lateral_error']:>7.2f}{r['min_ttc']:>7.2f}{r['min_gap']:>7.1f}"
            f"{r['mean_speed_error']:>7.2f}{r['max_decel']:>7.2f}{r['distance']:>8.0f}")
    passed = sum(r["pass"] for r in results.values())
    return "\n".join(rows + [f"passed {passed}/{len(results)}"])


def jitter(scenario, seed):
    """Small changes to the initial conditions; seed 0 leaves the scenario as written."""
    if seed == 0:
        return scenario
    rng = np.random.default_rng(seed)

    def scale(x, rel):
        return x * float(rng.uniform(1.0 - rel, 1.0 + rel))

    changes = {"ego_speed": scale(scenario.ego_speed, 0.05),
               "init_offset": scenario.init_offset + float(rng.uniform(-0.1, 0.1))}
    if scenario.lead_gap is not None:
        changes["lead_gap"] = scale(scenario.lead_gap, 0.10)
    shift = float(rng.uniform(-0.5, 0.5))
    changes["lead_events"] = [(t + shift, a, v) for t, a, v in scenario.lead_events]
    if scenario.cut_in:
        t, gap, speed = scenario.cut_in
        changes["cut_in"] = (t + shift, scale(gap, 0.10), speed)
    if scenario.pedestrian:
        at, trigger, walk = scenario.pedestrian
        changes["pedestrian"] = (at, scale(trigger, 0.10), scale(walk, 0.10))
    if getattr(scenario, "adjacent", None):
        changes["adjacent"] = [(x + float(rng.uniform(-4.0, 4.0)), scale(v, 0.03))
                               for x, v in scenario.adjacent]
    return replace(scenario, **changes)


def perturb(scenario, level, seed):
    overrides, weather = LEVELS[level]
    scenario = replace(jitter(scenario, seed), **overrides)
    return scenario if weather is None else with_weather(scenario, weather)


def evaluate_robust(policy, lane_policy, scenario_names=None, seeds=10, levels=None):
    """Returns {level: {scenario name: [metrics for each seed]}}."""
    names = scenario_names or [*SCENARIOS, *LANE_CHANGE_SCENARIOS]
    out = {}
    for level in levels or LEVELS:
        out[level] = {}
        for name in names:
            if name in SCENARIOS:
                factory, run, control = SCENARIOS[name], run_scenario, policy
            else:
                factory, run, control = LANE_CHANGE_SCENARIOS[name], run_lane_change, lane_policy
            out[level][name] = [run(control, name, perturb(factory(), level, seed), seed)
                                for seed in range(seeds)]
    return out


def format_robust(results):
    """Passes per scenario (columns) and level (rows), then the overall pass rate."""
    names = list(next(iter(results.values())))
    seeds = len(next(iter(results.values()))[names[0]])
    rows = [f"passes out of {seeds} seeds"]
    rows += [f"  [{i}] {name}" for i, name in enumerate(names, 1)]
    rows.append(f"{'level':<12}" + "".join(f"{f'[{i}]':>5}" for i in range(1, len(names) + 1))
                + f"{'rate':>7}{'coll':>6}")
    for level, by_name in results.items():
        passed = [sum(r["pass"] for r in by_name[n]) for n in names]
        crashes = sum(r["collision"] for n in names for r in by_name[n])
        rows.append(f"{level:<12}" + "".join(f"{p:>5}" for p in passed)
                    + f"{sum(passed) / (seeds * len(names)):>7.0%}{crashes:>6}")
    return "\n".join(rows)


def format_lane_change(results):
    rows = [f"{'lane change':<28}{'pass':>5}{'coll':>5}{'unsafe':>7}{'done at s':>10}"]
    for name, r in results.items():
        rows.append(f"{name:<28}{'yes' if r['pass'] else 'no':>5}"
                    f"{'yes' if r['collision'] else 'no':>5}"
                    f"{'yes' if r['unsafe_entry'] else 'no':>7}{r['changed_at']:>10.1f}")
    passed = sum(r["pass"] for r in results.values())
    return "\n".join(rows + [f"passed {passed}/{len(results)}"])


def main():
    from .controllers import lane_change_policy, policy

    parser = argparse.ArgumentParser(description="Evaluate the classical baseline.")
    known = [*SCENARIOS, *LANE_CHANGE_SCENARIOS]
    parser.add_argument("scenarios", nargs="*", choices=[[], *known], metavar="scenario")
    parser.add_argument("--robust", action="store_true", help="pass rate per perturbation")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    names = args.scenarios or known
    if args.robust:
        print(format_robust(evaluate_robust(policy, lane_change_policy, names, args.seeds)))
        return
    lane = [n for n in names if n in LANE_CHANGE_SCENARIOS]
    road = [n for n in names if n in SCENARIOS]
    if road:
        print(format_table(evaluate(policy, road)))
    if lane:
        print(format_lane_change(
            {n: run_lane_change(lane_change_policy, n) for n in lane}))


if __name__ == "__main__":
    main()
