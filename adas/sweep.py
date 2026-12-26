"""Rear-approach speed sweeps, loosely based on Euro NCAP CCRs, CCRm and CCRb.

Reports the impact speed (closing speed at contact, km/h) for each driver.
This is not the Euro NCAP procedure: one ideal car, straight road, no overlap
offsets and no scoring.

    python -m adas.sweep
"""
from .env import AdasEnv, Scenario
from .road import Road

ROAD = Road([(1500.0, 0.0)])
KMH = 1 / 3.6


def case(ego, lead, gap, brake=0.0):
    events = [(1.0, -brake, 0.0)] if brake else []
    return Scenario(road=ROAD, ego_speed=ego * KMH, set_speed=ego * KMH, lead_gap=gap,
                    lead_speed=lead * KMH, lead_events=events, duration=25.0)


def cases():
    """name -> Scenario. Stationary and moving targets start beyond sensor range."""
    out = {f"CCRs {v}": case(v, 0, 150.0) for v in range(10, 81, 10)}
    out.update({f"CCRm {v}/20": case(v, 20, 150.0) for v in range(30, 131, 20)})
    out.update({f"CCRb 50 gap {gap} brake {brake}": case(50, 50, float(gap), brake)
                for gap in (12, 40) for brake in (2, 6)})
    return out


def impact_speed(policy, scenario):
    """Closing speed at contact in km/h, or None if there is no contact."""
    env = AdasEnv(scenario)
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
    if info["collision"]:
        return (info["speed"] - info["lead_speed"]) / KMH
    return None


if __name__ == "__main__":
    from .controllers import policy as rules
    from .mpc import policy as predictive

    drivers = {"rules": rules, "predictive": predictive}
    try:
        from .train import load_policy
        drivers["trained"] = load_policy()
    except (OSError, ImportError):
        print("no trained model found, skipping it")
    print(f"{'case (km/h)':26s}" + "".join(f"{n:>12s}" for n in drivers))
    hits = dict.fromkeys(drivers, 0)
    for name, scenario in cases().items():
        row = f"{name:26s}"
        for driver, policy in drivers.items():
            speed = impact_speed(policy, scenario)
            hits[driver] += speed is not None
            row += f"{'-' if speed is None else format(speed, '.0f'):>12s}"
        print(row, flush=True)
    print(f"{'collisions':26s}" + "".join(f"{hits[n]:>12d}" for n in drivers))
