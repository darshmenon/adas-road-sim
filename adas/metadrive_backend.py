"""Drive the rule-based policy in MetaDrive traffic.

    .venv/bin/python -m adas.metadrive_backend --seeds 5

The observation is built from MetaDrive's true state (no sensors). The driver
stays in its lane: no route planning or lane changes, so it can fail at
junctions and ramps.
"""
import argparse

import numpy as np

from .controllers import policy
from .env import SENSOR_RANGE

SET_SPEED = 12.0  # m/s


def observe(env):
    car = env.agent
    lane = car.navigation.current_ref_lanes[0]
    for candidate in car.navigation.current_ref_lanes:
        if abs(candidate.local_coordinates(car.position)[1]) < abs(
                lane.local_coordinates(car.position)[1]):
            lane = candidate
    s, lateral = lane.local_coordinates(car.position)
    heading = lane.heading_theta_at(s)
    psi = (car.heading_theta - heading + np.pi) % (2 * np.pi) - np.pi

    def curvature(at):
        a, b = lane.heading_theta_at(at), lane.heading_theta_at(at + 5.0)
        return ((b - a + np.pi) % (2 * np.pi) - np.pi) / 5.0

    gap, lead_speed = SENSOR_RANGE, None
    forward = np.array([np.cos(car.heading_theta), np.sin(car.heading_theta)])
    for other in env.engine.traffic_manager.vehicles:
        rel = np.array(other.position) - np.array(car.position)
        ahead = float(rel @ forward)
        side = float(forward[0] * rel[1] - forward[1] * rel[0])
        length = (car.LENGTH + other.LENGTH) / 2
        if 0 < ahead and abs(side) < 2.0 and ahead - length < gap:
            gap, lead_speed = ahead - length, float(other.speed)
    seen = lead_speed is not None
    # MetaDrive's lateral is positive to the right, ours to the left
    return np.array([
        -lateral / 3.5, psi / 0.5, car.speed / 30.0, (SET_SPEED - car.speed) / 10.0,
        curvature(s) / 0.01, curvature(s + 20.0) / 0.01,
        gap / SENSOR_RANGE if seen else 1.0,
        (lead_speed - car.speed) / 15.0 if seen else 0.0,
    ], dtype=np.float32)


def main():
    from metadrive import MetaDriveEnv

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--traffic", type=float, default=0.1)
    args = parser.parse_args()
    env = MetaDriveEnv(dict(use_render=False, traffic_density=args.traffic, map="SCS",
                            num_scenarios=args.seeds, log_level=50))
    for seed in range(args.seeds):
        env.reset(seed=seed)
        info, n = {}, 0
        for n in range(1, args.steps + 1):
            action = policy(observe(env))
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        print(f"seed {seed}: steps {n}, route {info.get('route_completion', 0):.0%}, "
              f"crash {info.get('crash', False)}, out of road {info.get('out_of_road', False)}")
    env.close()


if __name__ == "__main__":
    main()
