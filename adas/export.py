"""Run a scenario and save the road and vehicle poses as JSON for 3D renderers.

    python -m adas.export cut_in runs/cut_in.json
"""
import json
import os
import sys

from .controllers import policy
from .env import CAR_LENGTH, DT, AdasEnv
from .scenarios import SCENARIOS


def export(name, path, control=policy):
    env = AdasEnv(SCENARIOS[name]())
    obs, _ = env.reset(seed=0)
    road, frames, done = env.road, [], False
    while not done:
        obs, _, terminated, truncated, info = env.step(control(obs))
        done = terminated or truncated
        x, y, h = road.pose(env.s, env.d)
        lead = None
        if env.lead_s is not None:
            lead = road.pose(min(env.lead_s, road.length))
        walker = None
        if env.ped_y is not None:
            walker = road.pose(env.scenario.pedestrian[0], env.ped_y)[:2]
        frames.append({"t": info["t"], "ego": [x, y, h + env.psi], "lead": lead,
                       "pedestrian": walker})
    data = {"scenario": name, "dt": DT, "lane_width": road.lane_width,
            "car_length": CAR_LENGTH,
            "centre": [road.pose(i * road.ds) for i in range(len(road.curv))],
            "frames": frames}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    return data


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
