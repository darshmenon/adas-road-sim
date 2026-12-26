"""Change into the left lane on request, after checking the blind spot.

A separate env so that AdasEnv keeps its 8-value observation. Observation (12):
the 8 of AdasEnv (d stays relative to the starting lane), then change requested,
and for the nearest vehicle in the left lane: relative position / 60, relative
speed / 15, seen. Action: [steer, accel], as in AdasEnv.
"""
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from .env import CAR_LENGTH, CAR_WIDTH, DT, AdasEnv, Scenario
from .road import Road

REAR_RANGE = 60.0    # m, blind spot and rear radar
GOAL_TOLERANCE = 0.5  # m from the target lane centre at the end


@dataclass
class LaneChangeScenario(Scenario):
    request_time: float = 3.0
    # (start position relative to the ego, m; speed, m/s), constant speed
    adjacent: list = field(default_factory=list)


class LaneChangeEnv(AdasEnv):
    def __init__(self, scenario):
        super().__init__(scenario)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)

    def reset(self, *, seed=None, options=None):
        self.adj = [list(v) for v in self.scenario.adjacent]
        self._entered = self.unsafe_entry = False
        return super().reset(seed=seed)

    def _lead_in_path(self):
        return self.lead_s is not None and abs(self.d) < CAR_WIDTH

    def _off_lane(self):
        half = self.road.lane_width / 2
        return not -half <= self.d <= self.road.lane_width + half

    def _collision(self):
        beside = abs(self.road.lane_width - self.d) < CAR_WIDTH
        return super()._collision() or (
            beside and any(abs(s - self.s) < CAR_LENGTH for s, _ in self.adj))

    def _obs(self):
        sc = self.scenario
        obs = super()._obs()
        requested = float(self.t >= sc.request_time)
        reach = min(REAR_RANGE, sc.sensor_range)
        near = [(s - self.s, v) for s, v in self.adj if abs(s - self.s) < reach]
        extra = [requested, 1.0, 0.0, 0.0]
        if near:
            rel_s, v = min(near, key=lambda x: abs(x[0]))
            extra = [requested, (rel_s + self._noise(sc.gap_noise)) / REAR_RANGE,
                     (v + self._noise(sc.speed_noise) - self.v) / 15.0, 1.0]
        return np.concatenate([obs, np.array(extra, dtype=np.float32)])

    def _check_entry(self):
        """Judge, on ground truth, the moment the car's side crosses the line."""
        inside = self.d > (self.road.lane_width - CAR_WIDTH) / 2
        if inside and not self._entered:
            for s, v in self.adj:
                rel = s - self.s
                closing = v - self.v if rel < 0 else self.v - v
                if abs(rel) - CAR_LENGTH < 2.0 + 2.0 * max(closing, 0.0):
                    self.unsafe_entry = True
        self._entered = inside

    def step(self, action):
        for vehicle in self.adj:
            vehicle[0] += vehicle[1] * DT
        obs, _, terminated, truncated, info = super().step(action)
        self._check_entry()
        goal = self.road.lane_width if self.t >= self.scenario.request_time else 0.0
        reward = 1.0 - ((self.d - goal) / self.road.lane_width) ** 2 - 100.0 * terminated
        info["unsafe_entry"] = self.unsafe_entry
        return obs, float(reward), terminated, truncated, info


def _scenario(name, **kwargs):
    return LaneChangeScenario(name=name, road=Road([(1000.0, 0.0)]), ego_speed=22.0,
                              set_speed=22.0, duration=25.0, **kwargs)


def lane_change_clear():
    """Empty left lane."""
    return _scenario("lane_change_clear")


def lane_change_blind_spot():
    """A slightly slower vehicle is alongside when the change is requested."""
    return _scenario("lane_change_blind_spot", adjacent=[(4.0, 20.0)])


def lane_change_fast_approach():
    """Overtaking a slow lead while a vehicle 8 m/s faster comes up in the left lane."""
    return _scenario("lane_change_fast_approach", adjacent=[(-40.0, 30.0)],
                     lead_gap=70.0, lead_speed=17.0)


LANE_CHANGE_SCENARIOS = {f.__name__: f for f in (
    lane_change_clear, lane_change_blind_spot, lane_change_fast_approach)}


def run_lane_change(policy, name, scenario=None, seed=0):
    env = LaneChangeEnv(scenario or LANE_CHANGE_SCENARIOS[name]())
    obs, info = env.reset(seed=seed)
    done, changed_at, max_decel, min_gap = False, np.inf, 0.0, np.inf
    while not done:
        speed = info["speed"]
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
        max_decel = max(max_decel, (speed - info["speed"]) / DT)
        if info["gap"] is not None:
            min_gap = min(min_gap, info["gap"])
        if changed_at == np.inf and abs(info["d"] - env.road.lane_width) < GOAL_TOLERANCE:
            changed_at = info["t"]
    completed = abs(info["d"] - env.road.lane_width) < GOAL_TOLERANCE
    return {
        "pass": bool(completed and not info["collision"] and not info["off_lane"]
                     and not env.unsafe_entry),
        "collision": bool(info["collision"]),
        "off_lane": bool(info["off_lane"]),
        "completed": bool(completed),
        "unsafe_entry": bool(env.unsafe_entry),
        "changed_at": float(changed_at),
        "min_gap": float(min_gap),
        "max_decel": float(max_decel),
        "distance": float(info["s"]),
    }
