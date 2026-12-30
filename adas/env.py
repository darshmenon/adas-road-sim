"""Ego car in its lane with an optional lead vehicle (lane keeping, ACC, AEB).

State is kept in road coordinates: s (along), d (left of lane centre), psi (heading error).
Action: [steer, accel], both in [-1, 1].

Sensor noise, actuator lag, reaction delay, weather, a crossing pedestrian and
speed limit signs are Scenario options, all off by default.
"""
from collections import deque
from dataclasses import dataclass, field, replace

import gymnasium as gym
import numpy as np

from .dynamics import MIN_SPEED, lateral_step
from .road import Road, random_road

DT = 0.05
WHEELBASE = 2.7
CAR_LENGTH = 4.5
MAX_STEER = 0.5      # rad
MAX_ACCEL = 3.0      # m/s^2
MAX_BRAKE = 8.0      # m/s^2
SENSOR_RANGE = 120.0
CAR_WIDTH = 1.8
PED_START = -4.0     # m, lateral start of the pedestrian (right of the lane)
PED_RADIUS = 0.3     # m
TRACK_MARGIN = 1.0   # s, slack on the predicted arrival
SIGN_RANGE = 100.0   # m, distance at which a speed limit sign is read

# rain: less grip and some clutter; night: shorter, noisier sensing
WEATHER = {
    "rain": dict(max_brake=5.0, sensor_range=80.0, gap_noise=0.5, speed_noise=0.3),
    "night": dict(sensor_range=60.0, lat_noise=0.05, gap_noise=0.7, speed_noise=0.4),
    "night_rain": dict(max_brake=5.0, sensor_range=50.0, lat_noise=0.08,
                       gap_noise=1.0, speed_noise=0.6),
}


@dataclass
class Scenario:
    name: str = "random"
    road: Road = None                  # None: random road each reset
    ego_speed: float = 20.0
    set_speed: float = 25.0
    lead_gap: float = None             # bumper-to-bumper m, None: no lead at start
    lead_speed: float = 0.0
    lead_events: list = field(default_factory=list)  # (time_s, accel, min_speed)
    cut_in: tuple = None               # (time_s, gap_m, speed): lead appears
    duration: float = 30.0
    init_offset: float = 0.0
    # sensor noise, Gaussian standard deviations
    lat_noise: float = 0.0              # m, lane offset
    heading_noise: float = 0.0          # rad
    gap_noise: float = 0.0              # m, range to the object ahead
    speed_noise: float = 0.0            # m/s, its relative speed
    sensor_range: float = SENSOR_RANGE  # m
    actuator_lag: float = 0.0           # s, first-order time constant
    reaction_delay: float = 0.0         # s, from command to actuator
    max_brake: float = MAX_BRAKE        # m/s^2 the road surface allows
    pedestrian: tuple = None            # (s_m, trigger_gap_m, walk_speed)
    speed_limits: list = field(default_factory=list)  # (sign_s_m, limit_m/s)
    # opt-in: report a pedestrian walking towards the lane before they are in it
    pedestrian_track: bool = False
    # opt-in: lateral dynamics with tyre slip instead of the kinematic model
    tyres: bool = False
    # opt-in marked zones with a known caution speed (for example before a crossing):
    # (start_s_m, end_s_m, speed_m/s). Like a speed limit sign the target is lowered from
    # the moment the start is in view, but it is advice, so going faster is not a violation.
    caution_zones: list = field(default_factory=list)


def with_weather(scenario, weather):
    """Copy of the scenario under a WEATHER preset, never easier than it was."""
    changes = {}
    for key, value in WEATHER[weather].items():
        worst = min if key in ("max_brake", "sensor_range") else max
        changes[key] = worst(getattr(scenario, key), value)
    return replace(scenario, **changes)


class AdasEnv(gym.Env):
    """Observation (8): d, psi, speed, set_speed - speed, curvature now,
    curvature 20 m ahead, lead gap, lead relative speed (all roughly scaled to [-1, 1]).

    The set speed is lowered by speed limit signs, and the lead channels report
    whatever is nearest in the lane: the lead vehicle or the pedestrian."""

    metadata = {"render_modes": []}

    def __init__(self, scenario: Scenario = None):
        self.scenario = scenario or Scenario()
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        sc = self.scenario
        self.road = sc.road or random_road(self.np_random)
        self.t, self.s, self.d, self.psi = 0.0, 0.0, sc.init_offset, 0.0
        self.v = sc.ego_speed
        self.vy, self.r = 0.0, 0.0  # lateral speed and yaw rate, used with tyres
        self.lead_s = None if sc.lead_gap is None else sc.lead_gap + CAR_LENGTH
        self.lead_v = sc.lead_speed
        self._cut_in_done = False
        self.ped_y = None if sc.pedestrian is None else PED_START
        self._ped_walking = False
        self._pending = deque([np.zeros(2)] * int(round(sc.reaction_delay / DT)))
        self._applied = np.zeros(2)
        self._limits = sorted(sc.speed_limits)  # sorted once per episode
        return self._obs(), self._info()

    @property
    def gap(self):
        return None if self.lead_s is None else self.lead_s - self.s - CAR_LENGTH

    @property
    def ped_gap(self):
        """Distance from the front bumper to the pedestrian's crossing line."""
        if self.scenario.pedestrian is None:
            return None
        return self.scenario.pedestrian[0] - self.s - CAR_LENGTH / 2

    def _lead_in_path(self):
        return self.lead_s is not None

    def _ped_heading_in(self):
        """Constant-velocity prediction: will the walking pedestrian be in the car's path
        when the car gets there? Only with Scenario.pedestrian_track."""
        walk = 0.0 if self.scenario.pedestrian is None else self.scenario.pedestrian[2]
        if not (self.scenario.pedestrian_track and self._ped_walking and walk > 0):
            return False
        if self.ped_y >= -self.road.lane_width / 2:
            return False  # already in the lane or past it
        path = CAR_WIDTH / 2 + PED_RADIUS
        enters, leaves = (-path - self.ped_y) / walk, (path - self.ped_y) / walk
        # between driving on at full speed and at the present speed
        soonest = self.ped_gap / max(self.v, self.scenario.set_speed, 1.0)
        latest = self.ped_gap / max(self.v, 1.0)
        return enters <= latest + TRACK_MARGIN and leaves >= soonest - TRACK_MARGIN

    def _target(self):
        """(gap, speed) of the nearest object in the lane, or (None, None)."""
        found = [(self.gap, self.lead_v)] if self._lead_in_path() else []
        if (self.ped_y is not None and self.ped_gap > -CAR_LENGTH
                and (abs(self.ped_y) < self.road.lane_width / 2 or self._ped_heading_in())):
            found.append((self.ped_gap, 0.0))
        return min(found) if found else (None, None)

    @property
    def speed_limit(self):
        """Limit in force at the ego position, None before the first sign."""
        passed = [v for s, v in self._limits if s <= self.s]
        return passed[-1] if passed else None

    @property
    def target_speed(self):
        """Set speed, lowered by the limit in force and by lower signs already in view."""
        sc = self.scenario
        in_view = min(SIGN_RANGE, sc.sensor_range)
        limits = [v for s, v in sc.speed_limits if 0.0 < s - self.s <= in_view]
        if self.speed_limit is not None:
            limits.append(self.speed_limit)
        limits += [v for start, end, v in sc.caution_zones
                   if self.s < end and start - self.s <= in_view]
        return min([sc.set_speed, *limits])

    def _noise(self, std):
        # draws nothing when off, so the default random stream is unchanged
        return float(self.np_random.normal(0.0, std)) if std > 0 else 0.0

    def _obs(self):
        sc = self.scenario
        gap, speed = self._target()
        seen = gap is not None and gap < sc.sensor_range
        if seen:
            gap = max(gap + self._noise(sc.gap_noise), 0.0)
            speed = speed + self._noise(sc.speed_noise)
        return np.array([
            (self.d + self._noise(sc.lat_noise)) / self.road.lane_width,
            (self.psi + self._noise(sc.heading_noise)) / 0.5,
            self.v / 30.0,
            (self.target_speed - self.v) / 10.0,
            self.road.curvature(self.s) / 0.01,
            self.road.curvature(self.s + 20.0) / 0.01,
            gap / SENSOR_RANGE if seen else 1.0,
            (speed - self.v) / 15.0 if seen else 0.0,
        ], dtype=np.float32)

    def _info(self):
        """Ground truth; "gap" and "lead_speed" refer to the nearest object in the lane."""
        gap, speed = self._target()
        closing = 0.0 if gap is None else self.v - speed
        return {"t": self.t, "s": self.s, "d": self.d, "speed": self.v, "gap": gap,
                "lead_speed": speed,
                "ttc": gap / closing if gap is not None and closing > 0.1 else np.inf,
                "speed_limit": self.speed_limit,
                "pedestrian": (None if self.ped_y is None
                               else (self.scenario.pedestrian[0], self.ped_y)),
                "collision": False, "off_lane": False}

    def _collision(self):
        hit = self._lead_in_path() and self.gap <= 0.0
        if self.ped_y is not None and -CAR_LENGTH < self.ped_gap <= 0.0:
            hit = hit or abs(self.ped_y - self.d) < CAR_WIDTH / 2 + PED_RADIUS
        return bool(hit)

    def _off_lane(self):
        return abs(self.d) > self.road.lane_width / 2

    def _actuate(self, command):
        """Command after the reaction delay and the actuator lag."""
        lag = self.scenario.actuator_lag
        self._pending.append(command)
        delayed = self._pending.popleft()
        self._applied = self._applied + DT / (lag + DT) * (delayed - self._applied) \
            if lag > 0 else delayed
        return self._applied

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        sc = self.scenario
        u = self._actuate(a)
        steer = u[0] * MAX_STEER
        accel = max(u[1] * (MAX_ACCEL if u[1] >= 0 else MAX_BRAKE), -sc.max_brake)

        # kinematic bicycle in road coordinates
        k = self.road.curvature(self.s)
        if sc.tyres and self.v > MIN_SPEED:
            self.vy, self.r = lateral_step(self.vy, self.r, self.v, steer, sc.max_brake, DT)
        else:
            self.vy, self.r = 0.0, self.v * np.tan(steer) / WHEELBASE
        s_dot = (self.v * np.cos(self.psi) - self.vy * np.sin(self.psi)) / max(1.0 - self.d * k, 0.1)
        self.d += (self.v * np.sin(self.psi) + self.vy * np.cos(self.psi)) * DT
        self.psi += (self.r - k * s_dot) * DT
        self.s += s_dot * DT
        self.v = max(0.0, self.v + accel * DT)
        self.t += DT

        if sc.cut_in and not self._cut_in_done and self.t >= sc.cut_in[0]:
            self.lead_s = self.s + CAR_LENGTH + sc.cut_in[1]
            self.lead_v = sc.cut_in[2]
            self._cut_in_done = True
        elif self.lead_s is not None:
            for start, lead_accel, min_speed in sc.lead_events:
                if self.t >= start:
                    self.lead_v = max(min_speed, self.lead_v + lead_accel * DT)
            self.lead_s += self.lead_v * DT

        if sc.pedestrian is not None:
            _, trigger_gap, walk_speed = sc.pedestrian
            self._ped_walking = self._ped_walking or self.ped_gap <= trigger_gap
            if self._ped_walking:
                self.ped_y += walk_speed * DT

        info = self._info()
        info["collision"] = self._collision()
        info["off_lane"] = self._off_lane()
        terminated = info["collision"] or info["off_lane"]
        truncated = self.t >= sc.duration or self.s >= self.road.length - 1.0

        target = max(self.target_speed, 0.1)  # a limit of 0 must not divide by zero
        reward = (1.0
                  - (self.d / (self.road.lane_width / 2)) ** 2
                  - 0.5 * min(abs(self.v - target) / target, 1.0)
                  - 0.05 * float(a[0] ** 2))
        gap = info["gap"]
        if gap is not None and gap < 2.0 + 1.5 * self.v:
            # following: do not punish being slow, punish being close
            reward = (1.0 - (self.d / (self.road.lane_width / 2)) ** 2
                      - (1.0 - gap / (2.0 + 1.5 * self.v)))
        if terminated:
            reward -= 100.0
        return self._obs(), float(reward), terminated, truncated, info
