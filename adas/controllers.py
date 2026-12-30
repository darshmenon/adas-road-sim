"""Classical baseline: lane keeping, IDM cruise control and an AEB override.

Uses only the observation (and the vehicle constants), never the env state.
"""
import numpy as np

from .env import CAR_LENGTH, MAX_ACCEL, MAX_BRAKE, MAX_STEER, SENSOR_RANGE, WHEELBASE

# lane keeping: desired closed-loop natural frequency (rad/s) and damping
# (gentle enough to stay stable with about 0.5 s of delay or lag)
LK_FREQ = 1.0
LK_DAMPING = 1.4
# weight of the curvature 20 m ahead in the feedforward, to start turning early
LK_PREVIEW = 0.45
# the gains lane changes were tuned and tested with (before the retune above for delay)
LC_FREQ, LC_DAMPING, LC_PREVIEW = 1.2, 1.0, 0.35
# obs[6] at or above this means no lead is seen
NO_LEAD = 0.999
# IDM
IDM_ACCEL = 2.0
IDM_DECEL = 2.5
TIME_GAP = 1.5
STANDSTILL_GAP = 4.0
# AEB
AEB_TTC = 1.5        # s
AEB_DECEL = 4.0      # m/s^2 of required deceleration
AEB_MARGIN = 2.0     # m
# opt-in: firm braking while over the set speed. IDM's free-road term fades as the speed
# nears the target, so after a lower limit sign is seen the car is still too fast at the
# sign (known_failures.md, group B). 4.8 m/s^2 stays under the 5.0 that rain allows.
OVERSPEED_DECEL = 4.8  # m/s^2
OVERSPEED_TOLERANCE = 0.05  # m/s over the set speed before it applies
# the floor grows with the excess (1/s), so a small excess, such as a start a little over the
# set speed, gets a gentle floor and only a large one reaches OVERSPEED_DECEL
OVERSPEED_GAIN = 1.5


def lane_keep(d, psi, v, curvature, freq=None, damping=None):
    """Steering angle (rad): curvature feedforward plus speed-scheduled feedback."""
    freq = LK_FREQ if freq is None else freq
    damping = LK_DAMPING if damping is None else damping
    v = max(v, 5.0)
    feedback = -WHEELBASE / v ** 2 * (freq ** 2 * d + 2 * damping * freq * v * psi)
    return np.arctan(WHEELBASE * curvature) + feedback


def preview_curvature(obs, preview=None):
    """Curvature (1/m) used for the feedforward, blended from obs[4] and obs[5]."""
    preview = LK_PREVIEW if preview is None else preview
    return ((1.0 - preview) * obs[4] + preview * obs[5]) * 0.01


def idm(v, set_speed, gap=None, lead_speed=0.0):
    """Intelligent Driver Model acceleration (m/s^2)."""
    a = 1.0 - (v / max(set_speed, 0.1)) ** 4
    if gap is not None:
        desired = STANDSTILL_GAP + max(
            0.0, v * TIME_GAP + v * (v - lead_speed) / (2 * np.sqrt(IDM_ACCEL * IDM_DECEL)))
        a -= (desired / max(gap, 0.1)) ** 2
    return IDM_ACCEL * a


def aeb_needed(v, gap, lead_speed):
    """True if time to collision or the required deceleration is critical."""
    closing = v - lead_speed
    if closing <= 0.1:
        return False
    required = closing ** 2 / (2 * max(gap - AEB_MARGIN, 0.1))
    return gap / closing < AEB_TTC or required > AEB_DECEL


def policy(obs, overspeed_decel=None):
    """obs (8) -> [steer, accel], both in [-1, 1].

    overspeed_decel (m/s^2, off by default): brake at least this hard while the speed is
    above the set speed (see OVERSPEED_DECEL)."""
    obs = [float(x) for x in obs]
    d = obs[0] * 3.5          # the observation is normalised by lane width
    psi = obs[1] * 0.5
    v = obs[2] * 30.0
    set_speed = v + obs[3] * 10.0

    gap, lead_speed = None, 0.0
    if obs[6] < NO_LEAD:
        gap = obs[6] * SENSOR_RANGE
        lead_speed = v + obs[7] * 15.0

    steer = lane_keep(d, psi, v, preview_curvature(obs)) / MAX_STEER
    accel = idm(v, set_speed, gap, lead_speed)
    if overspeed_decel and v > set_speed + OVERSPEED_TOLERANCE:
        accel = min(accel, -min(overspeed_decel, OVERSPEED_GAIN * (v - set_speed)))
    if gap is not None and aeb_needed(v, gap, lead_speed):
        accel = -MAX_BRAKE
    accel /= MAX_ACCEL if accel >= 0 else MAX_BRAKE
    return np.clip([steer, accel], -1.0, 1.0).astype(np.float32)


def lane_change_policy(obs):
    """obs (12, see lane_change.py) -> [steer, accel]: blind-spot check, then move left."""
    obs = [float(x) for x in obs]
    d, psi, v = obs[0] * 3.5, obs[1] * 0.5, obs[2] * 30.0
    requested, seen = obs[8] > 0.5, obs[11] > 0.5
    safe = True
    if seen:
        rel_s, rel_v = obs[9] * 60.0, obs[10] * 15.0
        closing = max(rel_v if rel_s < 0 else -rel_v, 0.0)
        safe = abs(rel_s) - CAR_LENGTH > 5.0 + 4.0 * closing
    # once well over the line, finish the manoeuvre
    target = 3.5 if requested and (safe or d > 1.75) else 0.0
    # limiting the offset fed to the lane keeper limits the lateral speed
    error = float(np.clip(d - target, -1.0, 1.0))
    steer = lane_keep(error, psi, v, preview_curvature(obs, LC_PREVIEW), LC_FREQ, LC_DAMPING) / MAX_STEER
    accel = policy(obs[:8])[1]
    return np.clip([steer, accel], -1.0, 1.0).astype(np.float32)


def overspeed_policy(obs):
    """The rule-based driver with the over-speed braking floor switched on."""
    return policy(obs, overspeed_decel=OVERSPEED_DECEL)
