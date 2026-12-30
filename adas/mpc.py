"""Predictive driver: plans 2 s of steering and acceleration with a bicycle model.

The horizon-planning idea comes from mpc_core.py in github.com/darshmenon/rosnav,
rewritten here for a car in lane coordinates. Like the other drivers it uses only
the observation. The lead is assumed to hold its speed, and the rule-based
emergency braking stays on as a backstop.

    python -m adas.mpc
"""
import numpy as np
from scipy.optimize import least_squares

from .controllers import STANDSTILL_GAP, TIME_GAP, aeb_needed
from .env import MAX_ACCEL, MAX_BRAKE, MAX_STEER, SENSOR_RANGE, WHEELBASE

HORIZON, STEP = 10, 0.2
BLIND_BRAKE = 0.6  # action units, 4.8 m/s^2
COMFORT_BRAKE = 3.0  # m/s^2 the plan counts on for stopping behind the lead


def rollout(u, d, psi, v, curvature):
    """u = HORIZON steering angles (rad) then HORIZON accelerations (m/s^2).
    Returns (HORIZON, 4): d, psi, v, distance travelled."""
    out = np.empty((HORIZON, 4))
    s = 0.0
    for k in range(HORIZON):
        steer, accel = u[k], u[HORIZON + k]
        d += v * np.sin(psi) * STEP
        psi += v * (np.tan(steer) / WHEELBASE - curvature[k]) * STEP
        s += v * STEP
        v = max(v + accel * STEP, 0.0)
        out[k] = d, psi, v, s
    return out


def plan(d, psi, v, set_speed, curvature, gap=None, lead_speed=0.0):
    feedforward = np.arctan(WHEELBASE * curvature)

    def residuals(u):
        states = rollout(u, d, psi, v, curvature)
        steer, accel = u[:HORIZON], u[HORIZON:]
        r = [states[:, 0] * 1.0, states[:, 1] * 3.0, (states[:, 2] - set_speed) * 0.25,
             (steer - feedforward) * 8.0, np.diff(steer, prepend=feedforward[0]) * 15.0,
             accel * 0.15, np.diff(accel, prepend=accel[0]) * 0.2]
        if gap is not None:
            t = STEP * np.arange(1, HORIZON + 1)
            gaps = gap + lead_speed * t - states[:, 3]
            follow = STANDSTILL_GAP + TIME_GAP * states[:, 2]
            stop = STANDSTILL_GAP + np.maximum(
                states[:, 2] ** 2 - lead_speed ** 2, 0.0) / (2 * COMFORT_BRAKE)
            r += [np.maximum(follow - gaps, 0.0) * 0.15, np.maximum(stop - gaps, 0.0) * 1.0]
        return np.concatenate(r)

    low = np.repeat([-MAX_STEER, -MAX_BRAKE], HORIZON)
    high = np.repeat([MAX_STEER, MAX_ACCEL], HORIZON)
    start = np.concatenate([np.clip(feedforward, -MAX_STEER, MAX_STEER), np.zeros(HORIZON)])
    u = least_squares(residuals, start, bounds=(low, high), max_nfev=15).x
    return u[0], u[HORIZON]


def policy(obs):
    """obs (8) -> [steer, accel], both in [-1, 1]. Brakes on a non-finite observation."""
    if not np.all(np.isfinite(obs)):
        steer = 0.0
        if np.all(np.isfinite(obs[:6])):  # the lane is still known: keep steering along it
            steer = policy(np.array([*obs[:6], 1.0, 0.0], dtype=np.float32))[0]
        return np.array([steer, -BLIND_BRAKE], dtype=np.float32)
    obs = [float(x) for x in obs]
    d, psi, v = obs[0] * 3.5, obs[1] * 0.5, obs[2] * 30.0
    now, ahead = obs[4] * 0.01, obs[5] * 0.01
    # curvature now and 20 m ahead, spread over the distance covered in the horizon
    reach = max(v, 1.0) * STEP * np.arange(HORIZON)
    curvature = now + (ahead - now) * np.clip(reach / 20.0, 0.0, 1.0)

    gap, lead_speed = None, 0.0
    if obs[6] < 0.999:
        gap = obs[6] * SENSOR_RANGE
        lead_speed = v + obs[7] * 15.0

    steer, accel = plan(d, psi, v, v + obs[3] * 10.0, curvature, gap, lead_speed)
    if gap is not None and aeb_needed(v, gap, lead_speed):
        accel = -MAX_BRAKE
    accel /= MAX_ACCEL if accel >= 0 else MAX_BRAKE
    return np.clip([steer / MAX_STEER, accel], -1.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    from .controllers import policy as rules
    from .evaluate import evaluate

    for name, driver in (("rules", rules), ("predictive", policy)):
        res = evaluate(driver)
        print(f"{name}: passed {sum(r['pass'] for r in res.values())}/{len(res)}")
        for scenario, r in res.items():
            print(f"  {scenario:22s} {'pass' if r['pass'] else 'FAIL'}  "
                  f"lat {r['max_lateral_error']:.2f} m  decel {r['max_decel']:.1f}  "
                  f"min gap {r['min_gap']:.1f} m  speed err {r['mean_speed_error']:.2f}")
