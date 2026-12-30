"""Safety filter that can wrap any driver: brake if the gap would become unsafe.

The control-barrier idea comes from cbf_safety_filter.py in
github.com/darshmenon/rosnav, reduced here to the braking axis. Barrier:
h = gap - min_gap - (v^2 - v_lead^2) / (2 * brake), the room left if both cars
brake equally hard. The filter keeps dh/dt >= -alpha * h, and brakes fully when
the time to collision or the required deceleration is critical.

The default brake is what a wet road allows (5 m/s^2), since the filter can not
see the weather. A non-finite observation makes it brake without asking the driver.

    python -m adas.safety
"""
import numpy as np

from .controllers import NO_LEAD, aeb_needed
from .env import MAX_ACCEL, MAX_BRAKE, SENSOR_RANGE


BLIND_BRAKE = 0.6  # action units, 4.8 m/s^2


def blind_steer(policy, obs, last_steer):
    """Steering for a bad observation: keep following the lane if the lane channels
    are good, otherwise hold the last steering. Braking is decided by the caller."""
    if not np.all(np.isfinite(obs[:6])):
        return last_steer
    lane_only = np.array(obs, dtype=np.float32)
    lane_only[6], lane_only[7] = 1.0, 0.0
    return float(policy(lane_only)[0])


def safe_policy(policy, min_gap=3.0, alpha=1.0, brake=5.0, ttc=2.5):
    if not (brake > 0 and alpha > 0 and min_gap >= 0 and ttc >= 0):
        raise ValueError("need brake > 0, alpha > 0, min_gap >= 0 and ttc >= 0")

    last_steer = [0.0]

    def wrapped(obs):
        if not np.all(np.isfinite(obs)):
            steer = blind_steer(policy, obs, last_steer[0])
            return np.array([steer, -BLIND_BRAKE])
        action = np.array(policy(obs), dtype=float)
        last_steer[0] = float(action[0])
        if obs[6] >= NO_LEAD:  # nothing ahead
            return action
        gap = float(obs[6]) * SENSOR_RANGE
        v = float(obs[2]) * 30.0
        lead = max(v + float(obs[7]) * 15.0, 0.0)
        h = gap - min_gap - max(v * v - lead * lead, 0.0) / (2 * brake)
        # dh/dt = (lead - v) - v * accel / brake >= -alpha * h, lead speed held
        limit = brake * (alpha * h + lead - v) / max(v, 1.0)
        limit = float(np.clip(limit, -MAX_BRAKE, MAX_ACCEL))
        if aeb_needed(v, gap, lead) or (v - lead > 0.1 and gap / (v - lead) < ttc):
            limit = -MAX_BRAKE
        action[1] = min(action[1], limit / (MAX_ACCEL if limit >= 0 else MAX_BRAKE))
        return action

    return wrapped


if __name__ == "__main__":
    from .controllers import policy as rules
    from .evaluate import evaluate

    drivers = {"full throttle": lambda obs: np.array([rules(obs)[0], 1.0]), "rules": rules}
    try:
        from .train import load_policy
        drivers["trained"] = load_policy()
    except (OSError, ImportError):
        pass
    for name, driver in drivers.items():
        for label, d in ((name, driver), (name + " + filter", safe_policy(driver))):
            res = evaluate(d)
            crashed = [s for s, r in res.items() if r["collision"]]
            passed = sum(r["pass"] for r in res.values())
            print(f"{label:24s} passed {passed}/{len(res)}  collisions: {', '.join(crashed) or 'none'}")
