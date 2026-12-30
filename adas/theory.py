"""Stability and handling results for the car models and the rule-based lane keeper.

    python -m adas.theory
"""
import numpy as np

from .controllers import LK_DAMPING, LK_FREQ, preview_curvature
from .controllers import policy as rules
from .dynamics import CF, CR, LF, LR, MASS, YAW_INERTIA
from .env import MAX_STEER

WHEELBASE = LF + LR


def understeer_gradient():
    """rad per m/s^2: extra steering needed for each unit of lateral acceleration."""
    return MASS / WHEELBASE * (LR / CF - LF / CR)


def steady_yaw_gain(v):
    """Yaw rate per steering angle (1/s) in a steady turn."""
    return v / (WHEELBASE + understeer_gradient() * v ** 2)


def steady_sideslip(v, curvature):
    """Sideslip angle (rad, vy / v) in a steady turn."""
    return curvature * (LR - MASS * LF * v ** 2 / (WHEELBASE * CR))


def steady_offset(v, curvature, freq=LK_FREQ, damping=LK_DAMPING):
    """Predicted lane offset (m) of the uncorrected lane keeper in a steady turn with tyres.

    Two causes: the missing understeer steering, and the heading error that sideslip forces."""
    missing = understeer_gradient() * v ** 2 * curvature
    heading = -steady_sideslip(v, curvature)
    return float(-(missing * v ** 2 / WHEELBASE + 2 * damping * freq * v * heading) / freq ** 2)


def understeer_policy(obs):
    """The rule-based driver with the steady-turn tyre slip put into its feedforward."""
    v = float(obs[2]) * 30.0
    curvature = preview_curvature(obs)
    seen = np.array(obs, dtype=float)
    seen[1] += steady_sideslip(v, curvature) / 0.5  # heading error to hold is -sideslip
    action = np.array(rules(seen), dtype=float)
    action[0] += understeer_gradient() * v ** 2 * curvature / MAX_STEER
    return np.clip(action, -1.0, 1.0)


def kinematic_delay_margin(freq=LK_FREQ, damping=LK_DAMPING):
    """Longest delay (s) the lane keeper tolerates on the kinematic model, in closed form.

    The loop is (2 z w s + w^2) e^(-s T) / s^2, independent of speed."""
    a = 2 * damping * freq
    crossover = np.sqrt((a ** 2 + np.sqrt(a ** 4 + 4 * freq ** 4)) / 2)
    return float(np.arctan(a * crossover / freq ** 2) / crossover)


def dynamic_matrices(v):
    """Linearised straight-road state (d, psi, vy, r) and steering input."""
    A = np.array([
        [0, v, 1, 0],
        [0, 0, 0, 1],
        [0, 0, -(CF + CR) / (MASS * v), (LR * CR - LF * CF) / (MASS * v) - v],
        [0, 0, (LR * CR - LF * CF) / (YAW_INERTIA * v),
         -(LF ** 2 * CF + LR ** 2 * CR) / (YAW_INERTIA * v)]])
    B = np.array([0, 0, CF / MASS, LF * CF / YAW_INERTIA])
    return A, B


def feedback_gain(v, freq=LK_FREQ, damping=LK_DAMPING):
    v = max(v, 5.0)
    return WHEELBASE / v ** 2 * np.array([freq ** 2, 2 * damping * freq * v, 0.0, 0.0])


def dynamic_delay_margin(v, freq=LK_FREQ, damping=LK_DAMPING):
    """Delay margin (s) with tyre dynamics, from the loop's frequency response.

    Zero if the loop is already unstable without delay."""
    A, B = dynamic_matrices(v)
    K = feedback_gain(v, freq, damping)
    if np.linalg.eigvals(A - np.outer(B, K)).real.max() >= 0:
        return 0.0
    w = np.logspace(-2, 2, 20000)
    loop = K @ np.linalg.solve(1j * w[:, None, None] * np.eye(4) - A,
                               np.broadcast_to(B[:, None], (len(w), 4, 1)))[..., 0].T
    mag, phase = np.abs(loop), np.angle(loop)
    cross = np.flatnonzero(np.diff(np.sign(mag - 1.0)))
    return float(min((np.pi + phase[i]) % (2 * np.pi) / w[i] for i in cross))


def simulated_delay_limit(v, tyres=False):
    """Longest reaction delay (s, in simulator steps) at which a 0.2 m offset still dies out."""
    from .controllers import policy
    from .env import DT, AdasEnv, Scenario
    from .road import Road

    def settles(delay):
        env = AdasEnv(Scenario(road=Road([(3000.0, 0.0)]), ego_speed=v, set_speed=v,
                               init_offset=0.2, duration=60.0, reaction_delay=delay,
                               tyres=tyres))
        obs, _ = env.reset(seed=0)
        late, done = 0.0, False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            if info["t"] > 50.0:
                late = max(late, abs(info["d"]))
        return not terminated and late < 0.02

    steps = 0
    while steps < 40 and settles((steps + 1) * DT):
        steps += 1
    return steps * DT


if __name__ == "__main__":
    k = understeer_gradient()
    print(f"understeer gradient {k:.5f} rad/(m/s^2), characteristic speed "
          f"{np.sqrt(WHEELBASE / k):.1f} m/s")
    print(f"kinematic delay margin (closed form) {kinematic_delay_margin():.3f} s")
    print(f"{'speed':>6s}{'sim kinematic':>15s}{'theory tyres':>14s}{'sim tyres':>11s}")
    for v in (10.0, 20.0, 30.0):
        print(f"{v:6.0f}{simulated_delay_limit(v):15.2f}{dynamic_delay_margin(v):14.2f}"
              f"{simulated_delay_limit(v, tyres=True):11.2f}", flush=True)
