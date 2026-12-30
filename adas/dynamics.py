"""Lateral dynamics with tyre slip (the dynamic "bicycle" model). SI units.

The default environment is kinematic: the wheels go where they point. Here each axle
makes a side force from its slip angle, limited by the road's grip. The parameters
are typical round numbers for a mid-size car, not measurements of one.
"""
import numpy as np

MASS = 1500.0            # kg
YAW_INERTIA = 2500.0     # kg m^2
LF, LR = 1.2, 1.5        # m, centre of mass to front and rear axle
CF = CR = 80000.0        # N/rad, cornering stiffness per axle
SUBSTEPS = 10            # tyre forces are stiff at low speed
MIN_SPEED = 3.0          # m/s, below this the slip angles are ill-defined


def tyre_force(stiffness, slip, limit):
    """Linear in slip when small, saturating at the grip limit."""
    return limit * np.tanh(stiffness * slip / limit)


def lateral_step(vy, r, vx, steer, grip, dt):
    """Advance lateral speed and yaw rate. grip is the usable acceleration (m/s^2)."""
    wheelbase = LF + LR
    h = dt / SUBSTEPS
    for _ in range(SUBSTEPS):
        front = tyre_force(CF, steer - np.arctan2(vy + LF * r, vx), grip * MASS * LR / wheelbase)
        rear = tyre_force(CR, -np.arctan2(vy - LR * r, vx), grip * MASS * LF / wheelbase)
        dvy = (front * np.cos(steer) + rear) / MASS - vx * r
        dr = (LF * front * np.cos(steer) - LR * rear) / YAW_INERTIA
        vy, r = vy + dvy * h, r + dr * h
    return float(vy), float(r)
