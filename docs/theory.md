# Theory: handling and stability

Notation: `v` speed, `L` wheelbase, `d` lane offset (left positive), `psi` heading error,
`delta` steering angle, `kappa` road curvature, `tau` delay. The car parameters in
`adas/dynamics.py` are typical round numbers, not measurements of a real car.

## 1. Kinematic model and the lane keeper

    d'   = v sin(psi)
    psi' = v tan(delta) / L - kappa s'

The rule-based driver steers `delta = atan(L kappa) - (L / v^2)(w^2 d + 2 z w v psi)`,
with `w = 1.0` rad/s and `z = 1.4`. Linearised, the closed loop is `d'' + 2 z w d' + w^2 d = 0`:
speed cancels, so the response is the same at any speed.

## 2. How much delay it tolerates

With a delay the open loop is `G(s) = (2 z w s + w^2) e^(-s tau) / s^2`. The gain crosses 1 at

    wc^2 = ((2 z w)^2 + sqrt((2 z w)^4 + 4 w^4)) / 2

and the loop is stable while `tau < atan(2 z w wc / w^2) / wc`, which gives 0.51 s.

## 3. Tyre slip

Each axle makes a side force from its slip angle, `F = C * slip` when small. In a steady
turn the steering needed is `delta = (L + K v^2) kappa`, where the understeer gradient is

    K = (m / L)(lr / Cf - lf / Cr) = 0.00208 rad/(m/s^2)

The car also slides slightly, with sideslip `beta = kappa (lr - m lf v^2 / (L Cr))`.

## 4. Delay limit: theory against simulation

Longest tolerated reaction delay in seconds, from `python3 -m adas.theory`. The simulator
moves in 0.05 s steps.

| speed (m/s) | kinematic theory | kinematic sim | tyre theory | tyre sim |
|---|---|---|---|---|
| 10 | 0.51 | 0.45 | 0.47 | 0.45 |
| 20 | 0.51 | 0.45 | 0.56 | 0.55 |
| 30 | 0.51 | 0.45 | 0.74 | 0.70 |

The tyre car tolerates more delay at speed because it turns less per radian of steering
than the kinematic car the gains assume, so the loop gain is lower.

## 5. Error in a turn

The lane keeper omits the `K v^2 kappa` steering and tries to hold zero heading error,
while a real turn needs `psi = -beta`. Setting the steering equal to what the turn needs:

    d = -( K v^2 kappa * v^2 / L  +  2 z w v (-beta) ) / w^2

At 20 m/s and `kappa = 0.006` this predicts -1.36 m; the simulator gives -1.38 m.
`understeer_policy` adds both terms and leaves -0.06 m.

## 6. What this does not fix

On the `curved_lane_keep` scenario with tyres the plain driver reaches 1.75 m (it leaves
the lane) and the corrected one 1.08 m, still over the 0.85 m limit. The formula is for a
steady turn in the linear tyre range; that scenario has reversing bends up to
`kappa = 0.008` at 22 m/s. Which of those two matters more has not been measured.
