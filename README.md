# adas-road-sim

A small road simulator for trying driver assistance features: lane keeping, adaptive
cruise control, emergency braking and lane changes. It has a rule-based driver, a
driver trained with reinforcement learning (PPO) and a camera-based lane keeper. The
core runs on a CPU with NumPy and Gymnasium.

![cut-in scenario](docs/cut_in.gif)

## Status

The rule-based driver on 8 road scenarios and 11 conditions (clean, two noise levels,
lag, delay, rain, night, night with rain, combined). Numbers below are passes out of
trials on seeds not used for tuning.

| case | before | now |
|---|---|---|
| curved lane keeping, 0.5 s reaction delay | 0/150 | 150/150 (lane keeping retuned) |
| curved lane keeping, high sensor noise | 150/150 | 145/150 (the cost of that retune) |
| speed limit change in night with rain | 0/50 | 50/50 with the opt-in over-speed braking, 0/50 without |
| pedestrian crossing, combined conditions | about 90% (544/600) | open: the pedestrian is seen too late |
| same crossing, marked with a caution zone | 92/100 unmarked | 99 to 100/100 |
| stopped vehicle in night with rain | | impossible by physics, marked invalid |

Over all 8 scenarios and 11 conditions (4350 trials, seeds 3000 to 3049) the totals are 4242
for the original controller, 4291 with the lane keeping retune and 4341 with the over-speed
braking added. No cell was worse than the retuned version by more than 2.

- **Lane keeping:** the constants were retuned for delay. A search over 192 settings found none
  that keeps both the delay case and high noise perfect. Lane changes keep their old gains.
- **Over-speed braking:** off by default (see Options). Idea: IDM's braking fades as the speed
  nears a limit, so the car is still too fast at a lower sign.
- **Pedestrians:** the pedestrian only appears in the observation once it is inside the lane,
  so braking starts late. About 10% of the combined-condition trials end in a collision, mostly
  with a short trigger distance. Fixing that needs a pedestrian track in the observation. A
  caution zone (below) fixes it only where a crossing is marked in advance.
- **Impossible cases:** stopped_vehicle in night with rain needs 62.5 m to stop and the sensor
  sees 50 m. Such trials are listed in `INFEASIBLE` in `adas/evaluate.py` and written as `invalid`.
- **Brake threat number (btn column):** the deceleration needed at first sight divided by the
  most the road allows. Above 1, braking alone cannot avoid the collision.

## Quick start

    pip install -e ".[train,plot,test]"
    python3 -m pytest
    python3 -m adas.evaluate               # rule-based driver on the fixed scenarios
    python3 -m adas.evaluate --robust      # with noise, lag, delay, rain and night
    python3 scripts/render_demo.py --scenario cut_in

## Run each feature

Pass scenario names to `adas.evaluate` to run just those.

    python3 -m adas.evaluate straight_lane_keep curved_lane_keep       # lane keeping
    python3 -m adas.evaluate cruise_slow_lead speed_limit_change       # cruise control
    python3 -m adas.evaluate lead_hard_brake stopped_vehicle pedestrian_crossing  # emergency braking

Plain runs use the scenario as written. For several random seeds add `--robust --seeds N`
(pass rate per perturbation level) or `--csv FILE --seeds N`; `--seeds` alone has no effect.
`scripts/render_demo.py --scenario NAME` makes a GIF of any of them (needs matplotlib and pillow).

## Options

    python3 -m adas.evaluate cut_in --seeds 30 --csv trials.csv
    python3 -m adas.evaluate cut_in --seeds 30 --first-seed 300 --csv more.csv   # fresh seeds
    python3 -m adas.evaluate cut_in --levels clean rain night_rain --seeds 30 --csv t.csv
    python3 -m adas.evaluate cut_in --filter --seeds 30 --csv t.csv              # braking safety filter

`--csv` writes `seed,success,status,level,scenario,btn,btn_early`, one row per trial, for
checking pass rates with an external gate. `seed` numbers the trials; `--first-seed N` starts the
seeds at N. `status` is `invalid` for the impossible cases above.

Over-speed braking (off by default) brakes at up to 4.8 m/s^2 while the speed is above the set
speed, with the floor growing with the excess:

    from adas.controllers import overspeed_policy
    from adas.evaluate import evaluate_robust
    from adas.controllers import lane_change_policy
    evaluate_robust(overspeed_policy, lane_change_policy, ["speed_limit_change"], 30,
                    levels=["night_rain"])

A caution zone gives a marked stretch a known lower target speed, like a speed limit sign
but only as advice. It is off by default and belongs only at a real crossing:

    from dataclasses import replace
    from adas.scenarios import SCENARIOS
    scenario = replace(SCENARIOS["pedestrian_crossing"](), caution_zones=[(100.0, 170.0, 13.0)])
    # (start_s, end_s, speed in m/s); run it with adas.evaluate.run_scenario(policy, name, scenario)

A scenario can be written as a static scene description (road, crossing, pedestrian, lead,
signs, zones, sensor limits and the brake threat number at kerb sight) for another renderer:

    python3 -m adas.scene pedestrian_crossing combined 11 runs/scene.json

Tests: `python3 -m pytest --ignore=tests/test_train.py` (about 20 s). Some tests are expected
failures: they describe fixes not yet made, such as the pedestrian cases.

## Train

Model files are not included, so train them first.

    python3 -m adas.train --steps 1500000  # PPO driver, saved to runs/ppo.pt
    python3 -m adas.train --robust --steps 3000000 --out runs/ppo_robust.pt  # with delay and noise
    python3 -m adas.compare                # rules against the trained driver
    python3 -m adas.lanes train            # camera lane detector

## Results

The simulator is simple (kinematic car, one lead vehicle), so these numbers say
nothing about real-road safety. The scenarios are not a Euro NCAP or UN R171 test.

| scenario | rules | trained |
|---|---|---|
| straight_lane_keep | pass | pass |
| curved_lane_keep | pass | pass |
| cruise_slow_lead | pass | pass |
| lead_hard_brake | pass | pass |
| cut_in | pass | pass |
| stopped_vehicle | pass | pass |
| pedestrian_crossing | pass | pass |
| speed_limit_change | pass | fail |

The trained driver comes from a single run of about 1.2 million steps. It never saw
speed limits or pedestrians in training. The rule-based driver also passes the three
lane change scenarios.

On 18 rear-approach cases with rain, noise, 0.2 s lag and 0.2 s delay, 5 noise seeds each
(90 runs), the trained driver above fails 83 by leaving the lane. One trained with
`--robust` (3 million steps, one run) stays in its lane but collides in 28; with the
safety filter around it, there were no collisions or lane departures.

That is not a full pass: the check ignores speed, and this driver does not hold the set
speed. Asked for 10 km/h it reaches 44, asked for 30 it reaches 54. In the 130 km/h case
it has slowed to 102 km/h before the target appears, which makes that case easier than
it should be. These numbers are from local model files and are not a committed test.

Where the rule-based driver fails (see Status for the numbers):

- Rain with night and the stopped vehicle: impossible, stopping takes longer than the
  sensor range allows.
- Speed limit change in night with rain: fixed only with the opt-in over-speed braking.
- Combined noise, lag, delay and rain: the pedestrian is seen too late, about 10% collide.

Camera lane keeping stayed in lane on 20 unseen roads, with a mean lateral error of
0.064 m against 0.011 m using the true position. The camera is a synthetic view with
only the two lane lines, so this says nothing about real images.

## Safety filter

`adas.safety.safe_policy` wraps any driver and limits its throttle and brake when the
gap ahead gets unsafe. The idea comes from the control-barrier filter in
rosnav, a ROS 2 navigation project.

    python3 -m adas.safety

To use it in your own code, wrap a driver. The defaults are `min_gap=3.0` m,
`alpha=1.0` and `brake=5.0` m/s^2 (the braking the filter assumes for both cars,
which is what a wet road allows).

    from adas.safety import safe_policy
    driver = safe_policy(my_driver, min_gap=3.0)

The filter only lowers the throttle command. It never changes steering or overrides
a braking request except to brake harder. It assumes the lead car keeps its current
speed, and brakes fully when the time to collision drops below `ttc=2.5` s.

With a driver that always uses full throttle, the filter cuts scenarios with a
collision from four to one. The cut-in remains: at that driver's speed it needs more
braking than the car has. The 2.5 s threshold was chosen on these scenarios. It does not change
the pass count of the rule-based or trained driver.

Scored with a pass-rate gate (Wilson interval and paired comparison): the
rule-based driver with and without the filter, 8 road scenarios at 100 seeds each
under clean, rain, night and night-rain (3200 trials per driver). The 100 trials that no
driver can pass (see Limits) are marked invalid, so 3100 count. Both drivers pass 2994
of 3100 (Wilson lower bound 0.959) and not one seed differs, so the gate says PASS with
no regression. The filter neither helps nor hurts this driver here. The 106 remaining
failures are the same seeds either way. Reproduce with `--levels clean rain night
night_rain --seeds 100 [--filter] --csv FILE`, about 4 minutes on one core.

## Limits

Some cases cannot be passed by any driver, so they are reported as such and not counted
as failures:

- stopped_vehicle in night with rain: the car is at 25 m/s and the wet road allows 5.0 m/s^2,
  so stopping takes 25^2 / (2 x 5.0) = 62.5 m, but the sensor sees 50 m. Rain alone (80 m of
  sensing, 31 m needed) is feasible and passes.

The simulator is a single-lane kinematic model with one lead vehicle,
one pedestrian and no real sensors.

## Early pedestrian warning

`Scenario(pedestrian_track=True)` reports a pedestrian walking towards the lane before
they are in it, using a constant-velocity prediction. It is off by default. With the
rule-based driver on 300 runs of `pedestrian_crossing` with noise, lag, delay and rain,
collisions went from 26 to 0
(seeds 300 to 599; 31 to 0 on seeds 0 to 299). It assumes the pedestrian is perfectly detected while
still outside the lane, which a real sensor would not do.

## Theory and tyre dynamics

`Scenario(tyres=True)` swaps the kinematic car for a dynamic model with tyre slip and a
grip limit. [docs/theory.md](docs/theory.md) derives the delay the lane keeper can
tolerate and its error in a turn, and compares both with the simulator.

    python3 -m adas.theory

## MetaDrive traffic

    pip install metadrive-simulator==0.4.3
    python3 -m metadrive.pull_asset
    python3 -m adas.metadrive_backend --seeds 5

On 5 maps the rule-based driver finished 4 and left the road on 1. It reads the true
positions from MetaDrive and does not plan routes or change lanes.

## 3D replay

    python3 -m adas.export cut_in runs/cut_in.json
    blender -b -P scripts/blender_scene.py -- runs/cut_in.json runs/cut_in.blend --still runs/cut_in.png

Add `--prius third_party/car_demo/prius_description` to use the car model from
[docs/models.md](docs/models.md). For Isaac Sim see [docs/isaac.md](docs/isaac.md); that
script has not been run yet.

## Notes

[docs/research.md](docs/research.md) lists other simulators and test sources.

## License

Apache-2.0, see [LICENSE](LICENSE).
