# adas-road-sim

A small road simulator for trying driver assistance features: lane keeping, adaptive
cruise control, emergency braking and lane changes. It has a rule-based driver, a
driver trained with reinforcement learning (PPO) and a camera-based lane keeper. The
core runs on a CPU with NumPy and Gymnasium.

![cut-in scenario](docs/cut_in.gif)

## Quick start

    pip install -e ".[train,plot,test]"
    python3 -m pytest
    python3 -m adas.evaluate               # rule-based driver on the fixed scenarios
    python3 -m adas.evaluate --robust      # with noise, lag, delay, rain and night
    python3 scripts/render_demo.py --scenario cut_in

## Train

Model files are not included, so train them first.

    python3 -m adas.train --steps 1500000  # PPO driver, saved to runs/ppo.pt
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

Where the rule-based driver fails (10 seeds each):

- 0.5 s reaction delay: always fails curved lane keeping.
- Rain at night: always collides with the stopped vehicle, where stopping takes longer
  than the sensor range allows, and always fails the speed limit change.
- Noise, lag, delay and rain combined: 99% pass, with one pedestrian collision.

Camera lane keeping stayed in lane on 20 unseen roads, with a mean lateral error of
0.064 m against 0.011 m using the true position. The camera is a synthetic view with
only the two lane lines, so this says nothing about real images.

## Safety filter

`adas.safety.safe_policy` wraps any driver and limits its throttle and brake when the
gap ahead gets unsafe. The idea comes from the control-barrier filter in
[rosnav](https://github.com/darshmenon/rosnav).

    python3 -m adas.safety

With a driver that always uses full throttle, the filter cuts scenarios with a
collision from four to two (hard-braking lead and cut-in remain). It does not change
the pass count of the rule-based or trained driver.

## MetaDrive traffic

    pip install metadrive-simulator==0.4.3
    python3 -m metadrive.pull_asset
    python3 -m adas.metadrive_backend --seeds 5

On 5 maps the rule-based driver finished 4 and left the road on 1. It reads the true
positions from MetaDrive and does not plan routes or change lanes.

## 3D replay (not tested yet)

    python3 -m adas.export cut_in runs/cut_in.json
    blender -b -P scripts/blender_scene.py -- runs/cut_in.json runs/cut_in.blend

For Isaac Sim see [docs/isaac.md](docs/isaac.md). Neither script has been run yet.

## Notes

[docs/research.md](docs/research.md) lists other simulators and test sources.
