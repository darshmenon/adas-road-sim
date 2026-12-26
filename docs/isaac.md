# Replaying an episode in Isaac Sim

`scripts/isaac_scene.py` builds the road, lane lines, ego car and lead car from an
exported episode and replays it in Isaac Sim 4.5.

**Status: untested.** The script has only been syntax checked. It has not been run in
Isaac Sim, so the lighting, camera framing and stills still need a first run to confirm.

## Export an episode

    python -m adas.export cut_in runs/cut_in.json

## Run

Use the Python of an environment that has Isaac Sim 4.5 installed.

    export OMNI_KIT_ACCEPT_EULA=YES
    python scripts/isaac_scene.py runs/cut_in.json

Save stills without a window:

    python scripts/isaac_scene.py runs/cut_in.json --headless --stills 60,120,300 --out out/stills

Isaac Sim needs several GB of free memory. On a Linux machine that is short of it,
prefix the command with `systemd-run --user --scope -p MemoryMax=6500M` so that the
run is stopped at that limit instead of taking down other programs.

## Options

| Option | Meaning |
| --- | --- |
| `--headless` | Run without a window. With `--stills`, only those frames are rendered. |
| `--stills 60,120` | Frame indices (from 0) to save as `frame_NNNNN.png`, 960x540. |
| `--out DIR` | Folder for the stills, default `out/stills`. |
| `--speed 0.5` | Playback speed in the window, 1.0 is real time. |
| `--loop` | Repeat the replay until the window is closed. |

In the window, the view follows the ego car. After the replay the window stays open on
the last frame until you close it.

## What is in the scene

- Road surface, grass, a dashed line on the left of the ego lane and a solid line on the right.
- Ego car (blue) and lead car (red), made of simple boxes and cylinders.
- The lead car is hidden in frames where the episode has no lead. In `cut_in` it
  appears at about 5 s, which is frame 100.

The replay is kinematic: poses are taken directly from the JSON and no vehicle physics
is simulated.
