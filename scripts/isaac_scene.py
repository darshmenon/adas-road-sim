"""Build the road and cars from an exported episode in Isaac Sim 4.5 and replay it.

    python scripts/isaac_scene.py runs/cut_in.json
    python scripts/isaac_scene.py runs/cut_in.json --headless --stills 60,120,300 --out out/stills

The replay is kinematic: poses come straight from the JSON, no physics is simulated.
"""
import argparse
import json
import math
import os
import time

p = argparse.ArgumentParser(description="Replay an exported ADAS episode in Isaac Sim.")
p.add_argument("episode", help="JSON file written by adas.export")
p.add_argument("--headless", action="store_true", help="run without a window")
p.add_argument("--stills", default="", help="comma separated frame indices to save as PNG")
p.add_argument("--out", default="out/stills", help="folder for the stills")
p.add_argument("--speed", type=float, default=1.0, help="playback speed in the window")
p.add_argument("--loop", action="store_true", help="repeat the replay until the window is closed")
args, _ = p.parse_known_args()

# Read and check the input before starting Kit, so that a mistake fails fast.
with open(os.path.abspath(args.episode)) as f:
    data = json.load(f)
frames = data["frames"]
stills = sorted({int(s) for s in args.stills.split(",") if s.strip()})
if not frames:
    p.error("the episode has no frames")
if stills and not 0 <= stills[0] <= stills[-1] < len(frames):
    p.error(f"--stills indices must be between 0 and {len(frames) - 1}")
if args.speed <= 0:
    p.error("--speed must be positive")
if args.headless and args.loop:
    p.error("--loop needs a window")
out_dir = os.path.abspath(args.out)

WIDTH, HEIGHT = 960, 540

from isaacsim import SimulationApp

app = SimulationApp({"headless": args.headless, "create_new_stage": False,
                     "width": WIDTH, "height": HEIGHT})

import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.sensors.camera import Camera
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

world = World(stage_units_in_meters=1.0)
stage = omni.usd.get_context().get_stage()


def material(name, rgb, rough=0.8):
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def strip(name, offset, width, z, mat, dash=None):
    """Ribbon following the centreline, offset to the left; dash=(on, period) in samples."""
    pts = data["centre"]
    verts = [Gf.Vec3f(x - math.sin(h) * side, y + math.cos(h) * side, z)
             for x, y, h in pts
             for side in (offset + width / 2, offset - width / 2)]
    quads = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(pts) - 1)
             if dash is None or i % dash[1] < dash[0]]
    mesh = UsdGeom.Mesh.Define(stage, f"/World/Road/{name}")
    mesh.CreatePointsAttr(verts)
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr([i for quad in quads for i in quad])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    bind(mesh.GetPrim(), mat)


def box(path, size, loc, mat):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    cube.AddTranslateOp().Set(Gf.Vec3d(*loc))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(cube.GetPrim(), mat)


def wheel(path, loc, mat, radius=0.35, width=0.3):
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateAxisAttr(UsdGeom.Tokens.y)
    cyl.CreateRadiusAttr(radius)
    cyl.CreateHeightAttr(width)
    cyl.CreateExtentAttr([Gf.Vec3f(-radius, -width / 2, -radius),
                          Gf.Vec3f(radius, width / 2, radius)])
    cyl.AddTranslateOp().Set(Gf.Vec3d(*loc))
    bind(cyl.GetPrim(), mat)


class Car:
    """Boxes and wheels under one Xform whose origin is the car centre on the ground."""

    def __init__(self, name, rgb):
        path = f"/World/{name}"
        root = UsdGeom.Xform.Define(stage, path)
        self.translate = root.AddTranslateOp()
        self.yaw = root.AddRotateZOp()
        self.image = UsdGeom.Imageable(root.GetPrim())
        length = data["car_length"]
        paint = material(f"{name}_paint", rgb, 0.3)
        glass = material(f"{name}_glass", (0.02, 0.03, 0.05), 0.1)
        tyre = material(f"{name}_tyre", (0.01, 0.01, 0.01))
        box(f"{path}/body", (length, 1.9, 0.7), (0.0, 0.0, 0.75), paint)
        box(f"{path}/cabin", (length * 0.5, 1.7, 0.6), (-0.3, 0.0, 1.4), glass)
        for i, (x, y) in enumerate((x, y) for x in (-1.45, 1.45) for y in (-0.9, 0.9)):
            wheel(f"{path}/wheel_{i}", (x, y, 0.35), tyre)

    def set(self, pose):
        """pose is (x, y, heading in radians), or None to hide the car."""
        if pose is None:
            self.image.MakeInvisible()
            return
        x, y, h = pose
        self.translate.Set(Gf.Vec3d(x, y, 0.0))
        self.yaw.Set(math.degrees(h))
        self.image.MakeVisible()


lane = data["lane_width"]
asphalt = material("asphalt", (0.04, 0.04, 0.045))
line = material("line", (0.8, 0.8, 0.8))
strip("grass", 0.0, 120.0, -0.05, material("grass", (0.05, 0.12, 0.03), 1.0))
strip("road", 0.0, lane * 2.2, 0.0, asphalt)
strip("left_line", lane / 2, 0.15, 0.01, line, dash=(6, 18))
strip("right_line", -lane / 2, 0.15, 0.01, line)

ego = Car("Ego", (0.02, 0.15, 0.6))
lead = Car("Lead", (0.55, 0.03, 0.02))

sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
sky.CreateIntensityAttr(600.0)
sky.CreateColorAttr(Gf.Vec3f(0.6, 0.75, 1.0))
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(2000.0)
sun.AddRotateXYZOp().Set(Gf.Vec3f(45.0, 20.0, 0.0))

world.reset()

cam = Camera(prim_path="/World/ChaseCam", resolution=(WIDTH, HEIGHT))
cam.initialize()
cam.set_clipping_range(0.1, 2000.0)
# same field of view as a 32 mm lens on a 36 mm sensor
cam.set_focal_length(cam.get_horizontal_aperture() * 32.0 / 36.0)

if not args.headless:
    from omni.kit.viewport.utility import get_active_viewport

    get_active_viewport().camera_path = "/World/ChaseCam"


def show(frame):
    """Place both cars and the chase camera for one episode frame."""
    ego.set(frame["ego"])
    lead.set(frame["lead"])
    x, y, h = frame["ego"]
    eye = np.array([x - 14.0 * math.cos(h), y - 14.0 * math.sin(h), 6.0])
    target = np.array([x + 8.0 * math.cos(h), y + 8.0 * math.sin(h), 0.8])
    dx, dy, dz = target - eye
    # Isaac's world camera axes look along +X; positive pitch looks down
    euler = np.array([0.0, math.degrees(math.atan2(-dz, math.hypot(dx, dy))),
                      math.degrees(math.atan2(dy, dx))])
    cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(euler, degrees=True))


def save_still(index):
    from PIL import Image

    show(frames[index])
    for attempt in range(5):  # wait longer if materials are still loading
        for _ in range(20 * (attempt + 1)):
            world.step(render=True)
        rgba = cam.get_rgba()
        if rgba is not None and rgba.size and float(rgba[:, :, :3].mean()) > 10:
            path = os.path.join(out_dir, f"frame_{index:05d}.png")
            Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(path)
            print("saved", path, flush=True)
            return
    print("dark or empty image, not saved: frame", index, flush=True)


def replay():
    step = data["dt"] / args.speed
    due = time.monotonic()
    for frame in frames:
        if not app.is_running():
            return
        show(frame)
        world.step(render=True)
        if not args.headless:  # hold real time; headless runs as fast as it can
            due += step
            time.sleep(max(0.0, due - time.monotonic()))


if stills:
    os.makedirs(out_dir, exist_ok=True)
    for index in stills:
        save_still(index)

# A headless run that only asks for stills does not need the full replay.
if not (args.headless and stills):
    replay()
    while args.loop and app.is_running():
        replay()

print("ISAAC_SCENE_DONE", flush=True)
# leave the window open on the last frame until the user closes it
while not args.headless and app.is_running():
    world.step(render=True)
app.close()
