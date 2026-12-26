"""Build an animated 3D scene from an exported episode.

    blender -b -P scripts/blender_scene.py -- runs/cut_in.json runs/cut_in.blend [still.png]
"""
import json
import math
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
with open(args[0]) as f:
    data = json.load(f)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, rgb, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = rough
    return m


def strip(name, offset, width, z, mat, dash=None):
    """Ribbon following the centreline; dash=(on, period) in samples."""
    verts, faces = [], []
    pts = data["centre"]
    for x, y, h in pts:
        for side in (offset + width / 2, offset - width / 2):
            verts.append((x - math.sin(h) * side, y + math.cos(h) * side, z))
    for i in range(len(pts) - 1):
        if dash is None or i % dash[1] < dash[0]:
            faces.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def box(name, size, loc, mat, parent):
    mesh = bpy.data.meshes.new(name)
    sx, sy, sz = (v / 2 for v in size)
    verts = [(x, y, z) for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    o = bpy.data.objects.new(name, mesh)
    o.location, o.parent = loc, parent
    o.modifiers.new("bevel", "BEVEL").width = 0.12
    scene.collection.objects.link(o)


def car(name, paint):
    root = bpy.data.objects.new(name, None)
    scene.collection.objects.link(root)
    length = data["car_length"]
    glass = material(name + "_glass", (0.02, 0.03, 0.05), 0.1)
    tyre = material(name + "_tyre", (0.01, 0.01, 0.01))
    box(name + "_body", (length, 1.9, 0.7), (0, 0, 0.75), paint, root)
    box(name + "_cabin", (length * 0.5, 1.7, 0.6), (-0.3, 0, 1.4), glass, root)
    for x in (-1.45, 1.45):
        for y in (-0.9, 0.9):
            box(f"{name}_wheel_{x}_{y}", (0.7, 0.3, 0.7), (x, y, 0.35), tyre, root)
    return root


w = data["lane_width"]
asphalt = material("asphalt", (0.04, 0.04, 0.045))
paint = material("line", (0.8, 0.8, 0.8))
strip("grass", 0.0, 120.0, -0.05, material("grass", (0.05, 0.12, 0.03), 1.0))
strip("road", 0.0, w * 2.2, 0.0, asphalt)
strip("left_line", w / 2, 0.15, 0.01, paint, dash=(6, 18))
strip("right_line", -w / 2, 0.15, 0.01, paint)

ego = car("ego", material("ego_paint", (0.02, 0.15, 0.6), 0.3))
lead = car("lead", material("lead_paint", (0.55, 0.03, 0.02), 0.3))

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 32
scene.collection.objects.link(cam)
scene.camera = cam

sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy, sun.rotation_euler = 3.0, (math.radians(45), math.radians(20), 0)
scene.collection.objects.link(sun)
world = bpy.data.worlds.new("sky")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.62, 0.85, 1)
scene.world = world

FPS = 20  # one frame per simulation step
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, len(data["frames"])
for n, fr in enumerate(data["frames"], 1):
    x, y, h = fr["ego"]
    ego.location, ego.rotation_euler = (x, y, 0), (0, 0, h)
    cam.location = (x - 14 * math.cos(h), y - 14 * math.sin(h), 6)
    cam.rotation_euler = (math.radians(75), 0, h - math.pi / 2)
    objs = [ego, cam]
    hidden = fr["lead"] is None
    for o in [lead, *lead.children]:
        o.hide_viewport = o.hide_render = hidden
        o.keyframe_insert("hide_viewport", frame=n)
        o.keyframe_insert("hide_render", frame=n)
    if not hidden:
        lx, ly, lh = fr["lead"]
        lead.location, lead.rotation_euler = (lx, ly, 0), (0, 0, lh)
        objs.append(lead)
    for o in objs:
        o.keyframe_insert("location", frame=n)
        o.keyframe_insert("rotation_euler", frame=n)

scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.render.resolution_x, scene.render.resolution_y = 960, 540
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(args[1]))
if len(args) > 2:
    scene.frame_set(len(data["frames"]) // 2)
    scene.render.filepath = args[2]
    bpy.ops.render.render(write_still=True)
