"""Top-down GIF of one episode, drawn with PIL. The camera follows the ego, road ahead is up."""
import numpy as np
from PIL import Image, ImageDraw

from .env import CAR_LENGTH, DT, AdasEnv

CAR_WIDTH = 1.8
GRASS, ASPHALT, PAINT = (48, 86, 52), (72, 74, 78), (235, 235, 235)
CENTRE, EGO, LEAD = (150, 150, 120), (60, 140, 235), (225, 80, 60)


class _Camera:
    def __init__(self, env, size, scale):
        self.w, self.h = size
        self.scale = scale
        self.x, self.y, self.heading = env.road.pose(env.s, env.d)

    def project(self, x, y):
        dx, dy = x - self.x, y - self.y
        c, s = np.cos(self.heading), np.sin(self.heading)
        forward, left = dx * c + dy * s, dy * c - dx * s
        return (float(self.w / 2 - left * self.scale),
                float(self.h * 0.75 - forward * self.scale))


def _car(draw, cam, x, y, heading, colour):
    c, s = np.cos(heading), np.sin(heading)
    half_l, half_w = CAR_LENGTH / 2, CAR_WIDTH / 2
    corners = [(half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w)]
    draw.polygon([cam.project(x + a * c - b * s, y + a * s + b * c) for a, b in corners],
                 fill=colour)


def draw_frame(env, info, size=(240, 360), scale=6.0):
    """One RGB frame of the current env state."""
    road = env.road
    img = Image.new("RGB", size, GRASS)
    draw = ImageDraw.Draw(img)
    cam = _Camera(env, size, scale)

    behind, ahead = 0.4 * size[1] / scale, 0.9 * size[1] / scale
    # Road.pose clamps s, so the drawing stops at the ends of the road.
    stations = np.arange(max(env.s - behind, 0.0), min(env.s + ahead, road.length) + 1e-6, 2.0)

    def line(offset):
        return [cam.project(*road.pose(s, offset)[:2]) for s in stations]

    half = road.lane_width / 2
    if len(stations) > 1:
        left, right = line(half + 0.6), line(-half - 0.6)
        for i in range(len(stations) - 1):
            draw.polygon([left[i], left[i + 1], right[i + 1], right[i]], fill=ASPHALT)
        for offset in (half, -half):
            draw.line(line(offset), fill=PAINT, width=2)
        # centre dashes fixed to the road, so that motion is visible
        for start in np.arange(8.0 * np.floor(stations[0] / 8.0), stations[-1], 8.0):
            draw.line([cam.project(*road.pose(s)[:2]) for s in (start, start + 3.0)],
                      fill=CENTRE, width=1)

    if env.lead_s is not None:
        _car(draw, cam, *road.pose(env.lead_s), LEAD)
    x, y, h = road.pose(env.s, env.d)
    _car(draw, cam, x, y, h + env.psi, EGO)

    gap = "--" if env.gap is None else f"{env.gap:6.1f} m"
    text = [f"t      {env.t:6.1f} s",
            f"speed  {env.v * 3.6:6.1f} km/h",
            f"gap    {gap}",
            f"lat    {env.d:+6.2f} m"]
    draw.rectangle([0, 0, 128, 52], fill=(0, 0, 0))
    for i, row in enumerate(text):
        draw.text((6, 3 + 12 * i), row, fill=PAINT)
    status = "COLLISION" if info["collision"] else "OFF LANE" if info["off_lane"] else None
    if status:
        draw.rectangle([0, 52, 128, 68], fill=(170, 20, 20))
        draw.text((6, 54), status, fill=PAINT)
    return img


def render_episode(scenario, policy, path, seed=0, stride=4, size=(240, 360), scale=6.0):
    """Run policy(obs) -> [steer, accel] for one episode, save a GIF, return the last info.

    Every `stride`-th step is drawn. Frames are kept as 64-colour palette images.
    """
    env = AdasEnv(scenario)
    obs, info = env.reset(seed=seed)
    frames = []

    def grab():
        frames.append(draw_frame(env, info, size, scale).quantize(colors=64))

    grab()
    step, done = 0, False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
        step += 1
        if done or step % stride == 0:
            grab()

    durations = [int(round(stride * DT * 1000))] * len(frames)
    durations[-1] = 1500  # hold the outcome
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return info
