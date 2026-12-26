"""Road centreline built from constant-curvature segments. SI units."""
import numpy as np


class Road:
    def __init__(self, segments, lane_width=3.5, ds=0.5):
        """segments: list of (length_m, curvature_1/m), positive curvature turns left."""
        curv = np.concatenate(
            [np.full(int(round(length / ds)), k, dtype=float) for length, k in segments])
        self.ds = ds
        self.lane_width = lane_width
        self.curv = curv
        self.heading = np.concatenate([[0.0], np.cumsum(curv[:-1] * ds)])
        self.x = np.concatenate([[0.0], np.cumsum(np.cos(self.heading[:-1]) * ds)])
        self.y = np.concatenate([[0.0], np.cumsum(np.sin(self.heading[:-1]) * ds)])
        self.length = ds * (len(curv) - 1)

    def _index(self, s):
        return int(np.clip(round(s / self.ds), 0, len(self.curv) - 1))

    def curvature(self, s):
        return float(self.curv[self._index(s)])

    def pose(self, s, lateral=0.0):
        """World (x, y, heading) at arc length s, offset left by `lateral`."""
        i = self._index(s)
        h = self.heading[i]
        return (float(self.x[i] - np.sin(h) * lateral),
                float(self.y[i] + np.cos(h) * lateral), float(h))


def random_road(rng, length=600.0, max_curvature=0.008):
    segments, total = [(60.0, 0.0)], 60.0
    while total < length:
        seg = float(rng.uniform(40.0, 120.0))
        k = 0.0 if rng.random() < 0.4 else float(rng.uniform(-max_curvature, max_curvature))
        segments.append((seg, k))
        total += seg
    return Road(segments)
