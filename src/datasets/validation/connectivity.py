# src/datasets/validation/connectivity.py
"""Conservative 2D grid connectivity check for dataset validation.

The graph is discretized (resolution-dependent), but every accepted edge is
collision-checked against continuous vector geometry and binary raster cells.
A missing graph route is NOT a proof that no continuous path exists.
"""
from __future__ import annotations

import math
from collections import deque

from ..schema import Environment, Point
from .geometry import (
    bounding_box,
    clearance_to_obstacle,
    distance_point_to_segment,
    point_in_bounds_with_margin,
    point_has_clearance,
    point_in_polygon,
)

_EPS = 1e-9


def _segment_distance(a, b, c, d):
    """Minimum distance of two closed 2D segments (zero if they intersect)."""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    x1, x2 = orient(a, b, c), orient(a, b, d)
    y1, y2 = orient(c, d, a), orient(c, d, b)
    # Intersecting (also includes collinear overlap after endpoint distances).
    if x1 * x2 < 0 and y1 * y2 < 0:
        return 0.0
    return min(
        distance_point_to_segment(a, c, d),
        distance_point_to_segment(b, c, d),
        distance_point_to_segment(c, a, b),
        distance_point_to_segment(d, a, b),
    )


def _segment_hits_shape(a, b, obstacle, clearance):
    if obstacle.shape == 'circle':
        return distance_point_to_segment(obstacle.center, a, b) <= obstacle.radius + clearance + _EPS
    verts = obstacle.vertices
    if point_in_polygon(a, verts) or point_in_polygon(b, verts):
        return True
    for u, v in zip(verts, verts[1:] + verts[:1]):
        if _segment_distance(a, b, u, v) <= clearance + _EPS:
            return True
    return False


class _World:
    """Private, reusable occupancy checker; public dataset API is unchanged."""

    def __init__(self, environment, clearance=0.0, resolution=1.0):
        self.env = environment
        self.clearance = clearance
        self.raster = None
        path = environment.metadata.get('planning_grid_path')
        if path:
            # Same binary occupancy loader and coordinate convention as planners.
            from src.environments.obstacles import load_binary_grid
            self.raster = load_binary_grid(str(path))
            height, width = self.raster.shape
            lo, hi = environment.bounds.minimum, environment.bounds.maximum
            if (abs(lo[0]) > _EPS or abs(lo[1]) > _EPS
                or abs(hi[0] - width) > _EPS or abs(hi[1] - height) > _EPS):
                raise ValueError('Raster grid extent and scenario bounds disagree')

        self.boxes = []
        self.bucket_size = max(1.0, 4.0 * resolution, 4.0 * clearance)
        self.buckets = {}
        self.large = []
        for index, obs in enumerate(environment.obstacles):
            bb = bounding_box(obs)
            self.boxes.append(bb)
            ix0, iy0 = self._bucket((bb[0], bb[1]))
            ix1, iy1 = self._bucket((bb[2], bb[3]))
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 256:
                self.large.append(index)
                continue
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    self.buckets.setdefault((ix, iy), []).append(index)

    def _bucket(self, p):
        return math.floor(p[0] / self.bucket_size), math.floor(p[1] / self.bucket_size)

    def _candidates(self, x0, y0, x1, y1):
        ix0, iy0 = self._bucket((x0, y0))
        ix1, iy1 = self._bucket((x1, y1))
        indices = set(self.large)
        for x in range(ix0, ix1 + 1):
            for y in range(iy0, iy1 + 1):
                indices.update(self.buckets.get((x, y), ()))
        # Bounds filter after bucket selection; handles positive robot radius.
        return (i for i in indices if not (
            self.boxes[i][2] < x0 or self.boxes[i][0] > x1
            or self.boxes[i][3] < y0 or self.boxes[i][1] > y1
        ))

    def _blocked_pixels(self, x0, y0, x1, y1):
        if self.raster is None:
            return
        height, width = self.raster.shape
        # Include all cells that touch the swept footprint bounding box.
        col0 = max(0, math.floor(x0))
        row0 = max(0, math.floor(y0))
        col1 = min(width - 1, math.floor(x1))
        row1 = min(height - 1, math.floor(y1))
        for row in range(row0, row1 + 1):
            for col in range(col0, col1 + 1):
                if not self.raster[row, col]:
                    yield ((col, row), (col + 1, row),
                           (col + 1, row + 1), (col, row + 1))

    def point_free(self, p):
        r = self.clearance
        if not point_in_bounds_with_margin(p, self.env.bounds, r + _EPS):
            return False
        bounds = (p[0] - r - _EPS, p[1] - r - _EPS,
                  p[0] + r + _EPS, p[1] + r + _EPS)
        for i in self._candidates(*bounds):
            if clearance_to_obstacle(p, self.env.obstacles[i]) <= r + _EPS:
                return False
        for verts in self._blocked_pixels(*bounds):
            if (point_in_polygon(p, verts)
                or any(distance_point_to_segment(p, u, v) <= r + _EPS
                       for u, v in zip(verts, verts[1:] + verts[:1]))):
                return False
        return True

    def segment_free(self, a, b):
        if not self.point_free(a) or not self.point_free(b):
            return False
        r = self.clearance
        bounds = (min(a[0], b[0]) - r - _EPS,
                  min(a[1], b[1]) - r - _EPS,
                  max(a[0], b[0]) + r + _EPS,
                  max(a[1], b[1]) + r + _EPS)
        for i in self._candidates(*bounds):
            if _segment_hits_shape(a, b, self.env.obstacles[i], r):
                return False
        for verts in self._blocked_pixels(*bounds):
            if (point_in_polygon(a, verts) or point_in_polygon(b, verts)
                or any(_segment_distance(a, b, u, v) <= r + _EPS
                       for u, v in zip(verts, verts[1:] + verts[:1]))):
                return False
        return True


def is_free(point: Point, environment: Environment, clearance: float = 0.0) -> bool:
    """Check free space, including vector obstacles and binary raster occupancy."""
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError('clearance must be finite and nonnegative')
    # Preserve the cheap vector-only check for existing callers (generators,
    # validators). Build a raster-aware checker only when raster is present.
    if not environment.metadata.get('planning_grid_path'):
        return (point_in_bounds_with_margin(
                    point, environment.bounds, clearance + _EPS)
                and point_has_clearance(
                    point, environment.obstacles, clearance))
    return _World(environment, clearance).point_free(point)


def has_path(
    environment: Environment,
    start: Point,
    goal: Point,
    resolution: float = 1.0,
    clearance: float = 0.0,
) -> bool:
    """Return True only when a connected sequence of collision-free segments exists.

    Uses an 8-neighbor grid of cell *centers* and checked start/goal connectors.
    Finite resolution can miss a narrow but physically traversable corridor.
    """
    if environment.dimension != 2:
        raise NotImplementedError('Connectivity validator supports 2D only.')
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError('resolution must be finite and positive')
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError('clearance must be finite and nonnegative')

    world = _World(environment, clearance, resolution)
    if not world.point_free(start) or not world.point_free(goal):
        return False
    if world.segment_free(start, goal):
        return True

    lo, hi = environment.bounds.minimum, environment.bounds.maximum
    width = math.ceil((hi[0] - lo[0]) / resolution)
    height = math.ceil((hi[1] - lo[1]) / resolution)
    if width <= 0 or height <= 0:
        return False

    def cell_of(p):
        return (min(width - 1, max(0, math.floor((p[0] - lo[0]) / resolution))),
                min(height - 1, max(0, math.floor((p[1] - lo[1]) / resolution))))

    def center(cell):
        x, y = cell
        low_x, low_y = lo[0] + x * resolution, lo[1] + y * resolution
        return ((low_x + min(low_x + resolution, hi[0])) / 2,
                (low_y + min(low_y + resolution, hi[1])) / 2)

    def nearby(p):
        x, y = cell_of(p)
        for ix in range(max(0, x - 1), min(width, x + 2)):
            for iy in range(max(0, y - 1), min(height, y + 2)):
                yield (ix, iy)

    goal_centers = {c for c in nearby(goal) if world.segment_free(center(c), goal)}
    if not goal_centers:
        return False
    entries = [c for c in nearby(start) if world.segment_free(start, center(c))]
    if not entries:
        return False

    queue = deque(entries)
    visited = set(entries)
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1),
                 (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while queue:
        cell = queue.popleft()
        if cell in goal_centers:
            return True
        a = center(cell)
        for dx, dy in neighbors:
            nxt = (cell[0] + dx, cell[1] + dy)
            if not (0 <= nxt[0] < width and 0 <= nxt[1] < height) or nxt in visited:
                continue
            b = center(nxt)
            if dx and dy:
                # Also prevent diagonal corner-cutting between blocked cells.
                if (not world.point_free(center((cell[0] + dx, cell[1])))
                    or not world.point_free(center((cell[0], cell[1] + dy)))):
                    continue
            if not world.segment_free(a, b):
                continue
            visited.add(nxt)
            queue.append(nxt)
    return False
