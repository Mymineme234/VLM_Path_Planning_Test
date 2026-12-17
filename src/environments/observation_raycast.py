"""Phase 3 / P3.1: static 2D grid ray-casting observation, with occlusion.

Boundary: TrueWorldGrid is held ONLY by simulator/sensor. Never pass it to a
VLM, local planner, belief policy, or serialized run record. Pass ObservationFrame
instead; its cells are UNKNOWN (-1), FREE (0), OCCUPIED (1). An observation is
NOT a global belief map; belief fusion is implemented separately in P3.2.

The grid represents unit-sized world squares. Coordinates follow MovingAI/
preprocessed Freiburg conventions: [column,row] = [x,y], with y increasing
with grid row. The scan is a discrete set of continuous rays. Its free-space
coverage is limited by ray angular resolution (no false claim of seeing every
free cell). DDA supercover handles rays crossing cell corners conservatively.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

UNKNOWN = -1
FREE = 0
OCCUPIED = 1
_EPS = 1e-11


@dataclass(frozen=True)
class SensorSpec:
    range_cells: float = 8.0
    field_of_view_deg: float = 360.0
    angular_resolution_deg: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.range_cells) and self.range_cells > 0):
            raise ValueError('range_cells must be positive and finite')
        if not (math.isfinite(self.field_of_view_deg) and 0 < self.field_of_view_deg <= 360):
            raise ValueError('field_of_view_deg must be in (0, 360]')
        if not (math.isfinite(self.angular_resolution_deg) and
                0 < self.angular_resolution_deg <= 360):
            raise ValueError('angular_resolution_deg must be in (0, 360]')


class TrueWorldGrid:
    """Private ground-truth occupancy, accessible ONLY to simulator and sensor.

    `free[y,x] = True` means traversable, and False means obstructed. Always
    keep this object out of anything VLM-/planner-visible. The included
    public observation NEVER retains or references this object.
    """

    def __init__(self, free: np.ndarray, *, origin: tuple[float, float] = (0.0, 0.0)):
        a = np.asarray(free)
        if a.ndim != 2 or a.dtype != np.dtype('bool') or not all(a.shape):
            raise ValueError('TrueWorldGrid expects a nonempty 2D boolean array')
        if len(origin) != 2 or not all(math.isfinite(float(q)) for q in origin):
            raise ValueError('Grid origin must be finite (x, y)')
        self._free = np.array(a, dtype=np.bool_, copy=True)
        self._free.flags.writeable = False
        self.origin = (float(origin[0]), float(origin[1]))

    @property
    def shape(self) -> tuple[int, int]:
        return self._free.shape

    @property
    def height(self) -> int:
        return self._free.shape[0]

    @property
    def width(self) -> int:
        return self._free.shape[1]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def free_at(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            raise IndexError('Out of world bounds')
        return bool(self._free[y, x])


def from_planning_scenario(scenario: Any) -> TrueWorldGrid:
    """Create ground-truth world from *planning-ready* canonical Scenario.

    Supports MovingAI 1x1 rectangles with grid_x/y metadata and conservative
    preprocessed Freiburg SLAM boolean planning_grid_path. Refuses unknown
    geometries rather than silently labeling unseen / partial cells as free.
    This call is for the simulator only; never expose the result downstream.
    """
    env = scenario.environment
    if getattr(env, 'dimension', None) != 2:
        raise NotImplementedError('P3.1 supports only 2D maps')
    if scenario.metadata.get('planning_ready') is False or env.metadata.get('planning_ready') is False:
        raise ValueError('Only planning-ready scenarios can be observed')
    robot = scenario.robot
    if robot.collision_radius() > 1e-12:
        raise NotImplementedError('P3.1 supports point robots; footprint inflation is deferred')
    if any(getattr(o, 'dynamic', False) for o in env.obstacles):
        raise NotImplementedError('P3.1 is static only; dynamic observations are deferred')
    lo = tuple(float(v) for v in env.bounds.minimum[:2])
    hi = tuple(float(v) for v in env.bounds.maximum[:2])
    size_x, size_y = hi[0]-lo[0], hi[1]-lo[1]
    if size_x <= 0 or size_y <= 0 or abs(size_x-round(size_x))>1e-8 or abs(size_y-round(size_y))>1e-8:
        raise ValueError('Scenario bounds must have integer numbers of unit cells')
    w, h = int(round(size_x)), int(round(size_y))
    path = env.metadata.get('planning_grid_path')
    if path:
        arr = np.load(Path(path), allow_pickle=False)
        if arr.shape != (h,w) or arr.dtype != np.dtype('bool'):
            raise ValueError('Planning grid is not a matching 2D boolean grid')
        if env.obstacles:
            raise NotImplementedError('Mixed raster + vector obstacles are not supported in P3.1')
        return TrueWorldGrid(arr, origin=lo)
    if env.metadata.get('source') != 'movingai':
        raise NotImplementedError('Vector map rasterization is supported for MovingAI cell obstacles only')
    arr = np.ones((h,w), dtype=np.bool_)
    for o in env.obstacles:
        md = getattr(o, 'metadata', {}) or {}
        if md.get('grid_x') is None or md.get('grid_y') is None or o.shape not in ('polygon', 'rectangle'):
            # Source MovingAI uses rectangle polygons with unit-cell metadata.
            raise NotImplementedError('Unsupported obstacle geometry for lossless MovingAI conversion')
        x, y = int(md['grid_x']), int(md['grid_y'])
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError('MovingAI grid obstacle out of bounds')
        if len(o.vertices) != 4:
            raise ValueError('MovingAI cell must contain four rectangle vertices')
        expected = {(float(x),float(y)),(float(x+1),float(y)),
                    (float(x),float(y+1)),(float(x+1),float(y+1))}
        actual = {(float(p[0]),float(p[1])) for p in o.vertices}
        if actual != expected:
            raise ValueError('MovingAI obstacle geometry does not match grid_x/grid_y')
        arr[y,x] = False
    return TrueWorldGrid(arr, origin=lo)


@dataclass(frozen=True)
class ObservationFrame:
    """Only sensor-visible data. No true grid, scenario, goal, or file path."""
    cells: np.ndarray
    x: float
    y: float
    yaw_rad: float
    range_cells: float
    field_of_view_deg: float
    angular_resolution_deg: float
    origin: tuple[float, float]

    def __post_init__(self) -> None:
        arr = np.asarray(self.cells)
        if arr.ndim != 2 or not np.isin(arr, [UNKNOWN, FREE, OCCUPIED]).all():
            raise ValueError('Observation cells must be a 2D ternary grid')
        safe = np.array(arr, dtype=np.int8, copy=True)
        safe.flags.writeable = False
        object.__setattr__(self, 'cells', safe)

    def to_public_dict(self) -> dict[str, Any]:
        """Safe payload for a future belief-map fusion / optional VLM renderer."""
        return {
            'observation_schema': 'phase3_p3.1_v1',
            'cells_yx': self.cells.tolist(),
            'legend': {'unknown': UNKNOWN, 'free': FREE, 'occupied': OCCUPIED},
            'pose': {'x': self.x, 'y': self.y, 'yaw_rad': self.yaw_rad},
            'sensor': {'range_cells': self.range_cells,
                       'field_of_view_deg': self.field_of_view_deg,
                       'angular_resolution_deg': self.angular_resolution_deg},
            'grid_origin_xy': list(self.origin),
        }


def _angles(yaw: float, sensor: SensorSpec):
    fov = math.radians(sensor.field_of_view_deg)
    step = math.radians(sensor.angular_resolution_deg)
    if sensor.field_of_view_deg >= 360 - 1e-9:
        n = max(1, math.ceil(2*math.pi / step))
        return (yaw + 2*math.pi*i/n for i in range(n))
    half_intervals = max(1, math.ceil(fov/(2*step)))
    return (yaw + fov * i / (2 * half_intervals) - fov/2
            for i in range(2*half_intervals + 1))


def _trace_ray(world: TrueWorldGrid, x: float, y: float, dx: float, dy: float,
               max_distance: float, cells: np.ndarray) -> None:
    """Amanatides-Woo DDA, with conservative *supercover* corner crossings.

    A blocking cell touched exactly at an ambiguous grid corner is treated as
    occluding the ray (fail closed), preventing viewing through wall corners.
    """
    ox, oy = world.origin
    gx, gy = x - ox, y - oy
    cx, cy = math.floor(gx), math.floor(gy)
    if not world.in_bounds(cx, cy):
        return
    sx = 1 if dx > _EPS else (-1 if dx < -_EPS else 0)
    sy = 1 if dy > _EPS else (-1 if dy < -_EPS else 0)
    tx = ((cx+1-gx) if sx > 0 else (gx-cx))/abs(dx) if sx else math.inf
    ty = ((cy+1-gy) if sy > 0 else (gy-cy))/abs(dy) if sy else math.inf
    dtx = 1/abs(dx) if sx else math.inf
    dty = 1/abs(dy) if sy else math.inf

    def visit(ix: int, iy: int) -> tuple[bool, bool]:
        if not world.in_bounds(ix, iy):
            return False, True
        blocked = not world.free_at(ix,iy)
        cells[iy,ix] = OCCUPIED if blocked else FREE
        return True, blocked

    while True:
        valid, blocked = visit(cx,cy)
        if not valid or blocked:
            break
        tnext = min(tx,ty)
        if tnext > max_distance + _EPS or not math.isfinite(tnext):
            break
        if abs(tx-ty) <= _EPS * max(1.0, abs(tnext)):
            # Supercover: both side cells touch the ray at the corner.
            # If either is blocked, stop before observing the diagonal cell.
            v1,b1 = visit(cx+sx,cy)
            v2,b2 = visit(cx,cy+sy)
            if not v1 or not v2 or b1 or b2:
                break
            cx += sx
            cy += sy
            tx += dtx
            ty += dty
        elif tx < ty:
            cx += sx
            tx += dtx
        else:
            cy += sy
            ty += dty


def observe(world: TrueWorldGrid, *, x: float, y: float, yaw_rad: float,
            sensor: SensorSpec = SensorSpec()) -> ObservationFrame:
    """Simulate an observation from a pose without revealing unseen map cells.

    The sensor uses only rays within max range and FOV. Unknown remains -1,
    even if the simulator knows whether those cells are actually traversable.
    """
    if not all(math.isfinite(float(v)) for v in (x,y,yaw_rad)):
        raise ValueError('Pose x/y/yaw must be finite')
    x,y,yaw_rad = float(x),float(y),float(yaw_rad)
    cx, cy = math.floor(x-world.origin[0]), math.floor(y-world.origin[1])
    if not world.in_bounds(cx,cy) or not world.free_at(cx,cy):
        raise ValueError('Sensor origin must lie inside a traversable cell')
    cells = np.full(world.shape, UNKNOWN, dtype=np.int8)
    for a in _angles(yaw_rad, sensor):
        _trace_ray(world,x,y,math.cos(a),math.sin(a),sensor.range_cells,cells)
    return ObservationFrame(cells,x,y,yaw_rad,sensor.range_cells,
                            sensor.field_of_view_deg,sensor.angular_resolution_deg,
                            world.origin)
