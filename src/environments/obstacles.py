"""Raster maps and moving obstacle snapshots for 2D benchmark simulations."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import copy
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from src.datasets.schema import Obstacle, Scenario


@lru_cache(maxsize=12)
def load_binary_grid(path: str) -> np.ndarray:
    """True means traversable; array order is [y, x]."""
    grid = np.load(path, allow_pickle=False)
    if grid.ndim != 2 or grid.dtype != np.dtype('bool'):
        raise ValueError('Planning grid must be a 2D boolean .npy file')
    return grid


@lru_cache(maxsize=48)
def grid_distance(path: str) -> np.ndarray:
    """Distance from free-cell centers to closest blocked-cell center."""
    return distance_transform_edt(load_binary_grid(path)).astype(np.float32)



@lru_cache(maxsize=8)
def raster_obstacle_tree(path: str):
    """Cached KD-tree of blocked raster cell centers (x,y) for exact-square clearance.

    Empty maps return None. The caller must keep the planning .npy immutable
    for the duration of a benchmark run.
    """
    from scipy.spatial import cKDTree
    rows,cols=np.nonzero(~load_binary_grid(path))
    if len(rows)==0:
        return None
    return cKDTree(np.column_stack((cols+.5,rows+.5)))


def preprocess_slam(raw_path: str | Path, out_path: str | Path, *,
                    free_max: float = 0.25, downsample: int = 3,
                    min_component_cells: int = 100,
                    use_cuda: bool = False) -> dict:
    """Create conservative free mask. Unknown (0.5) is NOT free.

    Pooling uses ALL-free blocks so thin obstacles aren't silently removed.
    CUDA accelerates conservative block aggregation only, not Python planners.
    """
    raw = np.squeeze(np.load(raw_path, allow_pickle=False))
    if raw.ndim != 2:
        raise ValueError('SLAM occupancy map must be 2D')
    if downsample < 1:
        raise ValueError('downsample must be >=1')
    free = np.isfinite(raw) & (raw <= free_max)
    h, w = free.shape
    ds = int(downsample)
    free = free[:h//ds*ds, :w//ds*ds]
    device_used = 'cpu'
    if ds > 1 and use_cuda:
        try:
            import torch
            import torch.nn.functional as F
            if torch.cuda.is_available():
                x = torch.as_tensor(free.astype('float32'), device='cuda')[None,None]
                pooled = -F.max_pool2d(-x, kernel_size=ds, stride=ds)
                free = (pooled.squeeze(0).squeeze(0) > 0.5).cpu().numpy()
                device_used = torch.cuda.get_device_name(0)
        except (ImportError, RuntimeError):
            pass
    if ds > 1 and device_used == 'cpu':
        free = free.reshape(free.shape[0]//ds, ds, free.shape[1]//ds, ds).all(axis=(1,3))
    components, n = label(free)
    sizes = np.bincount(components.ravel()); sizes[0] = 0
    if n == 0 or max(sizes) < min_component_cells:
        raise ValueError('SLAM: no sufficiently large free component; check occupancy semantics/downsample')
    # Only the largest connected 4-neighbour component, for connected sampling.
    free = components == int(sizes.argmax())
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, free)
    load_binary_grid.cache_clear(); grid_distance.cache_clear(); raster_obstacle_tree.cache_clear()
    return {'path': str(out), 'shape': list(free.shape), 'free_count': int(free.sum()),
            'free_fraction': float(free.mean()), 'compute_device': device_used,
            'downsample': ds, 'free_max': float(free_max)}


def obstacle_center(obstacle: Obstacle) -> tuple[float,float]:
    if obstacle.center is not None:
        return float(obstacle.center[0]),float(obstacle.center[1])
    return (sum(p[0] for p in obstacle.vertices)/len(obstacle.vertices),
            sum(p[1] for p in obstacle.vertices)/len(obstacle.vertices))


def position_at(obstacle: Obstacle, time_s: float) -> tuple[float,float]:
    """Deterministic constant-speed interpolation through motion waypoints."""
    motion = obstacle.motion
    if not motion or not motion.trajectory:
        return obstacle_center(obstacle)
    pts = motion.trajectory
    if len(pts) == 1 or motion.velocity <= 0:
        return tuple(pts[0][:2])
    points = [tuple(p[:2]) for p in pts]
    if motion.loop:
        points.append(points[0])
    durations = [math.dist(a,b)/motion.velocity for a,b in zip(points,points[1:])]
    total = sum(durations)
    if total <= 0:
        return points[0]
    t = max(0.0, time_s)
    if motion.loop:
        t %= total
    else:
        t = min(t, total)
    for (a,b), dt in zip(zip(points, points[1:]), durations):
        if t <= dt:
            alpha = t/dt if dt > 0 else 0.0
            return (a[0]+(b[0]-a[0])*alpha, a[1]+(b[1]-a[1])*alpha)
        t -= dt
    return points[-1]


def snapshot(scenario: Scenario, time_s: float, *, location=None, visible_range=None,
             yaw=None, fov=None) -> Scenario:
    """Frozen observation for geometric planners; no future motion leaked.

    Limited sensor: simple range/sector test with NO occlusion model.
    """
    s = copy.copy(scenario)
    s.environment = copy.copy(scenario.environment)
    objects = []
    for ob in scenario.environment.obstacles:
        center = position_at(ob, time_s) if ob.dynamic else obstacle_center(ob)
        if location is not None and visible_range is not None:
            radius = ob.radius or 0.0
            dx,dy = center[0]-location[0],center[1]-location[1]
            if math.hypot(dx,dy)>visible_range+radius:
                continue
            if yaw is not None and fov is not None and fov < 2*math.pi-1e-6:
                direction=math.atan2(dy,dx)
                err=(direction-yaw+math.pi)%(2*math.pi)-math.pi
                if abs(err)>fov/2 and math.hypot(dx,dy)>radius:
                    continue
        if ob.dynamic:
            new=copy.copy(ob)
            old=obstacle_center(ob)
            delta=(center[0]-old[0],center[1]-old[1])
            new.center=list(center) if ob.center is not None else None
            new.vertices=[[p[0]+delta[0],p[1]+delta[1]] for p in ob.vertices]
            new.dynamic=False
            new.motion=None
            objects.append(new)
        else:
            objects.append(ob)
    s.environment.obstacles=objects
    # Raster: full-map snapshot is reused; limited perception of raster unknown is not
    # simulated here, and is rejected by the online runner for scientific honesty.
    return s
