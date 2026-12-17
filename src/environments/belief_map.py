"""P3.2: ground-truth-free, conservative multi-frame occupancy belief fusion.

The ONLY external input to fusion is the public P3.1 ObservationFrame.
Unknown=-1, observed free=0, observed occupied=1. World, Scenario, raw
occupancy-map files, and goals never enter or persist in this module.

P3.2 does not implement exploration, movement, or replanning (P3.3/P3.4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .observation_raycast import FREE, OCCUPIED, UNKNOWN, ObservationFrame, SensorSpec

UnknownPolicy = Literal['conservative', 'exploratory']
ConflictPolicy = Literal['reject', 'occupied_wins']


class BeliefConflictError(ValueError):
    """A static-map observation contradicts previously observed occupancy."""


def _origin_xy(origin: tuple[float, float]) -> tuple[float, float]:
    if len(origin) != 2 or not all(math.isfinite(float(v)) for v in origin):
        raise ValueError('Belief grid origin must contain two finite values')
    return float(origin[0]), float(origin[1])


def _immutable_copy(cells: np.ndarray) -> np.ndarray:
    a = np.asarray(cells)
    if a.ndim != 2 or not all(a.shape) or not np.isin(a, (UNKNOWN, FREE, OCCUPIED)).all():
        raise ValueError('Expected non-empty ternary occupancy grid (-1, 0, 1)')
    out = np.array(a, dtype=np.int8, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class FusionStats:
    step: int
    newly_free: int
    newly_occupied: int
    already_known: int
    conflicts: int
    known_free: int
    known_occupied: int
    unknown: int

    def to_dict(self) -> dict[str, int]:
        return {key: int(getattr(self, key)) for key in
                ('step', 'newly_free', 'newly_occupied', 'already_known',
                 'conflicts', 'known_free', 'known_occupied', 'unknown')}


@dataclass(frozen=True)
class BeliefSnapshot:
    """Safe detached view; arrays are independent of internal mutable belief."""
    cells: np.ndarray
    origin: tuple[float, float]
    step: int
    last_pose: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'cells', _immutable_copy(self.cells))
        object.__setattr__(self, 'origin', _origin_xy(self.origin))
        if not isinstance(self.step, int) or self.step < 0:
            raise ValueError('Belief step must be a nonnegative integer')
        if self.last_pose is not None:
            if len(self.last_pose) != 3 or not all(math.isfinite(float(v)) for v in self.last_pose):
                raise ValueError('Last pose must be finite')
            object.__setattr__(self, 'last_pose', tuple(float(v) for v in self.last_pose))

    @property
    def shape(self) -> tuple[int, int]:
        return self.cells.shape

    def counts(self) -> dict[str, int]:
        return {'free': int(np.count_nonzero(self.cells == FREE)),
                'occupied': int(np.count_nonzero(self.cells == OCCUPIED)),
                'unknown': int(np.count_nonzero(self.cells == UNKNOWN))}

    def to_public_dict(self) -> dict[str, Any]:
        """No truth grid, scenario, map file, goal, or private simulator object."""
        return {'belief_schema': 'phase3_p3.2_v1',
                'cells_yx': self.cells.tolist(),
                'legend': {'unknown': UNKNOWN, 'free': FREE, 'occupied': OCCUPIED},
                'grid_origin_xy': list(self.origin), 'step': self.step,
                'last_pose': (dict(zip(('x', 'y', 'yaw_rad'), self.last_pose))
                              if self.last_pose is not None else None),
                'counts': self.counts()}

    def planning_mask(self, policy: UnknownPolicy = 'conservative') -> np.ndarray:
        """Boolean planning hypothesis. Exploratory Unknown is NOT safe to execute."""
        if policy == 'conservative':
            result = self.cells == FREE
        elif policy == 'exploratory':
            result = self.cells != OCCUPIED
        else:
            raise ValueError('unknown policy must be conservative or exploratory')
        result.flags.writeable = False
        return result

    def can_execute_cell(self, x: int, y: int) -> bool:
        """Only an observed FREE cell may be entered by the robot."""
        if not isinstance(x, (int, np.integer)) or not isinstance(y, (int, np.integer)):
            return False
        h, w = self.shape
        return 0 <= x < w and 0 <= y < h and int(self.cells[y, x]) == FREE

    def can_execute_segment(self, start: tuple[float, float],
                            end: tuple[float, float]) -> bool:
        """Conservative exact grid-line supercover against *known FREE* only.

        Reject touching an unknown/occupied square, out-of-bounds, and ambiguous
        corner/border grazes. This is a pre-execution belief-safety gate, NOT a
        physics-based continuous robot footprint validation.
        """
        try:
            if len(start) != 2 or len(end) != 2:
                return False
            x0, y0 = float(start[0])-self.origin[0], float(start[1])-self.origin[1]
            x1, y1 = float(end[0])-self.origin[0], float(end[1])-self.origin[1]
        except (ValueError, TypeError, IndexError):
            return False
        if not all(math.isfinite(v) for v in (x0,y0,x1,y1)):
            return False
        h,w = self.shape
        if not (0 <= x0 < w and 0 <= x1 < w and 0 <= y0 < h and 0 <= y1 < h):
            return False
        ts = [0.,1.]
        dx,dy=x1-x0,y1-y0
        if dx:
            for col in range(max(0,math.ceil(min(x0,x1))),
                             min(w,math.floor(max(x0,x1)))+1):
                t=(col-x0)/dx
                if 0 < t < 1: ts.append(t)
        if dy:
            for row in range(max(0,math.ceil(min(y0,y1))),
                             min(h,math.floor(max(y0,y1)))+1):
                t=(row-y0)/dy
                if 0 < t < 1: ts.append(t)
        ts=sorted(set(ts))

        def checked_point(t: float) -> bool:
            px,py=x0+dx*t,y0+dy*t
            def touching(q: float) -> tuple[int,...]:
                near=round(q)
                if abs(q-near) <= 1e-10:
                    return int(near)-1,int(near)
                return (math.floor(q),)
            for xx in touching(px):
                for yy in touching(py):
                    if not self.can_execute_cell(xx,yy):
                        return False
            return True

        for i,t in enumerate(ts):
            if not checked_point(t): return False
            if i+1 < len(ts) and not checked_point((t+ts[i+1])*0.5): return False
        return True


class BeliefMap:
    """Mutable internal fusion state; exports only detached BeliefSnapshot."""

    def __init__(self, shape: tuple[int, int], *,
                 origin: tuple[float, float] = (0.,0.),
                 conflict_policy: ConflictPolicy = 'reject') -> None:
        if len(shape)!=2 or any(type(v) is not int or v<=0 for v in shape):
            raise ValueError('shape must be (height, width) positive integers')
        if conflict_policy not in ('reject', 'occupied_wins'):
            raise ValueError('conflict policy must be reject or occupied_wins')
        self._cells = np.full(shape, UNKNOWN, dtype=np.int8)
        self.origin = _origin_xy(origin)
        self.conflict_policy = conflict_policy
        self.step = 0
        self.last_pose: tuple[float,float,float] | None = None
        self.conflicts_total = 0

    def snapshot(self) -> BeliefSnapshot:
        return BeliefSnapshot(self._cells, self.origin, self.step, self.last_pose)

    def fuse(self, frame: ObservationFrame) -> FusionStats:
        if not isinstance(frame, ObservationFrame):
            raise TypeError('P3.2 only accepts P3.1 ObservationFrame (not TrueWorldGrid/Scenario)')
        if frame.cells.shape != self._cells.shape or _origin_xy(frame.origin) != self.origin:
            raise ValueError('Observation grid shape or origin does not match belief')
        # Reject malformed or manually forged metadata before mutating state.
        if not all(math.isfinite(float(v)) for v in (frame.x, frame.y, frame.yaw_rad)):
            raise ValueError('Observation pose must be finite')
        SensorSpec(frame.range_cells, frame.field_of_view_deg, frame.angular_resolution_deg)
        ix,iy=math.floor(frame.x-self.origin[0]),math.floor(frame.y-self.origin[1])
        if not (0<=ix<self._cells.shape[1] and 0<=iy<self._cells.shape[0] and frame.cells[iy,ix]==FREE):
            raise ValueError('Observation origin must be observed FREE and inside bounds')
        visible = frame.cells != UNKNOWN
        old = self._cells
        conflicts = visible & (old != UNKNOWN) & (old != frame.cells)
        conflict_n=int(np.count_nonzero(conflicts))
        if conflict_n and self.conflict_policy == 'reject':
            coords = np.argwhere(conflicts)[:3].tolist()
            raise BeliefConflictError(f'Conflicting static observation at [y,x] {coords}; no state changed')
        new_free = visible & (old==UNKNOWN) & (frame.cells==FREE)
        new_occupied = visible & (old==UNKNOWN) & (frame.cells==OCCUPIED)
        unchanged=int(np.count_nonzero(visible & (old==frame.cells)))
        merged = old.copy()
        merged[old==UNKNOWN] = frame.cells[old==UNKNOWN]
        if conflict_n and self.conflict_policy == 'occupied_wins':
            merged[conflicts] = OCCUPIED
        # Atomic commit after every validation above.
        self._cells = merged
        self.step+=1
        self.last_pose=(float(frame.x),float(frame.y),float(frame.yaw_rad))
        self.conflicts_total+=conflict_n
        return FusionStats(self.step, int(np.count_nonzero(new_free)),
                           int(np.count_nonzero(new_occupied)), unchanged, conflict_n,
                           int(np.count_nonzero(merged==FREE)),
                           int(np.count_nonzero(merged==OCCUPIED)),
                           int(np.count_nonzero(merged==UNKNOWN)))
