"""P3.3 — Ground-truth-free frontier extraction and deterministic baselines.

A frontier is an observed FREE cell adjacent (4-connected) to at least one
UNKNOWN cell. Connected frontier cells form a region (4-connected). Candidate
selection uses geodesic BFS distance on observed FREE cells only; occupied and
unknown are never traversed. Information gain is a belief-only *proxy*: the
number of UNKNOWN cell centers in a fixed disk, NOT predicted ray visibility.

Public API accepts P3.2 BeliefSnapshot only. No TrueWorldGrid, Scenario,
private map path, planner, goal or VLM dependency. No movement occurs here.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Literal

import numpy as np

from .belief_map import BeliefSnapshot
from .observation_raycast import FREE, UNKNOWN

Cell = tuple[int, int]                 # (x, y), not [row, col]
Policy = Literal['nearest', 'information_gain']
_NEIGHBORS: tuple[Cell, ...] = ((0,-1),(-1,0),(1,0),(0,1))


def _neighbors(x: int, y: int, w: int, h: int):
    for dx,dy in _NEIGHBORS:
        xx,yy=x+dx,y+dy
        if 0<=xx<w and 0<=yy<h:
            yield xx, yy


@dataclass(frozen=True)
class FrontierRegion:
    id: int
    cells: tuple[Cell, ...]  # Cells are observed FREE; deterministic (y, x) ordering

    @property
    def size(self) -> int:
        return len(self.cells)


@dataclass(frozen=True)
class FrontierCandidate:
    region_id: int
    region_size: int
    target_cell_xy: Cell
    target_world_xy: tuple[float, float]
    geodesic_steps: int | None
    unknown_gain_cells: int
    reachable: bool

    def to_public_dict(self) -> dict:
        return {'region_id': self.region_id, 'region_size': self.region_size,
                'target_cell_xy': list(self.target_cell_xy),
                'target_world_xy': list(self.target_world_xy),
                'geodesic_steps': self.geodesic_steps,
                'unknown_gain_cells': self.unknown_gain_cells,
                'reachable': self.reachable}


@dataclass(frozen=True)
class FrontierRanking:
    policy: Policy
    belief_step: int
    pose_cell_xy: Cell
    frontier_cell_count: int
    total_regions: int
    reachable_regions: int
    gain_radius_cells: float
    candidates: tuple[FrontierCandidate, ...]  # Reachable first, sorted by policy

    @property
    def selected(self) -> FrontierCandidate | None:
        return next((c for c in self.candidates if c.reachable), None)

    def to_public_dict(self) -> dict:
        return {'frontier_schema': 'phase3_p3.3_v1',
                'policy': self.policy, 'belief_step': self.belief_step,
                'pose_cell_xy': list(self.pose_cell_xy),
                'frontier_cells': self.frontier_cell_count,
                'regions': self.total_regions,
                'reachable_regions': self.reachable_regions,
                'gain_radius_cells': self.gain_radius_cells,
                'selected': self.selected.to_public_dict() if self.selected else None,
                'candidates': [c.to_public_dict() for c in self.candidates],
                'gain_note': 'UNKNOWN cells in a disk on observed belief only; not ray-casting or actual information gain',
                'travel_note': '4-connected shortest observed-FREE-cell travel steps, not a physical path or execution'}


def detect_frontiers(belief: BeliefSnapshot) -> tuple[FrontierRegion, ...]:
    """Group 4-connected frontier FREE cells, from a *detached belief snapshot*."""
    if not isinstance(belief, BeliefSnapshot):
        raise TypeError('P3.3 accepts only a P3.2 BeliefSnapshot')
    cells=belief.cells
    h,w=cells.shape
    border=np.zeros((h,w),dtype=np.bool_)
    for y in range(h):
        for x in range(w):
            if cells[y,x]==FREE and any(cells[yy,xx]==UNKNOWN
                                       for xx,yy in _neighbors(x,y,w,h)):
                border[y,x]=True
    visited=np.zeros((h,w),dtype=np.bool_)
    regions=[]
    for y in range(h):
        for x in range(w):
            if not border[y,x] or visited[y,x]: continue
            frontier=[]
            queue=deque([(x,y)]);visited[y,x]=True
            while queue:
                xx,yy=queue.popleft()
                frontier.append((xx,yy))
                for nx,ny in _neighbors(xx,yy,w,h):
                    if border[ny,nx] and not visited[ny,nx]:
                        visited[ny,nx]=True
                        queue.append((nx,ny))
            frontier.sort(key=lambda p:(p[1],p[0]))
            regions.append(FrontierRegion(len(regions),tuple(frontier)))
    return tuple(regions)


def _pose_cell(belief: BeliefSnapshot, pose_xy: tuple[float,float] | None) -> Cell:
    if pose_xy is None:
        if belief.last_pose is None:
            raise ValueError('Belief lacks last_pose; supply explicit observed FREE pose_xy')
        pose_xy=belief.last_pose[:2]
    try:
        if len(pose_xy)!=2: raise ValueError('pose_xy must contain x,y')
        x,y=float(pose_xy[0]),float(pose_xy[1])
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError('pose_xy must contain two finite numbers') from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError('pose_xy must be finite')
    ix,iy=math.floor(x-belief.origin[0]),math.floor(y-belief.origin[1])
    if not belief.can_execute_cell(ix,iy):
        raise ValueError('Current pose must lie in a known FREE cell (no unknown traversal)')
    return (ix,iy)


def _distance_map(belief: BeliefSnapshot, start: Cell) -> np.ndarray:
    h,w=belief.shape
    distances=np.full((h,w),-1,dtype=np.int32)
    distances[start[1],start[0]]=0
    queue=deque([start])
    while queue:
        x,y=queue.popleft()
        for xx,yy in _neighbors(x,y,w,h):
            if belief.cells[yy,xx]==FREE and distances[yy,xx]<0:
                distances[yy,xx]=distances[y,x]+1
                queue.append((xx,yy))
    return distances


@lru_cache(maxsize=32)
def _disk_offsets(radius: float) -> tuple[Cell,...]:
    if not math.isfinite(radius) or radius <= 0 or radius > 256:
        raise ValueError('gain_radius_cells must be finite, >0, <=256')
    m=math.floor(radius)
    return tuple((dx,dy) for dy in range(-m,m+1) for dx in range(-m,m+1)
                 if dx*dx+dy*dy <= radius*radius + 1e-12)


def rank_frontiers(belief: BeliefSnapshot, policy: Policy='nearest', *,
                   pose_xy: tuple[float,float] | None=None,
                   gain_radius_cells: float=4.0) -> FrontierRanking:
    """Rank reachable frontier regions for deterministic *offline* baselines.

    Nearest: smallest 4-neighbor travel steps on known Free cells.
    Information gain: largest UNKNOWN count in radius (optimistic, no LOS),
      break ties by shortest geodesic distance. Unreachable regions never win.
    The selected target always belongs to an observed FREE frontier cell.
    """
    if not isinstance(belief,BeliefSnapshot):
        raise TypeError('P3.3 accepts only a P3.2 BeliefSnapshot')
    if policy not in ('nearest','information_gain'):
        raise ValueError('policy must be nearest or information_gain')
    radius=float(gain_radius_cells)
    offsets=_disk_offsets(radius)
    start=_pose_cell(belief,pose_xy)
    distances=_distance_map(belief,start)
    h,w=belief.shape
    regions=detect_frontiers(belief)
    gain_cache={}

    def gain(pt: Cell) -> int:
        if pt not in gain_cache:
            x,y=pt
            gain_cache[pt]=sum(1 for dx,dy in offsets if 0<=x+dx<w and 0<=y+dy<h
                               and belief.cells[y+dy,x+dx]==UNKNOWN)
        return gain_cache[pt]

    choices=[]
    for region in regions:
        reachable=[c for c in region.cells if distances[c[1],c[0]] >= 0]
        if reachable:
            if policy=='nearest':
                point=min(reachable,key=lambda p:(int(distances[p[1],p[0]]),p[1],p[0]))
            else:
                point=min(reachable,key=lambda p:(-gain(p),int(distances[p[1],p[0]]),p[1],p[0]))
            hops=int(distances[point[1],point[0]])
        else:
            point=region.cells[0]
            hops=None
        choices.append(FrontierCandidate(region.id,region.size,point,
                       (belief.origin[0]+point[0]+0.5,belief.origin[1]+point[1]+0.5),
                       hops,gain(point),hops is not None))
    def sorter(c: FrontierCandidate):
        if policy=='nearest':
            return (not c.reachable,c.geodesic_steps if c.reachable else math.inf,
                    -c.unknown_gain_cells, c.target_cell_xy[1],c.target_cell_xy[0],c.region_id)
        return (not c.reachable,-c.unknown_gain_cells,
                c.geodesic_steps if c.reachable else math.inf,
                c.target_cell_xy[1],c.target_cell_xy[0],c.region_id)
    choices.sort(key=sorter)
    return FrontierRanking(policy,belief.step,start,sum(r.size for r in regions),
                           len(regions),sum(c.reachable for c in choices),radius,tuple(choices))


def select_frontier(belief: BeliefSnapshot, policy: Policy='nearest', *,
                    pose_xy: tuple[float,float] | None=None,
                    gain_radius_cells: float=4.0) -> FrontierCandidate | None:
    return rank_frontiers(belief,policy,pose_xy=pose_xy,
                          gain_radius_cells=gain_radius_cells).selected
