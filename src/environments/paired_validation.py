"""P3.5: paired full-map 4-neighbor oracle vs belief-only online navigation.

P3.1--P3.4 are left untouched. Truth is intentionally available ONLY inside
full_map_shortest_path (full-map arm), the simulator (observe/execution interlock)
and audit_navigation (post-run evaluator). Nothing private enters the limited
planner's scoring, target selection or route computation.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from typing import Sequence
import numpy as np

from .observation_raycast import TrueWorldGrid, SensorSpec, observe
from .belief_map import BeliefMap
from .online_navigation import NavigationResult, NavigationSpec, simulate_navigation

Cell = tuple[int, int]
_NEIGHBORS = ((0,-1),(-1,0),(1,0),(0,1))
_FORBIDDEN_PUBLIC_KEYS = frozenset({
    'truth', 'truth_cells', 'true_map', 'true_occupancy', 'ground_truth',
    'private_world', 'world', 'world_free', 'map_file', 'planning_grid_path',
    'TrueWorldGrid', 'raw_occupancy', 'raw_map', 'api_key',
})


def _cell(origin: tuple[float,float], xy: Sequence[float]) -> Cell:
    if len(xy)!=2 or not all(math.isfinite(float(v)) for v in xy):
        raise ValueError('Coordinates must be finite x,y')
    return math.floor(float(xy[0])-origin[0]),math.floor(float(xy[1])-origin[1])


def _center(origin:tuple[float,float], cell:Cell)->tuple[float,float]:
    return origin[0]+cell[0]+0.5,origin[1]+cell[1]+0.5


@dataclass(frozen=True)
class FullMapResult:
    success:bool
    status:str
    path_xy:tuple[tuple[float,float],...]
    travel_distance:float | None
    moves:int | None
    planner:str='full_map_4connected_bfs_unit_cost'

    def to_public_dict(self)->dict:
        return {'mode':'full_map','planner':self.planner,'success':self.success,
                'status':self.status,'moves':self.moves,
                'travel_distance':self.travel_distance,
                'path_xy':[list(point) for point in self.path_xy]}


def full_map_shortest_path(world:TrueWorldGrid,*,start_xy:tuple[float,float],
                           goal_xy:tuple[float,float])->FullMapResult:
    """Full-map reference BFS (same four-neighbor unit motion as P3.4).

    Not a named research planner (A*/Theta*/RRT); it's a matching-connectivity
    shortest-path reference. This function alone may use the complete map.
    """
    if not isinstance(world,TrueWorldGrid):
        raise TypeError('Full-map baseline expects private TrueWorldGrid')
    start=_cell(world.origin,start_xy);goal=_cell(world.origin,goal_xy)
    if not world.in_bounds(*start) or not world.free_at(*start):
        raise ValueError('Start must be within FREE simulator cell')
    if not world.in_bounds(*goal):
        raise ValueError('Goal is outside map')
    if not world.free_at(*goal):
        return FullMapResult(False,'goal_blocked',(),None,None)
    q=deque([start]);parent={start:None}
    while q:
        pos=q.popleft()
        if pos==goal:
            cells=[]
            while pos is not None:
                cells.append(pos);pos=parent[pos]
            points=tuple(_center(world.origin,p) for p in reversed(cells))
            return FullMapResult(True,'reached_goal',points,float(len(points)-1),len(points)-1)
        x,y=pos
        for dx,dy in _NEIGHBORS:
            nxt=(x+dx,y+dy)
            if (nxt not in parent and world.in_bounds(*nxt)
                    and world.free_at(*nxt)):
                parent[nxt]=pos;q.append(nxt)
    return FullMapResult(False,'no_full_map_path',(),None,None)


def _safe_public_structure(data)->None:
    """Fail closed on *keys*, including nested logs, not arbitrary user prose."""
    if isinstance(data,dict):
        for key,value in data.items():
            if key in _FORBIDDEN_PUBLIC_KEYS:
                raise ValueError(f'Private field in public result: {key}')
            _safe_public_structure(value)
    elif isinstance(data,(list,tuple)):
        for value in data:_safe_public_structure(value)


def audit_navigation(world:TrueWorldGrid,result:NavigationResult)->dict:
    """Evaluator-side independent replay of *each executed move*.

    Rebuild observations from recorded pose/yaw, fuse an independent belief,
    verify executed edges were known-FREE *at execution time*, then use private
    world only to verify physical safety. Return counts only, not truth data.
    """
    if not isinstance(world,TrueWorldGrid) or not isinstance(result,NavigationResult):
        raise TypeError('Need private world and P3.4 NavigationResult')
    payload=result.to_public_dict()
    _safe_public_structure(payload)
    if len(result.records)!=result.scans or len(result.path_xy)!=result.moves+1:
        raise AssertionError('History/scans/moves count inconsistent')
    if not result.path_xy or tuple(result.path_xy[0])!=tuple(result.start_xy):
        raise AssertionError('Path start mismatch')
    if tuple(result.final_xy)!=tuple(result.path_xy[-1]):
        raise AssertionError('Final position mismatch')
    if result.success!=(result.status=='reached_goal'):
        raise AssertionError('Success/status mismatch')
    if result.success and tuple(result.final_xy)!=tuple(result.goal_xy):
        raise AssertionError('Reached goal without matching final pose')
    belief=BeliefMap(world.shape,origin=world.origin,conflict_policy='reject')
    cursor=0;checked=0;replay_rot=0
    for i,record in enumerate(result.records,1):
        if record.get('scan')!=i:
            raise AssertionError('Nonconsecutive scan record')
        pos=tuple(float(v) for v in record['pose_xy'])
        if pos!=tuple(result.path_xy[cursor]):
            raise AssertionError(f'Pose mismatch at scan {i}')
        if not world.in_bounds(*_cell(world.origin,pos)):
            raise AssertionError('Pose out of bounds')
        yaw=math.radians(float(record['yaw_deg']))
        frame=observe(world,x=pos[0],y=pos[1],yaw_rad=yaw,sensor=result.sensor)
        info=belief.fuse(frame)
        snap=belief.snapshot()
        if (info.newly_free+info.newly_occupied)!=record['newly_known']:
            raise AssertionError(f'Newly-known mismatch at scan {i}')
        counts=snap.counts()
        for public,actual in (('unknown',counts['unknown']),('known_free',counts['free']),
                              ('known_occupied',counts['occupied'])):
            if record.get(public)!=actual:
                raise AssertionError(f'Observed belief mismatch at scan {i}: {public}')
        action=record.get('action')
        if action=='move':
            if cursor+1>=len(result.path_xy):
                raise AssertionError('Extra executed movement')
            next_xy=tuple(float(v) for v in record['next_xy'])
            if next_xy!=tuple(result.path_xy[cursor+1]):
                raise AssertionError('Executed path differs from history')
            a=_cell(world.origin,pos);b=_cell(world.origin,next_xy)
            if abs(a[0]-b[0])+abs(a[1]-b[1])!=1:
                raise AssertionError('Illegal move size/connectivity')
            if not snap.can_execute_cell(*b) or not snap.can_execute_segment(pos,next_xy):
                raise AssertionError('Executed step not known FREE at movement time')
            if not world.free_at(*b):
                raise AssertionError('Executed step collides with truth')
            cursor+=1;checked+=1
        elif action=='rotate_scan_next':
            replay_rot+=1
        elif action in ('stop','arrived'):
            if i!=len(result.records):
                raise AssertionError('Continue after termination')
        else:
            raise AssertionError('Unexpected simulator log action')
    if cursor!=result.moves or checked!=result.moves or replay_rot!=result.rotations:
        raise AssertionError('Movement/rotation totals inconsistent')
    if not np.array_equal(belief.snapshot().cells,result.final_belief.cells):
        raise AssertionError('Final belief differs from independently replayed observations')
    if result.scans!=result.final_belief.step:
        raise AssertionError('Belief update step != scan count')
    if result.travel_distance!=float(result.moves):
        raise AssertionError('Unit grid distance inconsistent')
    return {'pass':True,'observed_scans_checked':result.scans,
            'executed_edges_checked':checked,'unsafe_executed_edges':0,
            'public_records_privacy_check':'PASS',
            'independent_belief_replay':'PASS',
            'scope':'Static point robot, known-FREE 4-neighbor executed edges; not a formal proof of absence of all information leakage'}


def paired_validation(world:TrueWorldGrid,*,start_xy:tuple[float,float],
                      goal_xy:tuple[float,float],ranges:Sequence[float]=(4.,6.),
                      fovs:Sequence[float]=(120.,360.),
                      frontier_policies:Sequence[str]=('nearest','information_gain'),
                      unknown_policy:str='conservative',
                      angular_resolution_deg:float=1.,
                      max_scans:int=256,max_moves:int=200,
                      max_replans:int=256,
                      max_stagnant_scans:int=5)->dict:
    """Run paired arms with shared world, start, goal and identical move model."""
    if not isinstance(world,TrueWorldGrid):
        raise TypeError('P3.5 expects TrueWorldGrid')
    if not ranges or not fovs or not frontier_policies:
        raise ValueError('Nonempty sensor ranges, fovs and policies required')
    if len(set(float(v) for v in ranges))!=len(ranges) or len(set(float(v) for v in fovs))!=len(fovs):
        raise ValueError('Duplicate sensor settings prohibited')
    if len(set(frontier_policies))!=len(frontier_policies):
        raise ValueError('Duplicate frontier policy prohibited')
    sensors=[SensorSpec(float(rng),float(fov),float(angular_resolution_deg))
             for rng in ranges for fov in fovs]
    specs=[NavigationSpec(frontier_policy=policy,unknown_policy=unknown_policy,
                          max_scans=max_scans,max_moves=max_moves,
                          max_replans=max_replans,max_stagnant_scans=max_stagnant_scans)
           for policy in frontier_policies]
    full=full_map_shortest_path(world,start_xy=start_xy,goal_xy=goal_xy)
    summary={
        'phase':'P3.5','scope':'offline_paired_simulator_pilot',
        'task':{'start_xy':list(_center(world.origin,_cell(world.origin,start_xy))),
                'goal_xy':list(_center(world.origin,_cell(world.origin,goal_xy))),
                'shape_yx':list(world.shape),'grid_origin_xy':list(world.origin),
                'robot':'static_2d_point_robot','motion':'4_connected_unit_cost'},
        'full_map':full.to_public_dict(),
        'limited_fov':[],
        'comparison_semantics':{'full_map_reference':'BFS on full occupancy, 4-neighbor unit cost; not eight-planner benchmark',
                                'paired_scenario':'Same private world/start/goal; FOV and range are experimental variables',
                                'regret':'limited executed travel distance minus full-map shortest length, when both reach goal',
                                'fallback':'No VLM and no fallback-to-full-map in Limited-FOV'},
    }
    for sensor in sensors:
        for spec in specs:
            res=simulate_navigation(world,start_xy=start_xy,goal_xy=goal_xy,sensor=sensor,spec=spec)
            audit=audit_navigation(world,res)
            if not audit['pass']:
                raise RuntimeError('Navigation audit failed')
            if full.success and res.success:
                delta=float(res.travel_distance-full.travel_distance)
                if delta < -1e-9:
                    raise AssertionError('Limited path shorter than full-map shortest reference')
                ratio=round(res.travel_distance/full.travel_distance,8) if full.travel_distance>0 else (1. if res.travel_distance==0 else None)
            else:
                delta=ratio=None
            summary['limited_fov'].append({
                'range_cells':sensor.range_cells,'fov_deg':sensor.field_of_view_deg,
                'angular_resolution_deg':sensor.angular_resolution_deg,
                'frontier_policy':spec.frontier_policy,'unknown_policy':spec.unknown_policy,
                'success':res.success,'status':res.status,
                'moves':res.moves,'travel_distance':res.travel_distance,
                'scans':res.scans,'replans':res.replans,'rotations':res.rotations,
                'frontier_selections':res.frontier_selections,
                'final_belief_counts':res.final_belief.counts(),
                'distance_excess_vs_full_map':delta,
                'distance_ratio_vs_full_map':ratio,
                'audit':audit,
            })
    summary['gate']={
        'same_scenario':True,
        'paired_arms':len(summary['limited_fov']),
        'all_audits_passed':all(arm['audit']['pass'] for arm in summary['limited_fov']),
        'full_map_reference_generated':True,
        'limited_fov_has_genuine_online_observation':all(arm['scans']>=1 for arm in summary['limited_fov']),
        'phase3_pilot_gate_pass':(full.success and any(arm['success'] for arm in summary['limited_fov'])
                                  and all(arm['audit']['pass'] for arm in summary['limited_fov'])),
        'note':'Engineering integration gate, not main benchmark or statistical generalization',
    }
    _safe_public_structure(summary)
    return summary
