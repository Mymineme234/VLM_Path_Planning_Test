"""P3.4: online partial-observation navigation with conservative execution.

Only the simulator/observer sees TrueWorldGrid. Frontier selection and BFS
routing receive immutable BeliefSnapshot, NEVER ground truth. Point robot,
static unit-cell 2D grid, 4-connected center-to-center movement. Each move is
checked against known FREE belief AND a private simulator safety interlock.

'Exploratory' permits hypothetical paths through UNKNOWN but does not execute
an unknown cell/edge. Observation or exploration must confirm FREE first.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Literal

from .observation_raycast import FREE, UNKNOWN, TrueWorldGrid, SensorSpec, observe
from .belief_map import BeliefMap, BeliefSnapshot, UnknownPolicy
from .frontier import Policy, rank_frontiers

Cell = tuple[int, int]
_NEIGHBORS = ((0,-1),(-1,0),(1,0),(0,1))


def _cell_from_world(origin: tuple[float,float], xy: tuple[float,float]) -> Cell:
    if len(xy)!=2 or not all(math.isfinite(float(v)) for v in xy):
        raise ValueError('Pose/goal must have two finite coordinates')
    return math.floor(float(xy[0])-origin[0]),math.floor(float(xy[1])-origin[1])


def _cell_center(origin:tuple[float,float], cell:Cell)->tuple[float,float]:
    return origin[0]+cell[0]+.5,origin[1]+cell[1]+.5


def plan_belief_path(belief:BeliefSnapshot, start:Cell, goal:Cell,
                     unknown_policy:UnknownPolicy='conservative')->tuple[Cell,...] | None:
    """BFS on public belief only; 4-neighbor grid; no diagonal corner cuts.

    In exploratory mode UNKNOWN may appear in this hypothetical route but must
    be rejected separately at the pre-execution gate.
    """
    if not isinstance(belief,BeliefSnapshot):
        raise TypeError('P3.4 path planner only accepts BeliefSnapshot')
    if unknown_policy not in ('conservative','exploratory'):
        raise ValueError('Invalid unknown_policy')
    if any(type(v) not in (int,) for cell in (start,goal) for v in cell):
        raise ValueError('start/goal must be integer cells')
    h,w=belief.shape
    sx,sy=start;gx,gy=goal
    if not(0<=sx<w and 0<=sy<h and 0<=gx<w and 0<=gy<h):
        return None
    if not belief.can_execute_cell(sx,sy):
        return None
    mask=belief.planning_mask(unknown_policy)
    if not mask[gy,gx]:
        return None
    pred={start:None};q=deque([start])
    while q:
        cell=q.popleft()
        if cell==goal:
            route=[]
            while cell is not None:
                route.append(cell);cell=pred[cell]
            return tuple(reversed(route))
        x,y=cell
        for dx,dy in _NEIGHBORS:
            nx,ny=x+dx,y+dy
            nxt=(nx,ny)
            if 0<=nx<w and 0<=ny<h and bool(mask[ny,nx]) and nxt not in pred:
                pred[nxt]=cell;q.append(nxt)
    return None


@dataclass(frozen=True)
class NavigationSpec:
    frontier_policy:Policy='nearest'
    unknown_policy:UnknownPolicy='conservative'
    gain_radius_cells:float=4.
    max_scans:int=256
    max_moves:int=200
    max_replans:int=256
    max_stagnant_scans:int=5
    initial_yaw_deg:float=0.

    def __post_init__(self):
        if self.frontier_policy not in ('nearest','information_gain'):
            raise ValueError('frontier_policy must be nearest or information_gain')
        if self.unknown_policy not in ('conservative','exploratory'):
            raise ValueError('unknown_policy must be conservative or exploratory')
        for key in ('max_scans','max_moves','max_replans','max_stagnant_scans'):
            val=getattr(self,key)
            if type(val) is not int or val<=0:
                raise ValueError(f'{key} must be positive integer')
        if not (math.isfinite(self.gain_radius_cells) and 0<self.gain_radius_cells<=256):
            raise ValueError('Invalid gain radius')
        if not math.isfinite(self.initial_yaw_deg):
            raise ValueError('initial_yaw_deg must be finite')


@dataclass(frozen=True)
class NavigationResult:
    success:bool
    status:str
    start_xy:tuple[float,float]
    goal_xy:tuple[float,float]
    final_xy:tuple[float,float]
    path_xy:tuple[tuple[float,float],...]
    scans:int
    moves:int
    rotations:int
    replans:int
    frontier_selections:int
    travel_distance:float
    final_belief:BeliefSnapshot
    records:tuple[dict,...]
    frontier_policy:Policy
    unknown_policy:UnknownPolicy
    sensor:SensorSpec

    def summary(self)->dict:
        return {'phase':'P3.4','mode':'limited_fov_online_navigation',
                'success':self.success,'status':self.status,
                'frontier_policy':self.frontier_policy,'unknown_policy':self.unknown_policy,
                'start_xy':list(self.start_xy),'goal_xy':list(self.goal_xy),
                'final_xy':list(self.final_xy),'scans':self.scans,'moves':self.moves,
                'rotations':self.rotations,'replans':self.replans,
                'frontier_selections':self.frontier_selections,
                'travel_distance':self.travel_distance,
                'final_belief_counts':self.final_belief.counts(),
                'sensor':{'range_cells':self.sensor.range_cells,
                          'field_of_view_deg':self.sensor.field_of_view_deg,
                          'angular_resolution_deg':self.sensor.angular_resolution_deg},
                'safety':'All executed edges known-FREE and checked by private simulator interlock',
                'scope':'Offline deterministic point-robot pilot; no VLM or ground-truth data in records'}

    def to_public_dict(self)->dict:
        return {'summary':self.summary(),
                'path_xy':[list(p) for p in self.path_xy],
                'steps':list(self.records),
                'final_belief':self.final_belief.to_public_dict()}


def _direction_to_unknown(belief:BeliefSnapshot, cell:Cell, goal:Cell)->float | None:
    """Pick an adjacent UNKNOWN direction using ONLY belief and public goal."""
    x,y=cell;h,w=belief.shape
    possible=[]
    for dx,dy in _NEIGHBORS:
        nx,ny=x+dx,y+dy
        if 0<=nx<w and 0<=ny<h and belief.cells[ny,nx]==UNKNOWN:
            possible.append((abs(nx-goal[0])+abs(ny-goal[1]),ny,nx,math.atan2(dy,dx)))
    if not possible:
        return None
    return min(possible)[3]


def _yaw_to_cell(src:Cell,dst:Cell)->float:
    return math.atan2(dst[1]-src[1],dst[0]-src[0])


def simulate_navigation(world:TrueWorldGrid,*, start_xy:tuple[float,float],
                        goal_xy:tuple[float,float],sensor:SensorSpec,
                        spec:NavigationSpec=NavigationSpec())->NavigationResult:
    """Run P3.4. World is private to simulator/sensor; routing sees belief only.

    Goal coordinates are public mission input, NOT ground-truth occupancy.
    Reports intentionally exclude world occupancy and source map identifiers.
    """
    if not isinstance(world,TrueWorldGrid):
        raise TypeError('P3.4 simulator needs TrueWorldGrid')
    if not isinstance(sensor,SensorSpec) or not isinstance(spec,NavigationSpec):
        raise TypeError('sensor/spec must be validated dataclasses')
    start=_cell_from_world(world.origin,start_xy)
    goal=_cell_from_world(world.origin,goal_xy)
    if not world.in_bounds(*start) or not world.free_at(*start):
        raise ValueError('Start must be inside a traversable simulator cell')
    if not world.in_bounds(*goal):
        raise ValueError('Goal must be in known map bounds')
    # Normalize input to cell centers; unmodeled continuous pose dynamics are
    # deliberately excluded from this point-robot pilot.
    pos=_cell_center(world.origin,start)
    destination=_cell_center(world.origin,goal)
    yaw=math.radians(spec.initial_yaw_deg)
    belief=BeliefMap(world.shape,origin=world.origin,conflict_policy='reject')
    track=[pos];history=[]
    scans=moves=rotations=replans=frontiers=0
    stagnant=0
    status='scan_budget_exhausted';success=False

    for _ in range(spec.max_scans):
        frame=observe(world,x=pos[0],y=pos[1],yaw_rad=yaw,sensor=sensor)
        info=belief.fuse(frame)
        scans+=1
        snap=belief.snapshot()
        current=_cell_from_world(snap.origin,pos)
        log={'scan':scans,'pose_xy':list(pos),'yaw_deg':round(math.degrees(yaw)%360,8),
             'newly_known':info.newly_free+info.newly_occupied,
             'unknown':info.unknown,'known_free':info.known_free,
             'known_occupied':info.known_occupied}
        if current==goal:
            status='reached_goal';success=True;log.update(action='arrived');history.append(log);break
        if replans>=spec.max_replans:
            status='replan_budget_exhausted';log.update(action='stop',reason=status);history.append(log);break
        replans+=1
        # Prefer fully safe direct route to known goal, even in exploratory mode.
        safe_goal_path=plan_belief_path(snap,current,goal,'conservative')
        target=None;route=None;decision='goal'
        if safe_goal_path is not None:
            route=safe_goal_path;target=goal
        elif spec.unknown_policy=='exploratory':
            # HYPOTHETICAL route, never authorization to move into UNKNOWN.
            guess=plan_belief_path(snap,current,goal,'exploratory')
            if guess and len(guess)>1:
                target=goal;route=guess;decision='goal_hypothesis'
        if route is None:
            ranking=rank_frontiers(snap,spec.frontier_policy,
                                   pose_xy=pos,gain_radius_cells=spec.gain_radius_cells)
            frontiers+=1
            # If current cell is a frontier we may rotate to inspect unknown.
            # If current is already scanned with no new information, choose
            # another reachable region when one exists.
            candidates=[c for c in ranking.candidates if c.reachable]
            if not candidates:
                status='no_reachable_frontier';log.update(action='stop',reason=status)
                history.append(log);break
            preferred=candidates[0]
            if preferred.target_cell_xy==current and info.newly_free+info.newly_occupied==0:
                alternative=next((c for c in candidates if c.target_cell_xy!=current),None)
                if alternative is not None:preferred=alternative
            target=preferred.target_cell_xy
            route=plan_belief_path(snap,current,target,'conservative')
            decision='frontier'
            if route is None:
                status='frontier_routing_failed';log.update(action='stop',reason=status)
                history.append(log);break
        log['decision']=decision
        log['target_cell_xy']=list(target)
        log['route_cells']=len(route)
        if len(route)>1 and snap.can_execute_cell(*route[1]):
            if moves>=spec.max_moves:
                status='move_budget_exhausted';log.update(action='stop',reason=status)
                history.append(log);break
            next_cell=route[1]
            nxt=_cell_center(snap.origin,next_cell)
            # Fail closed: no UNKNOWN / diagonal / obstacle / wall corner motion.
            if (abs(current[0]-next_cell[0])+abs(current[1]-next_cell[1])!=1
                or not snap.can_execute_segment(pos,nxt)):
                status='belief_execution_rejected';log.update(action='stop',reason=status)
                history.append(log);break
            # Simulator-only second gate: never tell the planner these values.
            if not world.free_at(*next_cell):
                status='simulator_safety_interlock';log.update(action='stop',reason=status)
                history.append(log);break
            yaw=_yaw_to_cell(current,next_cell)
            pos=nxt;track.append(pos);moves+=1;stagnant=0
            log.update(action='move',next_xy=list(pos))
            history.append(log)
            continue
        # No allowed move: rotate the sensor to unknown territory. Unknown
        # never becomes executable solely because a hypothetical BFS used it.
        if len(route)>1 and not snap.can_execute_cell(*route[1]):
            # exploratory hypothetical next step goes through UNKNOWN
            angle=_yaw_to_cell(current,route[1]);log['would_cross_unknown']=True
        else:
            angle=_direction_to_unknown(snap,current,goal)
        if angle is None:
            status='stalled_no_observable_frontier';log.update(action='stop',reason=status)
            history.append(log);break
        prev_yaw=yaw;yaw=angle;rotations+=1
        if info.newly_free+info.newly_occupied>0:
            stagnant=0
        else:
            stagnant+=1
        log.update(action='rotate_scan_next',next_yaw_deg=round(math.degrees(yaw)%360,8),
                   yaw_changed=abs(((yaw-prev_yaw+math.pi)%(2*math.pi))-math.pi)>1e-9)
        history.append(log)
        if stagnant>=spec.max_stagnant_scans:
            status='stalled_no_new_information';break
    return NavigationResult(success,status,
                            _cell_center(world.origin,start),destination,pos,
                            tuple(track),scans,moves,rotations,replans,frontiers,
                            float(moves),belief.snapshot(),tuple(history),
                            spec.frontier_policy,spec.unknown_policy,sensor)
