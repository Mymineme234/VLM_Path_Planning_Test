"""Shared 2D collision, robot motion profile and planner interface."""
from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.datasets.schema import Obstacle, Scenario
from src.datasets.validation.geometry import bounding_box, clearance_to_obstacle
from src.evaluation.path_quality import path_metrics as compute_path_metrics

Point = tuple[float, float]
EPS = 1e-9


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_diff(a: float, b: float) -> float:
    return (b - a + math.pi) % (2.0 * math.pi) - math.pi


def polyline_length(path: list[Point]) -> float:
    return sum(dist(a, b) for a, b in zip(path, path[1:]))


@dataclass
class MotionState:
    x: float
    y: float
    yaw: float
    action: str  # start | rotate | forward | reverse
    time_s: float


@dataclass
class PlanResult:
    planner: str
    scenario_id: str
    success: bool = False
    path: list[Point] = field(default_factory=list)
    trajectory: list[MotionState] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    message: str = ""


class CollisionWorld:
    """Collision and footprint clearance for polygon/circle AND raster occupancy maps.

    Raster cells are unit squares [col,col+1]x[row,row+1]; False is blocked.
    Nonpoint footprints are conservatively treated as circles. Unknown occupancy
    must already have been marked blocked by the dataset preprocessor.
    """

    def __init__(self, scenario: Scenario, sample_step: float = 0.25):
        self.env = scenario.environment
        self.radius = scenario.robot.collision_radius()
        self.step = float(sample_step)
        if self.step<=0:
            raise ValueError('collision sample_step must be positive')
        self.bounds = self.env.bounds
        self.geometry=[(bounding_box(o),o) for o in self.env.obstacles]
        self.bucket_size=max(1.,4*self.step,4*self.radius)
        self.buckets={}
        for i,(bb,_) in enumerate(self.geometry):
            x0,y0,x1,y1=bb
            k0=self._bucket((x0-self.radius,y0-self.radius))
            k1=self._bucket((x1+self.radius,y1+self.radius))
            for bx in range(k0[0],k1[0]+1):
                for by in range(k0[1],k1[1]+1):
                    self.buckets.setdefault((bx,by),[]).append(i)
        self.raster=None
        raster_path=self.env.metadata.get('planning_grid_path')
        if raster_path:
            from src.environments.obstacles import load_binary_grid
            self.raster_path=str(raster_path)
            self.raster=load_binary_grid(self.raster_path)
            self.raster_height,self.raster_width=self.raster.shape
            if abs(self.bounds.minimum[0])>1e-9 or abs(self.bounds.minimum[1])>1e-9 or \
               abs(self.bounds.maximum[0]-self.raster_width)>1e-9 or \
               abs(self.bounds.maximum[1]-self.raster_height)>1e-9:
                raise ValueError('Raster grid extent and scenario bounds disagree')
            # Fast conservative free-space rejection/acceptance field.
            from src.environments.obstacles import grid_distance
            self.raster_edt=grid_distance(str(raster_path))
            self._raster_tree=None

    def _bucket(self,p):
        return (math.floor(p[0]/self.bucket_size),math.floor(p[1]/self.bucket_size))

    def _near(self,p):
        return [self.geometry[i] for i in self.buckets.get(self._bucket(p),[])]

    def _raster_clearance(self,p):
        # Exact Euclidean distance to nearest occupied unit square, using a
        # cKDTree lower-bound search over occupied CELL CENTERS.
        if self._raster_tree is None:
            from src.environments.obstacles import raster_obstacle_tree
            self._raster_tree=raster_obstacle_tree(self.raster_path)
            if self._raster_tree is None:
                self._raster_tree=False
        if self._raster_tree is False:
            return math.inf
        tree=self._raster_tree
        nearest,idx=tree.query(p,k=1)
        cx,cy=tree.data[int(idx)]
        def square_gap(x,y):
            return math.hypot(max(abs(p[0]-x)-.5,0.),max(abs(p[1]-y)-.5,0.))
        best=square_gap(cx,cy)
        # For any square, distance to square >= distance to center - sqrt(.5).
        # Thus no center farther than best + sqrt(.5) can improve this best.
        for j in tree.query_ball_point(p,best+math.sqrt(.5)+1e-10):
            cx,cy=tree.data[j]
            best=min(best,square_gap(cx,cy))
        return best

    def free(self,p):
        x,y=p
        lo,hi=self.bounds.minimum,self.bounds.maximum
        r=self.radius
        if not(lo[0]+r+EPS<x<hi[0]-r-EPS and lo[1]+r+EPS<y<hi[1]-r-EPS):
            return False
        if self.raster is not None:
            row,col=math.floor(y),math.floor(x)
            if not (0<=row<self.raster_height and 0<=col<self.raster_width and self.raster[row,col]):
                return False
            if r>0:
                cx,cy=col+.5,row+.5
                lower=max(0.,float(self.raster_edt[row,col])-math.sqrt(.5)-math.hypot(x-cx,y-cy))
                if lower<=r+EPS and self._raster_clearance(p)<=r+EPS:
                    return False
        for (x0,y0,x1,y1),o in self._near(p):
            if x<x0-r-EPS or x>x1+r+EPS or y<y0-r-EPS or y>y1+r+EPS:
                continue
            if clearance_to_obstacle(list(p),o)<=r+EPS:
                return False
        return True

    def segment_free(self,a,b):
        # Conservative: retain historical point sampling and additionally reject
        # continuous segment/obstacle intersections it can miss near cell corners.
        d=dist(a,b)
        n=max(1,math.ceil(d/self.step))
        for i in range(n+1):
            t=i/n
            if not self.free((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]))):
                return False
        from .continuous_collision import segment_geometry_free
        return segment_geometry_free(self,a,b)

    def sample_free(self,rng):
        lo,hi=self.bounds.minimum,self.bounds.maximum
        r=self.radius
        for _ in range(1000):
            p=(rng.uniform(lo[0]+r+EPS,hi[0]-r-EPS),rng.uniform(lo[1]+r+EPS,hi[1]-r-EPS))
            if self.free(p):
                return p
        raise RuntimeError('Could not sample free position')

    def clearance(self,p):
        x,y=p
        lo,hi=self.bounds.minimum,self.bounds.maximum
        d=min(x-lo[0],hi[0]-x,y-lo[1],hi[1]-y)
        for _,obs in self.geometry:
            d=min(d,clearance_to_obstacle(list(p),obs))
        if self.raster is not None:
            if not (0<=x<self.raster_width and 0<=y<self.raster_height) or \
               not self.raster[math.floor(y),math.floor(x)]:
                return 0.
            d=min(d,self._raster_clearance(p))
        return max(0.,d-self.radius)

def _energy_config(scenario: Scenario) -> dict[str, float]:
    energy = scenario.robot.metadata.get("energy", {})
    return {
        "idle": float(energy.get("idle_power_w", 0.0)),
        "forward": float(energy.get("forward_energy_per_m", 1.0)),
        "reverse": float(energy.get("reverse_energy_per_m", 1.25)),
        "rotate": float(energy.get("rotation_energy_per_rad", 1.0)),
        "switch": float(energy.get("direction_switch_energy", 1.0)),
    }


def motion_profile(path: list[Point], scenario: Scenario) -> tuple[list[MotionState], dict[str, float]]:
    """Optimal forward/reverse assignment *for a fixed geometric path*.

    Differential drive model: in-place rotation + straight segment motion.
    This does not optimize the geometry, dynamics or moving obstacles.
    """
    robot = scenario.robot
    yaw0 = scenario.start.yaw
    yaw_goal = scenario.goal.yaw
    e = _energy_config(scenario)
    omega = robot.max_angular_speed
    if omega <= 0:
        raise ValueError("max_angular_speed must be positive")
    choices = []
    if robot.allow_forward and robot.max_forward_speed > 0:
        choices.append("forward")
    if robot.allow_reverse and robot.max_reverse_speed > 0:
        choices.append("reverse")
    if not choices:
        raise ValueError("No allowed motion direction with positive speed")

    pieces = [(a, b, dist(a, b), math.atan2(b[1]-a[1], b[0]-a[0]))
              for a, b in zip(path, path[1:]) if dist(a, b) > EPS]
    if not pieces:
        raise ValueError("Path has no motion segments")

    # DP state: direction -> (total energy, last heading, selected directions).
    states: dict[str, tuple[float, float, list[str]]] = {}
    for i, (a, b, length, heading) in enumerate(pieces):
        new_states: dict[str, tuple[float, float, list[str]]] = {}
        for direction in choices:
            face = heading if direction == "forward" else heading + math.pi
            speed = robot.max_forward_speed if direction == "forward" else robot.max_reverse_speed
            move_time = length / speed
            motion_energy = e[direction] * length + e["idle"] * move_time
            predecessors = states.items() if i else [("", (0.0, yaw0 if yaw0 is not None else face, []))]
            best = None
            for previous, (score, prev_yaw, directions) in predecessors:
                rotation = abs(angle_diff(prev_yaw, face))
                turn_time = rotation / omega
                switch = int(bool(previous) and previous != direction)
                cost = score + motion_energy + e["rotate"] * rotation + e["idle"] * turn_time + e["switch"] * switch
                if best is None or cost < best[0]:
                    best = (cost, face, directions + [direction])
            assert best is not None
            new_states[direction] = best
        states = new_states

    best_dirs = None
    best_score = math.inf
    for _, (score, last_yaw, directions) in states.items():
        final_rotation = abs(angle_diff(last_yaw, yaw_goal)) if yaw_goal is not None else 0.0
        final_cost = score + final_rotation * (e["rotate"] + e["idle"] / omega)
        if final_cost < best_score:
            best_score, best_dirs = final_cost, directions
    assert best_dirs is not None

    yaw = yaw0 if yaw0 is not None else (pieces[0][3] + (math.pi if best_dirs[0] == "reverse" else 0))
    clock = 0.0
    rot_sum = 0.0
    reverse_distance = 0.0
    forward_distance = 0.0
    switch_count = 0
    trajectory = [MotionState(*path[0], yaw % (2*math.pi), "start", clock)]
    last_dir = None
    for (a, b, length, heading), direction in zip(pieces, best_dirs):
        target_yaw = heading + (math.pi if direction == "reverse" else 0.0)
        delta = abs(angle_diff(yaw, target_yaw))
        if delta > EPS:
            clock += delta / omega
            rot_sum += delta
            trajectory.append(MotionState(*a, target_yaw % (2*math.pi), "rotate", clock))
        yaw = target_yaw
        if last_dir is not None and last_dir != direction:
            switch_count += 1
        speed = robot.max_forward_speed if direction == "forward" else robot.max_reverse_speed
        clock += length / speed
        if direction == "forward":
            forward_distance += length
        else:
            reverse_distance += length
        trajectory.append(MotionState(*b, yaw % (2*math.pi), direction, clock))
        last_dir = direction
    if yaw_goal is not None:
        delta = abs(angle_diff(yaw, yaw_goal))
        if delta > EPS:
            clock += delta / omega
            rot_sum += delta
            trajectory.append(MotionState(*path[-1], yaw_goal % (2*math.pi), "rotate", clock))
    # Uncalibrated maps (e.g. MovingAI grid cells) report a proxy only.
    # Add environment.metadata["meters_per_unit"] and real robot coefficients
    # before reporting physical energy in joules.
    energy = (e["forward"] * forward_distance + e["reverse"] * reverse_distance
              + e["rotate"] * rot_sum + e["switch"] * switch_count + e["idle"] * clock)
    return trajectory, {
        "forward_distance": forward_distance,
        "reverse_distance": reverse_distance,
        "direction_switch_count": switch_count,
        "rotation_abs_rad": rot_sum,
        "execution_time_s": clock,
        "energy_cost_proxy": energy,
        "energy_j": None,  # Requires metric-converted motion and calibrated robot coefficients.
        "energy_per_meter_j": None,
        "energy_calibrated": False,
        "goal_position_error": dist(path[-1], tuple(scenario.goal.position[:2])),
        "goal_orientation_error_rad": (abs(angle_diff(trajectory[-1].yaw, yaw_goal)) if yaw_goal is not None else 0.0),
    }


def path_metrics(path: list[Point], world: CollisionWorld) -> dict[str, Any]:
    """Legacy public entrypoint retained for other modules/notebooks."""
    return compute_path_metrics(path,world,clearance_step=getattr(world,"metric_clearance_step",None))


class BasePlanner(ABC):
    NAME = "base"

    def __init__(self, **params: Any):
        self.params = params

    def _config(self, key: str, default: Any) -> Any:
        return self.params.get(key, default)

    @abstractmethod
    def _search(self, world: CollisionWorld, start: Point, goal: Point,
                rng: random.Random) -> tuple[list[Point], dict[str, Any]]:
        """Return centerline path + algorithm-specific statistics."""

    def solve(self, scenario: Scenario, seed: int = 42) -> PlanResult:
        start_time = time.perf_counter()
        result = PlanResult(self.NAME, scenario.scenario_id)
        env, robot = scenario.environment, scenario.robot
        try:
            if env.dimension != 2 or len(scenario.start.position) != 2 or len(scenario.goal.position) != 2:
                raise NotImplementedError("These planners support 2D planning only")
            if scenario.metadata.get("planning_ready") is False or env.metadata.get("planning_ready") is False:
                raise NotImplementedError("Dataset is not planning-ready (e.g., PathEval or raw SLAM)")
            if any(obs.dynamic for obs in env.obstacles):
                raise NotImplementedError("Dynamic obstacles require time-aware planning")
            if robot.perception_mode != "full_map":
                raise NotImplementedError("Limited FoV requires online observation/replanning")
            if robot.min_turning_radius > 0:
                raise NotImplementedError("Nonzero turning radius requires SE(2) kinodynamic planning")
            if robot.metadata.get("kinematic_model", "differential_drive") not in ("differential_drive", "holonomic", "unknown"):
                raise NotImplementedError("Robot kinematic model unsupported")
            resolution = float(self._config("collision_step", 0.25))
            world = CollisionWorld(scenario, sample_step=resolution)
            world.metric_clearance_step=float(self._config("metric_clearance_step",0.25))
            start = tuple(map(float, scenario.start.position))
            goal = tuple(map(float, scenario.goal.position))
            if not world.free(start) or not world.free(goal):
                raise ValueError("Start or goal intersects the robot-inflated obstacles/bounds")
            if dist(start, goal) < EPS:
                raise ValueError("Start and goal coincide: zero-length path not supported")
            search_begin=time.perf_counter()
            path, stats = self._search(world, start, goal, random.Random(seed))
            result.stats["search_time_s"]=time.perf_counter()-search_begin
            result.stats.update(stats)
            if not path:
                result.message = "No path found within search budget"
                return result
            # Keep exact start/goal; reject any segment that collides.
            if dist(path[0], start) > EPS or dist(path[-1], goal) > EPS:
                raise ValueError("Planner returned wrong endpoints")
            if not all(world.segment_free(a, b) for a, b in zip(path, path[1:])):
                raise ValueError("Planner returned a colliding segment")
            evaluation_begin=time.perf_counter()
            from src.evaluation.validity import validate_path
            verified, reason=validate_path(path,scenario,sample_step=min(float(self._config("metric_validity_step",0.10)),world.step/2))
            if not verified:
                raise ValueError(f'Independent validation failed: {reason}')
            traj, robot_stats = motion_profile(path, scenario)
            result.path, result.trajectory = path, traj
            result.metrics = path_metrics(path, world)
            result.metrics["robot_aware"] = robot_stats
            result.metrics["path_validity"] = True
            result.metrics["validation_method"] = "finer_sampled_collision"
            result.stats["evaluation_time_s"]=time.perf_counter()-evaluation_begin
            result.success = True
            result.message = "ok"
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            result.message = f"{type(exc).__name__}: {exc}"
        finally:
            result.stats["seed"] = seed
            result.stats["planning_time_s"] = time.perf_counter() - start_time
        return result
