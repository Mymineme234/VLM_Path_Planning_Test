"""Stable registry for the eight baseline 2D geometric planners."""
from .astar import AStarPlanner
from .dijkstra import DijkstraPlanner
from .theta_star import ThetaStarPlanner
from .rrt import RRTPlanner
from .rrt_star import RRTStarPlanner
from .informed_rrt_star import InformedRRTStarPlanner
from .prm import PRMPlanner
from .prm_star import PRMStarPlanner

PLANNERS = {
    "astar": AStarPlanner,
    "dijkstra": DijkstraPlanner,
    "theta_star": ThetaStarPlanner,
    "rrt": RRTPlanner,
    "rrt_star": RRTStarPlanner,
    "informed_rrt_star": InformedRRTStarPlanner,
    "prm": PRMPlanner,
    "prm_star": PRMStarPlanner,
}


def create_planner(name: str, config: dict | None = None, collision_step: float = 0.2):
    if name not in PLANNERS:
        raise KeyError(f"Unknown planner {name}; available: {sorted(PLANNERS)}")
    params = dict(config or {})
    params.pop("enabled", None)
    params.setdefault("collision_step", collision_step)
    return PLANNERS[name](**params)
