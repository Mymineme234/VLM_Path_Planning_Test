"""Dijkstra using the same occupancy grid as A*."""
from .astar import AStarPlanner
from .base import Point


class DijkstraPlanner(AStarPlanner):
    NAME = "dijkstra"

    def heuristic(self, a: Point, b: Point) -> float:
        return 0.0
