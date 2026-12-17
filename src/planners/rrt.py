"""RRT continuous-space geometric planner."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .base import BasePlanner, CollisionWorld, Point, dist


@dataclass
class Node:
    point: Point
    parent: int | None = None
    cost: float = 0.0


def steer(a: Point, b: Point, step: float) -> Point:
    d = dist(a, b)
    if d <= step:
        return b
    return (a[0] + (b[0] - a[0])*step/d,
            a[1] + (b[1] - a[1])*step/d)


def trace(nodes: list[Node], node: int, goal: Point) -> list[Point]:
    path = [goal]
    while node is not None:
        path.append(nodes[node].point)
        node = nodes[node].parent
    return list(reversed(path))


class RRTPlanner(BasePlanner):
    NAME = "rrt"

    def _search(self, world: CollisionWorld, start: Point, goal: Point,
                rng: random.Random) -> tuple[list[Point], dict]:
        max_iterations = int(self._config("max_iterations", 2500))
        step = float(self._config("step_size", 3.0))
        goal_bias = float(self._config("goal_bias", 0.10))
        tolerance = float(self._config("goal_tolerance", step))
        if step <= 0 or tolerance <= 0 or not 0 <= goal_bias <= 1:
            raise ValueError("Invalid RRT step/tolerance/goal_bias")
        nodes = [Node(start)]
        collision_checks = 0
        for iteration in range(1, max_iterations+1):
            target = goal if rng.random() < goal_bias else world.sample_free(rng)
            nearest = min(range(len(nodes)), key=lambda i: dist(nodes[i].point, target))
            point = steer(nodes[nearest].point, target, step)
            collision_checks += 1
            if not world.segment_free(nodes[nearest].point, point):
                continue
            nodes.append(Node(point, nearest, nodes[nearest].cost + dist(nodes[nearest].point, point)))
            current = len(nodes) - 1
            if dist(point, goal) <= tolerance:
                collision_checks += 1
                if world.segment_free(point, goal):
                    return trace(nodes, current, goal), {
                        "iterations": iteration, "nodes": len(nodes), "collision_checks": collision_checks,
                    }
        return [], {"iterations": max_iterations, "nodes": len(nodes), "collision_checks": collision_checks}
