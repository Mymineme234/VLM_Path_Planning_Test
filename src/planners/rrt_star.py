"""RRT* geometric rewiring, with goal candidate evaluation."""
from __future__ import annotations

import math
import random

from .base import CollisionWorld, Point, dist
from .rrt import Node, RRTPlanner, steer, trace


class RRTStarPlanner(RRTPlanner):
    NAME = "rrt_star"

    def _sample(self, world: CollisionWorld, rng: random.Random,
                start: Point, goal: Point, best_length: float) -> Point:
        return world.sample_free(rng)

    def _search(self, world: CollisionWorld, start: Point, goal: Point,
                rng: random.Random) -> tuple[list[Point], dict]:
        max_iterations = int(self._config("max_iterations", 3500))
        step = float(self._config("step_size", 3.0))
        goal_bias = float(self._config("goal_bias", 0.08))
        tolerance = float(self._config("goal_tolerance", step))
        neighbor_radius = float(self._config("neighbor_radius", 7.0))
        if step <= 0 or tolerance <= 0 or neighbor_radius <= 0 or not 0 <= goal_bias <= 1:
            raise ValueError("Invalid RRT* configuration")
        nodes = [Node(start)]
        children: dict[int, set[int]] = {0: set()}
        goal_nodes: set[int] = set()
        collision_checks = 0
        best_length = math.inf

        def reparent(node_index: int, parent_index: int, new_cost: float) -> None:
            previous = nodes[node_index].parent
            if previous is not None:
                children[previous].remove(node_index)
            children[parent_index].add(node_index)
            delta = new_cost - nodes[node_index].cost
            nodes[node_index].parent = parent_index
            queue = [node_index]
            while queue:
                j = queue.pop()
                nodes[j].cost += delta
                queue.extend(children[j])

        for iteration in range(1, max_iterations + 1):
            target = goal if rng.random() < goal_bias else self._sample(world, rng, start, goal, best_length)
            nearest = min(range(len(nodes)), key=lambda i: dist(nodes[i].point, target))
            point = steer(nodes[nearest].point, target, step)
            collision_checks += 1
            if not world.segment_free(nodes[nearest].point, point):
                continue
            # Search local neighborhood; unlike RRT, choose cheapest parent.
            near = [i for i, node in enumerate(nodes) if dist(node.point, point) <= neighbor_radius]
            if nearest not in near:
                near.append(nearest)
            parent = nearest
            cost = nodes[nearest].cost + dist(nodes[nearest].point, point)
            for i in near:
                cand = nodes[i].cost + dist(nodes[i].point, point)
                if cand + 1e-9 < cost:
                    collision_checks += 1
                    if world.segment_free(nodes[i].point, point):
                        parent, cost = i, cand
            new_index = len(nodes)
            nodes.append(Node(point, parent, cost))
            children.setdefault(parent, set()).add(new_index)
            children[new_index] = set()
            # Rewire existing neighbors through the new point.
            for i in near:
                if i == parent or i == 0:
                    continue
                cand = cost + dist(point, nodes[i].point)
                if cand + 1e-9 >= nodes[i].cost:
                    continue
                # Avoid rewiring an ancestor of new node (cycle).
                ancestor = parent
                is_ancestor = False
                while ancestor is not None:
                    if ancestor == i:
                        is_ancestor = True
                        break
                    ancestor = nodes[ancestor].parent
                if is_ancestor:
                    continue
                collision_checks += 1
                if world.segment_free(point, nodes[i].point):
                    reparent(i, new_index, cand)
            if dist(point, goal) <= tolerance:
                collision_checks += 1
                if world.segment_free(point, goal):
                    goal_nodes.add(new_index)
            if goal_nodes:
                best_length = min(nodes[i].cost + dist(nodes[i].point, goal) for i in goal_nodes)
        if not goal_nodes:
            return [], {"iterations": max_iterations, "nodes": len(nodes), "collision_checks": collision_checks}
        best = min(goal_nodes, key=lambda i: nodes[i].cost + dist(nodes[i].point, goal))
        return trace(nodes, best, goal), {
            "iterations": max_iterations, "nodes": len(nodes), "collision_checks": collision_checks,
            "best_path_cost": nodes[best].cost + dist(nodes[best].point, goal),
        }
