"""Informed RRT*: ellipse-restricted sampling after a valid solution."""
from __future__ import annotations

import math
import random

from .base import CollisionWorld, Point, dist
from .rrt_star import RRTStarPlanner


class InformedRRTStarPlanner(RRTStarPlanner):
    NAME = "informed_rrt_star"

    def _sample(self, world: CollisionWorld, rng: random.Random,
                start: Point, goal: Point, best_length: float) -> Point:
        if not math.isfinite(best_length):
            return world.sample_free(rng)
        lower = dist(start, goal)
        if best_length <= lower + 1e-9:
            return world.sample_free(rng)
        a = best_length * 0.5
        b = math.sqrt(max(0.0, best_length*best_length - lower*lower))*0.5
        rotation = math.atan2(goal[1] - start[1], goal[0] - start[0])
        co, si = math.cos(rotation), math.sin(rotation)
        cx, cy = (start[0]+goal[0])*0.5, (start[1]+goal[1])*0.5
        for _ in range(200):
            theta = rng.uniform(0, 2*math.pi)
            rad = math.sqrt(rng.random())  # Uniform sampling in unit disc.
            u, v = a*rad*math.cos(theta), b*rad*math.sin(theta)
            point = (cx + u*co - v*si, cy + u*si + v*co)
            if world.free(point):
                return point
        return world.sample_free(rng)
