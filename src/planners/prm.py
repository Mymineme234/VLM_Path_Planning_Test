"""Probabilistic Roadmap with collision-checked k-nearest edges."""
from __future__ import annotations

import heapq
import itertools
import math
import random

from .base import BasePlanner, CollisionWorld, Point, dist


class PRMPlanner(BasePlanner):
    NAME = "prm"

    def _neighbor_count(self, n: int) -> int:
        return int(self._config("k_neighbors", 12))

    def _search(self, world: CollisionWorld, start: Point, goal: Point,
                rng: random.Random) -> tuple[list[Point], dict]:
        n_samples = int(self._config("num_samples", 350))
        if n_samples < 1:
            raise ValueError("num_samples must be positive")
        points = [start, goal]
        for _ in range(n_samples):
            points.append(world.sample_free(rng))
        count = len(points)
        k = min(count-1, self._neighbor_count(count))
        if k < 1:
            raise ValueError("k_neighbors must be positive")
        adjacency: list[list[tuple[int, float]]] = [[] for _ in points]
        checked: set[tuple[int, int]] = set()
        collision_checks = 0
        valid_edges = 0
        for i in range(count):
            neighbors = sorted((dist(points[i], points[j]), j)
                               for j in range(count) if j != i)[:k]
            for length, j in neighbors:
                edge = (min(i,j), max(i,j))
                if edge in checked:
                    continue
                checked.add(edge)
                collision_checks += 1
                if world.segment_free(points[i], points[j]):
                    valid_edges += 1
                    adjacency[i].append((j, length))
                    adjacency[j].append((i, length))
        pq = [(0.0, 0, 0)]
        counter = itertools.count(1)
        best = {0: 0.0}
        parents: dict[int, int | None] = {0: None}
        expanded = 0
        while pq:
            length, _, node = heapq.heappop(pq)
            if length > best.get(node, math.inf) + 1e-9:
                continue
            expanded += 1
            if node == 1:
                sequence = []
                current = node
                while current is not None:
                    sequence.append(points[current])
                    current = parents[current]
                return list(reversed(sequence)), {
                    "samples": n_samples, "edges": valid_edges,
                    "collision_checks": collision_checks, "expanded": expanded,
                }
            for nxt, d in adjacency[node]:
                cost = length + d
                if cost + 1e-9 < best.get(nxt, math.inf):
                    best[nxt] = cost
                    parents[nxt] = node
                    heapq.heappush(pq, (cost, next(counter), nxt))
        return [], {"samples": n_samples, "edges": valid_edges,
                    "collision_checks": collision_checks, "expanded": expanded}
