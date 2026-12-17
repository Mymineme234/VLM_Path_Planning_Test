"""Grid A* with 8-connectivity and no corner cutting."""
from __future__ import annotations

import heapq
import itertools
import math
import random

from .base import BasePlanner, CollisionWorld, Point, dist


class AStarPlanner(BasePlanner):
    NAME = "astar"

    def heuristic(self, a: Point, b: Point) -> float:
        return dist(a, b)

    def _search(self, world: CollisionWorld, start: Point, goal: Point,
                rng: random.Random) -> tuple[list[Point], dict]:
        resolution = float(self._config("resolution", 1.0))
        connectivity = int(self._config("connectivity", 8))
        max_expansions = int(self._config("max_expansions", 150000))
        if not math.isfinite(resolution) or resolution <= 0 or connectivity not in (4, 8):
            raise ValueError("resolution > 0 and connectivity in (4,8) are required")
        lo, hi = world.bounds.minimum, world.bounds.maximum
        width = math.ceil((hi[0] - lo[0]) / resolution)
        height = math.ceil((hi[1] - lo[1]) / resolution)

        def to_cell(p: Point) -> tuple[int, int]:
            return (min(width - 1, max(0, math.floor((p[0] - lo[0])/resolution))),
                    min(height - 1, max(0, math.floor((p[1] - lo[1])/resolution))))

        def center(c: tuple[int, int]) -> Point:
            # The final cell can be smaller than `resolution`. Use its actual
            # center rather than placing a node outside the environment.
            x0, y0 = lo[0] + c[0]*resolution, lo[1] + c[1]*resolution
            return ((x0 + min(x0 + resolution, hi[0])) * 0.5,
                    (y0 + min(y0 + resolution, hi[1])) * 0.5)

        start_cell, goal_cell = to_cell(start), to_cell(goal)
        if not self._segment_free(world, start, center(start_cell)):
            # Some continuous starts fall in cells with inaccessible centers.
            return [], {"expanded": 0, "reason": "start cell center blocked"}
        moves = [(1,0), (-1,0), (0,1), (0,-1)]
        if connectivity == 8:
            moves += [(1,1), (1,-1), (-1,1), (-1,-1)]
        counter = itertools.count()
        g = {start_cell: dist(start, center(start_cell))}
        parents: dict[tuple[int, int], tuple[int, int] | None] = {start_cell: None}
        heap = [(g[start_cell] + self.heuristic(center(start_cell), goal), next(counter), start_cell)]
        expanded = 0
        closed = set()
        connection_checks = 0
        best_goal_cost = math.inf
        best_goal_cell = None
        while heap and expanded < max_expansions:
            # Continue until no pending node can improve the full path to
            # the *continuous* goal. Stopping at the first nearby cell can
            # make even Dijkstra return a suboptimal result.
            if heap[0][0] >= best_goal_cost - 1e-10:
                break
            _, _, cell = heapq.heappop(heap)
            if cell in closed:
                continue
            closed.add(cell)
            expanded += 1
            current = center(cell)
            # Candidate goal connections must compete on *total* path cost,
            # not on which nearby cell happened to be expanded first.
            if cell == goal_cell or dist(current, goal) <= resolution*1.5:
                candidate = g[cell] + dist(current, goal)
                if candidate + 1e-10 < best_goal_cost:
                    connection_checks += 1
                    if self._segment_free(world, current, goal):
                        best_goal_cost = candidate
                        best_goal_cell = cell
            for dx, dy in moves:
                nb = (cell[0] + dx, cell[1] + dy)
                if not (0 <= nb[0] < width and 0 <= nb[1] < height):
                    continue
                target = center(nb)
                if dx and dy:
                    # No corner cutting: both face-adjacent cells must be
                    # traversable even for a point robot on a raster map.
                    side_x = center((cell[0] + dx, cell[1]))
                    side_y = center((cell[0], cell[1] + dy))
                    if not (world.free(side_x) and world.free(side_y)):
                        continue
                connection_checks += 1
                if not self._segment_free(world, current, target):
                    continue
                parent, cost = self._transition(world, cell, nb, parents, g, center)
                if cost + 1e-10 >= g.get(nb, math.inf):
                    continue
                parents[nb] = parent
                g[nb] = cost
                # Theta* with inconsistent heuristic may reopen closed nodes.
                closed.discard(nb)
                heapq.heappush(heap, (cost + self.heuristic(target, goal), next(counter), nb))
        if best_goal_cell is not None:
            rev = []
            node = best_goal_cell
            while node is not None:
                rev.append(center(node))
                node = parents[node]
            path = [start] + list(reversed(rev)) + [goal]
            return _dedup(path), {"expanded": expanded, "collision_checks": connection_checks}
        return [], {"expanded": expanded, "collision_checks": connection_checks}

    def _segment_free(self, world, a: Point, b: Point) -> bool:
        return world.segment_free(a, b) and _raster_supercover_clear(world, a, b)

    def _transition(self, world, cell, nb, parents, g, center):
        return cell, g[cell] + dist(center(cell), center(nb))


def _dedup(path: list[Point]) -> list[Point]:
    result = []
    for p in path:
        if not result or dist(result[-1], p) > 1e-9:
            result.append(p)
    return result


def _raster_supercover_clear(world, a: Point, b: Point) -> bool:
    """Reject raster corner-cutting and cells missed by sampled collision checks.

    Non-raster maps keep their existing collision policy. Raster bounds and
    unit-cell coordinates follow CollisionWorld's existing convention.
    """
    grid = getattr(world, "raster", None)
    if grid is None:
        return True
    height, width = grid.shape

    def free_cell(x: int, y: int) -> bool:
        return 0 <= x < width and 0 <= y < height and bool(grid[y, x])

    x, y = math.floor(a[0]), math.floor(a[1])
    if not free_cell(x, y):
        return False
    dx, dy = b[0] - a[0], b[1] - a[1]
    sx = (1 if dx > 0 else -1) if dx else 0
    sy = (1 if dy > 0 else -1) if dy else 0
    tx = ((x + (sx > 0) - a[0]) / dx) if sx else math.inf
    ty = ((y + (sy > 0) - a[1]) / dy) if sy else math.inf
    stepx = abs(1.0 / dx) if sx else math.inf
    stepy = abs(1.0 / dy) if sy else math.inf
    while min(tx, ty) < 1.0 - 1e-12:
        if abs(tx - ty) <= 1e-12:
            # At a grid vertex, touching either blocked side cell is not safe.
            if not (free_cell(x + sx, y) and free_cell(x, y + sy)):
                return False
            x += sx
            y += sy
            tx += stepx
            ty += stepy
        elif tx < ty:
            x += sx
            tx += stepx
        else:
            y += sy
            ty += stepy
        if not free_cell(x, y):
            return False
    return True
