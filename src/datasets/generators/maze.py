# src/datasets/generators/maze.py

from __future__ import annotations

import random

from ..schema import (
    Bounds,
    Environment,
    GenerationInfo,
    Pose,
    Robot,
    Scenario,
)
from .primitives import rectangle


def generate_maze(
    config: dict,
    seed: int,
    scenario_id: str,
    robot: Robot | None = None,
) -> Scenario:
    """Sinh maze bằng recursive backtracking."""

    robot = robot or Robot()

    rng = random.Random(seed)

    maze_cfg = config["maze"]

    rows = maze_cfg["rows"]
    cols = maze_cfg["cols"]

    corridor = maze_cfg["corridor_width"]
    wall = maze_cfg["wall_thickness"]

    visited = [[False] * cols for _ in range(rows)]

    # Các cạnh được mở giữa hai cell.
    passages = set()

    stack = [(0, 0)]
    visited[0][0] = True

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]

    while stack:
        row, col = stack[-1]

        candidates = []

        for dr, dc in directions:
            nr = row + dr
            nc = col + dc

            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and not visited[nr][nc]
            ):
                candidates.append((nr, nc))

        if not candidates:
            stack.pop()
            continue

        nr, nc = rng.choice(candidates)

        passages.add(
            tuple(sorted(((row, col), (nr, nc))))
        )

        visited[nr][nc] = True
        stack.append((nr, nc))

    # Thêm loop.
    for row in range(rows):
        for col in range(cols):
            for dr, dc in [(1, 0), (0, 1)]:
                nr, nc = row + dr, col + dc

                if nr >= rows or nc >= cols:
                    continue

                edge = tuple(
                    sorted(((row, col), (nr, nc)))
                )

                if (
                    edge not in passages
                    and rng.random() < maze_cfg["loop_ratio"]
                ):
                    passages.add(edge)

    obstacles = []

    cell_size = corridor + wall
    obs_id = 0

    # Internal walls.
    for row in range(rows):
        for col in range(cols):

            cx = wall + col * cell_size + corridor / 2
            cy = wall + row * cell_size + corridor / 2

            # Right wall.
            if col < cols - 1:
                edge = tuple(
                    sorted(((row, col), (row, col + 1)))
                )

                if edge not in passages:
                    obstacles.append(
                        rectangle(
                            f"wall_{obs_id:05d}",
                            [
                                cx + corridor / 2 + wall / 2,
                                cy,
                            ],
                            wall,
                            corridor + wall,
                        )
                    )
                    obs_id += 1

            # Top wall.
            if row < rows - 1:
                edge = tuple(
                    sorted(((row, col), (row + 1, col)))
                )

                if edge not in passages:
                    obstacles.append(
                        rectangle(
                            f"wall_{obs_id:05d}",
                            [
                                cx,
                                cy + corridor / 2 + wall / 2,
                            ],
                            corridor + wall,
                            wall,
                        )
                    )
                    obs_id += 1

    width = cols * cell_size + wall
    height = rows * cell_size + wall

    environment = Environment(
        id=f"env_{scenario_id}",
        dimension=2,
        bounds=Bounds(
            minimum=[0.0, 0.0],
            maximum=[width, height],
        ),
        obstacles=obstacles,
    )

    # Chọn hai cell cách xa nhau.
    start = [
        wall + corridor / 2,
        wall + corridor / 2,
    ]

    goal = [
        wall + (cols - 1) * cell_size + corridor / 2,
        wall + (rows - 1) * cell_size + corridor / 2,
    ]

    return Scenario(
        scenario_id=scenario_id,
        environment=environment,
        start=Pose(position=start, yaw=0.0,),
        goal=Pose(position=goal, yaw=0.0,),
        robot=robot,
        generation=GenerationInfo(
            family="maze",
            seed=seed,
            parameters=config,
        ),
    )