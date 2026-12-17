# src/datasets/generators/room.py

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


def generate_room(
    config: dict,
    seed: int,
    scenario_id: str,
    robot: Robot | None = None,
) -> Scenario:

    robot = robot or Robot()
    """Sinh environment gồm nhiều phòng."""

    rng = random.Random(seed)

    width = float(config["map"]["width"])
    height = float(config["map"]["height"])

    room_cfg = config["rooms"]
    door_cfg = config["doors"]

    wall = room_cfg["wall_thickness"]

    room_count = rng.randint(
        room_cfg["count"]["min"],
        room_cfg["count"]["max"],
    )

    # Số partition gần hình vuông.
    cols = max(2, int(room_count ** 0.5))
    rows = max(2, (room_count + cols - 1) // cols)

    cell_w = width / cols
    cell_h = height / rows

    obstacles = []
    obs_id = 0

    # Vertical walls có doorway.
    for col in range(1, cols):
        x = col * cell_w

        for row in range(rows):
            y0 = row * cell_h
            y1 = min((row + 1) * cell_h, height)

            door_width = rng.uniform(
                door_cfg["width"]["min"],
                door_cfg["width"]["max"],
            )

            door_y = rng.uniform(
                y0 + door_width,
                y1 - door_width,
            )

            lower_length = door_y - door_width / 2 - y0
            upper_start = door_y + door_width / 2
            upper_length = y1 - upper_start

            if lower_length > 0:
                obstacles.append(
                    rectangle(
                        f"wall_{obs_id:05d}",
                        [x, y0 + lower_length / 2],
                        wall,
                        lower_length,
                    )
                )
                obs_id += 1

            if upper_length > 0:
                obstacles.append(
                    rectangle(
                        f"wall_{obs_id:05d}",
                        [x, upper_start + upper_length / 2],
                        wall,
                        upper_length,
                    )
                )
                obs_id += 1

    # Horizontal walls có doorway.
    for row in range(1, rows):
        y = row * cell_h

        for col in range(cols):
            x0 = col * cell_w
            x1 = min((col + 1) * cell_w, width)

            door_width = rng.uniform(
                door_cfg["width"]["min"],
                door_cfg["width"]["max"],
            )

            door_x = rng.uniform(
                x0 + door_width,
                x1 - door_width,
            )

            left_length = door_x - door_width / 2 - x0
            right_start = door_x + door_width / 2
            right_length = x1 - right_start

            if left_length > 0:
                obstacles.append(
                    rectangle(
                        f"wall_{obs_id:05d}",
                        [x0 + left_length / 2, y],
                        left_length,
                        wall,
                    )
                )
                obs_id += 1

            if right_length > 0:
                obstacles.append(
                    rectangle(
                        f"wall_{obs_id:05d}",
                        [right_start + right_length / 2, y],
                        right_length,
                        wall,
                    )
                )
                obs_id += 1

    environment = Environment(
        id=f"env_{scenario_id}",
        dimension=2,
        bounds=Bounds(
            minimum=[0.0, 0.0],
            maximum=[width, height],
        ),
        obstacles=obstacles,
    )

    # Hai phòng đối diện.
    start = [
        cell_w / 2,
        cell_h / 2,
    ]

    goal = [
        width - cell_w / 2,
        height - cell_h / 2,
    ]

    return Scenario(
        scenario_id=scenario_id,
        environment=environment,
        start=Pose(start),
        goal=Pose(goal),
        robot=Robot(type="point", radius=0.0),
        generation=GenerationInfo(
            family="room",
            seed=seed,
            parameters=config,
        ),
    )