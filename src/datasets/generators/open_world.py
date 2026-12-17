# src/datasets/generators/open_world.py

from __future__ import annotations

import math
import random

from copy import deepcopy

from ..schema import (
    Bounds,
    Environment,
    GenerationInfo,
    Pose,
    Robot,
    Scenario,
)
from ..validation.connectivity import has_path
from ..validation.geometry import (
    obstacle_in_bounds,
    obstacle_overlaps_any,
    point_has_clearance,
    point_in_bounds_with_margin,
)
from ..validation.scenario import validate_scenario
from .primitives import random_primitive


def generate_open_world(
    config: dict,
    seed: int,
    scenario_id: str,
    robot: Robot | None = None,
) -> Scenario:
    """
    Sinh open-world scenario.

    Retry toàn bộ environment nếu scenario invalid.
    """

    robot = robot or Robot()

    scenario_attempts = (
        config["generation"].get(
            "scenario_attempts",
            30,
        )
    )

    last_errors = []

    for attempt in range(
        scenario_attempts
    ):

        attempt_seed = (
            seed
            + attempt * 104729
        )

        rng = random.Random(
            attempt_seed
        )

        try:
            scenario = _generate_once(
                config=config,
                seed=seed,
                attempt_seed=attempt_seed,
                scenario_id=scenario_id,
                robot=robot,
                rng=rng,
            )

        except RuntimeError as exc:
            last_errors = [
                str(exc)
            ]
            continue

        errors = validate_scenario(
            scenario,
            check_connectivity=True,
        )

        if not errors:
            scenario.metadata[
                "generation_attempt"
            ] = attempt

            scenario.metadata[
                "attempt_seed"
            ] = attempt_seed

            return scenario

        last_errors = errors

    raise RuntimeError(
        "Failed to generate valid scenario "
        f"after {scenario_attempts} attempts. "
        f"Last errors: {last_errors}"
    )


def _generate_once(
    config: dict,
    seed: int,
    attempt_seed: int,
    scenario_id: str,
    robot: Robot,
    rng: random.Random,
) -> Scenario:
    """Sinh một candidate environment."""

    map_cfg = config["map"]
    obs_cfg = config["obstacles"]
    sg_cfg = config["start_goal"]

    width = float(
        map_cfg["width"]
    )

    height = float(
        map_cfg["height"]
    )

    bounds = Bounds(
        minimum=[
            0.0,
            0.0,
        ],

        maximum=[
            width,
            height,
        ],
    )

    obstacle_count = rng.randint(
        obs_cfg["count"]["min"],
        obs_cfg["count"]["max"],
    )

    obstacles = []

    max_attempts = (
        config["generation"][
            "max_attempts"
        ]
    )

    for index in range(
        obstacle_count
    ):

        placed = False

        for _ in range(
            max_attempts
        ):

            margin = float(
                obs_cfg["size"]["max"]
            )

            center = [
                rng.uniform(
                    margin,
                    width - margin,
                ),

                rng.uniform(
                    margin,
                    height - margin,
                ),
            ]

            obstacle = random_primitive(
                obstacle_id=(
                    f"obs_{index:04d}"
                ),

                center=center,

                min_size=(
                    obs_cfg[
                        "size"
                    ]["min"]
                ),

                max_size=(
                    obs_cfg[
                        "size"
                    ]["max"]
                ),

                shape_weights=(
                    obs_cfg["shapes"]
                ),

                convex_ratio=(
                    obs_cfg[
                        "geometry"
                    ]["convex_ratio"]
                ),

                rng=rng,
            )

            if not obstacle_in_bounds(
                obstacle,
                bounds,
            ):
                continue

            if obstacle_overlaps_any(
                obstacle,
                obstacles,
                spacing=obs_cfg[
                    "min_spacing"
                ],
            ):
                continue

            obstacles.append(
                obstacle
            )

            placed = True
            break

        if not placed:
            raise RuntimeError(
                "Could not place all obstacles."
            )

    environment = Environment(
        id=f"env_{scenario_id}",
        dimension=2,
        bounds=bounds,
        obstacles=obstacles,
    )

    start, goal = _sample_start_goal(
        environment=environment,
        config=sg_cfg,
        robot=robot,
        rng=rng,
        max_attempts=max_attempts,
    )

    return Scenario(
        scenario_id=scenario_id,

        environment=environment,

        start=Pose(
            position=start,
            yaw=0.0,
        ),

        goal=Pose(
            position=goal,
            yaw=0.0,
        ),

        robot=robot,

        generation=GenerationInfo(
            family="open",
            seed=seed,
            parameters=deepcopy(
                config
            ),
        ),

        metadata={
            "attempt_seed": (
                attempt_seed
            )
        },
    )


def _sample_start_goal(
    environment: Environment,
    config: dict,
    robot: Robot,
    rng: random.Random,
    max_attempts: int,
):
    """Sample valid start/goal."""

    width = (
        environment.bounds.maximum[0]
    )

    height = (
        environment.bounds.maximum[1]
    )

    min_distance = float(
        config["min_distance"]
    )

    extra_clearance = float(
        config.get(
            "obstacle_clearance",
            0.0,
        )
    )

    robot_radius = (
        robot.collision_radius()
    )

    required_clearance = (
        robot_radius
        + extra_clearance
    )

    for _ in range(
        max_attempts
    ):

        start = [
            rng.uniform(
                required_clearance,
                width
                - required_clearance,
            ),

            rng.uniform(
                required_clearance,
                height
                - required_clearance,
            ),
        ]

        goal = [
            rng.uniform(
                required_clearance,
                width
                - required_clearance,
            ),

            rng.uniform(
                required_clearance,
                height
                - required_clearance,
            ),
        ]

        if (
            math.dist(
                start,
                goal,
            )
            < min_distance
        ):
            continue

        if not point_in_bounds_with_margin(
            start,
            environment.bounds,
            robot_radius,
        ):
            continue

        if not point_in_bounds_with_margin(
            goal,
            environment.bounds,
            robot_radius,
        ):
            continue

        if not point_has_clearance(
            start,
            environment.obstacles,
            required_clearance,
        ):
            continue

        if not point_has_clearance(
            goal,
            environment.obstacles,
            required_clearance,
        ):
            continue

        if has_path(
            environment,
            start,
            goal,
            clearance=robot_radius,
        ):
            return (
                start,
                goal,
            )

    raise RuntimeError(
        "Could not generate connected "
        "start/goal."
    )