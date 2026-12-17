# src/datasets/validation/scenario.py

from __future__ import annotations

from typing import List

from ..schema import Scenario
from .connectivity import has_path
from .geometry import (
    obstacle_in_bounds,
    point_has_clearance,
    point_in_bounds_with_margin,
)


def validate_scenario(
    scenario: Scenario,
    check_connectivity: bool = True,
) -> List[str]:
    """Validate canonical planning scenario."""

    errors: List[str] = []

    env = scenario.environment

    # PathEval / SLAM raw map có thể chỉ để visualize.
    if (
        scenario.metadata.get(
            "planning_ready"
        ) is False
        or
        env.metadata.get(
            "planning_ready"
        ) is False
    ):
        return errors

    if env.dimension not in (
        2,
        3,
    ):
        errors.append(
            f"Unsupported dimension: "
            f"{env.dimension}"
        )

        return errors

    if (
        len(scenario.start.position)
        < env.dimension
    ):
        errors.append(
            "Start pose has invalid dimension."
        )

        return errors

    if (
        len(scenario.goal.position)
        < env.dimension
    ):
        errors.append(
            "Goal pose has invalid dimension."
        )

        return errors

    robot_radius = (
        scenario.robot.collision_radius()
    )

    if not point_in_bounds_with_margin(
        scenario.start.position,
        env.bounds,
        robot_radius,
    ):
        errors.append(
            "Start position is outside valid "
            "robot configuration space."
        )

    if not point_in_bounds_with_margin(
        scenario.goal.position,
        env.bounds,
        robot_radius,
    ):
        errors.append(
            "Goal position is outside valid "
            "robot configuration space."
        )

    for obstacle in env.obstacles:

        if not obstacle_in_bounds(
            obstacle,
            env.bounds,
        ):
            errors.append(
                f"Obstacle '{obstacle.id}' "
                f"is outside bounds."
            )

    if not point_has_clearance(
        scenario.start.position,
        env.obstacles,
        robot_radius,
    ):
        errors.append(
            "Robot footprint collides at start."
        )

    if not point_has_clearance(
        scenario.goal.position,
        env.obstacles,
        robot_radius,
    ):
        errors.append(
            "Robot footprint collides at goal."
        )

    if (
        check_connectivity
        and env.dimension == 2
        and not errors
    ):
        if not has_path(
            env,
            scenario.start.position,
            scenario.goal.position,
            clearance=robot_radius,
        ):
            errors.append(
                "No valid path exists for "
                "the current robot footprint."
            )

    return errors


def is_valid_scenario(
    scenario: Scenario,
    check_connectivity: bool = True,
) -> bool:
    """True nếu scenario hợp lệ."""

    return not validate_scenario(
        scenario,
        check_connectivity,
    )