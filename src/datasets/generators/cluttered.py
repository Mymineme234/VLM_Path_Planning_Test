# src/datasets/generators/cluttered.py

from __future__ import annotations

from ..schema import Robot
from .open_world import generate_open_world


def generate_cluttered(
    config: dict,
    seed: int,
    scenario_id: str,
    robot: Robot | None = None,
):
    """Cluttered = open-world với config dày hơn."""

    scenario = generate_open_world(
        config=config,
        seed=seed,
        scenario_id=scenario_id,
        robot=robot,
    )

    if scenario.generation is not None:
        scenario.generation.family = (
            "cluttered"
        )

    return scenario