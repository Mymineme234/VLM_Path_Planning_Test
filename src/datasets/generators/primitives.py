# src/datasets/generators/primitives.py

from __future__ import annotations

import math
import random
from typing import List

from ..schema import Obstacle, Point


def rectangle(
    obstacle_id: str,
    center: Point,
    width: float,
    height: float,
) -> Obstacle:
    """Tạo rectangle dưới dạng polygon."""

    cx, cy = center
    hw, hh = width / 2.0, height / 2.0

    vertices = [
        [cx - hw, cy - hh],
        [cx + hw, cy - hh],
        [cx + hw, cy + hh],
        [cx - hw, cy + hh],
    ]

    return Obstacle(
        id=obstacle_id,
        shape="rectangle",
        vertices=vertices,
    )


def triangle(
    obstacle_id: str,
    center: Point,
    size: float,
    rotation: float = 0.0,
) -> Obstacle:
    """Tạo tam giác đều."""

    cx, cy = center
    radius = size / math.sqrt(3.0)

    vertices = []

    for i in range(3):
        angle = rotation + 2.0 * math.pi * i / 3.0

        vertices.append([
            cx + radius * math.cos(angle),
            cy + radius * math.sin(angle),
        ])

    return Obstacle(
        id=obstacle_id,
        shape="triangle",
        vertices=vertices,
    )


def circle(
    obstacle_id: str,
    center: Point,
    radius: float,
) -> Obstacle:
    """Tạo circular obstacle."""

    return Obstacle(
        id=obstacle_id,
        shape="circle",
        center=list(center),
        radius=radius,
    )


def regular_polygon(
    obstacle_id: str,
    center: Point,
    radius: float,
    sides: int,
    rotation: float = 0.0,
) -> Obstacle:
    """Tạo convex regular polygon."""

    if sides < 3:
        raise ValueError("Polygon must have at least 3 sides.")

    cx, cy = center
    vertices = []

    for i in range(sides):
        angle = rotation + 2.0 * math.pi * i / sides

        vertices.append([
            cx + radius * math.cos(angle),
            cy + radius * math.sin(angle),
        ])

    return Obstacle(
        id=obstacle_id,
        shape="polygon",
        vertices=vertices,
        metadata={"convex": True},
    )


def concave_polygon(
    obstacle_id: str,
    center: Point,
    radius: float,
    sides: int,
    rng: random.Random,
) -> Obstacle:
    """Tạo simple concave polygon bằng alternating radius."""

    if sides < 5:
        sides = 5

    cx, cy = center
    vertices = []

    base_rotation = rng.uniform(0.0, 2.0 * math.pi)

    for i in range(sides):
        angle = base_rotation + 2.0 * math.pi * i / sides

        # Một số vertex bị kéo vào trong.
        if i % 2 == 0:
            r = radius
        else:
            r = radius * rng.uniform(0.35, 0.7)

        vertices.append([
            cx + r * math.cos(angle),
            cy + r * math.sin(angle),
        ])

    return Obstacle(
        id=obstacle_id,
        shape="polygon",
        vertices=vertices,
        metadata={"convex": False},
    )


def random_primitive(
    obstacle_id: str,
    center: Point,
    min_size: float,
    max_size: float,
    shape_weights: dict,
    convex_ratio: float,
    rng: random.Random,
) -> Obstacle:
    """Sample một obstacle theo config."""

    shapes = list(shape_weights.keys())
    weights = list(shape_weights.values())

    shape = rng.choices(shapes, weights=weights, k=1)[0]
    size = rng.uniform(min_size, max_size)

    if shape == "rectangle":
        return rectangle(
            obstacle_id,
            center,
            width=size,
            height=rng.uniform(min_size, max_size),
        )

    if shape == "circle":
        return circle(
            obstacle_id,
            center,
            radius=size / 2.0,
        )

    if shape == "triangle":
        return triangle(
            obstacle_id,
            center,
            size=size,
            rotation=rng.uniform(0.0, 2.0 * math.pi),
        )

    if shape == "polygon":
        sides = rng.randint(5, 9)

        if rng.random() < convex_ratio:
            return regular_polygon(
                obstacle_id,
                center,
                radius=size / 2.0,
                sides=sides,
                rotation=rng.uniform(0.0, 2.0 * math.pi),
            )

        return concave_polygon(
            obstacle_id,
            center,
            radius=size / 2.0,
            sides=sides,
            rng=rng,
        )

    raise ValueError(f"Unsupported shape: {shape}")