# src/datasets/generators/evolutionary.py

from __future__ import annotations

import math
import random
from typing import List

from ..schema import Obstacle, Point


def mutate_polygon(
    obstacle: Obstacle,
    rng: random.Random,
    mutation_strength: float = 0.25,
) -> Obstacle:
    """Đột biến vị trí vertex của polygon."""

    if not obstacle.vertices:
        raise ValueError(
            "Evolutionary mutation requires polygon vertices."
        )

    center = _centroid(obstacle.vertices)

    mutated = []

    for vertex in obstacle.vertices:
        dx = vertex[0] - center[0]
        dy = vertex[1] - center[1]

        scale = rng.uniform(
            1.0 - mutation_strength,
            1.0 + mutation_strength,
        )

        mutated.append([
            center[0] + dx * scale,
            center[1] + dy * scale,
        ])

    return Obstacle(
        id=obstacle.id,
        shape="polygon",
        vertices=mutated,
        metadata={
            **obstacle.metadata,
            "evolutionary": True,
        },
    )


def concavity_mutation(
    obstacle: Obstacle,
    rng: random.Random,
    strength: float = 0.5,
) -> Obstacle:
    """Kéo một vertex về centroid để tạo concavity."""

    vertices = [
        list(vertex)
        for vertex in obstacle.vertices
    ]

    if len(vertices) < 4:
        return obstacle

    center = _centroid(vertices)

    index = rng.randrange(len(vertices))

    vertex = vertices[index]

    vertices[index] = [
        vertex[0] + (center[0] - vertex[0]) * strength,
        vertex[1] + (center[1] - vertex[1]) * strength,
    ]

    return Obstacle(
        id=obstacle.id,
        shape="polygon",
        vertices=vertices,
        metadata={
            **obstacle.metadata,
            "evolutionary": True,
            "concavity_mutation": True,
        },
    )


def crossover(
    parent_a: Obstacle,
    parent_b: Obstacle,
    obstacle_id: str,
    rng: random.Random,
) -> Obstacle:
    """Lai radial profiles của hai polygon."""

    if not parent_a.vertices or not parent_b.vertices:
        raise ValueError(
            "Crossover requires polygon obstacles."
        )

    center_a = _centroid(parent_a.vertices)
    center_b = _centroid(parent_b.vertices)

    child_center = [
        (center_a[0] + center_b[0]) / 2.0,
        (center_a[1] + center_b[1]) / 2.0,
    ]

    count = min(
        len(parent_a.vertices),
        len(parent_b.vertices),
    )

    vertices = []

    for i in range(count):

        if rng.random() < 0.5:
            source = parent_a.vertices[i]
            source_center = center_a
        else:
            source = parent_b.vertices[i]
            source_center = center_b

        vertices.append([
            child_center[0] + source[0] - source_center[0],
            child_center[1] + source[1] - source_center[1],
        ])

    return Obstacle(
        id=obstacle_id,
        shape="polygon",
        vertices=vertices,
        metadata={
            "evolutionary": True,
            "parents": [parent_a.id, parent_b.id],
        },
    )


def evolve_population(
    population: List[Obstacle],
    rng: random.Random,
    generations: int = 5,
) -> List[Obstacle]:
    """Evolution đơn giản để tạo irregular polygons."""

    current = list(population)

    for _ in range(generations):

        next_population = []

        for obstacle in current:
            child = mutate_polygon(
                obstacle,
                rng,
                mutation_strength=0.30,
            )

            if rng.random() < 0.5:
                child = concavity_mutation(
                    child,
                    rng,
                    strength=rng.uniform(0.3, 0.7),
                )

            next_population.append(child)

        current = next_population

    return current


def _centroid(vertices: List[Point]) -> Point:
    """Centroid gần đúng bằng trung bình vertex."""

    return [
        sum(v[0] for v in vertices) / len(vertices),
        sum(v[1] for v in vertices) / len(vertices),
    ]