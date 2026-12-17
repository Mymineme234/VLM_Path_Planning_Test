# src/datasets/validation/geometry.py

from __future__ import annotations

import math
from typing import List

from ..schema import Bounds, Obstacle, Point


def distance(
    a: Point,
    b: Point,
) -> float:
    """Euclidean distance."""

    return math.sqrt(
        sum(
            (x - y) ** 2
            for x, y in zip(a, b)
        )
    )


def point_in_bounds(
    point: Point,
    bounds: Bounds,
) -> bool:
    """Point nằm trong map."""

    return all(
        low <= value <= high
        for value, low, high
        in zip(
            point,
            bounds.minimum,
            bounds.maximum,
        )
    )


def point_in_bounds_with_margin(
    point: Point,
    bounds: Bounds,
    margin: float,
) -> bool:
    """Bounds check có tính footprint."""

    return all(
        low + margin <= value <= high - margin
        for value, low, high
        in zip(
            point,
            bounds.minimum,
            bounds.maximum,
        )
    )


def point_in_polygon(
    point: Point,
    vertices: List[Point],
) -> bool:
    """Ray-casting polygon test."""

    if len(vertices) < 3:
        return False

    x, y = point

    inside = False

    j = len(vertices) - 1

    for i in range(len(vertices)):

        xi, yi = vertices[i]
        xj, yj = vertices[j]

        intersects = (
            (yi > y) != (yj > y)
            and
            x
            <
            (xj - xi)
            * (y - yi)
            / ((yj - yi) + 1e-12)
            + xi
        )

        if intersects:
            inside = not inside

        j = i

    return inside


def distance_point_to_segment(
    point: Point,
    a: Point,
    b: Point,
) -> float:
    """Khoảng cách point -> line segment."""

    px, py = point
    ax, ay = a
    bx, by = b

    dx = bx - ax
    dy = by - ay

    length_sq = dx * dx + dy * dy

    if length_sq == 0:
        return math.hypot(
            px - ax,
            py - ay,
        )

    t = (
        (px - ax) * dx
        + (py - ay) * dy
    ) / length_sq

    t = max(
        0.0,
        min(1.0, t),
    )

    closest_x = ax + t * dx
    closest_y = ay + t * dy

    return math.hypot(
        px - closest_x,
        py - closest_y,
    )


def point_in_obstacle(
    point: Point,
    obstacle: Obstacle,
) -> bool:
    """Point collision."""

    if obstacle.shape == "circle":

        if (
            obstacle.center is None
            or obstacle.radius is None
        ):
            return False

        return (
            distance(
                point,
                obstacle.center,
            )
            <= obstacle.radius
        )

    if obstacle.vertices:
        return point_in_polygon(
            point,
            obstacle.vertices,
        )

    return False


def clearance_to_obstacle(
    point: Point,
    obstacle: Obstacle,
) -> float:
    """Khoảng cách point đến obstacle."""

    if obstacle.shape == "circle":

        if (
            obstacle.center is None
            or obstacle.radius is None
        ):
            return math.inf

        return max(
            0.0,
            distance(
                point,
                obstacle.center,
            )
            - obstacle.radius,
        )

    vertices = obstacle.vertices

    if not vertices:
        return math.inf

    if point_in_polygon(
        point,
        vertices,
    ):
        return 0.0

    minimum = math.inf

    for i in range(len(vertices)):

        a = vertices[i]

        b = vertices[
            (i + 1) % len(vertices)
        ]

        minimum = min(
            minimum,
            distance_point_to_segment(
                point,
                a,
                b,
            ),
        )

    return minimum


def point_has_clearance(
    point: Point,
    obstacles: List[Obstacle],
    clearance: float,
) -> bool:
    """Point đủ xa mọi obstacle."""

    # Distances are zero BOTH inside an obstacle and on its boundary.
    # A non-strict comparison accepted collisions for point robots (radius=0).
    # Match the conservative collision rule used by CollisionWorld.free().
    return all(
        clearance_to_obstacle(point, obstacle) > clearance + 1e-9
        for obstacle in obstacles
    )


def obstacle_in_bounds(
    obstacle: Obstacle,
    bounds: Bounds,
) -> bool:
    """Obstacle nằm hoàn toàn trong map."""

    if obstacle.shape == "circle":

        if (
            obstacle.center is None
            or obstacle.radius is None
        ):
            return False

        x, y = obstacle.center
        r = obstacle.radius

        if not math.isfinite(r) or r < 0 or not all(math.isfinite(v) for v in (x, y)):
            return False

        return (
            bounds.minimum[0] <= x - r
            and x + r <= bounds.maximum[0]
            and bounds.minimum[1] <= y - r
            and y + r <= bounds.maximum[1]
        )

    # Empty or degenerate polygons cannot represent valid obstacles.
    if len(obstacle.vertices) < 3:
        return False
    return all(
        len(vertex) == len(bounds.minimum)
        and all(math.isfinite(v) for v in vertex)
        and point_in_bounds(vertex, bounds)
        for vertex in obstacle.vertices
    )


def bounding_box(
    obstacle: Obstacle,
):
    """Axis-aligned bounding box."""

    if obstacle.shape == "circle":

        if (
            obstacle.center is None
            or obstacle.radius is None
        ):
            raise ValueError(
                f"Invalid circle: {obstacle.id}"
            )

        x, y = obstacle.center
        r = obstacle.radius

        return (
            x - r,
            y - r,
            x + r,
            y + r,
        )

    if not obstacle.vertices:
        raise ValueError(
            f"Obstacle has no geometry: "
            f"{obstacle.id}"
        )

    xs = [
        p[0]
        for p in obstacle.vertices
    ]

    ys = [
        p[1]
        for p in obstacle.vertices
    ]

    return (
        min(xs),
        min(ys),
        max(xs),
        max(ys),
    )


def bounding_boxes_overlap(
    a: Obstacle,
    b: Obstacle,
    spacing: float = 0.0,
) -> bool:
    """Broad-phase overlap test."""

    ax1, ay1, ax2, ay2 = bounding_box(a)
    bx1, by1, bx2, by2 = bounding_box(b)

    return not (
        ax2 + spacing < bx1
        or bx2 + spacing < ax1
        or ay2 + spacing < by1
        or by2 + spacing < ay1
    )


def obstacle_overlaps_any(
    obstacle: Obstacle,
    others: List[Obstacle],
    spacing: float = 0.0,
) -> bool:
    """AABB overlap với obstacle hiện có."""

    return any(
        bounding_boxes_overlap(
            obstacle,
            other,
            spacing,
        )
        for other in others
    )