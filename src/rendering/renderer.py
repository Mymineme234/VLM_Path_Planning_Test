# src/rendering/renderer.py

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes
from matplotlib.patches import (
    Circle,
    Polygon,
)

from ..datasets.schema import (
    Environment,
    Obstacle,
    Scenario,
)


class MapRenderer:
    """2D canonical map renderer."""

    def __init__(
        self,
        show_axes: bool = True,
        equal_aspect: bool = True,
    ):
        self.show_axes = show_axes
        self.equal_aspect = equal_aspect

    def render(
        self,
        scenario: Scenario,
        ax: Optional[Axes] = None,
        title: Optional[str] = None,
        show_start_goal: bool = True,
    ) -> Axes:

        if (
            scenario.environment.dimension
            != 2
        ):
            raise NotImplementedError(
                "Renderer supports 2D only."
            )

        if ax is None:
            _, ax = plt.subplots(
                figsize=(7, 7)
            )

        self._draw_environment(
            scenario.environment,
            ax,
        )

        if show_start_goal:
            self._draw_start_goal(
                scenario,
                ax,
            )

        if title is not None:
            ax.set_title(
                title
            )

        self._configure_axes(
            scenario.environment,
            ax,
        )

        return ax

    def _draw_environment(
        self,
        environment: Environment,
        ax: Axes,
    ) -> None:

        if (
            environment.metadata.get(
                "map_type"
            )
            == "occupancy_grid"
        ):
            self._draw_occupancy_grid(
                environment,
                ax,
            )

            return

        for obstacle in (
            environment.obstacles
        ):
            self._draw_obstacle(
                obstacle,
                ax,
            )

    def _draw_occupancy_grid(
        self,
        environment: Environment,
        ax: Axes,
    ) -> None:
        """Render .npy occupancy map."""

        grid_path = (
            environment.metadata.get(
                "occupancy_grid_path"
            )
        )

        if grid_path is None:
            return

        grid = np.load(
            Path(grid_path)
        )

        grid = np.squeeze(
            grid
        )

        minimum = (
            environment.bounds.minimum
        )

        maximum = (
            environment.bounds.maximum
        )

        ax.imshow(
            grid,

            origin="lower",

            extent=[
                minimum[0],
                maximum[0],
                minimum[1],
                maximum[1],
            ],

            interpolation="nearest",
            aspect="equal",
        )

    def _draw_obstacle(
        self,
        obstacle: Obstacle,
        ax: Axes,
    ) -> None:

        if obstacle.shape == "circle":

            if (
                obstacle.center is None
                or obstacle.radius is None
            ):
                return

            patch = Circle(
                obstacle.center,
                obstacle.radius,
                alpha=0.75,
            )

            ax.add_patch(
                patch
            )

            return

        if obstacle.vertices:

            patch = Polygon(
                obstacle.vertices,
                closed=True,
                alpha=0.75,
            )

            ax.add_patch(
                patch
            )

    def _draw_start_goal(
        self,
        scenario: Scenario,
        ax: Axes,
    ) -> None:

        start = (
            scenario.start.position
        )

        goal = (
            scenario.goal.position
        )

        if len(start) >= 2:

            ax.scatter(
                start[0],
                start[1],
                marker="o",
                s=80,
                zorder=10,
                label="Start",
            )

            ax.annotate(
                "S",
                (
                    start[0],
                    start[1],
                ),

                xytext=(6, 6),

                textcoords=(
                    "offset points"
                ),
            )

            self._draw_footprint(
                scenario,
                start,
                ax,
            )

        if len(goal) >= 2:

            ax.scatter(
                goal[0],
                goal[1],
                marker="*",
                s=130,
                zorder=10,
                label="Goal",
            )

            ax.annotate(
                "G",
                (
                    goal[0],
                    goal[1],
                ),

                xytext=(6, 6),

                textcoords=(
                    "offset points"
                ),
            )

    def _draw_footprint(
        self,
        scenario: Scenario,
        position,
        ax: Axes,
    ) -> None:
        """Vẽ footprint đơn giản ở start."""

        robot = scenario.robot

        if (
            robot.type == "circle"
            and robot.radius > 0
        ):
            patch = Circle(
                position,
                robot.radius,
                fill=False,
                linewidth=1.2,
                alpha=0.7,
            )

            ax.add_patch(
                patch
            )

    def _configure_axes(
        self,
        environment: Environment,
        ax: Axes,
    ) -> None:

        minimum = (
            environment.bounds.minimum
        )

        maximum = (
            environment.bounds.maximum
        )

        ax.set_xlim(
            minimum[0],
            maximum[0],
        )

        ax.set_ylim(
            minimum[1],
            maximum[1],
        )

        if self.equal_aspect:
            ax.set_aspect(
                "equal",
                adjustable="box",
            )

        if not self.show_axes:
            ax.axis("off")

        else:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")

            ax.grid(
                alpha=0.15
            )