# src/visualization/map_viewer.py

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt

from ..datasets.schema import Scenario
from ..rendering.renderer import MapRenderer


class MapViewer:
    """Utility hiển thị và lưu generated maps."""

    def __init__(
        self,
        figsize=(7, 7),
    ):
        self.figsize = figsize

        self.renderer = MapRenderer(
            show_axes=True,
            equal_aspect=True,
        )

    def show(
        self,
        scenario: Scenario,
        title: Optional[str] = None,
    ) -> None:
        """Hiển thị một scenario."""

        fig, ax = plt.subplots(
            figsize=self.figsize
        )

        self.renderer.render(
            scenario,
            ax=ax,
            title=title or scenario.scenario_id,
        )

        fig.tight_layout()
        plt.show()

    def save(
        self,
        scenario: Scenario,
        output_path: str | Path,
        title: Optional[str] = None,
        dpi: int = 160,
    ) -> None:
        """Render và lưu một scenario."""

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, ax = plt.subplots(
            figsize=self.figsize
        )

        self.renderer.render(
            scenario,
            ax=ax,
            title=title or scenario.scenario_id,
        )

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
        )

        plt.close(fig)

    def compare(
        self,
        scenarios: List[Scenario],
        titles: Optional[List[str]] = None,
        columns: int = 2,
        figure_title: Optional[str] = None,
        output_path: Optional[str | Path] = None,
        dpi: int = 160,
    ) -> None:
        """Hiển thị nhiều scenario trong cùng figure."""

        if not scenarios:
            raise ValueError(
                "scenarios cannot be empty."
            )

        rows = math.ceil(
            len(scenarios) / columns
        )

        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(
                self.figsize[0] * columns,
                self.figsize[1] * rows,
            ),
            squeeze=False,
        )

        flat_axes = axes.flatten()

        for index, scenario in enumerate(scenarios):

            if titles is not None:
                title = titles[index]
            else:
                title = scenario.scenario_id

            self.renderer.render(
                scenario,
                ax=flat_axes[index],
                title=title,
            )

        # Tắt subplot thừa.
        for index in range(
            len(scenarios),
            len(flat_axes),
        ):
            flat_axes[index].axis("off")

        if figure_title:
            fig.suptitle(
                figure_title,
                fontsize=16,
            )

        fig.tight_layout()

        if output_path is not None:
            output_path = Path(output_path)

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            fig.savefig(
                output_path,
                dpi=dpi,
                bbox_inches="tight",
            )

        plt.show()