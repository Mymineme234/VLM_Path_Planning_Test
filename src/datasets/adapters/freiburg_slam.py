# src/datasets/adapters/freiburg_slam.py

from __future__ import annotations

import shutil
import urllib.request
import zipfile

from pathlib import Path

import numpy as np

from ..base import BaseDataset
from ..registry import register_dataset
from ..schema import (
    Bounds,
    Environment,
    Pose,
    Robot,
    Scenario,
)


@register_dataset("freiburg_slam")
class FreiburgSLAMDataset(BaseDataset):
    """
    Adapter cho occupancy maps từ IR-MCL.

    Sequences:
        fr079
        intel
        mit
    """

    SEQUENCES = {
        "fr079",
        "intel",
        "mit",
    }

    HOST = "www.ipb.uni-bonn.de"

    ARCHIVE_PATH = (
        "/html/projects/"
        "kuang2023ral/"
        "2dslam.zip"
    )

    def __init__(
        self,
        name: str = "freiburg_slam",
        root: str | Path = (
            "data/external/freiburg_slam"
        ),
        sequence: str = "fr079",
        auto_download: bool = True,
    ):
        if sequence not in self.SEQUENCES:
            raise ValueError(
                f"Unknown sequence: {sequence}"
            )

        root = Path(root)

        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        super().__init__(
            name=name,
            root=str(root),
        )

        self.root_path = root
        self.sequence = sequence

        if auto_download:
            self.ensure_downloaded()

        self.sequence_dir = (
            self._find_sequence_dir()
        )

        self.grid_path = (
            self.sequence_dir
            / "occmap.npy"
        )

        if not self.grid_path.exists():
            raise FileNotFoundError(
                self.grid_path
            )

        self._grid = self._load_grid(
            self.grid_path
        )

    @classmethod
    def source_url(cls) -> str:
        return (
            f"https://{cls.HOST}"
            f"{cls.ARCHIVE_PATH}"
        )

    def ensure_downloaded(
        self,
    ) -> None:
        """Download IR-MCL converted maps."""

        try:
            self._find_sequence_dir()
            return

        except FileNotFoundError:
            pass

        archive_path = (
            self.root_path
            / "2dslam.zip"
        )

        if not archive_path.exists():

            request = (
                urllib.request.Request(
                    self.source_url(),

                    headers={
                        "User-Agent": (
                            "Mozilla/5.0"
                        )
                    },
                )
            )

            with urllib.request.urlopen(
                request
            ) as response:

                with archive_path.open(
                    "wb"
                ) as file:

                    shutil.copyfileobj(
                        response,
                        file,
                    )

        with zipfile.ZipFile(
            archive_path,
            "r",
        ) as archive:

            archive.extractall(
                self.root_path
            )

        archive_path.unlink(
            missing_ok=True
        )

    def _find_sequence_dir(
        self,
    ) -> Path:
        """Tìm sequence dù ZIP có folder ngoài."""

        direct = (
            self.root_path
            / self.sequence
        )

        if (
            direct
            / "occmap.npy"
        ).exists():
            return direct

        for candidate in (
            self.root_path.rglob(
                self.sequence
            )
        ):
            if (
                candidate.is_dir()
                and
                (
                    candidate
                    / "occmap.npy"
                ).exists()
            ):
                return candidate

        raise FileNotFoundError(
            f"Cannot find SLAM sequence "
            f"'{self.sequence}'."
        )

    @staticmethod
    def _load_grid(
        path: Path,
    ) -> np.ndarray:
        """Load occupancy grid."""

        grid = np.load(
            path
        )

        grid = np.squeeze(
            grid
        )

        if grid.ndim != 2:
            raise ValueError(
                "Expected 2D occupancy grid, "
                f"got shape {grid.shape}"
            )

        return grid

    def get_grid(
        self,
        copy: bool = True,
    ) -> np.ndarray:
        """Raw occupancy grid."""

        if copy:
            return self._grid.copy()

        return self._grid

    def __len__(self) -> int:
        # Một canonical map / sequence.
        return 1

    def get(
        self,
        index: int,
    ) -> Scenario:

        if index != 0:
            raise IndexError(index)

        height, width = (
            self._grid.shape
        )

        environment = Environment(
            id=(
                f"slam_"
                f"{self.sequence}"
            ),

            dimension=2,

            # Dataset demo dùng grid coordinates.
            bounds=Bounds(
                minimum=[
                    0.0,
                    0.0,
                ],

                maximum=[
                    float(width),
                    float(height),
                ],
            ),

            obstacles=[],

            metadata={
                "source": "freiburg_slam",

                "sequence": (
                    self.sequence
                ),

                "map_type": (
                    "occupancy_grid"
                ),

                "occupancy_grid_path": (
                    str(
                        self.grid_path
                    )
                ),

                "grid_shape": [
                    height,
                    width,
                ],

                # Chưa binary hóa để planner.
                "planning_ready": False,
            },
        )

        return Scenario(
            scenario_id=(
                f"slam_"
                f"{self.sequence}"
            ),

            environment=environment,

            # Start/goal sẽ sample sau khi
            # chuẩn hóa occupancy grid.
            start=Pose(
                position=[]
            ),

            goal=Pose(
                position=[]
            ),

            robot=Robot(),

            source_type="external",

            source_dataset=(
                "freiburg_slam"
            ),

            metadata={
                "planning_ready": False,
                "sequence": self.sequence,
            },
        )