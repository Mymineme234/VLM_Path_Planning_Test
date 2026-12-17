# src/datasets/adapters/movingai.py

from __future__ import annotations

import math
import re
import shutil
import urllib.request
import zipfile

from dataclasses import dataclass
from pathlib import Path
from typing import List

from ..base import BaseDataset
from ..generators.primitives import rectangle
from ..registry import register_dataset
from ..schema import (
    Bounds,
    Environment,
    Pose,
    ReferencePath,
    Robot,
    Scenario,
)


@dataclass
class MovingAIScenarioRecord:
    """Một problem trong MovingAI .scen."""

    bucket: int
    map_name: str

    map_width: int
    map_height: int

    start_x: int
    start_y: int

    goal_x: int
    goal_y: int

    optimal_length: float


@register_dataset("movingai")
class MovingAIDataset(BaseDataset):
    """Adapter cho MovingAI MAPF maps/scenarios."""

    # Ground-robot occupancy interpretation. W (water) is NOT ordinary
    # traversable land: the official format has a restricted transition rule.
    # Until terrain-aware graph edges are implemented, conservatively block it.
    PASSABLE = frozenset({".", "G", "S"})
    BLOCKED = frozenset({"@", "O", "T", "W"})

    BASE_URL = (
        "https://www.movingai.com/"
        "benchmarks/mapf"
    )

    def __init__(
        self,
        name: str = "movingai",
        root: str | Path = (
            "data/external/movingai"
        ),
        map_file: str = (
            "maze-32-32-2.map"
        ),
        scenario_file: str = (
            "maze-32-32-2-random-1.scen"
        ),
        auto_download: bool = True,
    ):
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

        self.map_file = map_file
        self.requested_scenario_file = (
            scenario_file
        )

        self.map_path = (
            root / map_file
        )

        if auto_download:
            self.ensure_downloaded()

        # Resolve scenario thật sau extract.
        self.scenario_path = (
            self._resolve_scenario_path()
        )

        if not self.map_path.exists():
            raise FileNotFoundError(
                self.map_path
            )

        if not self.scenario_path.exists():
            raise FileNotFoundError(
                self.scenario_path
            )

        self.environment = (
            self._load_map(
                self.map_path
            )
        )

        self.records = (
            self._load_scenarios(
                self.scenario_path
            )
        )
        self._validate_scenario_records()

    def _validate_scenario_records(self) -> None:
        """Reject mislabeled/out-of-range scenario rows, not silently measure them.

        This adapter handles ONE map at a time. The standard .scen format allows
        multi-map scenario files, so mixing maps here must fail explicitly.
        """
        width = int(self.environment.metadata["width"])
        height = int(self.environment.metadata["height"])
        for idx, record in enumerate(self.records):
            if Path(record.map_name.replace("\\", "/")).name != self.map_path.name:
                raise ValueError(
                    f"Scenario row {idx} references map {record.map_name!r}, "
                    f"expected {self.map_path.name!r}"
                )
            if (record.map_width, record.map_height) != (width, height):
                raise ValueError(f"Scenario row {idx} has incompatible map dimensions")
            if not all((0 <= x < width and 0 <= y < height)
                       for x, y in ((record.start_x, record.start_y),
                                    (record.goal_x, record.goal_y))):
                raise ValueError(f"Scenario row {idx} has out-of-bounds start/goal")
            if not all(self._terrain[y][x] in self.PASSABLE
                       for x, y in ((record.start_x, record.start_y),
                                    (record.goal_x, record.goal_y))):
                raise ValueError(f"Scenario row {idx} has blocked start/goal")
            if not math.isfinite(record.optimal_length) or record.optimal_length < 0:
                raise ValueError(f"Scenario row {idx} has invalid reference length")

    def __len__(self) -> int:
        return len(self.records)

    # ==========================================================
    # DOWNLOAD
    # ==========================================================

    def ensure_downloaded(
        self,
    ) -> None:
        """Đảm bảo map và scenario set tồn tại."""

        # ------------------------------------------------------
        # Map
        # ------------------------------------------------------

        if not self.map_path.exists():

            archive_name = (
                f"{self.map_file}.zip"
            )

            self._download_and_extract(
                archive_name
            )

            self._move_if_nested(
                self.map_file
            )

        # ------------------------------------------------------
        # Scenario
        # ------------------------------------------------------

        existing = (
            self._find_scenario_candidates()
        )

        # Only an existing matching scenario satisfies an explicitly numbered
        # request. Otherwise, fetch its official archive instead of silently
        # accepting a different scenario set already present on disk.
        requested_name = Path(self.requested_scenario_file).name
        numbered = re.search(r"-\d+\.scen$", requested_name)
        if (any(p.name == requested_name for p in existing)
            or (existing and numbered is None)):
            return

        scenario_kind = (
            self._scenario_kind()
        )

        archive_name = (
            f"{self.map_file}"
            f"-scen-{scenario_kind}.zip"
        )

        self._download_and_extract(
            archive_name
        )

    def _scenario_kind(
        self,
    ) -> str:
        """random hoặc even."""

        name = (
            self.requested_scenario_file
        )

        if "-random" in name:
            return "random"

        if "-even" in name:
            return "even"

        raise ValueError(
            "MovingAI scenario name must "
            "contain '-random' or '-even'."
        )

    def _download_and_extract(
        self,
        archive_name: str,
    ) -> None:
        """Download ZIP chính thức rồi extract."""

        archive_path = (
            self.root_path
            / archive_name
        )

        url = (
            f"{self.BASE_URL}/"
            f"{archive_name}"
        )

        print(
            f"Downloading MovingAI: {url}"
        )

        request = (
            urllib.request.Request(
                url,

                headers={
                    "User-Agent": (
                        "Mozilla/5.0"
                    )
                },
            )
        )

        try:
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

        except Exception as exc:
            raise RuntimeError(
                "Failed to download "
                f"MovingAI archive:\n{url}"
            ) from exc

        try:
            with zipfile.ZipFile(
                archive_path,
                "r",
            ) as archive:

                archive.extractall(
                    self.root_path
                )

        finally:
            archive_path.unlink(
                missing_ok=True
            )

    def _move_if_nested(
        self,
        filename: str,
    ) -> None:
        """Nếu ZIP tạo subfolder, move file ra root."""

        target = (
            self.root_path
            / filename
        )

        if target.exists():
            return

        matches = [
            path
            for path
            in self.root_path.rglob(
                filename
            )
            if path.is_file()
        ]

        if not matches:
            return

        shutil.move(
            str(matches[0]),
            str(target),
        )

    # ==========================================================
    # SCENARIO RESOLUTION
    # ==========================================================

    def _find_scenario_candidates(
        self,
    ) -> List[Path]:
        """Tìm các scenario sets của map."""

        map_stem = Path(
            self.map_file
        ).stem

        kind = self._scenario_kind()

        pattern = (
            f"{map_stem}-"
            f"{kind}-*.scen"
        )

        candidates = list(
            self.root_path.rglob(
                pattern
            )
        )

        # Một số archive có thể chứa
        # đúng tên không đánh số.
        legacy = (
            self.root_path
            / self.requested_scenario_file
        )

        if legacy.exists():
            candidates.append(
                legacy
            )

        return sorted(
            set(candidates),
            key=self._scenario_sort_key,
        )

    @staticmethod
    def _scenario_sort_key(
        path: Path,
    ):
        """Sort -1, -2, ..., -25 đúng số."""

        match = re.search(
            r"-(\d+)\.scen$",
            path.name,
        )

        if match:
            return int(
                match.group(1)
            )

        return 0

    def _resolve_scenario_path(
        self,
    ) -> Path:
        """Resolve requested set hoặc set đầu tiên."""

        requested = (
            self.root_path
            / self.requested_scenario_file
        )

        if requested.exists():
            return requested

        candidates = (
            self._find_scenario_candidates()
        )

        if not candidates:
            raise FileNotFoundError(
                "No MovingAI scenario files "
                f"found for {self.map_file}"
            )

        # Resolve the specifically requested scenario set. Never substitute
        # random-1 for an absent random-3 (or a wrong scenario family).
        wanted = Path(self.requested_scenario_file).name
        for candidate in candidates:
            if candidate.name == wanted:
                return candidate

        if re.search(r"-\d+\.scen$", wanted):
            raise FileNotFoundError(
                f"Requested MovingAI scenario {wanted!r} not found for "
                f"{self.map_file!r}; available: {[p.name for p in candidates]}"
            )

        # Legacy unnumbered "...-random.scen"/"...-even.scen":
        # retain the established fallback to the first numbered set.
        return candidates[0]

    # ==========================================================
    # DATASET
    # ==========================================================

    def get(
        self,
        index: int,
    ) -> Scenario:

        record = self.records[index]

        start = [
            record.start_x + 0.5,
            record.start_y + 0.5,
        ]

        goal = [
            record.goal_x + 0.5,
            record.goal_y + 0.5,
        ]

        return Scenario(
            scenario_id=(
                f"movingai_"
                f"{self.map_path.stem}_"
                f"{index:05d}"
            ),

            environment=self.environment,

            start=Pose(
                position=start
            ),

            goal=Pose(
                position=goal
            ),

            robot=Robot(
                type="point"
            ),

            source_type="external",
            source_dataset="movingai",

            reference=ReferencePath(
                planner=(
                    "movingai_reference"
                ),

                points=[],

                optimality="optimal",

                metrics={
                    "length": (
                        record.optimal_length
                    )
                },
            ),

            metadata={
                "bucket": (
                    record.bucket
                ),

                "map_name": (
                    record.map_name
                ),

                "scenario_file": (
                    self.scenario_path.name
                ),

                "grid_start": [
                    record.start_x,
                    record.start_y,
                ],

                "grid_goal": [
                    record.goal_x,
                    record.goal_y,
                ],

                "optimal_length": (
                    record.optimal_length
                ),

                "unit": "grid_cell",
                "reference_cost_model": "movingai_8connected_octile_no_corner_cutting",
                "reference_compatible": self.environment.metadata["reference_compatible"],
                "reference_for_point_robot_only": True,
            },
        )

    # ==========================================================
    # MAP PARSER
    # ==========================================================

    def _load_map(
        self,
        path: Path,
    ) -> Environment:

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            map_type = (
                file.readline()
                .strip()
            )

            height_line = (
                file.readline()
                .strip()
            )

            width_line = (
                file.readline()
                .strip()
            )

            marker = (
                file.readline()
                .strip()
            )

            if marker != "map":
                raise ValueError(
                    f"Invalid MovingAI map: "
                    f"{path}"
                )

            height = int(
                height_line.split()[1]
            )

            width = int(
                width_line.split()[1]
            )

            grid = [
                file.readline()
                .rstrip("\n")
                for _ in range(
                    height
                )
            ]

        if height <= 0 or width <= 0:
            raise ValueError("Map height and width must be positive")
        if not map_type.lower().startswith("type octile"):
            raise ValueError(f"Unsupported MovingAI map header: {map_type!r}")

        if any(
            len(row) != width
            for row in grid
        ):
            raise ValueError(
                "Map dimensions do not "
                "match header."
            )

        symbols = set("".join(grid))
        unknown = symbols - (self.PASSABLE | self.BLOCKED)
        if unknown:
            raise ValueError(f"Unknown MovingAI terrain symbols: {sorted(unknown)}")
        self._terrain = grid  # used for start/goal validation
        has_water = "W" in symbols

        obstacles = []

        obstacle_id = 0

        for y, row in enumerate(
            grid
        ):

            for x, cell in enumerate(
                row
            ):

                if cell not in self.BLOCKED:
                    continue

                obstacle = rectangle(
                    obstacle_id=(
                        f"cell_"
                        f"{obstacle_id:06d}"
                    ),

                    center=[
                        x + 0.5,
                        y + 0.5,
                    ],

                    width=1.0,
                    height=1.0,
                )

                obstacle.metadata.update(
                    {
                        "grid_x": x,
                        "grid_y": y,
                        "terrain": cell,
                    }
                )

                obstacles.append(
                    obstacle
                )

                obstacle_id += 1

        return Environment(
            id=(
                f"movingai_"
                f"{path.stem}"
            ),

            dimension=2,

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

            obstacles=obstacles,

            metadata={
                "source": "movingai",

                "map_file": path.name,

                "map_type": map_type,

                "width": width,
                "height": height,

                "coordinate_origin": (
                    "upper_left"
                ),

                "planning_ready": True,

                "unit": "grid_cell",
                "terrain_policy": "ground_robot_block_W_until_transition_model_supported",
                "reference_compatible": not has_water,
                "map_has_water": has_water,
            },
        )

    # ==========================================================
    # SCENARIO PARSER
    # ==========================================================

    def _load_scenarios(
        self,
        path: Path,
    ) -> List[
        MovingAIScenarioRecord
    ]:

        records = []

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            first_line = (
                file.readline()
                .strip()
            )

            if not first_line.startswith(
                "version"
            ):
                raise ValueError(
                    f"Invalid scenario file: "
                    f"{path}"
                )

            for line in file:

                line = line.strip()

                if not line:
                    continue

                fields = (
                    line.split()
                )

                if len(fields) != 9:
                    raise ValueError(
                        "Invalid MovingAI "
                        f"scenario row: {line}"
                    )

                records.append(
                    MovingAIScenarioRecord(
                        bucket=int(
                            fields[0]
                        ),

                        map_name=(
                            fields[1]
                        ),

                        map_width=int(
                            fields[2]
                        ),

                        map_height=int(
                            fields[3]
                        ),

                        start_x=int(
                            fields[4]
                        ),

                        start_y=int(
                            fields[5]
                        ),

                        goal_x=int(
                            fields[6]
                        ),

                        goal_y=int(
                            fields[7]
                        ),

                        optimal_length=float(
                            fields[8]
                        ),
                    )
                )

        return records