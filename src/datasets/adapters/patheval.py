# src/datasets/adapters/patheval.py

from __future__ import annotations

import warnings
import hashlib
from pathlib import PurePosixPath

from pathlib import Path
from typing import Any, Dict, Optional

from ..base import BaseDataset
from ..registry import register_dataset
from ..schema import (
    Bounds,
    Environment,
    Pose,
    Robot,
    Scenario,
)


class PathEvalImageResolutionError(FileNotFoundError):
    """An image cannot be tied unambiguously to its dataset annotation.

    Subclass FileNotFoundError so the existing Phase-1 runner records
    IMAGE_UNAVAILABLE / missing_image, not API_ERROR (no VLM call was made).
    """


@register_dataset("patheval")
class PathEvalDataset(BaseDataset):
    """Adapter cho PathEval trên Hugging Face."""

    HF_REPO = "maghzal/PathEval"

    def __init__(
        self,
        name: str = "patheval",
        root: str | Path = "data/external/patheval",
        split: str = "test",
        subset: str = "2D",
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

        if subset not in ("2D", "3D"):
            raise ValueError(
                "subset must be '2D' or '3D'."
            )

        self.root_path = root
        self.split = split
        self.subset = subset

        # Cache danh sách file HF chỉ khi cần.
        self._repo_files: Optional[list[str]] = None

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Install PathEval dependency with:\n"
                "pip install datasets"
            ) from exc

        # Annotation/metadata.
        self.data = load_dataset(
            self.HF_REPO,
            subset,
            split=split,
            cache_dir=str(
                root / ".hf_cache"
            ),
        )

    def __len__(self) -> int:
        return len(self.data)

    def get(
        self,
        index: int,
    ) -> Scenario:
        """Canonical wrapper cho PathEval."""

        return self._convert_row(
            self.data[index]
        )

    def raw(
        self,
        index: int,
    ) -> Dict[str, Any]:
        """Lấy raw annotation."""

        return dict(
            self.data[index]
        )

    def get_evaluation_record(self, index: int) -> Dict[str, Any]:
        """Split publicly shown input from SECRET grading reference.

        NEVER serialize `reference` into an image-only VLM prompt. This helper
        does not fetch images: call get_image() only when an image is required.
        """
        row = self.data[index]
        return {
            "prompt_input": {
                "sample_id": str(row["id"]),
                "scenario": row["scenario"],
                "image_path": row["image"],
                "subset": self.subset,
            },
            "reference": {
                "ground_truth": row["ground truth"],
                "path_1_descriptors": dict(row["path 1 descriptors"]),
                "path_2_descriptors": dict(row["path 2 descriptors"]),
            },
        }

    @staticmethod
    def _repo_path(value: str) -> str:
        """HF repository paths use forward slashes (even on Windows)."""
        path = str(value).replace("\\", "/").strip().lstrip("/")
        # Reject traversal/invalid annotation paths rather than searching remotely.
        if not path or any(part in ("", ".", "..") for part in path.split("/")):
            raise PathEvalImageResolutionError("Invalid PathEval image path")
        return path

    @classmethod
    def _rank_candidates(cls, annotation: str, available: list[str], split: str) -> list[str]:
        """Prefer exact or longest path-suffix match; never guess on ties.

        Allows a repository to move files into e.g. `images/combined_images/2/`
        while preserving their relative path from dataset annotations.
        """
        target = cls._repo_path(annotation)
        base = PurePosixPath(target).name
        items = sorted(set(p for p in available if PurePosixPath(str(p)).name == base))
        if target in items:
            return [target]
        if not items:
            return []
        target_parts = target.split("/")
        scores = []
        for item in items:
            parts = cls._repo_path(item).split("/")
            count = 0
            for a, b in zip(reversed(target_parts), reversed(parts)):
                if a != b:
                    break
                count += 1
            scores.append((count, item))
        best = max(x[0] for x in scores)
        # A unique basename alone is insufficient to verify the annotated asset.
        if best < min(2, len(target_parts)):
            return []
        best_items = [item for score, item in scores if score == best]
        # A basename alone is not a reliable match when duplicate names exist.
        if len(best_items) > 1 and best >= 2:
            # Use an explicit split directory only when it breaks a path-suffix tie.
            split_items = [p for p in best_items if split in PurePosixPath(p).parts]
            if len(split_items) == 1:
                return split_items
        return sorted(best_items)

    def get_image(self, index: int, strict: bool = False):
        """Fetch the asset corresponding to its PathEval annotation safely.

        Resolution: exact path -> longest matching relative suffix -> split folder
        -> content-hash equality for duplicate candidates. Non-identical ties
        remain IMAGE_UNAVAILABLE, never an arbitrary `matches[0]` choice.
        """
        row = self.data[index]
        annotated_path = self._repo_path(row["image"])
        try:
            from huggingface_hub import HfApi, hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Install dependencies with: pip install huggingface_hub pillow"
            ) from exc

        def download(relative_path: str):
            return Path(hf_hub_download(
                repo_id=self.HF_REPO,
                repo_type="dataset",
                filename=relative_path,
                local_dir=str(self.root_path),
            ))

        def decode(path: Path):
            with Image.open(path) as img:
                img.load()
                return img.convert("RGB")

        try:
            return decode(download(annotated_path))
        except EntryNotFoundError:
            pass
        except Exception as exc:
            # Do not treat auth/connectivity failures as evidence the path moved.
            raise PathEvalImageResolutionError(
                f"Cannot fetch annotated PathEval image {annotated_path!r} "
                f"({type(exc).__name__})"
            ) from exc

        if self._repo_files is None:
            try:
                self._repo_files = list(HfApi().list_repo_files(
                    repo_id=self.HF_REPO, repo_type="dataset"))
            except Exception as exc:
                raise PathEvalImageResolutionError(
                    f"Cannot retrieve PathEval image index ({type(exc).__name__})"
                ) from exc

        candidates = self._rank_candidates(annotated_path, self._repo_files, self.split)
        if not candidates:
            message = f"PathEval image not found: {annotated_path!r}"
            if strict:
                raise PathEvalImageResolutionError(message)
            warnings.warn(message)
            return None

        if len(candidates) == 1:
            try:
                return decode(download(candidates[0]))
            except Exception as exc:
                raise PathEvalImageResolutionError(
                    f"Cannot load resolved PathEval image {candidates[0]!r} "
                    f"({type(exc).__name__})"
                ) from exc

        # Multiple path-compatible copies: safe to pick any only if bytes identical.
        # Cap network fan-out; never download dozens of ambiguously named assets.
        if len(candidates) <= 8:
            try:
                files = [download(name) for name in candidates]
                hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]
                if len(set(hashes)) == 1:
                    return decode(files[0])
            except Exception as exc:
                raise PathEvalImageResolutionError(
                    f"Cannot verify duplicate PathEval images ({type(exc).__name__})"
                ) from exc
        message = (
            f"Ambiguous PathEval image {annotated_path!r}: "
            f"{len(candidates)} non-identical or unverifiable candidates "
            f"({', '.join(candidates[:4])}). "
            "Resolve against the dataset's original split and asset metadata."
        )
        if strict:
            raise PathEvalImageResolutionError(message)
        warnings.warn(message)
        return None

    def _convert_row(
        self,
        row: Dict[str, Any],
    ) -> Scenario:
        """Không bịa geometry không có trong dataset."""

        sample_id = str(
            row["id"]
        )

        environment = Environment(
            id=(
                f"patheval_env_"
                f"{sample_id}"
            ),

            dimension=2,

            bounds=Bounds(
                minimum=[
                    0.0,
                    0.0,
                ],

                maximum=[
                    0.0,
                    0.0,
                ],
            ),

            obstacles=[],

            metadata={
                "source": "patheval",

                "representation": (
                    self.subset
                ),

                "geometry_available": False,
                "planning_ready": False,
            },
        )

        return Scenario(
            scenario_id=(
                f"patheval_"
                f"{self.subset}_"
                f"{sample_id}"
            ),

            environment=environment,

            start=Pose(
                position=[]
            ),

            goal=Pose(
                position=[]
            ),

            robot=Robot(),

            source_type="external",
            source_dataset="patheval",

            metadata={
                "planning_ready": False,

                "representation": (
                    self.subset
                ),

                "scenario_text": (
                    row["scenario"]
                ),

                "ground_truth": (
                    row["ground truth"]
                ),

                "path_1_descriptors": dict(
                    row[
                        "path 1 descriptors"
                    ]
                ),

                "path_2_descriptors": dict(
                    row[
                        "path 2 descriptors"
                    ]
                ),

                "image_path": (
                    row["image"]
                ),
            },
        )