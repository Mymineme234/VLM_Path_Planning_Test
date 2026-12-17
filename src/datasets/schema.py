# src/datasets/schema.py

from __future__ import annotations

import math

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


# [x, y] hoặc [x, y, z].
Point = List[float]


@dataclass
class Bounds:
    """Giới hạn planning space."""

    minimum: Point
    maximum: Point


@dataclass
class Pose:
    """Pose của robot."""

    position: Point

    # Radian. None nếu orientation chưa được yêu cầu.
    yaw: Optional[float] = None


@dataclass
class Robot:
    """Geometry + kinematics + perception của robot."""

    name: str = "robot"

    # point | circle | rectangle
    type: str = "point"

    radius: float = 0.0

    width: float = 0.0
    length: float = 0.0

    allow_forward: bool = True
    allow_reverse: bool = False

    max_forward_speed: float = 1.0
    max_reverse_speed: float = 0.0

    max_angular_speed: float = math.pi / 2.0
    min_turning_radius: float = 0.0

    perception_mode: str = "full_map"
    perception_range: Optional[float] = None
    field_of_view: float = 2.0 * math.pi

    metadata: Dict[str, Any] = field(default_factory=dict)

    def collision_radius(self) -> float:
        """
        Radius bảo thủ dùng cho validation.

        Rectangle dùng đường tròn ngoại tiếp.
        Collision chính xác theo yaw sẽ làm ở SE(2) planner.
        """

        if self.type == "point":
            return 0.0

        if self.type == "circle":
            return max(0.0, self.radius)

        if self.type == "rectangle":
            return 0.5 * math.hypot(
                self.width,
                self.length,
            )

        raise ValueError(
            f"Unsupported robot footprint: {self.type}"
        )


def robot_from_config(config: Dict[str, Any]) -> Robot:
    """Convert robot.yaml thành Robot."""

    cfg = config.get("robot", config)

    footprint = cfg.get("footprint", {})
    kinematics = cfg.get("kinematics", {})
    perception = cfg.get("perception", {})

    perception_range = perception.get("range")

    if perception_range is not None:
        perception_range = float(perception_range)

    return Robot(
        name=cfg.get(
            "name",
            "robot",
        ),

        type=footprint.get(
            "shape",
            "point",
        ),

        radius=float(
            footprint.get("radius", 0.0)
        ),

        width=float(
            footprint.get("width", 0.0)
        ),

        length=float(
            footprint.get("length", 0.0)
        ),

        allow_forward=bool(
            kinematics.get(
                "allow_forward",
                True,
            )
        ),

        allow_reverse=bool(
            kinematics.get(
                "allow_reverse",
                False,
            )
        ),

        max_forward_speed=float(
            kinematics.get(
                "max_forward_speed",
                1.0,
            )
        ),

        max_reverse_speed=float(
            kinematics.get(
                "max_reverse_speed",
                0.0,
            )
        ),

        max_angular_speed=math.radians(
            float(
                kinematics.get(
                    "max_angular_speed_deg",
                    90.0,
                )
            )
        ),

        min_turning_radius=float(
            kinematics.get(
                "min_turning_radius",
                0.0,
            )
        ),

        perception_mode=perception.get(
            "mode",
            "full_map",
        ),

        perception_range=perception_range,

        field_of_view=math.radians(
            float(
                perception.get(
                    "field_of_view_deg",
                    360.0,
                )
            )
        ),

        metadata={
            "goal": cfg.get("goal", {}),
            "energy": cfg.get("energy", {}),
            "kinematic_model": kinematics.get(
                "model",
                "unknown",
            ),
        },
    )


@dataclass
class Motion:
    """Dynamic obstacle motion."""

    type: str

    trajectory: List[Point] = field(
        default_factory=list
    )

    velocity: float = 0.0
    loop: bool = False

    seed: Optional[int] = None


@dataclass
class Obstacle:
    """Obstacle tĩnh hoặc động."""

    id: str
    shape: str

    vertices: List[Point] = field(
        default_factory=list
    )

    center: Optional[Point] = None
    radius: Optional[float] = None

    dynamic: bool = False
    motion: Optional[Motion] = None

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class Environment:
    """Canonical environment."""

    id: str
    dimension: int
    bounds: Bounds

    obstacles: List[Obstacle] = field(
        default_factory=list
    )

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class GenerationInfo:
    """Thông tin tái tạo generated scenario."""

    family: str
    seed: int

    parameters: Dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class Difficulty:
    """Difficulty descriptors."""

    obstacle_density: Optional[float] = None
    narrow_passage_ratio: Optional[float] = None

    euclidean_distance: Optional[float] = None
    reference_distance: Optional[float] = None
    detour_ratio: Optional[float] = None

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class ReferencePath:
    """Reference/best-known path."""

    planner: str

    points: List[Point]

    optimality: str = "unknown"

    metrics: Dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class Scenario:
    """Canonical scenario của framework."""

    scenario_id: str

    environment: Environment

    start: Pose
    goal: Pose

    robot: Robot

    schema_version: str = "1.0"

    source_type: str = "generated"
    source_dataset: str = "generated_v01"

    generation: Optional[GenerationInfo] = None
    difficulty: Optional[Difficulty] = None
    reference: Optional[ReferencePath] = None

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)