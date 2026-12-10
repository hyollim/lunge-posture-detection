"""Explicit MediaPipe coordinate, direction, and feature contracts."""
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

LABELS = ("L0", "L1", "L2")
SHOULDERS = (11, 12)
HIPS = (23, 24)
KNEES = (25, 26)
ANKLES = (27, 28)
HEELS = (29, 30)
TOES = (31, 32)

_NAMES = dict(zip(
    (*SHOULDERS, *HIPS, *KNEES, *ANKLES, *HEELS, *TOES),
    ("left_shoulder", "right_shoulder", "left_hip", "right_hip",
     "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
     "left_foot_index", "right_foot_index"),
    strict=True,
))
LAYOUTS = {
    "toe16": (*SHOULDERS, *KNEES, *ANKLES, *TOES),
    "heel16": (*SHOULDERS, *KNEES, *ANKLES, *HEELS),
    "hip-toe20": (*SHOULDERS, *HIPS, *KNEES, *ANKLES, *TOES),
}
FRONT_THRESHOLD = 0.62
_EPSILON = 1e-8


class Space(StrEnum):
    NORMALIZED = "normalized"
    PIXEL = "pixel"


@dataclass(frozen=True)
class Pose:
    xy: np.ndarray
    width: int
    height: int
    space: Space

    def __post_init__(self) -> None:
        xy = np.array(self.xy, dtype=np.float64, copy=True)
        if xy.shape != (33, 2) or not np.isfinite(xy).all():
            raise ValueError("Expected 33 finite (x, y) MediaPipe landmarks.")
        if (
            type(self.width) is not int or type(self.height) is not int
            or min(self.width, self.height) <= 0
        ):
            raise ValueError("Image dimensions must be positive integers.")
        xy.setflags(write=False)
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "space", Space(self.space))

    def pixels(self) -> np.ndarray:
        """Return frame-relative pixel coordinates. Off-frame predictions are preserved."""
        if self.space is Space.PIXEL:
            return self.xy.copy()
        return self.xy * np.array([self.width, self.height])


def feature_names(layout: str) -> tuple[str, ...]:
    return tuple(f"{_NAMES[index]}_{axis}" for index in LAYOUTS[layout] for axis in ("x", "y"))


def direction_ratio(pose: Pose) -> float:
    """Shoulder x span / shoulder-to-hip midpoint y separation, in pixels."""
    points = pose.pixels()
    left, right = points[list(SHOULDERS)]
    hip_y = points[list(HIPS), 1].mean()
    torso_height = abs((left[1] + right[1]) / 2 - hip_y)
    if torso_height <= _EPSILON:
        raise ValueError("Direction is undefined when the torso has zero vertical separation.")
    return float(abs(left[0] - right[0]) / torso_height)


def camera_direction(pose: Pose) -> str:
    return "front" if direction_ratio(pose) >= FRONT_THRESHOLD else "non_front"


def embed(pose: Pose, layout: str = "toe16") -> np.ndarray:
    """Center on the actual hips and normalize each pose before selecting model inputs."""
    points = pose.pixels()
    hip_center = points[list(HIPS)].mean(axis=0)
    shoulder_center = points[list(SHOULDERS)].mean(axis=0)
    centered = points[list(LAYOUTS[layout])] - hip_center
    torso = 2.5 * np.linalg.norm(shoulder_center - hip_center)
    furthest = np.max(np.linalg.norm(centered, axis=1))
    scale = max(torso, furthest)
    if scale <= _EPSILON:
        raise ValueError("Cannot embed a collapsed pose.")
    return (centered / scale).reshape(-1).astype(np.float32)
