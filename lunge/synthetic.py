"""Fabricated skeletons for smoke tests. These points represent no person."""
import numpy as np

from .data import Sample
from .landmarks import ANKLES, HEELS, HIPS, KNEES, LABELS, SHOULDERS, TOES, Pose, Space


def synthetic_pose(phase: int, rng: np.random.Generator, *, side: bool = False) -> Pose:
    if phase not in range(len(LABELS)):
        raise ValueError("Unknown synthetic phase.")
    # The phase IDs are L0 (start), L1 (lowest), L2 (transition).
    depth = (0.0, 1.0, 0.55)[phase]
    xy = np.tile([0.50, 0.49], (33, 1))
    shoulder_half_width = 0.05 if side else 0.115
    xy[list(SHOULDERS)] = [[0.50 - shoulder_half_width, 0.28 + 0.15 * depth],
                           [0.50 + shoulder_half_width, 0.28 + 0.15 * depth]]
    xy[list(HIPS)] = [[0.45, 0.51 + 0.13 * depth], [0.55, 0.51 + 0.13 * depth]]
    xy[list(KNEES)] = [[0.44 - 0.11 * depth, 0.68 + 0.09 * depth],
                       [0.56 + 0.14 * depth, 0.70 - 0.04 * depth]]
    xy[list(ANKLES)] = [[0.43 - 0.03 * depth, 0.88], [0.57 + 0.13 * depth, 0.89]]
    xy[list(HEELS)] = xy[list(ANKLES)] + [0.015, 0.015]
    xy[list(TOES)] = xy[list(ANKLES)] + [-0.027, 0.023]
    xy += rng.normal(0, 0.005, xy.shape)
    xy += rng.uniform(-0.035, 0.035, size=2)
    return Pose(xy, 640, 480, Space.NORMALIZED)


def make_dataset(seed: int = 42) -> list[Sample]:
    rng = np.random.default_rng(seed)
    return [
        Sample(synthetic_pose(phase, rng), f"synthetic-video-{video:02d}",
               phase * 12 + repetition, label)
        for video in range(12)
        for phase, label in enumerate(LABELS)
        for repetition in range(12)
    ]
