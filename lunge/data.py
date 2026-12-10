"""Pose JSONL records and evaluation splits grouped by original video."""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .landmarks import LABELS, Pose, embed


@dataclass(frozen=True)
class Sample:
    pose: Pose
    origin_video_id: str
    origin_frame: int
    label: str
    source_frame_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.origin_video_id, str) or not self.origin_video_id.strip():
            raise ValueError("origin_video_id must identify the video before clip extraction.")
        if type(self.origin_frame) is not int or self.origin_frame < 0:
            raise ValueError("origin_frame must be a nonnegative index in the original video.")
        if self.label not in LABELS:
            raise ValueError(f"Expected one of {LABELS}.")
        digest = self.source_frame_sha256
        if digest is not None and (
            not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValueError("source_frame_sha256 must be a lowercase SHA-256 hex digest.")


def read_jsonl(path: Path) -> list[Sample]:
    samples = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                pose = Pose(row["landmarks"], row["width"], row["height"], row["space"])
                samples.append(Sample(pose, row["origin_video_id"], row["origin_frame"],
                                      row["label"], row.get("source_frame_sha256")))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid pose record at line {line_no}: {error}") from error
    if not samples:
        raise ValueError("Pose JSONL is empty.")
    return samples


def write_jsonl(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for sample in samples:
            pose = sample.pose
            row = {
                "origin_video_id": sample.origin_video_id, "origin_frame": sample.origin_frame,
                "label": sample.label, "space": pose.space.value,
                "width": pose.width, "height": pose.height, "landmarks": pose.xy.tolist(),
            }
            if sample.source_frame_sha256 is not None:
                row["source_frame_sha256"] = sample.source_frame_sha256
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def grouped_split(samples: list[Sample], seed: int = 42) -> tuple[list[Sample], list[Sample]]:
    # Identical source-frame hashes may reveal copies disguised as separate videos.
    groups_by_digest: dict[str, set[str]] = defaultdict(set)
    labels_by_frame: dict[tuple[str, int], str] = {}
    for row in samples:
        frame = (row.origin_video_id, row.origin_frame)
        if labels_by_frame.setdefault(frame, row.label) != row.label:
            raise ValueError("The same original frame has conflicting posture labels.")
        if row.source_frame_sha256:
            groups_by_digest[row.source_frame_sha256].add(row.origin_video_id)
    if any(len(groups) > 1 for groups in groups_by_digest.values()):
        raise ValueError("A source frame occurs under multiple video IDs. Repair the manifest.")

    groups = [row.origin_video_id for row in samples]
    if len(set(groups)) < 2:
        raise ValueError("At least two original videos are needed for a held-out evaluation.")
    candidates = GroupShuffleSplit(n_splits=32, test_size=0.25, random_state=seed)
    for train_idx, test_idx in candidates.split(samples, groups=groups):
        train = [samples[i] for i in train_idx]
        test = [samples[i] for i in test_idx]
        if {r.label for r in train} == set(LABELS) and {r.label for r in test} == set(LABELS):
            return train, test
    raise ValueError("Could not form a video-disjoint split with every class on both sides.")


def features(samples: list[Sample], layout: str) -> np.ndarray:
    return np.stack([embed(row.pose, layout) for row in samples])


def targets(samples: list[Sample]) -> np.ndarray:
    return np.array([LABELS.index(row.label) for row in samples], dtype=np.int32)
