"""OpenCV frame sampling and original-frame offsets."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    index: int
    time_seconds: float
    image_bgr: np.ndarray


def sample_video(path: Path, target_fps: float = 10.0):
    import cv2

    if not isfinite(target_fps) or target_fps <= 0:
        raise ValueError("Target FPS must be finite and positive.")
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise ValueError(f"OpenCV could not open the video: {path}")
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("The video has no usable FPS metadata.")
        effective_fps = min(target_fps, fps)
        sample_index = 0
        frame_index = 0
        while True:
            ok, image = reader.read()
            if not ok:
                break
            timestamp = frame_index / fps
            if timestamp + 1e-9 >= sample_index / effective_fps:
                yield VideoFrame(frame_index, timestamp, image)
                sample_index += 1
            frame_index += 1
        if frame_index == 0:
            raise ValueError("OpenCV decoded no frames.")
    finally:
        reader.release()


def extract_frames(path: Path, destination: Path, target_fps: float = 10.0) -> int:
    import cv2

    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError(f"Use an empty frame directory: {destination}")
    count = 0
    for frame in sample_video(path, target_fps):
        name = destination / f"frame-{frame.index:08d}.png"
        if name.exists():
            raise FileExistsError(f"Use an empty frame directory: {name}")
        if not cv2.imwrite(str(name), frame.image_bgr):
            raise OSError(f"Could not write {name}")
        count += 1
    return count
