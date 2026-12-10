"""Local ONNX/MediaPipe adapters. Importing this module performs no network I/O."""
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

import numpy as np

from .landmarks import LABELS, Pose, Space, camera_direction, embed


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    def padded(self, width: int, height: int, padding: int = 20) -> "Box":
        if padding < 0:
            raise ValueError("Padding cannot be negative.")
        return Box(max(0, self.x1 - padding), max(0, self.y1 - padding),
                   min(width, self.x2 + padding), min(height, self.y2 + padding))


@dataclass(frozen=True)
class Letterbox:
    left: int
    top: int
    scale_x: float
    scale_y: float
    width: int
    height: int


def letterbox(image: np.ndarray, size: int = 640) -> tuple[np.ndarray, Letterbox]:
    import cv2

    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a nonempty BGR uint8 frame.")
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    resized = cv2.resize(image, (resized_width, resized_height))
    frame = np.full((size, size, 3), 114, dtype=np.uint8)
    frame[top:top + resized_height, left:left + resized_width] = resized
    return frame, Letterbox(left, top, resized_width / width, resized_height / height, width, height)


def best_person(raw: np.ndarray, placement: Letterbox, confidence: float = 0.25) -> Box | None:
    """Decode raw YOLOv5 COCO xywh/objectness/class scores. Choose the best valid person box."""
    if not 0 <= confidence <= 1:
        raise ValueError("Detector confidence must be between 0 and 1.")
    rows = np.asarray(raw)
    if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[2] != 85:
        raise ValueError("Expected a raw YOLOv5 COCO ONNX prediction [1, N, 85].")
    candidates = rows[0][np.isfinite(rows[0]).all(axis=1)]
    if len(candidates) == 0:
        return None
    scores = candidates[:, 4] * candidates[:, 5]
    keep = ((candidates[:, 5:].argmax(axis=1) == 0) & (scores >= confidence)
            & (candidates[:, 2] > 0) & (candidates[:, 3] > 0))
    for index in np.flatnonzero(keep)[np.argsort(-scores[keep], kind="stable")]:
        cx, cy, w, h = candidates[index, :4]
        x1 = max(0, floor((cx - w / 2 - placement.left) / placement.scale_x))
        y1 = max(0, floor((cy - h / 2 - placement.top) / placement.scale_y))
        x2 = min(placement.width, ceil((cx + w / 2 - placement.left) / placement.scale_x))
        y2 = min(placement.height, ceil((cy + h / 2 - placement.top) / placement.scale_y))
        if x2 > x1 and y2 > y1:
            return Box(x1, y1, x2, y2)
    return None


class YoloV5Detector:
    def __init__(self, onnx_path: Path):
        if not onnx_path.is_file() or onnx_path.suffix.casefold() != ".onnx":
            raise ValueError("Provide a local YOLOv5 COCO .onnx file.")
        import cv2

        self._net = cv2.dnn.readNetFromONNX(str(onnx_path))

    def detect(self, image: np.ndarray) -> Box | None:
        import cv2

        padded, placement = letterbox(image)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255, (640, 640), swapRB=True)
        self._net.setInput(blob)
        return best_person(self._net.forward(), placement)


class MediaPipePose:
    def __init__(self, model_path: Path):
        if not model_path.is_file() or model_path.suffix.casefold() != ".task":
            raise ValueError("Provide a local MediaPipe Pose Landmarker .task asset.")
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_poses=1,
        )
        self._model = vision.PoseLandmarker.create_from_options(options)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._model.close()

    def normalized_xy(self, image_bgr: np.ndarray) -> np.ndarray | None:
        import cv2

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
        )
        detected = self._model.detect(image).pose_landmarks
        if not detected:
            return None
        return np.array([(joint.x, joint.y) for joint in detected[0]])


def crop_to_frame(xy: np.ndarray, box: Box, width: int, height: int) -> Pose:
    """Translate crop-normalized points to pixels in the original frame."""
    crop = Pose(xy, box.x2 - box.x1, box.y2 - box.y1, Space.NORMALIZED)
    return Pose(crop.pixels() + [box.x1, box.y1], width, height, Space.PIXEL)


def analyze_frame(image: np.ndarray, detector, landmarker, classifier) -> dict:
    height, width = image.shape[:2]
    person = detector.detect(image)
    if person is None:
        return {"status": "person_not_found"}
    box = person.padded(width, height)
    xy = landmarker.normalized_xy(image[box.y1:box.y2, box.x1:box.x2])
    if xy is None:
        return {"status": "pose_not_found"}
    pose = crop_to_frame(xy, box, width, height)
    try:
        direction = camera_direction(pose)
        if direction != "front":
            return {"status": "skipped_non_front", "direction": direction}
        vector = embed(pose, classifier.layout)
    except ValueError:
        return {"status": "invalid_landmarks"}
    probabilities = classifier.predict(vector[None, :])[0]
    return {
        "status": "classified", "direction": direction,
        "label": LABELS[int(probabilities.argmax())],
        "probabilities": dict(zip(LABELS, map(float, probabilities), strict=True)),
    }
