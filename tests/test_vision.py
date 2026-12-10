import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lunge.__main__ import process_video
from lunge.synthetic import synthetic_pose
from lunge.video import extract_frames, sample_video
from lunge.vision import Box, Letterbox, analyze_frame, best_person, crop_to_frame, letterbox


class DetectionTests(unittest.TestCase):
    def test_yolo_person_score_and_crop_bounds(self):
        scores = np.zeros((1, 3, 85))
        scores[0, 0, :6] = [100, 100, 80, 80, 0.9, 0.8]
        scores[0, 1, :6] = [100, 100, 80, 80, 0.99, 0.98]
        scores[0, 1, 6] = 0.999  # different predicted class
        scores[0, 2, :6] = [0, 0, 5, 5, 0.1, 0.1]
        placement = Letterbox(0, 40, 2, 2, 140, 120)
        box = best_person(scores, placement)
        self.assertEqual(box, Box(30, 10, 70, 50))
        self.assertEqual(box.padded(140, 120), Box(10, 0, 90, 70))
        self.assertIsNone(best_person(scores, placement, confidence=0.95))

    def test_crop_xy_maps_back_to_original_frame(self):
        p = np.tile([0.25, 0.5], (33, 1))
        result = crop_to_frame(p, Box(20, 40, 220, 140), 640, 480)
        np.testing.assert_array_equal(result.pixels()[0], [70, 90])

    def test_pipeline_gates_side_views_and_preserves_class_order(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        classifier = SimpleNamespace(layout="toe16", predict=lambda _: np.array([[0.05, 0.9, 0.05]]))
        detector = SimpleNamespace(detect=lambda _: Box(0, 0, 640, 480))
        for side, expected in ((True, "skipped_non_front"), (False, "classified")):
            pose = synthetic_pose(1, np.random.default_rng(3), side=side)
            landmarker = SimpleNamespace(normalized_xy=lambda _: pose.xy)
            result = analyze_frame(image, detector, landmarker, classifier)
            self.assertEqual(result["status"], expected)
            if not side:
                self.assertEqual(result["label"], "L1")

    def test_video_entry_point_keeps_failed_exports_out_of_final_path(self):
        from contextlib import nullcontext

        with TemporaryDirectory() as directory:
            target = Path(directory) / "predictions.jsonl"
            args = SimpleNamespace(input=Path("synthetic.avi"), yolo=Path("example.onnx"),
                                   pose_model=Path("example.task"), classifier=Path("model.npz"),
                                   output=target, fps=10)
            with (
                patch("lunge.vision.YoloV5Detector", return_value=object()),
                patch("lunge.vision.MediaPipePose", return_value=nullcontext(object())),
                patch("lunge.__main__.load_classifier", return_value=object()),
                patch("lunge.video.sample_video", side_effect=ValueError("bad video")),
            ):
                with self.assertRaisesRegex(ValueError, "bad video"):
                    process_video(args)
            self.assertEqual(list(target.parent.iterdir()), [])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "Install requirements-vision.txt.")
    def test_real_opencv_decodes_and_samples_generated_video(self):
        import cv2
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "generated.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 29.97, (64, 48))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(60):
                    writer.write(np.full((48, 64, 3), index, dtype=np.uint8))
            finally:
                writer.release()
            frames = list(sample_video(path, 10))
            self.assertEqual(len(frames), 20)
            self.assertEqual([frame.index for frame in frames], list(range(0, 60, 3)))
            self.assertEqual(extract_frames(path, root / "frames"), 20)
            padded, placement = letterbox(frames[0].image_bgr)
            self.assertEqual(padded.shape, (640, 640, 3))
            self.assertEqual((placement.left, placement.top), (0, 80))
