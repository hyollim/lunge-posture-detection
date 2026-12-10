from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lunge.data import features, grouped_split, read_jsonl, write_jsonl
from lunge.landmarks import LABELS
from lunge.model import load_classifier
from lunge.synthetic import make_dataset
from lunge.training import explain, train


class DatasetTests(unittest.TestCase):
    def test_group_split_and_jsonl(self):
        rows = make_dataset()
        training, test = grouped_split(rows)
        self.assertFalse({r.origin_video_id for r in training} & {r.origin_video_id for r in test})
        self.assertEqual({r.label for r in test}, set(LABELS))
        self.assertEqual(len(training) + len(test), len(rows))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "poses.jsonl"
            write_jsonl(path, rows)
            np.testing.assert_array_equal(read_jsonl(path)[0].pose.xy, rows[0].pose.xy)

    def test_digest_copies_across_video_ids_are_rejected(self):
        rows = make_dataset()
        rows += [replace(rows[0], source_frame_sha256="a" * 64),
                 replace(rows[0], origin_video_id="copied", source_frame_sha256="a" * 64)]
        with self.assertRaisesRegex(ValueError, "multiple video IDs"):
            grouped_split(rows)

    def test_conflicting_labels_for_original_frame_are_rejected(self):
        rows = make_dataset()
        rows.append(replace(rows[0], label="L1"))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            grouped_split(rows)


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is optional for this check.")
class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = make_dataset()
        cls.classifier, cls.report = train(cls.rows, "toe16", "synthetic", epochs=2)

    def test_model_shapes_class_order_and_checkpoint(self):
        x = features(self.rows[:4], "toe16")
        result = self.classifier.predict(x)
        self.assertEqual(result.shape, (4, 3))
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
        self.assertEqual(self.report["class_order"], list(LABELS))
        self.assertEqual(sum(map(sum, self.report["confusion_matrix"])), self.report["test_samples"])
        with self.assertRaises(ValueError):
            self.classifier.predict(np.zeros((1, 20)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            self.classifier.save(path)
            restored = load_classifier(path)
            np.testing.assert_allclose(restored.predict(x), result, rtol=1e-6)
            self.assertEqual(restored.data_kind, "synthetic")

    @unittest.skipUnless(importlib.util.find_spec("lime"), "Install requirements-analysis.txt.")
    def test_lime_uses_class_probabilities(self):
        training, test = grouped_split(self.rows)
        explanation = explain(self.classifier, features(training, "toe16"),
                              features(test[:1], "toe16")[0])
        self.assertIn(explanation["predicted_label"], LABELS)
        self.assertEqual(len(explanation["local_feature_weights"]), 6)
        self.assertTrue(all(np.isfinite(w) for _, w in explanation["local_feature_weights"]))
