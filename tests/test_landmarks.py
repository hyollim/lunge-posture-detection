import unittest

import numpy as np

from lunge.landmarks import (
    HEELS, HIPS, KNEES, SHOULDERS, TOES, Pose, Space, camera_direction,
    direction_ratio, embed, feature_names,
)
from lunge.synthetic import synthetic_pose


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.pose = synthetic_pose(1, np.random.default_rng(7))

    def test_projection_accounts_for_image_aspect_and_applies_once(self):
        pixels = self.pose.pixels()
        np.testing.assert_allclose(pixels, self.pose.xy * [640, 480])
        converted = Pose(pixels, 640, 480, Space.PIXEL)
        np.testing.assert_allclose(converted.pixels(), pixels)
        self.assertEqual(direction_ratio(self.pose), direction_ratio(converted))
        np.testing.assert_allclose(embed(self.pose), embed(converted))

    def test_direction_cutoff_and_vertical_degeneracy(self):
        points = np.full((33, 2), 100.0)
        points[list(SHOULDERS)] = [[100, 50], [162, 50]]
        points[list(HIPS), 1] = 150
        self.assertEqual(camera_direction(Pose(points, 320, 200, Space.PIXEL)), "front")
        points[12, 0] = 161.9
        self.assertEqual(camera_direction(Pose(points, 320, 200, Space.PIXEL)), "non_front")
        points[list(HIPS), 1] = 50
        with self.assertRaisesRegex(ValueError, "zero vertical"):
            camera_direction(Pose(points, 320, 200, Space.PIXEL))

    def test_embedding_is_translation_and_isotropic_scale_invariant(self):
        pixels = self.pose.pixels()
        different_image = Pose(1.7 * pixels + [96, -33], 900, 650, Space.PIXEL)
        np.testing.assert_allclose(embed(self.pose), embed(different_image), atol=1e-7)

    def test_hip_center_is_not_taken_from_knees(self):
        base = self.pose.pixels()
        modified = base.copy()
        modified[list(KNEES)] += [7, 0]
        v1 = embed(Pose(base, 640, 480, Space.PIXEL)).reshape(8, 2)
        v2 = embed(Pose(modified, 640, 480, Space.PIXEL)).reshape(8, 2)
        # The small translation does not change the scale for this pose.
        np.testing.assert_allclose(v1[:2], v2[:2])
        self.assertGreater(np.linalg.norm(v1[2:4] - v2[2:4]), 0)

    def test_heel_and_toe_layouts_are_distinct_and_ordered(self):
        first, second = embed(self.pose, "toe16"), embed(self.pose, "heel16")
        self.assertEqual(first.shape, (16,))
        self.assertEqual(second.shape, (16,))
        self.assertEqual(embed(self.pose, "hip-toe20").shape, (20,))
        self.assertEqual(feature_names("toe16")[-4:],
                         ("left_foot_index_x", "left_foot_index_y", "right_foot_index_x", "right_foot_index_y"))
        self.assertEqual(feature_names("heel16")[-4:],
                         ("left_heel_x", "left_heel_y", "right_heel_x", "right_heel_y"))
        self.assertFalse(np.allclose(first, second))
        self.assertEqual(set(HEELS) & set(TOES), set())

    def test_nonfinite_or_collapsed_coordinates_are_rejected(self):
        bad = self.pose.xy.copy()
        bad[11, 0] = np.nan
        with self.assertRaises(ValueError):
            Pose(bad, 640, 480, Space.NORMALIZED)
        with self.assertRaisesRegex(ValueError, "collapsed"):
            embed(Pose(np.zeros((33, 2)), 640, 480, Space.PIXEL))
