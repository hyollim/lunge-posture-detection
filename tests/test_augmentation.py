import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lunge.augmentation import augment_file, augment_image


@unittest.skipUnless(importlib.util.find_spec("albumentations"), "Install requirements-augment.txt.")
class AugmentationTests(unittest.TestCase):
    def test_seed_and_local_image_roundtrip(self):
        import cv2

        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[8:24, 2:18] = (35, 150, 220)
        a = augment_image(image, seed=1)
        np.testing.assert_array_equal(a, augment_image(image, seed=1))
        self.assertEqual(a.shape, image.shape)
        self.assertFalse(np.array_equal(a, image))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "in.png", root / "out.png"
            self.assertTrue(cv2.imwrite(str(source), image))
            augment_file(source, output, seed=1)
            np.testing.assert_array_equal(cv2.imread(str(output)), a)
