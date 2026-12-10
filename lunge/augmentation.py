"""Seeded training-image augmentation. Run landmark extraction again on the output."""
from pathlib import Path

import numpy as np


def build_augmenter(seed: int = 42):
    import albumentations as A

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.92, 1.08), translate_percent=(-0.03, 0.03), p=0.55),
        A.ElasticTransform(alpha=8, sigma=4, p=0.2),
    ], seed=seed)


def augment_image(image_bgr: np.ndarray, seed: int = 42) -> np.ndarray:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError("Expected a three-channel uint8 image.")
    return build_augmenter(seed)(image=image_bgr)["image"]


def augment_file(source: Path, target: Path, seed: int = 42) -> None:
    import cv2

    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"OpenCV could not read the image: {source}")
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), augment_image(image, seed)):
        raise OSError(f"Could not write {target}")
