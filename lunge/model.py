"""A new Keras baseline with the published dense architecture and an explicit input layout."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np

from .landmarks import LABELS, feature_names


@dataclass(frozen=True)
class Classifier:
    model: object
    layout: str
    data_kind: str

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        width = len(feature_names(self.layout))
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != width or not np.isfinite(x).all():
            raise ValueError(f"Expected a nonempty batch with {width} finite features.")
        return self.model(x, training=False).numpy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "format": "lunge-portfolio-v1", "layout": self.layout, "labels": list(LABELS),
            "features": list(feature_names(self.layout)), "data_kind": self.data_kind,
        }
        weights = {f"w{i}": weight for i, weight in enumerate(self.model.get_weights())}
        with path.open("wb") as stream:
            np.savez_compressed(stream, contract=np.array(json.dumps(metadata)), **weights)


def tensorflow():
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    return tf


def build_classifier(layout: str, data_kind: str, seed: int = 42) -> Classifier:
    if data_kind not in ("synthetic", "user_supplied"):
        raise ValueError("Unknown data provenance.")
    tf = tensorflow()
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(feature_names(layout)),), name="pose_embedding"),
        tf.keras.layers.Dense(128, activation="relu6"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(64, activation="relu6"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(len(LABELS), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    return Classifier(model, layout, data_kind)


def load_classifier(path: Path) -> Classifier:
    """Read only this project's numeric NPZ format. Historical H5 models are excluded."""
    with np.load(path, allow_pickle=False) as archive:
        contract = json.loads(archive["contract"].item())
        if contract.get("format") != "lunge-portfolio-v1" or contract.get("labels") != list(LABELS):
            raise ValueError("Unrecognized model format or class order.")
        layout = contract["layout"]
        if contract["features"] != list(feature_names(layout)):
            raise ValueError("Checkpoint features do not match the selected landmark layout.")
        classifier = build_classifier(layout, contract["data_kind"])
        expected = classifier.model.get_weights()
        actual = [archive[f"w{i}"] for i in range(len(expected))]
        if any(a.shape != b.shape or not np.isfinite(a).all() for a, b in zip(actual, expected)):
            raise ValueError("Checkpoint weight shapes or values are invalid.")
        classifier.model.set_weights(actual)
        return classifier
