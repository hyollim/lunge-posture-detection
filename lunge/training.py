"""Offline training, held-out evaluation, and local LIME explanations."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

from .data import Sample, features, grouped_split, targets
from .landmarks import LABELS, feature_names
from .model import Classifier, build_classifier, tensorflow


def evaluate(expected: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "l1_recall": float(recall_score(expected, predicted, labels=[1], average="macro")),
        "class_order": list(LABELS),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=[0, 1, 2]).tolist(),
    }


def train(samples: list[Sample], layout: str, data_kind: str, epochs: int = 12, seed: int = 42):
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    train_rows, test_rows = grouped_split(samples, seed)
    classifier = build_classifier(layout, data_kind, seed)
    tf = tensorflow()
    tf.config.experimental.enable_op_determinism()
    x_train = features(train_rows, layout)
    y_train = np.eye(len(LABELS), dtype=np.float32)[targets(train_rows)]
    batches = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    batches = batches.shuffle(len(x_train), seed=seed).batch(32)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    classifier.model.fit(batches.with_options(options), epochs=epochs, verbose=0, shuffle=False)
    predicted = classifier.predict(features(test_rows, layout)).argmax(axis=1)
    report = {
        "data_kind": data_kind, "layout": layout, "epochs": epochs, "seed": seed,
        "train_samples": len(train_rows), "test_samples": len(test_rows),
        "train_videos": len({r.origin_video_id for r in train_rows}),
        "test_videos": len({r.origin_video_id for r in test_rows}),
        **evaluate(targets(test_rows), predicted),
    }
    return classifier, report


def explain(classifier: Classifier, background: np.ndarray, example: np.ndarray, seed: int = 42):
    from lime.lime_tabular import LimeTabularExplainer

    target = int(classifier.predict(example[None, :])[0].argmax())
    explainer = LimeTabularExplainer(
        background, feature_names=list(feature_names(classifier.layout)),
        class_names=list(LABELS), random_state=seed, mode="classification",
    )
    result = explainer.explain_instance(
        example, classifier.predict, labels=(target,), num_features=6, num_samples=500,
    )
    return {"predicted_label": LABELS[target], "local_feature_weights": result.as_list(label=target)}
