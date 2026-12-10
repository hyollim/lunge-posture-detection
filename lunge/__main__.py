"""Command-line entry points for offline experiments and model-backed local video."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import features, grouped_split, read_jsonl, write_jsonl
from .landmarks import LABELS, LAYOUTS, camera_direction, embed
from .model import load_classifier
from .synthetic import make_dataset
from .training import explain, train


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def prediction(classifier, sample) -> dict:
    vector = embed(sample.pose, classifier.layout)
    result = classifier.predict(vector[None, :])[0]
    return {
        "model_training_data": classifier.data_kind, "layout": classifier.layout,
        "reference_label": sample.label, "direction": camera_direction(sample.pose),
        "prediction": LABELS[int(result.argmax())],
        "probabilities": dict(zip(LABELS, map(float, result), strict=True)),
    }


def demo(args) -> None:
    rows = make_dataset(args.seed)
    write_jsonl(args.out / "synthetic-poses.jsonl", rows)
    classifier, report = train(rows, args.layout, "synthetic", args.epochs, args.seed)
    path = args.out / "synthetic-model.npz"
    classifier.save(path)
    training_rows, test = grouped_split(rows, args.seed)
    write_jsonl(args.out / "synthetic-training.jsonl", training_rows)
    write_jsonl(args.out / "synthetic-test.jsonl", test)
    restored = load_classifier(path)
    examples = [prediction(restored, next(row for row in test if row.label == label)) for label in LABELS]
    write_json(args.out / "evaluation.json", report)
    write_json(args.out / "predictions.json", examples)
    print(json.dumps(report, ensure_ascii=False))


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("demo", help="Generate, split, train, evaluate, reload, and predict.")
    run.add_argument("--out", type=Path, default=Path("run/demo"))
    fit = actions.add_parser("train", help="Train on an approved local pose JSONL manifest.")
    fit.add_argument("data", type=Path)
    fit.add_argument("--model", type=Path, required=True)
    fit.add_argument("--report", type=Path, required=True)
    fit.add_argument("--data-kind", choices=("synthetic", "user_supplied"), default="user_supplied")
    for sub in (run, fit):
        sub.add_argument("--layout", choices=LAYOUTS, default="toe16")
        sub.add_argument("--epochs", type=int, default=12)
        sub.add_argument("--seed", type=int, default=42)
    for name in ("predict", "explain"):
        sub = actions.add_parser(name)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--row", type=int, default=0)
        if name == "explain":
            sub.add_argument("--background", type=Path, required=True, help="Use training-set JSONL.")
    video = actions.add_parser("video", help="Use caller-supplied local ONNX and MediaPipe model files.")
    video.add_argument("input", type=Path)
    video.add_argument("--yolo", type=Path, required=True)
    video.add_argument("--pose-model", type=Path, required=True)
    video.add_argument("--classifier", type=Path, required=True)
    video.add_argument("--output", type=Path, required=True)
    video.add_argument("--fps", type=float, default=10)
    frames = actions.add_parser("frames")
    frames.add_argument("input", type=Path)
    frames.add_argument("destination", type=Path)
    frames.add_argument("--fps", type=float, default=10)
    augment = actions.add_parser("augment")
    augment.add_argument("input", type=Path)
    augment.add_argument("output", type=Path)
    augment.add_argument("--seed", type=int, default=42)
    return parser


def process_video(args) -> None:
    from .video import sample_video
    from .vision import MediaPipePose, YoloV5Detector, analyze_frame

    detector = YoloV5Detector(args.yolo)
    classifier = load_classifier(args.classifier)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as output:
        staging = Path(output.name)
        try:
            with MediaPipePose(args.pose_model) as landmarker:
                for frame in sample_video(args.input, args.fps):
                    result = analyze_frame(frame.image_bgr, detector, landmarker, classifier)
                    result.update(frame=frame.index, time_seconds=frame.time_seconds,
                                  model_training_data=classifier.data_kind)
                    output.write(json.dumps(result, allow_nan=False) + "\n")
            output.flush()
            args.output.hardlink_to(staging)
        finally:
            staging.unlink()


def main() -> None:
    parser = options()
    args = parser.parse_args()
    try:
        match args.action:
            case "demo":
                demo(args)
            case "train":
                classifier, report = train(read_jsonl(args.data), args.layout, args.data_kind,
                                           args.epochs, args.seed)
                classifier.save(args.model)
                write_json(args.report, report)
            case "predict" | "explain":
                classifier = load_classifier(args.model)
                rows = read_jsonl(args.data)
                if not 0 <= args.row < len(rows):
                    raise ValueError(f"--row must be in 0..{len(rows) - 1}.")
                row = rows[args.row]
                if args.action == "predict":
                    value = prediction(classifier, row)
                else:
                    background = features(read_jsonl(args.background), classifier.layout)
                    value = explain(classifier, background, embed(row.pose, classifier.layout))
                print(json.dumps(value, indent=2, ensure_ascii=False))
            case "video":
                process_video(args)
            case "frames":
                from .video import extract_frames
                print(extract_frames(args.input, args.destination, args.fps))
            case "augment":
                from .augmentation import augment_file
                augment_file(args.input, args.output, args.seed)
    except (ValueError, OSError, KeyError, ImportError) as error:
        parser.exit(status=2, message=f"{error}\n")


if __name__ == "__main__":
    main()
