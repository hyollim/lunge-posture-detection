"""Render original diagrams and the paper comparison without participant images."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from lunge.synthetic import synthetic_pose

INK = "#172d40"
TEAL = "#177d76"
PAPER = "#f4f8fa"
MUTED = "#526877"
AMBER = "#b55931"
BONES = [(11, 12), (23, 24), (11, 23), (12, 24), (23, 25), (24, 26),
         (25, 27), (26, 28), (27, 29), (28, 30), (27, 31), (28, 32)]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})


def save(fig, folder, filename):
    fig.savefig(folder / filename, dpi=160, facecolor="white", bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def diagram(folder, filename, title, rows):
    fig, ax = plt.subplots(figsize=(12.5, 1.5 + len(rows) * 1.40))
    height = len(rows) * 1.55
    ax.set(xlim=(-0.05, 12.5), ylim=(0, height + 0.72))
    ax.axis("off")
    ax.text(0, height + 0.50, title, fontsize=20, weight="bold", va="top")
    for index, (group, steps) in enumerate(rows):
        y = height - 0.47 - index * 1.55
        ax.text(0, y + 0.05, group, fontsize=9, color=MUTED, weight="bold")
        total = len(steps)
        gap = 0.40
        width = (12.44 - gap * (total - 1)) / total
        for step, (header, detail) in enumerate(steps):
            x = step * (width + gap)
            outline = TEAL if step == total - 1 else "#b9cbd3"
            ax.add_patch(FancyBboxPatch((x, y - 1.03), width, 0.94,
                         boxstyle="round,pad=0.025,rounding_size=0.10",
                         facecolor=PAPER, edgecolor=outline, linewidth=1.3))
            ax.text(x + width / 2, y - 0.42, header, ha="center", va="center", weight="bold", fontsize=11.4)
            ax.text(x + width / 2, y - 0.73, detail, ha="center", va="center", color=MUTED, fontsize=8.2)
            if step < total - 1:
                ax.annotate("", xy=(x + width + 0.36, y - 0.56), xytext=(x + width + 0.06, y - 0.56),
                            arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.35})
    save(fig, folder, filename)


def skeleton(ax, pose):
    xy = pose.xy
    for a, b in BONES:
        ax.plot(xy[[a, b], 0], xy[[a, b], 1], color=TEAL, linewidth=2.4, zorder=2)
    indices = sorted(set(sum((list(edge) for edge in BONES), [])))
    ax.scatter(xy[indices, 0], xy[indices, 1], s=20, color=INK, zorder=3)
    ax.set(xlim=(0.22, 0.79), ylim=(0.96, 0.20), aspect="equal")
    ax.axis("off")


def phase_diagram(folder):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.2), layout="constrained")
    fig.suptitle("Three phases of a lunge", x=0.05, ha="left", fontweight="bold", fontsize=19)
    for i, (ax, label) in enumerate(zip(axes, ("L0 · Start", "L1 · Target", "L2 · Transition"))):
        skeleton(ax, synthetic_pose(i, np.random.default_rng(7)))
        ax.set_title(label, fontweight="bold", color=MUTED, loc="center", pad=1)
    save(fig, folder, "phases.png")


def direction_diagram(folder):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.8), layout="constrained")
    fig.suptitle("Camera-facing heuristic", x=0.06, ha="left", fontweight="bold", fontsize=19)
    for side, ax in enumerate(axes):
        pose = synthetic_pose(0, np.random.default_rng(18), side=bool(side))
        skeleton(ax, pose)
        xy = pose.xy
        shoulder, hip = xy[[11, 12]].mean(axis=0), xy[[23, 24]].mean(axis=0)
        upper = shoulder[1] - 0.064
        ax.annotate("", xy=(xy[11, 0], upper), xytext=(xy[12, 0], upper),
                    arrowprops={"arrowstyle": "<->", "color": AMBER, "lw": 2})
        ax.text(shoulder[0], upper + 0.052, "a", ha="center", color=AMBER, weight="bold")
        ax.annotate("", xy=(0.74, shoulder[1]), xytext=(0.74, hip[1]),
                    arrowprops={"arrowstyle": "<->", "color": AMBER, "lw": 2})
        ax.text(0.757, (shoulder[1] + hip[1]) / 2, "b", color=AMBER, weight="bold", va="center")
        ax.set_title("Non-front · a/b < 0.62" if side else "Front · a/b ≥ 0.62",
                     color=MUTED, fontsize=12, weight="bold")
    save(fig, folder, "direction.png")


def paper_graph(folder):
    names = ["CNN", "Landmarks", "Object detection\n+ CNN", "Object detection\n+ landmarks"]
    accuracy = [39.5, 87.1, 44.3, 87.46]
    recall = [21.3, 72.8, 17.3, 81.11]
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    x = np.arange(4)
    ax.set_title("Lunge phase classification in KSC 2023", loc="left", weight="bold", fontsize=17, pad=12)
    a = ax.bar(x - 0.18, accuracy, 0.34, color=TEAL, label="Accuracy")
    b = ax.bar(x + 0.18, recall, 0.34, color=AMBER, label="L1 recall")
    ax.bar_label(a, ["39.5", "87.1", "44.3", "87.46"], padding=2)
    ax.bar_label(b, ["21.3", "72.8", "17.3", "81.11"], padding=2)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 106), ylabel="Percent")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(bottom=0.23)
    fig.text(0.125, 0.035, "Source: Lee, Park & Park, KSC 2023. Table 2; exact proposed-model values from the abstract.",
             fontsize=8.8, color=MUTED)
    save(fig, folder, "paper-comparison.png")


def inference(folder, predictions):
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.8), layout="constrained")
    fig.suptitle("Held-out synthetic inference", x=0.02, ha="left", fontweight="bold", fontsize=19)
    for ax, row in zip(axes, predictions, strict=True):
        labels = ("L0", "L1", "L2")
        raw = row["probabilities"]
        bars = ax.bar(labels, [raw[label] for label in labels], color=[TEAL if label == row["prediction"]
                                                                      else "#c7d5db" for label in labels])
        ax.set(ylim=(0, 1.15), title=f"{row['reference_label']} input → {row['prediction']} predicted")
        ax.spines[["top", "right"]].set_visible(False)
        ax.bar_label(bars, fmt="%.2f", padding=2)
    axes[0].set_ylabel("Softmax score")
    save(fig, folder, "synthetic-inference.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", default=Path("assets"), type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    diagram(out, "architecture.png", "System architecture", [
        ("LOCAL VIDEO INFERENCE", [
            ("Frame sampler", "OpenCV"),
            ("Person crop", "Local YOLOv5 ONNX"),
            ("Pose + direction", "MediaPipe · pixel ratio"),
            ("Phase scores", "Keras MLP · L0/L1/L2"),
        ]),
        ("OFFLINE TRAINING", [
            ("Pose manifest", "Origin video ID + label"),
            ("Video-group split", "Isolate holdout videos"),
            ("Normalize & train", "Hip-centered embeddings"),
            ("Evaluate + explain", "Test metrics · LIME"),
        ]),
    ])
    diagram(out, "video-flow.png", "From a video frame to a phase", [
        ("PER-FRAME DATA FLOW", [
            ("Sample", "Target 10 FPS"),
            ("Crop + padding", "Top-scoring person"),
            ("Map coordinates", "Crop → frame pixels"),
            ("Gate", "Front view only"),
            ("Classify", "Start · target · transition"),
        ]),
    ])
    phase_diagram(out)
    direction_diagram(out)
    paper_graph(out)
    inference(out, json.loads(args.predictions.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
