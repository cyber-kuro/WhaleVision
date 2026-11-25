"""Build the split manifest, dataset summary, and check figures.

Usage: python -m src.preprocessing.build_dataset
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .candidates import write_records
from .crops import window_start
from .download import RAW_DIR
from .io import Box, load_image, load_yolo_boxes
from .splits import assign_splits, find_duplicate_pairs, find_leakage, group_images

SOURCE_FOLDERS = ("obj_train_data/real", "obj_val_data", "obj_test_data")


def load_sources(
    root: Path, folders: Sequence[str] = SOURCE_FOLDERS
) -> tuple[dict[str, np.ndarray], dict[str, list[Box]], list[str]]:
    """Load labeled images. Returns images, boxes, and excluded (unlabeled) names."""
    images: dict[str, np.ndarray] = {}
    boxes: dict[str, list[Box]] = {}
    excluded: list[str] = []
    for folder in folders:
        for path in sorted((root / folder).glob("*.tif")):
            name = path.relative_to(root).as_posix()
            image = load_image(path)
            found = load_yolo_boxes(path.with_suffix(".txt"), image.shape[2], image.shape[1])
            if found:
                images[name], boxes[name] = image, found
            else:
                excluded.append(name)
    return images, boxes, excluded


def sample_background(
    shape: tuple[int, int],
    boxes: Sequence[Box],
    size: int,
    count: int,
    rng: random.Random,
    margin: int = 2,
    max_overlap: float = 0.5,
) -> list[tuple[float, float]]:
    """Pick window centers that touch no whale box (plus margin).

    Windows may overlap each other by at most max_overlap along one axis.
    """
    height, width = shape
    free = [
        (left, top)
        for left in range(0, width - size + 1, 2)
        for top in range(0, height - size + 1, 2)
        if all(
            left + size + margin <= b[0]
            or left >= b[2] + margin
            or top + size + margin <= b[1]
            or top >= b[3] + margin
            for b in (box.bounds for box in boxes)
        )
    ]
    rng.shuffle(free)
    kept: list[tuple[int, int]] = []
    for left, top in free:
        if len(kept) == count:
            break
        if all(
            max(abs(left - a), abs(top - b)) >= size * (1 - max_overlap) for a, b in kept
        ):
            kept.append((left, top))
    return [(left + size / 2, top + size / 2) for left, top in kept]


def build_rows(
    images: Mapping[str, np.ndarray],
    boxes: Mapping[str, Sequence[Box]],
    crop_size: int,
    negatives_per_image: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Create manifest rows for whale and background crops with grouped splits."""
    groups = group_images(images, boxes)
    splits = assign_splits(groups, {key: len(boxes[key]) for key in images}, seed=seed)
    rows: list[dict[str, Any]] = []

    for name in sorted(images):
        _, height, width = images[name].shape
        stem = name.removesuffix(".tif").replace("/", "_")
        rng = random.Random(f"{seed}:{name}")
        points = [(box.x_px, box.y_px, 1, f"w{i}") for i, box in enumerate(boxes[name])]
        points += [
            (x, y, 0, f"b{i}")
            for i, (x, y) in enumerate(
                sample_background(
                    (height, width), boxes[name], crop_size, negatives_per_image, rng
                )
            )
        ]
        for x, y, label, suffix in points:
            rows.append(
                {
                    "scene_id": f"srw_group_{groups[name]:03d}",
                    "candidate_id": f"{stem}_{suffix}",
                    "x_px": round(x, 3),
                    "y_px": round(y, 3),
                    "anomaly_score": "",
                    "component_area_px": "",
                    "label": label,
                    "split": splits[name],
                    "crop_path": f"{stem}_{suffix}",
                    "crop_size": crop_size,
                    "source_image": name,
                    "source_annotation_id": f"{name}:{suffix[1:]}" if label else "",
                }
            )
    return rows


def summarize(
    rows: Sequence[Mapping[str, Any]],
    excluded: Sequence[str],
    duplicates: Sequence[tuple[str, str, float]],
) -> dict[str, Any]:
    """Return dataset statistics for the audit."""
    counts = Counter((row["split"], row["label"]) for row in rows)
    return {
        "splits": {
            split: {
                "whale": counts[(split, 1)],
                "non_whale": counts[(split, 0)],
                "images": len({r["source_image"] for r in rows if r["split"] == split}),
                "groups": len({r["scene_id"] for r in rows if r["split"] == split}),
            }
            for split in ("train", "val", "test")
        },
        "excluded_unlabeled_images": list(excluded),
        "duplicate_image_pairs": [[a, b, round(score, 3)] for a, b, score in duplicates],
        "leakage_problems": find_leakage(rows, duplicates),
    }


def save_figures(
    rows: Sequence[Mapping[str, Any]],
    images: Mapping[str, np.ndarray],
    boxes: Mapping[str, Sequence[Box]],
    output: Path,
) -> None:
    """Save annotation overlays and a labeled crop batch for manual checking."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    output.mkdir(parents=True, exist_ok=True)
    names = sorted(images)[:: max(1, len(images) // 8)][:8]
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for axis, name in zip(axes.flat, names):
        axis.imshow(images[name].transpose(1, 2, 0))
        for box in boxes[name]:
            left, top, _, _ = box.bounds
            axis.add_patch(
                Rectangle((left, top), box.width, box.height, fill=False, ec="orange", lw=2)
            )
        axis.set_title(name.replace("obj_", ""), fontsize=7)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output / "annotation_overlay.png", dpi=110)
    plt.close(figure)

    figure, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for line, label in enumerate((1, 0)):
        chosen = [r for r in rows if r["label"] == label]
        chosen = chosen[:: max(1, len(chosen) // 8)][:8]
        for axis, row in zip(axes[line], chosen):
            image, size = images[row["source_image"]], row["crop_size"]
            left = window_start(row["x_px"], size, image.shape[2])
            top = window_start(row["y_px"], size, image.shape[1])
            axis.imshow(image[:, top : top + size, left : left + size].transpose(1, 2, 0))
            axis.set_title("1 whale" if label else "0 non-whale", fontsize=9)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output / "crop_samples.png", dpi=110)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--negatives-per-image", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images, boxes, excluded = load_sources(args.root)
    if not images:
        raise SystemExit(
            f"No images under {args.root}. Run python -m src.preprocessing.download first."
        )
    rows = build_rows(images, boxes, args.crop_size, args.negatives_per_image, args.seed)
    summary = summarize(rows, excluded, find_duplicate_pairs(images, boxes))
    if summary["leakage_problems"]:
        raise SystemExit("Leakage found:\n" + "\n".join(summary["leakage_problems"]))

    write_records(rows, args.output / "manifest.csv")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    save_figures(rows, images, boxes, args.output / "figures")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
