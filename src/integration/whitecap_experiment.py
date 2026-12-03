"""Experiment 4: add mined rough-water hard negatives to arm C.

Usage: python -m src.integration.whitecap_experiment --models <Experiment 3 folder>
The rules are fixed in docs/WHITECAP_PROTOCOL.md.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import torch

from src.anomaly_detection import DetectorConfig
from src.integration.compare import summarize
from src.integration.compare_resnet import EXPECTED, pool, prepare
from src.integration.hard_negative_experiment import (
    CATEGORIES, load_extras, make_row, names_in, transplanted_rows,
)
from src.integration.robustness_test import (
    control_rows, detect_in_area, share,
)
from src.integration.stress_test import read_result, scores, train
from src.models.transfer import build_resnet18
from src.preprocessing.build_dataset import load_sources
from src.preprocessing.download import RAW_DIR
from src.preprocessing.io import load_image

PER_TRAIN_AREA = 60
HARDEST = 300
RANDOM_OTHERS = 100
PER_VAL_AREA = 10
BAD = "land or cloud or bad image"


def load_areas(csv_path, labels_path, folder):
    """Return usable areas with role, site, label and image path."""
    with open(labels_path, newline="") as handle:
        labels = {r["area"]: r["label"] for r in csv.DictReader(handle)}
    result = []
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            if labels[row["area"]] == BAD:
                continue
            site = row["event"].replace("lake ", "") if row["event"].startswith("lake") else (
                "Ian" if "Ian" in row["event"] else row["event"]
            )
            result.append(
                {**row, "label": labels[row["area"]], "site": site,
                 "path": folder / f"{row['area']}.png"}
            )
    return result


def mine(candidates, model, device, root, hardest, others, seed):
    """Keep the hardest candidates and some random ones, as not-whale rows."""
    result = scores(model, candidates, root, device)
    ranked = sorted(candidates, key=lambda r: -result[r["candidate_id"]])
    top, rest = ranked[:hardest], ranked[hardest:]
    random.Random(seed).shuffle(rest)
    return top + rest[:others]


def area_candidates(areas, images, config, limit):
    """Detector candidates for each area, strongest first, up to limit per area."""
    rows = []
    for area in areas:
        _, found = detect_in_area(images[area["area"]], area["path"], area["area"], config)
        rows += found[:limit]
    return rows


def load_model(path, device):
    saved = torch.load(path, map_location="cpu")
    model = build_resnet18()
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device), saved["threshold"], DetectorConfig(**saved["detector"])


def water_result(model, threshold, config, areas, images, root, device):
    """Flagged, scored and kept candidates for each test area."""
    out = []
    for area in areas:
        flagged, rows = detect_in_area(images[area["area"]], area["path"], area["area"], config)
        kept = sum(p >= threshold for p in scores(model, rows, root, device).values())
        out.append({"site": area["site"], "label": area["label"], "flagged": flagged,
                    "scored": len(rows), "kept": kept})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--areas-csv", type=Path, default=Path("data/processed/rough_areas.csv"))
    parser.add_argument("--labels", type=Path, default=Path("data/processed/area_labels_claude.csv"))
    parser.add_argument("--areas", type=Path, default=Path("data/processed/areas"))
    parser.add_argument("--extras", type=Path, default=Path("data/processed/extra_negatives"))
    parser.add_argument("--sugam", type=Path, default=Path("data/processed/hard_negatives"))
    parser.add_argument("--work", type=Path, default=Path("data/processed/whitecap_work"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output = args.output / "whitecap_experiment"
    output.mkdir(parents=True, exist_ok=True)
    areas = load_areas(args.areas_csv, args.labels, args.areas)
    images = {a["area"]: load_image(a["path"]) for a in areas}
    print(len(areas), "usable areas", flush=True)
    extras = load_extras(args.extras)
    sugam = [make_row(p, f"sugam_{p.stem}", 0) for p in sorted(args.sugam.glob("*.png"))]
    real_images, boxes, _ = load_sources(args.root)
    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        if pool([data[name] for data in prepared]) != expected:
            raise SystemExit(f"{name} differs from Experiment 1")
    print("Candidates match Experiment 1. Device:", device, flush=True)

    train_areas = [a for a in areas if a["role"] == "train"]
    val_areas = [a for a in areas if a["role"] == "val"]
    test_areas = [a for a in areas if a["role"] == "test"]
    results = {"C": [], "E": []}
    for data in prepared:
        fold = data["fold"]
        path = output / f"fold{fold}.json"
        result = read_result(path)
        if result is None:
            c_model, c_threshold, config = load_model(
                args.models / f"resnet18_armC_fold{fold}.pt", device
            )
            test_names = sorted(data["test_boxes"])
            train_names = names_in(data["train"])
            val_names = sorted(set(real_images) - set(train_names) - set(test_names))
            whales = {
                s: transplanted_rows(
                    real_images, boxes, n, extras[s]["plain"],
                    args.work / f"whales_fold{fold}_{s}", 42,
                )
                for s, n in (("train", train_names), ("val", val_names), ("test", test_names))
            }
            extra = {s: [r for c in CATEGORIES for r in extras[s][c]] for s in ("train", "val")}
            train_rows = data["train"] + extra["train"] + sugam + whales["train"]
            val_rows = data["val"] + extra["val"] + whales["val"]
            mined = mine(
                area_candidates(train_areas, images, config, PER_TRAIN_AREA), c_model, device,
                args.root, HARDEST, RANDOM_OTHERS, 42,
            )
            val_candidates = area_candidates(val_areas, images, config, 100)
            val_scores = scores(c_model, val_candidates, args.root, device)
            by_area = {}
            for r in sorted(val_candidates, key=lambda r: -val_scores[r["candidate_id"]]):
                by_area.setdefault(r["scene_id"], []).append(r)
            val_hard = [r for rows in by_area.values() for r in rows[:PER_VAL_AREA]]
            e_model, e_threshold = train(
                {"train": train_rows + mined, "val": val_rows + val_hard}, args.root, device
            )
            control = control_rows(
                real_images, boxes, test_names, extras, args.work / f"control_fold{fold}"
            )
            result = {"fold": fold, "mined": len(mined), "val_hard": len(val_hard)}
            for arm, model, threshold in (
                ("C", c_model, c_threshold), ("E", e_model, e_threshold)
            ):
                test = scores(model, data["test"], args.root, device)
                kept = [r for r in data["test"] if test[r["candidate_id"]] >= threshold]
                called = {}
                for key, rows in {
                    **{c: extras["test"][c] for c in CATEGORIES},
                    "transplanted": whales["test"], **control,
                }.items():
                    called[key] = [
                        sum(p >= threshold for p in scores(model, rows, args.root, device).values()),
                        len(rows),
                    ]
                result[arm] = {
                    "threshold": threshold,
                    "zenodo": summarize(kept, data["test_boxes"]), "called": called,
                    "areas": water_result(
                        model, threshold, config, test_areas, images, args.root, device
                    ),
                }
            torch.save(
                {"model_state_dict": e_model.state_dict(), "threshold": e_threshold,
                 "detector": config.__dict__},
                output / f"resnet18_armE_fold{fold}.pt",
            )
            path.write_text(json.dumps(result))
        for arm in ("C", "E"):
            results[arm].append(result[arm])
            lake = [w for w in result[arm]["areas"]
                    if w["site"] == "Great Slave" and w["label"] == "whitecaps"]
            z = result[arm]["zenodo"]
            print(
                f"fold {fold} arm {arm}: whales {z['whales_found']}/{z['whales']} false alarms "
                f"{z['false_alarms']} | Great Slave whitecaps kept "
                f"{sum(w['kept'] for w in lake)}/{sum(w['scored'] for w in lake)} | boats "
                f"{result[arm]['called']['boat']} transplanted whales "
                f"{result[arm]['called']['transplanted']}", flush=True,
            )

    summary = {}
    for arm, runs in results.items():
        sites = {}
        for site, label in sorted({(w["site"], w["label"]) for r in runs for w in r["areas"]}):
            rows = [w for r in runs for w in r["areas"] if (w["site"], w["label"]) == (site, label)]
            sites[f"{site} / {label}"] = {
                "flagged": sum(w["flagged"] for w in rows),
                "kept": sum(w["kept"] for w in rows), "scored": sum(w["scored"] for w in rows),
                "kept_percent": share(
                    [sum(w["kept"] for w in rows), sum(w["scored"] for w in rows)]
                ),
            }
        summary[arm] = {
            **pool([r["zenodo"] for r in runs]),
            "called": {
                key: [sum(r["called"][key][0] for r in runs), sum(r["called"][key][1] for r in runs)]
                for key in runs[0]["called"]
            },
            "sites": sites,
            "lake_whitecap_percent_per_fold": [
                share([
                    sum(w["kept"] for w in r["areas"]
                        if (w["site"], w["label"]) == ("Great Slave", "whitecaps")),
                    sum(w["scored"] for w in r["areas"]
                        if (w["site"], w["label"]) == ("Great Slave", "whitecaps")),
                ])
                for r in runs
            ],
        }
    c, e = summary["C"], summary["E"]
    rate = lambda s: s["called"]["transplanted"][0] / s["called"]["transplanted"][1]
    e["helps"] = (
        sum(
            x is not None and y is not None and y < x
            for x, y in zip(c["lake_whitecap_percent_per_fold"],
                            e["lake_whitecap_percent_per_fold"])
        ) >= 4
        and e["whales_found"] >= 224
        and e["called"]["boat"][0] <= c["called"]["boat"][0] + 5
        and rate(e) >= rate(c) - 0.05
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
