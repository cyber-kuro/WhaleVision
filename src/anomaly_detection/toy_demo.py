"""Synthetic calm-versus-whitecaps illustration.

Usage: python -m src.anomaly_detection.toy_demo

The scenes are drawn, not photographed, so this shows how the detector behaves.
It is NOT a benchmark and says nothing about accuracy on satellite imagery.
Objects are drawn at 0.5 m/px. An earlier version drew them at 0.3 m/px, where
whales (about 48 px) nearly filled the 51 px window and 0 of 6 were found at
this quantile; the scene was redrawn and the quantile was not changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

from .candidates import save_candidates
from .detector import DetectorConfig, detect_candidates
from .visualization import save_overlay

SIZE = 900
# (row, column, heading in degrees)
WHALES = (
    (150, 220, 20),
    (300, 650, 75),
    (470, 180, 120),
    (560, 480, 40),
    (720, 730, 150),
    (780, 300, 95),
)
MATCH_RADIUS_PX = 40
CONFIG = DetectorConfig(kernel_size=51, quantile=0.999, min_area_px=6)
SEEDS = (7, 1, 2, 3, 4)
CONDITIONS = {"calm": 0, "whitecaps": 70}


def make_scene(whitecaps: int, seed: int) -> np.ndarray:
    """Draw water, six whales, a boat, a buoy, and optional whitecaps."""
    rng = np.random.default_rng(seed)

    def texture(sigma):
        noise = gaussian_filter(rng.standard_normal((SIZE, SIZE)), sigma)
        return noise / noise.std()

    waves = 0.012 * texture((2, 5)) + 0.02 * texture(60)
    image = np.array([0.10, 0.24, 0.34]) + waves[..., None] * np.array([0.8, 1.0, 1.1])
    image = image + 0.004 * rng.standard_normal((SIZE, SIZE, 3))
    rows, columns = np.mgrid[:SIZE, :SIZE]

    def blob(base, row, column, a, b, degrees, color, alpha, soft=1.2):
        t = np.deg2rad(degrees)
        u = (columns - column) * np.cos(t) + (rows - row) * np.sin(t)
        v = -(columns - column) * np.sin(t) + (rows - row) * np.cos(t)
        shape = ((u / a) ** 2 + (v / b) ** 2 < 1).astype(float)
        weight = (gaussian_filter(shape, soft) * alpha)[..., None]
        return base * (1 - weight) + np.array(color) * weight

    for row, column, degrees in WHALES:
        t = np.deg2rad(degrees)
        image = blob(image, row, column, 14, 4, degrees, (0.30, 0.36, 0.38), 0.8)
        tail = (row - 15 * np.sin(t), column - 15 * np.cos(t))
        image = blob(image, *tail, 3, 5, degrees, (0.28, 0.34, 0.37), 0.8)
    image = blob(image, 120, 760, 18, 5, 10, (0.85, 0.85, 0.82), 0.95)
    image = blob(image, 640, 90, 2, 2, 0, (0.9, 0.5, 0.1), 0.95)
    for _ in range(whitecaps):
        row, column = rng.uniform(10, SIZE - 10, 2)
        image = blob(
            image, row, column,
            rng.uniform(3, 8), rng.uniform(1, 2.2), rng.normal(0, 15),
            (0.9, 0.93, 0.94), rng.uniform(0.4, 0.9), 0.9,
        )
    return np.clip(image, 0, 1).transpose(2, 0, 1)


def score(candidates: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count whales with a candidate within the radius, and unmatched candidates."""
    found: set[int] = set()
    unmatched = 0
    for row in candidates:
        distances = [np.hypot(row["y_px"] - y, row["x_px"] - x) for y, x, _ in WHALES]
        nearest = int(np.argmin(distances))
        if distances[nearest] < MATCH_RADIUS_PX:
            found.add(nearest)
        else:
            unmatched += 1
    return {"whales_found": len(found), "unmatched_candidates": unmatched}


def run(output: Path) -> dict[str, Any]:
    """Run every condition and seed, saving candidates and one overlay each."""
    results: dict[str, Any] = {}
    for name, whitecaps in CONDITIONS.items():
        scenes = []
        for seed in SEEDS:
            scene_id = f"toy_{name}_s{seed}"
            image = make_scene(whitecaps, seed)
            detected = detect_candidates(image, scene_id, CONFIG)
            save_candidates(detected.candidates, output / f"{scene_id}.csv")
            if seed == SEEDS[0]:
                save_overlay(
                    image, detected.anomaly_map, detected.candidates,
                    output / f"{scene_id}.png",
                )
            scenes.append(
                {"seed": seed, **score(detected.candidates),
                 "seconds": round(detected.seconds, 3)}
            )
        results[name] = {
            "scenes": scenes,
            "whales_found": sum(s["whales_found"] for s in scenes),
            "whales_drawn": len(WHALES) * len(SEEDS),
            "unmatched_per_scene": sum(s["unmatched_candidates"] for s in scenes) / len(SEEDS),
        }
    results["config"] = {**detected.config, "match_radius_px": MATCH_RADIUS_PX}
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/toy_demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
