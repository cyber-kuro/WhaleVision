"""Tests for validation threshold analysis."""

from pathlib import Path

import pytest

from src.evaluation.thresholding import (
    apply_threshold,
    plot_precision_recall_curve,
    plot_threshold_metrics,
    select_threshold_for_min_recall,
    sweep_thresholds,
)


def test_apply_threshold() -> None:
    probabilities = [0.20, 0.50, 0.51, 0.90]

    assert apply_threshold(probabilities, 0.50) == [0, 1, 1, 1]


def test_threshold_sweep_matches_hand_calculation() -> None:
    y_true = [1, 1, 0, 0]
    probabilities = [0.90, 0.60, 0.70, 0.20]

    rows = sweep_thresholds(
        y_true,
        probabilities,
        thresholds=[0.50, 0.65, 0.80],
    )

    at_050 = rows[0]
    assert at_050["tp"] == 2
    assert at_050["fp"] == 1
    assert at_050["fn"] == 0
    assert at_050["tn"] == 1
    assert at_050["precision"] == pytest.approx(2 / 3)
    assert at_050["recall"] == pytest.approx(1.0)
    assert at_050["f1"] == pytest.approx(0.8)


def test_select_threshold_protects_minimum_recall() -> None:
    y_true = [1, 1, 0, 0]
    probabilities = [0.90, 0.60, 0.70, 0.20]

    rows = sweep_thresholds(
        y_true,
        probabilities,
        thresholds=[0.50, 0.65, 0.80],
    )

    selected = select_threshold_for_min_recall(rows, min_recall=0.90)

    assert selected["threshold"] == pytest.approx(0.50)
    assert selected["recall"] >= 0.90


def test_threshold_plots_are_created(tmp_path: Path) -> None:
    rows = sweep_thresholds(
        [1, 1, 0, 0],
        [0.90, 0.60, 0.70, 0.20],
        thresholds=[0.50, 0.65, 0.80],
    )

    threshold_plot = plot_threshold_metrics(
        rows,
        tmp_path / "threshold_metrics.png",
    )
    pr_plot = plot_precision_recall_curve(
        rows,
        tmp_path / "precision_recall.png",
    )

    assert threshold_plot.exists()
    assert pr_plot.exists()
    assert threshold_plot.stat().st_size > 0
    assert pr_plot.stat().st_size > 0
