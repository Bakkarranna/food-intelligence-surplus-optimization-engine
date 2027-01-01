"""Tests for the rolling-origin and repeated-seed stability evaluation."""

from __future__ import annotations

import json

import pytest

from training.surplus_predictor.generator import generate_synthetic_dataset
from training.surplus_predictor.models import BASELINE_NAMES
from training.surplus_predictor.split import chronological_split
from training.surplus_predictor.stability import (
    rolling_origin_folds,
    run_stability_evaluation,
)


@pytest.fixture(scope="module")
def dataset():
    return generate_synthetic_dataset(seed=42, n_days=120)


def test_rolling_origin_folds_expand_and_never_see_future(dataset):
    split = chronological_split(dataset)
    development_end = split.validation_dates[-1]
    folds = rolling_origin_folds(
        dataset, n_folds=3, validation_days=14, development_end_date=development_end
    )
    assert len(folds) == 3

    previous_train_size = 0
    previous_train_end = ""
    for fold in folds:
        assert fold.train_dates[1] < fold.validation_dates[0]
        assert fold.validation_dates[1] <= development_end
        assert fold.validation_dates[1] < split.test_dates[0], "Fold touched test dates"
        assert len(fold.train) > previous_train_size, "Train window must expand"
        if previous_train_end:
            # The old validation block is now inside the expanded training window.
            assert fold.train_dates[1] > previous_train_end
        # No test dates in either part.
        assert not set(fold.train["observation_date"]).intersection(split.test_dates)
        assert not set(fold.validation["observation_date"]).intersection(split.test_dates)
        previous_train_size = len(fold.train)
        previous_train_end = fold.train_dates[1]


def test_rolling_origin_folds_need_enough_dates():
    small = generate_synthetic_dataset(seed=42, n_days=10)
    with pytest.raises(ValueError):
        rolling_origin_folds(small, n_folds=3, validation_days=10)


def test_stability_report_structure_and_no_test_scoring(tmp_path):
    metrics_path = tmp_path / "stability.json"
    report = run_stability_evaluation(
        seeds=[42],
        n_folds=2,
        validation_days=14,
        n_days=60,
        model_names=["linear_regression"],
        metrics_path=metrics_path,
    )

    assert metrics_path.exists()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["data_source"] == "synthetic"
    assert saved["test_dates_scored_here"] is False

    repeated = saved["repeated_seed_validation"]
    assert repeated["seeds"] == [42]
    for name in (*BASELINE_NAMES, "linear_regression"):
        assert name in repeated["summary"]
        assert repeated["summary"][name]["runs"] == 1

    rolling = saved["rolling_origin_validation"]
    assert rolling["n_folds"] == 2
    assert len(rolling["folds"]) == 2
    for fold in rolling["folds"]:
        assert fold["validation_dates"][1] < saved["excluded_test_dates"]["first"]
        for baseline_name in BASELINE_NAMES:
            assert baseline_name in fold["metrics"]
        assert "linear_regression" in fold["metrics"]
        for values in fold["metrics"].values():
            assert values["mae"] >= 0
    for name in (*BASELINE_NAMES, "linear_regression"):
        summary = rolling["summary"][name]
        assert summary["runs"] == 2
        assert summary["mae_min"] <= summary["mae_mean"] <= summary["mae_max"]
        assert summary["mae_range"] == pytest.approx(summary["mae_max"] - summary["mae_min"], abs=1e-4)
    assert report["test_dates_scored_here"] is False
