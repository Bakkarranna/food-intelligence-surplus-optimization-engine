"""Tests for baseline, candidate models, experiment outputs and prediction validity."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from training.surplus_predictor.experiment import run_experiment
from training.surplus_predictor.generator import generate_synthetic_dataset
from training.surplus_predictor.models import (
    BASELINE_ANALYTICAL,
    BASELINE_LAST_WEEK,
    BASELINE_NAMES,
    MODEL_NAMES,
    baseline_analytical_progress_inverse,
    baseline_same_weekday_last_week,
    build_model,
    evaluate_predictions,
    fit_model,
    predict_surplus,
)
from training.surplus_predictor.schema import FEATURE_COLUMNS, TARGET_COLUMN
from training.surplus_predictor.split import chronological_split


@pytest.fixture(scope="module")
def split():
    df = generate_synthetic_dataset(seed=42, n_days=45)
    return chronological_split(df)


def test_baseline_uses_last_week_and_stays_valid(split):
    full = pd.concat([split.train, split.validation, split.test], ignore_index=True)
    predictions = baseline_same_weekday_last_week(full, split.validation)
    assert len(predictions) == len(split.validation)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()

    metrics = evaluate_predictions(split.validation, predictions)
    assert metrics.mae >= 0
    assert metrics.rmse >= 0
    assert metrics.row_count == len(split.validation)


def test_baseline_ignores_current_and_future_outcomes():
    full = generate_synthetic_dataset(seed=42, n_days=30)
    target_date = full["observation_date"].max()
    target = full[full["observation_date"] == target_date].copy()

    original = baseline_same_weekday_last_week(full, target)
    tampered = full.copy()
    # Change the target rows' own outcome and every later or equal date outcome.
    tampered.loc[tampered["observation_date"] >= target_date, "final_leftover_quantity"] = 9999
    after = baseline_same_weekday_last_week(tampered, target)
    assert np.allclose(original, after)

    # The matched value must equal the row from exactly 7 days earlier.
    previous_date = (pd.to_datetime(target_date) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    previous = full[full["observation_date"] == previous_date]
    for row, prediction in zip(target.to_dict("records"), original, strict=True):
        label = "early" if row["minutes_until_closing"] >= 120 else "near_closing"
        match = previous[
            (previous["product_id"] == row["product_id"])
            & (
                np.where(previous["minutes_until_closing"] >= 120, "early", "near_closing")
                == label
            )
        ]
        assert len(match) == 1
        assert prediction == float(match["final_leftover_quantity"].iloc[0])


def test_baseline_rejects_duplicate_reference_rows():
    frame = pd.DataFrame(
        [
            {
                "observation_date": "2025-01-06",
                "product_id": "P001",
                "minutes_until_closing": 200,
                "prepared_quantity": 50,
                "sold_quantity_at_observation": 30,
                "final_leftover_quantity": 5,
            }
        ]
    )
    duplicated = pd.concat([frame, frame], ignore_index=True)
    target = frame.assign(observation_date="2025-01-13")
    with pytest.raises(ValueError):
        baseline_same_weekday_last_week(duplicated, target)


def test_baseline_uses_previous_week_value_when_available():
    rows = []
    for day, leftover in (("2025-01-06", 7), ("2025-01-07", 3), ("2025-01-13", 99)):
        rows.append(
            {
                "observation_date": day,
                "product_id": "P001",
                "snapshot_label": "early",
                "minutes_until_closing": 200,
                "prepared_quantity": 50,
                "sold_quantity_at_observation": 30,
                "final_leftover_quantity": leftover,
            }
        )
    frame = pd.DataFrame(rows)
    reference = frame[frame["observation_date"] == "2025-01-06"]
    target = frame[frame["observation_date"] == "2025-01-13"]
    predictions = baseline_same_weekday_last_week(reference, target)
    assert predictions.tolist() == [7.0]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_fits_and_returns_valid_predictions(split, name):
    model = build_model(name, seed=42)
    fit_model(model, split.train)
    predictions = predict_surplus(model, split.validation)

    assert predictions.shape == (len(split.validation),)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all(), "Predictions must not be negative"

    metrics = evaluate_predictions(split.validation, predictions)
    assert math.isfinite(metrics.mae) and metrics.mae > 0
    assert math.isfinite(metrics.rmse) and metrics.rmse > 0
    assert math.isfinite(metrics.r2)


def test_model_does_not_use_target_columns(split):
    model = build_model("linear_regression", seed=42)
    fit_model(model, split.train)
    # Change only the target column in the input rows. Predictions must not change.
    changed = split.validation.copy()
    changed[TARGET_COLUMN] = 0
    original = predict_surplus(model, split.validation)
    modified = predict_surplus(model, changed)
    assert np.allclose(original, modified)
    assert set(FEATURE_COLUMNS).isdisjoint({TARGET_COLUMN, "final_sold_quantity"})


def test_analytical_baseline_uses_only_prediction_time_columns():
    # Input frame has no target columns at all. The function must still work.
    frame = pd.DataFrame(
        {
            "prepared_quantity": [100, 50, 80],
            "sold_quantity_at_observation": [40, 50, 0],
            "minutes_until_closing": [180, 60, 240],
        }
    )
    predictions = baseline_analytical_progress_inverse(frame)
    assert predictions.shape == (3,)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()
    # 100 - 40 / 0.625 = 36; sell-out gives 0; no sales gives 80.
    assert predictions[0] == pytest.approx(36.0)
    assert predictions[1] == pytest.approx(0.0)
    assert predictions[2] == pytest.approx(80.0)


def test_analytical_baseline_ignores_target_values():
    frame = pd.DataFrame(
        {
            "prepared_quantity": [60, 45],
            "sold_quantity_at_observation": [30, 20],
            "minutes_until_closing": [120, 90],
        }
    )
    original = baseline_analytical_progress_inverse(frame)
    tampered = frame.assign(final_leftover_quantity=999, final_sold_quantity=999)
    assert np.array_equal(original, baseline_analytical_progress_inverse(tampered))


def test_analytical_baseline_handles_boundary_conditions():
    frame = pd.DataFrame(
        {
            "prepared_quantity": [10, 10, 10, 10, 10, 0],
            "sold_quantity_at_observation": [0, 10, 25, -3, 4, 0],
            # zero progress window, past closing, invalid values, missing value
            "minutes_until_closing": [480, 600, -30, 0, np.nan, 120],
        }
    )
    predictions = baseline_analytical_progress_inverse(frame)
    assert predictions.shape == (6,)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()
    assert (predictions <= frame["prepared_quantity"].to_numpy()).all()
    # sold above prepared is clipped to a sell-out.
    assert predictions[2] == pytest.approx(0.0)
    # negative sold is clipped to zero, so estimated leftover equals prepared.
    assert predictions[3] == pytest.approx(10.0)
    # missing minutes fall back to remaining stock at observation.
    assert predictions[4] == pytest.approx(6.0)
    assert predictions[5] == pytest.approx(0.0)


def test_analytical_baseline_on_generated_split_is_valid(split):
    predictions = baseline_analytical_progress_inverse(split.validation)
    assert len(predictions) == len(split.validation)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()
    assert (predictions <= split.validation["prepared_quantity"].to_numpy() + 1e-9).all()
    metrics = evaluate_predictions(split.validation, predictions)
    assert metrics.mae > 0
    assert metrics.row_count == len(split.validation)
    assert BASELINE_ANALYTICAL in BASELINE_NAMES
    assert BASELINE_LAST_WEEK in BASELINE_NAMES


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        build_model("not_a_model")


def test_run_experiment_writes_outputs(tmp_path):
    artifacts_dir = tmp_path / "artifacts"
    metrics_path = tmp_path / "metrics.json"
    data_path = tmp_path / "data.csv"

    summary = run_experiment(
        seed=42,
        n_days=45,
        data_path=data_path,
        artifacts_dir=artifacts_dir,
        metrics_path=metrics_path,
    )

    assert data_path.exists()
    assert metrics_path.exists()
    model_path = artifacts_dir / "surplus" / summary["version"] / "model.joblib"
    metadata_path = artifacts_dir / "surplus" / summary["version"] / "metadata.json"
    assert model_path.exists()
    assert metadata_path.exists()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["data_source"] == "synthetic"
    assert saved["selected_model"] in MODEL_NAMES
    # Selected model has the lowest validation MAE.
    validations = saved["validation_metrics"]
    best_mae = min(validations[name]["mae"] for name in MODEL_NAMES)
    assert validations[saved["selected_model"]]["mae"] == best_mae
    for name in BASELINE_NAMES:
        assert name in validations
        assert name in saved["test_metrics"]
    assert "selected_model" in saved["test_metrics"]
    assert saved["selected_model"] not in BASELINE_NAMES

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["selected_model"] == saved["selected_model"]
    assert "final_leftover_quantity" not in metadata["feature_columns"]
    assert "final_sold_quantity" not in metadata["feature_columns"]
