"""Candidate models, baseline and metrics for surplus prediction.

Models:
- Same-weekday-last-week baseline (naive forecast, no fitting)
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from training.surplus_predictor.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

SNAPSHOT_EARLY_MINUTES = 120

MODEL_NAMES = ["linear_regression", "random_forest", "xgboost"]

# Names of the two naive baselines. They are never selected as a trained model.
BASELINE_LAST_WEEK = "baseline_same_weekday_last_week"
BASELINE_ANALYTICAL = "analytical_progress_inverse"
BASELINE_NAMES = [BASELINE_LAST_WEEK, BASELINE_ANALYTICAL]

# Assumptions of the analytical baseline. They match the generator's assumed sales curve.
ANALYTICAL_SELLING_WINDOW_MINUTES = 480.0
ANALYTICAL_PROGRESS_MIN = 0.05
ANALYTICAL_PROGRESS_MAX = 0.98


@dataclass(frozen=True)
class Metrics:
    mae: float
    rmse: float
    r2: float
    row_count: int

    def as_dict(self) -> dict:
        return {
            "mae": round(float(self.mae), 4),
            "rmse": round(float(self.rmse), 4),
            "r2": round(float(self.r2), 4),
            "row_count": int(self.row_count),
        }


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> Metrics:
    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred, dtype=float)
    return Metrics(
        mae=float(mean_absolute_error(y_true_array, y_pred_array)),
        rmse=float(root_mean_squared_error(y_true_array, y_pred_array)),
        r2=float(r2_score(y_true_array, y_pred_array)),
        row_count=int(len(y_true_array)),
    )


def add_snapshot_label(df: pd.DataFrame) -> pd.DataFrame:
    """Label each snapshot as 'early' or 'near_closing' using minutes until closing."""
    labelled = df.copy()
    labelled["snapshot_label"] = np.where(
        labelled["minutes_until_closing"] >= SNAPSHOT_EARLY_MINUTES, "early", "near_closing"
    )
    return labelled


def baseline_same_weekday_last_week(reference: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    """Predict leftover from the same product, weekday and snapshot 7 days earlier.

    Pass the **full history** as `reference`. For every target row this function uses
    only the row dated exactly 7 days earlier (same product and same snapshot type).
    That row is always strictly in the past: current and future outcomes are never used.
    Where no row exists 7 days earlier, the prediction falls back to the stock still on
    the shelf at observation time (prepared_quantity - sold_quantity_at_observation).
    """
    reference = add_snapshot_label(reference)
    target = add_snapshot_label(target)

    lookup = reference[
        ["observation_date", "product_id", "snapshot_label", "final_leftover_quantity"]
    ].copy()
    lookup["observation_date"] = (
        pd.to_datetime(lookup["observation_date"]) + pd.Timedelta(days=7)
    ).dt.strftime("%Y-%m-%d")
    lookup = lookup.rename(columns={"final_leftover_quantity": "baseline_prediction"})
    lookup_key = ["observation_date", "product_id", "snapshot_label"]
    if lookup.duplicated(subset=lookup_key).any():
        raise ValueError(
            "Reference rows are not unique on date, product and snapshot type; "
            "cannot match last week reliably"
        )

    merged = target[["observation_date", "product_id", "snapshot_label", "prepared_quantity",
                     "sold_quantity_at_observation"]].merge(
        lookup, on=lookup_key, how="left"
    )
    fallback = (
        merged["prepared_quantity"] - merged["sold_quantity_at_observation"]
    ).clip(lower=0)
    predictions = merged["baseline_prediction"].fillna(fallback)
    return predictions.to_numpy(dtype=float)


def baseline_analytical_progress_inverse(df: pd.DataFrame) -> np.ndarray:
    """Analytical baseline: estimate leftover from the sales pace so far.

    WARNING: this baseline exploits a simplifying assumption of the synthetic generator.
    The generator assumes a fixed 480-minute selling window and
    sold_at_observation = final_sold * progress * uniform(0.9, 1.1), with
    progress = (480 - minutes_until_closing) / 480. This function inverts that relation:

        estimated_final_sold = sold_quantity_at_observation / progress
        estimated_leftover = max(0, prepared_quantity - estimated_final_sold)

    It uses only prediction-time columns: `prepared_quantity`,
    `sold_quantity_at_observation` and `minutes_until_closing`. It never reads
    `final_sold_quantity` or `final_leftover_quantity`.

    This is a demonstration formula for the synthetic data. Real restaurants do not
    follow a fixed linear sales curve with a known window, so this is not necessarily a
    realistic forecasting method for actual business data.

    Safety rules:
    - progress is clipped to [0.05, 0.98], so a zero or out-of-range progress never
      divides by zero.
    - if `minutes_until_closing` is missing or not finite, the function falls back to
      the stock still on the shelf at observation time.
    - sold so far is clipped to [0, prepared_quantity], so a sell-out gives leftover 0.
    - the output is clipped at 0 (leftover cannot be negative).
    """
    prepared = pd.to_numeric(df["prepared_quantity"], errors="coerce").to_numpy(dtype=float)
    sold = pd.to_numeric(df["sold_quantity_at_observation"], errors="coerce").to_numpy(
        dtype=float
    )
    minutes = pd.to_numeric(df["minutes_until_closing"], errors="coerce").to_numpy(dtype=float)

    prepared = np.where(np.isfinite(prepared), prepared, 0.0)
    prepared = np.clip(prepared, 0.0, None)
    sold = np.where(np.isfinite(sold), sold, 0.0)
    sold = np.clip(sold, 0.0, prepared)

    fallback = np.clip(prepared - sold, 0.0, None)
    valid_minutes = np.isfinite(minutes)
    safe_minutes = np.where(valid_minutes, minutes, 0.0)
    raw_progress = (ANALYTICAL_SELLING_WINDOW_MINUTES - safe_minutes) / (
        ANALYTICAL_SELLING_WINDOW_MINUTES
    )
    progress = np.clip(raw_progress, ANALYTICAL_PROGRESS_MIN, ANALYTICAL_PROGRESS_MAX)
    estimated_final_sold = np.clip(sold / progress, 0.0, prepared)
    estimate = np.clip(prepared - estimated_final_sold, 0.0, None)
    return np.where(valid_minutes, estimate, fallback).astype(float)


def build_preprocessor() -> ColumnTransformer:
    """One-hot encode categorical features and pass numeric features through."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )


def _make_linear_regression(seed: int):
    return LinearRegression()


def _make_random_forest(seed: int):
    return RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,
    )


def _make_xgboost(seed: int):
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "xgboost is not installed. Install it with: pip install 'xgboost>=2.0'"
        ) from exc

    return XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )


def build_model(name: str, seed: int = 42) -> Pipeline:
    """Build an untrained pipeline for the named model."""
    factories = {
        "linear_regression": _make_linear_regression,
        "random_forest": _make_random_forest,
        "xgboost": _make_xgboost,
    }
    if name not in factories:
        raise ValueError(f"Unknown model name: {name}. Choose from {MODEL_NAMES}")
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", factories[name](seed)),
        ]
    )


def fit_model(model: Pipeline, train: pd.DataFrame) -> Pipeline:
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    return model


def predict_surplus(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Predict final leftover. Negative values are clipped to zero (leftover cannot be negative)."""
    raw = model.predict(df[FEATURE_COLUMNS])
    return np.clip(np.asarray(raw, dtype=float), 0.0, None)


def baseline_predictions(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Return predictions of every baseline for the rows in `df`."""
    predictions = {BASELINE_ANALYTICAL: baseline_analytical_progress_inverse(df)}
    if reference is not None:
        predictions[BASELINE_LAST_WEEK] = baseline_same_weekday_last_week(reference, df)
    return predictions


def evaluate_predictions(
    df: pd.DataFrame, predictions: np.ndarray
) -> Metrics:
    return compute_metrics(df[TARGET_COLUMN], predictions)
