"""Surplus prediction experiment runner.

Steps:
1. Generate (or read) the synthetic dataset and validate it.
2. Split by date into chronological train / validation / test sets.
3. Score the same-weekday-last-week baseline on validation and test.
4. Train Linear Regression, Random Forest and XGBoost. Compare on validation MAE.
5. Select the best model by validation MAE, then score it once on the held-out test set.
6. Save the selected model artifact, metadata and metrics. MLflow logging is optional.

All numbers come from synthetic data and are a demonstration only.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from training.surplus_predictor.generator import (
    DEFAULT_N_DAYS,
    DEFAULT_SEED,
    DEFAULT_START_DATE,
    generate_synthetic_dataset,
)
from training.surplus_predictor.models import (
    MODEL_NAMES,
    baseline_predictions,
    build_model,
    evaluate_predictions,
    fit_model,
    predict_surplus,
)
from training.surplus_predictor.schema import DATA_SOURCE_LABEL, FEATURE_COLUMNS, TARGET_COLUMN
from training.surplus_predictor.split import chronological_split
from training.surplus_predictor.validation import validate_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "processed" / "synthetic_surplus.csv"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "models"
DEFAULT_METRICS_PATH = REPO_ROOT / "evaluation" / "reports" / "surplus_experiment.json"
ARTIFACT_VERSION = "v1"
SELECTION_METRIC = "mae"


def _log_to_mlflow(summary: dict, metadata_path: Path, model_path: Path) -> dict:
    """Log the experiment to local MLflow when MLflow is installed."""
    try:
        import mlflow
    except ImportError:
        return {"used": False, "reason": "mlflow is not installed in this environment"}

    try:
        mlflow.set_experiment("surplus_prediction")
        with mlflow.start_run(run_name=f"surplus_{ARTIFACT_VERSION}"):
            mlflow.log_params(
                {
                    "seed": summary["seed"],
                    "data_source": summary["data_source"],
                    "selected_model": summary["selected_model"],
                    "split_fraction": summary["split_fraction"],
                }
            )
            for name, scores in summary["validation_metrics"].items():
                mlflow.log_metric(f"validation_{name}_{SELECTION_METRIC}", scores[SELECTION_METRIC])
            test_metrics = summary["test_metrics"]["selected_model"]
            for metric_name in ("mae", "rmse", "r2"):
                mlflow.log_metric(f"test_selected_{metric_name}", test_metrics[metric_name])
            mlflow.log_artifact(str(metadata_path))
            return {"used": True, "reason": None}
    except Exception as exc:  # pragma: no cover - depends on local MLflow setup
        return {"used": False, "reason": f"MLflow logging failed: {exc}"}


def run_experiment(
    seed: int = DEFAULT_SEED,
    start_date: str = DEFAULT_START_DATE,
    n_days: int = DEFAULT_N_DAYS,
    data_path: Path | str | None = DEFAULT_DATA_PATH,
    artifacts_dir: Path | str | None = DEFAULT_ARTIFACTS_DIR,
    metrics_path: Path | str | None = DEFAULT_METRICS_PATH,
    version: str = ARTIFACT_VERSION,
) -> dict:
    """Run the full surplus experiment and return a summary dict."""
    dataset = generate_synthetic_dataset(seed=seed, start_date=start_date, n_days=n_days)
    validation = validate_dataset(dataset)
    if not validation.is_valid:
        raise ValueError("Synthetic dataset failed validation: " + "; ".join(validation.errors))

    if data_path is not None:
        data_file = Path(data_path)
        data_file.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(data_file, index=False)

    split = chronological_split(dataset)
    if split.train.empty or split.validation.empty or split.test.empty:
        raise ValueError("Chronological split produced an empty part")

    validation_metrics: dict[str, dict] = {}
    test_metrics: dict[str, dict] = {}

    # Last-week baseline gets the full history as reference. It only reads rows dated
    # exactly 7 days before each target row, so current and future outcomes are never used.
    # The analytical baseline reads prediction-time columns only.
    for name, predictions in baseline_predictions(split.validation, dataset).items():
        validation_metrics[name] = evaluate_predictions(split.validation, predictions).as_dict()
    for name, predictions in baseline_predictions(split.test, dataset).items():
        test_metrics[name] = evaluate_predictions(split.test, predictions).as_dict()

    fitted_models: dict[str, object] = {}
    for name in MODEL_NAMES:
        model = build_model(name, seed=seed)
        fit_model(model, split.train)
        predictions = predict_surplus(model, split.validation)
        validation_metrics[name] = evaluate_predictions(split.validation, predictions).as_dict()
        fitted_models[name] = model

    # Selection uses validation MAE only. The test set is not used here.
    selected_model = min(
        MODEL_NAMES, key=lambda name: validation_metrics[name][SELECTION_METRIC]
    )
    selected_test_predictions = predict_surplus(fitted_models[selected_model], split.test)
    test_metrics["selected_model"] = evaluate_predictions(
        split.test, selected_test_predictions
    ).as_dict()

    artifact_dir = Path(artifacts_dir) / "surplus" / version
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    metadata_path = artifact_dir / "metadata.json"
    joblib.dump(fitted_models[selected_model], model_path)

    metadata = {
        "model_name": "surplus_predictor",
        "version": version,
        "selected_model": selected_model,
        "data_source": DATA_SOURCE_LABEL,
        "data_notice": "Synthetic data - demonstration only. Not real-world validation.",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "start_date": start_date,
        "n_days": n_days,
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "selection_metric": SELECTION_METRIC,
        "selection_rule": "lowest validation MAE among trained models; test set not used for selection",
        "baselines": {
            "baseline_same_weekday_last_week": (
                "Actual leftover of the same product, weekday and snapshot 7 days earlier; "
                "fallback to remaining stock at observation."
            ),
            "analytical_progress_inverse": (
                "Exploits the synthetic generator formula: estimated final sold = sold at "
                "observation / progress, with progress = (480 - minutes_until_closing) / 480. "
                "Demonstration formula only; not necessarily realistic for real restaurants."
            ),
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "split": {
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
            "train_dates": [split.train_dates[0], split.train_dates[-1]],
            "validation_dates": [split.validation_dates[0], split.validation_dates[-1]],
            "test_dates": [split.test_dates[0], split.test_dates[-1]],
        },
        "libraries": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "artifact_file": "model.joblib",
    }

    summary = {
        "data_source": DATA_SOURCE_LABEL,
        "data_notice": "Synthetic data - demonstration only. Not real-world validation.",
        "seed": seed,
        "version": version,
        "split_fraction": [0.70, 0.15, 0.15],
        "split": metadata["split"],
        "selected_model": selected_model,
        "selection_metric": SELECTION_METRIC,
        "model_rank_by_validation": sorted(
            MODEL_NAMES, key=lambda name: validation_metrics[name][SELECTION_METRIC]
        ),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "artifact_path": str(model_path),
        "metadata_path": str(metadata_path),
    }

    metadata["mlflow"] = _log_to_mlflow(summary, metadata_path, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if metrics_path is not None:
        metrics_file = Path(metrics_path)
        metrics_file.parent.mkdir(parents=True, exist_ok=True)
        metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic surplus prediction experiment.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--n-days", type=int, default=DEFAULT_N_DAYS)
    parser.add_argument("--version", default=ARTIFACT_VERSION)
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--metrics-path", default=str(DEFAULT_METRICS_PATH))
    args = parser.parse_args()

    summary = run_experiment(
        seed=args.seed,
        start_date=args.start_date,
        n_days=args.n_days,
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        metrics_path=args.metrics_path,
        version=args.version,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
