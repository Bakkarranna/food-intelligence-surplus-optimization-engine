"""Stability evaluation for the surplus prediction baseline.

Two additional checks, separate from the held-out test result:
1. Repeated-seed validation: regenerate the synthetic dataset with several seeds and
   score every model on the validation part of the same chronological split.
2. Rolling-origin validation: expanding-window folds inside the development period
   (train + validation dates only). The held-out test dates are never scored here.

The held-out test result in evaluation/reports/surplus_experiment.json stays the
single official test result. Nothing here is used to tune models.

All numbers come from synthetic data and are a demonstration only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from training.surplus_predictor.generator import (
    DEFAULT_N_DAYS,
    DEFAULT_START_DATE,
    generate_synthetic_dataset,
)
from training.surplus_predictor.models import (
    BASELINE_NAMES,
    MODEL_NAMES,
    baseline_predictions,
    build_model,
    evaluate_predictions,
    fit_model,
    predict_surplus,
)
from training.surplus_predictor.schema import DATA_SOURCE_LABEL
from training.surplus_predictor.split import chronological_split
from training.surplus_predictor.validation import validate_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STABILITY_PATH = REPO_ROOT / "evaluation" / "reports" / "surplus_stability.json"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_N_FOLDS = 4
DEFAULT_FOLD_VALIDATION_DAYS = 21


@dataclass(frozen=True)
class RollingOriginFold:
    fold: int
    train: pd.DataFrame
    validation: pd.DataFrame
    train_dates: tuple[str, str]
    validation_dates: tuple[str, str]


def rolling_origin_folds(
    df: pd.DataFrame,
    n_folds: int = DEFAULT_N_FOLDS,
    validation_days: int = DEFAULT_FOLD_VALIDATION_DAYS,
    development_end_date: str | None = None,
) -> list[RollingOriginFold]:
    """Build expanding-window folds, each followed by a later validation block.

    Only dates up to `development_end_date` are used. The training part of every fold
    contains only dates strictly before its validation block.
    """
    if n_folds < 1 or validation_days < 1:
        raise ValueError("n_folds and validation_days must be positive")
    dates = sorted(df["observation_date"].astype(str).unique())
    if development_end_date is not None:
        dates = [value for value in dates if value <= development_end_date]
    needed = n_folds * validation_days + 1
    if len(dates) < needed:
        raise ValueError(
            f"Need at least {needed} dates for {n_folds} folds of "
            f"{validation_days} validation days, got {len(dates)}"
        )

    start = len(dates) - n_folds * validation_days
    ordered = df.sort_values(
        ["observation_date", "product_id", "minutes_until_closing"]
    ).reset_index(drop=True)
    date_strings = ordered["observation_date"].astype(str)

    folds: list[RollingOriginFold] = []
    for index in range(n_folds):
        block_start = start + index * validation_days
        block_end = block_start + validation_days
        train_dates = dates[:block_start]
        validation_dates = dates[block_start:block_end]
        train = ordered[date_strings.isin(train_dates)].reset_index(drop=True)
        validation = ordered[date_strings.isin(validation_dates)].reset_index(drop=True)
        folds.append(
            RollingOriginFold(
                fold=index + 1,
                train=train,
                validation=validation,
                train_dates=(train_dates[0], train_dates[-1]),
                validation_dates=(validation_dates[0], validation_dates[-1]),
            )
        )
    return folds


def _summarize(metric_rows: list[dict]) -> dict:
    maes = np.array([row["mae"] for row in metric_rows], dtype=float)
    rmses = np.array([row["rmse"] for row in metric_rows], dtype=float)
    r2s = np.array([row["r2"] for row in metric_rows], dtype=float)
    return {
        "runs": len(metric_rows),
        "mae_mean": round(float(maes.mean()), 4),
        "mae_std": round(float(maes.std(ddof=1)), 4) if len(maes) > 1 else 0.0,
        "mae_min": round(float(maes.min()), 4),
        "mae_max": round(float(maes.max()), 4),
        "mae_range": round(float(maes.max() - maes.min()), 4),
        "rmse_mean": round(float(rmses.mean()), 4),
        "r2_mean": round(float(r2s.mean()), 4),
    }


def _score_every_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    reference: pd.DataFrame,
    seed: int,
    model_names: tuple[str, ...] | list[str],
) -> dict[str, dict]:
    scores: dict[str, dict] = {}
    for baseline_name, predictions in baseline_predictions(validation, reference).items():
        scores[baseline_name] = evaluate_predictions(validation, predictions).as_dict()
    for name in model_names:
        model = build_model(name, seed=seed)
        fit_model(model, train)
        predictions = predict_surplus(model, validation)
        scores[name] = evaluate_predictions(validation, predictions).as_dict()
    return scores


def run_stability_evaluation(
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
    n_folds: int = DEFAULT_N_FOLDS,
    validation_days: int = DEFAULT_FOLD_VALIDATION_DAYS,
    n_days: int = DEFAULT_N_DAYS,
    start_date: str = DEFAULT_START_DATE,
    model_names: tuple[str, ...] | list[str] = tuple(MODEL_NAMES),
    metrics_path: Path | str | None = DEFAULT_STABILITY_PATH,
) -> dict:
    """Run repeated-seed and rolling-origin validation. The test set is never scored."""
    seeds = list(seeds)
    model_names = list(model_names)
    if not seeds:
        raise ValueError("At least one seed is needed")

    # 1. Repeated seeds, validation part only.
    seed_rows: list[dict] = []
    seed_metrics: dict[str, dict] = {}
    for seed in seeds:
        dataset = generate_synthetic_dataset(seed=seed, start_date=start_date, n_days=n_days)
        check = validate_dataset(dataset)
        if not check.is_valid:
            raise ValueError("Synthetic dataset failed validation: " + "; ".join(check.errors))
        split = chronological_split(dataset)
        scores = _score_every_model(
            split.train, split.validation, dataset, seed, model_names
        )
        seed_metrics[str(seed)] = scores
        seed_rows.append(scores)
        print(f"Seed {seed}: validation MAE " + ", ".join(
            f"{name}={scores[name]['mae']}" for name in scores
        ))

    repeated_summary = {
        name: _summarize([row[name] for row in seed_rows])
        for name in [*BASELINE_NAMES, *model_names]
    }

    # 2. Rolling origin inside the development period (train + validation dates).
    base_seed = seeds[0]
    dataset = generate_synthetic_dataset(seed=base_seed, start_date=start_date, n_days=n_days)
    split = chronological_split(dataset)
    development_end = split.validation_dates[-1]
    folds = rolling_origin_folds(
        dataset,
        n_folds=n_folds,
        validation_days=validation_days,
        development_end_date=development_end,
    )
    fold_rows: list[dict] = []
    fold_metrics_by_model: dict[str, list[dict]] = {
        name: [] for name in [*BASELINE_NAMES, *model_names]
    }
    for fold in folds:
        scores = _score_every_model(
            fold.train, fold.validation, dataset, base_seed, model_names
        )
        for name, metrics in scores.items():
            fold_metrics_by_model[name].append(metrics)
        fold_rows.append(
            {
                "fold": fold.fold,
                "train_dates": list(fold.train_dates),
                "validation_dates": list(fold.validation_dates),
                "train_rows": len(fold.train),
                "validation_rows": len(fold.validation),
                "metrics": scores,
            }
        )
        print(f"Fold {fold.fold} ({fold.validation_dates[0]} to {fold.validation_dates[1]}): MAE "
              + ", ".join(f"{name}={scores[name]['mae']}" for name in scores))

    rolling_summary = {
        name: _summarize(rows) for name, rows in fold_metrics_by_model.items()
    }

    report = {
        "data_source": DATA_SOURCE_LABEL,
        "data_notice": "Synthetic data - demonstration only. Not real-world validation.",
        "purpose": (
            "Stability check only. The official held-out test result stays in "
            "evaluation/reports/surplus_experiment.json and is not changed or used here."
        ),
        "test_dates_scored_here": False,
        "excluded_test_dates": {
            "first": split.test_dates[0],
            "last": split.test_dates[-1],
        },
        "repeated_seed_validation": {
            "seeds": seeds,
            "model_seed": "same as data seed",
            "split": "chronological 70/15/15; validation part scored only",
            "baseline_reference": "full history, last-week row only (strictly past)",
            "summary": repeated_summary,
            "metrics_by_seed": seed_metrics,
        },
        "rolling_origin_validation": {
            "data_seed": base_seed,
            "n_folds": n_folds,
            "validation_days": validation_days,
            "development_end_date": development_end,
            "summary": rolling_summary,
            "folds": fold_rows,
        },
    }

    if metrics_path is not None:
        path = Path(metrics_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stability evaluation on validation data.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--validation-days", type=int, default=DEFAULT_FOLD_VALIDATION_DAYS)
    parser.add_argument("--n-days", type=int, default=DEFAULT_N_DAYS)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--metrics-path", default=str(DEFAULT_STABILITY_PATH))
    args = parser.parse_args()

    report = run_stability_evaluation(
        seeds=args.seeds,
        n_folds=args.n_folds,
        validation_days=args.validation_days,
        n_days=args.n_days,
        start_date=args.start_date,
        metrics_path=args.metrics_path,
    )
    print(json.dumps(
        {
            "repeated_seed_summary": report["repeated_seed_validation"]["summary"],
            "rolling_origin_summary": report["rolling_origin_validation"]["summary"],
            "test_dates_scored_here": report["test_dates_scored_here"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
