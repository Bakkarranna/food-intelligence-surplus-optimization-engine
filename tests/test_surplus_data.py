"""Tests for synthetic data generation, validation, features and splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training.surplus_predictor.generator import generate_synthetic_dataset
from training.surplus_predictor.schema import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)
from training.surplus_predictor.split import chronological_split
from training.surplus_predictor.validation import validate_dataset


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return generate_synthetic_dataset(seed=42, start_date="2025-01-01", n_days=60)


def test_generated_dataset_has_expected_schema(dataset):
    assert list(dataset.columns) == ALL_COLUMNS
    assert len(dataset) > 0
    assert set(dataset["data_source"]) == {"synthetic"}
    result = validate_dataset(dataset)
    assert result.is_valid, result.errors


def test_generator_is_reproducible_with_fixed_seed():
    first = generate_synthetic_dataset(seed=7, n_days=14)
    second = generate_synthetic_dataset(seed=7, n_days=14)
    third = generate_synthetic_dataset(seed=8, n_days=14)
    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(third)


def test_quantity_consistency(dataset):
    assert (dataset["prepared_quantity"] >= 1).all()
    assert (dataset["sold_quantity_at_observation"] >= 0).all()
    assert (dataset["sold_quantity_at_observation"] <= dataset["final_sold_quantity"]).all()
    assert (dataset["final_sold_quantity"] <= dataset["prepared_quantity"]).all()
    assert (
        dataset["final_leftover_quantity"]
        == dataset["prepared_quantity"] - dataset["final_sold_quantity"]
    ).all()
    assert (dataset["final_leftover_quantity"] >= 0).all()


def test_generator_covers_required_cases(dataset):
    assert dataset["category"].nunique() >= 5
    assert (dataset["final_leftover_quantity"] == 0).any(), "Need sold-out product-days"
    assert (dataset["final_leftover_quantity"] > 0).any(), "Need leftover product-days"
    assert dataset["final_leftover_quantity"].nunique() > 5
    assert dataset["closing_time"].nunique() >= 3
    # Early and near-closing snapshots exist for both weekend and weekday.
    early = dataset[dataset["minutes_until_closing"] >= 120]
    near = dataset[dataset["minutes_until_closing"] < 120]
    assert len(early) > 0 and len(near) > 0
    assert dataset["is_weekend"].any() and (~dataset["is_weekend"]).any()


def test_weekend_demand_difference(dataset):
    daily = dataset.drop_duplicates(subset=["observation_date", "product_id"])
    weekend_mean = daily.loc[daily["is_weekend"], "final_sold_quantity"].mean()
    weekday_mean = daily.loc[~daily["is_weekend"], "final_sold_quantity"].mean()
    assert weekend_mean != weekday_mean


def test_feature_target_separation():
    assert set(FEATURE_COLUMNS).isdisjoint(TARGET_COLUMNS)
    for column in FEATURE_COLUMNS:
        assert not column.startswith("final_")
    assert "observation_date" not in FEATURE_COLUMNS
    assert "product_name" not in FEATURE_COLUMNS


def _copy(dataset: pd.DataFrame) -> pd.DataFrame:
    return dataset.copy()


def test_validation_detects_missing_value(dataset):
    broken = _copy(dataset)
    broken.loc[0, "prepared_quantity"] = np.nan
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("missing values" in error for error in result.errors)


def test_validation_detects_negative_and_impossible_quantities(dataset):
    broken = _copy(dataset)
    broken.loc[0, "sold_quantity_at_observation"] = -1
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("Negative" in error for error in result.errors)

    broken = _copy(dataset)
    broken.loc[0, "sold_quantity_at_observation"] = broken.loc[0, "prepared_quantity"] + 5
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("exceeds prepared_quantity" in error for error in result.errors)

    broken = _copy(dataset)
    broken.loc[0, "final_sold_quantity"] = broken.loc[0, "prepared_quantity"] + 5
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("final_sold_quantity exceeds" in error for error in result.errors)


def test_validation_detects_inconsistent_leftover(dataset):
    broken = _copy(dataset)
    broken.loc[0, "final_leftover_quantity"] = broken.loc[0, "final_leftover_quantity"] + 1
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("final_leftover_quantity is not" in error for error in result.errors)


def test_validation_detects_duplicate_observations(dataset):
    broken = pd.concat([dataset, dataset.iloc[[0]]], ignore_index=True)
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("duplicate" in error for error in result.errors)


def test_validation_detects_invalid_dates_and_times(dataset):
    broken = _copy(dataset)
    broken.loc[0, "observation_date"] = "not-a-date"
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("invalid observation_date" in error for error in result.errors)

    broken = _copy(dataset)
    broken.loc[0, "closing_time"] = "25:99"
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("Invalid closing_time" in error for error in result.errors)

    broken = _copy(dataset)
    broken.loc[0, "weekday"] = 9
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("weekday values" in error for error in result.errors)


def test_validation_detects_missing_columns(dataset):
    broken = dataset.drop(columns=["prepared_quantity"])
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("Missing required columns" in error for error in result.errors)


def test_chronological_split_uses_dates_in_order(dataset):
    split = chronological_split(dataset)
    assert len(split.train) > 0 and len(split.validation) > 0 and len(split.test) > 0
    assert len(split.train) + len(split.validation) + len(split.test) == len(dataset)

    train_max = split.train["observation_date"].max()
    val_min = split.validation["observation_date"].min()
    val_max = split.validation["observation_date"].max()
    test_min = split.test["observation_date"].min()
    assert train_max < val_min
    assert val_max < test_min

    # No date appears in more than one part.
    assert set(split.train_dates).isdisjoint(split.validation_dates)
    assert set(split.validation_dates).isdisjoint(split.test_dates)

    # The split is chronological and deterministic.
    again = chronological_split(dataset)
    assert split.train_dates == again.train_dates
    assert split.test_dates == again.test_dates


def test_chronological_split_rejects_bad_fractions(dataset):
    with pytest.raises(ValueError):
        chronological_split(dataset, fractions=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        chronological_split(dataset, fractions=(1.0, 0.0, 0.0))


def test_both_snapshots_of_a_product_day_stay_in_one_split(dataset):
    split = chronological_split(dataset)
    seen: dict[tuple[str, str], str] = {}
    for part_name, part in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        for key in part[["observation_date", "product_id"]].drop_duplicates().itertuples(index=False):
            key_tuple = (str(key.observation_date), str(key.product_id))
            assert key_tuple not in seen, f"Product-day split across parts: {key_tuple}"
            seen[key_tuple] = part_name
    assert len(seen) == len(split.train) // 2 + len(split.validation) // 2 + len(split.test) // 2
    # Every product-day has exactly two rows: one early and one near-closing snapshot.
    counts = dataset.groupby(["observation_date", "product_id"]).agg(
        rows=("minutes_until_closing", "size"),
        early=("minutes_until_closing", lambda values: int((values >= 120).sum())),
    )
    assert (counts["rows"] == 2).all()
    assert (counts["early"] == 1).all()


def test_early_and_near_closing_snapshots_differ(dataset):
    early = dataset[dataset["minutes_until_closing"] >= 120]
    near = dataset[dataset["minutes_until_closing"] < 120]
    assert early["minutes_until_closing"].between(150, 240).all()
    assert near["minutes_until_closing"].between(30, 75).all()
    assert near["sold_fraction_at_observation"].mean() > early["sold_fraction_at_observation"].mean()
    assert near["remaining_quantity_at_observation"].mean() < early["remaining_quantity_at_observation"].mean()
    # Within a product-day, sales never go down between the two snapshots.
    merged = early.merge(
        near,
        on=["observation_date", "product_id"],
        suffixes=("_early", "_near"),
    )
    assert len(merged) == len(early)
    assert (merged["sold_quantity_at_observation_near"] >= merged["sold_quantity_at_observation_early"]).all()
    # The static fields of a product-day agree across both snapshots.
    for column in (
        "prepared_quantity",
        "final_sold_quantity",
        "final_leftover_quantity",
        "historical_demand",
        "closing_time",
    ):
        assert (merged[f"{column}_early"] == merged[f"{column}_near"]).all()


def test_historical_demand_uses_only_past_days(dataset):
    daily = (
        dataset.drop_duplicates(["observation_date", "product_id"])
        .sort_values(["product_id", "observation_date"])
        .reset_index(drop=True)
    )
    mismatches = 0
    checked = 0
    for _, group in daily.groupby("product_id"):
        group = group.sort_values("observation_date")
        sold = group["final_sold_quantity"].tolist()
        recorded = group["historical_demand"].tolist()
        for index in range(7, len(group)):
            expected = round(float(np.mean(sold[index - 7 : index])), 2)
            checked += 1
            if abs(expected - recorded[index]) > 1e-6:
                mismatches += 1
    assert checked > 0
    assert mismatches == 0


def test_validation_detects_inconsistent_derived_fields(dataset):
    broken = _copy(dataset)
    broken.loc[0, "sold_fraction_at_observation"] = 0.1234
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("sold_fraction_at_observation" in error for error in result.errors)

    broken = _copy(dataset)
    broken.loc[0, "is_weekend"] = not bool(broken.loc[0, "is_weekend"])
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("is_weekend" in error for error in result.errors)

    broken = _copy(dataset)
    broken.loc[0, "price_pkr"] = 0
    result = validate_dataset(broken)
    assert not result.is_valid
    assert any("price_pkr" in error for error in result.errors)
