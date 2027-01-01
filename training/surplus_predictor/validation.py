"""Dataset validation checks for the synthetic surplus dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from training.surplus_predictor.schema import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    WEEKDAY_NAMES,
)


@dataclass
class ValidationResult:
    row_count: int
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors


def _parse_time(value: object) -> int | None:
    """Parse an HH:MM string into minutes since midnight. Return None if invalid."""
    if not isinstance(value, str) or len(value) != 5 or value[2] != ":":
        return None
    try:
        hour, minute = int(value[:2]), int(value[3:])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60 + minute


def validate_dataset(df: pd.DataFrame) -> ValidationResult:
    """Run all checks and return the list of problems found.

    Empty error list means the dataset passed every check.
    """
    errors: list[str] = []

    missing_columns = [column for column in ALL_COLUMNS if column not in df.columns]
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
        return ValidationResult(row_count=len(df), errors=errors)

    if df.empty:
        errors.append("Dataset has no rows")
        return ValidationResult(row_count=0, errors=errors)

    # Missing values.
    for column in ALL_COLUMNS:
        missing = int(df[column].isna().sum())
        if missing:
            errors.append(f"Column {column!r} has {missing} missing values")

    # Duplicate observations.
    key = ["observation_date", "product_id", "observation_time"]
    duplicates = int(df.duplicated(subset=key).sum())
    if duplicates:
        errors.append(f"{duplicates} duplicate observations on {key}")

    # Invalid dates.
    bad_dates = 0
    for value in df["observation_date"].astype(str).unique():
        try:
            date.fromisoformat(value)
        except ValueError:
            bad_dates += 1
    if bad_dates:
        errors.append(f"{bad_dates} invalid observation_date values")

    # Invalid times and time consistency.
    closing_minutes = df["closing_time"].map(_parse_time)
    observation_minutes = df["observation_time"].map(_parse_time)
    if closing_minutes.isna().any():
        errors.append("Invalid closing_time values found")
    if observation_minutes.isna().any():
        errors.append("Invalid observation_time values found")

    if not closing_minutes.isna().any() and not observation_minutes.isna().any():
        expected_closing = (observation_minutes + df["minutes_until_closing"]) % (24 * 60)
        mismatched_time = int((expected_closing != closing_minutes).sum())
        if mismatched_time:
            errors.append(
                f"{mismatched_time} rows where observation_time + minutes_until_closing "
                "does not equal closing_time"
            )
        stored_closing = df["closing_minute"]
        stored_observation = df["observation_minute"]
        if int((stored_closing != closing_minutes).sum()):
            errors.append("closing_minute does not match closing_time")
        if int((stored_observation != observation_minutes).sum()):
            errors.append("observation_minute does not match observation_time")

    if int((df["minutes_until_closing"] <= 0).sum()):
        errors.append("minutes_until_closing must be positive")

    # Weekday consistency.
    if (~df["weekday"].between(0, 6)).any():
        errors.append("weekday values must be between 0 and 6")
    try:
        parsed_dates = pd.to_datetime(df["observation_date"], format="%Y-%m-%d")
        if int((parsed_dates.dt.weekday != df["weekday"]).sum()):
            errors.append("weekday does not match observation_date")
    except (ValueError, TypeError):
        errors.append("observation_date values could not be parsed")
    invalid_weekday_names = df.loc[
        ~df["weekday_name"].isin(WEEKDAY_NAMES), "weekday_name"
    ]
    if len(invalid_weekday_names):
        errors.append("Invalid weekday_name values found")
    if df["weekday"].between(0, 6).all():
        expected_names = df["weekday"].map(lambda value: WEEKDAY_NAMES[int(value)])
        if int((df["weekday_name"] != expected_names).sum()):
            errors.append("weekday_name does not match weekday")
    expected_weekend = df["weekday"].isin([5, 6])
    if int((df["is_weekend"].astype(bool) != expected_weekend).sum()):
        errors.append("is_weekend does not match weekday")
    if (df["price_pkr"] <= 0).any():
        errors.append("price_pkr must be positive")
    if (df["shelf_life_days"] < 1).any():
        errors.append("shelf_life_days must be at least 1")
    if (df["historical_demand"] < 0).any():
        errors.append("historical_demand must not be negative")

    # Quantity checks.
    quantity_columns = [
        "prepared_quantity",
        "sold_quantity_at_observation",
        "final_sold_quantity",
        "final_leftover_quantity",
        "remaining_quantity_at_observation",
    ]
    for column in quantity_columns:
        if (df[column] < 0).any():
            errors.append(f"Negative values in {column}")
    if (df["prepared_quantity"] < 1).any():
        errors.append("prepared_quantity must be at least 1")
    if (df["sold_quantity_at_observation"] > df["prepared_quantity"]).any():
        errors.append("sold_quantity_at_observation exceeds prepared_quantity")
    if (df["final_sold_quantity"] > df["prepared_quantity"]).any():
        errors.append("final_sold_quantity exceeds prepared_quantity")
    if (df["sold_quantity_at_observation"] > df["final_sold_quantity"]).any():
        errors.append("sold_quantity_at_observation exceeds final_sold_quantity")
    if (df["remaining_quantity_at_observation"] != df["prepared_quantity"] - df["sold_quantity_at_observation"]).any():
        errors.append("remaining_quantity_at_observation is inconsistent")
    expected_fraction = (df["sold_quantity_at_observation"] / df["prepared_quantity"]).round(4)
    if (abs(df["sold_fraction_at_observation"] - expected_fraction) > 1e-4).any():
        errors.append("sold_fraction_at_observation is inconsistent")

    # Target consistency.
    if (df["final_leftover_quantity"] != df["prepared_quantity"] - df["final_sold_quantity"]).any():
        errors.append("final_leftover_quantity is not prepared_quantity - final_sold_quantity")

    # Feature-target separation.
    leaked = sorted(set(FEATURE_COLUMNS) & {"final_sold_quantity", "final_leftover_quantity"})
    if leaked:
        errors.append(f"Target columns appear in feature list: {leaked}")

    return ValidationResult(row_count=len(df), errors=errors)
