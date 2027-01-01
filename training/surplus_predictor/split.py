"""Chronological train / validation / test split.

Rows are split by observation date, never at random. All rows of one date stay in
one split. The test dates are kept separate from model selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DEFAULT_SPLIT_FRACTION = (0.70, 0.15, 0.15)  # train, validation, test


@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_dates: tuple[str, ...]
    validation_dates: tuple[str, ...]
    test_dates: tuple[str, ...]


def chronological_split(
    df: pd.DataFrame,
    fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTION,
    date_column: str = "observation_date",
) -> ChronologicalSplit:
    """Split by unique sorted dates into past train, middle validation, future test."""
    if len(fractions) != 3:
        raise ValueError("fractions must have three values: train, validation, test")
    if any(value <= 0 for value in fractions):
        raise ValueError("all split fractions must be positive")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("split fractions must add up to 1.0")

    dates = sorted(df[date_column].astype(str).unique())
    if len(dates) < 3:
        raise ValueError("at least three observation dates are needed for a three-way split")

    train_end = int(len(dates) * fractions[0])
    validation_end = train_end + int(len(dates) * fractions[1])
    train_end = min(max(train_end, 1), len(dates) - 2)
    validation_end = min(max(validation_end, train_end + 1), len(dates) - 1)

    train_dates = dates[:train_end]
    validation_dates = dates[train_end:validation_end]
    test_dates = dates[validation_end:]

    ordered = df.sort_values([date_column, "product_id", "minutes_until_closing"]).reset_index(
        drop=True
    )
    date_strings = ordered[date_column].astype(str)
    train = ordered[date_strings.isin(train_dates)].reset_index(drop=True)
    validation = ordered[date_strings.isin(validation_dates)].reset_index(drop=True)
    test = ordered[date_strings.isin(test_dates)].reset_index(drop=True)

    return ChronologicalSplit(
        train=train,
        validation=validation,
        test=test,
        train_dates=tuple(train_dates),
        validation_dates=tuple(validation_dates),
        test_dates=tuple(test_dates),
    )
