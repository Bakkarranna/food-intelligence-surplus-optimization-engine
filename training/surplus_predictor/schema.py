"""Dataset schema: prediction-time features, targets and excluded columns.

One row is one product on one observation date at one observation time
(early snapshot or near-closing snapshot). The model predicts the final leftover
quantity at closing time.

Target columns and identifier columns must never be used as model inputs.
"""

from __future__ import annotations

DATA_SOURCE_LABEL = "synthetic"

# Columns that exist at prediction time and may be used as model inputs.
FEATURE_COLUMNS: list[str] = [
    "product_id",
    "category",
    "weekday",
    "is_weekend",
    "price_pkr",
    "shelf_life_days",
    "closing_minute",
    "observation_minute",
    "minutes_until_closing",
    "prepared_quantity",
    "sold_quantity_at_observation",
    "remaining_quantity_at_observation",
    "sold_fraction_at_observation",
    "historical_demand",
]

CATEGORICAL_FEATURES: list[str] = ["product_id", "category", "weekday"]

NUMERIC_FEATURES: list[str] = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES
]

# Primary prediction target.
TARGET_COLUMN = "final_leftover_quantity"

# Target columns. These are outcomes and must not be used as features.
TARGET_COLUMNS: list[str] = ["final_leftover_quantity", "final_sold_quantity"]

# Identifiers and time keys. Used for display, splitting and validation only.
EXCLUDED_COLUMNS: list[str] = [
    "observation_date",
    "product_name",
    "weekday_name",
    "data_source",
]

ALL_COLUMNS: list[str] = [
    "observation_date",
    "product_id",
    "product_name",
    "category",
    "weekday",
    "weekday_name",
    "is_weekend",
    "price_pkr",
    "shelf_life_days",
    "closing_time",
    "observation_time",
    "closing_minute",
    "observation_minute",
    "minutes_until_closing",
    "prepared_quantity",
    "sold_quantity_at_observation",
    "remaining_quantity_at_observation",
    "sold_fraction_at_observation",
    "historical_demand",
    "final_sold_quantity",
    "final_leftover_quantity",
    "data_source",
]

WEEKDAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
