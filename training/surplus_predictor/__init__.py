"""Surplus prediction data pipeline, validation and baseline models.

Synthetic data only. Results are a demonstration, not proof of real-world accuracy.
"""

from training.surplus_predictor.schema import (
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TARGET_COLUMNS,
)

__all__ = [
    "EXCLUDED_COLUMNS",
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "TARGET_COLUMNS",
]
