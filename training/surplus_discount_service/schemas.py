"""Validated merchant observation and integrated response schemas.

Data semantics:

- ``current_remaining_quantity`` is observed stock on the shelf now. It maps to
  Task 002 ``remaining_quantity_at_observation`` and Task 003
  ``current_remaining_quantity``.
- ``prepared_quantity`` is stock prepared for the sale period.
- ``sold_quantity_at_observation`` and ``sold_fraction_at_observation`` are
  derived from prepared and remaining stock. They are never taken from a target
  column.
- The surplus model forecast is mapped to Task 003
  ``predicted_surplus_quantity``. It is never added to remaining stock.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from training.discount_recommender.schema import (
    MINUTES_PER_DAY,
    TIME_PATTERN,
    RecommendationOutput,
    parse_hhmm,
)
from training.surplus_predictor.schema import FEATURE_COLUMNS


class MerchantObservationInput(BaseModel):
    """Merchant's observation at one point in time for one product."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    product_id: str = Field(description="Product identifier, for example P001.")
    category: str = Field(description="Product category, for example bakery.")
    observation_date: date = Field(description="Observation date as YYYY-MM-DD.")
    observation_time: str = Field(pattern=TIME_PATTERN, description="Observation time as HH:MM.")
    closing_time: str = Field(pattern=TIME_PATTERN, description="Closing time as HH:MM.")
    minutes_until_closing: int = Field(
        ge=0, le=MINUTES_PER_DAY, description="Minutes from observation until closing."
    )
    original_price: float = Field(gt=0, description="Original selling price per unit (PKR).")
    shelf_life_days: int = Field(ge=1, description="Product shelf life in days.")
    prepared_quantity: int = Field(ge=1, description="Units prepared for the sale period.")
    current_remaining_quantity: int = Field(
        ge=0, description="Observed units currently on the shelf."
    )
    historical_demand: float = Field(
        ge=0, description="Average units sold per day for this product."
    )
    recent_sales_velocity: float = Field(
        ge=0, description="Recent sales speed in units per hour."
    )
    max_discount_percent: float = Field(
        ge=0, le=100, description="Merchant maximum discount percentage."
    )
    minimum_selling_price: float | None = Field(
        default=None, ge=0, description="Merchant minimum selling price per unit, if any."
    )

    @field_validator("product_id", "category")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _check_consistency(self) -> MerchantObservationInput:
        if self.current_remaining_quantity > self.prepared_quantity:
            raise ValueError("current_remaining_quantity cannot exceed prepared_quantity")
        if (
            self.minimum_selling_price is not None
            and self.minimum_selling_price > self.original_price + 1e-9
        ):
            raise ValueError("minimum_selling_price cannot exceed original_price")
        observation_minute = parse_hhmm(self.observation_time)
        closing_minute = parse_hhmm(self.closing_time)
        implied_minutes = (closing_minute - observation_minute) % MINUTES_PER_DAY
        if implied_minutes != self.minutes_until_closing:
            raise ValueError(
                "minutes_until_closing does not match observation_time and closing_time"
            )
        return self

    @property
    def observation_minute(self) -> int:
        return parse_hhmm(self.observation_time)

    @property
    def closing_minute(self) -> int:
        return parse_hhmm(self.closing_time)

    @property
    def sold_quantity_at_observation(self) -> int:
        return self.prepared_quantity - self.current_remaining_quantity

    @property
    def sold_fraction_at_observation(self) -> float:
        return round(self.sold_quantity_at_observation / self.prepared_quantity, 4)

    def to_task002_feature_row(self) -> dict[str, Any]:
        """Build exactly the Task 002 feature row. No target columns are included."""
        weekday = self.observation_date.weekday()
        row: dict[str, Any] = {
            "product_id": self.product_id,
            "category": self.category,
            "weekday": weekday,
            "is_weekend": weekday in (5, 6),
            "price_pkr": float(self.original_price),
            "shelf_life_days": int(self.shelf_life_days),
            "closing_minute": int(self.closing_minute),
            "observation_minute": int(self.observation_minute),
            "minutes_until_closing": int(self.minutes_until_closing),
            "prepared_quantity": float(self.prepared_quantity),
            "sold_quantity_at_observation": float(self.sold_quantity_at_observation),
            "remaining_quantity_at_observation": float(self.current_remaining_quantity),
            "sold_fraction_at_observation": float(self.sold_fraction_at_observation),
            "historical_demand": float(self.historical_demand),
        }
        if list(row) != list(FEATURE_COLUMNS):
            raise RuntimeError("Task 002 feature mapping does not match FEATURE_COLUMNS")
        return row


def parse_merchant_observation(
    data: Mapping[str, Any] | MerchantObservationInput,
) -> MerchantObservationInput:
    """Validate merchant data and raise a clear ValueError for bad input."""
    if isinstance(data, MerchantObservationInput):
        return data
    try:
        return MerchantObservationInput.model_validate(data)
    except ValidationError as exc:
        details = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "input"
            details.append(f"{location}: {error['msg']}")
        raise ValueError("Invalid merchant observation: " + "; ".join(details)) from exc


PredictionSource = Literal["model_inference", "deterministic_sold_out"]


class PredictionResult(BaseModel):
    """Surplus output and source identification for one observation."""

    model_config = ConfigDict(frozen=True)

    predicted_surplus_quantity: float = Field(ge=0)
    current_remaining_quantity: float = Field(ge=0)
    prediction_source: PredictionSource = Field(
        description=(
            "model_inference when the Task 002 model produced the prediction; "
            "deterministic_sold_out when zero remaining stock was handled by rule "
            "without loading or calling the model."
        )
    )
    target_column: str
    model_name: str
    model_version: str
    selected_model: str
    data_source: str
    data_notice: str


class IntegratedRecommendationResponse(BaseModel):
    """Combined surplus prediction and discount recommendation response."""

    model_config = ConfigDict(frozen=True)

    prediction: PredictionResult
    recommendation: RecommendationOutput
