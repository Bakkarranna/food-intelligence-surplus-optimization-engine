"""Validated input and output schemas for the discount recommendation engine.

Terminology (important to avoid double counting):

- ``predicted_surplus_quantity``: the upstream surplus predictor's estimate of
  units that will be left unsold at closing if no discount is applied. It is a
  forecast, not observed stock.
- ``current_remaining_quantity``: units actually on the shelf at observation
  time. It is observed stock, not an addition to the predicted surplus.
- ``prepared_quantity``: units prepared for the sale period, when known.
- ``recent_sales_velocity``: recent units sold per hour at observation time.
- ``historical_demand``: average units sold per day for the product.

The two quantities are never added. Observed remaining stock is the stock on
the shelf. Predicted surplus is a forecast signal about that stock. If both are
supplied, the predicted surplus cannot be larger than the remaining stock.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

TIME_PATTERN = r"^([01]\d|2[0-3]):[0-5]\d$"
MINUTES_PER_DAY = 24 * 60


def parse_hhmm(value: str) -> int:
    """Parse an ``HH:MM`` string into minutes since midnight."""
    hour, minute = int(value[:2]), int(value[3:])
    return hour * 60 + minute


class RecommendationInput(BaseModel):
    """Validated inputs for one discount recommendation request."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    product_id: str = Field(description="Product identifier, for example P001.")
    category: str = Field(description="Product category, for example bakery.")
    original_price: float = Field(gt=0, description="Original selling price per unit (PKR).")
    predicted_surplus_quantity: float = Field(
        ge=0,
        description="Upstream forecast of units left at closing without a discount.",
    )
    current_remaining_quantity: float | None = Field(
        default=None,
        ge=0,
        description="Observed units on the shelf now, when available.",
    )
    prepared_quantity: float | None = Field(
        default=None,
        ge=0,
        description="Units prepared for the sale period, when relevant.",
    )
    minutes_until_closing: int = Field(
        ge=0,
        le=MINUTES_PER_DAY,
        description="Minutes remaining from observation time until closing.",
    )
    historical_demand: float = Field(
        ge=0,
        description="Average units sold per day for this product.",
    )
    recent_sales_velocity: float = Field(
        ge=0,
        description="Recent sales speed in units per hour at observation time.",
    )
    observation_time: str | None = Field(
        default=None,
        pattern=TIME_PATTERN,
        description="Observation time as HH:MM, when supplied.",
    )
    closing_time: str | None = Field(
        default=None,
        pattern=TIME_PATTERN,
        description="Closing time as HH:MM, when supplied.",
    )
    max_discount_percent: float = Field(
        ge=0,
        le=100,
        description="Merchant-defined maximum discount percentage.",
    )
    minimum_selling_price: float | None = Field(
        default=None,
        ge=0,
        description="Merchant-defined minimum selling price (price floor) per unit, when supplied.",
    )

    @field_validator("product_id", "category")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _check_consistency(self) -> RecommendationInput:
        tolerance = 1e-9
        if self.current_remaining_quantity is not None:
            if (
                self.prepared_quantity is not None
                and self.current_remaining_quantity > self.prepared_quantity + tolerance
            ):
                raise ValueError(
                    "current_remaining_quantity cannot exceed prepared_quantity"
                )
            if self.predicted_surplus_quantity > self.current_remaining_quantity + tolerance:
                raise ValueError(
                    "predicted_surplus_quantity cannot exceed current_remaining_quantity; "
                    "predicted surplus is a forecast of leftover stock, not extra stock"
                )
        if (
            self.prepared_quantity is not None
            and self.predicted_surplus_quantity > self.prepared_quantity + tolerance
        ):
            raise ValueError("predicted_surplus_quantity cannot exceed prepared_quantity")

        if (
            self.minimum_selling_price is not None
            and self.minimum_selling_price > self.original_price + tolerance
        ):
            raise ValueError(
                "minimum_selling_price cannot exceed original_price"
            )

        if self.observation_time is not None and self.closing_time is not None:
            observation_minute = parse_hhmm(self.observation_time)
            closing_minute = parse_hhmm(self.closing_time)
            implied_minutes = (closing_minute - observation_minute) % MINUTES_PER_DAY
            if implied_minutes != self.minutes_until_closing:
                raise ValueError(
                    "minutes_until_closing does not match observation_time and closing_time"
                )
        return self


class FactorContribution(BaseModel):
    """One factor score in the transparent scoring rule."""

    model_config = ConfigDict(frozen=True)

    name: str
    value: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=1)
    contribution: float = Field(ge=0, le=1)
    description: str


class ConstraintStatus(BaseModel):
    """Merchant limits and whether they changed the recommendation."""

    model_config = ConfigDict(frozen=True)

    max_discount_percent: float
    minimum_selling_price: float | None
    effective_max_discount_percent: float
    price_floor_binding: bool


class RecommendationOutput(BaseModel):
    """Result of one discount recommendation."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    category: str
    original_price: float
    recommended_discount_percent: float = Field(ge=0, le=100)
    discounted_price: float = Field(ge=0)
    discount_amount_per_unit: float = Field(ge=0)
    explanation: str
    main_factors: list[FactorContribution]
    warnings: list[str]
    constraints: ConstraintStatus
    strategy: str = "rule_based_engine"


def parse_recommendation_input(
    data: Mapping[str, Any] | RecommendationInput,
) -> RecommendationInput:
    """Validate a mapping and raise a clear ``ValueError`` for bad input."""
    if isinstance(data, RecommendationInput):
        return data
    try:
        return RecommendationInput.model_validate(data)
    except ValidationError as exc:
        details = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "input"
            details.append(f"{location}: {error['msg']}")
        raise ValueError("Invalid recommendation input: " + "; ".join(details)) from exc
