"""Tests for discount recommendation input validation."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from training.discount_recommender.schema import (
    RecommendationInput,
    parse_recommendation_input,
)


def base_input(**overrides):
    data = {
        "product_id": "P001",
        "category": "bakery",
        "original_price": 100.0,
        "predicted_surplus_quantity": 10.0,
        "current_remaining_quantity": 20.0,
        "prepared_quantity": 50.0,
        "minutes_until_closing": 120,
        "historical_demand": 40.0,
        "recent_sales_velocity": 10.0,
        "observation_time": "19:00",
        "closing_time": "21:00",
        "max_discount_percent": 40.0,
        "minimum_selling_price": 80.0,
    }
    data.update(overrides)
    return data


def test_valid_input_passes():
    parsed = RecommendationInput.model_validate(base_input())
    assert parsed.product_id == "P001"
    assert parsed.category == "bakery"
    assert parsed.minutes_until_closing == 120


def test_parse_helper_accepts_mapping_and_clear_error():
    parsed = parse_recommendation_input(base_input())
    assert parsed.original_price == 100.0
    with pytest.raises(ValueError, match="Invalid recommendation input"):
        parse_recommendation_input(base_input(original_price=-5))


@pytest.mark.parametrize(
    "field,value",
    [
        ("product_id", ""),
        ("category", "   "),
        ("original_price", 0),
        ("original_price", -1),
        ("predicted_surplus_quantity", -1),
        ("current_remaining_quantity", -1),
        ("prepared_quantity", -1),
        ("minutes_until_closing", -5),
        ("minutes_until_closing", 2000),
        ("historical_demand", -1),
        ("recent_sales_velocity", -0.5),
        ("max_discount_percent", -1),
        ("max_discount_percent", 101),
        ("minimum_selling_price", -1),
        ("observation_time", "25:00"),
        ("closing_time", "9:00"),
    ],
)
def test_invalid_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        RecommendationInput.model_validate(base_input(**{field: value}))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nan_and_infinite_values_are_rejected(value):
    with pytest.raises(ValidationError):
        RecommendationInput.model_validate(base_input(original_price=value))


def test_contradictory_remaining_and_prepared_are_rejected():
    with pytest.raises(ValidationError, match="cannot exceed prepared_quantity"):
        RecommendationInput.model_validate(
            base_input(current_remaining_quantity=60, prepared_quantity=50)
        )
    # prepared_quantity is optional; remaining alone is valid.
    parsed = RecommendationInput.model_validate(base_input(prepared_quantity=None))
    assert parsed.prepared_quantity is None


def test_predicted_surplus_cannot_exceed_remaining_or_prepared():
    with pytest.raises(ValidationError, match="predicted_surplus_quantity cannot exceed"):
        RecommendationInput.model_validate(
            base_input(predicted_surplus_quantity=25, current_remaining_quantity=20)
        )
    with pytest.raises(ValidationError, match="predicted_surplus_quantity cannot exceed"):
        RecommendationInput.model_validate(
            base_input(
                predicted_surplus_quantity=60,
                current_remaining_quantity=None,
                prepared_quantity=50,
            )
        )


def test_price_floor_cannot_exceed_original_price():
    with pytest.raises(ValidationError, match="minimum_selling_price"):
        RecommendationInput.model_validate(base_input(minimum_selling_price=120))


def test_time_fields_must_match_minutes_until_closing():
    with pytest.raises(ValidationError, match="does not match"):
        RecommendationInput.model_validate(base_input(minutes_until_closing=90))
    # Closing after midnight is handled with a day wrap.
    parsed = RecommendationInput.model_validate(
        base_input(observation_time="23:00", closing_time="00:30", minutes_until_closing=90)
    )
    assert parsed.minutes_until_closing == 90
    # Times are optional.
    parsed = RecommendationInput.model_validate(
        base_input(observation_time=None, closing_time=None)
    )
    assert parsed.observation_time is None


def test_missing_required_fields_and_extra_fields_are_rejected():
    data = base_input()
    del data["original_price"]
    with pytest.raises(ValidationError):
        RecommendationInput.model_validate(data)
    with pytest.raises(ValidationError):
        RecommendationInput.model_validate(base_input(unknown_field=1))


def test_optional_fields_can_be_missing():
    parsed = RecommendationInput.model_validate(
        base_input(
            current_remaining_quantity=None,
            prepared_quantity=None,
            minimum_selling_price=None,
            observation_time=None,
            closing_time=None,
        )
    )
    assert parsed.current_remaining_quantity is None
    assert parsed.minimum_selling_price is None
