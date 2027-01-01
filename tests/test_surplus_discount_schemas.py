"""Tests for merchant observation validation and Task 002 feature mapping."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from training.surplus_discount_service.schemas import (
    MerchantObservationInput,
    parse_merchant_observation,
)
from training.surplus_predictor.schema import FEATURE_COLUMNS


def observation_data(**overrides):
    data = {
        "product_id": "P001",
        "category": "bakery",
        "observation_date": "2025-06-15",  # Sunday
        "observation_time": "19:00",
        "closing_time": "21:00",
        "minutes_until_closing": 120,
        "original_price": 40.0,
        "shelf_life_days": 2,
        "prepared_quantity": 60,
        "current_remaining_quantity": 45,
        "historical_demand": 60.0,
        "recent_sales_velocity": 4.0,
        "max_discount_percent": 40.0,
        "minimum_selling_price": None,
    }
    data.update(overrides)
    return data


def test_valid_observation_and_feature_mapping():
    observation = MerchantObservationInput.model_validate(observation_data())
    row = observation.to_task002_feature_row()
    assert list(row) == list(FEATURE_COLUMNS)
    assert row["product_id"] == "P001"
    assert row["category"] == "bakery"
    assert row["weekday"] == 6
    assert row["is_weekend"] is True
    assert row["price_pkr"] == 40.0
    assert row["shelf_life_days"] == 2
    assert row["closing_minute"] == 21 * 60
    assert row["observation_minute"] == 19 * 60
    assert row["minutes_until_closing"] == 120
    assert row["prepared_quantity"] == 60.0
    assert row["sold_quantity_at_observation"] == 15.0
    assert row["remaining_quantity_at_observation"] == 45.0
    assert row["sold_fraction_at_observation"] == pytest.approx(0.25)
    assert row["historical_demand"] == 60.0
    # Target columns are never part of the Task 002 feature row.
    assert "final_leftover_quantity" not in row
    assert "final_sold_quantity" not in row
    assert set(row).isdisjoint({"final_leftover_quantity", "final_sold_quantity"})


def test_weekday_and_weekend_calculation_for_other_day():
    observation = MerchantObservationInput.model_validate(
        observation_data(observation_date="2025-06-02")  # Monday
    )
    row = observation.to_task002_feature_row()
    assert row["weekday"] == 0
    assert row["is_weekend"] is False


def test_parse_helper_accepts_mapping_and_clear_error():
    parsed = parse_merchant_observation(observation_data())
    assert parsed.product_id == "P001"
    with pytest.raises(ValueError, match="Invalid merchant observation"):
        parse_merchant_observation(observation_data(original_price=-5))


@pytest.mark.parametrize(
    "field,value",
    [
        ("product_id", ""),
        ("category", "   "),
        ("minutes_until_closing", -1),
        ("minutes_until_closing", 1500),
        ("original_price", 0),
        ("original_price", -1),
        ("shelf_life_days", 0),
        ("prepared_quantity", -1),
        ("current_remaining_quantity", -1),
        ("historical_demand", -1),
        ("recent_sales_velocity", -0.1),
        ("max_discount_percent", -1),
        ("max_discount_percent", 101),
        ("minimum_selling_price", -1),
        ("observation_time", "25:00"),
        ("closing_time", "9:00"),
        ("observation_date", "not-a-date"),
    ],
)
def test_invalid_merchant_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        MerchantObservationInput.model_validate(observation_data(**{field: value}))


def test_contradictory_merchant_inputs_are_rejected():
    with pytest.raises(ValidationError, match="cannot exceed prepared_quantity"):
        MerchantObservationInput.model_validate(
            observation_data(current_remaining_quantity=61, prepared_quantity=60)
        )
    with pytest.raises(ValidationError, match="minimum_selling_price"):
        MerchantObservationInput.model_validate(
            observation_data(minimum_selling_price=50.0, original_price=40.0)
        )
    with pytest.raises(ValidationError, match="does not match"):
        MerchantObservationInput.model_validate(
            observation_data(minutes_until_closing=90)
        )


def test_time_mismatch_and_target_leakage_fields_are_rejected():
    with pytest.raises(ValidationError):
        MerchantObservationInput.model_validate(
            observation_data(minutes_until_closing=60)
        )
    for target_field in ("final_leftover_quantity", "final_sold_quantity"):
        with pytest.raises(ValidationError):
            MerchantObservationInput.model_validate(
                observation_data(**{target_field: 10})
            )


def test_zero_remaining_and_zero_minutes_are_valid():
    zero_remaining = MerchantObservationInput.model_validate(
        observation_data(current_remaining_quantity=0)
    )
    assert zero_remaining.sold_quantity_at_observation == 60
    zero_minutes = MerchantObservationInput.model_validate(
        observation_data(
            observation_time="21:00", closing_time="21:00", minutes_until_closing=0
        )
    )
    assert zero_minutes.minutes_until_closing == 0
