"""Tests for the rule-based discount recommendation engine and flat baseline."""

from __future__ import annotations

import pytest

from training.discount_recommender.engine import (
    FACTOR_WEIGHTS,
    FLAT_BASELINE_PERCENT,
    recommend_discount,
    recommend_flat_30,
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
        "max_discount_percent": 40.0,
        "minimum_selling_price": None,
    }
    data.update(overrides)
    return data


def high_need_input(**overrides):
    data = base_input(
        predicted_surplus_quantity=25.0,
        current_remaining_quantity=25.0,
        prepared_quantity=50.0,
        minutes_until_closing=30,
        historical_demand=0.0,
        recent_sales_velocity=0.0,
        max_discount_percent=50.0,
    )
    data.update(overrides)
    return data


def test_valid_recommendation_has_required_fields_and_consistent_prices():
    result = recommend_discount(base_input())
    assert 0 <= result.recommended_discount_percent <= 40
    assert result.discounted_price == pytest.approx(
        round(100.0 * (1 - result.recommended_discount_percent / 100.0), 2)
    )
    assert result.discount_amount_per_unit == pytest.approx(
        round(result.original_price - result.discounted_price, 2)
    )
    assert result.original_price == 100.0
    assert result.discounted_price > 0
    assert result.product_id == "P001"
    assert result.category == "bakery"
    assert result.strategy == "rule_based_engine"
    assert "P001" in result.explanation
    assert "PKR" in result.explanation
    assert "Main factors" in result.explanation
    assert len(result.main_factors) == len(FACTOR_WEIGHTS)
    assert {factor.name for factor in result.main_factors} == set(FACTOR_WEIGHTS)
    for factor in result.main_factors:
        assert factor.weight == pytest.approx(FACTOR_WEIGHTS[factor.name])
        assert 0 <= factor.value <= 1
        assert factor.contribution == pytest.approx(factor.value * factor.weight, abs=1e-5)
    # Factors are sorted by contribution.
    contributions = [factor.contribution for factor in result.main_factors]
    assert contributions == sorted(contributions, reverse=True)


def test_discount_is_deterministic():
    first = recommend_discount(base_input())
    second = recommend_discount(base_input())
    assert first == second


def test_zero_inventory_and_sold_out_give_no_discount():
    result = recommend_discount(
        base_input(predicted_surplus_quantity=0.0, current_remaining_quantity=0.0)
    )
    assert result.recommended_discount_percent == 0.0
    assert result.discounted_price == result.original_price
    assert result.discount_amount_per_unit == 0.0
    assert any("sold out" in warning.lower() for warning in result.warnings)
    assert "sold out" in result.explanation.lower()


def test_zero_predicted_surplus_without_remaining_gives_no_discount():
    result = recommend_discount(
        base_input(
            predicted_surplus_quantity=0.0,
            current_remaining_quantity=None,
            prepared_quantity=50.0,
        )
    )
    assert result.recommended_discount_percent == 0.0
    assert result.warnings


def test_very_little_time_remaining_does_not_give_excessive_discount():
    at_five_minutes = recommend_discount(
        base_input(minutes_until_closing=5, max_discount_percent=50.0)
    )
    at_thirty_minutes = recommend_discount(
        base_input(minutes_until_closing=30, max_discount_percent=50.0)
    )
    assert 0 <= at_five_minutes.recommended_discount_percent < 50.0
    assert (
        at_five_minutes.recommended_discount_percent
        < at_thirty_minutes.recommended_discount_percent
    )
    time_factor = {
        factor.name: factor.value for factor in at_five_minutes.main_factors
    }["time_urgency"]
    assert time_factor < 0.5


def test_no_time_remaining_gives_zero_discount():
    result = recommend_discount(base_input(minutes_until_closing=0))
    assert result.recommended_discount_percent == 0.0
    assert any("selling time" in warning.lower() for warning in result.warnings)


def test_high_predicted_surplus_alone_does_not_force_maximum_discount():
    result = recommend_discount(
        base_input(
            predicted_surplus_quantity=50.0,
            current_remaining_quantity=60.0,
            prepared_quantity=60.0,
            minutes_until_closing=400,
            historical_demand=100.0,
            recent_sales_velocity=100.0,
            max_discount_percent=50.0,
        )
    )
    assert 0 < result.recommended_discount_percent < 50.0


def test_low_historical_demand_increases_discount():
    low_demand = recommend_discount(base_input(historical_demand=5.0, max_discount_percent=50.0))
    high_demand = recommend_discount(
        base_input(historical_demand=60.0, max_discount_percent=50.0)
    )
    assert low_demand.recommended_discount_percent > high_demand.recommended_discount_percent


def test_high_sales_velocity_lowers_discount():
    high_velocity = recommend_discount(
        base_input(recent_sales_velocity=40.0, max_discount_percent=50.0)
    )
    low_velocity = recommend_discount(
        base_input(recent_sales_velocity=1.0, max_discount_percent=50.0)
    )
    assert high_velocity.recommended_discount_percent < low_velocity.recommended_discount_percent


def test_higher_surplus_increases_discount_but_stays_bounded():
    low_surplus = recommend_discount(
        base_input(predicted_surplus_quantity=2.0, current_remaining_quantity=20.0)
    )
    high_surplus = recommend_discount(
        base_input(predicted_surplus_quantity=18.0, current_remaining_quantity=20.0)
    )
    assert high_surplus.recommended_discount_percent > low_surplus.recommended_discount_percent
    assert high_surplus.recommended_discount_percent <= 40.0


def test_merchant_maximum_discount_is_respected_and_reported():
    result = recommend_discount(high_need_input(max_discount_percent=20.0))
    assert 0 <= result.recommended_discount_percent <= 20.0
    assert result.constraints.max_discount_percent == 20.0
    assert result.constraints.effective_max_discount_percent == pytest.approx(20.0)
    assert result.discounted_price >= 80.0
    assert "maximum discount" in result.explanation.lower()
    # A larger merchant maximum allows a larger recommendation on the same inputs.
    wider = recommend_discount(high_need_input(max_discount_percent=40.0))
    assert wider.recommended_discount_percent > result.recommended_discount_percent
    assert wider.recommended_discount_percent <= 40.0


def test_price_floor_is_respected_and_explained():
    result = recommend_discount(
        high_need_input(original_price=100.0, minimum_selling_price=90.0, max_discount_percent=50.0)
    )
    assert result.recommended_discount_percent <= 10.0
    assert result.discounted_price >= 90.0
    assert result.discounted_price == pytest.approx(90.0)
    assert result.constraints.price_floor_binding is True
    assert result.constraints.effective_max_discount_percent == pytest.approx(10.0)
    assert any("price floor" in warning.lower() for warning in result.warnings)
    assert "price floor" in result.explanation.lower()


def test_floor_equal_to_original_price_blocks_discount():
    result = recommend_discount(
        high_need_input(original_price=100.0, minimum_selling_price=100.0)
    )
    assert result.recommended_discount_percent == 0.0
    assert result.discounted_price == 100.0
    assert result.warnings


@pytest.mark.parametrize(
    "original_price,floor,max_discount",
    [
        (40.0, 39.99, 50.0),
        (35.0, 31.5, 40.0),
        (200.0, 173.0, 50.0),
        (650.0, 585.0, 30.0),
        (120.0, 60.0, 25.0),
        (99.99, 88.88, 35.0),
    ],
)
def test_engine_never_recommends_price_below_floor(original_price, floor, max_discount):
    for scenario in (
        high_need_input(
            original_price=original_price,
            minimum_selling_price=floor,
            max_discount_percent=max_discount,
        ),
        base_input(
            original_price=original_price,
            minimum_selling_price=floor,
            max_discount_percent=max_discount,
        ),
    ):
        result = recommend_discount(scenario)
        assert result.discounted_price >= floor
        assert 0 <= result.recommended_discount_percent <= max_discount
        assert result.discount_amount_per_unit >= 0
        assert result.original_price - result.discounted_price >= -0.011


def test_price_floor_with_sub_cent_precision_is_never_undercut():
    result = recommend_discount(
        high_need_input(
            original_price=281.6,
            minimum_selling_price=257.551,
            max_discount_percent=35.2,
        )
    )
    assert result.discounted_price >= 257.551
    assert result.constraints.price_floor_binding is True
    assert 0 <= result.recommended_discount_percent <= 35.2
    assert result.discounted_price == pytest.approx(
        round(281.6 * (1 - result.recommended_discount_percent / 100), 2)
    )


def test_zero_max_discount_blocks_discount():
    result = recommend_discount(high_need_input(max_discount_percent=0.0))
    assert result.recommended_discount_percent == 0.0
    assert result.discounted_price == result.original_price
    assert any("0%" in warning for warning in result.warnings)


def test_missing_remaining_stock_adds_warning_and_uses_prediction():
    result = recommend_discount(
        base_input(current_remaining_quantity=None, predicted_surplus_quantity=12.0)
    )
    assert 0 <= result.recommended_discount_percent <= 40.0
    assert any("current_remaining_quantity" in warning for warning in result.warnings)
    assert "not supplied" in result.explanation


def test_flat_30_baseline_uses_flat_discount_and_respects_constraints():
    result = recommend_flat_30(base_input(max_discount_percent=50.0))
    assert result.strategy == "flat_30_baseline"
    assert result.recommended_discount_percent == FLAT_BASELINE_PERCENT
    assert result.discounted_price == pytest.approx(70.0)

    capped = recommend_flat_30(base_input(max_discount_percent=20.0))
    assert capped.recommended_discount_percent == 20.0
    assert capped.discounted_price == pytest.approx(80.0)

    floored = recommend_flat_30(
        base_input(original_price=100.0, max_discount_percent=50.0, minimum_selling_price=85.0)
    )
    assert floored.recommended_discount_percent == 15.0
    assert floored.discounted_price == pytest.approx(85.0)

    sold_out = recommend_flat_30(
        base_input(predicted_surplus_quantity=0.0, current_remaining_quantity=0.0)
    )
    assert sold_out.recommended_discount_percent == 0.0
    assert sold_out.warnings

    no_time = recommend_flat_30(base_input(minutes_until_closing=0))
    assert no_time.recommended_discount_percent == 0.0
    assert no_time.warnings
