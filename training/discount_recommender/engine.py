"""Explainable, rule-based discount recommendation engine.

This is NOT a trained model. The recommendation is a transparent score built
from four bounded factors:

1. Surplus pressure (weight 0.45): expected unsold stock divided by the stock
   basis. Expected unsold stock is the larger of the upstream predicted surplus
   and the stock left after recent sales velocity is applied over the remaining
   time.
2. Time urgency (weight 0.20): rises as closing approaches, but drops when less
   than 30 minutes remain because there is little time left to sell.
3. Historical demand softness (weight 0.20): high when historical demand is low
   compared with the stock basis.
4. Sales velocity gap (weight 0.15): high when recent sales velocity cannot
   cover the stock at risk in the remaining time.

The weighted score (0..1) is multiplied by the merchant maximum discount. The
result is then bounded by the merchant maximum and the minimum selling price.
A higher predicted surplus alone never forces the maximum discount.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from training.discount_recommender.constraints import apply_constraints
from training.discount_recommender.explanation import build_explanation
from training.discount_recommender.schema import (
    ConstraintStatus,
    FactorContribution,
    RecommendationInput,
    RecommendationOutput,
    parse_recommendation_input,
)

FLAT_BASELINE_PERCENT = 30.0

FACTOR_WEIGHTS: dict[str, float] = {
    "surplus_pressure": 0.45,
    "time_urgency": 0.20,
    "historical_demand_softness": 0.20,
    "sales_velocity_gap": 0.15,
}

REFERENCE_WINDOW_MINUTES = 480.0
MIN_EFFECTIVE_TIME_MINUTES = 30.0


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _stock_basis(data: RecommendationInput) -> float:
    """Reference stock quantity for ratios. Never adds predicted and remaining."""
    if data.current_remaining_quantity is not None:
        return data.current_remaining_quantity
    if data.prepared_quantity is not None:
        return data.prepared_quantity
    return max(data.predicted_surplus_quantity, data.historical_demand, 1e-9)


def _expected_unsold(data: RecommendationInput) -> float:
    """Expected unsold units without a discount.

    Observed remaining stock and predicted surplus are combined by taking the
    larger forecast signal, not by adding them.
    """
    if data.current_remaining_quantity is None:
        return data.predicted_surplus_quantity
    natural_sales = data.recent_sales_velocity * (data.minutes_until_closing / 60.0)
    velocity_leftover = max(0.0, data.current_remaining_quantity - natural_sales)
    return min(
        data.current_remaining_quantity,
        max(data.predicted_surplus_quantity, velocity_leftover),
    )


def compute_factors(data: RecommendationInput) -> list[FactorContribution]:
    """Compute the four bounded factor scores and their contributions."""
    basis = _stock_basis(data)
    expected_unsold = _expected_unsold(data)

    if basis > 0:
        pressure_value = _clip(expected_unsold / basis)
    else:
        pressure_value = 0.0

    closing_pressure = _clip(
        (REFERENCE_WINDOW_MINUTES - data.minutes_until_closing) / REFERENCE_WINDOW_MINUTES
    )
    effective_time = _clip(data.minutes_until_closing / MIN_EFFECTIVE_TIME_MINUTES)
    time_value = _clip(closing_pressure * effective_time)

    if basis > 0:
        softness_value = _clip(1.0 - data.historical_demand / basis)
    else:
        softness_value = 0.0

    stock_at_risk = (
        data.current_remaining_quantity
        if data.current_remaining_quantity is not None
        else data.predicted_surplus_quantity
    )
    if stock_at_risk > 0:
        expected_natural_sales = data.recent_sales_velocity * (
            data.minutes_until_closing / 60.0
        )
        velocity_gap_value = _clip(1.0 - expected_natural_sales / stock_at_risk)
    else:
        velocity_gap_value = 0.0

    values = {
        "surplus_pressure": pressure_value,
        "time_urgency": time_value,
        "historical_demand_softness": softness_value,
        "sales_velocity_gap": velocity_gap_value,
    }
    descriptions = {
        "surplus_pressure": (
            f"Surplus pressure: {expected_unsold:g} of {basis:g} reference units "
            f"({pressure_value * 100:.0f}%) are expected to remain unsold without a discount"
        ),
        "time_urgency": (
            f"Time urgency: {data.minutes_until_closing} minutes remain before closing"
        ),
        "historical_demand_softness": (
            f"Historical demand softness: demand "
            f"{data.historical_demand:g} units/day against {basis:g} reference units "
            f"({softness_value * 100:.0f}% softness)"
        ),
        "sales_velocity_gap": (
            f"Sales velocity gap: recent velocity {data.recent_sales_velocity:g} units/hour "
            f"does not cover the stock at risk in the remaining time "
            f"({velocity_gap_value * 100:.0f}% gap)"
        ),
    }

    factors = [
        FactorContribution(
            name=name,
            value=round(values[name], 6),
            weight=FACTOR_WEIGHTS[name],
            contribution=round(values[name] * FACTOR_WEIGHTS[name], 6),
            description=descriptions[name],
        )
        for name in FACTOR_WEIGHTS
    ]
    factors.sort(key=lambda factor: factor.contribution, reverse=True)
    return factors


def _zero_reason(data: RecommendationInput) -> str | None:
    """Return a reason when no discount is useful or allowed, else None."""
    if data.current_remaining_quantity is not None:
        if data.current_remaining_quantity <= 0:
            return "Current remaining stock is zero (sold out); no discount is recommended."
        return None
    if data.predicted_surplus_quantity <= 0:
        return (
            "Predicted surplus is zero and no observed remaining stock was supplied; "
            "no discount is recommended."
        )
    return None


def _constraint_status(data: RecommendationInput, application) -> ConstraintStatus:
    return ConstraintStatus(
        max_discount_percent=float(data.max_discount_percent),
        minimum_selling_price=data.minimum_selling_price,
        effective_max_discount_percent=application.effective_max_discount_percent,
        price_floor_binding=application.price_floor_binding,
    )


def _constraint_warnings(
    data: RecommendationInput, constraints: ConstraintStatus
) -> list[str]:
    warnings: list[str] = []
    if data.max_discount_percent <= 0:
        warnings.append("Merchant maximum discount is 0%; no discount is allowed.")
    if (
        data.minimum_selling_price is not None
        and data.minimum_selling_price >= data.original_price - 1e-9
    ):
        warnings.append(
            "The minimum selling price equals the original price; no discount is allowed."
        )
    if constraints.price_floor_binding:
        warnings.append(
            f"The price floor PKR {data.minimum_selling_price:.2f} limited the discount "
            f"to {constraints.effective_max_discount_percent:g}%."
        )
    return warnings


def recommend_discount(
    data: RecommendationInput | Mapping[str, Any],
) -> RecommendationOutput:
    """Return an explainable discount recommendation for one product."""
    request = parse_recommendation_input(data)
    factors = compute_factors(request)
    score = _clip(sum(factor.contribution for factor in factors))
    raw_discount = float(request.max_discount_percent) * score

    warnings: list[str] = []
    if request.current_remaining_quantity is None:
        warnings.append(
            "current_remaining_quantity was not supplied; predicted_surplus_quantity "
            "is used as the stock at risk."
        )

    expected_unsold = _expected_unsold(request)
    if request.predicted_surplus_quantity <= 0 and expected_unsold > 0:
        warnings.append(
            "Predicted surplus is zero, but recent sales velocity suggests that stock "
            "may remain."
        )

    special_reason = _zero_reason(request)
    if special_reason is None and request.minutes_until_closing == 0:
        special_reason = "No selling time remains before closing; no discount is recommended."
    if special_reason is not None:
        raw_discount = 0.0
        warnings.append(special_reason)

    application = apply_constraints(
        original_price=request.original_price,
        raw_discount_percent=raw_discount,
        max_discount_percent=request.max_discount_percent,
        minimum_selling_price=request.minimum_selling_price,
    )
    constraints = _constraint_status(request, application)
    warnings.extend(_constraint_warnings(request, constraints))

    explanation = build_explanation(
        data=request,
        discount_percent=application.recommended_discount_percent,
        discounted_price=application.discounted_price,
        discount_amount=application.discount_amount_per_unit,
        main_factors=factors,
        constraints=constraints,
        warnings=warnings,
        special_reason=special_reason,
    )

    return RecommendationOutput(
        product_id=request.product_id,
        category=request.category,
        original_price=float(request.original_price),
        recommended_discount_percent=application.recommended_discount_percent,
        discounted_price=application.discounted_price,
        discount_amount_per_unit=application.discount_amount_per_unit,
        explanation=explanation,
        main_factors=factors,
        warnings=warnings,
        constraints=constraints,
    )


def recommend_flat_30(
    data: RecommendationInput | Mapping[str, Any],
) -> RecommendationOutput:
    """Simple baseline: apply a flat 30% discount, limited by merchant constraints."""
    request = parse_recommendation_input(data)
    warnings: list[str] = []
    special_reason = _zero_reason(request)
    if special_reason is None and request.minutes_until_closing == 0:
        special_reason = "No selling time remains before closing; no discount is recommended."

    raw_discount = 0.0 if special_reason is not None else FLAT_BASELINE_PERCENT
    if special_reason is not None:
        warnings.append(special_reason)
    application = apply_constraints(
        original_price=request.original_price,
        raw_discount_percent=raw_discount,
        max_discount_percent=request.max_discount_percent,
        minimum_selling_price=request.minimum_selling_price,
    )
    constraints = _constraint_status(request, application)
    warnings.extend(_constraint_warnings(request, constraints))

    if special_reason is not None:
        explanation = (
            f"Flat 30% baseline: {special_reason} "
            f"Discount: {application.recommended_discount_percent:.1f}%. "
            f"Price: PKR {request.original_price:.2f} -> "
            f"PKR {application.discounted_price:.2f}."
        )
    else:
        explanation = (
            "Flat 30% baseline: apply a 30% discount to remaining stock, limited by the "
            f"merchant maximum discount and price floor. The effective discount is "
            f"{application.recommended_discount_percent:.1f}%: "
            f"PKR {request.original_price:.2f} -> PKR {application.discounted_price:.2f} "
            f"(PKR {application.discount_amount_per_unit:.2f} off per unit)."
        )
        if warnings:
            explanation += " Warnings: " + " ".join(warnings)

    return RecommendationOutput(
        product_id=request.product_id,
        category=request.category,
        original_price=float(request.original_price),
        recommended_discount_percent=application.recommended_discount_percent,
        discounted_price=application.discounted_price,
        discount_amount_per_unit=application.discount_amount_per_unit,
        explanation=explanation,
        main_factors=[],
        warnings=warnings,
        constraints=constraints,
        strategy="flat_30_baseline",
    )
