"""Human-readable explanations for discount recommendations.

The explanation builder only uses information that is already in the output.
It never invents factors or claims about real-world outcomes.
"""

from __future__ import annotations

from training.discount_recommender.schema import (
    ConstraintStatus,
    FactorContribution,
    RecommendationInput,
)


def format_factor_list(main_factors: list[FactorContribution]) -> str:
    """Return a short readable list of the strongest factors."""
    if not main_factors:
        return "No scoring factor was applied."
    parts = [
        f"{factor.description} (score {factor.value:.2f}, weight {factor.weight:.2f})"
        for factor in main_factors[:3]
    ]
    return "; ".join(parts) + "."


def build_explanation(
    data: RecommendationInput,
    discount_percent: float,
    discounted_price: float,
    discount_amount: float,
    main_factors: list[FactorContribution],
    constraints: ConstraintStatus,
    warnings: list[str],
    special_reason: str | None = None,
) -> str:
    """Build one plain-English explanation for a recommendation."""
    if special_reason is not None:
        sentences = [
            special_reason,
            (
                f"Discount: {discount_percent:.1f}%. "
                f"Price: PKR {data.original_price:.2f} -> PKR {discounted_price:.2f} "
                f"(PKR {discount_amount:.2f} off per unit)."
            ),
        ]
        return " ".join(sentences)

    sentences = [
        (
            f"Recommend a {discount_percent:.1f}% discount for {data.product_id} "
            f"({data.category}): PKR {data.original_price:.2f} -> "
            f"PKR {discounted_price:.2f} per unit "
            f"(PKR {discount_amount:.2f} off)."
        ),
        (
            f"Inputs used: predicted surplus {data.predicted_surplus_quantity:g} units, "
            f"current remaining "
            + (
                f"{data.current_remaining_quantity:g} units"
                if data.current_remaining_quantity is not None
                else "not supplied"
            )
            + f", {data.minutes_until_closing} minutes until closing, "
            f"historical demand {data.historical_demand:g} units/day and "
            f"recent sales velocity {data.recent_sales_velocity:g} units/hour."
        ),
        "Main factors: " + format_factor_list(main_factors),
        (
            f"Merchant limits: maximum discount {constraints.max_discount_percent:g}%"
            + (
                f", minimum selling price PKR {constraints.minimum_selling_price:.2f}"
                if constraints.minimum_selling_price is not None
                else ", no minimum selling price supplied"
            )
            + f"; effective maximum discount {constraints.effective_max_discount_percent:g}%."
        ),
    ]
    if constraints.price_floor_binding:
        sentences.append(
            "The price floor limited the discount, so the suggested price stays at or "
            "above the merchant minimum selling price."
        )
    if warnings:
        sentences.append("Warnings: " + " ".join(warnings))
    return " ".join(sentences)
