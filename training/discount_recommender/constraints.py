"""Business constraints: merchant maximum discount and minimum selling price.

Rules:

- The recommended discount is never negative and never above the merchant
  maximum discount.
- The discounted price is never below the merchant minimum selling price.
- The effective maximum discount is the smaller of the merchant maximum and the
  discount that reaches the price floor.
- When a constraint changes the result, it is reported in the output and the
  explanation says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ConstraintApplication:
    """Outcome of applying merchant limits to a raw discount percentage."""

    raw_discount_percent: float
    recommended_discount_percent: float
    discounted_price: float
    discount_amount_per_unit: float
    effective_max_discount_percent: float
    price_floor_binding: bool


def floor_cap_discount_percent(original_price: float, minimum_selling_price: float | None) -> float:
    """Largest discount percentage that keeps the price at or above the floor."""
    if minimum_selling_price is None:
        return 100.0
    return max(0.0, (1.0 - minimum_selling_price / original_price) * 100.0)


def effective_max_discount_percent(
    original_price: float,
    max_discount_percent: float,
    minimum_selling_price: float | None,
) -> float:
    """Smallest of the merchant maximum and the price-floor cap."""
    floor_cap = floor_cap_discount_percent(original_price, minimum_selling_price)
    return max(0.0, min(float(max_discount_percent), floor_cap))


def apply_constraints(
    original_price: float,
    raw_discount_percent: float,
    max_discount_percent: float,
    minimum_selling_price: float | None,
) -> ConstraintApplication:
    """Apply the merchant maximum and the price floor to a raw discount."""
    floor_cap = floor_cap_discount_percent(original_price, minimum_selling_price)
    effective_max = max(0.0, min(float(max_discount_percent), floor_cap))
    bounded = min(max(float(raw_discount_percent), 0.0), effective_max)
    price_floor_binding = bool(
        minimum_selling_price is not None
        and raw_discount_percent > floor_cap + 1e-9
    )

    # Round down to one decimal place so the result never passes a limit.
    discount = math.floor(bounded * 10.0 + 1e-9) / 10.0
    discount = max(0.0, min(discount, float(max_discount_percent)))
    price = round(original_price * (1.0 - discount / 100.0), 2)

    # 2-decimal price rounding can land a cent below a floor with sub-cent
    # precision. Reduce the discount in 0.01 steps until the price is >= floor.
    if minimum_selling_price is not None and price < minimum_selling_price - 1e-9:
        price_floor_binding = True
        steps = 0
        while (
            discount > 0
            and price < minimum_selling_price - 1e-9
            and steps < 10000
        ):
            discount = round(max(0.0, discount - 0.01), 2)
            price = round(original_price * (1.0 - discount / 100.0), 2)
            steps += 1
        if price < minimum_selling_price - 1e-9:
            # Only possible when a zero-discount 2-decimal price rounds below a
            # sub-cent floor. Keep the zero-discount original price instead.
            if minimum_selling_price <= original_price:
                price = original_price
            else:  # pragma: no cover - schema rejects floor above original price
                price = minimum_selling_price
            discount = 0.0

    amount = round(max(0.0, original_price - price), 2)

    return ConstraintApplication(
        raw_discount_percent=float(raw_discount_percent),
        recommended_discount_percent=round(discount, 2),
        discounted_price=price,
        discount_amount_per_unit=amount,
        effective_max_discount_percent=round(effective_max, 4),
        price_floor_binding=price_floor_binding,
    )
