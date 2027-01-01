"""Representative hand-written scenarios for showing engine behaviour.

These scenarios are not used to tune the engine. They cover common operating
conditions: high and low demand, high and low surplus, near closing, ample time,
price-floor restriction, sold-out stock, missing remaining stock, zero maximum
discount and zero time remaining.
"""

from __future__ import annotations

from typing import Any

REPRESENTATIVE_SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "high_demand_low_surplus",
        "product_id": "P001",
        "category": "bakery",
        "original_price": 40.0,
        "predicted_surplus_quantity": 2.0,
        "current_remaining_quantity": 6.0,
        "prepared_quantity": 60.0,
        "minutes_until_closing": 120,
        "historical_demand": 60.0,
        "recent_sales_velocity": 30.0,
        "observation_time": "19:00",
        "closing_time": "21:00",
        "max_discount_percent": 40.0,
        "minimum_selling_price": None,
    },
    {
        "name": "low_demand_high_surplus",
        "product_id": "P022",
        "category": "dessert",
        "original_price": 200.0,
        "predicted_surplus_quantity": 20.0,
        "current_remaining_quantity": 25.0,
        "prepared_quantity": 30.0,
        "minutes_until_closing": 180,
        "historical_demand": 30.0,
        "recent_sales_velocity": 4.0,
        "observation_time": "18:00",
        "closing_time": "21:00",
        "max_discount_percent": 50.0,
        "minimum_selling_price": None,
    },
    {
        "name": "near_closing_high_surplus",
        "product_id": "P014",
        "category": "snack",
        "original_price": 35.0,
        "predicted_surplus_quantity": 15.0,
        "current_remaining_quantity": 18.0,
        "prepared_quantity": 120.0,
        "minutes_until_closing": 15,
        "historical_demand": 120.0,
        "recent_sales_velocity": 20.0,
        "max_discount_percent": 50.0,
        "minimum_selling_price": None,
    },
    {
        "name": "ample_time_low_surplus",
        "product_id": "P005",
        "category": "rice",
        "original_price": 250.0,
        "predicted_surplus_quantity": 3.0,
        "current_remaining_quantity": 10.0,
        "prepared_quantity": 90.0,
        "minutes_until_closing": 300,
        "historical_demand": 90.0,
        "recent_sales_velocity": 15.0,
        "max_discount_percent": 40.0,
        "minimum_selling_price": None,
    },
    {
        "name": "price_floor_restriction",
        "product_id": "P011",
        "category": "grill",
        "original_price": 300.0,
        "predicted_surplus_quantity": 20.0,
        "current_remaining_quantity": 25.0,
        "prepared_quantity": 70.0,
        "minutes_until_closing": 90,
        "historical_demand": 50.0,
        "recent_sales_velocity": 8.0,
        "max_discount_percent": 50.0,
        "minimum_selling_price": 270.0,
    },
    {
        "name": "sold_out",
        "product_id": "P020",
        "category": "dessert",
        "original_price": 120.0,
        "predicted_surplus_quantity": 0.0,
        "current_remaining_quantity": 0.0,
        "prepared_quantity": 40.0,
        "minutes_until_closing": 60,
        "historical_demand": 40.0,
        "recent_sales_velocity": 10.0,
        "max_discount_percent": 40.0,
        "minimum_selling_price": None,
    },
    {
        "name": "merchant_max_discount_cap",
        "product_id": "P008",
        "category": "curry",
        "original_price": 650.0,
        "predicted_surplus_quantity": 12.0,
        "current_remaining_quantity": 15.0,
        "prepared_quantity": 50.0,
        "minutes_until_closing": 120,
        "historical_demand": 50.0,
        "recent_sales_velocity": 5.0,
        "max_discount_percent": 30.0,
        "minimum_selling_price": None,
    },
    {
        "name": "missing_remaining_stock",
        "product_id": "P003",
        "category": "bakery",
        "original_price": 150.0,
        "predicted_surplus_quantity": 12.0,
        "current_remaining_quantity": None,
        "prepared_quantity": 40.0,
        "minutes_until_closing": 90,
        "historical_demand": 40.0,
        "recent_sales_velocity": 6.0,
        "max_discount_percent": 40.0,
        "minimum_selling_price": None,
    },
    {
        "name": "zero_max_discount",
        "product_id": "P009",
        "category": "curry",
        "original_price": 180.0,
        "predicted_surplus_quantity": 10.0,
        "current_remaining_quantity": 12.0,
        "prepared_quantity": 55.0,
        "minutes_until_closing": 60,
        "historical_demand": 55.0,
        "recent_sales_velocity": 8.0,
        "max_discount_percent": 0.0,
        "minimum_selling_price": None,
    },
    {
        "name": "no_time_remaining",
        "product_id": "P017",
        "category": "beverage",
        "original_price": 100.0,
        "predicted_surplus_quantity": 8.0,
        "current_remaining_quantity": 10.0,
        "prepared_quantity": 60.0,
        "minutes_until_closing": 0,
        "historical_demand": 60.0,
        "recent_sales_velocity": 10.0,
        "max_discount_percent": 40.0,
        "minimum_selling_price": None,
    },
]

REPRESENTATIVE_INPUT_FIELDS = (
    "product_id",
    "category",
    "original_price",
    "predicted_surplus_quantity",
    "current_remaining_quantity",
    "prepared_quantity",
    "minutes_until_closing",
    "historical_demand",
    "recent_sales_velocity",
    "observation_time",
    "closing_time",
    "max_discount_percent",
    "minimum_selling_price",
)


OPTIONAL_INPUT_FIELDS = ("current_remaining_quantity", "minimum_selling_price")


def representative_input(scenario: dict[str, Any]) -> dict[str, Any]:
    """Return only the fields accepted by ``RecommendationInput``."""
    return {
        field: scenario[field]
        for field in REPRESENTATIVE_INPUT_FIELDS
        if field in scenario
        and (field in OPTIONAL_INPUT_FIELDS or scenario[field] is not None)
    }
