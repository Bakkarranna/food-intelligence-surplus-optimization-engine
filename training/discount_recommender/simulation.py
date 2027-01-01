"""Controlled synthetic simulation for discount strategy comparison.

SYNTHETIC SIMULATION - DEMONSTRATION ONLY.
The scenarios are generated from stated assumptions. They are not real
restaurant transactions. The simulation is not built to make the intelligent
strategy win. Results are reported as measured.

Demand response model (fixed before results are reported):

- Every scenario has a realized baseline demand ``D`` for the remaining time:
  recent sales velocity x remaining hours x a lognormal day noise draw with
  median 1 and sigma 0.25. The same ``D`` is used for both strategies.
- A discount percentage ``d`` (as a fraction, 0..1) multiplies demand by:

      multiplier(d) = 1 + response_strength * d / (d + saturation_discount)

  The multiplier is 1 at zero discount, rises with the discount, and saturates.
  It never grows without limit, so extra discount does not guarantee extra sales.
- Units sold = min(stock, rounded(D * multiplier)). No profit or cost is
  modelled. Revenue is sales revenue only.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from training.discount_recommender.engine import (
    recommend_discount,
    recommend_flat_30,
)
from training.discount_recommender.schema import RecommendationInput
from training.surplus_predictor.generator import PRODUCT_CATALOG, ProductSpec

DEFAULT_SEED = 42
DEFAULT_N_SCENARIOS = 3000
DEFAULT_RESPONSE_STRENGTH = 0.60
DEFAULT_SATURATION_DISCOUNT = 0.25
DEFAULT_DEMAND_NOISE_SIGMA = 0.25
MINUTES_REFERENCE_WINDOW = 480.0

SCENARIO_PROFILES = [
    "high_demand",
    "low_demand",
    "high_surplus",
    "low_surplus",
    "near_closing",
    "early_window",
    "price_floor_restricted",
    "sold_out",
]

SENSITIVITY_RESPONSE_STRENGTHS = [0.0, 0.25, 0.60, 1.00]
SENSITIVITY_SATURATION_DISCOUNTS = [0.15, 0.25, 0.40]

ENGINE_INPUT_FIELDS = (
    "product_id",
    "category",
    "original_price",
    "predicted_surplus_quantity",
    "current_remaining_quantity",
    "prepared_quantity",
    "minutes_until_closing",
    "historical_demand",
    "recent_sales_velocity",
    "max_discount_percent",
    "minimum_selling_price",
)


def build_engine_input(scenario: dict[str, Any]) -> RecommendationInput:
    """Create a validated engine input from a simulation scenario."""
    data = {field: scenario[field] for field in ENGINE_INPUT_FIELDS if field in scenario}
    if data.get("minimum_selling_price") is None:
        data.pop("minimum_selling_price", None)
    if data.get("current_remaining_quantity") is None:
        data.pop("current_remaining_quantity", None)
    if data.get("prepared_quantity") is None:
        data.pop("prepared_quantity", None)
    return RecommendationInput.model_validate(data)


def generate_simulated_scenarios(
    seed: int = DEFAULT_SEED,
    n_scenarios: int = DEFAULT_N_SCENARIOS,
    demand_noise_sigma: float = DEFAULT_DEMAND_NOISE_SIGMA,
    catalog: list[ProductSpec] | None = None,
) -> list[dict[str, Any]]:
    """Generate reproducible synthetic operating scenarios with a fixed seed."""
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be at least 1")
    if demand_noise_sigma < 0:
        raise ValueError("demand_noise_sigma must not be negative")
    products = list(catalog) if catalog is not None else list(PRODUCT_CATALOG)
    rng = np.random.default_rng(seed)
    scenarios: list[dict[str, Any]] = []

    for index in range(n_scenarios):
        profile = SCENARIO_PROFILES[index % len(SCENARIO_PROFILES)]
        spec = products[int(rng.integers(0, len(products)))]

        history = max(0.0, float(spec.base_daily_demand) * float(rng.lognormal(0.0, 0.20)))
        if profile == "high_demand":
            history *= 1.40
        elif profile == "low_demand":
            history *= 0.50

        prepared = max(
            1, int(round(history * spec.prep_bias * float(rng.uniform(0.85, 1.20))))
        )
        minutes = int(rng.integers(10, 301))
        if profile == "near_closing":
            minutes = int(rng.integers(5, 31))
        elif profile == "early_window":
            minutes = int(rng.integers(180, 421))

        remaining_fraction = float(rng.uniform(0.15, 0.85))
        if profile == "high_surplus":
            remaining_fraction = float(rng.uniform(0.70, 0.95))
        elif profile == "low_surplus":
            remaining_fraction = float(rng.uniform(0.05, 0.25))
        remaining = min(prepared, int(round(prepared * remaining_fraction)))
        if profile == "sold_out":
            remaining = 0

        natural_window_sales = (
            history
            * (minutes / MINUTES_REFERENCE_WINDOW)
            * float(rng.lognormal(0.0, 0.25))
        )
        velocity = natural_window_sales / (minutes / 60.0) if minutes > 0 else 0.0
        if profile == "high_demand":
            velocity *= 1.30
        elif profile == "low_demand":
            velocity *= 0.50

        forecast_leftover = max(
            0.0,
            remaining - natural_window_sales * float(rng.uniform(0.70, 1.20)),
        )
        predicted = min(remaining, int(round(forecast_leftover)))
        if profile == "high_surplus":
            predicted = min(
                remaining,
                max(predicted, int(round(remaining * float(rng.uniform(0.60, 0.95))))),
            )
        elif profile == "low_surplus":
            predicted = min(
                remaining, int(round(remaining * float(rng.uniform(0.0, 0.25))))
            )
        if remaining == 0:
            predicted = 0

        if float(rng.random()) < 0.05:
            max_discount = 0.0
        else:
            max_discount = float(rng.choice([20.0, 25.0, 30.0, 40.0, 50.0]))

        minimum_price: float | None = None
        if profile == "price_floor_restricted" or float(rng.random()) < 0.30:
            if profile == "price_floor_restricted":
                floor_fraction = float(rng.uniform(0.70, 0.88))
            else:
                floor_fraction = float(rng.uniform(0.60, 0.92))
            minimum_price = round(float(spec.price_pkr) * floor_fraction, 2)
            if minimum_price >= float(spec.price_pkr):
                minimum_price = round(float(spec.price_pkr) * 0.90, 2)

        # Realized baseline demand for the remaining window. Shared by both strategies.
        baseline_demand = max(
            0,
            int(
                round(
                    velocity
                    * (minutes / 60.0)
                    * float(rng.lognormal(0.0, demand_noise_sigma))
                )
            ),
        )

        scenarios.append(
            {
                "scenario_id": f"S{index + 1:05d}",
                "profile": profile,
                "product_id": spec.product_id,
                "category": spec.category,
                "original_price": float(spec.price_pkr),
                "predicted_surplus_quantity": float(predicted),
                "current_remaining_quantity": float(remaining),
                "prepared_quantity": float(prepared),
                "minutes_until_closing": int(minutes),
                "historical_demand": round(float(history), 2),
                "recent_sales_velocity": round(float(velocity), 3),
                "max_discount_percent": float(max_discount),
                "minimum_selling_price": minimum_price,
                "baseline_demand_units": int(baseline_demand),
            }
        )
    return scenarios


def demand_uplift_multiplier(
    discount_percent: float,
    response_strength: float = DEFAULT_RESPONSE_STRENGTH,
    saturation_discount: float = DEFAULT_SATURATION_DISCOUNT,
) -> float:
    """Demand multiplier for a discount, with diminishing returns and saturation."""
    if response_strength < 0:
        raise ValueError("response_strength must not be negative")
    if saturation_discount <= 0:
        raise ValueError("saturation_discount must be positive")
    discount_fraction = min(1.0, max(0.0, float(discount_percent) / 100.0))
    if discount_fraction <= 0 or response_strength <= 0:
        return 1.0
    return 1.0 + response_strength * discount_fraction / (
        discount_fraction + saturation_discount
    )


def simulate_sales(
    scenario: dict[str, Any],
    discount_percent: float,
    response_strength: float = DEFAULT_RESPONSE_STRENGTH,
    saturation_discount: float = DEFAULT_SATURATION_DISCOUNT,
) -> tuple[float, float]:
    """Return (units sold, units unsold) for one scenario and one discount."""
    remaining = max(0.0, float(scenario["current_remaining_quantity"]))
    if remaining <= 0:
        return 0.0, 0.0
    multiplier = demand_uplift_multiplier(
        discount_percent,
        response_strength=response_strength,
        saturation_discount=saturation_discount,
    )
    expected_demand = float(scenario["baseline_demand_units"]) * multiplier
    sold = min(remaining, float(int(round(max(0.0, expected_demand)))))
    unsold = max(0.0, remaining - sold)
    return sold, unsold


def recommend_for_scenario(
    scenario: dict[str, Any], strategy: str
) -> dict[str, Any]:
    """Run one strategy on a scenario and return its discount and price."""
    engine_input = build_engine_input(scenario)
    if strategy == "intelligent_discount_engine":
        output = recommend_discount(engine_input)
    elif strategy == "flat_30_baseline":
        output = recommend_flat_30(engine_input)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return {
        "discount_percent": float(output.recommended_discount_percent),
        "discounted_price": float(output.discounted_price),
        "warnings": list(output.warnings),
    }


def prepare_recommendations(
    scenarios: list[dict[str, Any]],
) -> list[dict[str, dict[str, Any]]]:
    """Precompute both strategies on the identical scenario list."""
    return [
        {
            "intelligent_discount_engine": recommend_for_scenario(
                scenario, "intelligent_discount_engine"
            ),
            "flat_30_baseline": recommend_for_scenario(scenario, "flat_30_baseline"),
        }
        for scenario in scenarios
    ]


def build_result_row(
    scenario: dict[str, Any],
    recommendation: dict[str, Any],
    response_strength: float = DEFAULT_RESPONSE_STRENGTH,
    saturation_discount: float = DEFAULT_SATURATION_DISCOUNT,
) -> dict[str, Any]:
    """Simulate one scenario for one strategy and return a result row."""
    remaining = max(0.0, float(scenario["current_remaining_quantity"]))
    original_price = float(scenario["original_price"])
    discount_percent = float(recommendation["discount_percent"])
    discounted_price = float(recommendation["discounted_price"])
    sold, unsold = simulate_sales(
        scenario,
        discount_percent,
        response_strength=response_strength,
        saturation_discount=saturation_discount,
    )
    baseline_sold_no_discount = min(
        remaining, float(max(0, int(scenario["baseline_demand_units"])))
    )
    incremental_units = max(0.0, sold - baseline_sold_no_discount)
    return {
        "scenario_id": scenario["scenario_id"],
        "profile": scenario["profile"],
        "remaining_units": remaining,
        "minutes_until_closing": int(scenario["minutes_until_closing"]),
        "original_price": original_price,
        "discount_percent": discount_percent,
        "discounted_price": discounted_price,
        "units_sold": sold,
        "unsold_units": unsold,
        "baseline_sold_no_discount": baseline_sold_no_discount,
        "incremental_units_sold": incremental_units,
        "gross_sales_revenue": sold * original_price,
        "discounted_revenue": sold * discounted_price,
        "revenue_recovered": incremental_units * discounted_price,
    }


METRIC_DEFINITIONS: dict[str, str] = {
    "available_units": "Sum of current remaining units over all scenarios.",
    "units_sold": "Sum of simulated units sold over all scenarios.",
    "unsold_units": "Sum of simulated units left unsold.",
    "sell_through_rate": "units_sold / available_units (fraction, 0..1).",
    "gross_sales_revenue": (
        "units_sold x original_price. Sales value before discount; this is NOT profit."
    ),
    "discounted_revenue": (
        "units_sold x discounted_price. Actual sales revenue after discount; "
        "costs are not modelled, so this is NOT profit."
    ),
    "revenue_recovered_from_surplus": (
        "Sum over scenarios of max(0, units_sold - units_sold_without_discount) "
        "x discounted_price. Incremental discounted revenue from units that would not "
        "have sold without a discount; not full-price value and not profit."
    ),
    "average_discount_percent": (
        "Unweighted mean recommended discount percentage over scenarios with remaining "
        "stock > 0 and minutes_until_closing > 0; each such scenario has equal weight."
    ),
    "revenue_per_available_unit": (
        "discounted_revenue / available_units. Financial efficiency per available unit."
    ),
}


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate reported metrics from per-scenario result rows."""
    available = sum(row["remaining_units"] for row in rows)
    sold = sum(row["units_sold"] for row in rows)
    unsold = sum(row["unsold_units"] for row in rows)
    gross_revenue = sum(row["gross_sales_revenue"] for row in rows)
    discounted_revenue = sum(row["discounted_revenue"] for row in rows)
    revenue_recovered = sum(row["revenue_recovered"] for row in rows)
    incremental_units = sum(row["incremental_units_sold"] for row in rows)

    discount_rows = [
        row["discount_percent"]
        for row in rows
        if row["remaining_units"] > 0 and row["minutes_until_closing"] > 0
    ]
    average_discount = (
        sum(discount_rows) / len(discount_rows) if discount_rows else 0.0
    )

    return {
        "scenario_count": len(rows),
        "scenarios_with_positive_stock": sum(
            1 for row in rows if row["remaining_units"] > 0
        ),
        "available_units": round(available, 4),
        "units_sold": round(sold, 4),
        "unsold_units": round(unsold, 4),
        "incremental_units_sold_vs_no_discount": round(incremental_units, 4),
        "sell_through_rate": round(sold / available, 6) if available > 0 else 0.0,
        "sell_through_percent": round(100.0 * sold / available, 4) if available > 0 else 0.0,
        "gross_sales_revenue": round(gross_revenue, 2),
        "discounted_revenue": round(discounted_revenue, 2),
        "revenue_recovered_from_surplus": round(revenue_recovered, 2),
        "average_discount_percent": round(average_discount, 4),
        "average_discount_scenario_count": len(discount_rows),
        "revenue_per_available_unit": round(
            discounted_revenue / available, 4
        )
        if available > 0
        else 0.0,
    }


def difference_metrics(intelligent: dict[str, Any], flat: dict[str, Any]) -> dict[str, Any]:
    """Difference between the intelligent engine and the flat 30% baseline."""
    keys = [
        "units_sold",
        "unsold_units",
        "incremental_units_sold_vs_no_discount",
        "gross_sales_revenue",
        "discounted_revenue",
        "revenue_recovered_from_surplus",
        "average_discount_percent",
        "revenue_per_available_unit",
    ]
    difference: dict[str, Any] = {}
    for key in keys:
        difference[key] = round(float(intelligent[key]) - float(flat[key]), 4)
    gap_fraction = float(intelligent["sell_through_rate"]) - float(flat["sell_through_rate"])
    difference["sell_through_rate"] = round(gap_fraction, 6)
    difference["sell_through_gap_percentage_points"] = round(gap_fraction * 100.0, 4)
    return difference


def evaluate_strategies(
    scenarios: list[dict[str, Any]],
    prepared: list[dict[str, dict[str, Any]]] | None = None,
    response_strength: float = DEFAULT_RESPONSE_STRENGTH,
    saturation_discount: float = DEFAULT_SATURATION_DISCOUNT,
) -> dict[str, Any]:
    """Evaluate both strategies on exactly the same scenarios and demand model."""
    prepared = prepared if prepared is not None else prepare_recommendations(scenarios)
    strategy_names = ["intelligent_discount_engine", "flat_30_baseline"]
    rows_by_strategy: dict[str, list[dict[str, Any]]] = {
        name: [] for name in strategy_names
    }
    for scenario, recommendations in zip(scenarios, prepared, strict=True):
        for name in strategy_names:
            rows_by_strategy[name].append(
                build_result_row(
                    scenario,
                    recommendations[name],
                    response_strength=response_strength,
                    saturation_discount=saturation_discount,
                )
            )

    summaries = {
        name: summarize_results(rows_by_strategy[name]) for name in strategy_names
    }
    by_profile: dict[str, Any] = {}
    profiles = sorted({scenario["profile"] for scenario in scenarios})
    for profile in profiles:
        profile_rows = {
            name: [row for row in rows_by_strategy[name] if row["profile"] == profile]
            for name in strategy_names
        }
        profile_summary = {
            name: summarize_results(profile_rows[name]) for name in strategy_names
        }
        by_profile[profile] = {
            **profile_summary,
            "difference_intelligent_minus_flat_30": difference_metrics(
                profile_summary["intelligent_discount_engine"],
                profile_summary["flat_30_baseline"],
            ),
        }

    return {
        "intelligent_discount_engine": summaries["intelligent_discount_engine"],
        "flat_30_baseline": summaries["flat_30_baseline"],
        "difference_intelligent_minus_flat_30": difference_metrics(
            summaries["intelligent_discount_engine"], summaries["flat_30_baseline"]
        ),
        "by_profile": by_profile,
    }


def run_sensitivity_analysis(
    scenarios: list[dict[str, Any]],
    prepared: list[dict[str, dict[str, Any]]] | None = None,
    response_strengths: list[float] | None = None,
    saturation_discounts: list[float] | None = None,
    target_sell_through_gap_pp: float = 10.0,
) -> dict[str, Any]:
    """Repeat the comparison across demand-response assumptions."""
    prepared = prepared if prepared is not None else prepare_recommendations(scenarios)
    response_strengths = (
        list(response_strengths)
        if response_strengths is not None
        else list(SENSITIVITY_RESPONSE_STRENGTHS)
    )
    saturation_discounts = (
        list(saturation_discounts)
        if saturation_discounts is not None
        else list(SENSITIVITY_SATURATION_DISCOUNTS)
    )
    runs: list[dict[str, Any]] = []
    for strength in response_strengths:
        for saturation in saturation_discounts:
            result = evaluate_strategies(
                scenarios,
                prepared=prepared,
                response_strength=strength,
                saturation_discount=saturation,
            )
            intelligent = result["intelligent_discount_engine"]
            flat = result["flat_30_baseline"]
            difference = result["difference_intelligent_minus_flat_30"]
            runs.append(
                {
                    "response_strength": float(strength),
                    "saturation_discount": float(saturation),
                    "intelligent": intelligent,
                    "flat_30_baseline": flat,
                    "difference_intelligent_minus_flat_30": difference,
                    "target_sell_through_gap_pp": float(target_sell_through_gap_pp),
                    "target_sell_through_achieved": bool(
                        difference["sell_through_gap_percentage_points"]
                        >= target_sell_through_gap_pp
                    ),
                }
            )
    return {
        "scenarios_identical_across_runs": True,
        "response_strengths": [float(value) for value in response_strengths],
        "saturation_discounts": [float(value) for value in saturation_discounts],
        "target_sell_through_gap_pp": float(target_sell_through_gap_pp),
        "runs": runs,
    }


def profile_counts(scenarios: list[dict[str, Any]]) -> dict[str, int]:
    """Count scenarios per profile for the report."""
    return dict(Counter(str(scenario["profile"]) for scenario in scenarios))


def round_metric(value: float, digits: int = 4) -> float:
    """Small helper for consistent rounding in docs and reports."""
    return round(float(value), digits)
