"""Reproducible discount recommendation evaluation and report writer.

Run:
    python -m training.discount_recommender.evaluation

Writes ``evaluation/reports/discount_evaluation.json`` (small JSON report).
Synthetic simulation only. No real transaction data is used.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training.discount_recommender.engine import (
    FACTOR_WEIGHTS,
    FLAT_BASELINE_PERCENT,
    recommend_discount,
    recommend_flat_30,
)
from training.discount_recommender.scenarios import (
    REPRESENTATIVE_SCENARIOS,
    representative_input,
)
from training.discount_recommender.simulation import (
    DEFAULT_DEMAND_NOISE_SIGMA,
    DEFAULT_N_SCENARIOS,
    DEFAULT_RESPONSE_STRENGTH,
    DEFAULT_SATURATION_DISCOUNT,
    DEFAULT_SEED,
    MINUTES_REFERENCE_WINDOW,
    SCENARIO_PROFILES,
    evaluate_strategies,
    generate_simulated_scenarios,
    prepare_recommendations,
    profile_counts,
    run_sensitivity_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_PATH = (
    REPO_ROOT / "evaluation" / "reports" / "discount_evaluation.json"
)
TARGET_SELL_THROUGH_GAP_PP = 10.0
DATA_SOURCE_LABEL = "synthetic_simulation"


def run_representative_scenarios() -> list[dict[str, Any]]:
    """Run both strategies on the hand-written representative scenarios."""
    results: list[dict[str, Any]] = []
    for scenario in REPRESENTATIVE_SCENARIOS:
        data = representative_input(scenario)
        intelligent = recommend_discount(data)
        flat = recommend_flat_30(data)
        results.append(
            {
                "name": scenario["name"],
                "input": data,
                "intelligent_discount_engine": intelligent.model_dump(),
                "flat_30_baseline": flat.model_dump(),
            }
        )
    return results


def run_evaluation(
    seed: int = DEFAULT_SEED,
    n_scenarios: int = DEFAULT_N_SCENARIOS,
    response_strength: float = DEFAULT_RESPONSE_STRENGTH,
    saturation_discount: float = DEFAULT_SATURATION_DISCOUNT,
    demand_noise_sigma: float = DEFAULT_DEMAND_NOISE_SIGMA,
    report_path: Path | str | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run the full simulation evaluation and optionally write the report."""
    scenarios = generate_simulated_scenarios(
        seed=seed,
        n_scenarios=n_scenarios,
        demand_noise_sigma=demand_noise_sigma,
    )
    prepared = prepare_recommendations(scenarios)
    results = evaluate_strategies(
        scenarios,
        prepared=prepared,
        response_strength=response_strength,
        saturation_discount=saturation_discount,
    )
    sensitivity = run_sensitivity_analysis(
        scenarios,
        prepared=prepared,
        target_sell_through_gap_pp=TARGET_SELL_THROUGH_GAP_PP,
    )

    difference = results["difference_intelligent_minus_flat_30"]
    target_achieved = bool(
        difference["sell_through_gap_percentage_points"] >= TARGET_SELL_THROUGH_GAP_PP
    )

    report: dict[str, Any] = {
        "data_source": DATA_SOURCE_LABEL,
        "data_notice": (
            "Synthetic simulation - demonstration only. Not real transaction data and "
            "not evidence of real-world sales uplift."
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "scenario_count": n_scenarios,
        "scenario_profiles": list(SCENARIO_PROFILES),
        "scenario_profile_counts": profile_counts(scenarios),
        "demand_noise_sigma": demand_noise_sigma,
        "strategies": {
            "intelligent": "intelligent_discount_engine (rule-based, not a trained model)",
            "baseline": (
                f"flat_{int(FLAT_BASELINE_PERCENT)}_percent discount baseline, bounded by "
                "the same merchant maximum discount and price floor"
            ),
        },
        "engine_factor_weights": FACTOR_WEIGHTS,
        "demand_response_model": {
            "description": (
                "Realized baseline demand D per scenario is shared by both strategies. "
                "A discount d (fraction) multiplies demand by "
                "1 + response_strength * d / (d + saturation_discount)."
            ),
            "response_strength": response_strength,
            "saturation_discount": saturation_discount,
            "baseline_demand_noise_sigma": demand_noise_sigma,
            "reference_selling_window_minutes": MINUTES_REFERENCE_WINDOW,
            "diminishing_returns": True,
            "bounded_uplift": True,
        },
        "metric_definitions": {
            "available_units": "Sum of current remaining units over all scenarios.",
            "units_sold": "Sum of simulated units sold over all scenarios.",
            "unsold_units": "Sum of simulated units left unsold.",
            "sell_through_rate": "units_sold / available_units (fraction, 0..1).",
            "sell_through_percent": "100 x sell_through_rate.",
            "gross_sales_revenue": (
                "units_sold x original_price. Sales value before discount; NOT profit."
            ),
            "discounted_revenue": (
                "units_sold x discounted_price. Actual sales revenue; costs not modelled, "
                "so NOT profit."
            ),
            "revenue_recovered_from_surplus": (
                "Sum of max(0, units_sold - units_sold_without_discount) x discounted_price. "
                "Incremental discounted revenue from otherwise-unsold units; not full-price "
                "value and not profit."
            ),
            "average_discount_percent": (
                "Unweighted mean recommended discount over scenarios with remaining stock "
                "> 0 and minutes_until_closing > 0; each such scenario has equal weight."
            ),
            "revenue_per_available_unit": (
                "discounted_revenue / available_units."
            ),
        },
        "results": results,
        "evaluation_target": {
            "description": (
                "Approved proposal target: at least 10 percentage points higher "
                "sell-through than the flat 30% strategy in simulation."
            ),
            "target_sell_through_gap_percentage_points": TARGET_SELL_THROUGH_GAP_PP,
            "measured_sell_through_gap_percentage_points": difference[
                "sell_through_gap_percentage_points"
            ],
            "achieved": target_achieved,
        },
        "sensitivity_analysis": sensitivity,
        "representative_scenarios": run_representative_scenarios(),
        "limitations": [
            "Synthetic simulation only; no real restaurant transactions are used.",
            "No product costs, waste disposal costs, staff costs or taxes are modelled.",
            "Revenue is not profit.",
            "Demand response is an assumed curve, not measured customer behaviour.",
            "The engine is rule-based, not a trained machine-learning model.",
        ],
    }

    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the synthetic discount recommendation simulation evaluation."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--scenarios", type=int, default=DEFAULT_N_SCENARIOS)
    parser.add_argument("--response-strength", type=float, default=DEFAULT_RESPONSE_STRENGTH)
    parser.add_argument(
        "--saturation-discount", type=float, default=DEFAULT_SATURATION_DISCOUNT
    )
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument(
        "--show-representative",
        action="store_true",
        help="Include representative scenario outputs in the printed summary.",
    )
    args = parser.parse_args()

    report = run_evaluation(
        seed=args.seed,
        n_scenarios=args.scenarios,
        response_strength=args.response_strength,
        saturation_discount=args.saturation_discount,
        report_path=args.report_path,
    )
    summary: dict[str, Any] = {
        "report_path": report.get("report_path"),
        "data_source": report["data_source"],
        "seed": report["seed"],
        "scenario_count": report["scenario_count"],
        "results": {
            "intelligent_discount_engine": report["results"]["intelligent_discount_engine"],
            "flat_30_baseline": report["results"]["flat_30_baseline"],
            "difference_intelligent_minus_flat_30": report["results"][
                "difference_intelligent_minus_flat_30"
            ],
        },
        "evaluation_target": report["evaluation_target"],
    }
    if args.show_representative:
        summary["representative_scenarios"] = [
            {
                "name": item["name"],
                "discount_percent": item["intelligent_discount_engine"][
                    "recommended_discount_percent"
                ],
                "discounted_price": item["intelligent_discount_engine"]["discounted_price"],
                "warnings": item["intelligent_discount_engine"]["warnings"],
            }
            for item in report["representative_scenarios"]
        ]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
