"""Integrated surplus prediction and discount recommendation evaluation.

Runs the real Task 002 model artifact and the real Task 003 recommendation engine
through the service layer on synthetic scenarios. Writes a separate report:
``evaluation/reports/integrated_pipeline_evaluation.json``.

Synthetic demonstration only. No real restaurant data is used.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from training.discount_recommender.engine import FACTOR_WEIGHTS, recommend_discount
from training.discount_recommender.schema import RecommendationInput
from training.discount_recommender.simulation import (
    DEFAULT_SEED as SIMULATION_DEFAULT_SEED,
)
from training.discount_recommender.simulation import (
    SCENARIO_PROFILES,
    generate_simulated_scenarios,
    profile_counts,
)
from training.surplus_discount_service.errors import (
    ContradictoryPredictionError,
    PredictionValidationError,
)
from training.surplus_discount_service.schemas import (
    IntegratedRecommendationResponse,
    MerchantObservationInput,
    parse_merchant_observation,
)
from training.surplus_discount_service.service import (
    DETERMINISTIC_SOLD_OUT_SOURCE,
    MODEL_INFERENCE_SOURCE,
    SurplusDiscountService,
)
from training.surplus_predictor.generator import PRODUCT_CATALOG, ProductSpec
from training.surplus_predictor.models import predict_surplus
from training.surplus_predictor.schema import FEATURE_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_PATH = (
    REPO_ROOT / "evaluation" / "reports" / "integrated_pipeline_evaluation.json"
)
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "models"
DEFAULT_MODEL_VERSION = "v1"
DEFAULT_N_SCENARIOS = 160
DATA_SOURCE_LABEL = "synthetic_simulation"


def _format_minutes(minutes: int) -> str:
    minutes = minutes % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _parse_hhmm(value: str) -> int:
    hour, minute = int(value[:2]), int(value[3:])
    return hour * 60 + minute


def observation_from_scenario(
    scenario: dict[str, Any],
    product_spec: ProductSpec,
    index: int,
) -> MerchantObservationInput:
    """Convert a Task 003 scenario into a valid merchant observation for Task 002."""
    closing_minute = _parse_hhmm(product_spec.closing_time)
    minutes = int(scenario["minutes_until_closing"])
    observation_minute = (closing_minute - minutes) % (24 * 60)
    observation_date = date(2025, 6, 2) + timedelta(days=index % 28)
    prepared = int(round(float(scenario["prepared_quantity"])))
    remaining = min(prepared, int(round(float(scenario["current_remaining_quantity"]))))
    minimum_price = scenario.get("minimum_selling_price")
    return MerchantObservationInput(
        product_id=str(scenario["product_id"]),
        category=str(scenario["category"]),
        observation_date=observation_date,
        observation_time=_format_minutes(observation_minute),
        closing_time=product_spec.closing_time,
        minutes_until_closing=minutes,
        original_price=float(scenario["original_price"]),
        shelf_life_days=int(product_spec.shelf_life_days),
        prepared_quantity=prepared,
        current_remaining_quantity=remaining,
        historical_demand=float(scenario["historical_demand"]),
        recent_sales_velocity=float(scenario["recent_sales_velocity"]),
        max_discount_percent=float(scenario["max_discount_percent"]),
        minimum_selling_price=float(minimum_price) if minimum_price is not None else None,
    )


def _standalone_prediction(service: SurplusDiscountService, observation: MerchantObservationInput) -> float:
    frame = pd.DataFrame(
        [observation.to_task002_feature_row()], columns=list(FEATURE_COLUMNS)
    )
    values = predict_surplus(service.loaded_model.model, frame)
    return float(np.asarray(values, dtype=float).reshape(-1)[0])


def _standalone_recommendation(
    observation: MerchantObservationInput, predicted_surplus: float
):
    recommendation_input = RecommendationInput(
        product_id=observation.product_id,
        category=observation.category,
        original_price=observation.original_price,
        predicted_surplus_quantity=predicted_surplus,
        current_remaining_quantity=float(observation.current_remaining_quantity),
        prepared_quantity=float(observation.prepared_quantity),
        minutes_until_closing=observation.minutes_until_closing,
        historical_demand=observation.historical_demand,
        recent_sales_velocity=observation.recent_sales_velocity,
        observation_time=observation.observation_time,
        closing_time=observation.closing_time,
        max_discount_percent=observation.max_discount_percent,
        minimum_selling_price=observation.minimum_selling_price,
    )
    return recommend_discount(recommendation_input)


def _invalid_input_checks(base_observation: dict[str, Any]) -> list[dict[str, Any]]:
    def mutated(**changes: Any) -> dict[str, Any]:
        data = dict(base_observation)
        data.update(changes)
        return data

    def without_product(data: dict[str, Any]) -> dict[str, Any]:
        copied = dict(data)
        copied.pop("product_id", None)
        return copied

    base = dict(base_observation)
    cases: list[tuple[str, dict[str, Any]]] = [
        ("negative_remaining", mutated(current_remaining_quantity=-1)),
        ("negative_prepared", mutated(prepared_quantity=-5)),
        (
            "remaining_above_prepared",
            mutated(current_remaining_quantity=base["prepared_quantity"] + 1),
        ),
        ("negative_price", mutated(original_price=-10.0)),
        ("zero_price", mutated(original_price=0.0)),
        ("negative_demand", mutated(historical_demand=-1.0)),
        ("negative_velocity", mutated(recent_sales_velocity=-0.5)),
        ("max_discount_above_100", mutated(max_discount_percent=101.0)),
        ("negative_max_discount", mutated(max_discount_percent=-1.0)),
        ("floor_above_price", mutated(minimum_selling_price=base["original_price"] + 10.0)),
        ("negative_minimum_price", mutated(minimum_selling_price=-1.0)),
        (
            "time_mismatch",
            mutated(minutes_until_closing=min(1440, base["minutes_until_closing"] + 15)),
        ),
        ("invalid_time_format", mutated(closing_time="25:99")),
        ("missing_product_id", without_product(base)),
        ("extra_target_field", mutated(final_leftover_quantity=5.0)),
    ]
    results: list[dict[str, Any]] = []
    for name, data in cases:
        rejected = False
        error_message = ""
        try:
            parse_merchant_observation(data)
        except ValueError as exc:
            rejected = True
            error_message = str(exc)
        results.append(
            {
                "case": name,
                "rejected": rejected,
                "error": error_message[:240],
            }
        )
    return results


def run_integrated_evaluation(
    seed: int = SIMULATION_DEFAULT_SEED,
    n_scenarios: int = DEFAULT_N_SCENARIOS,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    version: str = DEFAULT_MODEL_VERSION,
    report_path: Path | str | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Evaluate the real integrated pipeline and write a small JSON report."""
    service = SurplusDiscountService.from_artifacts(artifacts_dir, version=version)
    scenarios = generate_simulated_scenarios(seed=seed, n_scenarios=n_scenarios)
    catalog = {spec.product_id: spec for spec in PRODUCT_CATALOG}

    observations: list[tuple[dict[str, Any], MerchantObservationInput]] = []
    for index, scenario in enumerate(scenarios):
        spec = catalog[str(scenario["product_id"])]
        observations.append((scenario, observation_from_scenario(scenario, spec, index)))

    success_count = 0
    contradiction_count = 0
    other_error_count = 0
    error_examples: list[dict[str, Any]] = []
    latencies_all_ms: list[float] = []
    latencies_success_ms: list[float] = []
    predicted_values: list[float] = []
    discounts: list[float] = []
    prices: list[float] = []
    floor_applicable = 0
    floor_binding_count = 0
    floor_violations = 0
    max_discount_violations = 0
    price_formula_violations = 0
    warning_count = 0
    prediction_mismatches = 0
    recommendation_mismatches = 0
    model_inference_count = 0
    deterministic_sold_out_count = 0
    deterministic_sold_out_comparisons = 0
    deterministic_sold_out_mismatches = 0
    successful_responses: list[tuple[dict[str, Any], MerchantObservationInput, IntegratedRecommendationResponse]] = []

    for scenario, observation in observations:
        started = time.perf_counter()
        try:
            response = service.recommend(observation)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies_all_ms.append(elapsed_ms)
            latencies_success_ms.append(elapsed_ms)
            success_count += 1
            successful_responses.append((scenario, observation, response))
        except (ContradictoryPredictionError, PredictionValidationError) as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies_all_ms.append(elapsed_ms)
            if isinstance(exc, ContradictoryPredictionError):
                contradiction_count += 1
            else:
                other_error_count += 1
            if len(error_examples) < 8:
                error_examples.append(
                    {
                        "scenario_id": scenario["scenario_id"],
                        "profile": scenario["profile"],
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:240],
                    }
                )
            continue

        prediction = response.prediction
        recommendation = response.recommendation
        predicted_values.append(prediction.predicted_surplus_quantity)
        discounts.append(recommendation.recommended_discount_percent)
        prices.append(recommendation.discounted_price)
        warning_count += len(recommendation.warnings)

        if observation.minimum_selling_price is not None:
            floor_applicable += 1
            if recommendation.discounted_price < observation.minimum_selling_price - 1e-9:
                floor_violations += 1
        if recommendation.constraints.price_floor_binding:
            floor_binding_count += 1
        if recommendation.recommended_discount_percent > observation.max_discount_percent + 1e-9:
            max_discount_violations += 1
        expected_price = round(
            observation.original_price
            * (1.0 - recommendation.recommended_discount_percent / 100.0),
            2,
        )
        if abs(recommendation.discounted_price - expected_price) > 0.011:
            price_formula_violations += 1

        if prediction.prediction_source == DETERMINISTIC_SOLD_OUT_SOURCE:
            deterministic_sold_out_count += 1
            deterministic_sold_out_comparisons += 1
            # Deterministic rule: zero stock must give zero surplus and the same
            # recommendation as the standalone Task 003 engine with zero surplus.
            expected_recommendation = _standalone_recommendation(observation, 0.0)
            if (
                prediction.predicted_surplus_quantity != 0.0
                or observation.current_remaining_quantity != 0
                or expected_recommendation.model_dump() != recommendation.model_dump()
            ):
                deterministic_sold_out_mismatches += 1
        elif prediction.prediction_source == MODEL_INFERENCE_SOURCE:
            model_inference_count += 1
            # Compare with the standalone Task 002 and Task 003 components directly.
            standalone_prediction = _standalone_prediction(service, observation)
            if abs(standalone_prediction - prediction.predicted_surplus_quantity) > 1e-9:
                prediction_mismatches += 1
            standalone_recommendation = _standalone_recommendation(
                observation, standalone_prediction
            )
            if standalone_recommendation.model_dump() != recommendation.model_dump():
                recommendation_mismatches += 1

    # Reproducibility check on up to 25 successful observations.
    # The Random Forest artifact uses n_jobs=-1, so tree sums can differ by a few
    # units in the last floating-point bit. Recommendations must match exactly;
    # predictions must match within a small tolerance.
    prediction_tolerance = 1e-9
    reproducibility_checked = 0
    prediction_mismatches = 0
    recommendation_repeat_mismatches = 0
    exact_serialization_mismatches = 0
    max_prediction_abs_difference = 0.0
    for _scenario, observation, response in successful_responses[:25]:
        reproducibility_checked += 1
        repeated = service.recommend(observation)
        if repeated.model_dump() != response.model_dump():
            exact_serialization_mismatches += 1
        if repeated.recommendation.model_dump() != response.recommendation.model_dump():
            recommendation_repeat_mismatches += 1
        difference = abs(
            repeated.prediction.predicted_surplus_quantity
            - response.prediction.predicted_surplus_quantity
        )
        max_prediction_abs_difference = max(max_prediction_abs_difference, difference)
        if difference > prediction_tolerance:
            prediction_mismatches += 1

    base_observation = observations[0][1].model_dump(mode="json")
    invalid_checks = _invalid_input_checks(base_observation)

    def latency_summary(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"count": 0}
        return {
            "count": len(values),
            "total_ms": round(sum(values), 3),
            "mean_ms": round(statistics.fmean(values), 3),
            "median_ms": round(statistics.median(values), 3),
            "p95_ms": round(float(np.percentile(values, 95)), 3),
            "max_ms": round(max(values), 3),
        }

    scenario_count = len(observations)
    report: dict[str, Any] = {
        "data_source": DATA_SOURCE_LABEL,
        "data_notice": (
            "Synthetic scenarios and synthetic-trained model - demonstration only. "
            "Not real restaurant data and not evidence of real-world performance."
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "scenario_count": scenario_count,
        "scenario_profiles": list(SCENARIO_PROFILES),
        "scenario_profile_counts": profile_counts(scenarios),
        "model": {
            "model_name": service.loaded_model.model_name,
            "model_version": service.loaded_model.version,
            "selected_model": service.loaded_model.selected_model,
            "target_column": service.loaded_model.target_column,
            "data_source": service.loaded_model.data_source,
            "data_notice": service.loaded_model.data_notice,
            "artifact_path": str(service.loaded_model.model_path),
        },
        "pipeline": {
            "steps": [
                "Validate merchant observation",
                "If current_remaining_quantity is 0: deterministic sold-out rule (no model call)",
                "Otherwise build Task 002 feature row",
                "Predict final_leftover_quantity with Task 002 model",
                "Validate predicted surplus against current remaining stock",
                "Map prediction and merchant fields to Task 003 RecommendationInput",
                "Run Task 003 rule-based discount engine",
                "Return combined response",
            ],
            "recommendation_factor_weights": FACTOR_WEIGHTS,
        },
        "pipeline_results": {
            "successful_requests": success_count,
            "model_inference_requests": model_inference_count,
            "deterministic_sold_out_requests": deterministic_sold_out_count,
            "contradictory_predictions": contradiction_count,
            "other_prediction_errors": other_error_count,
            "deterministic_sold_out_rule_checks": deterministic_sold_out_comparisons,
            "deterministic_sold_out_rule_violations": deterministic_sold_out_mismatches,
            "success_rate": round(success_count / scenario_count, 6) if scenario_count else 0.0,
            "prediction_mean_units": round(statistics.fmean(predicted_values), 4)
            if predicted_values
            else 0.0,
            "prediction_min_units": round(min(predicted_values), 4) if predicted_values else 0.0,
            "prediction_max_units": round(max(predicted_values), 4) if predicted_values else 0.0,
            "recommendation_mean_discount_percent": round(statistics.fmean(discounts), 4)
            if discounts
            else 0.0,
            "recommendation_min_discount_percent": round(min(discounts), 4)
            if discounts
            else 0.0,
            "recommendation_max_discount_percent": round(max(discounts), 4)
            if discounts
            else 0.0,
            "discounted_price_min": round(min(prices), 2) if prices else 0.0,
            "discounted_price_max": round(max(prices), 2) if prices else 0.0,
            "total_warnings": warning_count,
            "merchant_floor_applicable_scenarios": floor_applicable,
            "price_floor_violations": floor_violations,
            "price_floor_binding_scenarios": floor_binding_count,
            "max_discount_violations": max_discount_violations,
            "price_formula_violations": price_formula_violations,
        },
        "component_comparison": {
            "description": (
                "Model-inference responses compared with direct calls to the standalone "
                "Task 002 predictor and Task 003 recommender on the same inputs. "
                "Deterministic sold-out responses compared with the standalone Task 003 "
                "recommender given zero predicted surplus (no model call)."
            ),
            "model_inference_requests_compared": model_inference_count,
            "prediction_mismatches": prediction_mismatches,
            "recommendation_mismatches": recommendation_mismatches,
            "deterministic_sold_out_requests_compared": deterministic_sold_out_comparisons,
            "deterministic_sold_out_mismatches": deterministic_sold_out_mismatches,
        },
        "failure_cases": {
            "contradictory_prediction_count": contradiction_count,
            "other_prediction_error_count": other_error_count,
            "examples": error_examples,
            "note": (
                "Zero remaining stock is handled by a deterministic business rule "
                "(deterministic_sold_out) before any model call. For positive remaining "
                "stock, contradictory predictions are not clipped. The service returns an "
                "explicit validation error when predicted surplus exceeds current remaining "
                "stock."
            ),
        },
        "invalid_input_checks": {
            "case_count": len(invalid_checks),
            "all_rejected": all(item["rejected"] for item in invalid_checks),
            "cases": invalid_checks,
        },
        "reproducibility": {
            "checked_requests": reproducibility_checked,
            "prediction_tolerance": prediction_tolerance,
            "prediction_mismatches_beyond_tolerance": prediction_mismatches,
            "max_prediction_abs_difference": max_prediction_abs_difference,
            "recommendation_mismatches": recommendation_repeat_mismatches,
            "exact_serialization_mismatches": exact_serialization_mismatches,
            "reproducible": (
                prediction_mismatches == 0 and recommendation_repeat_mismatches == 0
            ),
            "note": (
                "The Random Forest artifact uses n_jobs=-1. Repeated predictions of the "
                "same row can differ in the last floating-point bits (about 1e-14) from "
                "parallel tree-sum order. Predictions are not rounded. The numerical "
                "tolerance is 1e-9 and recommendations match exactly."
            ),
        },
        "execution_time_ms": {
            "all_requests": latency_summary(latencies_all_ms),
            "successful_requests": latency_summary(latencies_success_ms),
            "note": (
                "Measured on the local Windows machine for service calls including model "
                "prediction and recommendation. Latency varies by machine and load."
            ),
        },
        "example_outputs": [
            {
                "scenario_id": scenario["scenario_id"],
                "profile": scenario["profile"],
                "predicted_surplus_quantity": response.prediction.predicted_surplus_quantity,
                "prediction_source": response.prediction.prediction_source,
                "recommended_discount_percent": response.recommendation.recommended_discount_percent,
                "discounted_price": response.recommendation.discounted_price,
                "warnings": response.recommendation.warnings,
            }
            for scenario, _observation, response in successful_responses[:5]
        ],
        "limitations": [
            "Synthetic scenarios and synthetic-trained model only.",
            "Not validated in real restaurants.",
            "Revenue and profit are not evaluated here.",
            "Contradictory predictions for positive stock are reported as failures, not hidden or clipped.",
            "Zero remaining stock uses a deterministic rule and does not call the ML model.",
        ],
    }
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
        report["report_path"] = str(path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the integrated surplus prediction and discount recommendation evaluation."
    )
    parser.add_argument("--seed", type=int, default=SIMULATION_DEFAULT_SEED)
    parser.add_argument("--scenarios", type=int, default=DEFAULT_N_SCENARIOS)
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    args = parser.parse_args()

    report = run_integrated_evaluation(
        seed=args.seed,
        n_scenarios=args.scenarios,
        artifacts_dir=args.artifacts_dir,
        version=args.model_version,
        report_path=args.report_path,
    )
    summary = {
        "report_path": report.get("report_path"),
        "data_source": report["data_source"],
        "scenario_count": report["scenario_count"],
        "model": report["model"],
        "pipeline_results": report["pipeline_results"],
        "component_comparison": report["component_comparison"],
        "failure_cases": report["failure_cases"],
        "invalid_input_checks": {
            "case_count": report["invalid_input_checks"]["case_count"],
            "all_rejected": report["invalid_input_checks"]["all_rejected"],
        },
        "reproducibility": report["reproducibility"],
        "execution_time_ms": report["execution_time_ms"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
