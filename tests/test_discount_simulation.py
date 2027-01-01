"""Tests for discount simulation, metrics, fairness and evaluation report."""

from __future__ import annotations

import json

import pytest

from training.discount_recommender.engine import recommend_discount
from training.discount_recommender.evaluation import run_evaluation
from training.discount_recommender.scenarios import (
    REPRESENTATIVE_SCENARIOS,
    representative_input,
)
from training.discount_recommender.simulation import (
    build_engine_input,
    build_result_row,
    demand_uplift_multiplier,
    difference_metrics,
    evaluate_strategies,
    generate_simulated_scenarios,
    prepare_recommendations,
    run_sensitivity_analysis,
    simulate_sales,
    summarize_results,
)


@pytest.fixture(scope="module")
def scenarios():
    return generate_simulated_scenarios(seed=42, n_scenarios=160)


def test_scenario_generation_is_reproducible_and_well_formed():
    first = generate_simulated_scenarios(seed=42, n_scenarios=50)
    second = generate_simulated_scenarios(seed=42, n_scenarios=50)
    assert first == second
    different = generate_simulated_scenarios(seed=43, n_scenarios=50)
    assert first != different

    for scenario in first:
        assert scenario["predicted_surplus_quantity"] >= 0
        assert scenario["current_remaining_quantity"] >= 0
        assert scenario["prepared_quantity"] >= 1
        assert scenario["current_remaining_quantity"] <= scenario["prepared_quantity"]
        assert scenario["predicted_surplus_quantity"] <= scenario["current_remaining_quantity"]
        assert scenario["minutes_until_closing"] >= 0
        assert scenario["recent_sales_velocity"] >= 0
        assert scenario["historical_demand"] >= 0
        assert 0 <= scenario["max_discount_percent"] <= 100
        if scenario["minimum_selling_price"] is not None:
            assert 0 <= scenario["minimum_selling_price"] <= scenario["original_price"]
        # The scenario converts to a valid engine input.
        assert build_engine_input(scenario).product_id == scenario["product_id"]


def test_scenario_profiles_cover_required_conditions():
    scenarios = generate_simulated_scenarios(seed=42, n_scenarios=800)
    profiles = {scenario["profile"] for scenario in scenarios}
    assert {
        "high_demand",
        "low_demand",
        "high_surplus",
        "low_surplus",
        "near_closing",
        "early_window",
        "price_floor_restricted",
        "sold_out",
    } <= profiles
    assert any(scenario["current_remaining_quantity"] == 0 for scenario in scenarios)
    assert any(scenario["minimum_selling_price"] is not None for scenario in scenarios)
    assert len({scenario["category"] for scenario in scenarios}) > 1
    assert any(scenario["original_price"] >= 650 for scenario in scenarios)
    assert any(scenario["original_price"] <= 35 for scenario in scenarios)


def test_demand_uplift_has_diminishing_returns_and_is_bounded():
    assert demand_uplift_multiplier(0.0) == 1.0
    multipliers = [demand_uplift_multiplier(value) for value in (0, 10, 20, 30, 50, 100)]
    assert all(multipliers[i] <= multipliers[i + 1] for i in range(len(multipliers) - 1))
    uplifts = [value - 1.0 for value in multipliers]
    increments = [uplifts[i + 1] - uplifts[i] for i in range(1, len(uplifts) - 1)]
    assert all(increment > 0 for increment in increments)
    assert increments[0] > increments[-1], "Extra discount must add less and less demand"
    assert multipliers[-1] <= 1.0 + 0.60 + 1e-9
    assert demand_uplift_multiplier(50.0, response_strength=0.0) == 1.0
    with pytest.raises(ValueError):
        demand_uplift_multiplier(10.0, response_strength=-0.1)
    with pytest.raises(ValueError):
        demand_uplift_multiplier(10.0, saturation_discount=0.0)


def test_simulate_sales_is_bounded_and_monotonic(scenarios):
    for scenario in scenarios[:60]:
        remaining = scenario["current_remaining_quantity"]
        sold_zero, unsold_zero = simulate_sales(scenario, 0.0)
        sold_high, unsold_high = simulate_sales(scenario, 50.0)
        assert sold_zero >= 0 and unsold_zero >= 0
        assert sold_high >= 0 and unsold_high >= 0
        assert sold_zero + unsold_zero == pytest.approx(remaining)
        assert sold_high + unsold_high == pytest.approx(remaining)
        assert sold_high >= sold_zero
        assert sold_high <= remaining
        # Zero-stock scenarios never sell negative or positive units.
        if remaining == 0:
            assert sold_zero == 0 and sold_high == 0


def test_metric_calculation_correctness_from_source_rows():
    rows = [
        {
            "scenario_id": "S1",
            "profile": "high_surplus",
            "remaining_units": 10.0,
            "minutes_until_closing": 60,
            "original_price": 100.0,
            "discount_percent": 20.0,
            "discounted_price": 80.0,
            "units_sold": 6.0,
            "unsold_units": 4.0,
            "baseline_sold_no_discount": 4.0,
            "incremental_units_sold": 2.0,
            "gross_sales_revenue": 600.0,
            "discounted_revenue": 480.0,
            "revenue_recovered": 160.0,
        },
        {
            "scenario_id": "S2",
            "profile": "sold_out",
            "remaining_units": 0.0,
            "minutes_until_closing": 60,
            "original_price": 50.0,
            "discount_percent": 0.0,
            "discounted_price": 50.0,
            "units_sold": 0.0,
            "unsold_units": 0.0,
            "baseline_sold_no_discount": 0.0,
            "incremental_units_sold": 0.0,
            "gross_sales_revenue": 0.0,
            "discounted_revenue": 0.0,
            "revenue_recovered": 0.0,
        },
    ]
    summary = summarize_results(rows)
    assert summary["scenario_count"] == 2
    assert summary["scenarios_with_positive_stock"] == 1
    assert summary["available_units"] == 10.0
    assert summary["units_sold"] == 6.0
    assert summary["unsold_units"] == 4.0
    assert summary["sell_through_rate"] == pytest.approx(0.6)
    assert summary["sell_through_percent"] == pytest.approx(60.0)
    assert summary["gross_sales_revenue"] == 600.0
    assert summary["discounted_revenue"] == 480.0
    assert summary["revenue_recovered_from_surplus"] == 160.0
    assert summary["incremental_units_sold_vs_no_discount"] == 2.0
    assert summary["average_discount_percent"] == pytest.approx(20.0)
    assert summary["average_discount_scenario_count"] == 1
    assert summary["revenue_per_available_unit"] == pytest.approx(48.0)


def test_average_discount_is_unweighted_across_eligible_scenarios():
    rows = [
        {
            "scenario_id": "S1",
            "profile": "high_surplus",
            "remaining_units": 10.0,
            "minutes_until_closing": 60,
            "original_price": 100.0,
            "discount_percent": 10.0,
            "discounted_price": 90.0,
            "units_sold": 5.0,
            "unsold_units": 5.0,
            "baseline_sold_no_discount": 5.0,
            "incremental_units_sold": 0.0,
            "gross_sales_revenue": 500.0,
            "discounted_revenue": 450.0,
            "revenue_recovered": 0.0,
        },
        {
            "scenario_id": "S2",
            "profile": "low_surplus",
            "remaining_units": 90.0,
            "minutes_until_closing": 60,
            "original_price": 100.0,
            "discount_percent": 50.0,
            "discounted_price": 50.0,
            "units_sold": 45.0,
            "unsold_units": 45.0,
            "baseline_sold_no_discount": 45.0,
            "incremental_units_sold": 0.0,
            "gross_sales_revenue": 4500.0,
            "discounted_revenue": 2250.0,
            "revenue_recovered": 0.0,
        },
        {
            "scenario_id": "S3",
            "profile": "sold_out",
            "remaining_units": 0.0,
            "minutes_until_closing": 0,
            "original_price": 100.0,
            "discount_percent": 0.0,
            "discounted_price": 100.0,
            "units_sold": 0.0,
            "unsold_units": 0.0,
            "baseline_sold_no_discount": 0.0,
            "incremental_units_sold": 0.0,
            "gross_sales_revenue": 0.0,
            "discounted_revenue": 0.0,
            "revenue_recovered": 0.0,
        },
    ]
    summary = summarize_results(rows)
    # Unweighted mean of 10% and 50% = 30%; unit-weighted would be 46%.
    assert summary["average_discount_percent"] == pytest.approx(30.0)
    assert summary["average_discount_scenario_count"] == 2


def test_result_row_matches_manual_calculation():
    scenario = {
        "scenario_id": "S1",
        "profile": "high_surplus",
        "current_remaining_quantity": 20.0,
        "minutes_until_closing": 60,
        "original_price": 100.0,
        "baseline_demand_units": 10,
    }
    recommendation = {"discount_percent": 30.0, "discounted_price": 70.0}
    row = build_result_row(scenario, recommendation)
    multiplier = demand_uplift_multiplier(30.0)
    expected_sold = min(20.0, float(round(10 * multiplier)))
    assert row["units_sold"] == expected_sold
    assert row["unsold_units"] == pytest.approx(20.0 - expected_sold)
    assert row["gross_sales_revenue"] == pytest.approx(expected_sold * 100.0)
    assert row["discounted_revenue"] == pytest.approx(expected_sold * 70.0)
    assert row["revenue_recovered"] == pytest.approx(
        max(0.0, expected_sold - 10.0) * 70.0
    )


def test_fair_comparison_uses_identical_scenarios(scenarios):
    prepared = prepare_recommendations(scenarios)
    results = evaluate_strategies(scenarios, prepared=prepared)
    intelligent = results["intelligent_discount_engine"]
    flat = results["flat_30_baseline"]
    assert intelligent["scenario_count"] == flat["scenario_count"] == len(scenarios)
    assert intelligent["available_units"] == flat["available_units"]
    assert intelligent["scenarios_with_positive_stock"] == flat["scenarios_with_positive_stock"]

    # Same baseline demand for both strategies.
    for scenario, recommendations in list(zip(scenarios, prepared, strict=True))[:30]:
        row_intelligent = build_result_row(
            scenario, recommendations["intelligent_discount_engine"]
        )
        row_flat = build_result_row(scenario, recommendations["flat_30_baseline"])
        assert row_intelligent["baseline_sold_no_discount"] == row_flat[
            "baseline_sold_no_discount"
        ]

    # Difference metrics match the reported summaries.
    difference = difference_metrics(intelligent, flat)
    assert results["difference_intelligent_minus_flat_30"] == difference
    assert difference["units_sold"] == pytest.approx(
        intelligent["units_sold"] - flat["units_sold"], abs=1e-4
    )
    assert difference["sell_through_gap_percentage_points"] == pytest.approx(
        (intelligent["sell_through_rate"] - flat["sell_through_rate"]) * 100.0,
        abs=1e-3,
    )

    # Per-profile results cover every profile and add up to the full totals.
    assert set(results["by_profile"]) == {s["profile"] for s in scenarios}
    profile_sold = sum(
        block["intelligent_discount_engine"]["units_sold"]
        for block in results["by_profile"].values()
    )
    assert profile_sold == pytest.approx(intelligent["units_sold"], abs=1e-3)


def test_simulation_never_produces_invalid_quantities_or_prices(scenarios):
    prepared = prepare_recommendations(scenarios)
    for scenario, recommendations in zip(scenarios, prepared, strict=True):
        for name in ("intelligent_discount_engine", "flat_30_baseline"):
            recommendation = recommendations[name]
            discount = recommendation["discount_percent"]
            price = recommendation["discounted_price"]
            assert 0 <= discount <= scenario["max_discount_percent"] + 1e-9
            assert price >= 0
            assert price <= scenario["original_price"] + 1e-9
            if scenario["minimum_selling_price"] is not None:
                assert price >= scenario["minimum_selling_price"] - 1e-9, (
                    f"{name} went below the price floor in {scenario['scenario_id']}"
                )
            row = build_result_row(scenario, recommendation)
            assert row["units_sold"] >= 0
            assert row["unsold_units"] >= 0
            assert row["units_sold"] <= row["remaining_units"]
            assert row["discounted_revenue"] >= 0
            assert row["incremental_units_sold"] >= 0


def test_sensitivity_analysis_structure_and_zero_response(scenarios):
    prepared = prepare_recommendations(scenarios)
    analysis = run_sensitivity_analysis(
        scenarios,
        prepared=prepared,
        response_strengths=[0.0, 0.6],
        saturation_discounts=[0.25],
    )
    assert analysis["scenarios_identical_across_runs"] is True
    assert len(analysis["runs"]) == 2
    zero_run = analysis["runs"][0]
    assert zero_run["response_strength"] == 0.0
    # With no demand response, discount cannot change units sold.
    assert zero_run["difference_intelligent_minus_flat_30"][
        "sell_through_gap_percentage_points"
    ] == pytest.approx(0.0, abs=1e-6)
    assert zero_run["intelligent"]["units_sold"] == pytest.approx(
        zero_run["flat_30_baseline"]["units_sold"]
    )
    # The intelligent engine still loses less revenue to discount with no response.
    assert zero_run["intelligent"]["discounted_revenue"] >= zero_run[
        "flat_30_baseline"
    ]["discounted_revenue"]
    for run in analysis["runs"]:
        difference = run["difference_intelligent_minus_flat_30"]
        assert run["target_sell_through_achieved"] is (
            difference["sell_through_gap_percentage_points"] >= 10.0
        )
        assert run["intelligent"]["units_sold"] >= 0
        assert run["intelligent"]["unsold_units"] >= 0


def test_evaluation_report_is_reproducible_and_complete(tmp_path):
    report_path = tmp_path / "discount_evaluation.json"
    run_evaluation(seed=42, n_scenarios=120, report_path=report_path)
    assert report_path.exists()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["data_source"] == "synthetic_simulation"
    assert saved["seed"] == 42
    assert saved["scenario_count"] == 120
    for key in (
        "results",
        "sensitivity_analysis",
        "representative_scenarios",
        "evaluation_target",
        "metric_definitions",
        "demand_response_model",
    ):
        assert key in saved
    results = saved["results"]
    for key in (
        "available_units",
        "units_sold",
        "unsold_units",
        "sell_through_rate",
        "gross_sales_revenue",
        "discounted_revenue",
        "revenue_recovered_from_surplus",
        "average_discount_percent",
        "revenue_per_available_unit",
    ):
        assert key in results["intelligent_discount_engine"]
        assert key in results["flat_30_baseline"]
    target = saved["evaluation_target"]
    gap = results["difference_intelligent_minus_flat_30"][
        "sell_through_gap_percentage_points"
    ]
    assert target["measured_sell_through_gap_percentage_points"] == gap
    assert target["achieved"] is (gap >= 10.0)
    assert len(saved["representative_scenarios"]) == len(REPRESENTATIVE_SCENARIOS)

    # Same seed and scenario count give the same measured results.
    scenarios = generate_simulated_scenarios(seed=42, n_scenarios=120)
    repeated = evaluate_strategies(scenarios)
    assert repeated["intelligent_discount_engine"] == results["intelligent_discount_engine"]
    assert repeated["flat_30_baseline"] == results["flat_30_baseline"]


def test_representative_scenarios_cover_conditions_and_are_valid():
    names = {scenario["name"] for scenario in REPRESENTATIVE_SCENARIOS}
    assert {
        "high_demand_low_surplus",
        "low_demand_high_surplus",
        "near_closing_high_surplus",
        "ample_time_low_surplus",
        "price_floor_restriction",
        "sold_out",
        "zero_max_discount",
        "no_time_remaining",
    } <= names
    outputs = {}
    for scenario in REPRESENTATIVE_SCENARIOS:
        output = recommend_discount(representative_input(scenario))
        outputs[scenario["name"]] = output
        assert 0 <= output.recommended_discount_percent <= scenario["max_discount_percent"]
        assert output.discounted_price > 0
        if scenario["minimum_selling_price"] is not None:
            assert output.discounted_price >= scenario["minimum_selling_price"]
    assert outputs["sold_out"].recommended_discount_percent == 0.0
    assert outputs["no_time_remaining"].recommended_discount_percent == 0.0
    assert outputs["zero_max_discount"].recommended_discount_percent == 0.0
    assert outputs["price_floor_restriction"].discounted_price == pytest.approx(270.0)
    assert outputs["missing_remaining_stock"].warnings
    assert (
        outputs["low_demand_high_surplus"].recommended_discount_percent
        > outputs["high_demand_low_surplus"].recommended_discount_percent
    )
