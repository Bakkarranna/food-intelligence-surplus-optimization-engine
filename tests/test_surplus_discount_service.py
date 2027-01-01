"""Tests for the surplus and discount integration service.

Tests marked with "actual model" use a reproducibly trained Task 002 artifact in
a temporary directory. Tests with "stub model" use a small deterministic stub to
test failure paths and constraints without relying on a particular model output.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.discount_recommender.engine import recommend_discount
from training.surplus_discount_service.errors import (
    ContradictoryPredictionError,
    ModelArtifactError,
    ModelArtifactNotFoundError,
)
from training.surplus_discount_service.model_store import (
    LoadedSurplusModel,
    load_surplus_model,
)
from training.surplus_discount_service.schemas import (
    MerchantObservationInput,
    parse_merchant_observation,
)
from training.surplus_discount_service.service import SurplusDiscountService
from training.surplus_predictor.experiment import run_experiment
from training.surplus_predictor.models import predict_surplus
from training.surplus_predictor.schema import FEATURE_COLUMNS, TARGET_COLUMN


def observation_data(**overrides):
    data = {
        "product_id": "P001",
        "category": "bakery",
        "observation_date": "2025-06-15",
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


class StubModel:
    """Deterministic Task 002-compatible model stub for unit tests."""

    def __init__(self, prediction: float) -> None:
        self.prediction = prediction
        self.last_columns: list[str] | None = None
        self.call_count = 0

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        self.call_count += 1
        self.last_columns = list(frame.columns)
        return np.full(len(frame), self.prediction, dtype=float)


def stub_service(prediction: float) -> tuple[SurplusDiscountService, StubModel]:
    model = StubModel(prediction)
    loaded = LoadedSurplusModel(
        model=model,
        metadata={
            "model_name": "surplus_predictor",
            "version": "stub-v1",
            "selected_model": "stub_model",
            "target_column": TARGET_COLUMN,
            "data_source": "synthetic",
            "data_notice": "Stub model for unit tests.",
            "feature_columns": FEATURE_COLUMNS,
        },
        model_path=Path("stub/model.joblib"),
        metadata_path=Path("stub/metadata.json"),
    )
    return SurplusDiscountService(loaded), model


@pytest.fixture(scope="module")
def trained_model_artifacts(tmp_path_factory):
    """Train a small real Task 002 model reproducibly for integration tests."""
    base = tmp_path_factory.mktemp("integrated_model")
    summary = run_experiment(
        seed=42,
        n_days=30,
        data_path=base / "data.csv",
        artifacts_dir=base / "artifacts",
        metrics_path=base / "metrics.json",
    )
    return base / "artifacts", summary["version"], summary["selected_model"]


@pytest.fixture(scope="module")
def actual_service(trained_model_artifacts):
    artifacts_dir, version, _selected = trained_model_artifacts
    return SurplusDiscountService.from_artifacts(artifacts_dir, version=version)


def test_actual_model_service_end_to_end(actual_service, trained_model_artifacts):
    artifacts_dir, version, selected_model = trained_model_artifacts
    observation = MerchantObservationInput.model_validate(observation_data())
    response = actual_service.recommend(observation)

    assert response.prediction.prediction_source == "model_inference"
    assert response.prediction.model_name == "surplus_predictor"
    assert response.prediction.model_version == version
    assert response.prediction.selected_model == selected_model
    assert response.prediction.target_column == TARGET_COLUMN
    assert response.prediction.data_source == "synthetic"
    assert 0 <= response.prediction.predicted_surplus_quantity <= 45
    assert response.prediction.current_remaining_quantity == 45.0

    recommendation = response.recommendation
    assert 0 <= recommendation.recommended_discount_percent <= 40
    assert recommendation.discounted_price == pytest.approx(
        round(40.0 * (1 - recommendation.recommended_discount_percent / 100), 2)
    )
    assert recommendation.strategy == "rule_based_engine"
    assert recommendation.explanation
    assert len(recommendation.main_factors) == 4
    assert isinstance(recommendation.warnings, list)

    # Integration must not change the standalone Task 002 or Task 003 outputs.
    feature_frame = pd.DataFrame(
        [observation.to_task002_feature_row()], columns=list(FEATURE_COLUMNS)
    )
    direct_prediction = float(
        predict_surplus(actual_service.loaded_model.model, feature_frame)[0]
    )
    assert response.prediction.predicted_surplus_quantity == pytest.approx(
        direct_prediction, abs=1e-9
    )
    direct_recommendation = recommend_discount(
        {
            "product_id": "P001",
            "category": "bakery",
            "original_price": 40.0,
            "predicted_surplus_quantity": direct_prediction,
            "current_remaining_quantity": 45.0,
            "prepared_quantity": 60.0,
            "minutes_until_closing": 120,
            "historical_demand": 60.0,
            "recent_sales_velocity": 4.0,
            "observation_time": "19:00",
            "closing_time": "21:00",
            "max_discount_percent": 40.0,
            "minimum_selling_price": None,
        }
    )
    assert direct_recommendation.model_dump() == recommendation.model_dump()


def test_actual_model_pipeline_is_reproducible(actual_service):
    observation = MerchantObservationInput.model_validate(observation_data())
    first = actual_service.recommend(observation)
    second = actual_service.recommend(observation)
    assert first.prediction.predicted_surplus_quantity == pytest.approx(
        second.prediction.predicted_surplus_quantity, abs=1e-9
    )
    assert first.recommendation.model_dump() == second.recommendation.model_dump()


def test_stub_model_receives_only_task002_feature_columns():
    service, model = stub_service(10.0)
    observation = MerchantObservationInput.model_validate(observation_data())
    response = service.recommend(observation)
    assert model.last_columns == list(FEATURE_COLUMNS)
    assert set(model.last_columns).isdisjoint(
        {"final_leftover_quantity", "final_sold_quantity"}
    )
    assert response.prediction.predicted_surplus_quantity == 10.0


def test_stub_model_prediction_above_remaining_is_rejected():
    service, model = stub_service(46.0)
    observation = MerchantObservationInput.model_validate(observation_data())
    with pytest.raises(ContradictoryPredictionError, match="exceeds current remaining stock"):
        service.recommend(observation)
    assert model.call_count == 1


def test_stub_model_zero_remaining_stock_gives_sold_out_recommendation():
    service, model = stub_service(0.5)
    observation = MerchantObservationInput.model_validate(
        observation_data(current_remaining_quantity=0)
    )
    response = service.recommend(observation)
    assert response.prediction.predicted_surplus_quantity == 0.0
    assert response.prediction.prediction_source == "deterministic_sold_out"
    assert model.call_count == 0
    assert response.recommendation.recommended_discount_percent == 0.0
    assert response.recommendation.discounted_price == observation.original_price
    assert response.recommendation.discount_amount_per_unit == 0.0
    assert response.recommendation.explanation
    assert any("sold out" in warning.lower() for warning in response.recommendation.warnings)


def test_zero_stock_does_not_invoke_model_even_with_positive_prediction_stub():
    service, model = stub_service(30.0)
    observation = MerchantObservationInput.model_validate(
        observation_data(current_remaining_quantity=0)
    )
    assert service.predict_surplus(observation) == 0.0
    response = service.recommend(observation)
    assert response.prediction.prediction_source == "deterministic_sold_out"
    assert model.call_count == 0


def test_missing_model_artifact_does_not_block_sold_out_handling(tmp_path):
    service = SurplusDiscountService.from_artifacts(tmp_path, version="v1")
    observation = MerchantObservationInput.model_validate(
        observation_data(current_remaining_quantity=0)
    )
    response = service.recommend(observation)
    assert response.prediction.predicted_surplus_quantity == 0.0
    assert response.prediction.prediction_source == "deterministic_sold_out"
    assert response.prediction.model_name == "not_invoked"
    assert response.recommendation.recommended_discount_percent == 0.0


def test_missing_model_artifact_still_fails_positive_stock(tmp_path):
    service = SurplusDiscountService.from_artifacts(tmp_path, version="v1")
    observation = MerchantObservationInput.model_validate(observation_data())
    with pytest.raises(ModelArtifactNotFoundError):
        service.recommend(observation)


def test_positive_stock_invokes_model_and_reports_model_inference():
    service, model = stub_service(10.0)
    observation = MerchantObservationInput.model_validate(observation_data())
    response = service.recommend(observation)
    assert model.call_count == 1
    assert response.prediction.prediction_source == "model_inference"
    assert response.prediction.predicted_surplus_quantity == 10.0


def test_stub_model_zero_minutes_until_closing_gives_no_discount():
    service, _model = stub_service(5.0)
    observation = MerchantObservationInput.model_validate(
        observation_data(
            observation_time="21:00",
            closing_time="21:00",
            minutes_until_closing=0,
            current_remaining_quantity=10,
            prepared_quantity=60,
        )
    )
    response = service.recommend(observation)
    assert response.prediction.predicted_surplus_quantity == 5.0
    assert response.recommendation.recommended_discount_percent == 0.0
    assert any("selling time" in warning.lower() for warning in response.recommendation.warnings)


def test_stub_model_minimum_selling_price_constraint_is_enforced():
    service, _model = stub_service(40.0)
    observation = MerchantObservationInput.model_validate(
        observation_data(
            prepared_quantity=60,
            current_remaining_quantity=60,
            historical_demand=5.0,
            recent_sales_velocity=0.0,
            max_discount_percent=50.0,
            minimum_selling_price=36.0,
        )
    )
    response = service.recommend(observation)
    recommendation = response.recommendation
    assert recommendation.discounted_price >= 36.0
    assert recommendation.recommended_discount_percent <= 10.0
    assert recommendation.constraints.price_floor_binding is True
    assert any("price floor" in warning.lower() for warning in recommendation.warnings)


def test_stub_model_maximum_discount_constraint_is_enforced():
    service, _model = stub_service(45.0)
    observation = MerchantObservationInput.model_validate(
        observation_data(
            prepared_quantity=60,
            current_remaining_quantity=45,
            historical_demand=0.0,
            recent_sales_velocity=0.0,
            minutes_until_closing=30,
            observation_time="20:30",
            max_discount_percent=15.0,
        )
    )
    response = service.recommend(observation)
    assert 0 < response.recommendation.recommended_discount_percent <= 15.0


def test_service_accepts_mapping_and_rejects_bad_mapping():
    service, _model = stub_service(10.0)
    response = service.recommend(observation_data())
    assert response.prediction.predicted_surplus_quantity == 10.0
    with pytest.raises(ValueError, match="Invalid merchant observation"):
        service.recommend(observation_data(original_price=-1))


def test_missing_model_artifacts_raise_clear_errors(tmp_path):
    with pytest.raises(ModelArtifactNotFoundError, match="not found"):
        load_surplus_model(tmp_path, "v1")
    artifact_dir = tmp_path / "surplus" / "v1"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelArtifactNotFoundError, match="metadata not found"):
        load_surplus_model(tmp_path, "v1")


def test_invalid_model_metadata_raises_model_artifact_error(tmp_path):
    artifact_dir = tmp_path / "surplus" / "v1"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "model.joblib").write_bytes(b"placeholder")
    metadata = {
        "feature_columns": ["wrong_feature"],
        "target_column": TARGET_COLUMN,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="feature_columns do not match"):
        load_surplus_model(tmp_path, "v1")


def test_parse_observation_helper():
    parsed = parse_merchant_observation(observation_data())
    assert isinstance(parsed, MerchantObservationInput)
