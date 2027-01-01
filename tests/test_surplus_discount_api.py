"""API tests for the integrated surplus prediction and discount endpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.surplus_discount_api import get_surplus_discount_service
from training.surplus_discount_service.errors import ModelArtifactNotFoundError
from training.surplus_discount_service.model_store import LoadedSurplusModel
from training.surplus_discount_service.service import SurplusDiscountService
from training.surplus_predictor.experiment import run_experiment
from training.surplus_predictor.schema import FEATURE_COLUMNS, TARGET_COLUMN

ENDPOINT = "/api/v1/surplus-discount/recommend"


def observation_payload(**overrides):
    payload = {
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
    payload.update(overrides)
    return payload


class StubModel:
    def __init__(self, prediction: float) -> None:
        self.prediction = prediction

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.prediction, dtype=float)


def make_stub_service(prediction: float) -> SurplusDiscountService:
    loaded = LoadedSurplusModel(
        model=StubModel(prediction),
        metadata={
            "model_name": "surplus_predictor",
            "version": "stub-v1",
            "selected_model": "stub_model",
            "target_column": TARGET_COLUMN,
            "data_source": "synthetic",
            "data_notice": "Stub model for API tests.",
            "feature_columns": FEATURE_COLUMNS,
        },
        model_path=Path("stub/model.joblib"),
        metadata_path=Path("stub/metadata.json"),
    )
    return SurplusDiscountService(loaded)


@pytest.fixture(scope="module")
def actual_service(tmp_path_factory):
    """Reproducibly train a real small Task 002 artifact for API end-to-end tests."""
    base = tmp_path_factory.mktemp("api_integrated_model")
    summary = run_experiment(
        seed=42,
        n_days=30,
        data_path=base / "data.csv",
        artifacts_dir=base / "artifacts",
        metrics_path=base / "metrics.json",
    )
    return SurplusDiscountService.from_artifacts(
        base / "artifacts", summary["version"]
    )


def client_with_service(service_factory):
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_surplus_discount_service] = service_factory
    return TestClient(app)


def test_api_success_with_actual_trained_model(actual_service):
    client = client_with_service(lambda: actual_service)
    response = client.post(ENDPOINT, json=observation_payload())
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    body = response.json()
    assert body["prediction"]["prediction_source"] == "model_inference"
    assert body["prediction"]["model_name"] == "surplus_predictor"
    assert body["prediction"]["target_column"] == "final_leftover_quantity"
    assert 0 <= body["prediction"]["predicted_surplus_quantity"] <= 45
    recommendation = body["recommendation"]
    assert 0 <= recommendation["recommended_discount_percent"] <= 40
    assert recommendation["strategy"] == "rule_based_engine"
    assert recommendation["explanation"]
    assert len(recommendation["main_factors"]) == 4
    assert "constraints" in recommendation
    assert "warnings" in recommendation


def test_api_validation_errors_for_bad_inputs():
    client = client_with_service(lambda: make_stub_service(10.0))
    bad_payloads = [
        observation_payload(product_id=""),
        observation_payload(original_price=-10.0),
        observation_payload(current_remaining_quantity=-1),
        observation_payload(current_remaining_quantity=61),
        observation_payload(max_discount_percent=101.0),
        observation_payload(minimum_selling_price=50.0),
        observation_payload(minutes_until_closing=90),
        observation_payload(final_leftover_quantity=10),
        {k: v for k, v in observation_payload().items() if k != "product_id"},
    ]
    for payload in bad_payloads:
        response = client.post(ENDPOINT, json=payload)
        assert response.status_code == 422
        assert "detail" in response.json()


def test_api_missing_model_artifact_returns_503():
    def missing_service():
        raise ModelArtifactNotFoundError("Surplus model artifact not found for test")

    client = client_with_service(missing_service)
    response = client.post(ENDPOINT, json=observation_payload())
    assert response.status_code == 503
    assert "not found" in response.json()["detail"]


def test_api_contradictory_prediction_returns_422():
    client = client_with_service(lambda: make_stub_service(100.0))
    response = client.post(ENDPOINT, json=observation_payload())
    assert response.status_code == 422
    assert "exceeds current remaining stock" in response.json()["detail"]


def test_api_zero_remaining_stock_success_with_stub_model():
    client = client_with_service(lambda: make_stub_service(0.0))
    response = client.post(
        ENDPOINT, json=observation_payload(current_remaining_quantity=0)
    )
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"]["predicted_surplus_quantity"] == 0.0
    assert body["prediction"]["prediction_source"] == "deterministic_sold_out"
    assert body["recommendation"]["recommended_discount_percent"] == 0.0
    assert body["recommendation"]["discounted_price"] == 40.0
    assert any("sold out" in warning.lower() for warning in body["recommendation"]["warnings"])


def test_api_sold_out_response_works_with_missing_model_artifact(tmp_path):
    get_settings.cache_clear()
    app = create_app()
    missing_artifacts_service = SurplusDiscountService.from_artifacts(tmp_path, version="v1")
    app.dependency_overrides[get_surplus_discount_service] = lambda: missing_artifacts_service
    client = TestClient(app)
    response = client.post(ENDPOINT, json=observation_payload(current_remaining_quantity=0))
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"]["prediction_source"] == "deterministic_sold_out"
    assert body["prediction"]["predicted_surplus_quantity"] == 0.0


def test_api_positive_stock_with_missing_model_artifact_returns_503(tmp_path):
    get_settings.cache_clear()
    app = create_app()
    missing_artifacts_service = SurplusDiscountService.from_artifacts(tmp_path, version="v1")
    app.dependency_overrides[get_surplus_discount_service] = lambda: missing_artifacts_service
    client = TestClient(app)
    response = client.post(ENDPOINT, json=observation_payload())
    assert response.status_code == 503
    assert "not found" in response.json()["detail"]


def test_api_minimum_price_and_max_discount_constraints():
    client = client_with_service(lambda: make_stub_service(40.0))
    response = client.post(
        ENDPOINT,
        json=observation_payload(
            prepared_quantity=60,
            current_remaining_quantity=60,
            historical_demand=5.0,
            recent_sales_velocity=0.0,
            max_discount_percent=50.0,
            minimum_selling_price=36.0,
        ),
    )
    assert response.status_code == 200
    recommendation = response.json()["recommendation"]
    assert recommendation["discounted_price"] >= 36.0
    assert recommendation["recommended_discount_percent"] <= 10.0
    assert recommendation["constraints"]["price_floor_binding"] is True
