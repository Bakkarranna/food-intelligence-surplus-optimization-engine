"""Service layer connecting Task 002 prediction and Task 003 recommendation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from training.discount_recommender.engine import recommend_discount
from training.discount_recommender.schema import RecommendationInput
from training.surplus_discount_service.errors import (
    ContradictoryPredictionError,
    ModelArtifactNotFoundError,
    PredictionValidationError,
)
from training.surplus_discount_service.model_store import (
    DEFAULT_MODEL_VERSION,
    LoadedSurplusModel,
    load_surplus_model,
)
from training.surplus_discount_service.schemas import (
    IntegratedRecommendationResponse,
    MerchantObservationInput,
    PredictionResult,
    parse_merchant_observation,
)
from training.surplus_predictor.models import predict_surplus
from training.surplus_predictor.schema import FEATURE_COLUMNS, TARGET_COLUMN

MODEL_INFERENCE_SOURCE = "model_inference"
DETERMINISTIC_SOLD_OUT_SOURCE = "deterministic_sold_out"

SOLD_OUT_MODEL_NAME = "not_invoked"
SOLD_OUT_SELECTED_MODEL = DETERMINISTIC_SOLD_OUT_SOURCE
SOLD_OUT_DATA_SOURCE = "deterministic_business_rule"
SOLD_OUT_DATA_NOTICE = (
    "Deterministic business rule: zero remaining stock means zero surplus. "
    "The ML model was not loaded or called for this request."
)


class SurplusDiscountService:
    """Predict surplus with Task 002, then recommend a discount with Task 003.

    The Task 002 model artifact is loaded lazily, on the first request that needs
    model inference. A sold-out observation (zero remaining stock) is handled by
    a deterministic business rule and never loads or calls the model.
    """

    def __init__(
        self,
        loaded_model: LoadedSurplusModel | None = None,
        *,
        artifacts_dir: Path | str | None = None,
        version: str = DEFAULT_MODEL_VERSION,
    ) -> None:
        self._loaded_model = loaded_model
        self._artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else None
        self._version = version

    @property
    def loaded_model(self) -> LoadedSurplusModel:
        """Return the loaded model, loading it from artifacts on first use."""
        if self._loaded_model is None:
            if self._artifacts_dir is None:
                raise ModelArtifactNotFoundError(
                    "Surplus model artifact was not configured for this service."
                )
            self._loaded_model = load_surplus_model(
                artifacts_dir=self._artifacts_dir, version=self._version
            )
        return self._loaded_model

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | str,
        version: str = DEFAULT_MODEL_VERSION,
    ) -> SurplusDiscountService:
        """Create a service that loads the artifact only when inference is needed."""
        return cls(artifacts_dir=artifacts_dir, version=version)

    def _build_feature_frame(self, observation: MerchantObservationInput) -> pd.DataFrame:
        row = observation.to_task002_feature_row()
        return pd.DataFrame([row], columns=list(FEATURE_COLUMNS))

    def predict_surplus(self, observation: MerchantObservationInput) -> float:
        """Return predicted surplus. Zero stock returns 0 without calling the model."""
        if int(observation.current_remaining_quantity) == 0:
            return 0.0
        feature_frame = self._build_feature_frame(observation)
        predictions = predict_surplus(self.loaded_model.model, feature_frame)
        array = np.asarray(predictions, dtype=float).reshape(-1)
        if array.size != 1:
            raise PredictionValidationError(
                f"Expected exactly one surplus prediction, got {array.size}"
            )
        value = float(array[0])
        if not math.isfinite(value):
            raise PredictionValidationError("Surplus model returned a non-finite prediction")
        if value < 0:
            raise PredictionValidationError("Surplus model returned a negative prediction")
        remaining = float(observation.current_remaining_quantity)
        if value > remaining + 1e-9:
            raise ContradictoryPredictionError(
                f"Predicted surplus {value:.4f} exceeds current remaining stock "
                f"{remaining:.4f}. Do not add predicted surplus to remaining stock; "
                "check the model artifact and observation inputs."
            )
        return value

    def _build_recommendation_input(
        self,
        observation: MerchantObservationInput,
        predicted_surplus: float,
    ) -> RecommendationInput:
        return RecommendationInput(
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

    def _recommend(
        self,
        observation: MerchantObservationInput,
        predicted_surplus: float,
    ):
        recommendation_input = self._build_recommendation_input(observation, predicted_surplus)
        return recommend_discount(recommendation_input)

    def _sold_out_response(
        self, observation: MerchantObservationInput
    ) -> IntegratedRecommendationResponse:
        recommendation = self._recommend(observation, 0.0)
        prediction = PredictionResult(
            predicted_surplus_quantity=0.0,
            current_remaining_quantity=float(observation.current_remaining_quantity),
            prediction_source=DETERMINISTIC_SOLD_OUT_SOURCE,
            target_column=TARGET_COLUMN,
            model_name=SOLD_OUT_MODEL_NAME,
            model_version=self._version,
            selected_model=SOLD_OUT_SELECTED_MODEL,
            data_source=SOLD_OUT_DATA_SOURCE,
            data_notice=SOLD_OUT_DATA_NOTICE,
        )
        return IntegratedRecommendationResponse(
            prediction=prediction,
            recommendation=recommendation,
        )

    def recommend(
        self,
        observation: MerchantObservationInput | Mapping[str, Any],
    ) -> IntegratedRecommendationResponse:
        """Run the full pipeline and return prediction plus recommendation."""
        parsed = parse_merchant_observation(observation)
        if int(parsed.current_remaining_quantity) == 0:
            return self._sold_out_response(parsed)

        predicted_surplus = self.predict_surplus(parsed)
        recommendation = self._recommend(parsed, predicted_surplus)
        loaded = self.loaded_model

        prediction = PredictionResult(
            predicted_surplus_quantity=predicted_surplus,
            current_remaining_quantity=float(parsed.current_remaining_quantity),
            prediction_source=MODEL_INFERENCE_SOURCE,
            target_column=loaded.target_column,
            model_name=loaded.model_name,
            model_version=loaded.version,
            selected_model=loaded.selected_model,
            data_source=loaded.data_source,
            data_notice=loaded.data_notice,
        )
        return IntegratedRecommendationResponse(
            prediction=prediction,
            recommendation=recommendation,
        )
