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
from training.surplus_predictor.schema import FEATURE_COLUMNS


class SurplusDiscountService:
    """Predict surplus with Task 002, then recommend a discount with Task 003."""

    def __init__(self, loaded_model: LoadedSurplusModel) -> None:
        self.loaded_model = loaded_model

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | str,
        version: str = DEFAULT_MODEL_VERSION,
    ) -> SurplusDiscountService:
        return cls(load_surplus_model(artifacts_dir=artifacts_dir, version=version))

    def _build_feature_frame(self, observation: MerchantObservationInput) -> pd.DataFrame:
        row = observation.to_task002_feature_row()
        return pd.DataFrame([row], columns=list(FEATURE_COLUMNS))

    def predict_surplus(self, observation: MerchantObservationInput) -> float:
        """Run the Task 002 model and validate the prediction."""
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

    def recommend(
        self,
        observation: MerchantObservationInput | Mapping[str, Any],
    ) -> IntegratedRecommendationResponse:
        """Run the full pipeline and return prediction plus recommendation."""
        parsed = parse_merchant_observation(observation)
        predicted_surplus = self.predict_surplus(parsed)
        recommendation_input = self._build_recommendation_input(parsed, predicted_surplus)
        recommendation = recommend_discount(recommendation_input)

        prediction = PredictionResult(
            predicted_surplus_quantity=predicted_surplus,
            current_remaining_quantity=float(parsed.current_remaining_quantity),
            target_column=self.loaded_model.target_column,
            model_name=self.loaded_model.model_name,
            model_version=self.loaded_model.version,
            selected_model=self.loaded_model.selected_model,
            data_source=self.loaded_model.data_source,
            data_notice=self.loaded_model.data_notice,
        )
        return IntegratedRecommendationResponse(
            prediction=prediction,
            recommendation=recommendation,
        )
