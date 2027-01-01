"""End-to-end surplus prediction and discount recommendation service.

Connects the Task 002 surplus predictor with the Task 003 discount engine.
The service loads a trained, versioned model artifact once and does not train
during requests. Synthetic data only: results are a demonstration, not real-world
validation.
"""

from training.surplus_discount_service.errors import (
    ContradictoryPredictionError,
    ModelArtifactError,
    ModelArtifactNotFoundError,
    PredictionValidationError,
)
from training.surplus_discount_service.model_store import (
    LoadedSurplusModel,
    load_surplus_model,
)
from training.surplus_discount_service.schemas import (
    IntegratedRecommendationResponse,
    MerchantObservationInput,
    PredictionResult,
    parse_merchant_observation,
)
from training.surplus_discount_service.service import SurplusDiscountService

__all__ = [
    "ContradictoryPredictionError",
    "IntegratedRecommendationResponse",
    "LoadedSurplusModel",
    "MerchantObservationInput",
    "ModelArtifactError",
    "ModelArtifactNotFoundError",
    "PredictionResult",
    "PredictionValidationError",
    "SurplusDiscountService",
    "load_surplus_model",
    "parse_merchant_observation",
]
