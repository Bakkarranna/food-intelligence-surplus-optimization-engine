"""FastAPI routes for the integrated surplus and discount pipeline."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import get_settings
from training.surplus_discount_service import (
    ContradictoryPredictionError,
    IntegratedRecommendationResponse,
    MerchantObservationInput,
    ModelArtifactError,
    ModelArtifactNotFoundError,
    PredictionValidationError,
    SurplusDiscountService,
)

router = APIRouter(prefix="/api/v1/surplus-discount", tags=["surplus-discount"])


@lru_cache(maxsize=4)
def _load_cached_service(model_dir: str, model_version: str) -> SurplusDiscountService:
    return SurplusDiscountService.from_artifacts(model_dir, version=model_version)


def get_surplus_discount_service() -> SurplusDiscountService:
    """Load the configured model artifact once and cache the service."""
    settings = get_settings()
    return _load_cached_service(settings.model_dir, settings.surplus_model_version)


@router.post("/recommend", response_model=IntegratedRecommendationResponse)
async def recommend_surplus_discount(
    observation: MerchantObservationInput,
    service: Annotated[
        SurplusDiscountService, Depends(get_surplus_discount_service)
    ],
) -> IntegratedRecommendationResponse:
    """Predict surplus and return an explainable, constrained discount recommendation."""
    return service.recommend(observation)


def register_exception_handlers(application: FastAPI) -> None:
    """Return safe, clear responses for model and prediction failures."""

    @application.exception_handler(ModelArtifactNotFoundError)
    async def _model_not_found(_request: Request, exc: ModelArtifactNotFoundError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @application.exception_handler(ModelArtifactError)
    async def _model_error(_request: Request, exc: ModelArtifactError):
        return JSONResponse(
            status_code=503,
            content={"detail": f"Surplus model artifact error: {exc}"},
        )

    @application.exception_handler(ContradictoryPredictionError)
    async def _contradictory_prediction(_request: Request, exc: ContradictoryPredictionError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @application.exception_handler(PredictionValidationError)
    async def _invalid_prediction(_request: Request, exc: PredictionValidationError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})
