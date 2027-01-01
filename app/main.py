"""FastAPI application entry point."""

from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.logging_config import configure_logging, get_logger
from app.surplus_discount_api import register_exception_handlers
from app.surplus_discount_api import router as surplus_discount_router

REQUEST_ID_HEADER = "X-Request-ID"


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = get_logger("app.api")

    application = FastAPI(
        title="Food Intelligence and Surplus Optimization Engine",
        version=settings.app_version,
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:  # pragma: no cover - defensive path
            logger.exception(
                "request_failed",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=500,
            )
            response = JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": request_id},
            )
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            logger.info(
                "request_completed",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=status_code,
                latency_ms=latency_ms,
                model_version=None,
                confidence=None,
            )

        response.headers[REQUEST_ID_HEADER] = request_id
        return response

    @application.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "service": "food-intelligence-surplus-optimization-engine",
            "version": settings.app_version,
            "environment": settings.app_env,
        }

    register_exception_handlers(application)
    application.include_router(surplus_discount_router)

    return application


app = create_app()
