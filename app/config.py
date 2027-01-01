"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be positive")
    return value


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Secrets are never stored here."""

    app_env: str = "development"
    app_version: str = "0.1.0"
    log_level: str = "INFO"
    model_dir: str = "artifacts/models"
    surplus_model_version: str = "v1"
    max_upload_bytes: int = 5 * 1024 * 1024  # 5 MB


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build settings from the current environment."""
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        app_version=os.getenv("APP_VERSION", "0.1.0"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        model_dir=os.getenv("MODEL_DIR", "artifacts/models"),
        surplus_model_version=os.getenv("SURPLUS_MODEL_VERSION", "v1"),
        max_upload_bytes=_int_env("MAX_UPLOAD_BYTES", 5 * 1024 * 1024),
    )
