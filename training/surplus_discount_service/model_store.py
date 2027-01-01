"""Load versioned surplus model artifacts for inference.

Training happens only in the Task 002 training scripts. This module only reads a
saved artifact and its metadata. It never trains a model during a request.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from training.surplus_discount_service.errors import (
    ModelArtifactError,
    ModelArtifactNotFoundError,
)
from training.surplus_predictor.schema import FEATURE_COLUMNS, TARGET_COLUMN

DEFAULT_MODEL_VERSION = "v1"


@dataclass(frozen=True)
class LoadedSurplusModel:
    """A loaded surplus prediction pipeline with its metadata."""

    model: Any
    metadata: dict[str, Any]
    model_path: Path
    metadata_path: Path

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", self.model_path.parent.name))

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "surplus_predictor"))

    @property
    def selected_model(self) -> str:
        return str(self.metadata.get("selected_model", "unknown"))

    @property
    def target_column(self) -> str:
        return str(self.metadata.get("target_column", TARGET_COLUMN))

    @property
    def data_source(self) -> str:
        return str(self.metadata.get("data_source", "synthetic"))

    @property
    def data_notice(self) -> str:
        return str(
            self.metadata.get(
                "data_notice",
                "Synthetic data - demonstration only. Not real-world validation.",
            )
        )


def load_surplus_model(
    artifacts_dir: Path | str,
    version: str = DEFAULT_MODEL_VERSION,
) -> LoadedSurplusModel:
    """Load ``<artifacts_dir>/surplus/<version>/model.joblib`` and validate metadata."""
    artifact_dir = Path(artifacts_dir) / "surplus" / str(version)
    model_path = artifact_dir / "model.joblib"
    metadata_path = artifact_dir / "metadata.json"

    if not model_path.is_file():
        raise ModelArtifactNotFoundError(
            f"Surplus model artifact not found at {model_path}. "
            "Train the model first with: python training/train_surplus_models.py"
        )
    if not metadata_path.is_file():
        raise ModelArtifactNotFoundError(
            f"Surplus model metadata not found at {metadata_path}. "
            "Train the model first with: python training/train_surplus_models.py"
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactError(f"Could not read model metadata at {metadata_path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ModelArtifactError("Model metadata must be a JSON object")

    metadata_features = metadata.get("feature_columns")
    if list(metadata_features or []) != list(FEATURE_COLUMNS):
        raise ModelArtifactError(
            "Model metadata feature_columns do not match the current Task 002 feature schema"
        )
    if metadata.get("target_column") != TARGET_COLUMN:
        raise ModelArtifactError(
            f"Model metadata target_column must be {TARGET_COLUMN!r}"
        )

    try:
        model = joblib.load(model_path)
    except Exception as exc:  # joblib/pickle can raise several error types
        raise ModelArtifactError(f"Could not load model artifact at {model_path}: {exc}") from exc
    if not hasattr(model, "predict"):
        raise ModelArtifactError("Loaded model artifact does not provide a predict method")

    return LoadedSurplusModel(
        model=model,
        metadata=metadata,
        model_path=model_path,
        metadata_path=metadata_path,
    )
