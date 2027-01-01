"""Errors raised by the integrated surplus and discount service."""

from __future__ import annotations


class ModelArtifactNotFoundError(FileNotFoundError):
    """Raised when the trained surplus model artifact or metadata is missing."""


class ModelArtifactError(RuntimeError):
    """Raised when the model artifact or metadata is unreadable or inconsistent."""


class PredictionValidationError(ValueError):
    """Raised when the surplus model returns an invalid prediction value."""


class ContradictoryPredictionError(ValueError):
    """Raised when predicted surplus exceeds the observed remaining stock."""
