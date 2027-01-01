"""Tests for settings and project structure."""

from __future__ import annotations

from pathlib import Path

from app.config import get_settings


def test_default_settings():
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.app_version == "0.1.0"
    assert settings.max_upload_bytes > 0


def test_required_directories_exist():
    root = Path(__file__).resolve().parent.parent
    for name in (
        "app",
        "training",
        "data",
        "evaluation",
        "streamlit_app",
        "tests",
        "docs",
        "notebooks",
        ".github/workflows",
    ):
        assert (root / name).is_dir(), f"Missing directory: {name}"
