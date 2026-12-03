"""Shared pytest fixtures providing isolated temporary DATA_DIR and Settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.config import Settings, get_settings


@pytest.fixture()
def test_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Return isolated Settings pointing at a fresh temporary data directory."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("USE_MOCK_MODEL", "1")
    get_settings.cache_clear()
    settings = get_settings()
    yield settings
    get_settings.cache_clear()
