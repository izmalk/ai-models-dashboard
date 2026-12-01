"""Shared offline JSON fixtures and Watchlist helpers for tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from model_atlas.config import WatchlistConfig

FIXTURES_DIR = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).parent.parent


@pytest.fixture
def raw_models_fixture() -> list[dict[str, Any]]:
    payload = json.loads((FIXTURES_DIR / "models.json").read_text(encoding="utf-8"))
    return list(payload["data"])


@pytest.fixture
def zdr_fixture() -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / "zdr.json").read_text(encoding="utf-8"))


@pytest.fixture
def endpoints_fixture() -> dict[str, dict[str, Any]]:
    return json.loads((FIXTURES_DIR / "endpoints_by_model.json").read_text(encoding="utf-8"))


@pytest.fixture
def benchmarks_fixture() -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / "benchmarks.json").read_text(encoding="utf-8"))


@pytest.fixture
def repo_watchlist() -> WatchlistConfig:
    return WatchlistConfig.from_toml(REPO_ROOT / "watchlist.toml")
