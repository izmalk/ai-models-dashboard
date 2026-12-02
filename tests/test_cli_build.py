"""End-to-end CLI build tests, asset staging, sanity check guardrails, and JSON Schema drift checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from model_atlas.cli import main, stage_frontend_assets
from model_atlas.schemas import CatalogDocument, HistoryDocument, MetaDocument

REPO_ROOT = Path(__file__).parent.parent


def _register_openrouter_mocks(
    router: respx.MockRouter,
    *,
    models_data: list[dict[str, Any]],
    zdr_payload: dict[str, Any],
    endpoints_map: dict[str, dict[str, Any]],
    benchmarks_payload: dict[str, Any],
) -> None:
    router.get("/models").mock(return_value=httpx.Response(200, json={"data": models_data}))
    router.get("/endpoints/zdr").mock(return_value=httpx.Response(200, json=zdr_payload))
    router.get("/benchmarks").mock(return_value=httpx.Response(200, json=benchmarks_payload))
    for slug_key, ep_payload in endpoints_map.items():
        author, slug = slug_key.split("/", 1)
        router.get(f"/models/{author}/{slug}/endpoints").mock(
            return_value=httpx.Response(200, json=ep_payload)
        )


def test_cli_build_end_to_end_and_state_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_models_fixture: list[dict[str, Any]],
    zdr_fixture: dict[str, Any],
    endpoints_fixture: dict[str, dict[str, Any]],
    benchmarks_fixture: dict[str, Any],
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    dist_dir = tmp_path / "dist"
    out_dir = dist_dir / "data"
    state_dir = tmp_path / "state"

    stage_frontend_assets(REPO_ROOT / "frontend", dist_dir)
    assert (dist_dir / "index.html").is_file()
    assert (dist_dir / "app.js").is_file()
    assert (dist_dir / ".nojekyll").is_file()

    with respx.mock(base_url="https://openrouter.ai/api/v1") as router:
        _register_openrouter_mocks(
            router,
            models_data=raw_models_fixture,
            zdr_payload=zdr_fixture,
            endpoints_map=endpoints_fixture,
            benchmarks_payload=benchmarks_fixture,
        )
        rc = main(
            [
                "build",
                "--watchlist",
                str(REPO_ROOT / "watchlist.toml"),
                "--state-dir",
                str(state_dir),
                "--out-dir",
                str(out_dir),
                "--min-paid-models",
                "5",
                "--reference-date",
                "2026-12-01",
            ]
        )

    assert rc == 0
    catalog = CatalogDocument.model_validate_json((out_dir / "catalog.json").read_text())
    history = HistoryDocument.model_validate_json((out_dir / "history.json").read_text())
    meta = MetaDocument.model_validate_json((out_dir / "meta.json").read_text())

    assert catalog.summary.favorites_count == 4
    assert catalog.summary.alternatives_count == 1
    assert catalog.summary.paid_chat_models == 5
    assert catalog.summary.zdr_models_count == 2
    assert catalog.summary.quantization_risk_count == 1
    assert (state_dir / "history.json").is_file()
    assert len(history.series) == 5
    assert meta.warnings == []


def test_cli_fails_nonzero_when_paid_models_below_sanity_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_models_fixture: list[dict[str, Any]],
    zdr_fixture: dict[str, Any],
    endpoints_fixture: dict[str, dict[str, Any]],
    benchmarks_fixture: dict[str, Any],
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    out_dir = tmp_path / "dist" / "data"

    with respx.mock(base_url="https://openrouter.ai/api/v1", assert_all_called=False) as router:
        _register_openrouter_mocks(
            router,
            models_data=raw_models_fixture,
            zdr_payload=zdr_fixture,
            endpoints_map=endpoints_fixture,
            benchmarks_payload=benchmarks_fixture,
        )
        # Default --min-paid-models is 20, while fixture only has 5 paid chat models -> must fail!
        rc = main(
            [
                "build",
                "--watchlist",
                str(REPO_ROOT / "watchlist.toml"),
                "--out-dir",
                str(out_dir),
                "--reference-date",
                "2026-12-01",
            ]
        )

    assert rc == 2
    assert not (out_dir / "catalog.json").exists()


def test_committed_json_schemas_are_in_sync() -> None:
    schemas_dir = REPO_ROOT / "schemas"
    expected = {
        "catalog.schema.json": CatalogDocument.model_json_schema(),
        "history.schema.json": HistoryDocument.model_json_schema(),
        "meta.schema.json": MetaDocument.model_json_schema(),
    }
    for filename, model_schema in expected.items():
        path = schemas_dir / filename
        assert path.is_file(), f"Missing schema file {path}"
        committed = json.loads(path.read_text(encoding="utf-8"))
        assert committed == model_schema
