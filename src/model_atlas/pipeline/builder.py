"""End-to-end static artifact builder, build-time safety checks, and JSON Schema export."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from model_atlas.benchmarks.base import BenchmarkSource, merge_benchmark_results
from model_atlas.benchmarks.openrouter_bench import (
    OpenRouterInlineBenchmarkSource,
    OpenRouterUnifiedBenchmarkSource,
)
from model_atlas.clients.openrouter import OpenRouterClient
from model_atlas.config import AtlasConfig, WatchlistConfig
from model_atlas.pipeline.analyze import (
    analyze_providers,
    build_zdr_index,
    compute_cost_profiles,
)
from model_atlas.pipeline.history import load_history, save_history, update_price_history
from model_atlas.pipeline.normalize import normalize_catalog
from model_atlas.schemas import (
    CatalogDocument,
    CatalogModel,
    CatalogSummary,
    HistoryDocument,
    MetaCounts,
    MetaDocument,
    ModelBenchmarks,
    ModelTier,
    PipelineWarning,
    PriceDeltaSummary,
    PricingSentinel,
    SourceStatus,
)


class BuildSanityError(RuntimeError):
    """Raised when build-time safety invariants fail, preventing broken Pages deploys."""


@dataclass(slots=True)
class BuildArtifacts:
    """In-memory validated output documents produced by `run_build`."""

    catalog: CatalogDocument
    history: HistoryDocument
    meta: MetaDocument


async def run_build(
    *,
    config: AtlasConfig,
    watchlist: WatchlistConfig,
    out_dir: Path,
    state_dir: Path | None = None,
    write_state: bool = True,
    reference_date: date | None = None,
    generated_at: datetime | None = None,
    extra_benchmark_sources: Sequence[BenchmarkSource] = (),
    http_client: httpx.AsyncClient | None = None,
) -> BuildArtifacts:
    """Execute the full OpenRouter ingestion, enrichment, validation, and output pipeline."""
    started = time.monotonic()
    now_utc = generated_at or datetime.now(tz=UTC).replace(microsecond=0)
    ref_date = reference_date or now_utc.date()

    warnings: list[PipelineWarning] = []
    sources: list[SourceStatus] = []

    async with OpenRouterClient(config, http_client=http_client) as client:
        raw_models = await client.fetch_models()
        sources.append(
            SourceStatus(
                source_id="openrouter-models",
                display_name="OpenRouter Model Catalog (/api/v1/models)",
                status="ok",
                record_count=len(raw_models),
            )
        )

        batch = normalize_catalog(
            raw_models,
            watchlist=watchlist,
            reference_date=ref_date,
            include_untracked=config.include_untracked,
        )

        zdr_res = await client.fetch_zdr_endpoints()
        warnings.extend(zdr_res.warnings)
        sources.append(
            SourceStatus(
                source_id="openrouter-zdr",
                display_name="OpenRouter Zero Data Retention Endpoints (/api/v1/endpoints/zdr)",
                status="degraded" if zdr_res.degraded else "ok",
                record_count=len(zdr_res.entries),
            )
        )

        ep_res = await client.fetch_model_endpoints_batch(batch.endpoint_targets)
        warnings.extend(ep_res.warnings)
        if config.fetch_endpoints:
            ep_status = (
                "ok"
                if ep_res.succeeded_count == ep_res.queried_count
                else "degraded"
                if ep_res.succeeded_count > 0
                else "error"
                if ep_res.queried_count > 0
                else "skipped"
            )
        else:
            ep_status = "skipped"
        sources.append(
            SourceStatus(
                source_id="openrouter-endpoints",
                display_name="OpenRouter Per-Model Provider Endpoints",
                status=ep_status,
                record_count=ep_res.succeeded_count,
            )
        )

        benchmark_sources: list[BenchmarkSource] = [
            OpenRouterInlineBenchmarkSource(raw_models),
            OpenRouterUnifiedBenchmarkSource(client, config),
            *extra_benchmark_sources,
        ]
        bench_results = [await src.fetch(batch.resolver) for src in benchmark_sources]

    benchmarks_by_slug, bench_statuses, bench_warnings, bench_records_merged = (
        merge_benchmark_results(bench_results)
    )
    sources.extend(bench_statuses)
    warnings.extend(bench_warnings)

    zdr_by_slug = build_zdr_index(zdr_res.entries, batch.resolver)

    enriched_models: list[CatalogModel] = []
    for model in batch.exported_models:
        profiles = compute_cost_profiles(model.pricing)
        providers = analyze_providers(
            author=model.author,
            raw_endpoints=ep_res.endpoints_by_canonical.get(model.canonical_slug),
            zdr_providers=zdr_by_slug.get(model.canonical_slug),
        )
        benchmarks = benchmarks_by_slug.get(model.canonical_slug, ModelBenchmarks())
        enriched_models.append(
            model.model_copy(
                update={
                    "cost_profiles": profiles,
                    "providers": providers,
                    "benchmarks": benchmarks,
                }
            )
        )

    state_history_path = (state_dir / "history.json") if state_dir is not None else None
    previous_history = load_history(state_history_path)
    history_doc, deltas_by_slug = update_price_history(
        enriched_models,
        previous_history=previous_history,
        reference_date=ref_date,
        max_history_days=config.max_history_days,
    )

    final_models: list[CatalogModel] = []
    for model in enriched_models:
        # Attach canonical_slug price deltas to paid/standard entries; free/router variants keep empty price % delta.
        delta = (
            deltas_by_slug.get(model.canonical_slug, PriceDeltaSummary())
            if not (model.flags.is_free or model.flags.is_router)
            else PriceDeltaSummary()
        )
        final_models.append(model.model_copy(update={"price_delta": delta}))

    summary = _build_catalog_summary(final_models)
    catalog_doc = CatalogDocument(
        generated_at=now_utc,
        reference_date=ref_date,
        summary=summary,
        models=final_models,
    )

    duration_ms = max(0, int((time.monotonic() - started) * 1000))
    meta_doc = MetaDocument(
        generated_at=now_utc,
        reference_date=ref_date,
        build_duration_ms=duration_ms,
        counts=MetaCounts(
            upstream_models_seen=len(raw_models),
            exported_models=len(final_models),
            favorites_count=summary.favorites_count,
            alternatives_count=summary.alternatives_count,
            paid_chat_models=summary.paid_chat_models,
            endpoints_queried=ep_res.queried_count,
            endpoints_succeeded=ep_res.succeeded_count,
            zdr_models_count=summary.zdr_models_count,
            benchmark_records_merged=bench_records_merged,
            tracked_history_models=len(history_doc.series),
            price_change_events=len(history_doc.events),
        ),
        sources=sources,
        warnings=warnings,
    )

    artifacts = BuildArtifacts(catalog=catalog_doc, history=history_doc, meta=meta_doc)
    validate_build_artifacts(artifacts, min_paid_chat_models=config.min_paid_chat_models)

    # Write output files only after all schema & sanity assertions pass.
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json_model(out_dir / "catalog.json", catalog_doc.model_dump_json(indent=2))
    _write_json_model(out_dir / "history.json", history_doc.model_dump_json(indent=2))
    _write_json_model(out_dir / "meta.json", meta_doc.model_dump_json(indent=2))

    if state_history_path is not None and write_state:
        save_history(history_doc, state_history_path)

    return artifacts


def validate_build_artifacts(
    artifacts: BuildArtifacts,
    *,
    min_paid_chat_models: int,
) -> None:
    """Enforce Pydantic round-trip validation and safety invariants before writing output."""
    catalog_json = artifacts.catalog.model_dump_json()
    history_json = artifacts.history.model_dump_json()
    meta_json = artifacts.meta.model_dump_json()

    CatalogDocument.model_validate_json(catalog_json)
    HistoryDocument.model_validate_json(history_json)
    MetaDocument.model_validate_json(meta_json)

    seen_ids: set[str] = set()
    for model in artifacts.catalog.models:
        if model.id in seen_ids:
            raise BuildSanityError(f"Duplicate routable model id in catalog: {model.id}")
        seen_ids.add(model.id)

        if model.pricing.sentinel == PricingSentinel.DYNAMIC_ROUTER:
            if model.pricing.prompt_per_1m is not None or model.pricing.completion_per_1m is not None:
                raise BuildSanityError(
                    f"Dynamic router {model.id} leaked numeric pricing instead of None"
                )

        for field_name, val in (
            ("prompt_per_1m", model.pricing.prompt_per_1m),
            ("completion_per_1m", model.pricing.completion_per_1m),
            ("input_cache_read_per_1m", model.pricing.input_cache_read_per_1m),
            ("balanced_75_25", model.cost_profiles.balanced_75_25),
            ("chat_50_50", model.cost_profiles.chat_50_50),
            ("agentic_cached", model.cost_profiles.agentic_cached),
        ):
            if val is not None and val < 0:
                raise BuildSanityError(
                    f"Negative normalized rate ({field_name}={val}) leaked for {model.id}"
                )

    paid_count = artifacts.catalog.summary.paid_chat_models
    if paid_count < min_paid_chat_models:
        raise BuildSanityError(
            f"Sanity check failed: paid_chat_models={paid_count} is below "
            f"minimum threshold ({min_paid_chat_models}). Refusing to publish broken build."
        )


def export_json_schemas(out_dir: Path) -> list[Path]:
    """Export JSON Schema files for `catalog.json`, `history.json`, and `meta.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("catalog.schema.json", CatalogDocument.model_json_schema()),
        ("history.schema.json", HistoryDocument.model_json_schema()),
        ("meta.schema.json", MetaDocument.model_json_schema()),
    ]
    written: list[Path] = []
    for filename, schema_dict in targets:
        dest = out_dir / filename
        dest.write_text(
            json.dumps(schema_dict, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(dest)
    return written


def _build_catalog_summary(models: Sequence[CatalogModel]) -> CatalogSummary:
    favorites_count = sum(1 for m in models if m.tier == ModelTier.FAVORITE)
    alternatives_count = sum(1 for m in models if m.tier == ModelTier.ALTERNATIVE)
    paid_chat_count = sum(
        1
        for m in models
        if m.flags.supports_chat_completions
        and not m.flags.is_free
        and not m.flags.is_router
        and not m.flags.is_deprecated
        and m.pricing.prompt_per_1m is not None
        and m.pricing.completion_per_1m is not None
        and (m.pricing.prompt_per_1m > 0 or m.pricing.completion_per_1m > 0)
    )
    zdr_count = sum(1 for m in models if m.providers.has_zdr)
    quant_risk_count = sum(1 for m in models if m.providers.quantization_risk)

    preferred_dim_order = ["intelligence", "coding", "gpqa", "arena_elo", "agentic"]
    present_dims = {dim for m in models for dim in m.benchmarks.primary}
    ordered_dims = [d for d in preferred_dim_order if d in present_dims] + sorted(
        present_dims - set(preferred_dim_order)
    )
    authors = sorted({m.author for m in models if m.author})

    return CatalogSummary(
        total_models=len(models),
        favorites_count=favorites_count,
        alternatives_count=alternatives_count,
        paid_chat_models=paid_chat_count,
        zdr_models_count=zdr_count,
        quantization_risk_count=quant_risk_count,
        benchmark_dimensions=ordered_dims,
        authors=authors,
    )


def _write_json_model(path: Path, payload: str) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(payload + "\n", encoding="utf-8")
    tmp_path.replace(path)
