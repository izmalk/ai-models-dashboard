"""Offline respx tests for OpenRouterClient retries, graceful benchmark degradation, and BenchmarkSource."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import respx

from model_atlas.benchmarks.base import (
    BenchmarkFetchResult,
    BenchmarkRecord,
    BenchmarkSource,
    SlugResolver,
    merge_benchmark_results,
)
from model_atlas.benchmarks.openrouter_bench import (
    OpenRouterInlineBenchmarkSource,
    OpenRouterUnifiedBenchmarkSource,
)
from model_atlas.clients.openrouter import EndpointTarget, OpenRouterClient
from model_atlas.config import AtlasConfig


class MockLiveBenchCsvSource:
    """Example external BenchmarkSource proving protocol extensibility."""

    source_id = "livebench-csv"
    display_name = "LiveBench Open CSV"

    async def fetch(self, resolver: SlugResolver) -> BenchmarkFetchResult:
        slug = resolver.resolve("anthropic/claude-sonnet-4")
        assert slug == "anthropic/claude-sonnet-4-20250514"
        return BenchmarkFetchResult(
            source_id=self.source_id,
            display_name=self.display_name,
            status="ok",
            records=[
                BenchmarkRecord(
                    canonical_slug=slug,
                    dimension="livebench",
                    metric_name="global_average",
                    score=79.4,
                    source=self.source_id,
                    is_primary=True,
                )
            ],
        )


def test_custom_benchmark_source_satisfies_protocol() -> None:
    src = MockLiveBenchCsvSource()
    assert isinstance(src, BenchmarkSource)


def test_client_retries_on_transient_503_and_fetches_endpoints(
    endpoints_fixture: dict[str, dict[str, Any]],
) -> None:
    async def _run() -> None:
        config = AtlasConfig(
            openrouter_base_url="https://openrouter.ai/api/v1",
            max_retries=2,
            retry_backoff_base_seconds=0.0,
            endpoint_concurrency=8,
        )
        with respx.mock(base_url="https://openrouter.ai/api/v1") as router:
            # First request returns 503, second succeeds
            router.get("/models/anthropic/claude-sonnet-4-20250514/endpoints").mock(
                side_effect=[
                    httpx.Response(503),
                    httpx.Response(200, json=endpoints_fixture["anthropic/claude-sonnet-4-20250514"]),
                ]
            )
            async with OpenRouterClient(config) as client:
                batch = await client.fetch_model_endpoints_batch(
                    [
                        EndpointTarget(
                            canonical_slug="anthropic/claude-sonnet-4-20250514",
                            author="anthropic",
                            slug="claude-sonnet-4-20250514",
                        )
                    ]
                )
                assert batch.queried_count == 1
                assert batch.succeeded_count == 1
                assert len(batch.endpoints_by_canonical["anthropic/claude-sonnet-4-20250514"]) == 2

    asyncio.run(_run())


def test_unified_benchmarks_graceful_skip_without_api_key(
    raw_models_fixture: list[dict[str, Any]],
) -> None:
    async def _run() -> None:
        config = AtlasConfig(openrouter_api_key=None)
        resolver = SlugResolver()
        resolver.register(
            canonical_slug="anthropic/claude-sonnet-4-20250514",
            model_id="anthropic/claude-sonnet-4",
        )
        async with OpenRouterClient(config) as client:
            inline_res = await OpenRouterInlineBenchmarkSource(raw_models_fixture).fetch(resolver)
            unified_res = await OpenRouterUnifiedBenchmarkSource(client, config).fetch(resolver)
            custom_res = await MockLiveBenchCsvSource().fetch(resolver)

        assert unified_res.status == "skipped"
        assert unified_res.warnings[0].code == "MISSING_OPENROUTER_API_KEY"

        merged, _, warnings, _ = merge_benchmark_results([inline_res, unified_res, custom_res])
        assert any(w.code == "MISSING_OPENROUTER_API_KEY" for w in warnings)
        # Inline GPQA 0.724 scaled to 72.4, plus external LiveBench 79.4
        sonnet_bench = merged["anthropic/claude-sonnet-4-20250514"]
        assert sonnet_bench.primary["gpqa"] == 72.4
        assert sonnet_bench.primary["livebench"] == 79.4

    asyncio.run(_run())


def test_unified_benchmarks_graceful_degradation_on_429() -> None:
    async def _run() -> None:
        config = AtlasConfig(
            openrouter_api_key="sk-or-test-key",
            max_retries=1,
            retry_backoff_base_seconds=0.0,
        )
        resolver = SlugResolver()
        with respx.mock(base_url="https://openrouter.ai/api/v1") as router:
            router.get("/benchmarks").mock(return_value=httpx.Response(429))
            async with OpenRouterClient(config) as client:
                res = await OpenRouterUnifiedBenchmarkSource(client, config).fetch(resolver)

        assert res.status == "degraded"
        assert res.warnings[0].code == "BENCHMARKS_RATE_LIMITED"

    asyncio.run(_run())
