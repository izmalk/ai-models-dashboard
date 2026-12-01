"""OpenRouter inline (`/models`) and unified (`/benchmarks`) benchmark sources."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from model_atlas.benchmarks.base import (
    BenchmarkFetchResult,
    BenchmarkRecord,
    SlugResolver,
    coerce_finite_score,
)
from model_atlas.clients.openrouter import (
    OpenRouterAuthError,
    OpenRouterClient,
    OpenRouterError,
    OpenRouterRateLimitError,
)
from model_atlas.config import AtlasConfig
from model_atlas.schemas import PipelineWarning, WarningSeverity

OPENROUTER_CC_ATTRIBUTION = (
    "Benchmark data via OpenRouter (Artificial Analysis, Design Arena, OpenRouter Evals) "
    "under CC BY 4.0."
)

# Maps normalized metric keys to (dimension_slug, is_primary, scale_0_1_to_100).
KNOWN_METRICS: dict[str, tuple[str, bool, bool]] = {
    # Intelligence / general capability
    "intelligence_index": ("intelligence", True, False),
    "intelligence": ("intelligence", True, False),
    "mmlu_pro": ("intelligence", False, True),
    # Coding & engineering
    "coding_index": ("coding", True, False),
    "engineering_index": ("coding", True, False),
    "swe_bench": ("coding", True, True),
    "swe_bench_verified": ("coding", True, True),
    "livecodebench": ("coding", False, True),
    # Scientific / reasoning
    "gpqa": ("gpqa", True, True),
    "gpqa_diamond": ("gpqa", True, True),
    "math_index": ("reasoning", False, False),
    "aime": ("reasoning", False, True),
    # Agentic / tool use
    "tau_bench": ("agentic", True, True),
    "agentic_index": ("agentic", True, False),
    "decision_index": ("agentic", False, False),
    # Arena / human preference
    "elo": ("arena_elo", True, False),
    "arena_elo": ("arena_elo", True, False),
    "design_arena_elo": ("arena_elo", True, False),
    "design_arena": ("arena_elo", True, False),
    "win_rate": ("arena_win_rate", False, True),
    # Domain indices (kept in details without crowding primary columns)
    "multilingual_index": ("multilingual", False, False),
    "cyber_index": ("cyber", False, False),
    "finance_accounting_index": ("finance", False, False),
    "legal_index": ("legal", False, False),
    "healthcare_medical_index": ("healthcare", False, False),
    "strategy_ops_index": ("strategy", False, False),
    "economics_index": ("economics", False, False),
    "openness_index": ("openness", False, False),
    "search": ("search", False, True),
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_metric_key(raw_key: str) -> str:
    return _NON_ALNUM_RE.sub("_", raw_key.strip().lower()).strip("_")


def _classify_metric(raw_key: str, raw_score: float) -> tuple[str, bool, float]:
    norm_key = _normalize_metric_key(raw_key)
    if norm_key in KNOWN_METRICS:
        dimension, is_primary, scale_fraction = KNOWN_METRICS[norm_key]
    else:
        dimension = norm_key
        is_primary = False
        scale_fraction = False

    score = raw_score
    if scale_fraction and 0.0 < score <= 1.0:
        score = score * 100.0
    return dimension, is_primary, round(score, 2)


class OpenRouterInlineBenchmarkSource:
    """Extracts inline `benchmarks` embedded in `GET /api/v1/models`."""

    source_id = "openrouter-inline"
    display_name = "OpenRouter Inline Model Benchmarks"

    def __init__(self, raw_models: Sequence[dict[str, Any]]) -> None:
        self._raw_models = raw_models

    async def fetch(self, resolver: SlugResolver) -> BenchmarkFetchResult:
        records: list[BenchmarkRecord] = []
        for raw_model in self._raw_models:
            bench_obj = raw_model.get("benchmarks")
            if not isinstance(bench_obj, dict) or not bench_obj:
                continue

            ident = (
                raw_model.get("canonical_slug")
                or raw_model.get("id")
                or raw_model.get("slug")
            )
            canonical_slug = resolver.resolve(str(ident)) if ident else None
            if not canonical_slug:
                continue

            for metric_key, metric_val in bench_obj.items():
                score = _extract_score_value(metric_val)
                if score is None:
                    continue
                dimension, is_primary, normalized_score = _classify_metric(metric_key, score)
                records.append(
                    BenchmarkRecord(
                        canonical_slug=canonical_slug,
                        dimension=dimension,
                        metric_name=str(metric_key),
                        score=normalized_score,
                        source=self.source_id,
                        is_primary=is_primary,
                    )
                )

        return BenchmarkFetchResult(
            source_id=self.source_id,
            display_name=self.display_name,
            status="ok",
            records=records,
            attribution="OpenRouter Models API inline evaluations",
        )


class OpenRouterUnifiedBenchmarkSource:
    """Fetches `GET /api/v1/benchmarks` with optional `OPENROUTER_API_KEY` and graceful fallback."""

    source_id = "openrouter-benchmarks"
    display_name = "OpenRouter Unified Benchmarks (Artificial Analysis, Design Arena, Evals)"

    def __init__(self, client: OpenRouterClient, config: AtlasConfig) -> None:
        self._client = client
        self._config = config

    async def fetch(self, resolver: SlugResolver) -> BenchmarkFetchResult:
        if not self._config.openrouter_api_key:
            return BenchmarkFetchResult(
                source_id=self.source_id,
                display_name=self.display_name,
                status="skipped",
                records=[],
                warnings=[
                    PipelineWarning(
                        code="MISSING_OPENROUTER_API_KEY",
                        source=self.source_id,
                        severity=WarningSeverity.INFO,
                        message=(
                            "OPENROUTER_API_KEY is not set; skipped /api/v1/benchmarks "
                            "and relied on keyless inline model benchmarks."
                        ),
                    )
                ],
            )

        try:
            payload = await self._client.fetch_benchmarks()
        except OpenRouterRateLimitError as exc:
            return BenchmarkFetchResult(
                source_id=self.source_id,
                display_name=self.display_name,
                status="degraded",
                warnings=[
                    PipelineWarning(
                        code="BENCHMARKS_RATE_LIMITED",
                        source=self.source_id,
                        severity=WarningSeverity.WARNING,
                        message=f"OpenRouter /benchmarks rate-limited: {exc}",
                    )
                ],
            )
        except OpenRouterAuthError as exc:
            return BenchmarkFetchResult(
                source_id=self.source_id,
                display_name=self.display_name,
                status="degraded",
                warnings=[
                    PipelineWarning(
                        code="BENCHMARKS_AUTH_FAILED",
                        source=self.source_id,
                        severity=WarningSeverity.WARNING,
                        message=f"OpenRouter /benchmarks authentication failed: {exc}",
                    )
                ],
            )
        except OpenRouterError as exc:
            return BenchmarkFetchResult(
                source_id=self.source_id,
                display_name=self.display_name,
                status="degraded",
                warnings=[
                    PipelineWarning(
                        code="BENCHMARKS_FETCH_FAILED",
                        source=self.source_id,
                        severity=WarningSeverity.WARNING,
                        message=f"OpenRouter /benchmarks unavailable: {exc}",
                    )
                ],
            )

        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        as_of = str(meta["as_of"]) if meta.get("as_of") else None
        attribution = str(meta.get("license") or OPENROUTER_CC_ATTRIBUTION)

        rows = payload.get("data")
        if not isinstance(rows, list):
            rows = payload.get("items") if isinstance(payload.get("items"), list) else []

        records: list[BenchmarkRecord] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            ident = (
                row.get("canonical_slug")
                or row.get("model_id")
                or row.get("slug")
                or row.get("id")
            )
            canonical_slug = resolver.resolve(str(ident)) if ident else None
            if not canonical_slug:
                continue

            item_source = str(row.get("source") or self.source_id)
            item_as_of = str(row["as_of"]) if row.get("as_of") else as_of

            # Format A: nested `scores` / `metrics` dictionary on the item
            scores_dict = row.get("scores") or row.get("metrics")
            if isinstance(scores_dict, dict):
                for metric_key, metric_val in scores_dict.items():
                    score = _extract_score_value(metric_val)
                    if score is None:
                        continue
                    dimension, is_primary, norm_score = _classify_metric(str(metric_key), score)
                    records.append(
                        BenchmarkRecord(
                            canonical_slug=canonical_slug,
                            dimension=dimension,
                            metric_name=str(metric_key),
                            score=norm_score,
                            source=item_source,
                            is_primary=is_primary,
                            as_of=item_as_of,
                            attribution=attribution,
                        )
                    )
                continue

            # Format B: single benchmark/task row with `benchmark` / `task_type` + `score` / `elo`
            single_name = row.get("benchmark") or row.get("metric") or row.get("task_type")
            single_val = (
                row.get("score")
                if row.get("score") is not None
                else row.get("elo")
                if row.get("elo") is not None
                else row.get("value")
            )
            if single_name and single_val is not None:
                score = _extract_score_value(single_val)
                if score is not None:
                    dimension, is_primary, norm_score = _classify_metric(str(single_name), score)
                    records.append(
                        BenchmarkRecord(
                            canonical_slug=canonical_slug,
                            dimension=dimension,
                            metric_name=str(single_name),
                            score=norm_score,
                            source=item_source,
                            is_primary=is_primary,
                            as_of=item_as_of,
                            attribution=attribution,
                        )
                    )

        return BenchmarkFetchResult(
            source_id=self.source_id,
            display_name=self.display_name,
            status="ok",
            records=records,
            as_of=as_of,
            attribution=attribution,
        )


def _extract_score_value(raw: object) -> float | None:
    if isinstance(raw, dict):
        for candidate_key in ("score", "value", "elo", "accuracy", "mean"):
            if candidate_key in raw:
                return coerce_finite_score(raw[candidate_key])
        return None
    return coerce_finite_score(raw)
