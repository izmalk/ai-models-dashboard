"""Protocol and helpers for pluggable model benchmark sources."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from model_atlas.schemas import (
    BenchmarkScore,
    ModelBenchmarks,
    PipelineWarning,
    SourceStatus,
)


class SlugResolver:
    """Resolves external model identifiers (`id` or base `author/slug`) to `canonical_slug`."""

    def __init__(self) -> None:
        self._by_canonical: dict[str, str] = {}
        self._by_id: dict[str, str] = {}
        self._by_base_slug: dict[str, str] = {}

    def register(
        self,
        *,
        canonical_slug: str,
        model_id: str,
        is_primary_variant: bool = True,
    ) -> None:
        canon_key = canonical_slug.strip().lower()
        id_key = model_id.strip().lower()
        if not canon_key:
            return
        self._by_canonical.setdefault(canon_key, canonical_slug)
        if id_key:
            if is_primary_variant or id_key not in self._by_id:
                self._by_id[id_key] = canonical_slug
            base = _strip_variant(id_key)
            if base and (is_primary_variant or base not in self._by_base_slug):
                self._by_base_slug[base] = canonical_slug

    def resolve(self, identifier: str | None) -> str | None:
        """Map a raw benchmark model identifier to a known `canonical_slug`."""
        if not identifier:
            return None
        cleaned = identifier.strip().lower()
        if not cleaned:
            return None
        if cleaned in self._by_canonical:
            return self._by_canonical[cleaned]
        if cleaned in self._by_id:
            return self._by_id[cleaned]
        base = _strip_variant(cleaned)
        return self._by_base_slug.get(base)


def _strip_variant(slug: str) -> str:
    base = slug.split(":", 1)[0]
    if base.startswith("~"):
        base = base[1:]
    return base.replace("/~", "/")


class BenchmarkRecord(BaseModel):
    """Normalized single-metric score emitted by a BenchmarkSource."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_slug: str
    dimension: str
    metric_name: str
    score: float
    source: str
    is_primary: bool = True
    higher_is_better: bool = True
    as_of: str | None = None
    attribution: str | None = None


class BenchmarkFetchResult(BaseModel):
    """Result envelope returned by any BenchmarkSource implementation."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    display_name: str
    status: Literal["ok", "skipped", "degraded", "error"]
    records: list[BenchmarkRecord] = Field(default_factory=list)
    warnings: list[PipelineWarning] = Field(default_factory=list)
    as_of: str | None = None
    attribution: str | None = None

    def to_source_status(self) -> SourceStatus:
        return SourceStatus(
            source_id=self.source_id,
            display_name=self.display_name,
            status=self.status,
            record_count=len(self.records),
            as_of=self.as_of,
            attribution=self.attribution,
        )


@runtime_checkable
class BenchmarkSource(Protocol):
    """Extensible interface for benchmark providers (OpenRouter, LiveBench CSV, etc.)."""

    source_id: str
    display_name: str

    async def fetch(self, resolver: SlugResolver) -> BenchmarkFetchResult:
        """Fetch and normalize benchmark scores keyed to `canonical_slug`."""


def coerce_finite_score(value: object) -> float | None:
    """Safely parse a finite numeric score while rejecting booleans, NaN, and Inf."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            num = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(num):
        return None
    return num


def merge_benchmark_results(
    results: Sequence[BenchmarkFetchResult],
) -> tuple[dict[str, ModelBenchmarks], list[SourceStatus], list[PipelineWarning], int]:
    """Merge ordered BenchmarkFetchResults into per-`canonical_slug` ModelBenchmarks.

    Later sources in `results` take precedence for `primary[dimension]` while
    preserving all attributed records inside `details`.
    """
    primary_by_slug: dict[str, dict[str, float]] = {}
    details_by_slug: dict[str, list[BenchmarkScore]] = {}
    statuses: list[SourceStatus] = []
    warnings: list[PipelineWarning] = []
    merged_count = 0

    for res in results:
        statuses.append(res.to_source_status())
        warnings.extend(res.warnings)
        for rec in res.records:
            merged_count += 1
            score_item = BenchmarkScore(
                dimension=rec.dimension,
                metric_name=rec.metric_name,
                score=rec.score,
                source=rec.source,
                is_primary=rec.is_primary,
                higher_is_better=rec.higher_is_better,
                as_of=rec.as_of or res.as_of,
                attribution=rec.attribution or res.attribution,
            )
            details_by_slug.setdefault(rec.canonical_slug, []).append(score_item)
            if rec.is_primary:
                primary_by_slug.setdefault(rec.canonical_slug, {})[rec.dimension] = rec.score

    merged: dict[str, ModelBenchmarks] = {}
    all_slugs: Iterable[str] = set(primary_by_slug) | set(details_by_slug)
    for slug in sorted(all_slugs):
        details = sorted(
            details_by_slug.get(slug, []),
            key=lambda item: (item.dimension, item.source, item.metric_name),
        )
        primary = dict(sorted(primary_by_slug.get(slug, {}).items()))
        merged[slug] = ModelBenchmarks(primary=primary, details=details)

    return merged, statuses, warnings, merged_count
