"""Pydantic v2 schemas for catalog.json, history.json, and meta.json."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0.0"


class StrictModel(BaseModel):
    """Base model enforcing strict schema validation without extra fields."""

    model_config = ConfigDict(extra="forbid")


class ModelTier(StrEnum):
    """Dashboard visibility tier derived from watchlist.toml."""

    FAVORITE = "favorite"
    ALTERNATIVE = "alternative"
    UNTRACKED = "untracked"


class PricingSentinel(StrEnum):
    """Sentinel classification detected on raw OpenRouter pricing."""

    NONE = "none"
    DYNAMIC_ROUTER = "dynamic_router"
    FREE = "free"
    MISSING = "missing"


class PrecisionTier(StrEnum):
    """Weight quantization precision classification."""

    HIGH = "high"
    INTERMEDIATE = "intermediate"
    LOW = "low"
    UNKNOWN = "unknown"


class CostProfileName(StrEnum):
    """Blended token rate preset identifiers."""

    BALANCED_75_25 = "balanced_75_25"
    CHAT_50_50 = "chat_50_50"
    AGENTIC_CACHED = "agentic_cached"


class ModelFlags(StrictModel):
    """Explicit hygiene and variant flags for every OpenRouter model."""

    is_router: bool = Field(
        default=False,
        description="True for dynamic routers (e.g. openrouter/auto or -1 sentinel pricing).",
    )
    is_free: bool = Field(
        default=False,
        description="True for :free variants or zero prompt+completion pricing.",
    )
    is_batch: bool = Field(
        default=False,
        description="True for asynchronous batch-only variants.",
    )
    is_rolling_alias: bool = Field(
        default=False,
        description="True when the model identifier uses a rolling '~' alias prefix.",
    )
    is_deprecated: bool = Field(
        default=False,
        description="True when flagged deprecated or past expiration date.",
    )
    supports_chat_completions: bool = Field(
        default=True,
        description="True if the model supports /api/v1/chat/completions text chat.",
    )
    is_new_7d: bool = Field(
        default=False,
        description="True if OpenRouter created timestamp is within the last 7 days.",
    )
    is_new_30d: bool = Field(
        default=False,
        description="True if OpenRouter created timestamp is within the last 30 days.",
    )


class ModelCapabilities(StrictModel):
    """Model context window, modalities, and feature capabilities."""

    context_length: int | None = Field(
        default=None,
        description="Maximum total context length in tokens.",
    )
    max_completion_tokens: int | None = Field(
        default=None,
        description="Maximum output completion tokens.",
    )
    modality: str | None = Field(
        default=None,
        description="OpenRouter modality descriptor (e.g. text->text, text+image->text).",
    )
    input_modalities: list[str] = Field(
        default_factory=list,
        description="Supported input modalities.",
    )
    output_modalities: list[str] = Field(
        default_factory=list,
        description="Supported output modalities.",
    )
    supported_parameters: list[str] = Field(
        default_factory=list,
        description="Supported API parameters (e.g. tools, reasoning, response_format).",
    )
    supports_prompt_caching: bool = Field(
        default=False,
        description="True when discounted input_cache_read pricing or cache parameters exist.",
    )
    supports_vision: bool = Field(
        default=False,
        description="True when image or video input modality is supported.",
    )
    supports_reasoning: bool = Field(
        default=False,
        description="True when reasoning / thinking parameters or pricing are advertised.",
    )


class NormalizedPricing(StrictModel):
    """Token prices normalized to USD per 1,000,000 tokens."""

    prompt_per_1m: float | None = Field(
        default=None,
        description="Uncached input cost in USD per 1M tokens (None for dynamic routers).",
    )
    completion_per_1m: float | None = Field(
        default=None,
        description="Output completion cost in USD per 1M tokens (None for dynamic routers).",
    )
    input_cache_read_per_1m: float | None = Field(
        default=None,
        description="Cached prompt read cost in USD per 1M tokens if supported.",
    )
    input_cache_write_per_1m: float | None = Field(
        default=None,
        description="Prompt cache write cost in USD per 1M tokens if applicable.",
    )
    internal_reasoning_per_1m: float | None = Field(
        default=None,
        description="Internal reasoning token cost in USD per 1M tokens if billed separately.",
    )
    request_usd: float | None = Field(
        default=None,
        description="Fixed per-request fee in USD when non-zero.",
    )
    sentinel: PricingSentinel = Field(
        default=PricingSentinel.NONE,
        description="Detected pricing sentinel status.",
    )


class CostProfiles(StrictModel):
    """Blended USD per 1M token rates across standard usage profiles."""

    balanced_75_25: float | None = Field(
        default=None,
        description="75% uncached input + 25% output (USD / 1M tokens).",
    )
    chat_50_50: float | None = Field(
        default=None,
        description="50% uncached input + 50% output (USD / 1M tokens).",
    )
    agentic_cached: float | None = Field(
        default=None,
        description="80% cached read (fallback to uncached input) + 10% input + 10% output.",
    )
    agentic_used_cache_fallback: bool = Field(
        default=False,
        description="True when input_cache_read was absent and fell back to uncached prompt rate.",
    )


class ProviderEndpointDetail(StrictModel):
    """Per-provider routing, quantization, pricing, and ZDR metadata."""

    provider_name: str
    quantization: str | None = None
    precision_tier: PrecisionTier = PrecisionTier.UNKNOWN
    is_first_party: bool = False
    prompt_per_1m: float | None = None
    completion_per_1m: float | None = None
    blended_75_25_per_1m: float | None = None
    context_length: int | None = None
    uptime_last_30m: float | None = None
    is_available: bool = True
    is_zdr: bool = False


class ProviderSummary(StrictModel):
    """Aggregated provider availability, quantization risk, and ZDR support."""

    provider_count: int = 0
    available_quantizations: list[str] = Field(default_factory=list)
    cheapest_provider: str | None = None
    cheapest_blended_per_1m: float | None = None
    cheapest_high_precision_provider: str | None = None
    cheapest_high_precision_quantization: str | None = None
    cheapest_high_precision_blended_per_1m: float | None = None
    cheapest_low_precision_blended_per_1m: float | None = None
    quantization_risk: bool = Field(
        default=False,
        description="True if a cheaper int4/fp4 endpoint exists alongside higher-precision ones.",
    )
    has_zdr: bool = Field(
        default=False,
        description="True if at least one Zero Data Retention endpoint serves this model.",
    )
    zdr_providers: list[str] = Field(default_factory=list)
    endpoints: list[ProviderEndpointDetail] = Field(default_factory=list)


class BenchmarkScore(StrictModel):
    """Single attributed benchmark evaluation score."""

    dimension: str = Field(description="Normalized dimension key (e.g. intelligence, coding, gpqa, arena_elo).")
    metric_name: str = Field(description="Original metric label from the benchmark provider.")
    score: float = Field(description="Numeric evaluation score.")
    source: str = Field(description="Benchmark source identifier.")
    is_primary: bool = True
    higher_is_better: bool = True
    as_of: str | None = None
    attribution: str | None = None


class ModelBenchmarks(StrictModel):
    """Merged benchmark metrics keyed by primary dimension plus full provenance."""

    primary: dict[str, float] = Field(
        default_factory=dict,
        description="Primary sortable benchmark scores keyed by normalized dimension slug.",
    )
    details: list[BenchmarkScore] = Field(
        default_factory=list,
        description="Detailed attributed benchmark records.",
    )


class PriceDeltaSummary(StrictModel):
    """Recent historical price movement for a tracked canonical_slug."""

    price_change_7d_pct: float | None = Field(
        default=None,
        description="Percentage change in balanced_75_25 price vs. 7 days ago.",
    )
    price_change_30d_pct: float | None = Field(
        default=None,
        description="Percentage change in balanced_75_25 price vs. 30 days ago.",
    )
    previous_blended_75_25_per_1m: float | None = Field(
        default=None,
        description="Prior recorded balanced_75_25 rate before the most recent price change.",
    )
    last_price_change_date: date | None = Field(
        default=None,
        description="Date of the most recent recorded price change.",
    )
    last_change_pct: float | None = Field(
        default=None,
        description="Percentage delta of the most recent recorded price change.",
    )


class CatalogModel(StrictModel):
    """Complete analytical record for a single model in catalog.json."""

    canonical_slug: str = Field(description="Immutable checkpoint/version slug used for joins and history.")
    id: str = Field(description="Routable OpenRouter model identifier.")
    name: str = Field(description="Human-readable model display name.")
    author: str = Field(description="Model creator namespace prefix.")
    tier: ModelTier = Field(description="Curated tier from watchlist.toml (favorite, alternative, untracked).")
    created_at: datetime | None = Field(
        default=None,
        description="Model release timestamp reported by OpenRouter.",
    )
    flags: ModelFlags
    capabilities: ModelCapabilities
    pricing: NormalizedPricing
    cost_profiles: CostProfiles
    providers: ProviderSummary = Field(default_factory=ProviderSummary)
    benchmarks: ModelBenchmarks = Field(default_factory=ModelBenchmarks)
    price_delta: PriceDeltaSummary = Field(default_factory=PriceDeltaSummary)


class CatalogSummary(StrictModel):
    """Aggregate statistics across catalog.json for instant UI header rendering."""

    total_models: int
    favorites_count: int
    alternatives_count: int
    paid_chat_models: int
    zdr_models_count: int
    quantization_risk_count: int
    benchmark_dimensions: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)


class CatalogDocument(StrictModel):
    """Root schema for dist/data/catalog.json."""

    schema_version: str = SCHEMA_VERSION
    generated_at: datetime
    reference_date: date
    summary: CatalogSummary
    models: list[CatalogModel]


class PricePoint(StrictModel):
    """Change-only historical price checkpoint for a tracked model."""

    date: date
    prompt_per_1m: float | None = None
    completion_per_1m: float | None = None
    input_cache_read_per_1m: float | None = None
    blended_75_25_per_1m: float | None = None


class ModelPriceHistory(StrictModel):
    """Per-model change-only price timeline keyed on canonical_slug."""

    canonical_slug: str
    model_id: str
    model_name: str
    first_seen: date
    points: list[PricePoint] = Field(default_factory=list)


class PriceChangeEventType(StrEnum):
    """Classification of a recorded price transition."""

    PRICE_DECREASE = "price_decrease"
    PRICE_INCREASE = "price_increase"
    BECAME_FREE = "became_free"
    BECAME_PAID = "became_paid"


class PriceChangeEvent(StrictModel):
    """Flat chronological price change event derived from change-only series."""

    date: date
    previous_date: date
    canonical_slug: str
    model_id: str
    model_name: str
    event_type: PriceChangeEventType
    previous_prompt_per_1m: float | None = None
    new_prompt_per_1m: float | None = None
    previous_completion_per_1m: float | None = None
    new_completion_per_1m: float | None = None
    previous_blended_75_25_per_1m: float | None = None
    new_blended_75_25_per_1m: float | None = None
    blended_change_pct: float | None = None


class HistoryDocument(StrictModel):
    """Root schema for dist/data/history.json and persistent data-branch state."""

    schema_version: str = SCHEMA_VERSION
    updated_date: date
    series: dict[str, ModelPriceHistory] = Field(default_factory=dict)
    events: list[PriceChangeEvent] = Field(default_factory=list)


class WarningSeverity(StrEnum):
    """Severity level for pipeline build warnings."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class PipelineWarning(StrictModel):
    """Structured diagnostic emitted during pipeline execution."""

    code: str
    source: str
    severity: WarningSeverity = WarningSeverity.WARNING
    message: str


class SourceStatus(StrictModel):
    """Health and attribution summary for an upstream data or benchmark source."""

    source_id: str
    display_name: str
    status: Literal["ok", "skipped", "degraded", "error"]
    record_count: int = 0
    as_of: str | None = None
    attribution: str | None = None


class MetaCounts(StrictModel):
    """Pipeline execution counters recorded in meta.json."""

    upstream_models_seen: int
    exported_models: int
    favorites_count: int
    alternatives_count: int
    paid_chat_models: int
    endpoints_queried: int
    endpoints_succeeded: int
    zdr_models_count: int
    benchmark_records_merged: int
    tracked_history_models: int
    price_change_events: int


class MetaDocument(StrictModel):
    """Root schema for dist/data/meta.json."""

    schema_version: str = SCHEMA_VERSION
    generated_at: datetime
    reference_date: date
    build_duration_ms: int
    counts: MetaCounts
    sources: list[SourceStatus] = Field(default_factory=list)
    warnings: list[PipelineWarning] = Field(default_factory=list)
