"""Model normalization, sentinel price detection, hygiene flags, and watchlist tiering."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from model_atlas.benchmarks.base import SlugResolver
from model_atlas.clients.openrouter import EndpointTarget
from model_atlas.config import WatchlistConfig
from model_atlas.schemas import (
    CatalogModel,
    CostProfiles,
    ModelCapabilities,
    ModelFlags,
    ModelTier,
    NormalizedPricing,
    PricingSentinel,
)

TOKENS_PER_MILLION = 1_000_000.0
KNOWN_DYNAMIC_ROUTERS: frozenset[str] = frozenset(
    {"openrouter/auto", "openrouter/bodybuilder", "openrouter/cinematika"}
)
_BATCH_WORD_RE = re.compile(r"(?:^|[:/\-_(\s])batch(?:$|[:/\-_)\s])", re.IGNORECASE)
_NON_CHAT_ONLY_MODALITIES: frozenset[str] = frozenset({"embeddings", "embedding", "rerank"})


@dataclass(slots=True)
class NormalizedCatalogBatch:
    """Output of catalog normalization prior to endpoint, benchmark, and history joins."""

    all_models: list[CatalogModel] = field(default_factory=list)
    exported_models: list[CatalogModel] = field(default_factory=list)
    endpoint_targets: list[EndpointTarget] = field(default_factory=list)
    resolver: SlugResolver = field(default_factory=SlugResolver)


def normalize_pricing(
    raw_pricing: dict[str, Any] | None,
    *,
    model_id: str = "",
) -> NormalizedPricing:
    """Convert OpenRouter per-token string rates into USD per 1,000,000 tokens.

    Detects `-1` dynamic-router sentinels and `0` free sentinels explicitly.
    """
    id_lower = model_id.strip().lower()
    if not isinstance(raw_pricing, dict) or not raw_pricing:
        sentinel = (
            PricingSentinel.DYNAMIC_ROUTER
            if id_lower in KNOWN_DYNAMIC_ROUTERS
            else PricingSentinel.MISSING
        )
        return NormalizedPricing(sentinel=sentinel)

    raw_prompt = _parse_raw_number(raw_pricing.get("prompt"))
    raw_completion = _parse_raw_number(raw_pricing.get("completion"))

    if (
        (raw_prompt is not None and raw_prompt < 0)
        or (raw_completion is not None and raw_completion < 0)
        or id_lower in KNOWN_DYNAMIC_ROUTERS
    ):
        return NormalizedPricing(sentinel=PricingSentinel.DYNAMIC_ROUTER)

    if raw_prompt is None or raw_completion is None:
        return NormalizedPricing(sentinel=PricingSentinel.MISSING)

    prompt_per_1m = _to_per_million(raw_prompt)
    completion_per_1m = _to_per_million(raw_completion)

    raw_cache_read = _parse_raw_number(raw_pricing.get("input_cache_read"))
    cache_read_per_1m = (
        _to_per_million(raw_cache_read)
        if raw_cache_read is not None and raw_cache_read >= 0
        else None
    )

    raw_cache_write = _parse_raw_number(raw_pricing.get("input_cache_write"))
    cache_write_per_1m = (
        _to_per_million(raw_cache_write)
        if raw_cache_write is not None and raw_cache_write >= 0
        else None
    )

    raw_reasoning = _parse_raw_number(raw_pricing.get("internal_reasoning"))
    reasoning_per_1m = (
        _to_per_million(raw_reasoning)
        if raw_reasoning is not None and raw_reasoning > 0
        else None
    )

    raw_request = _parse_raw_number(raw_pricing.get("request"))
    request_usd = round(raw_request, 6) if raw_request is not None and raw_request > 0 else None

    sentinel = (
        PricingSentinel.FREE
        if prompt_per_1m == 0.0 and completion_per_1m == 0.0
        else PricingSentinel.NONE
    )

    return NormalizedPricing(
        prompt_per_1m=prompt_per_1m,
        completion_per_1m=completion_per_1m,
        input_cache_read_per_1m=cache_read_per_1m,
        input_cache_write_per_1m=cache_write_per_1m,
        internal_reasoning_per_1m=reasoning_per_1m,
        request_usd=request_usd,
        sentinel=sentinel,
    )


def classify_flags(
    raw_model: dict[str, Any],
    *,
    model_id: str,
    pricing: NormalizedPricing,
    created_at: datetime | None,
    reference_date: date,
) -> ModelFlags:
    """Classify sentinel, variant, deprecation, capability, and recency flags."""
    id_clean = model_id.strip()
    id_lower = id_clean.lower()
    name_lower = str(raw_model.get("name") or "").lower()

    is_router = (
        pricing.sentinel == PricingSentinel.DYNAMIC_ROUTER
        or id_lower in KNOWN_DYNAMIC_ROUTERS
        or id_lower.endswith(":router")
    )
    is_free = (":free" in id_lower) or (
        not is_router and pricing.sentinel == PricingSentinel.FREE
    )
    is_batch = bool(_BATCH_WORD_RE.search(id_clean) or "(batch)" in name_lower)
    is_rolling_alias = id_clean.startswith("~") or "/~" in id_clean
    is_deprecated = _detect_deprecated(raw_model, name_lower=name_lower, reference_date=reference_date)
    supports_chat = _detect_chat_support(raw_model)

    is_new_7d = False
    is_new_30d = False
    if created_at is not None:
        age_days = (reference_date - created_at.date()).days
        is_new_7d = -1 <= age_days <= 7
        is_new_30d = -1 <= age_days <= 30

    return ModelFlags(
        is_router=is_router,
        is_free=is_free,
        is_batch=is_batch,
        is_rolling_alias=is_rolling_alias,
        is_deprecated=is_deprecated,
        supports_chat_completions=supports_chat,
        is_new_7d=is_new_7d,
        is_new_30d=is_new_30d,
    )


def extract_capabilities(
    raw_model: dict[str, Any],
    *,
    pricing: NormalizedPricing,
) -> ModelCapabilities:
    """Extract context limits, modalities, and feature support."""
    arch = raw_model.get("architecture") if isinstance(raw_model.get("architecture"), dict) else {}
    top_provider = (
        raw_model.get("top_provider") if isinstance(raw_model.get("top_provider"), dict) else {}
    )

    context_length = _coerce_positive_int(raw_model.get("context_length")) or _coerce_positive_int(
        top_provider.get("context_length")
    )
    max_completion = _coerce_positive_int(
        top_provider.get("max_completion_tokens")
    ) or _coerce_positive_int(raw_model.get("max_completion_tokens"))

    modality = str(arch["modality"]).strip() if arch.get("modality") else None
    input_mods = _clean_str_list(arch.get("input_modalities"))
    output_mods = _clean_str_list(arch.get("output_modalities"))
    if not input_mods and modality and "->" in modality:
        lhs, rhs = modality.split("->", 1)
        input_mods = [part.strip().lower() for part in lhs.split("+") if part.strip()]
        if not output_mods:
            output_mods = [part.strip().lower() for part in rhs.split("+") if part.strip()]

    supported_params = _clean_str_list(raw_model.get("supported_parameters"))
    param_set = set(supported_params)

    supports_caching = pricing.input_cache_read_per_1m is not None or bool(
        param_set & {"cache_control", "prompt_caching"}
    )
    supports_vision = bool(set(input_mods) & {"image", "video"})
    supports_reasoning = (
        pricing.internal_reasoning_per_1m is not None
        or bool(param_set & {"reasoning", "include_reasoning", "reasoning_effort"})
    )

    return ModelCapabilities(
        context_length=context_length,
        max_completion_tokens=max_completion,
        modality=modality,
        input_modalities=input_mods,
        output_modalities=output_mods,
        supported_parameters=supported_params,
        supports_prompt_caching=supports_caching,
        supports_vision=supports_vision,
        supports_reasoning=supports_reasoning,
    )


def normalize_catalog(
    raw_models: Sequence[dict[str, Any]],
    *,
    watchlist: WatchlistConfig,
    reference_date: date,
    include_untracked: bool = False,
) -> NormalizedCatalogBatch:
    """Normalize raw `/models` entries, assign tiers, and prepare `/endpoints` targets."""
    batch = NormalizedCatalogBatch()
    seen_ids: set[str] = set()

    for raw in raw_models:
        raw_id = str(raw.get("id") or "").strip()
        if not raw_id or raw_id in seen_ids:
            continue
        seen_ids.add(raw_id)

        canonical_slug = str(raw.get("canonical_slug") or "").strip() or _derive_canonical_slug(raw_id)
        author = _extract_author(canonical_slug, fallback_id=raw_id)
        name = str(raw.get("name") or raw_id).strip()
        created_at = _parse_created_timestamp(raw.get("created"))

        pricing = normalize_pricing(
            raw.get("pricing") if isinstance(raw.get("pricing"), dict) else None,
            model_id=raw_id,
        )
        flags = classify_flags(
            raw,
            model_id=raw_id,
            pricing=pricing,
            created_at=created_at,
            reference_date=reference_date,
        )
        capabilities = extract_capabilities(raw, pricing=pricing)
        tier = watchlist.classify(
            canonical_slug=canonical_slug,
            model_id=raw_id,
            author=author,
            flags=flags,
        )

        is_primary = not (
            flags.is_free or flags.is_router or flags.is_batch or flags.is_rolling_alias
        )
        batch.resolver.register(
            canonical_slug=canonical_slug,
            model_id=raw_id,
            is_primary_variant=is_primary,
        )

        model = CatalogModel(
            canonical_slug=canonical_slug,
            id=raw_id,
            name=name,
            author=author,
            tier=tier,
            created_at=created_at,
            flags=flags,
            capabilities=capabilities,
            pricing=pricing,
            cost_profiles=CostProfiles(),
        )
        batch.all_models.append(model)

        if tier != ModelTier.UNTRACKED or include_untracked:
            batch.exported_models.append(model)

        # Only query per-provider /endpoints for tracked paid chat models.
        if (
            tier in (ModelTier.FAVORITE, ModelTier.ALTERNATIVE)
            and flags.supports_chat_completions
            and not flags.is_router
            and not flags.is_free
            and not flags.is_batch
            and not flags.is_rolling_alias
            and not flags.is_deprecated
            and pricing.prompt_per_1m is not None
            and pricing.completion_per_1m is not None
        ):
            target = _build_endpoint_target(canonical_slug=canonical_slug, model_id=raw_id)
            if target is not None:
                batch.endpoint_targets.append(target)

    # Sort deterministically: Favorites first, then Alternatives, then Untracked; alphabetical within tier.
    tier_rank = {
        ModelTier.FAVORITE: 0,
        ModelTier.ALTERNATIVE: 1,
        ModelTier.UNTRACKED: 2,
    }
    batch.exported_models.sort(key=lambda m: (tier_rank[m.tier], m.author, m.canonical_slug, m.id))
    batch.all_models.sort(key=lambda m: (tier_rank[m.tier], m.author, m.canonical_slug, m.id))
    return batch


def _build_endpoint_target(*, canonical_slug: str, model_id: str) -> EndpointTarget | None:
    primary = _split_author_slug(canonical_slug)
    fallback = _split_author_slug(_derive_canonical_slug(model_id))
    if primary is None and fallback is None:
        return None
    if primary is None:
        assert fallback is not None
        return EndpointTarget(
            canonical_slug=canonical_slug,
            author=fallback[0],
            slug=fallback[1],
        )
    return EndpointTarget(
        canonical_slug=canonical_slug,
        author=primary[0],
        slug=primary[1],
        fallback_author=fallback[0] if fallback else None,
        fallback_slug=fallback[1] if fallback else None,
    )


def _split_author_slug(identifier: str) -> tuple[str, str] | None:
    cleaned = identifier.strip().lstrip("~")
    if "/" not in cleaned:
        return None
    author, slug = cleaned.split("/", 1)
    slug = slug.lstrip("~").split(":", 1)[0]
    if not author or not slug:
        return None
    return author, slug


def _derive_canonical_slug(model_id: str) -> str:
    base = model_id.strip().split(":", 1)[0]
    if base.startswith("~"):
        base = base[1:]
    return base.replace("/~", "/")


def _extract_author(canonical_slug: str, *, fallback_id: str) -> str:
    for candidate in (canonical_slug, fallback_id):
        cleaned = candidate.strip().lstrip("~")
        if "/" in cleaned:
            prefix = cleaned.split("/", 1)[0].strip().lower()
            if prefix:
                return prefix
    return "unknown"


def _parse_raw_number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return None
    else:
        return None
    return num if math.isfinite(num) else None


def _to_per_million(per_token_usd: float) -> float:
    if per_token_usd == 0.0:
        return 0.0
    scaled = round(per_token_usd * TOKENS_PER_MILLION, 6)
    return 0.0 if scaled == 0.0 else scaled


def _parse_created_timestamp(raw_created: object) -> datetime | None:
    num = _parse_raw_number(raw_created)
    if num is None or num <= 0:
        return None
    try:
        return datetime.fromtimestamp(num, tz=UTC).replace(microsecond=0)
    except (OverflowError, OSError, ValueError):
        return None


def _detect_deprecated(
    raw_model: dict[str, Any],
    *,
    name_lower: str,
    reference_date: date,
) -> bool:
    if raw_model.get("deprecated") is True or raw_model.get("is_deprecated") is True:
        return True
    if "deprecated" in name_lower:
        return True
    for date_field in ("expiration_date", "deprecation_date"):
        raw_date = raw_model.get(date_field)
        if isinstance(raw_date, str) and raw_date.strip():
            iso_prefix = raw_date.strip()[:10]
            try:
                parsed = date.fromisoformat(iso_prefix)
            except ValueError:
                continue
            if parsed <= reference_date:
                return True
    return False


def _detect_chat_support(raw_model: dict[str, Any]) -> bool:
    endpoints = raw_model.get("endpoints")
    if isinstance(endpoints, list) and endpoints:
        str_eps = {str(ep).strip() for ep in endpoints if ep}
        if str_eps:
            return "/api/v1/chat/completions" in str_eps

    arch = raw_model.get("architecture")
    if isinstance(arch, dict):
        out_mods = {str(m).strip().lower() for m in (arch.get("output_modalities") or []) if m}
        in_mods = {str(m).strip().lower() for m in (arch.get("input_modalities") or []) if m}
        if out_mods:
            if out_mods <= _NON_CHAT_ONLY_MODALITIES or "text" not in out_mods:
                return False
            if in_mods and "text" not in in_mods:
                return False
            return True

        modality = str(arch.get("modality") or "").strip().lower()
        if "->" in modality:
            lhs, rhs = modality.split("->", 1)
            return "text" in lhs and "text" in rhs and "embedding" not in rhs

    return True


def _coerce_positive_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _clean_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned = {str(item).strip().lower() for item in value if isinstance(item, str) and item.strip()}
    return sorted(cleaned)
