"""Cost profile math, ZDR mapping, and per-provider quantization risk analysis."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from model_atlas.benchmarks.base import SlugResolver
from model_atlas.config import (
    FIRST_PARTY_PROVIDER_ALIASES,
    HIGH_PRECISION_QUANTS,
    INTERMEDIATE_PRECISION_QUANTS,
    LOW_PRECISION_QUANTS,
)
from model_atlas.pipeline.normalize import normalize_pricing
from model_atlas.schemas import (
    CostProfiles,
    NormalizedPricing,
    PrecisionTier,
    ProviderEndpointDetail,
    ProviderSummary,
)

_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def compute_cost_profiles(pricing: NormalizedPricing) -> CostProfiles:
    """Compute blended USD/1M rates across Balanced (75/25), Chat (50/50), and Agentic Cached."""
    prompt = pricing.prompt_per_1m
    completion = pricing.completion_per_1m
    if prompt is None or completion is None:
        return CostProfiles()

    balanced = round(0.75 * prompt + 0.25 * completion, 6)
    chat = round(0.50 * prompt + 0.50 * completion, 6)

    used_fallback = pricing.input_cache_read_per_1m is None
    cache_read = prompt if used_fallback else pricing.input_cache_read_per_1m
    assert cache_read is not None
    agentic = round(0.80 * cache_read + 0.10 * prompt + 0.10 * completion, 6)

    return CostProfiles(
        balanced_75_25=0.0 if balanced == 0.0 else balanced,
        chat_50_50=0.0 if chat == 0.0 else chat,
        agentic_cached=0.0 if agentic == 0.0 else agentic,
        agentic_used_cache_fallback=used_fallback,
    )


def build_zdr_index(
    zdr_entries: Sequence[dict[str, Any]],
    resolver: SlugResolver,
) -> dict[str, set[str]]:
    """Map `canonical_slug` -> set of ZDR-compliant provider display names."""
    by_slug: dict[str, set[str]] = {}
    for entry in zdr_entries:
        # Exclude entries that explicitly advertise non-zero safety retention if flagged.
        if entry.get("safety_retention") is True:
            continue

        raw_model_ref = (
            entry.get("canonical_slug")
            or entry.get("model_id")
            or entry.get("model")
            or entry.get("id")
        )
        canonical_slug = resolver.resolve(str(raw_model_ref)) if raw_model_ref else None
        if not canonical_slug:
            # Some /endpoints/zdr items encode "Provider | author/slug" in `name`
            name_field = str(entry.get("name") or "")
            if "|" in name_field:
                maybe_slug = name_field.split("|", 1)[1].strip()
                canonical_slug = resolver.resolve(maybe_slug)
        if not canonical_slug:
            continue

        provider = str(
            entry.get("provider_name")
            or entry.get("tag")
            or entry.get("name")
            or "ZDR Provider"
        ).strip()
        if provider:
            by_slug.setdefault(canonical_slug, set()).add(provider)

    return by_slug


def analyze_providers(
    *,
    author: str,
    raw_endpoints: Sequence[dict[str, Any]] | None,
    zdr_providers: set[str] | None = None,
) -> ProviderSummary:
    """Summarize provider count, available quantizations, precision tiers, and quantization_risk."""
    zdr_set = zdr_providers or set()
    zdr_norm = {_norm_token(p) for p in zdr_set if _norm_token(p)}

    if not raw_endpoints:
        return ProviderSummary(
            has_zdr=bool(zdr_set),
            zdr_providers=sorted(zdr_set),
        )

    details: list[ProviderEndpointDetail] = []
    for raw_ep in raw_endpoints:
        provider_name = str(
            raw_ep.get("provider_name")
            or raw_ep.get("tag")
            or raw_ep.get("name")
            or "Unknown"
        ).strip()
        tag = str(raw_ep.get("tag") or "").strip()

        ep_pricing = normalize_pricing(
            raw_ep.get("pricing") if isinstance(raw_ep.get("pricing"), dict) else None
        )
        blended: float | None = None
        if ep_pricing.prompt_per_1m is not None and ep_pricing.completion_per_1m is not None:
            blended = round(
                0.75 * ep_pricing.prompt_per_1m + 0.25 * ep_pricing.completion_per_1m,
                6,
            )

        quant = _extract_quantization(raw_ep.get("quantization"))
        first_party = is_first_party_provider(author=author, provider_name=provider_name, tag=tag)
        precision_tier = classify_precision_tier(quantization=quant, is_first_party=first_party)
        display_quant = quant or ("native" if first_party else None)

        status_raw = raw_ep.get("status")
        is_available = True
        if isinstance(status_raw, (int, float)) and not isinstance(status_raw, bool):
            is_available = status_raw >= 0
        elif isinstance(status_raw, str) and status_raw.strip().lower() in {
            "down",
            "disabled",
            "offline",
        }:
            is_available = False

        uptime = _optional_float(raw_ep.get("uptime_last_30m"))
        context_len = _optional_int(raw_ep.get("context_length"))
        ep_is_zdr = (
            raw_ep.get("is_zdr") is True
            or _norm_token(provider_name) in zdr_norm
            or (bool(tag) and _norm_token(tag) in zdr_norm)
        )

        details.append(
            ProviderEndpointDetail(
                provider_name=provider_name,
                quantization=display_quant,
                precision_tier=precision_tier,
                is_first_party=first_party,
                prompt_per_1m=ep_pricing.prompt_per_1m,
                completion_per_1m=ep_pricing.completion_per_1m,
                blended_75_25_per_1m=blended,
                context_length=context_len,
                uptime_last_30m=uptime,
                is_available=is_available,
                is_zdr=ep_is_zdr,
            )
        )

    # Sort endpoints deterministically: available first, cheapest blended first, provider name asc.
    details.sort(
        key=lambda d: (
            not d.is_available,
            d.blended_75_25_per_1m is None,
            d.blended_75_25_per_1m if d.blended_75_25_per_1m is not None else float("inf"),
            d.provider_name.lower(),
        )
    )

    active_priced = [
        d for d in details if d.is_available and d.blended_75_25_per_1m is not None
    ]
    pool = active_priced or [d for d in details if d.blended_75_25_per_1m is not None]

    quants = sorted({d.quantization for d in details if d.quantization})

    cheapest = min(pool, key=_endpoint_cost_key) if pool else None
    high_pool = [d for d in pool if d.precision_tier == PrecisionTier.HIGH]
    low_pool = [d for d in pool if d.precision_tier == PrecisionTier.LOW]

    cheapest_high = min(high_pool, key=_endpoint_cost_key) if high_pool else None
    cheapest_low = min(low_pool, key=_endpoint_cost_key) if low_pool else None

    quantization_risk = (
        cheapest_low is not None
        and cheapest_high is not None
        and cheapest_low.blended_75_25_per_1m is not None
        and cheapest_high.blended_75_25_per_1m is not None
        and cheapest_low.blended_75_25_per_1m < cheapest_high.blended_75_25_per_1m - 1e-9
    )

    all_zdr_names = set(zdr_set) | {d.provider_name for d in details if d.is_zdr}

    return ProviderSummary(
        provider_count=len(details),
        available_quantizations=quants,
        cheapest_provider=cheapest.provider_name if cheapest else None,
        cheapest_blended_per_1m=cheapest.blended_75_25_per_1m if cheapest else None,
        cheapest_high_precision_provider=cheapest_high.provider_name if cheapest_high else None,
        cheapest_high_precision_quantization=cheapest_high.quantization if cheapest_high else None,
        cheapest_high_precision_blended_per_1m=(
            cheapest_high.blended_75_25_per_1m if cheapest_high else None
        ),
        cheapest_low_precision_blended_per_1m=(
            cheapest_low.blended_75_25_per_1m if cheapest_low else None
        ),
        quantization_risk=quantization_risk,
        has_zdr=bool(all_zdr_names),
        zdr_providers=sorted(all_zdr_names),
        endpoints=details,
    )


def is_first_party_provider(*, author: str, provider_name: str, tag: str = "") -> bool:
    """Return True if `provider_name` / `tag` is an official first-party host for `author`."""
    author_key = author.strip().lower()
    prov_norm = _norm_token(provider_name)
    tag_norm = _norm_token(tag.split("/", 1)[0]) if tag else ""

    known_aliases = FIRST_PARTY_PROVIDER_ALIASES.get(author_key, frozenset())
    if prov_norm in known_aliases or (tag_norm and tag_norm in known_aliases):
        return True

    author_norm = _norm_token(author_key)
    if not author_norm:
        return False
    return prov_norm == author_norm or tag_norm == author_norm


def classify_precision_tier(*, quantization: str | None, is_first_party: bool) -> PrecisionTier:
    """Classify endpoint precision into HIGH, INTERMEDIATE, LOW, or UNKNOWN."""
    if quantization is None:
        return PrecisionTier.HIGH if is_first_party else PrecisionTier.UNKNOWN

    q = quantization.lower()
    if q in HIGH_PRECISION_QUANTS or q.startswith(("bf16", "fp16", "fp32", "fp8")):
        return PrecisionTier.HIGH
    if q in LOW_PRECISION_QUANTS or q.startswith(("int4", "fp4", "nf4", "q4")):
        return PrecisionTier.LOW
    if q in INTERMEDIATE_PRECISION_QUANTS or q.startswith(("int8", "fp6", "q8", "q6")):
        return PrecisionTier.INTERMEDIATE
    return PrecisionTier.HIGH if is_first_party else PrecisionTier.UNKNOWN


def _extract_quantization(raw_quant: object) -> str | None:
    if isinstance(raw_quant, dict):
        raw_quant = raw_quant.get("answer") or raw_quant.get("quantization") or raw_quant.get("name")
    if not isinstance(raw_quant, str):
        return None
    cleaned = raw_quant.strip().lower()
    if not cleaned or cleaned in {"unknown", "none", "null", "n/a"}:
        return None
    return cleaned


def _endpoint_cost_key(ep: ProviderEndpointDetail) -> tuple[float, float, str]:
    return (
        ep.blended_75_25_per_1m if ep.blended_75_25_per_1m is not None else float("inf"),
        ep.prompt_per_1m if ep.prompt_per_1m is not None else float("inf"),
        ep.provider_name.lower(),
    )


def _norm_token(text: str) -> str:
    return _ALNUM_RE.sub("", text.strip().lower())


def _optional_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return round(parsed, 2)


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None
