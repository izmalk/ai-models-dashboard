"""Unit tests for blended cost profiles, cache-fallback math, ZDR, and quantization_risk."""

from __future__ import annotations

from typing import Any

import pytest

from model_atlas.benchmarks.base import SlugResolver
from model_atlas.pipeline.analyze import (
    analyze_providers,
    build_zdr_index,
    compute_cost_profiles,
)
from model_atlas.schemas import NormalizedPricing, PrecisionTier, PricingSentinel


def test_cost_profiles_with_discounted_cache_read() -> None:
    pricing = NormalizedPricing(
        prompt_per_1m=3.0,
        completion_per_1m=15.0,
        input_cache_read_per_1m=0.3,
    )
    profiles = compute_cost_profiles(pricing)
    # 0.75 * 3.0 + 0.25 * 15.0 = 2.25 + 3.75 = 6.0
    assert profiles.balanced_75_25 == pytest.approx(6.0)
    # 0.50 * 3.0 + 0.50 * 15.0 = 9.0
    assert profiles.chat_50_50 == pytest.approx(9.0)
    # 0.80 * 0.3 + 0.10 * 3.0 + 0.10 * 15.0 = 0.24 + 0.30 + 1.50 = 2.04
    assert profiles.agentic_cached == pytest.approx(2.04)
    assert profiles.agentic_used_cache_fallback is False


def test_cost_profiles_cache_fallback_when_absent() -> None:
    pricing = NormalizedPricing(
        prompt_per_1m=2.0,
        completion_per_1m=8.0,
        input_cache_read_per_1m=None,
    )
    profiles = compute_cost_profiles(pricing)
    assert profiles.balanced_75_25 == pytest.approx(3.5)
    assert profiles.chat_50_50 == pytest.approx(5.0)
    # 0.80 * 2.0 (fallback) + 0.10 * 2.0 + 0.10 * 8.0 = 1.6 + 0.2 + 0.8 = 2.6
    assert profiles.agentic_cached == pytest.approx(2.6)
    assert profiles.agentic_used_cache_fallback is True


def test_cost_profiles_none_for_dynamic_router() -> None:
    pricing = NormalizedPricing(sentinel=PricingSentinel.DYNAMIC_ROUTER)
    profiles = compute_cost_profiles(pricing)
    assert profiles.balanced_75_25 is None
    assert profiles.chat_50_50 is None
    assert profiles.agentic_cached is None
    assert profiles.agentic_used_cache_fallback is False


def test_quantization_risk_detected_when_fp4_is_cheaper(
    endpoints_fixture: dict[str, dict[str, Any]],
) -> None:
    r1_eps = endpoints_fixture["deepseek/deepseek-r1-0528"]["data"]["endpoints"]
    summary = analyze_providers(author="deepseek", raw_endpoints=r1_eps)

    assert summary.provider_count == 2
    assert summary.quantization_risk is True
    assert summary.cheapest_provider == "BudgetQuantHost"
    assert summary.cheapest_high_precision_provider == "Fireworks"
    assert summary.cheapest_high_precision_quantization == "fp8"
    assert summary.cheapest_low_precision_blended_per_1m is not None
    assert summary.cheapest_high_precision_blended_per_1m is not None
    assert summary.cheapest_low_precision_blended_per_1m < summary.cheapest_high_precision_blended_per_1m


def test_no_quantization_risk_when_fp4_more_expensive_or_absent() -> None:
    endpoints = [
        {
            "provider_name": "DeepInfra",
            "quantization": "bf16",
            "status": 0,
            "pricing": {"prompt": "0.0000004", "completion": "0.0000008"},
        },
        {
            "provider_name": "ExpensiveLowBit",
            "quantization": "int4",
            "status": 0,
            "pricing": {"prompt": "0.0000006", "completion": "0.0000012"},
        },
    ]
    summary = analyze_providers(author="meta-llama", raw_endpoints=endpoints)
    assert summary.quantization_risk is False
    assert summary.cheapest_high_precision_provider == "DeepInfra"


def test_first_party_unknown_quantization_treated_as_high_precision(
    endpoints_fixture: dict[str, dict[str, Any]],
    zdr_fixture: dict[str, Any],
) -> None:
    resolver = SlugResolver()
    resolver.register(
        canonical_slug="anthropic/claude-sonnet-4-20250514",
        model_id="anthropic/claude-sonnet-4",
    )
    resolver.register(
        canonical_slug="deepseek/deepseek-r1-0528",
        model_id="deepseek/deepseek-r1",
    )

    zdr_by_slug = build_zdr_index(zdr_fixture["data"], resolver)
    assert zdr_by_slug["anthropic/claude-sonnet-4-20250514"] == {"Anthropic"}
    # safety_retention=True entry for deepseek/deepseek-r1 must be excluded
    assert "deepseek/deepseek-r1-0528" not in zdr_by_slug

    sonnet_eps = endpoints_fixture["anthropic/claude-sonnet-4-20250514"]["data"]["endpoints"]
    summary = analyze_providers(
        author="anthropic",
        raw_endpoints=sonnet_eps,
        zdr_providers=zdr_by_slug["anthropic/claude-sonnet-4-20250514"],
    )
    assert summary.quantization_risk is False
    assert summary.has_zdr is True
    assert summary.cheapest_high_precision_quantization == "native"
    assert all(ep.precision_tier == PrecisionTier.HIGH for ep in summary.endpoints)
