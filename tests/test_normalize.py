"""Unit tests for sentinel prices (-1, 0), variant hygiene flags, and watchlist tiering."""

from __future__ import annotations

from datetime import date
from typing import Any

from model_atlas.config import WatchlistConfig
from model_atlas.pipeline.normalize import normalize_catalog, normalize_pricing
from model_atlas.schemas import ModelTier, PricingSentinel

REF_DATE = date(2026, 12, 1)


def test_sentinel_dynamic_router_pricing() -> None:
    pricing = normalize_pricing({"prompt": "-1", "completion": "-1"}, model_id="openrouter/auto")
    assert pricing.sentinel == PricingSentinel.DYNAMIC_ROUTER
    assert pricing.prompt_per_1m is None
    assert pricing.completion_per_1m is None
    assert pricing.input_cache_read_per_1m is None


def test_sentinel_zero_free_pricing() -> None:
    pricing = normalize_pricing(
        {"prompt": "0", "completion": "0"},
        model_id="deepseek/deepseek-v4-pro:free",
    )
    assert pricing.sentinel == PricingSentinel.FREE
    assert pricing.prompt_per_1m == 0.0
    assert pricing.completion_per_1m == 0.0


def test_standard_per_million_normalization() -> None:
    pricing = normalize_pricing(
        {
            "prompt": "0.000003",
            "completion": "0.000015",
            "input_cache_read": "0.0000003",
            "input_cache_write": "0.00000375",
            "request": "0",
        },
        model_id="anthropic/claude-sonnet-5.5",
    )
    assert pricing.sentinel == PricingSentinel.NONE
    assert pricing.prompt_per_1m == 3.0
    assert pricing.completion_per_1m == 15.0
    assert pricing.input_cache_read_per_1m == 0.3
    assert pricing.input_cache_write_per_1m == 3.75
    assert pricing.request_usd is None


def test_variant_flags_and_watchlist_tiers(
    raw_models_fixture: list[dict[str, Any]],
    repo_watchlist: WatchlistConfig,
) -> None:
    batch = normalize_catalog(
        raw_models_fixture,
        watchlist=repo_watchlist,
        reference_date=REF_DATE,
        include_untracked=True,
    )
    by_id = {m.id: m for m in batch.all_models}

    # Dynamic router (-1)
    router = by_id["openrouter/auto"]
    assert router.flags.is_router is True
    assert router.flags.is_free is False
    assert router.tier == ModelTier.UNTRACKED

    # Free variant (:free) sharing canonical_slug with paid DeepSeek V4 Pro must NOT slip into Favorites
    free_v4 = by_id["deepseek/deepseek-v4-pro:free"]
    assert free_v4.flags.is_free is True
    assert free_v4.canonical_slug == "deepseek/deepseek-v4-pro-0813"
    assert free_v4.tier == ModelTier.UNTRACKED

    # Paid DeepSeek V4 Pro IS in Favorites via `deepseek/deepseek-v4-pro*`
    paid_v4 = by_id["deepseek/deepseek-v4-pro"]
    assert paid_v4.flags.is_free is False
    assert paid_v4.tier == ModelTier.FAVORITE

    # Rolling alias (~ prefix)
    rolling = by_id["~openai/gpt-6.2-astra"]
    assert rolling.flags.is_rolling_alias is True
    assert rolling.tier == ModelTier.UNTRACKED

    # Batch variant (-batch suffix matching wildcard `deepseek/deepseek-v4.1-flash*` must stay UNTRACKED)
    batch_variant = by_id["deepseek/deepseek-v4.1-flash-1017-batch"]
    assert batch_variant.flags.is_batch is True
    assert batch_variant.tier == ModelTier.UNTRACKED

    # Deprecated checkpoint (expiration_date <= reference_date)
    deprecated = by_id["openai/gpt-4-0314"]
    assert deprecated.flags.is_deprecated is True
    assert deprecated.tier == ModelTier.UNTRACKED

    # Embedding-only non-chat model
    embed = by_id["openai/text-embedding-3-large"]
    assert embed.flags.supports_chat_completions is False
    assert embed.tier == ModelTier.UNTRACKED

    # Newly released GLM 5.3 (1795910400 == 2026-11-29 vs 2026-12-01)
    glm = by_id["z-ai/glm-5.3"]
    assert glm.tier == ModelTier.FAVORITE
    assert glm.flags.is_new_7d is True
    assert glm.flags.is_new_30d is True

    # Endpoint targets only include tracked paid chat models (5 in fixture)
    target_slugs = {t.canonical_slug for t in batch.endpoint_targets}
    assert target_slugs == {
        "anthropic/claude-sonnet-5-5-20261015",
        "openai/gpt-6.2-astra-2026-09-10",
        "deepseek/deepseek-v4-pro-0813",
        "z-ai/glm-5.3",
        "meta-llama/llama-3.3-70b-instruct",
    }
