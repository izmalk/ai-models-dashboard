"""Unit tests for change-only history.json, idempotency, and 7d/30d price deltas."""

from __future__ import annotations

from datetime import date

import pytest

from model_atlas.pipeline.analyze import compute_cost_profiles
from model_atlas.pipeline.history import update_price_history
from model_atlas.schemas import (
    CatalogModel,
    ModelCapabilities,
    ModelFlags,
    ModelTier,
    NormalizedPricing,
    PriceChangeEventType,
    PricingSentinel,
)


def _make_model(
    *,
    canonical_slug: str = "openai/gpt-4.1-2025-04-14",
    model_id: str = "openai/gpt-4.1",
    name: str = "OpenAI: GPT-4.1",
    prompt: float = 2.0,
    completion: float = 8.0,
    tier: ModelTier = ModelTier.FAVORITE,
    is_free: bool = False,
) -> CatalogModel:
    pricing = NormalizedPricing(
        prompt_per_1m=prompt,
        completion_per_1m=completion,
        sentinel=PricingSentinel.FREE if is_free else PricingSentinel.NONE,
    )
    return CatalogModel(
        canonical_slug=canonical_slug,
        id=model_id,
        name=name,
        author=canonical_slug.split("/")[0],
        tier=tier,
        flags=ModelFlags(is_free=is_free, supports_chat_completions=True),
        capabilities=ModelCapabilities(),
        pricing=pricing,
        cost_profiles=compute_cost_profiles(pricing),
    )


def test_history_idempotent_when_prices_unchanged() -> None:
    day1 = date(2026, 10, 25)
    day2 = date(2026, 11, 30)
    model = _make_model(prompt=2.0, completion=8.0)

    hist_day1, _ = update_price_history(
        [model],
        previous_history=None,
        reference_date=day1,
    )
    assert len(hist_day1.series[model.canonical_slug].points) == 1
    assert hist_day1.updated_date == day1
    assert hist_day1.events == []

    # Re-running 36 days later with identical prices must produce byte-for-byte identical JSON
    hist_day2, deltas = update_price_history(
        [model],
        previous_history=hist_day1,
        reference_date=day2,
    )
    assert hist_day2.model_dump_json(indent=2) == hist_day1.model_dump_json(indent=2)
    assert deltas[model.canonical_slug].price_change_7d_pct == 0.0
    assert deltas[model.canonical_slug].price_change_30d_pct == 0.0


def test_history_7d_and_30d_deltas_and_events() -> None:
    slug = "deepseek/deepseek-r1-0528"
    # Initial price on 2026-10-20: prompt=1.0, completion=5.0 -> blended_75_25 = 2.0
    h0, _ = update_price_history(
        [_make_model(canonical_slug=slug, model_id="deepseek/deepseek-r1", prompt=1.0, completion=5.0)],
        previous_history=None,
        reference_date=date(2026, 10, 20),
    )

    # Price cut #1 on 2026-11-15: prompt=0.8, completion=3.6 -> blended_75_25 = 1.5 (-25% vs Oct 20)
    h1, _ = update_price_history(
        [_make_model(canonical_slug=slug, model_id="deepseek/deepseek-r1", prompt=0.8, completion=3.6)],
        previous_history=h0,
        reference_date=date(2026, 11, 15),
    )

    # Price cut #2 on 2026-11-28: prompt=0.6, completion=2.2 -> blended_75_25 = 1.0
    # Plus a :free variant sharing the same canonical_slug (must NOT corrupt paid history!)
    paid_r1 = _make_model(canonical_slug=slug, model_id="deepseek/deepseek-r1", prompt=0.6, completion=2.2)
    free_r1 = _make_model(
        canonical_slug=slug,
        model_id="deepseek/deepseek-r1:free",
        prompt=0.0,
        completion=0.0,
        tier=ModelTier.ALTERNATIVE,
        is_free=True,
    )

    h2, deltas = update_price_history(
        [free_r1, paid_r1],
        previous_history=h1,
        reference_date=date(2026, 11, 30),
    )

    points = h2.series[slug].points
    assert len(points) == 3
    assert points[-1].blended_75_25_per_1m == pytest.approx(1.0)

    delta = deltas[slug]
    # 7d ago (2026-11-23) active checkpoint was 2026-11-15 (1.5) -> (1.0 - 1.5)/1.5 = -33.33%
    assert delta.price_change_7d_pct == pytest.approx(-33.33)
    # 30d ago (2026-10-31) active checkpoint was 2026-10-20 (2.0) -> (1.0 - 2.0)/2.0 = -50.0%
    assert delta.price_change_30d_pct == pytest.approx(-50.0)
    assert delta.last_price_change_date == date(2026, 11, 30)

    assert len(h2.events) == 2
    assert h2.events[0].event_type == PriceChangeEventType.PRICE_DECREASE
    assert h2.events[0].blended_change_pct == pytest.approx(-33.33)
