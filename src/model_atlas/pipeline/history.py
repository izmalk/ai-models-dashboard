"""Change-only price history state (`history.json`) and 7d/30d delta calculation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

from model_atlas.schemas import (
    CatalogModel,
    HistoryDocument,
    ModelPriceHistory,
    ModelTier,
    PriceChangeEvent,
    PriceChangeEventType,
    PriceDeltaSummary,
    PricePoint,
    PricingSentinel,
)

PRICE_EPSILON = 1e-6


def load_history(path: Path | None) -> HistoryDocument | None:
    """Load an existing change-only `history.json` file if present."""
    if path is None or not path.is_file():
        return None
    raw_text = path.read_text(encoding="utf-8")
    return HistoryDocument.model_validate_json(raw_text)


def save_history(history: HistoryDocument, path: Path) -> None:
    """Write `history.json` deterministically with sorted keys and trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = history.model_dump_json(indent=2) + "\n"
    path.write_text(serialized, encoding="utf-8")


def update_price_history(
    models: Sequence[CatalogModel],
    *,
    previous_history: HistoryDocument | None,
    reference_date: date,
    max_history_days: int | None = None,
) -> tuple[HistoryDocument, dict[str, PriceDeltaSummary]]:
    """Update change-only price history for tracked models and compute 7d/30d deltas.

    Idempotent: if no tracked model is newly added and no prices changed on `reference_date`,
    the returned `HistoryDocument` serializes byte-for-byte identically to `previous_history`.
    """
    series: dict[str, ModelPriceHistory] = {}
    if previous_history is not None:
        for slug, existing in previous_history.series.items():
            series[slug] = existing.model_copy(deep=True)

    representatives = _select_canonical_representatives(models)

    for slug, model in sorted(representatives.items()):
        if model.pricing.sentinel == PricingSentinel.DYNAMIC_ROUTER:
            continue
        if model.cost_profiles.balanced_75_25 is None:
            continue

        candidate = PricePoint(
            date=reference_date,
            prompt_per_1m=model.pricing.prompt_per_1m,
            completion_per_1m=model.pricing.completion_per_1m,
            input_cache_read_per_1m=model.pricing.input_cache_read_per_1m,
            blended_75_25_per_1m=model.cost_profiles.balanced_75_25,
        )

        if slug not in series or not series[slug].points:
            series[slug] = ModelPriceHistory(
                canonical_slug=slug,
                model_id=model.id,
                model_name=model.name,
                first_seen=reference_date,
                points=[candidate],
            )
            continue

        entry = series[slug]
        entry.points.sort(key=lambda p: p.date)
        last_point = entry.points[-1]

        if _points_equal(last_point, candidate):
            continue

        if last_point.date == reference_date:
            # Same-day price update: replace today's checkpoint, or drop if reverted to prior point.
            if len(entry.points) >= 2 and _points_equal(entry.points[-2], candidate):
                entry.points.pop()
            else:
                entry.points[-1] = candidate
            entry.model_id = model.id
            entry.model_name = model.name
        elif reference_date > last_point.date:
            entry.points.append(candidate)
            entry.model_id = model.id
            entry.model_name = model.name

    if max_history_days is not None:
        cutoff = reference_date - timedelta(days=max_history_days)
        for entry in series.values():
            entry.points = _trim_points_preserving_baseline(entry.points, cutoff=cutoff)

    ordered_series = {slug: series[slug] for slug in sorted(series)}
    events = _derive_events(ordered_series)

    latest_point_date = max(
        (pt.date for item in ordered_series.values() for pt in item.points),
        default=(previous_history.updated_date if previous_history else reference_date),
    )

    deltas_by_slug: dict[str, PriceDeltaSummary] = {}
    for slug, entry in ordered_series.items():
        deltas_by_slug[slug] = compute_delta_summary(entry, reference_date=reference_date)

    history_doc = HistoryDocument(
        updated_date=latest_point_date,
        series=ordered_series,
        events=events,
    )
    return history_doc, deltas_by_slug


def compute_delta_summary(
    entry: ModelPriceHistory,
    *,
    reference_date: date,
) -> PriceDeltaSummary:
    """Compute 7d/30d percentage deltas and most recent change metadata for one model."""
    points = sorted(entry.points, key=lambda p: p.date)
    if not points:
        return PriceDeltaSummary()

    current = points[-1]
    curr_blended = current.blended_75_25_per_1m

    pct_7d = _window_change_pct(
        points,
        current_blended=curr_blended,
        target_date=reference_date - timedelta(days=7),
    )
    pct_30d = _window_change_pct(
        points,
        current_blended=curr_blended,
        target_date=reference_date - timedelta(days=30),
    )

    prev_blended: float | None = None
    last_change_date: date | None = None
    last_change_pct: float | None = None
    if len(points) >= 2:
        prev_pt = points[-2]
        prev_blended = prev_pt.blended_75_25_per_1m
        last_change_date = current.date
        last_change_pct = _pct_delta(prev_blended, curr_blended)

    return PriceDeltaSummary(
        price_change_7d_pct=pct_7d,
        price_change_30d_pct=pct_30d,
        previous_blended_75_25_per_1m=prev_blended,
        last_price_change_date=last_change_date,
        last_change_pct=last_change_pct,
    )


def _select_canonical_representatives(
    models: Sequence[CatalogModel],
) -> dict[str, CatalogModel]:
    """Select one deterministic primary model per `canonical_slug` for price history."""
    tracked = [m for m in models if m.tier in (ModelTier.FAVORITE, ModelTier.ALTERNATIVE)]
    best: dict[str, CatalogModel] = {}
    for model in tracked:
        slug = model.canonical_slug
        if slug not in best or _rep_priority_key(model) < _rep_priority_key(best[slug]):
            best[slug] = model
    return best


def _rep_priority_key(model: CatalogModel) -> tuple[int, int, int, int, int, str]:
    return (
        1 if model.flags.is_router else 0,
        1 if model.flags.is_free else 0,
        1 if model.flags.is_batch or model.flags.is_rolling_alias else 0,
        1 if model.flags.is_deprecated else 0,
        0 if model.id == model.canonical_slug else 1,
        model.id,
    )


def _window_change_pct(
    points: Sequence[PricePoint],
    *,
    current_blended: float | None,
    target_date: date,
) -> float | None:
    """Find the checkpoint active on `target_date` (latest `pt.date <= target_date`) and diff."""
    if current_blended is None:
        return None
    baseline: PricePoint | None = None
    for pt in points:
        if pt.date <= target_date:
            baseline = pt
        else:
            break
    if baseline is None:
        return None
    return _pct_delta(baseline.blended_75_25_per_1m, current_blended)


def _pct_delta(previous: float | None, current: float | None) -> float | None:
    if previous is None or current is None or previous <= 0.0:
        return None
    if abs(current - previous) <= PRICE_EPSILON:
        return 0.0
    return round(((current - previous) / previous) * 100.0, 2)


def _points_equal(a: PricePoint, b: PricePoint) -> bool:
    return (
        _close_opt(a.prompt_per_1m, b.prompt_per_1m)
        and _close_opt(a.completion_per_1m, b.completion_per_1m)
        and _close_opt(a.input_cache_read_per_1m, b.input_cache_read_per_1m)
        and _close_opt(a.blended_75_25_per_1m, b.blended_75_25_per_1m)
    )


def _close_opt(x: float | None, y: float | None) -> bool:
    if x is None or y is None:
        return x is y
    return abs(x - y) <= PRICE_EPSILON


def _trim_points_preserving_baseline(
    points: list[PricePoint],
    *,
    cutoff: date,
) -> list[PricePoint]:
    """Keep all points >= cutoff plus the last point <= cutoff so baseline lookups stay exact."""
    if len(points) <= 1:
        return points
    before = [p for p in points if p.date < cutoff]
    on_or_after = [p for p in points if p.date >= cutoff]
    if not before:
        return points
    return [before[-1], *on_or_after]


def _derive_events(series: dict[str, ModelPriceHistory]) -> list[PriceChangeEvent]:
    events: list[PriceChangeEvent] = []
    for slug, entry in series.items():
        pts = sorted(entry.points, key=lambda p: p.date)
        for prev_pt, curr_pt in zip(pts, pts[1:]):
            prev_b = prev_pt.blended_75_25_per_1m
            curr_b = curr_pt.blended_75_25_per_1m
            if prev_b == 0.0 and (curr_b or 0.0) > 0.0:
                event_type = PriceChangeEventType.BECAME_PAID
            elif (prev_b or 0.0) > 0.0 and curr_b == 0.0:
                event_type = PriceChangeEventType.BECAME_FREE
            elif (curr_b or 0.0) < (prev_b or 0.0):
                event_type = PriceChangeEventType.PRICE_DECREASE
            else:
                event_type = PriceChangeEventType.PRICE_INCREASE

            events.append(
                PriceChangeEvent(
                    date=curr_pt.date,
                    previous_date=prev_pt.date,
                    canonical_slug=slug,
                    model_id=entry.model_id,
                    model_name=entry.model_name,
                    event_type=event_type,
                    previous_prompt_per_1m=prev_pt.prompt_per_1m,
                    new_prompt_per_1m=curr_pt.prompt_per_1m,
                    previous_completion_per_1m=prev_pt.completion_per_1m,
                    new_completion_per_1m=curr_pt.completion_per_1m,
                    previous_blended_75_25_per_1m=prev_b,
                    new_blended_75_25_per_1m=curr_b,
                    blended_change_pct=_pct_delta(prev_b, curr_b),
                )
            )

    events.sort(key=lambda e: (-e.date.toordinal(), e.canonical_slug))
    return events
