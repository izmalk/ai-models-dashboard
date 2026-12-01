"""Command-line interface for Model Atlas (`uv run model-atlas ...`)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from model_atlas.clients.openrouter import OpenRouterError
from model_atlas.config import AtlasConfig, WatchlistConfig
from model_atlas.pipeline.builder import (
    BuildSanityError,
    export_json_schemas,
    run_build,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-atlas",
        description="Build static LLM pricing, provider precision, price history, and benchmark JSON artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_cmd = subparsers.add_parser(
        "build",
        help="Fetch OpenRouter data, compute derived metrics & history, and emit static JSON files.",
    )
    build_cmd.add_argument(
        "--watchlist",
        type=Path,
        default=Path("watchlist.toml"),
        help="Path to watchlist.toml controlling Favorites and Alternatives (default: watchlist.toml).",
    )
    build_cmd.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Directory holding persistent change-only history.json (e.g. .state checked out from data branch).",
    )
    build_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist/data"),
        help="Output directory for catalog.json, history.json, and meta.json (default: dist/data).",
    )
    build_cmd.add_argument(
        "--schemas-dir",
        type=Path,
        default=None,
        help="Optional directory to also export JSON Schema files during build.",
    )
    build_cmd.add_argument(
        "--min-paid-models",
        type=int,
        default=20,
        help="Minimum paid chat model count required by build sanity check (default: 20).",
    )
    build_cmd.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Bounded async concurrency for per-model /endpoints calls (default: 8).",
    )
    build_cmd.add_argument(
        "--no-endpoints",
        action="store_true",
        help="Skip per-model /endpoints calls for quick local smoke runs.",
    )
    build_cmd.add_argument(
        "--include-untracked",
        action="store_true",
        help="Include untracked OpenRouter models in catalog.json with tier='untracked'.",
    )
    build_cmd.add_argument(
        "--reference-date",
        type=date.fromisoformat,
        default=None,
        help="Override reference date (YYYY-MM-DD) for deterministic builds.",
    )

    schemas_cmd = subparsers.add_parser(
        "export-schemas",
        help="Export Pydantic JSON Schema files for catalog.json, history.json, and meta.json.",
    )
    schemas_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=Path("schemas"),
        help="Target directory for *.schema.json files (default: schemas).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "export-schemas":
        written = export_json_schemas(args.out_dir)
        for path in written:
            print(f"Exported {path}")
        return 0

    if args.command == "build":
        try:
            watchlist = _resolve_watchlist(args.watchlist)
            config = AtlasConfig(
                endpoint_concurrency=args.concurrency,
                min_paid_chat_models=args.min_paid_models,
                fetch_endpoints=not args.no_endpoints,
                include_untracked=args.include_untracked,
            )
            artifacts = asyncio.run(
                run_build(
                    config=config,
                    watchlist=watchlist,
                    out_dir=args.out_dir,
                    state_dir=args.state_dir,
                    reference_date=args.reference_date,
                )
            )
            if args.schemas_dir is not None:
                export_json_schemas(args.schemas_dir)
        except (BuildSanityError, OpenRouterError, FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        summary = artifacts.catalog.summary
        print(
            f"Built {args.out_dir}: {summary.total_models} models "
            f"({summary.favorites_count} favorites, {summary.alternatives_count} alternatives, "
            f"{summary.paid_chat_models} paid chat, {len(artifacts.history.events)} history events, "
            f"{len(artifacts.meta.warnings)} warnings)."
        )
        for warning in artifacts.meta.warnings:
            print(f"  [{warning.severity.upper()}] {warning.code}: {warning.message}")
        return 0

    return 1


def _resolve_watchlist(watchlist_path: Path) -> WatchlistConfig:
    if watchlist_path.is_file():
        return WatchlistConfig.from_toml(watchlist_path)
    if watchlist_path != Path("watchlist.toml"):
        raise FileNotFoundError(f"Watchlist file not found: {watchlist_path}")
    return WatchlistConfig.permissive_all()


if __name__ == "__main__":
    raise SystemExit(main())
