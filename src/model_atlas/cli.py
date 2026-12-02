"""Command-line interface for Model Atlas (`uv run model-atlas ...` or `make run`)."""

from __future__ import annotations

import argparse
import asyncio
import functools
import shutil
import sys
from collections.abc import Sequence
from datetime import date
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from model_atlas.clients.openrouter import OpenRouterError
from model_atlas.config import AtlasConfig, WatchlistConfig
from model_atlas.pipeline.builder import (
    BuildSanityError,
    export_json_schemas,
    run_build,
)


def _add_common_build_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--watchlist",
        type=Path,
        default=Path("watchlist.toml"),
        help="Path to watchlist.toml controlling Favorites and Alternatives (default: watchlist.toml).",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Directory holding persistent change-only history.json (e.g. .state).",
    )
    parser.add_argument(
        "--schemas-dir",
        type=Path,
        default=None,
        help="Optional directory to also export JSON Schema files during build.",
    )
    parser.add_argument(
        "--min-paid-models",
        type=int,
        default=20,
        help="Minimum paid chat model count required by build sanity check (default: 20).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Bounded async concurrency for per-model /endpoints calls (default: 8).",
    )
    parser.add_argument(
        "--no-endpoints",
        action="store_true",
        help="Skip per-model /endpoints calls for quick local smoke runs.",
    )
    parser.add_argument(
        "--include-untracked",
        action="store_true",
        help="Include untracked OpenRouter models in catalog.json with tier='untracked'.",
    )
    parser.add_argument(
        "--reference-date",
        type=date.fromisoformat,
        default=None,
        help="Override reference date (YYYY-MM-DD) for deterministic builds.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-atlas",
        description="Build and serve static LLM pricing, provider precision, price history, and benchmark artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_cmd = subparsers.add_parser(
        "build",
        help="Fetch OpenRouter data, compute derived metrics & history, and emit static JSON files.",
    )
    _add_common_build_args(build_cmd)
    build_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist/data"),
        help="Output directory for catalog.json, history.json, and meta.json (default: dist/data).",
    )

    serve_cmd = subparsers.add_parser(
        "serve",
        help="Serve a built static site directory locally over HTTP.",
    )
    serve_cmd.add_argument(
        "--dir",
        type=Path,
        default=Path("dist"),
        help="Static directory to serve (default: dist).",
    )
    serve_cmd.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host interface (default: 127.0.0.1).",
    )
    serve_cmd.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000).",
    )

    run_cmd = subparsers.add_parser(
        "run",
        help="Stage frontend assets, build static data into dist/, and start the local server.",
    )
    _add_common_build_args(run_cmd)
    run_cmd.add_argument(
        "--frontend-dir",
        type=Path,
        default=Path("frontend"),
        help="Source directory containing static frontend files (default: frontend).",
    )
    run_cmd.add_argument(
        "--dist-dir",
        type=Path,
        default=Path("dist"),
        help="Assembled static output directory (default: dist).",
    )
    run_cmd.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host interface (default: 127.0.0.1).",
    )
    run_cmd.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000).",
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


def stage_frontend_assets(frontend_dir: Path, dist_dir: Path) -> None:
    """Copy static frontend files into `dist_dir` and add `.nojekyll`."""
    if not frontend_dir.is_dir():
        raise FileNotFoundError(f"Frontend directory not found: {frontend_dir}")
    dist_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(frontend_dir, dist_dir, dirs_exist_ok=True)
    (dist_dir / ".nojekyll").touch()


def serve_directory(directory: Path, *, host: str, port: int) -> int:
    """Run a local HTTP server rooted at `directory` until interrupted."""
    if not directory.is_dir():
        print(
            f"ERROR: Directory '{directory}' does not exist. Run 'make build' or 'uv run model-atlas build' first.",
            file=sys.stderr,
        )
        return 2

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer((host, port), handler) as httpd:
        bound_host, bound_port = httpd.server_address[:2]
        print(f"Serving Model Atlas from {directory}/ at http://{bound_host}:{bound_port} (Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped local server.")
    return 0


def _execute_build(args: argparse.Namespace, *, out_dir: Path, state_dir: Path | None) -> int:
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
                out_dir=out_dir,
                state_dir=state_dir,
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
        f"Built {out_dir}: {summary.total_models} models "
        f"({summary.favorites_count} favorites, {summary.alternatives_count} alternatives, "
        f"{summary.paid_chat_models} paid chat, {len(artifacts.history.events)} history events, "
        f"{len(artifacts.meta.warnings)} warnings)."
    )
    for warning in artifacts.meta.warnings:
        print(f"  [{warning.severity.upper()}] {warning.code}: {warning.message}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "export-schemas":
        written = export_json_schemas(args.out_dir)
        for path in written:
            print(f"Exported {path}")
        return 0

    if args.command == "build":
        return _execute_build(args, out_dir=args.out_dir, state_dir=args.state_dir)

    if args.command == "serve":
        return serve_directory(args.dir, host=args.host, port=args.port)

    if args.command == "run":
        try:
            stage_frontend_assets(args.frontend_dir, args.dist_dir)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        effective_state = args.state_dir if args.state_dir is not None else Path(".state")
        rc = _execute_build(args, out_dir=args.dist_dir / "data", state_dir=effective_state)
        if rc != 0:
            return rc
        return serve_directory(args.dist_dir, host=args.host, port=args.port)

    return 1


def _resolve_watchlist(watchlist_path: Path) -> WatchlistConfig:
    if watchlist_path.is_file():
        return WatchlistConfig.from_toml(watchlist_path)
    if watchlist_path != Path("watchlist.toml"):
        raise FileNotFoundError(f"Watchlist file not found: {watchlist_path}")
    return WatchlistConfig.permissive_all()


if __name__ == "__main__":
    raise SystemExit(main())
