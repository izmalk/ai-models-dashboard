"""Async OpenRouter v1 API client with bounded concurrency and exponential backoff."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from model_atlas.config import AtlasConfig
from model_atlas.schemas import PipelineWarning, WarningSeverity

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class OpenRouterError(RuntimeError):
    """Base error for OpenRouter HTTP failures."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OpenRouterAuthError(OpenRouterError):
    """Raised on HTTP 401 or 403 from authenticated OpenRouter endpoints."""


class OpenRouterRateLimitError(OpenRouterError):
    """Raised when HTTP 429 persists after retry exhaustion."""


@dataclass(frozen=True, slots=True)
class EndpointTarget:
    """Identifies a model whose per-provider /endpoints breakdown should be fetched."""

    canonical_slug: str
    author: str
    slug: str
    fallback_author: str | None = None
    fallback_slug: str | None = None


@dataclass(slots=True)
class ZdrFetchResult:
    """Normalized response container for GET /api/v1/endpoints/zdr."""

    entries: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[PipelineWarning] = field(default_factory=list)
    degraded: bool = False


@dataclass(slots=True)
class EndpointBatchResult:
    """Batch response container for per-model GET /models/{author}/{slug}/endpoints."""

    endpoints_by_canonical: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    queried_count: int = 0
    succeeded_count: int = 0
    warnings: list[PipelineWarning] = field(default_factory=list)


class OpenRouterClient:
    """Async client for OpenRouter catalog, ZDR, per-model endpoints, and benchmarks."""

    def __init__(
        self,
        config: AtlasConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            base_url=config.openrouter_base_url.rstrip("/"),
            timeout=httpx.Timeout(config.http_timeout_seconds),
            headers={
                "Accept": "application/json",
                "User-Agent": "model-atlas/0.1.0 (+https://github.com)",
            },
        )

    async def __aenter__(self) -> OpenRouterClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying AsyncClient if owned by this instance."""
        if not self._external_client:
            await self._client.aclose()

    def _url(self, path: str) -> str:
        base = self._config.openrouter_base_url.rstrip("/")
        rel = path if path.startswith("/") else f"/{path}"
        return f"{base}{rel}"

    async def _request_json(
        self,
        path: str,
        *,
        authenticated: bool = False,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        headers: dict[str, str] = {}
        if authenticated and self._config.openrouter_api_key:
            headers["Authorization"] = f"Bearer {self._config.openrouter_api_key}"

        url = self._url(path)
        attempts = self._config.max_retries + 1
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                response = await self._client.get(url, headers=headers, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    await self._sleep_backoff(attempt)
                    continue
                raise OpenRouterError(f"Network error requesting {path}: {exc}") from exc

            status = response.status_code
            if status in (401, 403):
                raise OpenRouterAuthError(
                    f"Authentication rejected ({status}) for {path}",
                    status_code=status,
                )

            if status in RETRYABLE_STATUS_CODES:
                if attempt + 1 < attempts:
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    await self._sleep_backoff(attempt, override_seconds=retry_after)
                    continue
                if status == 429:
                    raise OpenRouterRateLimitError(
                        f"Rate limit (429) exceeded for {path} after {attempts} attempts",
                        status_code=429,
                    )
                raise OpenRouterError(
                    f"Server error ({status}) for {path} after {attempts} attempts",
                    status_code=status,
                )

            if status >= 400:
                raise OpenRouterError(
                    f"HTTP {status} returned for {path}",
                    status_code=status,
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise OpenRouterError(f"Invalid JSON payload from {path}: {exc}") from exc

            if not isinstance(payload, dict):
                raise OpenRouterError(f"Expected JSON object from {path}, got {type(payload).__name__}")
            return payload

        raise OpenRouterError(f"Exhausted retries for {path}: {last_error}")

    async def _sleep_backoff(
        self,
        attempt: int,
        *,
        override_seconds: float | None = None,
    ) -> None:
        base = self._config.retry_backoff_base_seconds
        if base <= 0:
            return
        delay = override_seconds if override_seconds is not None else base * (2**attempt)
        await asyncio.sleep(min(delay, 5.0))

    async def fetch_models(self) -> list[dict[str, Any]]:
        """Fetch the keyless OpenRouter model catalog (`GET /models`)."""
        payload = await self._request_json("/models")
        data = payload.get("data")
        if not isinstance(data, list):
            raise OpenRouterError("OpenRouter /models payload missing 'data' list")
        return [item for item in data if isinstance(item, dict)]

    async def fetch_zdr_endpoints(self) -> ZdrFetchResult:
        """Fetch Zero Data Retention provider endpoints (`GET /endpoints/zdr`)."""
        try:
            payload = await self._request_json("/endpoints/zdr")
        except OpenRouterError as exc:
            return ZdrFetchResult(
                entries=[],
                degraded=True,
                warnings=[
                    PipelineWarning(
                        code="ZDR_FETCH_FAILED",
                        source="openrouter-zdr",
                        severity=WarningSeverity.WARNING,
                        message=f"Could not fetch /endpoints/zdr ({exc}); ZDR badges may be incomplete.",
                    )
                ],
            )

        data = payload.get("data")
        if isinstance(data, list):
            entries = [row for row in data if isinstance(row, dict)]
        elif isinstance(data, dict) and isinstance(data.get("endpoints"), list):
            entries = [row for row in data["endpoints"] if isinstance(row, dict)]
        else:
            entries = []
        return ZdrFetchResult(entries=entries)

    async def fetch_model_endpoints_batch(
        self,
        targets: Sequence[EndpointTarget],
    ) -> EndpointBatchResult:
        """Fetch per-provider `/models/{author}/{slug}/endpoints` with bounded concurrency."""
        if not targets or not self._config.fetch_endpoints:
            return EndpointBatchResult()

        # Deduplicate HTTP requests by primary (author, slug) while mapping back to all canonical_slugs.
        grouped: dict[tuple[str, str], list[EndpointTarget]] = {}
        for target in targets:
            grouped.setdefault((target.author, target.slug), []).append(target)

        semaphore = asyncio.Semaphore(self._config.endpoint_concurrency)
        result = EndpointBatchResult(queried_count=len(grouped))
        failed_slugs: list[str] = []

        async def _fetch_one(
            key: tuple[str, str],
            bound_targets: list[EndpointTarget],
        ) -> tuple[list[EndpointTarget], list[dict[str, Any]] | None]:
            author, slug = key
            async with semaphore:
                endpoints = await self._try_fetch_single_endpoints(author, slug)
                if endpoints is None:
                    sample = bound_targets[0]
                    if (
                        sample.fallback_author
                        and sample.fallback_slug
                        and (sample.fallback_author, sample.fallback_slug) != (author, slug)
                    ):
                        endpoints = await self._try_fetch_single_endpoints(
                            sample.fallback_author,
                            sample.fallback_slug,
                        )
                return bound_targets, endpoints

        tasks = [_fetch_one(key, tgt_list) for key, tgt_list in sorted(grouped.items())]
        outcomes = await asyncio.gather(*tasks)

        for bound_targets, endpoints in outcomes:
            if endpoints is None:
                failed_slugs.append(bound_targets[0].canonical_slug)
                continue
            result.succeeded_count += 1
            for target in bound_targets:
                result.endpoints_by_canonical[target.canonical_slug] = endpoints

        if failed_slugs:
            preview = ", ".join(failed_slugs[:5])
            more = f" (+{len(failed_slugs) - 5} more)" if len(failed_slugs) > 5 else ""
            result.warnings.append(
                PipelineWarning(
                    code="MODEL_ENDPOINTS_PARTIAL",
                    source="openrouter-endpoints",
                    severity=WarningSeverity.WARNING,
                    message=(
                        f"Failed to fetch /endpoints for {len(failed_slugs)}/{len(grouped)} "
                        f"tracked models: {preview}{more}"
                    ),
                )
            )

        return result

    async def _try_fetch_single_endpoints(
        self,
        author: str,
        slug: str,
    ) -> list[dict[str, Any]] | None:
        safe_author = quote(author, safe="")
        safe_slug = quote(slug, safe="")
        try:
            payload = await self._request_json(f"/models/{safe_author}/{safe_slug}/endpoints")
        except OpenRouterError:
            return None

        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("endpoints"), list):
            return [ep for ep in data["endpoints"] if isinstance(ep, dict)]
        if isinstance(data, list):
            return [ep for ep in data if isinstance(ep, dict)]
        return []

    async def fetch_benchmarks(self, *, params: dict[str, str] | None = None) -> dict[str, Any]:
        """Fetch unified benchmarks (`GET /benchmarks`) using optional OPENROUTER_API_KEY."""
        return await self._request_json("/benchmarks", authenticated=True, params=params)


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None
