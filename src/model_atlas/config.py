"""Runtime configuration and watchlist.toml loader."""

from __future__ import annotations

import os
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from model_atlas.schemas import ModelFlags, ModelTier

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

HIGH_PRECISION_QUANTS: frozenset[str] = frozenset({"bf16", "fp16", "fp32", "fp8"})
INTERMEDIATE_PRECISION_QUANTS: frozenset[str] = frozenset({"int8", "fp6", "q8", "q6"})
LOW_PRECISION_QUANTS: frozenset[str] = frozenset({"int4", "fp4", "nf4", "q4", "awq", "gptq"})

# Maps normalized author prefixes to normalized first-party / official cloud partner provider slugs.
FIRST_PARTY_PROVIDER_ALIASES: dict[str, frozenset[str]] = {
    "openai": frozenset({"openai", "azure"}),
    "anthropic": frozenset({"anthropic", "amazonbedrock", "googlevertex"}),
    "google": frozenset({"google", "googleaistudio", "googlevertex"}),
    "deepseek": frozenset({"deepseek"}),
    "mistralai": frozenset({"mistral", "mistralai"}),
    "x-ai": frozenset({"xai"}),
    "cohere": frozenset({"cohere", "amazonbedrock"}),
    "minimax": frozenset({"minimax"}),
    "moonshotai": frozenset({"moonshot", "moonshotai"}),
    "ai21": frozenset({"ai21", "amazonbedrock"}),
    "amazon": frozenset({"amazon", "amazonbedrock"}),
    "z-ai": frozenset({"zai", "zhipu"}),
}


class FavoritesRules(BaseModel):
    """Shortlist selection patterns from [favorites] in watchlist.toml."""

    model_config = ConfigDict(extra="forbid")

    models: list[str] = Field(default_factory=list)


class AlternativesRules(BaseModel):
    """Longlist selection and auto-discovery rules from [alternatives] in watchlist.toml."""

    model_config = ConfigDict(extra="forbid")

    include: list[str] = Field(default_factory=list)
    auto_include_authors: list[str] = Field(default_factory=list)
    require_chat_completions: bool = True
    require_paid: bool = True
    exclude_deprecated: bool = True
    exclude_patterns: list[str] = Field(default_factory=list)


class WatchlistConfig(BaseModel):
    """Parsed representation of watchlist.toml."""

    model_config = ConfigDict(extra="forbid")

    favorites: FavoritesRules = Field(default_factory=FavoritesRules)
    alternatives: AlternativesRules = Field(default_factory=AlternativesRules)

    @classmethod
    def from_toml(cls, path: Path) -> WatchlistConfig:
        """Load and validate a TOML watchlist file."""
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    @classmethod
    def permissive_all(cls) -> WatchlistConfig:
        """Fallback watchlist when no watchlist.toml is provided: tracks clean paid chat models."""
        return cls(
            favorites=FavoritesRules(models=[]),
            alternatives=AlternativesRules(
                include=["*"],
                require_chat_completions=True,
                require_paid=True,
                exclude_deprecated=True,
                exclude_patterns=["*:free", "~*", "*/~*"],
            ),
        )

    def classify(
        self,
        *,
        canonical_slug: str,
        model_id: str,
        author: str,
        flags: ModelFlags,
    ) -> ModelTier:
        """Assign a model to FAVORITE, ALTERNATIVE, or UNTRACKED."""
        candidates = (canonical_slug.lower(), model_id.lower())

        # 1. Explicit favorites take priority. Exact slugs are honored unconditionally;
        # wildcard matches still filter out deprecated/free/batch/router/noisy variants.
        if _matches_exact(candidates, self.favorites.models):
            return ModelTier.FAVORITE
        if _matches_any(candidates, self.favorites.models, model_id=model_id.lower()):
            if (
                (self.alternatives.exclude_deprecated and flags.is_deprecated)
                or flags.is_free
                or flags.is_router
                or flags.is_batch
                or flags.is_rolling_alias
                or _matches_raw(candidates, self.alternatives.exclude_patterns)
            ):
                return ModelTier.UNTRACKED
            return ModelTier.FAVORITE

        # 2. Global exclusions for alternatives (both explicit wildcards and auto-discovery),
        # unless explicitly named without wildcards in alternatives.include.
        exact_alt = _matches_exact(candidates, self.alternatives.include)
        if not exact_alt:
            if self.alternatives.exclude_deprecated and flags.is_deprecated:
                return ModelTier.UNTRACKED
            if self.alternatives.require_chat_completions and not flags.supports_chat_completions:
                return ModelTier.UNTRACKED
            if self.alternatives.require_paid and (
                flags.is_free or flags.is_router or flags.is_batch or flags.is_rolling_alias
            ):
                return ModelTier.UNTRACKED
            if _matches_raw(candidates, self.alternatives.exclude_patterns):
                return ModelTier.UNTRACKED

        if exact_alt or _matches_any(candidates, self.alternatives.include, model_id=model_id.lower()):
            return ModelTier.ALTERNATIVE

        allowed_authors = {a.lower() for a in self.alternatives.auto_include_authors}
        if author.lower() in allowed_authors:
            return ModelTier.ALTERNATIVE

        return ModelTier.UNTRACKED


def _matches_exact(candidates: tuple[str, str], patterns: list[str]) -> bool:
    lowered = {p.lower() for p in patterns if "*" not in p and "?" not in p}
    return any(c in lowered for c in candidates)


def _matches_raw(candidates: tuple[str, str], patterns: list[str]) -> bool:
    for pattern in patterns:
        pat = pattern.lower()
        if any(fnmatchcase(c, pat) for c in candidates):
            return True
    return False


def _matches_any(candidates: tuple[str, str], patterns: list[str], *, model_id: str) -> bool:
    """Match glob patterns while avoiding accidental `:free`/`:extended` matches via `canonical_slug`."""
    has_variant_suffix = ":" in model_id or model_id.startswith("~") or "/~" in model_id
    for pattern in patterns:
        pat = pattern.lower()
        pattern_allows_variant = ":" in pat or pat.startswith("~") or "/~" in pat
        if has_variant_suffix and not pattern_allows_variant:
            continue
        if any(fnmatchcase(c, pat) for c in candidates):
            return True
    return False


class AtlasConfig(BaseModel):
    """Runtime settings for the Model Atlas build pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    openrouter_base_url: str = OPENROUTER_BASE_URL
    openrouter_api_key: str | None = Field(
        default_factory=lambda: (os.environ.get("OPENROUTER_API_KEY") or "").strip() or None
    )
    endpoint_concurrency: int = Field(default=8, ge=1, le=32)
    http_timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_base_seconds: float = Field(default=0.5, ge=0.0)
    min_paid_chat_models: int = Field(default=20, ge=0)
    fetch_endpoints: bool = True
    include_untracked: bool = False
    max_history_days: int | None = Field(default=None, ge=30)

    @field_validator("openrouter_api_key", mode="before")
    @classmethod
    def _clean_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None
