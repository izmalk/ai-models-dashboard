"""Extensible benchmark source interfaces and OpenRouter benchmark adapters."""

from model_atlas.benchmarks.base import (
    BenchmarkFetchResult,
    BenchmarkRecord,
    BenchmarkSource,
    SlugResolver,
    merge_benchmark_results,
)
from model_atlas.benchmarks.openrouter_bench import (
    OpenRouterInlineBenchmarkSource,
    OpenRouterUnifiedBenchmarkSource,
)

__all__ = [
    "BenchmarkFetchResult",
    "BenchmarkRecord",
    "BenchmarkSource",
    "OpenRouterInlineBenchmarkSource",
    "OpenRouterUnifiedBenchmarkSource",
    "SlugResolver",
    "merge_benchmark_results",
]
