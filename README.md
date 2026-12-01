# Model Atlas

Zero-cost static LLM pricing, provider precision, price history, and benchmark dashboard built on Python 3.12, OpenRouter's API, and GitHub Pages.

- **No backend server or database:** Scheduled GitHub Actions builds static JSON (`catalog.json`, `history.json`, `meta.json`) and deploys directly to GitHub Pages.
- **Curated Shortlist + Curiosity Longlist:** `watchlist.toml` separates your daily **Favorites** shortlist from a broader **Alternatives** longlist (plus browser `★` overrides in `localStorage`).
- **Lean, change-only price history:** A single compact `history.json` stored on an orphan `data` branch appends checkpoints **only when a tracked model's price changes**—zero daily git churn when prices stay flat.
- **Calm, dark-mode UI:** Focused purely on fast multi-column sorting, search, capability filters (`ZDR`, `Caching`, `Vision`, `No fp4/int4 risk`), and expandable price history & provider details.

---

## Quick Start (Local Run)

Requires **Python 3.12+** and **[`uv`](https://docs.astral.sh/uv/)**.

```bash
# 1. Install dependencies
uv sync

# 2. Run offline unit & mocked integration tests
uv run pytest

# 3. Build static data and serve the dashboard locally
mkdir -p dist && cp -R frontend/. dist/
uv run model-atlas build --watchlist watchlist.toml --state-dir .state --out-dir dist/data
python3 -m http.server 8000 --directory dist
```

Then open `http://localhost:8000` in your browser.

For a quick local smoke build that skips per-model `/endpoints` requests:

```bash
uv run model-atlas build --no-endpoints --out-dir dist/data
```

To regenerate the JSON Schema files in `schemas/` after editing `src/model_atlas/schemas.py`:

```bash
uv run model-atlas export-schemas --out-dir schemas
```

---

## Configuring Tracked Models (`watchlist.toml`)

Edit [`watchlist.toml`](./watchlist.toml) to control which OpenRouter models appear in your dashboard:

- **`[favorites]` (`models = [...]`)**: Your main shortlist shown by default in the **Favorites** tab. Supports exact IDs (`"openai/gpt-4.1"`) or case-insensitive wildcards (`"anthropic/claude-sonnet-4*"`).
- **`[alternatives]`**:
  - `include = [...]`: Explicit models on your curiosity/comparison longlist.
  - `auto_include_authors = [...]`: Automatically tracks clean, paid, non-deprecated chat models from selected creators while filtering out noisy `:free`, `:extended`, `:nitro`, roleplay, and `~` rolling variants via `exclude_patterns`.
- **In the browser:** Click `★` next to any row to pin/unpin models locally in `localStorage`. Click **Export watchlist.toml** in the top right to copy your updated `[favorites]` list back into git.

---

## Optional `OPENROUTER_API_KEY` Secret

Three of the four OpenRouter endpoints (`/models`, `/endpoints/zdr`, and `/models/{author}/{slug}/endpoints`) are **completely keyless**.

OpenRouter's unified benchmark endpoint (`GET /api/v1/benchmarks`, aggregating Artificial Analysis, Design Arena, and OpenRouter evals under CC BY 4.0) accepts any free OpenRouter API key:

1. Create a free account key at `https://openrouter.ai/settings/keys` (no paid credits required).
2. **Local:** `export OPENROUTER_API_KEY="sk-or-v1-..."` before running `uv run model-atlas build`.
3. **GitHub Actions:** In your repository, go to **Settings → Secrets and variables → Actions → New repository secret** and add `OPENROUTER_API_KEY`.
   - Also ensure **Settings → Pages → Build and deployment → Source** is set to **GitHub Actions**.

If `OPENROUTER_API_KEY` is omitted or rate-limited (`429`), the build **never fails**—it gracefully falls back to inline model benchmarks and logs a structured note in `meta.json`.

---

## Output Contract (`dist/data/catalog.json`)

Full machine-readable JSON Schemas are exported under [`schemas/`](./schemas):
- [`schemas/catalog.schema.json`](./schemas/catalog.schema.json)
- [`schemas/history.schema.json`](./schemas/history.schema.json)
- [`schemas/meta.schema.json`](./schemas/meta.schema.json)

### `catalog.json` Structure Overview

| Path | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `string` | Semantic schema version (`"1.0.0"`). |
| `generated_at` | `string (ISO-8601)` | UTC build timestamp. |
| `reference_date` | `string (YYYY-MM-DD)` | Reference date used for recency and 7d/30d price deltas. |
| `summary` | `CatalogSummary` | Counts (`favorites_count`, `alternatives_count`, `paid_chat_models`, `zdr_models_count`, `quantization_risk_count`), `benchmark_dimensions`, and `authors`. |
| `models[].canonical_slug` | `string` | Immutable version slug used for benchmark joins and historical price tracking. |
| `models[].id` | `string` | Routable OpenRouter model ID. |
| `models[].tier` | `"favorite" \| "alternative" \| "untracked"` | Tier assigned by `watchlist.toml`. |
| `models[].flags` | `ModelFlags` | `is_router` (`-1` sentinel), `is_free` (`0`/`:free`), `is_batch`, `is_rolling_alias` (`~`), `is_deprecated`, `supports_chat_completions`, `is_new_7d`, `is_new_30d`. |
| `models[].capabilities` | `ModelCapabilities` | `context_length`, `max_completion_tokens`, modalities, `supports_prompt_caching`, `supports_vision`, `supports_reasoning`. |
| `models[].pricing` | `NormalizedPricing` | USD per **1,000,000 tokens** (`prompt_per_1m`, `completion_per_1m`, `input_cache_read_per_1m`, `input_cache_write_per_1m`, `internal_reasoning_per_1m`, `sentinel`). |
| `models[].cost_profiles` | `CostProfiles` | Blended USD/1M rates: `balanced_75_25` (75/25), `chat_50_50` (50/50), and `agentic_cached` (80% cached read with fallback to uncached input + 10% input + 10% output). |
| `models[].providers` | `ProviderSummary` | `provider_count`, `available_quantizations`, `cheapest_high_precision_provider` (`bf16`/`fp16`/`fp8`/first-party `native`), `quantization_risk` (`true` if cheaper `int4`/`fp4` exists), `has_zdr`, and `endpoints[]`. |
| `models[].benchmarks` | `ModelBenchmarks` | `primary` (`dict[dimension, score]`) for table sorting plus attributed `details[]`. |
| `models[].price_delta` | `PriceDeltaSummary` | `price_change_7d_pct`, `price_change_30d_pct`, `last_price_change_date`, and `last_change_pct` derived from `history.json`. |

### Extending Benchmarks (`BenchmarkSource`)

Implement the `BenchmarkSource` protocol in [`src/model_atlas/benchmarks/base.py`](./src/model_atlas/benchmarks/base.py) (`source_id`, `display_name`, and `async def fetch(self, resolver: SlugResolver) -> BenchmarkFetchResult`) and pass it via `extra_benchmark_sources` to `run_build(...)` to merge external open datasets (such as LiveBench CSVs) without modifying core pipeline logic.
