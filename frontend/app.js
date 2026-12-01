(() => {
  "use strict";

  const STORAGE_THEME_KEY = "model_atlas_theme";
  const STORAGE_STARS_KEY = "model_atlas_star_overrides_v1";

  const BENCHMARK_LABELS = {
    intelligence: "Intelligence",
    coding: "Coding",
    gpqa: "GPQA",
    arena_elo: "Arena Elo",
    agentic: "Agentic",
    reasoning: "Reasoning",
  };

  const AUTHOR_LABELS = {
    anthropic: "Anthropic",
    openai: "OpenAI",
    google: "Google",
    deepseek: "DeepSeek",
    qwen: "Qwen",
    mistralai: "Mistral",
    "x-ai": "xAI",
    "meta-llama": "Meta",
    cohere: "Cohere",
    moonshotai: "Moonshot",
    minimax: "MiniMax",
    "z-ai": "Z.ai",
  };

  const state = {
    catalog: null,
    history: null,
    meta: null,
    benchDims: [],
    starOverrides: loadJsonStorage(STORAGE_STARS_KEY, {}),
    tier: "favorite",
    search: "",
    author: "",
    minContext: 0,
    profile: "balanced_75_25",
    onlyZdr: false,
    onlyCaching: false,
    onlyVision: false,
    onlySafeQuant: false,
    onlyPriceChanged: false,
    sortCol: "blended",
    sortDir: "asc",
    expandedId: null,
  };

  // --- Storage & Theme Helpers ---
  function loadJsonStorage(key, fallback) {
    try {
      const raw = window.localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJsonStorage(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Ignore storage quota / private mode blocks
    }
  }

  function initTheme() {
    let theme = "dark";
    try {
      const saved = window.localStorage.getItem(STORAGE_THEME_KEY);
      if (saved === "light" || saved === "dark") {
        theme = saved;
      }
    } catch {
      // Default to dark
    }
    applyTheme(theme);
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("btn-theme");
    if (btn) {
      btn.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    }
  }

  // --- Effective Tier & Favorites ---
  function effectiveTier(model) {
    const override = state.starOverrides[model.canonical_slug];
    if (override === true) return "favorite";
    if (override === false && model.tier === "favorite") return "alternative";
    return model.tier;
  }

  function isFavorite(model) {
    return effectiveTier(model) === "favorite";
  }

  function toggleFavorite(model) {
    const currentlyFav = isFavorite(model);
    const nextFav = !currentlyFav;
    const nextOverrides = { ...state.starOverrides };
    const defaultFav = model.tier === "favorite";
    if (nextFav === defaultFav) {
      delete nextOverrides[model.canonical_slug];
    } else {
      nextOverrides[model.canonical_slug] = nextFav;
    }
    state.starOverrides = nextOverrides;
    saveJsonStorage(STORAGE_STARS_KEY, nextOverrides);
    updateCountersAndOverridesBar();
    renderTable();
  }

  // --- Formatting Helpers ---
  function fmtUsd(val) {
    if (val === null || val === undefined) return "—";
    if (val === 0) return "$0.00";
    if (val < 0.01) return "$" + val.toFixed(4);
    if (val < 1) return "$" + val.toFixed(3).replace(/0$/, "");
    return "$" + val.toFixed(2);
  }

  function fmtContext(tokens) {
    if (!tokens) return "—";
    if (tokens >= 1000000) {
      const m = tokens / 1000000;
      return (Number.isInteger(m) ? m.toString() : m.toFixed(1)) + "M";
    }
    return Math.round(tokens / 1000) + "K";
  }

  function fmtAuthor(author) {
    if (!author) return "Unknown";
    return AUTHOR_LABELS[author] || author.charAt(0).toUpperCase() + author.slice(1);
  }

  function fmtScore(dim, val) {
    if (val === null || val === undefined) return "—";
    if (dim === "arena_elo") return Math.round(val).toString();
    return Number(val).toFixed(1);
  }

  function activeBlendedPrice(model) {
    const profiles = model.cost_profiles || {};
    return profiles[state.profile] ?? null;
  }

  function primaryDeltaPct(model) {
    const d = model.price_delta || {};
    if (d.price_change_30d_pct !== null && d.price_change_30d_pct !== undefined && d.price_change_30d_pct !== 0) {
      return { pct: d.price_change_30d_pct, label: "30d" };
    }
    if (d.last_change_pct !== null && d.last_change_pct !== undefined && d.last_change_pct !== 0) {
      return { pct: d.last_change_pct, label: d.last_price_change_date || "prev" };
    }
    return null;
  }

  function hasRecordedPriceChange(model) {
    if (!state.history || !state.history.series) return false;
    const entry = state.history.series[model.canonical_slug];
    return Boolean(entry && Array.isArray(entry.points) && entry.points.length >= 2);
  }

  // --- Filtering & Sorting ---
  function getFilteredModels() {
    if (!state.catalog || !Array.isArray(state.catalog.models)) return [];
    const q = state.search.trim().toLowerCase();

    return state.catalog.models.filter((m) => {
      const tier = effectiveTier(m);
      if (state.tier === "favorite" && tier !== "favorite") return false;
      if (state.tier === "alternative" && tier !== "alternative") return false;
      if (state.tier === "tracked" && tier === "untracked") return false;

      if (state.author && m.author !== state.author) return false;

      const ctx = m.capabilities?.context_length || 0;
      if (state.minContext > 0 && ctx < state.minContext) return false;

      if (state.onlyZdr && !m.providers?.has_zdr) return false;
      if (state.onlyCaching && !m.capabilities?.supports_prompt_caching) return false;
      if (state.onlyVision && !m.capabilities?.supports_vision) return false;
      if (state.onlySafeQuant && m.providers?.quantization_risk) return false;
      if (state.onlyPriceChanged && !hasRecordedPriceChange(m)) return false;

      if (q) {
        const hay = `${m.name} ${m.id} ${m.canonical_slug} ${m.author}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function sortModels(models) {
    const dir = state.sortDir === "asc" ? 1 : -1;
    const col = state.sortCol;

    return [...models].sort((a, b) => {
      const va = extractSortValue(a, col);
      const vb = extractSortValue(b, col);

      const aNull = va === null || va === undefined || Number.isNaN(va);
      const bNull = vb === null || vb === undefined || Number.isNaN(vb);
      if (aNull && bNull) return a.id.localeCompare(b.id);
      if (aNull) return 1; // Always push missing values to the bottom
      if (bNull) return -1;

      if (typeof va === "string" && typeof vb === "string") {
        const cmp = va.localeCompare(vb);
        return cmp !== 0 ? cmp * dir : a.id.localeCompare(b.id);
      }
      if (va !== vb) {
        return (va < vb ? -1 : 1) * dir;
      }
      return a.id.localeCompare(b.id);
    });
  }

  function extractSortValue(model, col) {
    switch (col) {
      case "name":
        return model.name.toLowerCase();
      case "context":
        return model.capabilities?.context_length ?? null;
      case "prompt":
        return model.pricing?.prompt_per_1m ?? null;
      case "completion":
        return model.pricing?.completion_per_1m ?? null;
      case "cache":
        return model.pricing?.input_cache_read_per_1m ?? null;
      case "blended":
        return activeBlendedPrice(model);
      case "delta": {
        const d = primaryDeltaPct(model);
        return d ? d.pct : null;
      }
      case "providers":
        return model.providers?.provider_count || null;
      default:
        if (col.startsWith("bench:")) {
          const dim = col.slice(6);
          return model.benchmarks?.primary?.[dim] ?? null;
        }
        return null;
    }
  }

  // --- DOM Construction ---
  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const child of children) {
      if (child === null || child === undefined) continue;
      node.append(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  function renderHeaderRow() {
    const tr = document.getElementById("table-head-row");
    tr.replaceChildren();

    tr.append(el("th", { className: "col-star", title: "Pin to Favorites" }, ["★"]));

    const columns = [
      { id: "name", label: "Model", numeric: false, defaultDir: "asc" },
      { id: "context", label: "Context", numeric: true, defaultDir: "desc" },
      { id: "prompt", label: "Input $/1M", numeric: true, defaultDir: "asc" },
      { id: "completion", label: "Output $/1M", numeric: true, defaultDir: "asc" },
      { id: "cache", label: "Cache $/1M", numeric: true, defaultDir: "asc" },
      { id: "blended", label: "Blended $/1M", numeric: true, defaultDir: "asc" },
      { id: "delta", label: "Price Δ", numeric: true, defaultDir: "asc" },
      { id: "providers", label: "Providers", numeric: false, defaultDir: "desc" },
    ];

    for (const dim of state.benchDims) {
      columns.push({
        id: `bench:${dim}`,
        label: BENCHMARK_LABELS[dim] || dim,
        numeric: true,
        defaultDir: "desc",
      });
    }

    for (const col of columns) {
      const isSorted = state.sortCol === col.id;
      const arrow = isSorted ? (state.sortDir === "asc" ? " ↑" : " ↓") : "";
      const classes = ["sortable"];
      if (col.numeric) classes.push("num");
      if (isSorted) classes.push("sorted");

      tr.append(
        el(
          "th",
          {
            className: classes.join(" "),
            onClick: () => {
              if (state.sortCol === col.id) {
                state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
              } else {
                state.sortCol = col.id;
                state.sortDir = col.defaultDir;
              }
              renderHeaderRow();
              renderTable();
            },
          },
          [col.label + arrow]
        )
      );
    }
  }

  function renderTable() {
    const tbody = document.getElementById("table-body");
    tbody.replaceChildren();

    const filtered = getFilteredModels();
    const sorted = sortModels(filtered);
    const totalColCount = 9 + state.benchDims.length;

    const summaryEl = document.getElementById("results-summary");
    const totalInTier = countModelsInActiveTier();
    summaryEl.textContent =
      filtered.length === totalInTier
        ? `${filtered.length} models`
        : `Showing ${filtered.length} of ${totalInTier} models`;

    document.getElementById("btn-reset-filters").hidden = !hasActiveFilters();

    if (sorted.length === 0) {
      tbody.append(
        el("tr", {}, [
          el(
            "td",
            { colSpan: totalColCount, className: "empty-cell" },
            ["No models match the active filters."]
          ),
        ])
      );
      return;
    }

    for (const model of sorted) {
      const expanded = state.expandedId === model.id;
      tbody.append(buildModelRow(model, expanded));
      if (expanded) {
        tbody.append(buildDetailRow(model, totalColCount));
      }
    }
  }

  function buildModelRow(model, expanded) {
    const starred = isFavorite(model);
    const starBtn = el(
      "button",
      {
        type: "button",
        className: starred ? "star-btn starred" : "star-btn",
        title: starred ? "Remove from Favorites" : "Add to Favorites",
        "aria-label": starred ? "Remove from Favorites" : "Add to Favorites",
        onClick: (ev) => {
          ev.stopPropagation();
          toggleFavorite(model);
        },
      },
      [starred ? "★" : "☆"]
    );

    const badges = [];
    if (model.flags?.is_new_30d) {
      badges.push(el("span", { className: "badge badge-new", title: "Released in the last 30 days" }, ["NEW"]));
    }
    if (model.capabilities?.supports_vision) {
      badges.push(el("span", { className: "badge" }, ["Vision"]));
    }
    if (model.capabilities?.supports_reasoning) {
      badges.push(el("span", { className: "badge" }, ["Reasoning"]));
    }
    if (model.flags?.is_free) {
      badges.push(el("span", { className: "badge badge-zdr" }, ["Free"]));
    }

    const slugSpan = el(
      "span",
      {
        className: "model-slug",
        title: "Click to copy model ID",
        onClick: (ev) => {
          ev.stopPropagation();
          navigator.clipboard?.writeText(model.id);
          const orig = slugSpan.textContent;
          slugSpan.textContent = "Copied: " + model.id;
          setTimeout(() => {
            slugSpan.textContent = orig;
          }, 1000);
        },
      },
      [model.id]
    );

    const modelCell = el("td", {}, [
      el("div", { className: "model-cell-main" }, [
        el("span", { className: "model-name" }, [model.name]),
        ...badges,
      ]),
      el("div", { className: "model-cell-sub" }, [
        el("span", { className: "badge" }, [fmtAuthor(model.author)]),
        slugSpan,
      ]),
    ]);

    const blended = activeBlendedPrice(model);
    const usedFallback =
      state.profile === "agentic_cached" &&
      blended !== null &&
      model.cost_profiles?.agentic_used_cache_fallback;

    const deltaInfo = primaryDeltaPct(model);
    let deltaNode;
    if (deltaInfo) {
      const sign = deltaInfo.pct < 0 ? "▼ " : "▲ ";
      const cls = deltaInfo.pct < 0 ? "delta-down" : "delta-up";
      deltaNode = el(
        "span",
        { className: cls, title: `Change (${deltaInfo.label})` },
        [`${sign}${Math.abs(deltaInfo.pct).toFixed(1)}%`]
      );
    } else {
      deltaNode = el("span", { className: "muted" }, ["—"]);
    }

    const prov = model.providers || {};
    const provItems = [];
    if (prov.provider_count > 0) {
      const qLabel = prov.cheapest_high_precision_quantization || prov.available_quantizations?.[0] || "";
      provItems.push(
        el("span", { className: "quant-tag" }, [
          qLabel ? `${prov.provider_count} · ${qLabel}` : `${prov.provider_count}`,
        ])
      );
    } else {
      provItems.push(el("span", { className: "muted" }, ["—"]));
    }
    if (prov.has_zdr) {
      provItems.push(el("span", { className: "badge badge-zdr", title: "Zero Data Retention endpoint available" }, ["ZDR"]));
    }
    if (prov.quantization_risk) {
      provItems.push(
        el(
          "span",
          {
            className: "badge badge-warn",
            title: "A cheaper int4/fp4 provider exists alongside higher-precision providers",
          },
          ["fp4/int4"]
        )
      );
    }

    const cells = [
      el("td", { className: "col-star" }, [starBtn]),
      modelCell,
      el(
        "td",
        {
          className: "num",
          title: model.capabilities?.max_completion_tokens
            ? `Max output: ${model.capabilities.max_completion_tokens.toLocaleString()} tokens`
            : "",
        },
        [fmtContext(model.capabilities?.context_length)]
      ),
      el("td", { className: "num" }, [
        model.flags?.is_router ? "Dynamic" : fmtUsd(model.pricing?.prompt_per_1m),
      ]),
      el("td", { className: "num" }, [
        model.flags?.is_router ? "Dynamic" : fmtUsd(model.pricing?.completion_per_1m),
      ]),
      el("td", { className: "num" }, [fmtUsd(model.pricing?.input_cache_read_per_1m)]),
      el(
        "td",
        {
          className: "num",
          title: usedFallback ? "No discounted cache rate; using uncached input rate" : "",
        },
        [fmtUsd(blended) + (usedFallback ? "*" : "")]
      ),
      el("td", { className: "num" }, [deltaNode]),
      el("td", {}, [el("div", { className: "provider-cell" }, provItems)]),
    ];

    for (const dim of state.benchDims) {
      const score = model.benchmarks?.primary?.[dim];
      cells.push(
        el("td", { className: score === undefined ? "num muted" : "num" }, [fmtScore(dim, score)])
      );
    }

    return el(
      "tr",
      {
        className: expanded ? "model-row expanded" : "model-row",
        onClick: () => {
          state.expandedId = expanded ? null : model.id;
          renderTable();
        },
      },
      cells
    );
  }

  function buildDetailRow(model, colSpan) {
    const cards = [];

    // 1. Price History Card
    const seriesEntry = state.history?.series?.[model.canonical_slug];
    const points = seriesEntry?.points || [];
    if (points.length > 0) {
      const rows = [...points].reverse().map((pt) =>
        el("tr", {}, [
          el("td", {}, [pt.date]),
          el("td", { className: "num" }, [fmtUsd(pt.prompt_per_1m)]),
          el("td", { className: "num" }, [fmtUsd(pt.completion_per_1m)]),
          el("td", { className: "num" }, [fmtUsd(pt.input_cache_read_per_1m)]),
          el("td", { className: "num" }, [fmtUsd(pt.blended_75_25_per_1m)]),
        ])
      );
      cards.push(
        el("div", { className: "detail-card" }, [
          el("h3", {}, [`Price History (${model.canonical_slug})`]),
          el("table", { className: "mini-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", {}, ["Observed"]),
                el("th", { className: "num" }, ["Input"]),
                el("th", { className: "num" }, ["Output"]),
                el("th", { className: "num" }, ["Cache"]),
                el("th", { className: "num" }, ["75/25"]),
              ]),
            ]),
            el("tbody", {}, rows),
          ]),
        ])
      );
    } else {
      cards.push(
        el("div", { className: "detail-card" }, [
          el("h3", {}, ["Price History"]),
          el("div", { className: "muted" }, ["No historical checkpoints recorded yet."]),
        ])
      );
    }

    // 2. Provider Endpoints Card
    const endpoints = model.providers?.endpoints || [];
    if (endpoints.length > 0) {
      const epRows = endpoints.map((ep) =>
        el("tr", {}, [
          el("td", {}, [
            ep.provider_name,
            ep.is_zdr ? " " : "",
            ep.is_zdr ? el("span", { className: "badge badge-zdr" }, ["ZDR"]) : null,
          ]),
          el("td", {}, [ep.quantization || "—"]),
          el("td", { className: "num" }, [fmtUsd(ep.prompt_per_1m)]),
          el("td", { className: "num" }, [fmtUsd(ep.completion_per_1m)]),
          el("td", { className: "num" }, [
            ep.uptime_last_30m !== null && ep.uptime_last_30m !== undefined
              ? `${ep.uptime_last_30m.toFixed(1)}%`
              : "—",
          ]),
        ])
      );
      cards.push(
        el("div", { className: "detail-card" }, [
          el("h3", {}, [`Active Providers (${endpoints.length})`]),
          el("table", { className: "mini-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", {}, ["Provider"]),
                el("th", {}, ["Precision"]),
                el("th", { className: "num" }, ["Input"]),
                el("th", { className: "num" }, ["Output"]),
                el("th", { className: "num" }, ["Uptime"]),
              ]),
            ]),
            el("tbody", {}, epRows),
          ]),
        ])
      );
    }

    // 3. Benchmarks Card
    const details = model.benchmarks?.details || [];
    if (details.length > 0) {
      const bRows = details.map((b) =>
        el("tr", {}, [
          el("td", {}, [b.metric_name]),
          el("td", {}, [b.source]),
          el("td", { className: "num" }, [fmtScore(b.dimension, b.score)]),
        ])
      );
      cards.push(
        el("div", { className: "detail-card" }, [
          el("h3", {}, ["Benchmark Evaluations"]),
          el("table", { className: "mini-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", {}, ["Metric"]),
                el("th", {}, ["Source"]),
                el("th", { className: "num" }, ["Score"]),
              ]),
            ]),
            el("tbody", {}, bRows),
          ]),
        ])
      );
    }

    return el("tr", { className: "detail-row" }, [
      el("td", { colSpan }, [el("div", { className: "detail-grid" }, cards)]),
    ]);
  }

  // --- Counters, Tabs & Filters ---
  function countModelsInActiveTier() {
    if (!state.catalog?.models) return 0;
    return state.catalog.models.filter((m) => {
      const t = effectiveTier(m);
      if (state.tier === "favorite") return t === "favorite";
      if (state.tier === "alternative") return t === "alternative";
      if (state.tier === "tracked") return t !== "untracked";
      return true;
    }).length;
  }

  function hasActiveFilters() {
    return Boolean(
      state.search.trim() ||
        state.author ||
        state.minContext > 0 ||
        state.onlyZdr ||
        state.onlyCaching ||
        state.onlyVision ||
        state.onlySafeQuant ||
        state.onlyPriceChanged
    );
  }

  function updateCountersAndOverridesBar() {
    if (!state.catalog?.models) return;
    let fav = 0;
    let alt = 0;
    let untracked = 0;
    for (const m of state.catalog.models) {
      const t = effectiveTier(m);
      if (t === "favorite") fav++;
      else if (t === "alternative") alt++;
      else untracked++;
    }

    document.getElementById("count-favorite").textContent = String(fav);
    document.getElementById("count-alternative").textContent = String(alt);
    document.getElementById("count-tracked").textContent = String(fav + alt);
    document.getElementById("count-all").textContent = String(state.catalog.models.length);
    document.getElementById("tab-all-openrouter").hidden = untracked === 0;

    const overrideCount = Object.keys(state.starOverrides).length;
    const overridesEl = document.getElementById("footer-overrides");
    overridesEl.hidden = overrideCount === 0;
    if (overrideCount > 0) {
      document.getElementById("overrides-label").textContent =
        `${overrideCount} local star override${overrideCount === 1 ? "" : "s"}`;
    }
  }

  function setActiveTier(nextTier) {
    state.tier = nextTier;
    for (const btn of document.querySelectorAll(".tier-tab")) {
      const active = btn.dataset.tier === nextTier;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    renderTable();
  }

  function populateAuthorDropdown(authors) {
    const sel = document.getElementById("filter-author");
    for (const author of authors) {
      sel.append(el("option", { value: author }, [fmtAuthor(author)]));
    }
  }

  function buildWatchlistTomlSnippet() {
    if (!state.catalog?.models) return "[favorites]\nmodels = []\n";
    const slugs = state.catalog.models
      .filter((m) => isFavorite(m))
      .map((m) => m.id)
      .sort();
    const lines = ["[favorites]", "models = ["];
    for (const s of slugs) {
      lines.push(`    "${s}",`);
    }
    lines.push("]");
    return lines.join("\n") + "\n";
  }

  // --- Event Wiring & Data Bootstrap ---
  function wireControls() {
    document.getElementById("btn-theme").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "dark";
      const next = current === "dark" ? "light" : "dark";
      try {
        window.localStorage.setItem(STORAGE_THEME_KEY, next);
      } catch {
        // Ignore
      }
      applyTheme(next);
    });

    for (const tab of document.querySelectorAll(".tier-tab")) {
      tab.addEventListener("click", () => setActiveTier(tab.dataset.tier));
    }

    const searchInput = document.getElementById("search-input");
    searchInput.addEventListener("input", () => {
      state.search = searchInput.value;
      renderTable();
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "/" && document.activeElement !== searchInput && !ev.metaKey && !ev.ctrlKey) {
        const tag = document.activeElement?.tagName;
        if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
          ev.preventDefault();
          searchInput.focus();
        }
      }
    });

    document.getElementById("filter-author").addEventListener("change", (ev) => {
      state.author = ev.target.value;
      renderTable();
    });

    document.getElementById("filter-context").addEventListener("change", (ev) => {
      state.minContext = Number(ev.target.value) || 0;
      renderTable();
    });

    document.getElementById("select-profile").addEventListener("change", (ev) => {
      state.profile = ev.target.value;
      renderTable();
    });

    const checkboxBindings = [
      ["chk-zdr", "onlyZdr"],
      ["chk-caching", "onlyCaching"],
      ["chk-vision", "onlyVision"],
      ["chk-safe-quant", "onlySafeQuant"],
      ["chk-price-changed", "onlyPriceChanged"],
    ];
    for (const [domId, prop] of checkboxBindings) {
      document.getElementById(domId).addEventListener("change", (ev) => {
        state[prop] = ev.target.checked;
        renderTable();
      });
    }

    document.getElementById("btn-reset-filters").addEventListener("click", () => {
      state.search = "";
      state.author = "";
      state.minContext = 0;
      state.onlyZdr = false;
      state.onlyCaching = false;
      state.onlyVision = false;
      state.onlySafeQuant = false;
      state.onlyPriceChanged = false;

      searchInput.value = "";
      document.getElementById("filter-author").value = "";
      document.getElementById("filter-context").value = "0";
      for (const [domId] of checkboxBindings) {
        document.getElementById(domId).checked = false;
      }
      renderTable();
    });

    document.getElementById("btn-clear-stars").addEventListener("click", () => {
      state.starOverrides = {};
      saveJsonStorage(STORAGE_STARS_KEY, {});
      updateCountersAndOverridesBar();
      renderTable();
    });

    const dialog = document.getElementById("watchlist-dialog");
    document.getElementById("btn-export-watchlist").addEventListener("click", () => {
      document.getElementById("watchlist-toml-preview").textContent = buildWatchlistTomlSnippet();
      document.getElementById("copy-feedback").hidden = true;
      dialog.showModal();
    });
    document.getElementById("btn-close-dialog").addEventListener("click", () => dialog.close());
    document.getElementById("btn-copy-toml").addEventListener("click", () => {
      navigator.clipboard?.writeText(buildWatchlistTomlSnippet());
      document.getElementById("copy-feedback").hidden = false;
    });
  }

  async function bootstrap() {
    initTheme();
    wireControls();

    try {
      const [catRes, histRes, metaRes] = await Promise.all([
        fetch("./data/catalog.json"),
        fetch("./data/history.json").catch(() => null),
        fetch("./data/meta.json").catch(() => null),
      ]);

      if (!catRes.ok) {
        throw new Error(`Failed to fetch ./data/catalog.json (HTTP ${catRes.status})`);
      }

      state.catalog = await catRes.json();
      state.history = histRes && histRes.ok ? await histRes.json() : null;
      state.meta = metaRes && metaRes.ok ? await metaRes.json() : null;

      state.benchDims = (state.catalog.summary?.benchmark_dimensions || []).slice(0, 4);

      const genAt = state.meta?.generated_at || state.catalog.generated_at;
      if (genAt) {
        const dt = new Date(genAt);
        const formatted = Number.isNaN(dt.getTime())
          ? String(genAt)
          : dt.toISOString().replace("T", " ").slice(0, 16) + " UTC";
        document.getElementById("meta-updated").textContent = `Updated ${formatted}`;
      }

      const warnBanner = document.getElementById("warning-banner");
      const notableWarnings = (state.meta?.warnings || []).filter(
        (w) => w.severity === "warning" || w.severity === "error"
      );
      if (notableWarnings.length > 0) {
        warnBanner.hidden = false;
        warnBanner.textContent = notableWarnings.map((w) => w.message).join(" · ");
      }

      const attributions = (state.meta?.sources || [])
        .map((s) => s.attribution)
        .filter(Boolean);
      if (attributions.length > 0) {
        document.getElementById("footer-sources").textContent =
          `Prices in USD per 1M tokens via OpenRouter. ${[...new Set(attributions)].join(" ")}`;
      }

      populateAuthorDropdown(state.catalog.summary?.authors || []);
      updateCountersAndOverridesBar();

      // Default to Favorites if non-empty, otherwise All Tracked
      const hasFavs = state.catalog.models.some((m) => isFavorite(m));
      setActiveTier(hasFavs ? "favorite" : "tracked");
      renderHeaderRow();
      renderTable();
    } catch (err) {
      document.getElementById("meta-updated").textContent = "Data unavailable";
      const tbody = document.getElementById("table-body");
      tbody.replaceChildren(
        el("tr", {}, [
          el("td", { colSpan: 10, className: "empty-cell" }, [
            `Could not load ./data/catalog.json (${err.message}). Run "uv run model-atlas build" first.`,
          ]),
        ])
      );
    }
  }

  bootstrap();
})();
