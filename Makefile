SHELL := /bin/bash
.DEFAULT_GOAL := help

UV ?= uv
HOST ?= 127.0.0.1
PORT ?= 8000
WATCHLIST ?= watchlist.toml
STATE_DIR ?= .state
FRONTEND_DIR ?= frontend
DIST_DIR ?= dist
OUT_DIR ?= $(DIST_DIR)/data
SCHEMAS_DIR ?= schemas
BUILD_ARGS ?=

.PHONY: help setup test schemas assets build serve run run-fast clean

help: ## Show available Make targets
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make <target>\n\nTargets:\n"} /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

setup: ## Sync Python 3.12 virtual environment and dependencies via uv
	$(UV) sync

test: ## Run offline pytest + respx test suite
	$(UV) run pytest

schemas: ## Export Pydantic JSON Schema files into schemas/
	$(UV) run model-atlas export-schemas --out-dir $(SCHEMAS_DIR)

assets: ## Stage static frontend assets into dist/
	rm -rf $(DIST_DIR)
	mkdir -p $(OUT_DIR)
	cp -R $(FRONTEND_DIR)/. $(DIST_DIR)/
	touch $(DIST_DIR)/.nojekyll

build: assets ## Build static catalog/history/meta JSON and assemble dist/
	mkdir -p $(STATE_DIR)
	$(UV) run model-atlas build \
		--watchlist $(WATCHLIST) \
		--state-dir $(STATE_DIR) \
		--out-dir $(OUT_DIR) \
		$(BUILD_ARGS)

serve: ## Serve dist/ locally on http://$(HOST):$(PORT)
	$(UV) run model-atlas serve --dir $(DIST_DIR) --host $(HOST) --port $(PORT)

run: setup build serve ## Set up dependencies, build everything, and serve dashboard locally

run-fast: ## Quick local run skipping per-model /endpoints calls
	$(MAKE) run BUILD_ARGS="--no-endpoints"

clean: ## Remove generated dist/ directory and local caches
	rm -rf $(DIST_DIR) .pytest_cache
