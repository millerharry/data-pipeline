# Melbourne pedestrian foot-traffic pipeline.
# `make pipeline` runs the full flow: ingest -> transform -> load -> report.

PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin

.PHONY: help install lint test pipeline report notebook verify clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

$(BIN)/python: ## Create the virtualenv and install the package + dev tools
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -e ".[dev]"

install: $(BIN)/python ## Install dependencies into a local virtualenv

lint: install ## Run the ruff linter
	$(BIN)/ruff check .

test: install ## Run the test suite
	$(BIN)/pytest

pipeline: install ## Run ingest -> transform -> load -> report end to end
	$(BIN)/python -m data_pipeline.pipeline

report: pipeline ## Alias for `make pipeline` (produces reports/*.png)

notebook: install ## Launch the analysis notebook (needs the optional jupyter extra)
	$(BIN)/python -m pip install -e ".[notebook]"
	$(BIN)/jupyter notebook notebooks/analysis.ipynb

verify: lint test pipeline ## Lint, test, and run the pipeline (what CI does)

clean: ## Remove build artefacts and caches (keeps committed sample + reports)
	rm -rf data/processed
	rm -rf .pytest_cache .ruff_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
