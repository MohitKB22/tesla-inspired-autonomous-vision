# Autonomous Vision Platform — developer entry points
# Research / Simulation Only — Not for Real-World Driving

SHELL        := /bin/bash
PY           ?= python3
PIP          ?= $(PY) -m pip
FRONTEND_DIR := apps/frontend
BACKEND_DIR  := apps/backend
export PYTHONPATH := $(CURDIR):$(CURDIR)/$(BACKEND_DIR)

.DEFAULT_GOAL := help
.PHONY: help install install-backend install-frontend install-ml dev backend frontend \
        sample test test-unit test-integration e2e lint lint-fix typecheck build \
        docker-build docker-up docker-up-gpu docker-down docker-logs benchmark eval \
        models clean check

help: ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: install-backend install-frontend sample ## Install everything and build sample media
	@echo "Install complete. Run 'make dev'."

install-backend: ## Install the Python package (editable) with dev extras
	$(PIP) install -e ".[dev]"

install-frontend: ## Install frontend dependencies
	cd $(FRONTEND_DIR) && npm install

install-ml: ## Install optional neural backends (torch, ultralytics, onnxruntime)
	$(PIP) install -e ".[ml]"

models: ## Download model weights from the published allowlist
	$(PY) scripts/download_models.py --all

sample: ## Generate the deterministic synthetic sample video
	$(PY) scripts/make_sample_video.py

dev: ## Run backend and frontend together with reload
	@trap 'kill 0' EXIT; \
	$(MAKE) backend & \
	$(MAKE) frontend & \
	wait

backend: ## Run the FastAPI backend (http://localhost:8000/docs)
	cd $(BACKEND_DIR) && $(PY) -m uvicorn app.main:app --reload --host $${AVP_HOST:-0.0.0.0} --port $${AVP_PORT:-8000}

frontend: ## Run the Vite dev server (http://localhost:5173)
	cd $(FRONTEND_DIR) && npm run dev

test: test-unit test-integration ## Run unit + integration tests

test-unit: ## Run unit tests
	$(PY) -m pytest tests/unit -v

test-integration: ## Run integration tests
	$(PY) -m pytest tests/integration -v

e2e: ## Run end-to-end tests (needs a running stack + Playwright browsers)
	$(PY) -m pytest tests/e2e -v -m e2e

lint: ## Lint Python and TypeScript
	$(PY) -m ruff check .
	cd $(FRONTEND_DIR) && npm run lint

lint-fix: ## Auto-fix lint issues
	$(PY) -m ruff check --fix .

typecheck: ## Type-check Python and TypeScript
	$(PY) -m mypy ml inference evaluation $(BACKEND_DIR)/app
	cd $(FRONTEND_DIR) && npm run typecheck

build: ## Build the production frontend bundle
	cd $(FRONTEND_DIR) && npm run build

check: lint typecheck test ## Full local gate

benchmark: ## Benchmark the pipeline on the sample video
	$(PY) scripts/benchmark.py --video datasets/sample/sample_drive.mp4 --frames 200

eval: ## Run dataset evaluation (override DATASET= SPLIT=)
	$(PY) scripts/run_eval.py --dataset $${DATASET:-sample} --split $${SPLIT:-val} --out reports/

docker-build: ## Build both container images
	docker compose build

docker-up: ## Start the CPU stack
	docker compose up -d
	@echo "frontend -> http://localhost:5173   backend -> http://localhost:8000/docs"

docker-up-gpu: ## Start the stack with the GPU profile
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

docker-down: ## Stop the stack
	docker compose down -v

docker-logs: ## Tail container logs
	docker compose logs -f --tail=100

clean: ## Remove caches and build artefacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage \
	       $(FRONTEND_DIR)/dist build dist *.egg-info
	@echo "Cleaned"
