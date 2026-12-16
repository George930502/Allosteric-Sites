.PHONY: help sync fetch-structures check-structures lint format hygiene verify-manifests test test-unit demo-eval check-ci check-all

help:
	@echo "Available targets:"
	@echo "  sync              Install / sync dev dependencies with uv"
	@echo "  fetch-structures  Idempotently download required mmCIF & AlphaFold structures"
	@echo "  check-structures  Verify all 170 required structure files are present"
	@echo "  lint              Run ruff lint checks"
	@echo "  format            Format code with ruff format"
	@echo "  hygiene           Run automated repository hygiene gatekeeper"
	@echo "  verify-manifests  Verify locked benchmark manifest SHA-256 digests"
	@echo "  test              Run full pytest suite across tests/ and submissions/"
	@echo "  test-unit         Run offline structure-free pytest suite across tests/ and submissions/"
	@echo "  demo-eval         Run fast sanity-control evaluation & comparison demo"
	@echo "  check-ci          Fast offline CI gate (lint + manifests + hygiene + test-unit)"
	@echo "  check-all         Full local verification gate including structure-dependent tests"

sync:
	uv sync --dev

fetch-structures:
	uv run python scripts/fetch_structures.py

check-structures:
	uv run python scripts/fetch_structures.py --check-only

lint:
	uv run ruff check src tests scripts submissions

format:
	uv run ruff format src tests scripts submissions

hygiene:
	uv run python scripts/repo_hygiene_check.py

verify-manifests:
	uv run evalpipe verify-manifests

test:
	uv run pytest -v tests submissions

test-unit:
	uv run pytest -v -m "not requires_structures" tests submissions

demo-eval:
	mkdir -p outputs/demo
	uv run evalpipe evaluate --solver evalpipe.sanity_solvers:RandomNoiseSolver --tier tier1_dev --mode fast --output outputs/demo/random_noise.json
	uv run evalpipe evaluate --solver evalpipe.sanity_solvers:NaiveProximitySolver --tier tier1_dev --mode fast --output outputs/demo/naive_proximity.json
	uv run evalpipe compare --baseline outputs/demo/random_noise.json outputs/demo/naive_proximity.json --out-md outputs/demo/leaderboard.md

check-ci: lint verify-manifests hygiene test-unit

check-all: lint hygiene check-structures verify-manifests test
