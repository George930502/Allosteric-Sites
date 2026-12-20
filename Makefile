.PHONY: help sync fetch-structures check-structures prune-structures lint format format-check hygiene verify-manifests test test-unit demo-eval check-ci check-all

help:
	@echo "Available targets:"
	@echo "  sync              Install / sync dev dependencies with uv"
	@echo "  fetch-structures  Idempotently download required mmCIF & AlphaFold structures"
	@echo "  check-structures  Verify all required v1.3 structure & AlphaFold files are present"
	@echo "  prune-structures  Remove unreferenced orphaned structure files from data/benchmarks/structures/"
	@echo "  lint              Run ruff lint checks"
	@echo "  format            Format code with ruff format"
	@echo "  format-check      Verify ruff formatting without modifying files"
	@echo "  hygiene           Run automated repository hygiene gatekeeper"
	@echo "  verify-manifests  Verify locked v1.3 benchmark manifest SHA-256 digests (5/5)"
	@echo "  test              Run full pytest suite across tests/ and submissions/"
	@echo "  test-unit         Run offline structure-free pytest suite across tests/ and submissions/"
	@echo "  demo-eval         Run fast sanity-control evaluation & comparison demo (with invariance check)"
	@echo "  check-ci          Fast offline CI gate (lint + format-check + manifests + hygiene + test-unit)"
	@echo "  check-all         Full local verification gate including structure-dependent tests"

sync:
	uv sync --dev

fetch-structures:
	uv run python scripts/fetch_structures.py

check-structures:
	uv run python scripts/fetch_structures.py --check-only

prune-structures:
	uv run python scripts/fetch_structures.py --prune

lint:
	uv run ruff check src tests scripts submissions

format:
	uv run ruff format src tests scripts submissions

format-check:
	uv run ruff format --check src tests scripts submissions

hygiene:
	uv run python scripts/repo_hygiene_check.py

verify-manifests:
	uv run evalpipe verify-manifests

test:
	uv run pytest -v -W error::RuntimeWarning tests submissions

test-unit:
	uv run pytest -v -m "not requires_structures" -W error::RuntimeWarning tests submissions

demo-eval:
	mkdir -p outputs/demo
	uv run evalpipe evaluate --solver evalpipe.sanity_solvers:RandomNoiseSolver --tier tier1_dev --mode fast --verify-invariance --output outputs/demo/random_noise.json
	uv run evalpipe evaluate --solver evalpipe.sanity_solvers:NaiveProximitySolver --tier tier1_dev --mode fast --verify-invariance --output outputs/demo/naive_proximity.json
	uv run evalpipe compare --baseline outputs/demo/random_noise.json outputs/demo/naive_proximity.json --out-md outputs/demo/leaderboard.md

check-ci: lint format-check verify-manifests hygiene test-unit

check-all: lint format-check hygiene check-structures verify-manifests test
