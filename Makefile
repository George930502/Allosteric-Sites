.PHONY: sync fetch-structures check-structures lint hygiene verify-manifests test test-unit demo-eval check-ci merge-curation check-all

sync:
	uv sync --dev

fetch-structures:
	uv run python scripts/fetch_structures.py

check-structures:
	uv run python scripts/fetch_structures.py --check-only

lint:
	uv run ruff check .

hygiene:
	uv run python scripts/repo_hygiene_check.py

verify-manifests:
	uv run evalpipe verify-manifests

test:
	uv run pytest -v

test-unit:
	uv run pytest -v tests/litpipe tests/allostery

demo-eval:
	mkdir -p outputs/demo
	uv run evalpipe evaluate --solver evalpipe.sanity_solvers:RandomNoiseSolver --tier tier1_dev --mode fast --output outputs/demo/random_noise.json
	uv run evalpipe evaluate --solver evalpipe.sanity_solvers:NaiveProximitySolver --tier tier1_dev --mode fast --output outputs/demo/naive_proximity.json
	uv run evalpipe compare --baseline outputs/demo/random_noise.json outputs/demo/naive_proximity.json --out-md outputs/demo/leaderboard.md

check-ci: lint verify-manifests hygiene
	uv run pytest -v -m "not requires_structures" tests submissions

merge-curation:
	uv run python scripts/litpipe_merge_curation.py

check-all: lint hygiene check-structures verify-manifests merge-curation test
