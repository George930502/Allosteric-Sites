# Contributing to Allosteric Sites

Thank you for contributing! This repository separates the **locked blind evaluation harness (`src/evalpipe/`)** from **researcher-contributed solvers (`submissions/` and `src/allostery/`)** so every collaborator can plug in a method and obtain an objective, reproducible comparison in minutes.

---

## 5-Minute Onboarding (After `git clone`)

Run these commands from the repository root:

```bash
# 1. Install Python dependencies and dev tools (requires Python 3.11+ and uv)
uv sync --dev

# 2. Fetch local mmCIF benchmark structures (gitignored; idempotent)
make fetch-structures

# 3. Run the 2-baseline demo evaluation & leaderboard on tier1_dev (~15-25s)
make demo-eval

# 4. Scaffold your own solver under submissions/<your_method>/
uv run evalpipe init-solver my_method --track A   # or --track B for custom graph / ML

# 5. Implement solve() in submissions/my_method/solver.py, then evaluate on tier1_dev
uv run evalpipe evaluate \
  --solver submissions/my_method/solver.py:MyMethodSolver \
  --tier tier1_dev \
  --mode fast \
  --output outputs/my_method_tier1.json

# 6. Compare your solver against the demo baseline (or any teammate's report)
uv run evalpipe compare \
  --baseline outputs/demo/random_noise.json \
  outputs/my_method_tier1.json \
  --out-md outputs/my_method_leaderboard.md

# 7. Run the exact GitHub Actions CI suite locally before opening a PR
make check-ci
```

Once `make check-ci` passes with zero errors, commit your files under `submissions/<your_method>/` and open a Pull Request using [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).

> **Using GPU, Google Colab, AWS Braket, or non-Python languages?** See the cross-environment JSON workflow (`evalpipe export-inputs` -> `evalpipe evaluate-predictions`) in [submissions/README.md](submissions/README.md).

---

## Repository Rules

### 1. Benchmark Freeze & Harness Isolation
- **Never modify `data/benchmarks/*.json`** in a solver PR. All 4 tier manifests are SHA-256 locked (`uv run evalpipe verify-manifests` must remain `4/4 OK`).
- **Never modify `src/evalpipe/`** in a solver PR. Changes to the evaluation harness require a separate, explicitly reviewed infrastructure PR with full `make check-ci` and `make test` passing.
- **One-Way Dependency Rule:** `submissions/` and `src/allostery/` may import from `evalpipe.contract` and `evalpipe.hygiene`, but `src/evalpipe/` **never** statically imports `allostery`, `litpipe`, or `submissions` (solvers are loaded dynamically via `importlib`).

### 2. Holdout Anti-Peeking Discipline
- Develop and tune **only** on `tier1_dev` (the default tier).
- **Never** tune hyperparameters, architectures, or post-processing on `tier2a_checkpoint`, `tier2b_holdout`, or `tier3_challenge`.
- `tier2b_holdout` is strictly **one-shot** (requires `--confirm-one-shot-holdout` and records git commit SHA, working-tree cleanliness, and solver SHA-256).

### 3. Automated Repository Hygiene
Every PR must pass `uv run python scripts/repo_hygiene_check.py` (included in `make check-ci`) with **0 violations**. It enforces five invariants:
1. **AST One-Way Import Isolation:** `src/evalpipe` never imports `allostery`, `litpipe`, or `submissions`; `src/litpipe` never imports `evalpipe` or `allostery`; `src/*` never imports `scripts` or `tests`.
2. **Git Tracking Boundary:** No tracked `.cif`, `.pdb`, `.sqlite`, `.db`, `.pdf`, `.env`, `docs_zh/`, `.internal/`, `data/corpus*/`, `data/cache/*`, `data/downloads/*`, or `outputs/*` artifacts.
3. **Portable Markdown Links:** All local links in `.md` files must be repo-relative and resolve to existing paths on disk (zero `file:///Users/...` or `file:///home/...` URIs).
4. **Zero Stale Paths or Removed Commands:** No broken legacy paths or removed CLI invocations.
5. **Canonical Curation JSON Integrity:** `curation_outputs/curated_literature_dataset.json` has zero duplicate `paper_id`s or DOIs and non-empty titles/pillars.

### 4. Scientific Integrity & Fairness Standards
- **Fixed Full Denominator:** Crashes or missing targets are scored as failures (`PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@Top-5 = 0.0`), never silently dropped.
- **Resolution-Aware Physics (`R1`/`R2`/`R3`) & `b_factor_valid`:** Solvers must respect `structure.resolution_tier` and check `structure.b_factor_valid` before consuming B-factor features.
- **Track Parity:** Track A (`uses_custom_graph=False`, `uses_external_ml=False`) and Track B (`uses_custom_graph=True` or `uses_external_ml=True`) are tracked explicitly; `evalpipe compare` flags cross-track comparisons and blocks parity superiority claims across tracks.
- **Deterministic & Structure-Free Unit Tests:** Every submitted solver should include a fast, structure-free pytest test verifying `isinstance(solver, AllostericSolver)`, finite `SolverOutput`, and seed determinism.

---

## Local Verification Commands

| Command | Purpose |
| :--- | :--- |
| `make check-ci` | Exact mirror of GitHub Actions CI (`lint`, `verify-manifests`, `hygiene`, structure-free `pytest`) |
| `make demo-eval` | Runs `RandomNoiseSolver` & `NaiveProximitySolver` on `tier1_dev` (`fast`) and builds `outputs/demo/leaderboard.md` |
| `make test` | Full pytest suite including structure-backed tests (requires `make fetch-structures`) |
| `make verify-manifests` | Verifies SHA-256 digests of all 4 locked benchmark manifests |
| `make hygiene` | Runs `scripts/repo_hygiene_check.py` |
| `make lint` | Runs `uv run ruff check .` |

---

## Key Documentation

- [submissions/README.md](submissions/README.md) — Dual-track sandbox guide, Python plug-in workflow, and cross-environment JSON workflow.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Package architecture, dependency graph, and design decisions.
- [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) — Locked evaluation protocol and statistical superiority criteria.
- [experiments/README.md](experiments/README.md) — Recording milestone runs, research notes, and negative results.
