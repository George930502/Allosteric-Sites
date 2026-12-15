# Contributing to Allosteric Sites

Thank you for contributing! This repository (`v0.6.0`) serves both as a **plug-and-play blind evaluation platform (`src/evalpipe/`, `evalpipe 0.5.0` / Protocol `v3.4`)** for external collaborators and as our **living collaborative research workspace (`src/allostery/`, `experiments/`, `docs/`)** for advancing allosteric site discovery.

---

## 5-Minute Onboarding (After `git clone`)

Run these commands from the repository root (requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)):

```bash
# 1. Install Python dependencies and dev tools
make sync

# 2. Fetch local mmCIF benchmark structures (gitignored; idempotent)
make fetch-structures

# 3. Run the 2-baseline demo evaluation & leaderboard on tier1_dev (~15-25s)
make demo-eval

# 4. Scaffold your own solver under submissions/<your_method>/
uv run evalpipe init-solver my_method --track A   # or --track B for custom graph / ML

# 5. Implement solve() in submissions/my_method/solver.py, then evaluate on v1.2 tier1_dev (n = 25)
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

Once `make check-ci` passes with zero errors, open a Pull Request using [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).

> **Using GPU, Google Colab, AWS Braket, or non-Python languages?** See the cross-environment JSON workflow (`evalpipe export-inputs` -> `evalpipe evaluate-predictions`) in [submissions/README.md](submissions/README.md).

---

## Two Contribution Workflows

### A. External / Collaborator Method Submissions (`submissions/`)
1. **Branch from `main`** with a semantic branch name (e.g., `feat/my-allosteric-solver`).
2. **Develop inside `submissions/<your_method>/`** using `evalpipe init-solver`, keeping raw evaluation runs in gitignored `outputs/`.
3. **Verify Day-1 fidelity & invariance** (`--verify-invariance`), run `make check-ci`, and open a PR with your `tier1_dev` comparison table.

### B. Ongoing Team Research Progress (`src/allostery/`, `experiments/`, `docs/`)
1. **Promote validated solvers** from `submissions/` into the appropriate permanent paradigm package under `src/allostery/` (`classical/`, `ml/`, `dl/`, `hybrid/`, or future Stage 2+ packages such as `quantum/` once implementation starts), with 1-to-1 mirrored structure-free unit tests under `tests/allostery/`.
2. **Update the Single-Source-of-Truth research ledgers:** distill verified full runs (`outputs/runs/<paradigm>/`) into compact `<= 250 KB` summary JSONs in `experiments/results/`, update the corresponding living report in `experiments/benchmarks/` and headline table in [experiments/README.md](experiments/README.md), and record any falsified hypotheses or post-mortems permanently in [experiments/negative_results.md](experiments/negative_results.md).
3. **Never mix solver PRs with harness edits.** Changes to `src/evalpipe/` or `data/benchmarks/*.json` require a dedicated infrastructure PR with full `make check-ci` and `make test` passing.
4. **Keep `docs/` synchronized** when adding major new theory, literature citations ([docs/references.bib](docs/references.bib)), or protocol updates—without duplicating volatile benchmark score tables outside `experiments/`.

---

## Core Engineering & Scientific Standards

### 1. Semantic Naming & 1-to-1 Test Mirroring
- **Permanent Scientific Names Only:** Name modules, scripts, tests, and benchmark reports by permanent biophysical/methodological domain (e.g., `graph_diffusion.py`, `pocket_descriptors.py`, `geometric_gnn.py`, `classical_hybrid.py`, `learned_hybrid.py`, `hybrid_methods.md`). Never use temporal, version, or lifecycle stems (`_v\d+`, `temp_`, `new_`, `final_`, `expansion`, `hardening`, `audit`, `draft`, `stage\d+_`). Track history in Git and [CHANGELOG.md](CHANGELOG.md).
- **1-to-1 Test Mirroring:** Every module under `src/` must have a matching test file under `tests/`:
  - `src/allostery/classical/<domain>.py` <-> `tests/allostery/test_classical_<domain>.py`
  - `src/allostery/ml/<domain>.py` <-> `tests/allostery/test_ml_<domain>.py`
  - `src/allostery/dl/<domain>.py` <-> `tests/allostery/test_dl_<domain>.py`
  - `src/allostery/hybrid/<domain>.py` <-> `tests/allostery/test_hybrid_<domain>.py`
  - `src/allostery/interface.py` <-> `tests/allostery/test_interface.py`
  - `submissions/<method>/solver.py` <-> `submissions/<method>/test_<method>.py`
- **Fast CI Compatibility:** Keep unit tests structure-free by default so `make check-ci` runs without downloaded mmCIF files. Mark tests requiring local structures with `@pytest.mark.requires_structures`.

### 2. Day-1 Fidelity Gate (Mandatory for Literature & Physics Solvers)
Before claiming any benchmark result for a published or first-principles method, verify fidelity on Day 1:
1. **Upstream Verification:** Cross-check equations, signs, graph weights, and default parameters directly against the primary paper and/or upstream reference implementation.
2. **Invariance Proof:** Verify `SE(3)` rigid-body invariance (rotation/translation) and residue-order permutation invariance (`max |delta| <= 1e-6`) on both monomeric and multi-chain oligomeric structures (`evalpipe evaluate --verify-invariance`).
3. **Physics Guardrails, Policy D2 Taxonomy & ML Leakage Co-Reporting:** Respect `structure.resolution_tier` (`R1`/`R2`/`R3`), declare explicit `r3_policy` (`native_ca`, `sequence_only`, `reconstructed_geometry`, or `unsupported`) and `taxonomy_group` (`classical`, `traditional_ml`, `deep_learning`, `hybrid` with `hybrid_subtype` in `H-CC`/`H-CM`/`H-CD`/`H-MD`, `quantum_propagator`, `coarse_grained`, `hardware_nisq`), and check `structure.b_factor_valid` before consuming B-factor features. Never silently drop failed, stalled, or ceiling-exceeded targets (CPU-progress watchdog: `300 s` stall / `7,200 s` compute ceiling; failures score `PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@Top-5 = 0.0`). For ML/DL/hybrid solvers (`uses_external_ml=True`), declare `training_source` & `leakage_clean_targets` and co-report Full `tier1_dev` alongside Zero-Leakage (`L2/L3` & `Strict-L0`, via `evalpipe compare --target-ids`) subsets side by side.

### 3. Single-Living-Document Rule & Compact Ledgers
- **One Living Report per Paradigm:** Maintain a single authoritative benchmark report under `experiments/benchmarks/<paradigm>.md` ([classical_physics.md](experiments/benchmarks/classical_physics.md), [traditional_ml.md](experiments/benchmarks/traditional_ml.md), [deep_learning.md](experiments/benchmarks/deep_learning.md), [hybrid_methods.md](experiments/benchmarks/hybrid_methods.md)) plus the executive hub [experiments/README.md](experiments/README.md) rather than spawning dated or incremental note files.
- **Compact Machine-Verifiable JSONs (`<= 250 KB`):** Store full raw `evalpipe` JSON outputs in gitignored `outputs/runs/<paradigm>/`. Commit only distilled, machine-verifiable summary JSONs (`<= 250 KB` each) under `experiments/results/`, and cross-check every reported table number against those JSONs.
- **Permanent Negative Results:** Never delete or hide falsified hypotheses, dead ends, or fidelity bug lessons—record them permanently in [experiments/negative_results.md](experiments/negative_results.md).

### 4. Benchmark Freeze & Holdout Anti-Peeking Discipline
- **Never modify `data/benchmarks/*.json`** in a solver PR. All 4 locked `v1.2` tier manifests (`tier1_dev`, `tier2_holdout`, `tier3_challenge`, `aux_rigid_negatives`) are SHA-256 locked (`make verify-manifests` must remain `4/4 OK`).
- Develop and tune **only** on `tier1_dev` (`n = 25`, the default tier), and use `aux_rigid_negatives` (`n = 14`, `evalpipe specificity`) strictly for inter-protein specificity / false-alarm calibration.
- **Never** read, inspect, or tune hyperparameters, architectures, or post-processing on `tier2_holdout` (`n = 25`) or `tier3_challenge` (`n = 7`).
- `tier2_holdout` is strictly **one-shot** (requires `--confirm-one-shot-holdout` and records git commit SHA, working-tree cleanliness, and solver SHA-256).

### 5. Automated Repository Hygiene (`make check-ci`)
Every PR must pass `make check-ci`, which runs `ruff check .`, `evalpipe verify-manifests`, `scripts/repo_hygiene_check.py`, and structure-free `pytest`. Automated hygiene enforces:
1. **AST One-Way Import Isolation:** `src/evalpipe` never statically imports `allostery` or `submissions`; `src/*` never imports `scripts` or `tests`.
2. **Git Tracking Boundary:** No tracked `.cif`, `.pdb`, `.sqlite`, `.db`, `.pdf`, `.env`, `.tools/`, `.local/`, `AGENTS.md`, `.agents/`, `src/*/AGENTS.md`, `.internal/`, `docs_zh/`, `data/corpus*/`, `data/cache/*`, `data/downloads/*`, or `outputs/*` artifacts.
3. **Compact JSON Cap:** Committed result JSONs under `experiments/results/` stay strictly `<= 250 KB`.
4. **Portable Markdown Links:** All local links in `.md` files must be repo-relative and resolve to existing paths on disk (zero absolute local filesystem URIs).
5. **Zero Stale Paths or Retired Identifiers:** No broken legacy paths, removed modules, or superseded protocol/report identifiers.

---

## Local Verification Commands

| Command | Purpose |
| :--- | :--- |
| `make sync` | Sync Python dependencies and dev tools via `uv sync --dev` |
| `make check-ci` | Exact mirror of GitHub Actions CI (`lint`, `verify-manifests`, `hygiene`, structure-free `pytest`) |
| `make demo-eval` | Runs `RandomNoiseSolver` & `NaiveProximitySolver` on `tier1_dev` (`fast`) and builds `outputs/demo/leaderboard.md` |
| `make test` | Full pytest suite including structure-backed tests (requires `make fetch-structures`) |
| `make test-unit` | Fast unit tests for `tests/evalpipe` and `tests/allostery` |
| `make verify-manifests` | Verifies SHA-256 digests of all 4 locked `v1.2` benchmark manifests (`4/4 OK`) |
| `make hygiene` | Runs `scripts/repo_hygiene_check.py` |
| `make lint` | Runs `uv run ruff check .` |
| `make check-all` | Full local verification (`lint`, `hygiene`, `check-structures`, `verify-manifests`, `test`) |

---

## Key Documentation

- [submissions/README.md](submissions/README.md) — Dual-track sandbox guide, Python plug-in workflow, and cross-environment JSON workflow.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Package architecture, AST dependency graph, and `.tools/` / local workspace boundaries.
- [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) — Locked `evalpipe 0.5.0` (Protocol `v3.4`) specification and statistical superiority criteria.
- [experiments/README.md](experiments/README.md) — Live `v1.2` benchmark ceilings, paradigm roadmap, Stage 2+ extension contract, and negative-results ledger.
