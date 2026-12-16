# Contributing to Allosteric Sites

Thank you for contributing! This repository (`v0.7.0`) serves both as a **plug-and-play blind evaluation platform (`src/evalpipe/`, `evalpipe 0.5.1` / `Protocol v3.4`)** for external collaborators and as our **living collaborative research workspace (`src/allostery/`, `experiments/`, `docs/`)** for advancing allosteric site discovery.

---

## Quick Setup & PR Checklist

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/):

```bash
make sync               # Install pinned dev dependencies
make fetch-structures   # Download 170 required mmCIF & AlphaFold structures (gitignored)
make demo-eval          # Verify end-to-end evaluation & comparison on tier1_dev
make check-ci           # Run the exact GitHub Actions CI gate before opening a PR
```

For the full solver scaffolding, evaluation, comparison, and cross-environment JSON export workflow (`evalpipe init-solver`, `evaluate`, `compare`, `export-inputs`, `evaluate-predictions`), see **[submissions/README.md](submissions/README.md)**. Once `make check-ci` passes cleanly, open a Pull Request using [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).

---

## Two Contribution Workflows

### A. External / Collaborator Method Submissions (`submissions/`)
1. **Branch from `main`** with a semantic branch name (e.g., `feat/my-allosteric-solver`).
2. **Scaffold & develop inside `submissions/<your_method>/`** via `uv run evalpipe init-solver <your_method> --track A|B`, keeping raw runs in gitignored `outputs/`.
3. **Verify Day-1 fidelity & invariance** (`--verify-invariance`), run `make check-ci`, and open a PR with your `tier1_dev` comparison summary.

### B. Ongoing Team Research Progress (`src/allostery/`, `experiments/`, `docs/`)
1. **Promote validated solvers** from `submissions/` into the matching permanent paradigm package under `src/allostery/` (`classical/`, `ml/`, `dl/`, `hybrid/`, or Stage 2+ packages such as `quantum/` once implemented), register in `src/allostery/registry.py`, and add a 1-to-1 mirrored unit test under `tests/allostery/`.
2. **Update the Single-Source-of-Truth research ledgers:** distill verified full runs (`outputs/runs/<paradigm>/`) via `scripts/run_benchmarks.py` into compact `<= 250 KB` summary JSONs in `experiments/results/`, update the living report in `experiments/benchmarks/` and headline table in [experiments/README.md](experiments/README.md), and log any falsified hypotheses or post-mortems permanently in [experiments/negative_results.md](experiments/negative_results.md).
3. **Never mix solver PRs with harness edits.** Changes to `src/evalpipe/` or `data/benchmarks/*.json` require a dedicated infrastructure PR with full `make check-ci` and `make check-all` passing.
4. **Keep `docs/` synchronized** without duplicating volatile benchmark score tables outside `experiments/`.

---

## Core Engineering & Scientific Standards

### 1. Semantic Naming & CI-Enforced 1-to-1 Test Mirroring
- **Permanent Scientific Names Only:** Name modules, scripts, tests, and benchmark reports by permanent biophysical/methodological domain (e.g., `graph_diffusion.py`, `pocket_descriptors.py`, `geometric_gnn.py`, `classical_hybrid.py`, `hybrid_methods.md`). Never use temporal, version, or lifecycle stems (`_v\d+`, `temp_`, `new_`, `final_`, `expansion`, `hardening`, `audit`, `draft`, `stage\d+_`). Track history in Git and [CHANGELOG.md](CHANGELOG.md).
- **Strict 1-to-1 Test Mirroring (Enforced by `scripts/repo_hygiene_check.py`):**
  - `src/evalpipe/<mod>.py` <-> `tests/evalpipe/test_<mod>.py`
  - `src/allostery/<mod>.py` <-> `tests/allostery/test_<mod>.py` (leading `_` stripped for private shared modules)
  - `src/allostery/<paradigm>/<mod>.py` <-> `tests/allostery/test_<paradigm>_<mod>.py`
  - `scripts/<script>.py` <-> `tests/scripts/test_<script>.py`
  - `submissions/<method>/solver.py` <-> `submissions/<method>/test_solver.py` (aligned with `evalpipe init-solver`)
- **Fast CI Compatibility:** Keep unit tests structure-free by default so `make check-ci` runs without downloaded mmCIF files. Mark structure-dependent tests with `@pytest.mark.requires_structures`.

### 2. Day-1 Fidelity Gate (Mandatory for Literature & Physics Solvers)
Before claiming any benchmark result for a published or first-principles method:
1. **Upstream Verification:** Cross-check equations, signs, graph weights, and defaults directly against the primary paper and/or upstream reference code.
2. **Invariance Proof:** Verify `SE(3)` rigid-body and residue-order permutation invariance (`max |delta| <= 1e-6`) on both monomeric and multi-chain oligomeric structures (`evalpipe evaluate --verify-invariance`).
3. **Physics Guardrails, 4-Paradigm Taxonomy & ML Leakage Co-Reporting:** Respect `structure.resolution_tier` (`R1`/`R2`/`R3`), declare explicit `r3_policy`, `taxonomy_group` (`classical`, `traditional_ml`, `deep_learning`, `hybrid` with `hybrid_subtype` in `H-CC`/`H-CM`/`H-CD`/`H-MD`, `quantum_propagator`, `coarse_grained`, `hardware_nisq`), and `liveness_mode` (`"cpu_progress"` default or `"wall_clock"` for remote QPU queues), and check `structure.b_factor_valid` before consuming B-factors. Never silently drop failed targets (failures score `PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@Top-5 = 0.0`). For solvers with `uses_external_ml = True`, declare `training_source` & `leakage_clean_targets` and co-report Full `tier1_dev` alongside Zero-Leakage (`L2/L3` & `Strict-L0`) subsets side by side.

### 3. Single-Living-Document Rule & Compact Ledgers
- **One Living Report per Paradigm:** Maintain one authoritative report per paradigm under `experiments/benchmarks/` ([classical_physics.md](experiments/benchmarks/classical_physics.md), [traditional_ml.md](experiments/benchmarks/traditional_ml.md), [deep_learning.md](experiments/benchmarks/deep_learning.md), [hybrid_methods.md](experiments/benchmarks/hybrid_methods.md)) plus the executive hub [experiments/README.md](experiments/README.md).
- **Compact Machine-Verifiable JSONs (`<= 250 KB`):** Store full raw `evalpipe` runs in gitignored `outputs/runs/<paradigm>/`. Commit only distilled summary JSONs (`<= 250 KB` each) under `experiments/results/`.
- **Permanent Negative Results:** Record falsified hypotheses, scaling walls, and fidelity post-mortems permanently in [experiments/negative_results.md](experiments/negative_results.md).

### 4. Benchmark Freeze & Holdout Anti-Peeking Discipline
- **Never modify `data/benchmarks/*.json`** in a solver PR (`make verify-manifests` must remain `4/4 OK`).
- Develop and tune **exclusively** on `tier1_dev` (`n = 25`), and use `aux_rigid_negatives` (`n = 14`, `evalpipe specificity`) strictly for inter-protein specificity calibration.
- **Never** read, inspect, or tune on `tier2_holdout` (`n = 25`) or `tier3_challenge` (`n = 7`). `tier2_holdout` is strictly **one-shot** (`--confirm-one-shot-holdout`).

### 5. Automated Repository Hygiene (`make check-ci`)
Every PR must pass `make check-ci`, which enforces AST one-way import isolation, Git tracking boundaries (see [ARCHITECTURE.md](ARCHITECTURE.md) §3), `<= 250 KB` caps under `experiments/`, portable repo-relative Markdown links, strict BibTeX compilation validity on [docs/references.bib](docs/references.bib), zero stale/leaked identifiers, and 1-to-1 test mirroring. External binaries must always execute inside `tempfile.TemporaryDirectory()` with `cwd=tmpdir`.

---

## Local Verification Commands

| Command | Purpose |
| :--- | :--- |
| `make help` | List all available `Makefile` targets |
| `make sync` | Sync Python dependencies and dev tools via `uv sync --dev` |
| `make lint` | Run `uv run ruff check src tests scripts submissions` |
| `make format` | Format code with `uv run ruff format src tests scripts submissions` |
| `make verify-manifests` | Verify SHA-256 digests of all 4 locked `v1.2` manifests (`4/4 OK`) |
| `make hygiene` | Run automated repository hygiene gatekeeper (`scripts/repo_hygiene_check.py`) |
| `make test-unit` | Run offline structure-free pytest suite across `tests/` and `submissions/` |
| `make test` | Run full pytest suite across `tests/` and `submissions/` (requires `make fetch-structures`) |
| `make demo-eval` | Run built-in sanity-control evaluation & comparison demo on `tier1_dev` |
| `make check-ci` | Exact mirror of GitHub Actions CI (`lint`, `verify-manifests`, `hygiene`, `test-unit`) |
| `make check-all` | Full local verification (`lint`, `hygiene`, `check-structures`, `verify-manifests`, `test`) |

---

## Key Documentation

- [submissions/README.md](submissions/README.md) — Dual-track sandbox guide, Python plug-in workflow, and cross-environment JSON workflow.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Package architecture, AST dependency graph, and Git tracking boundaries.
- [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) — Locked `evalpipe 0.5.1` (`Protocol v3.4`) specification and statistical superiority criteria.
- [experiments/README.md](experiments/README.md) — Live `v1.2` benchmark ceilings, paradigm roadmap, Stage 2+ extension contract, and negative-results ledger.
