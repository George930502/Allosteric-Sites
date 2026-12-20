# Contributing to Allosteric Sites

Thank you for contributing! **Allosteric Sites** (`v0.8.0`) serves both as a **plug-and-play blind evaluation platform (`src/evalpipe/`, `evalpipe 0.6.0` / `Protocol v3.5`)** for external collaborators and as a **collaborative 5-paradigm research workspace (`src/allostery/`, `experiments/`, `docs/`)** for advancing allosteric site discovery.

---

## Quick Setup & Local CI Check

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/):

```bash
make sync               # Install pinned core & dev dependencies
make fetch-structures   # Download required mmCIF & AlphaFold structures (gitignored)
make demo-eval          # Run sanity controls + SE(3) invariance check on tier1_dev
make check-ci           # Run the exact GitHub Actions CI gate locally
```

- **Quantum circuit development:** Run `uv sync --dev --extra quantum` to install optional `qiskit` and `qiskit-aer` dependencies and execute live circuit equivalence checks (`uv run pytest -v tests/allostery/test_quantum_quantum_walks.py`). GitHub Actions runs both a Python `3.11` / `3.13` matrix and a dedicated `quantum-circuit-tests` job on every push and PR.
- **New solver quickstart:** See **[submissions/README.md](submissions/README.md)** for the 3-step `evalpipe init-solver` workflow, full `evalpipe` CLI reference, and cross-environment JSON exchange.

---

## Contribution Workflows

### A. External / Collaborator Method Submissions (`submissions/`)
1. **Branch from `main`** with a semantic branch name (e.g., `feat/my-allosteric-solver`).
2. **Scaffold & develop inside `submissions/<your_method>/`** via `uv run evalpipe init-solver <your_method> --track A|B|C`. Write structure-free unit tests in `submissions/<your_method>/test_solver.py` using public `evalpipe.testing` (matching [submissions/_template/test_solver.py](submissions/_template/test_solver.py)), and keep bulky raw runs in gitignored `outputs/`.
3. **Evaluate & verify invariance:** Run `evalpipe evaluate --verify-invariance` (or `scripts/run_benchmarks.py --external-solver submissions/<your_method>/solver.py:ClassName`), pass `make check-ci`, and open a PR using [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).

### B. Ongoing Team Research & Stage 2+ Exploration (`experiments/research/`, `src/allostery/`, `docs/`)
1. **Exploratory proposals & sweeps (`experiments/research/`):** Commit in-flight Stage 2+ experiment designs, hypothesis pre-registrations, and coarsening/hyperparameter sweep analyses under `experiments/research/` (see [experiments/research/README.md](experiments/research/README.md)). Each note must carry a lifecycle status header (`Status: ACTIVE_PROPOSAL | WIP | GRADUATED | FALSIFIED`), use a permanent semantic filename, and stay `<= 250 KiB (256,000 bytes)`.
2. **Promote validated solvers into `src/allostery/`:** Move graduated methods into the matching paradigm package (`classical/`, `ml/`, `dl/`, `hybrid/`, `quantum/`), register in `src/allostery/registry.py`, and add a 1-to-1 mirrored unit test under `tests/allostery/`.
3. **Update SSOT ledgers:** Distill verified full runs (`outputs/runs/<paradigm>/`) via `scripts/run_benchmarks.py` into schema `v4.0.0` compact JSONs (`<= 250 KiB = 256,000 bytes` each) in `experiments/results/`, update the single living paradigm report in `experiments/benchmarks/` and [experiments/README.md](experiments/README.md), and record any falsified hypotheses or post-mortems permanently in [experiments/negative_results.md](experiments/negative_results.md).
4. **Never mix solver PRs with harness or manifest edits:** Changes to `src/evalpipe/` or `data/benchmarks/*.json` require a dedicated infrastructure PR, and major architectural changes should include a concise ADR in [docs/adr/](docs/adr/README.md).
5. **Respect SSOT boundaries:** Keep volatile benchmark numbers strictly in `experiments/` (never copy raw leaderboards into `docs/theory/`), and link to [src/evalpipe/contract.py](src/evalpipe/contract.py) and [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) instead of duplicating enum lists.

---

## Core Engineering & Scientific Standards

### 1. Semantic Naming, Private-API Isolation & 1-to-1 Test Mirroring
- **Permanent Scientific Names & Zero Process Scars:** Name modules, scripts, tests, and docs by permanent biophysical/methodological domain (e.g., `graph_diffusion.py`, `foundation_models.py`, `quantum_walks.py`). Never use temporal, version, or process stems (`_v\d+`, `expansion`, `hardening`, `audit`, `draft`, `final`, `tmp`, `backup`, `stage\d+_`) or opaque internal ticket IDs in evergreen files. Record history in Git, [docs/adr/](docs/adr/README.md), and [CHANGELOG.md](CHANGELOG.md).
- **AST One-Way & Private-API Isolation:** `src/evalpipe/` never imports `allostery` or `submissions`; `src/*` never imports `scripts/` or `tests/`; `scripts/` and `submissions/` never import private `evalpipe._*` or `allostery._*` modules or single-underscore symbols (use public `evalpipe.testing`, `evalpipe.runner`, and `allostery.registry` accessors).
- **Strict 1-to-1 Test Mirroring (Enforced by CI):**
  - `src/evalpipe/<mod>.py` ↔ `tests/evalpipe/test_<mod>.py` (`21` modules, leading `_` stripped)
  - `src/allostery/<mod>.py` & `src/allostery/<paradigm>/<mod>.py` ↔ `tests/allostery/test_[<paradigm>_]<mod>.py` (`16` modules)
  - `scripts/<script>.py` ↔ `tests/scripts/test_<script>.py` (`6` modules)
  - `submissions/<method>/solver.py` ↔ `submissions/<method>/test_solver.py` (aligned with `evalpipe init-solver`)
- **Structure-Free Unit Tests:** Keep default unit tests structure-free so `make check-ci` runs offline without mmCIF downloads; mark structure-dependent tests with `@pytest.mark.requires_structures`.

### 2. Day-1 Fidelity Gate & Holdout Anti-Peeking
Before claiming any benchmark result for a new or ported method:
1. **Upstream Verification:** Cross-check equations, signs, graph weights, and default parameters directly against the primary paper and/or reference implementation.
2. **Invariance Proof:** Verify `SE(3)` rigid-body and residue-order permutation invariance (`strict_deterministic <= 1e-6`, or `hardware_two_stage` at `shots >= 1000` for stochastic quantum modes) on both `residue_scores` and optional `connectivity_matrix` across monomers and oligomers (`evalpipe evaluate --verify-invariance`), disclosing `uses_se3_canonicalization` and `raw_native_se3_drift`.
3. **Contract Honesty & Zero-Leakage Co-Reporting:** Respect `structure.resolution_tier` (`R1`/`R2`/`R3`) and `structure.b_factor_valid`, declare honest `SolverMetadata` fields per [src/evalpipe/contract.py](src/evalpipe/contract.py) and [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) (including elementary 2q gate accounting with `opaque_multi_qubit_unitary=False` for quantum solvers), never drop failed targets, and co-report Full `tier1_dev` alongside `L2/L3`-clean and `Strict-L0` subsets for every solver with `uses_external_ml=True`.
4. **Holdout Sanctity:** Never modify `data/benchmarks/*.json` (`make verify-manifests` must pass `5/5 OK`), and never read, inspect, or tune on `tier2_holdout` (`n = 26`) or `tier3_challenge` (`n = 7`). Develop exclusively on `tier1_dev` (`n = 27`), `aux_rigid_negatives` (`n = 11`), and `aux_kinase_allostery` (`n = 18`).

### 3. Native Linux External Toolchains & Clean Subprocesses
- **Native Linux (`uv + micromamba`, zero Docker required):** Install optional external biophysical binaries and learned checkpoints into gitignored `.tools/` (overridable via `ALLOSTERY_TOOLS_DIR`, using isolated `micromamba` environments under `.tools/envs/<solver>/`). See [ADR-0004](docs/adr/0004-native-linux-compute-and-zero-md-inference.md) and [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).
- **Zero-Pollution Subprocesses:** External solver wrappers MUST run inside `tempfile.TemporaryDirectory()` with `cwd=tmpdir` so scratch files never pollute the repository working tree, and offline tests must skip cleanly when optional `.tools/` binaries are absent.

### 4. Automated 10-Factor Policy-as-Code (`make check-ci`)
Every PR must pass `make check-ci`, running `ruff check`, `ruff format --check`, `evalpipe verify-manifests`, `scripts/repo_hygiene_check.py` (enforcing AST isolation, Git tracking boundaries, `<= 250 KiB = 256,000 bytes` caps under `experiments/`, portable repo-relative links, cross-file version sync, schema `v4.0.0` JSON provenance, MD-vs-JSON numeric SSOT parity, canonical BibTeX DOI traceability, zero process scars, and 1-to-1 test mirroring), and offline `pytest`.

---

## Local Verification Commands (`Makefile`)

| Command | Purpose |
| :--- | :--- |
| `make help` | List all available `Makefile` targets |
| `make sync` | Install / sync core and dev dependencies via `uv sync --dev` |
| `make fetch-structures` | Idempotently download required `v1.3` mmCIF & AlphaFold files (gitignored) |
| `make check-structures` | Verify all required `v1.3` structure & AlphaFold files are present locally |
| `make prune-structures` | Remove unreferenced legacy structure files (`--prune --dry-run` to preview) |
| `make lint` | Run `uv run ruff check src tests scripts submissions` |
| `make format` | Format code with `uv run ruff format src tests scripts submissions` |
| `make format-check` | Verify formatting without modifying files (`ruff format --check`) |
| `make hygiene` | Run the 10-Factor Policy-as-Code gatekeeper (`scripts/repo_hygiene_check.py`) |
| `make verify-manifests` | Verify SHA-256 digests of all 5 locked `v1.3` manifests (`5/5 OK`) |
| `make test-unit` | Run offline structure-free pytest suite across `tests/` and `submissions/` |
| `make test` | Run full pytest suite including `@pytest.mark.requires_structures` |
| `make demo-eval` | Run built-in sanity-control evaluation, invariance check & comparison demo on `tier1_dev` |
| `make check-ci` | Exact mirror of GitHub Actions CI (`lint`, `format-check`, `verify-manifests`, `hygiene`, `test-unit`) |
| `make check-all` | Full local verification (`lint`, `format-check`, `hygiene`, `check-structures`, `verify-manifests`, `test`) |

---

## Key Documentation

- [submissions/README.md](submissions/README.md) — 3-step solver quickstart, `evalpipe` CLI reference, and Track A/B/C contract.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Package layout, AST isolation, 10-Factor Policy-as-Code rules, and Git boundaries.
- [docs/adr/README.md](docs/adr/README.md) — Architecture Decision Records (`ADR-0001`–`ADR-0005`).
- [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) — Locked `evalpipe 0.6.0` (`Protocol v3.5`) specification.
- [experiments/README.md](experiments/README.md) & [experiments/research/README.md](experiments/research/README.md) — Certified `v1.3` ceilings and Stage 2+ exploratory workspace.
