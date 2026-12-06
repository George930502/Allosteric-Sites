# Allosteric Sites

[![CI](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml/badge.svg)](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Scientific-neutral benchmark, evaluation harness, and quantum-biophysical research framework for allosteric site discovery** (Cleveland Clinic Global Quantum + AI Challenge).

This repository serves two complementary goals:
1. **Shared Evaluation & Comparison Harness (`src/evalpipe/`):** A fixed, blind, scientific-neutral end-to-end pipeline so collaborators can plug in classical, ML, or quantum allosteric site discovery methods and compare them on identical footing—without editing preprocessing, projections, metrics, or holdout splits.
2. **Living Collaborative Research Workspace (`src/allostery/`, `experiments/`, `docs/`):** Our ongoing research home for first-principles biophysical analysis, classical and quantum method development, ablation notes, negative results, and reproducible benchmarks.

---

## 5-Minute Quickstart (Plug In Your Method)

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies and dev tools
uv sync --dev

# 2. Fetch local RCSB mmCIF & AlphaFold structures (gitignored; idempotent)
make fetch-structures

# 3. Run the built-in sanity baselines & generate a demo leaderboard on tier1_dev
make demo-eval

# 4. Scaffold your own solver under submissions/<your_method>/
uv run evalpipe init-solver my_method --track A   # or --track B for custom graph / ML

# 5. Implement solve() in submissions/my_method/solver.py, then evaluate on tier1_dev
uv run evalpipe evaluate \
  --solver submissions/my_method/solver.py:MyMethodSolver \
  --tier tier1_dev \
  --mode fast \
  --output outputs/my_method_tier1.json

# 6. Compare against a baseline (or any teammate's evaluation report)
uv run evalpipe compare \
  --baseline outputs/demo/random_noise.json \
  outputs/my_method_tier1.json \
  --out-md outputs/my_method_leaderboard.md

# 7. Run the full CI verification suite locally before opening a PR
make check-ci
```

> **Using GPU, Google Colab, AWS Braket, or non-Python tools?** Export ground-truth-free JSON inputs with `evalpipe export-inputs` and score your predictions identically with `evalpipe evaluate-predictions`. See [submissions/README.md](submissions/README.md) for details.

---

## Benchmark & Evaluation Overview

To prevent data leakage, size/prevalence bias, and apples-to-oranges comparisons, `evalpipe` locks **structure cleaning, resolution guardrails (`R1`/`R2`/`R3`), spatial projection, controls, and statistical testing**, leaving only the method layer flexible:

| Tier | Manifest | Targets | Strata | Role & Access Policy |
| :--- | :--- | :---: | :--- | :--- |
| **Tier 1** | `data/benchmarks/tier1_dev.json` | **19** | 14 preformed, 5 cryptic | Default development & tuning tier |
| **Tier 2A** | `data/benchmarks/tier2a_checkpoint.json` | **11** | 7 preformed, 4 cryptic | Periodic OOD checkpoint (`--unlock-tier2a`; never for tuning) |
| **Tier 2B** | `data/benchmarks/tier2b_holdout.json` | **12** | 8 preformed, 4 cryptic | Sealed one-shot confirmatory holdout (`--confirm-one-shot-holdout`) |
| **Tier 3** | `data/benchmarks/tier3_challenge.json` | **7** | 4 official + 3 controls | Challenge stress-test panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) |

- **Zero Cross-Tier Leakage:** All 42 primary targets are verified allosteric sites (ASD / ASBench) with `0 / 863` cross-tier homology violations (`max_seq_id = 0.219 < 0.30`, `max_tm = 0.497 < 0.50`) and SHA-256 locked manifests (`evalpipe verify-manifests`).
- **Dual-Track Fairness:** **Track A** locks the canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`) for strict classical-vs-quantum parity; **Track B** allows custom graphs, 3D descriptors, or external ML priors through the identical `SolverOutput` and scoring pipeline.
- **Scientific-Neutral Endpoints:** Macro `PR-AUC`, prevalence-neutral `AUROC` co-gate with `log(prevalence)` OLS adjustment, `max-JI@Top-5`, `Top-K` hit rates, `EF@5%/10%`, distance-prioritized Control 2A + `±3.0 Å` distance-shell residue null, Nulls `N1`/`N2`/`N4`, and blocking 50/50 IPW stratum non-regression. Full mathematical specification: [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md).

---

## Research Progress & Roadmap

We track milestones, ablation logs, and falsified hypotheses in [experiments/README.md](experiments/README.md) and [experiments/negative_results.md](experiments/negative_results.md):

| Stage | Research Focus | Status | Key References |
| :--- | :--- | :---: | :--- |
| **Foundation** | Benchmark curation, first-principles allostery atlas, scientific-neutral `evalpipe` harness & dual-track team sandbox | **Done** | [evaluation_protocol.md](docs/protocol/evaluation_protocol.md) · [allostery_first_principles_atlas.md](docs/theory/allostery_first_principles_atlas.md) |
| **Stage 1** | Classical biophysical baselines (GNM/CTRW, ENM PRS, Kirchhoff resistance, bond-to-bond transfer) | **Next** | [quantum_biophysics_roadmap.md](docs/theory/quantum_biophysics_roadmap.md) |
| **Stage 2–3** | Quantum & coherent propagation formulations (`H_chem`, ENAQT-Thermo, vibrational coupling) | Planned | [literature_review_synthesis.md](docs/theory/literature_review_synthesis.md) |
| **Stage 4–5** | Graph coarsening (Schur/Kron, Galerkin) & NISQ / Early-FTQC hardware realism | Planned | [discovery_workflow.md](docs/protocol/discovery_workflow.md) |
| **Stage 6** | Hybrid priors, 3D interpretability, sealed holdout evaluation & challenge synthesis | Planned | [benchmark_design_sop.md](docs/protocol/benchmark_design_sop.md) |

---

## Repository Layout

```text
Allosteric-Sites/
├── src/
│   ├── evalpipe/          # Locked scientific-neutral evaluation & comparison harness
│   ├── allostery/         # Core validated discovery methods (classical, quantum, coarsening, hardware, hybrid)
│   └── litpipe/           # Standalone literature retrieval & curation utility
├── submissions/           # Plug-and-play collaborator & experimental solver sandbox
│   └── _template/         # Reference Track A/B solver + structure-free unit test
├── experiments/           # Committed research progress ledger (runs/, notes/, negative_results.md)
├── data/
│   ├── benchmarks/        # SHA-256 locked tier manifests & cross-tier leakage audit
│   └── structures/        # Precomputed biochemical profiles & tier1 allostery atlas
├── docs/                  # Scientific background, domain theory, protocol & references
├── scripts/               # Reproducible data/hygiene utilities (fetch_structures.py, repo_hygiene_check.py, ...)
├── curation_outputs/      # Canonical 129-paper curated corpus & 146-entry BibTeX bibliography
├── configs/               # Declarative literature search specifications (litpipe)
└── tests/                 # Unit & integration tests (structure-free CI suite + local structure-backed suite)
```

---

## Documentation

- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Collaborator onboarding, holdout discipline, hygiene rules, and PR checklist.
- **[submissions/README.md](submissions/README.md)** — Dual-track contract, Python plug-in workflow, and cross-environment JSON workflow.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Package boundaries, one-way dependency rules, and engineering design records.
- **[docs/README.md](docs/README.md)** — Complete index of scientific background, first-principles allostery theory, and evaluation protocol docs.
- **[data/DATA_MANIFEST.md](data/DATA_MANIFEST.md)** — Data provenance, SHA-256 hashes, and exact local reconstruction commands.
- **[experiments/README.md](experiments/README.md)** — Research progress tracker, experiment logs, and negative-results ledger.
