# Allosteric Sites

[![CI](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml/badge.svg)](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml)
[![Version 0.3.0](https://img.shields.io/badge/version-0.3.0-informational.svg)](CHANGELOG.md)
[![EvalPipe Protocol v3.1](https://img.shields.io/badge/evalpipe-Protocol%20v3.1-blueviolet.svg)](docs/protocol/evaluation_protocol.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Allosteric Sites** is a scientific-neutral benchmark, blind evaluation harness (`evalpipe`), and collaborative biophysical research framework for **allosteric site discovery** (Cleveland Clinic Global Quantum + AI Challenge). It enforces strict separation between an immutable, holdout-guarded evaluation pipeline (`src/evalpipe/`) and modular discovery methods (`src/allostery/` and `submissions/`), enabling reproducible apples-to-apples comparisons across classical physics, machine learning, and quantum-biophysical solvers under identical structure cleaning, resolution guardrails (`R1`/`R2`/`R3`), spatial projection, and statistical superiority gates.

---

## 5-Minute Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies and dev tools
make sync

# 2. Fetch local RCSB mmCIF & AlphaFold structures (gitignored; idempotent)
make fetch-structures

# 3. Run the built-in sanity baselines & generate a demo leaderboard on tier1_dev
make demo-eval

# 4. Run the full CI verification suite locally (lint, manifests, hygiene, structure-free pytest)
make check-ci
```

To plug in your own method in under 5 minutes:

```bash
# Scaffold a solver under submissions/<your_method>/
uv run evalpipe init-solver my_method --track A   # or --track B for custom graph / ML

# Evaluate on tier1_dev
uv run evalpipe evaluate \
  --solver submissions/my_method/solver.py:MyMethodSolver \
  --tier tier1_dev \
  --mode fast \
  --output outputs/my_method_tier1.json

# Compare against a baseline or teammate report
uv run evalpipe compare \
  --baseline outputs/demo/random_noise.json \
  outputs/my_method_tier1.json \
  --out-md outputs/my_method_leaderboard.md
```

> **Using GPU, Google Colab, AWS Braket, or non-Python tools?** Export ground-truth-free JSON inputs with `evalpipe export-inputs` and score your predictions identically with `evalpipe evaluate-predictions`. See [submissions/README.md](submissions/README.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Current Verified Benchmark Ceilings (`tier1_dev`)

All Stage 1 classical physics (`29` zero-ML solvers across `17` papers) and supervised ML/DL (`11` solvers across `M1`–`M4`: `8` core + `3` secondary) baselines have been certified under **`evalpipe` Protocol v3.1** (`HARNESS_VERSION = 0.2.0 / 0.2.1`, `beta = 0.5`, `JI >= 0.25`, surface-patch Control 2A null, tie-averaged AP, `40/40` `SE(3) + Permutation` invariant):

| Paradigm | Track | Best Solver | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | `N_eff=16` (`PR-AUC` / `AUROC`) | Certified Verdict |
| :--- | :---: | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| **Classical Physics** *(Fixed-Graph)* | **A** | `essa_track_a` (`elastic_networks`) | `0.1074` | `0.5949` | `0.0705` | `0.0%` | `0.1146 / 0.5763` | `0 / 11` `SUPERIOR` vs `random_noise` (`0.0466 / 0.5036`) |
| **Classical Physics** *(Cavity / Geo.)* | **B-Physics** | `pykvfinder` (`cavity_geometry`) | `0.1304` | `0.6104` | `0.1177` | `21.1%` | `0.1420 / 0.6327` | `0 / 15` `SUPERIOR` vs geometric `fpocket` (`0.1106 / 0.6090`) |
| **Classical Physics** *(Highest AUROC)* | **B-Physics** | `sbsmma` (`elastic_networks`) | `0.0791` | **`0.6717`** | `0.0790` | `0.0%` | `0.0836 / 0.6868` | Cα-native (`0%` `Tier R3` failure) |
| **ML / DL** *(Core #1 PR-AUC)* | **B-ML** | `grasp` (`geometric_dl`, `M2`) | `0.2064` | `0.6948` | `0.1020` | `15.8%` | `0.1964 / 0.6777` | `N_clean=9`: `0.2560 / 0.6813`; `0 / 11` `SUPERIOR` vs `pykvfinder`; `100%` `R3` fail |
| **ML / DL** *(Strictly Zero-Leakage)* | **B-ML** | `pocketminer` (`geometric_dl`, `M2`) | `0.0861` | `0.5924` | `0.0868` | `5.3%` | `0.0877 / 0.5952` | `19/19` clean (`0/0` overlap); trails `pykvfinder` & `essa_track_a` |
| **ML / DL** *(Secondary ASD-Trained)* | **B-ML** | `deepallo` (`plm_foundation`, `M3`) | **`0.2763`** | **`0.7113`** | **`0.2569`** | **`42.1%`** | **`0.2970 / 0.7437`** | `SUPERIOR` vs `fpocket` (Full only; `N_clean=6` `NOT_SUPERIOR`); `100%` `R3` fail |
| **Quantum Propagation** | **A / B** | *Next (`H_chem`, CTQW / ENAQT-Thermo)* | — | — | — | — | — | Planned (`src/allostery/quantum/`) |

- **Living Reports:** [experiments/benchmarks/classical_physics.md](experiments/benchmarks/classical_physics.md) · [experiments/benchmarks/ml_dl.md](experiments/benchmarks/ml_dl.md)
- **Machine-Verifiable Summaries (`< 250 KB`):** Classical ([summary](experiments/results/classical_tier1_summary.json) · [comparisons](experiments/results/classical_tier1_comparisons.json) · [ablations](experiments/results/classical_tier1_ablations.json)) | ML/DL ([summary](experiments/results/ml_tier1_summary.json) · [comparisons](experiments/results/ml_tier1_comparisons.json) · [ablations](experiments/results/ml_tier1_ablations.json))
- **Falsification & Negative-Results Ledger:** [experiments/negative_results.md](experiments/negative_results.md) (`NR-000`–`NR-004`)

---

## Benchmark & Evaluation Overview

`evalpipe` locks **structure cleaning, resolution guardrails (`R1`/`R2`/`R3`), spatial projection, controls, and statistical testing**, leaving only the solver layer flexible:

| Tier | Manifest | Targets | Strata | Role & Access Policy |
| :--- | :--- | :---: | :--- | :--- |
| **Tier 1** | [tier1_dev.json](data/benchmarks/tier1_dev.json) | **19** | 14 preformed, 5 cryptic | Default development & tuning tier |
| **Tier 2A** | [tier2a_checkpoint.json](data/benchmarks/tier2a_checkpoint.json) | **11** | 7 preformed, 4 cryptic | Periodic OOD checkpoint (`--unlock-tier2a`; never for tuning) |
| **Tier 2B** | [tier2b_holdout.json](data/benchmarks/tier2b_holdout.json) | **12** | 8 preformed, 4 cryptic | Sealed one-shot confirmatory holdout (`--confirm-one-shot-holdout`) |
| **Tier 3** | [tier3_challenge.json](data/benchmarks/tier3_challenge.json) | **7** | 4 official + 3 controls | Challenge stress-test panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) |

- **Zero Cross-Tier Leakage:** All 42 primary targets are verified allosteric sites (ASD / ASBench) with `0 / 863` cross-tier homology violations (`max_seq_id = 0.219 < 0.30`, `max_tm = 0.497 < 0.50`) and SHA-256 locked manifests (`make verify-manifests`).
- **Dual-Track Fairness:** **Track A** locks the canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`) for strict representation parity; **Track B** permits custom graphs, 3D descriptors, or external ML priors through the identical `SolverOutput` and scoring pipeline.
- **Protocol v3.1 Endpoints:** Tie-averaged macro `PR-AUC`, prevalence-neutral `AUROC` co-gate with `log(prevalence)` OLS adjustment, `max-JI@Top-5`, `Top-K (JI >= 0.25)` hit rates, `EF@5%/10%`, surface-patch Control 2A null (`beta = 0.5`), Nulls `N1`–`N4`, and 50/50 IPW stratum non-regression. Full specification: [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md).

---

## Repository Layout

```text
Allosteric-Sites/
├── src/
│   ├── evalpipe/          # Locked scientific-neutral evaluation & comparison harness (v0.2.1 / Protocol v3.1)
│   └── allostery/         # Core validated discovery library (classical/, ml/, quantum/, coarsening/, hardware/, hybrid/, interpret/)
├── submissions/           # Plug-and-play collaborator & experimental solver sandbox
│   └── _template/         # Reference Track A/B solver + structure-free unit test
├── data/
│   ├── benchmarks/        # SHA-256 locked tier manifests & cross-tier leakage audit
│   └── structures/        # Precomputed biochemical profiles & tier1 allostery atlas
├── docs/                  # Scientific background, domain theory, protocol & canonical bibliography (references.bib)
├── experiments/           # Committed research ledger (benchmarks/, results/ <250 KB JSONs, negative_results.md)
├── scripts/               # Reproducible data, benchmark-runner & hygiene utilities
└── tests/                 # 1-to-1 mirrored unit & integration suites (structure-free CI + local structure-backed)
```

---

## Team Solver Submission & Documentation

- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Team PR workflow, semantic naming, Day-1 fidelity gate, holdout discipline, and `make check-ci`.
- **[submissions/README.md](submissions/README.md)** — Dual-track contract, Python plug-in workflow, and cross-environment JSON workflow.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Package boundaries, AST one-way dependency isolation, `.tools/` & `.local/` boundaries, and design decisions.
- **[docs/README.md](docs/README.md)** — Index of scientific background, first-principles allostery theory, evaluation protocol, and bibliography ([docs/references.bib](docs/references.bib)).
- **[data/DATA_MANIFEST.md](data/DATA_MANIFEST.md)** — Data provenance, SHA-256 hashes, and exact local reconstruction commands.
- **[experiments/README.md](experiments/README.md)** — Live benchmark ceilings, paradigm roadmap, and negative-results ledger.
- **[CHANGELOG.md](CHANGELOG.md)** — Version history following Keep a Changelog 1.1.0.

---

## Citation

If you use this benchmark, evaluation harness, or biophysical analysis in your research, please cite this repository using [CITATION.cff](CITATION.cff) (or GitHub's **"Cite this repository"** button):

```bibtex
@software{chang2026allostericsites,
  author       = {Chang, Yi-Chun},
  title        = {{Allosteric Sites}: Scientific-Neutral Benchmark, Evaluation Harness, and Quantum-Biophysical Research Framework},
  version      = {0.3.0},
  year         = {2026},
  license      = {MIT},
  url          = {https://github.com/George930502/Allosteric-Sites}
}
```

All scientific literature citations referenced across the documentation and baseline implementations are maintained in [docs/references.bib](docs/references.bib).

---

## License

This project is released under the [MIT License](LICENSE).
