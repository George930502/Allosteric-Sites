# Allosteric Sites

[![CI](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml/badge.svg)](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml)
[![Version 0.4.0](https://img.shields.io/badge/version-0.4.0-informational.svg)](CHANGELOG.md)
[![EvalPipe Protocol v3.2](https://img.shields.io/badge/evalpipe-Protocol%20v3.2-blueviolet.svg)](docs/protocol/evaluation_protocol.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Allosteric Sites** serves a dual purpose for the Cleveland Clinic Global Quantum + AI Challenge:
1. **Scientific-Neutral Teammate Evaluation Platform (`src/evalpipe/`):** An immutable, AST-isolated, holdout-guarded evaluation harness (`evalpipe 0.3.0` / Protocol `v3.2`) enforcing identical structure cleaning, resolution guardrails (`R1`/`R2`/`R3`), size-invariant projection, controls, and statistical superiority gates across every submitted method.
2. **Collaborative Biophysical Research Repository (`src/allostery/`, `docs/`, `experiments/`):** A modular discovery library (`classical/`, `ml/`, `dl/`, `hybrid/`, `quantum/`, `coarsening/`, `hardware/`, `interpret/`), 48-baseline `v1.0` benchmark ledger, and first-principles roadmap toward quantum-biophysical allosteric scanners.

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

# Evaluate on tier1_dev (v1.0, n = 25)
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

## Certified `v1.0` 4-Paradigm Benchmark Ceilings (`tier1_dev`, `n = 25`)

All **48** Stage 1 baselines (**30** Pure Classical, **3** Pure Traditional ML, **12** Pure Deep Learning, and **3** Quarantined Cross-Paradigm Reference solvers) are certified on the locked `v1.0` `tier1_dev` suite (`n = 25`, $N_{\text{eff}} = 25$) under **`evalpipe 0.3.0` / Protocol `v3.2`** (`beta = 0.5`, `JI >= 0.25`, distance-shell surface-patch Control 2A, tie-averaged AP, two-pass Holm–Bonferroni, uniform `900 s` timeout):

| Paradigm | Track | Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | Zero-Leakage / `R3` & Certified Verdict |
| :--- | :---: | :--- | :-: | :-: | :-: | :-: | :--- |
| **Pure Classical** *(Fixed-Graph)* | **A** | `essa_track_a` (`classical/elastic_networks`) | `0.0618` | `0.6270` | `0.0945` | `4.0%` | `25/25` zero-ML; `R3 = 0.0673` (`0%` fail); `0/11` `SUPERIOR` vs `random_noise` (`0.0382`) |
| **Pure Classical** *(Track B #1)* | **B** | `fpocket_volume` (`classical/cavity_geometry`) | `0.1203` | `0.6994` | `0.1562` | `36.0%` | `25/25` zero-ML; `R3 = 0.0000` (`100%` fail); Rigid-Neg FAR `0.0%`; `0/16` `SUPERIOR` |
| **Pure Classical** *(Cryptic/Mono #1)* | **B** | `pykvfinder` (`classical/cavity_geometry`) | `0.1100` | `0.6969` | `0.1413` | `28.0%` | `25/25` zero-ML; Cryptic `0.1167`, Mono `0.1683`; `R3 = 0.0000`; Rigid-Neg FAR `0.0%` |
| **Pure Traditional ML** *(#1 Full)* | **B** | `fpocket_drug_score` (`ml/pocket_descriptors`) | `0.1255` | `0.7026` | `0.1428` | `32.0%` | `UNDISCLOSED` split; `R3 = 0.0000`; `p2rank` `23/25` clean `0.1140` (FAR `7.1%`) |
| **Pure Deep Learning** *(#1 Full)* | **B** | `unisite_3d` (`dl/geometric_gnn`) | **`0.1886`** | `0.7252` | **`0.2204`** | **`52.0%`** | `7/25` clean `0.0733` (`+0.1601` infl.); `R3 = 0.0000`; `0/12` `SUPERIOR` vs `fpocket_volume` |
| **Pure Deep Learning** *(#1 ZL / R3)* | **B** | `seq2pocket_cbs` (`dl/plm_foundation`) | `0.1387` | `0.7270` | `0.1537` | `20.0%` | **`14/25` clean `0.1483`** (`-0.0219` infl.); **`R3 = 0.1387`** (`seq2pocket` AUROC **`0.7606`**) |
| **Quarantined Cross-Paradigm** | **B** | `deepallo` (`hybrid/cross_paradigm`) | `0.1763` | `0.7244` | `0.1769` | `36.0%` | `13/25` clean `0.1016` (`+0.1555` infl.); `R3 = 0.0000`; strictly quarantined |
| **Quantum Propagation** | **A / B** | *Next (`H_chem`, CTQW / ENAQT-Thermo)* | — | — | — | — | Stage 2–3 (`src/allostery/quantum/`) |

- **Living Reports (`v1.0`):** [classical_physics.md](experiments/benchmarks/classical_physics.md) · [traditional_ml.md](experiments/benchmarks/traditional_ml.md) · [deep_learning.md](experiments/benchmarks/deep_learning.md) · [cross_paradigm_reference.md](experiments/benchmarks/cross_paradigm_reference.md)
- **Machine-Verifiable Summaries (`< 250 KB`):** Classical ([summary](experiments/results/classical_tier1_summary.json) · [comparisons](experiments/results/classical_tier1_comparisons.json) · [ablations](experiments/results/classical_tier1_ablations.json)) | Traditional ML ([summary](experiments/results/traditional_ml_tier1_summary.json) · [comparisons](experiments/results/traditional_ml_tier1_comparisons.json) · [ablations](experiments/results/traditional_ml_tier1_ablations.json)) | Deep Learning ([summary](experiments/results/deep_learning_tier1_summary.json) · [comparisons](experiments/results/deep_learning_tier1_comparisons.json) · [ablations](experiments/results/deep_learning_tier1_ablations.json)) | Cross-Paradigm ([summary](experiments/results/cross_paradigm_tier1_summary.json) · [comparisons](experiments/results/cross_paradigm_tier1_comparisons.json) · [ablations](experiments/results/cross_paradigm_tier1_ablations.json)) | Rigid Negatives ([calibration](experiments/results/rigid_negatives_calibration.json))
- **Field Synthesis & Falsification Ledger:** [baseline_synthesis_and_open_problems.md](docs/theory/baseline_synthesis_and_open_problems.md) · [experiments/negative_results.md](experiments/negative_results.md) (`NR-000`–`NR-005`)

---

## Benchmark & Evaluation Overview

`evalpipe` locks **structure cleaning, resolution guardrails (`R1`/`R2`/`R3`), spatial projection, controls, and statistical testing**, leaving only the solver layer flexible:

| Tier | Manifest | Targets | Strata | Role & Access Policy |
| :--- | :--- | :---: | :--- | :--- |
| **Tier 1** | [tier1_dev.json](data/benchmarks/tier1_dev.json) | **25** | 18 preformed, 7 cryptic (`5` Cryo-EM) | Default development & tuning tier ($N_{\text{eff}} = 25$) |
| **Tier 2** | [tier2_holdout.json](data/benchmarks/tier2_holdout.json) | **24** | 18 preformed, 6 cryptic (`6` Cryo-EM) | Sealed one-shot confirmatory holdout (`--confirm-one-shot-holdout`) |
| **Tier 3** | [tier3_challenge.json](data/benchmarks/tier3_challenge.json) | **7** | 4 official + 3 controls | Challenge stress-test panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) |
| **Aux** | [aux_rigid_negatives.json](data/benchmarks/aux_rigid_negatives.json) | **14** | 14 rigid non-allosteric negatives | Inter-protein specificity & false-alarm calibration panel |

- **Zero Cross-Tier Leakage (`v1.0`):** All `49` primary targets are superfamily-unique verified allosteric sites ($N_{\text{eff}} = 49$; `0` organic cosolvents `<= 4.5 Å`, `0` flanking missing loops `<= 5.0 Å`, `22.4%` Cryo-EM) with `0 / 1,727` cross-tier homology violations (`max_seq_id = 0.2923 < 0.30`, `max_tm_score = 0.4592 < 0.50`, `0` CATH/Pfam/ECOD overlaps) and `4/4` SHA-256 locked manifests (`make verify-manifests`).
- **D4 4-Group & Dual-Track Fairness:** Strict separation of `classical`, `traditional_ml`, `deep_learning`, and quarantined `cross_paradigm` leaderboards; **Track A** locks the canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`) for strict representation parity; **Track B** permits custom graphs, 3D descriptors, or external ML priors through the identical `SolverOutput` and scoring pipeline.
- **Protocol `v3.2` (`evalpipe 0.3.0`) Endpoints:** Two-pass Holm–Bonferroni corrected tie-averaged `PR-AUC`, prevalence-neutral `AUROC` co-gate with `log(prevalence)` OLS adjustment, monotone-invariant Van der Waerden probit projection, `max-JI@Top-5`, `Top-K (JI >= 0.25)` hit rates, `DCA <= 4.0 Å` / `DCC <= 10.0 Å`, distance-shell (`±5 Å`) contiguous BFS surface-patch Control 2A null (`beta = 0.5`), Nulls `N1`–`N4`, and 50/50 IPW stratum non-regression. Full specification: [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md).

---

## Repository Layout

```text
Allosteric-Sites/
├── src/
│   ├── evalpipe/          # Locked scientific-neutral evaluation & comparison harness (evalpipe 0.3.0 / Protocol v3.2)
│   └── allostery/         # Core validated discovery library (classical/, ml/, dl/, hybrid/, quantum/, coarsening/, hardware/, interpret/)
├── submissions/           # Plug-and-play collaborator & experimental solver sandbox
│   └── _template/         # Reference Track A/B solver + structure-free unit test
├── data/
│   ├── benchmarks/        # SHA-256 locked v1.0 tier manifests & cross-tier leakage audit
│   └── structures/        # Precomputed biochemical profiles & tier1 allostery atlas (n = 25)
├── docs/                  # Scientific background, domain theory, protocol & canonical bibliography (references.bib)
├── experiments/           # Committed research ledger (4 living reports, results/ <250 KB JSONs, negative_results.md)
├── scripts/               # Reproducible data, benchmark-runner (run_classical_baselines.py, run_learned_baselines.py) & hygiene utilities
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
  version      = {0.4.0},
  year         = {2026},
  license      = {MIT},
  url          = {https://github.com/George930502/Allosteric-Sites}
}
```

All scientific literature citations referenced across the documentation and baseline implementations are maintained in [docs/references.bib](docs/references.bib).

---

## License

This project is released under the [MIT License](LICENSE).
