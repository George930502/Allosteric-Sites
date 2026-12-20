# Allosteric Sites

[![CI](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml/badge.svg)](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/George930502/Allosteric-Sites)](https://github.com/George930502/Allosteric-Sites/releases/tag/v1.0.0)
[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-informational.svg)](CHANGELOG.md)
[![EvalPipe 0.6.0 / Protocol v3.5](https://img.shields.io/badge/evalpipe-0.6.0%20%7C%20Protocol%20v3.5-blueviolet.svg)](docs/protocol/evaluation_protocol.md)
[![Dataset v1.3](https://img.shields.io/badge/dataset-v1.3%20(89%20targets)-teal.svg)](data/DATA_MANIFEST.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Allosteric Sites** (`v1.0.0`) is a scientific-neutral benchmark and blind evaluation platform (`evalpipe 0.6.0` / `Protocol v3.5`) for discovering allosteric binding sites from static apo protein structures across classical physics, traditional ML, deep learning, hybrid, and quantum paradigms. It pairs an immutable, holdout-guarded evaluation harness (`src/evalpipe/`) and plug-and-play collaborator sandbox (`submissions/`) with a modular 5-paradigm research library (`src/allostery/`) and reproducible discovery ledgers (`experiments/`, `docs/`).

---

## 5-Minute Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
make sync               # 1. Install pinned dependencies and dev tools
make fetch-structures   # 2. Fetch local RCSB mmCIF & AlphaFold structures (idempotent, gitignored)
make demo-eval          # 3. Run sanity controls with SE(3)+permutation invariance check on tier1_dev
make check-ci           # 4. Run the exact GitHub Actions CI gate locally
```

- **Benchmark your own solver:** Follow the 3-step quickstart in **[submissions/README.md](submissions/README.md)** (`evalpipe init-solver` → `solve()` → `evalpipe evaluate` / `compare`, or cross-environment JSON export for GPU/QPU/non-Python workflows).
- **Quantum circuit development:** Install optional Qiskit/Aer dependencies with `uv sync --dev --extra quantum`.

---

## 5-Paradigm Benchmark & Research Coverage (`v1.3`)

> **Single Source of Truth:** Complete numerical leaderboards, head-to-head statistical tests, Zero-Leakage (`L2/L3` & `Strict-L0`) breakdowns, `R1 → R2` / `R1 → R3` resolution ablations, `aux_rigid_negatives` specificity, and `aux_kinase_allostery` evaluations live exclusively in **[experiments/README.md](experiments/README.md)**, the five living paradigm reports below, and the schema `v4.0.0` ledgers under `experiments/results/` (including [cross_paradigm_tier1_champions.json](experiments/results/cross_paradigm_tier1_champions.json)).

All five mutually exclusive paradigms are evaluated through the identical zero-MD static-apo `evalpipe 0.6.0` (`Protocol v3.5`) contract. Under Protocol `v3.5` dual-scale Holm–Bonferroni testing on locked `v1.3` `tier1_dev`, no certified solver currently achieves statistical `SUPERIOR` against the Track B Pure Classical physics ceiling across Full, `L2/L3`-clean, or `Strict-L0` subsets, and no cross-paradigm champion pair reaches statistical `SUPERIOR`:

| Paradigm (MECE 5-Paradigm Taxonomy) | Methodological Scope | Active Benchmark Role & Qualitative Takeaway | Living Report (SSOT) |
| :--- | :--- | :--- | :--- |
| **Pure Classical Physics** (`classical`) | Zero-ML static-apo cavity geometry, graph diffusion, elastic networks, percolation/frustration, and CPU quantum-inspired walks (`src/allostery/classical/`) | Establishes the zero-ML Track A & Track B baseline ceilings (`pykvfinder` / `fpocket_volume` / `rin_betweenness`) and size-residualized specificity leader (`ghecom`); quarantined PAVA detrending ablations live in `ablation_registry` | [classical_physics.md](experiments/benchmarks/classical_physics.md) |
| **Pure Traditional ML** (`traditional_ml`) | Non-neural tabular pocket scorers (`fpocket_drug_score`, `p2rank`, `fpocket`; `uses_external_ml = True`, `src/allostery/ml/`) | Benchmarks lightweight descriptor ML with mandatory temporal/Zero-Leakage co-reporting and kinome transfer checks | [traditional_ml.md](experiments/benchmarks/traditional_ml.md) |
| **Pure Deep Learning** (`deep_learning`) | 3D voxel CNNs, geometric GNNs/transformers, and pLM/foundation probes (`grasp`, `unisite_3d`, `af2bind`, etc.; `src/allostery/dl/`) | Probes end-to-end neural ceilings, `L2/L3` & `Strict-L0` memorization gaps, backbone-only `Tier R3` resilience (`unisite_3d`), and kinome generalization | [deep_learning.md](experiments/benchmarks/deep_learning.md) |
| **Hybrid Methods** (`hybrid`, `H-CC`..`H-CMDQ`) | Multi-mechanism & multi-paradigm compositions across the 12-subtype lattice (`apop`, `deepallo`, `deeppocket`, `ifsite`, `allopred`, etc.; `src/allostery/hybrid/`) | Tests zero-ML physics–geometry fusion (`apop`, #1 zero-ML overall) alongside learned multi-stage hybrids (`deepallo`) and maps empty `H-*Q` white space | [hybrid_methods.md](experiments/benchmarks/hybrid_methods.md) |
| **Pure Quantum** (`quantum`) | Standalone quantum algorithms with explicit `HardwareTier`, `QuantumExecutionMode`, and elementary 1q/2q gate accounting (`ctqw_rin_mohtashim`; `src/allostery/quantum/`) | Establishes the peer-reviewed `5B_Early_FTQC` unitary CTQW floor with exact `R1 = R2 = R3` invariance, live Qiskit/Aer parity (`K <= 16`), and kinome transfer | [quantum.md](experiments/benchmarks/quantum.md) |

- **Executive Hub & Falsification Ledger:** [experiments/README.md](experiments/README.md) · [experiments/negative_results.md](experiments/negative_results.md)
- **Stage 2+ Active Research:** [experiments/research/README.md](experiments/research/README.md) · [quantum_solution_roadmap.md](experiments/research/quantum_solution_roadmap.md)

---

## Benchmark & Protocol Overview

- **Locked `v1.3` 5-Manifest Suite (`89` targets, `5/5` SHA-256 verified via `make verify-manifests`):** Develop strictly on `tier1_dev` (`n = 27`), calibrate false-alarm specificity on `aux_rigid_negatives` (`n = 11`), and evaluate auxiliary kinome generalization on `aux_kinase_allostery` (`n = 18`). Sealed `tier2_holdout` (`n = 26`) and `tier3_challenge` (`n = 7`) are strictly anti-peeking guarded. See [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md) and [docs/protocol/benchmark_design_sop.md](docs/protocol/benchmark_design_sop.md).
- **Protocol `v3.5` (`evalpipe 0.6.0`) Fairness Contract:** Enforces identical zero-MD static-apo inputs (`R1`/`R2`/`R3`), Track A/B/C representation parity, SE(3)+permutation invariance (`strict_deterministic` and `hardware_two_stage`), tie-averaged `PR-AUC` superiority with directional `AUROC` and prevalence-neutrality co-gates, co-primary `Z_spatial` and `H*_ann` specificity calibration, and mandatory Full + Zero-Leakage (`L2/L3` & `Strict-L0`) co-reporting for learned models. See [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) and [docs/adr/README.md](docs/adr/README.md).

---

## Repository Layout

```text
Allosteric-Sites/
├── src/
│   ├── evalpipe/          # Locked 21-module evaluation harness (evalpipe 0.6.0 / Protocol v3.5)
│   └── allostery/         # Modular 5-paradigm library (16 modules + solver_provenance_catalog.json)
├── submissions/           # Plug-and-play collaborator sandbox (_template/ + evalpipe init-solver)
├── data/
│   ├── benchmarks/        # SHA-256 locked v1.3 5-manifest suite (89 entries) & leakage audit
│   └── structures/        # Precomputed R1 reference biochemistry & tier1_dev biophysical atlas
├── docs/                  # Background, biophysical theory, protocol, ADRs (docs/adr/) & references.bib
├── experiments/           # SSOT ledgers (5 living reports, schema v4.0.0 <=250 KiB JSONs, research/, negative_results.md)
├── scripts/               # Reproducible data, benchmark orchestration & 10-Factor Policy-as-Code hygiene scripts
└── tests/                 # CI-enforced 1-to-1 mirrored tests (evalpipe/, allostery/, scripts/) + submissions/_template/
```

---

## Key Documentation

- **[submissions/README.md](submissions/README.md)** — 3-step solver quickstart, `evalpipe` CLI reference, native Linux setup, and Track A/B/C contract.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Collaborator & team workflows, Day-1 fidelity gate, `make` commands, and PR hygiene.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Package map, AST one-way & private-API isolation, 10-Factor Policy-as-Code, and Git boundaries.
- **[docs/adr/README.md](docs/adr/README.md)** — Architecture Decision Records documenting core scientific and engineering design choices.
- **[docs/README.md](docs/README.md)** — Index of scientific background, biophysical theory, evaluation protocol, and [docs/references.bib](docs/references.bib).
- **[experiments/research/quantum_solution_roadmap.md](experiments/research/quantum_solution_roadmap.md)** — Active Stage 2+ hypotheses, milestone gates, and quantum-biophysical research plan.
- **[data/DATA_MANIFEST.md](data/DATA_MANIFEST.md)** — `v1.3` manifest inventory, SHA-256 hashes, and structure hydration commands.
- **[CHANGELOG.md](CHANGELOG.md)** — Semantic release history following Keep a Changelog 1.1.0.

---

## Citation

If you use this benchmark, evaluation harness, or biophysical analysis in your research, please cite this repository using [CITATION.cff](CITATION.cff):

```bibtex
@software{chang2026allostericsites,
  author       = {Chang, Yi-Chun},
  title        = {{Allosteric Sites}: Scientific-Neutral Benchmark, Evaluation Harness, and Quantum-Biophysical Research Framework},
  version      = {1.0.0},
  year         = {2026},
  license      = {MIT},
  url          = {https://github.com/George930502/Allosteric-Sites}
}
```

All scientific literature citations are maintained in [docs/references.bib](docs/references.bib).

---

## License

This project is released under the [MIT License](LICENSE).
