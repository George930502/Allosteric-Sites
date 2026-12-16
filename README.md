# Allosteric Sites

[![CI](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml/badge.svg)](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml)
[![Version 0.7.0](https://img.shields.io/badge/version-0.7.0-informational.svg)](CHANGELOG.md)
[![EvalPipe 0.5.1 / Protocol v3.4](https://img.shields.io/badge/evalpipe-0.5.1%20%7C%20Protocol%20v3.4-blueviolet.svg)](docs/protocol/evaluation_protocol.md)
[![Dataset v1.2](https://img.shields.io/badge/dataset-v1.2%20(71%20targets)-teal.svg)](data/DATA_MANIFEST.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Allosteric Sites** (`v0.7.0`) serves two tightly integrated roles for the Cleveland Clinic Global Quantum + AI Challenge:

1. **Plug-and-Play Scientific-Neutral Evaluation Platform (`src/evalpipe/`, `submissions/`):** An immutable, AST-isolated, holdout-guarded evaluation harness (`evalpipe 0.5.1` / `Protocol v3.4`) enforcing identical structure hygiene (`R1`/`R2`/`R3` + synthetic ablations), liveness watchdog controls (`cpu_progress` and `wall_clock` for remote QPUs), monotone-invariant Hazen-probit projection, size-residualized specificity calibration, and one-sided dual-scale superiority statistics across every collaborator submission.
2. **Living Collaborative Research Hub (`src/allostery/`, `experiments/`, `docs/`):** A modular 4-paradigm discovery library (`classical/`, `ml/`, `dl/`, `hybrid/`), **50-solver `v1.2` certified benchmark ledger** (`1,250/1,250 ok`, `0` failures), permanent falsification record (`NR-000`–`NR-007`), and first-principles roadmap toward Stage 2+ quantum-biophysical and hybrid allosteric scanners.

---

## 5-Minute Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
make sync               # 1. Install dependencies and dev tools
make fetch-structures   # 2. Fetch local RCSB mmCIF & AlphaFold structures (170 files, idempotent)
make demo-eval          # 3. Run built-in sanity controls & demo leaderboard on tier1_dev
make check-ci           # 4. Run the exact GitHub Actions CI gate locally
```

To scaffold, run, and compare your own solver under `submissions/<your_method>/` (or run externally on GPU, Colab, AWS Braket, or non-Python tools via `evalpipe export-inputs` -> `evalpipe evaluate-predictions`), see **[submissions/README.md](submissions/README.md)** and **[CONTRIBUTING.md](CONTRIBUTING.md)**.

---

## Certified `v1.2` 4-Paradigm Headline Snapshot (`tier1_dev`, `n = 25`)

> **Single Source of Truth:** Complete 50-solver leaderboards, head-to-head statistical comparisons, Zero-Leakage (`L2/L3` & `Strict-L0`) breakdowns, `R1 -> R2` / `R1 -> R3` ablations, and specificity calibrations live in **[experiments/README.md](experiments/README.md)** and **[cross_paradigm_champions.json](experiments/results/cross_paradigm_champions.json)**.

Across all **50 active certified `v1.2` solvers** (`1,250 / 1,250 ok`, `50 / 50` `SE(3) + Permutation` invariant `<= 6.28e-11`), **`0 / 48`** non-control solvers achieve `SUPERIOR` against Track B Pure Classical #1 (`pykvfinder`) on Full, `L2/L3`-clean, or `Strict-L0` subsets:

| Paradigm (4-Paradigm Taxonomy) | Champion Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | Key Zero-Leakage, Specificity & `R3` Note |
| :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| **Pure Classical Physics** (`25` + `2` ctrl) | `pykvfinder` *(Track B)* | `0.1468` | `0.6977` | `0.1706` | `28.0%` | `25/25` zero-ML; Track A #1 `essa_track_a = 0.0770` (`R3 = 0.0663`) |
| **Pure Traditional ML** (`3` solvers) | `fpocket_drug_score` | `0.1618` | `0.6547` | `0.1936` | `32.0%` | `post-2010 (11/25) = 0.2107`; `p2rank` leads `Top-5` (`44.0%`) |
| **Pure Deep Learning** (`13` solvers) | `grasp` | **`0.2452`** | `0.6876` | `0.1588` | `32.0%` | `15/25` clean `0.2195`; `af2bind` #1 `AUROC` (`0.7452`, sole `SUPERIOR` vs `fpocket_volume`); `seq2pocket` #1 `R3` (`0.1923`) |
| **Hybrid Methods** (`7` solvers: `H-CC`..`H-MD`) | `deepallo` *(Raw)* / `apop` *(0-ML)* | `0.2372` / `0.1571` | `0.6882` / `0.6605` | `0.1979` / `0.1722` | `40.0%` / `28.0%` | `deepallo` `10/25` clean `0.1262` (`+0.1849` infl.); `apop` #1 zero-ML; `deeppocket` #1 `max-JI@5` (`0.2041`); `ifsite` #1 Specificity (`0.8143`) |

- **Living Reports & Synthesis:** [experiments/README.md](experiments/README.md) · [classical_physics.md](experiments/benchmarks/classical_physics.md) · [traditional_ml.md](experiments/benchmarks/traditional_ml.md) · [deep_learning.md](experiments/benchmarks/deep_learning.md) · [hybrid_methods.md](experiments/benchmarks/hybrid_methods.md) · [baseline_findings_and_gaps.md](docs/theory/baseline_findings_and_gaps.md) · [negative_results.md](experiments/negative_results.md)

---

## Locked `v1.2` Benchmark & Protocol Overview

| Tier | Manifest | Targets | Role & Access Policy |
| :--- | :--- | :---: | :--- |
| **Tier 1** | [tier1_dev.json](data/benchmarks/tier1_dev.json) | **25** | Default development & tuning tier (`16` preformed, `9` cryptic; `24` clusters) |
| **Tier 2** | [tier2_holdout.json](data/benchmarks/tier2_holdout.json) | **25** | Sealed one-shot confirmatory holdout (`--confirm-one-shot-holdout`) |
| **Tier 3** | [tier3_challenge.json](data/benchmarks/tier3_challenge.json) | **7** | Challenge panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) + 3 paired controls |
| **Aux** | [aux_rigid_negatives.json](data/benchmarks/aux_rigid_negatives.json) | **14** | Size-matched rigid non-allosteric specificity panel (`evalpipe specificity`) |

- **Zero Cross-Tier Leakage (`v1.2`):** `0 / 1,773` homology violations (`max_seq_id = 0.2727`, `max_tm_score = 0.4199`, `0` CATH/Pfam/ECOD overlaps) and `4/4` SHA-256 locked manifests (`make verify-manifests`). See [docs/protocol/benchmark_design_sop.md](docs/protocol/benchmark_design_sop.md) and [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).
- **Protocol `v3.4` (`evalpipe 0.5.1`) Fairness Contract:** Symmetrical 4-Paradigm Taxonomy and Dual-Track (Track A fixed `GraphBundle` vs. Track B flexible) parity, tie-averaged `PR-AUC` with one-sided dual-scale Holm–Bonferroni, directional `AUROC` non-regression + **nonparametric prevalence-neutrality co-gate**, tolerance-aware anti-cancellation, Hazen-probit projection with symmetry-collapsed `Top-5`, co-primary size-residualized $Z_{\text{spatial}}$ specificity, and mandatory Full + Zero-Leakage co-reporting. Full specification: [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md).

---

## Repository Layout

```text
Allosteric-Sites/
├── src/
│   ├── evalpipe/          # Locked 16-module evaluation harness (evalpipe 0.5.1 / Protocol v3.4)
│   └── allostery/         # Core 4-paradigm discovery library (_shared, registry, classical/, ml/, dl/, hybrid/)
├── submissions/           # Plug-and-play collaborator sandbox (_template/ + evalpipe init-solver)
├── data/
│   ├── benchmarks/        # SHA-256 locked v1.2 tier manifests (71 entries) & leakage audit
│   └── structures/        # Reference R1 biochemical analysis & repaired 25/25 R1 tier1_dev atlas
├── docs/                  # Scientific background, biophysical theory, protocol & canonical bibliography
├── experiments/           # Committed SSOT progress hub (4 living reports, results/ <=250 KB JSONs, negative_results.md)
├── scripts/               # Reproducible data, unified run_benchmarks.py & repo_hygiene_check.py utilities
└── tests/                 # Strict CI-enforced 1-to-1 mirrored tests (evalpipe/, allostery/, scripts/)
```

---

## Key Documentation

- **[submissions/README.md](submissions/README.md)** — Dual-track sandbox contract, Python plug-in workflow, and cross-environment JSON workflow.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Collaborator & team workflows, Day-1 fidelity gate, holdout discipline, and `make` verification commands.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Package map, AST one-way isolation, `evalpipe 0.5.1` data flow, and Git vs. `.gitignore` boundaries.
- **[docs/README.md](docs/README.md)** — Index of scientific background, biophysical theory, evaluation protocol, and canonical bibliography ([docs/references.bib](docs/references.bib)).
- **[data/DATA_MANIFEST.md](data/DATA_MANIFEST.md)** — Data provenance, `v1.2` SHA-256 hashes, cosmetic manifest notes, and structure hydration.
- **[CHANGELOG.md](CHANGELOG.md)** — Version history following Keep a Changelog 1.1.0.

---

## Citation

If you use this benchmark, evaluation harness, or biophysical analysis in your research, please cite this repository using [CITATION.cff](CITATION.cff):

```bibtex
@software{chang2026allostericsites,
  author       = {Chang, Yi-Chun},
  title        = {{Allosteric Sites}: Scientific-Neutral Benchmark, Evaluation Harness, and Quantum-Biophysical Research Framework},
  version      = {0.7.0},
  year         = {2026},
  license      = {MIT},
  url          = {https://github.com/George930502/Allosteric-Sites}
}
```

All scientific literature citations are maintained in [docs/references.bib](docs/references.bib).

---

## License

This project is released under the [MIT License](LICENSE).
