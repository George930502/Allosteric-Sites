# Allosteric Sites

[![CI](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml/badge.svg)](https://github.com/George930502/Allosteric-Sites/actions/workflows/ci.yml)
[![Version 0.6.0](https://img.shields.io/badge/version-0.6.0-informational.svg)](CHANGELOG.md)
[![EvalPipe 0.5.0 / Protocol v3.4](https://img.shields.io/badge/evalpipe-0.5.0%20%7C%20Protocol%20v3.4-blueviolet.svg)](docs/protocol/evaluation_protocol.md)
[![Dataset v1.2](https://img.shields.io/badge/dataset-v1.2%20(71%20targets)-teal.svg)](data/DATA_MANIFEST.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Allosteric Sites** (`v0.6.0`) serves two tightly integrated roles for the Cleveland Clinic Global Quantum + AI Challenge:

1. **Plug-and-Play Scientific-Neutral Evaluation Platform (`src/evalpipe/`, `submissions/`):** An immutable, AST-isolated, holdout-guarded evaluation harness (`evalpipe 0.5.0` / Protocol `v3.4`) enforcing identical structure cleaning, resolution guardrails (`R1`/`R2`/`R3` with synthetic `R1 -> R2` / `R1 -> R3` degradation and `_asm1.cif` resolution propagation), CPU-progress liveness watchdog (`300 s` stall / `7,200 s` compute ceiling), size-invariant Hazen probit projection (`score_cohesion_sigma = 1.4`) with symmetry-collapsed `Top-5`, native `evalpipe specificity` ($Z_{\text{spatial}}$ + `log(N_surf)` residualization), controls, and one-sided dual-scale (`m_paradigm` + `m_global = 48`) statistical superiority gates across every collaborator submission.
2. **Living Collaborative Research Progress Hub (`src/allostery/`, `experiments/`, `docs/`):** A modular 4-paradigm discovery library (`classical/`, `ml/`, `dl/`, `hybrid/`), **50-solver `v1.2` certified benchmark ledger** (`1,250/1,250 ok`, `0` failures), permanent falsification record (`NR-000`–`NR-007`), and first-principles roadmap toward Stage 2+ quantum-biophysical and hybrid allosteric scanners.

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

# 4. Run the exact GitHub Actions CI verification suite locally
make check-ci
```

To plug in your own method in under 5 minutes:

```bash
# Scaffold a solver under submissions/<your_method>/
uv run evalpipe init-solver my_method --track A   # or --track B for custom graph / ML

# Evaluate on locked v1.2 tier1_dev (n = 25)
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

## Certified `v1.2` 4-Paradigm Headline Snapshot (`tier1_dev`, `n = 25`)

> **Single Source of Truth:** Complete cross-paradigm leaderboards, pairwise statistical comparisons, Zero-Leakage (`L2/L3` & `Strict-L0`) breakdowns, `R1 -> R2` / `R1 -> R3` ablations, and Stage 2+ extension contracts live in **[experiments/README.md](experiments/README.md)** and the four symmetric living reports below.

Across all **50 active certified `v1.2` solvers** (`25` Pure Classical [`11` Track A + `14` Track B] + `2` Sanity Controls, `3` Pure Traditional ML, `13` Pure Deep Learning incl. `af2bind`, and `7` Formal Hybrid across `H-CC`/`H-CM`/`H-CD`/`H-MD`) evaluated under **`evalpipe 0.5.0` / Protocol `v3.4`** (`beta = 0.5`, `score_cohesion_sigma = 1.4`, `JI >= 0.25`, CPU-progress watchdog `300 s` stall / `7,200 s` compute ceiling, **`1,250 / 1,250 ok`**, **`50 / 50` `SE(3) + Permutation` invariant `<= 6.28e-11`**), **`0 / 48`** non-control solvers achieve `SUPERIOR` against Track B Pure Classical #1 (`pykvfinder`) on Full, `L2/L3-clean`, or `Strict-L0` subsets:

| Paradigm | Track | Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | Zero-Leakage, Specificity & `R3` Summary |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- |
| **Pure Classical** *(Fixed-Graph)* | **A** | `essa_track_a` (`classical/elastic_networks`) | `0.0770` | `0.5887` | `0.1036` | `16.0%` | `25/25` zero-ML; `R3 = 0.0663` (`0%` fail) |
| **Pure Classical** *(Track B #1)* | **B** | `pykvfinder` (`classical/cavity_geometry`) | `0.1468` | `0.6977` | `0.1706` | `28.0%` | `25/25` zero-ML; Cryptic `0.2111`; `fpocket_volume` `0.1304`; `R3 = 0.0000` |
| **Pure Traditional ML** *(#1 Full)* | **B** | `fpocket_drug_score` (`ml/pocket_descriptors`) | `0.1618` | `0.6547` | `0.1936` | `32.0%` | `post-2010` (`11/25`): `0.2107`; `p2rank` `0.1448` (`AUROC = 0.7017`, **`Top-5 = 44.0%`**) |
| **Pure Deep Learning** *(#1 Overall)* | **B** | `grasp` (`dl/geometric_gnn`) | **`0.2452`** | `0.6876` | `0.1588` | `32.0%` | **`15/25` clean `0.2195`** (`+0.0644`); `unisite_3d` `0.2322` (`8/25` clean `0.1048`, `+0.1872` infl.) |
| **Pure Deep Learning** *(#1 AUROC)* | **B** | `af2bind` (`dl/plm_foundation`) | `0.1933` | **`0.7452`** | `0.1512` | `28.0%` | `22/25` clean `0.1820`; `Resid-SepAUROC = 0.7714`; sole within-paradigm `SUPERIOR` vs `fpocket_volume` (`p_Holm=0.0271`) |
| **Hybrid (`H-MD`, #1 Hybrid Raw)** | **B** | `deepallo` (`hybrid/learned_hybrid`) | `0.2372` | `0.6882` | `0.1979` | `40.0%` | `10/25` clean `0.1262` (`+0.1849` ASD infl.) / `6/25` L0 `0.1102`; `ifsite` #1 Specificity (`0.8143`) |
| **Hybrid (`H-CD`, #1 max-JI@5)** | **B** | `deeppocket` (`hybrid/learned_hybrid`) | `0.1692` | `0.6522` | **`0.2041`** | `40.0%` | `15/25` clean `0.1648`; `DCA = 44.0%`, `DCC = 56.0%`; `R3 = 0.0000` |
| **Hybrid (`H-CC`, #1 Zero-ML)** | **B** | `apop` (`hybrid/classical_hybrid`) | `0.1571` | `0.6605` | `0.1722` | `28.0%` | **`25/25` zero-ML** (`0` leakage); `DCA = 36.0%`; `R3 = 0.0000` |

- **Executive Hub & Living Reports (`v1.2`):** [experiments/README.md](experiments/README.md) · [classical_physics.md](experiments/benchmarks/classical_physics.md) · [traditional_ml.md](experiments/benchmarks/traditional_ml.md) · [deep_learning.md](experiments/benchmarks/deep_learning.md) · [hybrid_methods.md](experiments/benchmarks/hybrid_methods.md)
- **Machine-Verifiable Summaries (`<= 250 KB`):** Classical ([summary](experiments/results/classical_tier1_summary.json) · [comparisons](experiments/results/classical_tier1_comparisons.json) · [ablations](experiments/results/classical_tier1_ablations.json)) | Traditional ML ([summary](experiments/results/traditional_ml_tier1_summary.json) · [comparisons](experiments/results/traditional_ml_tier1_comparisons.json) · [ablations](experiments/results/traditional_ml_tier1_ablations.json)) | Deep Learning ([summary](experiments/results/deep_learning_tier1_summary.json) · [comparisons](experiments/results/deep_learning_tier1_comparisons.json) · [ablations](experiments/results/deep_learning_tier1_ablations.json)) | Hybrid ([summary](experiments/results/hybrid_tier1_summary.json) · [comparisons](experiments/results/hybrid_tier1_comparisons.json) · [ablations](experiments/results/hybrid_tier1_ablations.json)) | Unified Rigid Negatives ([calibration](experiments/results/rigid_negatives_calibration.json))
- **Field Synthesis & Falsification Ledger:** [baseline_synthesis_and_open_problems.md](docs/theory/baseline_synthesis_and_open_problems.md) · [experiments/negative_results.md](experiments/negative_results.md) (`NR-000`–`NR-007`)

---

## Locked `v1.2` Benchmark & Evaluation Overview

`evalpipe 0.5.0` locks **structure cleaning, resolution guardrails (`R1`/`R2`/`R3`), spatial projection, controls, and statistical testing**, leaving only the solver layer flexible:

| Tier | Manifest | Targets | Strata | Role & Access Policy |
| :--- | :--- | :---: | :--- | :--- |
| **Tier 1** | [tier1_dev.json](data/benchmarks/tier1_dev.json) | **25** | 16 preformed, 9 cryptic (`36.0%`), 14 oligomeric (`56.0%`), med `612 aa` | Default development & tuning tier (`24` effective clusters) |
| **Tier 2** | [tier2_holdout.json](data/benchmarks/tier2_holdout.json) | **25** | 17 preformed, 8 cryptic (`32.0%`), 13 oligomeric (`52.0%`), med `549.0 aa` | Sealed one-shot confirmatory holdout (`--confirm-one-shot-holdout`) |
| **Tier 3** | [tier3_challenge.json](data/benchmarks/tier3_challenge.json) | **7** | 4 official + 3 controls | Challenge stress-test panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) |
| **Aux** | [aux_rigid_negatives.json](data/benchmarks/aux_rigid_negatives.json) | **14** | 12/14 `Asm1` oligomers (`85.7%`, med `776.0 aa`, max RMSD `0.4394 Å`) | Size-matched inter-protein specificity (`evalpipe specificity`, $Z_{\text{spatial}}$) |

- **Zero Cross-Tier Leakage (`v1.2`):** All `50` primary targets are verified allosteric sites with `0 / 1,773` cross-tier homology violations (`max_seq_id = 0.2727 < 0.30`, `max_tm_score = 0.4199 < 0.50`, `0` CATH/Pfam/ECOD overlaps) and `4/4` SHA-256 locked manifests (`make verify-manifests`).
- **Policy D2 4-Paradigm & Dual-Track Fairness:** Symmetrical evaluation of `classical`, `traditional_ml`, `deep_learning`, and `hybrid` (`H-CC`, `H-CM`, `H-CD`, `H-MD`) under single static apo parity; **Track A** locks the canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`); **Track B** permits custom graphs, 3D descriptors, or external ML priors through the identical `SolverOutput` and scoring pipeline.
- **Protocol `v3.4` (`evalpipe 0.5.0`) Endpoints:** CPU-progress watchdog (`300 s` stall / `7,200 s` compute ceiling), one-sided superiority + dual-scale (`m_paradigm` + `m_global = 48`) Holm–Bonferroni tie-averaged `PR-AUC`, prevalence-neutral `AUROC` + `log(prevalence)` OLS co-gate, tolerance-aware `opposite_sign_cancellation < -0.03` & 50/50 IPW, Hazen probit projection (`score_cohesion_sigma = 1.4`) with symmetry-collapsed `Top-5` & native discrete pockets, `max-JI@Top-5`, `Top-K (JI >= 0.25)`, per-instance `DCA <= 4.0 Å` / `DCC <= 10.0 Å`, synthetic `R1 -> R2` & `R1 -> R3` ablations, Within-Protein $Z_{\text{spatial}}$ + `log(N_surf)` specificity, and `L2/L3` + `Strict-L0` leakage co-reporting. Full specification: [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md).

---

## Repository Layout

```text
Allosteric-Sites/
├── src/
│   ├── evalpipe/          # Locked scientific-neutral evaluation & comparison harness (evalpipe 0.5.0 / Protocol v3.4)
│   └── allostery/         # Core validated 4-paradigm discovery library (classical/, ml/, dl/, hybrid/)
├── submissions/           # Plug-and-play collaborator & experimental solver sandbox
│   └── _template/         # Reference Track A/B solver + structure-free unit test
├── data/
│   ├── benchmarks/        # SHA-256 locked v1.2 tier manifests (71 entries) & cross-tier leakage audit
│   └── structures/        # Precomputed biochemical profiles & v1.2 tier1 allostery atlas (n = 25)
├── docs/                  # Scientific background, domain theory, protocol & canonical bibliography (references.bib)
├── experiments/           # Committed research progress hub (4 living reports, results/ <=250 KB JSONs, negative_results.md)
├── scripts/               # Reproducible data, benchmark-runners (run_{classical,learned,hybrid}_baselines.py) & hygiene utilities
└── tests/                 # 1-to-1 mirrored unit & integration suites (structure-free CI + local structure-backed)
```

*(Future Stage 2+ packages such as quantum propagation, coarsening, hardware circuits, and 3D interpretability will be added under `src/allostery/` as their implementations land.)*

---

## Team Solver Submission & Documentation

- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Collaborator submission workflow, ongoing team research workflow, semantic naming, Day-1 fidelity gate, holdout discipline, and `make check-ci`.
- **[submissions/README.md](submissions/README.md)** — Dual-track sandbox contract, Python plug-in workflow, and cross-environment JSON workflow.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Package boundaries, AST one-way dependency isolation, `.tools/` & local gitignored boundaries, and design decisions.
- **[docs/README.md](docs/README.md)** — Index of scientific background, first-principles allostery theory, evaluation protocol, and bibliography ([docs/references.bib](docs/references.bib), `240` entries).
- **[data/DATA_MANIFEST.md](data/DATA_MANIFEST.md)** — Data provenance, `v1.2` SHA-256 hashes, and exact local reconstruction commands.
- **[experiments/README.md](experiments/README.md)** — Single-source-of-truth cross-paradigm leaderboard, paradigm roadmap, Stage 2+ extension contract, and negative-results ledger.
- **[CHANGELOG.md](CHANGELOG.md)** — Version history following Keep a Changelog 1.1.0.

---

## Citation

If you use this benchmark, evaluation harness, or biophysical analysis in your research, please cite this repository using [CITATION.cff](CITATION.cff) (or GitHub's **"Cite this repository"** button):

```bibtex
@software{chang2026allostericsites,
  author       = {Chang, Yi-Chun},
  title        = {{Allosteric Sites}: Scientific-Neutral Benchmark, Evaluation Harness, and Quantum-Biophysical Research Framework},
  version      = {0.6.0},
  year         = {2026},
  license      = {MIT},
  url          = {https://github.com/George930502/Allosteric-Sites}
}
```

All scientific literature citations referenced across the documentation and baseline implementations are maintained in [docs/references.bib](docs/references.bib).

---

## License

This project is released under the [MIT License](LICENSE).
