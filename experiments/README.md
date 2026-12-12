# Experiments & Research Progress Dashboard

This directory is the committed research ledger for **Allosteric Sites**. It stores living benchmark reports, compact machine-verifiable result summaries (`< 250 KB` per JSON), and the permanent negative-results & falsification ledger, while raw per-solver `evalpipe` runs remain in gitignored `outputs/benchmarks/`.

---

## Directory Structure

| Path | What Belongs Here (Committed in Git) | What Does **NOT** Belong Here |
| :--- | :--- | :--- |
| [benchmarks/](benchmarks/) | Living paradigm benchmark reports ([classical_physics.md](benchmarks/classical_physics.md), [traditional_ml.md](benchmarks/traditional_ml.md), [deep_learning.md](benchmarks/deep_learning.md), [cross_paradigm_reference.md](benchmarks/cross_paradigm_reference.md)) | Temporary drafts, scratch notes, or unverified runs |
| [results/](results/) | Compact, machine-verifiable summary JSONs (`< 250 KB` each) distilled from full `evalpipe` evaluations | Bulky per-solver raw run JSONs (`> 1 MB` total — store those in gitignored `outputs/benchmarks/`) |
| [negative_results.md](negative_results.md) | Permanent ledger of falsified hypotheses, failed methodological assumptions, and Day-1 fidelity lessons | Never delete or bury negative results |

---

## Live Benchmark Ceilings (`v1.0` `tier1_dev`, `n = 25`, $N_{\text{eff}} = 25$, `evalpipe Protocol v3.2`, `beta = 0.5`)

| Paradigm | Track | Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | Zero-Leakage / `R3` Notes | Status |
| :--- | :---: | :--- | :-: | :-: | :-: | :-: | :--- | :--- |
| **Pure Classical** *(Fixed-Graph)* | **A** | `essa_track_a` (`classical/elastic_networks`) | `0.0618` | `0.6270` | `0.0945` | `4.0%` | `25/25` zero-ML; `R3 = 0.0673` (`0%` fail); `0/11` `SUPERIOR` vs `random_noise` (`0.0382`) | **Certified (`v3.2`)** |
| **Pure Classical** *(Track B #1)* | **B** | `fpocket_volume` (`classical/cavity_geometry`) | `0.1203` | `0.6994` | `0.1562` | `36.0%` | `25/25` zero-ML (`20/25` R1/R2 ok); `R3 = 0.0000`; `0/16` `SUPERIOR` vs `fpocket_volume` | **Certified (`v3.2`)** |
| **Pure Classical** *(Cryptic/Mono #1)* | **B** | `pykvfinder` (`classical/cavity_geometry`) | `0.1100` | `0.6969` | `0.1413` | `28.0%` | `25/25` zero-ML; Cryptic `0.1167`, Mono `0.1683`; Rigid-Neg FAR `0.0%` | **Certified (`v3.2`)** |
| **Pure Traditional ML** *(#1 Full)* | **B** | `fpocket_drug_score` (`ml/pocket_descriptors`) | `0.1255` | `0.7026` | `0.1428` | `32.0%` | `UNDISCLOSED` split; `R3 = 0.0000`; `p2rank` `23/25` clean `0.1140` (FAR `7.1%`) | **Certified (`v3.2`)** |
| **Pure Deep Learning** *(#1 Full)* | **B** | `unisite_3d` (`dl/geometric_gnn`) | **`0.1886`** | `0.7252` | **`0.2204`** | **`52.0%`** | `7/25` clean `0.0733` (`+0.1601` infl.); `R3 = 0.0000`; `0/12` `SUPERIOR` vs `fpocket_volume` | **Certified (`v3.2`)** |
| **Pure Deep Learning** *(#1 ZL / R3)* | **B** | `seq2pocket_cbs` (`dl/plm_foundation`) | `0.1387` | `0.7270` | `0.1537` | `20.0%` | **`14/25` clean `0.1483`** (`-0.0219` infl.); **`R3 = 0.1387`** (`seq2pocket` GBS `0.1421`, AUROC **`0.7606`**) | **Certified (`v3.2`)** |
| **Quarantined Cross-Paradigm** | **B** | `deepallo` (`hybrid/cross_paradigm`) | `0.1763` | `0.7244` | `0.1769` | `36.0%` | `13/25` clean `0.1016` (`+0.1555` infl.); `R3 = 0.0000`; strictly quarantined | **Quarantined (`v3.2`)** |
| **Quantum Propagation** | **A / B** | *Next (`H_chem`, CTQW / ENAQT-Thermo)* | — | — | — | — | Planned (`src/allostery/quantum/`) | **Next** (Stage 2–3) |

### Committed 4-Paradigm Benchmark Artifacts (`v1.0`)
- **Pure Classical Physics (`30` solvers; `scripts/run_classical_baselines.py`):** [benchmarks/classical_physics.md](benchmarks/classical_physics.md) · [summary](results/classical_tier1_summary.json) · [comparisons](results/classical_tier1_comparisons.json) · [ablations](results/classical_tier1_ablations.json)
- **Pure Traditional ML (`3` solvers; `scripts/run_learned_baselines.py`):** [benchmarks/traditional_ml.md](benchmarks/traditional_ml.md) · [summary](results/traditional_ml_tier1_summary.json) · [comparisons](results/traditional_ml_tier1_comparisons.json) · [ablations](results/traditional_ml_tier1_ablations.json)
- **Pure Deep Learning (`12` solvers; `scripts/run_learned_baselines.py`):** [benchmarks/deep_learning.md](benchmarks/deep_learning.md) · [summary](results/deep_learning_tier1_summary.json) · [comparisons](results/deep_learning_tier1_comparisons.json) · [ablations](results/deep_learning_tier1_ablations.json)
- **Quarantined Cross-Paradigm (`3` solvers; `scripts/run_learned_baselines.py`):** [benchmarks/cross_paradigm_reference.md](benchmarks/cross_paradigm_reference.md) · [summary](results/cross_paradigm_tier1_summary.json) · [comparisons](results/cross_paradigm_tier1_comparisons.json) · [ablations](results/cross_paradigm_tier1_ablations.json)
- **Cross-Paradigm Rigid-Negative Calibration (`42` solvers):** [rigid_negatives_calibration.json](results/rigid_negatives_calibration.json)
- **Falsification Ledger & Field Synthesis:** [negative_results.md](negative_results.md) (`NR-000`–`NR-005`) · [baseline_synthesis_and_open_problems.md](../docs/theory/baseline_synthesis_and_open_problems.md)

---

## Active Research Roadmap

| Stage | Milestone | Status | Primary Benchmark Tier |
| :--- | :--- | :---: | :--- |
| **Foundation** | Locked `v1.0` 4-tier benchmark (`25/24/7/14`), `evalpipe` Protocol v3.2 (`HARNESS_VERSION = 0.3.0`), D4 4-group sandbox | **Certified (`v3.2`)** | `tier1_dev` (`n = 25`) |
| **Pure Classical Baselines** | `28` zero-ML solvers + `2` controls across 5 physics modules ([classical_physics.md](benchmarks/classical_physics.md)) | **Certified (`v3.2`)** | `tier1_dev` (`n = 25`) |
| **Pure ML / DL & Hybrid Ref.** | `3` Traditional ML ([traditional_ml.md](benchmarks/traditional_ml.md)), `12` Deep Learning ([deep_learning.md](benchmarks/deep_learning.md)), `3` Quarantined Hybrids ([cross_paradigm_reference.md](benchmarks/cross_paradigm_reference.md)) | **Certified (`v3.2`)** | `tier1_dev` (`n = 25` + `N_clean`) |
| **Stage 2–3** | Quantum & coherent propagation (`H_chem`, CTQW / ENAQT-Thermo, vibrational coupling) | **Next** | `tier1_dev` (`n = 25`) |
| **Stage 4–5** | Graph coarsening (Schur/Kron, Galerkin) & NISQ / Early-FTQC hardware realism | Planned | `tier1_dev` (`n = 25`) |
| **Stage 6** | Hybrid priors, 3D interpretability, one-shot holdout (`tier2_holdout`) & Challenge panel (`tier3_challenge`) | Planned | `tier2_holdout` / `tier3_challenge` |

---

## Recording a New Benchmark Milestone

1. Develop and iterate in `submissions/<method>/` (or `src/allostery/` once promoted) strictly on `tier1_dev`, writing full raw `evalpipe` outputs to gitignored `outputs/benchmarks/<paradigm>/`.
2. Once reproducible and passing `make check-ci`, distill the verified numbers into compact summary JSONs (`< 250 KB`) under `experiments/results/`.
3. Update the corresponding living benchmark report in `experiments/benchmarks/`—and permanently record any falsified hypothesis or defect in [negative_results.md](negative_results.md).
