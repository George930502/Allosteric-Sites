# Experiments & Research Progress Dashboard

This directory is the committed research ledger for **Allosteric Sites**. It stores living benchmark reports, compact machine-verifiable result summaries (`< 250 KB` per JSON), and the permanent negative-results & falsification ledger, while raw per-solver `evalpipe` runs remain in gitignored `outputs/benchmarks/`.

---

## Directory Structure

| Path | What Belongs Here (Committed in Git) | What Does **NOT** Belong Here |
| :--- | :--- | :--- |
| [benchmarks/](benchmarks/) | Living paradigm benchmark reports ([classical_physics.md](benchmarks/classical_physics.md), [ml_dl.md](benchmarks/ml_dl.md)) | Temporary drafts, scratch notes, or unverified runs |
| [results/](results/) | Compact, machine-verifiable summary JSONs (`< 250 KB` each) distilled from full `evalpipe` evaluations | Bulky per-solver raw run JSONs (`> 1 MB` total — store those in gitignored `outputs/benchmarks/`) |
| [negative_results.md](negative_results.md) | Permanent ledger of falsified hypotheses, failed methodological assumptions, and Day-1 fidelity lessons | Never delete or bury negative results |

---

## Live Benchmark Ceilings (`tier1_dev`, `n = 19`, `evalpipe Protocol v3.1`, `beta = 0.5`)

| Paradigm | Track | Best Solver | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | `N_eff=16` (`PR-AUC` / `AUROC`) | Status & Artifacts |
| :--- | :---: | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| **Classical Physics** *(Fixed-Graph)* | **A** | `essa_track_a` (`elastic_networks`) | `0.1074` | `0.5949` | `0.0705` | `0.0%` | `0.1146 / 0.5763` | **Certified (`v3.1`)** — `0 / 11` `SUPERIOR` vs `random_noise` (`0.0466 / 0.5036`) |
| **Classical Physics** *(Cavity / Geo.)* | **B-Physics** | `pykvfinder` (`cavity_geometry`) | `0.1304` | `0.6104` | `0.1177` | `21.1%` | `0.1420 / 0.6327` | **Certified (`v3.1`)** — `0 / 15` `SUPERIOR` vs geometric `fpocket` (`0.1106 / 0.6090`) |
| **Classical Physics** *(Highest AUROC)* | **B-Physics** | `sbsmma` (`elastic_networks`) | `0.0791` | **`0.6717`** | `0.0790` | `0.0%` | `0.0836 / 0.6868` | **Certified (`v3.1`)** — Cα-native (`0%` `Tier R3` failure) |
| **ML / DL** *(Core #1 PR-AUC)* | **B-ML** | `grasp` (`geometric_dl`, `M2`) | `0.2064` | `0.6948` | `0.1020` | `15.8%` | `0.1964 / 0.6777` | **Certified (`v3.1`)** — `N_clean=9`: `0.2560 / 0.6813`; `0/11` `SUPERIOR` vs `pykvfinder`; `100%` `R3` fail |
| **ML / DL** *(Strictly Zero-Leakage)* | **B-ML** | `pocketminer` (`geometric_dl`, `M2`) | `0.0861` | `0.5924` | `0.0868` | `5.3%` | `0.0877 / 0.5952` | **Certified (`v3.1`)** — `19/19` clean (`0/0` overlap); trails `pykvfinder` (`0.1304`) & `essa_track_a` (`0.1074`) |
| **ML / DL** *(Secondary ASD-Trained)* | **B-ML** | `deepallo` (`plm_foundation`, `M3`) | **`0.2763`** | **`0.7113`** | **`0.2569`** | **`42.1%`** | **`0.2970 / 0.7437`** | **Certified (`v3.1`)** — `N_clean=6`: `0.2556 / 0.7964` (`NOT_SUPERIOR`); `SUPERIOR` vs `fpocket` (Full only); `100%` `R3` fail |
| **Quantum Propagation** | **A / B** | *Next (`H_chem`, CTQW / ENAQT-Thermo)* | — | — | — | — | — | **Next** (Stage 2–3) |

### Committed Classical & ML/DL Benchmark Artifacts
- **Classical Living Report:** [benchmarks/classical_physics.md](benchmarks/classical_physics.md) (`17` papers / `29` zero-ML solvers, `29/29` `SE(3) + Permutation` invariant)
- **Classical Summaries:** [classical_tier1_summary.json](results/classical_tier1_summary.json) | [classical_tier1_comparisons.json](results/classical_tier1_comparisons.json) | [classical_tier1_ablations.json](results/classical_tier1_ablations.json)
- **ML/DL Living Report:** [benchmarks/ml_dl.md](benchmarks/ml_dl.md) (`11` papers: `8` core + `3` secondary across `M1`–`M4`, `11/11` canonicalized `SE(3) + Permutation` invariant, Full + Zero-Leakage co-reported)
- **ML/DL Summaries:** [ml_tier1_summary.json](results/ml_tier1_summary.json) | [ml_tier1_comparisons.json](results/ml_tier1_comparisons.json) | [ml_tier1_ablations.json](results/ml_tier1_ablations.json)
- **Falsification Ledger:** [negative_results.md](negative_results.md) (`NR-000`–`NR-004`)

---

## Active Research Roadmap

| Stage | Milestone | Status | Primary Benchmark Tier |
| :--- | :--- | :---: | :--- |
| **Foundation** | Locked 4-tier benchmark (`19/11/12/7`), `evalpipe` Protocol v3.1 (`HARNESS_VERSION = 0.2.1`), Dual-Track sandbox | **Certified (`v3.1`)** | `tier1_dev` (`n = 19`) |
| **Classical Baselines** | 17 papers / 29 zero-ML solvers across 5 physics modules ([classical_physics.md](benchmarks/classical_physics.md)) | **Certified (`v3.1`)** | `tier1_dev` (`n = 19`) |
| **ML / DL Baselines** | 11 papers (`8` core + `3` secondary) across `M1`–`M4` (`src/allostery/ml/`, [ml_dl.md](benchmarks/ml_dl.md)) | **Certified (`v3.1`)** | `tier1_dev` (`n = 19` + `N_clean`) |
| **Stage 2–3** | Quantum & coherent propagation (`H_chem`, CTQW / ENAQT-Thermo, vibrational coupling) | **Next** | `tier1_dev` (`n = 19`) |
| **Stage 4–5** | Graph coarsening (Schur/Kron, Galerkin) & NISQ / Early-FTQC hardware realism | Planned | `tier1_dev` (`n = 19`) |
| **Stage 6** | Hybrid priors, 3D interpretability, OOD checkpoint (`tier2a`) & one-shot holdout (`tier2b` / `tier3`) | Planned | `tier2a` / `tier2b` / `tier3` |

---

## Recording a New Benchmark Milestone

1. Develop and iterate in `submissions/<method>/` (or `src/allostery/` once promoted) strictly on `tier1_dev`, writing full raw `evalpipe` outputs to gitignored `outputs/benchmarks/<paradigm>/`.
2. Once reproducible and passing `make check-ci`, distill the verified numbers into compact summary JSONs (`< 250 KB`) under `experiments/results/`.
3. Update the corresponding living benchmark report in `experiments/benchmarks/`—and permanently record any falsified hypothesis or defect in [negative_results.md](negative_results.md).
