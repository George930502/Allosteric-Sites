# Cross-Paradigm Executive Leaderboard & Research Progress Hub

This directory is the committed **Single Source of Truth (SSOT)** research ledger for **Allosteric Sites** (`v0.5.0` | `evalpipe 0.4.0` | `Protocol v3.3` | locked `v1.1` benchmark suite). It stores living paradigm benchmark reports, compact machine-verifiable result summaries (`<= 250 KB` per JSON), and the permanent negative-results & falsification ledger, while bulky per-solver raw `evalpipe` runs remain in gitignored `outputs/runs/`.

---

## Directory Structure

| Path | What Belongs Here (Committed in Git) | What Does **NOT** Belong Here |
| :--- | :--- | :--- |
| [benchmarks/](benchmarks/) | Living 4-paradigm benchmark reports ([classical_physics.md](benchmarks/classical_physics.md), [traditional_ml.md](benchmarks/traditional_ml.md), [deep_learning.md](benchmarks/deep_learning.md), [hybrid_methods.md](benchmarks/hybrid_methods.md)) | Temporary drafts, versioned filenames, or unverified runs |
| [results/](results/) | Compact, machine-verifiable summary JSONs (`<= 250 KB` each) distilled from full `evalpipe 0.4.0` evaluations | Bulky per-solver raw run JSONs (`> 1 MB` total — store those in gitignored `outputs/runs/`) |
| [negative_results.md](negative_results.md) | Permanent ledger of falsified hypotheses, harness/dataset audits, and Day-1 fidelity lessons (`NR-000`–`NR-006`) | Never delete or bury negative results |

---

## Live Benchmark Ceilings (`v1.1` `tier1_dev`, `n = 25`, $N_{\text{eff}} = 25$, `evalpipe 0.4.0` / `Protocol v3.3`, `beta = 0.5`)

Across all **52 active `v1.1` solvers** (`26` Pure Classical + `2` Sanity Controls, `3` Traditional ML, `13` Pure Deep Learning, and `8` Hybrid across `H-CC`/`H-CM`/`H-CD`/`H-MD`), **zero (`0 / 50`)** non-control solvers achieve `SUPERIOR` against Track B Pure Classical #1 (`pykvfinder`) under pre-registered Holm–Bonferroni (`m_paradigm` or `m_global = 50`):

| Paradigm | Track | Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | Zero-Leakage (`L2/L3` / `Strict-L0`) & `R3` Notes | Status |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- | :--- |
| **Pure Classical** *(Fixed-Graph)* | **A** | `essa_track_a` (`classical/elastic_networks`) | `0.0676` | `0.6394` | `0.0956` | `8.0%` | `25/25` zero-ML; `R3 = 0.0679` (`0%` fail); `0/11` `SUPERIOR` vs `random_noise` (`0.0438`) | **Certified (`v3.3`)** |
| **Pure Classical** *(Track B #1)* | **B** | `pykvfinder` (`classical/cavity_geometry`) | `0.1260` | `0.7313` | `0.1406` | `28.0%` | `25/25` zero-ML; Cryptic `0.1682`; `R3 = 0.0000`; `0/14` `SUPERIOR` vs `pykvfinder` | **Certified (`v3.3`)** |
| **Pure Classical** *(Voronoi Ref.)* | **B** | `fpocket_volume` (`classical/cavity_geometry`) | `0.1089` | `0.6839` | `0.1419` | `28.0%` | `25/25` zero-ML; `DCA = 28.0%`, `DCC = 40.0%`; `R3 = 0.0000` | **Certified (`v3.3`)** |
| **Pure Traditional ML** *(#1 Full)* | **B** | `fpocket_drug_score` (`ml/pocket_descriptors`) | `0.1688` | `0.7156` | `0.1871` | `32.0%` | `post-2010` (`14/25`): `0.1891`; `p2rank` `0.1345` (`DCC = 68.0%`, `24/25` clean `0.1284`) | **Certified (`v3.3`)** |
| **Pure Deep Learning** *(#1 Full / ZL / R3)* | **B** | `seq2pocket_cbs` (`dl/plm_foundation`) | `0.1816` | `0.7002` | `0.1658` | `40.0%` | `18/25` clean `0.1782` / `6/25` L0 `0.2474`; **`R3 = 0.1816`** | **Certified (`v3.3`)** |
| **Pure Deep Learning** *(AUROC #1 / AF2)* | **B** | `grasp` / `af2bind` (`lab-pro6000`) | `0.1613` / `0.1277` | `0.7360` / `0.6418` | `0.1304` / `0.1056` | `20.0%` / `16.0%` | `grasp` `14/25` `0.1314`; `af2bind` `23/25` `0.1308` (`15/25` L0 `0.1261`) | **Certified (`v3.3`)** |
| **Hybrid (`H-MD`, #1 Overall Raw)** | **B** | `deepallo` (`hybrid/learned_hybrid`) | **`0.2013`** | `0.7084` | `0.1942` | **`48.0%`** | `13/25` clean `0.0948` (`+0.2217` infl.) / `6/25` L0 `0.0957`; `R3 = 0.0000` | **Certified (`v3.3`)** |
| **Hybrid (`H-CC`, #1 Zero-ML)** | **B** | `apop` (`hybrid/classical_hybrid`) | `0.1550` | `0.7294` | `0.1689` | `32.0%` | **`25/25` zero-ML** (`0` leakage); `DCC = 48.0%`; `R3 = 0.0000` | **Certified (`v3.3`)** |
| **Hybrid (`H-CD`, #1 max-JI)** | **B** | `deeppocket` (`hybrid/learned_hybrid`, `lab-pro6000`) | `0.1477` | `0.7217` | **`0.2034`** | `40.0%` | `14/25` clean `0.1347` / `6/25` L0 `0.1398`; `DCA = 40.0%` | **Certified (`v3.3`)** |
| **Quantum Propagation** | **A / B** | *Next (`H_chem`, CTQW / ENAQT-Thermo)* | — | — | — | — | Planned (`src/allostery/quantum/`, introduced in Stage 2) | **Next** (Stage 2–3) |

---

## 4-Paradigm Champions Head-to-Head (`m = 6`, `m_global = 50`)

Champions are selected strictly by Full `v1.1` `tier1_dev` (`n = 25`) mean `PR-AUC` within each of the 4 formal paradigms: **Classical** = `pykvfinder` (`0.1260`), **Traditional ML** = `fpocket_drug_score` (`0.1688`), **Deep Learning** = `seq2pocket_cbs` (`0.1816`), **Hybrid** = `deepallo` (`0.2013`). Verbatim from [hybrid_tier1_comparisons.json](results/hybrid_tier1_comparisons.json):

| Pair (`Full n = 25`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=6)` | `p_Holm_global (M=50)` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict | Shared ZL (`N_clean/25`: `ΔPR`, `p_two-sided`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `trad_vs_classical` | `fpocket_drug_score` vs `pykvfinder` | +0.0428 | 0.6528 | 1.0000 | 1.0000 | -0.0157 | +0.0349 | True | `NOT_SUPERIOR` | `14/25`: +0.0414 (0.9515) |
| `dl_vs_classical` | `seq2pocket_cbs` vs `pykvfinder` | +0.0555 | 0.3810 | 1.0000 | 1.0000 | -0.0311 | +0.0518 | False | `NOT_SUPERIOR` | `18/25`: +0.0468 (0.6095) |
| `hybrid_vs_classical` | `deepallo` vs `pykvfinder` | +0.0752 | 0.1073 | 0.6439 | 1.0000 | -0.0229 | +0.0748 | False | `NOT_SUPERIOR` | `13/25`: -0.0372 (0.3054) |
| `dl_vs_trad` | `seq2pocket_cbs` vs `fpocket_drug_score` | +0.0127 | 0.8532 | 1.0000 | 1.0000 | -0.0154 | +0.0169 | False | `NOT_SUPERIOR` | `11/25`: +0.0792 (0.7646) |
| `hybrid_vs_trad` | `deepallo` vs `fpocket_drug_score` | +0.0324 | 0.7510 | 1.0000 | 1.0000 | -0.0072 | +0.0398 | False | `NOT_SUPERIOR` | `11/25`: -0.1277 (0.0244) |
| `hybrid_vs_dl` | `deepallo` vs `seq2pocket_cbs` | +0.0197 | 0.6528 | 1.0000 | 1.0000 | +0.0082 | +0.0229 | False | `NOT_SUPERIOR` | `9/25`: -0.1142 (0.3594) |

### Committed 4-Paradigm Benchmark Artifacts (`v1.1` / `evalpipe 0.4.0`)

- **Pure Classical Physics (`26` active + `2` controls; [scripts/run_classical_baselines.py](../scripts/run_classical_baselines.py)):** [classical_physics.md](benchmarks/classical_physics.md) · [summary](results/classical_tier1_summary.json) · [comparisons](results/classical_tier1_comparisons.json) · [ablations](results/classical_tier1_ablations.json)
- **Pure Traditional ML (`3` solvers; [scripts/run_learned_baselines.py](../scripts/run_learned_baselines.py)):** [traditional_ml.md](benchmarks/traditional_ml.md) · [summary](results/traditional_ml_tier1_summary.json) · [comparisons](results/traditional_ml_tier1_comparisons.json) · [ablations](results/traditional_ml_tier1_ablations.json)
- **Pure Deep Learning (`13` solvers incl. `af2bind`; [scripts/run_learned_baselines.py](../scripts/run_learned_baselines.py)):** [deep_learning.md](benchmarks/deep_learning.md) · [summary](results/deep_learning_tier1_summary.json) · [comparisons](results/deep_learning_tier1_comparisons.json) · [ablations](results/deep_learning_tier1_ablations.json)
- **Hybrid Methods (`8` active solvers across `H-CC`/`H-CM`/`H-CD`/`H-MD`; [scripts/run_hybrid_baselines.py](../scripts/run_hybrid_baselines.py)):** [hybrid_methods.md](benchmarks/hybrid_methods.md) · [summary](results/hybrid_tier1_summary.json) · [comparisons](results/hybrid_tier1_comparisons.json) · [ablations](results/hybrid_tier1_ablations.json)
- **Unified Rigid-Negative Calibration (`46` non-detrended solvers):** [rigid_negatives_calibration.json](results/rigid_negatives_calibration.json)
- **Falsification Ledger & Field Synthesis:** [negative_results.md](negative_results.md) (`NR-000`–`NR-006`) · [baseline_synthesis_and_open_problems.md](../docs/theory/baseline_synthesis_and_open_problems.md)

---

## Active Research Roadmap

| Stage | Milestone | Status | Primary Benchmark Tier |
| :--- | :--- | :---: | :--- |
| **Foundation (`v1.1`)** | Locked `v1.1` 4-tier benchmark (`25/25/7/14`), `evalpipe 0.4.0` (`Protocol v3.3`), `H-01`–`H-21` audit fixes, Policy D2 4-paradigm taxonomy | **Certified (`v3.3`)** | `tier1_dev` (`n = 25`) |
| **Pure Classical Baselines** | `26` zero-ML solvers + `2` controls across 4 pure-classical modules ([classical_physics.md](benchmarks/classical_physics.md)) | **Certified (`v3.3`)** | `tier1_dev` (`n = 25`) |
| **Pure ML / DL & Hybrid (`4th Paradigm`)** | `3` Traditional ML ([traditional_ml.md](benchmarks/traditional_ml.md)), `13` Deep Learning ([deep_learning.md](benchmarks/deep_learning.md)), `8` Hybrid ([hybrid_methods.md](benchmarks/hybrid_methods.md)) | **Certified (`v3.3`)** | `tier1_dev` (`n = 25` + `L2/L3` + `Strict-L0`) |
| **Stage 2–3** | Quantum & coherent propagation (`H_chem`, CTQW / ENAQT-Thermo, vibrational coupling) | **Next** | `tier1_dev` (`n = 25`) |
| **Stage 4–5** | Graph coarsening (Schur/Kron, Galerkin) & NISQ / Early-FTQC hardware realism | Planned | `tier1_dev` (`n = 25`) |
| **Stage 6** | Hybrid priors, 3D interpretability, one-shot holdout (`tier2_holdout`) & Challenge panel (`tier3_challenge`) | Planned | `tier2_holdout` / `tier3_challenge` |

---

## Stage 2+ Extension Contract (Registering New Paradigms & Self-Developed Solvers)

Every future self-developed method (e.g., Stage 2–3 quantum propagation, Stage 4–5 coarsened/hardware-aware solvers, or Stage 6 quantum-hybrid priors) registers into `experiments/` through one uniform, SSOT-preserving contract:

1. **Develop & Certify Strictly on `tier1_dev` (`n = 25`):** Prototype in `submissions/<method>/` (or promote to `src/allostery/<paradigm>/<module>.py` with 1-to-1 mirrored tests), write full raw `evalpipe 0.4.0` runs strictly to gitignored `outputs/runs/<paradigm>/`, and pass `SE(3) + Permutation` invariance (`--verify-invariance`), uniform `900.0 s` timeout, zero-MD-at-inference, and `ml-leakage-audit` (when `uses_external_ml = True`). Never touch `tier2_holdout` or `tier3_challenge` before Stage 6 one-shot evaluation.
2. **Distill Compact Machine-Verifiable JSONs (`<= 250 KB` Each):** Commit exactly three compact distilled files per new paradigm under `experiments/results/`:
   - `experiments/results/<paradigm>_tier1_summary.json`
   - `experiments/results/<paradigm>_tier1_comparisons.json` (native `evalpipe compare` vs. Track A `random_noise` / `essa_track_a` and Track B `pykvfinder` / `fpocket_volume` / `p2rank`, reporting both `m_paradigm` and `m_global` Holm–Bonferroni)
   - `experiments/results/<paradigm>_tier1_ablations.json` (synthetic `R1 -> R3` degradation + `aux_rigid_negatives` calibration)
   - Append the solver's `evalpipe specificity` calibration record to [rigid_negatives_calibration.json](results/rigid_negatives_calibration.json). Every committed file under `experiments/` MUST stay strictly `<= 256,000` bytes (`250 KB`).
3. **Maintain One Living Paradigm Report:** Create or update a single semantically named living report `experiments/benchmarks/<paradigm>.md` (e.g., `quantum_propagation.md` — never versioned or process filename stems, repo-relative links only) whose every numeric cell matches `experiments/results/<paradigm>_tier1_*.json` with `0` discrepancies.
4. **Sync Executive Dashboard & Permanent Falsification Ledger:** Add the paradigm's champion row and paired head-to-head comparisons to this file (`experiments/README.md`), permanently record every falsified hypothesis, scaling wall, or negative ablation as `NR-XXX` in [negative_results.md](negative_results.md), and verify `make check-ci` passes cleanly.
