# Cross-Paradigm Executive Leaderboard & Research Progress Hub

This directory is the committed **Single Source of Truth (SSOT)** research ledger for **Allosteric Sites** (`v0.7.0` | `evalpipe 0.5.1` | `Protocol v3.4` | locked `v1.2` benchmark suite). It stores living paradigm benchmark reports, compact machine-verifiable result summaries (`<= 150 KB` per JSON, strictly under the `250 KB` repository cap), and the permanent negative-results & falsification ledger, while bulky per-solver raw `evalpipe` runs and unified comparisons remain in gitignored `outputs/runs/`.

---

## Directory Structure

| Path | What Belongs Here (Committed in Git) | What Does **NOT** Belong Here |
| :--- | :--- | :--- |
| [benchmarks/](benchmarks/) | Living 4-paradigm benchmark reports ([classical_physics.md](benchmarks/classical_physics.md), [traditional_ml.md](benchmarks/traditional_ml.md), [deep_learning.md](benchmarks/deep_learning.md), [hybrid_methods.md](benchmarks/hybrid_methods.md)) | Temporary drafts, versioned filenames, or unverified runs |
| [results/](results/) | Compact, machine-verifiable summary JSONs (`<= 150 KB` each) distilled from full `evalpipe` evaluations, plus [cross_paradigm_champions.json](results/cross_paradigm_champions.json) | Bulky per-solver raw run JSONs (`> 1 MB` total — store those in gitignored `outputs/runs/`) |
| [negative_results.md](negative_results.md) | Permanent ledger of falsified hypotheses, harness/dataset audits, and Day-1 fidelity lessons (`NR-000`–`NR-007`) | Never delete or bury negative results |

---

## Live Benchmark Ceilings (`v1.2` `tier1_dev`, `n = 25`, $N_{\text{eff}} = 24$, `evalpipe 0.5.1` / `Protocol v3.4`, `beta = 0.5`)

Across all **50 active `v1.2` solvers** (`25` Pure Classical + `2` Sanity Controls, `3` Traditional ML, `13` Pure Deep Learning, and `7` Formal Hybrid across `H-CC`/`H-CM`/`H-CD`/`H-MD`), **1,250 / 1,250 (`100.0%`)** evaluations completed with **0 failures** (`0` stalls, `0` compute-ceiling kills, `0` crashes, `0` degenerate collapses) and **50 / 50 (`100.0%`)** passed `SE(3) + Permutation` invariance (`max_abs_score_drift <= 6.28e-11 << 1e-6`).

- **vs. Track B Pure Classical #1 (`pykvfinder` = `0.1468`):** **Zero (`0 / 48`)** active non-control solvers achieve `SUPERIOR` under one-sided step-down Holm–Bonferroni (`m_paradigm` or `m_global = 48`) on Full `tier1_dev`, `L2/L3-clean`, or `Strict-L0`.
- **vs. Track B Pure Classical #2 (`fpocket_volume` = `0.1304`):** **`af2bind`** (Pure DL, external GPU worker) achieves the **sole within-paradigm `SUPERIOR` verdict** on Full `v1.2` `tier1_dev` (`ΔPR-AUC = +0.0629`, `p_1sided = 0.0021`, `p_Holm (m=13) = 0.0271`, `ΔAUROC = +0.1257`, nonparametric prevalence check PASS), while remaining `NOT_SUPERIOR` under global multiplicity (`p_Holm_global (M=48) = 0.1002`), on its `22/25` `L2/L3-clean` subset (`p_Holm = 0.0916`), and vs `pykvfinder` (`ΔPR-AUC = +0.0465`, `p_1sided = 0.0865`).

| Paradigm | Track | Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` (`Sym-Top5`) | Zero-Leakage (`L2/L3` / `Strict-L0`), `R2`/`R3` & Specificity Notes | Status |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- | :--- |
| **Pure Classical** *(Fixed-Graph)* | **A** | `essa_track_a` (`classical/elastic_networks`) | `0.0770` | `0.5887` | `0.1036` | `16.0%` (`16.0%`) | `25/25` 0-ML; `R2 = 0.0678`, `R3 = 0.0663` (`0%` fail); `0/11` `SUPERIOR` vs `random_noise` (`0.0546`) | **Certified (`v3.4`)** |
| **Pure Classical** *(Track B #1)* | **B** | `pykvfinder` (`classical/cavity_geometry`) | `0.1468` | `0.6977` | `0.1706` | `28.0%` (`28.0%`) | `25/25` 0-ML; Cryptic `0.2111`; NatJI `0.1949 (21/25)`; `R2 = 0.0614`, `R3 = 0.0000` | **Certified (`v3.4`)** |
| **Pure Classical** *(Voronoi Ref.)* | **B** | `fpocket_volume` (`classical/cavity_geometry`) | `0.1304` | `0.6195` | `0.1349` | `24.0%` (`24.0%`) | `25/25` 0-ML; `DCA = 24.0%`, `DCC = 36.0%`; `R2 = 0.0692`, `R3 = 0.0000` | **Certified (`v3.4`)** |
| **Pure Traditional ML** *(#1 Full)* | **B** | `fpocket_drug_score` (`ml/pocket_descriptors`) | `0.1618` | `0.6547` | `0.1936` | `32.0%` (`32.0%`) | `post-2010` (`11/25`): `0.2107`; `p2rank` `0.1448` (**#1 Top-5 `44.0%`**; `23/25` clean `0.1443`) | **Certified (`v3.4`)** |
| **Pure Deep Learning** *(#1 Full & ZL)* | **B** | `grasp` (`dl/geometric_gnn`) | `0.2452` | `0.6876` | `0.1588` | `32.0%` (`32.0%`) | `15/25` clean `0.2195` (`+0.0644` infl.) / `4/25` L0 `0.1621`; `R2 = 0.0884`, `R3 = 0.0000` | **Certified (`v3.4`)** |
| **Pure Deep Learning** *(#1 AUROC / `SUPERIOR` vs `fpv`)* | **B** | `af2bind` (`dl/plm_foundation`, external GPU worker) | `0.1933` | `0.7452` | `0.1512` | `28.0%` (`32.0%`) | `22/25` clean `0.1820` / `12/25` L0 `0.1519`; **`R2 = 0.2031`**; `Size-Resid = 0.7714` | **Certified (`v3.4`)** |
| **Pure Deep Learning** *(#2 Full, Heavy Leakage)* | **B** | `unisite_3d` (`dl/geometric_gnn`) | `0.2322` | `0.7429` | `0.1850` | `28.0%` (`32.0%`) | `8/25` clean `0.1048` (`+0.1872` infl.) / `2/25` L0 `0.0620`; `seq2pocket` `R3 = 0.1923` (#1 `R3`) | **Certified (`v3.4`)** |
| **Hybrid (`H-MD`, #1 Raw Hybrid)** | **B** | `deepallo` (`hybrid/learned_hybrid`) | `0.2372` | `0.6882` | `0.1979` | `40.0%` (`40.0%`) | `10/25` clean `0.1262` (**`+0.1849` infl.**) / `6/25` L0 `0.1102`; `R2 = 0.1483`, `R3 = 0.0000` | **Certified (`v3.4`)** |
| **Hybrid (`H-CD`, #1 `max-JI@5`)** | **B** | `deeppocket` (`hybrid/learned_hybrid`, external GPU worker) | `0.1692` | `0.6522` | `0.2041` | `40.0%` (`40.0%`) | `15/25` clean `0.1648` / `4/25` L0 `0.1020`; **NatJI `0.2801 (16/25)`**; `DCA = 44.0%` | **Certified (`v3.4`)** |
| **Hybrid (`H-CC`, #1 Zero-ML)** | **B** | `apop` (`hybrid/classical_hybrid`) | `0.1571` | `0.6605` | `0.1722` | `28.0%` (`28.0%`) | **`25/25` 0-ML** (`0` leakage); NatJI `0.2578 (17/25)`; `ifsite` (`0.1316`) leads Specificity (`Size-Resid = 0.8143`) | **Certified (`v3.4`)** |
| **Quantum Propagation** | **A / B** | *Next (`H_chem`, CTQW / ENAQT-Thermo)* | — | — | — | — | Planned (`src/allostery/quantum/`, introduced in Stage 2) | **Next** (Stage 2–3) |

---

## 4-Paradigm Champions Head-to-Head (`m = 6`, `m_global = 48`)

This table is the sole canonical home of the cross-paradigm champions head-to-head comparison. Champions are selected strictly by Full `v1.2` `tier1_dev` (`n = 25`) mean `PR-AUC` within each of the 4 formal paradigms: **Classical** = `pykvfinder` (`0.1468`), **Traditional ML** = `fpocket_drug_score` (`0.1618`), **Deep Learning** = `grasp` (`0.2452`), **Hybrid** = `deepallo` (`0.2372`). Verbatim from [cross_paradigm_champions.json](results/cross_paradigm_champions.json):

| Pair (`Full n = 25`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=6)` | `p_Holm_global (M=48)` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict | Shared ZL (`N_clean/25`: `ΔPR`, `p_1sided`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `trad_vs_classical` | `fpocket_drug_score` vs `pykvfinder` | +0.0150 | 0.1905 | 1.0000 | 1.0000 | -0.0429 | -0.0086 | True | `NOT_SUPERIOR` | `11/25`: +0.0206 (0.3188) |
| `dl_vs_classical` | `grasp` vs `pykvfinder` | +0.0984 | 0.0159 | 0.0954 | 0.7634 | -0.0101 | +0.1087 | False | `NOT_SUPERIOR` | `15/25`: +0.0814 (0.1384) |
| `hybrid_vs_classical` | `deepallo` vs `pykvfinder` | +0.0904 | 0.0137 | 0.0824 | 0.6595 | -0.0095 | +0.0806 | False | `NOT_SUPERIOR` | `10/25`: -0.0365 (1.0000) |
| `dl_vs_trad` | `grasp` vs `fpocket_drug_score` | +0.0834 | 0.1833 | 1.0000 | 1.0000 | +0.0328 | +0.1173 | False | `NOT_SUPERIOR` | `8/25`: +0.0261 (1.0000) |
| `hybrid_vs_trad` | `deepallo` vs `fpocket_drug_score` | +0.0754 | 0.1436 | 0.8617 | 1.0000 | +0.0335 | +0.0891 | False | `NOT_SUPERIOR` | `8/25`: -0.1136 (1.0000) |
| `hybrid_vs_dl` | `deepallo` vs `grasp` | -0.0081 | 1.0000 | 1.0000 | 1.0000 | +0.0006 | -0.0282 | True | `NOT_SUPERIOR` | `8/25`: -0.1123 (1.0000) |

### Committed 4-Paradigm Benchmark Artifacts (`v1.2` / `evalpipe 0.5.1`)

All four paradigms are executed and distilled via the unified registry-driven runner [scripts/run_benchmarks.py](../scripts/run_benchmarks.py):

- **Pure Classical Physics (`25` active + `2` controls):** [classical_physics.md](benchmarks/classical_physics.md) · [summary](results/classical_tier1_summary.json) · [comparisons](results/classical_tier1_comparisons.json) · [ablations](results/classical_tier1_ablations.json)
- **Pure Traditional ML (`3` solvers):** [traditional_ml.md](benchmarks/traditional_ml.md) · [summary](results/traditional_ml_tier1_summary.json) · [comparisons](results/traditional_ml_tier1_comparisons.json) · [ablations](results/traditional_ml_tier1_ablations.json)
- **Pure Deep Learning (`13` solvers incl. `af2bind`):** [deep_learning.md](benchmarks/deep_learning.md) · [summary](results/deep_learning_tier1_summary.json) · [comparisons](results/deep_learning_tier1_comparisons.json) · [leakage comparisons](results/deep_learning_tier1_leakage_comparisons.json) · [ablations](results/deep_learning_tier1_ablations.json)
- **Hybrid Methods (`7` active solvers across `H-CC`/`H-CM`/`H-CD`/`H-MD`):** [hybrid_methods.md](benchmarks/hybrid_methods.md) · [summary](results/hybrid_tier1_summary.json) · [comparisons](results/hybrid_tier1_comparisons.json) · [ablations](results/hybrid_tier1_ablations.json)
- **Cross-Paradigm Champions & Specificity Ranking (`44` non-detrended solvers on size-matched `v1.2` `aux_rigid_negatives` `n = 14`, med `776.0 aa`, `85.7%` `Asm1` oligomers):** [cross_paradigm_champions.json](results/cross_paradigm_champions.json)
- **Falsification Ledger & Companion Scientific Docs:** [negative_results.md](negative_results.md) (`NR-000`–`NR-007`) · [baseline_findings_and_gaps.md](../docs/theory/baseline_findings_and_gaps.md) · [tier1_biophysical_atlas.md](../docs/theory/tier1_biophysical_atlas.md) · [biophysical_foundations.md](../docs/theory/biophysical_foundations.md) · [literature_survey.md](../docs/theory/literature_survey.md) · [benchmark_target_catalog.md](../docs/background/benchmark_target_catalog.md)

---

## Active Research Roadmap

| Stage | Milestone | Status | Primary Benchmark Tier |
| :--- | :--- | :---: | :--- |
| **Foundation (`v1.2`)** | Locked `v1.2` 4-tier benchmark (`25/25/7/14`, zero-waiver structural/stoichiometry/homology purity gates, `0/1,773` leakage), `evalpipe 0.5.1` (`Protocol v3.4`), CPU-progress watchdog (`300 s` stall / `7,200 s` ceiling), one-sided superiority Holm, co-primary `Size-Resid SepAUROC`, `R1->R2` Cβ ablations | **Certified (`v3.4`)** | `tier1_dev` (`n = 25`) |
| **Pure Classical Baselines** | `25` zero-ML solvers + `2` controls across 4 pure-classical modules ([classical_physics.md](benchmarks/classical_physics.md)) | **Certified (`v3.4`)** | `tier1_dev` (`n = 25`) |
| **Pure ML / DL & Hybrid (`4th Paradigm`)** | `3` Traditional ML ([traditional_ml.md](benchmarks/traditional_ml.md)), `13` Deep Learning ([deep_learning.md](benchmarks/deep_learning.md)), `7` Hybrid ([hybrid_methods.md](benchmarks/hybrid_methods.md)) | **Certified (`v3.4`)** | `tier1_dev` (`n = 25` + `L2/L3` + `Strict-L0`) |
| **Stage 2–3** | Quantum & coherent propagation (`H_chem`, CTQW / ENAQT-Thermo, vibrational coupling) | **Next** | `tier1_dev` (`n = 25`) |
| **Stage 4–5** | Graph coarsening (Schur/Kron, Galerkin) & NISQ / Early-FTQC hardware realism | Planned | `tier1_dev` (`n = 25`) |
| **Stage 6** | Hybrid priors, 3D interpretability, one-shot holdout (`tier2_holdout`, `m = 1–3` pre-registered family) & Challenge panel (`tier3_challenge`) | Planned | `tier2_holdout` / `tier3_challenge` |

---

## Stage 2+ Extension Contract (Registering New Paradigms & Self-Developed Solvers)

Every future self-developed method (e.g., Stage 2–3 quantum propagation, Stage 4–5 coarsened/hardware-aware solvers, or Stage 6 quantum-hybrid priors) registers into `experiments/` through one uniform, SSOT-preserving contract:

1. **Develop & Certify Strictly on `tier1_dev` (`n = 25`):** Prototype in `submissions/<method>/` (or promote to `src/allostery/<paradigm>/<module>.py` with 1-to-1 mirrored tests), write full raw `evalpipe 0.5.1` runs strictly to gitignored `outputs/runs/<paradigm>/`, and pass `SE(3) + Permutation` invariance (`--verify-invariance <= 1e-6`), CPU-progress liveness watchdog (`300 s` stall / `7,200 s` compute ceiling), zero-MD-at-inference, and `ml-leakage-audit` (when `uses_external_ml = True`). Never touch `tier2_holdout` or `tier3_challenge` before Stage 6 one-shot evaluation.
2. **Distill Compact Machine-Verifiable JSONs (`<= 150 KB` Target, Strictly `<= 250 KB` Cap):** Run [scripts/run_benchmarks.py](../scripts/run_benchmarks.py) to commit uniform compact distilled files per paradigm under `experiments/results/`:
   - `experiments/results/<paradigm>_tier1_summary.json` (including `oracle_ceiling_max_ji`, `symmetry_collapsed_top5`, `native_pocket_max_ji_top5`, and `median_runtime_sec`/`mean_runtime_sec`)
   - `experiments/results/<paradigm>_tier1_comparisons.json` (native `evalpipe 0.5.1 compare` vs. Track A `random_noise` / `essa_track_a` and Track B `pykvfinder` / `fpocket_volume` / `p2rank`, reporting one-sided superiority Holm `m_paradigm` and `m_global`, directional `ΔAUROC >= 0`, nonparametric prevalence neutrality, and `SEED_REGIME_UNCOMPARABLE` guards; split zero-leakage into `<paradigm>_tier1_leakage_comparisons.json` when needed to stay `<= 150 KB`)
   - `experiments/results/<paradigm>_tier1_ablations.json` (synthetic `R1 -> R2` Cβ + `R1 -> R3` Cα degradation + `aux_rigid_negatives` specificity calibration using unified `adaptive_far`)
   - Update [cross_paradigm_champions.json](results/cross_paradigm_champions.json) with the paradigm's champion head-to-head entries and specificity ranking row. Every committed file under `experiments/` MUST stay strictly `<= 256,000` bytes (`250 KB`).
3. **Maintain One Living Paradigm Report:** Create or update a single semantically named living report `experiments/benchmarks/<paradigm>.md` (e.g., `quantum_propagation.md` — never versioned or process filename stems, repo-relative links only) whose every numeric cell matches `experiments/results/<paradigm>_tier1_*.json` with `0` discrepancies.
4. **Sync Executive Dashboard & Permanent Falsification Ledger:** Add the paradigm's champion row and paired head-to-head comparisons to this file (`experiments/README.md`), permanently record every falsified hypothesis, scaling wall, or negative ablation as `NR-XXX` in [negative_results.md](negative_results.md), and verify `make check-ci` passes cleanly.
