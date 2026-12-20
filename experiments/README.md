# Cross-Paradigm Executive Leaderboard & Research Progress Hub

This directory is the committed **Single Source of Truth (SSOT)** research ledger for **Allosteric Sites** (`v1.0.0` | `evalpipe 0.6.0` | `Protocol v3.5` | schema `v4.0.0` | locked `v1.3` 5-manifest benchmark suite). It stores living 5-paradigm benchmark reports, `29` Pydantic-validated schema `v4.0.0` compact result summaries (each strictly under the `250 KiB (256,000 bytes)` repository cap), the collaborative Stage 2+ research workspace (`research/`), and the permanent negative-results & falsification ledger, while bulky per-solver raw `evalpipe` runs remain in gitignored `outputs/runs/`.

---

## Directory Structure

| Path | Epistemic Role (Committed in Git) | What Does **NOT** Belong Here |
| :--- | :--- | :--- |
| [benchmarks/](benchmarks/) | Certified living 5-paradigm benchmark reports ([classical_physics.md](benchmarks/classical_physics.md), [traditional_ml.md](benchmarks/traditional_ml.md), [deep_learning.md](benchmarks/deep_learning.md), [hybrid_methods.md](benchmarks/hybrid_methods.md), [quantum.md](benchmarks/quantum.md)) | Temporary drafts, versioned filenames, or unverified runs |
| [results/](results/) | `29` Pydantic-validated schema `v4.0.0` compact JSONs (`<= 250 KiB (256,000 bytes)` each) across panel-separated files (`*_tier1_summary.json`, `*_tier1_comparisons.json`, `*_tier1_leakage_comparisons.json`, `*_tier1_ablations.json`, `*_aux_rigid_specificity.json`, `*_aux_kinase_summary.json`) and [cross_paradigm_tier1_champions.json](results/cross_paradigm_tier1_champions.json) | Bulky per-solver raw run JSONs (store those in gitignored `outputs/runs/`) |
| [research/](research/) | Collaborative Stage 2+ WIP proposals, pre-registered hypothesis roadmaps ([quantum_solution_roadmap.md](research/quantum_solution_roadmap.md)), and exploratory sweep notes (`Status: ACTIVE_PROPOSAL \| WIP \| GRADUATED \| FALSIFIED`, `<= 250 KiB (256,000 bytes)`) | Duplicated certified leaderboard tables, versioned stems, or raw run dumps |
| [negative_results.md](negative_results.md) | Permanent ledger of falsified scientific hypotheses, scaling walls, and baseline fidelity lessons (`NR-000`–`NR-008`) | Never delete or bury negative results |

---

## Live 5-Paradigm Benchmark Ceilings (`v1.3` `tier1_dev`, `n = 27`, `evalpipe 0.6.0` / `Protocol v3.5`, `beta = 0.5`)

Across all **44 active `v1.3` solvers** (`18` Pure Classical + `2` Sanity Controls, `3` Traditional ML, `13` Pure Deep Learning, `7` Formal Hybrid across `H-CC`/`H-CM`/`H-CD`/`H-MD`/`H-CMD`, and `1` Pure Quantum; `m_global = 42` active non-control baselines, plus `6` quarantined PAVA-detrended ablation companions in `ablation_registry`), **`1,187 / 1,188` (`99.92%`)** `tier1_dev` evaluations completed cleanly (`1` upstream `bagpype` `UnusualHydrogenError` on `1WCF_5KDF_6RU`, strictly penalized under fixed-denominator accounting; `0` stalls, `0` compute-ceiling kills, `0` degenerate collapses), **`792 / 792` (`100.0%`)** `aux_kinase_allostery` evaluations succeeded, and **`50 / 50` (`100.0%`, active + ablation)** passed `SE(3) + Permutation` invariance on both `residue_scores` and `connectivity_matrix` (distilled 10-decimal summary: `max_abs_score_drift <= 1.00e-10` on `tier1_dev` and `<= 2.98e-08` on `aux_kinase_allostery`, `max_cmat_drift = 0.00e+00`; raw pre-rounding maxima: `max_abs_score_drift = 1.08e-10` [`sbsmma`, `tier1_dev`] and `max_abs_cmat_drift <= 9.30e-16` [`tier1_dev`] / `<= 2.81e-15` [`aux_kinase_allostery`, `enm_prs_anm`, machine epsilon], all `<< 1e-6` threshold).

- **vs. Track B Pure Classical #1 (`pykvfinder` = `0.1472`), #2 (`fpocket_volume` = `0.1207`), & `p2rank` (`0.1271`):** **Zero (`0 / 42`)** active non-control solvers achieve `SUPERIOR` under one-sided step-down Holm–Bonferroni (`m_paradigm` or `m_global = 42`) on Full `tier1_dev`, `L2/L3`-clean, or `Strict-L0`.
- **Track A vs. Sanity Controls:** **`0 / 7`** active Track A classical solvers achieve `SUPERIOR` against `random_noise` (`0.0546`; `rin_betweenness = 0.0846`, `Δ = +0.0299`, `p_Holm = 0.0151`, missing the `+0.03` effect floor by `0.0001`). Against repaired seeded `naive_proximity` (`0.0318`, oligomeric centroid collapse fixed), **`bond_to_bond_track_a`** (`0.0679`) achieves **`SUPERIOR`** (`ΔPR-AUC = +0.0361`, `p_Holm = 0.0000`, `p_Holm_global (M=42) = 0.0002`, `r_rb = +0.8836`).
- **5-Paradigm Champions Head-to-Head (`m = 10`, `m_global = 42`):** **Zero (`0 / 10`)** cross-paradigm pairs achieve `SUPERIOR` under within-family or global Holm–Bonferroni correction.

| Paradigm | Track | Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | Zero-Leakage (`L2/L3` / `Strict-L0`), `R2`/`R3`, Specificity & Kinase Notes | Status |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- | :--- |
| **Pure Classical** *(Track A #1)* | **A** | `rin_betweenness` | `0.0846` | `0.5897` | `0.0880` | `3.7%` (`7.4%`) | `27/27` 0-ML; Cryptic `0.1171`; `R2 = 0.0856`, `R3 = 0.0816` (`#1` Classical `R3`); Kinase `0.1077` | **Certified (`v3.5`)** |
| **Pure Classical** *(Track B #1)* | **B** | `pykvfinder` | `0.1472` | `0.7039` | `0.1585` | `29.6%` (`29.6%`) | `27/27` 0-ML; Cryptic `0.1975`; `C2A 11/27`; `R2 = 0.0644`, `R3 = 0.0000`; `ghecom` #1 `Size-Resid Z = 0.7677` (`0%` FAR); Kinase `0.1700` | **Certified (`v3.5`)** |
| **Pure Classical** *(Voronoi Ref.)* | **B** | `fpocket_volume` | `0.1207` | `0.6316` | `0.1053` | `22.2%` (`29.6%`) | `27/27` 0-ML; `Nat-Pkt JI@5 = 0.1714` (`33.3%`); `R2 = 0.0778`, `R3 = 0.0000`; Kinase `0.1174` | **Certified (`v3.5`)** |
| **Pure Traditional ML** *(#1 Full)* | **B** | `fpocket_drug_score` | `0.1603` | `0.6610` | `0.1823` | `33.3%` (`33.3%`) | `post-2010` (`12/27`): `0.2002`; **#1 overall `max-JI@5 = 0.1823`**; `p2rank` (`0.1271`, `C2A 13/27` #1, Kinase `0.2471`) | **Certified (`v3.5`)** |
| **Pure Deep Learning** *(#1 Full & ZL)* | **B** | `grasp` | `0.2158` | `0.6699` | `0.1455` | `29.6%` (`29.6%`) | `16/27` clean `0.1852` (`+0.0752` infl.) / `4/27` L0 `0.1581`; Cryptic **`0.3012`**; `R2 = 0.0771`, `R3 = 0.0000`; Kinase `0.3458` | **Certified (`v3.5`)** |
| **Pure Deep Learning** *(#1 AUROC & R3)* | **B** | `unisite_3d` | `0.1944` | `0.7217` | `0.1626` | `22.2%` (`29.6%`) | `8/27` clean `0.1048` (`+0.1274` infl.) / `2/27` L0 `0.0620`; **`R2 = R3 = 0.1944` (#1 overall `R3`)**; **#1 Kinase `0.3637`** | **Certified (`v3.5`)** |
| **Pure Deep Learning** *(Large-N ZL)* | **B** | `af2bind` | `0.1669` | `0.7194` | `0.1456` | `25.9%` (`29.6%`) | `24/27` clean `0.1534` / **`14/27` L0 `0.1452`**; `R2 = 0.1758` (`+0.0089` upstream behavior); `Size-Resid Z = 0.6532`; Kinase `0.1950` | **Certified (`v3.5`)** |
| **Hybrid (`H-CMD`, #1 Raw Hybrid)** | **B** | `deepallo` | `0.2087` | `0.6807` | `0.1799` | `40.7%` (`37.0%`) | `13/27` clean `0.1079` (**`+0.1944` infl.**) / `8/27` L0 `0.0653`; **#1 overall `Top-5 = 40.7%`**; `R2 = 0.1285`, `R3 = 0.0000` | **Certified (`v3.5`)** |
| **Hybrid (`H-CC`, #1 Zero-ML)** | **B** | `apop` | `0.1553` | `0.6634` | `0.1334` | `22.2%` (`22.2%`) | **`27/27` 0-ML** (beats every single-engine classical solver); `deeppocket` (`H-CD`) #1 `DCA = 33.3%` & Kinase `0.2990`; `ifsite` (`H-MD`) #2 `Size-Resid Z = 0.7609` | **Certified (`v3.5`)** |
| **Pure Quantum** *(Track B, `5B_Early_FTQC`)* | **B** | `ctqw_rin_mohtashim` | `0.0606` | `0.5165` | `0.0615` | `0.0%` (`0.0%`) | `27/27` 0-ML (`subspace_reference_sim`, `K<=16` Qiskit/Aer `15/15` PASS); **`R2 = R3 = 0.0606` exact**; **Kinase `0.1245` (`2.05×` lift)** | **Certified (`v3.5`)** |

---

## 5-Paradigm Champions Head-to-Head (`m = 10`, `m_global = 42`)

This table is the sole canonical home of the 5-paradigm champions head-to-head comparison. Champions are selected strictly by Full `v1.3` `tier1_dev` (`n = 27`) mean `PR-AUC` within each of the 5 MECE paradigms: **Classical** = `pykvfinder` (`0.1472`), **Traditional ML** = `fpocket_drug_score` (`0.1603`), **Deep Learning** = `grasp` (`0.2158`), **Hybrid** = `deepallo` (`0.2087`), **Quantum** = `ctqw_rin_mohtashim` (`0.0606`). Verbatim from [cross_paradigm_tier1_champions.json](results/cross_paradigm_tier1_champions.json):

| Pair (`Full n = 27`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=10)` | `p_Holm_global (M=42)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Bay `P(C>B)` / `P(ROPE)` | Verdict |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `traditional_ml_vs_classical` | `fpocket_drug_score` vs `pykvfinder` | +0.0132 | 0.3223 | 1.0000 | 1.0000 | +0.1058 | -0.0430 | -0.0070 | 0.3265 / 0.5625 | `NOT_SUPERIOR` |
| `deep_learning_vs_classical` | `grasp` vs `pykvfinder` | +0.0686 | 0.1011 | 0.9096 | 1.0000 | +0.2857 | -0.0341 | +0.0759 | 0.6775 / 0.3175 | `NOT_SUPERIOR` |
| `hybrid_vs_classical` | `deepallo` vs `pykvfinder` | +0.0615 | 0.0583 | 0.5834 | 1.0000 | +0.3492 | -0.0233 | +0.0624 | 0.8157 / 0.1195 | `NOT_SUPERIOR` |
| `quantum_vs_classical` | `ctqw_rin_mohtashim` vs `pykvfinder` | -0.0866 | 1.0000 | 1.0000 | 1.0000 | -0.7619 | -0.1874 | -0.0939 | 0.0000 / 0.1227 | `NOT_SUPERIOR` |
| `deep_learning_vs_traditional_ml` | `grasp` vs `fpocket_drug_score` | +0.0555 | 0.1932 | 1.0000 | 1.0000 | +0.1958 | +0.0089 | +0.0828 | 0.7730 / 0.1273 | `NOT_SUPERIOR` |
| `hybrid_vs_traditional_ml` | `deepallo` vs `fpocket_drug_score` | +0.0483 | 0.1450 | 1.0000 | 1.0000 | +0.2381 | +0.0197 | +0.0694 | 0.7555 / 0.0612 | `NOT_SUPERIOR` |
| `quantum_vs_traditional_ml` | `ctqw_rin_mohtashim` vs `fpocket_drug_score` | -0.0997 | 1.0000 | 1.0000 | 1.0000 | -0.6772 | -0.1445 | -0.0869 | 0.0000 / 0.0932 | `NOT_SUPERIOR` |
| `hybrid_vs_deep_learning` | `deepallo` vs `grasp` | -0.0071 | 1.0000 | 1.0000 | 1.0000 | +0.0159 | +0.0108 | -0.0134 | 0.4133 / 0.0920 | `NOT_SUPERIOR` |
| `quantum_vs_deep_learning` | `ctqw_rin_mohtashim` vs `grasp` | -0.1552 | 1.0000 | 1.0000 | 1.0000 | -0.6720 | -0.1534 | -0.1698 | 0.0000 / 0.0297 | `NOT_SUPERIOR` |
| `quantum_vs_hybrid` | `ctqw_rin_mohtashim` vs `deepallo` | -0.1481 | 1.0000 | 1.0000 | 1.0000 | -0.7513 | -0.1642 | -0.1563 | 0.0000 / 0.0018 | `NOT_SUPERIOR` |

---

## Cross-Platform Numerical Parity Gate (`local macOS ARM64` vs `remote Linux x86_64`)

This section is the sole canonical home of the Cross-Platform Numerical Parity verification across `local macOS ARM64` (Python 3.13) and `remote Linux x86_64` (Python 3.12). Fourteen representative solvers spanning all `5` paradigms were verified on `3` `tier1_dev` targets (`1SUG_1T49_892`, `1YGY_3DC2_SER` [`2,108 aa`], `4AVA_4AVB_CMP`; identical manifest SHA-256):
- **`11 / 11` Strict Non-`fpocket` Solvers PASS Across All 5 Paradigms:** `stt_kirchhoff` (`1.81e-12`), `qdgp_saarinen` (`3.89e-16`), `ctqw_rin_mohtashim` (`2.47e-15`), `sbsmma` (`1.70e-10`), `pykvfinder` (`0.00e+00`), `p2rank` (`0.00e+00`), `pesto` (`1.07e-06`), `unisite_3d` (`1.51e-05`), `pocketminer` (`6.85e-07`), `bindembed21` (`6.74e-07`), and `ifsite` (median `0.00e+00`, min $\rho = 0.999996$, `max|diff| = 3.64e-03` from float32 ULP tree-split steps in 40-LightGBM on ESM-IF1 embeddings).
- **`3` Upstream `fpocket 4.2.3` `libc rand()` Disclosures:** `fpocket` (`max|diff| = 1.436`, min $\rho = 0.9927$), `essa_fpocket` (`0.00e+00` on `1SUG`/`4AVA`, `6.128` on `n = 2,108` `1YGY`, min $\rho = 0.9903$), and `deepallo` (`2.89e-08` on `1SUG`, `2.79e-02` on `1YGY`, min $\rho = 0.9967$) reflect upstream `fpocket 4.2.3` calling C stdlib `rand()` (Linux `glibc` additive-feedback PRNG vs macOS Darwin/BSD Park–Miller LCG across 2,500 Monte Carlo volume draws) plus Qhull floating-point borderline flips on large oligomers. Upstream C source is preserved verbatim per upstream-fidelity policy; within-Linux determinism is exact (`inv = True`, `0.00e+00` drift), and **100% of official `v1.3` benchmark certification runs execute on one homogeneous Linux x86_64 host with zero cross-OS mixing**.

---

## Committed 5-Paradigm Benchmark Artifacts (`v1.3` / `evalpipe 0.6.0` / Schema `v4.0.0` — `29` JSONs)

All five paradigms are executed and distilled via the unified registry-driven runner [scripts/run_benchmarks.py](../scripts/run_benchmarks.py) into panel-separated schema `v4.0.0` compact JSONs (`<= 250 KiB (256,000 bytes)` each):

- **Pure Classical Physics (`18` active + `2` controls + `6` quarantined PAVA ablations):** [classical_physics.md](benchmarks/classical_physics.md) · [summary](results/classical_tier1_summary.json) · [comparisons](results/classical_tier1_comparisons.json) · [ablations](results/classical_tier1_ablations.json) · [specificity](results/classical_aux_rigid_specificity.json) · [aux kinase](results/classical_aux_kinase_summary.json)
- **Pure Traditional ML (`3` solvers):** [traditional_ml.md](benchmarks/traditional_ml.md) · [summary](results/traditional_ml_tier1_summary.json) · [comparisons](results/traditional_ml_tier1_comparisons.json) · [leakage comparisons](results/traditional_ml_tier1_leakage_comparisons.json) · [ablations](results/traditional_ml_tier1_ablations.json) · [specificity](results/traditional_ml_aux_rigid_specificity.json) · [aux kinase](results/traditional_ml_aux_kinase_summary.json)
- **Pure Deep Learning (`13` solvers):** [deep_learning.md](benchmarks/deep_learning.md) · [summary](results/deep_learning_tier1_summary.json) · [comparisons](results/deep_learning_tier1_comparisons.json) · [leakage comparisons](results/deep_learning_tier1_leakage_comparisons.json) · [ablations](results/deep_learning_tier1_ablations.json) · [specificity](results/deep_learning_aux_rigid_specificity.json) · [aux kinase](results/deep_learning_aux_kinase_summary.json)
- **Hybrid Methods (`7` active solvers across `H-CC`/`H-CM`/`H-CD`/`H-MD`/`H-CMD`):** [hybrid_methods.md](benchmarks/hybrid_methods.md) · [summary](results/hybrid_tier1_summary.json) · [comparisons](results/hybrid_tier1_comparisons.json) · [leakage comparisons](results/hybrid_tier1_leakage_comparisons.json) · [ablations](results/hybrid_tier1_ablations.json) · [specificity](results/hybrid_aux_rigid_specificity.json) · [aux kinase](results/hybrid_aux_kinase_summary.json)
- **Pure Quantum (`1` active Tier-1 baseline `ctqw_rin_mohtashim`):** [quantum.md](benchmarks/quantum.md) · [summary](results/quantum_tier1_summary.json) · [comparisons](results/quantum_tier1_comparisons.json) · [ablations](results/quantum_tier1_ablations.json) · [specificity](results/quantum_aux_rigid_specificity.json) · [aux kinase](results/quantum_aux_kinase_summary.json)
- **Cross-Paradigm Champions (`10` pairs, `m_global = 42`):** [cross_paradigm_tier1_champions.json](results/cross_paradigm_tier1_champions.json)
- **Active Research, Falsification Ledger & Scientific Docs:** [research/README.md](research/README.md) · [quantum_solution_roadmap.md](research/quantum_solution_roadmap.md) · [negative_results.md](negative_results.md) (`NR-000`–`NR-008`) · [baseline_findings_and_gaps.md](../docs/theory/baseline_findings_and_gaps.md) · [tier1_biophysical_atlas.md](../docs/theory/tier1_biophysical_atlas.md) · [biophysical_foundations.md](../docs/theory/biophysical_foundations.md) · [literature_survey.md](../docs/theory/literature_survey.md) · [benchmark_target_catalog.md](../docs/background/benchmark_target_catalog.md)

---

## Active Research Roadmap

| Stage | Milestone | Status | Primary Benchmark Tier |
| :--- | :--- | :---: | :--- |
| **Foundation (`v1.3`)** | Locked `v1.3` 5-manifest suite (`27/26/7/11/18` = `89` entries, `0/1,733` cross-tier leakage, `0/731` within-tier redundancy), `evalpipe 0.6.0` (`Protocol v3.5`), MECE 5-Paradigm + 12-subtype hybrid lattice, Two-Stage Quantum Invariance, `H*_ann` specificity, schema `v4.0.0` Pydantic-validated distillation | **Certified (`v3.5`)** | `tier1_dev` (`n = 27`) |
| **5-Paradigm Certified Baselines** | `44` active baselines (`18` Classical + `2` Controls, `3` Traditional ML, `13` Deep Learning, `7` Hybrid, `1` Pure Quantum; `m_global = 42`) + `6` quarantined PAVA ablations across all 5 living reports | **Certified (`v3.5`)** | `tier1_dev` (`n = 27`) + `aux_rigid` (`11`) + `aux_kinase` (`18`) |
| **Stage 2–3** | Novel orthosteric-seeded quantum & open-system propagators (`H1` `Q-AlloWalk-Chem`, `H2` `Q-ENAQT-Thermo`, `H5` `Q-Kirchhoff-Thermo`; see [quantum_solution_roadmap.md](research/quantum_solution_roadmap.md)) | **Next** | `tier1_dev` (`n = 27`) |
| **Stage 4–5** | Graph coarsening (`H3` Schur/Kron $K \le 16$, Galerkin) & `5A_NISQ` / `5B_Early_FTQC` hardware realism (`hardware_two_stage` invariance) | Planned | `tier1_dev` (`n = 27`) |
| **Stage 6** | Quantum-Hybrid priors (`H4` `Q-Hybrid-Prior` / `H6` `Q-CoVib-Ensemble` filling `H-CQ`/`H-MDQ`/`H-CMDQ` white space), 3D interpretability, one-shot holdout (`tier2_holdout`, `n = 26`, `m = 1–3`) & Challenge panel (`tier3_challenge`, `n = 7`) | Planned | `tier2_holdout` / `tier3_challenge` |

---

## Stage 2+ Extension Contract (Registering New Paradigms & Self-Developed Solvers)

Every future self-developed method (e.g., Stage 2–3 quantum propagation, Stage 4–5 coarsened/hardware-aware solvers, or Stage 6 quantum-hybrid `H-*Q` priors) registers into `experiments/` through one uniform, SSOT-preserving contract:

1. **Develop & Certify Strictly on `tier1_dev` (`n = 27`) & Auxiliary Panels (`aux_rigid_negatives`, `aux_kinase_allostery`):** Draft pre-registered proposals and sweep notes in [experiments/research/](research/README.md), prototype in `submissions/<method>/` (or promote to `src/allostery/<paradigm>/<module>.py` with 1-to-1 mirrored tests), write full raw `evalpipe 0.6.0` runs strictly to gitignored `outputs/runs/<paradigm>/`, and pass `SE(3) + Permutation` invariance on both scores and `connectivity_matrix` (`strict_deterministic <= 1e-6`, or `hardware_two_stage` for stochastic QPU/noisy simulator modes at `shots >= 1000`), 3-mode liveness watchdog (`cpu_progress` / `gpu_simulator` / `wall_clock`), zero-MD-at-inference, and ML leakage auditing (when `uses_external_ml = True`). Never touch `tier2_holdout` or `tier3_challenge` before Stage 6 one-shot evaluation.
2. **Distill Schema `v4.0.0` Compact JSONs (`<= 250 KiB (256,000 bytes)` Cap):** Run [scripts/run_benchmarks.py](../scripts/run_benchmarks.py) to commit uniform Pydantic-validated JSONs under `experiments/results/` (`*_tier1_{summary,comparisons,ablations}.json`, `*_tier1_leakage_comparisons.json` for ML-bearing paradigms, `*_aux_rigid_specificity.json`, `*_aux_kinase_summary.json`, and [cross_paradigm_tier1_champions.json](results/cross_paradigm_tier1_champions.json)). Every committed file under `experiments/` MUST stay strictly `<= 250 KiB (256,000 bytes)`.
3. **Maintain All 5 Required Living Paradigm Reports:** Update the single semantically named living report under `experiments/benchmarks/` (`classical_physics.md`, `traditional_ml.md`, `deep_learning.md`, `hybrid_methods.md`, `quantum.md` — all 5 strictly enforced by `scripts/repo_hygiene_check.py`; never versioned stems, repo-relative links only) with `0` discrepancies against `experiments/results/*.json`.
4. **Sync Executive Dashboard & Permanent Falsification Ledger:** Update headline tables here (`experiments/README.md`), permanently record every falsified hypothesis, scaling wall, or negative ablation as `NR-XXX` in [negative_results.md](negative_results.md), and verify `make check-all` passes cleanly.
