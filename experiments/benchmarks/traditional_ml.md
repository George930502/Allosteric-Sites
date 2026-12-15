# Pure Traditional Machine Learning Baselines — Benchmark Report (`evalpipe Protocol v3.4`, `v1.2`)

> **Status:** `V1.2_LOCKED` (`HARNESS_VERSION = 0.5.0` | `evalpipe Protocol v3.4` | `3 / 3` Solvers `25/25 ok` & `SE(3) + Permutation` Invariant | `uses_external_ml = True`)  
> **Scope & Provenance:** Complete benchmark of **3 pure Traditional ML** pocket predictors (hand-crafted geometric/physicochemical descriptors + classical PLS/GLM/Random Forest; zero neural networks). Evaluated strictly on locked `v1.2` `tier1_dev` (`n = 25`, `N_eff = 24`: `16` preformed, `9` cryptic; `25` all-atom `Tier R1`, `0` native `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `stall_timeout_sec = 300.0`, `timeout_sec = 7200.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.2` SHA-256 `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c` (`git_commit_sha = d8ebf9e`) | Compact Verified Results (`<= 250 KB`): [traditional_ml_tier1_summary.json](../results/traditional_ml_tier1_summary.json), [traditional_ml_tier1_comparisons.json](../results/traditional_ml_tier1_comparisons.json), [traditional_ml_tier1_ablations.json](../results/traditional_ml_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [classical_physics.md](classical_physics.md), [deep_learning.md](deep_learning.md), [hybrid_methods.md](hybrid_methods.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Pure Traditional ML Ceiling (`0 / 3` `SUPERIOR` vs. `pykvfinder` or `fpocket_volume`):** All 3 Traditional ML solvers complete **`25 / 25`** targets with `0.00e+00` SE(3)+permutation drift. **`fpocket_drug_score`** (Schmidtke & Barril 2010 GLM) leads Pure Traditional ML at **`PR-AUC = 0.1618`**, **`AUROC = 0.6547`**, **`max-JI@5 = 0.1936`**, **`Top-5 Hit = 32.0%`** (Native-Pocket JI@5 **`0.2771`** on `23/25`; vs `pykvfinder`: `ΔPR-AUC = +0.0150`, `p_1sided = 0.1905`, `p_Holm (m=3) = 0.5715`, `p_Holm_global (M=48) = 1.0000`, `NOT_SUPERIOR`). **`p2rank`** (`v2.5.1`) ranks #2 by PR-AUC (`0.1448`) while achieving **`AUROC = 0.7017`**, **`DCC <= 10 Å = 52.0%`**, and the **#1 overall `Top-5` (`44.0%`, Sym-Collapsed `44.0%`) across all 50 active solvers**. Fixed **`fpocket`** (`HEADER 0` PLS with negative-PLS background sentinel `min(pocket_scores) - 1.0`) reaches **`PR-AUC = 0.0792`**, **`AUROC = 0.6141`**, **`max-JI@5 = 0.1381`**, **`Top-5 = 20.0%`** (Sym-Collapsed `24.0%`).
2. **Temporal `post-2010` Proxy & Strict-L0 Zero-Leakage Resilience:** On the transparent `post-2010` deposition proxy (`11/25` `v1.2` targets with both apo & holo deposited after 2010-12-31), **`fpocket_drug_score`** rises to **`PR-AUC = 0.2107`** (`inflation = -0.0874`), and **`fpocket`** rises to **`0.0952`** (`inflation = -0.0286`), ruling out pre-2010 memorization. **`p2rank`** (corrected provenance `Crystal_Holo_CHEN11`) retains **`0.1443`** on `23/25` `L2/L3`-clean (`inflation = +0.0059`) and **`0.1189`** on `16/25` `Strict-L0`.
3. **`R1 -> R2` Cβ, `R1 -> R3` Cα & Size-Matched Specificity (`n = 14`):** Under synthetic `R1 -> R2` Cβ degradation, `fpocket_drug_score` (`-0.0867` to `0.0751`) and `p2rank` (`-0.0646` to `0.0802`) drop sharply while `fpocket` shifts to `0.1041` (`+0.0250`); all 3 fail `100.0%` (`0.0000`) under `R1 -> R3`. On size-matched `v1.2` `aux_rigid_negatives` (`med 776.0 aa`, `85.7%` `Asm1` oligomers), **`p2rank`** (`Size-Resid SepAUROC = 0.6686`, `Z_spatial = 0.6800`, `FAR = 21.4%`) and fixed **`fpocket`** (`Size-Resid = 0.6486`, `Z_spatial = 0.6086`, **`FAR = 14.3%`**) show strong specificity, whereas `fpocket_drug_score` sits near chance (`Size-Resid = 0.4714`, `FAR = 50.0%`).

### Mandatory Provenance, Wrapper & D3 Disclosures

- **`fpocket` Negative-PLS Background Sentinel Fix (`src/allostery/ml/pocket_descriptors.py`):** In `v1.1`, initializing background residues to `0.0` silently clipped `65.9%` of FPocket's negative `HEADER 0` PLS cavities into non-pocket background (`NR-007`). Two-pass parsing now initializes background to `min(pocket_scores) - 1.0` whenever any pocket has `p_score <= 0.0` (preserving `0.0` on all-positive proteins), faithfully preserving FPocket's exact cavity ranking without modifying any PLS coefficients.
- **Corrected `p2rank` Training-Source Provenance:** Updated `training_source` to `Crystal_Holo_CHEN11` (241 holo crystal PDBs from `rdk/p2rank-datasets/chen11.ds`, `23/25` `L2/L3`-clean, `16/25` `Strict-L0`).

---

## 1. Baselines Catalog & Provenance (3 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | Host | `R3` Policy | SE(3) Canon? |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: | :-: |
| `fpocket_drug_score` | **FPocket Druggability Score (GLM)** (Schmidtke & Barril, 2010) | *J. Med. Chem.* — `10.1021/jm100574m` | `pocket_descriptors` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | Logistic regression GLM (`HEADER 1`) trained on DCD/NRDD (post-2010 proxy `11/25` audited) | local | `unsupported` | `True` |
| `p2rank` | **P2Rank v2.5.1** (Krivak & Hoksza, 2018) | *J. Cheminform.* — `10.1186/s13321-018-0285-8` | `pocket_descriptors` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | 200-tree Random Forest over SAS surface-point physicochemical features (`Crystal_Holo_CHEN11`) | local | `unsupported` | `True` |
| `fpocket` | **FPocket Pocket Score (PLS)** (Le Guilloux et al., 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | `pocket_descriptors` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | Partial Least Squares (`HEADER 0`) on Voronoi alpha-sphere descriptors (negative-PLS sentinel fix; post-2010 proxy `11/25`) | local | `unsupported` | `True` |

---

## 2. Full `v1.2` `tier1_dev` (`n = 25`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Every metric below matches [traditional_ml_tier1_summary.json](../results/traditional_ml_tier1_summary.json) verbatim under fixed-denominator `n = 25` accounting (Oracle ceiling `mean_oracle_ceiling_max_ji = 0.8546`).

| Rank | Solver | Subtype | `ok/25` | Full PR-AUC | Full AUROC | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=16`) | Cry (`n=9`) | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `fpocket_drug_score` | `pocket_descriptors` | 25/25 | 0.1618 | 0.6547 | 0.1936 | 32.0% (32.0%) | 0.2771 (23/25) | 32.0% | 48.0% | 0.1862 | 0.1184 | 11/25 [post-2010]: 0.2107 (-0.0874) | 11/25: 0.2107 | `0.00e+00` | 0.61s / 1.13s |
| 2 | `p2rank` | `pocket_descriptors` | 25/25 | 0.1448 | 0.7017 | 0.1768 | 44.0% (44.0%) | N/A | 28.0% | 52.0% | 0.1435 | 0.1470 | 23/25: 0.1443 (+0.0059) | 16/25: 0.1189 | `0.00e+00` | 2.98s / 3.12s |
| 3 | `fpocket` | `pocket_descriptors` | 25/25 | 0.0792 | 0.6141 | 0.1381 | 20.0% (24.0%) | 0.1093 (16/25) | 24.0% | 36.0% | 0.0743 | 0.0878 | 11/25 [post-2010]: 0.0952 (-0.0286) | 11/25: 0.0952 | `0.00e+00` | 0.77s / 1.11s |

---

## 3. Pre-Registered Native `evalpipe 0.5.0 compare` Paired Tests (`m_paradigm = 3`, `m_global = 48`)

Verbatim from [traditional_ml_tier1_comparisons.json](../results/traditional_ml_tier1_comparisons.json). Uses `evalpipe 0.5.0` one-sided superiority step-down Holm (`p_1sided`), directional `ΔAUROC >= 0` non-regression co-gate, nonparametric prevalence neutrality check (`Prev-NP`), and `SEED_REGIME_UNCOMPARABLE` guard.

### 3.1 Full `v1.2` `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1468`) & `fpocket_volume` (`0.1304`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=3)` | `p_Holm_global (M=48)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Prev-NP` | Cancel? | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | +0.0150 | 0.1905 | 0.5715 | 1.0000 | +0.2062 | `[-0.0617, +0.0901]` | -0.0429 | False | True | `NOT_SUPERIOR` | +0.0314 (0.3003, `NOT_SUPERIOR`) |
| `p2rank` | -0.0020 | 1.0000 | 1.0000 | 1.0000 | +0.2738 | `[-0.0700, +0.0386]` | +0.0040 | False | True | `NOT_SUPERIOR` | +0.0144 (0.3003, `NOT_SUPERIOR`) |
| `fpocket` | -0.0677 | 1.0000 | 1.0000 | 1.0000 | -0.6369 | `[-0.1303, -0.0315]` | -0.0835 | False | False | `NOT_SUPERIOR` | -0.0512 (1.0000, `NOT_SUPERIOR`) |

### 3.2 Full `v1.2` `tier1_dev` (`n = 25`) vs. Pure Traditional ML Reference (`p2rank`, `0.1448`, `m_paradigm = 2`, `m_global = 48`)

| Solver | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=2)` | `p_Holm_global (M=48)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | +0.0170 | 0.3360 | 0.6721 | 1.0000 | +0.1015 | -0.0470 | +0.0070 | False | `NOT_SUPERIOR` |
| `fpocket` | -0.0656 | 1.0000 | 1.0000 | 1.0000 | -0.6615 | -0.0876 | -0.0642 | False | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_paradigm = 3`, `m_global = 48`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_1sided` | `L2/L3` `p_Holm` | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_1sided` | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | 11/25 | 0.1901 | 0.2107 | +0.0206 | 0.3188 | 0.9565 | `NOT_SUPERIOR` | 11/25 | 0.2107 | +0.0206 | 0.3188 | `NOT_SUPERIOR` |
| `p2rank` | 23/25 | 0.1540 | 0.1443 | -0.0097 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 16/25 | 0.1189 | +0.0016 | 0.1372 | `NOT_SUPERIOR` |
| `fpocket` | 11/25 | 0.1901 | 0.0952 | -0.0949 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 11/25 | 0.0952 | -0.0949 | 1.0000 | `NOT_SUPERIOR` |

### 3.4 4-Paradigm Champions Head-to-Head (`m = 6`, `m_global = 48`)

Champions selected strictly by Full `v1.2` `tier1_dev` mean PR-AUC within each of the 4 formal paradigms: **Classical** = `pykvfinder` (`0.1468`), **Traditional ML** = `fpocket_drug_score` (`0.1618`), **Deep Learning** = `grasp` (`0.2452`), **Hybrid** = `deepallo` (`0.2372`).

| Pair (`Full n = 25`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=6)` | `p_Holm_global (M=48)` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict | Shared ZL (`N_clean/25`: `ΔPR`, `p_1sided`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `trad_vs_classical` | `fpocket_drug_score` vs `pykvfinder` | +0.0150 | 0.1905 | 1.0000 | 1.0000 | -0.0429 | -0.0086 | True | `NOT_SUPERIOR` | `11/25`: +0.0206 (0.3188) |
| `dl_vs_classical` | `grasp` vs `pykvfinder` | +0.0984 | 0.0159 | 0.0954 | 0.7634 | -0.0101 | +0.1087 | False | `NOT_SUPERIOR` | `15/25`: +0.0814 (0.1384) |
| `hybrid_vs_classical` | `deepallo` vs `pykvfinder` | +0.0904 | 0.0137 | 0.0824 | 0.6595 | -0.0095 | +0.0806 | False | `NOT_SUPERIOR` | `10/25`: -0.0365 (1.0000) |
| `dl_vs_trad` | `grasp` vs `fpocket_drug_score` | +0.0834 | 0.1833 | 1.0000 | 1.0000 | +0.0328 | +0.1173 | False | `NOT_SUPERIOR` | `8/25`: +0.0261 (1.0000) |
| `hybrid_vs_trad` | `deepallo` vs `fpocket_drug_score` | +0.0754 | 0.1436 | 0.8617 | 1.0000 | +0.0335 | +0.0891 | False | `NOT_SUPERIOR` | `8/25`: -0.1136 (1.0000) |
| `hybrid_vs_dl` | `deepallo` vs `grasp` | -0.0081 | 1.0000 | 1.0000 | 1.0000 | +0.0006 | -0.0282 | True | `NOT_SUPERIOR` | `8/25`: -0.1123 (1.0000) |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 25`) and `aux_rigid_negatives` Specificity (`n = 14`)

Verbatim from [traditional_ml_tier1_ablations.json](../results/traditional_ml_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json). Co-primary `Size-Resid SepAUROC` regresses `Z_spatial ~ 1 + log(N_surf)` across positives + negatives.

| Solver | `R3` Policy | `R1->R2` (`ok/25`: PR / `ΔPR`) | `R1->R3` (`ok/25`: PR / `ΔPR`) | `Z_spatial` SepAUROC | **Size-Resid SepAUROC** | Adaptive FAR (`n/14`) | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `fpocket_drug_score` | `unsupported` | 25/25: 0.0751 (-0.0867) | 0/25: 0.0000 (-0.1618) | 0.4729 | **0.4714** | 50.0% (7/14) | — |
| `p2rank` | `unsupported` | 25/25: 0.0802 (-0.0646) | 0/25: 0.0000 (-0.1448) | 0.6800 | **0.6686** | 21.4% (3/14) | — |
| `fpocket` | `unsupported` | 25/25: 0.1041 (+0.0250) | 0/25: 0.0000 (-0.0792) | 0.6086 | **0.6486** | 14.3% (2/14) | — |
