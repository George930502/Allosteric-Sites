# Pure Traditional Machine Learning Baselines — Benchmark Report (`evalpipe Protocol v3.3`, `v1.1`)

> **Status:** `V1.1_LOCKED` (`HARNESS_VERSION = 0.4.0` | `evalpipe Protocol v3.3` | `3 / 3` Solvers `SE(3) + Permutation` Invariant | `uses_external_ml = True`)  
> **Scope & Provenance:** Complete benchmark of **3 pure Traditional ML** pocket predictors (hand-crafted geometric/physicochemical descriptors + classical PLS/GLM/Random Forest; zero neural networks). Evaluated strictly on locked `v1.1` `tier1_dev` (`n = 25`, `N_eff = 25`: `14` preformed, `11` cryptic; `25` all-atom `Tier R1/R2`, `0` native `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.1` SHA-256 `fece854ad59b540ea510d1b5e57247c2450aa8b283fc75705029ec5bc23eeba2` (`git_commit_sha = c98a545`) | Compact Verified Results (`<= 250 KB`): [traditional_ml_tier1_summary.json](../results/traditional_ml_tier1_summary.json), [traditional_ml_tier1_comparisons.json](../results/traditional_ml_tier1_comparisons.json), [traditional_ml_tier1_ablations.json](../results/traditional_ml_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [classical_physics.md](classical_physics.md), [deep_learning.md](deep_learning.md), [hybrid_methods.md](hybrid_methods.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Pure Traditional ML Ceiling (`0 / 3` `SUPERIOR` vs. `pykvfinder` or `fpocket_volume`):** After resolving harness defect `H-01`, all 3 Traditional ML solvers achieve `25 / 25` completion. **`fpocket_drug_score`** (Schmidtke & Barril 2010 GLM) leads Pure Traditional ML at **`PR-AUC = 0.1688`**, **`AUROC = 0.7156`**, **`max-JI@5 = 0.1871`**, **`Top-5 Hit = 32.0%`** (vs `pykvfinder`: `ΔPR-AUC = +0.0428`, `p_Holm (m=3) = 0.9816`, `p_Holm_global (M=50) = 1.0000`, `opposite_sign_cancellation = True`, `NOT_SUPERIOR`). **`p2rank`** (`v2.5.1`) ranks #2 (`PR-AUC = 0.1345`, **`AUROC = 0.7296`**, **`max-JI@5 = 0.2025`**, **`Top-5 = 40.0%`**, and **#1 overall `DCC <= 10 Å = 68.0%`**), while **`fpocket`** (`HEADER 0` PLS) ranks #3 (`0.0769`).
2. **Temporal `post-2010` Proxy & Strict-L0 Zero-Leakage Resilience (`H-08` Fixed):** Under Protocol `v3.3`, `UNDISCLOSED_SPLIT` solvers (`fpocket_drug_score`, `fpocket`) are evaluated on the transparent `post-2010` deposition proxy (`14/25` targets with both apo and holo deposited after 2010-12-31): **`fpocket_drug_score`** rises to **`PR-AUC = 0.1891`** (`inflation = -0.0460`), confirming genuine physicochemical transfer rather than pre-2010 memorization. **`p2rank`** retains **`0.1284`** on `24/25` `L2/L3`-clean and **`0.1506`** on `16/25` `Strict-L0` (`L1_HOMOLOG`-clean).
3. **`R3` Structural Collapse & De-Confounded Specificity:** All 3 Traditional ML predictors require all-atom surfaces (`r3_policy = "unsupported"`) and collapse `100.0%` (`0.0000`) under synthetic `R1 -> R3`. On size-matched `v1.1` `aux_rigid_negatives` (`n = 14`), **`p2rank`** achieves top Traditional ML calibration (**`Z_spatial SepAUROC = 0.7143`**, **`Adaptive FAR = 7.1%`**), followed by `fpocket_drug_score` (`0.6571`, FAR `21.4%`).

---

## 1. Baselines Catalog & Provenance (3 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | Host | `R3` Policy | SE(3) Canon? |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: | :-: |
| `fpocket_drug_score` | **FPocket Druggability Score (GLM)** (Schmidtke & Barril, 2010) | *J. Med. Chem.* — `10.1021/jm100574m` | `pocket_ml` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | Logistic regression GLM (`HEADER 1`) trained on DCD/NRDD (post-2010 proxy audited) | local | `unsupported` | `True` |
| `p2rank` | **P2Rank v2.5.1** (Krivak & Hoksza, 2018) | *J. Cheminform.* — `10.1186/s13321-018-0285-8` | `pocket_ml` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | 200-tree Random Forest over SAS surface-point physicochemical features (CHEN11) | local | `unsupported` | `True` |
| `fpocket` | **FPocket Pocket Score (PLS)** (Le Guilloux et al., 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | `pocket_ml` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | Partial Least Squares (`HEADER 0`) on Voronoi alpha-sphere descriptors (post-2010 proxy) | local | `unsupported` | `True` |

---

## 2. Full `v1.1` `tier1_dev` (`n = 25`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Every metric below matches [traditional_ml_tier1_summary.json](../results/traditional_ml_tier1_summary.json) verbatim under fixed-denominator `n = 25` accounting.

| Rank | Solver | Subtype | `ok/25` | Full PR-AUC | Full AUROC | Full max-JI@5 | Top-5 Hit | `DCA<=4A` | `DCC<=10A` | Preformed (`n=14`) | Cryptic (`n=11`) | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `fpocket_drug_score` | `pocket_descriptors` | 25/25 | 0.1688 | 0.7156 | 0.1871 | 32.0% | 28.0% | 44.0% | 0.1935 | 0.1374 | 14/25 [post-2010]: 0.1891 (-0.0460) | 14/25: 0.1891 | `0.00e+00` |
| 2 | `p2rank` | `pocket_descriptors` | 25/25 | 0.1345 | 0.7296 | 0.2025 | 40.0% | 32.0% | 68.0% | 0.1082 | 0.1679 | 24/25: 0.1284 (+0.1516) | 16/25: 0.1506 | `0.00e+00` |
| 3 | `fpocket` | `pocket_descriptors` | 25/25 | 0.0769 | 0.5724 | 0.0951 | 16.0% | 20.0% | 36.0% | 0.0425 | 0.1207 | 14/25 [post-2010]: 0.0594 (+0.0398) | 14/25: 0.0594 | `0.00e+00` |

---

## 3. Pre-Registered Native `evalpipe compare` Paired Tests (`m_paradigm = 3`, `m_global = 50`)

Verbatim from [traditional_ml_tier1_comparisons.json](../results/traditional_ml_tier1_comparisons.json). Both within-paradigm (`m_paradigm = 3`) and global cross-paradigm (`m_global = 50`) Holm–Bonferroni adjusted $p$-values are co-reported alongside `opposite_sign_cancellation` (`< -0.03`) and 50/50 IPW $\Delta\text{PR-AUC}$.

### 3.1 Full `v1.1` `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1260`) & `fpocket_volume` (`0.1089`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=3)` | `p_Holm_global (M=50)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | +0.0428 | 0.6528 | 0.9816 | 1.0000 | +0.1077 | `[-0.0320, +0.1326]` | -0.0157 | +0.0349 | True | `NOT_SUPERIOR` | +0.0599 (0.2146, `NOT_SUPERIOR`) |
| `p2rank` | +0.0084 | 0.4908 | 0.9816 | 1.0000 | +0.1631 | `[-0.0579, +0.0592]` | -0.0017 | +0.0075 | False | `NOT_SUPERIOR` | +0.0256 (0.3254, `NOT_SUPERIOR`) |
| `fpocket` | -0.0491 | 0.0105 | 0.0315 | 0.5255 | -0.5754 | `[-0.1048, -0.0051]` | -0.1589 | -0.0490 | False | `NOT_SUPERIOR` | -0.0320 (0.0407, `NOT_SUPERIOR`) |

### 3.2 Full `v1.1` `tier1_dev` (`n = 25`) vs. Pure Traditional ML Reference (`p2rank`, `0.1345`, `m_paradigm = 3`, `m_global = 50`)

| Solver | `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=3)` | `p_Holm_global (M=50)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | +0.0344 | 0.4908 | 0.4908 | 1.0000 | +0.1631 | -0.0140 | +0.0274 | True | `NOT_SUPERIOR` |
| `fpocket` | -0.0576 | 0.0096 | 0.0193 | 0.4818 | -0.5815 | -0.1572 | -0.0565 | False | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_paradigm = 3`, `m_global = 50`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_two-sided` | `L2/L3` `p_Holm` | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_two-sided` | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | 14/25 | 0.1477 | 0.1891 | +0.0414 | 0.9515 | 1.0000 | `NOT_SUPERIOR` | 14/25 | 0.1891 | +0.0414 | 0.9515 | `NOT_SUPERIOR` |
| `p2rank` | 24/25 | 0.1271 | 0.1284 | +0.0013 | 0.6634 | 1.0000 | `NOT_SUPERIOR` | 16/25 | 0.1506 | +0.0455 | 0.0507 | `NOT_SUPERIOR` |
| `fpocket` | 14/25 | 0.1477 | 0.0594 | -0.0883 | 0.0006 | 0.0018 | `NOT_SUPERIOR` | 14/25 | 0.0594 | -0.0883 | 0.0006 | `NOT_SUPERIOR` |

### 3.4 4-Paradigm Champions Head-to-Head (`m = 6`, `m_global = 50`)

Champions selected strictly by Full `v1.1` `tier1_dev` mean PR-AUC within each of the 4 formal paradigms: **Classical** = `pykvfinder` (`0.1260`), **Traditional ML** = `fpocket_drug_score` (`0.1688`), **Deep Learning** = `seq2pocket_cbs` (`0.1816`), **Hybrid** = `deepallo` (`0.2013`).

| Pair (`Full n = 25`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=6)` | `p_Holm_global (M=50)` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict | Shared ZL (`N_clean/25`: `ΔPR`, `p_two-sided`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `trad_vs_classical` | `fpocket_drug_score` vs `pykvfinder` | +0.0428 | 0.6528 | 1.0000 | 1.0000 | -0.0157 | +0.0349 | True | `NOT_SUPERIOR` | `14/25`: +0.0414 (0.9515) |
| `dl_vs_classical` | `seq2pocket_cbs` vs `pykvfinder` | +0.0555 | 0.3810 | 1.0000 | 1.0000 | -0.0311 | +0.0518 | False | `NOT_SUPERIOR` | `18/25`: +0.0468 (0.6095) |
| `hybrid_vs_classical` | `deepallo` vs `pykvfinder` | +0.0752 | 0.1073 | 0.6439 | 1.0000 | -0.0229 | +0.0748 | False | `NOT_SUPERIOR` | `13/25`: -0.0372 (0.3054) |
| `dl_vs_trad` | `seq2pocket_cbs` vs `fpocket_drug_score` | +0.0127 | 0.8532 | 1.0000 | 1.0000 | -0.0154 | +0.0169 | False | `NOT_SUPERIOR` | `11/25`: +0.0792 (0.7646) |
| `hybrid_vs_trad` | `deepallo` vs `fpocket_drug_score` | +0.0324 | 0.7510 | 1.0000 | 1.0000 | -0.0072 | +0.0398 | False | `NOT_SUPERIOR` | `11/25`: -0.1277 (0.0244) |
| `hybrid_vs_dl` | `deepallo` vs `seq2pocket_cbs` | +0.0197 | 0.6528 | 1.0000 | 1.0000 | +0.0082 | +0.0229 | False | `NOT_SUPERIOR` | `9/25`: -0.1142 (0.3594) |

---

## 4. Synthetic `R1 -> R3` Resolution Degradation (`n = 25`) & `aux_rigid_negatives` (`n = 14`) Calibration

Verbatim from [traditional_ml_tier1_ablations.json](../results/traditional_ml_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json).

| Solver | `R3` Policy | `R3 ok/25` | `R1` PR-AUC | `R3` PR-AUC | `ΔPR (R3-R1)` | `Z_spatial` SepAUROC | `log(N_surf)` Res. SepAUROC | Adaptive FAR | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `fpocket_drug_score` | `unsupported` | 0/25 | 0.1688 | 0.0000 | -0.1688 | 0.6571 | 0.4257 | 21.4% | — |
| `p2rank` | `unsupported` | 0/25 | 0.1345 | 0.0000 | -0.1345 | 0.7143 | 0.4600 | 7.1% | — |
| `fpocket` | `unsupported` | 0/25 | 0.0769 | 0.0000 | -0.0769 | 0.6971 | 0.3371 | 64.3% | — |
