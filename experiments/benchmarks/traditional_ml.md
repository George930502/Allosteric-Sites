# Pure Traditional Machine Learning Baselines — Benchmark Report (`evalpipe Protocol v3.2`, `v1.0`)

> **Status:** `V1.0_LOCKED` (`HARNESS_VERSION = 0.3.0` | `evalpipe Protocol v3.2` | `3 / 3` Solvers `SE(3) + Permutation` Invariant | `uses_external_ml = True`)  
> **Scope & Provenance:** Complete benchmark of **3 pure Traditional ML** pocket predictors (hand-crafted geometric/physicochemical features + classical PLS/GLM/Random Forest; zero neural networks). Evaluated strictly on locked `v1.0` `tier1_dev` (`n = 25`, `N_eff = 25`: `7` cryptic, `18` preformed; `20` all-atom `Tier R1`, `5` Cα-only `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` SHA-256 `82b02316336d498f5a15328b18babc5283a1727d9c30dada02ce9bb862fcaa9c` (`git_commit_sha = cfe291d`) | Compact Verified Results (`<= 250 KB`): [traditional_ml_tier1_summary.json](../results/traditional_ml_tier1_summary.json), [traditional_ml_tier1_comparisons.json](../results/traditional_ml_tier1_comparisons.json), [traditional_ml_tier1_ablations.json](../results/traditional_ml_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Classical Baseline: [classical_physics.md](classical_physics.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Pure Traditional ML Ceiling (`0 / 3` `SUPERIOR` vs. `fpocket_volume`):** **`fpocket_drug_score`** (Schmidtke & Barril 2010 GLM) leads Pure Traditional ML at **`PR-AUC = 0.1255`**, **`AUROC = 0.7026`**, **`max-JI@5 = 0.1428`**, **`Top-5 Hit = 32.0%`** (`ok = 20/25`, `5` expected `R3` refusals), marginally above pure geometric **`fpocket_volume`** (`0.1203`, `ΔPR-AUC = +0.0052`, `p_Holm = 0.8092`, `NOT_SUPERIOR`). **`p2rank`** ranks #2 (`0.1180 / 0.6944`, `Top-5 = 24.0%`), and reclassified **`fpocket`** (`HEADER 0` PLS) ranks #3 (`0.0931 / 0.6147`, `Top-5 = 20.0%`).
2. **Zero-Leakage & Calibration Robustness:** **`p2rank`** retains **`PR-AUC = 0.1140`** on its audited `23/25` Zero-Leakage subset (modest `+0.0498` inflation on its `2` overlapping UniProts) and achieves the strongest rigid-negative specificity among all 18 ML/DL/Cross-Paradigm unseeded models (**`Top-1 Separation AUROC = 0.8679`**, **`Adaptive FAR = 7.1%`**). Both `fpocket` and `fpocket_drug_score` have `UNDISCLOSED_SPLIT` historical training corpora.
3. **All-Atom `R3` Structural Collapse (`0 / 25`):** All 3 Traditional ML pocket predictors require all-atom surfaces (`r3_policy = "unsupported"`) and collapse completely (`PR-AUC = 0.0000`, `0/25` ok) under synthetic `R1 -> R3` Cα-only degradation. All 3 also struggle severely on cryptic pockets (`fpocket_drug_score = 0.0534`, `p2rank = 0.0414`).

---

## 1. Pure Traditional Machine Learning Baselines Catalog & Provenance (3 Solvers)

| Solver | Method (Author, Year) | Venue & DOI | Module | Architecture & Training Corpus | `R3` Policy | SE(3) Canonicalized? |
| :--- | :--- | :--- | :--- | :--- | :-: | :-: |
| `fpocket_drug_score` | **FPocket Druggability Score (GLM)** (Schmidtke & Barril, 2010) | *J. Med. Chem.* — `10.1021/jm100574m` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | Logistic regression GLM (`HEADER 1`) trained on DCD/NRDD druggable pockets | `unsupported` | `True` |
| `p2rank` | **P2Rank v2.5.1** (Krivak & Hoksza, 2018) | *J. Cheminform.* — `10.1186/s13321-018-0285-8` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | Random Forest over SAS surface-point physicochemical features (CHEN11) | `unsupported` | `True` |
| `fpocket` | **FPocket Pocket Score (PLS)** (Le Guilloux et al., 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | Partial Least Squares (`HEADER 0`) on Voronoi alpha-sphere descriptors | `unsupported` | `True` |

---

## 2. Full `tier1_dev` (`n = 25`) & Zero-Leakage Co-Reported Leaderboard

Every metric below is extracted verbatim from the machine-verified summary and ablation JSONs. Targets failing on native `Tier R3` structures are penalized as `0.0` under fixed-denominator `n = 25` accounting.

| Rank | Solver | `ok/25` | Full PR-AUC | Full AUROC | Full max-JI@5 | Full Top-5 Hit | Preformed PR-AUC | Cryptic PR-AUC | `N_clean/25` | Zero-Leakage PR-AUC | Leaked PR-AUC | Inflation (`L - C`) | Inv. Drift |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | `fpocket_drug_score` | 20/25 | **0.1255** | 0.7026 | 0.1428 | 32.0% | 0.1536 | 0.0534 | UNDISC. | N/A | N/A | N/A | `0.00e+00` |
| **2** | `p2rank` | 20/25 | **0.1180** | 0.6944 | 0.1334 | 24.0% | 0.1478 | 0.0414 | 23/25 | 0.1140 | 0.1639 | +0.0498 | `0.00e+00` |
| **3** | `fpocket` | 20/25 | **0.0931** | 0.6147 | 0.1048 | 20.0% | 0.0949 | 0.0885 | UNDISC. | N/A | N/A | N/A | `0.00e+00` |

---

## 3. Pre-Registered W3-4 Paired Comparisons (`m = 3`, Holm–Bonferroni)

### 3.1 Full `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 Leader (`fpocket_volume`, `PR-AUC = 0.1203`)

| Solver | `ΔPR-AUC` | `p_two-sided` | `p_Holm` (`m=3`) | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Verdict` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | +0.0052 | 0.8092 | 0.9105 | -0.0632 | [-0.0455, +0.0765] | +0.0032 | `NOT_SUPERIOR` |
| `p2rank` | -0.0022 | 0.4553 | 0.9105 | -0.1905 | [-0.0331, +0.0417] | -0.0049 | `NOT_SUPERIOR` |
| `fpocket` | -0.0272 | 0.2180 | 0.6539 | -0.3143 | [-0.1002, +0.0524] | -0.0846 | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage Subset Paired Comparison vs. `fpocket_volume`

| Solver | `N_clean` | Baseline PR-AUC (Clean) | Candidate PR-AUC (Clean) | `ΔPR-AUC` (Clean) | `p_two-sided` | `r_rb` | `Verdict` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | UNDISC. | N/A | N/A | N/A | N/A | N/A | `UNDISCLOSED_SPLIT` |
| `p2rank` | 23/25 | 0.1208 | 0.1140 | -0.0067 | 0.3271 | -0.2632 | `NOT_SUPERIOR` |
| `fpocket` | UNDISC. | N/A | N/A | N/A | N/A | N/A | `UNDISCLOSED_SPLIT` |

### 3.4 Pure Champions Head-to-Head (`m = 3`, Holm–Bonferroni)

Champions selected strictly by Full `tier1_dev` mean PR-AUC within each pure paradigm: **Classical Physics** = `fpocket_volume`, **Traditional ML** = `fpocket_drug_score`, **Deep Learning** = `unisite_3d`.

| Pair (Full `n = 25`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_two-sided` | `p_Holm` (`m=3`) | `ΔAUROC` | `p_Holm AUROC` (`m=3`) | `Verdict` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `trad_vs_classical` | `fpocket_drug_score` vs `fpocket_volume` | +0.0052 | 0.8092 | 0.8092 | +0.0032 | 0.9404 | `NOT_SUPERIOR` |
| `dl_vs_classical` | `unisite_3d` vs `fpocket_volume` | +0.0683 | 0.2471 | 0.4943 | +0.0258 | 0.9404 | `NOT_SUPERIOR` |
| `dl_vs_trad` | `unisite_3d` vs `fpocket_drug_score` | +0.0631 | 0.0620 | 0.1859 | +0.0226 | 0.9404 | `NOT_SUPERIOR` |

---

## 4. Synthetic `R1 -> R3` Resolution Degradation (`n = 25`) & `aux_rigid_negatives` (`n = 14`) Calibration

| Solver | `R3` Policy | `R3 ok/25` | `R1` PR-AUC | `R3` PR-AUC | `ΔPR-AUC (R3-R1)` | Rigid `ok/14` | Top-1 Sep. AUROC | Adaptive FAR (`%`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | `unsupported` | 0/25 | 0.1255 | 0.0000 | -0.1255 | 14/14 | 0.8036 | 28.6% |
| `p2rank` | `unsupported` | 0/25 | 0.1180 | 0.0000 | -0.1180 | 14/14 | 0.8679 | 7.1% |
| `fpocket` | `unsupported` | 0/25 | 0.0931 | 0.0000 | -0.0931 | 14/14 | 0.3214 | 78.6% |
