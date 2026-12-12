# Quarantined Cross-Paradigm / Hybrid Reference Baselines — Benchmark Report (`evalpipe Protocol v3.2`, `v1.0`)

> **Status:** `V1.0_LOCKED` (`HARNESS_VERSION = 0.3.0` | `evalpipe Protocol v3.2` | `3 / 3` Solvers `SE(3) + Permutation` Invariant | `uses_external_ml = True`)  
> **Scope & Provenance:** Isolated benchmark of **3 quarantined Cross-Paradigm / Hybrid** solvers (`allopred`, `deepallo`, `ifsite`) that combine classical physics/geometry with ML or pLM embeddings with gradient-boosted/AutoML tabular heads. **Quarantined by design (`v1.0` D4): NEVER merged into pure paradigm leaderboards.** Evaluated strictly on locked `v1.0` `tier1_dev` (`n = 25`, `N_eff = 25`: `7` cryptic, `18` preformed; `20` all-atom `Tier R1`, `5` Cα-only `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` SHA-256 `82b02316336d498f5a15328b18babc5283a1727d9c30dada02ce9bb862fcaa9c` (`git_commit_sha = cfe291d`) | Compact Verified Results (`<= 250 KB`): [cross_paradigm_tier1_summary.json](../results/cross_paradigm_tier1_summary.json), [cross_paradigm_tier1_comparisons.json](../results/cross_paradigm_tier1_comparisons.json), [cross_paradigm_tier1_ablations.json](../results/cross_paradigm_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Classical Baseline: [classical_physics.md](classical_physics.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Quarantined Reference Ceiling (`0 / 3` `SUPERIOR` vs. `fpocket_volume`):** **`deepallo`** (FPocket + ProtBert + AutoGluon) leads the quarantined group at **`PR-AUC = 0.1763`**, **`AUROC = 0.7244`**, **`max-JI@5 = 0.1769`**, **`Top-5 Hit = 36.0%`** (`ok = 20/25`, Cryptic `0.1958`), followed by **`ifsite`** (ESM-IF1 + 40× LightGBM: `0.1085 / 0.6513`, `ok = 20/25`) and **`allopred`** (ANM + FPocket + RBF-SVM: `0.0899 / 0.6727`, `ok = 17/25`). **Zero (`0 / 3`)** pass `SUPERIOR` against `fpocket_volume` (`0.1203`).
2. **Severe ASD & BindingMOAD Leakage Inflation:** Both ASD-trained allosteric specialists suffer massive leakage inflation on `v1.0` `tier1_dev`: **`deepallo`** drops from **`0.2571`** (`12` leaked) to **`0.1016`** (`13/25` clean; **inflation `+0.1555`**), and **`allopred`** drops from **`0.2231`** (`3` leaked) to **`0.0717`** (`22/25` clean; **inflation `+0.1514`**). **`ifsite`** drops from **`0.1331`** (`13` leaked) to **`0.0820`** (`12/25` clean; **`+0.0511`**).
3. **`R3` Refusal (`HF-01` Enforced) & Seeded Rigid-Negative Caveat:** All 3 quarantined solvers enforce `r3_policy = "unsupported"` (after Wave 2 `HF-01` removed unauthorized synthetic backbone reconstruction from `ifsite`) and collapse to `0.0000` (`0/25`) under synthetic `R1 -> R3`. On `aux_rigid_negatives` (`n = 14`), `deepallo` (`SepAUROC = 0.6964`, `FAR = 14.3%`) and `ifsite` (`0.7143`, `7.1%`) are well-calibrated; **`allopred` (`SepAUROC = 1.0000`, `FAR = 0.0%`) is a seeded solver that deterministically outputs `0.0` when `orthosteric_residues = []` on rigid negatives — this is a structural empty-seed artifact, NOT genuine unseeded specificity.**

---

## 1. Quarantined Cross-Paradigm / Hybrid Reference Baselines Catalog & Provenance (3 Solvers)

| Solver | Method (Author, Year) | Venue & DOI | Module | Architecture & Training Corpus | `R3` Policy | SE(3) Canonicalized? |
| :--- | :--- | :--- | :--- | :--- | :-: | :-: |
| `deepallo` | **DeepAllo** (Khokhar et al., 2025) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2025.02.011` | [cross_paradigm.py](../../src/allostery/hybrid/cross_paradigm.py) | Cross-paradigm: FPocket 19 features + ProtBert + AutoGluon ensemble (ASD 2019) | `unsupported` | `True` |
| `ifsite` | **IFSite** (ESM-IF1 + LightGBM, 2024) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.4c00523` | [cross_paradigm.py](../../src/allostery/hybrid/cross_paradigm.py) | Cross-paradigm: Frozen ESM-IF1 512-d embeddings + 40-model LightGBM (BindingMOAD) | `unsupported` | `True` |
| `allopred` | **AlloPred** (Greener & Sternberg, 2015) | *BMC Bioinformatics* — `10.1186/s12859-015-0771-1` | [cross_paradigm.py](../../src/allostery/hybrid/cross_paradigm.py) | Cross-paradigm: Physics ANM + FPocket geometry + RBF-SVM (ASD) | `unsupported` | `True` |

---

## 2. Full `tier1_dev` (`n = 25`) & Zero-Leakage Co-Reported Leaderboard

Every metric below is extracted verbatim from the machine-verified summary and ablation JSONs. Targets failing on native `Tier R3` structures are penalized as `0.0` under fixed-denominator `n = 25` accounting.

| Rank | Solver | `ok/25` | Full PR-AUC | Full AUROC | Full max-JI@5 | Full Top-5 Hit | Preformed PR-AUC | Cryptic PR-AUC | `N_clean/25` | Zero-Leakage PR-AUC | Leaked PR-AUC | Inflation (`L - C`) | Inv. Drift |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | `deepallo` | 20/25 | **0.1763** | 0.7244 | 0.1769 | 36.0% | 0.1687 | 0.1958 | 13/25 | 0.1016 | 0.2571 | +0.1555 | `0.00e+00` |
| **2** | `ifsite` | 20/25 | **0.1085** | 0.6513 | 0.1005 | 20.0% | 0.1123 | 0.0988 | 12/25 | 0.0820 | 0.1331 | +0.0511 | `0.00e+00` |
| **3** | `allopred` | 17/25 | **0.0899** | 0.6727 | 0.1018 | 20.0% | 0.0935 | 0.0806 | 22/25 | 0.0717 | 0.2231 | +0.1514 | `0.00e+00` |

---

## 3. Pre-Registered W3-4 Paired Comparisons (`m = 3`, Holm–Bonferroni)

### 3.1 Full `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 Leader (`fpocket_volume`, `PR-AUC = 0.1203`)

| Solver | `ΔPR-AUC` | `p_two-sided` | `p_Holm` (`m=3`) | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Verdict` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | +0.0560 | 0.4939 | 0.4939 | +0.1789 | [-0.0189, +0.1930] | +0.0251 | `QUARANTINED_CROSS_PARADIGM` |
| `ifsite` | -0.0117 | 0.1790 | 0.1790 | -0.3429 | [-0.0729, +0.0636] | -0.0481 | `QUARANTINED_CROSS_PARADIGM` |
| `allopred` | -0.0304 | 0.0702 | 0.0702 | -0.4737 | [-0.0801, -0.0060] | -0.0267 | `QUARANTINED_CROSS_PARADIGM` |

### 3.3 Per-Model Zero-Leakage Subset Paired Comparison vs. `fpocket_volume`

| Solver | `N_clean` | Baseline PR-AUC (Clean) | Candidate PR-AUC (Clean) | `ΔPR-AUC` (Clean) | `p_two-sided` | `r_rb` | `Verdict` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | 13/25 | 0.1002 | 0.1016 | +0.0014 | 1.0000 | -0.0182 | `QUARANTINED_CROSS_PARADIGM` |
| `ifsite` | 12/25 | 0.1200 | 0.0820 | -0.0380 | 0.3594 | -0.3778 | `QUARANTINED_CROSS_PARADIGM` |
| `allopred` | 22/25 | 0.1076 | 0.0717 | -0.0359 | 0.0386 | -0.5556 | `QUARANTINED_CROSS_PARADIGM` |

---

## 4. Synthetic `R1 -> R3` Resolution Degradation (`n = 25`) & `aux_rigid_negatives` (`n = 14`) Calibration

| Solver | `R3` Policy | `R3 ok/25` | `R1` PR-AUC | `R3` PR-AUC | `ΔPR-AUC (R3-R1)` | Rigid `ok/14` | Top-1 Sep. AUROC | Adaptive FAR (`%`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | `unsupported` | 0/25 | 0.1763 | 0.0000 | -0.1763 | 14/14 | 0.6964 | 14.3% |
| `ifsite` | `unsupported` | 0/25 | 0.1085 | 0.0000 | -0.1085 | 14/14 | 0.7143 | 7.1% |
| `allopred` | `unsupported` | 0/25 | 0.0899 | 0.0000 | -0.0899 | 14/14 | 1.0000 | 0.0% |
