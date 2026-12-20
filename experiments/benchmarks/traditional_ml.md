# Pure Traditional Machine Learning Baselines — Benchmark Report (`evalpipe Protocol v3.5`, `v1.3`)

> **Status:** `V1.3_LOCKED` (`HARNESS_VERSION = 0.6.0` | `Protocol v3.5` | schema `v4.0.0` | `3 / 3` Solvers `27/27 ok` & `SE(3) + Permutation` Invariant | `uses_external_ml = True` | `m_global = 42`)  
> **Scope & Artifacts:** **3 pure Traditional ML** pocket predictors (hand-crafted geometric/physicochemical descriptors + classical linear/logistic/Random Forest models; zero neural networks; shared ML runtime helpers in [_ml_runtime.py](../../src/allostery/_ml_runtime.py)) evaluated on locked `v1.3` `tier1_dev` (`n = 27`: `17` preformed, `10` cryptic [`37.0%`]; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `0` holdout access), `aux_rigid_negatives` (`n = 11`), and `aux_kinase_allostery` (`n = 18`) via [scripts/run_benchmarks.py](../../scripts/run_benchmarks.py). Results: [summary](../results/traditional_ml_tier1_summary.json) · [comparisons](../results/traditional_ml_tier1_comparisons.json) · [leakage comparisons](../results/traditional_ml_tier1_leakage_comparisons.json) · [ablations](../results/traditional_ml_tier1_ablations.json) · [specificity](../results/traditional_ml_aux_rigid_specificity.json) · [aux kinase](../results/traditional_ml_aux_kinase_summary.json) · [cross-paradigm hub](../README.md) · [protocol](../../docs/protocol/evaluation_protocol.md) · [negative results](../negative_results.md).

---

## Executive Summary

1. **Pure Traditional ML Ceiling (`0 / 3` `SUPERIOR` vs `pykvfinder` or `fpocket_volume`):** All 3 Traditional ML solvers complete **`27 / 27` (`100.0%`)** targets with `0.00e+00` SE(3)+permutation drift. **`fpocket_drug_score`** (upstream `fpocket 4.2.3` 3-descriptor logistic regression) leads Pure Traditional ML at **`PR-AUC = 0.1603`**, **`AUROC = 0.6610`**, **`max-JI@5 = 0.1823`** (**#1 canonical `max-JI@5` across all 44 active `v1.3` solvers**), **`Top-5 = 33.3%`** (Native-Pocket JI@5 **`0.2601`**, `50.0%` Native Top-5; vs `pykvfinder`: `ΔPR-AUC = +0.0132`, `p_1sided = 0.3223`, `p_Holm (m=3) = 0.9669`, `p_Holm_global (M=42) = 1.0000`, `NOT_SUPERIOR`; `challengeR` `P(rank=1) = 0.6198`). **`p2rank`** (`v2.5.1`) ranks #2 (`PR-AUC = 0.1271`, `AUROC = 0.6806`, `Top-5 = 33.3%`, `DCC = 48.1%`, and **#1 overall Control 2A patch significance `13/27` $p < 0.05$, patch $z = +1.6086$**). **`fpocket`** (`HEADER 0` 5-feature linear regression with negative-score background sentinel) reaches **`PR-AUC = 0.0839`**, **`AUROC = 0.6196`**, **`Top-5 = 22.2%`**.
2. **Temporal `post-2010` Proxy & Strict-L0 Zero-Leakage Resilience:** On the transparent `post-2010` deposition proxy (`12/27` `v1.3` targets deposited after 2010-12-31), **`fpocket_drug_score`** rises to **`PR-AUC = 0.2002`** (`inflation = -0.0717`) and **`fpocket`** rises to **`0.1013`** (`inflation = -0.0313`), ruling out pre-2010 memorization. **`p2rank`** (`Crystal_Holo_CHEN11`) retains **`0.1252`** on `25/27` `L2/L3`-clean (`inflation = +0.0251`) and **`0.1084`** on `18/27` `Strict-L0`.
3. **`R1 -> R2` Cβ, `R1 -> R3` Cα, Specificity (`n = 11`) & Kinase Generalizability (`n = 18`):** Under synthetic `R1 -> R2` Cβ degradation, `fpocket_drug_score` drops `-0.0688` (`0.0915`) and `p2rank` drops `-0.0486` (`0.0785`), while `fpocket` stays nearly flat (`0.0793`, `-0.0046`); all 3 fail `100.0%` (`0.0000`) under `R1 -> R3`. On resolution- & size-matched `aux_rigid_negatives` (`n = 11`), `p2rank` (`Size-Resid Z = 0.6667`, `FAR = 27.3%`), `fpocket` (`Size-Resid Z = 0.6364`, `FAR_SR = 9.1%`), and `fpocket_drug_score` (`Size-Resid Z = 0.6027`, `Size-Resid H*_ann = 0.6027`) show moderate specificity. On `aux_kinase_allostery` (`n = 18`), **`p2rank`** (`PR-AUC = 0.2471`, `AUROC = 0.6878`) and **`fpocket_drug_score`** (`0.2311`, **`max-JI@5 = 0.2653`**, `Top-5 = 50.0%`, `DCC = 61.1%`) jump sharply over `tier1_dev`.

### Mandatory Provenance & Upstream Behavior Disclosures

- **Upstream `fpocket 4.2.3` Scoring Equations (`pscoring.c:241,325`):** Forensic inspection of upstream `fpocket 4.2.3` confirms that `HEADER 0` (`fpocket`) evaluates a **5-feature linear regression** (`FPocket423_5FeatureLinear_LigandPockets`, superseding Le Guilloux 2009 PLS) and `HEADER 1` (`fpocket_drug_score`) evaluates a **3-descriptor logistic regression** (`Crystal_Holo_DCD_NRDD_3DescriptorLogistic`, with the original Schmidtke & Barril 2010 2-layer GLM commented out upstream). Both are preserved verbatim with the two-pass negative-score background sentinel (`min(pocket_scores) - 1.0`).
- **Upstream `p2rank` `-c default` B-Factor Feature Disclosure:** `p2rank -c default` (200-tree RF on `Crystal_Holo_CHEN11`) consumes a `bfactor` feature; `evalpipe`'s blind hygiene strips crystallographic B-factors (`0.0` in exported PDBs) for cross-modality fairness across X-ray and Cryo-EM structures.
- **Cross-Platform Numerical Parity:** `p2rank` passes bit-identical macOS-vs-Linux parity (`0.00e+00`), while upstream `fpocket 4.2.3` `libc rand()` cross-OS variance is disclosed verbatim and all official `v1.3` runs execute on one homogeneous Linux x86_64 host; see the authoritative Cross-Platform Parity table in [experiments/README.md](../README.md#cross-platform-numerical-parity-gate-local-macos-arm64-vs-remote-linux-x86_64).

---

## 1. Baselines Catalog & Provenance (3 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | `R3` Policy | SE(3) Canon (`Raw Drift`) |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: |
| `fpocket_drug_score` | **FPocket Druggability Score** (Schmidtke & Barril, 2010) | *J. Med. Chem.* — `10.1021/jm100574m` | `pocket_descriptors` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | `fpocket 4.2.3` `HEADER 1` 3-descriptor logistic regression (`Crystal_Holo_DCD_NRDD_3DescriptorLogistic`; post-2010 proxy `12/27`) | `unsupported` | True (0.1294) |
| `p2rank` | **P2Rank v2.5.1** (Krivak & Hoksza, 2018) | *J. Cheminform.* — `10.1186/s13321-018-0285-8` | `pocket_descriptors` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | 200-tree Random Forest over SAS surface-point physicochemical features (`Crystal_Holo_CHEN11`) | `unsupported` | True (0.4106) |
| `fpocket` | **FPocket Pocket Score** (Le Guilloux et al., 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | `pocket_descriptors` | [pocket_descriptors.py](../../src/allostery/ml/pocket_descriptors.py) | `fpocket 4.2.3` `HEADER 0` 5-feature linear regression (`FPocket423_5FeatureLinear_LigandPockets`; negative sentinel fix; post-2010 `12/27`) | `unsupported` | True (0.1212) |

---

## 2. Full `v1.3` `tier1_dev` (`n = 27`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Verbatim from [traditional_ml_tier1_summary.json](../results/traditional_ml_tier1_summary.json) & [traditional_ml_tier1_leakage_comparisons.json](../results/traditional_ml_tier1_leakage_comparisons.json) (fixed-denominator `n = 27`, Oracle `max-JI = 0.8448`).

| Rank | Solver | `ok/27` | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` (`Nat-T5`) | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `fpocket_drug_score` | 27/27 | 0.1603 | 0.6610 | 0.1823 | 33.3% (33.3%) | 0.2601 (50.0%) | 25.9% | 37.0% | 0.1883 | 0.1128 | +0.8997 (5/27) / +2.6377 | 12/27 [post-2010]: 0.2002 (-0.0717) | 12/27: 0.2002 | `0.00e+00` | 1.40s / 2.30s |
| 2 | `p2rank` | 27/27 | 0.1271 | 0.6806 | 0.1571 | 33.3% (33.3%) | N/A | 22.2% | 48.1% | 0.1073 | 0.1607 | +1.6086 (13/27) / +3.4300 | 25/27: 0.1252 (+0.0251) | 18/27: 0.1084 | `0.00e+00` | 2.18s / 2.24s |
| 3 | `fpocket` | 27/27 | 0.0839 | 0.6196 | 0.1169 | 22.2% (22.2%) | 0.0977 (18.8%) | 18.5% | 29.6% | 0.0801 | 0.0903 | +0.7831 (6/27) / +1.8328 | 12/27 [post-2010]: 0.1013 (-0.0313) | 12/27: 0.1013 | `0.00e+00` | 1.40s / 2.33s |

---

## 3. Pre-Registered Native `evalpipe compare` Paired Tests (`m_paradigm = 3`, `m_global = 42`)

Verbatim from [traditional_ml_tier1_comparisons.json](../results/traditional_ml_tier1_comparisons.json) (Full) and [traditional_ml_tier1_leakage_comparisons.json](../results/traditional_ml_tier1_leakage_comparisons.json) (Zero-Leakage; Protocol `v3.5` one-sided superiority Holm). `challengeR` bootstrap `P(rank=1)` vs `pykvfinder`: `fpocket_drug_score = 0.6198`, `pykvfinder = 0.3308`, `p2rank = 0.0495`, `fpocket = 0.0000`.

### 3.1 Full `v1.3` `tier1_dev` (`n = 27`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1472`) & `fpocket_volume` (`0.1207`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=3)` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | `Prev-NP` | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | +0.0132 | 0.3223 | 0.9669 | 1.0000 | +0.1058 | `[-0.0594, +0.0815]` | -0.0430 | -0.0070 | False | `NOT_SUPERIOR` | +0.0396 (0.4518, `NOT_SUPERIOR`) |
| `p2rank` | -0.0201 | 1.0000 | 1.0000 | 1.0000 | -0.0265 | `[-0.0814, +0.0200]` | -0.0233 | -0.0236 | False | `NOT_SUPERIOR` | +0.0064 (0.5303, `NOT_SUPERIOR`) |
| `fpocket` | -0.0633 | 1.0000 | 1.0000 | 1.0000 | -0.5873 | `[-0.1203, -0.0244]` | -0.0844 | -0.0723 | False | `NOT_SUPERIOR` | -0.0368 (1.0000, `NOT_SUPERIOR`) |

### 3.2 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_paradigm = 3`, `m_global = 42`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_1sided` | `L2/L3` `p_Holm` | `L2/L3` Inf? | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_1sided` | `Strict-L0` Inf? | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_drug_score` | 12/27 | 0.1825 | 0.2002 | +0.0176 | 0.3386 | 1.0000 | False/False | `NOT_SUPERIOR` | 12/27 | 0.2002 | +0.0176 | 0.3386 | False/False | `NOT_SUPERIOR` |
| `p2rank` | 25/27 | 0.1539 | 0.1252 | -0.0286 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 18/27 | 0.1084 | -0.0197 | 1.0000 | False/False | `NOT_SUPERIOR` |
| `fpocket` | 12/27 | 0.1825 | 0.1013 | -0.0812 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 12/27 | 0.1013 | -0.0812 | 1.0000 | False/False | `NOT_SUPERIOR` |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 27`) and `aux_rigid_negatives` Specificity (`n = 11`)

Verbatim from [traditional_ml_tier1_ablations.json](../results/traditional_ml_tier1_ablations.json) (`R1 -> R2` / `R1 -> R3`) and [traditional_ml_aux_rigid_specificity.json](../results/traditional_ml_aux_rigid_specificity.json) (`aux_rigid_negatives` specificity).

| Solver | `R3` Policy | `R1->R2` (`ok/27`: PR / `ΔPR`) | `R1->R3` (`ok/27`: PR / `ΔPR`) | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded Pseudo-Seed |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `fpocket_drug_score` | `unsupported` | 27/27: 0.0915 (-0.0688) | 0/27: 0.0000 (-0.1603) | 0.6195 | **0.6027** | 0.5589 | **0.6027** | 45.5% (5/11) | 45.5% (5/11) | — |
| `p2rank` | `unsupported` | 27/27: 0.0785 (-0.0486) | 0/27: 0.0000 (-0.1271) | 0.6667 | **0.6667** | 0.4478 | **0.4478** | 27.3% (3/11) | 81.8% (9/11) | — |
| `fpocket` | `unsupported` | 27/27: 0.0793 (-0.0046) | 0/27: 0.0000 (-0.0839) | 0.5960 | **0.6364** | 0.2189 | **0.2256** | 45.5% (5/11) | 90.9% (10/11) | — |

---

## 5. Auxiliary Kinome Generalizability Panel (`aux_kinase_allostery`, `n = 18`)

Verbatim from [traditional_ml_aux_kinase_summary.json](../results/traditional_ml_aux_kinase_summary.json).

| Rank | Solver | Track | `ok/18` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=15`) | Cry (`n=3`) | `C2A Patch z` (`p<0.05`) | Inv. Drift | Med RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `p2rank` | B | 18/18 | 0.2471 | 0.6878 | 0.1598 | 38.9% | 22.2% | 38.9% | 0.2547 | 0.2094 | +1.5593 (8/18) | `0.00e+00` | 15.67s |
| 2 | `fpocket_drug_score` | B | 18/18 | 0.2311 | 0.6924 | 0.2653 | 50.0% | 44.4% | 61.1% | 0.2607 | 0.0831 | +1.6565 (7/18) | `0.00e+00` | 1.58s |
| 3 | `fpocket` | B | 18/18 | 0.1223 | 0.6222 | 0.1627 | 44.4% | 38.9% | 55.6% | 0.1317 | 0.0755 | +0.9924 (7/18) | `0.00e+00` | 1.03s |
