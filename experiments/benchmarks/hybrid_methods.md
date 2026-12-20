# Hybrid Methods (5-Paradigm Formal Hybrid Lattice) — Benchmark Report (`evalpipe Protocol v3.5`, `v1.3`)

> **Status:** `V1.3_LOCKED` (`HARNESS_VERSION = 0.6.0` | `Protocol v3.5` | schema `v4.0.0` | `7 / 7` Active Solvers `27/27 ok` & `SE(3) + Permutation` Invariant | `taxonomy_group = "hybrid"` across `H-CC`, `H-CM`, `H-CD`, `H-MD`, `H-CMD` | `m_global = 42`)  
> **Scope & Artifacts:** **7 active Hybrid** solvers spanning five subtypes of the 12-value Protocol `v3.5` hybrid lattice: **`H-CC`** zero-ML Classical+Classical (`apop`, `essa_fpocket`), **`H-CM`** Classical+Traditional ML (`allopred`), **`H-CD`** Classical+Deep Learning (`deeppocket`), **`H-MD`** Traditional ML+Deep Learning (`ifsite`), and 3-way **`H-CMD`** Classical+ML+DL (**`deepallo`** and forensically reclassified **`mef_allosite`**; learned hybrids share runtime helpers in [_ml_runtime.py](../../src/allostery/_ml_runtime.py)). *(Note: `0 / 70` peer-reviewed Quantum-Hybrid `H-*Q` papers globally ship reproducible pretrained checkpoints; see [quantum.md](quantum.md), [quantum_solution_roadmap.md](../research/quantum_solution_roadmap.md), and [negative_results.md](../negative_results.md) `NR-008`.)* Evaluated on locked `v1.3` `tier1_dev` (`n = 27`: `17` preformed, `10` cryptic [`37.0%`]; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `0` holdout access), `aux_rigid_negatives` (`n = 11`), and `aux_kinase_allostery` (`n = 18`) via [scripts/run_benchmarks.py](../../scripts/run_benchmarks.py). Results: [summary](../results/hybrid_tier1_summary.json) · [comparisons](../results/hybrid_tier1_comparisons.json) · [leakage comparisons](../results/hybrid_tier1_leakage_comparisons.json) · [ablations](../results/hybrid_tier1_ablations.json) · [specificity](../results/hybrid_aux_rigid_specificity.json) · [aux kinase](../results/hybrid_aux_kinase_summary.json) · [cross-paradigm hub](../README.md) · [protocol](../../docs/protocol/evaluation_protocol.md) · [negative results](../negative_results.md).

---

## Executive Summary

1. **Hybrid Ceiling (`0 / 7` `SUPERIOR` vs `pykvfinder`, `fpocket_volume`, or `p2rank`) & Severe ASD Memorization:** All 7 active Hybrid solvers complete **`27 / 27` (`100.0%`)** targets (`0` failures, `0.00e+00` SE(3)+permutation drift). 3-way **`deepallo`** (`H-CMD`) leads Hybrid on Full `v1.3` `tier1_dev` at **`PR-AUC = 0.2087`**, **`AUROC = 0.6807`**, **`max-JI@5 = 0.1799`**, **#1 overall `Top-5 = 40.7%`** (Sym-Collapsed `37.0%`), `DCC = 40.7%`, Control 2A patch $z = +1.6785$ (`11/27` $p < 0.05$, res $z = +5.1471$), `challengeR` `P(rank=1) = 0.8380` (vs `pykvfinder`: `ΔPR-AUC = +0.0615`, `p_1sided = 0.0583`, `p_Holm (m=6) = 0.3501`, `p_Holm_global (M=42) = 1.0000`, `NOT_SUPERIOR`). **However, `deepallo` exhibits the largest memorization gap in the benchmark**, collapsing from **`0.3023`** (`14` leaked targets) to **`0.1079`** (`13/27` `L2/L3`-clean; **`+0.1944` inflation**, trailing `pykvfinder` by `-0.0577`) and **`0.0653`** (`8/27` `Strict-L0`, `global_holm_mathematically_infeasible = True`).
2. **Zero-ML `H-CC` Leader (`apop`) & `H-CD` Champion (`deeppocket`):** Zero-ML **`apop`** (`H-CC`, `uses_external_ml = False`, `27/27` zero leakage) ranks #2 in Hybrid (**`PR-AUC = 0.1553`**, `AUROC = 0.6634`, `max-JI@5 = 0.1334`, Native-Pocket JI@5 `0.2188` [`36.8%`], `DCA = 29.6%`) and **outperforms every single-engine classical solver** (`pykvfinder = 0.1472`; vs `fpocket_volume`: `ΔPR-AUC = +0.0346`, `p_1sided = 0.0162`, `p_Holm (m=6) = 0.0973`, `NOT_SUPERIOR`). **`deeppocket`** (`H-CD`) ranks #3 (`PR-AUC = 0.1425`, `max-JI@5 = 0.1642`, **#1 overall `DCA <= 4 Å = 33.3%`**, Native-Pocket JI@5 `0.2212` [`43.8%`], `16/27` `L2/L3`-clean `0.1403` with minimal `+0.0056` inflation).
3. **`mef_allosite` `H-CMD` Reclassification, `essa_fpocket` Rank-Order Alignment & `ifsite` Specificity:** Direct checkpoint forensics confirmed **`mef_allosite`** is strictly 3-way **`H-CMD`** (`PR-AUC = 0.1295`, `23/27` `L2/L3`-clean `0.1298` [`-0.0018` inflation], `16/27` `Strict-L0 = 0.1234`, zero leakage inflation). **`ifsite`** (`H-MD`) achieves `PR-AUC = 0.1229` (Cryptic `0.1617`), exact `R1 -> R2` invariance (`0.1229`, `+0.0000`), and **#2 overall Size-Residualized `Z_spatial` specificity (`0.7609`, trailing only `ghecom 0.7677`)**. **`allopred`** (`H-CM`, seeded) completes `27/27 ok` (`0.1084`, `25/27` clean `0.1122`), and **`essa_fpocket`** (`H-CC`, aligned to ProDy `ESSA.rankPockets()` rounding/rank order) achieves `0.1029` (`max-JI@5 = 0.1497`, Sym-Top5 `29.6%`, `DCC = 40.7%`).
4. **`R1 -> R2` Cβ, Universal `R1 -> R3` Collapse (`7/7`) & Kinase Generalizability (`n = 18`):** Backbone-native **`ifsite`** is `100%` invariant on `R1 -> R2` (`0.1229`, `+0.0000`), whereas all `6` FPocket-seeded hybrids drop sharply (`deepallo -0.0802`, `apop -0.0666`, `mef_allosite -0.0583`, `deeppocket -0.0522`, `essa_fpocket -0.0493`, `allopred -0.0259`), and **all `7/7` active hybrids collapse `100.0%` (`0.0000`) on Cα-only `Tier R3`**. On `aux_kinase_allostery` (`n = 18`), **`deeppocket`** (`PR-AUC = 0.2990`, `AUROC = 0.7397`, `Top-5 = 50.0%`, `DCA = 50.0%`), **`ifsite`** (`0.2553`, `Top-5 = 44.4%`), **`deepallo`** (`0.2262`, Cryptic `0.2276`), and **`mef_allosite`** (`0.2233`) deliver strong kinome lifts.

### Mandatory Provenance, Wrapper Alignment Fixes & Upstream Behavior Disclosures

- **`mef_allosite` 3-Way `H-CMD` & `MathFeature` Forensics (`NR-008`):** Direct inspection of all **`12 / 12`** official AutoGluon 0.6.2 `WeightedEnsemble_L2` checkpoints in `yauz3/MEF-AlloSite` proved **`11 / 12`** assign nonzero weight to `NeuralNetTorch_BAG_L1` and/or `NeuralNetFastAI_BAG_L1` (mean total NN weight = **`29.33%`**, range `0.00%–86.67%`; only `provided_1_random_boruta` is `0.0%` NN), alongside FPocket cavity features and GBDT/ET/KNN trees -> upgraded from `H-MD` to **`H-CMD`** (and corrected model count `15 -> 12`). Simultaneously, feature-column forensics proved **`0 / 36`** unique model features originate from `MathFeature/Kgap.py` (`bin/MathFeature/` is empty upstream): the 36 features decompose into `16` FPocket, `5` Biopython, `9` PyBioMed QSO, `4` PyBioMed CTD, and `2` PyBioMed AA dipeptides (`GG`, `QR` from `CalculateAADipeptideComposition`, NOT 1-gap `X_Y` columns).
- **`essa_fpocket` Rank-Order Wrapper Alignment ([classical_hybrid.py](../../src/allostery/hybrid/classical_hybrid.py)):** Aligned residue scoring strictly to official ProDy `ESSA.rankPockets()` rank order (which rounds `ESSA_max` to 1 decimal and `LHD` to 2 decimals prior to sorting, fixing a Top-1 rank flip observed on `5MO4`).
- **Provenance Disclosures:** `deepallo` `training_source` corrected to `ASD_Release_201909_ProtBert_BFD_AutoGluon` (matching upstream weights); `deeppocket` executes `fpocket 4.2.3` inside its isolated environment; `allopred` uses `write_sequential_cleaned_pdb` for insertion-code safety; `apop` preserves official `Ambuj-UF/APOP` verbatim (upstream `allostery.py:170,197,219-227` behaviors disclosed in `NR-006`).
- **Cross-Platform Numerical Parity:** Non-`fpocket` `ifsite` passes strict macOS-vs-Linux parity (median `0.00e+00`, min $\rho = 0.999996$), while upstream `fpocket 4.2.3` `libc rand()` cross-OS variance in `essa_fpocket` and `deepallo` is preserved verbatim and all official `v1.3` runs execute on one homogeneous Linux x86_64 host; see [experiments/README.md](../README.md#cross-platform-numerical-parity-gate-local-macos-arm64-vs-remote-linux-x86_64).

---

## 1. Baselines Catalog & Provenance (7 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Hybrid Subtype | Module | Architecture & Training Corpus | `R3` Policy | SE(3) Canon (`Raw Drift`) |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: |
| `deepallo` | **DeepAllo** (Khokhar, Keskin & Gursoy, 2025) | *Bioinformatics* — `10.1093/bioinformatics/btaf294` | `H-CMD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 19 features + MTL-ProtBERT-BFD + AutoGluon 1.1.1 (`ASD_Release_201909_ProtBert_BFD_AutoGluon`) | `unsupported` | True (0.0116) |
| `apop` | **APOP** (Kumar, Kaynak, Dorman, Doruker & Jernigan, 2023) | *Bioinformatics* — `10.1093/bioinformatics/btad275` | `H-CC` | [classical_hybrid.py](../../src/allostery/hybrid/classical_hybrid.py) | Zero-ML FPocket `LHD` (`val[7]`) + GNM ($R_c=10\text{ Å}, \gamma=10$) perturbation shift `s_p=(z_p+z_h)/2` | `unsupported` | True (1.0065) |
| `deeppocket` | **DeepPocket** (Aggarwal et al., 2022) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.1c00799` | `H-CD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 4.2.3 barycenters + `libmolgrid` 0.5 Å voxelization + 3D CNN ranker + 3D U-Net (`scPDB_v2017_DeepPocket_CNN_UNet`) | `unsupported` | True (0.0740) |
| `mef_allosite` | **MEF-AlloSite** (Ugurlu, McDonald & He, 2024) | *J. Cheminform.* — `10.1186/s13321-024-00882-5` | `H-CMD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 16 + 20 seq/struct feats (`0/36` `MathFeature`) + 12 official AutoGluon 0.6.2 `WeightedEnsemble_L2` (`11/12` nonzero NN, mean `29.33%`; `ASD_Huang90_FPocket_SeqDesc_AutoGluon_0_6_2`) | `unsupported` | True (0.1023) |
| `ifsite` | **IF-SitePred** (Carbery et al., 2024) | *J. Cheminform.* — `10.1186/s13321-024-00821-4` | `H-MD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | Frozen ESM-IF1 (512-d, native `np.nan` missing-N masking) + 40 LightGBM ensemble mean (`Inverse_Folding_ESM_IF1_BindingMOAD_LightGBM`) | `unsupported` | True (0.1164) |
| `allopred` | **AlloPred** (Greener & Sternberg, 2015) | *BMC Bioinformatics* — `10.1186/s12859-015-0771-1` | `H-CM` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 4.2.3 + ProDy ANM perturbation ($R_c=15\text{ Å}$) + `SVM-Light` RBF (seeded; `Crystal_Holo_ASD`) | `unsupported` | True (0.0039) |
| `essa_fpocket` | **ESSA + FPocket** (Kaynak, Bahar & Doruker, 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | `H-CC` | [classical_hybrid.py](../../src/allostery/hybrid/classical_hybrid.py) | Zero-ML official `ProDy 2.4.1` `ESSA.scanPockets()` / `rankPockets()` exact rank order | `unsupported` | True (1.99e-04) |

---

## 2. Full `v1.3` `tier1_dev` (`n = 27`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Verbatim from [hybrid_tier1_summary.json](../results/hybrid_tier1_summary.json) & [hybrid_tier1_leakage_comparisons.json](../results/hybrid_tier1_leakage_comparisons.json) (fixed-denominator `n = 27`, Oracle `max-JI = 0.8448`).

| Rank | Solver | Subtype | `ok/27` | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` (`Nat-T5`) | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `deepallo` | `H-CMD` | 27/27 | 0.2087 | 0.6807 | 0.1799 | 40.7% (37.0%) | 0.2189 (38.1%) | 29.6% | 40.7% | 0.1764 | 0.2635 | +1.6785 (11/27) / +5.1471 | 13/27: 0.1079 (+0.1944) | 8/27: 0.0653 | `0.00e+00` | 19.85s / 23.95s |
| 2 | `apop` | `H-CC` | 27/27 | 0.1553 | 0.6634 | 0.1334 | 22.2% (22.2%) | 0.2188 (36.8%) | 29.6% | 29.6% | 0.1637 | 0.1409 | +1.1870 (7/27) / +3.1574 | 27/27 (0-ML): 0.1553 | 27/27 (0-ML): 0.1553 | `0.00e+00` | 11.17s / 113.26s |
| 3 | `deeppocket` | `H-CD` | 27/27 | 0.1425 | 0.6496 | 0.1642 | 29.6% (33.3%) | 0.2212 (43.8%) | 33.3% | 40.7% | 0.1394 | 0.1478 | +1.0637 (8/27) / +3.3389 | 16/27: 0.1403 (+0.0056) | 4/27: 0.1084 | `0.00e+00` | 6.99s / 8.91s |
| 4 | `mef_allosite` | `H-CMD` | 27/27 | 0.1295 | 0.6631 | 0.1418 | 25.9% (25.9%) | 0.1923 (37.5%) | 14.8% | 33.3% | 0.1308 | 0.1273 | +1.2154 (10/27) / +3.3510 | 23/27: 0.1298 (-0.0018) | 16/27: 0.1234 | `0.00e+00` | 11.65s / 16.61s |
| 5 | `ifsite` | `H-MD` | 27/27 | 0.1229 | 0.6396 | 0.0940 | 14.8% (18.5%) | N/A | 7.4% | 14.8% | 0.1001 | 0.1617 | +0.9342 (7/27) / +2.2409 | 14/27: 0.1011 (+0.0453) | 3/27: 0.0445 | `0.00e+00` | 38.94s / 44.56s |
| 6 | `allopred` | `H-CM` | 27/27 | 0.1084 | 0.6415 | 0.1287 | 22.2% (22.2%) | 0.1252 (25.0%) | 14.8% | 29.6% | 0.0884 | 0.1422 | +0.7900 (9/27) / +1.9282 | 25/27: 0.1122 (-0.0523) | 18/27: 0.1041 | `0.00e+00` | 20.23s / 356.68s |
| 7 | `essa_fpocket` | `H-CC` | 27/27 | 0.1029 | 0.6340 | 0.1497 | 25.9% (29.6%) | 0.2029 (38.5%) | 14.8% | 40.7% | 0.1097 | 0.0914 | +0.9814 (9/27) / +2.5797 | 27/27 (0-ML): 0.1029 | 27/27 (0-ML): 0.1029 | `0.00e+00` | 31.25s / 491.64s |

---

## 3. Pre-Registered Native `evalpipe compare` Paired Tests (`m_comp = 6` Unseeded, `m_global = 42`)

Verbatim from [hybrid_tier1_comparisons.json](../results/hybrid_tier1_comparisons.json) (Full) and [hybrid_tier1_leakage_comparisons.json](../results/hybrid_tier1_leakage_comparisons.json) (Zero-Leakage; Protocol `v3.5` one-sided superiority Holm). `challengeR` bootstrap `P(rank=1)` vs `pykvfinder`: `deepallo = 0.8380`, `apop = 0.1220`, `deeppocket = 0.0205`, `pykvfinder = 0.0168`, `ifsite = 0.0028`.

### 3.1 Full `v1.3` `tier1_dev` (`n = 27`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1472`) & `fpocket_volume` (`0.1207`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=6)` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | `Prev-NP` | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | +0.0615 | 0.0583 | 0.3501 | 1.0000 | +0.3492 | `[-0.0097, +0.1559]` | -0.0233 | +0.0624 | False | `NOT_SUPERIOR` | +0.0880 (0.4842, `NOT_SUPERIOR`) |
| `apop` | +0.0081 | 0.2810 | 1.0000 | 1.0000 | +0.1323 | `[-0.0515, +0.0517]` | -0.0406 | -0.0052 | False | `NOT_SUPERIOR` | +0.0346 (0.0973, `NOT_SUPERIOR`) |
| `deeppocket` | -0.0047 | 1.0000 | 1.0000 | 1.0000 | -0.1534 | `[-0.0600, +0.0283]` | -0.0543 | -0.0139 | False | `NOT_SUPERIOR` | +0.0218 (0.6484, `NOT_SUPERIOR`) |
| `mef_allosite` | -0.0177 | 1.0000 | 1.0000 | 1.0000 | -0.3333 | `[-0.0743, +0.0191]` | -0.0408 | -0.0285 | False | `NOT_SUPERIOR` | +0.0088 (1.0000, `NOT_SUPERIOR`) |
| `ifsite` | -0.0243 | 1.0000 | 1.0000 | 1.0000 | -0.4974 | `[-0.0568, +0.0192]` | -0.0644 | -0.0267 | False | `NOT_SUPERIOR` | +0.0022 (1.0000, `NOT_SUPERIOR`) |
| `allopred` | -0.0388 | 1.0000 | 1.0000 | N/A | -0.4021 | `[-0.0944, -0.0060]` | -0.0625 | -0.0422 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0123 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `essa_fpocket` | -0.0442 | 1.0000 | 1.0000 | 1.0000 | -0.2646 | `[-0.1214, -0.0083]` | -0.0699 | -0.0570 | False | `NOT_SUPERIOR` | -0.0178 (1.0000, `NOT_SUPERIOR`) |

### 3.2 Full `v1.3` `tier1_dev` (`n = 27`) vs. Pure Traditional ML Reference (`p2rank`, `0.1271`, `m_comp = 6`, `m_global = 42`)

| Solver | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=6)` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | Bay `P(C>B)` | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | +0.0816 | 0.1292 | 0.7751 | 1.0000 | +0.2540 | `[+0.0097, +0.1863]` | +0.0000 | +0.0860 | 0.9002 | `NOT_SUPERIOR` |
| `apop` | +0.0282 | 0.1804 | 0.9020 | 1.0000 | +0.2063 | `[-0.0158, +0.0757]` | -0.0173 | +0.0183 | 0.6575 | `NOT_SUPERIOR` |
| `deeppocket` | +0.0155 | 0.4953 | 1.0000 | 1.0000 | +0.0053 | `[-0.0207, +0.0572]` | -0.0310 | +0.0096 | 0.2470 | `NOT_SUPERIOR` |
| `mef_allosite` | +0.0025 | 1.0000 | 1.0000 | 1.0000 | -0.0053 | `[-0.0325, +0.0354]` | -0.0175 | -0.0049 | 0.0725 | `NOT_SUPERIOR` |
| `ifsite` | -0.0042 | 1.0000 | 1.0000 | 1.0000 | -0.1746 | `[-0.0580, +0.0640]` | -0.0411 | -0.0031 | 0.1875 | `NOT_SUPERIOR` |
| `allopred` | -0.0187 | 1.0000 | 1.0000 | N/A | -0.1693 | `[-0.0564, +0.0102]` | -0.0392 | -0.0187 | 0.0400 | `SEED_REGIME_UNCOMPARABLE` |
| `essa_fpocket` | -0.0241 | 1.0000 | 1.0000 | 1.0000 | -0.3757 | `[-0.0625, +0.0169]` | -0.0466 | -0.0334 | 0.0105 | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_comp = 6`, `m_global = 42`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_1sided` | `L2/L3` `p_Holm` | `L2/L3` Inf? | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_1sided` | `Strict-L0` Inf? | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | 13/27 | 0.1655 | 0.1079 | -0.0577 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 8/27 | 0.0653 | -0.0469 | 1.0000 | False/True | `NOT_SUPERIOR` |
| `apop` | 27/27 (0-ML) | 0.1472 | 0.1553 | +0.0081 | 0.2810 | 1.0000 | False/False | `NOT_SUPERIOR` | 27/27 (0-ML) | 0.1553 | +0.0081 | 0.2810 | False/False | `NOT_SUPERIOR` |
| `deeppocket` | 16/27 | 0.1448 | 0.1403 | -0.0046 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 4/27 | 0.1084 | +0.0509 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `mef_allosite` | 23/27 | 0.1305 | 0.1298 | -0.0008 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 16/27 | 0.1234 | -0.0087 | 1.0000 | False/False | `NOT_SUPERIOR` |
| `ifsite` | 14/27 | 0.1287 | 0.1011 | -0.0276 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 3/27 | 0.0445 | -0.1159 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `allopred` | 25/27 | 0.1523 | 0.1122 | -0.0400 | 1.0000 | 1.0000 | False/False | `SEED_REGIME_UNCOMPARABLE` | 18/27 | 0.1041 | -0.0328 | 1.0000 | False/False | `SEED_REGIME_UNCOMPARABLE` |
| `essa_fpocket` | 27/27 (0-ML) | 0.1472 | 0.1029 | -0.0442 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 27/27 (0-ML) | 0.1029 | -0.0442 | 1.0000 | False/False | `NOT_SUPERIOR` |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 27`) and `aux_rigid_negatives` Specificity (`n = 11`)

Verbatim from [hybrid_tier1_ablations.json](../results/hybrid_tier1_ablations.json) (`R1 -> R2` / `R1 -> R3`) and [hybrid_aux_rigid_specificity.json](../results/hybrid_aux_rigid_specificity.json) (`aux_rigid_negatives` specificity).

| Solver | `R3` Policy | `R1->R2` (`ok/27`: PR / `ΔPR`) | `R1->R3` (`ok/27`: PR / `ΔPR`) | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `deepallo` | `unsupported` | 27/27: 0.1285 (-0.0802) | 0/27: 0.0000 (-0.2087) | 0.6397 | **0.6364** | 0.5758 | **0.5859** | 27.3% (3/11) | 18.2% (2/11) | — |
| `apop` | `unsupported` | 27/27: 0.0887 (-0.0666) | 0/27: 0.0000 (-0.1553) | 0.6734 | **0.6835** | 0.3030 | **0.3535** | 72.7% (8/11) | 90.9% (10/11) | — |
| `deeppocket` | `unsupported` | 27/27: 0.0903 (-0.0522) | 0/27: 0.0000 (-0.1425) | 0.6077 | **0.6667** | 0.3603 | **0.3367** | 54.5% (6/11) | 81.8% (9/11) | — |
| `mef_allosite` | `unsupported` | 27/27: 0.0712 (-0.0583) | 0/27: 0.0000 (-0.1295) | 0.5825 | **0.5825** | 0.3064 | **0.3030** | 36.4% (4/11) | 100.0% (11/11) | — |
| `ifsite` | `unsupported` | 27/27: 0.1229 (+0.0000) | 0/27: 0.0000 (-0.1229) | 0.7710 | **0.7609** | 0.3569 | **0.3805** | 27.3% (3/11) | 72.7% (8/11) | — |
| `allopred` | `unsupported` | 27/27: 0.0824 (-0.0259) | 0/27: 0.0000 (-0.1084) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.7239, SR=0.7071, H*=0.2290, H*SR=0.2424, FAR=45.5% |
| `essa_fpocket` | `unsupported` | 27/27: 0.0536 (-0.0493) | 0/27: 0.0000 (-0.1029) | 0.5606 | **0.5118** | 0.4815 | **0.4680** | 63.6% (7/11) | 90.9% (10/11) | — |

---

## 5. Auxiliary Kinome Generalizability Panel (`aux_kinase_allostery`, `n = 18`)

Verbatim from [hybrid_aux_kinase_summary.json](../results/hybrid_aux_kinase_summary.json).

| Rank | Solver | Track | `ok/18` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=15`) | Cry (`n=3`) | `C2A Patch z` (`p<0.05`) | Inv. Drift | Med RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `deeppocket` | B | 18/18 | 0.2990 | 0.7397 | 0.2400 | 50.0% | 50.0% | 50.0% | 0.3225 | 0.1819 | +1.9404 (9/18) | `0.00e+00` | 8.67s |
| 2 | `ifsite` | B | 18/18 | 0.2553 | 0.6929 | 0.1659 | 44.4% | 27.8% | 50.0% | 0.2728 | 0.1678 | +1.0708 (9/18) | `0.00e+00` | 22.94s |
| 3 | `deepallo` | B | 18/18 | 0.2262 | 0.6502 | 0.1895 | 38.9% | 38.9% | 61.1% | 0.2259 | 0.2276 | +1.4253 (7/18) | `0.00e+00` | 19.73s |
| 4 | `mef_allosite` | B | 18/18 | 0.2233 | 0.6854 | 0.2215 | 38.9% | 44.4% | 61.1% | 0.2520 | 0.0798 | +1.3974 (6/18) | `0.00e+00` | 16.98s |
| 5 | `apop` | B | 18/18 | 0.2208 | 0.6676 | 0.1819 | 38.9% | 33.3% | 50.0% | 0.2513 | 0.0681 | +1.5794 (6/18) | `0.00e+00` | 8.36s |
| 6 | `allopred` | B | 18/18 | 0.1942 | 0.6609 | 0.1965 | 38.9% | 33.3% | 61.1% | 0.2166 | 0.0821 | +1.0178 (7/18) | `0.00e+00` | 7.00s |
| 7 | `essa_fpocket` | B | 18/18 | 0.1749 | 0.6761 | 0.2005 | 44.4% | 33.3% | 61.1% | 0.1942 | 0.0788 | +1.3908 (7/18) | `0.00e+00` | 8.19s |
