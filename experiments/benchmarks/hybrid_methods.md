# Hybrid Methods (4th Formal Paradigm) — Benchmark Report (`evalpipe Protocol v3.4`, `v1.2`)

> **Status:** `V1.2_LOCKED` (`HARNESS_VERSION = 0.5.0` | `evalpipe Protocol v3.4` | `7 / 7` Active Solvers `25/25 ok` & `SE(3) + Permutation` Invariant | Formal 4th Paradigm `taxonomy_group = "hybrid"` across `H-CC`, `H-CM`, `H-CD`, `H-MD`)  
> **Scope & Provenance:** Authoritative living benchmark of **7 active Hybrid** solvers spanning all four Policy D2 multi-mechanism subtypes: **`H-CC`** zero-ML Classical+Classical (`apop`, `essa_fpocket`), **`H-CM`** Classical+Traditional ML (`allopred`, Option A `local-mac-fpocket-4.2.3` + 20-core `lab-pro6000-official` with `0.000e+00` cross-host parity), **`H-CD`** Classical+Deep Learning (`deeppocket`, inferred on `lab-pro6000`), and **`H-MD`** Traditional ML+Deep Learning incl. 3-way C+M+D (`deepallo`, `mef_allosite` [inferred on `lab-pro6000`], `ifsite` [native `np.nan` missing-N fix]). Evaluated symmetrically under `evalpipe 0.5.0` / Protocol `v3.4` on locked `v1.2` `tier1_dev` (`n = 25`, `N_eff = 24`: `16` preformed, `9` cryptic; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `stall_timeout_sec = 300.0`, `timeout_sec = 7200.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.2` SHA-256 `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c` (`git_commit_sha = d8ebf9e`) | Compact Verified Results (`<= 250 KB`): [hybrid_tier1_summary.json](../results/hybrid_tier1_summary.json), [hybrid_tier1_comparisons.json](../results/hybrid_tier1_comparisons.json), [hybrid_tier1_ablations.json](../results/hybrid_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [classical_physics.md](classical_physics.md), [traditional_ml.md](traditional_ml.md), [deep_learning.md](deep_learning.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Hybrid Ceiling (`0 / 7` `SUPERIOR` vs. `pykvfinder`, `fpocket_volume`, or `p2rank`) & ASD Memorization Exposure:** All 7 active Hybrid solvers complete **`25 / 25` (`100.0%`)** targets (`0` failures, `0.00e+00` SE(3) drift). **`deepallo`** (`H-MD`, FPocket + MTL-ProtBERT-BFD + AutoGluon) leads Hybrid on Full `v1.2` `tier1_dev` at **`PR-AUC = 0.2372`**, **`AUROC = 0.6882`**, **`max-JI@5 = 0.1979`**, **`Top-5 = 40.0%`**, **`DCC <= 10 Å = 56.0%`** (Native-Pocket JI@5 **`0.2799`** on `21/25`; vs `pykvfinder`: `ΔPR-AUC = +0.0904`, `p_1sided = 0.0137`, `p_Holm (m=7) = 0.0962`, `p_Holm_global (M=48) = 0.6595`, `NOT_SUPERIOR`). **However, `deepallo` exhibits severe ASD2019 memorization**, collapsing from **`0.3111`** (`15` leaked targets) to **`0.1262`** (`10/25` `L2/L3`-clean; **`+0.1849` inflation**) and **`0.1102`** (`6/25` `Strict-L0`), falling below zero-ML `pykvfinder` on shared Zero-Leakage (`Δ = -0.0365`).
2. **`H-CD` Champion (`deeppocket`) & Zero-ML `H-CC` Leader (`apop`):** **`deeppocket`** (`H-CD`, `lab-pro6000`) reaches **`PR-AUC = 0.1692`**, **#1 overall canonical `max-JI@5 = 0.2041`**, **#1 overall `DCA <= 4 Å = 44.0%`**, **`DCC <= 10 Å = 56.0%`**, **`Top-5 = 40.0%`**, and **#1 overall Native-Pocket JI@5 (`0.2801` on `16/25`, `50.0%` Native Top-5)**, while retaining **`0.1648`** (`15/25` `L2/L3`-clean, minimal `+0.0110` inflation). Zero-ML **`apop`** (`H-CC`, `uses_external_ml = False`, `25/25` Zero-Leakage & Strict-L0 clean) achieves **`PR-AUC = 0.1571`**, **`AUROC = 0.6605`**, **`max-JI@5 = 0.1722`**, **`Top-5 = 28.0%`**, **`DCA = 36.0%`** (Native-Pocket JI@5 `0.2578` on `17/25`; vs `fpocket_volume` `Δ = +0.0267`, `p_1sided = 0.0111`, `p_Holm (m=7) = 0.0779`, `NOT_SUPERIOR`).
3. **Major `evalpipe 0.5.0` Engineering Rescues (`allopred` `2.15×` Lift, `ifsite` #1 Specificity, Uncapped `essa_fpocket`):** Uncapping `allopred` (`H-CM`, seeded) via approved Option A (`local-mac-fpocket-4.2.3` + 20-core `lab-pro6000-official`, `0.000e+00` cross-host parity) lifts completion from `16/25` to **`25/25 ok`** and PR-AUC **`2.15×`** (`0.0554 -> 0.1189`, `Top-5 = 28.0%`, Sym-Top5 `32.0%`, `23/25` clean `0.1241`; cleanly flagged `SEED_REGIME_UNCOMPARABLE` vs unseeded baselines). **`ifsite`** (`H-MD`, native `np.nan` missing-N fix) reaches `25/25 ok` (`PR-AUC = 0.1316`, Cryptic `0.1937`, Sym-Top5 `20.0%`) and achieves the **#1 specificity across all 44 evaluated solvers (`Size-Resid SepAUROC = 0.8143`, `Z_spatial = 0.8057`)**. **`mef_allosite`** (`H-MD`, `lab-pro6000`) achieves `0.1287` (`21/25` clean `0.1288`, `13/25` Strict-L0 `0.1213`, zero leakage inflation), and uncapped zero-ML **`essa_fpocket`** (`H-CC`) completes `25/25 ok` (`0.0989`, Sym-Top5 `28.0%`).
4. **`R1 -> R2` Cβ Sensitivity & Universal `R1 -> R3` Collapse (`7 / 7`):** Under `R1 -> R2` Cβ degradation, backbone-native **`ifsite`** is 100% invariant (`0.1316 -> 0.1316`, `+0.0000`), while FPocket-seeded hybrids drop sharply (`deepallo -0.0888`, `deeppocket -0.0815`, `apop -0.0754`, `mef_allosite -0.0611`). Under `R1 -> R3` Cα-only degradation, all `7/7` active hybrids (`r3_policy = 'unsupported'`) fail `100.0%` (`0.0000`).

### Mandatory Provenance, Wrapper & D3 Disclosures

- **Corrected `APOP` Bibliographic Citation & Upstream Implementation Quirks:** Fixed author attribution to **Kumar, Kaynak, Dorman, Doruker & Jernigan (2023)**, *Bioinformatics* `39(5):btad275`, DOI `10.1093/bioinformatics/btad275`. Official `Ambuj-UF/APOP` (`uses_external_ml = False`, FPocket `val[7]` LHD + GNM $\gamma = 10$) is wrapped verbatim with an outer single-pocket `std == 0` guard; upstream quirks at `Ambuj-UF/APOP/src/allostery.py:170,197,219-227` (unguarded `numpy.std`, 9 perturbed modes `[1:10]` instead of 15, and `rem_mode = None` before `pop`) remain disclosed verbatim (`NR-006`).
- **`ifsite` (`H-MD`) Continuous Multi-Chain Mean Wrapper & Native `np.nan` Missing-`N` Fix:** Evaluates all cleaned chains on the official 40 LightGBM checkpoints using continuous ensemble mean `mean(p_1..p_40)` (avoiding binary `40/40` tie collapse and chain-0 truncation). `build_backbone_coords_per_chain(..., reconstruct_missing_nc=False)` now leaves rare missing terminal `N`/`C` atoms as `np.nan` matching upstream `esm.inverse_folding.util.extract_coords_from_structure`, while strictly refusing `Tier R3` Cα-only inputs (`NR-007`).
- **`allopred` Option A Cross-Host Execution Provenance:** Executed `fpocket 4.2.3` locally on Apple Silicon (`local-mac-fpocket-4.2.3`) and ran the parallelized 20-core ANM + SVM-Light feature extraction on `lab-pro6000-official` (`0` holdout files on remote workstation), verified bit-identical (`max_abs_diff = 0.000e+00`) against local execution on `1SUG_1T49_892`, and scored locally through unmodified `evalpipe 0.5.0` (`281/281` cache hits, `0` misses; `2.15×` PR-AUC lift from uncapping `900 s`).
- **`lab-pro6000` Remote GPU/Linux Provenance (`deeppocket`, `mef_allosite`):** Executed on `lab-pro6000` (Ubuntu 24.04 x86_64, NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GiB VRAM, `sm_120`; named Docker containers `--name evalpipe-<solver>-<uuid>` with `finally: docker rm -f` cleanup) strictly on locked `v1.2` `tier1_dev` (`n = 25`) and `aux_rigid_negatives` (`n = 14`) (`0` holdout/challenge files synced on BOTH `lab-pro6000` and `lab-pro6000-official`), with 6-target × 2-rotation on-GPU SE(3) verification (`0.00e+00` drift), then scored locally via unmodified `evalpipe 0.5.0` (`4/4` local manifest SHA-256 verified).
- **Retired & Disqualified Solvers (`NR-006` & `NR-007`):** `STRESS` remains permanently disqualified under Policy D3 (`NR-006`). Under Stage A Option C strict methodological purity (`NR-007`), the wrapper-defined DCCM shortest-path readout baseline that never read community assignments was cleanly retired from the active registry.

---

## 1. Baselines Catalog & Provenance (7 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | Host | `R3` Policy | SE(3) Canon? |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: | :-: |
| `deepallo` | **DeepAllo** (Khokhar, Keskin & Gursoy, 2025) | *Bioinformatics* — `10.1093/bioinformatics/btaf294` | `H-MD` (3-way) | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 19 features + MTL-ProtBERT-BFD + AutoGluon 1.1.1 (ASD_Release_201909, 1,832 PDBs) | local | `unsupported` | `True` |
| `deeppocket` | **DeepPocket** (Aggarwal et al., 2021) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.1c00799` | `H-CD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 3.0 barycenters + `libmolgrid` 0.5 Å voxelization + 3D CNN ranker + 3D U-Net (`Crystal_Holo_scPDB2017`) | `lab-pro6000` | `unsupported` | `True` |
| `apop` | **APOP** (Kumar, Kaynak, Dorman, Doruker & Jernigan, 2023) | *Bioinformatics* — `10.1093/bioinformatics/btad275` | `H-CC` (0-ML) | [classical_hybrid.py](../../src/allostery/hybrid/classical_hybrid.py) | FPocket `LHD` (`val[7]`) + GNM ($R_c=10\text{ Å}, \gamma=10$) perturbation shift `s_p=(z_p+z_h)/2` | local | `unsupported` | `True` |
| `ifsite` | **IF-SitePred** (Carbery et al., 2024) | *J. Cheminform.* — `10.1186/s13321-024-00821-4` | `H-MD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | Frozen ESM-IF1 (512-d, native `np.nan` missing-N masking) + 40 LightGBM ensemble mean `mean(p_1..p_40)` (BindingMOAD) | local | `unsupported` | `True` |
| `mef_allosite` | **MEF-AlloSite** (Ugurlu, McDonald & He, 2024) | *J. Cheminform.* — `10.1186/s13321-024-00882-5` | `H-MD` (3-way) | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 19 + 9,460 seq/struct feats + 15 AutoGluon 0.6.2 (GBDT/RF/NN) models (90 Huang ASD) | `lab-pro6000` | `unsupported` | `True` |
| `allopred` | **AlloPred** (Greener & Sternberg, 2015) | *BMC Bioinformatics* — `10.1186/s12859-015-0771-1` | `H-CM` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 4.2.3 + ProDy ANM perturbation ($R_c=15\text{ Å}$) + `SVM-Light` RBF (79 ASD training PDBs; seeded; Option A) | Mac + `lab-pro6000-official` | `unsupported` | `True` |
| `essa_fpocket` | **ESSA + FPocket** (Kaynak, Bahar & Doruker, 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | `H-CC` (0-ML) | [classical_hybrid.py](../../src/allostery/hybrid/classical_hybrid.py) | Official `ProDy 2.4.1` `ESSA.scanPockets()` / `rankPockets()` (GNM z-score + FPocket `LHD`) | local | `unsupported` | `True` |

---

## 2. Full `v1.2` `tier1_dev` (`n = 25`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Every metric below matches [hybrid_tier1_summary.json](../results/hybrid_tier1_summary.json) verbatim under fixed-denominator `n = 25` accounting (Oracle ceiling `mean_oracle_ceiling_max_ji = 0.8546`).

| Rank | Solver | Subtype | `ok/25` | Full PR-AUC | Full AUROC | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=16`) | Cry (`n=9`) | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `deepallo` | `H-MD` | 25/25 | 0.2372 | 0.6882 | 0.1979 | 40.0% (40.0%) | 0.2799 (21/25) | 32.0% | 56.0% | 0.2262 | 0.2567 | 10/25: 0.1262 (+0.1849) | 6/25: 0.1102 | `0.00e+00` | 12.56s / 14.11s |
| 2 | `deeppocket` | `H-CD` | 25/25 | 0.1692 | 0.6522 | 0.2041 | 40.0% (40.0%) | 0.2801 (16/25) | 44.0% | 56.0% | 0.1689 | 0.1697 | 15/25: 0.1648 (+0.0110) | 4/25: 0.1020 | `0.00e+00` | 28.71s / 32.53s |
| 3 | `apop` | `H-CC` | 25/25 | 0.1571 | 0.6605 | 0.1722 | 28.0% (28.0%) | 0.2578 (17/25) | 36.0% | 40.0% | 0.1618 | 0.1488 | 25/25 (0-ML): 0.1571 | 25/25 (0-ML): 0.1571 | `0.00e+00` | 8.88s / 51.84s |
| 4 | `ifsite` | `H-MD` | 25/25 | 0.1316 | 0.6494 | 0.0953 | 16.0% (20.0%) | N/A | 8.0% | 20.0% | 0.0966 | 0.1937 | 14/25: 0.1077 (+0.0541) | 2/25: 0.0357 | `0.00e+00` | 13.31s / 15.00s |
| 5 | `mef_allosite` | `H-MD` | 25/25 | 0.1287 | 0.6509 | 0.1534 | 28.0% (28.0%) | 0.2183 (16/25) | 20.0% | 36.0% | 0.1278 | 0.1303 | 21/25: 0.1288 (-0.0009) | 13/25: 0.1213 | `0.00e+00` | 12.06s / 15.99s |
| 6 | `allopred` | `H-CM` | 25/25 | 0.1189 | 0.6335 | 0.1290 | 28.0% (32.0%) | 0.1520 (16/25) | 20.0% | 32.0% | 0.1080 | 0.1383 | 23/25: 0.1241 (-0.0656) | 16/25: 0.0952 | `0.00e+00` | 16.72s / 340.40s |
| 7 | `essa_fpocket` | `H-CC` | 25/25 | 0.0989 | 0.6452 | 0.1620 | 24.0% (28.0%) | 0.2189 (23/25) | 24.0% | 44.0% | 0.1016 | 0.0942 | 25/25 (0-ML): 0.0989 | 25/25 (0-ML): 0.0989 | `0.00e+00` | 22.75s / 199.87s |

---

## 3. Pre-Registered Native `evalpipe 0.5.0 compare` Paired Tests (`m_paradigm = 7`, `m_global = 48`)

Verbatim from [hybrid_tier1_comparisons.json](../results/hybrid_tier1_comparisons.json). Uses `evalpipe 0.5.0` one-sided superiority step-down Holm (`p_1sided`), directional `ΔAUROC >= 0` non-regression co-gate, nonparametric prevalence neutrality check (`Prev-NP`), and `SEED_REGIME_UNCOMPARABLE` guard.

### 3.1 Full `v1.2` `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1468`) & `fpocket_volume` (`0.1304`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=7)` | `p_Holm_global (M=48)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Prev-NP` | Cancel? | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | +0.0904 | 0.0137 | 0.0962 | 0.6595 | +0.5015 | `[+0.0080, +0.1821]` | -0.0095 | True | False | `NOT_SUPERIOR` | +0.1068 (0.0834, `NOT_SUPERIOR`) |
| `deeppocket` | +0.0224 | 1.0000 | 1.0000 | 1.0000 | +0.0338 | `[-0.0382, +0.0745]` | -0.0455 | False | True | `NOT_SUPERIOR` | +0.0388 (0.3908, `NOT_SUPERIOR`) |
| `apop` | +0.0103 | 0.1694 | 1.0000 | 1.0000 | +0.2246 | `[-0.0502, +0.0566]` | -0.0372 | False | True | `NOT_SUPERIOR` | +0.0267 (0.0779, `NOT_SUPERIOR`) |
| `ifsite` | -0.0152 | 1.0000 | 1.0000 | 1.0000 | -0.3169 | `[-0.0460, +0.0154]` | -0.0483 | False | False | `NOT_SUPERIOR` | +0.0012 (1.0000, `NOT_SUPERIOR`) |
| `mef_allosite` | -0.0181 | 1.0000 | 1.0000 | 1.0000 | -0.2123 | `[-0.0779, +0.0222]` | -0.0467 | False | True | `NOT_SUPERIOR` | -0.0017 (1.0000, `NOT_SUPERIOR`) |
| `allopred` | -0.0279 | 1.0000 | 1.0000 | N/A | -0.2308 | `[-0.0834, +0.0062]` | -0.0642 | False | False | `SEED_REGIME_UNCOMPARABLE` | -0.0115 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `essa_fpocket` | -0.0479 | 1.0000 | 1.0000 | 1.0000 | -0.3169 | `[-0.1270, -0.0107]` | -0.0524 | False | False | `NOT_SUPERIOR` | -0.0315 (1.0000, `NOT_SUPERIOR`) |

### 3.2 Full `v1.2` `tier1_dev` (`n = 25`) vs. Pure Traditional ML Reference (`p2rank`, `0.1448`, `m_paradigm = 7`, `m_global = 48`)

| Solver | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=7)` | `p_Holm_global (M=48)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | +0.0924 | 0.0600 | 0.4198 | 1.0000 | +0.3600 | -0.0135 | +0.0962 | False | `NOT_SUPERIOR` |
| `deeppocket` | +0.0244 | 1.0000 | 1.0000 | 1.0000 | +0.0400 | -0.0495 | +0.0240 | False | `NOT_SUPERIOR` |
| `apop` | +0.0123 | 0.2539 | 1.0000 | 1.0000 | +0.1569 | -0.0412 | +0.0100 | False | `NOT_SUPERIOR` |
| `ifsite` | -0.0132 | 1.0000 | 1.0000 | 1.0000 | -0.1631 | -0.0523 | -0.0001 | True | `NOT_SUPERIOR` |
| `mef_allosite` | -0.0161 | 1.0000 | 1.0000 | 1.0000 | -0.1262 | -0.0508 | -0.0162 | False | `NOT_SUPERIOR` |
| `allopred` | -0.0259 | 1.0000 | 1.0000 | N/A | -0.3108 | -0.0682 | -0.0221 | False | `SEED_REGIME_UNCOMPARABLE` |
| `essa_fpocket` | -0.0459 | 1.0000 | 1.0000 | 1.0000 | -0.4831 | -0.0565 | -0.0474 | False | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_paradigm = 7`, `m_global = 48`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_1sided` | `L2/L3` `p_Holm` | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_1sided` | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | 10/25 | 0.1627 | 0.1262 | -0.0365 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 6/25 | 0.1102 | +0.0285 | 0.3438 | `NOT_SUPERIOR` |
| `deeppocket` | 15/25 | 0.1381 | 0.1648 | +0.0267 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 4/25 | 0.1020 | +0.0475 | 1.0000 | `NOT_SUPERIOR` |
| `apop` | 25/25 (0-ML) | 0.1468 | 0.1571 | +0.0103 | 0.1694 | 1.0000 | `NOT_SUPERIOR` | 25/25 (0-ML) | 0.1571 | +0.0103 | 0.1694 | `NOT_SUPERIOR` |
| `ifsite` | 14/25 | 0.1180 | 0.1077 | -0.0102 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 2/25 | 0.0357 | -0.0524 | 1.0000 | `NOT_SUPERIOR` |
| `mef_allosite` | 21/25 | 0.1285 | 0.1288 | +0.0003 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 13/25 | 0.1213 | +0.0002 | 1.0000 | `NOT_SUPERIOR` |
| `allopred` | 23/25 | 0.1523 | 0.1241 | -0.0281 | 1.0000 | 1.0000 | `SEED_REGIME_UNCOMPARABLE` | 16/25 | 0.0952 | -0.0320 | 1.0000 | `SEED_REGIME_UNCOMPARABLE` |
| `essa_fpocket` | 25/25 (0-ML) | 0.1468 | 0.0989 | -0.0479 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 25/25 (0-ML) | 0.0989 | -0.0479 | 1.0000 | `NOT_SUPERIOR` |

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

Verbatim from [hybrid_tier1_ablations.json](../results/hybrid_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json). Co-primary `Size-Resid SepAUROC` regresses `Z_spatial ~ 1 + log(N_surf)` across positives + negatives.

| Solver | `R3` Policy | `R1->R2` (`ok/25`: PR / `ΔPR`) | `R1->R3` (`ok/25`: PR / `ΔPR`) | `Z_spatial` SepAUROC | **Size-Resid SepAUROC** | Adaptive FAR (`n/14`) | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `deepallo` | `unsupported` | 25/25: 0.1483 (-0.0888) | 0/25: 0.0000 (-0.2372) | 0.5429 | **0.5629** | 50.0% (7/14) | — |
| `deeppocket` | `unsupported` | 25/25: 0.0877 (-0.0815) | 0/25: 0.0000 (-0.1692) | 0.6371 | **0.6543** | 35.7% (5/14) | — |
| `apop` | `unsupported` | 25/25: 0.0817 (-0.0754) | 0/25: 0.0000 (-0.1571) | 0.5829 | **0.5857** | 78.6% (11/14) | — |
| `ifsite` | `unsupported` | 25/25: 0.1316 (+0.0000) | 0/25: 0.0000 (-0.1316) | 0.8057 | **0.8143** | 35.7% (5/14) | — |
| `mef_allosite` | `unsupported` | 25/25: 0.0676 (-0.0611) | 0/25: 0.0000 (-0.1287) | 0.4057 | **0.4114** | 64.3% (9/14) | — |
| `allopred` | `unsupported` | — | 0/25: 0.0000 (-0.1189) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.6257, SizeRes=0.6200, FAR=42.9% |
| `essa_fpocket` | `unsupported` | — | 0/25: 0.0000 (-0.0989) | 0.5914 | **0.5800** | 78.6% (11/14) | — |
