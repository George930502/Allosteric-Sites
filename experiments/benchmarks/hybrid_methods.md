# Hybrid Methods (4th Formal Paradigm) — Benchmark Report (`evalpipe Protocol v3.3`, `v1.1`)

> **Status:** `V1.1_LOCKED` (`HARNESS_VERSION = 0.4.0` | `evalpipe Protocol v3.3` | `8 / 8` Active Solvers `SE(3) + Permutation` Invariant | Formal 4th Paradigm `taxonomy_group = "hybrid"` across `H-CC`, `H-CM`, `H-CD`, `H-MD`)  
> **Scope & Provenance:** Authoritative living benchmark of **8 active Hybrid** solvers spanning all four Policy D2 multi-mechanism subtypes: **`H-CC`** zero-ML Classical+Classical (`apop`, `essa_fpocket`, `bio3d_nma_cna`), **`H-CM`** Classical+Traditional ML (`allopred`), **`H-CD`** Classical+Deep Learning (`deeppocket`, inferred on `lab-pro6000`), and **`H-MD`** Traditional ML+Deep Learning incl. 3-way C+M+D (`deepallo`, `mef_allosite` [inferred on `lab-pro6000`], `ifsite`). Evaluated symmetrically under `evalpipe 0.4.0` / Protocol `v3.3` on locked `v1.1` `tier1_dev` (`n = 25`, `N_eff = 25`: `14` preformed, `11` cryptic; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.1` SHA-256 `fece854ad59b540ea510d1b5e57247c2450aa8b283fc75705029ec5bc23eeba2` (`git_commit_sha = c98a545`) | Compact Verified Results (`<= 250 KB`): [hybrid_tier1_summary.json](../results/hybrid_tier1_summary.json), [hybrid_tier1_comparisons.json](../results/hybrid_tier1_comparisons.json), [hybrid_tier1_ablations.json](../results/hybrid_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [classical_physics.md](classical_physics.md), [traditional_ml.md](traditional_ml.md), [deep_learning.md](deep_learning.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Highest Raw Ceiling Across All 52 Solvers — Yet `0 / 8` `SUPERIOR`:** **`deepallo`** (`H-MD`, FPocket + MTL-ProtBERT-BFD + AutoGluon) achieves the highest Full `v1.1` `tier1_dev` score across all 4 paradigms at **`PR-AUC = 0.2013`**, **`AUROC = 0.7084`**, **`max-JI@5 = 0.1942`**, **`Top-5 Hit = 48.0%`**, **`DCA <= 4 Å = 40.0%`**, **`DCC <= 10 Å = 48.0%`** (vs `pykvfinder`: `ΔPR-AUC = +0.0752`, `p_Holm (m=8) = 0.7512`, `p_Holm_global (M=50) = 1.0000`, `NOT_SUPERIOR`). **However, `deepallo` suffers severe ASD2023 memorization**, collapsing from **`0.3165`** (`12` leaked) to **`0.0948`** (`13/25` `L2/L3`-clean; **`+0.2217` inflation**) and **`0.0957`** (`6/25` `Strict-L0`), falling below zero-ML `pykvfinder` on shared Zero-Leakage (`Δ = -0.0372`).
2. **Zero-ML Hybrid Breakthrough (`apop`, `H-CC`) & `H-CD` Champion (`deeppocket`):** Zero-ML **`apop`** (`uses_external_ml = False`, `25/25` Zero-Leakage & Strict-L0 clean) achieves **`PR-AUC = 0.1550`**, **`AUROC = 0.7294`**, **`max-JI@5 = 0.1689`**, **`Top-5 = 32.0%`**, **`DCC = 48.0%`**, outperforming every Pure Classical solver (`pykvfinder` `0.1260`; vs `fpocket_volume` `Δ = +0.0461`, raw `p = 0.0142`, `p_Holm (m=8) = 0.1139`, `NOT_SUPERIOR`). Newly onboarded **`deeppocket`** (`H-CD`, `lab-pro6000`) reaches **`PR-AUC = 0.1477`**, **#1 overall `max-JI@5 = 0.2034`**, **`Top-5 = 40.0%`**, **`DCA = 40.0%`**, and retains **`0.1347`** (`14/25` `L2/L3`-clean, `+0.0296` inflation) / **`0.1398`** (`6/25` `Strict-L0`).
3. **Remaining Hybrid Landscape & Wave C Falsifications:** **`mef_allosite`** (`H-MD`, `lab-pro6000`, 15 AutoGluon 0.6.2 ckpts) achieves `PR-AUC = 0.1122` (`20/25` `L2/L3`-clean `0.1015`, `14/25` `Strict-L0` `0.1023`), **`essa_fpocket`** (`H-CC`, zero-ML) scores `0.1098` (`22/25` ok, `3` large-assembly timeouts), **`ifsite`** (`H-MD`) scores `0.0882` (`24/25` ok, `14/25` clean `0.0616`), **`allopred`** (`H-CM`) hits `9/25` uniform 900s timeouts (`16/25` ok, `0.0554`), and reclassified **`bio3d_nma_cna`** (`H-CC`, sole `r3_policy = "native_ca"` hybrid) records `0.0%` Top-5 (`0.0254`, `21/25` ok, `4` timeouts; logged in `NR-006`).
4. **Universal `R3` Collapse (7/8) & Specificity:** All 7 FPocket/all-atom hybrids fail `100.0%` (`0.0000`) under synthetic `R1 -> R3`, leaving only `bio3d_nma_cna` (`0.0252`). On `aux_rigid_negatives` (`n = 14`), **`deepallo`** (`Z_spatial = 0.7086`, FAR `14.3%`), **`mef_allosite`** (`0.6971`, FAR `21.4%`), and **`deeppocket`** (`0.6771`, FAR `21.4%`) are well calibrated; seeded `allopred` and `bio3d_nma_cna` are reported as `N/A (seed_required)` alongside 12-residue BFS pseudo-seed diagnostics.

### Mandatory Provenance, Wrapper & D3 Disclosures

- **Corrected Bibliographic Citations:** Fixed previously misreported venues/DOIs for **`deepallo`** (*Bioinformatics* 2025, 41(6):btaf294, DOI `10.1093/bioinformatics/btaf294`, trained on `ASD2023`, 207 proteins) and **`ifsite` / IF-SitePred** (*Journal of Cheminformatics* 2024, 16:32, DOI `10.1186/s13321-024-00821-4`, trained on BindingMOAD).
- **`apop` (`H-CC`, zero-ML) Author-Faithful Wrapper & Upstream Defects:** Wraps official `Ambuj-UF/APOP` verbatim (reading only FPocket `val[7]` LHD + GNM $\gamma=10$, `uses_external_ml = False`) with an outer single-pocket `std == 0` guard to prevent `NaN` crashes. Upstream defects documented verbatim in `Ambuj-UF/APOP/src/allostery.py:170,197,219-227`: (i) unguarded `numpy.std(...)` division on 1-pocket targets (`L170,197`), (ii) slicing 9 perturbed modes `[1:10]` instead of the paper's 15 (`L219,227`), and (iii) resetting `rem_mode = None` before `eigen_vectors2.pop(rem_mode)` (`L220-225`), silently breaking injective mode pairing (`NR-006`).
- **`ifsite` (`H-MD`) Continuous Multi-Chain Ensemble Wrapper:** Official `binding-sites/src/predict_residues.py:49,59-65` scores only `chains[:1]` and applies a unanimous binary `40/40` intersection before PyMOL grid DBSCAN. Our wrapper evaluates all cleaned chains on the official 40 LightGBM checkpoints and outputs the continuous ensemble mean `mean(p_1..p_40)` required for `evalpipe` continuous `PR-AUC`/`AUROC` ranking and oligomeric parity.
- **`bio3d_nma_cna` Reclassification (`H-CC`):** Reclassified from Pure Classical to `hybrid (H-CC)` under Policy D2 because it explicitly composes two distinct classical engines (Cα NMA dynamic cross-correlation matrix `dccm` + Girvan–Newman community network analysis `cna`).
- **`lab-pro6000` Remote GPU/Linux Provenance (`deeppocket`, `mef_allosite`):** Executed on `lab-pro6000` (Ubuntu 24.04 x86_64, NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM, `sm_120`; `allostery/deeppocket:py310` & `allostery/mef-allosite:py37` with deterministic alpha-sphere union volume replacing `fpocket 4.0` MC `srand(time(NULL))` drift -> `0.00e+00` SE(3) drift) strictly on `v1.1` `tier1_dev` and `aux_rigid_negatives` (`0` holdout/challenge files synced), then scored locally via identical `evalpipe 0.4.0` (`4/4` local manifest SHA-256 verified). Verified checkpoint SHA-256s embedded in [hybrid_tier1_summary.json](../results/hybrid_tier1_summary.json).
- **`STRESS` Policy D3 Disqualification (`NR-006`):** Permanently disqualified from the active Hybrid (`H-CC`) benchmark because our prior private Cα rewrite diverged from official heavy-atom MC + MMTK Hinsen `CalphaForceField(2.5)` (`PMC4883016`), while official `.tools/repos/stress/surface_residue/code_pack/bindingSites` is a 2016 32-bit i386 Linux ELF requiring Python 2 and deprecated `MMTK` (full forensic post-mortem permanently logged in [negative_results.md](../negative_results.md) `NR-006`).

---

## 1. Baselines Catalog & Provenance (8 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | Host | `R3` Policy | SE(3) Canon? |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: | :-: |
| `deepallo` | **DeepAllo** (Khokhar, Keskin & Gursoy, 2025) | *Bioinformatics* — `10.1093/bioinformatics/btaf294` | `H-MD` (3-way) | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 19 features + MTL-ProtBERT-BFD + AutoGluon 1.1.1 (ASD2023, 207 proteins) | local | `unsupported` | `True` |
| `apop` | **APOP** (Kumar et al., 2023) | *Bioinformatics* — `10.1093/bioinformatics/btad275` | `H-CC` (0-ML) | [classical_hybrid.py](../../src/allostery/hybrid/classical_hybrid.py) | FPocket `LHD` (`val[7]`) + GNM ($R_c=10\text{ Å}, \gamma=10$) perturbation shift `s_p=(z_p+z_h)/2` | local | `unsupported` | `True` |
| `deeppocket` | **DeepPocket** (Aggarwal et al., 2021) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.1c00799` | `H-CD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 3.0 barycenters + `libmolgrid` 0.5 Å voxelization + 3D CNN ranker + 3D U-Net (sc-PDB v2017) | `lab-pro6000` | `unsupported` | `True` |
| `mef_allosite` | **MEF-AlloSite** (Ugurlu, McDonald & He, 2024) | *J. Cheminform.* — `10.1186/s13321-024-00882-5` | `H-MD` (3-way) | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket 19 + 9,460 seq/struct feats + 15 AutoGluon 0.6.2 (GBDT/RF/NN) models (90 Huang ASD) | `lab-pro6000` | `unsupported` | `True` |
| `essa_fpocket` | **ESSA + FPocket** (Kaynak, Bahar & Doruker, 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | `H-CC` (0-ML) | [classical_hybrid.py](../../src/allostery/hybrid/classical_hybrid.py) | Official `ProDy 2.4.1` `ESSA.scanPockets()` / `rankPockets()` (GNM z-score + FPocket `LHD`) | local | `unsupported` | `True` |
| `ifsite` | **IF-SitePred** (Carbery et al., 2024) | *J. Cheminform.* — `10.1186/s13321-024-00821-4` | `H-MD` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | Frozen ESM-IF1 (512-d) + 40 bootstrapped LightGBM ensemble mean `mean(p_1..p_40)` (BindingMOAD) | local | `unsupported` | `True` |
| `allopred` | **AlloPred** (Greener & Sternberg, 2015) | *BMC Bioinformatics* — `10.1186/s12859-015-0771-1` | `H-CM` | [learned_hybrid.py](../../src/allostery/hybrid/learned_hybrid.py) | FPocket + ProDy ANM perturbation ($R_c=15\text{ Å}$) + `SVM-Light` RBF (140 ASBench/ASD; seeded) | local | `unsupported` | `True` |
| `bio3d_nma_cna` | **Bio3D NMA-CNA** (Grant, 2006; Skjaerven, 2014) | *Bioinformatics* `10.1093/bioinformatics/btl461`; *BMC Bioinform.* `10.1186/s12859-014-0399-6` | `H-CC` (0-ML) | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | CRAN `Bio3D 2.4.5` Cα NMA `dccm` + `igraph` Girvan–Newman community network analysis (seeded) | local | `native_ca` | `False` |

---

## 2. Full `v1.1` `tier1_dev` (`n = 25`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Every metric below matches [hybrid_tier1_summary.json](../results/hybrid_tier1_summary.json) verbatim under fixed-denominator `n = 25` accounting.

| Rank | Solver | Subtype | `ok/25` | Full PR-AUC | Full AUROC | Full max-JI@5 | Top-5 Hit | `DCA<=4A` | `DCC<=10A` | Preformed (`n=14`) | Cryptic (`n=11`) | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `deepallo` | `H-MD` | 25/25 | 0.2013 | 0.7084 | 0.1942 | 48.0% | 40.0% | 48.0% | 0.1714 | 0.2392 | 13/25: 0.0948 (+0.2217) | 6/25: 0.0957 | `0.00e+00` |
| 2 | `apop` | `H-CC` | 25/25 | 0.1550 | 0.7294 | 0.1689 | 32.0% | 28.0% | 48.0% | 0.1447 | 0.1681 | 25/25: 0.1550 (0-ML) | 25/25: 0.1550 | `0.00e+00` |
| 3 | `deeppocket` | `H-CD` | 25/25 | 0.1477 | 0.7217 | 0.2034 | 40.0% | 40.0% | 44.0% | 0.1291 | 0.1714 | 14/25: 0.1347 (+0.0296) | 6/25: 0.1398 | `0.00e+00` |
| 4 | `mef_allosite` | `H-MD` | 25/25 | 0.1122 | 0.7057 | 0.1326 | 32.0% | 32.0% | 44.0% | 0.0939 | 0.1355 | 20/25: 0.1015 (+0.0534) | 14/25: 0.1023 | `0.00e+00` |
| 5 | `essa_fpocket` | `H-CC` | 22/25 | 0.1098 | 0.6536 | 0.1301 | 20.0% | 24.0% | 44.0% | 0.0818 | 0.1453 | 25/25: 0.1098 (0-ML) | 25/25: 0.1098 | `0.00e+00` |
| 6 | `ifsite` | `H-MD` | 24/25 | 0.0882 | 0.6144 | 0.0821 | 20.0% | 16.0% | 24.0% | 0.0707 | 0.1105 | 14/25: 0.0616 (+0.0606) | 2/25: 0.1133 | `0.00e+00` |
| 7 | `allopred` | `H-CM` | 16/25 | 0.0554 | 0.5732 | 0.0759 | 8.0% | 8.0% | 16.0% | 0.0327 | 0.0842 | 20/25: 0.0665 (-0.0558) | 15/25: 0.0405 | `0.00e+00` |
| 8 | `bio3d_nma_cna` | `H-CC` | 21/25 | 0.0254 | 0.3560 | 0.0119 | 0.0% | 0.0% | 4.0% | 0.0204 | 0.0316 | 25/25: 0.0254 (0-ML) | 25/25: 0.0254 | `0.00e+00` |

---

## 3. Pre-Registered Native `evalpipe compare` Paired Tests (`m_paradigm = 8`, `m_global = 50`)

Verbatim from [hybrid_tier1_comparisons.json](../results/hybrid_tier1_comparisons.json). Both within-paradigm (`m_paradigm = 8`) and global cross-paradigm (`m_global = 50`) Holm–Bonferroni adjusted $p$-values are co-reported alongside `opposite_sign_cancellation` (`< -0.03`) and 50/50 IPW $\Delta\text{PR-AUC}$.

### 3.1 Full `v1.1` `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1260`) & `fpocket_volume` (`0.1089`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=8)` | `p_Holm_global (M=50)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | +0.0752 | 0.1073 | 0.7512 | 1.0000 | +0.3723 | `[+0.0135, +0.1776]` | -0.0229 | +0.0748 | False | `NOT_SUPERIOR` | +0.0924 (1.0000, `NOT_SUPERIOR`) |
| `apop` | +0.0290 | 0.4418 | 1.0000 | 1.0000 | +0.1815 | `[-0.0334, +0.1019]` | -0.0019 | +0.0259 | False | `NOT_SUPERIOR` | +0.0461 (0.1139, `NOT_SUPERIOR`) |
| `deeppocket` | +0.0216 | 0.4261 | 1.0000 | 1.0000 | +0.1877 | `[-0.0425, +0.0769]` | -0.0096 | +0.0197 | False | `NOT_SUPERIOR` | +0.0388 (0.5284, `NOT_SUPERIOR`) |
| `mef_allosite` | -0.0139 | 0.4742 | 1.0000 | 1.0000 | -0.1692 | `[-0.0789, +0.0327]` | -0.0256 | -0.0159 | True | `NOT_SUPERIOR` | +0.0033 (1.0000, `NOT_SUPERIOR`) |
| `essa_fpocket` | -0.0163 | 0.8119 | 1.0000 | 1.0000 | -0.0585 | `[-0.0748, +0.0387]` | -0.0777 | -0.0170 | False | `NOT_SUPERIOR` | +0.0009 (1.0000, `NOT_SUPERIOR`) |
| `ifsite` | -0.0378 | 0.0034 | 0.0274 | 0.1710 | -0.6492 | `[-0.0649, -0.0051]` | -0.1169 | -0.0399 | False | `NOT_SUPERIOR` | -0.0207 (1.0000, `NOT_SUPERIOR`) |
| `allopred` | -0.0707 | 0.0001 | 0.0001 | N/A | -0.8400 | `[-0.1202, -0.0406]` | -0.1581 | -0.0721 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0535 (0.0014, `CROSS_TRACK_UNCOMPARABLE`) |
| `bio3d_nma_cna` | -0.1007 | 0.0000 | 0.0000 | N/A | -0.9631 | `[-0.1553, -0.0665]` | -0.3753 | -0.1045 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0835 (0.0000, `CROSS_TRACK_UNCOMPARABLE`) |

### 3.2 Full `v1.1` `tier1_dev` (`n = 25`) vs. Pure Traditional ML Reference (`p2rank`, `0.1345`, `m_paradigm = 8`, `m_global = 50`)

| Solver | `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=8)` | `p_Holm_global (M=50)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | +0.0668 | 0.5782 | 1.0000 | 1.0000 | +0.1323 | -0.0212 | +0.0673 | False | `NOT_SUPERIOR` |
| `apop` | +0.0206 | 0.1817 | 1.0000 | 1.0000 | +0.3108 | -0.0003 | +0.0184 | False | `NOT_SUPERIOR` |
| `deeppocket` | +0.0132 | 0.9368 | 1.0000 | 1.0000 | -0.0215 | -0.0079 | +0.0122 | False | `NOT_SUPERIOR` |
| `mef_allosite` | -0.0223 | 0.3810 | 1.0000 | 1.0000 | -0.2062 | -0.0239 | -0.0234 | False | `NOT_SUPERIOR` |
| `essa_fpocket` | -0.0247 | 0.1908 | 1.0000 | 1.0000 | -0.3046 | -0.0760 | -0.0245 | False | `NOT_SUPERIOR` |
| `ifsite` | -0.0462 | 0.0296 | 0.2366 | 1.0000 | -0.4954 | -0.1152 | -0.0474 | False | `NOT_SUPERIOR` |
| `allopred` | -0.0791 | 0.0002 | 0.0002 | N/A | -0.8031 | -0.1564 | -0.0796 | False | `CROSS_TRACK_UNCOMPARABLE` |
| `bio3d_nma_cna` | -0.1091 | 0.0000 | 0.0000 | N/A | -0.9077 | -0.3736 | -0.1120 | False | `CROSS_TRACK_UNCOMPARABLE` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_paradigm = 8`, `m_global = 50`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_two-sided` | `L2/L3` `p_Holm` | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_two-sided` | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `deepallo` | 13/25 | 0.1320 | 0.0948 | -0.0372 | 0.3054 | 1.0000 | `NOT_SUPERIOR` | 6/25 | 0.0957 | +0.0052 | 0.8438 | `NOT_SUPERIOR` |
| `apop` | 25/25 (0-ML) | 0.1260 | 0.1550 | +0.0290 | 0.4418 | 1.0000 | `NOT_SUPERIOR` | 25/25 (0-ML) | 0.1550 | +0.0290 | 0.4418 | `NOT_SUPERIOR` |
| `deeppocket` | 14/25 | 0.0958 | 0.1347 | +0.0389 | 0.3575 | 1.0000 | `NOT_SUPERIOR` | 6/25 | 0.1398 | +0.0986 | 0.3125 | `NOT_SUPERIOR` |
| `mef_allosite` | 20/25 | 0.1023 | 0.1015 | -0.0008 | 0.4980 | 1.0000 | `NOT_SUPERIOR` | 14/25 | 0.1023 | -0.0107 | 0.6698 | `NOT_SUPERIOR` |
| `essa_fpocket` | 25/25 (0-ML) | 0.1260 | 0.1098 | -0.0163 | 0.8119 | 1.0000 | `NOT_SUPERIOR` | 25/25 (0-ML) | 0.1098 | -0.0163 | 0.8119 | `NOT_SUPERIOR` |
| `ifsite` | 14/25 | 0.0901 | 0.0616 | -0.0285 | 0.1531 | 1.0000 | `NOT_SUPERIOR` | 2/25 | 0.1133 | +0.0669 | 1.0000 | `NOT_SUPERIOR` |
| `allopred` | 20/25 | 0.1347 | 0.0665 | -0.0681 | 0.0017 | 0.0017 | `CROSS_TRACK_UNCOMPARABLE` | 15/25 | 0.0405 | -0.0599 | 0.0020 | `CROSS_TRACK_UNCOMPARABLE` |
| `bio3d_nma_cna` | 25/25 (0-ML) | 0.1260 | 0.0254 | -0.1007 | 0.0000 | 0.0000 | `CROSS_TRACK_UNCOMPARABLE` | 25/25 (0-ML) | 0.0254 | -0.1007 | 0.0000 | `CROSS_TRACK_UNCOMPARABLE` |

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

#### Key Secondary Cross-Paradigm Head-to-Head Pairs (`m = 12`, `m_global = 50`)

| Pair (`Full n = 25`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=12)` | `p_Holm_global (M=50)` | `ΔAUROC` | Verdict | Shared ZL (`N_clean/25`: `ΔPR`, `p_two-sided`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `apop_vs_pykvfinder` | `apop` vs `pykvfinder` | +0.0290 | 0.4418 | 1.0000 | 1.0000 | -0.0019 | `NOT_SUPERIOR` | `25/25`: +0.0290 (0.4418) |
| `apop_vs_fpocket_volume` | `apop` vs `fpocket_volume` | +0.0461 | 0.0142 | 0.1709 | 0.7120 | +0.0454 | `NOT_SUPERIOR` | `25/25`: +0.0461 (0.0142) |
| `deeppocket_vs_pykvfinder` | `deeppocket` vs `pykvfinder` | +0.0216 | 0.4261 | 1.0000 | 1.0000 | -0.0096 | `NOT_SUPERIOR` | `14/25`: +0.0389 (0.3575) |
| `deeppocket_vs_fpocket_volume` | `deeppocket` vs `fpocket_volume` | +0.0388 | 0.0755 | 0.8303 | 1.0000 | +0.0378 | `NOT_SUPERIOR` | `14/25`: +0.0271 (0.2166) |
| `deepallo_vs_apop` | `deepallo` vs `apop` | +0.0462 | 0.9870 | 1.0000 | 1.0000 | -0.0210 | `NOT_SUPERIOR` | `13/25`: -0.0888 (0.0171) |
| `deepallo_vs_p2rank` | `deepallo` vs `p2rank` | +0.0668 | 0.5782 | 1.0000 | 1.0000 | -0.0212 | `NOT_SUPERIOR` | `13/25`: -0.0468 (0.0574) |
| `seq2pocket_cbs_vs_p2rank` | `seq2pocket_cbs` vs `p2rank` | +0.0471 | 0.5249 | 1.0000 | 1.0000 | -0.0294 | `NOT_SUPERIOR` | `18/25`: +0.0587 (0.5798) |
| `grasp_vs_pykvfinder` | `grasp` vs `pykvfinder` | +0.0353 | 0.7510 | 1.0000 | 1.0000 | +0.0047 | `NOT_SUPERIOR` | `14/25`: +0.0356 (0.6698) |
| `af2bind_vs_pykvfinder` | `af2bind` vs `pykvfinder` | +0.0016 | 0.4908 | 1.0000 | 1.0000 | -0.0895 | `NOT_SUPERIOR` | `23/25`: -0.0014 (0.3604) |
| `mef_allosite_vs_pykvfinder` | `mef_allosite` vs `pykvfinder` | -0.0139 | 0.4742 | 1.0000 | 1.0000 | -0.0256 | `NOT_SUPERIOR` | `20/25`: -0.0008 (0.4980) |
| `p2rank_vs_pykvfinder` | `p2rank` vs `pykvfinder` | +0.0084 | 0.4908 | 1.0000 | 1.0000 | -0.0017 | `NOT_SUPERIOR` | `24/25`: +0.0013 (0.6634) |
| `fpocket_drug_score_vs_fpocket_volume` | `fpocket_drug_score` vs `fpocket_volume` | +0.0599 | 0.1073 | 1.0000 | 1.0000 | +0.0317 | `NOT_SUPERIOR` | `14/25`: +0.0962 (0.1040) |

---

## 4. Synthetic `R1 -> R3` Resolution Degradation (`n = 25`) & `aux_rigid_negatives` (`n = 14`) Calibration

Verbatim from [hybrid_tier1_ablations.json](../results/hybrid_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json).

| Solver | `R3` Policy | `R3 ok/25` | `R1` PR-AUC | `R3` PR-AUC | `ΔPR (R3-R1)` | `Z_spatial` SepAUROC | `log(N_surf)` Res. SepAUROC | Adaptive FAR | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `deepallo` | `unsupported` | 0/25 | 0.2013 | 0.0000 | -0.2013 | 0.7086 | 0.4114 | 14.3% | — |
| `apop` | `unsupported` | 0/25 | 0.1550 | 0.0000 | -0.1550 | 0.5929 | 0.4800 | 64.3% | — |
| `deeppocket` | `unsupported` | 0/25 | 0.1477 | 0.0000 | -0.1477 | 0.6771 | 0.5600 | 21.4% | — |
| `mef_allosite` | `unsupported` | 0/25 | 0.1122 | 0.0000 | -0.1122 | 0.6971 | 0.5143 | 21.4% | — |
| `essa_fpocket` | `unsupported` | 0/25 | 0.1098 | 0.0000 | -0.1098 | 0.5229 | 0.6171 | 35.7% | — |
| `ifsite` | `unsupported` | 0/25 | 0.0882 | 0.0000 | -0.0882 | 0.6571 | 0.5400 | 28.6% | — |
| `allopred` | `unsupported` | 0/25 | 0.0554 | 0.0000 | -0.0554 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.4686, Res=0.4143, FAR=21.4% |
| `bio3d_nma_cna` | `native_ca` | 21/25 | 0.0254 | 0.0252 | -0.0002 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.4200, Res=0.2657, FAR=57.1% |
