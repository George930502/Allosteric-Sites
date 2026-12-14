# Pure Deep Learning Baselines — Benchmark Report (`evalpipe Protocol v3.3`, `v1.1`)

> **Status:** `V1.1_LOCKED` (`HARNESS_VERSION = 0.4.0` | `evalpipe Protocol v3.3` | `13 / 13` Solvers `SE(3) + Permutation` Invariant | `uses_external_ml = True`)  
> **Scope & Provenance:** Complete benchmark of **13 pure Deep Learning** solvers spanning 3D voxel CNNs (`kalasanty`, `puresnet_v1`), geometric GNNs & set-prediction networks (`pocketminer`, `pesto`, `grasp`, `vn_egnn`, `unisite_3d`), protein language models (`bindembed21`, `cryptobench`, `unisite_1d`, `seq2pocket`, `seq2pocket_cbs`), and zero-MSA AlphaFold2 neural linear probing (**`af2bind`**, inferred on `lab-pro6000` RTX PRO 6000 Blackwell and scored locally via `evalpipe 0.4.0`). Evaluated strictly on locked `v1.1` `tier1_dev` (`n = 25`, `N_eff = 25`: `14` preformed, `11` cryptic; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.1` SHA-256 `fece854ad59b540ea510d1b5e57247c2450aa8b283fc75705029ec5bc23eeba2` (`git_commit_sha = c98a545`) | Compact Verified Results (`<= 250 KB`): [deep_learning_tier1_summary.json](../results/deep_learning_tier1_summary.json), [deep_learning_tier1_comparisons.json](../results/deep_learning_tier1_comparisons.json), [deep_learning_tier1_ablations.json](../results/deep_learning_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [classical_physics.md](classical_physics.md), [traditional_ml.md](traditional_ml.md), [hybrid_methods.md](hybrid_methods.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Pure Deep Learning Ceiling (`0 / 13` `SUPERIOR` vs. `pykvfinder`, `fpocket_volume`, or `p2rank`):** **`seq2pocket_cbs`** leads Pure Deep Learning on Full `v1.1` `tier1_dev` at **`PR-AUC = 0.1816`**, **`AUROC = 0.7002`**, **`max-JI@5 = 0.1658`**, **`Top-5 Hit = 40.0%`**, **`DCC <= 10 Å = 48.0%`** (vs `pykvfinder`: `ΔPR-AUC = +0.0555`, `p_Holm (m=13) = 1.0000`, `p_Holm_global (M=50) = 1.0000`, `NOT_SUPERIOR`). **`grasp`** ranks #2 (`PR-AUC = 0.1613`, **#1 overall AUROC `0.7360`**, **#1 Cryptic PR-AUC `0.2446`**), followed by **`unisite_3d`** (`0.1559`), **`seq2pocket`** (`0.1511`), and newly onboarded **`af2bind`** (`0.1277`).
2. **Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Stratification:** **`seq2pocket_cbs`** is the strongest leak-free Pure DL solver, holding **`0.1782`** on `18/25` `L2/L3`-clean (`inflation = +0.0120`) and **`0.2474`** on `6/25` `Strict-L0`. **`af2bind`** likewise exhibits zero inflation (`0.1308` on `23/25` `L2/L3`-clean; `0.1261` on `15/25` `Strict-L0`). In stark contrast, large-corpus **`unisite_3d`** collapses from `0.1954` (18 leaked) to **`0.0545`** (`7/25` clean, **`+0.1409` inflation**), and **`seq2pocket`** (GBS) collapses from `0.1917` to **`0.0903`** (`10/25` clean, **`+0.1013` inflation**).
3. **`R3` Cα-Only Resilience & Wave C Failure Modes:** All 7 all-atom DL solvers (`grasp`, `unisite_3d`, `af2bind`, `puresnet_v1`, `kalasanty`, `pocketminer`, `pesto`) collapse `100.0%` (`0.0000`) under synthetic `R1 -> R3`, whereas pLM/Cα-native **`seq2pocket_cbs`** (`0.1816`), **`seq2pocket`** (`0.1511`), **`unisite_1d`** (`0.1218`), and **`bindembed21`** (`0.1014`) retain `100%` of their R1 signal (`Δ = 0.0000`). **`vn_egnn`** failed `9/25` targets with degenerate flat outputs (`16/25` ok, `PR-AUC = 0.0257`, `Top-5 = 0.0%`, logged in `NR-006`); `cryptobench` hit `1/25` 900s timeout (`24/25` ok).
4. **De-Confounded Rigid-Negative Calibration (`n = 14`):** **`puresnet_v1`** leads overall specificity (**`Z_spatial SepAUROC = 0.7629`**, `Res = 0.5886`, **`Adaptive FAR = 0.0%`**), followed by **`bindembed21`** (`0.7286`, FAR `14.3%`), **`kalasanty`** (`0.7114`), **`pocketminer`** (`0.6971`, FAR `7.1%`), and **`seq2pocket_cbs`** (`0.6714`, FAR `21.4%`).

### Mandatory Provenance, Wrapper & D3 Disclosures

- **`AF2BIND` Policy D2 Classification & `lab-pro6000` Provenance:** Line-by-line audit of `sokrypton/AF2BIND/training/train_script.ipynb` confirmed its classifier head is a 1-layer JAX/Haiku neural linear probe (`jax.nn.sigmoid(hk.Linear(1, ...)(x))` trained via `optax`, zero `sklearn`/GBDT/SVM/RF) on frozen zero-MSA AlphaFold2 20-bait pair representations -> strictly Pure **`deep_learning`**. Inference was executed on `lab-pro6000` (NVIDIA RTX PRO 6000 Blackwell, 96 GiB VRAM, `sm_120`, `models=[0], seed=0, dropout=False`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`) on canonicalized `v1.1` `tier1_dev` and `aux_rigid_negatives` inputs only (`0` holdout/challenge files synced), then scored locally through identical `evalpipe 0.4.0` (`4/4` local manifest SHA-256 verified). Verified checkpoint SHA-256s: `attempt_7_2k_lam0-03.zip` (`c4e06304...`), `attempt_8_2k_lam0-03.zip` (`5da0f9bc...`), `params_model_1_ptm.npz` (`5e564f79...`).

---

## 1. Baselines Catalog & Provenance (13 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | Host | `R3` Policy | SE(3) Canon? |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: | :-: |
| `seq2pocket_cbs` | **Seq2Pocket-CBS** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Cryptic-site fine-tuned ESM2-650M + 15 Å Cα MLP smoother (CryptoBench) | local | `native_ca` | `False` |
| `grasp` | **GrASP** (Smith et al., 2024) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.3c01698` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | All-atom GATv2 surface-aware graph network (sc-PDB v2017) | local | `unsupported` | `True` |
| `unisite_3d` | **UniSite-3D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GearNet-3D + DETR set-prediction head (32.8M params, UniSite-DS) | local | `unsupported` | `True` |
| `seq2pocket` | **Seq2Pocket (GBS)** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Fine-tuned ESM2-650M + 15 Å Cα MLP smoother (sc-PDB + CryptoBench) | local | `native_ca` | `False` |
| `af2bind` | **AF2BIND** (Gazizov et al., 2026) | *Nature Methods* — `10.1038/s41592-026-03011-2` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Frozen zero-MSA AF2 `model_1_ptm` 20-bait pair rep. + 10-fold `hk.Linear(1)` probe (BindingMOAD 2k) | `lab-pro6000` | `unsupported` | `True` |
| `unisite_1d` | **UniSite-1D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | ESM2-650M + Transformer-DETR set-prediction head (11.8M, UniSite-DS) | local | `sequence_only` | `False` |
| `bindembed21` | **bindEmbed21DL (Zero-MSA)** (Littmann et al., 2021) | *Sci. Rep.* — `10.1038/s41598-021-03431-4` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | 5-CNN ensemble over ProtT5-XL embeddings (DevSet1014) | local | `sequence_only` | `False` |
| `cryptobench` | **CryptoBench** (Skrhak et al., 2025) | *Bioinformatics* — `10.1093/bioinformatics/btae745` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | ESM2-3B + Keras MLP trained on apo-holo cryptic sites (1,107 apo PDBs) | local | `sequence_only` | `False` |
| `puresnet_v1` | **PUResNet v1** (Kandel et al., 2021) | *J. Cheminform.* — `10.1186/s13321-021-00547-7` | `voxel_cnn` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D ResNet-U-Net voxel CNN (13.9M params, sc-PDB v2017) | local | `unsupported` | `True` |
| `kalasanty` | **Kalasanty** (Stepniewska-Dziubinska et al., 2020) | *Sci. Rep.* — `10.1038/s41598-020-61860-z` | `voxel_cnn` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D U-Net voxel CNN (23.5M params, sc-PDB v2017) | local | `unsupported` | `True` |
| `pocketminer` | **PocketMiner** (Meller et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-36699-3` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GVP-GNN trained on MD cryptic-pocket opening labels (36 PDBs) | local | `unsupported` | `True` |
| `pesto` | **PeSTo (Ligand Channel)** (Krapp et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-37701-8` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Parameter-free all-atom geometric transformer (BioLiP/PDB 114k) | local | `unsupported` | `True` |
| `vn_egnn` | **VN-EGNN** (Sestak et al., 2024) | *ICML 2024* — `arXiv:2404.07194` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Virtual-node E(n)-equivariant GNN over Cα + ESM-2 features (sc-PDB v2017) | local | `native_ca` | `True` |

---

## 2. Full `v1.1` `tier1_dev` (`n = 25`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Every metric below matches [deep_learning_tier1_summary.json](../results/deep_learning_tier1_summary.json) verbatim under fixed-denominator `n = 25` accounting.

| Rank | Solver | Subtype | `ok/25` | Full PR-AUC | Full AUROC | Full max-JI@5 | Top-5 Hit | `DCA<=4A` | `DCC<=10A` | Preformed (`n=14`) | Cryptic (`n=11`) | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `seq2pocket_cbs` | `plm_foundation` | 25/25 | 0.1816 | 0.7002 | 0.1658 | 40.0% | 16.0% | 48.0% | 0.1757 | 0.1891 | 18/25: 0.1782 (+0.0120) | 6/25: 0.2474 | `0.00e+00` |
| 2 | `grasp` | `gatv2_surface_graph` | 25/25 | 0.1613 | 0.7360 | 0.1304 | 20.0% | 24.0% | 36.0% | 0.0959 | 0.2446 | 14/25: 0.1314 (+0.0680) | 6/25: 0.1425 | `0.00e+00` |
| 3 | `unisite_3d` | `set_prediction_gnn` | 25/25 | 0.1559 | 0.7088 | 0.1584 | 28.0% | 16.0% | 40.0% | 0.1376 | 0.1792 | 7/25: 0.0545 (+0.1409) | 1/25: 0.0875 | `0.00e+00` |
| 4 | `seq2pocket` | `plm_foundation` | 25/25 | 0.1511 | 0.6390 | 0.1331 | 20.0% | 16.0% | 44.0% | 0.1226 | 0.1874 | 10/25: 0.0903 (+0.1013) | 3/25: 0.0834 | `0.00e+00` |
| 5 | `af2bind` | `structure_foundation` | 25/25 | 0.1277 | 0.6418 | 0.1056 | 16.0% | 12.0% | 32.0% | 0.0917 | 0.1734 | 23/25: 0.1308 (-0.0396) | 15/25: 0.1261 | `0.00e+00` |
| 6 | `unisite_1d` | `plm_foundation` | 25/25 | 0.1218 | 0.6575 | 0.1239 | 20.0% | 12.0% | 36.0% | 0.0789 | 0.1763 | 7/25: 0.0696 (+0.0724) | 1/25: 0.2041 | `0.00e+00` |
| 7 | `bindembed21` | `plm_foundation` | 25/25 | 0.1014 | 0.6417 | 0.0626 | 4.0% | 16.0% | 24.0% | 0.0644 | 0.1486 | 25/25: 0.1014 (N/A) | 11/25: 0.0717 | `0.00e+00` |
| 8 | `cryptobench` | `plm_foundation` | 24/25 | 0.0927 | 0.5897 | 0.0980 | 12.0% | 16.0% | 32.0% | 0.0572 | 0.1379 | 18/25: 0.0800 (+0.0454) | 6/25: 0.0748 | `0.00e+00` |
| 9 | `puresnet_v1` | `voxel_cnn` | 25/25 | 0.0879 | 0.5695 | 0.1194 | 16.0% | 12.0% | 40.0% | 0.0733 | 0.1066 | 14/25: 0.0677 (+0.0460) | 6/25: 0.0562 | `0.00e+00` |
| 10 | `kalasanty` | `voxel_cnn` | 25/25 | 0.0797 | 0.5389 | 0.0763 | 12.0% | 8.0% | 16.0% | 0.0501 | 0.1173 | 14/25: 0.0551 (+0.0560) | 6/25: 0.0219 | `0.00e+00` |
| 11 | `pocketminer` | `gvp_cryptic_pocket` | 25/25 | 0.0793 | 0.6874 | 0.0937 | 8.0% | 20.0% | 28.0% | 0.0753 | 0.0843 | 23/25: 0.0797 (-0.0056) | 23/25: 0.0797 | `0.00e+00` |
| 12 | `pesto` | `geometric_transformer_interface` | 25/25 | 0.0783 | 0.6430 | 0.0863 | 8.0% | 12.0% | 36.0% | 0.0777 | 0.0791 | 5/25: 0.1001 (-0.0273) | 1/25: 0.0719 | `0.00e+00` |
| 13 | `vn_egnn` | `virtual_node_egnn` | 16/25 | 0.0257 | 0.4893 | 0.0038 | 0.0% | 0.0% | 0.0% | 0.0255 | 0.0260 | 14/25: 0.0307 (-0.0113) | 6/25: 0.0145 | `0.00e+00` |

---

## 3. Pre-Registered Native `evalpipe compare` Paired Tests (`m_paradigm = 13`, `m_global = 50`)

Verbatim from [deep_learning_tier1_comparisons.json](../results/deep_learning_tier1_comparisons.json). Both within-paradigm (`m_paradigm = 13`) and global cross-paradigm (`m_global = 50`) Holm–Bonferroni adjusted $p$-values are co-reported alongside `opposite_sign_cancellation` (`< -0.03`) and 50/50 IPW $\Delta\text{PR-AUC}$.

### 3.1 Full `v1.1` `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1260`) & `fpocket_volume` (`0.1089`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=13)` | `p_Holm_global (M=50)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `seq2pocket_cbs` | +0.0555 | 0.3810 | 1.0000 | 1.0000 | +0.2062 | `[-0.0012, +0.1421]` | -0.0311 | +0.0518 | False | `NOT_SUPERIOR` | +0.0727 (1.0000, `NOT_SUPERIOR`) |
| `grasp` | +0.0353 | 0.7510 | 1.0000 | 1.0000 | +0.0769 | `[-0.0073, +0.0999]` | +0.0047 | +0.0397 | False | `NOT_SUPERIOR` | +0.0524 (1.0000, `NOT_SUPERIOR`) |
| `unisite_3d` | +0.0299 | 0.8532 | 1.0000 | 1.0000 | +0.0462 | `[-0.0225, +0.1051]` | -0.0225 | +0.0279 | False | `NOT_SUPERIOR` | +0.0470 (1.0000, `NOT_SUPERIOR`) |
| `seq2pocket` | +0.0251 | 0.7712 | 1.0000 | 1.0000 | -0.0708 | `[-0.0268, +0.0968]` | -0.0923 | +0.0244 | False | `NOT_SUPERIOR` | +0.0422 (1.0000, `NOT_SUPERIOR`) |
| `af2bind` | +0.0016 | 0.4908 | 1.0000 | 1.0000 | -0.1631 | `[-0.0271, +0.0413]` | -0.0895 | +0.0020 | False | `NOT_SUPERIOR` | +0.0188 (1.0000, `NOT_SUPERIOR`) |
| `unisite_1d` | -0.0043 | 0.5602 | 1.0000 | 1.0000 | -0.1385 | `[-0.0430, +0.0518]` | -0.0738 | -0.0030 | False | `NOT_SUPERIOR` | +0.0129 (1.0000, `NOT_SUPERIOR`) |
| `bindembed21` | -0.0246 | 0.0275 | 0.2473 | 1.0000 | -0.5015 | `[-0.0544, +0.0144]` | -0.0896 | -0.0241 | False | `NOT_SUPERIOR` | -0.0075 (1.0000, `NOT_SUPERIOR`) |
| `cryptobench` | -0.0334 | 0.0018 | 0.0218 | 0.0890 | -0.6862 | `[-0.0622, +0.0228]` | -0.1416 | -0.0330 | False | `NOT_SUPERIOR` | -0.0162 (1.0000, `NOT_SUPERIOR`) |
| `puresnet_v1` | -0.0381 | 0.0318 | 0.2545 | 1.0000 | -0.4892 | `[-0.1050, -0.0033]` | -0.1618 | -0.0406 | False | `NOT_SUPERIOR` | -0.0209 (1.0000, `NOT_SUPERIOR`) |
| `kalasanty` | -0.0463 | 0.0020 | 0.0223 | 0.0972 | -0.6800 | `[-0.1017, +0.0035]` | -0.1924 | -0.0468 | False | `NOT_SUPERIOR` | -0.0292 (1.0000, `NOT_SUPERIOR`) |
| `pocketminer` | -0.0468 | 0.0667 | 0.4669 | 1.0000 | -0.4215 | `[-0.1121, -0.0165]` | -0.0440 | -0.0507 | False | `NOT_SUPERIOR` | -0.0296 (1.0000, `NOT_SUPERIOR`) |
| `pesto` | -0.0478 | 0.0160 | 0.1597 | 0.7507 | -0.5446 | `[-0.1086, -0.0071]` | -0.0883 | -0.0522 | False | `NOT_SUPERIOR` | -0.0306 (1.0000, `NOT_SUPERIOR`) |
| `vn_egnn` | -0.1003 | 0.0000 | 0.0000 | 0.0000 | -0.9877 | `[-0.1612, -0.0663]` | -0.2420 | -0.1048 | False | `NOT_SUPERIOR` | -0.0832 (0.0005, `NOT_SUPERIOR`) |

### 3.2 Full `v1.1` `tier1_dev` (`n = 25`) vs. Pure Traditional ML Reference (`p2rank`, `0.1345`, `m_paradigm = 13`, `m_global = 50`)

| Solver | `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=13)` | `p_Holm_global (M=50)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `seq2pocket_cbs` | +0.0471 | 0.5249 | 1.0000 | 1.0000 | +0.1508 | -0.0294 | +0.0443 | False | `NOT_SUPERIOR` |
| `grasp` | +0.0269 | 0.4418 | 1.0000 | 1.0000 | -0.1815 | +0.0064 | +0.0322 | False | `NOT_SUPERIOR` |
| `unisite_3d` | +0.0215 | 1.0000 | 1.0000 | 1.0000 | -0.0031 | -0.0208 | +0.0204 | False | `NOT_SUPERIOR` |
| `seq2pocket` | +0.0167 | 0.4108 | 1.0000 | 1.0000 | -0.1938 | -0.0906 | +0.0170 | False | `NOT_SUPERIOR` |
| `af2bind` | -0.0068 | 0.3388 | 1.0000 | 1.0000 | -0.2246 | -0.0878 | -0.0055 | False | `NOT_SUPERIOR` |
| `unisite_1d` | -0.0127 | 0.3810 | 1.0000 | 1.0000 | -0.2062 | -0.0721 | -0.0105 | False | `NOT_SUPERIOR` |
| `bindembed21` | -0.0330 | 0.0851 | 0.5960 | 1.0000 | -0.3969 | -0.0879 | -0.0316 | False | `NOT_SUPERIOR` |
| `cryptobench` | -0.0418 | 0.0626 | 0.5010 | 1.0000 | -0.4277 | -0.1399 | -0.0405 | False | `NOT_SUPERIOR` |
| `puresnet_v1` | -0.0465 | 0.0296 | 0.2662 | 1.0000 | -0.4954 | -0.1601 | -0.0481 | False | `NOT_SUPERIOR` |
| `kalasanty` | -0.0548 | 0.0081 | 0.0968 | 0.3954 | -0.5938 | -0.1907 | -0.0543 | False | `NOT_SUPERIOR` |
| `pocketminer` | -0.0552 | 0.0096 | 0.1060 | 0.4625 | -0.5815 | -0.0423 | -0.0582 | False | `NOT_SUPERIOR` |
| `pesto` | -0.0562 | 0.0147 | 0.1472 | 0.6919 | -0.5508 | -0.0866 | -0.0597 | False | `NOT_SUPERIOR` |
| `vn_egnn` | -0.1087 | 0.0000 | 0.0000 | 0.0000 | -0.9815 | -0.2403 | -0.1123 | False | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_paradigm = 13`, `m_global = 50`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_two-sided` | `L2/L3` `p_Holm` | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_two-sided` | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `seq2pocket_cbs` | 18/25 | 0.1314 | 0.1782 | +0.0468 | 0.6095 | 1.0000 | `NOT_SUPERIOR` | 6/25 | 0.2474 | +0.1554 | 0.4375 | `NOT_SUPERIOR` |
| `grasp` | 14/25 | 0.0958 | 0.1314 | +0.0356 | 0.6698 | 1.0000 | `NOT_SUPERIOR` | 6/25 | 0.1425 | +0.1013 | 0.3125 | `NOT_SUPERIOR` |
| `unisite_3d` | 7/25 | 0.1239 | 0.0545 | -0.0694 | 0.1562 | 1.0000 | `NOT_SUPERIOR` | 1/25 | 0.0875 | -0.1770 | 1.0000 | `NOT_SUPERIOR` |
| `seq2pocket` | 10/25 | 0.0786 | 0.0903 | +0.0117 | 0.4316 | 1.0000 | `NOT_SUPERIOR` | 3/25 | 0.0834 | +0.0409 | 1.0000 | `NOT_SUPERIOR` |
| `af2bind` | 23/25 | 0.1322 | 0.1308 | -0.0014 | 0.3604 | 1.0000 | `NOT_SUPERIOR` | 15/25 | 0.1261 | +0.0201 | 0.9341 | `NOT_SUPERIOR` |
| `unisite_1d` | 7/25 | 0.1239 | 0.0696 | -0.0543 | 0.2188 | 1.0000 | `NOT_SUPERIOR` | 1/25 | 0.2041 | -0.0604 | 1.0000 | `NOT_SUPERIOR` |
| `bindembed21` | 25/25 | 0.1260 | 0.1014 | -0.0246 | 0.0275 | 0.3572 | `NOT_SUPERIOR` | 11/25 | 0.0717 | -0.0037 | 0.5771 | `NOT_SUPERIOR` |
| `cryptobench` | 18/25 | 0.1314 | 0.0800 | -0.0515 | 0.0040 | 0.0521 | `NOT_SUPERIOR` | 6/25 | 0.0748 | -0.0172 | 0.3125 | `NOT_SUPERIOR` |
| `puresnet_v1` | 14/25 | 0.0958 | 0.0677 | -0.0281 | 0.1353 | 1.0000 | `NOT_SUPERIOR` | 6/25 | 0.0562 | +0.0150 | 1.0000 | `NOT_SUPERIOR` |
| `kalasanty` | 14/25 | 0.0958 | 0.0551 | -0.0407 | 0.0067 | 0.0873 | `NOT_SUPERIOR` | 6/25 | 0.0219 | -0.0193 | 0.0625 | `NOT_SUPERIOR` |
| `pocketminer` | 23/25 | 0.1289 | 0.0797 | -0.0492 | 0.0980 | 1.0000 | `NOT_SUPERIOR` | 23/25 | 0.0797 | -0.0492 | 0.0980 | `NOT_SUPERIOR` |
| `pesto` | 5/25 | 0.1542 | 0.1001 | -0.0541 | 0.6250 | 1.0000 | `NOT_SUPERIOR` | 1/25 | 0.0719 | -0.1926 | 1.0000 | `NOT_SUPERIOR` |
| `vn_egnn` | 14/25 | 0.0958 | 0.0307 | -0.0651 | 0.0004 | 0.0048 | `NOT_SUPERIOR` | 6/25 | 0.0145 | -0.0267 | 0.0625 | `NOT_SUPERIOR` |

---

## 4. Synthetic `R1 -> R3` Resolution Degradation (`n = 25`) & `aux_rigid_negatives` (`n = 14`) Calibration

Verbatim from [deep_learning_tier1_ablations.json](../results/deep_learning_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json).

| Solver | `R3` Policy | `R3 ok/25` | `R1` PR-AUC | `R3` PR-AUC | `ΔPR (R3-R1)` | `Z_spatial` SepAUROC | `log(N_surf)` Res. SepAUROC | Adaptive FAR | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `seq2pocket_cbs` | `native_ca` | 25/25 | 0.1816 | 0.1816 | +0.0000 | 0.6714 | 0.4714 | 21.4% | — |
| `grasp` | `unsupported` | 0/25 | 0.1613 | 0.0000 | -0.1613 | 0.6657 | 0.4114 | 57.1% | — |
| `unisite_3d` | `unsupported` | 0/25 | 0.1559 | 0.0000 | -0.1559 | 0.5800 | 0.6200 | 57.1% | — |
| `seq2pocket` | `native_ca` | 25/25 | 0.1511 | 0.1511 | +0.0000 | 0.5314 | 0.4200 | 57.1% | — |
| `af2bind` | `unsupported` | 0/25 | 0.1277 | 0.0000 | -0.1277 | 0.6286 | 0.4743 | 28.6% | — |
| `unisite_1d` | `sequence_only` | 25/25 | 0.1218 | 0.1218 | +0.0000 | 0.6829 | 0.4343 | 14.3% | — |
| `bindembed21` | `sequence_only` | 25/25 | 0.1014 | 0.1014 | +0.0000 | 0.7286 | 0.3857 | 14.3% | — |
| `cryptobench` | `sequence_only` | 25/25 | 0.0927 | 0.0930 | +0.0003 | 0.6429 | 0.4743 | 7.1% | — |
| `puresnet_v1` | `unsupported` | 0/25 | 0.0879 | 0.0000 | -0.0879 | 0.7629 | 0.5886 | 0.0% | — |
| `kalasanty` | `unsupported` | 0/25 | 0.0797 | 0.0000 | -0.0797 | 0.7114 | 0.5343 | 35.7% | — |
| `pocketminer` | `unsupported` | 0/25 | 0.0793 | 0.0000 | -0.0793 | 0.6971 | 0.4200 | 7.1% | — |
| `pesto` | `unsupported` | 0/25 | 0.0783 | 0.0000 | -0.0783 | 0.6143 | 0.5343 | 42.9% | — |
| `vn_egnn` | `native_ca` | 16/25 | 0.0257 | 0.0257 | +0.0000 | 0.5143 | 0.4400 | 57.1% | — |
