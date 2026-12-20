# Pure Deep Learning Baselines — Benchmark Report (`evalpipe Protocol v3.5`, `v1.3`)

> **Status:** `V1.3_LOCKED` (`HARNESS_VERSION = 0.6.0` | `Protocol v3.5` | schema `v4.0.0` | `13 / 13` Solvers `27/27 ok` & `SE(3) + Permutation` Invariant | `uses_external_ml = True` | `m_global = 42`)  
> **Scope & Artifacts:** **13 pure Deep Learning** solvers spanning 3D voxel CNNs (`kalasanty`, `puresnet_v1`), geometric GNNs & set-prediction networks (`pocketminer`, `pesto`, `grasp`, `vn_egnn`, `unisite_3d` [native Cα `R3` & nearest-32 spatial truncation aligned]), protein language models (`bindembed21`, `cryptobench`, `unisite_1d`, `seq2pocket`, `seq2pocket_cbs` [upstream smoother gate aligned]), and zero-MSA AlphaFold2 neural linear probing (`af2bind`), sharing inference runtime helpers in [_ml_runtime.py](../../src/allostery/_ml_runtime.py). Evaluated on locked `v1.3` `tier1_dev` (`n = 27`: `17` preformed, `10` cryptic [`37.0%`]; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `0` holdout access), `aux_rigid_negatives` (`n = 11`), and `aux_kinase_allostery` (`n = 18`) via [scripts/run_benchmarks.py](../../scripts/run_benchmarks.py). Results: [summary](../results/deep_learning_tier1_summary.json) · [comparisons](../results/deep_learning_tier1_comparisons.json) · [leakage comparisons](../results/deep_learning_tier1_leakage_comparisons.json) · [ablations](../results/deep_learning_tier1_ablations.json) · [specificity](../results/deep_learning_aux_rigid_specificity.json) · [aux kinase](../results/deep_learning_aux_kinase_summary.json) · [cross-paradigm hub](../README.md) · [protocol](../../docs/protocol/evaluation_protocol.md) · [negative results](../negative_results.md).

---

## Executive Summary

1. **Pure Deep Learning Ceiling (`0 / 13` `SUPERIOR` vs `pykvfinder`, `fpocket_volume`, or `p2rank`):** All 13 Pure DL solvers complete **`27 / 27` (`100.0%`)** targets with `0.00e+00` SE(3)+permutation drift. **`grasp`** leads Full `v1.3` `tier1_dev` across all 44 active solvers at **`PR-AUC = 0.2158`** (Cryptic **`0.3012`**, `AUROC = 0.6699`, `Top-5 = 29.6%`, `challengeR` `P(rank=1) = 0.6738`; vs `pykvfinder`: `ΔPR-AUC = +0.0686`, `p_1sided = 0.1011`, `p_Holm (m=13) = 1.0000`, `NOT_SUPERIOR`). Repaired **`unisite_3d`** ranks #2 (`PR-AUC = 0.1944`, **#1 overall `AUROC = 0.7217`**, `max-JI@5 = 0.1626`, Sym-Top5 `29.6%`), followed by **`seq2pocket`** (`0.1712`, `AUROC = 0.7033`, `DCA = 29.6%`, `12/27` Control 2A patch $p < 0.05$), **`af2bind`** (`0.1669`, #2 overall `AUROC = 0.7194`; vs `fpocket_volume`: `ΔPR-AUC = +0.0462`, `p_1sided = 0.0231`, `p_Holm (m=13) = 0.3007`, `NOT_SUPERIOR`), **`seq2pocket_cbs`** (`0.1531`, Sym-Top5 `33.3%`), and **`unisite_1d`** (`0.1522`, `max-JI@5 = 0.1721`, `DCC = 48.1%`).
2. **Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Stratification:** **`grasp`** holds the highest `L2/L3`-clean PR-AUC (**`0.1852`** on `16/27`, `inflation = +0.0752`; `4/27` `Strict-L0` = `0.1581`), followed by **`af2bind`** (**`0.1534`** on **`24/27`** `L2/L3`, and **`0.1452`** on **`14/27` `Strict-L0`** — the strongest large-N leak-free DL generalization profile), **`seq2pocket`** (`0.1496` on `10/27`), and **`seq2pocket_cbs`** (`0.1483` on `17/27`). Conversely, **`unisite_3d`** collapses from `0.2322` (`19` leaked) to **`0.1048`** (`8/27` `L2/L3`-clean; **`+0.1274` inflation**) and **`0.0620`** (`2/27` `Strict-L0`), and **`unisite_1d`** drops from `0.1794` to **`0.0875`** (`+0.0919` inflation). Small Zero-Leakage subsets ($n \le 8$ under $m_{\text{paradigm}} = 13$ [`holm_mathematically_infeasible = True`]; $n \le 9$ under $m_{\text{global}} = 42$ [`global_holm_mathematically_infeasible = True`]) are explicitly flagged per Protocol `v3.5`.
3. **Native Cα Alignment Makes `unisite_3d` the #1 `Tier R3` Solver (`0.1944` Exact `R1/R2/R3` Invariance):** Removing an erroneous wrapper `R3` rejection and restoring nearest-32 spatial neighbor truncation confirms upstream `AlphaCarbonNode()` uses Cα coordinates exclusively (`R1 = R2 = R3 = 0.1944`, `27/27 ok`), catapulting **`unisite_3d`** to **#1 overall on Cα-only `Tier R3`** across all 44 active baselines (followed by `seq2pocket = 0.1712`, `seq2pocket_cbs = 0.1531`, `unisite_1d = 0.1522`, `bindembed21 = 0.1191`, `vn_egnn = 0.1148`, `cryptobench = 0.1011`). All 6 remaining all-atom DL solvers fail `100.0%` (`0.0000`) on `R3`, while on `R1 -> R2` Cβ degradation **`af2bind`** rises slightly (`0.1669 -> 0.1758`, `+0.0089`, explained below by upstream `ColabDesign` `rm_target_sc=True` sidechain-masking behavior) and `grasp` (`-0.1387`) / `kalasanty` (`2/27 ok`, `-0.1015`) collapse.
4. **Specificity (`n = 11`) & Dominant Kinome Generalizability (`n = 18`):** On resolution- & size-matched `aux_rigid_negatives` (`n = 11`), **`kalasanty`** (`Size-Resid Z = 0.7475`), **`unisite_1d`** (`Size-Resid Z = 0.7239`, `FAR_SR = 9.1%`), and **`pocketminer`** (`Size-Resid Z = 0.6936`, `FAR = 9.1%`) lead Pure DL on `Z_spatial` (followed by **`af2bind`** at `Size-Resid Z = 0.6532`, `FAR = 9.1%`, `FAR_SR = 27.3%`), while **`grasp`** (`0.6835`), **`pesto`** (`0.6330`), and **`unisite_3d`** (`0.6162`) lead on Size-Residualized `H*_ann`, and `cryptobench` achieves `0.0%` `FAR_ann` (`0/11`). On `aux_kinase_allostery` (`n = 18`), Pure DL sweeps the top 6 overall positions: **`unisite_3d` (`0.3637`, `Top-5 = 55.6%`)**, **`unisite_1d` (`0.3585`)**, **`vn_egnn` (`0.3540`)**, **`grasp` (`0.3458`, `DCC = 66.7%`)**, **`seq2pocket` (`0.3405`, `Top-5 = 61.1%`)**, and **`seq2pocket_cbs` (`0.3303`, #1 overall kinome `AUROC = 0.7857`)**.

### Mandatory Provenance, Wrapper Alignment Fixes & Upstream Behavior Disclosures

- **`unisite_3d` Native Cα & Nearest-32 Alignment ([geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py)):** Verified upstream `unisite/model/gearnet.py` applies `AlphaCarbonNode()` (discarding all non-Cα atoms, `0.000e+00` full-atom vs Cα diff); promoted `r3_policy = "native_ca"` and restored SE(3)+permutation-invariant nearest-32 Euclidean truncation (`SpatialEdge(10.0, 32)`) with canonical key tie-breaking.
- **`seq2pocket` & `seq2pocket_cbs` Smoother Gate Alignment ([foundation_models.py](../../src/allostery/dl/foundation_models.py)):** Aligned smoothing strictly to upstream's `p_sm > 0.4` conditional gate (removing wrapper-invented overwriting for `p_sm <= 0.4`), enforced `.eval()` on the smoother module (preventing upstream's accidental train-mode dropout), and transparently documented the `ESM2-650M` backbone variant.
- **`af2bind` Upstream `R1 -> R2` Sidechain-Masking Disclosure:** Upstream `sokrypton/ColabDesign` (`af/inputs.py`) zeroes `template_all_atom_mask[..., 5:]` under `rm_target_sc=True` without zeroing `template_all_atom_positions[..., 5:]`, leaking crystallographic sidechain torsions in `R1` that disappear once `R1 -> R2` strips sidechains beyond Cβ (explaining the `+0.0089` `R1 -> R2` shift); additionally `max_joint_residues = 1200` chunks large oligomers (`> 1,200 aa`). Preserved verbatim per upstream-fidelity policy.
- **Additional Provenance Disclosures:** `pesto` `training_source` corrected to `RCSB_PDB_BioAssemblies_114k` (`model.pt`, lowest test-loss checkpoint); `pocketminer` maps missing backbone N/C/O atoms to `np.nan` matching upstream; `kalasanty` & `puresnet_v1` retain their published fixed `70 × 70 × 70 Å` voxel box (clipping peripheral domains on oligomers `> 600 aa`); `vn_egnn` emits raw `DiceLoss` `seg_logits` avoiding `float32` `torch.sigmoid` underflow.
- **Cross-Platform Numerical Parity:** All `4 / 4` tested Pure DL solvers (`pesto`, `unisite_3d`, `pocketminer`, `bindembed21`) passed strict macOS-vs-Linux GPU-neural parity (`max|diff| <= 1.51e-05`, $\rho \ge 0.99999999$), and all official `v1.3` runs execute on one homogeneous Linux x86_64 host; see [experiments/README.md](../README.md#cross-platform-numerical-parity-gate-local-macos-arm64-vs-remote-linux-x86_64).

---

## 1. Baselines Catalog & Provenance (13 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | `R3` Policy | SE(3) Canon (`Raw Drift`) |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: |
| `grasp` | **GrASP** (Smith et al., 2024) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.3c01698` | `gatv2_surface_graph` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | All-atom GATv2 surface-aware graph network (`Crystal_Holo_scPDB2017`) | `unsupported` | True (0.8646) |
| `unisite_3d` | **UniSite-3D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | `set_prediction_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GearNet-3D (`AlphaCarbonNode`, nearest-32 `SpatialEdge(10 Å, 32)`) + DETR set head (`UniSite_DS_UniProt_CrossStructure`) | `native_ca` | True (0.9992) |
| `seq2pocket` | **Seq2Pocket (GBS)** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | `plm_foundation` | [foundation_models.py](../../src/allostery/dl/foundation_models.py) | Fine-tuned ESM2-650M + 15 Å Cα MLP smoother (`p_sm > 0.4` gate, `.eval()`; `scPDB_enhanced_CryptoBench_Seq2Pocket`) | `native_ca` | False (0.0000) |
| `af2bind` | **AF2BIND** (Gazizov et al., 2026) | *Nature Methods* — `10.1038/s41592-026-03011-2` | `structure_foundation` | [foundation_models.py](../../src/allostery/dl/foundation_models.py) | Frozen zero-MSA AF2 `model_1_ptm` 20-bait pair rep. + 10-fold `hk.Linear(1)` probe (`AF2BIND_BindingMOAD_2k_ZeroMSA_AF2_model_1_ptm`) | `unsupported` | True (0.5183) |
| `seq2pocket_cbs` | **Seq2Pocket-CBS** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | `plm_foundation` | [foundation_models.py](../../src/allostery/dl/foundation_models.py) | Cryptic-site fine-tuned ESM2-650M + 15 Å Cα MLP smoother (`p_sm > 0.4` gate, `.eval()`; `CryptoBench_ApoHolo_Seq2Pocket_CBS`) | `native_ca` | False (0.0000) |
| `unisite_1d` | **UniSite-1D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | `plm_foundation` | [foundation_models.py](../../src/allostery/dl/foundation_models.py) | ESM2-650M + Transformer-DETR set-prediction head (`UniSite_DS_UniProt_CrossStructure`) | `sequence_only` | False (0.0000) |
| `bindembed21` | **bindEmbed21DL (Zero-MSA)** (Littmann et al., 2021) | *Sci. Rep.* — `10.1038/s41598-021-03431-4` | `plm_foundation` | [foundation_models.py](../../src/allostery/dl/foundation_models.py) | 5-CNN ensemble over ProtT5-XL embeddings (`PLM_ProtT5_BioLiP_DevSet1014`) | `sequence_only` | False (0.0000) |
| `vn_egnn` | **VN-EGNN** (Sestak et al., 2026) | *J. Cheminform.* — `10.1186/s13321-025-01127-9` | `virtual_node_egnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Virtual-node E(n)-equivariant GNN over Cα + ESM-2 features (raw `seg_logits`; `Crystal_Holo_scPDB2017`) | `native_ca` | True (1.0000) |
| `kalasanty` | **Kalasanty** (Stepniewska-Dziubinska et al., 2020) | *Sci. Rep.* — `10.1038/s41598-020-61860-z` | `voxel_cnn` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D U-Net voxel CNN (fixed 70 Å box, 23.5M params, `Crystal_Holo_scPDB2017`) | `unsupported` | True (0.9070) |
| `pocketminer` | **PocketMiner** (Meller et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-36699-3` | `gvp_cryptic_pocket` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GVP-GNN trained on MD cryptic-pocket opening labels (native `np.nan` missing N/C/O; `MD_Trajectory_Labels`) | `unsupported` | True (0.7144) |
| `cryptobench` | **CryptoBench** (Skrhak et al., 2024) | *Bioinformatics* — `10.1093/bioinformatics/btae745` | `plm_foundation` | [foundation_models.py](../../src/allostery/dl/foundation_models.py) | ESM2-3B + Keras MLP trained on apo-holo cryptic sites (`CryptoBench_ApoHolo`) | `sequence_only` | False (0.0000) |
| `puresnet_v1` | **PUResNet v1** (Kandel et al., 2021) | *J. Cheminform.* — `10.1186/s13321-021-00547-7` | `voxel_cnn` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D ResNet-U-Net voxel CNN (fixed 70 Å box, `Crystal_Holo_scPDB2017_PUResNet_5020`) | `unsupported` | True (1.0000) |
| `pesto` | **PeSTo (Ligand Channel)** (Krapp et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-37701-8` | `geometric_transformer_interface` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Parameter-free all-atom geometric transformer (`model.pt`; `RCSB_PDB_BioAssemblies_114k`) | `unsupported` | True (0.0155) |

---

## 2. Full `v1.3` `tier1_dev` (`n = 27`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Verbatim from [deep_learning_tier1_summary.json](../results/deep_learning_tier1_summary.json) & [deep_learning_tier1_leakage_comparisons.json](../results/deep_learning_tier1_leakage_comparisons.json) (fixed-denominator `n = 27`, Oracle `max-JI = 0.8448`).

| Rank | Solver | Subtype | `ok/27` | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` (`Nat-T5`) | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `grasp` | `gatv2_surface_graph` | 27/27 | 0.2158 | 0.6699 | 0.1455 | 29.6% (29.6%) | N/A | 22.2% | 37.0% | 0.1656 | 0.3012 | +1.2636 (10/27) / +3.7951 | 16/27: 0.1852 (+0.0752) | 4/27: 0.1581 | `0.00e+00` | 40.35s / 60.56s |
| 2 | `unisite_3d` | `set_prediction_gnn` | 27/27 | 0.1944 | 0.7217 | 0.1626 | 22.2% (29.6%) | N/A | 22.2% | 33.3% | 0.1958 | 0.1922 | +1.3618 (10/27) / +3.2092 | 8/27: 0.1048 (+0.1274) | 2/27: 0.0620 | `0.00e+00` | 62.62s / 70.55s |
| 3 | `seq2pocket` | `plm_foundation` | 27/27 | 0.1712 | 0.7033 | 0.1558 | 22.2% (25.9%) | N/A | 29.6% | 44.4% | 0.1208 | 0.2569 | +1.3065 (12/27) / +4.1741 | 10/27: 0.1496 (+0.0343) | 2/27: 0.0352 | `0.00e+00` | 54.00s / 61.82s |
| 4 | `af2bind` | `structure_foundation` | 27/27 | 0.1669 | 0.7194 | 0.1456 | 25.9% (29.6%) | N/A | 14.8% | 37.0% | 0.1380 | 0.2161 | +1.3503 (7/27) / +3.6414 | 24/27: 0.1534 (+0.1222) | 14/27: 0.1452 | `0.00e+00` | 63.00s / 73.74s |
| 5 | `seq2pocket_cbs` | `plm_foundation` | 27/27 | 0.1531 | 0.6766 | 0.1504 | 29.6% (33.3%) | N/A | 18.5% | 33.3% | 0.1318 | 0.1894 | +1.0533 (10/27) / +3.4766 | 17/27: 0.1483 (+0.0129) | 3/27: 0.0430 | `0.00e+00` | 51.20s / 60.53s |
| 6 | `unisite_1d` | `plm_foundation` | 27/27 | 0.1522 | 0.6738 | 0.1721 | 29.6% (25.9%) | N/A | 7.4% | 48.1% | 0.1305 | 0.1890 | +1.2358 (7/27) / +3.1543 | 8/27: 0.0875 (+0.0919) | 2/27: 0.0645 | `0.00e+00` | 28.78s / 35.38s |
| 7 | `bindembed21` | `plm_foundation` | 27/27 | 0.1191 | 0.6415 | 0.1017 | 14.8% (14.8%) | N/A | 7.4% | 29.6% | 0.0955 | 0.1591 | +0.8819 (6/27) / +2.5247 | 27/27: 0.1191 (N/A) | 14/27: 0.0661 | `0.00e+00` | 43.88s / 51.88s |
| 8 | `vn_egnn` | `virtual_node_egnn` | 27/27 | 0.1148 | 0.6199 | 0.1096 | 7.4% (7.4%) | N/A | 22.2% | 40.7% | 0.0815 | 0.1714 | +0.7061 (6/27) / +2.3309 | 16/27: 0.1225 (-0.0189) | 4/27: 0.0471 | `0.00e+00` | 33.66s / 37.94s |
| 9 | `kalasanty` | `voxel_cnn` | 27/27 | 0.1058 | 0.5552 | 0.0986 | 11.1% (11.1%) | 0.0461 (5.3%) | 14.8% | 14.8% | 0.0634 | 0.1779 | +0.4374 (4/27) / +1.4379 | 16/27: 0.0943 (+0.0283) | 4/27: 0.0264 | `0.00e+00` | 6.74s / 7.09s |
| 10 | `pocketminer` | `gvp_cryptic_pocket` | 27/27 | 0.1038 | 0.6604 | 0.1197 | 18.5% (18.5%) | N/A | 22.2% | 33.3% | 0.0975 | 0.1143 | +0.9895 (8/27) / +2.8123 | 25/27: 0.1061 (-0.0320) | 24/27: 0.0917 | `0.00e+00` | 2.47s / 2.53s |
| 11 | `cryptobench` | `plm_foundation` | 27/27 | 0.1011 | 0.5711 | 0.0854 | 7.4% (7.4%) | N/A | 7.4% | 22.2% | 0.0856 | 0.1273 | +0.4763 (6/27) / +1.4733 | 17/27: 0.0908 (+0.0278) | 3/27: 0.0332 | `0.00e+00` | 63.17s / 79.34s |
| 12 | `puresnet_v1` | `voxel_cnn` | 27/27 | 0.1003 | 0.5500 | 0.1243 | 14.8% (14.8%) | 0.1558 (20.0%) | 25.9% | 37.0% | 0.0743 | 0.1445 | +0.3163 (4/27) / +1.5035 | 16/27: 0.1003 (-0.0001) | 4/27: 0.0328 | `0.00e+00` | 9.69s / 9.90s |
| 13 | `pesto` | `geometric_transformer_interface` | 27/27 | 0.0832 | 0.6254 | 0.0997 | 7.4% (7.4%) | N/A | 25.9% | 33.3% | 0.0818 | 0.0855 | +0.8474 (6/27) / +1.9079 | 3/27: 0.1598 (-0.0862) | 1/27: n<2 (unpaired) | `0.00e+00` | 31.94s / 43.68s |

---

## 3. Pre-Registered Native `evalpipe compare` Paired Tests (`m_paradigm = 13`, `m_global = 42`)

Verbatim from [deep_learning_tier1_comparisons.json](../results/deep_learning_tier1_comparisons.json) (Full) and [deep_learning_tier1_leakage_comparisons.json](../results/deep_learning_tier1_leakage_comparisons.json) (Zero-Leakage). `challengeR` bootstrap `P(rank=1)` vs `pykvfinder`: `grasp = 0.6738`, `unisite_3d = 0.2345`, `seq2pocket = 0.0608`, `af2bind = 0.0228`, `seq2pocket_cbs = 0.0058`.

### 3.1 Full `v1.3` `tier1_dev` (`n = 27`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1472`) & `fpocket_volume` (`0.1207`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=13)` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | `Prev-NP` | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `grasp` | +0.0686 | 0.1011 | 1.0000 | 1.0000 | +0.2857 | `[+0.0143, +0.1380]` | -0.0341 | +0.0759 | True | `NOT_SUPERIOR` | +0.0951 (0.3929, `NOT_SUPERIOR`) |
| `unisite_3d` | +0.0473 | 0.1742 | 1.0000 | 1.0000 | +0.2116 | `[-0.0124, +0.1177]` | +0.0178 | +0.0364 | False | `NOT_SUPERIOR` | +0.0737 (1.0000, `NOT_SUPERIOR`) |
| `seq2pocket` | +0.0240 | 0.3482 | 1.0000 | 1.0000 | +0.0899 | `[-0.0354, +0.0865]` | -0.0006 | +0.0313 | False | `NOT_SUPERIOR` | +0.0505 (1.0000, `NOT_SUPERIOR`) |
| `af2bind` | +0.0198 | 0.3138 | 1.0000 | 1.0000 | +0.1111 | `[-0.0120, +0.0608]` | +0.0154 | +0.0195 | False | `NOT_SUPERIOR` | +0.0462 (0.3007, `NOT_SUPERIOR`) |
| `seq2pocket_cbs` | +0.0060 | 1.0000 | 1.0000 | 1.0000 | -0.0106 | `[-0.0436, +0.0682]` | -0.0274 | +0.0031 | False | `NOT_SUPERIOR` | +0.0324 (1.0000, `NOT_SUPERIOR`) |
| `unisite_1d` | +0.0050 | 0.3929 | 1.0000 | 1.0000 | +0.0635 | `[-0.0529, +0.0552]` | -0.0302 | +0.0022 | False | `NOT_SUPERIOR` | +0.0315 (1.0000, `NOT_SUPERIOR`) |
| `bindembed21` | -0.0281 | 1.0000 | 1.0000 | 1.0000 | -0.3545 | `[-0.0790, +0.0240]` | -0.0624 | -0.0302 | False | `NOT_SUPERIOR` | -0.0016 (1.0000, `NOT_SUPERIOR`) |
| `vn_egnn` | -0.0324 | 1.0000 | 1.0000 | 1.0000 | -0.3492 | `[-0.0942, +0.0103]` | -0.0840 | -0.0311 | False | `NOT_SUPERIOR` | -0.0059 (1.0000, `NOT_SUPERIOR`) |
| `kalasanty` | -0.0414 | 1.0000 | 1.0000 | 1.0000 | -0.5608 | `[-0.0954, +0.0053]` | -0.1487 | -0.0369 | False | `NOT_SUPERIOR` | -0.0149 (1.0000, `NOT_SUPERIOR`) |
| `pocketminer` | -0.0434 | 1.0000 | 1.0000 | 1.0000 | -0.4180 | `[-0.1044, -0.0156]` | -0.0435 | -0.0516 | False | `NOT_SUPERIOR` | -0.0169 (1.0000, `NOT_SUPERIOR`) |
| `cryptobench` | -0.0461 | 1.0000 | 1.0000 | 1.0000 | -0.5926 | `[-0.0827, +0.0067]` | -0.1328 | -0.0511 | False | `NOT_SUPERIOR` | -0.0196 (1.0000, `NOT_SUPERIOR`) |
| `puresnet_v1` | -0.0469 | 1.0000 | 1.0000 | 1.0000 | -0.4974 | `[-0.1077, -0.0150]` | -0.1539 | -0.0482 | False | `NOT_SUPERIOR` | -0.0204 (1.0000, `NOT_SUPERIOR`) |
| `pesto` | -0.0640 | 1.0000 | 1.0000 | 1.0000 | -0.5820 | `[-0.1432, -0.0267]` | -0.0785 | -0.0739 | False | `NOT_SUPERIOR` | -0.0375 (1.0000, `NOT_SUPERIOR`) |

### 3.2 Full `v1.3` `tier1_dev` (`n = 27`) vs. Pure Traditional ML Reference (`p2rank`, `0.1271`, `m_paradigm = 13`, `m_global = 42`)

| Solver | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=13)` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | Bay `P(C>B)` | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `grasp` | +0.0887 | 0.3395 | 1.0000 | 1.0000 | +0.0952 | `[+0.0184, +0.1929]` | -0.0108 | +0.0994 | 0.8060 | `NOT_SUPERIOR` |
| `unisite_3d` | +0.0674 | 0.1343 | 1.0000 | 1.0000 | +0.2487 | `[-0.0057, +0.1789]` | +0.0411 | +0.0600 | 0.8448 | `NOT_SUPERIOR` |
| `seq2pocket` | +0.0441 | 0.3223 | 1.0000 | 1.0000 | +0.1058 | `[-0.0248, +0.1503]` | +0.0227 | +0.0549 | 0.6470 | `NOT_SUPERIOR` |
| `af2bind` | +0.0399 | 0.1193 | 1.0000 | 1.0000 | +0.2646 | `[-0.0105, +0.0990]` | +0.0387 | +0.0431 | 0.7805 | `NOT_SUPERIOR` |
| `seq2pocket_cbs` | +0.0261 | 1.0000 | 1.0000 | 1.0000 | -0.0159 | `[-0.0330, +0.1187]` | -0.0041 | +0.0266 | 0.4175 | `NOT_SUPERIOR` |
| `unisite_1d` | +0.0251 | 0.4483 | 1.0000 | 1.0000 | +0.0317 | `[-0.0328, +0.1161]` | -0.0069 | +0.0258 | 0.5160 | `NOT_SUPERIOR` |
| `bindembed21` | -0.0080 | 1.0000 | 1.0000 | 1.0000 | -0.1481 | `[-0.0637, +0.0600]` | -0.0391 | -0.0067 | 0.1805 | `NOT_SUPERIOR` |
| `vn_egnn` | -0.0123 | 1.0000 | 1.0000 | 1.0000 | -0.2275 | `[-0.0559, +0.0367]` | -0.0607 | -0.0075 | 0.1403 | `NOT_SUPERIOR` |
| `kalasanty` | -0.0213 | 1.0000 | 1.0000 | 1.0000 | -0.3386 | `[-0.0636, +0.0330]` | -0.1254 | -0.0134 | 0.0328 | `NOT_SUPERIOR` |
| `pocketminer` | -0.0233 | 1.0000 | 1.0000 | 1.0000 | -0.2910 | `[-0.0609, +0.0122]` | -0.0202 | -0.0280 | 0.0097 | `NOT_SUPERIOR` |
| `cryptobench` | -0.0260 | 1.0000 | 1.0000 | 1.0000 | -0.4180 | `[-0.0735, +0.0386]` | -0.1095 | -0.0275 | 0.0708 | `NOT_SUPERIOR` |
| `puresnet_v1` | -0.0268 | 1.0000 | 1.0000 | 1.0000 | -0.4233 | `[-0.0629, +0.0149]` | -0.1306 | -0.0246 | 0.0405 | `NOT_SUPERIOR` |
| `pesto` | -0.0439 | 1.0000 | 1.0000 | 1.0000 | -0.6508 | `[-0.0818, -0.0193]` | -0.0552 | -0.0503 | 0.0000 | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean, `m = 13`) & Strict-L0 (`L1_HOMOLOG`-Clean, `m = 12` excl. `pesto` `n < 2`) Paired Comparisons vs. `pykvfinder` (`m_global = 42`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_1sided` | `L2/L3` `p_Holm` | `L2/L3` Inf? | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_1sided` | `Strict-L0` Inf? | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `grasp` | 16/27 | 0.1448 | 0.1852 | +0.0403 | 0.4301 | 1.0000 | False/False | `NOT_SUPERIOR` | 4/27 | 0.1581 | +0.1006 | 0.3125 | True/True | `NOT_SUPERIOR` |
| `unisite_3d` | 8/27 | 0.1442 | 0.1048 | -0.0394 | 1.0000 | 1.0000 | True/True | `NOT_SUPERIOR` | 2/27 | 0.0620 | -0.0127 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `seq2pocket` | 10/27 | 0.1192 | 0.1496 | +0.0303 | 0.5000 | 1.0000 | False/False | `NOT_SUPERIOR` | 2/27 | 0.0352 | +0.0027 | 0.5000 | True/True | `NOT_SUPERIOR` |
| `af2bind` | 24/27 | 0.1295 | 0.1534 | +0.0238 | 0.2635 | 1.0000 | False/False | `NOT_SUPERIOR` | 14/27 | 0.1452 | +0.0285 | 0.1629 | False/False | `NOT_SUPERIOR` |
| `seq2pocket_cbs` | 17/27 | 0.1494 | 0.1483 | -0.0011 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 3/27 | 0.0430 | -0.0763 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `unisite_1d` | 8/27 | 0.1442 | 0.0875 | -0.0566 | 1.0000 | 1.0000 | True/True | `NOT_SUPERIOR` | 2/27 | 0.0645 | -0.0102 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `bindembed21` | 27/27 | 0.1472 | 0.1191 | -0.0281 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 14/27 | 0.0661 | -0.0028 | 1.0000 | False/False | `NOT_SUPERIOR` |
| `vn_egnn` | 16/27 | 0.1448 | 0.1225 | -0.0223 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 4/27 | 0.0471 | -0.0104 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `kalasanty` | 16/27 | 0.1448 | 0.0943 | -0.0506 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 4/27 | 0.0264 | -0.0311 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `pocketminer` | 25/27 | 0.1515 | 0.1061 | -0.0454 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 24/27 | 0.0917 | -0.0387 | 1.0000 | False/False | `NOT_SUPERIOR` |
| `cryptobench` | 17/27 | 0.1494 | 0.0908 | -0.0587 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 3/27 | 0.0332 | -0.0861 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `puresnet_v1` | 16/27 | 0.1448 | 0.1003 | -0.0445 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 4/27 | 0.0328 | -0.0247 | 1.0000 | True/True | `NOT_SUPERIOR` |
| `pesto` | 3/27 | 0.2103 | 0.1598 | -0.0505 | 1.0000 | 1.0000 | True/True | `NOT_SUPERIOR` | 1/27 | n<2 | — | — | True/True | `UNDERPOWERED` |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 27`) and `aux_rigid_negatives` Specificity (`n = 11`)

Verbatim from [deep_learning_tier1_ablations.json](../results/deep_learning_tier1_ablations.json) (`R1 -> R2` / `R1 -> R3`) and [deep_learning_aux_rigid_specificity.json](../results/deep_learning_aux_rigid_specificity.json) (`aux_rigid_negatives` specificity).

| Solver | `R3` Policy | `R1->R2` (`ok/27`: PR / `ΔPR`) | `R1->R3` (`ok/27`: PR / `ΔPR`) | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded Pseudo-Seed |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `grasp` | `unsupported` | 27/27: 0.0771 (-0.1387) | 0/27: 0.0000 (-0.2158) | 0.3704 | **0.4108** | 0.6263 | **0.6835** | 100.0% (11/11) | 45.5% (5/11) | — |
| `unisite_3d` | `native_ca` | 27/27: 0.1944 (+0.0000) | 27/27: 0.1944 (+0.0000) | 0.6162 | **0.6195** | 0.5152 | **0.6162** | 72.7% (8/11) | 81.8% (9/11) | — |
| `seq2pocket` | `native_ca` | 27/27: 0.1712 (+0.0000) | 27/27: 0.1712 (+0.0000) | 0.6128 | **0.6195** | 0.3939 | **0.5084** | 27.3% (3/11) | 72.7% (8/11) | — |
| `af2bind` | `unsupported` | 27/27: 0.1758 (+0.0089) | 0/27: 0.0000 (-0.1669) | 0.6801 | **0.6532** | 0.4613 | **0.5387** | 9.1% (1/11) | 100.0% (11/11) | — |
| `seq2pocket_cbs` | `native_ca` | 27/27: 0.1531 (+0.0000) | 27/27: 0.1531 (+0.0000) | 0.5488 | **0.5556** | 0.5017 | **0.5522** | 54.5% (6/11) | 63.6% (7/11) | — |
| `unisite_1d` | `sequence_only` | 27/27: 0.1522 (+0.0000) | 27/27: 0.1522 (+0.0000) | 0.7374 | **0.7239** | 0.5253 | **0.6061** | 9.1% (1/11) | 63.6% (7/11) | — |
| `bindembed21` | `sequence_only` | 27/27: 0.1191 (+0.0000) | 27/27: 0.1191 (+0.0000) | 0.6128 | **0.6027** | 0.4680 | **0.5152** | 54.5% (6/11) | 9.1% (1/11) | — |
| `vn_egnn` | `native_ca` | 27/27: 0.1148 (+0.0000) | 27/27: 0.1148 (+0.0000) | 0.5421 | **0.5589** | 0.3401 | **0.3266** | 81.8% (9/11) | 54.5% (6/11) | — |
| `kalasanty` | `unsupported` | 2/27: 0.0043 (-0.1015) | 0/27: 0.0000 (-0.1058) | 0.7205 | **0.7475** | 0.5219 | **0.6061** | 45.5% (5/11) | 54.5% (6/11) | — |
| `pocketminer` | `unsupported` | 27/27: 0.1038 (+0.0000) | 0/27: 0.0000 (-0.1038) | 0.6902 | **0.6936** | 0.4579 | **0.4579** | 9.1% (1/11) | 45.5% (5/11) | — |
| `cryptobench` | `sequence_only` | 27/27: 0.1011 (+0.0000) | 27/27: 0.1011 (+0.0000) | 0.5791 | **0.5791** | 0.4175 | **0.4680** | 36.4% (4/11) | 0.0% (0/11) | — |
| `puresnet_v1` | `unsupported` | 27/27: 0.0840 (-0.0163) | 0/27: 0.0000 (-0.1003) | 0.5269 | **0.5051** | 0.4377 | **0.5017** | 54.5% (6/11) | 72.7% (8/11) | — |
| `pesto` | `unsupported` | 27/27: 0.0628 (-0.0204) | 0/27: 0.0000 (-0.0832) | 0.4613 | **0.4545** | 0.5657 | **0.6330** | 9.1% (1/11) | 36.4% (4/11) | — |

---

## 5. Auxiliary Kinome Generalizability Panel (`aux_kinase_allostery`, `n = 18`)

Verbatim from [deep_learning_aux_kinase_summary.json](../results/deep_learning_aux_kinase_summary.json).

| Rank | Solver | Track | `ok/18` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=15`) | Cry (`n=3`) | `C2A Patch z` (`p<0.05`) | Inv. Drift | Med RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `unisite_3d` | B | 18/18 | 0.3637 | 0.7565 | 0.2597 | 55.6% | 33.3% | 61.1% | 0.4051 | 0.1569 | +1.8250 (8/18) | `0.00e+00` | 41.56s |
| 2 | `unisite_1d` | B | 18/18 | 0.3585 | 0.7599 | 0.2504 | 50.0% | 44.4% | 61.1% | 0.3975 | 0.1631 | +1.8126 (8/18) | `0.00e+00` | 18.45s |
| 3 | `vn_egnn` | B | 18/18 | 0.3540 | 0.7379 | 0.2104 | 33.3% | 38.9% | 55.6% | 0.3984 | 0.1322 | +1.4064 (7/18) | `0.00e+00` | 21.54s |
| 4 | `grasp` | B | 18/18 | 0.3458 | 0.7260 | 0.2156 | 38.9% | 50.0% | 66.7% | 0.3891 | 0.1291 | +1.6962 (7/18) | `0.00e+00` | 18.60s |
| 5 | `seq2pocket` | B | 18/18 | 0.3405 | 0.7641 | 0.2354 | 61.1% | 33.3% | 61.1% | 0.3795 | 0.1455 | +1.6516 (9/18) | `0.00e+00` | 22.26s |
| 6 | `seq2pocket_cbs` | B | 18/18 | 0.3303 | 0.7857 | 0.2355 | 55.6% | 38.9% | 61.1% | 0.3594 | 0.1848 | +1.4652 (10/18) | `0.00e+00` | 26.53s |
| 7 | `kalasanty` | B | 18/18 | 0.2594 | 0.6930 | 0.1579 | 33.3% | 33.3% | 44.4% | 0.2745 | 0.1836 | +1.3939 (7/18) | `0.00e+00` | 6.29s |
| 8 | `puresnet_v1` | B | 18/18 | 0.2395 | 0.6812 | 0.1761 | 38.9% | 44.4% | 55.6% | 0.2563 | 0.1557 | +1.4465 (7/18) | `0.00e+00` | 8.95s |
| 9 | `cryptobench` | B | 18/18 | 0.2386 | 0.7361 | 0.2054 | 44.4% | 33.3% | 61.1% | 0.2548 | 0.1574 | +1.4766 (7/18) | `2.98e-08` | 45.75s |
| 10 | `af2bind` | B | 18/18 | 0.1950 | 0.6776 | 0.1442 | 22.2% | 33.3% | 50.0% | 0.2065 | 0.1380 | +0.9078 (6/18) | `0.00e+00` | 15.40s |
| 11 | `bindembed21` | B | 18/18 | 0.1077 | 0.6243 | 0.1213 | 5.6% | 27.8% | 50.0% | 0.1135 | 0.0790 | +0.5498 (0/18) | `0.00e+00` | 22.95s |
| 12 | `pesto` | B | 18/18 | 0.1044 | 0.5945 | 0.1342 | 11.1% | 11.1% | 33.3% | 0.1133 | 0.0601 | +0.6633 (3/18) | `0.00e+00` | 26.74s |
| 13 | `pocketminer` | B | 18/18 | 0.0960 | 0.6215 | 0.1182 | 11.1% | 16.7% | 27.8% | 0.0999 | 0.0764 | +0.5204 (2/18) | `0.00e+00` | 6.53s |
