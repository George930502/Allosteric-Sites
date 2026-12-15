# Pure Deep Learning Baselines — Benchmark Report (`evalpipe Protocol v3.4`, `v1.2`)

> **Status:** `V1.2_LOCKED` (`HARNESS_VERSION = 0.5.0` | `evalpipe Protocol v3.4` | `13 / 13` Solvers `25/25 ok` & `SE(3) + Permutation` Invariant | `uses_external_ml = True`)  
> **Scope & Provenance:** Complete benchmark of **13 pure Deep Learning** solvers spanning 3D voxel CNNs (`kalasanty`, `puresnet_v1`), geometric GNNs & set-prediction networks (`pocketminer`, `pesto`, `grasp`, `vn_egnn` [raw `seg_logits` fix], `unisite_3d`), protein language models (`bindembed21`, `cryptobench` [uncapped `25/25 ok`], `unisite_1d`, `seq2pocket`, `seq2pocket_cbs`), and zero-MSA AlphaFold2 neural linear probing (**`af2bind`**, inferred on `lab-pro6000` RTX PRO 6000 Blackwell and scored locally via `evalpipe 0.5.0`). Evaluated strictly on locked `v1.2` `tier1_dev` (`n = 25`, `N_eff = 24`: `16` preformed, `9` cryptic; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `stall_timeout_sec = 300.0`, `timeout_sec = 7200.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.2` SHA-256 `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c` (`git_commit_sha = d8ebf9e`) | Compact Verified Results (`<= 250 KB`): [deep_learning_tier1_summary.json](../results/deep_learning_tier1_summary.json), [deep_learning_tier1_comparisons.json](../results/deep_learning_tier1_comparisons.json), [deep_learning_tier1_ablations.json](../results/deep_learning_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [classical_physics.md](classical_physics.md), [traditional_ml.md](traditional_ml.md), [hybrid_methods.md](hybrid_methods.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Pure Deep Learning Ceiling (`0 / 13` `SUPERIOR` vs. `pykvfinder`; `1 / 13` Within-Paradigm `SUPERIOR` vs. `fpocket_volume`):** All 13 Pure DL solvers complete **`25 / 25` (`100.0%`)** targets with `0.00e+00` SE(3)+permutation drift. **`grasp`** leads Full `v1.2` `tier1_dev` across all 50 active solvers at **`PR-AUC = 0.2452`** (Cryptic **`0.3566`**, `AUROC = 0.6876`, `Top-5 = 32.0%`; vs `pykvfinder`: `ΔPR-AUC = +0.0984`, `p_1sided = 0.0159`, `p_Holm (m=13) = 0.2068`, `NOT_SUPERIOR`). **`unisite_3d`** ranks #2 (`PR-AUC = 0.2322`, `AUROC = 0.7429`, `max-JI@5 = 0.1850`, Sym-Top5 `32.0%`), followed by **`af2bind`** (`PR-AUC = 0.1933`, **#1 overall `AUROC = 0.7452`**, Sym-Top5 `32.0%`), **`seq2pocket`** (`0.1923`, `DCC = 52.0%`), and **`seq2pocket_cbs`** (`0.1732`). Crucially, **`af2bind` achieves the sole within-paradigm `SUPERIOR` verdict in the entire 50-solver benchmark against `fpocket_volume`** (`ΔPR-AUC = +0.0629`, `p_1sided = 0.0021`, **`p_Holm (m=13) = 0.0271`**, `ΔAUROC = +0.1257`, nonparametric prevalence check PASS), though it remains `NOT_SUPERIOR` under global multiplicity (`p_Holm_global (M=48) = 0.1002`), on its `22/25` `L2/L3`-clean subset (`p_Holm = 0.0916`), and vs `pykvfinder` (`p_1sided = 0.0865`).
2. **Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Stratification:** **`grasp`** holds the highest `L2/L3`-clean PR-AUC (**`0.2195`** on `15/25`, `inflation = +0.0644`; `4/25` `Strict-L0` = `0.1621`), closely followed by **`seq2pocket`** (`0.1879` on `9/25`), **`af2bind`** (**`0.1820`** on **`22/25`**, and **`0.1519`** on **`12/25` `Strict-L0`** — the strongest large-N leak-free DL profile!), and **`seq2pocket_cbs`** (`0.1773` on `16/25`). In sharp contrast, **`unisite_3d`** collapses from `0.2921` (`17` leaked) to **`0.1048`** (`8/25` `L2/L3`-clean; **`+0.1872` inflation**) and **`0.0620`** (`2/25` `Strict-L0`), and **`unisite_1d`** collapses from `0.1915` to **`0.0875`** (`+0.1040` inflation).
3. **Engineering Rescues (`vn_egnn` `5.1×` Lift & Uncapped `cryptobench`), `R1 -> R2` Cβ & `R1 -> R3` Cα Resilience:** Removing `float32` `torch.sigmoid` underflow on `vn_egnn` rescues `vn_egnn` from `0.0257` (`16/25 ok` in `v1.1`) to **`0.1294`** (`25/25 ok`, **`5.1×` lift**, `DCC = 48.0%`), and uncapping `cryptobench` lifts it to `25/25 ok` (`0.1163`, `R3 = 0.1163` exact `+0.0000`). Under `R1 -> R2` Cβ degradation, **`af2bind`** improves slightly (**`0.1933 -> 0.2031`**, `+0.0098`) and **`pocketminer`** is exact (`0.1124 -> 0.1124`, `+0.0000`), whereas all-atom **`grasp`** (`-0.1568` to `0.0884`) and fixed-box **`kalasanty`** (`2/25 ok`, `-0.1053`) collapse. Under `R1 -> R3`, all 6 `native_ca`/`sequence_only` pLM/Cα models retain `100%` of R1 (`seq2pocket = 0.1923` #1 overall on `R3`, `seq2pocket_cbs = 0.1732`, `unisite_1d = 0.1583`, `bindembed21 = 0.1455`, `vn_egnn = 0.1294`, `cryptobench = 0.1163`), while all 7 all-atom DL models fail `100%` (`0.0000`).
4. **Size-Matched Rigid-Negative Calibration (`n = 14`, med `776.0 aa`):** **`af2bind`** leads Pure DL specificity (**`Size-Resid SepAUROC = 0.7714`**, `Z_spatial = 0.7629`, `FAR = 21.4%`, `FAR_size_resid = 7.1%`), followed by **`cryptobench`** (`Size-Resid = 0.7114`, `FAR = 7.1%`), **`unisite_1d`** (`0.6971`, `FAR = 21.4%`), **`unisite_3d`** (`0.6857`), and **`bindembed21`** (`0.6714`, **`0.0%` FAR = `0/14` false alarms**).

### Mandatory Provenance, Wrapper & D3 Disclosures

- **`vn_egnn` Raw `seg_logits` Rescue (`src/allostery/dl/geometric_gnn.py`):** Upstream `vnegnn/src/wrappers/bindingsites.py:154` trains with `DiceLoss` producing uncalibrated negative logits down to `-936`. Removing wrapper-added `torch.sigmoid(...)` eliminates IEEE-754 `float32` underflow (`x < -88.72 -> 0.0`), rescuing `9` previously degenerate targets (`5.1×` PR-AUC lift, `25/25 ok`, `0.00e+00` SE(3) drift) while remaining strictly monotone-equivalent to infinite-precision sigmoid.
- **Fixed-Box Voxel CNN Truncation (`kalasanty`, `puresnet_v1`):** Both 3D voxel CNNs use their published `70 × 70 × 70 Å` centroid-centered grid (`36^3 @ 2.0 Å`), which clips peripheral domains on large biological oligomers (`N > 600 aa`). Preserved verbatim as a genuine published architectural limitation (`NR-007`).
- **Corrected `training_source` & Complete Checkpoint SHA-256 Provenance:** Corrected `training_source` for `pesto` (`BioLiP_PDB_114k`), `grasp` (`Crystal_Holo_scPDB2017`), `vn_egnn` (`Crystal_Holo_scPDB2017`), and `bindembed21` (`PLM_ProtT5_BioLiP_DevSet1014`), and recorded on-disk SHA-256 digests for all checkpoints (`unisite_3d`, `unisite_1d`, `seq2pocket`, `seq2pocket_cbs`, `kalasanty`, `puresnet_v1`, `af2bind`) in [deep_learning_tier1_summary.json](../results/deep_learning_tier1_summary.json).
- **`AF2BIND` Policy D2 Classification & `lab-pro6000` Provenance:** Confirmed 1-layer JAX/Haiku neural linear probe (`hk.Linear(1)` trained via `optax`, zero `sklearn`/GBDT/SVM/RF) -> strictly Pure **`deep_learning`**. Inferred on `lab-pro6000` (NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GiB VRAM, `sm_120`) strictly on locked `v1.2` `tier1_dev` (`n = 25`) and `aux_rigid_negatives` (`n = 14`) (`0` holdout/challenge files synced to remote host), with 6-target × 2-rotation on-GPU SE(3) verification (`0.00e+00` drift), then scored locally via unmodified `evalpipe 0.5.0` (`4/4` manifest SHA-256 verified).

---

## 1. Baselines Catalog & Provenance (13 Solvers)

| Solver | Method (Author, Year) | Venue & Verified DOI | Subtype / Family | Module | Architecture & Training Corpus | Host | `R3` Policy | SE(3) Canon? |
| :--- | :--- | :--- | :-: | :--- | :--- | :-: | :-: | :-: |
| `grasp` | **GrASP** (Smith et al., 2024) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.3c01698` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | All-atom GATv2 surface-aware graph network (`Crystal_Holo_scPDB2017`) | local | `unsupported` | `True` |
| `unisite_3d` | **UniSite-3D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GearNet-3D + DETR set-prediction head (32.8M params, UniSite-DS `<= 800 aa`, `<= 2024-05-01`) | local | `unsupported` | `True` |
| `af2bind` | **AF2BIND** (Gazizov et al., 2026) | *Nature Methods* — `10.1038/s41592-026-03011-2` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Frozen zero-MSA AF2 `model_1_ptm` 20-bait pair rep. + 10-fold `hk.Linear(1)` probe (BindingMOAD 2k) | `lab-pro6000` | `unsupported` | `True` |
| `seq2pocket` | **Seq2Pocket (GBS)** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Fine-tuned ESM2-650M + 15 Å Cα MLP smoother (sc-PDB + CryptoBench) | local | `native_ca` | `False` |
| `seq2pocket_cbs` | **Seq2Pocket-CBS** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Cryptic-site fine-tuned ESM2-650M + 15 Å Cα MLP smoother (CryptoBench) | local | `native_ca` | `False` |
| `unisite_1d` | **UniSite-1D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | ESM2-650M + Transformer-DETR set-prediction head (11.8M, UniSite-DS) | local | `sequence_only` | `False` |
| `bindembed21` | **bindEmbed21DL (Zero-MSA)** (Littmann et al., 2021) | *Sci. Rep.* — `10.1038/s41598-021-03431-4` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | 5-CNN ensemble over ProtT5-XL embeddings (`PLM_ProtT5_BioLiP_DevSet1014`) | local | `sequence_only` | `False` |
| `vn_egnn` | **VN-EGNN** (Sestak et al., 2024) | *ICML 2024* — `arXiv:2404.07194` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Virtual-node E(n)-equivariant GNN over Cα + ESM-2 features (`Crystal_Holo_scPDB2017`; raw `seg_logits` fix) | local | `native_ca` | `True` |
| `cryptobench` | **CryptoBench** (Skrhak et al., 2025) | *Bioinformatics* — `10.1093/bioinformatics/btae745` | `plm_foundation` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | ESM2-3B + Keras MLP trained on apo-holo cryptic sites (1,107 apo PDBs; uncapped `25/25 ok`) | local | `sequence_only` | `False` |
| `puresnet_v1` | **PUResNet v1** (Kandel et al., 2021) | *J. Cheminform.* — `10.1186/s13321-021-00547-7` | `voxel_cnn` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D ResNet-U-Net voxel CNN (13.9M params, `Crystal_Holo_scPDB2017`) | local | `unsupported` | `True` |
| `pocketminer` | **PocketMiner** (Meller et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-36699-3` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GVP-GNN trained on MD cryptic-pocket opening labels (19 PDBs + 20 named MD structures) | local | `unsupported` | `True` |
| `kalasanty` | **Kalasanty** (Stepniewska-Dziubinska et al., 2020) | *Sci. Rep.* — `10.1038/s41598-020-61860-z` | `voxel_cnn` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D U-Net voxel CNN (23.5M params, `Crystal_Holo_scPDB2017`) | local | `unsupported` | `True` |
| `pesto` | **PeSTo (Ligand Channel)** (Krapp et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-37701-8` | `geometric_gnn` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Parameter-free all-atom geometric transformer (`BioLiP_PDB_114k`) | local | `unsupported` | `True` |

---

## 2. Full `v1.2` `tier1_dev` (`n = 25`), Zero-Leakage (`L2/L3`) & Strict-L0 (`L1_HOMOLOG`) Co-Reported Leaderboard

Every metric below matches [deep_learning_tier1_summary.json](../results/deep_learning_tier1_summary.json) verbatim under fixed-denominator `n = 25` accounting (Oracle ceiling `mean_oracle_ceiling_max_ji = 0.8546`).

| Rank | Solver | Subtype | `ok/25` | Full PR-AUC | Full AUROC | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=16`) | Cry (`n=9`) | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `grasp` | `gatv2_surface_graph` | 25/25 | 0.2452 | 0.6876 | 0.1588 | 32.0% (32.0%) | N/A | 24.0% | 44.0% | 0.1826 | 0.3566 | 15/25: 0.2195 (+0.0644) | 4/25: 0.1621 | `0.00e+00` | 34.42s / 38.80s |
| 2 | `unisite_3d` | `set_prediction_gnn` | 25/25 | 0.2322 | 0.7429 | 0.1850 | 28.0% (32.0%) | N/A | 24.0% | 40.0% | 0.2245 | 0.2457 | 8/25: 0.1048 (+0.1872) | 2/25: 0.0620 | `0.00e+00` | 25.80s / 27.24s |
| 3 | `af2bind` | `structure_foundation` | 25/25 | 0.1933 | 0.7452 | 0.1512 | 28.0% (32.0%) | N/A | 16.0% | 40.0% | 0.1629 | 0.2473 | 22/25: 0.1820 (+0.0936) | 12/25: 0.1519 | `0.00e+00` | 48.52s / 53.43s |
| 4 | `seq2pocket` | `plm_foundation` | 25/25 | 0.1923 | 0.7343 | 0.1755 | 24.0% (28.0%) | N/A | 32.0% | 52.0% | 0.1347 | 0.2945 | 9/25: 0.1879 (+0.0068) | 2/25: 0.0351 | `0.00e+00` | 19.20s / 20.43s |
| 5 | `seq2pocket_cbs` | `plm_foundation` | 25/25 | 0.1732 | 0.6910 | 0.1651 | 28.0% (28.0%) | N/A | 24.0% | 40.0% | 0.1325 | 0.2456 | 16/25: 0.1773 (-0.0114) | 2/25: 0.0385 | `0.00e+00` | 18.61s / 19.56s |
| 6 | `unisite_1d` | `plm_foundation` | 25/25 | 0.1583 | 0.6864 | 0.1684 | 24.0% (24.0%) | N/A | 8.0% | 52.0% | 0.1145 | 0.2361 | 8/25: 0.0875 (+0.1040) | 2/25: 0.0645 | `0.00e+00` | 13.61s / 14.77s |
| 7 | `bindembed21` | `plm_foundation` | 25/25 | 0.1455 | 0.6757 | 0.1026 | 8.0% (12.0%) | N/A | 12.0% | 36.0% | 0.1299 | 0.1732 | 25/25: 0.1455 (N/A) | 12/25: 0.0677 | `0.00e+00` | 8.94s / 11.59s |
| 8 | `vn_egnn` | `virtual_node_egnn` | 25/25 | 0.1294 | 0.6160 | 0.1137 | 8.0% (8.0%) | N/A | 24.0% | 48.0% | 0.1008 | 0.1804 | 15/25: 0.1607 (-0.0781) | 4/25: 0.0455 | `0.00e+00` | 14.14s / 15.59s |
| 9 | `cryptobench` | `plm_foundation` | 25/25 | 0.1163 | 0.6018 | 0.1142 | 12.0% (12.0%) | N/A | 12.0% | 36.0% | 0.0821 | 0.1772 | 16/25: 0.0986 (+0.0494) | 2/25: 0.0193 | `0.00e+00` | 209.07s / 273.26s |
| 10 | `puresnet_v1` | `voxel_cnn` | 25/25 | 0.1141 | 0.5552 | 0.1311 | 20.0% (20.0%) | 0.1290 (5/25) | 20.0% | 40.0% | 0.0847 | 0.1662 | 15/25: 0.1202 (-0.0153) | 4/25: 0.0327 | `0.00e+00` | 4.24s / 4.61s |
| 11 | `pocketminer` | `gvp_cryptic_pocket` | 25/25 | 0.1124 | 0.6594 | 0.1254 | 16.0% (16.0%) | N/A | 20.0% | 32.0% | 0.1049 | 0.1258 | 22/25: 0.1175 (-0.0421) | 21/25: 0.1015 | `0.00e+00` | 3.12s / 3.11s |
| 12 | `kalasanty` | `voxel_cnn` | 25/25 | 0.1100 | 0.5632 | 0.0967 | 12.0% (12.0%) | 0.0597 (17/25) | 12.0% | 12.0% | 0.0648 | 0.1903 | 15/25: 0.0971 (+0.0322) | 4/25: 0.0258 | `0.00e+00` | 3.34s / 3.86s |
| 13 | `pesto` | `geometric_transformer_interface` | 25/25 | 0.0931 | 0.6381 | 0.1172 | 12.0% (12.0%) | N/A | 24.0% | 36.0% | 0.0967 | 0.0867 | 3/25: 0.1596 (-0.0756) | 1/25: 0.0898 | `0.00e+00` | 25.47s / 34.19s |

---

## 3. Pre-Registered Native `evalpipe 0.5.0 compare` Paired Tests (`m_paradigm = 13`, `m_global = 48`)

Verbatim from [deep_learning_tier1_comparisons.json](../results/deep_learning_tier1_comparisons.json). Uses `evalpipe 0.5.0` one-sided superiority step-down Holm (`p_1sided`), directional `ΔAUROC >= 0` non-regression co-gate, nonparametric prevalence neutrality check (`Prev-NP`), and `SEED_REGIME_UNCOMPARABLE` guard.

### 3.1 Full `v1.2` `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 (`pykvfinder`, `0.1468`) & `fpocket_volume` (`0.1304`)

| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=13)` | `p_Holm_global (M=48)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Prev-NP` | Cancel? | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `grasp` | +0.0984 | 0.0159 | 0.2068 | 0.7634 | +0.4892 | `[+0.0439, +0.1723]` | -0.0101 | True | False | `NOT_SUPERIOR` | +0.1148 (0.0529, `NOT_SUPERIOR`) |
| `unisite_3d` | +0.0854 | 0.0822 | 0.9870 | 1.0000 | +0.3231 | `[+0.0104, +0.1816]` | +0.0453 | True | False | `NOT_SUPERIOR` | +0.1018 (0.5366, `NOT_SUPERIOR`) |
| `af2bind` | +0.0465 | 0.0865 | 0.9870 | 1.0000 | +0.3169 | `[+0.0103, +0.0982]` | +0.0475 | True | False | `NOT_SUPERIOR` | +0.0629 (0.0271, `SUPERIOR`) |
| `seq2pocket` | +0.0455 | 0.1205 | 1.0000 | 1.0000 | +0.2738 | `[-0.0155, +0.1136]` | +0.0366 | False | False | `NOT_SUPERIOR` | +0.0619 (0.3444, `NOT_SUPERIOR`) |
| `seq2pocket_cbs` | +0.0264 | 0.3957 | 1.0000 | 1.0000 | +0.0646 | `[-0.0264, +0.1014]` | -0.0066 | False | False | `NOT_SUPERIOR` | +0.0428 (0.8587, `NOT_SUPERIOR`) |
| `unisite_1d` | +0.0114 | 0.2801 | 1.0000 | 1.0000 | +0.1385 | `[-0.0490, +0.0632]` | -0.0113 | False | False | `NOT_SUPERIOR` | +0.0279 (1.0000, `NOT_SUPERIOR`) |
| `bindembed21` | -0.0013 | 1.0000 | 1.0000 | 1.0000 | -0.1262 | `[-0.0615, +0.0697]` | -0.0219 | False | True | `NOT_SUPERIOR` | +0.0151 (1.0000, `NOT_SUPERIOR`) |
| `vn_egnn` | -0.0174 | 1.0000 | 1.0000 | 1.0000 | -0.2985 | `[-0.0774, +0.0398]` | -0.0816 | False | False | `NOT_SUPERIOR` | -0.0010 (1.0000, `NOT_SUPERIOR`) |
| `cryptobench` | -0.0305 | 1.0000 | 1.0000 | 1.0000 | -0.4708 | `[-0.0717, +0.0294]` | -0.0959 | False | False | `NOT_SUPERIOR` | -0.0141 (1.0000, `NOT_SUPERIOR`) |
| `puresnet_v1` | -0.0327 | 1.0000 | 1.0000 | 1.0000 | -0.4154 | `[-0.0974, -0.0042]` | -0.1425 | False | False | `NOT_SUPERIOR` | -0.0163 (1.0000, `NOT_SUPERIOR`) |
| `pocketminer` | -0.0344 | 1.0000 | 1.0000 | 1.0000 | -0.2492 | `[-0.0980, -0.0039]` | -0.0382 | False | False | `NOT_SUPERIOR` | -0.0180 (1.0000, `NOT_SUPERIOR`) |
| `kalasanty` | -0.0368 | 1.0000 | 1.0000 | 1.0000 | -0.4892 | `[-0.0932, +0.0139]` | -0.1345 | False | False | `NOT_SUPERIOR` | -0.0204 (1.0000, `NOT_SUPERIOR`) |
| `pesto` | -0.0537 | 1.0000 | 1.0000 | 1.0000 | -0.3846 | `[-0.1358, -0.0145]` | -0.0596 | False | False | `NOT_SUPERIOR` | -0.0373 (1.0000, `NOT_SUPERIOR`) |

### 3.2 Full `v1.2` `tier1_dev` (`n = 25`) vs. Pure Traditional ML Reference (`p2rank`, `0.1448`, `m_paradigm = 13`, `m_global = 48`)

| Solver | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=13)` | `p_Holm_global (M=48)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Cancel? | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `grasp` | +0.1004 | 1.0000 | 1.0000 | 1.0000 | +0.2554 | -0.0141 | +0.1243 | False | `NOT_SUPERIOR` |
| `unisite_3d` | +0.0874 | 0.1436 | 1.0000 | 1.0000 | +0.2492 | +0.0412 | +0.0898 | False | `NOT_SUPERIOR` |
| `af2bind` | +0.0485 | 0.0567 | 0.7377 | 1.0000 | +0.3662 | +0.0435 | +0.0598 | False | `NOT_SUPERIOR` |
| `seq2pocket` | +0.0475 | 0.2983 | 1.0000 | 1.0000 | +0.1262 | +0.0326 | +0.0693 | False | `NOT_SUPERIOR` |
| `seq2pocket_cbs` | +0.0284 | 1.0000 | 1.0000 | 1.0000 | -0.0215 | -0.0107 | +0.0438 | False | `NOT_SUPERIOR` |
| `unisite_1d` | +0.0135 | 1.0000 | 1.0000 | 1.0000 | -0.0462 | -0.0153 | +0.0300 | False | `NOT_SUPERIOR` |
| `bindembed21` | +0.0007 | 1.0000 | 1.0000 | 1.0000 | -0.0462 | -0.0260 | +0.0063 | False | `NOT_SUPERIOR` |
| `vn_egnn` | -0.0154 | 1.0000 | 1.0000 | 1.0000 | -0.2492 | -0.0857 | -0.0047 | True | `NOT_SUPERIOR` |
| `cryptobench` | -0.0284 | 1.0000 | 1.0000 | 1.0000 | -0.4031 | -0.0999 | -0.0156 | True | `NOT_SUPERIOR` |
| `puresnet_v1` | -0.0307 | 1.0000 | 1.0000 | 1.0000 | -0.4400 | -0.1465 | -0.0198 | True | `NOT_SUPERIOR` |
| `pocketminer` | -0.0324 | 1.0000 | 1.0000 | 1.0000 | -0.4277 | -0.0423 | -0.0300 | False | `NOT_SUPERIOR` |
| `kalasanty` | -0.0348 | 1.0000 | 1.0000 | 1.0000 | -0.3600 | -0.1385 | -0.0177 | True | `NOT_SUPERIOR` |
| `pesto` | -0.0517 | 1.0000 | 1.0000 | 1.0000 | -0.5938 | -0.0636 | -0.0536 | False | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage (`L2/L3`-Clean) & Strict-L0 (`L1_HOMOLOG`-Clean) Paired Comparisons vs. `pykvfinder` (`m_paradigm = 13`, `m_global = 48`)

| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_1sided` | `L2/L3` `p_Holm` | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_1sided` | `Strict-L0` Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `grasp` | 15/25 | 0.1381 | 0.2195 | +0.0814 | 0.1384 | 1.0000 | `NOT_SUPERIOR` | 4/25 | 0.1621 | +0.1076 | 0.3125 | `NOT_SUPERIOR` |
| `unisite_3d` | 8/25 | 0.1442 | 0.1048 | -0.0393 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 2/25 | 0.0620 | -0.0127 | 1.0000 | `NOT_SUPERIOR` |
| `af2bind` | 22/25 | 0.1275 | 0.1820 | +0.0546 | 0.0603 | 0.7844 | `NOT_SUPERIOR` | 12/25 | 0.1519 | +0.0565 | 0.0320 | `NOT_SUPERIOR` |
| `seq2pocket` | 9/25 | 0.1118 | 0.1879 | +0.0761 | 0.1250 | 1.0000 | `NOT_SUPERIOR` | 2/25 | 0.0351 | +0.0027 | 0.5000 | `NOT_SUPERIOR` |
| `seq2pocket_cbs` | 16/25 | 0.1460 | 0.1773 | +0.0313 | 0.2641 | 1.0000 | `NOT_SUPERIOR` | 2/25 | 0.0385 | +0.0061 | 0.5000 | `NOT_SUPERIOR` |
| `unisite_1d` | 8/25 | 0.1442 | 0.0875 | -0.0566 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 2/25 | 0.0645 | -0.0102 | 1.0000 | `NOT_SUPERIOR` |
| `bindembed21` | 25/25 | 0.1468 | 0.1455 | -0.0013 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 12/25 | 0.0677 | +0.0082 | 1.0000 | `NOT_SUPERIOR` |
| `vn_egnn` | 15/25 | 0.1381 | 0.1607 | +0.0226 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 4/25 | 0.0455 | -0.0090 | 1.0000 | `NOT_SUPERIOR` |
| `cryptobench` | 16/25 | 0.1460 | 0.0986 | -0.0475 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 2/25 | 0.0193 | -0.0131 | 1.0000 | `NOT_SUPERIOR` |
| `puresnet_v1` | 15/25 | 0.1381 | 0.1202 | -0.0179 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 4/25 | 0.0327 | -0.0218 | 1.0000 | `NOT_SUPERIOR` |
| `pocketminer` | 22/25 | 0.1554 | 0.1175 | -0.0379 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 21/25 | 0.1015 | -0.0299 | 1.0000 | `NOT_SUPERIOR` |
| `kalasanty` | 15/25 | 0.1381 | 0.0971 | -0.0410 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 4/25 | 0.0258 | -0.0288 | 1.0000 | `NOT_SUPERIOR` |
| `pesto` | 3/25 | 0.2064 | 0.1596 | -0.0467 | 1.0000 | 1.0000 | `NOT_SUPERIOR` | 1/25 | 0.0898 | -0.0564 | 1.0000 | `NOT_SUPERIOR` |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 25`) and `aux_rigid_negatives` Specificity (`n = 14`)

Verbatim from [deep_learning_tier1_ablations.json](../results/deep_learning_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json). Co-primary `Size-Resid SepAUROC` regresses `Z_spatial ~ 1 + log(N_surf)` across positives + negatives.

| Solver | `R3` Policy | `R1->R2` (`ok/25`: PR / `ΔPR`) | `R1->R3` (`ok/25`: PR / `ΔPR`) | `Z_spatial` SepAUROC | **Size-Resid SepAUROC** | Adaptive FAR (`n/14`) | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `grasp` | `unsupported` | 25/25: 0.0884 (-0.1568) | 0/25: 0.0000 (-0.2452) | 0.5543 | **0.5771** | 57.1% (8/14) | — |
| `unisite_3d` | `unsupported` | — | 0/25: 0.0000 (-0.2322) | 0.6943 | **0.6857** | 57.1% (8/14) | — |
| `af2bind` | `unsupported` | 25/25: 0.2031 (+0.0098) | 0/25: 0.0000 (-0.1933) | 0.7629 | **0.7714** | 21.4% (3/14) | — |
| `seq2pocket` | `native_ca` | — | 25/25: 0.1923 (+0.0000) | 0.6229 | **0.6143** | 35.7% (5/14) | — |
| `seq2pocket_cbs` | `native_ca` | — | 25/25: 0.1732 (+0.0000) | 0.6600 | **0.6600** | 57.1% (8/14) | — |
| `unisite_1d` | `sequence_only` | — | 25/25: 0.1583 (+0.0000) | 0.7171 | **0.6971** | 21.4% (3/14) | — |
| `bindembed21` | `sequence_only` | — | 25/25: 0.1455 (+0.0000) | 0.6686 | **0.6714** | 0.0% (0/14) | — |
| `vn_egnn` | `native_ca` | — | 25/25: 0.1294 (+0.0000) | 0.6257 | **0.6400** | 85.7% (12/14) | — |
| `cryptobench` | `sequence_only` | — | 25/25: 0.1163 (+0.0000) | 0.7114 | **0.7114** | 7.1% (1/14) | — |
| `puresnet_v1` | `unsupported` | 25/25: 0.0756 (-0.0385) | 0/25: 0.0000 (-0.1141) | 0.6114 | **0.6143** | 35.7% (5/14) | — |
| `pocketminer` | `unsupported` | 25/25: 0.1124 (+0.0000) | 0/25: 0.0000 (-0.1124) | 0.6343 | **0.6486** | 21.4% (3/14) | — |
| `kalasanty` | `unsupported` | 2/25: 0.0047 (-0.1053) | 0/25: 0.0000 (-0.1100) | 0.6029 | **0.5971** | 42.9% (6/14) | — |
| `pesto` | `unsupported` | 25/25: 0.0684 (-0.0246) | 0/25: 0.0000 (-0.0931) | 0.5143 | **0.5029** | 21.4% (3/14) | — |
