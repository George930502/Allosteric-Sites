# Pure Deep Learning Baselines — Benchmark Report (`evalpipe Protocol v3.2`, `v1.0`)

> **Status:** `V1.0_LOCKED` (`HARNESS_VERSION = 0.3.0` | `evalpipe Protocol v3.2` | `12 / 12` Solvers `SE(3) + Permutation` Invariant | `uses_external_ml = True`)  
> **Scope & Provenance:** Complete benchmark of **12 pure Deep Learning** solvers spanning 3D voxel CNNs (`kalasanty`, `puresnet_v1`), geometric GNNs & set-prediction networks (`pocketminer`, `pesto`, `grasp`, `vn_egnn`, `unisite_3d`), and protein language models (`bindembed21`, `cryptobench`, `unisite_1d`, `seq2pocket`, `seq2pocket_cbs`). Evaluated strictly on locked `v1.0` `tier1_dev` (`n = 25`, `N_eff = 25`: `7` cryptic, `18` preformed; `20` all-atom `Tier R1`, `5` Cα-only `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` SHA-256 `82b02316336d498f5a15328b18babc5283a1727d9c30dada02ce9bb862fcaa9c` (`git_commit_sha = cfe291d`) | Compact Verified Results (`<= 250 KB`): [deep_learning_tier1_summary.json](../results/deep_learning_tier1_summary.json), [deep_learning_tier1_comparisons.json](../results/deep_learning_tier1_comparisons.json), [deep_learning_tier1_ablations.json](../results/deep_learning_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Classical Baseline: [classical_physics.md](classical_physics.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).

---

## Executive Summary

1. **Full `tier1_dev` Ceiling vs. Massive Leakage-Driven Collapse (`0 / 12` `SUPERIOR` vs. `fpocket_volume`):** On Full `tier1_dev` (`n = 25`), **`unisite_3d`** leads at **`PR-AUC = 0.1886`**, **`AUROC = 0.7252`**, **`max-JI@5 = 0.2204`**, **`Top-5 Hit = 52.0%`** (`ok = 20/25`), followed by **`grasp`** (`0.1647`, `ok = 20/25`), **`seq2pocket`** (`0.1421`, **#1 AUROC `0.7606`**, `25/25` ok), and **`seq2pocket_cbs`** (`0.1387`, `AUROC = 0.7270`, `25/25` ok). However, **ZERO (`0 / 12`)** Pure Deep Learning solvers pass the `evalpipe` `SUPERIOR` gate against either `fpocket_volume` (`0.1203`) or `p2rank` (`0.1180`).
2. **Memorization Audit — 3× Zero-Leakage Collapse of Large-Corpus 3D/1D Models:** Co-reporting Full vs. Zero-Leakage exposes severe training-set memorization across every large-corpus model: **`unisite_3d`** collapses from **`0.2334`** (18 leaked) to **`0.0733`** (`7/25` clean; **inflation `+0.1601`**), **`grasp`** collapses from **`0.2316`** (15 leaked) to **`0.0643`** (`10/25` clean; **inflation `+0.1673`**), **`unisite_1d`** collapses from **`0.1686`** to **`0.0399`** (**`+0.1287`**), and **`seq2pocket`** (GBS) collapses from **`0.1715`** to **`0.0664`** (**`+0.1051`**).
3. **True Zero-Leakage & Cryptic Leader — `seq2pocket_cbs`:** Newly onboarded cryptic-site specialist **`seq2pocket_cbs`** achieves **`PR-AUC = 0.1483`** on its `14/25` Zero-Leakage subset (**negative inflation `-0.0219`**), ranking **#1 Pure Deep Learning on Zero-Leakage** while simultaneously delivering **`25/25` (`100%`) `R3` Cα-only invariance (`Δ = +0.0000`)** and **`0.2038` Cryptic PR-AUC** (second only to `seq2pocket` GBS `0.2159`).
4. **`R3` Resilience & Rigid-Negative Overconfidence:** All 6 all-atom 3D DL models (`unisite_3d`, `grasp`, `pesto`, `pocketminer`, `kalasanty`, `puresnet_v1`) collapse to `0.0000` (`0/25`) under synthetic `R1 -> R3`, whereas pLM/Cα models (`seq2pocket`, `seq2pocket_cbs`, `unisite_1d`, `bindembed21`, `cryptobench`, `vn_egnn`) retain `100%` of their R1 signal. On `aux_rigid_negatives` (`n = 14`), high-capacity predictors exhibit severe false-alarm overconfidence (`unisite_1d` `FAR = 71.4%`, `grasp`/`cryptobench`/`kalasanty` `57.1%`, `unisite_3d` `42.9%`), whereas `pesto` (`0.0%`, `SepAUROC = 0.8214`), `pocketminer` (`14.3%`, `0.8429`), and `seq2pocket`/`seq2pocket_cbs` (`21.4%`, `0.7714`/`0.7029`) are substantially better calibrated.

---

## 1. Pure Deep Learning Baselines Catalog & Provenance (12 Solvers)

| Solver | Method (Author, Year) | Venue & DOI | Module | Architecture & Training Corpus | `R3` Policy | SE(3) Canonicalized? |
| :--- | :--- | :--- | :--- | :--- | :-: | :-: |
| `unisite_3d` | **UniSite-3D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GearNet-3D + DETR set-prediction head (32.8M params, UniSite-DS) | `unsupported` | `True` |
| `grasp` | **GrASP** (Smith et al., 2024) | *J. Chem. Inf. Model.* — `10.1021/acs.jcim.3c01698` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | All-atom GATv2 surface-aware graph network (sc-PDB v2017) | `unsupported` | `True` |
| `seq2pocket` | **Seq2Pocket (GBS)** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Fine-tuned ESM2-650M + 15 Å Cα spatial smoother (sc-PDB + CryptoBench) | `native_ca` | `False` |
| `seq2pocket_cbs` | **Seq2Pocket-CBS** (Skrhak et al., 2026) | *Bioinformatics* — `10.1093/bioinformatics/btag778` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | Cryptic-site fine-tuned ESM2-650M + 15 Å Cα smoother (CryptoBench) | `native_ca` | `False` |
| `unisite_1d` | **UniSite-1D** (Fan et al., 2025) | *NeurIPS 2025 Spotlight* — `arXiv:2506.03237` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | ESM2-650M + Transformer-DETR set-prediction head (11.8M, UniSite-DS) | `sequence_only` | `False` |
| `bindembed21` | **bindEmbed21DL (Zero-MSA)** (Littmann et al., 2021) | *Sci. Rep.* — `10.1038/s41598-021-03431-4` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | 5-CNN ensemble over ProtT5-XL embeddings (DevSet1014) | `sequence_only` | `False` |
| `pesto` | **PeSTo (Ligand Channel)** (Krapp et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-37701-8` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Parameter-free all-atom geometric transformer (BioLiP/PDB 114k) | `unsupported` | `True` |
| `kalasanty` | **Kalasanty** (Stepniewska-Dziubinska et al., 2020) | *Sci. Rep.* — `10.1038/s41598-020-61860-z` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D U-Net voxel CNN (23.5M params, sc-PDB v2017) | `unsupported` | `True` |
| `cryptobench` | **CryptoBench** (Skrhak et al., 2025) | *Bioinformatics* — `10.1093/bioinformatics/btae745` | [plm_foundation.py](../../src/allostery/dl/plm_foundation.py) | ESM2-3B + Keras MLP trained on apo-holo cryptic sites (1,107 apo PDBs) | `sequence_only` | `False` |
| `vn_egnn` | **VN-EGNN** (Sestak et al., 2024) | *ICML 2024* — `arXiv:2404.07194` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | Virtual-node E(n)-equivariant GNN over Cα + ESM-2 features (sc-PDB v2017) | `native_ca` | `True` |
| `puresnet_v1` | **PUResNet v1** (Kandel et al., 2021) | *J. Cheminform.* — `10.1186/s13321-021-00547-7` | [voxel_cnn.py](../../src/allostery/dl/voxel_cnn.py) | 3D ResNet-U-Net voxel CNN (13.9M params, sc-PDB v2017) | `unsupported` | `True` |
| `pocketminer` | **PocketMiner** (Meller et al., 2023) | *Nat. Commun.* — `10.1038/s41467-023-36699-3` | [geometric_gnn.py](../../src/allostery/dl/geometric_gnn.py) | GVP-GNN trained on MD cryptic-pocket opening labels (36 PDBs) | `unsupported` | `True` |

---

## 2. Full `tier1_dev` (`n = 25`) & Zero-Leakage Co-Reported Leaderboard

Every metric below is extracted verbatim from the machine-verified summary and ablation JSONs. Targets failing on native `Tier R3` structures are penalized as `0.0` under fixed-denominator `n = 25` accounting.

| Rank | Solver | `ok/25` | Full PR-AUC | Full AUROC | Full max-JI@5 | Full Top-5 Hit | Preformed PR-AUC | Cryptic PR-AUC | `N_clean/25` | Zero-Leakage PR-AUC | Leaked PR-AUC | Inflation (`L - C`) | Inv. Drift |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | `unisite_3d` | 20/25 | **0.1886** | 0.7252 | 0.2204 | 52.0% | 0.1923 | 0.1790 | 7/25 | 0.0733 | 0.2334 | +0.1601 | `0.00e+00` |
| **2** | `grasp` | 20/25 | **0.1647** | 0.6957 | 0.1469 | 28.0% | 0.1651 | 0.1637 | 10/25 | 0.0643 | 0.2316 | +0.1673 | `0.00e+00` |
| **3** | `seq2pocket` | 25/25 | **0.1421** | 0.7606 | 0.1528 | 24.0% | 0.1134 | 0.2159 | 7/25 | 0.0664 | 0.1715 | +0.1051 | `0.00e+00` |
| **4** | `seq2pocket_cbs` | 25/25 | **0.1387** | 0.7270 | 0.1537 | 20.0% | 0.1134 | 0.2038 | 14/25 | 0.1483 | 0.1264 | -0.0219 | `0.00e+00` |
| **5** | `unisite_1d` | 25/25 | **0.1326** | 0.6521 | 0.1455 | 16.0% | 0.1242 | 0.1540 | 7/25 | 0.0399 | 0.1686 | +0.1287 | `0.00e+00` |
| **6** | `bindembed21` | 25/25 | **0.1045** | 0.6330 | 0.0983 | 20.0% | 0.0885 | 0.1456 | 25/25 | 0.1045 | N/A | N/A | `0.00e+00` |
| **7** | `pesto` | 20/25 | **0.0961** | 0.6430 | 0.1349 | 20.0% | 0.1239 | 0.0244 | 7/25 | 0.0565 | 0.1114 | +0.0549 | `0.00e+00` |
| **8** | `kalasanty` | 20/25 | **0.0959** | 0.5443 | 0.0744 | 12.0% | 0.0929 | 0.1036 | 10/25 | 0.0862 | 0.1024 | +0.0162 | `0.00e+00` |
| **9** | `cryptobench` | 24/25 | **0.0872** | 0.6191 | 0.0960 | 12.0% | 0.0748 | 0.1191 | 14/25 | 0.0978 | 0.0737 | -0.0241 | `0.00e+00` |
| **10** | `vn_egnn` | 22/25 | **0.0840** | 0.5316 | 0.0544 | 8.0% | 0.0872 | 0.0757 | 10/25 | 0.0287 | 0.1209 | +0.0922 | `0.00e+00` |
| **11** | `puresnet_v1` | 20/25 | **0.0740** | 0.5383 | 0.0621 | 16.0% | 0.0789 | 0.0615 | 10/25 | 0.0535 | 0.0876 | +0.0341 | `0.00e+00` |
| **12** | `pocketminer` | 20/25 | **0.0710** | 0.6395 | 0.0820 | 0.0% | 0.0793 | 0.0495 | 25/25 | 0.0710 | N/A | N/A | `0.00e+00` |

---

## 3. Pre-Registered W3-4 Paired Comparisons (`m = 12`, Holm–Bonferroni)

### 3.1 Full `tier1_dev` (`n = 25`) vs. Track B Pure Classical #1 Leader (`fpocket_volume`, `PR-AUC = 0.1203`)

| Solver | `ΔPR-AUC` | `p_two-sided` | `p_Holm` (`m=12`) | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Verdict` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `unisite_3d` | +0.0683 | 0.2471 | 1.0000 | +0.2952 | [+0.0043, +0.1976] | +0.0258 | `NOT_SUPERIOR` |
| `grasp` | +0.0444 | 0.5755 | 1.0000 | -0.1429 | [-0.0080, +0.1626] | -0.0036 | `NOT_SUPERIOR` |
| `seq2pocket` | +0.0218 | 1.0000 | 1.0000 | -0.0031 | [-0.0328, +0.1454] | +0.0612 | `NOT_SUPERIOR` |
| `seq2pocket_cbs` | +0.0184 | 0.6150 | 1.0000 | +0.1200 | [-0.0496, +0.1105] | +0.0276 | `NOT_SUPERIOR` |
| `unisite_1d` | +0.0123 | 0.9368 | 1.0000 | -0.0215 | [-0.0546, +0.1040] | -0.0472 | `NOT_SUPERIOR` |
| `bindembed21` | -0.0158 | 0.3666 | 1.0000 | -0.2123 | [-0.0747, +0.0395] | -0.0664 | `NOT_SUPERIOR` |
| `pesto` | -0.0242 | 0.0793 | 0.8725 | -0.4476 | [-0.0832, +0.0227] | -0.0563 | `NOT_SUPERIOR` |
| `kalasanty` | -0.0243 | 0.1084 | 0.9758 | -0.4095 | [-0.0771, +0.0228] | -0.1551 | `NOT_SUPERIOR` |
| `cryptobench` | -0.0331 | 0.0802 | 0.8725 | -0.4031 | [-0.0915, +0.0186] | -0.0802 | `NOT_SUPERIOR` |
| `vn_egnn` | -0.0363 | 0.1645 | 1.0000 | -0.3231 | [-0.0992, +0.0164] | -0.1678 | `NOT_SUPERIOR` |
| `puresnet_v1` | -0.0463 | 0.0064 | 0.0771 | -0.6952 | [-0.0865, -0.0222] | -0.1611 | `NOT_SUPERIOR` |
| `pocketminer` | -0.0493 | 0.1354 | 1.0000 | -0.3810 | [-0.1203, -0.0104] | -0.0599 | `NOT_SUPERIOR` |

### 3.2 Full `tier1_dev` (`n = 25`) vs. Pure Traditional ML Reference (`p2rank`, `PR-AUC = 0.1180`, `m = 12`)

| Solver | `ΔPR-AUC` | `p_two-sided` | `p_Holm` (`m=12`) | `r_rb` | `ΔAUROC` | `Verdict` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `unisite_3d` | +0.0705 | 0.0859 | 0.8592 | +0.4381 | +0.0308 | `NOT_SUPERIOR` |
| `grasp` | +0.0467 | 0.4553 | 1.0000 | +0.1905 | +0.0013 | `NOT_SUPERIOR` |
| `seq2pocket` | +0.0241 | 0.5077 | 1.0000 | +0.1569 | +0.0662 | `NOT_SUPERIOR` |
| `seq2pocket_cbs` | +0.0207 | 0.3525 | 1.0000 | +0.2185 | +0.0325 | `NOT_SUPERIOR` |
| `unisite_1d` | +0.0145 | 0.5782 | 1.0000 | +0.1323 | -0.0423 | `NOT_SUPERIOR` |
| `bindembed21` | -0.0136 | 0.9789 | 1.0000 | +0.0092 | -0.0615 | `NOT_SUPERIOR` |
| `pesto` | -0.0220 | 0.5016 | 1.0000 | -0.1714 | -0.0514 | `NOT_SUPERIOR` |
| `kalasanty` | -0.0221 | 0.0522 | 0.5744 | -0.4952 | -0.1502 | `NOT_SUPERIOR` |
| `cryptobench` | -0.0308 | 0.3810 | 1.0000 | -0.2062 | -0.0753 | `NOT_SUPERIOR` |
| `vn_egnn` | -0.0340 | 0.1563 | 1.0000 | -0.3292 | -0.1628 | `NOT_SUPERIOR` |
| `puresnet_v1` | -0.0440 | 0.0124 | 0.1485 | -0.6381 | -0.1561 | `NOT_SUPERIOR` |
| `pocketminer` | -0.0471 | 0.2790 | 1.0000 | -0.2762 | -0.0549 | `NOT_SUPERIOR` |

### 3.3 Per-Model Zero-Leakage Subset Paired Comparison vs. `fpocket_volume`

| Solver | `N_clean` | Baseline PR-AUC (Clean) | Candidate PR-AUC (Clean) | `ΔPR-AUC` (Clean) | `p_two-sided` | `r_rb` | `Verdict` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `unisite_3d` | 7/25 | 0.1280 | 0.0733 | -0.0547 | 0.3125 | -0.6000 | `NOT_SUPERIOR` |
| `grasp` | 10/25 | 0.1014 | 0.0643 | -0.0371 | 0.0391 | -0.7778 | `NOT_SUPERIOR` |
| `seq2pocket` | 7/25 | 0.0958 | 0.0664 | -0.0293 | 0.3750 | -0.4286 | `NOT_SUPERIOR` |
| `seq2pocket_cbs` | 14/25 | 0.1222 | 0.1483 | +0.0262 | 1.0000 | -0.0095 | `NOT_SUPERIOR` |
| `unisite_1d` | 7/25 | 0.1280 | 0.0399 | -0.0881 | 0.5781 | -0.2857 | `NOT_SUPERIOR` |
| `bindembed21` | 25/25 | 0.1203 | 0.1045 | -0.0158 | 0.3666 | -0.2123 | `NOT_SUPERIOR` |
| `pesto` | 7/25 | 0.1106 | 0.0565 | -0.0541 | 0.0625 | -1.0000 | `NOT_SUPERIOR` |
| `kalasanty` | 10/25 | 0.1014 | 0.0862 | -0.0152 | 0.1641 | -0.5556 | `NOT_SUPERIOR` |
| `cryptobench` | 14/25 | 0.1222 | 0.0978 | -0.0243 | 0.2676 | -0.3524 | `NOT_SUPERIOR` |
| `vn_egnn` | 10/25 | 0.1014 | 0.0287 | -0.0727 | 0.0840 | -0.6364 | `NOT_SUPERIOR` |
| `puresnet_v1` | 10/25 | 0.1014 | 0.0535 | -0.0479 | 0.0547 | -0.7333 | `NOT_SUPERIOR` |
| `pocketminer` | 25/25 | 0.1203 | 0.0710 | -0.0493 | 0.1354 | -0.3810 | `NOT_SUPERIOR` |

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
| `unisite_3d` | `unsupported` | 0/25 | 0.1886 | 0.0000 | -0.1886 | 14/14 | 0.5643 | 42.9% |
| `grasp` | `unsupported` | 0/25 | 0.1647 | 0.0000 | -0.1647 | 14/14 | 0.4321 | 57.1% |
| `seq2pocket` | `native_ca` | 25/25 | 0.1421 | 0.1421 | +0.0000 | 14/14 | 0.7714 | 21.4% |
| `seq2pocket_cbs` | `native_ca` | 25/25 | 0.1387 | 0.1387 | +0.0000 | 14/14 | 0.7029 | 21.4% |
| `unisite_1d` | `sequence_only` | 25/25 | 0.1326 | 0.1326 | +0.0000 | 14/14 | 0.5429 | 71.4% |
| `bindembed21` | `sequence_only` | 25/25 | 0.1045 | 0.1045 | +0.0000 | 14/14 | 0.6171 | 35.7% |
| `pesto` | `unsupported` | 0/25 | 0.0961 | 0.0000 | -0.0961 | 14/14 | 0.8214 | 0.0% |
| `kalasanty` | `unsupported` | 0/25 | 0.0959 | 0.0000 | -0.0959 | 14/14 | 0.5607 | 57.1% |
| `cryptobench` | `sequence_only` | 25/25 | 0.0872 | 0.0876 | +0.0004 | 14/14 | 0.6488 | 57.1% |
| `vn_egnn` | `native_ca` | 22/25 | 0.0840 | 0.0840 | +0.0000 | 14/14 | 0.5357 | 0.0% |
| `puresnet_v1` | `unsupported` | 0/25 | 0.0740 | 0.0000 | -0.0740 | 14/14 | 0.6036 | 0.0% |
| `pocketminer` | `unsupported` | 0/25 | 0.0710 | 0.0000 | -0.0710 | 14/14 | 0.8429 | 14.3% |

---

## 5. Deep-Learning Leakage & Generalization Synthesis

- **UniSite-DS (`11,510` UniProts, `15,128` PDBs) Exact Audit:** Direct inspection of `metadata.csv` and all `11,510` `*_info.csv` files confirmed `18/25` `tier1_dev` UniProt overlap (`11` PDB overlap), leaving `7/25` `L0_CLEAN` targets (`3/7` further share `>= 30%` BLOSUM62 global sequence identity). Both `unisite_3d` and `unisite_1d` exhibit `> +0.12` PR-AUC inflation on leaked vs. clean targets.
- **Zero-Leakage Ranking Reversal:** Removing exact PDB/UniProt training overlap reverses the Pure Deep Learning leaderboard from `unisite_3d (0.1886) > grasp (0.1647) > seq2pocket (0.1421) > seq2pocket_cbs (0.1387)` to **`seq2pocket_cbs (0.1483) > bindembed21 (0.1045) > cryptobench (0.0978) > kalasanty (0.0862) > unisite_3d (0.0733) > pocketminer (0.0710)`**.
