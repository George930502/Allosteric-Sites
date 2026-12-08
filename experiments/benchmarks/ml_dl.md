# Supervised ML, Geometric Deep Learning & Protein Foundation Model Baselines — Certified Benchmark Report (`evalpipe Protocol v3.1`)

> **Status:** `CERTIFIED_V3.1_LOCKED` (`HARNESS_VERSION = 0.2.1` | `evalpipe Protocol v3.1` | Independent Adversarial Fidelity Audit `0 CRITICAL / 0 MAJOR` | `11 / 11` Solvers Canonicalized `SE(3) + Permutation` Invariant (`0.00e+00`) | `11 / 11` `uses_external_ml = True` | Mandatory Full + Zero-Leakage Co-Reporting)  
> **Scope & Provenance:** Complete unified Track B-ML benchmark of **11 peer-reviewed ML/DL papers** (**8 Core + 3 Secondary** solvers) spanning 4 ML paradigms (`M1` Pocket-Descriptor ML, `M2` 3D Geometric/Equivariant DL, `M3` PLM/Sequence-Feature Models, `M4` Inverse-Folding/Cryptic Foundation Models) across 3 semantic modules (`pocket_ml.py`, `geometric_dl.py`, `plm_foundation.py`). Evaluated strictly on `tier1_dev` (`n = 19`: `14` non-cryptic/preformed, `5` cryptic; `8` oligomeric dimers, `11` monomeric; `N_eff = 16` FBPase-collapsed; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `verify_invariance = True`; `0` access to holdout tiers `tier2a`, `tier2b`, `tier3`).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` SHA-256 `cd9ecc7c4af0710871b8996f871026f1cfb4d008ff2726077177e6d5ac24c48b` | Compact Verified Results: [ml_tier1_summary.json](../results/ml_tier1_summary.json), [ml_tier1_comparisons.json](../results/ml_tier1_comparisons.json), [ml_tier1_ablations.json](../results/ml_tier1_ablations.json) | Classical Companion: [classical_physics.md](classical_physics.md) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).  
> **Raw Per-Solver Runs & Fidelity Logs (local, gitignored):** `outputs/benchmarks/ml/` (`11` full `evalpipe` JSONs + native `evalpipe compare` Full/Zero-Leakage/Inflation/R1→R3 logs) and `outputs/ml_fidelity/`.

---

## Executive Summary

This living report establishes the certified Track B-ML (`uses_external_ml = True`) ceiling across **11 peer-reviewed ML, geometric deep learning, and protein foundation model baselines** under the identical `evalpipe Protocol v3.1` (`HARNESS_VERSION = 0.2.1`) contract used for classical physics:

1. **100% Day-1 Adversarial Fidelity & Dual SE(3)+Permutation Disclosure (`0 CRITICAL / 0 MAJOR`):** Independent Round-2 adversarial auditing verified all **11 / 11** ML/DL solvers line-by-line against official upstream repositories and checkpoints, resolved `DEF-GRASP-001` (OpenBabel `mol2 -> mol2` aromatic carbon corruption `C.ar -> C.3`), verified non-degenerate Layer B behavior on non-holdout `1BTL` and `3CHY`, and certified **`11 / 11` canonicalized `SE(3) + Permutation` drift = `0.00e+00`** while transparently disclosing raw native coordinate/permutation drift (up to `0.7144` on `pocketminer`, `0.8646` on `grasp`, and `1.0000` on `vn_egnn`).
2. **`0 / 11` ML/DL Baselines Achieve `SUPERIOR` vs Pure-Classical `pykvfinder` (`PR-AUC = 0.1304`):** Under native `evalpipe compare` (paired Wilcoxon + Holm-Bonferroni + 95% BCa CI + prevalence-adjusted OLS + 50/50 IPW non-regression):
   - **Full `tier1_dev` (`n = 19`):** Only **`deepallo`** (ASD-trained secondary control, `6/19` clean / `13/19` leaked) reaches `SUPERIOR` against pure-geometric `fpocket` (`PR-AUC = 0.2763` vs `0.1106`, `Δ = +0.1657`, `p_Holm = 0.0046`, `OLS β₀ = +0.1657`, `p = 0.0350`), and **`0 / 11`** models reach `SUPERIOR` against pure-classical `pykvfinder` (`deepallo`: `Δ = +0.1460`, `p_Holm = 0.0728`, `OLS p = 0.0728`).
   - **Zero-Leakage Subset (`n = N_clean`):** **`0 / 10`** auditable ML/DL models achieve `SUPERIOR` against *either* `fpocket` or `pykvfinder`. The two strictly zero-leakage (`19/19` clean) core models—**`pocketminer`** (`PR-AUC = 0.0861`, `AUROC = 0.5924`) and **`bindembed21`** (`PR-AUC = 0.0836`, `AUROC = 0.5878`)—both trail pure-classical `fpocket` (`0.1106`), `pykvfinder` (`0.1304`), and even fixed-graph Track A `essa_track_a` (`0.1074`).
3. **Empirical Proof of Training-Corpus Leakage Inflation:** Stratifying `tier1_dev` by verified PDB + UniProt training overlap exposes severe memorization inflation in **`cryptobench`** (**`+0.1819` `PR-AUC` inflation**: `0.2437` on `3` leaked targets vs `0.0618` on `16` clean targets; `ΔAUROC = +0.1614`) and **`deepallo`** (**`+0.0303` `PR-AUC` inflation**: `0.2859` on `13` ASD-leaked targets vs `0.2556` on `6` clean targets). Conversely, general holo pocket finders (`grasp`: `0.2560` clean `n=9` vs `0.1618` leaked `n=10`, `-0.0941`) do not uniformly benefit from generic holo overlap because holo orthosteric pockets differ spatially from distal allosteric pockets.
4. **Best Unbiased Core & Secondary ML/DL Signals:** Among **Core** models (`8`), **`grasp`** (`M2`, GNN on heavy-atom + surface graphs) leads on Full `PR-AUC` (`0.2064`, `AUROC = 0.6948`, `N_clean = 9: 0.2560 / 0.6813`), followed by **`fpocket_drug_score`** (`M1`, `0.1431 / 0.6448`, `UNDISCLOSED_SPLIT`) and **`p2rank`** (`M1`, `0.1151 / 0.6536`, `N_clean = 18: 0.1184 / 0.6547`, `0.0%` `Top-5 JI >= 0.25`). Among **Secondary** models (`3`), ASD-trained **`deepallo`** achieves the highest overall `PR-AUC` (`0.2763`), `AUROC` (`0.7113`, `N_clean = 6: 0.7964`), `max-JI@5` (`0.2569`), and `Top-5 (JI >= 0.25)` (`42.1%`, `N_clean = 6: 50.0%`).
5. **100% `Tier R3` Collapse of All 6 All-Atom ML Leaders & Pure-Classical Victory in Cα-Only Regime:** Under synthetic `R1 -> R3` Cα-only degradation (mirroring `5TBY` cryo-EM resolution), all **6** all-atom/surface ML leaders (`deepallo`, `grasp`, `fpocket_drug_score`, `p2rank`, `pesto`, `allopred`) fail **`100.0%` (`0/19`, `PR-AUC = 0.0000`)**. All **5** Cα/sequence-compatible ML/DL models survive `19/19` (`0.0%` failure), yet **every single one** (`cryptobench` `0.0905`, `bindembed21` `0.0836`, `pocketminer` `0.0823`, `ifsite` `0.0645`, `vn_egnn` `0.0585`) **trails pure-classical fixed-graph `essa_track_a` (`R3 PR-AUC = 0.1044`, `R1 = 0.1074`) and pure-classical Cα-native `sbsmma` (`R3 AUROC = 0.6717`)**!

---

## 1. 11-Model ML/DL Provenance, Taxonomy (`M1`–`M4`) & `tier1_dev` Leakage Catalog

### 1.1 Four-Paradigm Taxonomy & Selection Boundary

Every ML/DL baseline was selected under strict scientific neutrality: **zero MD at inference**, **zero external MSA/PSSM/conservation databases**, **single static apo PDB input**, **verified public open-source code + official pre-trained weights**, and **explicit `tier1_dev` PDB + UniProt training-corpus overlap audit**:

- **Core (`8` solvers):** Unseeded (`uses_orthosteric_seed = False`) general binding-site, cryptic-pocket, and PLM predictors spanning all 4 ML paradigms (`M1`: 2, `M2`: 4, `M3`: 1, `M4`: 1).
- **Secondary (`3` solvers):** Mechanistically informative specialist / leakage controls — `allopred` (`M1`, orthosteric-seeded SVM+NMA), `deepallo` (`M3`, ASD-trained allosteric ceiling/leakage control), and `ifsite` (`M4`, ESM-IF1 inverse-folding + 40-model LightGBM ensemble).

### 1.2 Complete 11-Paper ML/DL Catalog & Verified `tier1_dev` Training-Corpus Leakage Audit

| # | Solver (`src/allostery/ml/`) | Group | Paradigm | Paper (Author, Year) & Venue | DOI | `training_source` | Seeded? | Audited Training Corpus | PDB / UniProt Overlap (`tier1_dev`) | `N_clean` (`tier1_dev`) | Leakage Risk Tier |
| :-: | :--- | :-: | :-: | :--- | :--- | :--- | :-: | :--- | :-: | :-: | :---: |
| **1** | **`fpocket_drug_score`** ([pocket_ml.py](../../src/allostery/ml/pocket_ml.py)) | Core | `M1` | **FPocket Drug Score** (Schmidtke & Barril 2010), *J. Med. Chem.* | `10.1021/jm100574m` | `Crystal_Holo_PDBbind_Coach` | No | DCD / NRDD (`1,070` structs / `70` cavities) | `N/A` *(undisclosed)* | `N/A` | `UNDISCLOSED_SPLIT` |
| **2** | **`p2rank`** ([pocket_ml.py](../../src/allostery/ml/pocket_ml.py)) | Core | `M1` | **P2Rank** (Krivák & Hoksza 2018), *J. Cheminform.* | `10.1186/s13321-018-0285-8` | `Crystal_Holo_PDBbind_Coach` | No | CHEN11 default RF (`242` PDBs) | `0 / 1` | **`18 / 19`** | `LOW_ZERO_LEAKAGE` |
| **3** | **`pocketminer`** ([geometric_dl.py](../../src/allostery/ml/geometric_dl.py)) | Core | `M2` | **PocketMiner** (Meller et al. 2023), *Nat. Commun.* | `10.1038/s41467-023-36699-3` | `MD_Cryptic_Ensemble` | No | `38` MD simulation systems (`36` PDBs) | **`0 / 0`** | **`19 / 19`** | `LOW_ZERO_LEAKAGE` |
| **4** | **`pesto`** ([geometric_dl.py](../../src/allostery/ml/geometric_dl.py)) | Core | `M2` | **PeSTo** (Krapp et al. 2023), *Nat. Commun.* | `10.1038/s41467-023-37701-8` | `Crystal_Holo_PDBbind_Coach` | No | PDB bio-assemblies (`114,804` PDBs) | `10 / 10` | `9 / 19` | `HIGH_ASD_OVERLAP` |
| **5** | **`grasp`** ([geometric_dl.py](../../src/allostery/ml/geometric_dl.py)) | Core | `M2` | **GrASP** (Smith et al. 2024), *J. Chem. Inf. Model.* | `10.1021/acs.jcim.3c01698` | `Crystal_Holo_PDBbind_Coach` | No | scPDB v2017 (`15,860` structs, CV0) | `4 / 10` | `9 / 19` | `HIGH_ASD_OVERLAP` |
| **6** | **`vn_egnn`** ([geometric_dl.py](../../src/allostery/ml/geometric_dl.py)) | Core | `M2` | **VN-EGNN** (Sestak et al. 2025), *J. Cheminform.* | `10.1186/s13321-025-01127-9` | `Crystal_Holo_PDBbind_Coach` | No | scPDB v2017 (EquiPocket/Kalasanty) | `4 / 10` | `9 / 19` | `HIGH_ASD_OVERLAP` |
| **7** | **`bindembed21`** ([plm_foundation.py](../../src/allostery/ml/plm_foundation.py)) | Core | `M3` | **bindEmbed21** (Littmann et al. 2021), *Sci. Rep.* | `10.1038/s41598-021-03431-4` | `PLM_Pretrained` | No | BioLiP DevSet1014 (`1,014` UniProts) | **`0 / 0`** | **`19 / 19`** | `LOW_ZERO_LEAKAGE` |
| **8** | **`cryptobench`** ([plm_foundation.py](../../src/allostery/ml/plm_foundation.py)) | Core | `M4` | **CryptoBench** (Škrhák et al. 2024), *Bioinformatics* | `10.1093/bioinformatics/btae745` | `PLM_Pretrained` | No | CryptoBench apo (`1,107` structs) | `1 / 3` | **`16 / 19`** | `MODERATE_OVERLAP` |
| **9** | **`allopred`** ([pocket_ml.py](../../src/allostery/ml/pocket_ml.py)) | Sec. | `M1` | **AlloPred** (Greener & Sternberg 2015), *BMC Bioinformatics* | `10.1186/s12859-015-0771-1` | `ASD_Trained` | **Yes** | AlloPred ASD v2 (`79` PDBs / `79` UniProts) | `5 / 5` | `14 / 19` | `MODERATE_OVERLAP` |
| **10** | **`deepallo`** ([plm_foundation.py](../../src/allostery/ml/plm_foundation.py)) | Sec. | `M3` | **DeepAllo** (Rahaman et al. 2025), *Bioinformatics* | `10.1093/bioinformatics/btaf294` | `PLM_Pretrained`¹ | No | `ASD_Release_201909_AS` (`1,790` PDBs / `341` UniProts) | `12 / 13` | `6 / 19` | `HIGH_ASD_OVERLAP` |
| **11** | **`ifsite`** ([plm_foundation.py](../../src/allostery/ml/plm_foundation.py)) | Sec. | `M4` | **IF-SitePred** (Carbery et al. 2024), *J. Cheminform.* | `10.1186/s13321-024-00821-4` | `Inverse_Folding_Pretrained` | No | Binding MOAD subset (`6,650` PDBs) | `2 / 9` | `10 / 19` | `HIGH_ASD_OVERLAP` |

> ¹ `NOTE-DEEPALLO-001`: `deepallo` sets `training_source = "PLM_Pretrained"` reflecting its ProtBert-BFD sequence encoder backbone, while its fine-tuned multi-task head and AutoGluon `WeightedEnsemble_L3` were trained on `ASD_Release_201909_AS.txt`; its `13/19` ASD overlap is strictly enforced via `leakage_clean_targets` (`6/19` clean targets) and `leakage_risk_tier = "HIGH_ASD_OVERLAP"`.

---

## 2. Day-1 Adversarial Fidelity Proof & Dual SE(3)+Permutation Invariance

### 2.1 Independent Adversarial Fidelity Audit Verdict (`ML_FIDELITY_PASS`)

Before running a single `tier1_dev` benchmark, an independent read-only adversarial auditor executed the 5-gate Day-1 Fidelity protocol across all **11** ML/DL solvers (`outputs/ml_fidelity/adversarial_review.json`):

- **Final Round-2 Verdict:** **`ML_FIDELITY_PASS`** — **`0 CRITICAL / 0 MAJOR / 2 MINOR`** notes (`NOTE-DEEPALLO-001`, `NOTE-IFSITE-001`), **`11 / 11`** solvers verified line-by-line against official upstream repositories, **`11 / 11`** `leakage_clean_targets` matching the leakage audit verbatim, `uv run ruff check` `0` errors, and `27 / 27` offline unit tests passing.
- **Resolved Critical Defect Post-Mortem (`DEF-GRASP-001`):** During Round-1 auditing of `grasp` (`src/allostery/ml/geometric_dl.py:585-728`), an OpenBabel `mol2 -> mol2` roundtrip used to canonicalize stochastic hydrogen dihedrals silently corrupted aromatic ring atom types (`C.ar -> C.3`), distorting `1BTL` residue probabilities by up to `0.339`. Replacing `WriteFile(mol2)` with an in-place `@<TRIPOS>ATOM` coordinate-only patch for stochastic hydrogens (leaving 100% of heavy atoms, SYBYL atom types, charges, and bonds byte-for-byte untouched) restored native fidelity to **`Pearson r = 0.999946`**, **`Spearman ρ = 0.999970`**, **`max_abs_diff = 0.0303`** on identical canonicalized `1BTL`, with exact **`0.00e+00`** `SE(3) + Permutation` drift.
- **Disclosure Note (`NOTE-IFSITE-001`):** On Cα-only `Tier R3` inputs, official ESM-IF1 with `NaN` backbone `N`/`C` coordinates collapses 100% of residues to a constant `0.9643` (`std = 0.0`). `ifsite` uses an SE(3)-equivariant (`< 1e-4`) virtual `N`/`C` backbone reconstruction from Cα coordinates (disclosed in `hyperparameters["r3_virtual_nc_from_ca"] = True`), recovering **`Pearson r = 0.7917` / `Spearman ρ = 0.7522`** vs `R1` full backbone on `1BTL`.

### 2.2 Dual Raw Native vs. Canonicalized `SE(3) + Permutation` Drift & Layer B Reference Proof

All 11 solvers wrap external checkpoints/binaries inside deterministic PCA-frame + residue-order canonicalization (`canonicalize_se3_structure`) to guarantee `<= 1e-6` invariance under `evalpipe --verify-invariance`. To preserve full transparency about each upstream architecture's native geometric stability, we co-report **raw native drift** alongside **canonicalized drift** and non-holdout Layer B (`1BTL` TEM-1 β-lactamase, `3CHY` CheY) sanity proofs:

| Solver | Module | Official Channel / Checkpoint Audited | Raw Native SE(3)+Perm Drift (`1BTL` / `3CHY`) | Canonicalized SE(3)+Perm Drift (`evalpipe`) | Layer B Reference Proof (`1BTL` / `3CHY` max score) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`fpocket_drug_score`** | `pocket_ml` | `fpocket 4.2.3` `HEADER 1 - Drug Score` | `0.129400` / `0.023600` | **PASS** (`0.00e+00`) | `1BTL: 0.4931` / `3CHY: 0.3105` (`PASS`) |
| **`p2rank`** | `pocket_ml` | `P2Rank 2.4.2` default RF `probability` | `0.410600` / `0.240500` | **PASS** (`0.00e+00`) | `1BTL: 0.3427` / `3CHY: 0.4533` (`PASS`) |
| **`allopred`** | `pocket_ml` | `7` SVM features + ProDy ANM + `svm_model.txt` (`1520` SVs) | `0.003862` / `0.000468` | **PASS** (`0.00e+00`) | `1BTL: 0.9957` / `3CHY: 0.9958` (`PASS`) |
| **`pocketminer`** | `geometric_dl` | GVP-GNN (`177/177` weights, nm coords) | `0.714421` / `0.589469` | **PASS** (`0.00e+00`) | `1BTL: 0.9544` / `3CHY: 0.7659` (`PASS`) |
| **`pesto`** | `geometric_dl` | `i_v4_1` ch3 ligand-interface + sink strip | `0.015520` / `0.014017` | **PASS** (`0.00e+00`) | `1BTL: 0.8787` (`top1 A:70 SER`) / `3CHY: 0.5903` (`PASS`) |
| **`grasp`** | `geometric_dl` | `train_full/cv_0/epoch_49` + in-place MOL2 H patch | `0.864613` / `0.840557` | **PASS** (`0.00e+00`) | `1BTL: 0.9299` / `3CHY: 0.4875` (`PASS`) |
| **`vn_egnn`** | `geometric_dl` | `pos/5.0`, `235/235` strict checkpoint¹ | `1.000000` / `1.000000` | **PASS** (`0.00e+00`) | `1BTL: 1.0000` / `3CHY: 1.0000` (`PASS`) |
| **`bindembed21`** | `plm_foundation` | Zero-MSA ProtT5-XL + 5-CNN ch2 small-mol | **`0.000000`** / **`0.000000`** | **PASS** (`0.00e+00`) | `1BTL: 0.8177` (`top1 A:70 SER`) / `3CHY: 0.8381` (`PASS`) |
| **`deepallo`** | `plm_foundation` | ProtBert-BFD MTL + AutoGluon `WeightedEnsemble_L3` | `0.007487` / `0.011627` | **PASS** (`0.00e+00`) | `1BTL: 0.1087` / `3CHY: 0.1999` (`PASS`) |
| **`cryptobench`** | `plm_foundation` | OSF `best_trained` ESM2-3B `bf16` ch1 (`1022/512` win.) | **`0.000000`** / **`0.000000`** | **PASS** (`0.00e+00`) | `1BTL: 0.1303` (`top2 A:73, A:70`) / `3CHY: 0.1359` (`PASS`) |
| **`ifsite`** | `plm_foundation` | ESM-IF1 + 40-model LightGBM ensemble | `0.116378` / `0.085610` | **PASS** (`0.00e+00`) | `1BTL: 0.9881` (`A:70, A:166`) / `3CHY: 0.9740` (`PASS`) |

> ¹ `vn_egnn`'s raw native drift of `1.000000` is driven by sequence-order permutation of residue indices inside its virtual-node pooling; its pure `SO(3)` rotational drift without permutation is `3.29e-3`. Pure sequence-only PLM models (`bindembed21`, `cryptobench`) are inherently `0.000000` invariant to 3D rigid-body transformations.

---

## 3. Certified Track B-ML Leaderboard (`tier1_dev`, Full `n = 19` AND Zero-Leakage `N_clean` Co-Reported)

All numbers below match [ml_tier1_summary.json](../results/ml_tier1_summary.json) and [ml_tier1_comparisons.json](../results/ml_tier1_comparisons.json) verbatim (`HARNESS_VERSION = 0.2.1`, `beta = 0.5`, `seed = 42`, `eval_mode = full`). Classical reference anchors on the identical `tier1_dev` (`n = 19`) manifest are:
- **`fpocket`** *(Track B-Physics pure geometric ref.)*: `PR-AUC = 0.1106`, `AUROC = 0.6090`, `max-JI@5 = 0.0906`, `Top-5 (JI >= 0.25) = 15.8%`.
- **`pykvfinder`** *(Track B-Physics #1 pure-classical leader)*: `PR-AUC = 0.1304`, `AUROC = 0.6104`, `max-JI@5 = 0.1177`, `Top-5 (JI >= 0.25) = 21.1%`.

### 3.1 Main Co-Reported Leaderboard (Full `n = 19` Side-by-Side with Zero-Leakage `n = N_clean`)

| Rank | Solver (`Track B-ML`) | Group / Para. | Ok | Full `PR-AUC` *(Med.)* | Full `AUROC` | Full `max-JI@5` | Full `Top-5 (JI>=0.25 / >=0.10 / >0)` | `N_clean` | Zero-Leakage `PR-AUC` / `AUROC` | Zero-Leakage `Top-5 (JI>=0.25)` | Full Verdict vs `fpocket` / `pykvfinder` | Zero-Leakage Verdict vs `fpocket` / `pykvfinder` |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`deepallo`** | Sec. / `M3` | `19/19` | **0.2763** *(0.1836)* | **0.7113** | **0.2569** | **`42.1%` / 73.7% / 84.2%** | `6` | `0.2556` / **0.7964** | **50.0%** | **`SUPERIOR`** / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **2** | **`grasp`** | Core / `M2` | `19/19` | **0.2064** *(0.0602)* | 0.6948 | 0.1020 | `15.8% / 42.1% / 52.6%` | `9` | **0.2560** / `0.6813` | `22.2%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **3** | **`fpocket_drug_score`** | Core / `M1` | `19/19` | 0.1431 *(0.0812)* | 0.6448 | 0.1309 | `21.1% / 36.8% / 68.4%` | `N/A` | *`UNDISCLOSED_SPLIT`* | `N/A` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `N/A` |
| — | *`pykvfinder` (Classical #1)* | *B-Phys* | *19/19* | *0.1304 (0.0724)* | *0.6104* | *0.1177* | *`21.1% / 47.4% / 57.9%`* | *19* | *0.1304 / 0.6104* | *21.1%* | *Reference* | *Reference* |
| **4** | **`p2rank`** | Core / `M1` | `19/19` | 0.1151 *(0.0535)* | 0.6536 | 0.0753 | `0.0% / 26.3% / 68.4%` | `18` | `0.1184` / `0.6547` | `0.0%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| — | *`fpocket` (Classical Ref.)* | *B-Phys* | *19/19* | *0.1106 (0.0539)* | *0.6090* | *0.0906* | *`15.8% / 31.6% / 47.4%`* | *19* | *0.1106 / 0.6090* | *15.8%* | *Baseline* | *Baseline* |
| **5** | **`pesto`** | Core / `M2` | `19/19` | 0.0918 *(0.0575)* | 0.6651 | 0.0898 | `10.5% / 36.8% / 57.9%` | `9` | `0.0918` / `0.6507` | `11.1%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **6** | **`cryptobench`** | Core / `M4` | `19/19` | 0.0905 *(0.0446)* | 0.5994 | 0.0848 | `5.3% / 47.4% / 68.4%` | `16` | `0.0618` / `0.5739` | `6.2%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **7** | **`allopred`** | Sec. / `M1` | `17/19`¹ | 0.0892 *(0.0638)* | 0.6127 | 0.1023 | `15.8% / 36.8% / 52.6%` | `14` | `0.1061` / `0.6654` | `21.4%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **8** | **`pocketminer`** | Core / `M2` | `19/19` | 0.0861 *(0.0565)* | 0.5924 | 0.0868 | `5.3% / 42.1% / 78.9%` | **`19`** | `0.0861` / `0.5924` | `5.3%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **9** | **`bindembed21`** | Core / `M3` | `19/19` | 0.0836 *(0.0383)* | 0.5878 | 0.0767 | `10.5% / 36.8% / 42.1%` | **`19`** | `0.0836` / `0.5878` | `10.5%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **10** | **`ifsite`** | Sec. / `M4` | `19/19` | 0.0684 *(0.0370)* | 0.5805 | 0.0679 | `10.5% / 31.6% / 42.1%` | `10` | `0.0970` / `0.5811` | `10.0%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |
| **11** | **`vn_egnn`** | Core / `M2` | `19/19` | 0.0585 *(0.0382)* | 0.5002 | 0.0236 | `5.3% / 10.5% / 21.1%` | `9` | `0.0571` / `0.4886` | `0.0%` | `NOT_SUPERIOR` / `NOT_SUPERIOR` | `NOT_SUPERIOR` / `NOT_SUPERIOR` |

> ¹ `allopred` timed out (`300.0 s`) on `2/19` largest oligomeric targets (`9AYI_1GZ3_FUM` `1,106` res, `1LLQ_1O0S_TTN` `1,191` res) during dense ProDy ANM Hessian diagonalization; under Protocol v3.1 fixed-denominator accounting, failed targets score `PR-AUC = 0.0`, `AUROC = 0.5`.

### 3.2 Native `evalpipe compare` Paired Statistics (Full `n = 19` AND Zero-Leakage `n = N_clean`)

| Solver | Full `ΔPR-AUC` vs `fpocket` *(95% BCa CI, `p_Holm`, `r_rb`)* | Full `OLS β₀` vs `fpocket` *(p)* | Full `ΔPR-AUC` vs `pykvfinder` *(95% BCa CI, `p_Holm`, `r_rb`)* | Full `OLS β₀` vs `pykvfinder` *(p)* | Zero-Leakage `ΔPR-AUC` vs `fpocket` (`n`, `p_Holm`) | Zero-Leakage `ΔPR-AUC` vs `pykvfinder` (`n`, `p_Holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepallo`** | **+0.1657** *([+0.0638, +0.3386], `0.0046`, `+0.716`)* | **+0.1657** *(`0.0350`)* | +0.1460 *([+0.0310, +0.3077], `0.0728`, `+0.474`)* | +0.1460 *(`0.0728`)* | +0.0571 *(`n=6`, `0.5625`)* | +0.0199 *(`n=6`, `1.0000`)* |
| **`grasp`** | +0.0958 *([+0.0128, +0.2384], `0.1819`, `+0.358`)* | +0.0958 *(`0.1184`)* | +0.0761 *([-0.0036, +0.2270], `0.4653`, `+0.200`)* | +0.0761 *(`0.2147`)* | +0.1137 *(`n=9`, `0.3008`)* | +0.0842 *(`n=9`, `0.7344`)* |
| **`fpocket_drug_score`** | +0.0326 *([-0.0193, +0.1967], `0.8906`, `+0.042`)* | +0.0326 *(`0.4889`)* | +0.0128 *([-0.0428, +0.1789], `0.4180`, `-0.221`)* | +0.0128 *(`0.7906`)* | `N/A` | `N/A` |
| **`p2rank`** | +0.0046 *([-0.0302, +0.0503], `0.6226`, `+0.137`)* | +0.0046 *(`0.8431`)* | -0.0152 *([-0.0527, +0.0245], `0.8288`, `-0.063`)* | -0.0152 *(`0.4401`)* | +0.0030 *(`n=18`, `0.7337`)* | -0.0172 *(`n=18`, `0.7019`)* |
| **`pesto`** | -0.0188 *([-0.0675, +0.0257], `0.5153`, `-0.179`)* | -0.0188 *(`0.4645`)* | -0.0386 *([-0.0926, +0.0177], `0.2753`, `-0.295`)* | -0.0386 *(`0.2016`)* | +0.0463 *(`n=9`, `0.0977`)* | +0.0353 *(`n=9`, `0.2031`)* |
| **`cryptobench`** | -0.0201 *([-0.0692, +0.0293], `0.5949`, `-0.147`)* | -0.0201 *(`0.3995`)* | -0.0398 *([-0.0944, +0.0024], `0.2935`, `-0.284`)* | -0.0398 *(`0.1029`)* | -0.0269 *(`n=16`, `0.5282`)* | -0.0361 *(`n=16`, `0.4037`)* |
| **`allopred`** | -0.0214 *([-0.0657, +0.0017], `0.8596`, `-0.053`)* | -0.0214 *(`0.1597`)* | -0.0411 *([-0.0790, -0.0144], `0.1688`, `-0.368`)* | -0.0411 *(`0.0233`)* | -0.0116 *(`n=14`, `0.8077`)* | -0.0397 *(`n=14`, `0.3910`)* |
| **`pocketminer`** | -0.0245 *([-0.0733, +0.0237], `0.3955`, `-0.232`)* | -0.0245 *(`0.3514`)* | -0.0442 *([-0.1011, -0.0044], `0.2253`, `-0.326`)* | -0.0442 *(`0.0799`)* | -0.0245 *(`n=19`, `0.3955`)* | -0.0442 *(`n=19`, `0.2253`)* |
| **`bindembed21`** | -0.0270 *([-0.0759, +0.0209], `0.2253`, `-0.326`)* | -0.0270 *(`0.2837`)* | -0.0468 *([-0.1041, -0.0093], `0.1688`, `-0.368`)* | -0.0468 *(`0.0540`)* | -0.0270 *(`n=19`, `0.2253`)* | -0.0468 *(`n=19`, `0.1688`)* |
| **`ifsite`** | -0.0422 *([-0.0936, -0.0027], `0.1134`, `-0.421`)* | -0.0422 *(`0.0629`)* | -0.0620 *([-0.1191, -0.0232], `0.0230`, `-0.589`)* | -0.0620 *(`0.0111`)* | -0.0390 *(`n=10`, `0.3750`)* | -0.0799 *(`n=10`, `0.2324`)* |
| **`vn_egnn`** | -0.0521 *([-0.1137, -0.0091], `0.1134`, `-0.421`)* | -0.0521 *(`0.0386`)* | -0.0719 *([-0.1436, -0.0301], `0.0446`, `-0.526`)* | -0.0719 *(`0.0105`)* | -0.0852 *(`n=9`, `0.0547`)* | -0.1147 *(`n=9`, `0.0977`)* |

### 3.3 Controls (`C2A`, `C2B`), Nulls (`N1`–`N4`) & Runtime Profile

All 11 Track B-ML solvers set `uses_custom_graph = True` (`N1 = N2 = N/A`, `evaluated = False`); only `allopred` (`uses_orthosteric_seed = True`) evaluates `N4` (`random_seed_patches`), where its random-seed `PR-AUC` (`0.1053`) actually *exceeds* its true orthosteric-seeded `PR-AUC` (`0.0892`), confirming its SVM signal is dominated by static FPocket cavity descriptors rather than orthosteric NMA coupling.

| Solver | Control 2A Patch `z` (`p<0.05`) | Control 2B Dist-Shell Med. `p` | `N1` / `N2` | `N4` (`Rand Seed`) | Mean Runtime | Total Runtime (`19` targets) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`deepallo`** | **+2.74** *(**8/19**)* | **0.0016** | `N/A` / `N/A` | N/A | 6.36 s | 120.8 s |
| **`grasp`** | +1.37 *(5/19)* | 0.0125 | `N/A` / `N/A` | N/A | 15.50 s | 294.6 s |
| **`fpocket_drug_score`** | +1.05 *(4/19)* | 0.3260 | `N/A` / `N/A` | N/A | **0.45 s** | **8.6 s** |
| **`p2rank`** | +0.85 *(4/19)* | 0.0319 | `N/A` / `N/A` | N/A | 1.72 s | 32.6 s |
| **`pesto`** | +1.06 *(5/19)* | 0.0027 | `N/A` / `N/A` | N/A | 14.99 s | 284.7 s |
| **`cryptobench`** | +0.49 *(3/19)* | 0.0434 | `N/A` / `N/A` | N/A | 109.99 s | 2,089.7 s |
| **`allopred`** | +1.02 *(6/17)* | 0.0017 | `N/A` / `N/A` | `0.1053` | 22.84 s | 433.9 s |
| **`pocketminer`** | +0.51 *(3/19)* | 0.0375 | `N/A` / `N/A` | N/A | 2.04 s | 38.8 s |
| **`bindembed21`** | +0.31 *(3/19)* | 0.0450 | `N/A` / `N/A` | N/A | 5.47 s | 103.9 s |
| **`ifsite`** | +0.25 *(3/19)* | 0.0772 | `N/A` / `N/A` | N/A | 6.04 s | 114.8 s |
| **`vn_egnn`** | +0.04 *(1/19)* | 1.0000 | `N/A` / `N/A` | N/A | 6.90 s | 131.1 s |

---

## 4. Subgroup Breakdowns & Leaked-vs-Clean Inflation Analysis

### 4.1 Subgroup Stratification (Cryptic, Non-Cryptic, Oligomeric, Monomeric & `N_eff = 16`)

| Solver | Group | Overall (`PR-AUC` / `AUROC`) | Cryptic `n=5` (`PR-AUC` / `AUROC`) | Non-Cryptic `n=14` (`PR-AUC` / `AUROC`) | Oligomeric `n=8` (`PR-AUC` / `AUROC`) | Monomeric `n=11` (`PR-AUC` / `AUROC`) | `N_eff=16` (`PR-AUC` / `AUROC`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`deepallo`** | Sec. | **0.2763** / **0.7113** | **0.2379** / 0.7332 | **0.2901** / **0.7034** | 0.3183 / 0.7655 | **0.2458** / **0.6718** | **0.2970** / **0.7437** |
| **`grasp`** | Core | 0.2064 / 0.6948 | 0.2375 / 0.7510 | 0.1953 / 0.6747 | **0.3583** / **0.7986** | 0.0960 / 0.6193 | 0.1964 / 0.6777 |
| **`fpocket_drug_score`** | Core | 0.1431 / 0.6448 | 0.1391 / 0.6549 | 0.1446 / 0.6412 | 0.1499 / 0.6873 | 0.1382 / 0.6138 | 0.1609 / 0.6738 |
| **`p2rank`** | Core | 0.1151 / 0.6536 | 0.1797 / 0.7082 | 0.0921 / 0.6341 | 0.1754 / 0.7193 | 0.0713 / 0.6058 | 0.1286 / 0.6658 |
| **`pesto`** | Core | 0.0918 / 0.6651 | 0.1179 / 0.6976 | 0.0824 / 0.6535 | 0.1509 / 0.7748 | 0.0488 / 0.5854 | 0.0952 / 0.6665 |
| **`cryptobench`** | Core | 0.0905 / 0.5994 | 0.1959 / **0.7689** | 0.0529 / 0.5388 | 0.0970 / 0.5933 | 0.0858 / 0.6038 | 0.0972 / 0.5982 |
| **`allopred`** | Sec. | 0.0892 / 0.6127 | 0.1541 / 0.6520 | 0.0661 / 0.5987 | 0.1292 / 0.6267 | 0.0602 / 0.6026 | 0.0971 / 0.6331 |
| **`pocketminer`** | Core | 0.0861 / 0.5924 | 0.1779 / 0.7036 | 0.0533 / 0.5526 | 0.1032 / 0.6751 | 0.0737 / 0.5322 | 0.0877 / 0.5952 |
| **`bindembed21`** | Core | 0.0836 / 0.5878 | 0.1798 / 0.7442 | 0.0492 / 0.5319 | 0.0901 / 0.5998 | 0.0789 / 0.5790 | 0.0936 / 0.6166 |
| **`ifsite`** | Sec. | 0.0684 / 0.5805 | 0.1353 / 0.7371 | 0.0445 / 0.5245 | 0.0753 / 0.6267 | 0.0633 / 0.5468 | 0.0746 / 0.5880 |
| **`vn_egnn`** | Core | 0.0585 / 0.5002 | 0.1157 / 0.5622 | 0.0380 / 0.4781 | 0.0591 / 0.5055 | 0.0580 / 0.4964 | 0.0630 / 0.5046 |

> **Subgroup Insights:**
> 1. **Oligomeric Cleft Dependence of Surface GNNs:** Like static classical cavity finders, `grasp` derives most of its `PR-AUC` from deep oligomeric interfaces (`0.3583` on `n = 8` dimers vs `0.0960` on `n = 11` monomers—nearly identical to pure-classical `covib_allatom_zigzag_fpocket` at `0.0909` monomeric `PR-AUC`!). `pesto` (`0.1509` vs `0.0488`) and `p2rank` (`0.1754` vs `0.0713`) exhibit the same `2.5×–3.7×` monomeric collapse.
> 2. **Monomeric Resilience of Allostery-Specific Models:** Only ASD-trained `deepallo` (`0.2458` monomeric `PR-AUC`) and `fpocket_drug_score` (`0.1382`) maintain strong monomeric performance, while sequence/cryptic models (`cryptobench` `0.1959 / 0.7689`, `bindembed21` `0.1798 / 0.7442`, `pocketminer` `0.1779 / 0.7036`) concentrate their signal on the `n = 5` cryptic stratum but collapse on preformed non-cryptic allosteric sites (`0.0492–0.0533` `PR-AUC`).

### 4.2 Leaked-vs-Clean Memorization Inflation Analysis

All values below match [ml_tier1_ablations.json](../results/ml_tier1_ablations.json) verbatim:

| Solver | Group | Leakage Status | `N_clean` / `N_leaked` | Clean Subset (`PR-AUC` / `AUROC`) | Leaked Subset (`PR-AUC` / `AUROC`) | Inflation `Leaked − Clean` (`ΔPR-AUC` / `ΔAUROC`) | Interpretation |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- |
| **`cryptobench`** | Core | `partial_overlap` | `16 / 3` | `0.0618` / `0.5739` | **`0.2437`** / **`0.7353`** | **`+0.1819`** / **`+0.1614`** | **Severe cryptic-label memorization (`3.9×` PR-AUC inflation on 3 overlapped apo targets)** |
| **`deepallo`** | Sec. | `partial_overlap` | `6 / 13` | `0.2556` / `0.7964` | **`0.2859`** / `0.6719` | **`+0.0303`** / `-0.1245` | Direct ASD allosteric memorization lifts Full `PR-AUC` (`+0.0207` over clean); clean `n=6` loses `SUPERIOR` (`p_Holm = 0.5625`) |
| **`vn_egnn`** | Core | `partial_overlap` | `9 / 10` | `0.0571` / `0.4886` | `0.0597` / `0.5106` | `+0.0026` / `+0.0220` | Near-chance on both subsets |
| **`pesto`** | Core | `partial_overlap` | `9 / 10` | `0.0918` / `0.6507` | `0.0917` / `0.6781` | `-0.0001` / `+0.0274` | Generic holo-interface overlap does not inflate distal allosteric `PR-AUC` |
| **`ifsite`** | Sec. | `partial_overlap` | `10 / 9` | `0.0970` / `0.5811` | `0.0366` / `0.5798` | `-0.0604` / `-0.0013` | Binding MOAD active-site labels distract from distal allosteric pockets |
| **`p2rank`** | Core | `partial_overlap` | `18 / 1` | `0.1184` / `0.6547` | `0.0560` / `0.6338` | `-0.0624` / `-0.0209` | Single overlapped target (`2FBP_1KZ8_PFE`) is below clean mean |
| **`allopred`** | Sec. | `partial_overlap` | `14 / 5` | `0.1061` / `0.6654` | `0.0419` / `0.4653` | `-0.0643` / `-0.2002` | Overlapped subset includes large-dimer timeouts (`9AYI`/`1LLQ`) |
| **`grasp`** | Core | `partial_overlap` | `9 / 10` | **`0.2560`** / `0.6813` | `0.1618` / `0.7070` | `-0.0941` / `+0.0257` | Strongest clean core model (`n=9`); scPDB holo overlap focuses on active sites rather than distal sites |
| **`pocketminer`** | Core | `zero_leakage` | **`19 / 0`** | `0.0861` / `0.5924` | `N/A` | `N/A` *(0 leaked)* | Strictly zero-leakage (`19/19`) |
| **`bindembed21`** | Core | `zero_leakage` | **`19 / 0`** | `0.0836` / `0.5878` | `N/A` | `N/A` *(0 leaked)* | Strictly zero-leakage (`19/19`) |
| **`fpocket_drug_score`** | Core | `undisclosed_split` | `N/A` | `N/A` | `N/A` | `N/A` | Historical DCD/NRDD split unrecoverable |

---

## 5. Synthetic `R1 -> R3` Resolution Degradation Ablation vs. Classical Physics (`5TBY` Cα-Only Regime)

All **11** ML/DL baselines were evaluated on synthetic Cα-only `ResolutionTier.R3` structures stripped from `tier1_dev` (`n = 19`, `beta = 0.5`, `seed = 42`; [ml_tier1_ablations.json](../results/ml_tier1_ablations.json)), mirroring low-resolution cryo-EM targets such as `5TBY` (`> 3.0 Å`):

| Solver | Paradigm / Track | `R3` Compat. | `R3` Fail Rate | `PR-AUC` (`R1 -> R3`) | `ΔPR-AUC` | `AUROC` (`R1 -> R3`) | `ΔAUROC` | `max-JI@5` (`R1 -> R3`) | `Top-5 JI>=0.25` (`R1 -> R3`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| *`essa_track_a` (Classical Ref.)* | *Track A* | ***Native*** | *0.0%* | *`0.1074 -> 0.1044`* | *-0.0029* | *`0.5949 -> 0.6077`* | *+0.0127* | *`0.0705 -> 0.0693`* | *`0.0% -> 0.0%`* |
| *`sbsmma` (Classical Ref.)* | *B-Physics* | ***Native*** | *0.0%* | *`0.0791 -> 0.0791`* | *+0.0000* | *`0.6717 -> 0.6717`* | *+0.0000* | *`0.0790 -> 0.0748`* | *`0.0% -> 0.0%`* |
| **`cryptobench`** | `M4` / B-ML | **Native** *(seq)* | 0.0% | `0.0905 -> 0.0905` | +0.0000 | `0.5994 -> 0.5994` | +0.0000 | `0.0848 -> 0.0815` | `5.3% -> 5.3%` |
| **`bindembed21`** | `M3` / B-ML | **Native** *(seq)* | 0.0% | `0.0836 -> 0.0836` | +0.0000 | `0.5878 -> 0.5878` | +0.0000 | `0.0767 -> 0.0733` | `10.5% -> 10.5%` |
| **`pocketminer`** | `M2` / B-ML | **Native** *(Cα)* | 0.0% | `0.0861 -> 0.0823` | -0.0038 | `0.5924 -> 0.5914` | -0.0010 | `0.0868 -> 0.0956` | `5.3% -> 5.3%` |
| **`ifsite`** | `M4` / B-ML | **Native** *(virt. N/C)*¹ | 0.0% | `0.0684 -> 0.0645` | -0.0039 | `0.5805 -> 0.5537` | -0.0268 | `0.0679 -> 0.0463` | `10.5% -> 5.3%` |
| **`vn_egnn`** | `M2` / B-ML | **Native** *(Cα)* | 0.0% | `0.0585 -> 0.0585` | +0.0000 | `0.5002 -> 0.5002` | +0.0000 | `0.0236 -> 0.0223` | `5.3% -> 0.0%` |
| `deepallo` | `M3` / B-ML | **Incompatible** | **100.0%** | `0.2763 -> 0.0000` | -0.2763 | `0.7113 -> 0.5000` | -0.2113 | `0.2569 -> 0.0000` | `42.1% -> 0.0%` |
| `grasp` | `M2` / B-ML | **Incompatible** | **100.0%** | `0.2064 -> 0.0000` | -0.2064 | `0.6948 -> 0.5000` | -0.1948 | `0.1020 -> 0.0000` | `15.8% -> 0.0%` |
| `fpocket_drug_score` | `M1` / B-ML | **Incompatible** | **100.0%** | `0.1431 -> 0.0000` | -0.1431 | `0.6448 -> 0.5000` | -0.1448 | `0.1309 -> 0.0000` | `21.1% -> 0.0%` |
| `p2rank` | `M1` / B-ML | **Incompatible** | **100.0%** | `0.1151 -> 0.0000` | -0.1151 | `0.6536 -> 0.5000` | -0.1536 | `0.0753 -> 0.0000` | `0.0% -> 0.0%` |
| `pesto` | `M2` / B-ML | **Incompatible** | **100.0%** | `0.0918 -> 0.0000` | -0.0918 | `0.6651 -> 0.5000` | -0.1651 | `0.0898 -> 0.0000` | `10.5% -> 0.0%` |
| `allopred` | `M1` / B-ML | **Incompatible** | **100.0%** | `0.0892 -> 0.0000` | -0.0892 | `0.6127 -> 0.5000` | -0.1127 | `0.1023 -> 0.0000` | `15.8% -> 0.0%` |

> ¹ `ifsite` survives `R3` strictly via its SE(3)-equivariant virtual `N`/`C` reconstruction (`NOTE-IFSITE-001`); unmodified ESM-IF1 with `NaN` backbone coordinates collapses to a constant score (`std = 0.0`).

> **Decisive `Tier R3` Takeaway:** Every single high-performing ML/DL baseline (`deepallo`, `grasp`, `fpocket_drug_score`, `p2rank`, `pesto`, `allopred`) depends on heavy-atom surfaces or Voronoi alpha spheres and collapses `100.0%` (`0/19`) on Cα-only `Tier R3` structures. Among all `5` `R3`-compatible ML/DL models, the highest `R3 PR-AUC` (`cryptobench` `0.0905`, which is inflated by 3 leaked targets; `0.0618` clean) and highest `R3 AUROC` (`cryptobench` `0.5994`) are **both strictly beaten by pure-classical, zero-ML Cα physics**: **`essa_track_a`** (`R3 PR-AUC = 0.1044`) and **`sbsmma`** (`R3 AUROC = 0.6717`).

---

## 6. Unified Stage 1 Ceiling Synthesis & Strategic Implications for Stage 2 Quantum Design

### 6.1 Complete Stage 1 Ceiling Table (`40` Certified Solvers: `29` Classical + `11` ML/DL)

| Stage 1 Paradigm | Track | Best Solver | `uses_external_ml` | Full `tier1_dev` (`PR-AUC` / `AUROC`) | Zero-Leakage (`N_clean`, `PR-AUC` / `AUROC`) | `Top-5 (JI>=0.25)` | `Tier R3` Cα-Only (`PR-AUC` / `AUROC`) |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: |
| **Classical Fixed-Graph** | **A** | `essa_track_a` | `False` | `0.1074` / `0.5949` | `19/19`: `0.1074` / `0.5949` | `0.0%` | **`0.1044`** / `0.6077` |
| **Classical Cavity / Geo.** | **B-Physics** | `pykvfinder` | `False` | `0.1304` / `0.6104` | `19/19`: `0.1304` / `0.6104` | `21.1%` | `0.0000` *(100% fail)* |
| **Classical Elastic (`#1 AUROC`)** | **B-Physics** | `sbsmma` | `False` | `0.0791` / `0.6717` | `19/19`: `0.0791` / `0.6717` | `0.0%` | `0.0791` / **`0.6717`** |
| **ML/DL Core (`#1 PR-AUC`)** | **B-ML** | `grasp` (`M2`) | `True` | `0.2064` / `0.6948` | `9/19`: `0.2560` / `0.6813` | `15.8%` | `0.0000` *(100% fail)* |
| **ML/DL Strictly Zero-Leakage** | **B-ML** | `pocketminer` (`M2`) | `True` | `0.0861` / `0.5924` | `19/19`: `0.0861` / `0.5924` | `5.3%` | `0.0823` / `0.5914` |
| **ML/DL Secondary (ASD-Trained)** | **B-ML** | `deepallo` (`M3`) | `True` | **`0.2763`** / **`0.7113`** | `6/19`: `0.2556` / **`0.7964`** | **`42.1%`** | `0.0000` *(100% fail)* |

### 6.2 Strategic Implications for Stage 2 Quantum Algorithm Design

1. **The True Unbiased Bar Is Physical, Not Supervised Memorization:** Once training-corpus leakage is audited, **`0 / 11`** ML/DL models achieve `SUPERIOR` against pure-classical `pykvfinder` (`0.1304`), and strictly zero-leakage ML models (`pocketminer` `0.0861`, `bindembed21` `0.0836`) fall below fixed-graph classical `essa_track_a` (`0.1074`). Stage 2 quantum propagation (`H_chem`, CTQW / ENAQT-Thermo) on Track A therefore targets a clean, physically meaningful frontier: surpassing `essa_track_a` (`0.1074 / 0.5949`) and achieving non-zero `Top-5 (JI >= 0.25)` pocket localization on the identical `GraphBundle(beta = 0.5)`.
2. **Coarse-Grained `Tier R3` Cryo-EM Advantage:** Every ML/DL model that beats `pykvfinder` or `essa_track_a` (`deepallo`, `grasp`, `fpocket_drug_score`) collapses `100%` without heavy-atom coordinates. Because residue-level quantum Hamiltonians ($H_{\text{chem}} = L_w + \alpha V_{\text{chem}}$) operate natively on Cα graphs (`Tier R3` failure = `0%`), a coherent quantum propagator that outperforms `essa_track_a` (`0.1044`) and `sbsmma` (`0.6717 AUROC`) immediately dominates *every* existing classical and ML/DL baseline in the low-resolution cryo-EM regime (`5TBY`).
3. **Orthogonality for Stage 6 Hybrid Fusion:** Static geometric ML (`grasp`, `fpocket_drug_score`) excels on preformed clefts and oligomeric interfaces (`grasp` `0.3583` oligomeric vs `0.0960` monomeric) while lacking any mechanistic orthosteric-to-allosteric signal. Combining non-monotonic Stage 2–3 quantum allosteric coupling with uncontaminated geometric or zero-leakage priors in Stage 6 directly targets the monomeric (`n = 11`) and `N_clean` gaps where both classical cavity finders and general ML models stall.
