# Classical Physics, Graph Theory & Geometry Baselines — Certified Benchmark Report (`evalpipe Protocol v3.1`)

> **Status:** `CERTIFIED_V3.1_LOCKED` (`HARNESS_VERSION = 0.2.0` | `evalpipe Protocol v3.1` | Independent Red-Team `0 CRITICAL / 0 HIGH / 0 MODERATE` | `29 / 29` Solvers `SE(3) + Permutation` Invariant | `29 / 29` Zero-ML Pure Physics/Geometry `uses_external_ml = False`)  
> **Scope & Provenance:** Complete unified benchmark of **17 peer-reviewed classical papers** (**29 solvers**: `7` standard + `4` detrended Track A, `2` Track A sanity controls, and `14` standard + `2` detrended Track B-Physics) spanning 5 semantic physics modules (`graph_diffusion`, `elastic_networks`, `percolation_rigidity`, `cavity_geometry`, `conformational_modes`). Evaluated strictly on `tier1_dev` (`n = 19`: `14` non-cryptic/preformed, `5` cryptic; `8` oligomeric dimers, `11` monomeric; `N_eff = 16` FBPase-collapsed; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `verify_invariance = True`; `0` access to holdout tiers `tier2a`, `tier2b`, `tier3`).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` SHA-256 `cd9ecc7c4af0710871b8996f871026f1cfb4d008ff2726077177e6d5ac24c48b` | Compact Verified Results: [classical_tier1_summary.json](../results/classical_tier1_summary.json), [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json), [classical_tier1_ablations.json](../results/classical_tier1_ablations.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).  
> **Raw Per-Solver Runs (local, gitignored):** `outputs/benchmarks/classical/` (`34` full `evalpipe` JSONs).

---

## Executive Summary

This living report consolidates the systematic literature selection, independent forensic fidelity audit, `evalpipe Protocol v3.1` certification, and full `tier1_dev` benchmark of **17 pure-classical papers (29 zero-ML solvers)**:

1. **Certified Neutral Evaluation Harness (`0 CRITICAL / 0 HIGH / 0 MODERATE`):** Independent adversarial red-teaming certified all 7 Protocol v3.1 upgrades (`F-H1` through `F-H8`, `HARNESS_VERSION = 0.2.0`). Dense `N(0,1)` `Top-5 Hit Rate (JI >= 0.25)` dropped from `75.09%` (`JI > 0`) to **`0.70%` (`2/285`)**, heavy-zero tie-AP permutation drift is **`0.0`**, Track B/sanity `N1/N2` echo is eliminated (`evaluated = False`), `GraphBundle(beta = 0.5)` backbone-to-noncovalent median weight ratio is balanced at **`1.49x–1.87x`**, Control 2A contiguous-patch permutation null restores nominal FPR (**`2.81%`** on 80%-zero localized pockets, **`4.91%`** on dense noise), and `N_eff = 16` FBPase cluster-collapsed sensitivity is verified to `<= 1.39e-17`.
2. **100% Day-1 Adversarial Fidelity, Invariance & Zero-ML Purity:** All **6 CRITICAL** and **5 MAJOR** baseline defects uncovered during independent code-vs-paper auditing were fixed and verified on non-holdout canonical reference proteins (`6GOD`, `2HBQ`, `1BE9`, `1BTL`, `3CHY`). All **29 / 29** solvers pass `SE(3) + Permutation` invariance (`26 / 29` at exact `0.00e+00`, worst `8.1e-11` on `sbsmma`), and **29 / 29** enforce `uses_external_ml = False` (replacing FPocket's supervised NRDLD `HEADER 1 Drug Score` with Le Guilloux 2009 geometric `HEADER 0 Pocket Score`).
3. **Locked Track A Classical Ceiling (`0 / 11` `SUPERIOR`, `0.0%` `Top-5 JI >= 0.25`):** On the canonical `GraphBundle(beta = 0.5)`, unconditioned **`essa_track_a`** leads Track A at **`PR-AUC = 0.1074`**, **`AUROC = 0.5949`** (`OLS β₀ = +0.0608`, `p_Holm = 0.0258`, `r_rb = +0.579`; passing all 7 criteria of `pr_auc_gate`, blocked by `auroc_gate` BCa LCL `-0.0059` and `prevalence_ols p = 0.0977`). Restoring Amor & Barahona (2016) native conditional QR in `bond_to_bond_track_a` lifted its performance from `0.0281 / 0.2816` to **`0.0541 / 0.5072`**. Still, **`0 / 11`** Track A classical baselines achieve `SUPERIOR` against `random_noise` (`0.0466 / 0.5036`) or `naive_proximity` (`0.0361 / 0.3593`), and **`0 / 11`** achieve any `Top-5 Hit (JI >= 0.25)` (`0.0%`).
4. **Certified Pure-Physics Track B Ceiling (`16` Solvers, `0 / 15` `SUPERIOR` vs `fpocket`):** Stripping ML `Drug Score` establishes the uncontaminated classical-physics hierarchy on `tier1_dev`:
   - **#1 PR-AUC & #1 Top-5 (`JI >= 0.25`):** **`pykvfinder`** (`PR-AUC = 0.1304`, `AUROC = 0.6104`, `Top-5 = 21.1%`, `max-JI@5 = 0.1177`, `N_eff = 16: 0.1420 / 0.6327`, Cryptic `0.2336 / 0.7706`).
   - **#2 PR-AUC, #2 AUROC & #1 `max-JI@5`:** **`autosite`** (`uses_force_field = True`, AutoGrid4 affinity grids: `PR-AUC = 0.1107`, `AUROC = 0.6485`, `max-JI@5 = 0.1206`, `Top-5 = 15.8%`, `N_eff = 16: 0.1186 / 0.6607`).
   - **#3 PR-AUC (Track B Reference):** **`fpocket`** (pure geometric `Pocket Score`: `PR-AUC = 0.1106`, `AUROC = 0.6090`, `Top-5 = 15.8%`, `N_eff = 16: 0.1255 / 0.6434`).
   - **#1 AUROC Across All 29 Solvers:** **`sbsmma`** (`25 Å` Hinsen Hessian + `11 Å` local potential + signed `+delta_h`: **`AUROC = 0.6717`**, `N_eff = 16: 0.6868`, `PR-AUC = 0.0791`).
   - **#1 Median PR-AUC & #1 Monomeric PR-AUC (True All-Atom Flexing):** **`covib_allatom_zigzag_fpocket`** (OpenMM `amber14-all` + `OBC2` GB all-atom Lanczos HVP + 100 ZIG-ZAG conformers + geometric FPocket `Pocket Score`) completes **`19/19`** targets (`PR-AUC = 0.0938`, **median `0.0742`**, **monomeric `0.0909`**, `AUROC = 0.6132`, `max-JI@5 = 0.1184`, `Top-5 = 5.3%`, `0.0` invariance drift).
5. **100% `Tier R3` Collapse of All-Atom Track B Leaders:** Under synthetic `R1 -> R3` Cα-only degradation, all **6** all-atom cavity/rigidity/frustration leaders (`pykvfinder`, `autosite`, `fpocket`, `ghecom`, `proflex_rigidity`, `frustratometer_awsem`) fail `100.0%` (`PR-AUC = 0.0000`), whereas graph-native **`essa_track_a`** (`0.1044 / 0.6077`) and Cα-native **`sbsmma`** (`0.0791 / 0.6717`) retain full signal at `0.0%` failure.

---

## 1. Selection Criteria, Fairness Rules & 17-Paper Catalog

### 1.1 Systematic Literature Screening & Locked Fairness Rules

Across two systematic PRISMA screening passes (`2,128` deduplicated records for core classical pillars + `2,421` deduplicated records for Track B-Physics expansion; `73` distinct methods live-audited via OpenAlex, GitHub, Bitbucket, PyPI, CRAN, and PDBj), every admitted baseline satisfied all **8 locked pure-classical fairness rules**:

| Code | Locked Classical Baseline Fairness Rule | Protocol Grounding |
| :--- | :--- | :--- |
| **`EXCL-ML`** | **Zero ML/DL or Supervised Scoring:** Pure classical physics, graph theory, or geometry ONLY (`uses_external_ml = False`). Supervised models (`PocketMiner`, `PASSer`, `P2Rank`, `DeepAllo`, `AlloSitePro`, `CryptoSite`, `GeoAudit`) are deferred to future ML/DL benchmarks. | `src/evalpipe/contract.py` |
| **`EXCL-MD`** | **Zero Molecular Dynamics:** No MD trajectories, mixed-solvent MD, or enhanced sampling (`AlloHubMat`, `CrypToth`, `POVME`, `MDpocket`, `CAVER 3.0` excluded). | Challenge Statement §4 |
| **`EXCL-HOLO`** | **Single Static Apo PDB Only:** Zero two-endpoint (`apo + holo`) or ligand-bound inputs (`Two-State ANM` excluded). Every solver receives the identical ligand-stripped `CleanedStructure`. | Protocol v3.1 §1.2, §3 |
| **`EXCL-MSA`** | **Zero External MSA / Evolutionary Databases:** No sequence alignments, PSSMs, or conservation scores (`SCA`, `PARS`, `LIGSITEcsc`, `DEPTH` excluded). | Protocol v3.1 §3 |
| **`EXCL-WEBSERVER`** | **Local Batch Automation Required:** Must execute reproducibly in local batch over all `49` locked targets (`AlloSigMA`, `FTMap`, `FTSite`, `CASTp 3.0`, `CavityPlus`, `DoGSite` excluded). | Protocol v3.1 §2, §4 |
| **`EXCL-DEAD-CODE`** | **Verified Live Code or Closed-Form Formulation:** Requires HTTP `200` open-source repo/package or exact closed-form analytical equations (`MCPath`, `SPACER`, `THEMATICS`, `SiteHound`, `NAPS` excluded). | Reproducibility invariant |
| **`EXCL-LOW-CITE`** | **Two-Tier Venue & Citation Gate:** `ESTABLISHED_CLASSIC` (`<= 2023`) requires top peer-reviewed journal AND (`>= 50` live citations OR `>= 15` cites/yr); `FRONTIER_2024_2026` (`>= 2024`) exempt from cumulative cites and must not be retracted (`AlloPath 2026`, `10.1016/j.ijbiomac.2026.151961` caught as **RETRACTED**). | Scientific integrity gate |
| **`EXCL-REDUNDANT`** | **Orthogonal Physical Coverage:** Non-redundant representation spanning 5 physical families (graph diffusion, elastic networks, percolation/rigidity, cavity geometry, conformational modes). | Protocol v3.1 Occam's Razor |

### 1.2 Complete 17-Paper Classical Physics Catalog

| # | Method (Author, Year) | Venue & DOI | Live Cites *(OpenAlex)* | Physics Module (`src/allostery/classical/`) | Track(s) | Seeded? | Force Field? | Code / Package Provenance & License |
| :-: | :--- | :--- | :-: | :--- | :-: | :-: | :-: | :--- |
| **1** | **STT / Kirchhoff** (Ciftci & Erman 2026) | *Phys. Biol.* — `10.1088/1478-3975/ae9e79` | `3` *(Frontier)* | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes / No | No | Closed-form $L_w^+$ verified vs `fatmasenguler/Spanning-Tree_Thermostatics_of_Allostery` (CC-BY-4.0 badge) |
| **2** | **GNM-Markov Hitting & Commute** (Chennubhotla & Bahar 2007) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0030172` | `219` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes | No | Exact closed-form $H_{ij}/C_{ij}$ verified vs `ProDy` (MIT) |
| **3** | **Bond-to-Bond / BagPype** (Amor & Barahona 2016) | *Nat. Commun.* — `10.1038/ncomms12477` | `113` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A & B** | Yes | No | Closed-form HiGHS LP QR (Track A) + `FlorianSong/BagPype 1.0` (GPL-3.0) |
| **4** | **RIN Betweenness Centrality** (del Sol et al. 2006) | *Mol. Syst. Biol.* — `10.1038/msb4100063` | `370` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | No | No | Exact closed-form Brandes shortest-path BC (`NetworkX` / `SciPy`) |
| **5** | **ENM-PRS / DFI** (Atilgan 2009; Gerek & Ozkan 2011) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0050544` / `10.1371/journal.pcbi.1002154` | `247` / `205` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | Yes | No | Exact linear-response PRS (`ProDy 2.4.1`, MIT) |
| **6** | **ESSA** (Kaynak, Bahar & Doruker 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | `69` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | No | No | First-order strain on `GraphBundle` (Track A) + `prody.ESSA 2.4.1` (MIT) |
| **7** | **SBSMMA** (Guarnera & Berezovsky 2016) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1004678` | `151` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | No | Closed-form Python 3 NumPy/SciPy (`25 Å` Hinsen Hessian + `11 Å` local potential) verified vs `eguarnera/AlloLab` |
| **8** | **EnCoM / NRGTEN** (Frappier & Najmanovich 2014; Mailhot 2021) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1003569`; *Bioinformatics* — `10.1093/bioinformatics/btab189` | `121` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | No | `gregorpatof/nrgten_package` (`nrgten 1.2.9` + `pyvcon 1.0.2`, MIT) |
| **9** | **Bio3D NMA + CNA** (Grant 2006; Skjærven et al. 2014) | *BMC Bioinformatics* — `10.1186/s12859-014-0399-6` | `436` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | No | CRAN `bio3d 2.4.5` + `igraph 2.3.4` (`R 4.5.3`, GPL-2.0+) |
| **10** | **Ohm** (Wang et al. 2020) | *Nat. Commun.* — `10.1038/s41467-020-17618-2` | `212` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | Yes | No | Bitbucket `dokhlab/ohm` C++20 binary (GPL-3.0) |
| **11** | **Frustratometer / AWSEM** (Ferreiro 2007; Parra 2016; ParraLab 2026) | *PNAS* — `10.1073/pnas.0709915104`; *NAR* — `10.1093/nar/gkw304` | `393` / `276` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | **Yes** (`AWSEM`) | `ParraLab-ESBG/pytorch-frustratometer 0.1.0` (CC-BY-4.0, pure physics tensorized AWSEM) |
| **12** | **FIRST / ProFlex** (Jacobs et al. 2001) | *Proteins* — `10.1002/prot.1081` | `794` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | No | `psa-lab/ProFlex 5.2` Fortran/C++ pebble game (GPL-2.0 academic) + `reduce -NOFLIP` |
| **13** | **FPocket** (Le Guilloux et al. 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | `1,917` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | No | `Discngine/fpocket 4.2.3` (MIT; strictly `HEADER 0 Pocket Score`) |
| **14** | **GHECOM** (Kawabata 2010) | *Proteins* — `10.1002/prot.22639` | `247` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | No | PDBj `ghecom` pure C multiscale morphology (`20260408`, LGPL-3.0) |
| **15** | **pyKVFinder** (Guerra et al. 2021) | *BMC Bioinformatics* — `10.1186/s12859-021-04519-4` | `83` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | No | `LBC-LNBio/pyKVFinder 0.9.7` dual-probe SES grid (GPL-3.0-or-later) |
| **16** | **AutoSite / AutoGrid4** (Ravindranath & Sanner 2016) | *Bioinformatics* — `10.1093/bioinformatics/btw367` | `133` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | **Yes** (`AD4`) | `sannerlab` `ADFRsuite 1.0` / `AutoGrid 4.2.7` (`C/OA/HD` affinity grids, LGPL-2.1 / GPL-2.0+) |
| **17** | **COVIB** (Szalai et al. 2026) | *bioRxiv* — `10.64898/2026.10.07.757394` | `0` *(Frontier)* | [conformational_modes.py](../../src/allostery/classical/conformational_modes.py) | **B** | No | **Yes** (`ff14SB`) | OpenMM `8.6.1` (`amber14-all` + `OBC2` GB) all-atom Lanczos HVP + 100 ZIG-ZAG conformers + MIT `fpocket 4.2.3` (`HEADER 0 Pocket Score`) |

---

## 2. `evalpipe` Protocol v3.1 Certification & Day-1 Adversarial Fidelity Proof

### 2.1 `evalpipe Protocol v3.1` Neutrality Certification (`HARNESS_VERSION = 0.2.0`)

An independent read-only adversarial red-team verified all 7 Protocol v3.1 upgrades in `src/evalpipe/` (verdict **`GATE1_PASS`**, **`0 CRITICAL / 0 HIGH / 0 MODERATE`** findings):

| Upgrade ID | Target Modules | Protocol v3.1 Engineering Fix | Independent Red-Team Quantitative Proof | Status |
| :---: | :--- | :--- | :--- | :---: |
| **`F-H1`** | [metrics.py](../../src/evalpipe/metrics.py), [projection.py](../../src/evalpipe/projection.py), [runner.py](../../src/evalpipe/runner.py), [compare.py](../../src/evalpipe/compare.py) | Promoted `JI >= 0.25` as primary `top1/3/5_hit` (co-reporting `JI > 0` as `any_overlap`). Capped `k_cand = min(compute_k_cand(n_surf), n_positive)` and computed `sigma_surf` over strictly positive scores when `min >= 0` and `frac_zero >= 0.50` (eliminating Chain-A zero-tie bias). | Dense `N(0,1)` across `285` trials (`15 x 19` targets): `Top-5 (JI >= 0.25)` = **`0.70%` (`2/285`)** vs `75.09%` legacy `any_overlap`. Sparse-zero true pockets: **`100.0%`** Top-1/Top-5 (`mean max-JI = 0.7098`). Across all `8` dimers: `0` all-zero sites, `0` Chain-A leakage, `0/320` chain mismatches. | **PASS** |
| **`F-H2`** | [runner.py](../../src/evalpipe/runner.py) | Gated graph-rewiring nulls `N1` (`Maslov-Sneppen`) and `N2` (`distance_shell_shuffle`) on `(not uses_custom_graph) and (paradigm != "sanity_control")`; otherwise emits `evaluated = False`, `not_applicable_reason = "ignores canonical GraphBundle"`. | Track B (`uses_custom_graph=True`) and `sanity_control` emit `evaluated = False` for `N1`/`N2`; `naive_proximity` evaluates `N4 = True`; Track A evaluates `N1`/`N2 = True`. | **PASS** |
| **`F-H3`** | [hygiene.py](../../src/evalpipe/hygiene.py), [runner.py](../../src/evalpipe/runner.py), [cli.py](../../src/evalpipe/cli.py), [contract.py](../../src/evalpipe/contract.py) | Removed Tier R1 `-0.5` baseline double-count on covalent backbone edges, harmonized `eps_bb = -1.5` across R1/R2/R3, and harmonized default `beta = 0.5` across all modules and CLI entrypoints. | Backbone-to-noncovalent median weight ratio **`1.49x–1.87x`** across all `19/19` `tier1_dev` targets (down from `23.3x`); dimer inter-chain weight share `1.66%–4.03%` of total (`2.07%–4.99%` of non-covalent). | **PASS** |
| **`F-H4`** | [controls.py](../../src/evalpipe/controls.py), [runner.py](../../src/evalpipe/runner.py), [compare.py](../../src/evalpipe/compare.py) | Added permutation-invariant contiguous BFS surface-patch empirical permutation null (`patch_z_score`, `p_empirical_contiguous_patch`) to Control 2A; added formal family-cluster-collapsed (`N_eff = 16`, collapsing 4 `FBPase_class1` homologs) summaries. | Contiguous-patch null FPR across `285` trials: **`2.81%`** on localized 80%-zero random pockets (down from `24.56%` legacy residue-level) and **`4.91%`** on dense `N(0,1)` noise (`0.0` permutation drift). `N_eff = 16` max error vs exact manual: **`0.0`** (`runner.py`) and **`1.39e-17`** (`compare.py`). | **PASS** |
| **`F-H5`** | [metrics.py](../../src/evalpipe/metrics.py) | Upgraded `compute_pr_auc` to exact closed-form tie-averaged (expected-tie) Average Precision. | Exact `n = 8` enumeration error **`1.11e-16`**; **`0.0`** permutation drift across `PR-AUC`, `AUROC`, `EF@5%/10%`, and `projection.py`; max MC bias vs random-tie AP = **`3.24e-4`**. | **PASS** |
| **`F-H6`** | [runner.py](../../src/evalpipe/runner.py) | Aligned `pi_p`, `n_distal_eligible`, and `n_allosteric_distal` with `distal_mask_arr` (exact scored PR-AUC/AUROC denominator), logging `n_surface_eligible` separately in `covariates`. | **`0 / 19`** mismatches across `tier1_dev`; max `pi_p` error = **`0.0`**. | **PASS** |
| **`F-H8`** | [hygiene.py](../../src/evalpipe/hygiene.py), [_shared.py](../../src/allostery/classical/_shared.py) | Remapped `MSE -> MET` atom name `'SE' -> 'SD'` alongside element `'SE' -> 'S'` in both `evalpipe` hygiene and classical PDB serialization. | `2R98` (`4/4` MET) and `2GQ1` (`6/6` MET) have atom `'SD'` and element `'S'` with **`0` `'SE'` atoms remaining**. | **PASS** |

### 2.2 Day-1 Adversarial Fidelity Proof (All 17 Papers / 29 Solvers)

Every classical solver was verified against non-holdout Layer B canonical reference proteins (`6GOD`, `2HBQ`, `1BE9`, `1BTL`, `3CHY`) and `SE(3) + Permutation` invariance (`<= 1e-6`), with deterministic PCA-frame serialization (`canonicalize_se3_structure` in [_shared.py](../../src/allostery/classical/_shared.py)) eliminating coordinate quantization drift in external tools.

#### Before-vs-After Impact of Remediating All 6 CRITICAL & 5 MAJOR Defects (Papers #1–#12)

| # | Paper / Baseline | Audit Severity | Key Code-vs-Paper Fix Applied | Layer B Reference Proof | `tier1_dev` Before (`v0.1`) -> After (`v3.1`) (`PR-AUC` / `AUROC`) | SE(3)+Perm Drift (`v3.1`) |
| :-: | :--- | :-: | :--- | :--- | :--- | :-: |
| **1** | **Bond-to-Bond** (Amor & Barahona 2016) | `CRITICAL` | Weak-bond-only summed propensity (`Π_R = Σ Π_b`) + HiGHS LP conditional QR `p_R` (Eq. 13–14); BagPype solves sparse atomistic `L_w^+` *before* residue aggregation + `canonicalize_se3_structure` + `SE->SD`. | `2HBQ` `E390` rank **`#1`** (Track A QR, AUROC `0.5953`, `ρ_dist=+0.0403`) & **`#8`** (BagPype QR, AUROC `0.5390`); `2R98`/`2GQ1` MSE `2/2` pass. | Track A: `0.0281 / 0.2816` -> **`0.0541 / 0.5072`**; BagPype: `0.0256 / 0.3076` (`2/19` fail) -> **`0.0526 / 0.5068`** (`0/19` fail) | `0.00e+00` *(was `6.71e-2`)* |
| **2** | **STT / Kirchhoff** (Ciftci & Erman 2026) | `CRITICAL` | Retained seeded `stt_kirchhoff` + `_detrended` and added unconditioned 1-body compliance `stt_kirchhoff_compliance` (`L^+_ii`, zero orthosteric-distance leakage). | `6GOD` `stt_kirchhoff_compliance` AUROC **`0.6571`** vs seeded `0.3142`; Foster's theorem `Σ w_e R_e = 171.000000`. | Seeded: `0.0338 / 0.3616` -> `0.0333 / 0.3669`; Detrended: `0.0540 / 0.5458` -> `0.0535 / 0.5277`; **New `compliance`**: **`0.0537 / 0.5353`** | `0.00e+00` (`8.9e-16` det.) |
| **3** | **GNM-Markov** (Chennubhotla & Bahar 2007) | `MAJOR` | Exact `H(i,j)`/`C(i,j)` verified (`<= 6.11e-16` vs ProDy); re-evaluated on balanced `GraphBundle(beta=0.5)` with `gnm_markov_detrended` as primary Track A Markov baseline. | `6GOD` AUROC `0.3275` (raw) / `0.2778` (detrended); exact Laplacian identity verified. | Raw: `0.0396 / 0.4024` -> `0.0393 / 0.3985`; Detrended: `0.0558 / 0.5623` -> `0.0528 / 0.5327` | `1.3e-18` (`1.1e-18` det.) |
| **4** | **ENM-PRS / DFI** (Atilgan 2009; Gerek 2011) | `CRITICAL` | Flipped `source_is_row=False` (`prs_mat[j, ortho] = P[j, ortho]/P[j, j]`) so effectors modulating the orthosteric site are scored instead of unnormalized floppy sensors. | `1BE9` (PDZ3) `enm_prs_anm` AUROC **`0.2414 -> 0.8138` (`+0.5724`)**; `enm_prs_track_a` `0.5246`. | Track A det.: `0.0457 / 0.4805` -> **`0.0538 / 0.5218`**; ANM det.: `0.0389 / 0.4477` -> **`0.0468 / 0.5180`** | `0.00e+00` (A) / `2.6e-10` (ANM) |
| **5** | **ESSA** (Kaynak et al. 2020) | `MAJOR` | Set `ESSAProDySolver` `r3_native=False` with clean `ResolutionTier.R3` fallback to `ESSATrackASolver` (`0%` R3 crash rate); re-evaluated `essa_track_a` on `beta=0.5`. | `1BTL` `essa_prody` AUROC **`0.6117`**, `essa_track_a` `0.4948` (`ρ = 0.6327`); `6TJJ` R3 fallback diff = `0.0`. | Track A: `0.0745 / 0.5567` -> **`0.1074 / 0.5949`**; ProDy: `0.0963 / 0.6147` (`100%` R3 fail -> **`0%`** R3 fail) | `0.00e+00` |
| **6** | **SBSMMA** (Guarnera & Berezovsky 2016) | `CRITICAL` | Separated `25.0 Å` Hinsen (2000) Hessian from `11.0 Å` local allosteric potential `ε_{m,i}`, added `0.5*kT`, and returned **signed** `+delta_h` (removing destructive `np.abs`). | `1BTL` AUROC **`0.3461 -> 0.6034` (`+0.2573`)**. | `0.0671 / 0.5284` -> **`0.0791 / 0.6717`** (`+0.0120 / +0.1433`, **#1 AUROC** across all 29 solvers!) | `8.1e-11` |
| **7** | **RIN Betweenness** (del Sol et al. 2006) | `MAJOR` | Retained fixed-graph Track A parity baseline on balanced `GraphBundle(beta=0.5)` with explicit documentation vs unweighted `5 Å` `ΔL_k`. | `6GOD` AUROC `0.4725`; `0.0` SE(3)+perm drift. | `0.0526 / 0.5021` -> `0.0515 / 0.4978` | `0.00e+00` |
| **8** | **Ohm** (Wang et al. 2020) | `CRITICAL` | Deleted destructive `_zero_backbone_contacts_in_ohm_mat` (which wiped `54.3%` of contacts); set official `alpha = 4.5` (`alpha_eff = 0.50`); passed `-mdist apo.mdist` to zero unreached `1.0`-tie floods. | `3CHY` CheY `D57` rank `#97 -> #14/107` (AUROC **`0.8774`**); `2HBQ` AUROC `0.4526 -> 0.7553` (`ohm_detrended` **`0.8452`**). | Raw: `0.0426 / 0.5393` (`1.0`-tie artifact) -> `0.0309 / 0.3519` (true ACI); Detrended: `Δ=0.0000` -> **`0.0379 / 0.4574`** (`ΔAUROC = +0.1055`, `p_Holm = 2.67e-4`) | `0.00e+00` |
| **9** | **COVIB** (Szalai et al. 2026) | `CRITICAL` | Replaced Cα-ANM proxy & ML Drug Score with **true OpenMM (`amber14-all` + `OBC2` GB) all-atom matrix-free Lanczos HVP** (`M=150` -> top 20 collective) + **100 ZIG-ZAG conformers** + pure geometric MIT FPocket `HEADER 0 Pocket Score` (`uses_external_ml=False`). | `1BTL` cryptic pocket AUROC jumps **`0.4266` (apo) -> `0.6000` (`+0.1734`)** in `132.46 s`. | `0.2030 / 0.7202` *(v0.1 ML Drug Score + Cα-ANM)* -> **`0.0938 / 0.6132`** *(v3.1 pure-physics OpenMM Lanczos + ZIG-ZAG + geometric Pocket Score; `19/19` ok)* | `0.00e+00` |
| **10** | **Frustratometer** (Ferreiro 2007; Parra 2016) | `MAJOR` | Switched to official `*_configurational_5adens` (`nHighlyFrst` within `5 Å` sphere, `icode`-safe parser) while retaining `*_configurational` pairwise matrix. | `1BTL` cryptic AUROC `0.4806`; `4E43` AUROC `0.4883`; `0.0` drift. | `0.0446 / 0.4609` -> `0.0403 / 0.4335` | `0.00e+00` |
| **11** | **FPocket** (Le Guilloux 2009) | `MAJOR` | Switched default from ML `HEADER 1 Drug Score` (Schmidtke 2010) to pure geometric Le Guilloux (2009) **`HEADER 0 Pocket Score`** (`uses_external_ml = False`). | `1BTL` static apo cryptic AUROC `0.4266`; `0.0` drift. | `0.1444 / 0.6448` *(ML Drug Score)* -> **`0.1106 / 0.6090`** *(pure geometric Pocket Score)* | `0.00e+00` |
| **12** | **GHECOM** (Kawabata 2010) | `VERIFIED` | Preserved verified faithful `-M M` multiscale mode, Col 8 `pocketness`. | `1BTL` cryptic AUROC **`0.7841`**; `2HBQ` `0.5185`. | `0.0727 / 0.5841` -> **`0.0721 / 0.5841`** | `0.00e+00` |

#### Layer B Reference Verification of Track B-Physics Expansion Solvers (Papers #13–#17)

| # | Paper / Baseline | Solver Name | Physics Module | Layer B Proof (`1BTL` / `2HBQ` AUROC) | `R3` Behavior | SE(3)+Perm Drift |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: |
| **13** | **EnCoM / NRGTEN** (Frappier 2014; Mailhot 2021) | `encom_nrgten` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | `1BTL: 0.5157` / `2HBQ: 0.3588` | Fallback (`nrgten.anm.ANM`) | `0.00e+00` |
| **14** | **pyKVFinder** (Guerra et al. 2021) | `pykvfinder` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | `1BTL: 0.5739` / `2HBQ: 0.3275` | Incompatible (`RuntimeError`) | `0.00e+00` |
| **15** | **AutoSite / AutoGrid4** (Ravindranath & Sanner 2016) | `autosite` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | `1BTL: 0.3677` / `2HBQ: 0.6137` | Incompatible (`RuntimeError`) | `0.00e+00` |
| **16** | **FIRST / ProFlex** (Jacobs et al. 2001) | `proflex_rigidity` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | `1BTL: 0.4720` / `2HBQ: 0.4608` | Incompatible (`RuntimeError`) | `0.00e+00` |
| **17** | **Bio3D NMA + CNA** (Grant 2006; Skjærven 2014) | `bio3d_nma_cna` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | `1BTL: 0.5512` / `2HBQ: 0.3343` | Native (`r3_native = True`) | `0.00e+00` |

---

## 3. Certified `tier1_dev` Leaderboards (`n = 19`, `beta = 0.5`, `--mode full`)

All numbers below match [classical_tier1_summary.json](../results/classical_tier1_summary.json) and [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json) verbatim.

### 3.1 Track A Leaderboard (`7` Standard + `4` Detrended + `2` Controls)

All 13 Track A solvers consume the identical canonical `GraphBundle(beta = 0.5)` (`0 / 19` failures across all 13 solvers; `uses_custom_graph = False`, `uses_external_ml = False`).

| Rank | Solver (`Track A`) | Module | Seeded? | `PR-AUC` *(Med.)* | `AUROC` | `OLS β₀` vs `random_noise` *(p)* | `max-JI@5` | `Top-5 (JI>=0.25 / >=0.10 / >0)` | `N_eff=16` (`PR-AUC` / `AUROC`) | Gate Verdict vs `random_noise` |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`essa_track_a`** | `elastic_networks` | No | **0.1074** *(0.0665)* | **0.5949** | **+0.0608** *(0.0977)* | **0.0705** | `0.0% / 31.6% / 68.4%` | **0.1146 / 0.5763** | `NOT_SUPERIOR` *(PR gate PASS)* |
| **2** | **`bond_to_bond_track_a`** | `graph_diffusion` | Yes | 0.0541 *(0.0378)* | 0.5072 | +0.0076 *(0.4382)* | 0.0537 | `0.0% / 15.8% / 68.4%` | 0.0573 / 0.5030 | `NOT_SUPERIOR` |
| **3** | **`enm_prs_track_a_detrended`** | `elastic_networks` | Yes | 0.0538 *(0.0461)* | 0.5218 | +0.0072 *(0.2789)* | 0.0588 | `0.0% / 26.3% / 63.2%` | 0.0564 / 0.5230 | `NOT_SUPERIOR` |
| **4** | **`stt_kirchhoff_compliance`** | `graph_diffusion` | No | 0.0537 *(0.0480)* | 0.5353 | +0.0072 *(0.1800)* | 0.0441 | `0.0% / 10.5% / 52.6%` | 0.0525 / 0.5080 | `NOT_SUPERIOR` |
| **5** | **`stt_kirchhoff_detrended`** | `graph_diffusion` | Yes | 0.0535 *(0.0325)* | 0.5277 | +0.0069 *(0.4912)* | 0.0494 | `0.0% / 21.1% / 68.4%` | 0.0573 / 0.5374 | `NOT_SUPERIOR` |
| **6** | **`gnm_markov_detrended`** | `graph_diffusion` | Yes | 0.0528 *(0.0345)* | 0.5327 | +0.0062 *(0.5405)* | 0.0480 | `0.0% / 15.8% / 52.6%` | 0.0569 / **0.5467** | `NOT_SUPERIOR` |
| **7** | **`rin_betweenness`** | `graph_diffusion` | No | 0.0515 *(0.0443)* | 0.4978 | +0.0049 *(0.4728)* | 0.0500 | `0.0% / 15.8% / 63.2%` | 0.0559 / 0.5225 | `NOT_SUPERIOR` |
| — | *`random_noise` (Control)* | `sanity_control` | No | *0.0466 (0.0392)* | *0.5036* | *0.0000 (ref)* | *0.0705* | *`0.0% / 21.1% / 89.5%`* | *0.0474 / 0.5010* | *Baseline* |
| **8** | `bond_to_bond_track_a_detrended` | `graph_diffusion` | Yes | 0.0428 *(0.0347)* | 0.5243 | -0.0038 *(0.4127)* | 0.0118 | `0.0% / 5.3% / 21.1%` | 0.0448 / 0.5277 | `NOT_SUPERIOR` |
| **9** | `gnm_markov` *(raw)* | `graph_diffusion` | Yes | 0.0393 *(0.0297)* | 0.3985 | -0.0073 *(0.3200)* | 0.0342 | `0.0% / 10.5% / 42.1%` | 0.0424 / 0.4202 | `NOT_SUPERIOR` |
| **10** | `enm_prs_track_a` *(raw)* | `elastic_networks` | Yes | 0.0380 *(0.0305)* | 0.3901 | -0.0085 *(0.0586)* | 0.0364 | `0.0% / 15.8% / 42.1%` | 0.0394 / 0.3820 | `NOT_SUPERIOR` |
| — | *`naive_proximity` (Control)* | `sanity_control` | Yes | *0.0361 (0.0273)* | *0.3593* | *-0.0105 (0.0539)* | *0.0136* | *`0.0% / 10.5% / 10.5%`* | *0.0386 / 0.3838* | `NOT_SUPERIOR` |
| **11** | `stt_kirchhoff` *(raw)* | `graph_diffusion` | Yes | 0.0333 *(0.0277)* | 0.3669 | -0.0133 *(0.0039)* | 0.0125 | `0.0% / 5.3% / 21.1%` | 0.0355 / 0.3863 | `NOT_SUPERIOR` |

> **Key Track A Findings:**
> - **`essa_track_a`** passes all 7 criteria of `pr_auc_gate` vs `random_noise` (`p_Holm = 0.0258`, `r_rb = +0.579`, `ΔPR-AUC = +0.0608 >= 0.03`, `IPW > 0`, no stratum cancellation) and beats `naive_proximity` by `ΔPR-AUC = +0.0713`, `ΔAUROC = +0.2356` (`p_Holm = 0.0082`, `r_rb = +0.674`), yet misses `SUPERIOR` on `auroc_gate` BCa LCL (`-0.0059`) and `prevalence_ols` (`p = 0.0977`).
> - **`Top-5 (JI >= 0.25)`** is **`0.0%`** across all 13 Track A solvers (including `random_noise`, whose `any_overlap` is `89.5%`), confirming no classical fixed-graph baseline achieves cohesive distal pocket localization.

#### Track A Controls, Nulls (`N1`/`N2`/`N4`), 5-Axis Matrix, Invariance & Runtime

| Solver (`Track A`) | Control 2A Patch `z` (`p<0.05`) | `N1` (`Maslov-Sneppen`) | `N2` (`Dist-Shell`) | `N4` (`Rand Seed`) | 5-Axis Matrix (`All` / `A1` / `A2` / `A3ap` / `A3` / `A4` / `ρ(-d)`) | SE(3)+Perm Invariance | Mean Runtime |
| :--- | :-: | :-: | :-: | :-: | :--- | :-: | :-: |
| **`essa_track_a`** | **+0.57** *(2/19)* | 0.0567 | 0.1053 | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 0.04 s |
| **`bond_to_bond_track_a`** | -0.04 *(0/19)* | 0.0561 | 0.0533 | 0.0567 | `0/19` (`19 / 19 / 1 / 0 / 19`, `ρ=+0.909`) | **PASS** (`0.0e+00`) | 1.02 s |
| **`enm_prs_track_a_detrended`** | -0.01 *(0/19)* | 0.0600 | 0.0533 | 0.0574 | **`1/19`** (`19 / 6 / 19 / 3 / 19`, `ρ=-0.553`) | **PASS** (`0.0e+00`) | 0.17 s |
| **`stt_kirchhoff_compliance`** | +0.37 *(3/19)* | 0.0575 | 0.0594 | N/A | `0/19` (`19 / 0 / 19 / 1 / 19`, `ρ=+0.652`) | **PASS** (`0.0e+00`) | 0.05 s |
| **`stt_kirchhoff_detrended`** | -0.01 *(2/19)* | 0.0688 | 0.0504 | 0.0463 | `0/19` (`19 / 0 / 19 / 1 / 19`, `ρ=+0.020`) | **PASS** (`8.9e-16`) | 0.15 s |
| **`gnm_markov_detrended`** | +0.03 *(1/19)* | 0.0602 | 0.0489 | 0.0476 | `0/19` (`19 / 0 / 19 / 1 / 19`, `ρ=+0.020`) | **PASS** (`1.1e-18`) | 0.16 s |
| **`rin_betweenness`** | -0.07 *(0/19)* | 0.0486 | 0.0531 | N/A | `0/19` (`19 / 0 / 1 / 0 / 19`, `ρ=+0.920`) | **PASS** (`0.0e+00`) | 2.92 s |
| *`random_noise` (Control)* | *-0.12 (1/19)* | *N/A* | *N/A* | *N/A* | — | **PASS** (`0.0e+00`) | 0.00 s |
| `bond_to_bond_track_a_detrended` | -0.10 *(0/19)* | 0.0593 | 0.0426 | 0.0575 | **`1/19`** (`19 / 19 / 19 / 1 / 19`, `ρ=-0.214`) | **PASS** (`6.9e-18`) | 0.20 s |
| `gnm_markov` *(raw)* | -0.59 *(1/19)* | 0.0465 | 0.0355 | 0.0478 | `0/19` (`19 / 0 / 19 / 1 / 19`, `ρ=+0.652`) | **PASS** (`1.3e-18`) | 0.05 s |
| `enm_prs_track_a` *(raw)* | -0.52 *(0/19)* | 0.0456 | 0.0383 | 0.0600 | `0/19` (`19 / 6 / 19 / 3 / 19`, `ρ=-0.256`) | **PASS** (`0.0e+00`) | 0.05 s |
| *`naive_proximity` (Control)* | *-0.52 (0/19)* | *N/A* | *N/A* | *0.0645* | `0/19` (`19 / 4 / 0 / 0 / 19`, `ρ=+1.000`) | **PASS** (`2.8e-14`) | 0.00 s |
| `stt_kirchhoff` *(raw)* | -0.72 *(1/19)* | 0.0470 | 0.0317 | 0.0520 | `0/19` (`19 / 0 / 19 / 1 / 19`, `ρ=+0.652`) | **PASS** (`0.0e+00`) | 0.05 s |

---

### 3.2 Track B-Physics Leaderboard (`14` Standard + `2` Detrended)

All **16** Track B-Physics solvers enforce `uses_external_ml = False` (100% pure physics/geometry), `uses_custom_graph = True`, and `N1 = N2 = N/A` (`evaluated = False`). Paired comparisons are anchored against pure geometric `fpocket` (`HEADER 0 Pocket Score`); **`0 / 15`** candidates achieve `SUPERIOR` vs `fpocket`.

| Rank | Solver (`Track B-Physics`) | Module | Seeded? | Force Field? | Fail Rate | `PR-AUC` *(Med.)* | `AUROC` | `OLS β₀` vs `fpocket` *(p)* | `max-JI@5` | `Top-5 (JI>=0.25 / >=0.10 / >0)` | `N_eff=16` (`PR-AUC` / `AUROC`) |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`pykvfinder`** | `cavity_geometry` | No | No | 0.0% (0/19) | **0.1304** *(0.0724)* | 0.6104 | **+0.0198** *(0.1266)* | 0.1177 | **`21.1%` / 47.4% / 57.9%** | **0.1420** / 0.6327 |
| **2** | **`autosite`** | `cavity_geometry` | No | **Yes** (`AD4`) | 0.0% (0/19) | 0.1107 *(0.0562)* | 0.6485 | +0.0002 *(0.9906)* | **0.1206** | `15.8% / 47.4% / 63.2%` | 0.1186 / 0.6607 |
| **3** | **`fpocket`** *(Ref, Geom.)* | `cavity_geometry` | No | No | 0.0% (0/19) | 0.1106 *(0.0539)* | 0.6090 | *0.0000 (ref)* | 0.0906 | `15.8% / 31.6% / 47.4%` | 0.1255 / 0.6434 |
| **4** | **`essa_prody`** | `elastic_networks` | No | No | 0.0% (0/19) | 0.0963 *(0.0612)* | 0.6147 | -0.0143 *(0.6929)* | 0.1074 | `10.5% / 42.1% / 89.5%` | 0.1025 / 0.6057 |
| **5** | **`covib_allatom_zigzag_fpocket`** | `conformational_modes` | No | **Yes** (`ff14SB`) | 0.0% (0/19) | 0.0938 *(**0.0742**)* | 0.6132 | -0.0167 *(0.6017)* | 0.1184 | `5.3% / 63.2% / 78.9%` | 0.0929 / 0.5928 |
| **6** | **`sbsmma`** | `elastic_networks` | Yes | No | 0.0% (0/19) | 0.0791 *(0.0675)* | **0.6717** | -0.0315 *(0.1422)* | 0.0790 | `0.0% / 36.8% / 68.4%` | 0.0836 / **0.6868** |
| **7** | **`ghecom`** | `cavity_geometry` | No | No | 0.0% (0/19) | 0.0721 *(0.0514)* | 0.5841 | -0.0385 *(0.0362)* | 0.0974 | `10.5% / 31.6% / 68.4%` | 0.0776 / 0.6033 |
| **8** | **`proflex_rigidity`** | `percolation_rigidity` | No | No | 5.3% (1/19)¹ | 0.0630 *(0.0518)* | 0.5298 | -0.0475 *(0.1345)* | 0.0479 | `0.0% / 15.8% / 63.2%` | 0.0579 / 0.5012 |
| **9** | **`bond_to_bond_bagpype`** | `graph_diffusion` | Yes | No | 0.0% (0/19) | 0.0526 *(0.0394)* | 0.5068 | -0.0580 *(0.0119)* | 0.0612 | `0.0% / 26.3% / 73.7%` | 0.0549 / 0.5038 |
| **10** | `enm_prs_anm_detrended` | `elastic_networks` | Yes | No | 0.0% (0/19) | 0.0468 *(0.0368)* | 0.5180 | -0.0638 *(0.0058)* | 0.0588 | `0.0% / 31.6% / 52.6%` | 0.0489 / 0.5275 |
| **11** | `frustratometer_awsem` | `percolation_rigidity` | No | **Yes** (`AWSEM`) | 0.0% (0/19) | 0.0403 *(0.0306)* | 0.4335 | -0.0703 *(0.0053)* | 0.0292 | `0.0% / 0.0% / 42.1%` | 0.0432 / 0.4466 |
| **12** | `ohm_detrended` | `percolation_rigidity` | Yes | No | 0.0% (0/19) | 0.0379 *(0.0326)* | 0.4574 | -0.0726 *(0.0074)* | 0.0239 | `0.0% / 5.3% / 26.3%` | 0.0388 / 0.4572 |
| **13** | `encom_nrgten` | `elastic_networks` | Yes | No | 0.0% (0/19) | 0.0333 *(0.0295)* | 0.3745 | -0.0772 *(0.0062)* | 0.0197 | `0.0% / 10.5% / 21.1%` | 0.0354 / 0.3971 |
| **14** | `enm_prs_anm` *(raw)* | `elastic_networks` | Yes | No | 0.0% (0/19) | 0.0320 *(0.0250)* | 0.3757 | -0.0786 *(0.0031)* | 0.0104 | `0.0% / 0.0% / 21.1%` | 0.0334 / 0.3834 |
| **15** | `ohm` *(raw)* | `percolation_rigidity` | Yes | No | 0.0% (0/19) | 0.0309 *(0.0265)* | 0.3519 | -0.0797 *(0.0049)* | 0.0119 | `0.0% / 5.3% / 15.8%` | 0.0313 / 0.3496 |
| **16** | `bio3d_nma_cna` | `elastic_networks` | Yes | No | 21.1% (4/19)² | 0.0244 *(0.0195)* | 0.3578 | -0.0862 *(0.0032)* | 0.0069 | `0.0% / 0.0% / 15.8%` | 0.0248 / 0.3769 |

> ¹ `proflex_rigidity` timed out (`180 s`) on `1/19` target (`2FYT_4HSG_KTD`, `n_res = 311`).  
> ² `bio3d_nma_cna` timed out (`180 s`) on `4/19` large targets (`2R98_3D2P_ARG` `424` res, `6CZL_6CZM_HIS` `672` res, `9AYI_1GZ3_FUM` `1106` res, `1LLQ_1O0S_TTN` `1191` res); per Protocol v3.1 fixed-denominator accounting, failed targets score `PR-AUC = 0.0`, `AUROC = 0.5`.

#### Track B-Physics Controls, Nulls (`N1/N2 = N/A`, `N4`), 5-Axis Matrix, Invariance & Runtime

| Solver (`Track B-Physics`) | Control 2A Patch `z` (`p<0.05`) | `N1` / `N2` | `N4` (`Rand Seed`) | 5-Axis Matrix (`All` / `A1` / `A2` / `A3ap` / `A3` / `A4` / `ρ(-d)`) | SE(3)+Perm Invariance | Mean Runtime |
| :--- | :-: | :-: | :-: | :--- | :-: | :-: |
| **`pykvfinder`** | +0.85 *(**5/19**)* | `N/A` / `N/A` | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 1.31 s |
| **`autosite`** | **+1.05** *(4/19)* | `N/A` / `N/A` | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 10.56 s |
| **`fpocket`** *(Geom.)* | +0.89 *(**5/19**)* | `N/A` / `N/A` | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 0.57 s |
| **`essa_prody`** | +0.56 *(3/19)* | `N/A` / `N/A` | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 44.70 s |
| **`covib_allatom_zigzag_fpocket`** | +0.84 *(3/19)* | `N/A` / `N/A` | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 296.52 s |
| **`sbsmma`** | +0.55 *(0/19)* | `N/A` / `N/A` | 0.0605 | — *(no matrix)* | **PASS** (`8.1e-11`) | 1.21 s |
| **`ghecom`** | +0.51 *(3/19)* | `N/A` / `N/A` | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 3.78 s |
| **`proflex_rigidity`** | +0.47 *(3/18)* | `N/A` / `N/A` | N/A | — *(no matrix)* | **PASS** (`0.0e+00`) | 0.43 s |
| **`bond_to_bond_bagpype`** | -0.02 *(2/19)* | `N/A` / `N/A` | 0.0591 | — *(no matrix)* | **PASS** (`0.0e+00`) | 6.33 s |
| `enm_prs_anm_detrended` | -0.03 *(0/19)* | `N/A` / `N/A` | 0.0624 | **`2/19`** (`19 / 5 / 19 / 2 / 19`, `ρ=-0.341`) | **PASS** (`2.6e-10`) | 5.03 s |
| `frustratometer_awsem` | -0.39 *(0/19)* | `N/A` / `N/A` | N/A | `0/19` (`19 / 0 / 19 / 0 / 19`, `ρ=+0.097`) | **PASS** (`0.0e+00`) | 4.20 s |
| `ohm_detrended` | -0.31 *(0/19)* | `N/A` / `N/A` | 0.0570 | `0/19` (`19 / 12 / 17 / 0 / 19`, `ρ=-0.743`) | **PASS** (`0.0e+00`) | 1.92 s |
| `encom_nrgten` | -0.52 *(0/19)* | `N/A` / `N/A` | 0.0602 | `0/19` (`19 / 0 / 19 / 2 / 19`, `ρ=+0.143`) | **PASS** (`0.0e+00`) | 7.81 s |
| `enm_prs_anm` *(raw)* | -0.59 *(0/19)* | `N/A` / `N/A` | 0.0610 | **`2/19`** (`19 / 5 / 19 / 2 / 19`, `ρ=-0.163`) | **PASS** (`2.6e-10`) | 4.69 s |
| `ohm` *(raw)* | -0.81 *(0/19)* | `N/A` / `N/A` | 0.0545 | `0/19` (`19 / 0 / 19 / 0 / 19`, `ρ=+0.125`) | **PASS** (`0.0e+00`) | 2.00 s |
| `bio3d_nma_cna` | -0.70 *(0/15)* | `N/A` / `N/A` | 0.0582 | `0/15` (`15 / 0 / 15 / 2 / 15`, `ρ=+0.119`) | **PASS** (`0.0e+00`) | 3.69 s |

---

## 4. Subgroup Breakdowns (Cryptic, Non-Cryptic, Oligomeric, Monomeric & `N_eff = 16`)

Subgroup stratification across `tier1_dev` (`5` cryptic vs `14` non-cryptic/preformed; `8` oligomeric `obligate_dimer_ppi` vs `11` monomeric; `N_eff = 16` FBPase-collapsed) reveals sharp mechanistic specialization across classical paradigms (all values exact from [classical_tier1_summary.json](../results/classical_tier1_summary.json)):

| Solver | Track | Overall (`PR-AUC` / `AUROC`) | Cryptic `n=5` (`PR-AUC` / `AUROC`) | Non-Cryptic `n=14` (`PR-AUC` / `AUROC`) | Oligomeric `n=8` (`PR-AUC` / `AUROC`) | Monomeric `n=11` (`PR-AUC` / `AUROC`) | `N_eff=16` (`PR-AUC` / `AUROC`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`pykvfinder`** | B | **0.1304** / 0.6104 | **0.2336** / **0.7706** | 0.0935 / 0.5532 | **0.1963** / 0.6832 | 0.0824 / 0.5574 | **0.1420** / 0.6327 |
| **`autosite`** | B | 0.1107 / 0.6485 | 0.1521 / 0.7249 | **0.0960** / 0.6213 | 0.1791 / **0.7653** | 0.0611 / 0.5636 | 0.1186 / 0.6607 |
| **`fpocket`** | B | 0.1106 / 0.6090 | 0.1971 / 0.6748 | 0.0797 / 0.5854 | 0.1887 / 0.6685 | 0.0538 / 0.5657 | 0.1255 / 0.6434 |
| **`essa_track_a`** | **A** | **0.1074** / 0.5949 | 0.0974 / 0.6397 | **0.1109** / 0.5790 | 0.1843 / 0.6888 | 0.0514 / 0.5267 | 0.1146 / 0.5763 |
| **`essa_prody`** | B | 0.0963 / 0.6147 | 0.0972 / 0.6591 | **0.0960** / 0.5989 | 0.1374 / 0.7110 | 0.0664 / 0.5447 | 0.1025 / 0.6057 |
| **`covib_allatom_zigzag_fpocket`** | B | 0.0938 / 0.6132 | 0.1061 / 0.6377 | 0.0895 / 0.6045 | 0.0978 / 0.6645 | **0.0909** / 0.5759 | 0.0929 / 0.5928 |
| **`sbsmma`** | B | 0.0791 / **0.6717** | 0.1141 / 0.7213 | 0.0666 / **0.6540** | 0.0918 / 0.7286 | 0.0698 / **0.6303** | 0.0836 / **0.6868** |
| **`ghecom`** | B | 0.0721 / 0.5841 | 0.1227 / 0.6901 | 0.0540 / 0.5462 | 0.0955 / 0.6624 | 0.0551 / 0.5271 | 0.0776 / 0.6033 |
| **`proflex_rigidity`** | B | 0.0630 / 0.5298 | 0.0600 / 0.5115 | 0.0641 / 0.5363 | 0.0846 / 0.5148 | 0.0473 / 0.5407 | 0.0579 / 0.5012 |
| **`bond_to_bond_track_a`** | **A** | 0.0541 / 0.5072 | 0.0604 / 0.4745 | 0.0519 / 0.5189 | 0.0550 / 0.5431 | 0.0535 / 0.4812 | 0.0573 / 0.5030 |
| **`enm_prs_track_a_detrended`** | **A** | 0.0538 / 0.5218 | 0.0537 / 0.4261 | 0.0538 / 0.5560 | 0.0411 / 0.4372 | 0.0631 / 0.5833 | 0.0564 / 0.5230 |
| **`stt_kirchhoff_compliance`** | **A** | 0.0537 / 0.5353 | 0.0636 / 0.4273 | 0.0502 / 0.5739 | 0.0646 / 0.5251 | 0.0459 / 0.5427 | 0.0525 / 0.5080 |
| *`random_noise` (Control)* | **A** | *0.0466 / 0.5036* | *0.0607 / 0.4983* | *0.0415 / 0.5055* | *0.0456 / 0.4788* | *0.0473 / 0.5217* | *0.0474 / 0.5010* |

> **Subgroup Insights:**
> 1. **Oligomeric Interface Amplification:** Static cavity finders (`pykvfinder` `0.1963`, `fpocket` `0.1887`, `autosite` `0.1791`) and `essa_track_a` (`0.1843`) derive much of their headline `PR-AUC` from deep inter-chain dimer clefts (`n = 8`), but drop sharply on monomeric proteins (`n = 11`: `fpocket` `0.0538`, `essa_track_a` `0.0514`).
> 2. **Monomeric Resilience of Dynamic & Mechanical Solvers:** On the harder monomeric subset (`n = 11`), all-atom dynamic flexing **`covib_allatom_zigzag_fpocket`** achieves the **#1 monomeric PR-AUC (`0.0909`)** and **#1 overall median PR-AUC (`0.0742`)**, while **`sbsmma`** achieves the **#1 monomeric AUROC (`0.6303`)** and **#1 non-cryptic AUROC (`0.6540`)**.
> 3. **Homolog-Cluster Robustness (`N_eff = 16`):** Collapsing the 4 `FBPase_class1` homologs preserves the top-tier ordering on both tracks (`pykvfinder 0.1420`, `fpocket 0.1255`, `autosite 0.1186`, `essa_track_a 0.1146`, `sbsmma 0.6868 AUROC`).

---

## 5. Distance-Detrending & Synthetic `R1 -> R3` Degradation Ablations

All values below match [classical_tier1_ablations.json](../results/classical_tier1_ablations.json) verbatim.

### 5.1 Paired Raw vs. PAVA Distance-Detrended Impact (`6` Pairs)

| Track | Raw -> Detrended Pair | `PR-AUC` (`Raw -> Det.`) | `ΔPR-AUC` *(p_Holm, r_rb)* | `AUROC` (`Raw -> Det.`) | `ΔAUROC` *(p_Holm, r_rb)* | `OLS β₀` *(p)* | `Δmax-JI@5` | Control 2A Patch `Δz` |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **A** | `stt_kirchhoff` -> `_detrended` | `0.0333 -> 0.0535` | **+0.0202** *(4.20e-4, +0.853)* | `0.3669 -> 0.5277` | **+0.1608** *(1.17e-3, +0.800)* | +0.0202 *(8.10e-3)* | +0.0368 | +0.71 |
| **A** | `gnm_markov` -> `_detrended` | `0.0393 -> 0.0528` | **+0.0136** *(4.20e-4, +0.853)* | `0.3985 -> 0.5327` | **+0.1342** *(3.34e-3, +0.737)* | +0.0136 *(8.49e-4)* | +0.0138 | +0.62 |
| **A** | `bond_to_bond_track_a` -> `_detrended`¹ | `0.0541 -> 0.0428` | **-0.0113** *(0.1447, -0.389)* | `0.5072 -> 0.5243` | +0.0171 *(0.3736, +0.242)* | -0.0113 *(0.0568)* | -0.0418 | -0.05 |
| **A** | `enm_prs_track_a` -> `_detrended` | `0.0380 -> 0.0538` | **+0.0158** *(2.67e-5, +0.958)* | `0.3901 -> 0.5218` | **+0.1317** *(7.63e-6, +0.989)* | +0.0158 *(1.87e-4)* | +0.0224 | +0.51 |
| **B** | `enm_prs_anm` -> `_detrended` | `0.0320 -> 0.0468` | **+0.0148** *(1.26e-4, +0.905)* | `0.3757 -> 0.5180` | **+0.1423** *(5.34e-5, +0.937)* | +0.0148 *(3.73e-4)* | +0.0485 | +0.56 |
| **B** | `ohm` -> `_detrended` | `0.0309 -> 0.0379` | **+0.0070** *(3.82e-6, +1.000)* | `0.3519 -> 0.4574` | **+0.1055** *(2.67e-4, +0.874)* | +0.0070 *(2.43e-6)* | +0.0120 | +0.50 |

> ¹ **Validation of Native Conditional QR:** `bond_to_bond_track_a` already applies Amor & Barahona (2016) conditional quantile regression (`p_R`) natively; a second PAVA detrending pass over-smooths its quantile residuals (`ΔPR-AUC = -0.0113`). Conversely, all 5 un-detrended orthosteric propagators (`stt_kirchhoff`, `gnm_markov`, `enm_prs_track_a`, `enm_prs_anm`, and `ohm`) exhibit highly significant detrending gains (`ΔAUROC = +0.1055` to `+0.1608`, `p_Holm <= 3.34e-3`, `r_rb >= +0.737`), proving classical equilibrium diffusion/percolation suffers structural proximity anti-bias on distal allosteric sites.

### 5.2 Synthetic `R1 -> R3` (All-Atom to Cα-Only) Degradation (`21` Standard Solvers)

All **21** standard solvers (`7` Track A + `14` Track B-Physics) were evaluated on synthetic Cα-only `ResolutionTier.R3` structures stripped from `tier1_dev` (`n = 19`, `beta = 0.5`, `seed = 42`):

| Solver | Track | `R3` Compat. | `R3` Fail Rate | `PR-AUC` (`R1 -> R3`) | `ΔPR-AUC` | `AUROC` (`R1 -> R3`) | `ΔAUROC` | `max-JI@5` (`R1 -> R3`) | `Top-5 JI>=0.25` (`R1 -> R3`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`essa_track_a`** | A | **Native** | 0.0% | `0.1074 -> 0.1044` | -0.0029 | `0.5949 -> 0.6077` | +0.0127 | `0.0705 -> 0.0693` | `0.0% -> 0.0%` |
| **`essa_prody`** | B | Fallback *(Track A)* | **0.0%** | `0.0963 -> 0.1044` | +0.0081 | `0.6147 -> 0.6077` | -0.0071 | `0.1074 -> 0.0693` | `10.5% -> 0.0%` |
| **`sbsmma`** | B | **Native** | 0.0% | `0.0791 -> 0.0791` | +0.0000 | `0.6717 -> 0.6717` | +0.0000 | `0.0790 -> 0.0748` | `0.0% -> 0.0%` |
| **`covib_allatom_zigzag_fpocket`** | B | Fallback *(Cα-ANM)* | 0.0% | `0.0938 -> 0.0747` | -0.0191 | `0.6132 -> 0.5721` | -0.0411 | `0.1184 -> 0.0621` | `5.3% -> 5.3%` |
| **`rin_betweenness`** | A | **Native** | 0.0% | `0.0515 -> 0.0689` | +0.0174 | `0.4978 -> 0.5603` | +0.0626 | `0.0500 -> 0.0830` | `0.0% -> 5.3%` |
| **`stt_kirchhoff_compliance`** | A | **Native** | 0.0% | `0.0537 -> 0.0648` | +0.0110 | `0.5353 -> 0.5676` | +0.0323 | `0.0441 -> 0.0739` | `0.0% -> 0.0%` |
| **`ohm`** | B | Fallback *(Cα-MC)* | 0.0% | `0.0309 -> 0.0558` | +0.0249 | `0.3519 -> 0.4688` | +0.1169 | `0.0119 -> 0.0339` | `0.0% -> 5.3%` |
| `bond_to_bond_track_a` | A | **Native** | 0.0% | `0.0541 -> 0.0483` | -0.0058 | `0.5072 -> 0.5052` | -0.0020 | `0.0537 -> 0.0505` | `0.0% -> 0.0%` |
| `bond_to_bond_bagpype` | B | Fallback *(Track A)* | 0.0% | `0.0526 -> 0.0483` | -0.0043 | `0.5068 -> 0.5052` | -0.0016 | `0.0612 -> 0.0505` | `0.0% -> 0.0%` |
| `enm_prs_track_a` | A | **Native** | 0.0% | `0.0380 -> 0.0371` | -0.0010 | `0.3901 -> 0.3721` | -0.0180 | `0.0364 -> 0.0349` | `0.0% -> 0.0%` |
| `encom_nrgten` | B | Fallback *(ANM)* | 0.0% | `0.0333 -> 0.0331` | -0.0002 | `0.3745 -> 0.3571` | -0.0174 | `0.0197 -> 0.0401` | `0.0% -> 0.0%` |
| `gnm_markov` | A | **Native** | 0.0% | `0.0393 -> 0.0321` | -0.0072 | `0.3985 -> 0.3653` | -0.0332 | `0.0342 -> 0.0051` | `0.0% -> 0.0%` |
| `enm_prs_anm` | B | **Native** | 0.0% | `0.0320 -> 0.0320` | +0.0000 | `0.3757 -> 0.3757` | +0.0000 | `0.0104 -> 0.0091` | `0.0% -> 0.0%` |
| `stt_kirchhoff` | A | **Native** | 0.0% | `0.0333 -> 0.0301` | -0.0033 | `0.3669 -> 0.3300` | -0.0369 | `0.0125 -> 0.0030` | `0.0% -> 0.0%` |
| `bio3d_nma_cna` | B | Partial *(4 timeouts)* | 21.1% | `0.0244 -> 0.0244` | +0.0000 | `0.3578 -> 0.3578` | +0.0000 | `0.0069 -> 0.0093` | `0.0% -> 0.0%` |
| `pykvfinder` | B | **Incompatible** | **100.0%** | `0.1304 -> 0.0000` | -0.1304 | `0.6104 -> 0.5000` | -0.1104 | `0.1177 -> 0.0000` | `21.1% -> 0.0%` |
| `autosite` | B | **Incompatible** | **100.0%** | `0.1107 -> 0.0000` | -0.1107 | `0.6485 -> 0.5000` | -0.1485 | `0.1206 -> 0.0000` | `15.8% -> 0.0%` |
| `fpocket` | B | **Incompatible** | **100.0%** | `0.1106 -> 0.0000` | -0.1106 | `0.6090 -> 0.5000` | -0.1090 | `0.0906 -> 0.0000` | `15.8% -> 0.0%` |
| `ghecom` | B | **Incompatible** | **100.0%** | `0.0721 -> 0.0000` | -0.0721 | `0.5841 -> 0.5000` | -0.0841 | `0.0974 -> 0.0000` | `10.5% -> 0.0%` |
| `proflex_rigidity` | B | **Incompatible** | **100.0%** | `0.0630 -> 0.0000` | -0.0630 | `0.5298 -> 0.5000` | -0.0298 | `0.0479 -> 0.0000` | `0.0% -> 0.0%` |
| `frustratometer_awsem` | B | **Incompatible** | **100.0%** | `0.0403 -> 0.0000` | -0.0403 | `0.4335 -> 0.5000` | +0.0665 | `0.0292 -> 0.0000` | `0.0% -> 0.0%` |

---

## 6. Toolchain Provenance & Implications for ML/DL Baselines and Stage 2 Quantum Design

### 6.1 Pinned Local Toolchain Provenance (`osx-arm64`, `.tools/versions_manifest.json`)

| Tool / Environment | Source / Channel | Exact Version / Commit SHA | License |
| :--- | :--- | :--- | :--- |
| **micromamba / biophys env** | `conda-forge` (`osx-arm64`) | `micromamba 2.10.0` / Python `3.11.18` / NumPy `1.26.4` / SciPy `1.17.1` / PyTorch `2.15.0` | BSD-3-Clause |
| **OpenMM + PDBFixer** | `conda-forge` | `openmm 8.6.1` + `pdbfixer 1.12` (`amber14-all` + `implicit/obc2`) | MIT / LGPL |
| **AmberTools** | `conda-forge` | `26.0` (`tleap`, `sander`, `cpptraj`, `mmpbsa_py_nabnmode`) | GPL-2.0 / LGPL / BSD |
| **ProDy** | `conda-forge` | `2.4.1` (`setuptools 80.10.2`) | MIT |
| **FPocket** | `conda-forge` | `4.2.3` (`HEADER 0 Pocket Score` only) | MIT |
| **BagPype** | GitHub `FlorianSong/BagPype` | `1.0` @ `52ab9df7f94ee64a057672a7c25135aeb159df2f` | GPL-3.0 |
| **PyTorch Frustratometer** | GitHub `ParraLab-ESBG/pytorch-frustratometer` | `0.1.0` @ `56cd8adfd170d8116143716bf901786b8f0f497b` | CC-BY-4.0 |
| **Ohm (C++20)** | Bitbucket `dokhlab/ohm` | `462a3b1318e24ebe2061137fe88af719ef89c0ae` (`clang++ -std=c++20 -O3 -lz`) | GPL-3.0 |
| **GHECOM (C)** | PDBj `ghecom-src-20260408.tar.gz` | `20260408` (`gcc -O3 -Wall`) | LGPL-3.0 |
| **EnCoM / NRGTEN** | PyPI (`biophys` env) | `nrgten 1.2.9` + `pyvcon 1.0.2` | MIT |
| **pyKVFinder** | PyPI (`osx-arm64` wheel) | `0.9.7` | GPL-3.0-or-later |
| **AutoSite / AutoGrid4** | GitHub `sannerlab` `ADFRsuite 1.0` (Rosetta 2) | `AutoSite 1.0.0` / `AutoGrid 4.2.7.x.2019-07-11` | LGPL-2.1 / GPL-2.0+ |
| **FIRST / ProFlex** | GitHub `psa-lab/ProFlex` (`gfortran 16.2.0`) | `5.2` @ `580863671f56ae216118a6c1e15e78423c219b86` | GPL-2.0 (academic) |
| **Bio3D + igraph (R)** | Isolated `r_bio3d` env (`R 4.5.3`) | `bio3d 2.4.5` + `igraph 2.3.4` | GPL-2.0-or-later |

### 6.2 Classical Physics Ceiling Takeaways for ML/DL Baselines & Stage 2 Quantum Design

1. **Overcoming Monotonic Distance Decay (`AUROC 0.35–0.40` on Raw Seeded Classical Propagators):** Every classical equilibrium propagator (`stt_kirchhoff`, `gnm_markov`, `enm_prs_*`, `ohm`, `encom_nrgten`, `bio3d_nma_cna`) suffers severe proximity anti-bias because classical Green's functions ($L_w^+$, $H^{-1}$) decay monotonically with graph distance from the orthosteric seed. Stage 2 coherent continuous-time quantum walks (CTQW) and **Environment-Assisted Quantum Transport (ENAQT)** with controlled Lindblad dephasing ($\gamma_\phi$) must explicitly target **non-monotonic constructive wave interference** at distal resonances—tested strictly via Track A parity against `essa_track_a` (`PR-AUC = 0.1074`, `AUROC = 0.5949`) and `random_noise` (`0.0466 / 0.5036`) without post-hoc distance cheating.
2. **Bridging the Unconditioned Local-Excitability Gap (`essa_track_a = 0.1074`, `sbsmma AUROC = 0.6717`):** The strongest non-pocket physics signals—`essa_track_a` (local mode-frequency perturbation strain on `GraphBundle`) and `sbsmma` (signed `+Δh` conformational work under `25 Å` Hinsen elasticity)—both measure **local structural excitability / chemical-mechanical susceptibility** rather than passive diffusion. Encoding chemical/energetic on-site potentials $V_i$ directly into $H_{\text{chem}} = L_w + \alpha V_{\text{chem}}$ enables resonant energy-matching between the orthosteric site and distal allosteric pockets while retaining `0%` failure on Cα-only `Tier R3` cryo-EM structures.
3. **Cohesive Pocket Localization & ML/DL Reference Bar:** Zero Track A classical baselines achieve `Top-5 (JI >= 0.25) > 0%` (vs `21.1%` for `pykvfinder` and `15.8%` for `autosite`/`fpocket`), and static cavity finders lose over half their `PR-AUC` on monomeric targets (`0.0538–0.0824` vs `0.1791–0.1963` on dimers). Companion Track B-ML baselines (`11` papers across `M1`–`M4`; [ml_dl.md](ml_dl.md)) evaluated under this exact `evalpipe Protocol v3.1` harness (`uses_external_ml = True`, Full + Zero-Leakage dual reporting) confirm that learned all-atom pocket priors collapse `100%` on Cα-only `Tier R3`, establishing the unified classical + ML ceiling for Stage 2–6 quantum and hybrid methods.
