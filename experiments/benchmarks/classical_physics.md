# Classical Physics, Graph Theory & Geometry Baselines — Benchmark Report (`evalpipe Protocol v3.5`, `v1.3`)

> **Status:** `V1.3_LOCKED` (`HARNESS_VERSION = 0.6.0` | `Protocol v3.5` | schema `v4.0.0` | `18` Active Classical + `2` Sanity Controls + `6` Quarantined PAVA Ablation Companions | `539/540 ok` Active `tier1_dev` & `20/20` `SE(3) + Permutation` Invariant | `uses_external_ml = False` | `m_global = 42`)  
> **Scope & Artifacts:** **15 peer-reviewed pure-classical & quantum-inspired methods** (**18 active classical solvers** [`7` Track A + `11` Track B] + **`2` sanity controls** across `graph_diffusion`, `elastic_networks`, `percolation_rigidity`, `cavity_geometry`, sharing canonical spectral/graph kernels in [_physics_math.py](../../src/allostery/classical/_physics_math.py), plus **`6` quarantined PAVA-detrended ablation companions** in `ablation_registry`) evaluated on locked `v1.3` `tier1_dev` (`n = 27`: `17` preformed, `10` cryptic [`37.0%`], `27/27` unique CATH/Pfam clusters; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `0` holdout access), resolution- & size-matched `aux_rigid_negatives` (`n = 11`), and `aux_kinase_allostery` (`n = 18`) via [scripts/run_benchmarks.py](../../scripts/run_benchmarks.py). Results: [summary](../results/classical_tier1_summary.json) · [comparisons](../results/classical_tier1_comparisons.json) · [ablations](../results/classical_tier1_ablations.json) · [specificity](../results/classical_aux_rigid_specificity.json) · [aux kinase](../results/classical_aux_kinase_summary.json) · [cross-paradigm hub](../README.md) · [protocol](../../docs/protocol/evaluation_protocol.md) · [negative results](../negative_results.md).
> **Published-Formula Purity, Wrapper Alignment Fixes & Ablation Quarantine (`NR-008`):** Under strict published-formula purity, two wrapper-invented classical formulas lacking published allosteric site scoring equations were permanently retired (logged in [negative_results.md](../negative_results.md) `NR-008`), and the `6` wrapper-added PAVA distance-detrended companion solvers were cleanly quarantined into `ablation_registry` (`§5`, zero pollution of `m_global = 42`). Five wrapper alignment repairs landed for `v1.3`: (i) **`naive_proximity`** fixed oligomeric centroid collapse to deduplicated minimum orthosteric distance (`PR-AUC = 0.0318`, `AUROC = 0.3146`); (ii) **`sbsmma`** restored the exact Hinsen (2000) backbone spring constants (`860,000 * d_nm - 239,000`) and per-site oligomer clamping (`<= 10.0 Å` single-linkage + idempotent boolean-mask stiffening); (iii) **`bond_to_bond_track_a`** and **`bond_to_bond_bagpype`** zeroed `src_edges` before normalization/summation (fixing 1-hop $M_{s,s}$ self-propensity leakage) and added insertion-code parsing; (iv) **`essa_prody`**, **`bond_to_bond_bagpype`**, and **`ohm`** removed silent `Tier R3` fallbacks (`r3_policy = "unsupported"`); and (v) **`qdgp_saarinen`** (Saarinen et al. 2024, *Bioinformatics* `btae513`, MIT `markgolds/qdgp`) was onboarded as a Track A classical quantum-inspired seeded CTQW baseline. Supervised `fpocket` (`5`-feature linear regression) and `fpocket_drug_score` (`3`-descriptor logistic) live in [traditional_ml.md](traditional_ml.md), while pure geometric Voronoi alpha-sphere volume `fpocket_volume` remains here.

---

## Executive Summary

1. **Locked Track A Classical Ceiling (`7` Active Solvers + `2` Controls; `0 / 7` `SUPERIOR` vs `random_noise`, `1 / 7` `SUPERIOR` vs Repaired `naive_proximity`):** All 9 active Track A solvers complete **`27 / 27` (`100.0%`)** targets on the identical canonical `GraphBundle(beta = 0.5)` with distilled `0.00e+00` score and `connectivity_matrix` `SE(3) + Permutation` drift (raw pre-rounding `<= 4.34e-18`, machine epsilon). Unseeded weighted Brandes **`rin_betweenness`** leads Track A at **`PR-AUC = 0.0846`**, **`AUROC = 0.5897`**, **`max-JI@5 = 0.0880`**, **`Top-5 = 3.7%`** (Sym-Collapsed `7.4%`), Cryptic **`0.1171`**, Control 2A patch $z = +0.4772$ (`3/27` $p < 0.05$) — missing `SUPERIOR` vs `random_noise` (`0.0546`) by `0.0001` on the practical effect floor (`ΔPR-AUC = +0.0299`, `p_1sided = 0.0075`, `p_Holm (m=2) = 0.0151`, `p_Holm_global (M=42) = 0.3164`, `r_rb = +0.5291`, `NOT_SUPERIOR`). **`essa_track_a`** ranks #2 (`PR-AUC = 0.0741`, `AUROC = 0.5744`, `Top-5 = 11.1%`). Against the repaired seeded **`naive_proximity`** control (`PR-AUC = 0.0318`, `AUROC = 0.3146`), natively quantile-normalized **`bond_to_bond_track_a`** (`0.0679`, `DCC = 44.4%`) achieves **`SUPERIOR`** (`ΔPR-AUC = +0.0361`, `p_1sided = 0.0000`, `p_Holm (m=5) = 0.0000`, **`p_Holm_global (M=42) = 0.0002`**, `r_rb = +0.8836`, `ΔAUROC = +0.2400`). Seeded quantum-inspired **`qdgp_saarinen`** (`t = 0.45, alpha = 5.0`) records `PR-AUC = 0.0337` (`AUROC = 0.3382`), confirming short-time un-detrended unitary walks on high-clustering 3D protein graphs share the proximity anti-bias of classical equilibrium propagators (`NR-008`).
2. **Locked Track B Pure Classical Ceiling (`11` Active Solvers, `0 / 10` `SUPERIOR` vs `pykvfinder`):** Ten of eleven Track B solvers complete `27 / 27` (`100.0%`), while **`bond_to_bond_bagpype`** completes `26 / 27` (`96.3%`, penalized under fixed-denominator `n = 27` accounting due to an upstream `bagpype` `UnusualHydrogenError` on `1WCF_5KDF_6RU` `VAL083 HG11`; `0` stalls/timeouts). The four all-atom cavity-geometry predictors lead Track B:
   - **#1 Pure Classical Champion:** **`pykvfinder`** (`PR-AUC = 0.1472`, **`AUROC = 0.7039`**, **`max-JI@5 = 0.1585`**, **`Top-5 = 29.6%`** [Sym-Collapsed `29.6%`], Native-Pocket JI@5 `0.1990` [`33.3%` Native Top-5], `DCA = 25.9%`, `DCC = 37.0%`, Preformed `0.1176`, Cryptic **`0.1975`**, Control 2A patch $z = +1.4073$ [`11/27` $p < 0.05$], median RT `1.45 s`).
   - **#2 Pure Classical (Voronoi Reference):** **`fpocket_volume`** (`PR-AUC = 0.1207`, `AUROC = 0.6316`, `max-JI@5 = 0.1053`, `Top-5 = 22.2%` [Sym-Collapsed `29.6%`], Native-Pocket JI@5 `0.1714` [`33.3%`], median RT `1.56 s`).
   - **#3 & #4 Pure Classical:** **`ghecom`** (`PR-AUC = 0.1095`, `AUROC = 0.6736`, `DCC = 37.0%`) and **`autosite`** (`PR-AUC = 0.1083`, `AUROC = 0.6463`, Native-Pocket JI@5 `0.1780` [`30.0%`]).
   - **Non-Cavity Track B Physics:** **`essa_prody`** (`0.0799`, `AUROC = 0.6245`, `max-JI@5 = 0.0944`), repaired **`sbsmma`** (`0.0761`, `AUROC = 0.6285`, `Top-5 = 11.1%` [Sym `14.8%`], distilled `inv = 1.00e-10`; raw pre-rounding `max_abs_score_drift = 1.08e-10`, `<< 1e-6`), and **`bond_to_bond_bagpype`** (`0.0758`, `26/27 ok`).
3. **Resolution Degradation (`R1 -> R2` Cβ & `R1 -> R3` Cα), Specificity (`n = 11`) & Kinase Generalizability (`n = 18`):** Stripping sidechains beyond `Cβ` (`R1 -> R2`) drops cavity-geometry leaders sharply (`pykvfinder -0.0828`, `ghecom -0.0450`, `fpocket_volume -0.0429`, `autosite -0.0118`), whereas Cα/Cβ-native elastic & frustration solvers (`sbsmma`, `enm_prs_anm`, `frustratometer_awsem`) remain `0.0000` invariant. Under `R1 -> R3`, all `8` `unsupported` Track B all-atom solvers fail `100.0%` (`0.0000`), leaving **`rin_betweenness`** (`0.0816`), **`sbsmma`** (`0.0761`), **`bond_to_bond_track_a`** (`0.0709`), and **`essa_track_a`** (`0.0644`) as the top `R3`-native classical signals. On resolution- & size-matched `v1.3` `aux_rigid_negatives` (`n = 11`, `MWU p = 0.8844`, `AUROC = 0.4832`), **`ghecom`** leads ALL 44 active solvers on Size-Residualized `Z_spatial` (**`0.7677`**, `Z_spatial = 0.7727`, **`0.0%` FAR [`0/11`]**), while **`frustratometer_awsem`** leads ALL 44 solvers on Size-Residualized Studentized Annular Contrast **`H*_ann`** (**`0.6936`**, `FAR_ann = 18.2%`), **`essa_prody`** recovers `0` positive failures (`Size-Resid H*_ann = 0.6734`), and `random_noise` lands cleanly below chance (`Z = 0.4007`, `Size-Resid Z = 0.3939`, `H*_ann SR = 0.3603`). On `aux_kinase_allostery` (`n = 18`), **`pykvfinder`** (`0.1700`, `Top-5 = 33.3%`), **`autosite`** (`0.1449`), **`fpocket_volume`** (`0.1174`, `Top-5 = 38.9%`), and **`stt_kirchhoff`** (`0.1113`) lead Pure Classical.
4. **Cross-Platform Numerical Parity:** All `4/4` tested non-`fpocket` classical solvers passed strict macOS-vs-Linux numerical parity (`max|diff| <= 1.70e-10`), while upstream `fpocket 4.2.3` `libc rand()` cross-OS variance is disclosed verbatim and all official `v1.3` runs execute on one homogeneous Linux x86_64 host; see the authoritative Cross-Platform Parity table in [experiments/README.md](../README.md#cross-platform-numerical-parity-gate-local-macos-arm64-vs-remote-linux-x86_64).

---

## 1. Pure-Classical 15-Method Catalog & Taxonomy Purity

Every solver below enforces `uses_external_ml = False`, zero MD at inference, single static apo structure input, `evalpipe 0.6.0` liveness watchdog (`300 s` stall / `7,200 s` ceiling), and strict `SE(3) + Permutation` invariance on both `residue_scores` AND `connectivity_matrix` (`20 / 20` PASS).

| # | Method (Author, Year) | Venue & Verified DOI | Module (`src/allostery/classical/`) | Track(s) | Seeded? | `R3` Policy | SE(3) Canon (`Raw Drift`) | Provenance & Upstream Behavior Notes |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| **1** | **STT / Kirchhoff** (Ciftci & Erman, 2026) | *Phys. Biol.* — `10.1088/1478-3975/ae9e79` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes | `native_ca` | False (0.0000) | Closed-form $L_w^+$ effective resistance (PAVA companion quarantined in §5) |
| **2** | **GNM-Markov Hitting & Commute** (Chennubhotla & Bahar, 2007) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0030172` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes | `native_ca` | False (0.0000) | Closed-form $H_{ij}/C_{ij}$ verified vs `ProDy` (PAVA companion in §5) |
| **3** | **Bond-to-Bond / BagPype** (Amor & Barahona, 2016) | *Nat. Commun.* — `10.1038/ncomms12477` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A & B** | Yes | `native_ca` / `unsupported` | False (0.0000) / True (0.6900) | HiGHS LP conditional QR (Track A) + `BagPype 1.0` (Track B; `src_edges` excluded; icode-safe) |
| **4** | **RIN Weighted Betweenness** (Amitai et al., 2004; Sethi et al., 2009; Rivalta et al., 2012) | *J. Mol. Biol.* `10.1016/j.jmb.2004.10.055`; *PNAS* `10.1073/pnas.0810961106` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | No | `native_ca` | False (0.0000) | Brandes weighted shortest-path betweenness (`length = 1/w_ij`) on canonical `GraphBundle` |
| **5** | **QDGP Seeded CTQW (Quantum-Inspired)** (Saarinen et al., 2024) | *Bioinformatics* `40(8):btae513` — `10.1093/bioinformatics/btae513` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes | `native_ca` | False (0.0000) | Port of MIT `markgolds/qdgp` (`A_S = A + 5*diag(v_S)`, `t=0.45`, classical `expm_multiply`) |
| **6** | **ENM-PRS / DFI** (Atilgan, 2009; Gerek & Ozkan, 2011) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1000544` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | Yes | `native_ca` | False (0.0000) / False (0.0000) | Linear-response PRS (`source_is_row=False`, Track A & ANM; PAVA companions in §5) |
| **7** | **ESSA** (Kaynak, Bahar & Doruker, 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | No | `native_ca` / `unsupported` | False (0.0000) / False (0.0000) | Strain on `GraphBundle` (Track A) + `prody.ESSA 2.4.1` (Track B; pure GNM without FPocket) |
| **8** | **SBSMMA** (Guarnera & Berezovsky, 2016) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1004678` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | `native_ca` | False (0.0000) | Exact Hinsen `860k*d-239k` `25 Å` Hessian + `11 Å` local potential + per-site oligomer clamping |
| **9** | **GNM Transfer Entropy** (Hacisuleyman & Erman, 2017; Fasshauer, 2026) | *Proteins* `10.1002/prot.25272`; `10.1002/prot.70187` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | No | `native_ca` | False (0.0000) | Analytical time-delayed Gaussian transfer entropy |
| **10** | **Ohm** (Wang et al., 2020) | *Nat. Commun.* — `10.1038/s41467-020-17618-2` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | Yes | `unsupported` | True (1.2500) | `dokhlab/ohm` C++20 binary (`alpha = 4.5`; upstream upper-triangle overwrite disclosed; PAVA in §5) |
| **11** | **Frustratometer / AWSEM** (Ferreiro, 2007; Parra, 2016) | *PNAS* — `10.1073/pnas.0709915104` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | `unsupported` | True (11.0000) | `pytorch-frustratometer 0.1.0` (`5adens` configurational; exact `np.unique` chain map inversion) |
| **12** | **FPocket Volume** (Le Guilloux et al., 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | True (0.0149) | `fpocket 4.2.3` pure Voronoi alpha-sphere volume (`HEADER 10`, zero ML) |
| **13** | **GHECOM** (Kawabata, 2010) | *Proteins* — `10.1002/prot.22639` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | True (100.0000) | PDBj `ghecom` pure C multiscale morphology (`-M M`) |
| **14** | **pyKVFinder** (Guerra et al., 2021) | *BMC Bioinformatics* — `10.1186/s12859-021-04519-4` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | True (123.3400) | `pyKVFinder 0.9.7` dual-probe SES cavity volume |
| **15** | **AutoSite / AutoGrid4** (Ravindranath & Sanner, 2016) | *Bioinformatics* — `10.1093/bioinformatics/btw367` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | True (39.9733) | `ADFRsuite 1.0` / `AutoGrid 4.2.7` (`C/OA/HD` affinity grids) |

*(Note: Method catalog spans `15` distinct peer-reviewed pure-classical & quantum-inspired methods across `18` active solvers [`Bond-to-Bond`, `ENM-PRS`, and `ESSA` each contribute both a Track A and a Track B instantiation], sharing verified spectral/graph kernels in [_physics_math.py](../../src/allostery/classical/_physics_math.py). Upstream `dokhlab/ohm` C++ behaviors—upper-triangle overwrite creating raw permutation drift `1.25`, global backbone-backbone exclusion, and `alpha/10 + 0.05` damping—are preserved verbatim per upstream-fidelity policy.)*

---

## 2. Locked `v1.3` `tier1_dev` Leaderboards (`n = 27`, `beta = 0.5`, `--mode full`)

Verbatim from [classical_tier1_summary.json](../results/classical_tier1_summary.json) (fixed-denominator `n = 27`, Oracle `max-JI = 0.8448`, repaired Control 2A patch & residue nulls).

### 2.1 Track A Active Leaderboard (`7` Pure Classical + `2` Sanity Controls)

| Rank | Solver | Seeded? | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `rin_betweenness` | No | 27/27 | 0.0846 | 0.5897 | 0.0880 | 3.7% (7.4%) | N/A | 7.4% | 22.2% | 0.0654 | 0.1171 | +0.4772 (3/27) / +1.3665 | `0.00e+00` | 2.23s / 12.66s |
| 2 | `essa_track_a` | No | 27/27 | 0.0741 | 0.5744 | 0.0890 | 11.1% (11.1%) | N/A | 14.8% | 22.2% | 0.0682 | 0.0839 | +0.3806 (1/27) / +0.9885 | `0.00e+00` | 0.07s / 0.21s |
| 3 | `bond_to_bond_track_a` | Yes | 27/27 | 0.0679 | 0.5546 | 0.0790 | 0.0% (0.0%) | N/A | 22.2% | 44.4% | 0.0623 | 0.0775 | +0.2866 (1/27) / +1.2916 | `0.00e+00` | 1.80s / 3.57s |
| 4 | `gnm_markov` | Yes | 27/27 | 0.0538 | 0.5019 | 0.0572 | 0.0% (3.7%) | N/A | 11.1% | 11.1% | 0.0395 | 0.0780 | +0.3406 (1/27) / +0.6088 | `0.00e+00` | 0.18s / 0.33s |
| 5 | `stt_kirchhoff` | Yes | 27/27 | 0.0460 | 0.4661 | 0.0309 | 0.0% (0.0%) | N/A | 3.7% | 11.1% | 0.0356 | 0.0635 | +0.2081 (1/27) / +0.1571 | `0.00e+00` | 0.21s / 0.62s |
| 6 | `enm_prs_track_a` | Yes | 27/27 | 0.0379 | 0.4142 | 0.0227 | 0.0% (0.0%) | N/A | 3.7% | 3.7% | 0.0355 | 0.0422 | -0.1467 (0/27) / -1.7112 | `0.00e+00` | 0.49s / 0.83s |
| 7 | `qdgp_saarinen` | Yes | 27/27 | 0.0337 | 0.3382 | 0.0067 | 0.0% (0.0%) | N/A | 0.0% | 0.0% | 0.0300 | 0.0399 | -0.3231 (0/27) / -2.3634 | `0.00e+00` | 0.38s / 1.03s |
| — | `random_noise` | No | 27/27 | 0.0546 | 0.5057 | 0.0774 | 0.0% (0.0%) | N/A | 14.8% | 33.3% | 0.0478 | 0.0664 | -0.0284 (0/27) / +0.0473 | `0.00e+00` | 0.01s / 0.01s |
| — | `naive_proximity` | Yes | 27/27 | 0.0318 | 0.3146 | 0.0027 | 0.0% (0.0%) | N/A | 0.0% | 0.0% | 0.0277 | 0.0389 | -0.3201 (0/27) / -2.8991 | `0.00e+00` | 0.04s / 0.07s |

### 2.2 Track B Pure Classical Active Leaderboard (`11` Solvers)

| Rank | Solver | Seeded? | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` (`Nat-T5`) | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `pykvfinder` | No | 27/27 | 0.1472 | 0.7039 | 0.1585 | 29.6% (29.6%) | 0.1990 (33.3%) | 25.9% | 37.0% | 0.1176 | 0.1975 | +1.4073 (11/27) / +3.5398 | `0.00e+00` | 1.45s / 1.77s |
| 2 | `fpocket_volume` | No | 27/27 | 0.1207 | 0.6316 | 0.1053 | 22.2% (29.6%) | 0.1714 (33.3%) | 18.5% | 25.9% | 0.1160 | 0.1287 | +0.7658 (7/27) / +2.7208 | `0.00e+00` | 1.56s / 2.33s |
| 3 | `ghecom` | No | 27/27 | 0.1095 | 0.6736 | 0.1234 | 22.2% (14.8%) | N/A | 11.1% | 37.0% | 0.0948 | 0.1344 | +1.1019 (7/27) / +3.1756 | `0.00e+00` | 3.96s / 4.93s |
| 4 | `autosite` | No | 27/27 | 0.1083 | 0.6463 | 0.1231 | 18.5% (18.5%) | 0.1780 (30.0%) | 18.5% | 33.3% | 0.1117 | 0.1025 | +0.8969 (7/27) / +2.2542 | `0.00e+00` | 9.52s / 14.48s |
| 5 | `essa_prody` | No | 27/27 | 0.0799 | 0.6245 | 0.0944 | 3.7% (7.4%) | N/A | 11.1% | 33.3% | 0.0752 | 0.0878 | +0.6589 (3/27) / +1.8333 | `0.00e+00` | 31.84s / 329.33s |
| 6 | `sbsmma` | Yes | 27/27 | 0.0761 | 0.6285 | 0.0738 | 11.1% (14.8%) | N/A | 18.5% | 29.6% | 0.0570 | 0.1086 | +0.1711 (0/27) / +1.9417 | `1.00e-10` *(raw `1.08e-10`)* | 1.05s / 5.68s |
| 7 | `bond_to_bond_bagpype` | Yes | 26/27 | 0.0758 | 0.5788 | 0.0925 | 7.4% (7.4%) | N/A | 11.1% | 33.3% | 0.0617 | 0.0997 | +0.4825 (0/26) / +1.5437 | `0.00e+00` | 5.27s / 7.49s |
| 8 | `enm_prs_anm` | Yes | 27/27 | 0.0569 | 0.4537 | 0.0347 | 3.7% (3.7%) | N/A | 11.1% | 11.1% | 0.0332 | 0.0972 | +0.0518 (2/27) / -1.0014 | `0.00e+00` | 4.61s / 16.89s |
| 9 | `frustratometer_awsem` | No | 27/27 | 0.0468 | 0.4479 | 0.0528 | 0.0% (0.0%) | 0.0288 (0.0%) | 7.4% | 14.8% | 0.0360 | 0.0652 | -0.1887 (0/27) / -0.5332 | `0.00e+00` | 13.79s / 14.47s |
| 10 | `gnm_transfer_entropy` | No | 27/27 | 0.0447 | 0.4386 | 0.0179 | 0.0% (0.0%) | N/A | 0.0% | 3.7% | 0.0466 | 0.0414 | -0.5959 (0/27) / -1.5648 | `0.00e+00` | 0.38s / 1.15s |
| 11 | `ohm` | Yes | 27/27 | 0.0370 | 0.3870 | 0.0243 | 0.0% (0.0%) | 0.0000 (0.0%) | 0.0% | 0.0% | 0.0320 | 0.0455 | -0.1649 (0/27) / -2.1673 | `0.00e+00` | 30.85s / 207.99s |

*(Invariance precision note: `Inv. Drift` cells preserve the 10-decimal distilled schema `v4.0.0` summary figures verbatim [`<= 1.00e-10` on `tier1_dev`, `0.00e+00` cmat]; raw pre-rounding maxima are `max_abs_score_drift = 1.08e-10` [`sbsmma`, `tier1_dev`] and `max_abs_cmat_drift <= 9.30e-16` [`tier1_dev`] / `<= 2.81e-15` [`aux_kinase_allostery`, `enm_prs_anm`, machine epsilon], all `<< 1e-6` threshold.)*

---

## 3. Pre-Registered Paired Comparisons (One-Sided Superiority Holm, `m_global = 42`)

Verbatim from [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json) (native `evalpipe 0.6.0 compare`, Protocol `v3.5`). For the 5-paradigm champions head-to-head table (`m = 10`, `m_global = 42`), see [experiments/README.md](../README.md) and [cross_paradigm_tier1_champions.json](../results/cross_paradigm_tier1_champions.json).

### 3.1 Track A vs `random_noise` (`0.0546`, `m_comp = 2`) and Repaired `naive_proximity` (`0.0318`, `m_comp = 5`)

| Candidate | vs `random_noise` `ΔPR-AUC` | `p_1sided` | `p_Holm` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | `Prev-NP` | Verdict (`vs random_noise`) | vs `naive_proximity` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `rin_betweenness` | +0.0299 | 0.0075 | 0.0151 | 0.3164 | +0.5291 | `[+0.0113, +0.0670]` | +0.0840 | +0.0342 | True | `NOT_SUPERIOR` | +0.0528 (0.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `essa_track_a` | +0.0194 | 0.1242 | 0.1242 | 1.0000 | +0.2593 | `[+0.0020, +0.0480]` | +0.0687 | +0.0190 | True | `NOT_SUPERIOR` | +0.0422 (0.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `bond_to_bond_track_a` | +0.0133 | 0.0927 | 0.0927 | N/A | +0.2963 | `[-0.0009, +0.0297]` | +0.0489 | +0.0128 | False | `SEED_REGIME_UNCOMPARABLE` | +0.0361 (0.0000, `SUPERIOR`) |
| `gnm_markov` | -0.0009 | 1.0000 | 1.0000 | N/A | -0.2328 | `[-0.0109, +0.0134]` | -0.0038 | +0.0017 | False | `SEED_REGIME_UNCOMPARABLE` | +0.0219 (0.0000, `NOT_SUPERIOR`) |
| `stt_kirchhoff` | -0.0087 | 1.0000 | 1.0000 | N/A | -0.4921 | `[-0.0185, +0.0009]` | -0.0396 | -0.0075 | False | `SEED_REGIME_UNCOMPARABLE` | +0.0142 (0.0000, `NOT_SUPERIOR`) |
| `enm_prs_track_a` | -0.0167 | 1.0000 | 1.0000 | N/A | -0.7778 | `[-0.0277, -0.0098]` | -0.0915 | -0.0183 | False | `SEED_REGIME_UNCOMPARABLE` | +0.0061 (0.0340, `NOT_SUPERIOR`) |
| `qdgp_saarinen` | -0.0210 | 1.0000 | 1.0000 | N/A | -0.9153 | `[-0.0303, -0.0145]` | -0.1675 | -0.0221 | False | `SEED_REGIME_UNCOMPARABLE` | +0.0019 (0.0555, `NOT_SUPERIOR`) |

### 3.2 Track B Pure Classical vs `pykvfinder` (`0.1472`, `m_comp = 6`) and `fpocket_volume` (`0.1207`, `m_comp = 6`)

| Candidate | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | `Prev-NP` | Verdict (`vs pykvfinder`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_volume` | -0.0265 | 1.0000 | 1.0000 | 1.0000 | -0.3439 | `[-0.0870, +0.0139]` | -0.0723 | -0.0352 | False | `NOT_SUPERIOR` | — |
| `ghecom` | -0.0377 | 1.0000 | 1.0000 | 1.0000 | -0.1958 | `[-0.1024, +0.0049]` | -0.0303 | -0.0430 | False | `NOT_SUPERIOR` | -0.0112 (1.0000, `NOT_SUPERIOR`) |
| `autosite` | -0.0389 | 1.0000 | 1.0000 | 1.0000 | -0.4656 | `[-0.0966, -0.0013]` | -0.0577 | -0.0505 | False | `NOT_SUPERIOR` | -0.0124 (1.0000, `NOT_SUPERIOR`) |
| `essa_prody` | -0.0673 | 1.0000 | 1.0000 | 1.0000 | -0.5873 | `[-0.1354, -0.0261]` | -0.0794 | -0.0760 | False | `NOT_SUPERIOR` | -0.0408 (1.0000, `NOT_SUPERIOR`) |
| `sbsmma` | -0.0710 | 1.0000 | 1.0000 | N/A | -0.4868 | `[-0.1580, -0.0263]` | -0.0755 | -0.0747 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0446 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `bond_to_bond_bagpype` | -0.0714 | 1.0000 | 1.0000 | N/A | -0.4603 | `[-0.1475, -0.0239]` | -0.1251 | -0.0768 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0449 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `enm_prs_anm` | -0.0903 | 1.0000 | 1.0000 | N/A | -0.8730 | `[-0.1457, -0.0577]` | -0.2502 | -0.0923 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0638 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `frustratometer_awsem` | -0.1004 | 1.0000 | 1.0000 | 1.0000 | -0.8677 | `[-0.1726, -0.0605]` | -0.2561 | -0.1070 | False | `NOT_SUPERIOR` | -0.0739 (1.0000, `NOT_SUPERIOR`) |
| `gnm_transfer_entropy` | -0.1025 | 1.0000 | 1.0000 | 1.0000 | -0.8042 | `[-0.1789, -0.0511]` | -0.2653 | -0.1136 | False | `NOT_SUPERIOR` | -0.0760 (1.0000, `NOT_SUPERIOR`) |
| `ohm` | -0.1102 | 1.0000 | 1.0000 | N/A | -0.9947 | `[-0.1891, -0.0688]` | -0.3170 | -0.1188 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0837 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 27`) and `aux_rigid_negatives` Specificity (`n = 11`)

Verbatim from [classical_tier1_ablations.json](../results/classical_tier1_ablations.json) (`R1 -> R2` / `R1 -> R3`) and [classical_aux_rigid_specificity.json](../results/classical_aux_rigid_specificity.json) (`aux_rigid_negatives` `n = 11` resolution- & size-matched multi-study controls: `MWU p = 0.8844`, `AUROC = 0.4832` vs `tier1_dev`; co-reporting both `Z_spatial` and Studentized Annular Contrast `H*_ann`).

| Solver | `R3` Policy | `R1->R2` (`ok/27`: PR / `ΔPR`) | `R1->R3` (`ok/27`: PR / `ΔPR`) | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `pykvfinder` | `unsupported` | 27/27: 0.0644 (-0.0828) | 0/27: 0.0000 (-0.1472) | 0.4242 | **0.4478** | 0.4714 | **0.5118** | 45.5% (5/11) | 27.3% (3/11) | — |
| `fpocket_volume` | `unsupported` | 27/27: 0.0778 (-0.0429) | 0/27: 0.0000 (-0.1207) | 0.6498 | **0.6296** | 0.4680 | **0.5017** | 63.6% (7/11) | 63.6% (7/11) | — |
| `ghecom` | `unsupported` | 27/27: 0.0645 (-0.0450) | 0/27: 0.0000 (-0.1095) | 0.7727 | **0.7677** | 0.4444 | **0.4478** | 0.0% (0/11) | 54.5% (6/11) | — |
| `autosite` | `unsupported` | 27/27: 0.0964 (-0.0118) | 0/27: 0.0000 (-0.1083) | 0.6549 | **0.6902** | 0.4478 | **0.4781** | 36.4% (4/11) | 45.5% (5/11) | — |
| `essa_prody` | `unsupported` | 27/27: 0.0701 (-0.0098) | 0/27: 0.0000 (-0.0799) | 0.4916 | **0.4916** | 0.6364 | **0.6734** | 27.3% (3/11) | 27.3% (3/11) | — |
| `sbsmma` | `native_ca` | 27/27: 0.0761 (+0.0000) | 27/27: 0.0761 (+0.0000) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.5926, SR=0.5993, H*=0.4545, H*SR=0.4512, FAR=27.3% |
| `bond_to_bond_bagpype` | `unsupported` | 27/27: 0.0581 (-0.0176) | 0/27: 0.0000 (-0.0758) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.6835, SR=0.6869, H*=0.6128, H*SR=0.6128, FAR=9.1% |
| `enm_prs_anm` | `native_ca` | 27/27: 0.0569 (+0.0000) | 27/27: 0.0569 (+0.0000) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.5556, SR=0.5556, H*=0.4040, H*SR=0.3737, FAR=9.1% |
| `frustratometer_awsem` | `unsupported` | 27/27: 0.0468 (+0.0000) | 0/27: 0.0000 (-0.0468) | 0.5657 | **0.5657** | 0.6902 | **0.6936** | 54.5% (6/11) | 18.2% (2/11) | — |
| `gnm_transfer_entropy` | `native_ca` | 27/27: 0.0414 (-0.0032) | 27/27: 0.0438 (-0.0008) | 0.6667 | **0.6801** | 0.5185 | **0.4949** | 36.4% (4/11) | 45.5% (5/11) | — |
| `ohm` | `unsupported` | 27/27: 0.0373 (+0.0004) | 0/27: 0.0000 (-0.0370) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.4175, SR=0.4175, H*=0.3704, H*SR=0.3771, FAR=63.6% |
| `rin_betweenness` | `native_ca` | 27/27: 0.0856 (+0.0011) | 27/27: 0.0816 (-0.0030) | 0.6296 | **0.6263** | 0.4377 | **0.4613** | 18.2% (2/11) | 63.6% (7/11) | — |
| `essa_track_a` | `native_ca` | 27/27: 0.0650 (-0.0091) | 27/27: 0.0644 (-0.0097) | 0.5589 | **0.5690** | 0.6128 | **0.6195** | 27.3% (3/11) | 36.4% (4/11) | — |
| `bond_to_bond_track_a` | `native_ca` | 27/27: 0.0784 (+0.0105) | 27/27: 0.0709 (+0.0030) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.7407, SR=0.7374, H*=0.5522, H*SR=0.5589, FAR=18.2% |
| `gnm_markov` | `native_ca` | 27/27: 0.0503 (-0.0034) | 27/27: 0.0529 (-0.0008) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.4983, SR=0.5084, H*=0.5589, H*SR=0.5690, FAR=54.5% |
| `stt_kirchhoff` | `native_ca` | 27/27: 0.0440 (-0.0020) | 27/27: 0.0455 (-0.0005) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.4646, SR=0.4646, H*=0.5455, H*SR=0.5387, FAR=63.6% |
| `enm_prs_track_a` | `native_ca` | 27/27: 0.0395 (+0.0016) | 27/27: 0.0385 (+0.0005) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.6162, SR=0.6061, H*=0.4343, H*SR=0.4377, FAR=45.5% |
| `qdgp_saarinen` | `native_ca` | 27/27: 0.0329 (-0.0007) | 27/27: 0.0329 (-0.0008) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.5859, SR=0.5623, H*=0.3737, H*SR=0.3771, FAR=36.4% |
| `random_noise` | `native_ca` | 27/27: 0.0546 (+0.0000) | 27/27: 0.0546 (+0.0000) | 0.4007 | **0.3939** | 0.3872 | **0.3603** | 72.7% (8/11) | 54.5% (6/11) | — |
| `naive_proximity` | `native_ca` | 27/27: 0.0318 (+0.0000) | 27/27: 0.0318 (+0.0000) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.2525, SR=0.2525, H*=0.3300, H*SR=0.3401, FAR=90.9% |

---

## 5. Quarantined PAVA Distance-Detrended Ablation Companions (`6` Solvers — Zero Pollution of `m_global = 42`)

To preserve strict published-formula purity in the active canonical leaderboard (`m_global = 42`), the `6` wrapper-added monotone PAVA distance-detrended companions reside exclusively in `allostery.registry.ablation_registry` (`include_ablations=False` by default). Verbatim from `ablation_solvers` in [classical_tier1_summary.json](../results/classical_tier1_summary.json) and `detrending_ablation_pairs` in [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json):

| Ablation Solver | Track | Raw Baseline | `ok/27` | Detrended `PR-AUC` | `ΔPR-AUC` vs Raw | Detrended `AUROC` | `ΔAUROC` vs Raw | `max-JI@5` | `Top-5` | `p_1sided` | `p_Holm (m=6)` | `r_rb` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `stt_kirchhoff_detrended` | A | `stt_kirchhoff` | 27/27 | 0.0741 | +0.0281 | 0.5680 | +0.1020 | 0.0824 | 0.0% | 0.0000 | 0.0000 | +0.8571 | 0.0633 | 0.0924 | +0.4112 (1/27) / +1.8393 |
| `gnm_markov_detrended` | A | `gnm_markov` | 27/27 | 0.0719 | +0.0182 | 0.5854 | +0.0835 | 0.0918 | 3.7% | 0.0000 | 0.0000 | +0.8466 | 0.0564 | 0.0984 | +0.5017 (1/27) / +1.9701 |
| `bond_to_bond_track_a_detrended` | A | `bond_to_bond_track_a` | 27/27 | 0.0473 | -0.0207 | 0.5222 | -0.0324 | 0.0262 | 0.0% | 1.0000 | 1.0000 | -0.7513 | 0.0420 | 0.0562 | +0.0773 (0/27) / -0.4433 |
| `enm_prs_track_a_detrended` | A | `enm_prs_track_a` | 27/27 | 0.0533 | +0.0153 | 0.5222 | +0.1080 | 0.0376 | 0.0% | 0.0000 | 0.0000 | +0.9418 | 0.0514 | 0.0565 | -0.0052 (0/27) / +0.2309 |
| `enm_prs_anm_detrended` | B | `enm_prs_anm` | 27/27 | 0.0835 | +0.0266 | 0.5642 | +0.1105 | 0.0597 | 3.7% | 0.0000 | 0.0000 | +0.9418 | 0.0519 | 0.1370 | +0.1760 (2/27) / +1.0575 |
| `ohm_detrended` | B | `ohm` | 27/27 | 0.0471 | +0.0101 | 0.4650 | +0.0780 | 0.0535 | 3.7% | 0.0000 | 0.0000 | +0.8254 | 0.0407 | 0.0581 | +0.0740 (0/27) / -0.2692 |

*(Mechanistic takeaway: PAVA detrending rescues all 5 un-detrended equilibrium/elastic propagators by `+0.0780` to `+0.1105` `AUROC` [`p_Holm < 0.0001`, `r_rb >= +0.8254`], whereas double-detrending natively quantile-normalized `bond_to_bond_track_a` degrades performance [`ΔPR-AUC = -0.0207`, `ΔAUROC = -0.0324`], reconfirming that distance residualization is mathematically indispensable for equilibrium propagators—yet none of the 6 detrended ablations exceeds the `ΔPR-AUC >= +0.03` practical effect gate.)*

---

## 6. Auxiliary Kinome Generalizability Panel (`aux_kinase_allostery`, `n = 18`)

Verbatim from [classical_aux_kinase_summary.json](../results/classical_aux_kinase_summary.json) (`18` unique human KLIFS/ROAD kinases: `15` preformed, `3` cryptic; strictly isolated from `tier1_dev`, `tier2_holdout`, and Tier 3 `P00519`).

| Rank | Solver | Track | `ok/18` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=15`) | Cry (`n=3`) | `C2A Patch z` (`p<0.05`) | Inv. Drift | Med RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `pykvfinder` | B | 18/18 | 0.1700 | 0.6491 | 0.1592 | 33.3% | 33.3% | 33.3% | 0.1721 | 0.1593 | +1.2405 (6/18) | `0.00e+00` | 2.04s |
| 2 | `autosite` | B | 18/18 | 0.1449 | 0.6613 | 0.1404 | 33.3% | 33.3% | 44.4% | 0.1491 | 0.1241 | +1.1221 (4/18) | `0.00e+00` | 10.00s |
| 3 | `fpocket_volume` | B | 18/18 | 0.1174 | 0.6327 | 0.1694 | 38.9% | 38.9% | 50.0% | 0.1256 | 0.0769 | +0.8122 (5/18) | `0.00e+00` | 1.14s |
| 4 | `stt_kirchhoff` | A | 18/18 | 0.1113 | 0.5796 | 0.0911 | 0.0% | 11.1% | 27.8% | 0.1051 | 0.1422 | +0.3259 (1/18) | `0.00e+00` | 0.09s |
| 5 | `rin_betweenness` | A | 18/18 | 0.1077 | 0.6075 | 0.1481 | 16.7% | 22.2% | 44.4% | 0.1100 | 0.0965 | +0.8614 (3/18) | `0.00e+00` | 0.79s |
| 6 | `enm_prs_anm` | B | 18/18 | 0.1066 | 0.6157 | 0.1241 | 11.1% | 16.7% | 38.9% | 0.0914 | 0.1824 | +0.3743 (1/18) | `0.00e+00` | 3.05s |
| 7 | `gnm_markov` | A | 18/18 | 0.1013 | 0.5806 | 0.1023 | 5.6% | 22.2% | 27.8% | 0.1045 | 0.0857 | +0.4119 (2/18) | `0.00e+00` | 0.09s |
| 8 | `ghecom` | B | 18/18 | 0.0989 | 0.6191 | 0.1347 | 11.1% | 33.3% | 33.3% | 0.0973 | 0.1069 | +0.7965 (6/18) | `0.00e+00` | 3.57s |
| 9 | `naive_proximity` | A | 18/18 | 0.0924 | 0.5463 | 0.1054 | 16.7% | 22.2% | 33.3% | 0.0987 | 0.0612 | +0.1596 (0/18) | `0.00e+00` | 0.05s |
| 10 | `essa_prody` | B | 18/18 | 0.0919 | 0.6311 | 0.1373 | 11.1% | 16.7% | 22.2% | 0.0938 | 0.0822 | +0.6747 (3/18) | `0.00e+00` | 6.82s |
| 11 | `bond_to_bond_bagpype` | B | 18/18 | 0.0915 | 0.6168 | 0.1144 | 11.1% | 11.1% | 16.7% | 0.0779 | 0.1595 | +0.4735 (2/18) | `0.00e+00` | 8.73s |
| 12 | `enm_prs_track_a` | A | 18/18 | 0.0902 | 0.5452 | 0.1128 | 11.1% | 5.6% | 16.7% | 0.0811 | 0.1358 | +0.3215 (2/18) | `0.00e+00` | 0.07s |
| 13 | `qdgp_saarinen` | A | 18/18 | 0.0901 | 0.5614 | 0.0870 | 5.6% | 11.1% | 27.8% | 0.0874 | 0.1040 | +0.1183 (0/18) | `0.00e+00` | 0.09s |
| 14 | `bond_to_bond_track_a` | A | 18/18 | 0.0871 | 0.5948 | 0.0945 | 0.0% | 22.2% | 38.9% | 0.0774 | 0.1353 | +0.2278 (0/18) | `0.00e+00` | 1.18s |
| 15 | `essa_track_a` | A | 18/18 | 0.0808 | 0.6108 | 0.1378 | 11.1% | 11.1% | 22.2% | 0.0805 | 0.0823 | +0.3195 (0/18) | `0.00e+00` | 0.04s |
| 16 | `random_noise` | A | 18/18 | 0.0639 | 0.4823 | 0.0938 | 5.6% | 5.6% | 22.2% | 0.0630 | 0.0689 | -0.2036 (1/18) | `0.00e+00` | 0.03s |
| 17 | `sbsmma` | B | 18/18 | 0.0593 | 0.4579 | 0.0920 | 11.1% | 5.6% | 22.2% | 0.0598 | 0.0566 | -0.0762 (0/18) | `0.00e+00` | 0.16s |
| 18 | `frustratometer_awsem` | B | 18/18 | 0.0572 | 0.4868 | 0.0669 | 0.0% | 16.7% | 27.8% | 0.0599 | 0.0437 | -0.1283 (0/18) | `0.00e+00` | 10.31s |
| 19 | `ohm` | B | 18/18 | 0.0554 | 0.4821 | 0.0671 | 0.0% | 11.1% | 27.8% | 0.0538 | 0.0635 | -0.1672 (0/18) | `0.00e+00` | 0.71s |
| 20 | `gnm_transfer_entropy` | B | 18/18 | 0.0463 | 0.4367 | 0.0436 | 0.0% | 5.6% | 22.2% | 0.0454 | 0.0505 | -0.3762 (0/18) | `0.00e+00` | 0.12s |
