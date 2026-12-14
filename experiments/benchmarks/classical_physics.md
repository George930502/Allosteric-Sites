# Classical Physics, Graph Theory & Geometry Baselines — Benchmark Report (`evalpipe Protocol v3.3`, `v1.1`)

> **Status:** `V1.1_LOCKED` (`HARNESS_VERSION = 0.4.0` | `evalpipe Protocol v3.3` | `28 / 28` Solvers `SE(3) + Permutation` Invariant | `26 / 26` Pure Classical + `2` Sanity Controls `uses_external_ml = False`)  
> **Scope & Provenance:** Complete unified benchmark of **16 peer-reviewed pure-classical papers** (**28 solvers**: `2` Track A sanity controls, `7` standard + `4` detrended Track A Pure Classical, and `13` standard + `2` detrended Track B Pure Classical) spanning 4 active pure-classical physics modules (`graph_diffusion`, `elastic_networks`, `percolation_rigidity`, `cavity_geometry`). Evaluated strictly on locked `v1.1` `tier1_dev` (`n = 25`, `N_eff = 25`: `14` preformed, `11` cryptic; `16` oligomeric, `9` monomeric; `25` all-atom `Tier R1/R2`, `0` native `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to holdout tiers `tier2_holdout` or `tier3_challenge`).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.1` SHA-256 `fece854ad59b540ea510d1b5e57247c2450aa8b283fc75705029ec5bc23eeba2` (`git_commit_sha = c98a545`) | Compact Verified Results (`<= 250 KB`): [classical_tier1_summary.json](../results/classical_tier1_summary.json), [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json), [classical_tier1_ablations.json](../results/classical_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [traditional_ml.md](traditional_ml.md), [deep_learning.md](deep_learning.md), [hybrid_methods.md](hybrid_methods.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).  
> **Taxonomy & Day-1 Fidelity Dispositions (`v1.1` Policy D2/D3):** Per the Phase 1 adversarial audit (`NR-006`), **`bio3d_nma_cna`** (Cα NMA-DCCM + Girvan–Newman CNA) was reclassified from Pure Classical to **Hybrid (`H-CC`)** in [hybrid_methods.md](hybrid_methods.md), and **`STRESS`** was permanently **disqualified under Policy D3** (full forensic post-mortem permanently logged in [negative_results.md](../negative_results.md) `NR-006`: private Cα rewrite diverged from official heavy-atom MC + Python 2 `MMTK` Hinsen `CalphaForceField(2.5)`, while upstream `bindingSites` is an unrunnable 2016 32-bit i386 Linux ELF). `fpocket` (`HEADER 0` PLS) remains in [traditional_ml.md](traditional_ml.md), while pure geometric Voronoi alpha-sphere volume `fpocket_volume` remains here.

---

## Executive Summary

1. **Locked Track A Classical Ceiling (`11` Solvers + `2` Controls, `0 / 11` `SUPERIOR`):** All 13 Track A solvers complete **`25 / 25`** targets (`0.0%` failure) on the identical canonical `GraphBundle(beta = 0.5)` with `13 / 13` `SE(3) + Permutation` invariance passes (`max_abs_score_drift <= 1.39e-17`). Unconditioned **`essa_track_a`** leads Track A at **`PR-AUC = 0.0676`**, **`AUROC = 0.6394`**, **`max-JI@5 = 0.0956`**, **`Top-5 (JI >= 0.25) = 8.0%`**, **`DCC <= 10 Å = 24.0%`** (vs `random_noise` `PR-AUC = 0.0438`: `ΔPR-AUC = +0.0238`, `p_Holm (m=11) = 0.4642`, `p_Holm_global (M=50) = 1.0000`, `NOT_SUPERIOR`). **`rin_betweenness`** ranks #2 (`PR-AUC = 0.0629`, `AUROC = 0.6205`). **`0 / 11`** Track A solvers achieve `SUPERIOR` against `random_noise` or `naive_proximity` (`0.0571`).
2. **Locked Track B Pure Classical Ceiling (`15` Solvers, `0 / 14` `SUPERIOR` vs `pykvfinder`):** After fixing harness defect `H-01` (eliminating silent `R3` misclassification of `_asm1.cif` assemblies) and upgrading `tier1_dev` to `v1.1`, all four all-atom cavity finders achieve `25 / 25` completion (`0` failures) and **`pykvfinder`** becomes the new **#1 Pure Classical Track B Champion**:
   - **#1 Pure Classical Champion:** **`pykvfinder`** (`PR-AUC = 0.1260`, **`AUROC = 0.7313`**, `max-JI@5 = 0.1406`, `Top-5 = 28.0%`, `DCA <= 4 Å = 16.0%`, `DCC <= 10 Å = 40.0%`, Preformed `0.0929`, Cryptic **`0.1682`**).
   - **#2 Pure Classical:** **`autosite`** (`PR-AUC = 0.1094`, `AUROC = 0.6887`, `max-JI@5 = 0.1012`, `Top-5 = 16.0%`, `DCA = 20.0%`).
   - **#3 Pure Classical (Voronoi Reference):** **`fpocket_volume`** (`PR-AUC = 0.1089`, `AUROC = 0.6839`, **`max-JI@5 = 0.1419`**, **`Top-5 = 28.0%`**, **`DCA = 28.0%`**, **`DCC = 40.0%`**).
   - **#4 & #5 Pure Classical:** **`ghecom`** (`0.0785`, `AUROC = 0.6869`, `25/25` ok) and **`essa_prody`** (`0.0721`, `AUROC = 0.6491`, `21/25` ok with `4` large-assembly 900s timeouts; `SE(3)` invariance now **PASS** `0.00e+00` after `H-03` uniform timeout fix).
3. **Distance-Detrending & `R1 -> R3` Resolution Degradation:** PAVA distance-detrending significantly improves raw orthosteric propagators across 5 of 6 paired families (`enm_prs_track_a` `p_Holm6 = 0.0006`, `enm_prs_anm` `0.0011`, `ohm` `0.0011`, `stt_kirchhoff` `0.0054`, `gnm_markov` `0.0054`), while `bond_to_bond_track_a` (`Δ = -0.0130`, `p = 0.1073`) confirms native conditional quantile regression already strips proximity bias. Under synthetic `R1 -> R3` Cα-only degradation, all 6 all-atom Track B solvers collapse `100.0%` (`0.0000`), leaving `essa_track_a` (`0.0679`), `rin_betweenness` (`0.0645`), and `essa_prody` (`0.0679`) as the strongest Cα-resilient classical signals.
4. **De-Confounded `aux_rigid_negatives` Specificity (`H-02` Fixed):** On size-matched `v1.1` `aux_rigid_negatives` (`n = 14`, 50% oligomeric) scored via within-protein spatial null-Z ($Z_{\text{spatial}}$), `random_noise` drops from the uncalibrated length-confounded `0.9371` (`NR-006`) to true chance **`Z_spatial SepAUROC = 0.4114`** (`Adaptive FAR = 57.1%`). Among unseeded classical solvers, **`ghecom`** (`0.7371`), **`proflex_rigidity`** (`0.7357`, Res `0.7200`), **`autosite`** (`0.6943`, FAR `14.3%`), and **`essa_track_a`** (`0.6686`, FAR **`7.1%`**) lead specificity, while all seeded solvers are honestly marked `N/A (seed_required)` alongside their deterministic 12-residue BFS pseudo-seed diagnostic.

---

## 1. Pure-Classical 16-Paper Catalog & Taxonomy Purity

Every solver in this report enforces `uses_external_ml = False`, zero MD at inference, single static apo structure input, uniform `900.0 s` timeout, and `SE(3) + Permutation` invariance (`28 / 28` PASS).

| # | Method (Author, Year) | Venue & DOI | Module (`src/allostery/classical/`) | Track(s) | Seeded? | `R3` Policy | Provenance |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :--- |
| **1** | **STT / Kirchhoff** (Ciftci & Erman, 2026) | *Phys. Biol.* — `10.1088/1478-3975/ae9e79` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes / No | `native_ca` | Closed-form $L_w^+$ (raw, detrended, 1-body compliance) |
| **2** | **GNM-Markov Hitting & Commute** (Chennubhotla & Bahar, 2007) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0030172` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes | `native_ca` | Closed-form $H_{ij}/C_{ij}$ verified vs `ProDy` |
| **3** | **Bond-to-Bond / BagPype** (Amor & Barahona, 2016) | *Nat. Commun.* — `10.1038/ncomms12477` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A & B** | Yes | `native_ca` / `fallback_ca` | HiGHS LP conditional QR (Track A) + `BagPype 1.0` (Track B) |
| **4** | **RIN Betweenness Centrality** (del Sol et al., 2006) | *Mol. Syst. Biol.* — `10.1038/msb4100063` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | No | `native_ca` | Brandes shortest-path betweenness on `GraphBundle` |
| **5** | **ENM-PRS / DFI** (Atilgan, 2009; Gerek & Ozkan, 2011) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0050544` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | Yes | `native_ca` | Linear-response PRS (`source_is_row=False`, Track A & ANM) |
| **6** | **ESSA** (Kaynak, Bahar & Doruker, 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | No | `native_ca` / `fallback_ca` | Strain on `GraphBundle` (Track A) + `prody.ESSA 2.4.1` (Track B; pure GNM without FPocket) |
| **7** | **SBSMMA** (Guarnera & Berezovsky, 2016) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1004678` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | `native_ca` | `25 Å` Hinsen Hessian + `11 Å` local potential + signed `+Δh` |
| **8** | **EnCoM / NRGTEN** (Frappier & Najmanovich, 2014; Mailhot, 2021) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1003569` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | `fallback_ca` | `nrgten 1.2.9` + `pyvcon 1.0.2` (`ANM` fallback on `R3`) |
| **9** | **GNM Transfer Entropy** (Hacisuleyman & Erman, 2017; Fasshauer, 2026) | *Proteins* `10.1002/prot.25272`; `10.1002/prot.70187` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | No | `native_ca` | Analytical time-delayed Gaussian transfer entropy |
| **10** | **Ohm** (Wang et al., 2020) | *Nat. Commun.* — `10.1038/s41467-020-17618-2` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | Yes | `fallback_ca` | `dokhlab/ohm` C++20 binary (`alpha = 4.5`, `-mdist` zeroing) |
| **11** | **Frustratometer / AWSEM** (Ferreiro, 2007; Parra, 2016) | *PNAS* — `10.1073/pnas.0709915104` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | `unsupported` | `pytorch-frustratometer 0.1.0` (`5adens` configurational) |
| **12** | **FIRST / ProFlex** (Jacobs et al., 2001) | *Proteins* — `10.1002/prot.1081` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | `unsupported` | `psa-lab/ProFlex 5.2` pebble game + `reduce -NOFLIP` |
| **13** | **FPocket Volume** (Le Guilloux et al., 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | `fpocket 4.2.3` pure Voronoi alpha-sphere volume (`HEADER 10`, zero ML) |
| **14** | **GHECOM** (Kawabata, 2010) | *Proteins* — `10.1002/prot.22639` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | PDBj `ghecom` pure C multiscale morphology (`-M M`) |
| **15** | **pyKVFinder** (Guerra et al., 2021) | *BMC Bioinformatics* — `10.1186/s12859-021-04519-4` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | `pyKVFinder 0.9.7` dual-probe SES cavity volume |
| **16** | **AutoSite / AutoGrid4** (Ravindranath & Sanner, 2016) | *Bioinformatics* — `10.1093/bioinformatics/btw367` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | `ADFRsuite 1.0` / `AutoGrid 4.2.7` (`C/OA/HD` affinity grids) |

---

## 2. Locked `v1.1` `tier1_dev` Leaderboards (`n = 25`, `N_eff = 25`, `beta = 0.5`, `--mode full`)

All numeric cells below match [classical_tier1_summary.json](../results/classical_tier1_summary.json) verbatim. Failed/timed-out/degenerate targets remain in the fixed `n = 25` denominator (`PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@5 = 0.0`).

### 2.1 Track A Leaderboard (`11` Pure Classical + `2` Sanity Controls)

| Rank | Solver (`Track A`) | Seeded? | `ok/25` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5 Hit` | `DCA<=4A` | `DCC<=10A` | Preformed `PR` (`n=14`) | Cryptic `PR` (`n=11`) | Oligo/Mono `PR` | `C2A z` (`p<0.05`) | Inv. Drift | Runtime |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `essa_track_a` | No | 25/25 | 0.0676 | 0.6394 | 0.0956 | 8.0% | 8.0% | 24.0% | 0.0602 | 0.0771 | 0.0709 / 0.0618 | +1.8915 (12/25) | `0.00e+00` | 0.43 s |
| 2 | `rin_betweenness` | No | 25/25 | 0.0629 | 0.6205 | 0.0682 | 0.0% | 12.0% | 20.0% | 0.0511 | 0.0779 | 0.0545 / 0.0776 | +1.5409 (11/25) | `0.00e+00` | 15.79 s |
| — | `naive_proximity` | Yes | 25/25 | 0.0571 | 0.4895 | 0.0447 | 8.0% | 8.0% | 12.0% | 0.0436 | 0.0743 | 0.0735 / 0.0280 | +0.6801 (10/25) | `4.26e-14` | 0.00 s |
| 3 | `stt_kirchhoff_detrended` | Yes | 25/25 | 0.0532 | 0.5830 | 0.0858 | 4.0% | 4.0% | 48.0% | 0.0473 | 0.0608 | 0.0511 / 0.0571 | +1.8406 (12/25) | `1.78e-15` | 0.72 s |
| 4 | `gnm_markov_detrended` | Yes | 25/25 | 0.0532 | 0.5981 | 0.0864 | 8.0% | 12.0% | 44.0% | 0.0481 | 0.0597 | 0.0509 / 0.0573 | +1.9828 (11/25) | `2.60e-18` | 3.15 s |
| 5 | `bond_to_bond_track_a` | Yes | 25/25 | 0.0524 | 0.5411 | 0.0764 | 12.0% | 4.0% | 24.0% | 0.0511 | 0.0539 | 0.0570 / 0.0441 | +0.9427 (10/25) | `0.00e+00` | 4.93 s |
| 6 | `enm_prs_track_a_detrended` | Yes | 25/25 | 0.0498 | 0.5114 | 0.0592 | 4.0% | 8.0% | 28.0% | 0.0361 | 0.0671 | 0.0456 / 0.0572 | +0.0894 (8/25) | `1.39e-17` | 1.97 s |
| — | `random_noise` | No | 25/25 | 0.0438 | 0.5034 | 0.0520 | 0.0% | 12.0% | 28.0% | 0.0409 | 0.0475 | 0.0371 / 0.0557 | +0.0121 (1/25) | `0.00e+00` | 0.00 s |
| 7 | `gnm_markov` | Yes | 25/25 | 0.0405 | 0.5324 | 0.0644 | 4.0% | 12.0% | 20.0% | 0.0374 | 0.0444 | 0.0409 / 0.0398 | +1.1211 (8/25) | `4.34e-18` | 0.57 s |
| 8 | `bond_to_bond_track_a_detrended` | Yes | 25/25 | 0.0393 | 0.5413 | 0.0378 | 0.0% | 8.0% | 16.0% | 0.0345 | 0.0454 | 0.0368 / 0.0438 | +0.2634 (3/25) | `1.39e-17` | 2.30 s |
| 9 | `stt_kirchhoff` | Yes | 25/25 | 0.0369 | 0.5077 | 0.0326 | 0.0% | 0.0% | 12.0% | 0.0341 | 0.0404 | 0.0380 / 0.0349 | +0.8609 (8/25) | `0.00e+00` | 0.26 s |
| 10 | `enm_prs_track_a` | Yes | 25/25 | 0.0336 | 0.4528 | 0.0353 | 4.0% | 8.0% | 8.0% | 0.0250 | 0.0446 | 0.0308 / 0.0386 | -0.9718 (3/25) | `0.00e+00` | 0.35 s |
| 11 | `stt_kirchhoff_compliance` | No | 25/25 | 0.0293 | 0.4347 | 0.0175 | 0.0% | 4.0% | 8.0% | 0.0265 | 0.0328 | 0.0262 / 0.0347 | -1.6115 (0/25) | `0.00e+00` | 0.85 s |

### 2.2 Track B Pure Classical Leaderboard (`15` Solvers)

| Rank | Solver (`Track B Pure Classical`) | Seeded? | `ok/25` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5 Hit` | `DCA<=4A` | `DCC<=10A` | Preformed `PR` (`n=14`) | Cryptic `PR` (`n=11`) | Oligo/Mono `PR` | `C2A z` (`p<0.05`) | Inv. Drift | Runtime |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `pykvfinder` | No | 25/25 | 0.1260 | 0.7313 | 0.1406 | 28.0% | 16.0% | 40.0% | 0.0929 | 0.1682 | 0.1008 / 0.1709 | +3.7645 (13/25) | `0.00e+00` | 3.41 s |
| 2 | `autosite` | No | 25/25 | 0.1094 | 0.6887 | 0.1012 | 16.0% | 20.0% | 24.0% | 0.1348 | 0.0770 | 0.1091 / 0.1098 | +2.8977 (16/25) | `0.00e+00` | 56.92 s |
| 3 | `fpocket_volume` | No | 25/25 | 0.1089 | 0.6839 | 0.1419 | 28.0% | 28.0% | 40.0% | 0.0617 | 0.1690 | 0.1399 / 0.0538 | +3.0511 (10/25) | `0.00e+00` | 2.09 s |
| 4 | `ghecom` | No | 25/25 | 0.0785 | 0.6869 | 0.0947 | 8.0% | 12.0% | 36.0% | 0.0693 | 0.0901 | 0.0636 / 0.1048 | +2.9113 (18/25) | `0.00e+00` | 11.40 s |
| 5 | `essa_prody` | No | 21/25 | 0.0721 | 0.6491 | 0.1126 | 16.0% | 12.0% | 40.0% | 0.0618 | 0.0851 | 0.0775 / 0.0624 | +2.9951 (12/25) | `0.00e+00` | 132.05 s |
| 6 | `enm_prs_anm_detrended` | Yes | 25/25 | 0.0615 | 0.4730 | 0.0445 | 0.0% | 8.0% | 12.0% | 0.0356 | 0.0944 | 0.0486 / 0.0844 | -0.4066 (6/25) | `2.49e-15` | 14.80 s |
| 7 | `sbsmma` | Yes | 25/25 | 0.0586 | 0.5790 | 0.0602 | 4.0% | 4.0% | 28.0% | 0.0366 | 0.0865 | 0.0711 / 0.0364 | +1.3873 (13/25) | `6.28e-11` | 12.81 s |
| 8 | `bond_to_bond_bagpype` | Yes | 25/25 | 0.0583 | 0.5605 | 0.0751 | 8.0% | 8.0% | 32.0% | 0.0452 | 0.0750 | 0.0576 / 0.0596 | +1.0449 (11/25) | `0.00e+00` | 11.15 s |
| 9 | `frustratometer_awsem` | No | 24/25 | 0.0419 | 0.4759 | 0.0440 | 0.0% | 8.0% | 20.0% | 0.0263 | 0.0616 | 0.0354 / 0.0534 | +0.0313 (4/25) | `0.00e+00` | 8.51 s |
| 10 | `enm_prs_anm` | Yes | 25/25 | 0.0416 | 0.3996 | 0.0223 | 0.0% | 4.0% | 8.0% | 0.0256 | 0.0621 | 0.0248 / 0.0715 | -1.5312 (3/25) | `3.33e-15` | 13.07 s |
| 11 | `ohm_detrended` | Yes | 25/25 | 0.0387 | 0.4403 | 0.0532 | 0.0% | 12.0% | 20.0% | 0.0325 | 0.0465 | 0.0411 / 0.0344 | -0.3766 (3/25) | `0.00e+00` | 11.22 s |
| 12 | `proflex_rigidity` | No | 24/25 | 0.0314 | 0.4687 | 0.0364 | 0.0% | 4.0% | 4.0% | 0.0288 | 0.0345 | 0.0296 / 0.0345 | -0.9096 (1/25) | `0.00e+00` | 1.73 s |
| 13 | `gnm_transfer_entropy` | No | 25/25 | 0.0286 | 0.4073 | 0.0155 | 0.0% | 0.0% | 4.0% | 0.0273 | 0.0304 | 0.0252 / 0.0348 | -2.1627 (0/25) | `0.00e+00` | 1.49 s |
| 14 | `ohm` | Yes | 25/25 | 0.0286 | 0.3891 | 0.0226 | 0.0% | 0.0% | 4.0% | 0.0230 | 0.0356 | 0.0266 / 0.0320 | -1.6798 (2/25) | `0.00e+00` | 8.17 s |
| 15 | `encom_nrgten` | Yes | 25/25 | 0.0258 | 0.3366 | 0.0103 | 0.0% | 0.0% | 0.0% | 0.0253 | 0.0265 | 0.0220 / 0.0325 | -2.6750 (1/25) | `0.00e+00` | 64.73 s |

---

## 3. Pre-Registered Paired Comparisons (`m_paradigm` & `m_global = 50` Holm–Bonferroni)

All paired tests use native `evalpipe compare` (`evalpipe 0.4.0`, Protocol `v3.3`, two-pass Holm–Bonferroni, `10,000`/BCa bootstrap, `opposite_sign_cancellation` at `-0.03`, and 50/50 IPW). Verbatim from [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json).

### 3.1 Track A vs `random_noise` (`m_paradigm = 11`, `m_global = 50`) and `naive_proximity` (`m_paradigm = 11`)

| Candidate (`Track A`) | vs `random_noise` `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=11)` | `p_Holm_global (M=50)` | `r_rb` | `BCa 95% CI` | `IPW ΔPR` | Cancel? | Verdict (`vs rand`) | vs `naive_proximity` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `essa_track_a` | +0.0238 | 0.0516 | 0.4642 | 1.0000 | +0.4462 | `[+0.0050, +0.0490]` | +0.0245 | False | `NOT_SUPERIOR` | +0.0105 (0.0096, `CROSS_TRACK_UNCOMPARABLE`) |
| `rin_betweenness` | +0.0191 | 0.0318 | 0.3181 | 1.0000 | +0.4892 | `[+0.0049, +0.0426]` | +0.0203 | False | `NOT_SUPERIOR` | +0.0057 (0.0422, `CROSS_TRACK_UNCOMPARABLE`) |
| `stt_kirchhoff_detrended` | +0.0095 | 0.2002 | 0.2002 | N/A | +0.2985 | `[-0.0009, +0.0214]` | +0.0099 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0039 (1.0000, `NOT_SUPERIOR`) |
| `gnm_markov_detrended` | +0.0094 | 0.1817 | 0.1817 | N/A | +0.3108 | `[-0.0009, +0.0204]` | +0.0097 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0039 (1.0000, `NOT_SUPERIOR`) |
| `bond_to_bond_track_a` | +0.0086 | 0.5424 | 0.5424 | N/A | +0.1446 | `[-0.0046, +0.0291]` | +0.0084 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0048 (1.0000, `NOT_SUPERIOR`) |
| `enm_prs_track_a_detrended` | +0.0060 | 0.9368 | 0.9368 | N/A | +0.0215 | `[-0.0069, +0.0239]` | +0.0075 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0074 (1.0000, `NOT_SUPERIOR`) |
| `gnm_markov` | -0.0033 | 0.3810 | 0.3810 | N/A | -0.2062 | `[-0.0130, +0.0073]` | -0.0033 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0166 (1.0000, `NOT_SUPERIOR`) |
| `bond_to_bond_track_a_detrended` | -0.0045 | 0.4908 | 0.4908 | N/A | -0.1631 | `[-0.0125, +0.0013]` | -0.0042 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0178 (1.0000, `NOT_SUPERIOR`) |
| `stt_kirchhoff` | -0.0069 | 0.1014 | 0.1014 | N/A | -0.3785 | `[-0.0173, +0.0033]` | -0.0069 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0203 (1.0000, `NOT_SUPERIOR`) |
| `enm_prs_track_a` | -0.0102 | 0.0074 | 0.0074 | N/A | -0.6000 | `[-0.0198, -0.0018]` | -0.0094 | False | `CROSS_TRACK_UNCOMPARABLE` | -0.0235 (1.0000, `NOT_SUPERIOR`) |
| `stt_kirchhoff_compliance` | -0.0145 | 0.0001 | 0.0011 | 0.0051 | -0.8215 | `[-0.0254, -0.0092]` | -0.0145 | False | `NOT_SUPERIOR` | -0.0279 (0.5077, `CROSS_TRACK_UNCOMPARABLE`) |

### 3.2 Track B Pure Classical vs Track B #1 (`pykvfinder`, `0.1260`) & Voronoi Reference (`fpocket_volume`, `0.1089`) (`m_paradigm = 14`, `m_global = 50`)

| Candidate (`Track B`) | vs `pykvfinder` `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=14)` | `p_Holm_global (M=50)` | `r_rb` | `BCa 95% CI` | Verdict (`vs pykv`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `pykvfinder` | BASELINE | — | — | — | — | — | `BASELINE` | +0.0171 (1.0000, `NOT_SUPERIOR`) |
| `autosite` | -0.0167 | 0.2002 | 1.0000 | 1.0000 | -0.2985 | `[-0.0808, +0.0403]` | `NOT_SUPERIOR` | +0.0005 (1.0000, `NOT_SUPERIOR`) |
| `fpocket_volume` | -0.0171 | 0.5602 | 1.0000 | 1.0000 | -0.1385 | `[-0.0839, +0.0257]` | `NOT_SUPERIOR` | BASELINE (`BASELINE`) |
| `ghecom` | -0.0476 | 0.0296 | 0.3254 | 1.0000 | -0.4954 | `[-0.0930, -0.0173]` | `NOT_SUPERIOR` | -0.0304 (1.0000, `NOT_SUPERIOR`) |
| `essa_prody` | -0.0540 | 0.0393 | 0.3934 | 1.0000 | -0.4708 | `[-0.1176, -0.0142]` | `NOT_SUPERIOR` | -0.0368 (1.0000, `NOT_SUPERIOR`) |
| `enm_prs_anm_detrended` | -0.0646 | 0.0012 | 0.0012 | N/A | -0.7108 | `[-0.1046, -0.0120]` | `CROSS_TRACK_UNCOMPARABLE` | -0.0474 (0.0173, `CROSS_TRACK_UNCOMPARABLE`) |
| `sbsmma` | -0.0675 | 0.0025 | 0.0025 | N/A | -0.6677 | `[-0.1290, -0.0318]` | `CROSS_TRACK_UNCOMPARABLE` | -0.0503 (0.0006, `CROSS_TRACK_UNCOMPARABLE`) |
| `bond_to_bond_bagpype` | -0.0678 | 0.0004 | 0.0004 | N/A | -0.7600 | `[-0.1289, -0.0338]` | `CROSS_TRACK_UNCOMPARABLE` | -0.0506 (0.0551, `CROSS_TRACK_UNCOMPARABLE`) |
| `frustratometer_awsem` | -0.0842 | 0.0000 | 0.0001 | 0.0003 | -0.9200 | `[-0.1356, -0.0543]` | `NOT_SUPERIOR` | -0.0670 (0.0301, `NOT_SUPERIOR`) |
| `enm_prs_anm` | -0.0844 | 0.0000 | 0.0000 | N/A | -0.9323 | `[-0.1218, -0.0552]` | `CROSS_TRACK_UNCOMPARABLE` | -0.0672 (0.0006, `CROSS_TRACK_UNCOMPARABLE`) |
| `ohm_detrended` | -0.0874 | 0.0000 | 0.0000 | N/A | -0.8892 | `[-0.1507, -0.0541]` | `CROSS_TRACK_UNCOMPARABLE` | -0.0702 (0.0002, `CROSS_TRACK_UNCOMPARABLE`) |
| `proflex_rigidity` | -0.0947 | 0.0000 | 0.0000 | 0.0001 | -0.9385 | `[-0.1589, -0.0603]` | `NOT_SUPERIOR` | -0.0775 (0.0001, `NOT_SUPERIOR`) |
| `gnm_transfer_entropy` | -0.0974 | 0.0000 | 0.0001 | 0.0006 | -0.8954 | `[-0.1627, -0.0611]` | `NOT_SUPERIOR` | -0.0803 (0.0007, `NOT_SUPERIOR`) |
| `ohm` | -0.0975 | 0.0000 | 0.0000 | N/A | -0.9938 | `[-0.1635, -0.0635]` | `CROSS_TRACK_UNCOMPARABLE` | -0.0803 (0.0000, `CROSS_TRACK_UNCOMPARABLE`) |
| `encom_nrgten` | -0.1002 | 0.0000 | 0.0000 | N/A | -0.9200 | `[-0.1637, -0.0639]` | `CROSS_TRACK_UNCOMPARABLE` | -0.0831 (0.0000, `CROSS_TRACK_UNCOMPARABLE`) |

### 3.3 Distance-Detrending Ablation Pairs (`m = 6`, Holm–Bonferroni)

| Detrended Variant | Raw Baseline | `ΔPR-AUC` | `p_two-sided` | `p_Holm (m=6)` | `r_rb` | `ΔAUROC` | `p_Holm AUROC (m=6)` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `stt_kirchhoff_detrended` | `stt_kirchhoff` | +0.0164 | 0.0020 | 0.0054 | +0.6800 | +0.0753 | 0.0589 |
| `gnm_markov_detrended` | `gnm_markov` | +0.0127 | 0.0018 | 0.0054 | +0.6862 | +0.0657 | 0.0824 |
| `bond_to_bond_track_a_detrended` | `bond_to_bond_track_a` | -0.0130 | 0.1073 | 0.1073 | -0.3723 | +0.0002 | 0.8325 |
| `enm_prs_track_a_detrended` | `enm_prs_track_a` | +0.0162 | 0.0001 | 0.0006 | +0.8215 | +0.0585 | 0.0529 |
| `enm_prs_anm_detrended` | `enm_prs_anm` | +0.0198 | 0.0002 | 0.0011 | +0.7908 | +0.0734 | 0.0529 |
| `ohm_detrended` | `ohm` | +0.0101 | 0.0003 | 0.0011 | +0.7785 | +0.0512 | 0.0824 |

---

## 4. Synthetic `R1 -> R3` Resolution Degradation (`n = 25`) & `aux_rigid_negatives` (`n = 14`) Calibration

Verbatim from [classical_tier1_ablations.json](../results/classical_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json). Seeded solvers (`uses_orthosteric_seed = True`) are strictly reported as `N/A (seed_required)` on unseeded rigid negatives and co-report a secondary deterministic 12-residue BFS pseudo-seed diagnostic.

| Solver | `R3` Policy | `R3 ok/25` | `R1` PR-AUC | `R3` PR-AUC | `ΔPR (R3-R1)` | `Z_spatial` SepAUROC | `log(N_surf)` Res. SepAUROC | Adaptive FAR | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `random_noise` | `native_ca` | N/A | 0.0438 | N/A | N/A | 0.4114 | 0.6400 | 57.1% | — |
| `naive_proximity` | `native_ca` | N/A | 0.0571 | N/A | N/A | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.8286, Res=0.6343, FAR=0.0% |
| `stt_kirchhoff` | `native_ca` | 25/25 | 0.0369 | 0.0344 | -0.0025 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.5257, Res=0.4429, FAR=35.7% |
| `stt_kirchhoff_compliance` | `native_ca` | 25/25 | 0.0293 | 0.0290 | -0.0003 | 0.6029 | 0.5514 | 50.0% | — |
| `gnm_markov` | `native_ca` | 25/25 | 0.0405 | 0.0377 | -0.0028 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.6286, Res=0.4029, FAR=42.9% |
| `bond_to_bond_track_a` | `native_ca` | 25/25 | 0.0524 | 0.0571 | +0.0047 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.5143, Res=0.4457, FAR=57.1% |
| `enm_prs_track_a` | `native_ca` | 25/25 | 0.0336 | 0.0349 | +0.0013 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.4743, Res=0.2343, FAR=35.7% |
| `essa_track_a` | `native_ca` | 25/25 | 0.0676 | 0.0679 | +0.0003 | 0.6686 | 0.4886 | 7.1% | — |
| `rin_betweenness` | `native_ca` | 25/25 | 0.0629 | 0.0645 | +0.0017 | 0.6143 | 0.4057 | 35.7% | — |
| `bond_to_bond_bagpype` | `native_ca` | 25/25 | 0.0583 | 0.0571 | -0.0012 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.5314, Res=0.3743, FAR=28.6% |
| `enm_prs_anm` | `native_ca` | 25/25 | 0.0416 | 0.0416 | +0.0000 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.4571, Res=0.3400, FAR=50.0% |
| `essa_prody` | `native_ca` | 25/25 | 0.0721 | 0.0679 | -0.0041 | 0.5743 | 0.6029 | 21.4% | — |
| `sbsmma` | `native_ca` | 25/25 | 0.0586 | 0.0586 | +0.0000 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.6429, Res=0.6743, FAR=0.0% |
| `ohm` | `native_ca` | 25/25 | 0.0286 | 0.0631 | +0.0345 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.5429, Res=0.7200, FAR=42.9% |
| `frustratometer_awsem` | `unsupported` | 0/25 | 0.0419 | 0.0000 | -0.0419 | 0.6786 | 0.4057 | 21.4% | — |
| `fpocket_volume` | `unsupported` | 0/25 | 0.1089 | 0.0000 | -0.1089 | 0.5800 | 0.4800 | 64.3% | — |
| `ghecom` | `unsupported` | 0/25 | 0.0785 | 0.0000 | -0.0785 | 0.7371 | 0.5400 | 57.1% | — |
| `encom_nrgten` | `native_ca` | 25/25 | 0.0258 | 0.0290 | +0.0032 | N/A (seed_required) | N/A (seed_required) | N/A (seed_required) | Z=0.4771, Res=0.2086, FAR=57.1% |
| `pykvfinder` | `unsupported` | 0/25 | 0.1260 | 0.0000 | -0.1260 | 0.4786 | 0.4543 | 35.7% | — |
| `autosite` | `unsupported` | 0/25 | 0.1094 | 0.0000 | -0.1094 | 0.6943 | 0.5000 | 14.3% | — |
| `proflex_rigidity` | `unsupported` | 0/25 | 0.0314 | 0.0000 | -0.0314 | 0.7357 | 0.7200 | 21.4% | — |
| `gnm_transfer_entropy` | `native_ca` | 25/25 | 0.0286 | 0.0290 | +0.0003 | 0.6629 | 0.4714 | 35.7% | — |
