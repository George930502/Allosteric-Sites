# Classical Physics, Graph Theory & Geometry Baselines — Benchmark Report (`evalpipe Protocol v3.4`, `v1.2`)

> **Status:** `V1.2_LOCKED` (`HARNESS_VERSION = 0.5.0` | `evalpipe Protocol v3.4` | `27 / 27` Solvers `25/25 ok` & `SE(3) + Permutation` Invariant | `25 / 25` Pure Classical + `2` Sanity Controls `uses_external_ml = False`)  
> **Scope & Provenance:** Complete unified benchmark of **15 peer-reviewed pure-classical papers** (**27 solvers**: `2` Track A sanity controls, `7` standard + `4` detrended Track A Pure Classical, and `12` standard + `2` detrended Track B Pure Classical) spanning 4 active pure-classical physics modules (`graph_diffusion`, `elastic_networks`, `percolation_rigidity`, `cavity_geometry`). Evaluated strictly on locked `v1.2` `tier1_dev` (`n = 25`, `N_eff = 24`: `16` preformed, `9` cryptic; `14` oligomeric, `11` monomeric; `25` all-atom `Tier R1`, `0` native `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, CPU-progress watchdog `stall_timeout_sec = 300.0` / `timeout_sec = 7200.0`, `verify_invariance = True`; `0` access to locked holdout or challenge tiers).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` `v1.2` SHA-256 `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c` (`git_commit_sha = d8ebf9e`) | Compact Verified Results (`<= 250 KB`): [classical_tier1_summary.json](../results/classical_tier1_summary.json), [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json), [classical_tier1_ablations.json](../results/classical_tier1_ablations.json), [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Sibling Reports: [traditional_ml.md](traditional_ml.md), [deep_learning.md](deep_learning.md), [hybrid_methods.md](hybrid_methods.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).  
> **Taxonomy & Day-1 Fidelity Dispositions (`v1.2` Option C Purity):** Per the Stage A adversarial audit (`NR-007`), the wrapper-defined DCCM readout baseline that lacked a published allosteric site scoring formula was retired under Option C strict methodological purity (full post-mortem permanently logged in [negative_results.md](../negative_results.md) `NR-007`, alongside `STRESS` in `NR-006`). Two pure-engineering fixes resolved all remaining classical edge cases: (i) **`frustratometer_awsem`** now inverts upstream `np.unique` lexicographical chain indexing in `write_5adens` (`25/25 ok`, `0` degenerate drops, exact `0.00e+00` SE(3) drift), and (ii) **`essa_prody`** completes `25/25 ok` (`0` timeouts) under the `evalpipe 0.5.0` CPU-progress watchdog (`7,200 s` ceiling). `fpocket` (`HEADER 0` PLS) remains in [traditional_ml.md](traditional_ml.md), while pure geometric Voronoi alpha-sphere volume `fpocket_volume` remains here.

---

## Executive Summary

1. **Locked Track A Classical Ceiling (`11` Solvers + `2` Controls, `0 / 11` `SUPERIOR`):** All 13 Track A solvers complete **`25 / 25`** targets (`0.0%` failure) on the identical canonical `GraphBundle(beta = 0.5)` with `13 / 13` `SE(3) + Permutation` invariance passes (`max_abs_score_drift <= 4.26e-14`). Unconditioned **`essa_track_a`** leads Track A at **`PR-AUC = 0.0770`**, **`AUROC = 0.5887`**, **`max-JI@5 = 0.1036`**, **`Top-5 = 16.0%`** (Sym-Collapsed `16.0%`), **`DCC <= 10 Å = 24.0%`** (vs `random_noise` `0.0546`: `ΔPR-AUC = +0.0223`, `p_1sided = 0.0865`, `p_Holm (m=11) = 0.8648`, `NOT_SUPERIOR`). **`rin_betweenness`** ranks #2 (`PR-AUC = 0.0757`, `AUROC = 0.5859`, `p_1sided = 0.0137`, `p_Holm (m=11) = 0.1511`, `NOT_SUPERIOR`). All 8 seeded Track A solvers are cleanly flagged `SEED_REGIME_UNCOMPARABLE` against unseeded `random_noise`, and **`0 / 11`** achieve `SUPERIOR` against either `random_noise` or `naive_proximity` (`0.0879`).
2. **Locked Track B Pure Classical Ceiling (`14` Solvers, `100%` Completion, `0 / 13` `SUPERIOR` vs `pykvfinder`):** Every Track B classical solver completes **`25 / 25` (`100.0%`)** targets (`0` stalls, `0` compute ceilings, `0` crashes, `0` degenerates), led by the four all-atom cavity-geometry predictors:
   - **#1 Pure Classical Champion:** **`pykvfinder`** (`PR-AUC = 0.1468`, **`AUROC = 0.6977`**, **`max-JI@5 = 0.1706`**, **`Top-5 = 28.0%`** [Sym-Collapsed `28.0%`], Native-Pocket JI@5 `0.1949 (21/25)`, `DCA = 28.0%`, `DCC = 44.0%`, Preformed `0.1106`, Cryptic **`0.2111`**, median RT `1.60 s`).
   - **#2 Pure Classical (Voronoi Reference):** **`fpocket_volume`** (`PR-AUC = 0.1304`, `AUROC = 0.6195`, `max-JI@5 = 0.1349`, `Top-5 = 24.0%`, Native-Pocket JI@5 `0.1977 (17/25)`, median RT `0.69 s`).
   - **#3 & #4 Pure Classical:** **`autosite`** (`PR-AUC = 0.1169`, `AUROC = 0.6599`, `max-JI@5 = 0.1477`, `Top-5 = 28.0%`, **#1 Classical Native-Pocket JI@5 `0.2095 (21/25)`**) and **`ghecom`** (`PR-AUC = 0.1123`, `AUROC = 0.6887`, **`DCC <= 10 Å = 48.0%`**).
   - **Uncapped & Fixed Track B Physics:** **`essa_prody`** completes `25/25 ok` (`PR-AUC = 0.0784`, `AUROC = 0.6374`, mean RT `150.0 s`), **`frustratometer_awsem`** completes `25/25 ok` (`0.0572`), and **`proflex_rigidity`** completes `25/25 ok` (`0.0394`).
3. **`R1 -> R2` Cβ & `R1 -> R3` Cα Resolution Degradation:** Stripping sidechains beyond `Cβ` (`R1 -> R2`) severely degrades all 4 cavity-geometry leaders (`pykvfinder -0.0854`, `fpocket_volume -0.0612`, `ghecom -0.0477`, `autosite -0.0251`), while backbone/Cβ elastic & frustration solvers (`sbsmma +0.0000`, `enm_prs_anm +0.0000`, `frustratometer_awsem +0.0000`) are completely invariant. Under `R1 -> R3` Cα-only degradation, all 6 all-atom Track B solvers collapse `100.0%` (`0.0000`), leaving **`sbsmma`** (`0.0883`), **`ohm`** (`0.0853`, Cα fallback), **`rin_betweenness`** (`0.0837`), and **`essa_track_a`/`essa_prody`** (`0.0663`) as the strongest Cα-resilient classical signals.
4. **Size-Matched `v1.2` `aux_rigid_negatives` Specificity (`med 776.0 aa`, `85.7%` `Asm1` Oligomers):** On size-matched `v1.2` rigid negatives, `random_noise` lands cleanly at chance (**`Z_spatial = 0.4600`**, **co-primary `Size-Resid SepAUROC = 0.4486`**, `FAR = 78.6%`). Among unseeded classical solvers, **`gnm_transfer_entropy`** (`Size-Resid = 0.7000`, `Z_spatial = 0.6971`), **`ghecom`** (`0.6514`, `FAR = 28.6%`), **`frustratometer_awsem`** (`0.6286`), **`autosite`** (`0.6057`), **`essa_track_a`** (`0.6029`), and **`stt_kirchhoff_compliance`** (`0.6029`) lead specificity; seeded solvers are reported honestly as `N/A (seed_required)` alongside 12-residue BFS pseudo-seed diagnostics. (`proflex_rigidity` records `1` genuine biophysical constant-cluster `failed_degenerate` on rigid lysozyme `RIGID_2NWD_P61626`, `runtime_sec = 0.22 s`.)

---

## 1. Pure-Classical 15-Paper Catalog & Taxonomy Purity

Every solver in this report enforces `uses_external_ml = False`, zero MD at inference, single static apo structure input, CPU-progress watchdog (`300 s` stall / `7,200 s` ceiling), and `SE(3) + Permutation` invariance (`27 / 27` PASS).

| # | Method (Author, Year) | Venue & DOI | Module (`src/allostery/classical/`) | Track(s) | Seeded? | `R3` Policy | Provenance |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :--- |
| **1** | **STT / Kirchhoff** (Ciftci & Erman, 2026) | *Phys. Biol.* — `10.1088/1478-3975/ae9e79` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes / No | `native_ca` | Closed-form $L_w^+$ (raw, detrended, 1-body compliance) |
| **2** | **GNM-Markov Hitting & Commute** (Chennubhotla & Bahar, 2007) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0030172` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes | `native_ca` | Closed-form $H_{ij}/C_{ij}$ verified vs `ProDy` |
| **3** | **Bond-to-Bond / BagPype** (Amor & Barahona, 2016) | *Nat. Commun.* — `10.1038/ncomms12477` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A & B** | Yes | `native_ca` | HiGHS LP conditional QR (Track A) + `BagPype 1.0` (Track B) |
| **4** | **RIN Betweenness Centrality** (del Sol et al., 2006) | *Mol. Syst. Biol.* — `10.1038/msb4100063` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | No | `native_ca` | Brandes shortest-path betweenness on `GraphBundle` |
| **5** | **ENM-PRS / DFI** (Atilgan, 2009; Gerek & Ozkan, 2011) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0050544` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | Yes | `native_ca` | Linear-response PRS (`source_is_row=False`, Track A & ANM) |
| **6** | **ESSA** (Kaynak, Bahar & Doruker, 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | No | `native_ca` | Strain on `GraphBundle` (Track A) + `prody.ESSA 2.4.1` (Track B; pure GNM without FPocket) |
| **7** | **SBSMMA** (Guarnera & Berezovsky, 2016) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1004678` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | `native_ca` | `25 Å` Hinsen Hessian + `11 Å` local potential + signed `+Δh` |
| **8** | **GNM Transfer Entropy** (Hacisuleyman & Erman, 2017; Fasshauer, 2026) | *Proteins* `10.1002/prot.25272`; `10.1002/prot.70187` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | No | `native_ca` | Analytical time-delayed Gaussian transfer entropy |
| **9** | **Ohm** (Wang et al., 2020) | *Nat. Commun.* — `10.1038/s41467-020-17618-2` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | Yes | `native_ca` | `dokhlab/ohm` C++20 binary (`alpha = 4.5`, `-mdist` zeroing; Cα fallback on `R3`) |
| **10** | **Frustratometer / AWSEM** (Ferreiro, 2007; Parra, 2016) | *PNAS* — `10.1073/pnas.0709915104` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | `unsupported` | `pytorch-frustratometer 0.1.0` (`5adens` configurational; exact `np.unique` chain map inversion) |
| **11** | **FIRST / ProFlex** (Jacobs et al., 2001) | *Proteins* — `10.1002/prot.1081` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | `unsupported` | `psa-lab/ProFlex 5.2` pebble game + `reduce -NOFLIP` |
| **12** | **FPocket Volume** (Le Guilloux et al., 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | `fpocket 4.2.3` pure Voronoi alpha-sphere volume (`HEADER 10`, zero ML) |
| **13** | **GHECOM** (Kawabata, 2010) | *Proteins* — `10.1002/prot.22639` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | PDBj `ghecom` pure C multiscale morphology (`-M M`) |
| **14** | **pyKVFinder** (Guerra et al., 2021) | *BMC Bioinformatics* — `10.1186/s12859-021-04519-4` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | `pyKVFinder 0.9.7` dual-probe SES cavity volume |
| **15** | **AutoSite / AutoGrid4** (Ravindranath & Sanner, 2016) | *Bioinformatics* — `10.1093/bioinformatics/btw367` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | `unsupported` | `ADFRsuite 1.0` / `AutoGrid 4.2.7` (`C/OA/HD` affinity grids) |

---

## 2. Locked `v1.2` `tier1_dev` Leaderboards (`n = 25`, `N_eff = 24`, `beta = 0.5`, `--mode full`)

All numeric cells below match [classical_tier1_summary.json](../results/classical_tier1_summary.json) verbatim under fixed-denominator `n = 25` accounting (Oracle ceiling `mean_oracle_ceiling_max_ji = 0.8546`). Control 2A uses `evalpipe 0.5.0`'s symmetry-preserving 1-patch null (`single_patch_symmetry_preserving`).

### 2.1 Track A Leaderboard (`11` Pure Classical + `2` Sanity Controls)

| Rank | Solver | Seeded? | `ok/25` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=16`) | Cry (`n=9`) | `C2A z` (`p<0.05`) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `essa_track_a` | No | 25/25 | 0.0770 | 0.5887 | 0.1036 | 16.0% (16.0%) | N/A | 16.0% | 24.0% | 0.0762 | 0.0783 | +1.1849 (0/25) | `0.00e+00` | 0.06s / 0.19s |
| 2 | `rin_betweenness` | No | 25/25 | 0.0757 | 0.5859 | 0.0862 | 0.0% (0.0%) | N/A | 12.0% | 24.0% | 0.0677 | 0.0900 | +1.0857 (0/25) | `0.00e+00` | 3.52s / 8.62s |
| 3 | `gnm_markov_detrended` | Yes | 25/25 | 0.0731 | 0.5916 | 0.0878 | 4.0% (4.0%) | N/A | 16.0% | 32.0% | 0.0595 | 0.0971 | +1.9629 (0/25) | `2.60e-18` | 0.21s / 1.01s |
| 4 | `bond_to_bond_track_a` | Yes | 25/25 | 0.0713 | 0.5523 | 0.0812 | 4.0% (4.0%) | N/A | 12.0% | 36.0% | 0.0732 | 0.0678 | +1.2296 (0/25) | `0.00e+00` | 1.20s / 2.51s |
| 5 | `stt_kirchhoff_detrended` | Yes | 25/25 | 0.0694 | 0.5713 | 0.0813 | 0.0% (0.0%) | N/A | 12.0% | 36.0% | 0.0557 | 0.0936 | +1.7205 (0/25) | `1.78e-15` | 0.20s / 1.03s |
| 6 | `gnm_markov` | Yes | 25/25 | 0.0562 | 0.5087 | 0.0616 | 0.0% (0.0%) | N/A | 16.0% | 16.0% | 0.0481 | 0.0707 | +0.7543 (0/25) | `4.34e-18` | 0.08s / 0.28s |
| 7 | `bond_to_bond_track_a_detrended` | Yes | 25/25 | 0.0512 | 0.5639 | 0.0405 | 0.0% (0.0%) | N/A | 4.0% | 16.0% | 0.0466 | 0.0592 | +0.2702 (0/25) | `1.39e-17` | 0.28s / 1.02s |
| 8 | `enm_prs_track_a_detrended` | Yes | 25/25 | 0.0483 | 0.5029 | 0.0366 | 0.0% (0.0%) | N/A | 4.0% | 20.0% | 0.0473 | 0.0501 | -0.1746 (0/25) | `1.39e-17` | 0.19s / 1.02s |
| 9 | `stt_kirchhoff` | Yes | 25/25 | 0.0469 | 0.4717 | 0.0390 | 0.0% (0.0%) | N/A | 12.0% | 16.0% | 0.0411 | 0.0573 | +0.2481 (0/25) | `0.00e+00` | 0.07s / 0.28s |
| 10 | `stt_kirchhoff_compliance` | No | 25/25 | 0.0435 | 0.4476 | 0.0283 | 4.0% (4.0%) | N/A | 8.0% | 16.0% | 0.0474 | 0.0365 | -1.4526 (0/25) | `0.00e+00` | 0.09s / 0.25s |
| 11 | `enm_prs_track_a` | Yes | 25/25 | 0.0351 | 0.3935 | 0.0194 | 0.0% (0.0%) | N/A | 4.0% | 4.0% | 0.0331 | 0.0386 | -1.9306 (0/25) | `0.00e+00` | 0.08s / 0.29s |
| — | `naive_proximity` | Yes | 25/25 | 0.0879 | 0.4804 | 0.0481 | 4.0% (4.0%) | N/A | 12.0% | 16.0% | 0.0834 | 0.0958 | +0.7187 (0/25) | `4.26e-14` | 0.00s / 0.01s |
| — | `random_noise` | No | 25/25 | 0.0546 | 0.4993 | 0.0835 | 0.0% (0.0%) | N/A | 12.0% | 36.0% | 0.0485 | 0.0655 | +0.0115 (0/25) | `0.00e+00` | 0.00s / 0.00s |

### 2.2 Track B Pure Classical Leaderboard (`14` Solvers)

| Rank | Solver | Seeded? | `ok/25` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=16`) | Cry (`n=9`) | `C2A z` (`p<0.05`) | Inv. Drift | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `pykvfinder` | No | 25/25 | 0.1468 | 0.6977 | 0.1706 | 28.0% (28.0%) | 0.1949 (21/25) | 28.0% | 44.0% | 0.1106 | 0.2111 | +3.4853 (0/25) | `0.00e+00` | 1.60s / 2.28s |
| 2 | `fpocket_volume` | No | 25/25 | 0.1304 | 0.6195 | 0.1349 | 24.0% (24.0%) | 0.1977 (17/25) | 24.0% | 36.0% | 0.1275 | 0.1355 | +2.2983 (0/25) | `0.00e+00` | 0.69s / 1.21s |
| 3 | `autosite` | No | 25/25 | 0.1169 | 0.6599 | 0.1477 | 28.0% (28.0%) | 0.2095 (21/25) | 20.0% | 40.0% | 0.1250 | 0.1024 | +2.4185 (0/25) | `0.00e+00` | 19.17s / 26.66s |
| 4 | `ghecom` | No | 25/25 | 0.1123 | 0.6887 | 0.1376 | 28.0% (16.0%) | N/A | 20.0% | 48.0% | 0.1022 | 0.1304 | +3.3701 (0/25) | `0.00e+00` | 4.93s / 6.05s |
| 5 | `enm_prs_anm_detrended` | Yes | 25/25 | 0.0912 | 0.5637 | 0.0755 | 8.0% (4.0%) | N/A | 12.0% | 24.0% | 0.0610 | 0.1449 | +1.0519 (0/25) | `2.49e-15` | 2.62s / 7.38s |
| 6 | `sbsmma` | Yes | 25/25 | 0.0883 | 0.6362 | 0.0934 | 8.0% (12.0%) | N/A | 12.0% | 40.0% | 0.0778 | 0.1069 | +1.8551 (0/25) | `6.28e-11` | 0.70s / 4.35s |
| 7 | `essa_prody` | No | 25/25 | 0.0784 | 0.6374 | 0.1109 | 8.0% (12.0%) | N/A | 8.0% | 36.0% | 0.0760 | 0.0826 | +1.9617 (0/25) | `0.00e+00` | 24.26s / 149.97s |
| 8 | `bond_to_bond_bagpype` | Yes | 25/25 | 0.0678 | 0.5702 | 0.0865 | 8.0% (8.0%) | N/A | 12.0% | 32.0% | 0.0626 | 0.0771 | +1.2012 (0/25) | `0.00e+00` | 6.94s / 8.36s |
| 9 | `enm_prs_anm` | Yes | 25/25 | 0.0625 | 0.4635 | 0.0459 | 8.0% (8.0%) | N/A | 12.0% | 16.0% | 0.0405 | 0.1016 | -0.7567 (0/25) | `3.33e-15` | 2.55s / 6.91s |
| 10 | `frustratometer_awsem` | No | 25/25 | 0.0572 | 0.4642 | 0.0534 | 0.0% (0.0%) | 0.0172 (25/25) | 8.0% | 20.0% | 0.0481 | 0.0736 | +0.0155 (0/25) | `0.00e+00` | 5.10s / 5.08s |
| 11 | `gnm_transfer_entropy` | No | 25/25 | 0.0464 | 0.4341 | 0.0274 | 4.0% (4.0%) | N/A | 4.0% | 8.0% | 0.0517 | 0.0370 | -1.5564 (0/25) | `0.00e+00` | 0.13s / 0.34s |
| 12 | `ohm_detrended` | Yes | 25/25 | 0.0444 | 0.4445 | 0.0364 | 0.0% (0.0%) | N/A | 4.0% | 8.0% | 0.0369 | 0.0577 | -0.4255 (0/25) | `0.00e+00` | 2.08s / 6.67s |
| 13 | `proflex_rigidity` | No | 25/25 | 0.0394 | 0.4520 | 0.0405 | 0.0% (0.0%) | N/A | 8.0% | 20.0% | 0.0385 | 0.0410 | -1.0962 (0/25) | `0.00e+00` | 0.61s / 0.81s |
| 14 | `ohm` | Yes | 25/25 | 0.0348 | 0.3718 | 0.0171 | 0.0% (0.0%) | N/A | 0.0% | 0.0% | 0.0293 | 0.0444 | -2.2774 (0/25) | `0.00e+00` | 2.34s / 6.18s |

---

## 3. Pre-Registered Paired Comparisons (One-Sided Superiority Holm, `m_paradigm` & `m_global = 48`)

All paired tests use native `evalpipe 0.5.0 compare` (Protocol `v3.4`: one-sided superiority step-down Holm `p_1sided`, directional `ΔAUROC >= 0` non-regression co-gate, nonparametric prevalence neutrality check, `4,000`-resample BCa CI, and `SEED_REGIME_UNCOMPARABLE` guard). Verbatim from [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json).

### 3.1 Track A vs `random_noise` (`m_paradigm = 11`, `m_global = 48`) and `naive_proximity` (`m_paradigm = 11`)

| Candidate | vs `random_noise` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=11)` | `p_Holm_global (M=48)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Prev-NP` | Verdict (`vs random_noise`) | vs `naive_proximity` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `essa_track_a` | +0.0223 | 0.0909 | 0.9086 | 1.0000 | +0.3108 | `[+0.0019, +0.0512]` | +0.0894 | True | `NOT_SUPERIOR` | -0.0109 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `rin_betweenness` | +0.0211 | 0.0137 | 0.1511 | 0.6595 | +0.5015 | `[+0.0063, +0.0414]` | +0.0866 | True | `NOT_SUPERIOR` | -0.0121 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `gnm_markov_detrended` | +0.0184 | 0.1317 | 0.1317 | N/A | +0.2615 | `[+0.0041, +0.0481]` | +0.0923 | True | `SEED_REGIME_UNCOMPARABLE` | -0.0148 (1.0000, `NOT_SUPERIOR`) |
| `bond_to_bond_track_a` | +0.0166 | 0.1436 | 0.1436 | N/A | +0.2492 | `[-0.0004, +0.0402]` | +0.0530 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0166 (1.0000, `NOT_SUPERIOR`) |
| `stt_kirchhoff_detrended` | +0.0147 | 1.0000 | 1.0000 | N/A | +0.1385 | `[+0.0014, +0.0456]` | +0.0720 | True | `SEED_REGIME_UNCOMPARABLE` | -0.0185 (1.0000, `NOT_SUPERIOR`) |
| `gnm_markov` | +0.0016 | 1.0000 | 1.0000 | N/A | -0.2369 | `[-0.0098, +0.0241]` | +0.0094 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0316 (1.0000, `NOT_SUPERIOR`) |
| `bond_to_bond_track_a_detrended` | -0.0035 | 1.0000 | 1.0000 | N/A | -0.1692 | `[-0.0114, +0.0039]` | +0.0645 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0367 (1.0000, `NOT_SUPERIOR`) |
| `enm_prs_track_a_detrended` | -0.0063 | 1.0000 | 1.0000 | N/A | -0.3108 | `[-0.0181, +0.0050]` | +0.0036 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0396 (1.0000, `NOT_SUPERIOR`) |
| `stt_kirchhoff` | -0.0077 | 1.0000 | 1.0000 | N/A | -0.4523 | `[-0.0180, +0.0042]` | -0.0277 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0409 (1.0000, `NOT_SUPERIOR`) |
| `stt_kirchhoff_compliance` | -0.0111 | 1.0000 | 1.0000 | 1.0000 | -0.5815 | `[-0.0246, +0.0081]` | -0.0517 | False | `NOT_SUPERIOR` | -0.0444 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `enm_prs_track_a` | -0.0196 | 1.0000 | 1.0000 | N/A | -0.8523 | `[-0.0304, -0.0116]` | -0.1058 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0528 (1.0000, `NOT_SUPERIOR`) |

### 3.2 Track B Pure Classical vs `pykvfinder` (`m_paradigm = 13`, `m_global = 48`) and `fpocket_volume` (`m_paradigm = 13`)

| Candidate | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=13)` | `p_Holm_global (M=48)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `Prev-NP` | Verdict (`vs pykvfinder`) | vs `fpocket_volume` `ΔPR-AUC` (`p_Holm`, Verdict) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `fpocket_volume` | -0.0164 | 1.0000 | 1.0000 | 1.0000 | -0.2308 | `[-0.0805, +0.0296]` | -0.0782 | False | `NOT_SUPERIOR` | — |
| `autosite` | -0.0299 | 1.0000 | 1.0000 | 1.0000 | -0.3046 | `[-0.0919, +0.0080]` | -0.0378 | False | `NOT_SUPERIOR` | -0.0135 (1.0000, `NOT_SUPERIOR`) |
| `ghecom` | -0.0345 | 1.0000 | 1.0000 | 1.0000 | -0.1938 | `[-0.1032, +0.0080]` | -0.0090 | False | `NOT_SUPERIOR` | -0.0181 (1.0000, `NOT_SUPERIOR`) |
| `enm_prs_anm_detrended` | -0.0556 | 1.0000 | 1.0000 | N/A | -0.4462 | `[-0.1165, -0.0036]` | -0.1340 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0392 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `sbsmma` | -0.0585 | 1.0000 | 1.0000 | N/A | -0.3538 | `[-0.1421, -0.0028]` | -0.0615 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0421 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `essa_prody` | -0.0685 | 1.0000 | 1.0000 | 1.0000 | -0.5323 | `[-0.1414, -0.0244]` | -0.0602 | False | `NOT_SUPERIOR` | -0.0520 (1.0000, `NOT_SUPERIOR`) |
| `bond_to_bond_bagpype` | -0.0790 | 1.0000 | 1.0000 | N/A | -0.5508 | `[-0.1587, -0.0328]` | -0.1275 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0626 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `enm_prs_anm` | -0.0843 | 1.0000 | 1.0000 | N/A | -0.7662 | `[-0.1439, -0.0480]` | -0.2342 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0679 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `frustratometer_awsem` | -0.0896 | 1.0000 | 1.0000 | 1.0000 | -0.7785 | `[-0.1668, -0.0464]` | -0.2335 | False | `NOT_SUPERIOR` | -0.0732 (1.0000, `NOT_SUPERIOR`) |
| `gnm_transfer_entropy` | -0.1004 | 1.0000 | 1.0000 | 1.0000 | -0.7231 | `[-0.1838, -0.0481]` | -0.2635 | False | `NOT_SUPERIOR` | -0.0840 (1.0000, `NOT_SUPERIOR`) |
| `ohm_detrended` | -0.1024 | 1.0000 | 1.0000 | N/A | -0.8215 | `[-0.1836, -0.0578]` | -0.2532 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0860 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |
| `proflex_rigidity` | -0.1074 | 1.0000 | 1.0000 | 1.0000 | -0.8892 | `[-0.1898, -0.0631]` | -0.2456 | False | `NOT_SUPERIOR` | -0.0910 (1.0000, `NOT_SUPERIOR`) |
| `ohm` | -0.1120 | 1.0000 | 1.0000 | N/A | -0.9938 | `[-0.1932, -0.0668]` | -0.3259 | False | `SEED_REGIME_UNCOMPARABLE` | -0.0956 (1.0000, `SEED_REGIME_UNCOMPARABLE`) |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 25`) and `aux_rigid_negatives` Specificity (`n = 14`)

Verbatim from [classical_tier1_ablations.json](../results/classical_tier1_ablations.json) and [rigid_negatives_calibration.json](../results/rigid_negatives_calibration.json). Co-primary `Size-Resid SepAUROC` regresses `Z_spatial ~ 1 + log(N_surf)` across positives + negatives.

| Solver | `R3` Policy | `R1->R2` (`ok/25`: PR / `ΔPR`) | `R1->R3` (`ok/25`: PR / `ΔPR`) | `Z_spatial` SepAUROC | **Size-Resid SepAUROC** | Adaptive FAR (`n/14`) | Seeded 12-Res BFS Pseudo-Seed Diagnostic |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `pykvfinder` | `unsupported` | 25/25: 0.0614 (-0.0854) | 0/25: 0.0000 (-0.1468) | 0.4914 | **0.5200** | 42.9% (6/14) | — |
| `fpocket_volume` | `unsupported` | 25/25: 0.0692 (-0.0612) | 0/25: 0.0000 (-0.1304) | 0.5214 | **0.5114** | 78.6% (11/14) | — |
| `autosite` | `unsupported` | 25/25: 0.0918 (-0.0251) | 0/25: 0.0000 (-0.1169) | 0.5829 | **0.6057** | 57.1% (8/14) | — |
| `ghecom` | `unsupported` | 25/25: 0.0647 (-0.0477) | 0/25: 0.0000 (-0.1123) | 0.6571 | **0.6514** | 28.6% (4/14) | — |
| `sbsmma` | `native_ca` | 25/25: 0.0883 (+0.0000) | 25/25: 0.0883 (+0.0000) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.2857, SizeRes=0.2914, FAR=78.6% |
| `essa_prody` | `native_ca` | — | 25/25: 0.0663 (-0.0121) | 0.5200 | **0.5514** | 71.4% (10/14) | — |
| `essa_track_a` | `native_ca` | 25/25: 0.0678 (-0.0091) | 25/25: 0.0663 (-0.0107) | 0.6057 | **0.6029** | 42.9% (6/14) | — |
| `rin_betweenness` | `native_ca` | — | 25/25: 0.0837 (+0.0079) | 0.4600 | **0.5057** | 57.1% (8/14) | — |
| `bond_to_bond_track_a` | `native_ca` | — | 25/25: 0.0725 (+0.0013) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.4457, SizeRes=0.4914, FAR=21.4% |
| `bond_to_bond_bagpype` | `native_ca` | 25/25: 0.0569 (-0.0110) | 25/25: 0.0725 (+0.0047) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.3829, SizeRes=0.3914, FAR=100.0% |
| `enm_prs_anm` | `native_ca` | 25/25: 0.0625 (+0.0000) | 25/25: 0.0625 (+0.0000) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.3457, SizeRes=0.3800, FAR=57.1% |
| `frustratometer_awsem` | `unsupported` | 25/25: 0.0572 (+0.0000) | 0/25: 0.0000 (-0.0572) | 0.6086 | **0.6286** | 42.9% (6/14) | — |
| `gnm_markov` | `native_ca` | 25/25: 0.0542 (-0.0020) | 25/25: 0.0668 (+0.0105) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.3571, SizeRes=0.3714, FAR=71.4% |
| `stt_kirchhoff` | `native_ca` | 25/25: 0.0476 (+0.0006) | 25/25: 0.0596 (+0.0127) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.3486, SizeRes=0.3429, FAR=64.3% |
| `gnm_transfer_entropy` | `native_ca` | 25/25: 0.0439 (-0.0025) | 25/25: 0.0446 (-0.0018) | 0.6971 | **0.7000** | 42.9% (6/14) | — |
| `stt_kirchhoff_compliance` | `native_ca` | — | 25/25: 0.0456 (+0.0021) | 0.6114 | **0.6029** | 92.9% (13/14) | — |
| `proflex_rigidity` | `unsupported` | — | 0/25: 0.0000 (-0.0394) | 0.5086 | **0.5229** | 35.7% (5/14) | — |
| `enm_prs_track_a` | `native_ca` | — | 25/25: 0.0369 (+0.0018) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.3686, SizeRes=0.3914, FAR=64.3% |
| `ohm` | `native_ca` | 25/25: 0.0365 (+0.0018) | 25/25: 0.0853 (+0.0505) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.2943, SizeRes=0.3057, FAR=92.9% |
| `naive_proximity` | `native_ca` | — | — | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.6486, SizeRes=0.7114, FAR=7.1% |
| `random_noise` | `native_ca` | — | — | 0.4600 | **0.4486** | 78.6% (11/14) | — |
