# Classical Physics, Graph Theory & Geometry Baselines — Benchmark Report (`evalpipe Protocol v3.2`, `v1.0`)

> **Status:** `V1.0_LOCKED` (`HARNESS_VERSION = 0.3.0` | `evalpipe Protocol v3.2` | `29 / 30` Solvers `SE(3) + Permutation` Invariant¹ | `30 / 30` Pure Physics/Geometry `uses_external_ml = False`)  
> **Scope & Provenance:** Complete unified benchmark of **18 peer-reviewed pure-classical papers** (**30 solvers**: `2` Track A sanity controls, `7` standard + `4` detrended Track A, and `15` standard + `2` detrended Track B Pure Classical) spanning 5 pure-classical physics modules (`graph_diffusion`, `elastic_networks`, `percolation_rigidity`, `cavity_geometry`, `conformational_modes`). Evaluated strictly on locked `v1.0` `tier1_dev` (`n = 25`, `N_eff = 25`: `7` cryptic, `18` preformed; `13` oligomeric, `12` monomeric; `20` all-atom `Tier R1`, `5` Cα-only `Tier R3`; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `timeout_sec = 900.0`, `verify_invariance = True`; `0` access to holdout tiers `tier2_holdout` or `tier3_challenge`).  
> **Locked Manifest & Machine-Readable Results:** `tier1_dev` SHA-256 `82b02316336d498f5a15328b18babc5283a1727d9c30dada02ce9bb862fcaa9c` (`git_commit_sha = cfe291d`) | Compact Verified Results (`<= 250 KB`): [classical_tier1_summary.json](../results/classical_tier1_summary.json), [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json), [classical_tier1_ablations.json](../results/classical_tier1_ablations.json) | Protocol: [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) | Negative-Results Ledger: [negative_results.md](../negative_results.md).  
> **Taxonomy Hygiene (`v1.0` D4/D5):** `fpocket` (`HEADER 0` PLS pocket score) was reclassified to Traditional ML (`experiments/benchmarks/traditional_ml.md`) and replaced here by pure geometric Voronoi alpha-sphere volume **`fpocket_volume`** (`uses_external_ml = False`). `covib_allatom_zigzag_fpocket` is quarantined per `NR-005` in [negative_results.md](../negative_results.md). Two pure-classical elastic-network methods—**Binding Leverage** (`binding_leverage_stress`, Mitternacht & Berezovsky 2011) and **GNM Transfer Entropy** (`gnm_transfer_entropy`, Hacisuleyman & Erman 2017; Hacisuleyman & Fasshauer 2026)—were onboarded in Wave 2.  
> **Raw Per-Solver Runs (local, gitignored):** `outputs/benchmarks/classical/runs/{solver}_tier1_full.json` (`30` full `evalpipe` JSONs) and `outputs/benchmarks/classical/rigid_negatives_classical.json`.

> ¹ `essa_prody` passed invariance on `4AVA_4AVB_CMP` with exact `0.0` drift (`max_abs_score_drift = 0.0`) but hit the internal `300 s` `run_essa.py` subprocess timeout on 4-chain tetramer `3ZZF_3ZZH_ARG`, yielding `invariance_passed = False`. All other `29 / 30` solvers passed with worst-case drift `<= 2.74e-10`.

---

## Executive Summary

1. **Locked Track A Classical Ceiling (`11` Solvers + `2` Controls, `0 / 11` `SUPERIOR`):** All 13 Track A solvers complete **`25 / 25`** targets (`0.0%` failure) on the identical canonical `GraphBundle(beta = 0.5)`. Unconditioned **`essa_track_a`** leads Track A at **`PR-AUC = 0.0618`**, **`AUROC = 0.6270`**, **`max-JI@5 = 0.0945`**, **`Top-5 (JI >= 0.25) = 4.0%`**, significantly outperforming `random_noise` (`0.0382 / 0.5157`) in Wilcoxon rank-sum (`p_Holm = 0.0416`, `r_rb = +0.6431`, `BCa 95% CI [+0.0102, +0.0582]`) and `AUROC` (`Δ = +0.1112`, `p_Holm = 0.0223`), yet falling short of the `evalpipe` `SUPERIOR` gate (`ΔPR-AUC = +0.0236 < 0.0300` minimum effect size). **`rin_betweenness`** ranks #2 (`PR-AUC = 0.0562`, `AUROC = 0.5865`, `max-JI@5 = 0.0786`, `Top-5 = 4.0%`). **`0 / 11`** Track A solvers achieve `SUPERIOR` against `random_noise` or `naive_proximity` (`0.0312 / 0.4800`).
2. **Locked Track B Pure Classical Ceiling (`17` Solvers, `0 / 16` `SUPERIOR` vs `fpocket_volume`):** Across all 17 zero-ML Track B solvers evaluated on `v1.0` `tier1_dev` (`n = 25`, including `5` native `Tier R3` Cα-only targets):
   - **#1 Pure Classical Leader (Track B Anchor):** **`fpocket_volume`** (`PR-AUC = 0.1203`, `AUROC = 0.6994`, `max-JI@5 = 0.1562`, `Top-5 JI>=0.25 = 36.0%`, `Preformed = 0.1394 / 0.7367`, `Cryptic = 0.0710 / 0.6035`, `ok = 20/25` with `5` expected `R3` failures).
   - **#2 Pure Classical & #1 Cryptic / Monomeric Leader:** **`pykvfinder`** (`PR-AUC = 0.1100`, `AUROC = 0.6969`, `max-JI@5 = 0.1413`, `Top-5 = 28.0%`, **Cryptic `PR-AUC = 0.1167`**, **Monomeric `PR-AUC = 0.1683`**, `ok = 20/25`).
   - **#3 Pure Classical:** **`autosite`** (`uses_force_field = True`, AutoGrid4 affinity grids: `PR-AUC = 0.0895`, `AUROC = 0.6433`, `max-JI@5 = 0.1092`, `Top-5 = 24.0%`, `ok = 20/25`).
   - **#4 Pure Classical:** **`ghecom`** (`PR-AUC = 0.0660`, `AUROC = 0.6603`, `max-JI@5 = 0.0794`, `Top-5 = 12.0%`, `ok = 20/25`).
   - **#5 Pure Classical (#1 Non-Cavity Physics Solver):** **`essa_prody`** (`PR-AUC = 0.0619`, `AUROC = 0.6083`, `max-JI@5 = 0.0819`, `Top-5 = 4.0%`, `ok = 21/25`, `4` large-assembly `R1` timeouts).
   - **Wave 2 Newly Onboarded Solvers:** **`binding_leverage_stress`** ranks #6 Track B (`PR-AUC = 0.0559`, `AUROC = 0.4776`, `max-JI@5 = 0.0730`, `Top-5 = 8.0%`, `25/25 ok`), ahead of **`sbsmma`** (#7, `0.0530 / 0.5894`, `25/25 ok`); **`gnm_transfer_entropy`** ranks #12 (`PR-AUC = 0.0326`, `AUROC = 0.4034`, `25/25 ok`).
3. **100% `Tier R3` Collapse of All-Atom Track B Leaders:** Under Protocol §3.6 synthetic `R1 -> R3` Cα-only degradation (`n = 25`), all **6** all-atom cavity/rigidity/frustration solvers (`fpocket_volume`, `pykvfinder`, `autosite`, `ghecom`, `proflex_rigidity`, `frustratometer_awsem`) fail `100.0%` (`PR-AUC = 0.0000`, `AUROC = 0.5000`). In contrast, graph/Cα-native **`rin_betweenness`** (`0.0736 / 0.6218`), **`essa_track_a`** / **`essa_prody`** (`0.0673 / 0.6296`), **`binding_leverage_stress`** (`0.0559 / 0.4776`), **`ohm`** (`0.0541 / 0.5287`), and **`sbsmma`** (`0.0530 / 0.5894`) maintain `0.0%` failure.
4. **Distance-Detrending & `aux_rigid_negatives` (`n = 14`) Calibration Findings:** PAVA distance-detrending significantly improves raw orthosteric propagators (`ohm` `p_Holm = 0.0109`, `enm_prs_track_a` `p_Holm = 0.0135`, `enm_prs_anm` `p_Holm = 0.0185`), while `bond_to_bond_track_a` (`ΔPR-AUC = -0.0001`, `p_Holm = 1.0000`) confirms native conditional quantile regression already eliminates proximity bias. On `aux_rigid_negatives` (`n = 14`), unseeded cavity finders achieve strong separation (`pykvfinder` `Top1-AUROC = 0.7557`, `fpocket_volume` `0.7414`, `autosite` `0.7186`, all `FAR = 0.0%`), **but `random_noise` exposes a critical extreme-value protein-size confounder (`Top1-AUROC = 0.9343`, `FAR = 0.0%`)** because `tier1_dev` proteins are larger than the compact rigid-negative folds.

---

## 1. Pure-Classical 18-Paper Catalog & Taxonomy Purity

Every solver in this report enforces `uses_external_ml = False`, zero MD at inference, single static apo structure input, and zero external MSA/conservation databases.

| # | Method (Author, Year) | Venue & DOI | Module (`src/allostery/classical/`) | Track(s) | Seeded? | Force Field? | `R3` Policy | Code / Package Provenance |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| **1** | **STT / Kirchhoff** (Ciftci & Erman 2026) | *Phys. Biol.* — `10.1088/1478-3975/ae9e79` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes / No | No | `native` | Closed-form $L_w^+$ (3 variants: raw, detrended, 1-body compliance) |
| **2** | **GNM-Markov Hitting & Commute** (Chennubhotla & Bahar 2007) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0030172` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | Yes | No | `native` | Exact closed-form $H_{ij}/C_{ij}$ verified vs `ProDy` |
| **3** | **Bond-to-Bond / BagPype** (Amor & Barahona 2016) | *Nat. Commun.* — `10.1038/ncomms12477` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A & B** | Yes | No | `native` / `fallback` | HiGHS LP conditional QR (Track A) + `BagPype 1.0` (Track B) |
| **4** | **RIN Betweenness Centrality** (del Sol et al. 2006) | *Mol. Syst. Biol.* — `10.1038/msb4100063` | [graph_diffusion.py](../../src/allostery/classical/graph_diffusion.py) | **A** | No | No | `native` | Brandes shortest-path betweenness centrality on `GraphBundle` |
| **5** | **ENM-PRS / DFI** (Atilgan 2009; Gerek & Ozkan 2011) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.0050544` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | Yes | No | `native` | Linear-response PRS (`source_is_row=False`, Track A & ANM) |
| **6** | **ESSA** (Kaynak, Bahar & Doruker 2020) | *Comput. Struct. Biotechnol. J.* — `10.1016/j.csbj.2020.06.020` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **A & B** | No | No | `native` / `fallback` | Strain on `GraphBundle` (Track A) + `prody.ESSA 2.4.1` (Track B) |
| **7** | **SBSMMA** (Guarnera & Berezovsky 2016) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1004678` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | No | `native` | `25 Å` Hinsen Hessian + `11 Å` local potential + signed `+Δh` |
| **8** | **EnCoM / NRGTEN** (Frappier & Najmanovich 2014; Mailhot 2021) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1003569` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | No | `fallback` | `nrgten 1.2.9` + `pyvcon 1.0.2` (`ANM` fallback on `R3`) |
| **9** | **Bio3D NMA + CNA** (Grant 2006; Skjærven et al. 2014) | *BMC Bioinformatics* — `10.1186/s12859-014-0399-6` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | Yes | No | `native` | CRAN `bio3d 2.4.5` + `igraph 2.3.4` (`R 4.5.3`) |
| **10** | **Binding Leverage** *(New Wave 2)* (Mitternacht & Berezovsky 2011) | *PLoS Comput. Biol.* — `10.1371/journal.pcbi.1002148` | [conformational_modes.py](../../src/allostery/classical/conformational_modes.py) | **B** | No | No | `native` | Pure Cα-ANM probe-docking strain (`binding_leverage_stress`) |
| **11** | **GNM Transfer Entropy** *(New Wave 2)* (Hacisuleyman & Erman 2017; Hacisuleyman & Fasshauer 2026) | *Proteins* 2017 — `10.1002/prot.25272`; *Proteins* 2026 — `10.1002/prot.70187` | [elastic_networks.py](../../src/allostery/classical/elastic_networks.py) | **B** | No | No | `native` | Analytical time-delayed Gaussian transfer entropy (`gnm_transfer_entropy`) |
| **12** | **Ohm** (Wang et al. 2020) | *Nat. Commun.* — `10.1038/s41467-020-17618-2` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | Yes | No | `fallback` | `dokhlab/ohm` C++20 binary (`alpha = 4.5`, `-mdist` zeroing) |
| **13** | **Frustratometer / AWSEM** (Ferreiro 2007; Parra 2016) | *PNAS* — `10.1073/pnas.0709915104` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | **Yes** (`AWSEM`) | `incompatible` | `pytorch-frustratometer 0.1.0` (`5adens` configurational) |
| **14** | **FIRST / ProFlex** (Jacobs et al. 2001) | *Proteins* — `10.1002/prot.1081` | [percolation_rigidity.py](../../src/allostery/classical/percolation_rigidity.py) | **B** | No | No | `incompatible` | `psa-lab/ProFlex 5.2` pebble game + `reduce -NOFLIP` |
| **15** | **FPocket Volume** (Le Guilloux et al. 2009) | *BMC Bioinformatics* — `10.1186/1471-2105-10-168` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | No | `incompatible` | `fpocket 4.2.3` pure Voronoi alpha-sphere volume (zero fitted weights) |
| **16** | **GHECOM** (Kawabata 2010) | *Proteins* — `10.1002/prot.22639` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | No | `incompatible` | PDBj `ghecom` pure C multiscale morphology (`-M M`) |
| **17** | **pyKVFinder** (Guerra et al. 2021) | *BMC Bioinformatics* — `10.1186/s12859-021-04519-4` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | No | `incompatible` | `pyKVFinder 0.9.7` dual-probe SES grid |
| **18** | **AutoSite / AutoGrid4** (Ravindranath & Sanner 2016) | *Bioinformatics* — `10.1093/bioinformatics/btw367` | [cavity_geometry.py](../../src/allostery/classical/cavity_geometry.py) | **B** | No | **Yes** (`AD4`) | `incompatible` | `ADFRsuite 1.0` / `AutoGrid 4.2.7` (`C/OA/HD` affinity grids) |

---

## 2. Locked `v1.0` `tier1_dev` Leaderboards (`n = 25`, `N_eff = 25`, `beta = 0.5`, `--mode full`)

All numeric cells below match [classical_tier1_summary.json](../results/classical_tier1_summary.json) and [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json) verbatim. Failed targets (`R3` incompatibility or timeout) receive `PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@5 = 0.0` under Protocol v3.2 fixed-denominator accounting.

### 2.1 Track A Leaderboard (`11` Classical + `2` Sanity Controls)

All 13 Track A solvers execute on the identical canonical `GraphBundle(beta = 0.5)` with **`0 / 25`** failures and **`13 / 13`** `SE(3) + Permutation` invariance passes (`max_abs_score_drift <= 4.97e-14`).

| Rank | Solver (`Track A`) | Seeded? | `ok / 25` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25 / >0)` | Cryptic `n=7` (`PR` / `AUC`) | Preformed `n=18` (`PR` / `AUC`) | Oligo `n=13` / Mono `n=12` `PR` | C2A Patch `z` (`p<0.05`) | Mean Runtime |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`essa_track_a`** | No | 25/25 | **0.0618** | **0.6270** | **0.0945** | **4.0%** / **80.0%** | 0.0331 / 0.5966 | **0.0730** / **0.6388** | **0.0594** / 0.0645 | **+0.5347** *(1/25)* | 0.33 s |
| **2** | **`rin_betweenness`** | No | 25/25 | 0.0562 | 0.5865 | 0.0786 | **4.0%** / 68.0% | **0.0545** / 0.5811 | 0.0568 / 0.5886 | 0.0377 / **0.0762** | +0.3518 *(2/25)* | 16.55 s |
| **3** | `gnm_markov_detrended` | Yes | 25/25 | 0.0390 | 0.5311 | 0.0520 | 0.0% / 72.0% | 0.0425 / 0.5879 | 0.0376 / 0.5089 | 0.0308 / 0.0479 | +0.0971 *(0/25)* | 1.11 s |
| — | *`random_noise` (Control)* | No | *25/25* | *0.0382* | *0.5157* | *0.0556* | *4.0% / 60.0%* | *0.0286 / 0.4950* | *0.0419 / 0.5238* | *0.0291 / 0.0480* | *+0.0877 (2/25)* | *0.00 s* |
| **4** | `stt_kirchhoff_detrended` | Yes | 25/25 | 0.0371 | 0.5145 | 0.0504 | 0.0% / 68.0% | 0.0414 / 0.5723 | 0.0355 / 0.4920 | 0.0313 / 0.0434 | +0.0593 *(0/25)* | 0.99 s |
| **5** | `bond_to_bond_track_a` | Yes | 25/25 | 0.0366 | 0.4740 | 0.0494 | 0.0% / 52.0% | 0.0310 / 0.5238 | 0.0387 / 0.4546 | 0.0333 / 0.0401 | -0.1439 *(0/25)* | 3.89 s |
| **6** | `bond_to_bond_track_a_detrended` | Yes | 25/25 | 0.0364 | 0.5012 | 0.0472 | **4.0%** / 40.0% | 0.0323 / 0.5463 | 0.0381 / 0.4837 | 0.0321 / 0.0411 | +0.0404 *(0/25)* | 1.20 s |
| **7** | `gnm_markov` *(raw)* | Yes | 25/25 | 0.0364 | 0.5293 | 0.0475 | 0.0% / 56.0% | 0.0387 / **0.6130** | 0.0355 / 0.4967 | 0.0308 / 0.0425 | -0.1857 *(0/25)* | 0.27 s |
| **8** | `enm_prs_track_a_detrended` | Yes | 25/25 | 0.0361 | 0.4209 | 0.0309 | 0.0% / 40.0% | 0.0266 / 0.3792 | 0.0398 / 0.4371 | 0.0268 / 0.0461 | -0.2818 *(0/25)* | 1.07 s |
| **9** | `stt_kirchhoff_compliance` | No | 25/25 | 0.0342 | 0.4588 | 0.0325 | 0.0% / 44.0% | 0.0193 / 0.3539 | 0.0400 / 0.4996 | 0.0327 / 0.0358 | -0.0309 *(0/25)* | 0.26 s |
| **10** | `stt_kirchhoff` *(raw)* | Yes | 25/25 | 0.0326 | 0.5045 | 0.0282 | 0.0% / 32.0% | 0.0325 / 0.5793 | 0.0327 / 0.4754 | 0.0294 / 0.0362 | -0.2609 *(0/25)* | 0.23 s |
| — | *`naive_proximity` (Control)* | Yes | *25/25* | *0.0312* | *0.4800* | *0.0185* | *0.0% / 20.0%* | *0.0282 / 0.5590* | *0.0323 / 0.4492* | *0.0306 / 0.0317* | *-0.2284 (0/25)* | *0.01 s* |
| **11** | `enm_prs_track_a` *(raw)* | Yes | 25/25 | 0.0294 | 0.3911 | 0.0229 | 0.0% / 28.0% | 0.0233 / 0.3521 | 0.0318 / 0.4063 | 0.0251 / 0.0341 | -0.3365 *(0/25)* | 0.42 s |

---

### 2.2 Track B Pure Classical Leaderboard (`17` Solvers)

All 17 Track B solvers enforce `uses_external_ml = False` and `uses_custom_graph = True`. The 5 native `Tier R3` Cα-only targets in `v1.0` `tier1_dev` (`9FJF_5LVX_79B`, `1A8I_2GJ4_2TH`, `1U7C_6B21_C9V`, `5J71_2BU5_TF1`, `8JXS_7LJC_G4C`) cause expected `5/25` failures on all-atom cavity finders (`fpocket_volume`, `pykvfinder`, `autosite`, `ghecom`), which achieve `20/20` (`100%`) completion on all-atom `Tier R1` targets.

| Rank | Solver (`Track B Pure Classical`) | Seeded? | `ok / 25` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25 / >0)` | Cryptic `n=7` (`PR` / `AUC`) | Preformed `n=18` (`PR` / `AUC`) | Oligo `n=13` / Mono `n=12` `PR` | C2A Patch `z` (`p<0.05`) | Invariance | Mean Runtime |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`fpocket_volume`** *(Ref)* | No | 20/25 | **0.1203** | **0.6994** | **0.1562** | **36.0%** / 60.0% | 0.0710 / 0.6035 | **0.1394** / **0.7367** | **0.1019** / 0.1401 | **+1.4580** *(6/25)* | **PASS** (`0.0`) | 0.72 s |
| **2** | **`pykvfinder`** | No | 20/25 | 0.1100 | 0.6969 | 0.1413 | 28.0% / 60.0% | **0.1167** / 0.6519 | 0.1074 / 0.7143 | 0.0562 / **0.1683** | +1.2681 *(**10/25**)* | **PASS** (`0.0`) | 1.43 s |
| **3** | **`autosite`** | No | 20/25 | 0.0895 | 0.6433 | 0.1092 | 24.0% / 56.0% | 0.0456 / 0.5771 | 0.1066 / 0.6691 | 0.0854 / 0.0941 | +0.8981 *(6/25)* | **PASS** (`0.0`) | 18.90 s |
| **4** | **`ghecom`** | No | 20/25 | 0.0660 | 0.6603 | 0.0794 | 12.0% / 64.0% | 0.0723 / **0.6582** | 0.0635 / 0.6611 | 0.0450 / 0.0886 | +1.0745 *(3/25)* | **PASS** (`0.0`) | 6.19 s |
| **5** | **`essa_prody`**² | No | 21/25 | 0.0619 | 0.6083 | 0.0819 | 4.0% / **68.0%** | 0.0301 / 0.5964 | 0.0742 / 0.6129 | 0.0372 / 0.0886 | +0.5060 *(1/25)* | Timeout¹ (`0.0`) | 43.99 s |
| **6** | **`binding_leverage_stress`** | No | 25/25 | 0.0559 | 0.4776 | 0.0730 | 8.0% / 44.0% | 0.0203 / 0.3040 | 0.0698 / 0.5451 | 0.0443 / 0.0685 | +0.1223 *(2/25)* | **PASS** (`2.2e-11`) | 8.34 s |
| **7** | **`sbsmma`** | Yes | 25/25 | 0.0530 | 0.5894 | 0.0620 | 4.0% / 64.0% | 0.0310 / 0.5246 | 0.0615 / 0.6146 | 0.0341 / 0.0734 | +0.0810 *(1/25)* | **PASS** (`2.7e-10`) | 7.43 s |
| **8** | `enm_prs_anm_detrended` | Yes | 25/25 | 0.0450 | 0.4631 | 0.0254 | 0.0% / 36.0% | 0.0777 / 0.5469 | 0.0323 / 0.4305 | 0.0322 / 0.0589 | -0.1747 *(0/25)* | **PASS** (`7.1e-13`) | 17.80 s |
| **9** | `enm_prs_anm` *(raw)* | Yes | 25/25 | 0.0408 | 0.4054 | 0.0168 | 0.0% / 20.0% | 0.0766 / 0.5022 | 0.0269 / 0.3678 | 0.0267 / 0.0561 | -0.3444 *(0/25)* | **PASS** (`7.2e-13`) | 16.72 s |
| **10** | `bond_to_bond_bagpype` | Yes | 25/25 | 0.0395 | 0.4872 | 0.0574 | 0.0% / 60.0% | 0.0342 / 0.4995 | 0.0415 / 0.4824 | 0.0364 / 0.0428 | -0.1013 *(0/25)* | **PASS** (`0.0`) | 13.51 s |
| **11** | `ohm_detrended` | Yes | 25/25 | 0.0339 | 0.4246 | 0.0512 | 0.0% / 64.0% | 0.0265 / 0.4196 | 0.0367 / 0.4266 | 0.0267 / 0.0416 | -0.1220 *(0/25)* | **PASS** (`0.0`) | 33.43 s |
| **12** | `gnm_transfer_entropy` | No | 25/25 | 0.0326 | 0.4034 | 0.0194 | 0.0% / 16.0% | 0.0180 / 0.3626 | 0.0382 / 0.4193 | 0.0362 / 0.0287 | -0.2134 *(1/25)* | **PASS** (`0.0`) | 0.30 s |
| **13** | `frustratometer_awsem`³ | No | 18/25 | 0.0314 | 0.4848 | 0.0420 | 0.0% / 48.0% | 0.0354 / 0.4766 | 0.0298 / 0.4879 | 0.0153 / 0.0488 | -0.2549 *(0/25)* | **PASS** (`0.0`) | 2.37 s |
| **14** | `proflex_rigidity`⁴ | No | 19/25 | 0.0277 | 0.4866 | 0.0364 | 0.0% / 36.0% | 0.0196 / 0.4453 | 0.0308 / 0.5027 | 0.0182 / 0.0379 | +0.0415 *(2/25)* | **PASS** (`0.0`) | 0.68 s |
| **15** | `ohm` *(raw)* | Yes | 25/25 | 0.0274 | 0.4115 | 0.0300 | 0.0% / 32.0% | 0.0242 / 0.4234 | 0.0287 / 0.4069 | 0.0249 / 0.0302 | -0.3556 *(0/25)* | **PASS** (`0.0`) | 32.95 s |
| **16** | `encom_nrgten` | Yes | 25/25 | 0.0268 | 0.4025 | 0.0090 | 0.0% / 24.0% | 0.0227 / 0.4531 | 0.0284 / 0.3828 | 0.0271 / 0.0264 | -0.1811 *(0/25)* | **PASS** (`0.0`) | 35.58 s |
| **17** | `bio3d_nma_cna`⁵ | Yes | 19/25 | 0.0267 | 0.4210 | 0.0134 | 0.0% / 20.0% | 0.0295 / 0.4623 | 0.0256 / 0.4049 | 0.0231 / 0.0307 | -0.2982 *(0/25)* | **PASS** (`0.0`) | 29.74 s |

> ² `essa_prody`: `4` large-assembly `R1` timeouts (`9MN8_7A8P_R4Q`, `1PVD_2VK8_2OP`, `4F91_5URJ_8LS`, `5OEY_5OFU_AMP`); all `5` `R3` targets completed via `essa_track_a` fallback.  
> ³ `frustratometer_awsem`: `5` `R3` failures + `2` large-assembly `R1` `failed_degenerate` (`9MN8_7A8P_R4Q`, `4F91_5URJ_8LS`).  
> ⁴ `proflex_rigidity`: `5` `R3` failures + `1` `R1` timeout (`2FYT_3SMQ_TDU`).  
> ⁵ `bio3d_nma_cna`: `6` timeouts on large assemblies (`3ZZF_3ZZH_ARG`, `9FJF_5LVX_79B`, `1A8I_2GJ4_2TH`, `4F91_5URJ_8LS`, `7DY4_2D60_L35`, `8JXS_7LJC_G4C`).

---

## 3. Pre-Registered W3-4 `evalpipe compare` Families (`n = 25`)

All paired statistical tests use `evalpipe compare` with exact Holm-Bonferroni correction across the pre-registered family size `m`, two-sided Wilcoxon signed-rank `p`, rank-biserial correlation `r_rb`, and `10,000`-resample BCa `95% CI` (verbatim from [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json)). Pairs that differ in `uses_orthosteric_seed` or Track are flagged `CROSS_TRACK_UNCOMPARABLE` by Protocol v3.2 strict parity enforcement.

### 3.1 Track A vs `random_noise` (`m = 11`) and `naive_proximity` (`m = 11`)

| Candidate (`Track A`) | vs `random_noise`: `ΔPR-AUC` (`p_Wilc` / `p_Holm`, `r_rb`) | `BCa 95% CI` (`ΔPR`) | `ΔAUROC` (`p_Holm`) | Verdict (`vs rand`) | vs `naive_proximity`: `ΔPR-AUC` (`p_Holm`, `r_rb`) | Verdict (`vs prox`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`essa_track_a`** | **+0.0236** (`0.0038` / **`0.0416`**, `+0.6431`) | `[+0.0102, +0.0582]` | **+0.1112** (`0.0223`) | `NOT_SUPERIOR` | +0.0307 (`2.17e-04`, `+0.7908`) | `CROSS_TRACK_UNCOMPARABLE` |
| **`rin_betweenness`** | +0.0180 (`0.0255` / `0.2551`, `+0.5077`) | `[+0.0043, +0.0311]` | +0.0708 (`0.2748`) | `NOT_SUPERIOR` | +0.0250 (`2.17e-04`, `+0.7908`) | `CROSS_TRACK_UNCOMPARABLE` |
| `gnm_markov_detrended` | +0.0008 (`0.5602` / `0.5602`, `+0.1385`) | `[-0.0096, +0.0083]` | +0.0153 (`0.6150`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0078 (`0.2191`, `+0.5200`) | `NOT_SUPERIOR` |
| `stt_kirchhoff_detrended` | -0.0010 (`0.8740` / `0.8740`, `+0.0400`) | `[-0.0124, +0.0059]` | -0.0013 (`0.7112`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0060 (`0.3076`, `+0.4831`) | `NOT_SUPERIOR` |
| `bond_to_bond_track_a` | -0.0016 (`0.7712` / `0.7712`, `-0.0708`) | `[-0.0119, +0.0056]` | -0.0418 (`0.5249`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0054 (`1.0000`, `+0.2615`) | `NOT_SUPERIOR` |
| `bond_to_bond_track_a_detrended` | -0.0017 (`0.6150` / `0.6150`, `-0.1200`) | `[-0.0116, +0.0074]` | -0.0145 (`1.0000`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0053 (`0.3861`, `+0.4523`) | `NOT_SUPERIOR` |
| `gnm_markov` | -0.0018 (`0.8949` / `0.8949`, `-0.0338`) | `[-0.0119, +0.0068]` | +0.0136 (`0.7310`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0052 (`0.1371`, `+0.5631`) | `NOT_SUPERIOR` |
| `enm_prs_track_a_detrended` | -0.0021 (`0.1073` / `0.1073`, `-0.3723`) | `[-0.0104, +0.0117]` | -0.0948 (`0.0451`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0049 (`1.0000`, `+0.0523`) | `NOT_SUPERIOR` |
| `stt_kirchhoff_compliance` | -0.0040 (`0.2099` / `1.0000`, `-0.2923`) | `[-0.0105, +0.0039]` | -0.0569 (`1.0000`) | `NOT_SUPERIOR` | +0.0031 (`0.8325`, `+0.0523`) | `CROSS_TRACK_UNCOMPARABLE` |
| `stt_kirchhoff` | -0.0056 (`0.2635` / `0.2635`, `-0.2615`) | `[-0.0158, +0.0021]` | -0.0112 (`0.7712`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0015 (`0.5284`, `+0.4092`) | `NOT_SUPERIOR` |
| `enm_prs_track_a` | -0.0088 (`0.0136` / `0.0136`, `-0.5569`) | `[-0.0169, -0.0011]` | -0.1246 (`0.0051`) | `CROSS_TRACK_UNCOMPARABLE` | -0.0017 (`1.0000`, `-0.2246`) | `NOT_SUPERIOR` |

### 3.2 Track B Pure Classical vs `fpocket_volume` (`m = 16`) & vs `random_noise` (`m = 17`)

**`0 / 16`** Track B candidates achieve `SUPERIOR` against pure-geometric **`fpocket_volume`** (`PR-AUC = 0.1203`, `AUROC = 0.6994`). Against `random_noise` (descriptive cross-track comparison, `CROSS_TRACK_UNCOMPARABLE`), **`fpocket_volume`** (`ΔPR-AUC = +0.0821`, `p = 0.0160`, `ΔAUROC = +0.1837`, `p = 4.30e-04`) and **`pykvfinder`** (`ΔPR-AUC = +0.0718`, `p = 0.0088`, `ΔAUROC = +0.1811`, `p = 1.40e-04`) lead decisively.

| Candidate (`Track B`) | vs `fpocket_volume`: `ΔPR-AUC` (`p_Wilc` / `p_Holm`, `r_rb`) | `BCa 95% CI` (`ΔPR` vs `fpv`) | `ΔAUROC` (`p_Holm`) | Verdict (`vs fpv`) | Descriptive vs `random_noise`: `ΔPR-AUC` (`ΔAUROC`) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **`fpocket_volume`** *(Ref)* | *0.0000 (anchor)* | *—* | *0.0000* | *Anchor* | **+0.0821** (**+0.1837**) |
| **`pykvfinder`** | **-0.0103** (`0.7089` / `1.0000`, `-0.0952`) | `[-0.0566, +0.0564]` | -0.0025 (`1.0000`) | `NOT_SUPERIOR` | +0.0718 (+0.1811) |
| **`autosite`** | -0.0307 (`0.0276` / `0.3591`, `-0.5619`) | `[-0.0613, -0.0064]` | -0.0561 (`0.2026`) | `NOT_SUPERIOR` | +0.0514 (+0.1276) |
| **`ghecom`** | -0.0543 (`0.0620` / `0.7434`, `-0.4762`) | `[-0.1152, -0.0062]` | -0.0391 (`1.0000`) | `NOT_SUPERIOR` | +0.0278 (+0.1445) |
| **`essa_prody`** | -0.0584 (`0.1199` / `1.0000`, `-0.3600`) | `[-0.1327, -0.0111]` | -0.0911 (`0.6058`) | `NOT_SUPERIOR` | +0.0237 (+0.0926) |
| **`binding_leverage_stress`** | -0.0644 (`0.0710` / `0.7808`, `-0.4154`) | `[-0.1450, -0.0083]` | -0.2218 (`0.0134`) | `NOT_SUPERIOR` | +0.0177 (-0.0382) |
| `sbsmma` | -0.0673 (`0.0516` / `0.0516`, `-0.4462`) | `[-0.1479, -0.0137]` | -0.1100 (`0.0187`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0148 (+0.0736) |
| `enm_prs_anm_detrended` | -0.0752 (`0.0173` / `0.0173`, `-0.5385`) | `[-0.1455, -0.0101]` | -0.2363 (`4.89e-04`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0068 (-0.0526) |
| `enm_prs_anm` | -0.0794 (`0.0115` / `0.0115`, `-0.5692`) | `[-0.1507, -0.0140]` | -0.2939 (`1.03e-04`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0026 (-0.1103) |
| `bond_to_bond_bagpype` | -0.0808 (`0.0105` / `0.0105`, `-0.5754`) | `[-0.1515, -0.0340]` | -0.2122 (`3.76e-04`) | `CROSS_TRACK_UNCOMPARABLE` | +0.0013 (-0.0285) |
| `ohm_detrended` | -0.0864 (`0.0025` / `0.0025`, `-0.6677`) | `[-0.1608, -0.0419]` | -0.2748 (`2.98e-07`) | `CROSS_TRACK_UNCOMPARABLE` | -0.0043 (-0.0911) |
| `gnm_transfer_entropy` | -0.0877 (`0.0038` / `0.0529`, `-0.6431`) | `[-0.1610, -0.0349]` | -0.2960 (`0.0010`) | `NOT_SUPERIOR` | -0.0056 (-0.1123) |
| `frustratometer_awsem` | -0.0889 (`0.0017` / `0.0257`, `-0.8000`) | `[-0.1604, -0.0411]` | -0.2146 (`0.0125`) | `NOT_SUPERIOR` | -0.0068 (-0.0309) |
| `proflex_rigidity` | -0.0926 (`5.17e-04` / `0.0083`, `-0.8857`) | `[-0.1650, -0.0465]` | -0.2127 (`0.0067`) | `NOT_SUPERIOR` | -0.0105 (-0.0291) |
| `ohm` | -0.0928 (`0.0012` / `0.0012`, `-0.7108`) | `[-0.1665, -0.0468]` | -0.2878 (`1.13e-06`) | `CROSS_TRACK_UNCOMPARABLE` | -0.0108 (-0.1042) |
| `encom_nrgten` | -0.0935 (`0.0012` / `0.0012`, `-0.7108`) | `[-0.1690, -0.0459]` | -0.2969 (`7.50e-05`) | `CROSS_TRACK_UNCOMPARABLE` | -0.0114 (-0.1132) |
| `bio3d_nma_cna` | -0.0936 (`0.0017` / `0.0017`, `-0.7628`) | `[-0.1647, -0.0460]` | -0.2784 (`6.92e-04`) | `CROSS_TRACK_UNCOMPARABLE` | -0.0115 (-0.0948) |

---

## 4. Ablations & Calibration (`Detrending`, `R1 -> R3`, `aux_rigid_negatives`)

All values below match [classical_tier1_comparisons.json](../results/classical_tier1_comparisons.json) and [classical_tier1_ablations.json](../results/classical_tier1_ablations.json) verbatim.

### 4.1 Paired Raw vs. PAVA Distance-Detrended Ablation (`6` Pairs, `n = 25`)

| Track | Raw -> Detrended Pair | `PR-AUC` (`Raw -> Det.`) | `ΔPR-AUC` (`p_Wilc` / `p_Holm`) | `AUROC` (`Raw -> Det.`) | `ΔAUROC` | `Δmax-JI@5` | Control 2A Patch `Δz` |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **A** | `stt_kirchhoff` -> `_detrended` | `0.0326 -> 0.0371` | +0.0045 (`0.0367` / `0.2201`) | `0.5045 -> 0.5145` | +0.0100 | +0.0222 | +0.3201 |
| **A** | `gnm_markov` -> `_detrended` | `0.0364 -> 0.0390` | +0.0026 (`0.1135` / `0.6809`) | `0.5293 -> 0.5311` | +0.0018 | +0.0045 | +0.2828 |
| **A** | `bond_to_bond_track_a` -> `_detrended` | `0.0366 -> 0.0364` | -0.0001 (`0.8325` / `1.0000`) | `0.4740 -> 0.5012` | +0.0273 | -0.0022 | +0.1843 |
| **A** | `enm_prs_track_a` -> `_detrended` | `0.0294 -> 0.0361` | **+0.0067** (`0.0023` / **`0.0135`**) | `0.3911 -> 0.4209` | +0.0298 | +0.0080 | +0.0547 |
| **B** | `enm_prs_anm` -> `_detrended` | `0.0408 -> 0.0450` | **+0.0042** (`0.0031` / **`0.0185`**) | `0.4054 -> 0.4631` | **+0.0577** | +0.0086 | +0.1697 |
| **B** | `ohm` -> `_detrended` | `0.0274 -> 0.0339` | **+0.0065** (`0.0018` / **`0.0109`**) | `0.4115 -> 0.4246` | +0.0131 | +0.0211 | +0.2336 |

### 4.2 Protocol §3.6 Synthetic `R1 -> R3` (All-Atom to Cα-Only) Degradation (`22` Standard Solvers, `n = 25`)

| Solver | Track | `R3` Compat. | `R3` Fail Rate | `PR-AUC` (`R1 -> R3`) | `ΔPR-AUC` | `AUROC` (`R1 -> R3`) | `ΔAUROC` | `max-JI@5` (`R1 -> R3`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`rin_betweenness`** | A | `native` | 0.0% | `0.0562 -> 0.0736` | **+0.0175** | `0.5865 -> 0.6218` | +0.0353 | `0.0786 -> 0.0821` |
| **`essa_track_a`** | A | `native` | 0.0% | `0.0618 -> 0.0673` | +0.0055 | `0.6270 -> 0.6296` | +0.0027 | `0.0945 -> 0.0958` |
| **`essa_prody`** | B | `fallback` | 0.0% | `0.0619 -> 0.0673` | +0.0055 | `0.6083 -> 0.6296` | +0.0214 | `0.0819 -> 0.0958` |
| **`binding_leverage_stress`** | B | `native` | 0.0% | `0.0559 -> 0.0559` | +0.0000 | `0.4776 -> 0.4776` | +0.0000 | `0.0730 -> 0.0714` |
| **`ohm`** | B | `fallback` | 0.0% | `0.0274 -> 0.0541` | +0.0267 | `0.4115 -> 0.5287` | +0.1172 | `0.0300 -> 0.0655` |
| **`sbsmma`** | B | `native` | 0.0% | `0.0530 -> 0.0530` | +0.0000 | `0.5894 -> 0.5894` | +0.0000 | `0.0620 -> 0.0554` |
| `enm_prs_anm` | B | `native` | 0.0% | `0.0408 -> 0.0408` | +0.0000 | `0.4054 -> 0.4054` | +0.0000 | `0.0168 -> 0.0161` |
| `gnm_markov` | A | `native` | 0.0% | `0.0364 -> 0.0374` | +0.0011 | `0.5293 -> 0.5393` | +0.0100 | `0.0475 -> 0.0354` |
| `stt_kirchhoff` | A | `native` | 0.0% | `0.0326 -> 0.0331` | +0.0005 | `0.5045 -> 0.5116` | +0.0071 | `0.0282 -> 0.0150` |
| `gnm_transfer_entropy` | B | `native` | 0.0% | `0.0326 -> 0.0331` | +0.0005 | `0.4034 -> 0.4132` | +0.0097 | `0.0194 -> 0.0264` |
| `stt_kirchhoff_compliance` | A | `native` | 0.0% | `0.0342 -> 0.0330` | -0.0012 | `0.4588 -> 0.4461` | -0.0127 | `0.0325 -> 0.0325` |
| `bond_to_bond_track_a` | A | `native` | 0.0% | `0.0366 -> 0.0312` | -0.0054 | `0.4740 -> 0.4673` | -0.0067 | `0.0494 -> 0.0362` |
| `bond_to_bond_bagpype` | B | `fallback` | 0.0% | `0.0395 -> 0.0312` | -0.0083 | `0.4872 -> 0.4673` | -0.0199 | `0.0574 -> 0.0362` |
| `enm_prs_track_a` | A | `native` | 0.0% | `0.0294 -> 0.0303` | +0.0008 | `0.3911 -> 0.3962` | +0.0051 | `0.0229 -> 0.0201` |
| `encom_nrgten` | B | `partial` | 4.0% | `0.0268 -> 0.0297` | +0.0030 | `0.4025 -> 0.4210` | +0.0184 | `0.0090 -> 0.0140` |
| `bio3d_nma_cna` | B | `partial` | 24.0% | `0.0267 -> 0.0267` | +0.0000 | `0.4210 -> 0.4210` | +0.0000 | `0.0134 -> 0.0130` |
| `fpocket_volume` | B | `incompatible` | **100.0%** | `0.1203 -> 0.0000` | -0.1203 | `0.6994 -> 0.5000` | -0.1994 | `0.1562 -> 0.0000` |
| `pykvfinder` | B | `incompatible` | **100.0%** | `0.1100 -> 0.0000` | -0.1100 | `0.6969 -> 0.5000` | -0.1969 | `0.1413 -> 0.0000` |
| `autosite` | B | `incompatible` | **100.0%** | `0.0895 -> 0.0000` | -0.0895 | `0.6433 -> 0.5000` | -0.1433 | `0.1092 -> 0.0000` |
| `ghecom` | B | `incompatible` | **100.0%** | `0.0660 -> 0.0000` | -0.0660 | `0.6603 -> 0.5000` | -0.1603 | `0.0794 -> 0.0000` |
| `frustratometer_awsem` | B | `incompatible` | **100.0%** | `0.0314 -> 0.0000` | -0.0314 | `0.4848 -> 0.5000` | +0.0152 | `0.0420 -> 0.0000` |
| `proflex_rigidity` | B | `incompatible` | **100.0%** | `0.0277 -> 0.0000` | -0.0277 | `0.4866 -> 0.5000` | +0.0134 | `0.0364 -> 0.0000` |

### 4.3 `aux_rigid_negatives` (`n = 14`) Calibration (`24` Solvers)

All 24 standard solvers + controls executed `14 / 14` (`0` failures) on `aux_rigid_negatives` (`mode = fast`, `seed = 42`). Cross-Protein Top-1 Site Separation AUROC compares `tier1_dev` (`n = 25`) vs `aux_rigid_negatives` (`n = 14`) Top-1 projected site scores; Adaptive False-Alarm Rate (FAR) measures the fraction of rigid negatives exceeding the solver's `tier1_dev` median true-hit Top-1 score (`thr`).

> **Critical Methodological Caution (Two Confounders Exposed by Controls):**
> 1. **Extreme-Value Protein-Size Confounder:** `random_noise` achieves `Top1-AUROC = 0.9343` (`FAR = 0.0%`) purely because `tier1_dev` proteins contain substantially more surface residues than the compact `aux_rigid_negatives` folds (`median Top-1 = 2.3044` vs `1.5651` for `max(N(0,1))`). Raw cross-protein Top-1 AUROC must therefore be interpreted relative to `random_noise` and size-normalized in downstream analyses.
> 2. **Unseeded-Only Validity:** Because `aux_rigid_negatives` carry no orthosteric seed (`orthosteric_residues = []`), seeded propagators (`sbsmma`, `ohm`, `bond_to_bond_*`) emit zero/near-zero scores on rigid negatives (artifactual `Top1-AUROC = 1.0000`, `FAR = 0.0%`), whereas `encom_nrgten` and `bio3d_nma_cna` invert scale (`Top1-AUROC = 0.0000`, `FAR = 100.0%`). Only **unseeded** (`Seeded = No`) solvers yield physically meaningful rigid-negative calibration.

| Solver | Track | Seeded? | `ok / 14` | `tier1_dev` Top-1 Med. | Rigid-Neg Top-1 Med. | Adaptive `thr` (`n_hits`) | Cross-Protein `Top1-AUROC` | Adaptive `FAR` (`n/14`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`essa_track_a`** | A | No | 14/14 | 4.9533 | 2.9233 | 4.5302 (`20`) | 0.8943 | **0.0%** (`0/14`) |
| **`stt_kirchhoff_compliance`** | A | No | 14/14 | 0.2782 | 0.1932 | 0.2620 (`11`) | 0.8314 | **0.0%** (`0/14`) |
| **`pykvfinder`** | B | No | 14/14 | 536.7600 | 36.4000 | 603.7200 (`15`) | 0.7557 | **0.0%** (`0/14`) |
| **`gnm_transfer_entropy`** | B | No | 14/14 | 0.2680 | 0.1735 | 0.1306 (`4`) | 0.7457 | 64.3% (`9/14`) |
| **`fpocket_volume`** | B | No | 14/14 | 564.8973 | 72.1320 | 650.4332 (`15`) | 0.7414 | **0.0%** (`0/14`) |
| **`autosite`** | B | No | 14/14 | 53.7370 | 29.4414 | 55.4267 (`14`) | 0.7186 | **0.0%** (`0/14`) |
| **`essa_prody`** | B | No | 14/14 | 3.2176 | 2.7813 | 3.2176 (`17`) | 0.6829 | 21.4% (`3/14`) |
| **`ghecom`** | B | No | 14/14 | 91.5820 | 65.2600 | 93.2780 (`16`) | 0.6571 | 14.3% (`2/14`) |
| **`frustratometer_awsem`** | B | No | 14/14 | 13.8000 | 8.8000 | 14.3000 (`12`) | 0.6157 | 7.1% (`1/14`) |
| **`rin_betweenness`** | A | No | 14/14 | 0.1403 | 0.1235 | 0.1420 (`17`) | 0.5714 | 7.1% (`1/14`) |
| **`proflex_rigidity`** | B | No | 14/14 | 0.6689 | 0.6608 | 0.6689 (`9`) | 0.5571 | 35.7% (`5/14`) |
| **`binding_leverage_stress`** | B | No | 14/14 | 611.2216 | 550.4243 | 699.0402 (`11`) | 0.3743 | 35.7% (`5/14`) |
| *`random_noise` (Control)* | *A* | *No* | *14/14* | *2.3044* | *1.5651* | *2.3044 (`15`)* | *0.9343* | *0.0% (`0/14`)* |
| *`bond_to_bond_track_a`* *(Seeded)* | A | Yes | 14/14 | 0.9885 | 0.0278 | 0.9834 (`13`) | 1.0000* | 0.0%* (`0/14`) |
| *`bond_to_bond_bagpype`* *(Seeded)* | B | Yes | 14/14 | 0.9877 | 0.1304 | 0.9870 (`15`) | 1.0000* | 0.0%* (`0/14`) |
| *`sbsmma`* *(Seeded)* | B | Yes | 14/14 | 0.8774 | 0.0000 | 0.8874 (`16`) | 1.0000* | 0.0%* (`0/14`) |
| *`ohm`* *(Seeded)* | B | Yes | 14/14 | 1.3656 | 0.0000 | 1.4128 (`8`) | 1.0000* | 0.0%* (`0/14`) |
| *`enm_prs_track_a`* *(Seeded)* | A | Yes | 14/14 | 0.0717 | 0.0397 | 0.0807 (`7`) | 0.7343* | 14.3%* (`2/14`) |
| *`enm_prs_anm`* *(Seeded)* | B | Yes | 14/14 | 0.0169 | 0.0133 | 0.0202 (`5`) | 0.5743* | 21.4%* (`3/14`) |
| *`stt_kirchhoff`* *(Seeded)* | A | Yes | 14/14 | 8.8301 | 8.3514 | 8.8564 (`8`) | 0.5571* | 7.1%* (`1/14`) |
| *`naive_proximity` (Control)* | *A* | *Yes* | *14/14* | *-7.6497* | *-5.4785* | *-7.6497 (`5`)* | *0.1229** | *100.0%* (`14/14`)* |
| *`gnm_markov`* *(Seeded)* | A | Yes | 14/14 | 0.0021 | 0.0089 | 0.0025 (`14`) | 0.0343* | 100.0%* (`14/14`) |
| *`encom_nrgten`* *(Seeded)* | B | Yes | 14/14 | 0.3165 | 8.7460 | 0.3235 (`6`) | 0.0000* | 100.0%* (`14/14`) |
| *`bio3d_nma_cna`* *(Seeded)* | B | Yes | 14/14 | 0.1906 | 3.5922 | 0.2938 (`5`) | 0.0000* | 100.0%* (`14/14`) |

> `*` Seeded solver evaluated with empty orthosteric seed on `aux_rigid_negatives` — not comparable to unseeded calibration.

---

## 5. Implications for ML/DL Benchmarks & Stage 2 Quantum Design

1. **Clear Classical Bar (`fpocket_volume = 0.1203 / 0.6994`, `essa_track_a = 0.0618 / 0.6270`):** Pure-geometric Voronoi cavity volume (`fpocket_volume`) and dual-probe SES (`pykvfinder`, `0.1100 / 0.6969`, #1 cryptic `0.1167`) establish the locked `v1.0` Track B Pure Classical ceiling against which Traditional ML (`experiments/benchmarks/traditional_ml.md`) and Deep Learning (`experiments/benchmarks/deep_learning.md`) models must be compared via `evalpipe compare`.
2. **Track A Fixed-Graph Opportunity (`0 / 11` `SUPERIOR`):** On `GraphBundle(beta = 0.5)`, classical equilibrium propagators (`stt_kirchhoff`, `gnm_markov`, `enm_prs_track_a`, `bond_to_bond_track_a`) cannot beat `random_noise` (`0.0382 / 0.5157`) due to monotonic distance decay. Stage 2 coherent continuous-time quantum walks (CTQW) and ENAQT must target non-monotonic distal resonance against `essa_track_a` (`0.0618 / 0.6270`) and `random_noise` (`0.0382 / 0.5157`).
3. **Cryo-EM / `Tier R3` Resilience Gap:** All top-4 classical cavity finders fail `100%` on Cα-only `Tier R3` targets, whereas graph-native and Cα-native physics methods (`rin_betweenness` `0.0736`, `essa_track_a` `0.0673`, `binding_leverage_stress` `0.0559`, `sbsmma` `0.0530`) retain `0.0%` failure — highlighting `Tier R3` cryo-EM as a prime operational regime for graph-native quantum and hybrid solvers.
