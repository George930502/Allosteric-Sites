# Permanent Negative-Results & Falsification Ledger

> **Policy:** Maintained under [evaluation_protocol.md](../docs/protocol/evaluation_protocol.md) and [experiments/README.md](README.md) (`schema v4.0.0`, strictly `<= 250 KiB (256,000 bytes)`). Every falsified scientific hypothesis, invalidated modeling assumption, baseline retirement, or scaling wall is recorded permanently here (`NR-000`–`NR-008`+) — never deleted or buried. Future entries (`NR-009`+) record concise scientific falsifications (`~1` page per entry, linked to hypothesis IDs `H1`–`H6` in [quantum_solution_roadmap.md](research/quantum_solution_roadmap.md)); engineering release notes belong in [CHANGELOG.md](../CHANGELOG.md).

---

## Ledger Index

| Entry ID | Domain / Milestone | Version | Summary of Falsified Assumption or Scientific Finding | Disposition |
| :--- | :--- | :--- | :--- | :--- |
| **NR-000** | Benchmark & Harness Foundation | `v0.1 -> v0.2.1` | Heuristic CryptoBench pairing caused `81.5%` active-site contamination; sparse Cα TM-alignment missed cross-tier structural homologs; disjoint patch nulls inflated Type-I error `2.0×–4.3×`; unweighted `18 Å` complete-linkage fragmented pockets. | **Remediated & Verified (`v0.2.1`)** |
| **NR-001** | Metric Neutrality & Calibration | `v0.2.1 -> v0.3.0` | Raw `PR-AUC` correlated with prevalence at $\rho = +0.986$; clipped `AUPRG` collapsed under weak/null/inverted regimes ($\rho = -0.875$ at $\mu = 0.5$); passive stratum cancellation masked cryptic regressions; Control 2A distance matching collapsed on `17/19` targets; small-protein `k_cand` inflated surface coverage to `39%`. | **Remediated Natively in `evalpipe` (`Protocol v3.0`)** |
| **NR-002** | Classical Track A Propagators | `v3.0` | Raw orthosteric-seeded classical diffusive/elastic propagators (`stt_kirchhoff`, `gnm_markov`, `bond_to_bond_track_a`, `enm_prs_track_a`) exhibited strong proximity anti-bias (`AUROC = 0.28–0.40`, below `random_noise`); `0/10` passed `SUPERIOR` even after isotonic detrending. | **Confirmed (`v3.0`; Re-verified in `NR-003`)** |
| **NR-003** | Classical Physics Ceiling & `R3` Collapse | `v3.1` | After Day-1 fidelity repairs and removing hidden ML `Drug Score` from FPocket, `0/11` Track A solvers passed `SUPERIOR` (`0.0%` `Top-5`), zero-ML Track B ceiling dropped from `0.2030` to `0.1304` (`pykvfinder`), and `6/6` all-atom cavity/rigidity/frustration leaders failed `100%` on Cα-only `Tier R3`. | **Locked (`v3.1` Classical Ceiling)** |
| **NR-004** | ML/DL Ceiling, Leakage Inflation & `R3` | `v3.1` | Across `11` certified ML/DL models, `0/11` beat zero-ML `pykvfinder` (`0.1304`) and `0/10` beat either baseline on Zero-Leakage subsets; `cryptobench` showed `+0.1819` (`3.9×`) leakage inflation; `6/11` all-atom ML leaders collapsed `100%` on `Tier R3`, and all `5` `R3`-compatible ML models trailed fixed-graph `essa_track_a`. | **Locked (`v3.1` ML/DL Ceiling)** |
| **NR-005** | Hidden ML, `COVIB` Convergence & Dataset Ceiling | `v3.1 -> v3.2 / v1.0` | `FPocket HEADER 0` proved to be supervised PLS regression (not zero-ML); custom `COVIB` Lanczos HVP was numerically unconverged (`194%–4,585%` residual error); missing Holm–Bonferroni in `compare.py` flipped `deepallo`'s sole `SUPERIOR` (`p = 0.0046 -> 0.0506`); structural curation pruned `27/42` targets and falsified an `N >= 150` (`60` cryptic) superfamily ceiling as biophysically infeasible. | **Remediated (`v1.0` 2-Way Split & `evalpipe 0.3.0`)** |
| **NR-006** | Assembly Hygiene, Specificity Confounding & Hybrid Expansion | `v3.2 -> v3.3 / v1.1` | `_asm1.cif` stripped resolution headers imposed `-20%` `R3` penalties; `4.39×` length mismatch gave `random_noise` fraudulent `0.9371` specificity; pooled multi-ligand centroids collapsed `1PVD` `DCC` to `25.97 Å`; `STRESS` was disqualified (32-bit Python 2 binary + divergent rewrite); `APOP` upstream defects were exposed; `0/50` solvers beat `pykvfinder` while `deepallo` showed `+0.2217` ASD memorization. | **Remediated (`v1.1` Suite & 4-Paradigm Ledger)** |
| **NR-007** | Statistical Blind Spots, Formula-Purity Retirements & `R2` Fragility | `v3.3 -> v3.4 / v1.2` | Two-sided Holm step-down allowed inferior solvers to shrink positive multipliers; centered OLS rewarded prevalence confounding; hard `900 s` `SIGALRM` biased against $O(N^3)$ physics; `bio3d_nma_cna` and `encom_nrgten` were retired for wrapper-invented readouts; stricter wild-type/solubility curation pruned/repaired `15/25` `tier1_dev` and `9/14` rigid negatives; `0/48` beat `pykvfinder` (`0.1468`) and `R1 -> R2` Cβ stripping collapsed sidechain-dependent leaders. | **Remediated (`v1.2` Suite & `evalpipe 0.5.0`)** |
| **NR-008** | 5-Paradigm Certification, Quantum Literature Boundary & Cross-OS Parity | `v3.4 -> v3.5 / v1.3` | Retired `proflex_rigidity` & `stt_kirchhoff_compliance` and quarantined `6` PAVA companions (`m_global: 48 -> 42`); repaired `v1.3` manifests (eliminating `aux_rigid_negatives` X-ray resolution confounding `MWU p = 0.000138 -> 0.8844`, adding `aux_kinase_allostery` `n = 18`); proved `mef_allosite` is 3-way `H-CMD` (`11/12` models nonzero NN, `0/36` `MathFeature` features); audited `126` quantum/hybrid papers (`0/70` `H-*Q` checkpoints, `RinQ` disqualified); quantified unitary CTQW limits (`qdgp_saarinen = 0.0337`, `ctqw_rin_mohtashim = 0.0606`, `2.05×` kinase lift); disclosed upstream `fpocket 4.2.3` `libc rand()` cross-OS variance; confirmed `0/42` active solvers `SUPERIOR` vs `pykvfinder` (`0.1472`). | **Locked (`v1.3` Suite, `evalpipe 0.6.0` / `Protocol v3.5`, `v0.8.0`)** |

---

## Entry `NR-000` — Heuristic Pairing Contamination, Sparse TM Underestimation & Disjoint Null FPR Inflation

### Hypothesis
Heuristic apo–holo pairing from CryptoBench/PDB ligand lists, single-seed Cα TM-score alignment, disjoint 20-patch surface nulls, and unweighted `18 Å` complete-linkage clustering would yield an uncontaminated, well-calibrated foundation benchmark (`v0.1`).

### Experimental Setup & Metrics
- **Scope:** Independent biological-lineage, structural-alignment, and Monte Carlo calibration verification of `v0.1` primary manifests and `evalpipe` (`projection.py`, `controls.py`, `manifests.py`).
- **Metrics:** Verified allosteric purity rate, cross-tier structural homology (`TM >= 0.50`), empirical Type-I error (FPR at $\alpha = 0.05$) under i.i.d. pure noise, and planted-signal pocket recovery (`Top-1 JI >= 0.70`).

### Falsification Evidence
1. **Active-Site Contamination (`81.5%`):** Biological-lineage auditing revealed **`44 / 54` (`81.5%`)** `v0.1` entries were orthosteric/active-site ligands, cofactors, crystallographic additives, or apo HETATM violations rather than distal allosteric modulators. Rebuilding from ASD v4.10 / ASBench with strict `>= 6.0 Å` heavy-atom separation restored `42 / 42` (`100.0%`) verified distal targets (`min_heavy = 6.675 Å`, `min_centroid = 13.111 Å`, `0` apo violations).
2. **Sparse TM-Score Underestimation:** Single-seed superposition missed `>= 9` cross-tier structural homologs in `v0.1` and underestimated true homologs (`2QLL`/`4OBE` true `0.5789`; `1S1M`/`4OBE` true `0.5915`) below `0.50`. Multi-seed iterative Kabsch refinement reduced cross-tier leakage to `0 / 863` (`max_tm = 0.4965`, `max_seq_id = 0.2190`).
3. **Disjoint Patch Null Type-I Error Inflation (`2.0×–4.3×`):** Testing target pockets against a disjoint 20-patch decoy bank inflated pure-noise FPR `2.0×–4.3×` above nominal `0.05`. Pool-inclusive Control 2A with 10,000-draw permutation calibration restored empirical FPR to `0.055–0.065 <= 0.07` (and `0.000` on connectivity anti-proximity).
4. **Complete-Linkage Pocket Fragmentation:** Unweighted `18 Å` complete-linkage shattered true distal pockets into low-Jaccard shards, while naive widening bridged adjacent pockets. Switching to Score-Prioritized Cohesive Core Clustering (`D_max = 24.0 Å`, `score_cohesion_sigma = 1.4`) achieved `30 / 30` (`100%`) planted-signal `Top-1 JI >= 0.70` (`4OBE` `0.9933`, `1OPL` `0.9500`) with zero percolation on `5TBY`.

### Scientific Takeaway
Author-written unit tests cannot catch biological annotation contamination, alignment underestimation, or null-distribution miscalibration. Independent biological-lineage verification and Monte Carlo Type-I error calibration are mandatory before freezing any benchmark tier.

---

## Entry `NR-001` — Raw `PR-AUC` Prevalence Bias, Clipped-`AUPRG` Collapse & Control 2A Distance Drift

### Hypothesis
Averaging raw `PR-AUC` across proteins — or substituting clipped `AUPRG` (Flach & Kull, 2015) — yields a prevalence-neutral cross-paradigm endpoint across proteins spanning an order of magnitude in size and distal site prevalence, while relaxed Control 2A matching and a `k_cand >= 30` floor remain unbiased.

### Experimental Setup & Metrics
- **Scope:** Multi-regime simulation stress-test across null ($\mu = 0.0$), weak ($\mu = 0.5$), strong ($\mu = 2.0$), and inverted ($\mu = -1.0$) signal regimes on `v0.2.1` `tier1_dev` (`n = 19`; prevalence $\pi_p \in [1.21\%, 12.28\%]$, `10.18×` range; size `82–1,148 aa`, `14.0×` range).
- **Metrics:** Spearman correlation $\rho(\text{metric}, \pi_p)$, coefficient of variation (`CV`), 50/50 IPW vs equal-weight aggregation, and Control 2A orthosteric distance shift ($\Delta d_{\text{ortho}}$).

### Falsification Evidence
1. **Raw `PR-AUC` Prevalence Confounding:** For an identical detector ($\mu = 2.0$, true `AUROC = 0.9214`), raw `PR-AUC` correlated with $\pi_p$ at **Spearman $\rho = +0.9860$ ($p < 10^{-14}$, `CV = 20.8%`, `1.605×` Q75/Q25 inflation)**, reversing method rankings toward small/high-$\pi$ proteins. Linear `nAUPRC` ($\rho = +0.9807$), `log2(PR-AUC / pi)` ($\rho = -0.9965$), and `EF@5%` ($\rho = -0.9754$) remained strongly biased.
2. **Clipped `AUPRG` Multi-Regime Falsification:** Although near-neutral at saturation ($\mu = 2.0$: `CV = 0.75%`), at realistic weak signal ($\mu = 0.5$) clipped `AUPRG` collapsed to **$\rho(\cdot, \pi) = -0.875$ (`CV = 9.92%`)**; at pure noise ($\mu = 0.0$) it was biased **`+0.269`** above zero (`CV = 28.7%`); and for inverted detectors ($\mu = -1.0$) clipping masked failure at `+0.024` (unclipped `-2.409`).
3. **Passive Opposite-Sign Stratum Cancellation:** Combining a `+0.1565` preformed gain with a `-0.2100` cryptic regression produced a positive equal-weight mean (`+0.0601`) despite negative 50/50 IPW (`-0.0267`).
4. **Control 2A Distance Collapse & Small-Protein `k_cand` Inflation:** `17 / 19` (`89.5%`) targets fell back to relaxed matching, placing true distal pockets **`+5.61 Å` farther** from the orthosteric seed than decoys (up to `+15.13 Å` on `6CZL`). Meanwhile, `k_cand >= 30` inflated `4E43` (`N_elig = 77`) to `39.0%` surface coverage.

### Scientific Takeaway
Evaluating metrics only at high SNR ($\mu = 2.0$) hides breakdown in the weak-signal and null regimes where real allosteric predictors operate. `evalpipe` therefore pairs `PR-AUC` with prevalence-invariant `AUROC` (`CV = 0.26%`), nonparametric prevalence neutrality, blocking 50/50 IPW & opposite-sign cancellation gates, distance-prioritized Control 2A + `±3.0 Å` distance-shell nulls, and a `<= 25%` small-protein `k_cand` cap.

---

## Entry `NR-002` — Proximity Anti-Bias of Un-Detrended Orthosteric Classical Propagators

### Hypothesis
Orthosteric-seeded equilibrium graph diffusion, Kirchhoff effective resistance (`stt_kirchhoff`), Markov hitting/commute times (`gnm_markov`), bond-to-bond propensity (`bond_to_bond_track_a`), and elastic perturbation response (`enm_prs_track_a`) on canonical protein graphs will localize distal allosteric sites (`>= 6.0 Å`) above `random_noise` (`PR-AUC = 0.0466`, `AUROC = 0.5036`) and pass `SUPERIOR`.

### Experimental Setup & Metrics
- **Scope:** Track A solvers in [graph_diffusion.py](../src/allostery/classical/graph_diffusion.py) and [elastic_networks.py](../src/allostery/classical/elastic_networks.py) evaluated on `v3.0` `tier1_dev` (`n = 19`: `14` preformed, `5` cryptic; $\beta = 1.0$, `seed = 42`).
- **Metrics:** `PR-AUC`, `AUROC`, `max-JI@5`, paired Wilcoxon `p_Holm`, rank-biserial `r_rb`, Control 2A z-scores, `N4` random-seed null, and matrix proximity correlation $\rho(-d)$.

### Falsification Evidence
- **Below-Chance Distal Ranking Across All Four Propagators:** Every raw seeded Track A propagator scored significantly **below `random_noise`**:
  - `stt_kirchhoff`: `PR-AUC = 0.0338` (`Δ = -0.0128`, `p_Holm = 0.0020`, `r_rb = -0.768`), `AUROC = 0.3616`, `max-JI@5 = 0.0171`.
  - `gnm_markov`: `PR-AUC = 0.0396` (`Δ = -0.0070`, `p_Holm = 0.0361`, `r_rb = -0.547`), `AUROC = 0.4024`, `max-JI@5 = 0.0251`.
  - `enm_prs_track_a`: `PR-AUC = 0.0375` (`Δ = -0.0091`, `p_Holm = 0.0361`, `r_rb = -0.547`), `AUROC = 0.3709`, `max-JI@5 = 0.0234`.
  - `bond_to_bond_track_a`: `PR-AUC = 0.0281` (`Δ = -0.0185`, `p_Holm < 0.0001`, `r_rb = -1.000`), `AUROC = 0.2816`, `max-JI@5 = 0.0068`.
- **Null & Connectivity Diagnostics:** Control 2A z-scores were strongly negative (`-2.14` to `-0.92`), `N4` random-seed patches (`0.0554–0.0647`) outperformed true orthosteric seeding, and $N \times N$ matrices correlated heavily with inverse distance (`mean ρ(-dist) = +0.711` to `+0.883`).
- **Post-Detrending Ceiling:** Monotone PAVA distance detrending rescued AUROC by `+0.1097` to `+0.2510` (`p_Holm <= 7.25e-5`, `r_rb >= +0.926`), yet **`0 / 10`** Track A baselines achieved `SUPERIOR` against `random_noise`.

### Scientific Takeaway
Equilibrium diffusive and harmonic Green's functions ($L_w^+$, $H^{-1}$) decay monotonically with distance from the orthosteric source, concentrating score mass on proximal shells rather than distal pockets. Any seeded Stage 2 quantum propagator (`H1`/`H2`/`H5` in [quantum_solution_roadmap.md](research/quantum_solution_roadmap.md)) must explicitly incorporate distance conditioning or non-monotonic interference/open-system transport rather than raw equilibrium decay.

---

## Entry `NR-003` — Zero-ML Classical Ceiling Recalibration, Day-1 Fidelity Pitfalls & `Tier R3` Collapse

### Hypothesis
(1) Fixing Day-1 fidelity bugs across classical physics modules (native conditional quantile regression in `bond_to_bond`, effector direction `source_is_row=False` in `enm_prs`, balanced $\beta = 0.5$) would enable Track A solvers to reach `SUPERIOR` and non-zero `Top-5`; (2) `v0.1` `covib` (`0.2030`) and `fpocket` (`0.1444`) reflected a zero-ML physics ceiling; and (3) leading all-atom Track B geometry/rigidity solvers would degrade gracefully on Cα-only `Tier R3`.

### Experimental Setup & Metrics
- **Scope:** `29` zero-ML classical solvers (`11` Track A + `2` controls + `16` Track B across `graph_diffusion`, `elastic_networks`, `percolation_rigidity`, `cavity_geometry`, and since-removed `conformational_modes`) on `v3.1` `tier1_dev` (`n = 19`, $\beta = 0.5$) plus synthetic `R1 -> R3` Cα degradation.
- **Metrics:** `PR-AUC`, `AUROC`, `Top-5 (JI >= 0.25)`, paired `p_Holm`, and `R1 -> R3` retention.

### Falsification Evidence
- **Track A Ceiling Persists (`0 / 11` `SUPERIOR`, `0.0%` `Top-5`):** Best Track A solver `essa_track_a` reached `PR-AUC = 0.1074`, `AUROC = 0.5949` (`p_Holm = 0.0258`, blocked by AUROC BCa LCL `-0.0059` and prevalence neutrality `p = 0.0977`), with `0.0%` `Top-5` across all `11` Track A solvers. All un-detrended seeded propagators stayed below `0.50` AUROC (`0.3519–0.3985`), while double-detrending natively QR-normalized `bond_to_bond_track_a` degraded `PR-AUC` (`0.0541 -> 0.0428`, `-0.0113`).
- **Zero-ML Recalibration of Track B Ceiling:** Removing Schmidtke & Barril (2010)'s supervised NRDLD logistic-regression `HEADER 1 Drug Score` dropped `fpocket` from `0.1444` to `0.1106` and `covib` from `0.2030` to `0.0938`, revealing a true zero-ML Track B ceiling led by `pykvfinder` (`0.1304`, `Top-5 = 21.1%`), `autosite` (`0.1107`), and `sbsmma` (`AUROC = 0.6717`).
- **`100%` `Tier R3` Collapse of All-Atom Leaders:** All `6 / 6` all-atom cavity/rigidity/frustration solvers (`pykvfinder`, `autosite`, `fpocket`, `ghecom`, `proflex_rigidity`, `frustratometer_awsem`) failed `100.0%` (`0.0000`) on synthetic Cα-only `Tier R3`, whereas graph-native `essa_track_a` (`0.1044`) and Cα-native `sbsmma` (`AUROC = 0.6717`) stayed `0%` failed.
- **Permanent Day-1 Fidelity Failure Modes Uncovered:** (i) Transposing `prs_mat[ortho, j]` inverted effectors into floppy sensors (`1BE9` AUROC `0.2414 -> 0.8138`); (ii) merging SBSMMA's `25 Å` Hinsen Hessian with its `11 Å` local potential and taking `abs(delta_h)` lost `+0.2573` AUROC on `1BTL`; (iii) double-filtering `|i-j|=1` contacts after `ohm-contacts` wiped `54.3%` of valid sidechain contacts (`2HBQ` AUROC `0.4526 -> 0.7553`); (iv) `%8.3f` PDB quantization caused `6.71e-2` SE(3) drift and `MSE SE` atom names caused `2/19` crashes prior to canonical PCA frames and `SE -> SD` normalization.

### Scientific Takeaway
Directionality, sign polarity, cutoff separation, hidden ML weights inside "geometric" binaries, and coordinate canonicalization must be audited on reference proteins before any full benchmark run. Pure static all-atom geometry cannot survive Cα-only `Tier R3` structures.

---

## Entry `NR-004` — ML/DL Out-of-the-Box Ceiling, Leakage Inflation & `Tier R3` Deficit

### Hypothesis
(1) Pretrained pocket-ML, geometric GNN, PLM, and cryptic-site foundation models would broadly achieve `SUPERIOR` over zero-ML `pykvfinder` (`0.1304`) on `tier1_dev`, including Zero-Leakage subsets; (2) training-corpus overlap would have negligible impact; and (3) Cα/sequence foundation models would surpass classical physics on `Tier R3`.

### Experimental Setup & Metrics
- **Scope:** `11` certified pretrained ML/DL models (`deepallo`, `grasp`, `fpocket_drug_score`, `p2rank`, `pesto`, `allopred`, `cryptobench`, `bindembed21`, `pocketminer`, `ifsite`, `vn_egnn`) evaluated on `v3.1` `tier1_dev` (`n = 19`) with Full vs Zero-Leakage (`N_clean`) stratification and synthetic `R1 -> R3` degradation.
- **Metrics:** `PR-AUC`, `AUROC`, paired `p_Holm`, leakage inflation (`PR_leaked - PR_clean`), raw native `SE(3)+Permutation` drift, and `R3` `PR-AUC`.

### Falsification Evidence
- **`0 / 11` `SUPERIOR` vs `pykvfinder` & `0 / 10` on Zero-Leakage:** Zero ML/DL models beat `pykvfinder` (`0.1304`) on Full `tier1_dev`, and **`0 / 10`** auditable models beat either `pykvfinder` or `fpocket` on their Zero-Leakage subsets. Both `19/19`-clean core models — `pocketminer` (`0.0861`) and `bindembed21` (`0.0836`) — trailed `pykvfinder` (`0.1304`) and fixed-graph `essa_track_a` (`0.1074`).
- **Severe Training-Corpus Leakage Inflation:** `cryptobench` scored **`0.2437`** (`AUROC = 0.7353`) on `3` overlapped targets versus **`0.0618`** (`0.5739`) on `16` clean targets (**`+0.1819` inflation, `3.9×` ratio**). `deepallo` dropped from `0.2859` (`13` ASD-overlapped) to `0.2556` (`6` clean, losing significance at `p_Holm = 0.5625`).
- **`100%` `Tier R3` Collapse & Deficit vs Cα Physics:** All `6` all-atom ML leaders (`deepallo`, `grasp`, `fpocket_drug_score`, `p2rank`, `pesto`, `allopred`) failed `100.0%` (`0/19`) on `Tier R3`. Every `R3`-compatible ML/DL model (`cryptobench` clean `0.0618`, `bindembed21` `0.0836`, `pocketminer` `0.0823`, `ifsite` `0.0645`, `vn_egnn` `0.0585`) trailed pure-classical `essa_track_a` (`R3 = 0.1044`) and `sbsmma` (`R3 AUROC = 0.6717`).
- **Wrapper & Equivariance Pitfalls:** OpenBabel `mol2 -> mol2` roundtrips silently converted aromatic `C.ar -> C.3` in `grasp` (shifting `1BTL` probabilities by `0.339`, fixed via coordinate-only H patching to `r = 0.999946`), and upstream checkpoints exhibited large raw `SE(3)+Permutation` drift (`vn_egnn 1.0000`, `grasp 0.8646`, `pocketminer 0.7144`, `p2rank 0.4106`) requiring deterministic canonicalization.

### Scientific Takeaway
General holo pocket predictors overfit orthosteric binding sites and collapse without heavy-atom surfaces, while cryptic/sequence models inflate sharply on overlapped training corpora. Dual Full + Zero-Leakage co-reporting and explicit `SE(3)+Permutation` drift disclosures are indispensable for any `uses_external_ml = True` solver.

---

## Entry `NR-005` — Hidden PLS in `FPocket HEADER 0`, Unconverged `COVIB`, Multiplicity Omission & Dataset Ceiling

### Hypothesis
(1) `FPocket HEADER 0 Pocket Score` was an unsupervised geometric baseline; (2) our OpenMM Lanczos HVP + ZIG-ZAG `COVIB` wrapper faithfully reproduced Szalai et al. (2026); (3) `deepallo` (`p = 0.0046`) was statistically `SUPERIOR` to `fpocket`; and (4) `v0.2.1` was expandable to `N >= 150` superfamily-unique pairs (`>= 60` cryptic) across a 3-way split.

### Experimental Setup & Metrics
- **Scope:** Full-stack source-code, numerical-convergence, statistical-harness, and live multi-database (`ASD2023`, `AlloBench`, `CASBench`, `BioLiP2`, `RCSB`) structural funnel audit transitioning `v3.1 -> v3.2` (`evalpipe 0.3.0`) and `v0.2.1 -> v1.0`.
- **Metrics:** Source-code regression equations, Lanczos relative residual norms, Holm–Bonferroni adjusted `p_Holm`, structural-curation pass counts, and statistical power ($d = 0.5$).

### Falsification Evidence
1. **`FPocket HEADER 0` Is Supervised Regression (Not Zero-ML):** Paper and source inspection proved `HEADER 0` is a supervised regression model trained on ligand pockets (Le Guilloux et al., 2009; later updated in `fpocket 4.2.3` to a 5-feature linear model), contaminating both `fpocket` and `covib`. Reclassified `fpocket` into Traditional ML and added unsupervised Voronoi alpha-sphere volume (`fpocket_volume`) as the zero-ML classical reference.
2. **`COVIB` Unconverged Lanczos HVP & Hybrid Contamination:** Numerical auditing exposed unconverged OpenMM minimization (`max_force = 222.65 kJ/mol/nm`), negative Ritz eigenvalue (`-28.5`), **`194%–4,585%` Lanczos relative residual error**, an invented `0.4 * open_freq + 0.6 * mean_gain` score, cache bypass of invariance checks, and `FPocket` ML contamination (while the preprint relies on AmberTools25 LMOD + PyRosetta `FastRelax` + commercial FTMap). Permanently retired from the active registry.
3. **Missing Holm–Bonferroni Multiplicity Adjustment:** `evalpipe compare` omitted family-wise Holm adjustment across `m = 11` candidates; applying proper Holm correction flipped `deepallo`'s sole `SUPERIOR` verdict from `p = 0.0046` to **`p_Holm = 0.0506 > 0.05` (`NOT_SUPERIOR`)**. Parallel auditing also fixed `C4` PCA eigenvalue degeneracy drift (`32.52–51.95 Å`), monotone non-invariance of pocket projection (switched to Van der Waerden probit), constant-score `PR-AUC = pi_p` loopholes, and homodimer Chain-A tie bias.
4. **Structural Pruning (`27 / 42`) & Falsification of `N >= 150` (`60` Cryptic) Ceiling:** Zero-peeking 8-gate structural curation pruned `27 / 42` `v0.2.1` targets (catching a `5/19` FBPase cluster, flanking missing loops, and `5C90` `MPD` cosolvent covering `53.7%` of allosteric residues). Live database funnels proved the realistic pristine superfamily-unique ceiling is **`N = 61–120` (~`90` total, ~`28` cryptic)**, rendering an interim OBF split (`n_cry = 4–8`, Wilcoxon infeasible) unviable and motivating the consolidated 2-way `Tier 1 Dev` / `Tier 2 Holdout` split (`~90.7%` power at $d = 0.5$).

### Scientific Takeaway
Legacy geometric tools can conceal supervised scoring weights, custom physics ports require independent residual-norm convergence checks, multiplicity adjustment directly governs superiority claims, and benchmark target counts must be grounded in live superfamily-unique database funnels.

---

## Entry `NR-006` — Assembly Header Stripping, Specificity Length Confounding, `STRESS`/`APOP` Forensics & 4-Paradigm `v1.1` Ceiling

### Hypothesis
(1) Biological-assembly `_asm1.cif` files, `aux_rigid_negatives` specificity scoring, and pooled holo-ligand `DCC` evaluation were unbiased in `v1.0`; (2) `STRESS` and `APOP` could be faithfully benchmarked as clean zero-ML baselines; and (3) expanding to `52` solvers across 4 paradigms (`classical`, `traditional_ml`, `deep_learning`, `hybrid`) on clean `v1.1` (`n = 25`) would yield statistically `SUPERIOR` learned or hybrid winners.

### Experimental Setup & Metrics
- **Scope:** Independent audit of `evalpipe`, `scripts/build_manifests.py`, `v1.0` `tier1_dev` (`n = 25`) and `aux_rigid_negatives` (`n = 14`), `42` hybrid papers (`19` repos), and full `52`-solver certification on `v1.1` (`evalpipe 0.4.0` / `Protocol v3.3`).
- **Metrics:** Resolution-tier assignment, `SepAUROC` vs `Z_spatial` specificity, per-instance `DCC`, `PR-AUC`, `p_Holm`, leakage inflation, and `R1 -> R3` retention.

### Falsification Evidence
1. **Three Critical Harness Confounders:**
   - **Silent `_asm1.cif` `R3` Misclassification:** `5 / 25` (`20%`) biological assemblies stripped `_refine` resolution headers, misclassifying all-atom structures (`7.31–8.15` heavy atoms/res) as `R3`, zeroing `rSASA`, and imposing an artificial **`-20%` denominator penalty** on `18` all-atom solvers. Fixed by propagating manifest fallback resolution and capping headerless all-atom assemblies at `R2`.
   - **`aux_rigid_negatives` `4.39×` Length Confounder & Empty-Seed Artifact:** Because `v1.0` `tier1_dev` (median `584 aa`, `52%` oligomeric) was `4.39×` longer than `aux_rigid_negatives` (median `133 aa`, `0%` oligomeric), raw length alone achieved `SepAUROC = 0.9800`, giving `random_noise` a fraudulent **`0.9371`** specificity score while empty seeds produced `1.0000` or `0.0000` for seeded solvers. Fixed via Within-Protein Spatial Null-Z (`Z_spatial`, dropping `random_noise` to `0.4114`), `log(N_surf)` residualization, oligomer-matched negatives, and seeded-solver quarantine with a 12-residue BFS pseudo-seed diagnostic.
   - **Multi-Ligand Oligomer-Center `DCC` Collapse:** Pooling symmetric ligand copies averaged their coordinates into the empty oligomer center (`1PVD_2VK8_2OP` oracle `DCA = 1.89 Å` vs `DCC = 25.97 Å`). Fixed via per-instance Kabsch alignment and `min` distance across ligand copies.
2. **Dataset Purity Audit (`14 / 25` `tier1_dev` & `7 / 14` Rigid Negatives Pruned):** Strict structural curation pruned `14 / 25` `v1.0` targets (active-site inversions `2E88`/`9FJF`, exogenous Fab/Nb chaperones `8JXS`/`9FJF`, stripped 66-bp nucleic acids `9MN8`, broken subunits `7DY4`/`8OOG`/`9V20`, `_asm1.cif`-hidden missing loops `5J71`, cardiolipin `1U7C`, covalent `6BL1`) and `7 / 14` rigid negatives — catching a critical biological false negative: **`6I7U` (Alpha-1-antitrypsin)** is a conformational-switching **serpin with a validated cryptic allosteric pocket (GSK716 / Trp194-s4A)**. Rebuilt `v1.1` (`25` `tier1_dev` [`11` cryptic], `25` `tier2_holdout`, `14` size-matched rigid negatives; `0 / 1,773` cross-tier leakage).
3. **`STRESS` Disqualification & `APOP` Upstream Forensics:** Our Cα-ANM rewrite of `STRESS` diverged fundamentally from official heavy-atom MC probe docking + MMTK Hinsen springs, while the upstream binary (`bindingSites`) is an unrunnable 2016 32-bit x86 Linux ELF tied to Python 2 + deprecated `MMTK`; permanently disqualified. Official `Ambuj-UF/APOP` passed zero-ML purity but exposed three upstream source defects (`allostery.py:170,197,219-227`: unguarded `np.std` `NaN` on 1-pocket targets, 9 vs 15 mode slicing, and `rem_mode = None` breaking injective mode pairing); preserved verbatim with wrapper NaN guard (achieving `PR-AUC = 0.1550`, #1 zero-ML).
4. **4-Paradigm `v1.1` Empirical Falsifications (`52` Solvers):** **`0 / 50`** active non-control solvers achieved `SUPERIOR` against `pykvfinder` (`0.1260`), `fpocket_volume` (`0.1089`), or `p2rank` (`0.1345`). `deepallo` exhibited **`+0.2217` ASD memorization** (`0.3165` leaked vs `0.0948` on `13/25` clean, trailing `pykvfinder` by `-0.0372`); `allopred` timed out on `9/25` assemblies under `900 s`; `bio3d_nma_cna` scored `0.0%` `Top-5` (`0.0254`); `vn_egnn` collapsed degenerately on `9/25` targets (`0.0257`); and all-atom solvers across all 4 paradigms suffered `100%` `Tier R3` failure.

### Scientific Takeaway
Biological assemblies strip crystallographic metadata silently, size mismatches destroy specificity benchmarks, and serpin negative controls can conceal cryptic pockets. On uncontaminated `v1.1`, no classical, ML, DL, or hybrid method statistically beats zero-ML `pykvfinder`.

---

## Entry `NR-007` — Statistical/Timeout Blind Spots, Formula-Purity Retirements & `R1 -> R2` Sidechain Fragility

### Hypothesis
(1) Two-sided step-down Holm, parametric prevalence-covariate OLS, hard `900 s` `SIGALRM` timeouts, and multi-patch oligomer Control 2A draws were statistically neutral; (2) `bio3d_nma_cna` and `encom_nrgten` implemented published allosteric site scorers; and (3) `v1.2` rescues (`vn_egnn` raw logits, `allopred` uncapping) plus one-sided Holm would allow learned/hybrid baselines to surpass `pykvfinder` and retain performance under `R1 -> R2` Cβ degradation.

### Experimental Setup & Metrics
- **Scope:** Five-stream independent audit across `94` harness parameters, `52` baseline implementations, wild-type/solubility dataset curation (`v1.1 -> v1.2`, `25` `tier1_dev`, `14` `aux_rigid_negatives`), and `50`-solver certification (`evalpipe 0.5.0` / `Protocol v3.4`, `1,250 / 1,250 ok`) including `R1 -> R2` Cβ and `R1 -> R3` Cα ablations.
- **Metrics:** One-sided vs two-sided `p_Holm`, nonparametric prevalence neutrality, liveness watchdog completion, `Z_spatial` size-residualized specificity, and `R1 -> R2` / `R1 -> R3` `ΔPR-AUC`.

### Falsification Evidence
1. **Five Newly Proven Statistical & Geometric Blind Spots:**
   - **Two-Sided Holm Step-Down Gaming:** Feeding `p_two_sided` into step-down Holm allowed significantly *inferior* solvers (`ΔPR-AUC < 0`) to absorb top Holm multipliers (`5` inferior solvers shrank `apop`'s global multiplier from `50 -> 45`). Fixed by enforcing strictly **one-sided superiority p-values** (`p_1sided = 1.0` whenever `mean_diff <= 0` or `median_diff <= 0`).
   - **Reverse-Incentive Centered-OLS Paradox:** Parametric OLS rewarded prevalence confounding (high $R^2$ shrank residual SE) while penalizing skewed unconfounded vectors (`apop vs fpocket_volume`: $R^2 = 0.0143$, OLS `p = 0.0891` despite BCa LCL `+0.0134 > 0`). Replaced with `prevalence_neutrality_nonparametric_check` and aligned AUROC to directional non-regression (`mean_diff >= 0`, BCa LCL `>= -0.02`).
   - **`900 s` `SIGALRM` Bias Against $O(N^3)$ Physics:** Caused `21 / 22` `v1.1` timeouts and leaked child trees; replaced by the CPU-Progress Liveness Watchdog (`300 s` stall / `7,200 s` ceiling, `os.wait4` accounting, 4-state failure taxonomy).
   - **Control 2A Homo-Oligomer $\sqrt{K}$ Variance Collapse:** Drawing $K$ independent random BFS patches on $K$-mers shrank `patch_null_sd` by $\sqrt{K}$ (up to `2.45×`), inflating `patch_z_score` for SE(3)-invariant solvers; fixed with single-patch symmetry-preserving null draws.
   - **Oracle Projection Ceiling & Symmetry Slot Exhaustion:** Five `v1.1` sites spanned `> 24 Å` (capping a 100% Oracle at `JI = 0.53–0.89`) while symmetric solvers filled Top-5 with duplicate homo-oligomer copies; addressed by co-reporting `oracle_ceiling_max_ji`, `symmetry_collapsed_top5`, `native_pocket_max_ji_top5`, and `size_residualized_sep_auroc`.
2. **Published-Formula Purity Retirements (`bio3d_nma_cna`, `encom_nrgten`):** Source auditing proved `bio3d_nma_cna` never read `net$communities` (emitting a wrapper-invented shortest-path score after burning up to `900 s` on Girvan–Newman clustering), and `encom_nrgten` invented `mean(|DCCM|)` (`AUROC = 0.3366`) because upstream `nrgten` publishes no residue allosteric site scorer. Both were permanently retired and guarded in CI (`52 -> 50` active baselines).
3. **Wild-Type & Soluble Curation (`15 / 25` `tier1_dev` & `9 / 14` Rigid Negatives Repaired/Pruned):** Enforcing zero-waiver solubility (`TM == 0`), wild-type UniProt alignment, peer-reviewed DOIs, apo inhibitor bans, and per-instance site splitting retired `11` defective `v1.1` targets (e.g., catalytic substrate `3UGJ_6JTA_GLN`, 7-TM GPCR/channels `4BUO`/`7PHI`/`9HWK`, open-locked mutant `9CBZ_7SQ6_AQV` which had driven `47.6%` of `v1.1` `apop`'s `ΔPR-AUC`, and loss-of-function `7BSK`), repaired `4` iconic systems to WT (`1VQQ`, `1NB4`, `4F91`, `8EMS`), and upgraded `aux_rigid_negatives` (`14/14` WT, `85.7%` oligomers, median `776 aa`).
4. **Wrapper Rescues vs Persistent `v1.2` Falsifications (`1,250 / 1,250 ok`):** Engineering rescues lifted `vn_egnn` `5.1×` (`0.0257 [16/25] -> 0.1294 [25/25]`), `allopred` `2.15×` (`0.0554 -> 0.1189 [25/25]`), and resolved `fpocket`, `frustratometer_awsem`, and `ifsite` edge cases (`0` failures across `50` solvers). Nevertheless:
   - **`0 / 48` `SUPERIOR` vs `pykvfinder` (`0.1468`):** Only `af2bind` passed within-paradigm `SUPERIOR` against #2 `fpocket_volume` (`p_Holm = 0.0271`), failing global multiplicity (`0.1002`) and Zero-Leakage (`0.0916`).
   - **Extreme Leakage Inflation Persisted:** `unisite_3d` (`+0.1872`, `0.2921 -> 0.1048` clean / `0.0620` Strict-L0) and `deepallo` (`+0.1849`, `0.3111 -> 0.1262` clean, trailing `pykvfinder` by `-0.0365`).
   - **Severe `R1 -> R2` Cβ Sidechain Fragility:** Stripping sidechains beyond Cβ sharply degraded cavity and sidechain-GNN leaders (`grasp -0.1568`, `kalasanty -0.1053 [2/25 ok]`, `deepallo -0.0888`, `fpocket_drug_score -0.0867`, `pykvfinder -0.0854`, `deeppocket -0.0815`, `apop -0.0754`), and `R1 -> R3` caused `100%` failure across all `23` all-atom solvers.

### Scientific Takeaway
Two-sided step-down Holm, parametric OLS prevalence checks, hard wall-clock kills, and wrapper-invented readouts distort cross-paradigm comparisons. Even at `100%` solver completion on clean WT soluble proteins, `0 / 48` methods beat zero-ML `pykvfinder` and sidechain stripping collapses all-atom leaders.

---

## Entry `NR-008` — 5-Paradigm Certification, Formula-Purity Pruning, Quantum Literature Boundary & Cross-OS Parity

### Hypothesis
(1) All remaining `v1.2` classical solvers reflected published site-scoring equations and `mef_allosite` was a 2-way `H-MD` model using `MathFeature` k-gap features; (2) `v1.2` `aux_rigid_negatives` was unconfounded across imaging resolution; (3) the peer-reviewed literature contained reproducible Quantum-Hybrid (`H-*Q`) checkpoints and unitary CTQWs would localize distal allosteric sites on dense 3D RINs; and (4) `fpocket 4.2.3` was bit-identical across Linux and macOS.

### Experimental Setup & Metrics
- **Scope:** Full 5-paradigm audit and `v1.3` certification (`allostery v0.8.0` | `evalpipe 0.6.0` / `Protocol v3.5` | schema `v4.0.0`, `29` compact JSONs under [experiments/results/](results/)): `44` active baselines (`m_global = 42`) + `6` quarantined PAVA ablations evaluated across `tier1_dev` (`n = 27`: `17` preformed, `10` cryptic), resolution- & size-matched `aux_rigid_negatives` (`n = 11`), and `aux_kinase_allostery` (`n = 18`); `126`-paper full-text Quantum/Quantum-Hybrid audit (`56` Pure Quantum, `70` Quantum-Hybrid, `40` repos); and `14`-solver macOS ARM64 vs Linux x86_64 numerical parity test.
- **Metrics:** `PR-AUC`, `AUROC`, `max-JI@5`, `Top-5`, `p_Holm_global (M=42)`, `L2/L3` & `Strict-L0` inflation, `Z_spatial` & `H*_ann` specificity, `R1 -> R2` / `R1 -> R3`, `connectivity_matrix` invariance drift, elementary 2q gate counts, and cross-OS `max|diff|` / Spearman $\rho$.

### Falsification Evidence
1. **Published-Formula Purity Retirements & PAVA Quarantine (`m_global: 48 -> 42`):**
   - Permanently retired `proflex_rigidity` (upstream FIRST/ProFlex outputs rigid-cluster partitions, not a residue allosteric score; wrapper invented a boundary-entropy heuristic) and `stt_kirchhoff_compliance` (wrapper-invented variant not published as an allosteric site scorer in Ciftci & Erman, 2026); both slugs are CI-banned.
   - Quarantined the `6` wrapper-added PAVA distance-detrended companions into `allostery.registry.ablation_registry` (reported transparently in [classical_physics.md](benchmarks/classical_physics.md) §5 without polluting `m_global = 42`).
2. **`v1.2 -> v1.3` Manifest Purity & Resolution-Confounder Elimination:**
   - Pruned `1B4A_1B4B_ARG` (`12` overlapping duplicate sites + CATH `1.10.10.10` collision with `1E2X_1H9G_COA`) and `7DE1_7UXZ_GKP` (unpublished orthosteric reference `7ILM`); repaired `1YGY_3DC2_SER` symmetric tetramer mapping (`2 -> 4` sites, `24 -> 48` aa, cryptic `RMSD = 2.188 Å`) and `1E2X_1H9G_COA` covalent `COA+MYR` clustering (`32 -> 54` aa).
   - Rebuilt `aux_rigid_negatives` (`n = 11`, `81.8%` oligomers, median `808 aa`, max RMSD `0.4737 Å`), purging holo tetrasaccharide `9FHY`, pore-forming toxin `8BEZ`, mutant `1QL0`, ROAD hits (`2ILI`/`2NWD`), and ultrahigh-res confounders — eliminating `v1.2`'s severe X-ray resolution confounder (**`MWU p = 0.000138 -> 0.8844`**, `AUROC = 0.4832` vs `tier1_dev`). Added `aux_kinase_allostery` (`n = 18`, `5` KLIFS groups, `0` Tier 3 overlap), locking `5` manifests (`89` entries, `0 / 1,733` cross-tier leakage, `0 / 731` within-tier redundancy).
3. **Baseline Alignment & Provenance Forensics (`unisite_3d`, `mef_allosite`, `af2bind`, `naive_proximity`):**
   - **`mef_allosite` Is 3-Way `H-CMD` with `0 / 36` `MathFeature` Columns:** Inspecting all `12 / 12` official AutoGluon 0.6.2 `WeightedEnsemble_L2` checkpoints proved **`11 / 12` assign nonzero weight to deep neural networks** (`NeuralNetTorch`/`NeuralNetFastAI`, mean **`29.33%`**, up to `86.67%`) alongside FPocket geometric features and GBDT/ET/KNN learners (`H-MD -> H-CMD`). Feature auditing confirmed `0 / 36` features come from `MathFeature/Kgap.py` (`16` FPocket, `5` Biopython, `15` PyBioMed).
   - **Key Wrapper Alignments & Upstream Disclosures:** Fixing `naive_proximity` oligomeric centroid collapse to deduplicated minimum orthosteric distance dropped it from `0.0879` to **`0.0318`** (`AUROC = 0.3146`), allowing natively QR-normalized `bond_to_bond_track_a` (`0.0679`) to achieve the sole Track A `SUPERIOR` verdict vs `naive_proximity` (`p_Holm_global = 0.0002`, `r_rb = +0.8836`). Promoting `unisite_3d` to native Cα (`AlphaCarbonNode`) + nearest-32 `SpatialEdge(10 Å, 32)` made it **#1 overall `Tier R3` (`0.1944`)**, **#1 `AUROC` (`0.7217`)**, and **#1 kinome (`0.3637`)**. Additional alignments fixed `sbsmma` (exact Hinsen `860k*d - 239k` + per-site clamping), `bond_to_bond` (`src_edges` exclusion; `1WCF_5KDF_6RU` upstream `bagpype` `UnusualHydrogenError` strictly penalized at `26/27`), `essa_fpocket` (ProDy `rankPockets()` rounding parity), and `seq2pocket` (`p_sm > 0.4` gate + `.eval()`). Disclosed upstream `ColabDesign` `rm_target_sc=True` retaining masked sidechain coordinates (`af2bind` `R1 -> R2` `+0.0089` shift).
4. **Quantum Literature Boundary (`126` Full-Text Papers) & Unitary CTQW Walls:**
   - **Global `0 / 70` Quantum-Hybrid Checkpoint Gap:** **Mohtashim, Sajjan & Kais (2026, *JACS*)** (`ctqw_rin_mohtashim`) is the sole peer-reviewed, open-source, static-apo, zero-MD Tier-1 Pure Quantum baseline globally; **`0 / 70`** Quantum-Hybrid (`H-*Q`) papers ship reproducible pretrained checkpoints (`H-MDQ = 0`, `H-CMDQ = 0`). `RinQ` was disqualified (classical `dimod` SA only + asymmetric-$Q$ bug in `12/13` notebooks).
   - **Unitary CTQW Limits on Dense 3D RINs:** Short-time seeded classical quantum-inspired **`qdgp_saarinen`** scored `PR-AUC = 0.0337` (`AUROC = 0.3382`, Control 2A patch $z = -0.3231$, `N1`/`N4` nulls `0.0504`/`0.0552` > observed), showing short-time un-detrended unitary walks share equilibrium proximity anti-bias. Unseeded Pure Quantum **`ctqw_rin_mohtashim`** (`5B_Early_FTQC`, `4.23e5–9.96e6` elementary `{rz, sx, x, cx}` 2q gates, `K <= 16` live Qiskit/Aer `15/15 PASS`, exact `R1 = R2 = R3 = 0.0606`) scored **`0.0606`** on `tier1_dev` (`AUROC = 0.5165`, `Top-5 = 0.0%`) while jumping **`2.05×` to `0.1245`** (`Top-5 = 22.2%`, `DCC = 44.4%`) on compact single-domain kinases (`aux_kinase_allostery`), directly confirming unseeded eigenvector-centrality correspondence (`Wang et al., 2022`) and unitary localization on large oligomers (`Böttcher & Porter, 2025`).
5. **Upstream `fpocket 4.2.3` `libc rand()` Cross-OS Variance:** Across `14` solvers tested on macOS ARM64 vs Linux x86_64, `11 / 11` non-`fpocket` solvers passed strict parity (`<= 1.51e-05` GPU neural, `<= 1.70e-10` CPU/quantum, `0.00e+00` median for `ifsite`). All `3` `fpocket`-dependent solvers (`fpocket` `1.436`, `essa_fpocket` `6.128` on `1YGY`, `deepallo` `2.79e-02` on `1YGY`, min $\rho \ge 0.9903$) showed deterministic glibc-vs-Darwin `rand()` variance across 2,500 Monte Carlo volume draws plus Qhull borderline flips. Preserved verbatim; 100% of official `v1.3` certification runs execute on one homogeneous Linux x86_64 host (`inv = True`, `0.00e+00` drift).
6. **Persistent 5-Paradigm `v1.3` Empirical Ceiling (`1,187 / 1,188 ok`, `50 / 50` `SE(3)+Perm` Invariant):** **`0 / 42`** active non-control solvers achieve `SUPERIOR` against `pykvfinder` (`0.1472`), `fpocket_volume` (`0.1207`), or `p2rank` (`0.1271`), and **`0 / 10`** 5-paradigm champion pairs ([cross_paradigm_tier1_champions.json](results/cross_paradigm_tier1_champions.json)) pass `SUPERIOR`. Memorization remains the primary driver of top raw ML/DL/Hybrid scores: `deepallo` **`+0.1944`** (`0.3023` leaked vs `0.1079` clean / `0.0653` Strict-L0), `unisite_3d` **`+0.1274`** (`0.1048` clean / `0.0620` Strict-L0), `af2bind` **`+0.1222`** (yet retaining `0.1534` on `24/27` clean and `0.1452` on `14/27` Strict-L0), and `grasp` **`+0.0752`** (`0.1852` clean / `0.1581` Strict-L0). Full panel-separated results live in [experiments/README.md](README.md) and `experiments/results/*_{tier1_summary,tier1_comparisons,tier1_leakage_comparisons,tier1_ablations,aux_rigid_specificity,aux_kinase_summary}.json`.

### Scientific Takeaway
Across all 5 formal paradigms (`44` active baselines on `v1.3`), zero classical, learned, hybrid, or unitary quantum baseline achieves certified `SUPERIOR` over zero-ML `pykvfinder` (`0.1472`). Unseeded and short-time unitary CTQWs hit localization and proximity walls on dense 3D RINs while full-$N$ log-encodings incur `5B_Early_FTQC` gate budgets — directly motivating Stage 2+ orthosteric-seeded physicochemical Hamiltonians (`H1`/`H5`), open-system ENAQT dephasing (`H2`), `5A_NISQ` $K \le 16$ Schur/Kron coarsening (`H3`), and zero-MD `R3`-safe Quantum-Hybrid fusion (`H4`/`H6`) in [quantum_solution_roadmap.md](research/quantum_solution_roadmap.md).

---

## Template for Future Negative Results (`NR-009`+)

Keep future entries concise (`~1` page per entry), strictly focused on scientific hypotheses and quantitative falsifications rather than engineering change logs:

```markdown
## Entry `NR-00X` — <Concise Title of Falsified Scientific Hypothesis>

### Hypothesis
- **Hypothesis ID:** `H<1..6>` ([quantum_solution_roadmap.md](research/quantum_solution_roadmap.md)) | **Stage / Gate:** Stage `<2..6>` (`M2.<k>`)
- **Solver / Module / Track:** `<solver_name>` (`<module>`, Track `A | B | C`)
- **Claim:** <Exact falsifiable scientific claim and pre-registered success threshold.>

### Experimental Setup & Metrics
- **Dataset Tier:** `v1.3` `tier1_dev` (`n=27`) | `aux_rigid_negatives` (`n=11`) | `aux_kinase_allostery` (`n=18`) | `tier2_holdout` (`n=26`, Stage 6 only)
- **Provenance:** `evalpipe 0.6.0` (`Protocol v3.5`, schema `v4.0.0`) | Compact JSON: `experiments/results/<paradigm>_tier1_summary.json`

### Falsification Evidence
- **Primary Endpoints:** `PR-AUC`, `AUROC`, `max-JI@5`, `Top-5`, paired Wilcoxon `p_Holm`, `r_rb`, 95% BCa CI.
- **Strata, Leakage & Ablations:** Preformed vs. Cryptic, Full vs. `L2/L3` / `Strict-L0` (if ML), `R1 -> R2` / `R1 -> R3`, `Z_spatial` / `H*_ann`, and Control 2A / `N1`–`N4` / connectivity axes.

### Scientific Takeaway
- **Root Cause:** <Physical, mathematical, representation, or hardware-noise mechanism explaining the failure.>
- **Disposition & Disclosure:** `Pruned Family` | `Honest Pivot` | <Exact takeaway to carry into manuscript & next stage.>
```
