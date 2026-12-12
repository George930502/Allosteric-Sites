# Fair, Scientific-Neutral Evaluation Protocol Specification (Protocol v3.2)
## Controlled Benchmarking Across Classical, Traditional ML, Deep Learning, Cross-Paradigm, and Quantum Allosteric Scanners

> **Harness Version:** `evalpipe 0.3.0` (Protocol `v3.2`, implementing all `12` audited adversarial fairness safeguards `F-RT-01`–`F-RT-12` plus `F-RT-14` and `F-RT-17`, strict D4 4-group taxonomy isolation, uniform `900.0 s` `SIGALRM` timeouts, and `v1.0` 4-tier manifest verification).  
> **Evidence Base:** Grounded in our consolidated canonical bibliography ([references.bib](../references.bib)), integrating benchmarking methodology and scientific neutrality (`Maier-Hein 2024`, `Reinke 2024`, `Richardson 2024`, `McDermott 2024`, `Williams 2021`, `Flach & Kull 2015`, `Demšar 2006`, `Benavoli 2017`, `Wiesenfarth 2021`, `Varoquaux & Cheplygina 2022`, `Ash et al. 2025`, `Buttenschoen 2024`) alongside permanent pre-`v1.0` falsifications logged in [negative_results.md](../../experiments/negative_results.md) (`NR-000`–`NR-005`).  
> **Protocol Design Summary:** Implemented natively in `src/evalpipe/` on top of the SHA-256 locked **`v1.0` `70`-entry suite** (`25` `tier1_dev` / `24` `tier2_holdout` / `7` `tier3_challenge` / `14` `aux_rigid_negatives`; `49/49` primary superfamily-unique $N_{\text{eff}} = 49$; `0 / 1,727` cross-tier leakage):
> 1. **Two-Pass Holm–Bonferroni (`F-RT-01`) + Exact Tie-Averaged `PR-AUC` (`F-H5`) + `AUROC` + Prevalence-Covariate-Adjusted OLS (`~ log(pi_p) + log(N_dist)`) Co-Gate** with order-invariant BCa seeding (`F-RT-14`), exact `distal_mask` denominator alignment (`F-H6`), and degenerate constant-score failure enforcement (`np.ptp <= 1e-12` -> `status="failed_degenerate"`, `F-RT-11`);
> 2. **Strict D4 4-Group Taxonomy & Quarantine (`F-RT-02`) + Stratum-Pure Cluster Collapsing (`F-RT-03`)**: Separates `classical`, `traditional_ml`, `deep_learning`, and quarantined `cross_paradigm` leaderboards with `(track, seed, ml)` parity guards, blocking opposite-sign stratum cancellation, and 50/50 IPW non-regression (`stats.py`, `compare.py`);
> 3. **Distance-Shell (`±5 Å`) Contiguous BFS Surface-Patch Permutation Primary Null (`F-RT-08`) + Orthosteric-Masked `N4` (`F-RT-09`)**: Eliminates smooth/sparse residue-MWU FPR inflation and orthosteric false-positive leakage in random-seed controls (`controls.py`, `runner.py`);
> 4. **Monotone-Invariant Van der Waerden Probit Projection & Symmetric Homodimer Tie-Breaking (`F-RT-06`, `F-RT-12`, `F-RT-10`, `F-RT-17`)**: Floor-relative sparsity (`<= s_min + 1e-12`) + probit normal-scores cohesion guard (`score_cohesion_sigma = 1.0`), chain-interleaved homodimer tie-breaking, multi-site `allosteric_sites` `max_{S_m} JI`, primary `JI >= 0.25` Top-5 hit rate, and Kabsch-aligned holo ligand `DCA <= 4.0 Å` / `DCC <= 10.0 Å` (`projection.py`, `metrics.py`);
> 5. **Harmonized Structural Graph Physics & Tier `R3` Purity (`F-H3`, `F-H8`, `F-RT-07`)**: Canonical `beta = 0.5`, harmonized covalent backbone `eps_bb = -1.5`, `MSE -> MET` (`SE -> SD`), zero `rsasa_array` on Tier `R3` (eliminating buried-to-surface hallucination), explicit `r3_policy` metadata, and mandatory synthetic `R1 -> R3` Dev ablation (`hygiene.py`);
> 6. **Plug-and-Play Dual-Track Harness & Uniform Timeout (`F-H2`, `F-RT-04`, `F-RT-05`)**: Canonical `evalpipe.contract`, monomer + multi-chain oligomer `--verify-invariance`, uniform `--timeout-sec 900.0` (`SIGALRM`), gated `N1`/`N2` nulls, built-in sanity controls (`RandomNoiseSolver`, `NaiveProximitySolver`), and holdout anti-peeking locks (`runner.py`, `compare.py`);
> 7. **Occam's-Razor Simplification:** Non-blocking diagnostics cleanly separated in §8.

---

## 1. Domain Benchmarking Evidence & Neutralized Leakage / Bias Failure Modes

| # | Documented Failure Mode | Quantitative Evidence | Mandatory Safeguard in Protocol `v3.2` (`v1.0`) |
| :-: | :--- | :--- | :--- |
| **1** | **Sequence, Structural & Superfamily Homology Leakage** | `AlloBench` (Maity 2025): after UniRef50 de-leaking, all 10 predictors dropped `<60%` at `JI > 0` and `≤18%` at `JI > 0.5`. `CryptoBench` enforces `10%` seq-ID splits; `DockGen`/`PLINDER` show remote superfamily leakage persists even at `<30%` seq-ID. | **Locked `v1.0` 4-Tier Split** enforcing `<30%` seq-ID (`max_seq_id = 0.2923`), length-ratio-guarded `<0.50` TM-score (`max_tm_score = 0.4592`), AND **`0` PDB-chain CATH/Pfam/ECOD overlaps** (`0 / 1,727` cross-tier violations; `1` representative per superfamily, $N_{\text{eff}} = 49$). |
| **2** | **Holo-Conformation, Cosolvent & SASA Leakage** | `AlloDyn` (Pryakhin 2026): uncleaned holo inflates `fpocket` F1 `0.43 → 0.60`. `CryptoBench`: `P2Rank` AUPRC drops `0.34` (holo) → `0.21` (apo). Pre-`v1.0` audits (`NR-005`) showed crystallization cosolvents prop open apo pockets. | **Zero-cosolvent experimental apo inputs** in Tiers 1–2 (`0%` non-water organic cosolvents/polyatomic salts `<= 4.5 Å`; `0%` flanking missing loops `<= 5.0 Å`); **Dual-Reporting Control** on `1OPL` (`holo_memory_caveat=True`) paired against truly myristoyl-empty `2G1T` (`2.593 Å`) + `1OPL` kinase-only (`242–513`). |
| **3** | **Inconsistent `DCC` vs. `DCA` Definitions** | `P2Rank` calls 4 Å center-to-closest-atom "DCC" (actually **DCA**); `LIGYSIS` uses true center-to-center `DCC ≤ 12 Å`; both undefined on ligand-free `5TBY→6C1H` and `1NKP`. | **Residue-Set `JI`** and **`PR-AUC` / `AUROC`** are universal; Kabsch-aligned **`DCA ≤ 4.0 Å`** and **`DCC ≤ 10.0 Å`** are explicitly separated and strictly scoped to atomic-ligand holo pairs (`N/A` on `5TBY→6C1H` and `1NKP`). |
| **4** | **Orthosteric vs. Unconditioned & Cross-Paradigm Conflation** | `Eccleston (2025)`: orthosteric conditioning boosts pLM AUROC from `0.82–0.88` to `0.932–0.948`. Mixing ML-assisted pocket scores into classical physics contaminates baselines (`NR-003`, `NR-005`). | **Dual-Track + D4 4-Group Architecture:** `Track A` (fixed `GraphBundle`, zero ML) is NEVER merged with `Track B`; pure `classical`, `traditional_ml`, and `deep_learning` leaderboards are strictly isolated from quarantined `cross_paradigm` hybrids (`compare.py`). |
| **5** | **Class Imbalance & Prevalence Distortion** | Across allosteric proteins, distal site prevalence $\pi_p$ varies by an order of magnitude. Raw `PR-AUC` correlates strongly with $\pi_p$ (`Richardson 2024`, `McDermott 2024`, `Williams 2021`), while clipped `AUPRG` collapses at weak signal and biases noise (`NR-001`). | **Exact tie-averaged `PR-AUC`** (single primary early-retrieval endpoint for FWER) paired with mandatory **Prevalence-Neutrality Co-Gate**: unconditionally prevalence-invariant **`AUROC`** + **prevalence-covariate-adjusted OLS (`~ log(pi_p) + log(N_dist)`)**. |
| **6** | **Majority-Stratum Domination & Passive Cancellation** | Preformed sites outnumber cryptic sites (`18/25` Dev, `18/24` Holdout). Large preformed gains can mask cryptic regressions under equal-weight averaging (`NR-001`). | **Blocking Anti-Cancellation Guard (`stats.py`):** `opposite_sign_cancellation == False` and **50/50 IPW non-regression** are hard blocking gate conditions on global superiority claims; both tiers satisfy cryptic Wilcoxon feasibility (`n = 7` Dev, `n = 6` Holdout). |
| **7** | **Asymmetric Preprocessing, Resolution Blind Spots & Multi-Site False Negatives** | Truncated assemblies, stripped cofactors, chain breaks, missing `R2` Cryo-EM exposure, and unannotated secondary allosteric sites distort static-apo comparisons (`Wu 2021`, `LIGYSIS 2024`, `NR-005`). | Mandatory **Preprocessing Covariate Flags** emitted natively by `hygiene.py`, `11/49` (`22.4%`) real Cryo-EM `R1/R2` targets, `6/49` LIGYSIS `known_secondary_allosteric_residues`, intact `Assembly 1 <= 2,000 aa`, and **Synthetic `R1 → R3` Dev Ablation**. |
| **8** | **Orthosteric-Border Overlap & Fusion-Tag Artifacts** | `CASBench`: `30%` of sites border orthosteric residues (e.g., KRAS `Cys12`/P-loop). | Strip non-native fusion tags; mask orthosteric residues + ligand-only `4.5 Å` buffer; dual-report `21-aa` full & `14-aa` strictly distal Switch-II core on `4OBE→6OIM`. |
| **9** | **Multi-Pocket Scale Distortion, Score Monotonicity & Homodimer Tie Bias** | Fixed `top 15%` starves small proteins and percolates large ones; raw-score MAD thresholds break monotone invariance; lexicographical tie-breaking favors Chain A on symmetric homodimers (`NR-001`, `NR-005`). | **Monotone-Invariant Van der Waerden Probit Projection (`projection.py`)**: small-protein cap `k_cand <= 25%` of `N_surf`, floor-relative sparsity, probit normal-scores cohesion (`score_cohesion_sigma = 1.0`), chain-interleaved homodimer tie-breaking, and `D_max = 24.0 Å` Top-5 clustering. |
| **10** | **Subset-Failure Dishonesty, Smooth-Score Null Inflation & False Alarms** | `AlloBench`/`AlloDyn`: all-atom pocket finders fail on closed apo / `R3` targets. Naive i.i.d. residue nulls over-reject spatially smooth or sparse-zero solvers by `>4×` (`NR-000`, `NR-005`). | **Fixed Full Denominator** (`PR-AUC = 0.0`, `AUROC = 0.5` on failures/timeouts/degenerate outputs), **Distance-Shell (`±5 Å`) Contiguous BFS Surface-Patch Control 2A Primary Null** (`controls.py`), and **`aux_rigid_negatives` (`n = 14`)** inter-protein false-alarm calibration. |

---

## 2. Strict `v1.0` 4-Tier Zero-Leakage Dataset Hierarchy (`70` Locked Entries)

All **`70`** benchmark entries (`49` superfamily-unique primary `VERIFIED_ALLOSTERIC` targets from `ASD2023` + `AlloBench` + `CASBench` + `BioLiP2` + `LIGYSIS` + `7` Tier 3 Challenge entries + `14` Auxiliary Rigid Non-Allosteric Negatives; `0 / 1,727` cross-tier leakage, `max_seq_id = 0.2923 < 0.30`, `max_tm_score = 0.4592 < 0.50`, `0` CATH/Pfam/ECOD superfamily overlaps) are cryptographically SHA-256 locked (`4/4`) in `data/benchmarks/` (historical evolution documented in [benchmark_design_sop.md](benchmark_design_sop.md) and `NR-005`):

| Tier | Role & Access Rule | Locked `v1.0` Size & Composition | Mandatory De-Leaking & Quality Filters |
| :--- | :--- | :--- | :--- |
| **Tier 1: Dev / Calibration** (`tier1_dev.json`) | **Only tier allowed for tuning** ($\beta, \varepsilon_{ij}, \gamma_i, K$, ablations, sensitivity sweeps) | **`n = 25`** ($N_{\text{eff}} = 25$: **18 preformed** + **7 cryptic**; `5` Cryo-EM `R1/R2`; `20` `synthetic_drug_like`, `5` `endogenous_metabolite`; `W_minp_cry = 0.015625 < 0.05` FEASIBLE; `MDE = 0.584`). | `<30%` seq-ID, length-ratio-guarded `TM < 0.50`, and `0` PDB-chain CATH/Pfam/ECOD overlap to Tiers 2, 3, and Aux; X-ray $\le 2.8\text{ Å}$ or Cryo-EM $\le 5.0\text{ Å}$; `0` apo organic cosolvents/polyatomic salts `<= 4.5 Å`; `0` flanking missing loops `<= 5.0 Å`; intact `Assembly 1 <= 2,000 aa`. |
| **Tier 2: Sealed Confirmatory Holdout** (`tier2_holdout.json`) | **Strictly ONE-SHOT, SINGLE-EVALUATION** sealed confirmatory holdout (zero tuning, zero rollbacks after opening; requires `--confirm-one-shot-holdout`) | **`n = 24`** ($N_{\text{eff}} = 24$: **18 preformed** + **6 cryptic**; `6` Cryo-EM `R1/R2`; `20` `synthetic_drug_like`, `4` `endogenous_metabolite`; `W_minp_cry = 0.031250 < 0.05` FEASIBLE; `MDE = 0.597`). Pooled primary = `49` (`13` cryptic, `11` Cryo-EM = `22.4%`, `MDE = 0.408`). | Stratified 50/50 split with `0` cross-tier leakage (`seq_id`, `TM`, `CATH`, `Pfam`, `ECOD`); `6/49` primary targets carry LIGYSIS-style `known_secondary_allosteric_residues`. |
| **Tier 3: Locked Challenge Targets** (`tier3_challenge.json`) | **Zero-shot blind evaluation** with frozen Tier-1 parameters (requires `--unlock-tier3`) | **`n = 7`** entries: **4 official Cleveland Clinic targets** + **3 Dual-Reporting Scientific Controls** (`3` preformed, `3` cryptic, `1` blind; `2 / 1 / 3 / 1`). | Strictly untouched during development; evaluated once under both Official Challenge PDBs and Paired Leakage-Free Controls below. |
| **Aux: Rigid Non-Allosteric Negatives** (`aux_rigid_negatives.json`) | **Specificity & false-alarm calibration panel** (never mixed into primary PR-AUC/AUROC gates) | **`n = 14`** ultra-rigid monomeric non-allosteric proteins (`stratum = "rigid_negative"`). | `>= 20` experimental PDBs, `< 0.50 Å` global Cα RMSD, `0` ASD/BioLiP2 distal small-molecule ligands, `0` cross-tier homology leakage. |

### Dual-Reporting Structural Control Protocol (Tier 3 Challenge Edge Cases)

| Target | Official Challenge Submission Pair (Reported Verbatim) | Paired Leakage-Free Scientific Control (Reported Alongside) | Exact Ground-Truth, Seed & Scope Rules |
| :--- | :--- | :--- | :--- |
| **KRAS G12C** | `4OBE` (Chain B, stripped of `GDP`/`MG`, 170 aa) → `6OIM` (`MOV` Sotorasib; cryptic `3.672 Å`) | Evaluate **both** full 21-aa Sotorasib pocket (`9–13, 16, 34, 58–63, 68–69, 72, 95–96, 99–100, 103`) **and** strictly non-overlapping **14-aa distal Switch-II core** (`58–63, 68–69, 72, 95–96, 99–100, 103`). | Prevents covalent/P-loop proximity (`9–13, 16`) from inflating orthosteric propagation scores; `14/14 = 100%` retained in `eligible_mask`. |
| **BCR-ABL1** | `1OPL` (Chain A, stripped of `MYR`/`P16`, 451 aa, SH3–SH2–Kinase; **`holo_memory_caveat=True`**) → `5MO4` (`AY7` Asciminib, 20 aa, zero ATP overlap) | (1) Paired truly myristoyl-empty apo ABL1 kinase control **`2G1T`** (cryptic `2.593 Å`, un-kinked $\alpha I$ `25.62°`); (2) **`1OPL` kinase-domain-only (`242–513`) scope ablation** alongside full `451 aa` primary (`19/20 = 95%` in `eligible_mask`). | Isolates residual $\alpha I$-kink conformational memory (`108.52°`); SIFTS alignment handles Isoform IB `+19 AA` offset (`T315I` = `T334I`). |
| **Cardiac β-Myosin** | `5TBY` (Chain A motor `1–780`, 775 aa, **20.0 Å EM Homology — Tier `R3` Cα-only**, `w = exp(-beta*eps)`, `eps_bb = -1.5`, `eps_nc = +d/3.8`, `heavy = 0`, `z_b = 0`) → `6C1H` (Tier `R2`, 3.90 Å Cryo-EM) | Paired **Tier `R1` atomic human `P12883` control**: drug-free pre-powerstroke **`9I8P`** (preformed `1.812 Å`, 2.601 Å X-ray) → Mavacamten (`XB2`)-bound **`9GZ2`** (2.90 Å Cryo-EM, **`12` exact `XB2` `4.5 Å` contacts**). | Enforces Tier `R3` Cα-only guardrail on `5TBY` while validating full atomistic chemistry on atomic human `P12883`. |
| **c-Myc / Max (Blind)** | `1NKP` (Heterodimer `A+B`, 171 aa, stripped of E-box DNA `F–J`; SIFTS-mapped `A:897–984→P01106`, `B:202–284→P61244`) | **Locked Orthosteric Seed:** **`29` exact** `Chain A`/`B` residues `≤ 4.5 Å` from E-box DNA `F–J` (computed pre-strip), with **auto-geodesic clustering**. **4 Orthogonal Blind-Validation Proxies + UQ:** (1) Cross-paradigm consensus (`≥ 4` families) + LOO 95% CI; (2) Theoretical druggability & docking viability; (3) AlphaFold pLDDT (`361–454`) & conservation; (4) Control 2A coiled-coil null + 16-pt Latin-Hypercube stability (`≥ 75%`). | Prevents circular self-validation and provides calibrated uncertainty on an IDP/coiled-coil target lacking holo allosteric crystals. |

---

## 3. Deterministic Apo Data-Hygiene, Resolution Physics & Mandatory Preprocessing Covariates

Every baseline and quantum candidate MUST ingest the **exact same preprocessed `CleanedStructure` object** from `src/evalpipe/hygiene.py`:

1. **Conformer, Insertion & Selenomethionine Hygiene (`F-H8`):** Keep `model == 1`, apply harmonized `altLoc` occupancy tie-breaking (highest occupancy first, `'A'` > `'B'` tie-break), remap `MSE -> MET` with BOTH element `SE -> S` and atom name `SE -> SD` for downstream force-field compatibility, and key residues by `(auth_asym_id, auth_seq_id, ins_code)`.
2. **Strict Stripping & Primary Track A Standard:** Remove all `HOH` waters, crystallization buffers/ions (`SO4`, `PO4`, `GOL`, `EDO`, `PEG`), nucleic acids (`1NKP` DNA `F–J`), non-native fusion tags, and bound small molecules (`GDP`/`MG` in `4OBE`, `MYR`/`P16` in `1OPL`). **100% ligand-stripped apo protein-only graphs** are the mandatory Track A primary standard (optional simple-node metal/cofactor retention ablation is allowed only when all compared methods receive the identical node).
3. **SIFTS Canonical Mapping:** Map PDB `auth_seq_id` to canonical UniProt numbering before applying ground-truth or orthosteric masks.
4. **Resolution-Aware Structural Physics & Physical B-Factor Contract (`R1`/`R2`/`R3`):**

| Resolution Tier | Trigger Condition | Permitted Graph Physics | Physical B-Factor & Compliance Prior Contract | Challenge Targets |
| :--- | :--- | :--- | :--- | :--- |
| **Tier `R1`: Atomic** | `res ≤ 3.5 Å` (X-ray or Cryo-EM) | **Full atomistic physicochemical $\varepsilon_{ij}$ (`F-H3`):** Canonical $\beta = 0.5$; H-bonds ($\le 3.5\text{ Å}$), salt bridges ($\le 4.0\text{ Å}$), hydrophobic ($\le 4.5\text{ Å}$), aromatic ($\le 5.5\text{ Å}$), baseline Cα strictly non-backbone, and harmonized covalent backbone $\varepsilon_{\text{bb}} = -1.5$ (no baseline double-count, keeping backbone/non-covalent weight ratio at `~2–5×`). | Allow $z(B_i)$ **ONLY IF** `method == X-RAY DIFFRACTION` **AND** `mean(B) ≥ 5.0 Å²` **AND** `std(B) > 1.0 Å²`. For Cryo-EM (`9GZ2` and `v1.0` Cryo-EM entries), set `z_b = 0.0` and use AlphaFold pLDDT + Cα burial. | `4OBE`, `6OIM`, `1OPL`, `5MO4`, `1NKP`, `9I8P`, `9GZ2` |
| **Tier `R2`: Intermediate** | `3.5 Å < res ≤ 5.0 Å` | **Coarse-grained Cβ / side-chain centroid chemistry** at $r_{C\beta} \le 7.5\text{ Å}$ + harmonized covalent backbone $\varepsilon_{\text{bb}} = -1.5$ ($\beta = 0.5$). | **HARD BAN on PDB $z(B_i)$** (`0.0`); use AlphaFold pLDDT + Cα burial / $L_{jj}^+$. | `6C1H` (3.90 Å Cryo-EM) + `v1.0` `R2` Cryo-EM targets |
| **Tier `R3`: Low-Res EM / Homology** | `res > 5.0 Å` OR `EM Homology` / missing side-chains | **HARD BAN on heavy-atom cutoffs (`heavy = 0`) & zero `rsasa_array` (`F-RT-07`)!** Use **Cα distance-exponential physics** $w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$ with $\varepsilon_{\text{bb}} = -1.5$ ($|i-j|=1$) and $\varepsilon_{\text{nc}} = +d_{ij}/3.8$ ($r_c = 8.0\text{–}10.0\text{ Å}$). | **HARD BAN on PDB $z(B_i)$** (`z_b = 0.0`, blocking `5TBY`'s fake `mean=2.34, std=1.11` B-factors). Use AlphaFold `AF-P12883-F1` pLDDT + Cα burial / $L_{jj}^+$. | **`5TBY` (20.0 Å EM)** — paired with atomic `9I8P→9GZ2`. |

5. **Mandatory Preprocessing Covariate Flags (emitted natively by `hygiene.py`):**
   Every evaluated target record emits structured covariate flags for sensitivity stratification:
   - `assembly_truncated: bool` (whether modeled chains are a subset of RCSB Assembly 1);
   - `stripped_metal_or_cofactor: bool` (whether catalytic metals/cofactors were stripped in apo input);
   - `has_organic_cosolvent_in_pocket: bool` (`0%` across `v1.0` primary Tiers 1–2 by Gate `G-E2`);
   - `chain_breaks` (graph builders NEVER add covalent backbone edges across `seq_gap > 1` or $d(C\alpha_i, C\alpha_{i+1}) > 4.5\text{ Å}$; `0%` flanking missing loops `<= 5.0 Å` across `v1.0` primary Tiers 1–2 by Gate `G-E3`);
   - `family_cluster` (homologous superfamily cluster ID; `v1.0` enforces 1 representative per superfamily so $N_{\text{eff}} = N$).
6. **Mandatory Synthetic `R1 → R3` Degraded-Physics Dev Ablation:**
   Every baseline and Stage 2–5 solver MUST run a synthetic `R1 → R3` ablation on `tier1_dev` (`n = 25`, `hygiene.py` Cα-only / zero `rsasa_array` / `z_b = 0.0` degradation mode) and declare an honest `r3_policy` (`"native"`, `"native_ca"`, `"sequence_only"`, `"fallback"`, or `"unsupported"`) to quantify low-resolution degradation before evaluating `5TBY` / `6C1H` on Tier 3.

---

## 4. Stratified 3-Track & D4 4-Group Fair Comparison Architecture

### D4 4-Group Taxonomy Isolation (`F-RT-02`, `compare.py`)
Every solver declares its `taxonomy_group` in `SolverMetadata`:
- **`classical`:** Pure zero-ML classical physics, graph theory, elastic networks, and unsupervised cavity geometry (`uses_external_ml = False`).
- **`traditional_ml`:** Classical machine learning over tabular/pocket descriptors (PLS, GLM, Random Forest; `uses_external_ml = True`, zero neural networks).
- **`deep_learning`:** End-to-end neural architectures (3D Voxel CNNs, 3D Geometric GNNs/Transformers, Protein Language Models; `uses_external_ml = True`).
- **`cross_paradigm` (Quarantined):** Hybrid methods fusing classical physics/FPocket outputs with ML/DL (e.g., `allopred`, `deepallo`, `ifsite`) — evaluated strictly in a quarantined reference group and never mixed into pure-paradigm leaderboards.
- **`quantum` / `sanity_control`:** Stage 2–5 quantum propagators and built-in sanity controls (`random_noise`, `naive_proximity`).

### Track A — Orthosteric-Conditioned Parity Track *(Primary Scientific Falsification Track)*
- **Controlled Condition:** Every classical analog and standalone quantum propagator receives the **exact same cleaned apo PDB**, **exact same orthosteric seed mask**, and **exact same canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`)**. Zero external ML features or surface post-processing allowed.
- **Methods Compared:** Bare Cα GNM/Markov, CTRW, ENM PRS, ESSA, Exact Kirchhoff $R_{ij}$ & $L_{jj}^+$, Bond-to-Bond $M$, RIN Betweenness, GNM Transfer Entropy vs. standalone quantum propagators (`A+`, `B+`, `E`, `F`).

### Track B — End-to-End SOTA Leaderboard *(Challenge Competitiveness Track)*
- **Controlled Condition:** Identical cleaned apo PDBs in → Top-5 distal allosteric sites out through the identical `SolverOutput` and projection pipeline.
- **Transparency & Zero-Leakage Rule:** Every Track B table MUST annotate `Uses Orthosteric Seed?`, `Uses External ML?`, `r3_policy`, and `taxonomy_group`. All solvers with `uses_external_ml = True` MUST declare `training_source` and `leakage_clean_targets` and co-report **Full `tier1_dev` (`n = 25`)** and **Zero-Leakage (`--target-ids`, $N_{\text{clean}}$)** subsets side by side.

### Track C — Coarse-Graining, Finite-Shot Readout & Bifurcated NISQ / Early-FTQC Track
1. **Coarse-Graining Ladder:** $N \to K \in \{32, 24, 16, 12\}$ dynamic blocks via **Schur-complement / Kron reduction** or energy-preserving Galerkin isometry $P$ vs. three mandatory controls: naive geometric k-means, **radial-shell binning**, and random partitioning.
2. **Bifurcated Hardware Classification:**
   - **Tier 5A (Genuine NISQ):** $K \le 16$ 1-to-1 XY/ENAQT (or $q \le 5$ HVA/Magnus), $N_{2q} \le 400$ (SC) / $\le 150$ (ion), $D_{2q} \le 120$ (SC) / $\le 60$ (ion), $F_{\text{est}} \ge 0.25$, Mitarai–Fujii cutting $J_{\text{cut}} T \le 1.0$ ($\gamma_{\text{cut}}^2 \le 55\times$), shots $\le 5 \times 10^5$/protein (reporting **raw** AND **ZNE + M3** separately).
   - **Tier 5B (Early-FTQC / Classiq):** Full-$N$ ($N=170\text{–}954, q=8\text{–}13$) heterogeneous log-encoded circuits (never labeled "NISQ-ready" if $N_{2q} > 2,000$), reporting separated **data-loading** vs. **evolution** gates across $N \in \{16, 32, 64, 170, 451, 954\}$.
3. **3-Tier $N \times N$ Readout:** Randomized Cesàro Sampling ($L=20$, $S_{\text{total}} = 4\times 10^4\text{–}1.6\times 10^5$ shots) + Deliverable #1 (`R1` Hardware $K\times K$ + Overlapping Pauli Shadows; `R2` Low-Rank Anchor Nyström validated at `Spearman ρ ≥ 0.90`; `R3` Exact Statevector + Subspace Energy Readout).
4. **3-Item Hardware Realism Box:** Every Track C submission MUST attach a signed 3-item pass/fail box verifying:
   1. **Honest Complexity & Simulation Disclosure:** Zero exponential speedup claimed on irregular PDB graphs (`Babbush 2023`), explicit acknowledgment that unitary single-excitation CTQWs are poly-time classically simulable (`Zschetzsche 2025`), and 3D speedup capped at polynomial with weak-core damping $\gamma_{\text{core}}/\|H\|_2 \le 0.05$ (`Schade 2026`);
   2. **No Dense-Unitary / Standalone-Gap Cheating:** Ban on dense `QubitUnitary(expm(-iHt))` and standalone $\Delta_Q > \Delta_{\text{cl}}$ claims (`Mohtashim 2026`); explicit separated data-loading vs. evolution gate counts classifying full-$N$ QSVT as Early-FTQC (`Luangsirapornchai 2025`);
   3. **Physical Bath & Shot/Cutting Ceilings:** Zero-ancilla stochastic phase kicks or $M_{\text{eff}} \le 4$ tiered bath channels (`Liu 2025`), shot-noisy Hadamard tests if using Magnus VQS (`Huang 2025`), and gate-cutting bounded by $J_{\text{cut}} T \le 1.0$ or $r \cdot N_{\text{inter}} \le 3$ (`Mitarai & Fujii 2021`).

---

## 5. Monotone-Invariant Size-Normalized Projection Layer

Every method MUST pass through one identical, frozen projection layer (`src/evalpipe/projection.py`):

1. **Step P1 — Raw Output → Per-Residue Continuous Score $s_i \in \mathbb{R}$:** Residue scores directly; edge scores via degree-normalized sum $s_i = \frac{1}{\deg(i)}\sum_{e \ni i} M_e$; pocket scores assigned to member residues (`max` if overlapping, floor background outside). Constant degenerate score vectors (`np.ptp <= 1e-12`) are rejected as `status="failed_degenerate"` (`F-RT-11`).
2. **Step P2 — Orthosteric Exclusion & Burial-Safe Surface Filter:** Mask orthosteric residues + ligand-only `4.5 Å` buffer (`F-03`). On Tier `R1`/`R2`, retain residues with **`rSASA ≥ 0.05` (`300`-pt Shrake–Rupley) OR `10 Å Cα neighbors ≤ 90th percentile`**; on Tier `R3`, `rsasa_array` is zeroed (`F-RT-07`) so filtering uses strictly Cα burial geometry.
3. **Step P3 — Monotone-Invariant Percolation-Proof Clustering → Non-Overlapping Top-5 Hit List (`F-RT-06`, `F-RT-12`):**
   - **Adaptive Candidate Pool & Floor-Relative Sparsity:** For $N_{\text{surf}} < 15$, $k_{\text{cand}} = N_{\text{surf}}$; otherwise:
     $$k_{\text{cand}}(N_{\text{surf}}) = \min\!\Big(N_{\text{surf}},\; \min\!\big(\max(15,\; \lfloor 0.25 \cdot N_{\text{surf}} \rfloor),\; \max(30,\; \lceil 1.3 \cdot N_{\text{surf}}^{2/3} \rceil)\big)\Big)$$
     capping small proteins at `<= 25%` of $N_{\text{surf}}$ while keeping `13%–21%` pool density across `250–1,150 aa`. Whenever $\ge 50\%$ of eligible scores sit at the floor (`<= s_min + 1e-12`), `k_cand` is capped at `min(k_cand, n_above_floor)` so background ties never enter `k_cand`.
   - **Van der Waerden Probit Normal-Scores Cohesion (`F-RT-06`):** Eligible scores are rank-transformed to Van der Waerden probit normal scores $z_i = \Phi^{-1}\!\big(\frac{\text{rank}(s_i)}{N+1}\big)$ so projection is strictly invariant to any strictly increasing rescaling $f(s_i)$. Score-Prioritized Cohesive Core Clustering enforces hard diameter cap $D_{\max} = 24.0\text{ Å}$, cohesion guard `score_cohesion_sigma = 1.0`, auto-geodesic clustering on elongated coiled-coils (`1NKP`), minimum cluster size `3`, and centroid separation `≥ 8.0 Å`.
   - **Symmetric Homodimer Tie-Breaking (`F-RT-12`):** Equal-score ties across chains are resolved via deterministic chain-interleaved ranking rather than raw lexicographical Chain-A preference.
   - **Size-Normalized Ranking:** Rank clusters by **top-5 member residue mean** and emit the exact **Top-5 predicted allosteric sites**.

---

## 6. Unified Metric Suite, Controls, Null Models & Statistical Decision Contract

### 6.1 Primary Quantitative Metrics (`metrics.py`)
- **Single Primary Early-Retrieval Endpoint (FWER-controlled, `F-H5`/`F-H6`):** Per-protein exact **tie-averaged (expected-tie) `PR-AUC`** over the full `distal_mask` denominator (`0.0` permutation drift; eliminates pessimistic step-function bias on heavy ties while matching `sklearn` AP identically when untied). Logged `pi_p`, `n_distal_eligible`, and `n_allosteric_distal` match this exact `distal_mask` denominator (`n_surface_eligible` is logged separately in `covariates`).
- **Mandatory Prevalence-Neutrality Co-Gate Metric:** Per-protein **`AUROC`** (unconditionally prevalence-invariant) + **prevalence-covariate-adjusted OLS** ($\Delta\text{PR-AUC}_p = \beta_0 + \beta_1 \widetilde{\log \pi_p} + \beta_2 \widetilde{\log N_{\text{dist},p}} + \epsilon_p$). *(Clipped `AUPRG` was empirically falsified and rejected in `NR-001`.)*
- **Co-Reported Residue & Pocket Metrics (`F-RT-10`, `F-RT-17`):** `EF@5%`, `EF@10%`, primary **`Top-1`/`Top-3`/`Top-5` Hit Rate (`JI ≥ 0.25`)** with **`top*_any_overlap` (`JI > 0`)** co-reported strictly as an overlap diagnostic, universal continuous **`max-JI@Top-5`** evaluated as $\max_{S_m} \text{JI}$ over primary + LIGYSIS `known_secondary_allosteric_residues` (`allosteric_sites`), plus Kabsch-aligned atomic-holo **`DCA ≤ 4.0 Å`** and **`DCC ≤ 10.0 Å`** (`N/A` on `5TBY→6C1H` and `1NKP`).
- **Uniform Failure & Timeout Accounting (`F-RT-05`):** Every solver runs under a uniform `--timeout-sec 900.0` (`SIGALRM`) budget; crashes, timeouts (`status="timeout"`), and degenerate outputs (`status="failed_degenerate"`) remain in the fixed full denominator (`PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@Top-5 = 0.0`).

### 6.1B $N \times N$ Connectivity Matrix Validation Suite *(Scoped to Matrix-Emitting Track A/C Methods)*
1. **Axes 1–2 (Unit-Test Invariants, `G2`):** Relative Frobenius asymmetry $\eta_{\text{sym}}(C) \le 10^{-6}$ (`G5`: $\le 0.05$); anti-rank-1 effective rank $\text{PR}_\sigma(C) \ge \min(5.0, 0.05 N)$, `0` `NaN`/`Inf`, $\text{IQR}(C_{\text{off-diag}}) > 0$.
2. **Axis 3 (Distance-Detrended Long-Range Separation, `G3`):** Isotonic regression residual $C^\perp_{ij} = C_{ij} - \hat{C}(d_{ij})$ on $d_{ij} > 8\text{ Å}, |i-j|>10$; distance-matched $(a\in A, x\in X)$ vs. $(a\in A, b\in B)$ ($|d_{ab}-d_{ax}|\le 2\text{ Å}$) MWU $p < 0.05$, Cliff's $\delta \ge 0.25$, AND anti-proximity $|\rho(C_{ij}, -d_{ij})| < 0.85$.
3. **Axis 4 (Experimental Relay-Hub Coherence, `G3`):** Intermediate relay-node `AUROC ≥ 0.65` OR top-15% hypergeometric $p < 0.05$ on KRAS, ABL1, and Myosin known relays.
4. **Axis 5 (Compression & Noise Fidelity, `G4`/`G5`):** `G4`: Mantel $\rho(C_{\text{ideal}}, \hat{C}^{(K)}) \ge 0.75$. `G5`: Relative Frobenius error $\le 0.15$ AND Mantel $\rho \ge 0.85$.

### 6.2 Negative Controls & Core Physical Null Models (`controls.py`)
1. **Negative Control 1 (Random Background):** All non-orthosteric, non-allosteric residues.
2. **Negative Control 2A (Distance-Shell `±5 Å` Contiguous BFS Surface-Patch Primary Null, `F-RT-08`):**
   - Samples spatially contiguous BFS surface patches of size $|P_{\text{allo}}|$ matched within `±5.0 Å` of the allosteric site's mean orthosteric distance, yielding the primary empirical `p_primary` (`p_empirical_contiguous_patch`) alongside the `±3.0 Å` distance-shell residue null. Eliminates the `>4×` false-positive inflation of i.i.d. residue nulls on spatially smooth or sparse-zero pocket solvers and is `100%` defined on every structure (including closed cryptic `4OBE`, 20 Å EM `5TBY`, and coiled-coil `1NKP`).
3. **Auxiliary Inter-Protein Specificity Panel (`aux_rigid_negatives`, `n = 14`):**
   - Evaluates cross-protein separation `AUROC` and adaptive false-alarm rate (FAR) on ultra-rigid non-allosteric monomers without polluting intra-protein `tier1_dev` / `tier2_holdout` `PR-AUC` gates.
4. **Core Blocking Physical Null Models (`N1`, `N2`, `N4`; `seed = 42`, `F-H2`, `F-RT-09`):**
   - **`N1` (Maslov–Sneppen Rewiring, `G1`):** `100×` degree-preserving rewiring with covalent backbone intact + BFS connectivity guard; real beats `N1` by $\Delta\text{AUROC} \ge +0.08$, paired Wilcoxon $p < 0.01$. **Gated (`F-H2`):** Executed ONLY when `not uses_custom_graph` and `paradigm != "sanity_control"`; otherwise logged explicitly as `evaluated=False, not_applicable_reason="ignores canonical GraphBundle"`.
   - **`N2` (Distance-Shell Weight Shuffle, `G1`):** `100×` permutation of non-backbone edge weights within `1.0 Å` Cα-distance shells; real beats `N2` ($p < 0.05$, median $z \ge 1.65$). **Gated identically to `N1` (`F-H2`).**
   - **`N4` (Orthosteric-Masked Random-Seed Control, `G3`, `F-RT-09`):** `50×` matched contiguous surface seeds $S_{\text{rand}}$ explicitly masking orthosteric residues from the null scoring mask; true orthosteric seed $A$ beats $S_{\text{rand}}$ ($p < 0.05$, median $z \ge 1.65$).

### 6.3 End-to-End Scientific-Neutrality Superiority & Equivalence Contract (`stats.py`)
A candidate method $A$ is declared **`SUPERIOR`** to $B$ **ONLY IF ALL FIVE conditions hold simultaneously**:
1. **Two-Pass FWER-Controlled Significance (`F-RT-01`):** Two-pass Holm–Bonferroni corrected paired Wilcoxon **$p_{\text{Holm}} < 0.05$** on `PR-AUC` across all pairwise candidate comparisons in the family;
2. **Practical Effect Size (`Strict AND`, `F-RT-14`):** Mean $\Delta\text{PR-AUC} \ge +0.03$ **AND** signed rank-biserial **$r_{rb} \ge 0.45$** **AND** **95% BCa bootstrap CI lower bound $> 0$** (`4,000` resamples, deterministic order-invariant seeding);
3. **Prevalence-Neutrality Co-Gate (Blocking):** Non-negative direction on unconditionally neutral **`AUROC`** ($\Delta\text{AUROC} \ge 0$) **AND** prevalence/size-covariate-adjusted OLS ($\Delta\text{PR-AUC}_p = \beta_0 + \beta_1 \widetilde{\log \pi_p} + \beta_2 \widetilde{\log N_{\text{dist},p}} + \epsilon_p$) intercept **$\hat{\beta}_0 > 0$ ($p < 0.05$)**;
4. **Blocking Anti-Cancellation & 50/50 IPW Non-Regression:** **50/50 stratum-balanced (IPW) mean $\Delta\text{PR-AUC} > 0$** **AND** `opposite_sign_cancellation == False` (no statistically significant regression on either `preformed` or `cryptic` stratum);
5. **Ranking Stability, Bayesian ROPE & Stratum-Pure Cluster Collapsing (`F-RT-03`):** Report `challengeR` bootstrap rank-1 stability (`P(rank=1)`, Wiesenfarth 2021), Bayesian signed-rank probabilities `P(A > B)`, `P(ROPE)`, `P(B > A)` (Benavoli 2017; `ROPE = [-0.03, +0.03]`), and stratum-pure family-cluster-collapsed summaries (on `v1.0`, every primary target is already superfamily-unique so $N_{\text{eff}} = N$: `25` on `tier1_dev`, `24` on `tier2_holdout`).

- **Formal TOST / ROPE Equivalence (`G3` Axis B):** **90% BCa CI** of $\Delta\text{AUROC} \subset [-0.04, +0.04]$ and $\Delta\text{PR-AUC} \subset [-0.03, +0.03]$ (or one-sided 95% BCa LCL $\ge -0.03$).
- **Mandatory 4-Factor Sequential Ablation Table:** (1) Bare Cα → Physicochemical $\varepsilon_{ij}$; (2) Static 1-body $R_{ij}$ → $\beta$-tuned 2-body transfer current ($M/Y$) + decoupled 1-body compliance ($L_{jj}^+$); (3) Matched Classical → Standalone Quantum (Track A); (4) Standalone Quantum → Hybrid Surface Prior (`D+`, Track B).

---

## 7. Interpretability, 3D Actionability & Single-Protein UQ (`G6-Interp`)

For every Tier 3 Challenge Target (`4OBE`, `1OPL`, `5TBY`, `9I8P`, `1NKP`), emit under `outputs/3d_actionability/<target_id>/`:
1. **3D Structural Overlays:** `<target>_connectivity_overlay.cif`, `<target>_uncertainty_overlay.cif`, `<target>_pathways_and_pockets.json`, and PyMOL (`.pml`) / ChimeraX (`.cxc`) scripts.
2. **Medicinal Chemist Site Cards (Top-5):** PDB + SIFTS/UniProt numbering, **sum-to-1.0 (`± 1e-4`) mechanism attribution**, pocket archetype/rSASA/nearby clinical mutations (`≤ 6.0 Å`), and **zero-jargon biophysical explanation** (`5/5` readability scorecard).
3. **Sensitivity Sweeps & Single-Protein UQ:** OAT + 16-pt Latin-Hypercube sweep on `tier1_dev` (`r_c`, $\beta \in \{0.2..1.5\}$ with $p_e^{\max} < 0.95$, $\varepsilon_{ij} \pm 20\%$, $\gamma_i$, `5` seeds `42, 137, 256, 512, 1024`); `2,000`-resample spatial block-bootstrap (`8–16 Å` blocks); `10`-draw coordinate-jitter UQ ($\sigma \in \{1.0, 2.0\}\text{ Å}$) on `5TBY`; and 4-proxy cross-paradigm consensus + 16-pt LH stability (`≥ 75%`) on blind `1NKP`.

---

## 8. Occam's-Razor Optional Diagnostics

To avoid over-engineering without losing diagnostic transparency, the following items are retained strictly as **`Optional Diagnostic`** (non-blocking) checks:

| # | Component | Protocol `v3.2` Status | Occam's-Razor Rationale |
| :-: | :--- | :---: | :--- |
| 1 | Thresholded `MCC` and `F1` at a single calibrated threshold | **`Optional Diagnostic`** | Redundant with threshold-free `PR-AUC`/`AUROC` and fragile across prevalence shifts (`Maier-Hein 2024`). |
| 2 | Control 2A stepped tolerance relaxation (`relaxed_2..4`) | **`Optional Diagnostic`** | Superseded by the distance-shell (`±5 Å`) contiguous BFS surface-patch empirical permutation null (`F-RT-08`). |
| 3 | Control 2B (`FPocket` concave decoys) | **`Optional Diagnostic`** *(Track B only)* | Known SPOF on closed apo / `R3` targets (`AlloDyn`); superseded by universal Control 2A. |
| 4 | Nulls `N3` (chemical-label shuffle) & `N5` (Guarnera–Berezovsky clamping) | **`Optional Diagnostic`** *(Track A mechanistic)* | `N3` duplicates Factor-1 ablation; `N5` requires Kirchhoff-specific Woodbury updates inapplicable to non-ENM/ML baselines. |
| 5 | O'Brien–Fleming sequential alpha-spending | **`Optional Diagnostic`** *(fallback if sequential pooling)* | Unnecessary under the `v1.0` single one-shot `tier2_holdout` (`n = 24`) design; retained solely as a statistical utility in `stats.py`. |
| 6 | 5-Axis $N \times N$ matrix validation on non-matrix Track B methods | **`Optional Diagnostic`** *(scoped to Track A/C)* | Inapplicable to pocket-level Track B baselines; Axes 1–2 folded into lightweight unit tests for matrix-emitting solvers. |
| 7 | 8-Point Anti-Quantum-Theater checklist | **Consolidated → 3-Item Box** | Consolidated into the concise 3-Item Hardware Realism Box (§4 Track C) eliminating duplication with the Track C resource table. |
