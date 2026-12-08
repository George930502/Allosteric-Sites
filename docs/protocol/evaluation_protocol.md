# Fair, Scientific-Neutral Evaluation Protocol Specification (Protocol v3.1)
## Controlled Benchmarking Across Classical, ML, and Quantum Allosteric Scanners

> **Harness Version:** `evalpipe v0.2.1` (Protocol `v3.1` hardening of `v3.0`, addressing all audited neutrality findings `F-H1`–`F-H8`, plus backwards-compatible `0.2.1` ML/DL metadata `ml_dl`/`training_source`/`leakage_clean_targets` and native `--target-ids` Zero-Leakage subset comparison).  
> **Evidence Base:** Grounded in our **`129`-paper consolidated curated literature foundation** (`0` duplicates; [references.bib](../references.bib)), integrating benchmarking methodology, scientific-neutrality (`Maier-Hein 2024`, `Reinke 2024`, `Richardson 2024`, `McDermott 2024`, `Williams 2021`, `Flach & Kull 2015`, `Demšar 2006`, `Benavoli 2017`, `Wiesenfarth 2021`, `Varoquaux & Cheplygina 2022`, `Ash et al. 2025`, `Buttenschoen 2024`), frontier discovery, and verification studies.  
> **Protocol Design Summary:** Implemented natively in `src/evalpipe/` on top of the locked `49`-target suite (`19 / 11 / 12 / 7`; `42/42` `VERIFIED_ALLOSTERIC`; `0/863` leakage), this specification resolves all verified scientific-neutrality blind spots (`NR-001`, [negative_results.md](../../experiments/negative_results.md)) and adversarial harness audit findings (`F-H1`–`F-H8`) while applying Occam's razor to demote `7` over-engineered components to `Optional Diagnostic`:
> 1. **Exact Tie-Averaged `PR-AUC` (`v3.1`, `F-H5`) + `AUROC` + Prevalence-Covariate-Adjusted OLS (`~ log(pi_p) + log(N_dist)`) Co-Gate** with exact `distal_mask` denominator alignment (`F-H6`);
> 2. **Blocking Opposite-Sign Stratum Cancellation + 50/50 IPW Non-Regression + Family-Cluster-Collapsed (`N_eff=16` on `tier1_dev`) Summary (`v3.1`, `F-H4`)** (`stats.py`, `runner.py`, `compare.py`);
> 3. **Distance-Prioritized Control 2A + Distance-Shell Residue Null (`±3.0 Å`) + Contiguous Surface-Patch Empirical Permutation Null (`v3.1`, `F-H4`)** (`controls.py`);
> 4. **Sparse-Zero Symmetry & Primary `JI ≥ 0.25` Top-5 Hit Rate (`v3.1`, `F-H1`)**: small-protein `k_cand <= 25%` surface cap + non-negative sparse-zero cap `k_cand <= n_positive` + positive-only `sigma_surf` (`projection.py`);
> 5. **Harmonized Structural Graph Physics (`v3.1`, `F-H3`, `F-H8`)**: canonical `beta = 0.5`, harmonized covalent backbone `eps_bb = -1.5` (no Tier `R1` baseline double-count), `MSE -> MET` atom rename `SE -> SD`, mandatory preprocessing covariate flags, and synthetic `R1 → R3` Dev ablation (`hygiene.py`);
> 6. **Plug-and-Play Dual-Track Harness (`v3.1`, `F-H2`)**: Canonical `evalpipe.contract`, Track A/B parity enforcement, gated `N1`/`N2` graph nulls (`evaluated=False` when ignoring canonical `GraphBundle`), built-in sanity controls (`RandomNoiseSolver`, `NaiveProximitySolver`), and holdout anti-peeking locks (`runner.py`, `compare.py`);
> 7. **Occam's-Razor Simplification:** `7` over-engineered items demoted cleanly to `Optional Diagnostic` (§8).

---

## 1. Domain Benchmarking Evidence & Neutralized Leakage / Bias Failure Modes

| # | Documented Failure Mode | Quantitative Evidence | Mandatory Safeguard in Protocol `v3.0` |
| :-: | :--- | :--- | :--- |
| **1** | **Sequence & Structural Homology Leakage** | `AlloBench` (Maity 2025): after UniRef50 de-leaking, all 10 predictors dropped `<60%` at `JI > 0` and `≤18%` at `JI > 0.5`. `CryptoBench` enforces `10%` seq-ID splits. | **Strict 3-Tier Split (with Tier 2A/2B holdout)** enforcing `<30%` seq-ID (`max_seq_id = 0.2190`) AND `<0.5` TM-score (`max_tm = 0.4965`, oracle `0.4953`; `0/863` cross-tier leakage). |
| **2** | **Holo-Conformation & SASA Leakage** | `AlloDyn` (Pryakhin 2026): uncleaned holo inflates `fpocket` F1 `0.43 → 0.60`. `CryptoBench`: `P2Rank` AUPRC drops `0.34` (holo) → `0.21` (apo). | **True experimental apo inputs** in Tiers 1–2 (`0` apo drug-HETATM violations); **Dual-Reporting Control** on `1OPL` (`holo_memory_caveat=True`) paired against truly myristoyl-empty `2G1T` (`2.593 Å`) + `1OPL` kinase-only (`242–513`). |
| **3** | **Inconsistent `DCC` vs. `DCA` Definitions** | `P2Rank` calls 4 Å center-to-closest-atom "DCC" (actually **DCA**); `LIGYSIS` uses true center-to-center `DCC ≤ 12 Å`; both undefined on ligand-free `5TBY→6C1H` and `1NKP`. | **Residue-Set `JI`** and **`PR-AUC` / `AUROC`** are universal; **`DCA ≤ 4.0 Å`** and **`DCC ≤ 10.0 Å`** are explicitly separated and strictly scoped to atomic-ligand holo pairs (`N/A` on `5TBY→6C1H` and `1NKP`). |
| **4** | **Orthosteric vs. Unconditioned Conflation** | `Eccleston (2025)`: orthosteric conditioning alone boosts pLM AUROC from `0.82–0.88` to `0.932–0.948`. | **Stratified 3-Track Architecture:** `Track A` (Orthosteric-Conditioned Parity on identical inputs) is NEVER merged with `Track B` (End-to-End SOTA). |
| **5** | **Class Imbalance & `10.18×` Prevalence Distortion** | Across `tier1_dev`, distal prevalence $\pi_p$ varies **`10.18×`** (`1.21%–12.28%`). For an identical detector (`mu=2.0`), raw `PR-AUC` correlates at **Spearman $\rho = +0.9860$** with $\pi_p$ (`CV=20.8%`), inflating high-$\pi$ targets `1.605×` (Richardson 2024, McDermott 2024, Williams 2021). Clipped `AUPRG` fails at low signal (`mu=0.5`, $\rho = -0.875$, `CV=9.92%`), biases null (`+0.269`), and masks inverted detectors (`+0.024`). | **`PR-AUC`** (single primary early-retrieval endpoint for FWER) paired with mandatory **Prevalence-Neutrality Co-Gate**: unconditionally prevalence-invariant **`AUROC`** (`CV=0.26%`, `ratio=0.998`) + **prevalence-covariate-adjusted OLS (`~ log(pi_p) + log(N_dist)`)**. |
| **6** | **Majority-Stratum Domination & Passive Cancellation** | `tier1_dev` is `73.7%` preformed (`14/19`) vs. `26.3%` cryptic (`5/19`). A `+0.1565` preformed gain / `-0.2100` cryptic regression yields positive equal-weight mean (`+0.0601`) but negative 50/50 IPW (`-0.0267`). | **Blocking Anti-Cancellation Guard (`stats.py`):** `opposite_sign_cancellation` and **50/50 IPW non-regression** are hard blocking gate conditions on global superiority claims. |
| **7** | **Asymmetric Preprocessing, Truncation & Chain Breaks** | On `tier1_dev`: `13/19` (`68.4%`) truncated assemblies, `8/19` (`42.1%`) stripped metals/cofactors, `12/19` (`63.2%`) chain breaks, `4/19` (`21.1%`) FBPase homologs, `19/19` `R1`-only leaving `R2`/`R3` uncalibrated on Dev. | Mandatory **Preprocessing Covariate Flags** emitted natively by `hygiene.py` (`assembly_truncated`, `stripped_metal_or_cofactor`, `has_organic_cosolvent_in_pocket`, `chain_breaks`, `4-FBPase` cluster) + **Synthetic `R1 → R3` Dev Ablation**. |
| **8** | **Orthosteric-Border Overlap & Fusion-Tag Artifacts** | `CASBench`: `30%` of sites border orthosteric residues (e.g., KRAS `Cys12`/P-loop). | Strip non-native fusion tags; mask orthosteric residues + ligand-only `4.5 Å` buffer; dual-report `21-aa` full & `14-aa` strictly distal Switch-II core on `4OBE→6OIM`. |
| **9** | **Multi-Pocket Scale Distortion & Small-Protein Inflation** | Fixed `top 15%` starves small proteins and percolates large ones; `v0.2.1` hard floor `k_cand >= 30` inflated `4E43` (`N_dist=82`) to `39.0%` of surface. | **Size-Invariant Projection Layer `v3.0`**: small-protein cap `k_cand <= 25%` of `N_surf` + **Score-Prioritized Cohesive Core Clustering** ($D_{\max}=24.0\text{ Å}$, auto-geodesic on `1NKP`, Top-5 budget). |
| **10** | **Subset-Failure Dishonesty & Control 2A Distance Bias (`F-02`)** | `AlloBench`/`AlloDyn`: `FPocket` fails on closed apo targets. In `v0.2.1`, `17/19` (`89.5%`) Dev targets fell back to relaxed Control 2A tolerances, placing decoys `5.61 Å` closer to the active site than true distal sites. | **Fixed Full Denominator** (`0.0` on crashes/zero pockets + failure rate `%`) AND **`F-02`-Fixed Distance-Prioritized Control 2A + Distance-Shell Residue Null (`±3.0 Å`)** (`controls.py`). |

---

## 2. Strict 3-Tier Zero-Leakage Dataset Hierarchy (`49` Locked Targets)

All **`49`** benchmark entries (`42/42` primary `VERIFIED_ALLOSTERIC` from ASD v4.10 / ASBench + `7` Tier 3 entries; `0/863` cross-tier leakage, `max_seq_id = 0.2190 < 0.30`, `max_tm_score = 0.4965 < 0.50`, oracle `0.4953`) remain cryptographically SHA-256 locked in `data/benchmarks/`:

| Tier | Role & Access Rule | Locked Size & 4-Archetype Composition (`compact / cryptic / multidomain / dimer_ppi`) | Mandatory De-Leaking & Quality Filters |
| :--- | :--- | :--- | :--- |
| **Tier 1: Dev / Calibration** (`tier1_dev.json`) | **Only tier allowed for tuning** ($\beta, \varepsilon_{ij}, \gamma_i, K$, ablations, sensitivity sweeps) | **`n = 19`** (**14 preformed** + **5 cryptic** with pocket RMSD $\ge 2.0\text{ Å}$; archetypes **`6 / 1 / 4 / 8`**; includes `4/19` FBPase homologs tracked as family-cluster covariate). | `<30%` seq-ID AND `<0.5` TM-score to Tiers 2A, 2B, 3; resolution $\le 3.0\text{ Å}$; verified true experimental apo (`0` drug-HETATM violations). |
| **Tier 2A: OOD Checkpoint** (`tier2a_checkpoint.json`) | **Frozen-parameter OOD checkpoint** (max 2 iterations: v1 and v2) | **`n = 11`** (**7 preformed + 4 cryptic**; archetypes **`3 / 1 / 5 / 2`**). | `<30%` seq-ID AND `<0.5` TM-score to Tiers 1, 2B, 3; zero hyperparameter tuning on Tier 2A. |
| **Tier 2B: Confirmatory Holdout** (`tier2b_holdout.json`) | **Strictly ONE-SHOT, SINGLE-EVALUATION** standalone confirmatory holdout (zero rollbacks after opening!) | **`n = 12`** (**8 preformed + 4 cryptic**; archetypes **`3 / 3 / 3 / 3`**). Combined Tier 2 = `23`. | `<30%` seq-ID AND `<0.5` TM-score to Tiers 1, 2A, 3. *(Optional Diagnostic: if ever pooled sequentially with Tier 2A, apply exact O'Brien–Fleming $\alpha_1 = 0.005166, \alpha_2 = 0.047993$.)* |
| **Tier 3: Locked Challenge Targets** (`tier3_challenge.json`) | **Zero-shot blind evaluation** with frozen Tier-1 parameters | **`n = 7`** entries: **4 official Cleveland Clinic targets** + **3 Dual-Reporting Scientific Controls** (`3` preformed, `3` cryptic, `1` blind; `2 / 1 / 3 / 1`). | Strictly untouched during development; evaluated once under both Official Challenge PDBs and Paired Leakage-Free Controls below. |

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

1. **Conformer, Insertion & Selenomethionine Hygiene (`v3.1`, `F-H8`):** Keep `model == 1`, apply harmonized `altLoc` occupancy tie-breaking (highest occupancy first, `'A'` > `'B'` tie-break), remap `MSE -> MET` with BOTH element `SE -> S` and atom name `SE -> SD` for downstream force-field compatibility, and key residues by `(auth_asym_id, auth_seq_id, ins_code)`.
2. **Strict Stripping & Primary Track A Standard:** Remove all `HOH` waters, crystallization buffers/ions (`SO4`, `PO4`, `GOL`, `EDO`, `PEG`), nucleic acids (`1NKP` DNA `F–J`), non-native fusion tags, and bound small molecules (`GDP`/`MG` in `4OBE`, `MYR`/`P16` in `1OPL`). **100% ligand-stripped apo protein-only graphs** are the mandatory Track A primary standard (optional simple-node metal/cofactor retention ablation is allowed only when all compared methods receive the identical node).
3. **SIFTS Canonical Mapping:** Map PDB `auth_seq_id` to canonical UniProt numbering before applying ground-truth or orthosteric masks.
4. **Resolution-Aware Structural Physics & Physical B-Factor Contract (`R1`/`R2`/`R3`):**

| Resolution Tier | Trigger Condition | Permitted Graph Physics | Physical B-Factor & Compliance Prior Contract | Challenge Targets |
| :--- | :--- | :--- | :--- | :--- |
| **Tier `R1`: Atomic** | `res ≤ 3.5 Å` (X-ray or Cryo-EM) | **Full atomistic physicochemical $\varepsilon_{ij}$ (`v3.1`, `F-H3`):** Canonical $\beta = 0.5$; H-bonds ($\le 3.5\text{ Å}$), salt bridges ($\le 4.0\text{ Å}$), hydrophobic ($\le 4.5\text{ Å}$), aromatic ($\le 5.5\text{ Å}$), baseline Cα strictly non-backbone, and harmonized covalent backbone $\varepsilon_{\text{bb}} = -1.5$ (no baseline double-count, reducing backbone/non-covalent weight ratio from `23.3×` to `~2–5×`). | Allow $z(B_i)$ **ONLY IF** `method == X-RAY DIFFRACTION` **AND** `mean(B) ≥ 5.0 Å²` **AND** `std(B) > 1.0 Å²`. For Cryo-EM (`9GZ2`), set `z_b = 0.0` and use AlphaFold pLDDT + Cα burial. | `4OBE`, `6OIM`, `1OPL`, `5MO4`, `1NKP`, `9I8P`, `9GZ2` |
| **Tier `R2`: Intermediate** | `3.5 Å < res ≤ 5.0 Å` | **Coarse-grained Cβ / side-chain centroid chemistry** at $r_{C\beta} \le 7.5\text{ Å}$ + harmonized covalent backbone $\varepsilon_{\text{bb}} = -1.5$ ($\beta = 0.5$). | **HARD BAN on PDB $z(B_i)$** (`0.0`); use AlphaFold pLDDT + Cα burial / $L_{jj}^+$. | `6C1H` (3.90 Å Cryo-EM) |
| **Tier `R3`: Low-Res EM / Homology** | `res > 5.0 Å` OR `EM Homology` / missing side-chains | **HARD BAN on heavy-atom cutoffs (`heavy = 0`)!** Use **Cα distance-exponential physics** $w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$ with $\varepsilon_{\text{bb}} = -1.5$ ($|i-j|=1$) and $\varepsilon_{\text{nc}} = +d_{ij}/3.8$ ($r_c = 8.0\text{–}10.0\text{ Å}$). | **HARD BAN on PDB $z(B_i)$** (`z_b = 0.0`, blocking `5TBY`'s fake `mean=2.34, std=1.11` B-factors). Use AlphaFold `AF-P12883-F1` pLDDT + Cα burial / $L_{jj}^+$. | **`5TBY` (20.0 Å EM)** — paired with atomic `9I8P→9GZ2`. |

5. **Mandatory Preprocessing Covariate Flags (`v3.0`, emitted natively by `hygiene.py`):**
   Every evaluated target record MUST emit structured covariate flags for sensitivity stratification (never silently hiding crystal/assembly artifacts):
   - `assembly_truncated: bool` (`13/19 = 68.4%` on `tier1_dev`; `27/49 = 55.1%` across all 49 targets);
   - `stripped_metal_or_cofactor: bool` (`8/19 = 42.1%` union on `tier1_dev`: `5` metals + `4` cofactors, overlap on `9AYI_1GZ3_FUM`);
   - `has_organic_cosolvent_in_pocket: bool` (`6/42 = 14.3%` primary; `4/42 = 9.5%` at `>= 25%` pocket coverage: `4E43`, `6FWB`, `3QWP`, `5C90`);
   - `chain_breaks` (`12/19 = 63.2%` on `tier1_dev`; `3/19` within `8.0 Å` of allosteric site: `2FBP`, `5ET5`, `5LDZ`; graph builders NEVER add covalent backbone edges across `seq_gap > 1` or $d(C\alpha_i, C\alpha_{i+1}) > 4.5\text{ Å}$);
   - `family_cluster` flag tracking the **`4/19` (`21.1%`) FBPase class-1 homolog cluster** (`2FBP`, `2GQ1`, `5ET5`, `5LDZ`) on `tier1_dev` for family-clustered sensitivity reporting.
6. **Mandatory Synthetic `R1 → R3` Degraded-Physics Dev Ablation (`v3.0`):**
   Because `19/19` `tier1_dev` structures are Tier `R1` (`b_factor_valid = True`), Stage 1–3 solvers MUST run a synthetic `R1 → R3` ablation on `tier1_dev` (`hygiene.py` Cα-only / `z_b = 0.0` degradation mode) to calibrate low-resolution degradation before evaluating `5TBY` / `6C1H` on Tier 3.

---

## 4. Stratified 3-Track Fair Comparison Architecture

### Track A — Orthosteric-Conditioned Parity Track *(Primary Scientific Falsification Track)*
- **Controlled Condition:** Every classical analog and standalone quantum propagator receives the **exact same cleaned apo PDB**, **exact same orthosteric seed mask**, and **exact same graph adjacency & edge-weight matrix $W(\beta)$**. Zero external ML features or surface post-processing allowed.
- **Methods Compared:** Bare Cα GNM/Markov, CTRW, ENM PRS, Ohm heavy-atom percolation, Exact Kirchhoff $R_{ij}$ & $L_{jj}^+$, Atomistic Bond-to-Bond $M = \frac{1}{2}W B^T L_w^+ B$ vs. standalone quantum propagators (`A+`, `B+`, `E`, `F`).

### Track B — End-to-End Unconditioned SOTA Leaderboard *(Challenge Competitiveness Track)*
- **Controlled Condition:** Identical cleaned apo PDBs in → Top-5 distal allosteric sites out.
- **Transparency Rule:** Every Track B table MUST explicitly annotate `Uses Orthosteric Seed? (Y/N)` and `Uses External ML Training Data? (Y/N)`.

### Track C — Coarse-Graining, Finite-Shot Readout & Bifurcated NISQ / Early-FTQC Track
1. **Coarse-Graining Ladder:** $N \to K \in \{32, 24, 16, 12\}$ dynamic blocks via **Schur-complement / Kron reduction** or energy-preserving Galerkin isometry $P$ vs. three mandatory controls: naive geometric k-means, **radial-shell binning**, and random partitioning.
2. **Bifurcated Hardware Classification:**
   - **Tier 5A (Genuine NISQ):** $K \le 16$ 1-to-1 XY/ENAQT (or $q \le 5$ HVA/Magnus), $N_{2q} \le 400$ (SC) / $\le 150$ (ion), $D_{2q} \le 120$ (SC) / $\le 60$ (ion), $F_{\text{est}} \ge 0.25$, Mitarai–Fujii cutting $J_{\text{cut}} T \le 1.0$ ($\gamma_{\text{cut}}^2 \le 55\times$), shots $\le 5 \times 10^5$/protein (reporting **raw** AND **ZNE + M3** separately).
   - **Tier 5B (Early-FTQC / Classiq):** Full-$N$ ($N=170\text{–}954, q=8\text{–}13$) heterogeneous log-encoded circuits (never labeled "NISQ-ready" if $N_{2q} > 2,000$), reporting separated **data-loading** vs. **evolution** gates across $N \in \{16, 32, 64, 170, 451, 954\}$.
3. **3-Tier $N \times N$ Readout:** Randomized Cesàro Sampling ($L=20$, $S_{\text{total}} = 4\times 10^4\text{–}1.6\times 10^5$ shots) + Deliverable #1 (`R1` Hardware $K\times K$ + Overlapping Pauli Shadows; `R2` Low-Rank Anchor Nyström validated at `Spearman ρ ≥ 0.90`; `R3` Exact Statevector + Subspace Energy Readout).
4. **Concise 3-Item Hardware Realism Box (`v3.0` Occam's-Razor Consolidation of the 8-Point Checklist):** Every Track C submission MUST attach a signed 3-item pass/fail box verifying:
   1. **Honest Complexity & Simulation Disclosure:** Zero exponential speedup claimed on irregular PDB graphs (`Babbush 2023`), explicit acknowledgment that unitary single-excitation CTQWs are poly-time classically simulable (`Zschetzsche 2025`), and 3D speedup capped at polynomial with weak-core damping $\gamma_{\text{core}}/\|H\|_2 \le 0.05$ (`Schade 2026`);
   2. **No Dense-Unitary / Standalone-Gap Cheating:** Ban on dense `QubitUnitary(expm(-iHt))` and standalone $\Delta_Q > \Delta_{\text{cl}}$ claims (`Mohtashim 2026`); explicit separated data-loading vs. evolution gate counts classifying full-$N$ QSVT as Early-FTQC (`Luangsirapornchai 2025`);
   3. **Physical Bath & Shot/Cutting Ceilings:** Zero-ancilla stochastic phase kicks or $M_{\text{eff}} \le 4$ tiered bath channels (`Liu 2025`), shot-noisy Hadamard tests if using Magnus VQS (`Huang 2025`), and gate-cutting bounded by $J_{\text{cut}} T \le 1.0$ or $r \cdot N_{\text{inter}} \le 3$ (`Mitarai & Fujii 2021`).

---

## 5. Size-Invariant Standardized Projection Layer

Every method MUST pass through one identical, frozen projection layer (`src/evalpipe/projection.py`):

1. **Step P1 — Raw Output → Per-Residue Continuous Score $s_i \in \mathbb{R}$:** Residue scores directly; edge scores via degree-normalized sum $s_i = \frac{1}{\deg(i)}\sum_{e \ni i} M_e$; pocket scores assigned to member residues (`max` if overlapping, `0.0` outside).
2. **Step P2 — Orthosteric Exclusion & Burial-Safe Surface Filter:** Mask orthosteric residues + ligand-only `4.5 Å` buffer (`F-03`). Retain residues with **`rSASA ≥ 0.05` (`300`-pt Shrake–Rupley) OR `10 Å Cα neighbors ≤ 90th percentile`** (retains `95%` `19/20` of `1OPL` and `100%` `14/14` of `4OBE` distal).
3. **Step P3 — Size-Invariant Percolation-Proof Clustering → Non-Overlapping Top-5 Hit List (`v3.1` Small-Protein & Sparse-Zero Symmetry):**
   - **Adaptive Candidate Pool (`v3.0` + `v3.1` `F-H1`/`F-H5`):** For $N_{\text{surf}} < 15$, $k_{\text{cand}} = N_{\text{surf}}$; otherwise:
     $$k_{\text{cand}}(N_{\text{surf}}) = \min\!\Big(N_{\text{surf}},\; \min\!\big(\max(15,\; \lfloor 0.25 \cdot N_{\text{surf}} \rfloor),\; \max(30,\; \lceil 1.3 \cdot N_{\text{surf}}^{2/3} \rceil)\big)\Big)$$
     capping small proteins like `4E43` ($N_{\text{surf}} = 77 \Rightarrow k_{\text{cand}} = 19$, `24.7% <= 25%`) while keeping `13%–21%` pool density across `250–1,150 aa`. Whenever eligible scores are non-negative with $\ge 50\%$ exact zeros (`min(elig_scores) >= 0.0` and `frac_zero >= 0.50`), `k_cand` is further capped at `min(k_cand, n_positive)` so strictly-zero background residues NEVER enter `k_cand` (eliminating Chain-A lexicographical tie bias).
   - **Percolation-Proof Clustering:** **Score-Prioritized Cohesive Core Clustering** at hard diameter cap $D_{\max} = 24.0\text{ Å}$ ($\sigma_{\text{surf}} = \max(1.4826\,\text{MAD}, \text{std})$ computed over strictly positive eligible scores when non-negative with $\ge 50\%$ zeros for sparse-vs-dense symmetry; guard $s_u \ge \bar{s}_{\text{top5}}(C) - 1.4\,\sigma_{\text{surf}}$; auto-geodesic clustering on elongated coiled-coils like `1NKP`), minimum cluster size `3`, centroid separation `≥ 8.0 Å`.
   - **Size-Normalized Ranking:** Rank clusters by **top-5 member residue mean** and emit the exact **Top-5 predicted allosteric sites**.

---

## 6. Unified Metric Suite, Controls, Null Models & Statistical Decision Contract

### 6.1 Primary Quantitative Metrics
- **Single Primary Early-Retrieval Endpoint (FWER-controlled, `v3.1`, `F-H5`/`F-H6`):** Per-protein exact **tie-averaged (expected-tie) `PR-AUC`** over the full `distal_mask` denominator (`0.0` permutation drift; eliminates the `-0.017..-0.023` pessimistic step-function bias on heavy `0.0` ties while matching `sklearn` AP identically when untied). Logged `pi_p`, `n_distal_eligible`, and `n_allosteric_distal` match this exact `distal_mask` denominator (`n_surface_eligible` is logged separately in `covariates`).
- **Mandatory Prevalence-Neutrality Co-Gate Metric (`v3.0`):** Per-protein **`AUROC`** (unconditionally prevalence-invariant: `CV = 0.26%`, `ratio = 0.998`) + **prevalence-covariate-adjusted OLS** ($\Delta\text{PR-AUC}_p = \beta_0 + \beta_1 \widetilde{\log \pi_p} + \beta_2 \widetilde{\log N_{\text{dist},p}} + \epsilon_p$).
  - *Why Clipped `AUPRG` Is Rejected (`NR-001` / `F-01`):* Independent falsification on `tier1_dev` proved clipped `AUPRG` saturates at `mu=2.0` (`0.980`) but collapses at realistic weak signal (`mu=0.5`: Spearman $\rho(\cdot,\pi) = -0.875$, `CV = 9.92%`), biases pure noise (`mu=0.0`) to `+0.269`, and masks inverted detectors (`mu=-1.0`) at `+0.024`.
  - *Geometric Baseline Note (`F-H7`):* On `tier1_dev`, `naive_proximity` scores `AUROC = 0.3593 (< 0.50)` because genuine distal allosteric sites sit farther from the orthosteric pocket than average distal residues (`23.82` vs `18.40 Å` in `15/19` targets); distance-detrending is therefore essential for orthosteric-seeded Track A propagators.
- **Co-Reported Residue & Pocket Metrics (`v3.1`, `F-H1`):** `EF@5%`, `EF@10%`, primary **`Top-1`/`Top-3`/`Top-5` Hit Rate (`JI ≥ 0.25`)** with **`top*_any_overlap` (`JI > 0`)** co-reported strictly as an overlap diagnostic (preventing dense random noise from achieving `89.5%` hit rate), universal continuous **`max-JI@Top-5`** (SIFTS-aligned), plus atomic-holo-only **`DCA ≤ 4.0 Å`** and **`DCC ≤ 10.0 Å`** (`N/A` on `5TBY→6C1H` and `1NKP`). *(Thresholded `MCC`/`F1` demoted to `Optional Diagnostic`, §8.)*

### 6.1B $N \times N$ Connectivity Matrix Validation Suite *(Scoped to Matrix-Emitting Track A/C Methods)*
1. **Axes 1–2 (Unit-Test Invariants, `G2`):** Relative Frobenius asymmetry $\eta_{\text{sym}}(C) \le 10^{-6}$ (`G5`: $\le 0.05$); anti-rank-1 effective rank $\text{PR}_\sigma(C) \ge \min(5.0, 0.05 N)$, `0` `NaN`/`Inf`, $\text{IQR}(C_{\text{off-diag}}) > 0$.
2. **Axis 3 (Distance-Detrended Long-Range Separation, `G3`):** Isotonic regression residual $C^\perp_{ij} = C_{ij} - \hat{C}(d_{ij})$ on $d_{ij} > 8\text{ Å}, |i-j|>10$; distance-matched $(a\in A, x\in X)$ vs. $(a\in A, b\in B)$ ($|d_{ab}-d_{ax}|\le 2\text{ Å}$) MWU $p < 0.05$, Cliff's $\delta \ge 0.25$, AND anti-proximity $|\rho(C_{ij}, -d_{ij})| < 0.85$.
3. **Axis 4 (Experimental Relay-Hub Coherence, `G3`):** Intermediate relay-node `AUROC ≥ 0.65` OR top-15% hypergeometric $p < 0.05$ on KRAS, ABL1, and Myosin known relays.
4. **Axis 5 (Compression & Noise Fidelity, `G4`/`G5`):** `G4`: Mantel $\rho(C_{\text{ideal}}, \hat{C}^{(K)}) \ge 0.75$. `G5`: Relative Frobenius error $\le 0.15$ AND Mantel $\rho \ge 0.85$.

### 6.2 Negative Controls & Core Physical Null Models (`controls.py`)
1. **Negative Control 1 (Random Background):** All non-orthosteric, non-allosteric residues.
2. **Negative Control 2A (`v3.1` Distance-Prioritized Patch Bank + Distance-Shell Residue Null `±3.0 Å` + Contiguous Surface-Patch Permutation Null `F-H4`):**
   - Fixes `v0.2.1`'s `17/19` (`89.5%`) distance-matching collapse (`+5.61 Å` bias) by enforcing **distance-prioritized patch selection** alongside a direct **distance-shell residue null (`±3.0 Å` around the allosteric site's mean orthosteric distance)**, the **10,000-draw pool-inclusive residue permutation null**, and (`v3.1`, `F-H4`) a **contiguous BFS surface-patch empirical permutation null (`p_empirical_contiguous_patch`)** sampling random contiguous surface patches of size $|P_{\text{allo}}|$ so spatially localized sparse-zero pocket solvers recover nominal `~5%` FPR instead of `>4×` over-rejection. `100%` defined on every structure (including closed cryptic `4OBE`, 20 Å EM `5TBY`, and coiled-coil `1NKP`).
   - *(Control 2B `FPocket` decoys demoted to `Optional Diagnostic` for Track B only; §8.)*
3. **Core Blocking Physical Null Models (`N1`, `N2`, `N4`; `seed = 42`, `v3.1` `F-H2` Gating):**
   - **`N1` (Maslov–Sneppen Rewiring, `G1`):** `100×` degree-preserving rewiring with covalent backbone intact + BFS connectivity guard; real beats `N1` by $\Delta\text{AUROC} \ge +0.08$, paired Wilcoxon $p < 0.01$. **Gated (`v3.1`, `F-H2`):** Executed ONLY when `not uses_custom_graph` and `paradigm != "sanity_control"`; otherwise logged explicitly as `evaluated=False, not_applicable_reason="ignores canonical GraphBundle"`.
   - **`N2` (Distance-Shell Weight Shuffle, `G1`):** `100×` permutation of non-backbone edge weights within `1.0 Å` Cα-distance shells; real beats `N2` ($p < 0.05$, median $z \ge 1.65$). **Gated identically to `N1` (`F-H2`).**
   - **`N4` (Random-Seed Control, `G3`):** `50×` matched contiguous surface seeds $S_{\text{rand}}$; true orthosteric seed $A$ beats $S_{\text{rand}}$ ($p < 0.05$, median $z \ge 1.65$).
   - *(Nulls `N3` chemical-label shuffle and `N5` Guarnera–Berezovsky clamping demoted to Track A `Optional Diagnostic` mechanistic checks; §8.)*

### 6.3 End-to-End Scientific-Neutrality Superiority & Equivalence Contract (`stats.py`)
A candidate method $A$ is declared **scientifically superior** to $B$ **ONLY IF ALL FIVE conditions hold simultaneously**:
1. **FWER-Controlled Significance:** Holm–Bonferroni corrected paired Wilcoxon **$p_{\text{Holm}} < 0.05$** on `PR-AUC` ($m \le 4$ families);
2. **Practical Effect Size (`Strict AND`):** Mean $\Delta\text{PR-AUC} \ge +0.03$ **AND** signed rank-biserial **$r_{rb} \ge 0.45$** **AND** **95% BCa bootstrap CI lower bound $> 0$** (`4,000` resamples, `seed=42`);
3. **Prevalence-Neutrality Co-Gate (`v3.0` Blocking):** Non-negative direction on unconditionally neutral **`AUROC`** ($\Delta\text{AUROC} \ge 0$) **AND** prevalence/size-covariate-adjusted OLS ($\Delta\text{PR-AUC}_p = \beta_0 + \beta_1 \widetilde{\log \pi_p} + \beta_2 \widetilde{\log N_{\text{dist},p}} + \epsilon_p$) intercept **$\hat{\beta}_0 > 0$ ($p < 0.05$)**;
4. **Blocking Anti-Cancellation & 50/50 IPW Non-Regression (`v3.0` Blocking):** **50/50 stratum-balanced (IPW) mean $\Delta\text{PR-AUC} > 0$** **AND** `opposite_sign_cancellation == False` (no statistically significant regression on either `preformed` or `cryptic` stratum; note that per-tier cryptic $n \in \{4, 5\}$ is reported via effect sizes + CIs per [benchmark_design_sop.md](benchmark_design_sop.md) `BS-4A`);
5. **Ranking Stability, Bayesian ROPE & Family-Cluster-Collapsed Reporting (`v3.1`, `F-H4` Co-Reported):** Report `challengeR` bootstrap rank-1 stability (`P(rank=1)`, Wiesenfarth 2021), Bayesian signed-rank probabilities `P(A > B)`, `P(ROPE)`, `P(B > A)` (Benavoli 2017; `ROPE = [-0.03, +0.03]`), AND formal **family-cluster-collapsed (`N_eff = 16` on `tier1_dev`, collapsing the 4 FBPase homologs `2FBP`/`2GQ1`/`5ET5`/`5LDZ` into 1 equal-weight cluster)** aggregate and paired comparison summaries alongside unweighted `n = 19`.

- **Formal TOST / ROPE Equivalence (`G3` Axis B):** **90% BCa CI** of $\Delta\text{AUROC} \subset [-0.04, +0.04]$ and $\Delta\text{PR-AUC} \subset [-0.03, +0.03]$ (or one-sided 95% BCa LCL $\ge -0.03$).
- **Mandatory 4-Factor Sequential Ablation Table:** (1) Bare Cα → Physicochemical $\varepsilon_{ij}$; (2) Static 1-body $R_{ij}$ → $\beta$-tuned 2-body transfer current ($M/Y$) + decoupled 1-body compliance ($L_{jj}^+$); (3) Matched Classical → Standalone Quantum (Track A); (4) Standalone Quantum → Hybrid Surface Prior (`D+`, Track B).

---

## 7. Interpretability, 3D Actionability & Single-Protein UQ (`G6-Interp`)

For every Tier 3 Challenge Target (`4OBE`, `1OPL`, `5TBY`, `9I8P`, `1NKP`), emit under `outputs/3d_actionability/<target_id>/`:
1. **3D Structural Overlays:** `<target>_connectivity_overlay.cif`, `<target>_uncertainty_overlay.cif`, `<target>_pathways_and_pockets.json`, and PyMOL (`.pml`) / ChimeraX (`.cxc`) scripts.
2. **Medicinal Chemist Site Cards (Top-5):** PDB + SIFTS/UniProt numbering, **sum-to-1.0 (`± 1e-4`) mechanism attribution**, pocket archetype/rSASA/nearby clinical mutations (`≤ 6.0 Å`), and **zero-jargon biophysical explanation** (`5/5` readability scorecard).
3. **Sensitivity Sweeps & Single-Protein UQ:** OAT + 16-pt Latin-Hypercube sweep on `tier1_dev` (`r_c`, $\beta \in \{0.2..1.5\}$ with $p_e^{\max} < 0.95$, $\varepsilon_{ij} \pm 20\%$, $\gamma_i$, `5` seeds `42, 137, 256, 512, 1024`); `2,000`-resample spatial block-bootstrap (`8–16 Å` blocks); `10`-draw coordinate-jitter UQ ($\sigma \in \{1.0, 2.0\}\text{ Å}$) on `5TBY`; and 4-proxy cross-paradigm consensus + 16-pt LH stability (`≥ 75%`) on blind `1NKP`.

---

## 8. Occam's-Razor Demotion Table (`7` Items Demoted to `Optional Diagnostic`)

To eliminate complexity bloat without losing scientific rigor, the following `7` components from Protocol `v2.1.1` are formally demoted from hard blocking gates to **`Optional Diagnostic`** in Protocol `v3.0`:

| # | Former `v2.1.1` Component | `v3.0` Status | Occam's-Razor Rationale |
| :-: | :--- | :---: | :--- |
| 1 | Thresholded `MCC` and `F1` at a single Tier-1 calibrated threshold | **`Optional Diagnostic`** | Redundant with threshold-free `PR-AUC`/`AUROC` and fragile across `10.18×` $\pi_p$ shifts (Maier-Hein 2024). |
| 2 | Control 2A 20-patch stepped tolerance relaxation (`relaxed_2..4`) | **`Optional Diagnostic`** | Replaced as primary by `F-02`-fixed distance-prioritized Control 2A + `±3.0 Å` distance-shell residue null + 10k-draw pool-inclusive permutation null. |
| 3 | Control 2B (`FPocket` concave decoys) | **`Optional Diagnostic`** *(Track B only)* | Known SPOF on closed apo targets (`AlloDyn`); superseded by universal Control 2A. |
| 4 | Nulls `N3` (chemical-label shuffle) & `N5` (Guarnera–Berezovsky clamping) as hard gates | **`Optional Diagnostic`** *(Track A mechanistic)* | `N3` duplicates Factor-1 ablation; `N5` requires Kirchhoff-specific Woodbury updates inapplicable to non-ENM/ML baselines. |
| 5 | O'Brien–Fleming sequential alpha-spending ($\alpha_1=0.005166, \alpha_2=0.047993$) | **`Optional Diagnostic`** *(fallback if pooling)* | Unnecessary when Tier 2A is a frozen OOD checkpoint and Tier 2B (`n=12`) is evaluated strictly one-shot standalone; retained solely if sequential pooling is invoked. |
| 6 | 5-Axis $N \times N$ matrix validation on non-matrix Track B methods | **`Optional Diagnostic`** *(scoped to Track A/C)* | Inapplicable to pocket-level Track B baselines; Axes 1–2 folded into lightweight unit tests for matrix-emitting solvers. |
| 7 | 8-Point Anti-Quantum-Theater checklist (5 redundant resource items) | **Consolidated → 3-Item Box** | Consolidated into the concise 3-Item Hardware Realism Box (§4 Track C) eliminating duplication with the Track C resource table. |
