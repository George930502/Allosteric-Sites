# Permanent Negative-Results & Falsification Ledger

> **Policy:** Maintained under [evaluation_protocol.md](../docs/protocol/evaluation_protocol.md) (§4). Every falsified hypothesis, failed gate attempt, or invalidated methodological assumption is recorded permanently here—never deleted or buried—for transparent scientific reporting.

---

## Ledger Index

| Entry ID | Stage | Version / Date | Summary of Falsified Assumption or Defect | Disposition |
| :--- | :---: | :--- | :--- | :--- |
| **NR-000** | Foundation | `v0.1 -> v0.2.1` (2026-12) | `v0.1` CryptoBench active-site contamination (`81.5%`, `F-01`), sparse TM underestimation (`F-02`), disjoint patch null FPR inflation (`F-04`), and unweighted `18 Å` complete-linkage pocket fragmentation (`F-05`) | **Remediated & Certified (`v0.2.1` Gate `G0` PASS)** |
| **NR-001** | Foundation | `v0.2.1 -> v0.3.0` (2026-12) | Scientific-neutrality audit & clipped-`AUPRG` falsification: raw `PR-AUC` prevalence bias ($\rho = +0.986$), clipped `AUPRG` low-signal collapse ($\mu=0.5$, $\rho = -0.875$), passive stratum cancellation, `17/19` Control 2A distance relaxation (`F-02`), and `4E43` `39%` `k_cand` inflation | **Remediated Natively in `evalpipe` (Protocol `v3.0`)** |
| **NR-002** | Classical Baselines | `v3.0` (2026-12) | Raw orthosteric-seeded classical diffusive/elastic propagators (`stt_kirchhoff`, `gnm_markov`, `bond_to_bond_track_a`, `enm_prs_track_a`) suffer severe proximity anti-bias (`AUROC = 0.28–0.40`, worse than `random_noise`) on distal allosteric sites; `0/10` Track A classical baselines achieve `SUPERIOR` vs `random_noise` even after isotonic detrending | **Recorded (`v3.0`; Re-verified in `NR-003`)** |
| **NR-003** | Classical Baselines | `v3.1` (2026-12) | Certified `evalpipe v3.1` (`HARNESS_VERSION = 0.2.0`, `beta = 0.5`, `17` papers / `29` zero-ML solvers): after fixing all `6 CRITICAL / 5 MAJOR` Day-1 fidelity bugs across the 5 classical physics modules and removing FPocket ML `Drug Score`, `0/11` Track A baselines achieve `SUPERIOR` (`0.0%` `Top-5 JI>=0.25`), pure-physics Track B ceiling drops from `0.2030` (ML-inflated) to `0.1304` (`pykvfinder`) / `0.0938` (`covib`), and all `6` all-atom cavity/rigidity/frustration leaders fail `100%` on Cα-only `Tier R3` | **Locked (`v3.1` Certified Ceiling; Guides ML/DL & Stage 2 Quantum)** |
| **NR-004** | ML / DL Baselines | `v3.1` (2026-12) | Certified 11-model Track B-ML benchmark (`HARNESS_VERSION = 0.2.1`, `8` core + `3` secondary across `M1`–`M4`): `0/11` ML/DL solvers achieve `SUPERIOR` vs pure-classical `pykvfinder` (`0.1304`) and `0/10` auditable models achieve `SUPERIOR` on Zero-Leakage subsets; `cryptobench` suffers `+0.1819` leakage inflation (`0.2437` leaked vs `0.0618` clean); `6/11` all-atom ML leaders fail `100%` (`0/19`) on Cα-only `Tier R3`, and all `5` `R3`-compatible ML/DL models (`0.0585–0.0905`) trail pure-classical fixed-graph `essa_track_a` (`R3 = 0.1044`, `R1 = 0.1074`) | **Locked (`v3.1` Certified ML/DL Ceiling; Guides Stage 2 Quantum)** |
| **NR-005** | Adversarial Audit | `v3.1 -> v3.2 / v1.0` (2026-12) | Multi-agent adversarial audit falsified 4 foundational `v0.2.1`/`v3.1` assumptions: `CF-01` `fpocket HEADER 0` is supervised PLS regression (not zero-ML), `CF-02` `COVIBPaperFaithfulSolver` had unconverged OpenMM Lanczos HVP (`194%–4,585%` residual error) + PLS contamination, `F-RT-01` `compare.py` omitted Holm–Bonferroni correction (flipping `deepallo`'s sole `SUPERIOR` verdict from `p = 0.0046` to `0.0506`), and `v0.2.1` structural audit pruned `27/42` primary targets while falsifying the SOP's aspirational `N >= 150` (`60` cryptic) superfamily ceiling as biophysically infeasible | **Remediated in `evalpipe v3.2` (`0.3.0`) & `v1.0` 2-Way Benchmark Suite** |
| **NR-006** | Adversarial Audit & Hybrid | `v3.2 -> v3.3 / v1.1` (2026-12) | Four-stream audit uncovered `H-01`–`H-21` harness defects (5/25 `_asm1.cif` silent `R3` `-20%` penalty, `RandomNoise` `0.9371` length confounder, `1PVD` `25.97 Å` multi-ligand DCC collapse), `14/25` `v1.0` `tier1_dev` + `7/14` `aux_rigid_negatives` (incl. serpin `6I7U`) pruning & 7 `build_manifests.py` bugs, `STRESS` D3 disqualification, `APOP` `:170,197,219-227` defects, and Wave C falsifications (`0/50` `SUPERIOR`, `deepallo` `+0.2217` inflation, `allopred` 9/25 timeouts, `bio3d_nma_cna` 0% Top-5, `vn_egnn` 9/25 degenerate, 100% all-atom `R3` failure) | **Remediated in `evalpipe v3.3` (`0.4.0`), `v1.1` Suite & 4-Paradigm Ledger** |
| **NR-007** | Stage A 5-Agent Adversarial Audit & `v0.6.0` | `v3.3 -> v3.4 / v1.2` (2026-12) | 5-agent adversarial audit of 94 hardcoded thresholds + 5 newly proven blind spots (two-sided Holm step-down gaming, `5/25` `>24 Å` oracle cap, oligomer Top-5 symmetry slot exhaustion, Control 2A `sqrt(K)` variance collapse, unexercised `R2` Cβ branch + external-submission parity gap), `A-D3` Option C strict-purity retirements of `bio3d_nma_cna` (never read `net$communities`) and `encom_nrgten` (wrapper-invented `mean(|DCCM|)`), `v1.1 -> v1.2` root-cause prunes/repairs under `G-E1B..G-E5B` (`15/25` `tier1_dev`, `9/14` `aux_rigid_negatives`), 4 wrapper bug fixes (`vn_egnn`, `fpocket`, `frustratometer_awsem`, `ifsite`), and `evalpipe 0.5.0` first-principles fixes (`0/48` `SUPERIOR` vs `pykvfinder`; `deepallo` `+0.1849` & `unisite_3d` `+0.1872` leakage inflation) | **Remediated in `evalpipe 0.5.0` (`Protocol v3.4`), `v1.2` Suite & 50-Solver Release** |

---

## Entry `NR-000` — Foundation `v0.1` Harness & Benchmark Falsification (`F-01`, `F-02`, `F-04`, `F-05`)

- **Stage / Gate:** Foundation — Evaluation Harness & Benchmark Construction
- **Trigger:** Independent multi-layer verification audit executed after initial `v0.1` harness development had already passed author-written unit tests.
- **Verification Basis:** Verified against locked manifests (`data/benchmarks/*.json`), independent differential math/domain oracles, and permanent regression tests under `tests/evalpipe/`.

### Falsified Assumptions & Quantitative Evidence

1. **`F-01` (CRITICAL — Layer 2 Hard Veto): Heuristic CryptoBench Pairing Active-Site Contamination (`81.5%`)**
   - *Initial Assumption (`v0.1`):* Heuristic apo–holo pairing from CryptoBench / PDB ligand lists with automated distance filtering would yield clean allosteric benchmarks.
   - *Falsification Evidence:* Independent Layer 2 biological-lineage audit revealed **`44 / 54` (`81.5%`)** entries in `v0.1` Tiers 1/2A/2B were contaminated by orthosteric/active-site ligands, cofactors, crystallographic additives, or apo HETATM violations rather than verified distal allosteric modulators.
   - *Remediation (`v0.2 -> v0.2.1`):* Rebuilt all primary tiers from authoritative ASD v4.10 / ASBench annotations with strict apo-cleanliness and `>= 6.0 Å` heavy-atom separation rules, achieving **`42 / 42` (`100.0%`) `VERIFIED_ALLOSTERIC`** across `42` unique UniProt IDs (`19 / 11 / 12` + `7` Tier 3; `min_heavy = 6.675 Å`, `min_centroid = 13.111 Å`, `0` apo HETATM violations).

2. **`F-02` (CRITICAL — Layer 1): Sparse TM-Score Alignment Underestimation & Cross-Tier Leakage**
   - *Initial Assumption (`v0.1` / `v0.2`):* Single-seed / sparse Cα superposition in `compute_tm_score` was sufficient to detect structural homology (`TM >= 0.50`) across benchmark tiers.
   - *Falsification Evidence:* Independent differential oracle exposed **`>= 9` missed cross-tier structural leakage pairs** in `v0.1` and persistent TM underestimation in `v0.2` on structural homologs (`TM(2QLL, 4OBE)` and `TM(1S1M, 4OBE)` underestimated below `0.50` when true structural similarity was `0.5789` and `0.5915`).
   - *Remediation (`v0.2.1`):* Upgraded `src/evalpipe/manifests.py` (`compute_tm_score`) to multi-seed iterative Kabsch refinement; verified **`0 / 863`** cross-tier leakage pairs (`max_tm = 0.4965 < 0.50`, independent oracle `0.4953 < 0.50`, `max_seq_id = 0.2190 < 0.30`).

3. **`F-04` (CRITICAL — Layer 3): Disjoint Patch Null Type-I Error (FPR) Inflation (`2.0×–4.3×`)**
   - *Initial Assumption (`v0.1`):* Testing a target pocket against a disjoint bank of 20 matched decoy surface patches without pool-inclusive calibration preserves nominal `alpha = 0.05` Type-I error under pure noise.
   - *Falsification Evidence:* Layer 3 Monte Carlo calibration demonstrated **`2.0×–4.3×` Type-I error inflation** under i.i.d. pure-noise null scores due to disjoint patch selection bias and correlated surface overlap.
   - *Remediation (`v0.2 -> v0.2.1`):* Adopted pool-inclusive Control 2A with 10,000-draw permutation null and calibrated `C2A_MWU_res` primary endpoint (`4OBE` FPR `0.055`/`0.040`, `1OPL` `0.070`/`0.075`, pooled 400-trial FPR `0.065`/`0.055 <= 0.07`; Axis 3 FPR `0.000`).

4. **`F-05` (HIGH — Layer 3): Unweighted `18 Å` Complete-Linkage Pocket Fragmentation & Bridging**
   - *Initial Assumption (`v0.1` / `v0.2`):* Unweighted `18 Å` complete-linkage clustering on top-scoring surface residues would cleanly recover contiguous allosteric pockets across both compact (`4OBE`) and large multi-domain (`1OPL`, `5TBY`) proteins.
   - *Falsification Evidence:* Complete-linkage at `18 Å` fragmented distal allosteric pockets into low-Jaccard shards on `v0.1`, and naive widening in `v0.2` allowed planted-signal bridging on `4OBE`/`1OPL`.
   - *Remediation (`v0.2.1`):* Implemented **Score-Prioritized Cohesive Core Clustering** (`D_max = 24.0 Å`, `sigma_surf = max(1.4826 * MAD, std)`, `score_cohesion_sigma = 1.4`) in `src/evalpipe/projection.py`, achieving **`30 / 30` (`100%`)** planted-signal recovery `Top-1 JI >= 0.70` across 10 seeds (`4OBE_distal` mean `0.9933`, `4OBE_full` `0.7584`, `1OPL` `0.9500`, `min PR-AUC = 1.0000`) and zero percolation on `5TBY` (`<= 23.991 Å`).

### Scientific Lesson Retained
Self-authored unit tests (`75/75 PASS`) and self-authored gate scripts (`7/7 PASS`) are **insufficient** to detect upstream biological contamination, subtle alignment underestimation, or null-distribution miscalibration. Independent, read-only **4-Layer Blind Verification** with a non-negotiable Layer 2 Domain Hard Veto is mandatory before every stage promotion (`G0`–`G6B`).

---

## Entry `NR-001` — `v0.2.1` Scientific-Neutrality Audit & Clipped-`AUPRG` Falsification

- **Stage / Gate:** Foundation — Scientific-Neutrality Evaluation Protocol Upgrade
- **Trigger:** Blind adversarial audit stress-testing evaluation metrics, aggregation, Control 2A matching, and preprocessing covariates strictly on `data/benchmarks/tier1_dev.json` (`n = 19`).
- **Resolution:** Codified in [evaluation_protocol.md](../docs/protocol/evaluation_protocol.md) and [benchmark_design_sop.md](../docs/protocol/benchmark_design_sop.md), and implemented natively in `src/evalpipe/{stats,controls,projection,hygiene}.py`.

### Falsified Assumptions & Quantitative Evidence

1. **Raw `PR-AUC` Cross-Protein Prevalence Bias (`CRITICAL`):**
   - *Initial Assumption (`v0.2.1`):* Averaging raw `PR-AUC` across benchmark proteins provides a prevalence-neutral cross-paradigm comparison.
   - *Falsification Evidence:* Across `tier1_dev`, distal prevalence $\pi_p = |X_p|/N_{\text{dist}}$ spans **`10.18×`** (`1.21%–12.28%`) and protein size spans **`14.0×`** (`82–1,148` aa). For an *identical* detector ($\mu = 2.0$, true $\text{AUROC} = 0.9214$), raw `PR-AUC` correlated at **Spearman $\rho = +0.9860$ ($p < 10^{-14}$, `CV = 20.8%`)** with $\pi_p$ (`1.605×` Q75/Q25 inflation), reversing winners in favor of small/high-$\pi$ proteins. Linear `nAUPRC` ($\rho = +0.9807$), `log2(PR-AUC / pi)` ($\rho = -0.9965$), and `EF@5%` ($\rho = -0.9754$) all remained biased.
2. **Clipped `AUPRG` Falsification at Realistic Low-Signal & Null Regimes (`HIGH`, `F-01`):**
   - *Initial Proposal:* Replace or co-gate `PR-AUC` with clipped `AUPRG` (Flach & Kull 2015), which appeared near-neutral at saturation ($\mu = 2.0$: `CV = 0.75%`, `mean = 0.9809`).
   - *Falsification Evidence:* Blind multi-regime stress-testing falsified clipped `AUPRG`: at realistic weak signal (**$\mu = 0.5$**), clipped `AUPRG` collapsed to **Spearman $\rho(\cdot, \pi) = -0.875$, `CV = 9.92%`**; at pure noise (**$\mu = 0.0$**), it was biased **`+0.269`** above zero (`CV = 28.7%`); and for inverted detectors (**$\mu = -1.0$**), clipping masked failure at **`+0.024`** while unclipped `AUPRG` exploded to `-2.409`.
   - *Remediation (`v0.3.0`):* Adopted unconditionally neutral **`AUROC`** (`CV = 0.26%`, `ratio = 0.998`) + **prevalence-covariate-adjusted OLS (`~ log(pi_p) + log(N_dist)`)** as the mandatory blocking co-gate alongside `PR-AUC` (`stats.py`).
3. **Passive Opposite-Sign Stratum Cancellation (`HIGH`):**
   - *Initial Implementation (`v0.2.1`):* `stats.py` logged `opposite_sign_cancellation` passively without blocking `passed`. On `tier1_dev` (`14` preformed vs. `5` cryptic), a `+0.1565` preformed gain paired with a `-0.2100` cryptic regression yielded a positive equal-weight mean (`+0.0601`) while flipping negative under **50/50 IPW (`-0.0267`)** and covariate-adjusted OLS (`-0.0269`, $p < 10^{-5}$).
   - *Remediation (`v0.3.0`):* Made `opposite_sign_cancellation` and **50/50 IPW non-regression** hard blocking conditions in `stats.py`.
4. **Control 2A Distance-Matching Collapse (`HIGH`, `F-02`):**
   - *Falsification Evidence:* Frozen `v0.2.1` `evalpipe.controls` fell back to heavy relaxation (`11` `relaxed_3`, `5` `relaxed_4`, `1` `unconstrained_ji50`) on **`17/19` (`89.5%`)** `tier1_dev` targets (`1/19` `exact`), placing distal allosteric sites **`+5.61 Å` farther** from the orthosteric seed than "matched" decoys on `18/19` targets (up to `+15.13 Å` on `6CZL`).
   - *Remediation (`v0.3.0`):* Upgraded `controls.py` to **distance-prioritized Control 2A** + a direct **`±3.0 Å` distance-shell residue null**.
5. **Small-Protein `k_cand` Surface Inflation (`MEDIUM`):**
   - *Falsification Evidence:* `projection.py`'s hard floor `k_cand >= 30` inflated `4E43` (`N_dist = 82`, `N_elig = 77`) to **`39.0%`** of its eligible surface (vs. `13%–21%` on all other targets).
   - *Remediation (`v0.3.0`):* Applied the exact `<= 25%` small-protein cap `min(N_surf, min(max(15, floor(0.25 * N_surf)), max(30, ceil(1.3 * N_surf^(2/3)))))` in `projection.py` (`compute_k_cand(77) == 19`, `24.7% <= 25%` on `4E43`).

### Scientific Lesson Retained
Single-regime simulation checks ($\mu = 2.0$ only) mask severe metric breakdown at realistic signal-to-noise levels ($\mu \le 0.5$) and null regimes ($\mu = 0$). Every evaluation metric, null model, and aggregation rule MUST be stress-tested across null ($\mu = 0$), weak ($\mu = 0.5$), strong ($\mu = 2.0$), and inverted ($\mu = -1.0$) regimes before stage promotion.

---

## Entry `NR-002` — Raw Seeded Classical Diffusive/Elastic Propagation Proximity Anti-Bias on Distal Allosteric Sites

- **Stage / Gate:** Classical Baselines (`v3.0`, `tier1_dev`)
- **Solver / Module / Track:** `stt_kirchhoff`, `gnm_markov`, `bond_to_bond_track_a` ([graph_diffusion.py](../src/allostery/classical/graph_diffusion.py)) and `enm_prs_track_a`, `enm_prs_anm` ([elastic_networks.py](../src/allostery/classical/elastic_networks.py))
- **Provenance:** Manifest `cd9ecc7c4af07108...` | Living Benchmark Report: [classical_physics.md](benchmarks/classical_physics.md)
- **Dataset Tier:** `tier1_dev` (`n = 19`: `14` preformed, `5` cryptic; `eval_mode = full`, `seed = 42`)

### Hypothesis Tested
Classical equilibrium graph diffusion, Kirchhoff effective resistance (`stt_kirchhoff`), Markov hitting/commute times (`gnm_markov`), bond-to-bond propensities (`bond_to_bond_track_a` / `bond_to_bond_bagpype`), and elastic-network perturbation response (`enm_prs_track_a` / `enm_prs_anm`) seeded at the orthosteric site will localize distal allosteric sites (`>= 6.0 Å` heavy-atom separation) above `random_noise` (`PR-AUC = 0.0466`, `AUROC = 0.5036`) and pass the Protocol `SUPERIOR` gate on Track A.

### Quantitative Falsification Evidence
- **Primary Endpoints (Raw Seeded Track A vs. `random_noise`):** Every raw seeded Track A classical solver scored **significantly below `random_noise`** (`v3.0`, `beta = 1.0`):
  - `stt_kirchhoff`: `PR-AUC = 0.0338` (`Δ = -0.0128`, `p_Holm = 0.0020`, `r_rb = -0.768`), `AUROC = 0.3616`, `max-JI@Top-5 = 0.0171`.
  - `gnm_markov`: `PR-AUC = 0.0396` (`Δ = -0.0070`, `p_Holm = 0.0361`, `r_rb = -0.547`), `AUROC = 0.4024`, `max-JI@Top-5 = 0.0251`.
  - `enm_prs_track_a`: `PR-AUC = 0.0375` (`Δ = -0.0091`, `p_Holm = 0.0361`, `r_rb = -0.547`), `AUROC = 0.3709`, `max-JI@Top-5 = 0.0234`.
  - `bond_to_bond_track_a`: `PR-AUC = 0.0281` (`Δ = -0.0185`, `p_Holm < 0.0001`, `r_rb = -1.000`), `AUROC = 0.2816`, `max-JI@Top-5 = 0.0068`.
- **Controls, Nulls & Connectivity:** Strongly negative Control 2A z-scores (`-2.14` to `-0.92`), `N4_random_seed_patches` (`0.0554–0.0647`) exceeding true orthosteric-seeded `PR-AUC`, and heavy matrix proximity correlation (`mean ρ(-dist) = +0.711` to `+0.883`).
- **Post-Detrending Ceiling:** Monotone PAVA isotonic distance detrending rescued all four Track A solvers (`ΔAUROC = +0.1097` to `+0.2510`, `p_Holm <= 7.25e-5`, `r_rb >= +0.926`), yet **`0 / 10`** Track A classical baselines achieved `SUPERIOR` against `random_noise`.

### Root Cause Diagnosis
Equilibrium diffusive and harmonic Green's functions ($L_w^+$, $H^{-1}$) decay monotonically with Euclidean/graph distance from the orthosteric source, concentrating probability mass on proximal orthosteric-adjacent shells rather than distal allosteric pockets.

### Disposition & Next Action
- **Action Taken:** Confirmed and re-verified under certified `evalpipe Protocol v3.1` (`NR-003`).
- **Disclosure Note:** Raw orthosteric-seeded classical diffusive/elastic propagators exhibit strong proximity anti-bias on distal allosteric sites (`AUROC 0.28–0.40 < 0.50`), motivating Stage 2 coherent/ENAQT quantum propagation (`H_chem`) engineered for non-monotonic long-range constructive interference.

---

## Entry `NR-003` — Certified `evalpipe v3.1` Classical Ceiling, Zero-ML Track B Recalibration, Day-1 Fidelity Lessons & `Tier R3` Collapse

- **Stage / Gate:** Classical Baselines — Certified `evalpipe Protocol v3.1` (`HARNESS_VERSION = 0.2.0`, `beta = 0.5`, `tier1_dev`)
- **Solver / Modules / Track:** All `29` certified classical solvers (`17` papers: `11` Track A + `2` Track A controls + `16` Track B-Physics; `29/29` `uses_external_ml = False`, `29/29` `SE(3)+Permutation` invariant) across [graph_diffusion.py](../src/allostery/classical/graph_diffusion.py), [elastic_networks.py](../src/allostery/classical/elastic_networks.py), [percolation_rigidity.py](../src/allostery/classical/percolation_rigidity.py), [cavity_geometry.py](../src/allostery/classical/cavity_geometry.py), and historical `conformational_modes.py` *(removed in `v0.5.0`; see `NR-006`)*
- **Provenance:** Manifest `cd9ecc7c4af07108...` | Compact Results: [classical_tier1_summary.json](results/classical_tier1_summary.json), [classical_tier1_comparisons.json](results/classical_tier1_comparisons.json), [classical_tier1_ablations.json](results/classical_tier1_ablations.json) | Living Report: [classical_physics.md](benchmarks/classical_physics.md)
- **Dataset Tier:** `tier1_dev` (`n = 19`: `14` non-cryptic, `5` cryptic; `8` oligomeric, `11` monomeric; `N_eff = 16` FBPase-collapsed; `eval_mode = full`, `beta = 0.5`, `seed = 42`)

### Hypotheses Tested & Falsified
1. **Track A Bug-Fix Sufficiency Hypothesis:** Fixing all `6 CRITICAL / 5 MAJOR` Day-1 fidelity defects (native Amor & Barahona conditional QR in `graph_diffusion.py`, effector direction `source_is_row=False` in `elastic_networks.py`, unconditioned `stt_kirchhoff_compliance`, and balanced `GraphBundle beta = 0.5`) would enable classical Track A solvers to achieve `SUPERIOR` against `random_noise` and achieve non-zero `Top-5 (JI >= 0.25)` pocket localization.
2. **Track B Pure-Physics `0.20+` PR-AUC Ceiling Hypothesis (`v0.1`):** The `v0.1` `covib` (`PR-AUC = 0.2030`, `AUROC = 0.7202`) and `fpocket` (`0.1444 / 0.6448`) scores represented a pure classical-physics/geometry ceiling (`uses_external_ml = False`).
3. **All-Atom Track B Generalization to `Tier R3`:** Leading Track B-Physics cavity/rigidity/frustration baselines would gracefully degrade on low-resolution Cα-only `Tier R3` structures.

### Quantitative Falsification Evidence
- **Track A Ceiling Persists (`0 / 11` `SUPERIOR`, `0.0%` `Top-5 JI >= 0.25`):** Even after bug remediation and `beta = 0.5`, **`0 / 11`** Track A classical baselines pass `SUPERIOR` against `random_noise` (`0.0466 / 0.5036`) or `naive_proximity` (`0.0361 / 0.3593`). Best Track A solver `essa_track_a` reaches `PR-AUC = 0.1074`, `AUROC = 0.5949` (`p_Holm = 0.0258`, `r_rb = +0.579`; passing all 7 criteria of `pr_auc_gate`, blocked by `auroc_gate` BCa LCL `-0.0059` and `prevalence_ols p = 0.0977`). Every Track A solver scores **`0.0%`** on `Top-5 (JI >= 0.25)`.
- **Universal Proximity Anti-Bias Across Expanded Propagators:** All 5 un-detrended orthosteric propagators (`stt_kirchhoff` `0.3669`, `gnm_markov` `0.3985`, `enm_prs_track_a` `0.3901`, `enm_prs_anm` `0.3757`, `ohm` `0.3519`) plus `encom_nrgten` (`0.3745`) and `bio3d_nma_cna` (`0.3578`, `4/19` large-dimer 180 s timeouts) score well below `0.50` AUROC; PAVA detrending rescues all 5 un-detrended pairs (`ΔAUROC = +0.1055` to `+0.1608`, `p_Holm <= 3.34e-3`), whereas double-detrending natively QR-normalized `bond_to_bond_track_a` degrades PR-AUC (`0.0541 -> 0.0428`, `Δ = -0.0113`).
- **Zero-ML Recalibration of Track B Ceiling:** Removing Schmidtke & Barril (2010)'s supervised NRDLD logistic-regression `HEADER 1 Drug Score` in `cavity_geometry.py` and `conformational_modes.py` in favor of Le Guilloux (2009)'s pure geometric `HEADER 0 Pocket Score` dropped `fpocket` from `0.1444 / 0.6448` to **`0.1106 / 0.6090`** and `covib_allatom_zigzag_fpocket` (true OpenMM all-atom Lanczos HVP + 100 ZIG-ZAG conformers) from `0.2030 / 0.7202` to **`0.0938 / 0.6132`** (`19/19` ok; **#1 median PR-AUC `0.0742`**, **#1 monomeric PR-AUC `0.0909`**). The certified pure-physics Track B leaders are `pykvfinder` (`0.1304 / 0.6104`, `Top-5 = 21.1%`), `autosite` (`0.1107 / 0.6485`, `max-JI@5 = 0.1206`), `fpocket` (`0.1106 / 0.6090`), and `sbsmma` (highest AUROC across all 29 solvers at **`0.6717`**, `N_eff = 16: 0.6868`).
- **100% `Tier R3` Collapse of All-Atom Track B Leaders:** In the synthetic `R1 -> R3` ablation ([classical_tier1_ablations.json](results/classical_tier1_ablations.json)), all **6** all-atom cavity/rigidity/frustration solvers (`pykvfinder`, `autosite`, `fpocket`, `ghecom`, `proflex_rigidity`, `frustratometer_awsem`) fail `100.0%` (`PR-AUC = 0.0000`), whereas graph-native `essa_track_a` (`0.1044 / 0.6077`) and Cα-native `sbsmma` (`0.0791 / 0.6717`) maintain `0.0%` failure.

### Distilled Permanent Day-1 Fidelity Lessons (Mandatory for All Future Solvers)
1. **Verify Directionality, Sign Polarity & Cutoff Separation Against Reference Proteins Before Full Runs:** In `elastic_networks.py`, slicing `prs_mat[ortho, j]` instead of `prs_mat[j, ortho]` inverted effectors into floppy sensors (`1BE9` AUROC `0.2414 -> 0.8138`), and merging SBSMMA's `25 Å` Hinsen Hessian with its `11 Å` local potential + applying `np.abs(delta_h)` lost `+0.2573` AUROC on `1BTL` and `+0.1433` on `tier1_dev`.
2. **Never Double-Filter External Tool Inputs or Silently Substitute Proxies:** In `percolation_rigidity.py`, redundantly zeroing `|i-j|=1` contacts after `ohm-contacts` already excluded backbone–backbone contacts wiped `54.3%` of valid sidechain contacts (`2HBQ` AUROC `0.4526 -> 0.7553`); in `conformational_modes.py`, Cα-ANM flexing must never be labeled as all-atom LMOD.
3. **Audit Hidden ML Dependencies Inside "Geometric" Tools:** In `cavity_geometry.py`, FPocket's `HEADER 1 Drug Score` is a supervised NRDLD logistic-regression model, not a pure geometric score (`HEADER 0 Pocket Score`); every external tool header/score must be audited for hidden supervised weights.
4. **Canonicalize Coordinates (`canonicalize_se3_structure`) & Atom Names (`MSE SE -> SD`) Before External Serialization:** In `graph_diffusion.py` (`BagPype`) and `_shared.py`, `%8.3f` PDB coordinate quantization caused `6.71e-2` SE(3) drift and `'SE'` atom names caused `2/19` crashes until PCA-frame canonicalization and `SE -> SD` normalization were enforced.

### Disposition & Next Action
- **Action Taken:** Certified `v3.1` classical ceiling locked (`HARNESS_VERSION = 0.2.0`, compact verified summaries in `experiments/results/`); upcoming ML/DL baselines (`src/allostery/ml/`) and Stage 2 quantum propagation (`H_chem`, CTQW / ENAQT-Thermo) now have an uncontaminated, zero-ML, invariance-verified benchmark target (`essa_track_a = 0.1074 / 0.5949` on Track A; `pykvfinder = 0.1304` & `sbsmma = 0.6717 AUROC` on Track B-Physics).
- **Disclosure Note:** Under certified `evalpipe Protocol v3.1` with strict zero-ML purity (`29/29 uses_external_ml = False`), `0/11` Track A classical baselines achieve `SUPERIOR` or non-zero `Top-5 (JI >= 0.25)` pocket localization, and all `6` all-atom Track B cavity/rigidity/frustration leaders fail `100%` on Cα-only `Tier R3` structures.

---

## Entry `NR-004` — Certified Track B-ML Ceiling (`0/11` `SUPERIOR` vs `pykvfinder`), Training-Corpus Leakage Inflation & `Tier R3` Collapse

- **Stage / Gate:** ML / DL Baselines — Certified `evalpipe Protocol v3.1` (`HARNESS_VERSION = 0.2.1`, `beta = 0.5`, `tier1_dev`)
- **Solver / Modules / Track:** All `11` certified Track B-ML solvers (`8` core + `3` secondary across `M1`–`M4`; `11/11` `uses_external_ml = True`, `11/11` canonicalized `SE(3)+Permutation` invariant `0.00e+00`) historically housed in `src/allostery/ml/{pocket_ml,geometric_dl,plm_foundation}.py` *(refactored in `v0.4.0` into `src/allostery/{ml,dl,hybrid}/`)*
- **Provenance:** Manifest `cd9ecc7c4af07108...` | Historical `v0.3.0` Artifacts: `ml_tier1_summary.json`, `ml_tier1_comparisons.json`, `ml_tier1_ablations.json`, `ml_dl.md` *(superseded in `v1.0`/`v1.1` by [traditional_ml.md](benchmarks/traditional_ml.md), [deep_learning.md](benchmarks/deep_learning.md), and [hybrid_methods.md](benchmarks/hybrid_methods.md))*
- **Dataset Tier:** `tier1_dev` (`n = 19`: `14` non-cryptic, `5` cryptic; `8` oligomeric, `11` monomeric; `N_eff = 16`; per-model Zero-Leakage `N_clean` subsets; `eval_mode = full`, `beta = 0.5`, `seed = 42`)

### Hypotheses Tested & Falsified
1. **ML/DL Out-of-the-Box Dominance Hypothesis:** Modern pre-trained pocket-ML (`M1`), 3D equivariant GNN (`M2`), PLM (`M3`), and inverse-folding/cryptic foundation models (`M4`) would broadly achieve `SUPERIOR` over pure-classical `pykvfinder` (`0.1304`) and geometric `fpocket` (`0.1106`) on `tier1_dev`—especially on Zero-Leakage targets.
2. **Negligible Benchmark Leakage Hypothesis:** Pre-trained cryptic/allosteric ML models evaluated on `tier1_dev` would perform comparably on overlapped vs. zero-leakage proteins.
3. **Foundation-Model Resolution-Robustness Hypothesis:** Pre-trained protein language and Cα-equivariant models would outperform pure-classical physics on low-resolution Cα-only `Tier R3` structures (`5TBY` cryo-EM regime).

### Quantitative Falsification Evidence
- **`0 / 11` `SUPERIOR` vs Pure-Classical `pykvfinder` & `0 / 10` on Zero-Leakage Subsets:** Across Full `tier1_dev` (`n = 19`), only ASD-trained secondary control `deepallo` (`PR-AUC = 0.2763`, `6/19` clean / `13/19` leaked) passes `SUPERIOR` against geometric `fpocket` (`Δ = +0.1657`, `p_Holm = 0.0046`, `OLS p = 0.0350`), while **`0 / 11`** ML/DL models achieve `SUPERIOR` against `pykvfinder` (`deepallo`: `Δ = +0.1460`, `p_Holm = 0.0728`). On Zero-Leakage subsets (`n = N_clean`), **`0 / 10`** auditable ML/DL models achieve `SUPERIOR` against *either* `fpocket` or `pykvfinder`. The two strictly zero-leakage (`19/19` clean) core models—`pocketminer` (`0.0861 / 0.5924`) and `bindembed21` (`0.0836 / 0.5878`)—both trail `pykvfinder` (`0.1304`), `fpocket` (`0.1106`), and fixed-graph Track A `essa_track_a` (`0.1074`).
- **Severe Training-Corpus Leakage Inflation (`cryptobench +0.1819`, `deepallo +0.0303`):** On `tier1_dev`, `cryptobench` scores **`0.2437` `PR-AUC` (`0.7353` `AUROC`)** on its `3` overlapped targets versus **`0.0618` `PR-AUC` (`0.5739` `AUROC`)** on its `16` clean targets (**`+0.1819` `PR-AUC` / `+0.1614` `AUROC` inflation**, `3.9×` ratio). `deepallo` scores **`0.2859`** on `13` ASD-overlapped targets vs **`0.2556`** on `6` clean targets (`+0.0303` inflation), losing statistical superiority on its clean subset (`p_Holm = 0.5625` vs `fpocket`, `1.0000` vs `pykvfinder`).
- **100% `Tier R3` Collapse of All `6` All-Atom ML Leaders (`0/19`):** In the synthetic `R1 -> R3` ablation (`v0.3.0` `ml_tier1_ablations.json`), all `6` all-atom/surface ML leaders (`deepallo` `0.2763 -> 0.0000`, `grasp` `0.2064 -> 0.0000`, `fpocket_drug_score` `0.1431 -> 0.0000`, `p2rank` `0.1151 -> 0.0000`, `pesto` `0.0918 -> 0.0000`, `allopred` `0.0892 -> 0.0000`) fail **`100.0%` (`0/19`)**.
- **All `5` `R3`-Compatible ML/DL Models Trail Pure-Classical Cα Physics:** While all `5` Cα/sequence-compatible ML/DL models survive `19/19` on `Tier R3`, every single one—`cryptobench` (`0.0905`, inflated; `0.0618` clean), `bindembed21` (`0.0836`), `pocketminer` (`0.0823`), `ifsite` (`0.0645`, requiring virtual `N`/`C` reconstruction), and `vn_egnn` (`0.0585`)—trails pure-classical fixed-graph **`essa_track_a`** (`R3 PR-AUC = 0.1044`, `R1 = 0.1074`) and pure-classical Cα-native **`sbsmma`** (`R3 AUROC = 0.6717`).
- **Day-1 ML Fidelity & Native Invariance Pitfalls:** Independent auditing caught `DEF-GRASP-001` (OpenBabel `mol2 -> mol2` roundtrip corrupting `C.ar -> C.3`, shifting `1BTL` probabilities by `0.339`; fixed via in-place coordinate-only H patching to `r = 0.999946`) and exposed large raw native `SE(3) + Permutation` drift in upstream checkpoints (`vn_egnn 1.0000`, `grasp 0.8646`, `pocketminer 0.7144`, `p2rank 0.4106`) requiring deterministic canonicalization.

### Root Cause Diagnosis
General holo pocket predictors (`P2Rank`, `PeSTo`, `GrASP`, `VN-EGNN`, `IF-SitePred`) are supervised primarily on orthosteric active sites rather than distal allosteric pockets (and collapse without heavy-atom surfaces), while sequence/cryptic foundation models (`CryptoBench`, `bindEmbed21`, `PocketMiner`) lack explicit long-range orthosteric-to-allosteric physical propagation and rely heavily on local sequence/cryptic-opening priors that overfit overlapped corpora.

### Disposition & Next Action
- **Action Taken:** Certified Track B-ML ceiling locked (`HARNESS_VERSION = 0.2.1`, compact verified summaries in `experiments/results/ml_tier1_*.json`); mandatory Full + Zero-Leakage co-reporting validated empirically.
- **Disclosure Note:** Across `11` certified ML/DL baselines on `tier1_dev`, `0/11` achieve `SUPERIOR` against pure-classical `pykvfinder` (`0.1304`), `0/10` auditable models achieve `SUPERIOR` on Zero-Leakage subsets, `cryptobench` exhibits `+0.1819` leakage inflation, `6/11` all-atom ML leaders fail `100%` on Cα-only `Tier R3`, and all `5` `R3`-compatible ML/DL models trail pure-classical fixed-graph `essa_track_a` (`R3 = 0.1044`, `R1 = 0.1074`).

---

## Entry `NR-005` — Multi-Agent Adversarial Audit: Hidden PLS in `FPocket HEADER 0`, Unconverged `COVIB`, `compare.py` Holm–Bonferroni Omission & `v0.2.1` Dataset Pruning Debt

- **Stage / Gate:** Cross-Cutting Adversarial Audit (`v3.1 -> v3.2` / `v0.2.1 -> v1.0`)
- **Scope:** Full-stack audit of `src/evalpipe/`, all `38` Stage 1 classical and ML/DL solvers (`src/allostery/`), literature provenance, and `v0.2.1` benchmark structural purity (strictly zero-solver-peeking on holdout tiers).
- **Resolution:** Remediated natively in `evalpipe v3.2` (`HARNESS_VERSION = 0.3.0`), strict D4 4-group taxonomy (`classical`, `traditional_ml`, `deep_learning`, `cross_paradigm`), and the `v1.0` 2-way superfamily-unique benchmark suite.

### Falsified Assumptions & Quantitative Evidence

1. **`CF-01` (CRITICAL) — `FPocket HEADER 0 Pocket Score` Is Supervised PLS Regression, Not Zero-ML Classical Geometry:**
   - *Initial Assumption (`v3.1`, `NR-003`):* Replacing `FPocket`'s `HEADER 1 Drug Score` (Schmidtke & Barril 2010 logistic regression) with `HEADER 0 Pocket Score` (Le Guilloux et al. 2009) yielded an uncontaminated zero-ML geometric baseline (`uses_external_ml = False`).
   - *Falsification Evidence:* Forensic paper-and-source-code inspection proved `HEADER 0 Pocket Score` is a **supervised Partial Least Squares (PLS) regression** model trained on ligand-binding pockets in Le Guilloux et al. (2009), also contaminating `covib_allatom_zigzag_fpocket`.
   - *Remediation:* Reclassified `fpocket` (`HEADER 0`) into Pure `Traditional ML` (`uses_external_ml = True`, `training_source = "LeGuilloux2009_PLS_LigandPockets"` with mandatory `ml-leakage-audit`) and introduced pure zero-ML **`fpocket_volume`** (unsupervised Voronoi alpha-sphere pocket volume) as the Track B pure-classical geometric anchor.

2. **`CF-02` (CRITICAL) — `COVIBPaperFaithfulSolver` Unconverged OpenMM Lanczos HVP & Hybrid Contamination:**
   - *Initial Assumption (`v3.1`):* The OpenMM Lanczos HVP + ZIG-ZAG + FPocket `HEADER 0` wrapper faithfully reproduced `Szalai et al. (2026)` random-COVIB as a pure-classical baseline.
   - *Falsification Evidence:* Independent numerical audit uncovered unconverged OpenMM minimization (`max_force = 222.65 kJ/mol/nm` on `1BTL`), negative Ritz eigenvalue (`-28.5`), unconverged unpreconditioned Lanczos (`194%–4,585%` relative residual error), an invented `0.4 * open_freq + 0.6 * mean_gain` score, cache bypass of `--verify-invariance`, and `CF-01` PLS contamination (while full-text reading confirmed `Szalai et al. 2026` is a bioRxiv preprint using AmberTools25 LMOD + PyRosetta `FastRelax` + commercial `Atlas`/FTMap).
   - *Remediation:* Quarantined `COVIBPaperFaithfulSolver` out of the active pure-classical registry (`taxonomy_group = "cross_paradigm"` / deprecated).

3. **`F-RT-01` (CRITICAL) — `compare.py` Omitted Holm–Bonferroni Correction Across Multiple Candidates:**
   - *Initial Assumption (`v3.1`, `NR-004`):* `evalpipe compare` applied Holm–Bonferroni multiplicity correction across candidate solvers, leaving `deepallo` (`p = 0.0046`) as `SUPERIOR` against `fpocket` on Full `tier1_dev`.
   - *Falsification Evidence:* Code inspection of `src/evalpipe/compare.py` (including `_cluster_collapsed_paired_comparison`) proved `p_holm` was not computed across the `m = 11` candidate family; applying true Holm–Bonferroni multiplicity adjustment flips `deepallo`'s sole `SUPERIOR` verdict from `p = 0.0046` to **`p_Holm = 0.0506 > 0.05` (`NOT_SUPERIOR`)**. Additional harness audits exposed `CF-03` (`canonicalize_se3_structure` `32.52–51.95 Å` drift under $C_4$ PCA eigenvalue degeneracy), `F-RT-06` (monotone non-invariance of pocket projection), `F-RT-11` (`status="failed"` `0.0` vs all-zero `+pi_p` PR-AUC loophole), and `F-RT-12` (homodimer Chain-A lexicographical tie bias).
   - *Remediation:* Fixed all `12` verified CRITICAL/HIGH fairness findings in `evalpipe v3.2` (`HARNESS_VERSION = 0.3.0`), including two-pass Holm–Bonferroni, Van der Waerden probit projection, degenerate constant-score failure penalty, uniform `900.0 s` timeout, and canonical Gram-Schmidt fallback for degenerate PCA frames.

4. **Dataset `v0.2.1` Pruning Debt (`27 / 42` Pruned) & Falsification of the `N >= 150` (`60` Cryptic) SOP Ceiling:**
   - *Initial Assumption (`benchmark_design_sop.md`):* `v0.2.1` (`42` primary targets) was structurally clean and expandable to `N >= 150` superfamily-unique pairs (`>= 60` cryptic) across a 3-way split (`Tier 1 Dev` / `Tier 2A OBF Checkpoint` / `Tier 2B Holdout`).
   - *Falsification Evidence:* Zero-solver-peeking structural auditing under strict 8-Gate purity (`G-E1`–`G-E8`) pruned **`27 / 42`** primary targets (catching a `5/19` FBPase cluster in `tier1_dev`, a 4th flanking missing-loop violation `3IDH_3VEY_0H5`, and `5C90` `MPD` cosolvent contacting `53.7%` of allosteric residues). Live multi-database funnel analysis (`ASD2023` `699` UniProts + `AlloBench` + `CASBench` + `BioLiP2` + `RCSB`) proved the realistic pristine superfamily-unique ceiling is **`N = 61–120`** (point estimate `~90`, `~28` cryptic), making `N >= 150` (`60` cryptic) and an OBF `tier2a` interim split (`n_cry = 4–8`, `alpha_1 = 0.005166`, Wilcoxon mathematically infeasible) unviable.
   - *Remediation:* Consolidated into the **`v1.0` 2-way Primary Split (`Tier 1 Dev` / `Tier 2 Sealed Holdout`, $N_{\text{eff}} = N$) + `Tier 3 Official Challenge (7)` + `Aux Rigid Negatives (15)`**, lifting statistical power to `~90.7%` at $d = 0.5$ (`alpha = 0.05`) and restoring feasible cryptic Wilcoxon testing.

### Scientific Lesson Retained
Even a previously "certified" benchmark and harness can harbor hidden supervised weights inside legacy geometric tools (`FPocket HEADER 0` PLS), silent numerical non-convergence in custom physics ports (`COVIB`), unapplied multiplicity corrections (`compare.py`), and unachievable dataset size targets. Strict 4-group taxonomy isolation, independent numerical convergence checks, and live empirical database funnels are mandatory before locking a `v1.0` benchmark suite.

---

## Entry `NR-006` — `H-01`–`H-21` Harness Audit, `v1.0 -> v1.1` Dataset Pruning, `STRESS` D3 Disqualification, `APOP` Upstream Forensics & Wave C 52-Solver Falsifications

- **Stage / Gate:** Cross-Cutting Adversarial Audit & 4-Paradigm Hybrid Expansion (`v3.2 -> v3.3` / `evalpipe 0.3.0 -> 0.4.0` / `v1.0 -> v1.1`)
- **Scope:** Four-stream independent adversarial audit of `src/evalpipe/`, `scripts/build_manifests.py`, `v1.0` `tier1_dev` (`n = 25`) & `aux_rigid_negatives` (`n = 14`), 42 peer-reviewed Hybrid papers + 19 upstream repos, and full Wave C certification across **52 active `v1.1` solvers** (`26` Pure Classical + `2` Sanity Controls, `3` Traditional ML, `13` Deep Learning, `8` Hybrid; `0` access to holdout IDs).
- **Provenance:** Compact Verified Results `experiments/results/*_tier1_{summary,comparisons,ablations}.json`, `experiments/results/rigid_negatives_calibration.json` (`HARNESS_VERSION = 0.4.0`, `Protocol v3.3`, `tier1_dev` `v1.1` SHA-256 `fece854ad59b540ea510d1b5e57247c2450aa8b283fc75705029ec5bc23eeba2`).

### Falsified Assumptions & Forensic Post-Mortems

1. **Harness Fairness Audit (`H-01`–`H-21`: `5 CRITICAL / 10 HIGH / 6 MEDIUM`, Remediated in `evalpipe 0.4.0`):**
   - **`H-01` (CRITICAL) — Silent `R3` Misclassification of `_asm1.cif` Assemblies:** All `5/25` (`20%`) `v1.0` `_asm1.cif` biological assemblies (`1A8I`, `1U7C`, `5J71`, `8JXS`, `9FJF`; `7.31–8.15` heavy atoms/residue) preserved `_exptl.method` but stripped `_refine` / `_em_3d_reconstruction` resolution headers, causing `resolution_A = None -> ResolutionTier.R3`. This silently zeroed `rSASA`, stripped heavy-atom edges, imposed an artificial **`-20%` denominator penalty across 18 all-atom solvers**, and wiped out `18%–29%` of Zero-Leakage clean subsets. *Fix:* Propagated manifest `fallback_resolution_A` across all `load_and_clean_structure` call sites and capped headerless all-atom structures (`sidechain_heavy_fraction >= 0.50`) at `R2`.
   - **`H-02` (CRITICAL) — `aux_rigid_negatives` Length Confounder & Empty-Seed Artifact:** Because `v1.0` `tier1_dev` (median `584 aa`, `52%` oligomeric) was `4.39×` longer than `aux_rigid_negatives` (median `133 aa`, `0%` oligomeric), pure protein length `N_res` achieved **`SepAUROC = 0.9800`**, giving `RandomNoiseSolver` a fraudulent **`0.9371` (`seed = 42`, `0.8697 ± 0.0469` over 10 seeds)**. Simultaneously, passing `orthosteric_residues = []` into seeded solvers yielded fraudulent `1.0000` (`allopred`, `sbsmma`, `ohm`, `bond_to_bond_*`) or `0.0000` (`encom_nrgten`, `bio3d_nma_cna`). *Fix:* Implemented native `evalpipe specificity` using Within-Protein Spatial Null-Z ($Z_{\text{spatial}}$, dropping `RandomNoiseSolver` from **`0.9371 -> 0.4114`**, `FAR = 57.1%`) + `log(N_surf)` residualized SepAUROC, rebuilt `v1.1` `aux_rigid_negatives` with `50%` oligomers (median `353 aa`), and quarantined seeded solvers as `N/A (seed_required)` alongside a deterministic 12-residue BFS pseudo-seed diagnostic.
   - **`H-18` (CRITICAL) — Multi-Ligand `DCC` Oligomer-Center Collapse:** Stacking symmetric ligand copies into one coordinate array averaged their coordinates into the empty oligomer center (`1PVD_2VK8_2OP` oracle earned `dca_min = 1.89 Å [hit=True]` yet **`dcc_min = 25.97 Å [hit=False]`**). *Fix:* Grouped holo ligands per `(chain, resseq, comp)` instance with per-subunit Kabsch alignment and `min_{site, instance} ||c_site - c_lig||`.
   - **`H-03`, `H-04` (CRITICAL) & `H-05`–`H-21` (HIGH/MEDIUM):** Fixed `22/47` solver classes hardcoding `< 900 s` internal timeouts (`H-03`), `F-RT-11` distal-only variance gate blocking ortho-only `PR-AUC = 0.0724 > pi_p = 0.0559` exploits (`H-04`), `n_failed` omitting timeouts/degenerate runs (`H-05`), `projection.py` `score_cohesion_sigma = 1.4` reconciliation + `is_sparse_floor` cliff + persistent `F-RT-12` chain-interleaving (`H-06`), pre-registered `m_paradigm` + `m_global = 50` Holm correction (`H-07`), `L1_HOMOLOG` Strict-L0 + `post-2010` temporal proxy (`H-08`), `len(ts) >= 3` site matching (`H-09`), secondary-site masking (`H-10`), symmetrical `hybrid` 4th-paradigm promotion (`H-11`), `dca`/`dcc`/`by_archetype`/`by_resolution_tier` aggregation (`H-12`), `ca_dist <= 4.5 Å` backbone guard (`H-13`), `opposite_sign_cancellation < -0.03` dead-code fix (`H-19`), Control 2A nearest-ortho distance & per-site BFS patches (`H-20`), and clearing `cif_path` on synthetic SE(3)/R3 structures (`H-21`).

2. **`v1.0 -> v1.1` Dataset Pruning (`14/25` `tier1_dev`, `7/14` `aux_rigid_negatives`) & 7 `build_manifests.py` Bugs:**
   - Zero-solver-peeking forensic auditing of `v1.0` `tier1_dev` (`n = 25`) proved **`14 / 25` (`56.0%`)** failed strict `G-E1`–`G-E5` purity: active-site inversions (`2E88_6FHK_ADP` catalytic ATPase `ADP` vs tungstate `TEW`; `9FJF_5LVX_79B` catalytic `Glu235`/`Glu340`), exogenous chaperones (`8JXS` `75.6%` Fab/Nb/MBP; `9FJF` `56.7%` LIMP-2/Nb), stripped 66-bp DNA/RNA at `3.162 Å` (`9MN8`), broken assemblies (`7DY4` 4 $\beta$-chains lacking $\alpha$-chains; `8OOG` monomer destroying 50% of MAT2A dimer pocket; `9V20` 50-aa filament fragments), `_asm1.cif`-hidden missing loops (`5J71` `1.322 Å`/`2.803 Å`, `9FJF` `3.194 Å`), fluorescent cardiolipin `C9V` (`1U7C`, `MW 1,551.7 Da`), non-allosteric serum albumin (`8Q3F`), covalent non-apo (`6BL1`), unvalidated fragment (`5NID`), and homo-oligomer symmetry under-annotation (`3ZZF`, `5OEY`).
   - Auditing `v1.0` `aux_rigid_negatives` (`n = 14`) pruned **`7 / 14`**, exposing a critical biological false negative: **`RIGID_6I7U_P01009` (Alpha-1-antitrypsin)** is a clinically validated conformational-switching **serpin with a cryptic allosteric pocket (GSK716 / Trp194-s4A)**, alongside cosolvent/promiscuous binders (`3KS3` `732` BioLiP + `GOL`, `5AVD` `44` BioLiP + `SO4`, `2C4B` `7` cosolvents mislabeled SNase) and `< 100 aa` mini-domains (`4NY6`, `1YU5`, `2YXF`).
   - Exposed and fixed **7 systemic bugs in `scripts/build_manifests.py`**: `:459` skipping `SOLVENT_AND_BUFFERS` in `G-E2`, `_asm1.cif` stripping `_pdbx_unobs_or_zero_occ_residues` in `G-E3`, `min(len(apo), len(holo))` symmetry under-annotation, pooled multi-chain centroid collapse, chaperone/nucleic-acid blindness, unvalidated orthosteric HETATM provenance, and incomplete lipid blocklist + single-linkage percolation (upgraded to Weighted MIS + `<= 2,200 aa` assembly cap).
   - Locked `v1.1` restores full statistical power: **`50` primary superfamily-unique targets (`25` `tier1_dev` [`11` cryptic] + `25` `tier2_holdout` [`10` cryptic]; pooled `MDE = 0.404`, `93.4%` power at $d = 0.5$)**, `7` `tier3_challenge`, and `14` size-matched `aux_rigid_negatives` (`50.0%` oligomeric, median `353 aa`; `0 / 1,773` cross-tier violations, `max_seq_id = 0.2541`, `max_tm = 0.4930`).

3. **`STRESS` (`binding_leverage_stress`) Policy D3 Disqualification:**
   - Line-by-line audit against official `.tools/repos/stress/surface_residue/` and `PMC4883016` proved our prior Python rewrite in `conformational_modes.py` (Cα-only uniform 15 Å spring ANM) diverged fundamentally from official heavy-atom MC probe docking (`bindingSites.c:240`) + MMTK Hinsen exponential `CalphaForceField(2.5)`. Simultaneously, the official upstream binary `.tools/repos/stress/surface_residue/code_pack/bindingSites` is a **2016 32-bit Intel 80386 Linux ELF** coupled to **Python 2 + deprecated `MMTK`**, making author-faithful execution unviable on modern x86_64/ARM64 environments. Permanently disqualified from the active benchmark (`HYBRID_ACTIVE_SOLVERS` excludes `binding_leverage_stress`).

4. **`APOP` Upstream Implementation Defects (`Ambuj-UF/APOP/src/allostery.py:170,197,219-227`):**
   - Forensic inspection of official `Ambuj-UF/APOP` confirmed strict zero-ML purity (only FPocket `val[7]` LHD + GNM $\gamma = 10$), but uncovered three upstream source defects: (i) unguarded `numpy.std(...)` division at `L170,197` producing `NaN` on 1-pocket targets (safely guarded at wrapper boundary), (ii) perturbed mode slicing `[1:10]` (9 modes) at `L219,227` contradicting the paper's stated 15 modes (`PMC10185404` §2.2.2), and (iii) resetting `rem_mode = None` before `eigen_vectors2.pop(rem_mode)` at `L220-225`, causing a silently swallowed `TypeError` that breaks injective mode pairing. Wrapped verbatim with full disclosure; notably still achieved **`PR-AUC = 0.1550`** (#1 zero-ML solver overall).

5. **Wave C Full 52-Solver Empirical Falsifications (`v1.1` `tier1_dev`, `n = 25`):**
   - **Zero Statistically `SUPERIOR` Winner (`0 / 50`) Across All 4 Paradigms:** Under `evalpipe 0.4.0` with pre-registered `m_paradigm` and `m_global = 50` Holm–Bonferroni correction, not a single Classical, Traditional ML, Deep Learning, or Hybrid solver passes `SUPERIOR` against Track B Pure Classical #1 (`pykvfinder = 0.1260`), `fpocket_volume` (`0.1089`), or `p2rank` (`0.1345`).
   - **`deepallo` Extreme ASD2023 Memorization (`+0.2217` Inflation):** Leads raw Full `tier1_dev` (`0.2013`), yet collapses from **`0.3165`** (`12` leaked targets) to **`0.0948`** (`13/25` `L2/L3`-clean) and **`0.0957`** (`6/25` `Strict-L0`), falling below zero-ML `pykvfinder` on shared Zero-Leakage (`Δ = -0.0372`).
   - **`allopred` (`H-CM`) Uniform-900s Scaling Wall:** Timed out on **`9 / 25` (`36.0%`)** `v1.1` assemblies (`16/25` ok, `PR-AUC = 0.0554`, `Top-5 = 8.0%`).
   - **`bio3d_nma_cna` (`H-CC`) Localization Failure:** Achieved **`0.0%` Top-5 hit rate**, `PR-AUC = 0.0254`, `AUROC = 0.3560`, `4/25` timeouts (`21/25` ok).
   - **`vn_egnn` (`deep_learning`) Degenerate Output Collapse:** Failed `F-RT-11` degenerate-score gate on **`9 / 25` (`36.0%`)** targets (`16/25` ok, `PR-AUC = 0.0257`, `Top-5 = 0.0%`).
   - **Catastrophic `Tier R3` Collapse of All-Atom Solvers:** Under synthetic `R1 -> R3` Cα-only degradation, **`100.0%` (`0.0000`) failure** occurs across all 6 all-atom classical solvers, all 3 Traditional ML solvers, 7/13 DL solvers (`grasp`, `unisite_3d`, `af2bind`, `puresnet_v1`, `kalasanty`, `pocketminer`, `pesto`), and 7/8 Hybrid solvers (`deepallo`, `apop`, `deeppocket`, `mef_allosite`, `essa_fpocket`, `ifsite`, `allopred`).

### Disposition & Next Action
- **Action Taken:** Locked `evalpipe 0.4.0` (`Protocol v3.3`) and `v1.1` 4-tier suite (`4/4` SHA-256 verified), promoted `hybrid` to formal 4th paradigm across all four subtypes (`H-CC`/`H-CM`/`H-CD`/`H-MD`; modules `classical_hybrid.py` & `learned_hybrid.py`), disqualified `STRESS` under Policy D3, and certified all **52 active `v1.1` baselines** across [classical_physics.md](benchmarks/classical_physics.md), [traditional_ml.md](benchmarks/traditional_ml.md), [deep_learning.md](benchmarks/deep_learning.md), and [hybrid_methods.md](benchmarks/hybrid_methods.md).
- **Disclosure Note:** Fixing `H-01`–`H-21` and pruning `14/25` `v1.0` `tier1_dev` + `7/14` `aux_rigid_negatives` eliminated `-20%` all-atom `_asm1.cif` distortion, `0.9371` length-confounded noise specificity, and `25.97 Å` multi-ligand DCC collapse; on clean `v1.1`, `0/50` solvers pass `SUPERIOR` vs `pykvfinder`, `deepallo` shows `+0.2217` ASD memorization inflation, and all-atom leaders fail `100%` on Cα-only `Tier R3`.

---

## Entry `NR-007` — Stage A 5-Agent Adversarial Audit, Option C Retirements (`bio3d_nma_cna`, `encom_nrgten`), `v1.1 -> v1.2` Root-Cause Repairs & `evalpipe 0.5.0` First-Principles Hardening

- **Stage / Gate:** Cross-Cutting First-Principles Adversarial Audit & Release Hardening (`v3.3 -> v3.4` / `evalpipe 0.4.0 -> 0.5.0` / `v1.1 -> v1.2` / `v0.6.0`)
- **Scope:** Five-agent independent adversarial audit (thresholds & sensitivity across 94 hardcoded parameters, harness workflow & timeout forensics, line-by-line method fidelity across all 52 `v1.1` solvers, biological dataset & statistical power forensics, and an independent hostile devil's advocate cross-examination) followed by Wave 1–3 root-cause remediation and full 50-solver re-certification (`0` holdout IDs accessed or exposed).
- **Provenance:** Locked `v1.2` manifests (`tier1_dev` SHA-256 `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c`, `aux_rigid_negatives` SHA-256 `735dfc7975b3309a9c56b3ad9f3c5cf0ee29620e9d73a061b458ff2ed8d63306`) | Compact Verified Results `experiments/results/*_tier1_{summary,comparisons,ablations}.json`, `experiments/results/rigid_negatives_calibration.json` (`HARNESS_VERSION = 0.5.0`, `Protocol v3.4`).

### Falsified Assumptions & Forensic Post-Mortems

1. **Five Brand-New End-to-End Statistical & Geometric Blind Spots + 8 Spec-vs-Code Drifts (Remediated in `evalpipe 0.5.0` / `Protocol v3.4`):**
   - **Two-Sided Holm Step-Down Gaming Vulnerability (`compare.py`):** Feeding `p_two_sided` into step-down Holm allowed significantly *inferior* solvers (`ΔPR-AUC < 0`, tiny `p_two_sided`) to consume the top Holm multipliers (`m, m-1, ...`), shrinking the penalty on positive candidates (observed live: `5` inferior solvers reduced `apop`'s global multiplier from `50` to `45`). *Fix:* Switched step-down Holm to **one-sided superiority p-values (`p_one_sided_greater`, clamped to `1.0` whenever `mean_diff <= 0` or `median_diff <= 0`)**.
   - **Reverse-Incentive Centered-OLS Paradox & Undocumented Double-Holm AUROC Gate (`stats.py`):** `prevalence_covariate_ols_check` rewarded strong prevalence confounding (`R^2 -> 0.80` shrank residual SE) while penalizing skewed unconfounded vectors (`apop vs fpocket_volume`: `R^2 = 0.0143`, `skew = +3.065`, parametric OLS `p = 0.0891` FAIL despite nonparametric BCa LCL `+0.0134 > 0` and Wilcoxon `p = 0.0142`). Simultaneously, `stats.py` enforced an undocumented second Holm superiority gate on AUROC contradicting `evaluation_protocol.md`'s directional `ΔAUROC >= 0` non-regression rule. *Fix:* Replaced centered OLS with **`prevalence_neutrality_nonparametric_check`** (Spearman `rho` vs `log(pi_p)` & `log(N_dist)`, median-split `low_prevalence_mean_diff >= -0.03`, 4,000-resample 95% BCa LCL `> 0`) and aligned AUROC co-gate to directional non-regression (`mean_diff >= 0.0`, BCa LCL `>= -0.02`, no stratum cancellation).
   - **Hard `900 s` `SIGALRM` Bias Against $O(N^3)$ Physics (`runner.py`):** Accounted for `21 / 22` Wave C timeouts, leaked child process trees, and logged `runtime_sec = 0.0` on failures. *Fix:* Stdlib **CPU-Progress Liveness Watchdog** (`300 s` stall / `7,200 s` ceiling / `5 s` poll, race-free `os.wait4` helper accounting, `docker stats` CPU% liveness + `docker rm -f` teardown, `EVALPIPE_SOLVER_TIMEOUT_SEC` propagation, 4-state failure taxonomy `failed_stall` / `failed_compute_ceiling` / `failed_crash` / `failed_degenerate`, and true elapsed `runtime_sec`).
   - **Control 2A Homo-Oligomer $\sqrt{K}$ Variance Collapse (`controls.py`):** Drawing $K$ independent random BFS patches on symmetric $K$-mers artificially shrank `patch_null_sd` by $\sqrt{K}$ (up to `2.45×` on hexamers), inflating `patch_z_score` for SE(3)-invariant solvers. *Fix:* Implemented `single_patch_symmetry_preserving` 1-patch null draws.
   - **Projection Geometric Ceiling (`5/25` `v1.1` Ground-Truth Sites `> 24 Å`), Oligomer Top-5 Symmetry Slot Exhaustion & `Z_spatial` Length Confounding:** Five `v1.1` targets (`7BSK` `34.18 Å`, `8EMS` `32.93 Å`, `1XTT` `30.57 Å`, `3PFP` `30.20 Å`, `6FP0` `25.87 Å`) capped even a 100% Oracle at `JI = 0.53–0.89`, while symmetric solvers exhausted Top-5 slots on redundant homo-oligomer copies (`2.50–3.50 / 5` distinct pockets) and `Z_spatial` remained length-confounded (`+0.1465` inflation on `v1.1` `aux_rigid_negatives` med `267 aa`). *Fix:* Retained canonical `projection.py` while co-reporting `oracle_ceiling_max_ji`, `symmetry_collapsed_top5`, and `native_pocket_max_ji_top5`; promoted `size_residualized_sep_auroc` (`Z_spatial ~ 1 + log(N_surf)`) to co-primary; added `degrade_structure_to_r2` (`R1 -> R2` Cβ ablation), full 4-stage `secondary_mask` chaining, runtime `effective_ortho = []` stripping, external-submission `--unseeded` / `--require-invariance` parity, `SEED_REGIME_UNCOMPARABLE` verdict, and synced all 8 spec-vs-code drifts in `evaluation_protocol.md` (`v3.4`).

2. **`A-D3` Option C Strict-Purity Disqualifications (`bio3d_nma_cna` & `encom_nrgten`):**
   - **`bio3d_nma_cna` (`Bio3DNMACNASolver`):** Line-by-line audit of `elastic_networks.py` proved `net$communities`, `net$community.network`, and `net$community.cij` from `cna(..., cluster.method="btwn")` were **never read anywhere**; the wrapper burned up to `900 s` in $O(E^2 V)$ Girvan–Newman clustering and then emitted a **wrapper-invented** `rowMeans(pmax(exp(-dmat), |cij|))` shortest-path score rather than a published Bio3D CNA site predictor.
   - **`encom_nrgten` (`EnCoMNRGTENSolver`):** Upstream Frappier & Najmanovich (2014) / `nrgten` predicts mutational $\Delta\Delta S_{\text{vib}}$ and B-factors without any published per-residue allosteric site scorer; the wrapper invented `mean(|DCCM|)` (`v1.1` `AUROC = 0.3366`).
   - *Disposition:* Both wrapper-defined readout solvers were cleanly retired under Option C strict published-formula purity (`52 -> 50` active baselines; `48` non-control baselines -> `m_global = 48`), and both identifiers are permanently guarded in `scripts/repo_hygiene_check.py`.

3. **`v1.1 -> v1.2` Root-Cause Dataset Prunes, In-Place Repairs & `G-E1B..G-E5B` Encoding:**
   - Tightened zero-waiver gates (`G-E1B` live RCSB `chem_comp_meta` + detergent/guanidine/dual-site catalytic substrate ban + peer-reviewed DOI; `G-E2B` direct canonical UniProt sequence diff + `\bmutant\b` title ban + apo synthetic inhibitor ban; `G-E3B` strict soluble `TM == 0`; `G-E4B` holo/apo stoichiometry parity + `n_pdbs >= 3` + UniProt `SUBUNIT` check; `G-E5B` per-instance ligand site splitting + size-matched rigid panel) exposed **`15 / 25` `v1.1` `tier1_dev`** defects and **`9 / 14` `v1.1` `aux_rigid_negatives`** defects:
     - **Retired `11` `v1.1` `tier1_dev` systems:** `3UGJ_6JTA_GLN` (catalytic glutaminase substrate `GLN`), `4BUO_8FN0_SRW` (agonist peptide Chain C retained in apo + 7-TM GPCR), `9CBZ_7SQ6_AQV` (preprint + open-locked `Y404W` mutant + mis-mapped ortho + 7-TM; single-handedly drove `47.6%` of `v1.1` `apop`'s `ΔPR-AUC` over `fpocket_volume`), `7PHI_8QUD_WY0` & `9HWK_7XMD_JYR` (integral TM channels), `7FQI_5LU8_5KN` (unpublished + stoich mismatch), `7BSK_1PJ3_FUM` (`R67Q` loss-of-function allosteric mutant; all WT `P23368` tetramers exceed `2,200 aa`), `1FSF_2WU1_16G` (unpublished monomeric `2WU1`; biological hexamer `1FS5` has `3.551 Å < 6.0 Å` active-site contact failing zero-waiver `G-E1_DIST`), `6Q3W_6ZGY_QL5` (all 20 PDBs carry engineered `K252A/E253A` + apo inhibitors), and `3PFP_2YPO_PHE` & `6FP0_5Y66_7ZR` (synthetic orthosteric inhibitors `035`/`036` and `E0N` in apo structures).
     - **Repaired `4` iconic systems in place (`A1/A1` or `A2/A2` WT):** `4CPK -> 1VQQ_6Q9N_QLN` (WT MRSA PBP2a), `1C2P -> 1NB4_2DXS_JTP` (WT HCV NS5B `A1/A1`), `6S9I -> 4F91_5URJ_8LS` (WT monomeric Brr2), `8EMS_1L5R -> 8EMS_1EXV_700` (`A2/A2` Cryo-EM/X-ray PYGL with `G-E5B` site split `32.93 -> 25.94 Å`), plus `G-E5B` site splitting on retained `1XTT_1VST_GTP` (`1 -> 4` cognate sites, `30.57 -> 24.29 Å`).
     - **Replaced `11` retired slots with soluble WT peer-reviewed systems** (`7PZR`, `9FSK`, `3V55`, `4M5X`, `1B4A`, `1YGY`, `1NH7`, `5DTI`, `7PND`, `1E2X`, `7DE1`) and **upgraded `aux_rigid_negatives`** (pruning crystal-packing false dimer `RIGID_8EWX`, `RIGID_9KA5`, `RIGID_5EOP`, and defective `2BVV`/`2IDT`/`34FS`/`3T3K`/`7A7Z`/`9H2N`) to **`14/14` `seq_diffs == 0`, `n_pdbs >= 3`, `12/14` (`85.7%`) `Asm1` oligomers, median `776.0 aa`, max RMSD `0.4394 Å`**, while symmetrically upgrading `tier2_holdout` blindly to `25/25` (`0 / 1,773` cross-tier violations, `max_seq_id = 0.2727`, `max_tm_score = 0.4199`).

4. **Four Pure-Engineering Wrapper Rescues (`A-D2`) & Wave 3 (`v1.2`) Empirical Falsifications (`50 / 50` Solvers, `1,250 / 1,250` `ok`):**
   - **Verified Rescues:** `vn_egnn` raw `seg_logits` (`0.0257 [16/25] -> 0.1294 [25/25]`, **`5.1×` lift**); `allopred` Option A uncapping (`0.0554 [16/25] -> 0.1189 [25/25]`, **`2.15×` lift**, `0.000e+00` cross-host parity); `fpocket` negative-PLS sentinel (`25/25 ok`, `0.0792`, `AUROC 0.6141`); `frustratometer_awsem` `np.unique` chain map (`25/25 ok`, `0` degenerate collapses); `ifsite` native `np.nan` missing-N masking (`25/25 ok`, `#1` Specificity `Size-Resid = 0.8143`).
   - **Persistent Cross-Paradigm Falsifications on Clean `v1.2`:**
     - **`0 / 48 SUPERIOR` vs. Track B Pure Classical #1 (`pykvfinder` = `0.1468`):** Even with one-sided superiority Holm, directional AUROC non-regression, nonparametric prevalence neutrality, and `100%` solver completion (`0` failures), not a single Classical, Traditional ML, Deep Learning, or Hybrid solver beats zero-ML `pykvfinder` on Full, `L2/L3`-clean, or `Strict-L0` `tier1_dev`. Only **`af2bind`** clears within-paradigm `SUPERIOR` against #2 `fpocket_volume` (`p_Holm (m=13) = 0.0271`), while failing global multiplicity (`p_Holm_global (M=48) = 0.1002`) and `L2/L3`-clean (`p_Holm = 0.0916`).
     - **Severe Leakage Inflation Persists on `v1.2`:** `unisite_3d` collapses from `0.2921` (`17` leaked) to `0.1048` (`8/25` clean; **`+0.1872` inflation**) and `0.0620` (`2/25` `Strict-L0`); `deepallo` collapses from `0.3111` (`15` leaked) to `0.1262` (`10/25` clean; **`+0.1849` inflation**, trailing `pykvfinder` by `-0.0365`).
     - **Sidechain & `R3` Fragility Quantified (`R1 -> R2` & `R1 -> R3`):** Stripping sidechains beyond `Cβ` (`R1 -> R2`) severely degrades cavity-geometry and sidechain-GNN leaders (`grasp -0.1568`, `kalasanty -0.1053 [2/25 ok]`, `deepallo -0.0888`, `fpocket_drug_score -0.0867`, `pykvfinder -0.0854`, `deeppocket -0.0815`, `apop -0.0754`), and `R1 -> R3` causes `100%` failure across all 23 all-atom/FPocket solvers (`6` classical, `3` Traditional ML, `7` DL, `7` Hybrid).

### Disposition & Next Action
- **Action Taken:** Locked `evalpipe 0.5.0` (`Protocol v3.4`), `v1.2` 4-tier manifests (`4/4` SHA-256 verified), and `allostery v0.6.0` with **50 active published-formula baselines** (`1,250/1,250 ok`, `50/50 inv=True <= 6.28e-11`), retiring `bio3d_nma_cna` and `encom_nrgten` under Option C strict purity and refreshing all 4 living reports and 13 compact SSOT JSONs.
- **Disclosure Note:** Stage A's 5-agent adversarial audit eliminated 5 statistical/geometric blind spots, 8 spec-vs-code drifts, 2 wrapper-invented readouts, and `15/25` `tier1_dev` + `9/14` `aux_rigid_negatives` biological defects; on clean `v1.2` (`evalpipe 0.5.0`), `0/48` solvers beat zero-ML `pykvfinder`, `af2bind` is the sole within-paradigm `SUPERIOR` winner vs `fpocket_volume`, and `R1 -> R2` / `R1 -> R3` ablations expose a sharp sidechain-dependency gap motivating Stage 2–3 quantum & coarse-grained propagation.

---

## Template for Future Negative Results

Copy the block below for every falsified hypothesis, pruned operator, failed rollback attempt, or negative scaling finding:

```markdown
## Entry `NR-00X` — <Concise Title of Falsified Hypothesis / Failed Experiment>

- **Stage / Gate:** Stage `<2..6B>` — Gate `G<k>` (`attempt_count: 1 | 2`)
- **Hypothesis ID:** `H_<k>` (pre-registered hypothesis)
- **Solver / Module / Track:** `<solver_name>` (`<module>`, Track `A | B | C`)
- **Provenance:** Commit `<git-sha>` | `evalpipe 0.5.0` (`Protocol v3.4`) | Compact Summary `experiments/results/<paradigm>_tier1_summary.json`
- **Dataset Tier:** `v1.2` `tier1_dev` (`n=25`) | `tier2_holdout` (`n=25`) | `tier3_challenge` (`n=7`) | `aux_rigid_negatives` (`n=14`)

### Hypothesis Tested
<Exact falsifiable claim and pre-registered success threshold.>

### Quantitative Falsification Evidence
- **Primary Endpoints:** `PR-AUC`, `AUROC`, `max-JI@Top-5`, paired Wilcoxon `p_Holm`, rank-biserial `r_rb`, 95% BCa CI.
- **Strata Breakdown:** Preformed vs. Cryptic & Oligomeric vs. Monomeric performance (flag any opposite-sign cancellation).
- **Controls & Nulls:** Control 2A contiguous-patch null, Nulls `N1`–`N4`, $N \times N$ invariants / anti-proximity.

### Root Cause Diagnosis
<Physical, mathematical, representation, or hardware-noise mechanism explaining the failure.>

### Disposition & Next Action
- **Action Taken:** `Rollback to Stage <X>` | `Pruned Family` | `Honest Pivot (Axis B / Track B / Early-FTQC)`
- **Disclosure Note:** <Exact sentence to preserve in the final Challenge Methodological Report.>
```
