# ADR-0003: Distance-Stratified Axis 3 Validation & Two-Stage Quantum Invariance

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Validating both 1D per-residue allosteric scores and optional $N \times N$ residue–residue coupling matrices (`connectivity_matrix`) across classical, ML/DL, and quantum solvers exposed two structural failure modes in earlier evaluation harnesses:

1. **Invariance Blind Spots & Finite-Shot Hardware Lockout:** Checking SE(3) + residue-permutation invariance solely on `residue_scores` allowed permutation-broken `connectivity_matrix` outputs to pass undetected. Conversely, applying a flat `<= 1e-6` output tolerance to raw measurement outcomes rejects every genuine noisy quantum simulator, gate-based QPU, analog QPU, or quantum annealer whose finite-shot statistical fluctuation scales as $O(S^{-1/2}) \approx 10^{-2}$–$10^{-3}$.
2. **Proximity Artifacts Masquerading as Long-Range Allosteric Coupling:** In $N \times N$ coupling matrices, purely geometric distance-decay kernels $C_{ij} = f(d_{ij})$ (such as $1/d_{ij}$, smooth radial shells, non-monotone distance waves, or spike-perturbed distance functions) can produce spurious positive orthosteric–allosteric contrast whenever background pairs are pooled across unweighted unions or wide fixed distance bands (e.g., `[8, 12)`, `[12, 20)`, `>= 20 Å`) with mismatched distance densities, or when anti-proximity checks rely solely on monotone Spearman correlation. In parallel, naive current-flow betweenness (CFB) implementations suffer float64 cancellation across multi-scale conductance spectra and can misreport unannotated or zero matrices.

## Decision

`evalpipe 0.6.0` (`Protocol v3.5`) pairs **Two-Stage Factorized Quantum Invariance** (`src/evalpipe/invariance.py`) with a **5-Axis $N \times N$ Connectivity Validation Suite** featuring per-pair distance-stratified nonparametric-residualized Axis 3 validation, outlier-robust Rice (1984) $R^2$ anti-proximity checks, and exact multi-scale Kirchhoff subset CFB (`src/evalpipe/connectivity.py`):

### 1. Dual-Mode & Two-Stage Factorized Invariance (`residue_scores` + `connectivity_matrix`)

All invariance checks use deterministic QR-sampled proper SO(3) rotations (`det(R) = +1`), 3D translations, and random residue permutations (`make_se3_permuted_bundle`)—applied identically in live evaluation (`runner.py`) and offline probe verification (`exporter.py`, rejecting self-attested honor-system flags):

- **`strict_deterministic` (mandatory for all classical, ML/DL, non-stochastic hybrid, and deterministic quantum simulator solvers):** Simultaneously verifies BOTH per-residue scores (`max|s_xf[inv_perm] - s_orig| <= 1e-6`) AND full $N \times N$ matrix covariance (`max|C_xf[inv_perm, inv_perm] - C_orig| <= 1e-6`, plus matrix presence parity).
- **`hardware_two_stage` (strictly restricted to `STOCHASTIC_QUANTUM_MODES`: `noisy_simulator`, `qpu_hardware`, `annealer`, `optical_cim_semiclassical`, with declared `backend_name`/`backend` and `shots >= 1000`):**
  - **Stage 1 — Exact Pre-Measurement Operator/Circuit Invariance (`<= 1e-6`):** Solvers implement `QuantumPreMeasurementAuditable.build_premeasurement_artifact(...)` returning a deterministic `PreMeasurementArtifact` (`hamiltonian_matrix`, `qubo_ising_model`, `compiled_circuit_spec`, or `ideal_expectation`). `verify_premeasurement_artifact_invariance` verifies exact invariance (`<= 1e-6`) under canonical `unit_keys` and `logical_to_unit_map` alignment before measurement—remaining classically tractable at arbitrary qubit counts.
  - **Stage 2 — Scale-General, Block-Deduplicated Hardware Repeatability:** `verify_stage2_hardware_invariance` compares $R = 3$ same-frame repeats against $Q \ge 1$ (default `2`) SE(3)+permuted hardware runs, verifying:
    - Intra-block lifting tie exactness (`<= 1e-6` relative dispersion when `block_assignments` are supplied),
    - Same-frame noise-to-signal ceiling (`NSR_rep <= 0.25`),
    - Satterthwaite effective-df global RMS $F$-ratio ($\alpha_F = 0.002$) and Smyth (2004) Empirical-Bayes moderated max-$t$ outlier gate ($\alpha_t = 0.002$, prior $d_0 = 4.0$),
    - Spearman rank stability (`min_xf_rho >= min_rep_rho - 0.05`), and
    - Scale-safe diagonal + off-diagonal `connectivity_matrix` repeatability (`rep_rms_rel_frob <= 0.15`, transformed Frobenius bound, and Mantel Spearman stability).

### 2. Distance-Stratified & Nonparametric-Residualized Axis 3 Validation, Rice $R^2$ & Exact Kirchhoff CFB

Whenever a solver emits a `connectivity_matrix`, `validate_connectivity_matrix` runs Axes 1–2 unconditionally (`< 5 ms`: off-diagonal reciprocity $\eta_{\text{sym}} \le 10^{-6}$ deterministic or $\le 0.05$ stochastic; double-centered spectral diversity `pr_sigma_centered` and closed-form $O(N^2)$ rank-1 / additive+rank-1 / star degeneracy rejection `rank1_degenerate == False`) and Axes 3–4 on non-blind `--mode full` runs:

- **Axis 3 Fit Domain & Oligomer Hygiene:** Fits distance baselines strictly over `d_ij > 8.0 Å` (`min_dist_detrend_A`) and `|seq_i - seq_j| > 10` (`min_seq_sep`, cross-chain `>= 10000`), spanning intermediate (`[8, 12) Å`), mid-range (`[12, 20) Å`), and distal (`>= 20 Å`) pair distances while excluding `secondary_mask` and restricting symmetric homo-oligomers to intra-subunit pairs (`restrict_same_chain`) so cross-subunit symmetry does not distort distance curves.
- **Dual Distance-Residualization:** Computes residuals against BOTH exact tie-collapsed count-weighted monotone PAVA decay (`_fit_monotone_decay`) AND a strictly permutation-, scale-, and tie-boundary-invariant local $k$-nearest-distance nonparametric curve (`_fit_nonparam_local_distance_curve`, $k_{\text{half}} = \min(25, \max(5, m // 200))$).
- **Exact Per-Pair Distance-Stratified Van Elteren Test (`_eval_stratified_axis3`):** Instead of pooling background pairs across unweighted set unions or coarse fixed bins (`[8, 12)`, `[12, 20)`, `>= 20 Å`) where uneven distance density inside a bin can leak residual proximity bias, every individual long-range orthosteric–allosteric pair `(a, x)` with `d_ax > 12.0 Å` (`min_long_range_A`) is tested strictly against its own `±2.0 Å` (`dist_match_tol_A`) distance-matched background stratum $B(a, x)$ (with same-subunit orthosteric fallback only on extreme geometries). Stratum Mann–Whitney statistics are combined via exact tie-corrected Van Elteren variance on both PAVA and nonparametric residuals, requiring the conservative envelope `cliffs_delta = min(cd_pava, cd_np) >= 0.25` and `mwu_p = max(p_pava, p_np) < 0.05`.
- **Dual Anti-Proximity Gate with Outlier-Robust Rice (1984) $R^2$:** Requires BOTH monotone Spearman $|\rho(C_{ij}, -d_{ij})| < 0.85$ AND nonparametric `r2_dist_nonparam = max(r2_raw, r2_rank, r2_winsor) < 0.85` (`_compute_nonparam_distance_r2`), pooling raw centered, tie-averaged rank, and multi-quantile winsorized Rice adjacent-difference variance estimators (`q in (0.01, 0.02)` for `50 <= m < 1000`; `q in (0.001, 0.01, 0.05, 0.10)` for `m >= 1000`). Any piecewise-smooth pure scalar distance function $f(d_{ij})$—monotone, non-monotone, or spike-comb perturbed—is caught by Rice $R^2$, while sub-grid Nyquist-aliased oscillations are independently defeated by the distance-stratified nonparametric-residualized Van Elteren test.
- **Axis 4 Exact Kirchhoff Subset CFB & Axis 5 Fidelity:** `_compute_subset_current_flow_betweenness` solves strictly non-negative subset CFB on contact-graph conductance `|C_sym| / scale + 1e-12` using biconnected-component (block-cut tree) decomposition, recursive stiff-supernode contraction (`>= 1e12` span with `>= 1e8` gap), log-equilibrated sparse LU (`M = D^{-1/2} L_red D^{-1/2}`, accurate across `360+` orders of magnitude), and automatic Reverse Cuthill–McKee sparse `decimal.Decimal` SPD fallback whenever float64 KCL error exceeds `1e-7 * max_rhs` (or `k_nodes <= 64` with `ln_span > 25.0`). Paired with Yen's top-10 shortest paths, relay-hub validation requires `relay_auroc >= 0.65` or top-15% hypergeometric `p < 0.05` (returning `passed=None` when unannotated and explicitly failing zero matrices when hubs exist). Axis 5 (`evalpipe compare-connectivity`) verifies coarsening ($\rho \ge 0.75$) and noise ($\text{err}_{\text{norm}} \le 0.15, \rho \ge 0.85, \eta_{\text{sym}} \le 0.05$) fidelity on saved `.npz` matrices.

## Consequences

- **Benefits:**
  - Enables rigorous, non-spoofable invariance verification for both deterministic algorithms and real finite-shot quantum hardware/noisy simulators without relaxing the `<= 1e-6` contract for deterministic solvers.
  - Prevents $1/d$ proximity kernels, non-monotone distance waves, rank-1 outer products, and diagonal-padded matrices from claiming long-range allosteric coupling.
  - Guarantees numerically exact, finite, permutation-invariant CFB pathway analysis even on extreme multi-scale conductance graphs.
- **Trade-offs & Constraints:**
  - Stochastic quantum solvers declaring `hardware_two_stage` must implement `QuantumPreMeasurementAuditable` and budget $R + Q = 5$ hardware/simulator evaluations per invariance probe target at `shots >= 1000`.
  - Axis 4 relay-hub scoring activates only on targets carrying curated `relay_hub_residues` annotations (e.g., `aux_kinase_allostery`).

## References

- [src/evalpipe/invariance.py](../../src/evalpipe/invariance.py)
- [src/evalpipe/connectivity.py](../../src/evalpipe/connectivity.py)
- [src/evalpipe/contract.py](../../src/evalpipe/contract.py)
- [src/evalpipe/exporter.py](../../src/evalpipe/exporter.py)
- [docs/protocol/evaluation_protocol.md](../protocol/evaluation_protocol.md)
