# ADR-0001: MECE 5-Paradigm Taxonomy & Orthogonal Quantum Realism Contract

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Allosteric site discovery spans fundamentally different methodological families: first-principles classical physics and cavity geometry, tabular traditional machine learning, end-to-end deep learning and protein foundation models, standalone quantum algorithms, and multi-mechanism composites. Earlier coarse groupings created three recurring scientific-neutrality failures:

1. **Paradigm Conflation:** Grouping lightweight descriptor-based ML models (e.g., linear/logistic pocket scorers and random forests) with deep geometric neural networks or language-model probes obscured where representational gains originated, while treating cross-paradigm composites as second-class or ad-hoc entries prevented symmetric evaluation of classical-learned and quantum-hybrid architectures.
2. **Representation & Seed Confounding:** Comparing fixed-graph propagation algorithms directly against end-to-end custom-graph or ML pipelines—or comparing orthosteric-seeded solvers against unseeded pocket scanners—confounds algorithmic gain with input representation and prior conditioning.
3. **Quantum-Realism Ambiguity:** Without an enforceable circuit-accounting contract, dense multi-qubit unitary wrappers (`>2`-qubit opaque gates) or uncounted classical-to-quantum state-preparation circuits could present classically diagonalized matrices as hardware-ready NISQ algorithms.

## Decision

`evalpipe 0.6.0` (`Protocol v3.5`) encodes a mutually exclusive, collectively exhaustive (MECE) 5-paradigm taxonomy, a 3-track parity system, and an orthogonal quantum-realism schema directly in Pydantic-validated `SolverMetadata` (`src/evalpipe/contract.py`) and paired comparison guards (`src/evalpipe/compare.py`):

### 1. MECE 5-Paradigm Taxonomy & 12-Subtype Hybrid Lattice

Every `AllostericSolver` declares a `taxonomy_group` strictly coupled to `paradigm`:

- `classical` (`paradigm="classical_physics"`): Single zero-ML physical, graph-theoretic, elastic-network, percolation, or unsupervised cavity-geometry mechanism (`uses_external_ml=False`, `hardware_tier="classical_cpu_gpu"`).
- `traditional_ml` (`paradigm="ml_dl"`): Single non-neural classical ML model (`uses_external_ml=True`, non-empty `training_source`).
- `deep_learning` (`paradigm="ml_dl"`): End-to-end neural architecture or neural probe on frozen foundation embeddings (`uses_external_ml=True`, non-empty `training_source`).
- `quantum` (`paradigm="quantum"`): Standalone quantum algorithm or quantum hardware/simulator pipeline (`quantum_execution_mode != None`, non-classical `hardware_tier`, validated `hardware_provenance`).
- `hybrid` (`paradigm="hybrid_prior"`): Formal composition of `>= 2` distinct mechanisms or paradigms, declaring an explicit `hybrid_subtype` from the complete 12-value lattice:
  - **2-way:** `H-CC`, `H-CM`, `H-CD`, `H-MD`, `H-CQ`, `H-MQ`, `H-DQ`
  - **3-way:** `H-CMD`, `H-CMQ`, `H-CDQ`, `H-MDQ`
  - **4-way:** `H-CMDQ`
- `sanity_control` (`paradigm="sanity_control"`): Built-in reference controls (`random_noise`, `naive_proximity`).

Bidirectional provenance invariants are enforced automatically: any solver in `traditional_ml`, `deep_learning`, or an `M`/`D`-bearing `hybrid_subtype` MUST declare `uses_external_ml=True` and a non-empty `training_source`, whereas `classical`, `sanity_control`, `H-CC`, and `H-CQ` strictly forbid `uses_external_ml=True`. Similarly, `quantum` and every `Q`-bearing `hybrid_subtype` MUST declare `quantum_execution_mode`, a non-classical `hardware_tier`, and valid `hardware_provenance`. Whenever `uses_orthosteric_seed=False`, the runner strips orthosteric keys at runtime (`effective_ortho = []`) and `compare_runs` refuses seeded-vs-unseeded superiority claims (`seed_mismatch_warning` / `SEED_REGIME_UNCOMPARABLE`).

### 2. Track A / B / C Representation Parity

- **Track A (Fixed-Graph Parity):** Requires `uses_custom_graph=False`, `consumes_canonical_graph=True`, and `uses_external_ml=False`. Isolates dynamical propagation on the exact canonical `GraphBundle`.
- **Track B (End-to-End Discovery):** Permits custom graphs, cavity geometry, ML/DL models, hybrids, or full-scale quantum formulations consuming the identical `CleanedStructure`.
- **Track C (Coarse-Graining, Finite-Shot & Hardware Realism):** Captures graph coarsening ($N \to K$), shot noise, and hardware constraints. In `evalpipe compare`, Track A vs. Track B remains strictly `cross_track_warning` (uncomparable), whereas Track C compares symmetrically against:
  - **Track A (`track_C_vs_A_coarsened_canonical`)** iff `uses_custom_graph=False`, `uses_external_ml=False`, `consumes_canonical_graph=True`, and matching `uses_orthosteric_seed`;
  - **Track B (`track_C_vs_B_hardware_constrained`)** under matching `uses_orthosteric_seed`.

### 3. Orthogonal Quantum Realism & Coarsening Axes

Quantum execution realism is decoupled from paradigm identity via three validated axes:

- **`QuantumExecutionMode` (8 values):** Deterministic reference backends (`statevector`, `density_matrix`, `tensor_network_qsim`, `subspace_reference_sim`) vs. stochastic hardware/noise backends (`noisy_simulator`, `qpu_hardware`, `annealer`, `optical_cim_semiclassical`).
- **`CoarseningRegime` (8 values):** `none`, `schur_kron`, `galerkin_isometry`, `domain_blocks`, `kmeans_control`, `radial_shell_control`, `random_partition_control`, `custom_coarse` (requiring `coarsening_k_blocks >= 2` whenever `coarsening_regime != "none"`).
- **`HardwareTier` (6 MECE values):**
  - `classical_cpu_gpu` (mandatory for all non-quantum solvers).
  - `5A_NISQ`: Gate-based NISQ ceiling—superconducting `n_2q_gates <= 400` and `depth_2q <= 120` (or trapped-ion `n_2q_gates <= 150` and `depth_2q <= 60`), plus `f_est >= 0.25` when reported.
  - `5A_Mid_NISQ`: Exceeds `5A_NISQ` ceilings with `n_2q_gates <= 2000` (MECE partition: circuits meeting all `5A_NISQ` bounds must declare `5A_NISQ`).
  - `5B_Early_FTQC`: `n_2q_gates > 2000` (or `subspace_reference_sim`); MUST separately report `data_loading_2q_gates` and `evolution_2q_gates` so state-preparation and block-encoding costs are never hidden inside Hamiltonian-evolution gate counts.
  - `analog_qpu` (requires `qpu_hardware` or `noisy_simulator`, `backend_name`/`backend`, and positive shot count) and `annealer_qpu` (requires `annealer` or `optical_cim_semiclassical`, `backend_name`/`backend`, and positive `num_reads`/`shots`).
- **Elementary Gate Accounting & Opaque-Unitary Ban:** All gate-based tiers (`5A_NISQ`, `5A_Mid_NISQ`, `5B_Early_FTQC`) require explicit `n_qubits`, `n_1q_gates`, `n_2q_gates`, `depth_2q`, and non-empty `gate_basis`. Opaque `>2`-qubit `UnitaryGate`/`QubitUnitary` wrappers (`opaque_multi_qubit_unitary=True`) and legacy compatibility bypass flags are rejected unconditionally by `SolverMetadata`.

## Consequences

- **Benefits:**
  - Enforces paradigm, ML-provenance, track, seed, and quantum-resource honesty at schema validation time before any benchmark run starts.
  - Supports symmetric head-to-head comparison across all 5 paradigms (including Stage 2+ `H-*Q` quantum-hybrids) and explicit `m_paradigm` + `m_global = 42` multiplicity accounting.
  - Exposes data-loading vs. evolution gate bottlenecks transparently for early fault-tolerant quantum algorithms (as demonstrated by `ctqw_rin_mohtashim`).
- **Trade-offs & Constraints:**
  - Contributors adding quantum or `H-*Q` solvers must implement explicit elementary 1q/2q transpilation accounting (e.g., in `{rz, sx, x, cx}`) rather than wrapping dense matrix exponentials as opaque gates.
  - Cross-track comparisons between Track A and Track B cannot claim statistical superiority; Track C solvers intending Track A parity must consume the canonical `GraphBundle` without external ML.

## References

- [src/evalpipe/contract.py](../../src/evalpipe/contract.py)
- [src/evalpipe/compare.py](../../src/evalpipe/compare.py)
- [src/allostery/registry.py](../../src/allostery/registry.py)
- [src/allostery/quantum/quantum_walks.py](../../src/allostery/quantum/quantum_walks.py)
- [docs/protocol/evaluation_protocol.md](../protocol/evaluation_protocol.md)
- [experiments/README.md](../../experiments/README.md)
