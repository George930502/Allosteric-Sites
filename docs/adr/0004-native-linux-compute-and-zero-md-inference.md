# ADR-0004: Native Linux Compute & Zero-MD Inference Standard

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Benchmarking classical physics, traditional ML, deep-learning, hybrid, and quantum allosteric scanners on a reproducible, apples-to-apples footing encounters three operational hazards:

1. **Inference-Time Compute & Trajectory Asymmetry:** Allowing selected solvers to run multi-microsecond molecular dynamics (MD) trajectories or live homology/MSA searches at inference breaks input parity against static-structure predictors and renders full-suite evaluation intractable.
2. **Cross-OS Numerical & Container Friction:** External biophysical and ML toolchains exhibit subtle cross-OS differences (for example, `fpocket 4.2.3` relies on C stdlib `rand()`, whose glibc and Darwin/BSD implementations diverge across Monte Carlo volume draws), while mandatory Docker wrappers add daemon dependencies, UID/permission friction, and GPU-passthrough fragility on shared Linux compute hosts.
3. **Watchdog False Kills & Timing Spoofing:** Host-CPU-only stall checks falsely terminate CUDA/MPS/statevector/tensor-network kernels blocked on device synchronization or remote cloud QPU jobs waiting in hardware queues, while trusting solver-reported `runtime_sec` permits timing misrepresentation.

## Decision

The repository enforces static-structure inference parity, native Linux `uv + micromamba` external execution inside ephemeral directories, and 3-mode harness-owned liveness monitoring:

### 1. Zero Molecular Dynamics at Inference Under `R1`/`R2`/`R3` Resolution Parity

- Every `AllostericSolver` MUST operate strictly from the single static apo `CleanedStructure` (and canonical `GraphBundle` on Track A) produced by `src/evalpipe/hygiene.py`—with **zero MD simulation at inference**, zero live online MSA/BLAST/HHblits lookups, and zero bound holo ligands. (Pretrained ML/DL models whose *offline training* corpus used MD ensembles remain eligible under `uses_external_ml=True` because inference consumes only the static benchmark structure.)
- All solvers honor three resolution-aware structural physics tiers (`R1` atomic `<= 3.5 Å` with gated X-ray B-factors; `R2` intermediate `3.5–5.0 Å` Cβ coarse-grained `cg_cbeta` with banned B-factors; `R3` low-res `> 5.0 Å` / Cα-only with zero heavy-atom edges, zero `rsasa_array`, and stabilizing negative $\varepsilon_{\text{nc}} = -\text{clip}(e^{-d_{ij}/3.8}, 0.05, 1.0)$), declare an explicit `r3_policy` (`native_ca`, `sequence_only`, `reconstructed_geometry`, `unsupported`), and undergo mandatory synthetic `R1 -> R2` and `R1 -> R3` degradation ablations.

### 2. Native Linux Compute (`uv + micromamba`) & Ephemeral Subprocess Isolation

- **Native Linux Primary Standard:** Execute all publication-parity external toolchains and official `v1.3` certification runs on one homogeneous native Linux x86_64 host with zero cross-OS mixing, using `uv` for the core workspace environment and `micromamba` for isolated external solver environments (`biophys`, `quantum`, and model-specific ML/DL runtimes).
- **Portable Lazy Resolution (`src/allostery/_shared.py`, `src/allostery/_ml_runtime.py`):** Resolve binaries, isolated Python interpreters, and checkpoints lazily from `ALLOSTERY_TOOLS_DIR` / `ALLOSTERY_REMOTE_ROOT` (defaulting to gitignored `<repo>/.tools/`) so core packages and unit tests import and pass cleanly in offline CI without provisioned binaries. Enforce offline/deterministic runtime pins (`HF_HOME`, `TORCH_HOME`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `TF_DETERMINISTIC_OPS=1`).
- **Ephemeral Working Directories:** Run every external binary and worker script inside `tempfile.TemporaryDirectory()` with `cwd=tmpdir` and `start_new_session=True`, serializing strictly cleaned PDB coordinates (`write_cleaned_pdb` / `canonicalize_se3_structure`) so external tools never leave artifacts in the repository tree.
- **Legacy Optional Docker Fallback:** Container helpers (`run_docker_worker`, container-name tracking, and forced `rm -f` teardown in `src/allostery/_shared.py` and `src/evalpipe/watchdog.py`) are retained solely as a legacy optional fallback for externally packaged tools and are never required for CI or standard native Linux benchmarking.

### 3. 3-Mode Liveness Watchdog & Non-Overridable Timing (`src/evalpipe/watchdog.py`, `src/evalpipe/runner.py`)

`run_solver_with_watchdog` and `run_monitored_subprocess` propagate timeout and stall limits through thread-safe `contextvars` (zero global `os.environ` mutation races; default `timeout_sec = 7200.0 s`, `stall_timeout_sec = 300.0 s`, `poll_interval_sec = 5.0 s`) across three explicit `LivenessMode` policies declared in `SolverMetadata`:

- **`cpu_progress` (default):** Monitors cumulative self + descendant CPU time via exact per-child `os.wait4` accounting (plus optional legacy container CPU `>= 0.5%`), never polling `nvidia-smi`. Kills orphaned process groups cleanly (`SIGTERM` → `SIGKILL`) on `SolverStallError` or `SolverComputeCeilingError`.
- **`gpu_simulator`:** Extends CPU monitoring with PID/GPU-UUID-scoped `nvidia-smi` GPU compute utilization polling (`>= 1.0%`, failing closed to `0.0%` on multi-tenant compute-app query failures and safely falling back to `timeout_sec` when `nvidia-smi` is absent) so GPU-bound neural, statevector, or tensor-network simulators are never falsely killed while waiting on device kernels.
- **`wall_clock`:** Disables local 0%-CPU stall termination for asynchronous remote QPU / cloud annealer queues while strictly enforcing the hard `timeout_sec` ceiling.
- **Non-Overridable Timing:** In live `evaluate_solver` and `evaluate_specificity` runs, `TargetEvalRecord.runtime_sec` is always stamped directly from harness-measured `time.perf_counter()` elapsed wall time, while optional structured `compute_breakdown` payloads are preserved verbatim.

## Consequences

- **Benefits:**
  - Guarantees single-structure static input parity and within-host numerical determinism across all 44 active certified baselines and future Stage 2+ quantum/hybrid solvers.
  - Eliminates Docker daemon friction and cross-OS PRNG drift on official Linux runs while keeping local macOS/CI development fast and dependency-light.
  - Prevents both silent zombie hangs and false stall kills across CPU, GPU-simulator, and cloud-QPU execution regimes.
- **Trade-offs & Constraints:**
  - Solvers requiring explicit inference-time MD sampling are out of scope for static benchmark tracks.
  - Reproducing publication-parity external baselines locally requires provisioning isolated `micromamba` environments and checkpoints under `ALLOSTERY_TOOLS_DIR` (documented in `data/DATA_MANIFEST.md`).

## References

- [src/evalpipe/watchdog.py](../../src/evalpipe/watchdog.py)
- [src/evalpipe/hygiene.py](../../src/evalpipe/hygiene.py)
- [src/evalpipe/runner.py](../../src/evalpipe/runner.py)
- [src/allostery/_shared.py](../../src/allostery/_shared.py)
- [src/allostery/_ml_runtime.py](../../src/allostery/_ml_runtime.py)
- [docs/protocol/evaluation_protocol.md](../protocol/evaluation_protocol.md)
- [data/DATA_MANIFEST.md](../../data/DATA_MANIFEST.md)
