# Teammate Solver Sandbox (`submissions/`)

Welcome to the `submissions/` sandbox! This directory is where collaborators and researchers develop, test, and benchmark allosteric site discovery methods against the locked `evalpipe 0.5.0` (Protocol v3.4, Dataset `v1.2`) evaluation harness—without ever touching `src/evalpipe/` or `data/benchmarks/*.json`.

> **Golden Rule:** Keep all of your method code, helper modules, and unit tests inside `submissions/<your_method>/`. **Never modify `src/evalpipe/` or `data/benchmarks/*.json` in a method PR.**

---

## 1. What Is Fixed vs. What Is Flexible (Dual-Track Boundary)

To guarantee fair, apples-to-apples scientific comparisons across classical physics, quantum propagators, coarse-grained models, NISQ hardware circuits, and ML/hybrid methods, `evalpipe` locks the input cleaning, output contract, spatial projection, metrics, controls, and statistical comparison gate, while giving you full freedom over the algorithm inside `solve()`.

| Component | Status | Track A (Strict Representation Parity) | Track B (Custom Representation / ML / Hybrid) |
| :--- | :--- | :--- | :--- |
| **Cleaned Apo Structure (`CleanedStructure`)** | **FIXED** | Locked deterministic mmCIF hygiene, rSASA, `z_b`, `b_factor_valid`, `R1`/`R2`/`R3` tier | Locked deterministic mmCIF hygiene, rSASA, `z_b`, `b_factor_valid`, `R1`/`R2`/`R3` tier |
| **Orthosteric Anchor Keys (`orthosteric_keys`)** | **FIXED** | Identical locked orthosteric residue keys (never ground-truth allosteric keys) | Identical locked orthosteric residue keys (never ground-truth allosteric keys) |
| **Canonical Structural Graph (`GraphBundle`)** | **TRACK-DEPENDENT** | **FIXED:** Must use the canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`) | **FLEXIBLE:** May build custom graphs, 3D fields, normal modes, quantum Hamiltonians, or ML features from `CleanedStructure` |
| **Algorithm (`solve()`)** | **FLEXIBLE** | Any algorithm on the canonical `GraphBundle` (e.g., ENM, PRS, CTQW, heat kernel, QAOA) | Any algorithm, custom graph, external ML prior, or quantum/GPU backend |
| **Output Contract (`SolverOutput`)** | **FIXED** | Finite per-residue `residue_scores` + optional finite `N x N` `connectivity_matrix` | Finite per-residue `residue_scores` + optional finite `N x N` `connectivity_matrix` |
| **Projection Layer & Metrics** | **FIXED** | Size-invariant distal surface masking (`beta = 0.5`), tie-averaged `PR-AUC`, `AUROC`, `EF@5%/10%`, `max-JI@Top-5`, `Top-K (JI >= 0.25)` | Identical Projection Layer & metrics |
| **Controls & Statistical Gate (`evalpipe compare`)** | **FIXED** | Control 1 (orthosteric leak), single-patch symmetry-preserving Control 2A null (distance-matched anti-proximity), Nulls `N1`/`N2`/`N4`, Neutral Superiority Gate (Protocol v3.4, one-sided superiority + dual `m_paradigm` / `m_global = 48` Holm-Bonferroni), CPU-progress watchdog (`300 s` stall / `7,200 s` compute ceiling), and `Z_spatial` specificity | Identical controls & statistical gate across all 4 symmetric Policy D2 paradigms (`classical`, `traditional_ml`, `deep_learning`, `hybrid`); cross-track A vs. B and seeded vs. unseeded comparisons block superiority, while Track B physics vs. ML comparisons carry an explicit `ml_vs_physics_warning` flag |

> **Schema Enforcement:** `SolverMetadata` enforces Track A parity automatically. Declaring `track="A"` with `uses_custom_graph=True` or `uses_external_ml=True` raises a Pydantic `ValidationError`.

---

## 2. 3-Step Python Plug-In Workflow

### Step 1: Scaffold your solver
Generate a clean, ruff-passing solver skeleton and structure-free unit test under `submissions/<your_method>/`:

```bash
uv run evalpipe init-solver my_method --track A
# Or for custom graphs / ML / hybrid methods:
uv run evalpipe init-solver my_method --track B
```

You can also inspect the reference template at [submissions/_template/solver.py](_template/solver.py) and its CI-verified unit test at [submissions/_template/test_template_solver.py](_template/test_template_solver.py).

### Step 2: Implement `solve()`
Edit `submissions/<your_method>/solver.py` to implement `AllostericSolver` (imported from `evalpipe.contract`):

- Respect `structure.resolution_tier` (`R1` atomistic, `R2` coarse-grained Cα/Cβ, `R3` AlphaFold/pLDDT-guarded).
- Check `structure.b_factor_valid` before using `structure.z_b_array` (if `False`, B-factors are uncalibrated/invalid and must not be trusted).
- Return finite `residue_scores` aligned 1-to-1 with `[r.key for r in structure.residues]` (zero `NaN`/`Inf`).
- Make `solve()` deterministic with respect to `seed` and canonical residue ordering.
- Add structure-free unit tests in `submissions/<your_method>/test_solver.py` so CI verifies your solver on every PR without needing local mmCIF files.

### Step 3: Evaluate & compare against baselines
Run your solver on `tier1_dev` (default safe development tier) and compare against a baseline report using `evalpipe compare`:

```bash
# Run built-in sanity baselines first (optional, creates outputs/demo/*.json)
make demo-eval

# Evaluate your solver on v1.2 tier1_dev (fast mode: ~10-25s across all 25 targets)
uv run evalpipe evaluate \
  --solver submissions/my_method/solver.py:MyMethodSolver \
  --tier tier1_dev \
  --mode fast \
  --output outputs/my_method_tier1_fast.json

# Compare against a baseline run (same tier, manifest hash, and mode)
uv run evalpipe compare \
  --baseline outputs/demo/random_noise.json \
  outputs/my_method_tier1_fast.json \
  --out-md outputs/my_method_leaderboard.md
```

For full statistical rigor before opening a PR (includes Nulls `N1`/`N2`/`N4`, `10,000`-draw Control 2A, and `N x N` connectivity matrix validation), run `--mode full` and optionally `--verify-invariance` to spot-check SE(3) + permutation invariance.

---

## 3. Cross-Environment JSON Workflow (GPU / Colab / AWS Braket / Julia / Non-Python)

If your method runs on an external GPU cluster, Google Colab, AWS Braket, Qiskit/PennyLane remote hardware, or another language (Julia, C++, Rust), you do **not** need to run your solver inside the local Python process. Use the ground-truth-free JSON exchange workflow for **bit-for-bit identical evaluation**:

```bash
# 1. Export ground-truth-FREE inputs for tier1_dev (ZERO allosteric_residues exported)
uv run evalpipe export-inputs \
  --tier tier1_dev \
  --output-dir outputs/exported_inputs

# 2. Run your external solver (GPU / Colab / Braket / Julia) on outputs/exported_inputs/
#    and write standardized predictions JSON:
#    { "metadata": { ...SolverMetadata... }, "predictions": [ { "target_id": ..., "residue_keys": [...], "residue_scores": [...], "runtime_sec": ... }, ... ] }

# 3. Score your predictions through the exact same evalpipe pipeline
uv run evalpipe evaluate-predictions \
  outputs/my_external_predictions.json \
  --tier tier1_dev \
  --mode fast \
  --output outputs/my_external_eval.json

# 4. Compare on the same leaderboard
uv run evalpipe compare \
  --baseline outputs/demo/random_noise.json \
  outputs/my_external_eval.json
```

> **Fixed Full Denominator:** Any target missing from your predictions JSON is never dropped—it is scored as `status="failed"` (`PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@Top-5 = 0.0`).

---

## 4. Holdout Anti-Peeking & Isolation Rules

1. **`tier1_dev` (`n = 25`) is the ONLY tuning tier.** `evalpipe evaluate` defaults to `--tier tier1_dev`.
2. **Auxiliary Specificity Control (`aux_rigid_negatives`, `n = 14`):** Evaluates false-positive specificity on rigid non-allosteric proteins (not a tuning split).
3. **Locked Holdout Tiers Refuse Accidental Execution:**
   - `tier2_holdout` (`n = 25`): requires `--confirm-one-shot-holdout` (strictly one-shot pre-registered blind evaluation; logs git SHA, dirty status, and solver SHA-256).
   - `tier3_challenge` (`n = 7`): requires `--unlock-tier3` (out-of-distribution stress test).
4. **Zero Ground-Truth Leakage:** Solvers receive only `CleanedStructure`, `GraphBundle`, `orthosteric_keys`, and `seed`—never `allosteric_residues` or holo structures.
5. **Zero `evalpipe` Edits & One-Way Isolation:** Never edit `src/evalpipe/` or `data/benchmarks/*.json` when adding a solver. `scripts/repo_hygiene_check.py` enforces via Python AST that `src/evalpipe/` never statically imports `allostery` or `submissions`.

---

## Further Reading

- [CONTRIBUTING.md](../CONTRIBUTING.md) — 5-minute setup, hygiene rules, and PR checklist.
- [docs/protocol/evaluation_protocol.md](../docs/protocol/evaluation_protocol.md) — Projection Layer, metrics, controls, and statistical superiority gate.
- [ARCHITECTURE.md](../ARCHITECTURE.md) — Package boundaries and Dual-Track Comparison Harness design.
- [experiments/README.md](../experiments/README.md) — Recording milestone runs, notes, and negative results.
