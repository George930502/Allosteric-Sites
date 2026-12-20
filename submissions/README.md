# Teammate Solver Sandbox (`submissions/`)

Develop, test, and benchmark your own classical, ML, deep learning, hybrid, or quantum allosteric site solver against the locked `evalpipe 0.6.0` (Protocol `v3.5`, Dataset `v1.3`) harness—without modifying `src/evalpipe/` or `data/benchmarks/*.json`.

> **Golden Rule:** Keep all solver code, helper modules, and unit tests inside `submissions/<your_method>/`. Never edit `src/evalpipe/` or `data/benchmarks/*.json` in a method PR, and never import private `evalpipe._*` or `allostery._*` symbols.

---

## 1. 3-Step Python Quickstart

### Step 1: Scaffold your solver and test file
Generate a ruff-clean starter solver (`submissions/<your_method>/solver.py`) and structure-free unit test (`submissions/<your_method>/test_solver.py` backed by public `evalpipe.testing`):

```bash
# Track A (fixed canonical GraphBundle, zero external ML):
uv run evalpipe init-solver my_method --track A

# Track B (custom graph / 3D descriptors / ML / DL):
uv run evalpipe init-solver my_method --track B --paradigm classical_physics
uv run evalpipe init-solver my_hybrid --track B --paradigm hybrid_prior --hybrid-subtype H-CMD

# Track C (coarsened / finite-shot / hardware-realistic quantum or hybrid):
uv run evalpipe init-solver my_qpu_method --track C --paradigm quantum --unseeded
```

> **Starter Metadata & Provenance Placeholders:** Quantum scaffolds (`--paradigm quantum` or `H-*Q` hybrids) emit a contract-valid starter `SolverMetadata` (`quantum_execution_mode="statevector"`, `hardware_tier="5A_NISQ"`, and zero-count starter `hardware_provenance` with `opaque_multi_qubit_unitary=False`) so Step 3 unit tests pass out of the box—replace the placeholder counts with real compiled elementary 1q/2q gate accounting (and populate `training_source` for `uses_external_ml=True` scaffolds) before benchmarking.

Reference template: [submissions/_template/solver.py](_template/solver.py) and its structure-free test [submissions/_template/test_solver.py](_template/test_solver.py), which uses `evalpipe.testing` (`build_synthetic_test_structure`, `assert_solver_contract`, `assert_se3_permutation_invariance`, `align_solver_output`).

### Step 2: Implement `solve()`
Implement `AllostericSolver` (imported from public `evalpipe.contract`) in `submissions/<your_method>/solver.py`:

- **Respect resolution guardrails (`structure.resolution_tier`):**
  - `R1`: high-resolution (`<= 3.5 Å`) atomistic heavy-atom structure and graph.
  - `R2`: moderate-resolution (`3.5–5.0 Å`) or headerless structure with side-chain heavy atoms (`sc_frac >= 0.50`; Cβ/centroid graph, B-factors disabled).
  - `R3`: low-resolution (`> 5.0 Å`), homology model, or Cα-only structure (`sc_frac < 0.50`; Cα-only distance-exponential graph with stabilizing negative `eps_matrix`, `rsasa_array = 0.0`, B-factors disabled).
- **Honest metadata & guards:** Check `structure.b_factor_valid` before consuming `z_b_array`, declare `r3_policy` honestly (`native_ca` | `sequence_only` | `reconstructed_geometry` | `unsupported`), and choose `liveness_mode` honestly (`cpu_progress` default, `gpu_simulator` for CUDA/MPS/simulator sync, `wall_clock` for remote cloud QPU queues; Docker container polling is retained only as a legacy optional fallback when containers are used).
- **Finite, invariant outputs:** Return finite `residue_scores` aligned 1-to-1 with `[r.key for r in structure.residues]` (zero `NaN`/`Inf`), deterministic with respect to `seed`, and `<= 1e-6` SE(3)+permutation invariant on both `residue_scores` and optional `connectivity_matrix` (or implement `QuantumPreMeasurementAuditable` for `hardware_two_stage`).

### Step 3: Run unit tests, evaluate on `tier1_dev`, and compare
```bash
# 1. Run structure-free contract & invariance unit tests
uv run pytest -v submissions/my_method/test_solver.py

# 2. Evaluate on tier1_dev with invariance verification
uv run evalpipe evaluate \
  --solver submissions/my_method/solver.py:MyMethodSolver \
  --tier tier1_dev \
  --mode fast \
  --verify-invariance \
  --save-connectivity-dir outputs/conn/my_method \
  --output outputs/my_method_tier1_fast.json

# 3. Compare against a seed-matched baseline run (run `make demo-eval` first if needed;
#    use outputs/demo/random_noise.json instead when comparing an --unseeded solver)
uv run evalpipe compare \
  --baseline outputs/demo/naive_proximity.json \
  outputs/my_method_tier1_fast.json \
  --out-md outputs/my_method_leaderboard.md
```

For full multi-stage benchmarking (including `--mode full`, `aux_rigid_negatives` specificity, `R1 → R2` / `R1 → R3` ablations, and `aux_kinase_allostery`) without modifying `src/allostery/registry.py`, use the unified runner's external solver flag:

```bash
uv run python scripts/run_benchmarks.py \
  --external-solver submissions/my_method/solver.py:MyMethodSolver \
  --stages full specificity ablations kinase \
  --mode full
```

---

## 2. `evalpipe` CLI Quick Reference

All commands run via `uv run evalpipe <subcommand> --help`:

| Subcommand | Purpose | Key Flags |
| :--- | :--- | :--- |
| `verify-manifests` | Verify SHA-256 digests of all 5 locked `v1.3` manifests (`5/5 OK`) | `--hashes-path` |
| `inspect-structure` | Inspect cleaned apo mmCIF tier (`R1`/`R2`/`R3`), B-factor validity, and graph stats | `<cif_path>`, `--chains`, `--min-seq`, `--max-seq` |
| `init-solver` | Scaffold ruff-clean `solver.py` and `test_solver.py` under `submissions/<name>/` | `<name>`, `--track A\|B\|C`, `--paradigm`, `--taxonomy-group`, `--hybrid-subtype`, `--unseeded` |
| `evaluate` | Evaluate an `AllostericSolver` blindly on a locked tier | `--solver`, `--tier`, `--mode fast\|full`, `--verify-invariance`, `--save-connectivity-dir`, `--output` |
| `compare` | Paired statistical comparison with Track/Paradigm parity & dual-scale Holm–Bonferroni | `--baseline`, `<candidates...>`, `--target-ids`, `--exclude-targets`, `--taxonomy-group`, `--out-md`, `--out-json` |
| `specificity` | Size-residualized `Z_spatial` & `H*_ann` false-alarm calibration (`aux_rigid_negatives`) | `--solver`, `--positive-tier`, `--negative-tier`, `--n-spatial-permutations`, `--output` |
| `export-inputs` | Export ground-truth-free JSON bundles + SE(3) invariance probes for external runtimes | `--tier`, `--output-dir`, `--unseeded`, `--no-heavy-atoms`, `--with-invariance-probes` |
| `evaluate-predictions` | Score external predictions JSON with exact parity to `evalpipe evaluate` | `<predictions.json>`, `--tier`, `--mode fast\|full`, `--require-invariance`, `--output` |
| `specificity-predictions` | Offline specificity calibration from positive + rigid-negative prediction JSONs | `--pos-predictions`, `--neg-predictions`, `--output` |
| `compare-connectivity` | Axis 5 connectivity fidelity comparison across paired `.npz` matrix directories | `--ideal-dir`, `--approx-dir`, `--out-json` |

---

## 3. Native Environment & Optional Dependencies

- **Core Python environment:** `make sync` (`uv sync --dev`) installs all core, harness, lint, and test dependencies.
- **Quantum circuit development (`qiskit` / `qiskit-aer`):** Run `uv sync --dev --extra quantum` to install the optional quantum extra and execute live Qiskit/Aer circuit equivalence tests (`uv run pytest -v tests/allostery/test_quantum_quantum_walks.py`).
- **Native Linux external toolchains (`uv + micromamba`, zero Docker required):** Publication-parity external solvers and ML/DL environments live under gitignored `.tools/` (overridable via `ALLOSTERY_TOOLS_DIR`) using isolated `micromamba` environments and execute inside `tempfile.TemporaryDirectory()` with `cwd=tmpdir`. Docker is only a legacy optional fallback for external containers when native `.tools/envs/*/bin/python` binaries are absent. See [CONTRIBUTING.md](../CONTRIBUTING.md) and [data/DATA_MANIFEST.md](../data/DATA_MANIFEST.md).

---

## 4. Cross-Environment JSON Workflow (GPU / Colab / Cloud QPU / Non-Python)

If your method runs on an external GPU workstation, Google Colab, cloud QPU (IBM Quantum, AWS Braket, IonQ, Quantinuum, D-Wave), or another language (Julia, C++, Rust), use the ground-truth-free JSON exchange workflow for bit-for-bit identical evaluation:

```bash
# 1. Export ground-truth-FREE inputs + deterministic SE(3)/permutation probes
uv run evalpipe export-inputs \
  --tier tier1_dev \
  --with-invariance-probes \
  --output-dir outputs/exported_inputs

# 2. Run your external solver on exported inputs & invariance_probes, writing a
#    predictions JSON containing metadata, seed_regime, manifest_sha256, beta,
#    predictions[], and invariance_predictions[].

# 3. Score predictions with independent harness probe verification
uv run evalpipe evaluate-predictions \
  outputs/my_external_predictions.json \
  --tier tier1_dev \
  --mode fast \
  --require-invariance \
  --output outputs/my_external_eval.json

# 4. Offline specificity from positive + rigid-negative prediction JSON files
uv run evalpipe specificity-predictions \
  --pos-predictions outputs/my_external_tier1_preds.json \
  --neg-predictions outputs/my_external_rigid_neg_preds.json \
  --output outputs/my_external_specificity.json
```

> **Fixed Full Denominator & Non-Cheatable Specificity:** Every target in a tier is retained under a fixed denominator. Crashes, stalls, compute ceilings, and degenerate constant outputs score `PR-AUC = 0.0`, `AUROC = 0.5`, `max-JI@Top-5 = 0.0`. In specificity evaluation, clean empty pocket detections are labeled `ok_no_pocket_detected`, whereas crashes incur pessimistic penalties so crashing on rigid negatives can never inflate `SepAUROC`.

---

## 5. Track A / B / C & 5-Paradigm Metadata Reference

Full schema definitions live in [src/evalpipe/contract.py](../src/evalpipe/contract.py) and [docs/protocol/evaluation_protocol.md](../docs/protocol/evaluation_protocol.md):

| Dimension | Track A (Strict Representation Parity) | Track B (Custom Representation / ML / DL / Quantum) | Track C (Coarsening / Finite-Shot / Hardware-Realism) |
| :--- | :--- | :--- | :--- |
| **`CleanedStructure` & `orthosteric_keys`** | Fixed (`[]` if `uses_orthosteric_seed=False`) | Identical | Identical |
| **Canonical `GraphBundle` (`beta = 0.5`)** | **Required:** `uses_custom_graph=False`, `consumes_canonical_graph=True`, `uses_external_ml=False` | **Flexible:** custom graphs, 3D descriptors, normal modes, Hamiltonians, or ML/DL features | **Canonical or Custom:** explicit `coarsening_regime`, `coarsening_k_blocks`, finite shots, or hardware execution |
| **Allowed `taxonomy_group`** | `classical`, `quantum`, `hybrid` (`H-CC`, `H-CQ`), `sanity_control` | Any of the 5 MECE paradigms (`classical`, `traditional_ml`, `deep_learning`, `quantum`, `hybrid`) | Any of the 5 paradigms (typically `quantum`, coarsened `classical` controls, or `H-*Q` hybrids) |
| **Invariance Gate (`--verify-invariance`)** | `strict_deterministic` (`<= 1e-6` on scores & `connectivity_matrix`) | `strict_deterministic` (`<= 1e-6` on scores & `connectivity_matrix`) | `strict_deterministic` (`<= 1e-6`) or `hardware_two_stage` (`shots >= 1000` + `QuantumPreMeasurementAuditable`) |

**Key `SolverMetadata` validation rules enforced automatically at load time:**
- **`hybrid` solvers** must specify one of the 12 `HybridSubtype` values (`H-CC`..`H-CMDQ`); any `traditional_ml`, `deep_learning`, or `M`/`D`-bearing hybrid must set `uses_external_ml=True`, declare `training_source`, and co-report Full, `L2/L3`-clean, and `Strict-L0` subsets (`evalpipe compare --target-ids`).
- **`quantum` and `Q`-bearing hybrid solvers** must specify `quantum_execution_mode`, a non-classical `hardware_tier`, and valid `hardware_provenance` separating elementary `data_loading_2q_gates` vs. `evolution_2q_gates` with `opaque_multi_qubit_unitary=False`.
- **`hardware_two_stage` invariance** is restricted strictly to stochastic quantum execution modes with `shots >= 1000`.

---

## 6. Holdout Anti-Peeking & Isolation Rules

1. **Develop only on `tier1_dev` (`n = 27`):** `evalpipe evaluate` defaults to `tier1_dev`. Use `aux_rigid_negatives` (`n = 11`) for specificity calibration and `aux_kinase_allostery` (`n = 18`) for auxiliary kinome generalization.
2. **Holdout tiers refuse accidental execution:** `tier2_holdout` (`n = 26`, strictly one-shot via `--confirm-one-shot-holdout`) and `tier3_challenge` (`n = 7`, `--unlock-tier3`) raise `PermissionError` by default. Never inspect or tune on holdout manifests.
3. **Zero ground-truth leakage:** Solvers receive only static apo `CleanedStructure`, `GraphBundle`, `orthosteric_keys`, and `seed`—never holo structures, `allosteric_residues`, `stratum`, or `archetype`.
4. **AST one-way & private-API isolation:** `scripts/repo_hygiene_check.py` enforces via Python AST that `src/evalpipe/` never imports `allostery` or `submissions`, and `submissions/` never imports private `evalpipe._*` or `allostery._*` symbols.

---

## Further Reading

- [CONTRIBUTING.md](../CONTRIBUTING.md) — Local verification commands, native Linux `.tools/` conventions, and PR checklist.
- [docs/protocol/evaluation_protocol.md](../docs/protocol/evaluation_protocol.md) — Complete Protocol `v3.5` mathematical specification.
- [ARCHITECTURE.md](../ARCHITECTURE.md) — Package architecture, 10-Factor Policy-as-Code rules, and Git boundaries.
- [experiments/README.md](../experiments/README.md) & [experiments/research/README.md](../experiments/research/README.md) — Certified ledgers and Stage 2+ collaborative research workspace.
