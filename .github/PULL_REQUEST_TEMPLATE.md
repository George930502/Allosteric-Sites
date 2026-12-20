## Summary

<!-- Briefly describe your solver/method or change and the scientific hypothesis being tested. -->

- **Change Type:** `Solver Submission` | `Core Research` | `Exploratory Note (experiments/research/)` | `Infrastructure / Docs`
- **Target Path & Class *(if solver)*:** `submissions/<your_method>/` or `src/allostery/<paradigm>/` (`<ClassName>`)
- **Track & Taxonomy *(if solver)*:** Track `A` | `B` | `C` — `classical` | `traditional_ml` | `deep_learning` | `hybrid (<subtype>)` | `quantum` *(see `src/evalpipe/contract.py`)*

---

## Core Integrity & CI Checklist

- [ ] **`make check-ci` passes locally** (`ruff check`, `ruff format --check`, `evalpipe verify-manifests` `5/5 OK`, `scripts/repo_hygiene_check.py`, offline `pytest`).
- [ ] **Holdout Sanctity & Harness Isolation:** `src/evalpipe/` and `data/benchmarks/*.json` were NOT modified (unless this is a dedicated infrastructure PR); all development and tuning used strictly `tier1_dev` (`n = 27`), `aux_rigid_negatives` (`n = 11`), or `aux_kinase_allostery` (`n = 18`) with zero inspection of `tier2_holdout` or `tier3_challenge`.
- [ ] **Semantic Naming, Private-API Isolation & Tests:** Permanent scientific filenames only (zero process scars or versioned stems), zero `evalpipe._*`/`allostery._*` imports in `scripts/` or `submissions/`, and 1-to-1 mirrored structure-free unit tests included (`submissions/<method>/test_solver.py` via `evalpipe.testing`).
- [ ] **Day-1 Fidelity & Invariance *(if solver)*:** Verified equations/defaults against primary paper or upstream code, verified `SE(3)` + permutation invariance (`--verify-invariance`), respected `R1`/`R2`/`R3` + `b_factor_valid`, and disclosed `uses_se3_canonicalization` + `raw_native_se3_drift`.
- [ ] **SSOT & `250 KiB` Boundary:** Committed files under `experiments/` are strictly `<= 250 KiB (256,000 bytes)` (schema `v4.0.0` JSONs with zero MD-vs-JSON drift), bulky raw runs stay in gitignored `outputs/runs/`, and all Markdown links are repo-relative (zero `file://` URIs).

---

<details>
<summary><strong>ML / DL / Learned Hybrid Checklist</strong> (expand & complete if <code>uses_external_ml=True</code>)</summary>

- [ ] Declared non-empty `training_source` and explicit `taxonomy_group` (plus 12-value `hybrid_subtype` if `hybrid`) in `SolverMetadata`.
- [ ] Audited training corpus for PDB ID, UniProt, and homology overlap against `v1.3` `tier1_dev` and populated `leakage_clean_targets` (updating `src/allostery/data/solver_provenance_catalog.json` if promoted to `src/allostery/`).
- [ ] Co-reported Full `tier1_dev` (`n = 27`) alongside `L2/L3`-clean and `Strict-L0` zero-leakage subsets (`evalpipe compare --target-ids`).
- [ ] External model checkpoints stay in gitignored `.tools/` and run inside `tempfile.TemporaryDirectory()` (`cwd=tmpdir`).

</details>

<details>
<summary><strong>Quantum / Coarsened Hardware Checklist</strong> (expand & complete if <code>quantum</code> or <code>H-*Q</code>)</summary>

- [ ] Declared explicit `hardware_tier`, `quantum_execution_mode`, `coarsening_regime` / `coarsening_k_blocks`, `liveness_mode`, and `invariance_mode` (`strict_deterministic <= 1e-6`, or `hardware_two_stage` at `shots >= 1000` with `QuantumPreMeasurementAuditable`).
- [ ] Reported elementary `hardware_provenance` separating `data_loading_2q_gates` vs. `evolution_2q_gates` with `opaque_multi_qubit_unitary = False`.
- [ ] Verified circuit equivalence tests pass under `uv sync --dev --extra quantum` (where gate-based circuits are implemented).

</details>

---

### Optional `tier1_dev` Comparison Summary

```text
<!-- Paste `evalpipe compare` output here if applicable -->
```
