## Summary

<!-- Briefly describe your solver/method or change and the scientific hypothesis being tested. -->

- **Submission / Module Path:** `submissions/<your_method>/`
- **Solver Class & Version:** `<ClassName>` (`v0.1.0`)
- **Paradigm:** `classical_physics` | `quantum_propagator` | `coarse_grained` | `hardware_nisq` | `hybrid_prior` | `infrastructure`

---

## Track Declaration

- [ ] **Track A (Strict Representation Parity):** Uses ONLY the canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`).
- [ ] **Track B (Custom Representation / ML / Hybrid):** Builds a custom graph/representation from `CleanedStructure` or uses external ML/priors (`uses_custom_graph=True` and/or `uses_external_ml=True`).
- [ ] **Not a Solver PR** (documentation, tooling, or governance change).

---

## Benchmark Integrity & Holdout Anti-Peeking Pledge

- [ ] **Zero Harness / Manifest Edits:** I confirm that `src/evalpipe/` and `data/benchmarks/*.json` were **NOT** modified in this PR (or this is an explicitly scoped infrastructure PR with full `make check-ci` and `make test` passing).
- [ ] **Zero Ground-Truth Leakage:** My solver consumes ONLY `CleanedStructure`, `GraphBundle`, `orthosteric_keys`, and `seed`—no holo structures, no `allosteric_residues`, and no target-ID hardcoding.
- [ ] **Holdout Anti-Peeking:** All development and hyperparameter tuning were performed strictly on `tier1_dev`. I did NOT tune on `tier2a_checkpoint`, `tier2b_holdout`, or `tier3_challenge`.
- [ ] **Physics Guardrails:** My solver respects `structure.resolution_tier` (`R1`/`R2`/`R3`) and checks `structure.b_factor_valid` before using B-factor features.

---

## Local Verification Checklist

- [ ] `make check-ci` passes locally (ruff lint, `evalpipe verify-manifests` 4/4 OK, repository hygiene 0 violations, structure-free pytest pass).
- [ ] **Repository Hygiene Confirmation:** No tracked `.cif`/`.pdb`/`.pdf`/`outputs/*`/cache files, no personal `file://` links, no forbidden cross-package imports, and clean ruff formatting.
- [ ] Structure-free unit test included (verifies `isinstance(solver, AllostericSolver)`, finite `SolverOutput`, and determinism).
- [ ] *(Optional for solver PRs)* Paste `tier1_dev` `evalpipe compare` summary table below:

```text
<!-- Paste `evalpipe compare` output here if applicable -->
```
