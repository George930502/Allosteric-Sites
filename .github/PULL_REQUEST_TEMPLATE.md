## Summary

<!-- Briefly describe your solver/method or change and the scientific hypothesis being tested. -->

- **Submission / Module Path:** `submissions/<your_method>/` or `src/allostery/<domain>/`
- **Solver Class & Version:** `<ClassName>` (`v0.1.0`)
- **Paradigm:** `classical_physics` | `ml_dl` | `quantum_propagator` | `coarse_grained` | `hardware_nisq` | `hybrid_prior` | `infrastructure`

---

## Track Declaration

- [ ] **Track A (Strict Representation Parity):** Uses ONLY the canonical `GraphBundle` (`uses_custom_graph=False`, `uses_external_ml=False`).
- [ ] **Track B (Custom Representation / ML / Hybrid):** Builds a custom graph/representation from `CleanedStructure` or uses external ML/priors (`uses_custom_graph=True` and/or `uses_external_ml=True`).
- [ ] **Not a Solver PR** (documentation, tooling, or governance change).

---

## Benchmark Integrity & Holdout Sanctity

- [ ] **Zero Harness / Manifest Edits:** I confirm that `src/evalpipe/` and `data/benchmarks/*.json` were **NOT** modified in this PR (or this is an explicitly scoped infrastructure PR with full `make check-ci` and `make test` passing).
- [ ] **Zero Ground-Truth Leakage:** My solver consumes ONLY `CleanedStructure`, `GraphBundle`, `orthosteric_keys`, and `seed`—no holo structures, no `allosteric_residues`, and no target-ID hardcoding.
- [ ] **Holdout Anti-Peeking:** All development and hyperparameter tuning were performed strictly on `tier1_dev`. I did NOT tune on `tier2a_checkpoint`, `tier2b_holdout`, or `tier3_challenge`.
- [ ] **Day-1 Fidelity Proof:** Equations, signs, default parameters, and `SE(3)` + residue-permutation invariance (`max |delta| <= 1e-6`) are verified against primary literature/upstream reference; solver respects `structure.resolution_tier` (`R1`/`R2`/`R3`) and `structure.b_factor_valid`.
- [ ] **ML/DL Leakage Audit *(if `uses_external_ml=True`)*:** Declared `training_source` and `leakage_clean_targets` in `SolverMetadata` and co-reported Full `tier1_dev` alongside native Zero-Leakage (`evalpipe compare --target-ids`) metrics.

---

## Engineering, Naming & Hygiene Checklist

- [ ] **`make check-ci` passes locally** (`ruff check .`, `evalpipe verify-manifests` 4/4 OK, `scripts/repo_hygiene_check.py` 0 violations, structure-free `pytest` pass).
- [ ] **Semantic Naming & 1-to-1 Test Mirroring:** Permanent scientific module/test names only (no temporal/phase prefixes); structure-free unit test included verifying `isinstance(solver, AllostericSolver)`, finite `SolverOutput`, and seed determinism.
- [ ] **Compact JSON & Living-Document Compliance:** Any committed summary JSONs under `experiments/results/` are strictly `< 250 KB`, raw `evalpipe` JSONs remain in gitignored `outputs/`, and narrative updates live in the single paradigm report under `experiments/benchmarks/` (or `experiments/negative_results.md`).
- [ ] **Repository Hygiene Confirmation:** No tracked `.cif`/`.pdb`/`.pdf`/`.tools/`/`.local/`/`.agents/`/`outputs/*`/cache files, no absolute local filesystem URI links, and no forbidden cross-package imports.
- [ ] *(Optional for solver PRs)* Paste `tier1_dev` `evalpipe compare` summary table below:

```text
<!-- Paste `evalpipe compare` output here if applicable -->
```
