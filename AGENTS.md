# AGENTS.md — Repository Map & Engineering Contract

Scientifically neutral benchmark, blind evaluation harness (`evalpipe`), and collaborative biophysical research library (`allostery`) for allosteric site discovery.

## Repository Layout

| Path | Ownership & Purpose |
| --- | --- |
| `src/evalpipe/` | Locked evaluation harness (`evalpipe 0.3.0` / Protocol `v3.2`), CLI (`evalpipe`), `AllostericSolver` contract, controls, projection metrics, and paired stats. **NEVER imports `allostery` or `submissions`.** |
| `src/allostery/` | Validated research solvers organized by paradigm domain: `classical/` (5 physics modules), `ml/` (Traditional ML), `dl/` (3 Deep Learning modules), `hybrid/` (cross-paradigm), `quantum/`, `coarsening/`, `hardware/`, `interpret/`, and `interface.py`. |
| `submissions/` | Collaborator & experimental solver sandbox (`_template/`, `README.md`) adhering to `AllostericSolver`. |
| `data/benchmarks/` | SHA-256 locked `v1.0` manifests (`tier1_dev.json`, `tier2_holdout.json`, `tier3_challenge.json`, `aux_rigid_negatives.json`, `manifest_hashes.json`, `leakage_audit.json`). **Read-only.** |
| `data/structures/` | Precomputed biochemical profiles and `v1.0` `tier1_dev` (`n = 25`) structural atlas JSONs. |
| `docs/` | Scientific background, domain theory, evaluation protocol, and canonical bibliography (`docs/references.bib`). |
| `experiments/` | Living paradigm reports (`experiments/benchmarks/{classical_physics,traditional_ml,deep_learning,cross_paradigm_reference}.md`), compact summary JSONs (`experiments/results/*.json`, each `<= 250 KB`), and permanent falsification ledger (`experiments/negative_results.md`). |
| `scripts/` | Reproducible automation (`fetch_structures.py`, `build_manifests.py`, `run_classical_baselines.py`, `run_learned_baselines.py`, `repo_hygiene_check.py`). |
| `tests/` | 1-to-1 mirrored pytest suites (`tests/evalpipe/`, `tests/allostery/`, `tests/reference/`). Mark structure-dependent tests `@pytest.mark.requires_structures`. |

**Strictly gitignored (NEVER commit or `git add -f`):** `.local/`, `.tools/`, `.agents/`, `src/*/AGENTS.md`, `.internal/`, `docs_zh/`, `outputs/` (except `.gitkeep`), `data/cache/`, `data/downloads/`, `data/corpus*/`, `*.cif`, `*.pdb`, `*.sqlite`, `*.db`, `*.pdf`, `.env`.

## Build, Lint & Verification Commands

Use `uv` and [`Makefile`](Makefile) so local checks match GitHub Actions CI:

```bash
make sync                                       # Install / sync dev dependencies
make check-ci                                   # Fast CI gate: ruff + manifests + hygiene + offline tests
uv run ruff check .                             # Lint & import sort
uv run evalpipe verify-manifests                # Verify locked v1.0 benchmark manifest SHA-256 digests (4/4 OK)
uv run python scripts/repo_hygiene_check.py     # Automated repository hygiene gate
uv run pytest -v tests/evalpipe tests/allostery # Core unit & solver tests
make fetch-structures && make check-all         # Download mmCIFs + full structure-dependent verification
```

## Non-Negotiable Invariants

1. **Holdout Sanctity:** NEVER read, inspect, tune on, or evaluate `tier2_holdout.json` or `tier3_challenge.json`, and NEVER modify `data/benchmarks/*.json`. Develop exclusively on `tier1_dev.json` (`n = 25`) and `aux_rigid_negatives.json` (`n = 14`, specificity calibration only).
2. **AST One-Way Isolation:** `src/evalpipe` NEVER statically imports `allostery` or `submissions`; `src/*` NEVER imports `scripts` or `tests`.
3. **Semantic Naming & 1-to-1 Mirroring:** Mirror `src/<pkg>/<domain>/<module>.py` to `tests/<pkg>/test_<domain>_<module>.py`. Never use versioned or process filename stems (`_v\d+`, `expansion`, `hardening`, `audit`, `draft`, `final`, `tmp`, `backup`, `stage\d+_`); track history in Git and `CHANGELOG.md`.
4. **Scientific Neutrality & Day-1 Fidelity:** Evaluate every paradigm through the identical `evalpipe` contract (zero MD at inference, `<= 1e-6` SE(3)+permutation invariance, Layer B non-holdout verification, uniform `900 s` timeout). For ML/DL/hybrid solvers (`uses_external_ml=True`), declare `training_source` and co-report Full `tier1_dev` and Zero-Leakage (`--target-ids`) subsets side by side.
5. **Compact Ledgers & Clean Hygiene:** Maintain one living report per paradigm under `experiments/benchmarks/`, keep committed JSONs under `experiments/` strictly `<= 250 KB`, log negative results in `experiments/negative_results.md`, use portable repo-relative links in `.md` files (never `file://`), and run external binaries inside `tempfile.TemporaryDirectory()` with `cwd=tmpdir`.
