# ADR-0005: 10-Factor Information Governance & Policy-as-Code

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Multi-paradigm scientific software repositories naturally decay as contributors add solvers, re-run benchmarks, and revise documentation: evaluation harnesses accidentally import solver packages, scripts couple to private helper internals, bulky raw JSON runs bloat Git history, Markdown leaderboards drift away from distilled JSON summaries, BibTeX entries accumulate syntax defects or missing DOIs, and opaque internal sprint/ticket jargon leaks into public docs. Relying on manual code review alone does not scale into Stage 2+ multi-author research.

## Decision

Repository structure, scientific single-source-of-truth (SSOT) integrity, and Stage 2+ scalability are enforced deterministically as **10-Factor Policy-as-Code** in `scripts/repo_hygiene_check.py`, executed on every `make hygiene`, `make check-ci`, and `make check-all` run (exiting non-zero with exact `file:line` diagnostics on any violation):

1. **AST One-Way & Private-API Isolation:** Static Python AST inspection guarantees that `src/evalpipe/` never imports `allostery` or `submissions`, `src/*` never imports `scripts/` or `tests/`, and `scripts/` + `submissions/` never import private `evalpipe._*` or `allostery._*` modules or single-underscore symbols (permitting only `__version__`).
2. **Git Tracking Boundary & `250 KiB` (`256,000 bytes`) Ledger Caps:** Verifies zero tracked files in local/ephemeral/binary paths (`.local/`, `.tools/`, `.agents/`, `.internal/`, `.licenses/`, `.venv/`, `data/cache/`, `data/downloads/`, `data/corpus*/`, `data/structures/alphafold/*` except `.gitkeep`, `outputs/*` except `.gitkeep`, `*.cif`, `*.pdb`, `*.sqlite`, `*.db`, `*.pdf`, `.env`, and local agent harness files). Every file under `experiments/` MUST stay strictly `<= 256,000 bytes` (`250 KiB`), keeping bulky raw per-solver runs in gitignored `outputs/runs/`.
3. **Semantic Naming & Zero Process Scars:** Bans versioned, temporal, or process filename stems (`_vN`, `expansion`, `hardening`, `audit`, `draft`, `final`, `backup`, `tmp`, `stageN_`) under `src/`, `tests/`, `scripts/`, `experiments/`, and `docs/`. Rejects opaque internal review/defect ticket prefixes, round-numbered test names, private workstation hostnames, local home directory paths, retired solver IDs, and stale legacy paths across evergreen code, docs, living reports, and `CHANGELOG.md >= 0.8.0` (preserving `NR-XXX` falsification IDs exclusively in `experiments/negative_results.md`).
4. **Cross-File Version Synchronization:** Asserts strict agreement across `pyproject.toml`, `allostery.__version__`, `CITATION.cff`, `src/evalpipe/_version.py` (`HARNESS_VERSION = "0.6.0"`, `PROTOCOL_VERSION = "3.5"`, `DATASET_VERSION = "1.3"`, `DISTILLED_SCHEMA_VERSION = "4.0.0"`), and every committed JSON under `experiments/results/`.
5. **Schema `v4.0.0` Panel-Separated Result JSON Provenance:** Enforces strict RFC-8259 JSON (rejecting `NaN`/`Infinity` and duplicate keys), `<= 256,000 bytes`, `schema_version == "4.0.0"`, panel-separated naming (`<paradigm>_{tier1_{summary,comparisons,leakage_comparisons,ablations},aux_rigid_specificity,aux_kinase_summary}.json` or `cross_paradigm_tier1_champions.json`), exact `manifest_sha256` match against `data/benchmarks/manifest_hashes.json` (plus `positive_manifest_sha256` on specificity files), and clean non-`-dirty` `git_commit_sha` stamps on release (with explicit `--allow-dirty-results` reserved for local pre-commit development).
6. **Automated Markdown-vs-JSON Numeric SSOT Parity:** Parses primary `tier1_dev` leaderboard rows (`PR-AUC`, `AUROC`, `max-JI@5`, `Top-5`) across `experiments/README.md` and all five `experiments/benchmarks/*.md` reports and asserts zero numerical discrepancies against `experiments/results/*_tier1_summary.json`.
7. **Canonical Bibliography Integrity & 100% DOI Coverage:** Parses `docs/references.bib` to enforce balanced delimiters, ASCII keys, zero duplicate keys/fields/normalized titles, zero unescaped `&`, zero retracted entries, zero invalid `@article` + `booktitle` combinations, zero stray trailing title commas, zero pruned legacy orphan PDB keys, and `100%` DOI coverage of `docs/background/benchmark_target_catalog.md`.
8. **Portable Markdown Links:** Rejects non-portable `file://` URIs in all `.md` files and verifies that every local relative Markdown link resolves inside the repository root to an existing path.
9. **Strict 1-to-1 Test Mirroring:** Enforces one mirrored test module for every non-`__init__` source module across `src/evalpipe/` (`21`), `src/allostery/` (`16`), `scripts/` (`6`), and `submissions/<name>/*.py` (`test_solver.py`), with structure-dependent tests marked `@pytest.mark.requires_structures` so offline `make check-ci` runs fast and deterministically.
10. **Epistemic Lifecycle Tiering:** Separates repository knowledge cleanly by certification state and durability:
    - **Architectural Rationale (`docs/adr/`):** Durable ADRs capturing *why* core system invariants exist.
    - **Certified Living Benchmark Ledgers (`experiments/benchmarks/` + `experiments/results/`):** Strictly the five MECE paradigm reports (`classical_physics.md`, `traditional_ml.md`, `deep_learning.md`, `hybrid_methods.md`, `quantum.md`) governed by automated MD-vs-JSON numeric SSOT parity against schema `v4.0.0` JSONs.
    - **Exploratory Research & Stage 2+ Roadmaps (`experiments/research/`):** Designated home for active hypotheses, architectural explorations, and Stage 2+ planning (such as [experiments/research/README.md](../../experiments/research/README.md) and [experiments/research/quantum_solution_roadmap.md](../../experiments/research/quantum_solution_roadmap.md)) without polluting certified leaderboards.
    - **Permanent Falsification Ledger (`experiments/negative_results.md`):** Append-only `NR-XXX` log of falsified hypotheses, scaling walls, and retired methods so negative results remain permanently visible.

## Consequences

- **Benefits:**
  - Converts scientific governance, SSOT consistency, and architectural boundaries from fragile conventions into automated, sub-second CI enforcement (`make check-ci`).
  - Gives Stage 2+ contributors clear epistemic lanes (`docs/adr/`, `experiments/benchmarks/`, `experiments/research/`, `experiments/negative_results.md`) so exploratory work never destabilizes certified benchmark ledgers.
  - Eliminates silent metric drift between published Markdown tables and machine-readable JSON summaries.
- **Trade-offs & Constraints:**
  - Every new module requires its 1-to-1 mirrored test file, every target DOI must be registered in `docs/references.bib`, and every benchmark leaderboard edit must match freshly distilled schema `v4.0.0` JSONs before CI passes.
  - Bulk intermediate artifacts and raw per-target runs must remain in gitignored `outputs/runs/` rather than being committed under `experiments/`.

## References

- [scripts/repo_hygiene_check.py](../../scripts/repo_hygiene_check.py)
- [src/evalpipe/_version.py](../../src/evalpipe/_version.py)
- [Makefile](../../Makefile)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [experiments/README.md](../../experiments/README.md)
- [experiments/negative_results.md](../../experiments/negative_results.md)
- [experiments/research/README.md](../../experiments/research/README.md)
- [experiments/research/quantum_solution_roadmap.md](../../experiments/research/quantum_solution_roadmap.md)
- [docs/references.bib](../references.bib)
