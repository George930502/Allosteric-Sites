# Changelog

All notable changes to **Allosteric Sites** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Quantum and coherent propagation formulations (`H_chem`, CTQW / ENAQT-Thermo, vibrational coupling) under `src/allostery/quantum/`.
- Dynamic graph coarsening (`src/allostery/coarsening/`) and NISQ / Early-FTQC hardware realism (`src/allostery/hardware/`).

---

## [0.3.0] - 2026-12-08

### Added
- **Certified 11-Model Track B-ML Benchmark (`src/allostery/ml/`):** Implemented, audited (`0 CRITICAL / 0 MAJOR`, `DEF-GRASP-001` resolved, `11/11` canonicalized `SE(3) + Permutation` invariant), and benchmarked **11** peer-reviewed ML/DL baselines (`8` core + `3` secondary across `M1`–`M4`: `fpocket_drug_score`, `p2rank`, `allopred`, `pocketminer`, `pesto`, `grasp`, `vn_egnn`, `bindembed21`, `deepallo`, `cryptobench`, `ifsite`) with unified runner (`scripts/run_ml_baselines.py`) and 1-to-1 mirrored unit tests (`tests/allostery/test_ml_*.py`).
- **Living ML/DL Report, Compact Summaries & `NR-004`:** Published [experiments/benchmarks/ml_dl.md](experiments/benchmarks/ml_dl.md) backed by 3 compact `< 250 KB` JSONs (`ml_tier1_summary.json`, `ml_tier1_comparisons.json`, `ml_tier1_ablations.json`) with mandatory Full + Zero-Leakage co-reporting, dual raw-vs-canonicalized SE(3) drift disclosure, synthetic `R1 -> R3` ablation, and permanent falsification entry `NR-004` in [experiments/negative_results.md](experiments/negative_results.md).
- **Complete Baseline Bibliography:** Expanded [docs/references.bib](docs/references.bib) to cover all 17 Classical Physics and 11 ML/DL benchmark primary papers.

### Changed
- **`evalpipe 0.2.1` Leakage-Aware Contract & Subset Comparison:** Added `"ml_dl"` paradigm, optional `training_source` and `leakage_clean_targets` metadata fields to `SolverMetadata`, `B (Physics)` vs. `B (ML)` leaderboard labeling, and `--target-ids` / `--exclude-targets` subset filtering to `evalpipe compare` for native Full vs. Zero-Leakage ML/DL co-reporting.
- **Tool-Agnostic Shared Repo Boundary:** Standardized a single portable root `AGENTS.md` for GitHub while isolating tool-specific personal agent configs (`.agents/`, `src/*/AGENTS.md`) in `.gitignore` and `scripts/repo_hygiene_check.py`.
- **Full Documentation & Roadmap Sync:** Synchronized `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CITATION.cff`, `data/DATA_MANIFEST.md`, `docs/protocol/`, and `docs/theory/` to `v0.3.0` post-Stage-1 certified ceilings.

---

## [0.2.0] - 2026-12-07

### Added
- **Certified Classical Physics Baselines (17 Papers / 27 Solvers):** Full zero-ML classical benchmark suite organized into 5 semantic physics modules under `src/allostery/classical/` (`graph_diffusion.py`, `elastic_networks.py`, `percolation_rigidity.py`, `cavity_geometry.py`, `conformational_modes.py`) plus shared utilities (`_shared.py`), unified runner (`scripts/run_classical_baselines.py`), and 1-to-1 mirrored unit tests (`tests/allostery/test_classical_*.py`).
- **Living Classical Benchmark Report & Compact Machine-Verifiable Ledger:** Consolidated [experiments/benchmarks/classical_physics.md](experiments/benchmarks/classical_physics.md) backed by 3 compact summary JSONs (`< 250 KB` each) in `experiments/results/` (`classical_tier1_summary.json`, `classical_tier1_comparisons.json`, `classical_tier1_ablations.json`) and permanent falsification entries (`NR-000`–`NR-003`) in [experiments/negative_results.md](experiments/negative_results.md).
- **ML Baselines Package Skeleton:** Added `src/allostery/ml/` for upcoming supervised Track B-ML baselines.
- **Repository Governance & Community Health Metadata:** Added `CITATION.cff` (CFF 1.2.0), `CHANGELOG.md` (Keep a Changelog 1.1.0), structured YAML GitHub Issue Forms (`.github/ISSUE_TEMPLATE/`), and permanent agent/hygiene governance rules (`AGENTS.md`, `.agents/rules/`, and automated CI hygiene enforcement).
- **Canonical Bibliography Location:** Consolidated the canonical BibTeX bibliography at [docs/references.bib](docs/references.bib).

### Changed
- **`evalpipe` Protocol v3.1 Hardening (`HARNESS_VERSION = 0.2.0`):**
  - Updated size-neutral pocket scoring exponent to `beta = 0.5` and standardized `Top-K` hit-rate threshold to `JI >= 0.25`.
  - Upgraded Control 2A null from i.i.d. residue sampling to spatially coherent surface-patch sampling at matched orthosteric distance.
  - Hardened Average Precision (`PR-AUC`) with tie-averaged ranking to prevent deterministic sort-order bias on constant or tied scores.
  - Certified all 29 zero-ML solvers (`27` classical physics + `2` sanity controls) for `SE(3)` rigid-body and residue-permutation invariance.
- **Clean Shared vs. Local Workspace Boundary:** Separated personal helper utilities into gitignored `.local/` and local external biophysical binaries into gitignored `.tools/`; relocated bulky raw per-solver JSON runs to gitignored `outputs/benchmarks/classical/`.
- **Documentation & PR Template Overhaul:** Upgraded `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `data/DATA_MANIFEST.md`, `submissions/README.md`, and all `docs/` files to reflect `0.2.0` architecture, verified classical ceilings, and portable repo-relative links.

---

## [0.1.0] - 2026-12-06

### Added
- **Locked 4-Tier Benchmark Suite:** SHA-256 locked manifests (`tier1_dev`: 19, `tier2a_checkpoint`: 11, `tier2b_holdout`: 12, `tier3_challenge`: 7) with verified `0 / 863` cross-tier homology leakage (`max_seq_id = 0.219 < 0.30`, `max_tm = 0.497 < 0.50`).
- **Initial `evalpipe` Harness (`src/evalpipe/`):** Blind evaluation runner, canonical `AllostericSolver` Dual-Track contract, holdout anti-peeking guards, resolution-tier hygiene (`R1`/`R2`/`R3`), size-invariant projection, statistical comparison CLI, and collaborator sandbox (`submissions/_template/`).
- **First-Principles Scientific Documentation (`docs/`):** Challenge scope, target structural dossier, biochemical first principles, allostery structural atlas, literature synthesis, quantum biophysics roadmap, benchmark design SOP, discovery workflow, and evaluation protocol.

[Unreleased]: https://github.com/George930502/Allosteric-Sites/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/George930502/Allosteric-Sites/releases/tag/v0.1.0
