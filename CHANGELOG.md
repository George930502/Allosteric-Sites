# Changelog

All notable changes to **Allosteric Sites** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Milestone — Frozen Scientific-Neutral Benchmark & 5-Paradigm Evaluation Platform
- **Stable Public Contract (`v1.0.0`):** Freezes the Stage-1 scientific-neutral benchmark suite, blind evaluation harness, collaborator sandbox (`submissions/`), and 10-Factor Policy-as-Code CI governance as the stable foundation for Stage-2+ novel method development (`v1.1.0+`).
- **Frozen Internal Scientific Provenance (Zero Baseline Re-Runs):** Preserves immutable internal provenance constants (`evalpipe 0.6.0` / `Protocol v3.5` / SHA-256 locked `v1.3` 5-manifest 89-target benchmark suite / Pydantic schema `v4.0.0` 29 compact result ledgers covering all `44` active certified baselines + `6` quarantined PAVA ablations across all `5` MECE paradigms).

### Fixed
- **CI Determinism & Node 24 Runtime Parity:** Disabled ANSI color styling in the shared `CliRunner` test fixture (`NO_COLOR=1`, `TERM=dumb`) with an explicit `GITHUB_ACTIONS=true` regression test in [tests/evalpipe/test_cli.py](tests/evalpipe/test_cli.py), upgraded GitHub Actions workflow actions to native Node 24 (`actions/checkout@v7`, `actions/setup-python@v7`, `astral-sh/setup-uv@v10.4.2`), pinned single-threaded BLAS (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), and aligned the CI sdist `.env.example` check with `.gitignore`.

---

## [0.8.0] - 2026-12-20

### Added
- **Formal 5th Paradigm (`quantum`) & Tier-1 Pure Quantum Baseline (`src/allostery/quantum/quantum_walks.py`):**
  - Onboarded `ctqw_rin_mohtashim` (Mohtashim, Sajjan & Kais 2026, *J. Am. Chem. Soc.* `148(27):29206–29219`, DOI `10.1021/jacs.6c08053`) with biological-order full-assembly canonical RIN construction, exact degenerate-eigenspace orthogonal projector pinching and $N \times N$ time-averaged transition matrix $T^{(Q)}_{ij}$, native superconducting `{"rz", "sx", "x", "cx"}` circuit synthesis (`K <= 16` live Qiskit/Aer equivalence verified in [tests/allostery/test_quantum_quantum_walks.py](tests/allostery/test_quantum_quantum_walks.py)), and separated elementary `data_loading_2q_gates` / `evolution_2q_gates` accounting (`opaque_multi_qubit_unitary = False`, `hardware_tier = "5B_Early_FTQC"`).
  - Certified on `v1.3`: `tier1_dev` `PR-AUC = 0.0606` (`AUROC = 0.5165`, exact `R1 = R2 = R3` invariance, `0.00e+00` score & `connectivity_matrix` drift) and `aux_kinase_allostery` `PR-AUC = 0.1245` (`2.05×` lift, `Top-5 = 22.2%`).
- **Quantum-Inspired Classical Track A Baseline (`src/allostery/classical/graph_diffusion.py`):** Onboarded `qdgp_saarinen` (Saarinen et al. 2024, *Bioinformatics* `40(8):btae513`, classical `expm_multiply` CTQW), certified at `PR-AUC = 0.0337` on `tier1_dev` and `0.0901` on `aux_kinase_allostery`.
- **`evalpipe 0.6.0` (`Protocol v3.5`) Modularization & 5-Paradigm Quantum-Ready Harness (`src/evalpipe/`):**
  - Modularized `src/evalpipe/` into `21` cleanly decoupled modules—adding `_version.py`, `_validation.py`, `connectivity.py` (5-axis $N \times N$ validation, Kirchhoff CFB, Rice $R^2$, distance-stratified & nonparametric-residualized Axis 3 anti-proximity gate, Axis 5 comparison), `invariance.py` (Two-Stage Quantum Invariance `strict_deterministic` + `hardware_two_stage`, `connectivity_matrix` `SE(3)+Permutation` invariance, overflow-safe Spearman), and public collaborator test kit `testing.py`.
  - Expanded `SolverMetadata` to MECE 5-Paradigm `TaxonomyGroup`, 12-value `HybridSubtype` (`H-CC`..`H-CMDQ`), 6-value `HardwareTier`, 8-value `QuantumExecutionMode`, `coarsening_regime`, 3-mode liveness watchdog (`cpu_progress` | `gpu_simulator` | `wall_clock`), Studentized Annular Contrast `H*_ann` specificity calibration, and strict Pydantic schema `v4.0.0` panel-separated compact distillation models (`Distilled*`).
- **Locked `v1.3` 5-Manifest Benchmark Suite (`89` Entries, `5/5` SHA-256 Locked, `data/benchmarks/`):**
  - Upgraded `tier1_dev` (`n = 27`: `17` preformed, `10` cryptic, `27/27` unique clusters), sealed `tier2_holdout` (`n = 26`), and `tier3_challenge` (`n = 7`); rebuilt resolution- and size-matched `aux_rigid_negatives` (`n = 11`, `MWU p = 0.8844`); added peer-reviewed human kinase generalizability panel `aux_kinase_allostery` (`n = 18`, `5` KLIFS groups, `0` Tier 3 overlap) with `0 / 1,733` cross-tier leakage; refreshed the `27/27` `R1` structural atlas ([data/structures/tier1_allostery_atlas.json](data/structures/tier1_allostery_atlas.json)).
- **Schema `v4.0.0` Panel-Separated Result Ledgers, Living Reports, `docs/adr/` & `experiments/research/`:**
  - Added mandatory 5th living paradigm report [experiments/benchmarks/quantum.md](experiments/benchmarks/quantum.md), refreshed all `4` existing paradigm reports + [experiments/README.md](experiments/README.md), and published `29` schema `v4.0.0` `<= 250 KiB` JSON ledgers under `experiments/results/` (uniform `*_tier1_leakage_comparisons.json`, dedicated 5-paradigm `*_aux_rigid_specificity.json`, R2/R3-only `*_tier1_ablations.json`, and [cross_paradigm_tier1_champions.json](experiments/results/cross_paradigm_tier1_champions.json)), plus `NR-008` in [experiments/negative_results.md](experiments/negative_results.md).
  - Created Architecture Decision Records ([docs/adr/README.md](docs/adr/README.md), `ADR-0001`–`ADR-0005`) and the Stage 2+ collaborative research workspace ([experiments/research/README.md](experiments/research/README.md), migrating and upgrading [quantum_solution_roadmap.md](experiments/research/quantum_solution_roadmap.md)).
  - Packaged [src/allostery/data/solver_provenance_catalog.json](src/allostery/data/solver_provenance_catalog.json) via Hatchling and exposed public read-only provenance accessors in `allostery.registry`.
- **10-Factor Policy-as-Code Governance, Tooling & CI Upgrades:**
  - Upgraded [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) with private-API AST isolation, zero-process-scar enforcement, cross-file version sync, schema `v4.0.0` provenance validation, automated MD-vs-JSON numeric SSOT parity, 100% BibTeX DOI traceability, and strict 1-to-1 test mirroring across `evalpipe` (`21`), `allostery` (`16`), `scripts` (`6`), and `submissions/*/test_solver.py`.
  - Added `scripts/fetch_structures.py --prune` (`make prune-structures`), `scripts/run_benchmarks.py --external-solver` and `--allow-dirty`, `[project.optional-dependencies].quantum` (`qiskit`, `qiskit-aer`), `make format-check`, `--verify-invariance` in `make demo-eval`, and expanded GitHub Actions CI to Python `3.11` & `3.13` plus a dedicated `quantum-circuit-tests` job.

### Changed
- **Semantic Package Reorganization & Single-Source Registry (`src/allostery/`):** Renamed `classical/_shared.py` → `classical/_physics_math.py`, `dl/plm_foundation.py` → `dl/foundation_models.py`, and `_learned_shared.py` → `_ml_runtime.py`; exposed `allostery.__version__ = "0.8.0"`; derived all 5 subpackage registries dynamically from `allostery.registry`; aligned template test at [submissions/_template/test_solver.py](submissions/_template/test_solver.py) using public `evalpipe.testing`.
- **Quarantined PAVA Ablations & `mef_allosite` Reclassification:** Moved the `6` wrapper-added PAVA distance-detrended companion solvers into `allostery.registry.ablation_registry` (`include_ablations=False`) so they do not inflate `m_global = 42`, and forensically reclassified `mef_allosite` from `H-MD` to `H-CMD` based on official AutoGluon ensemble weights.
- **Full `v1.3` Canonical Bibliography Sync ([docs/references.bib](docs/references.bib)):** Fixed verified BibTeX errata, title punctuation, and duplicate-author blemishes, removed `13` orphaned legacy PDB entries pruned from `v1.2`, and added CrossRef/RCSB-verified entries achieving 100% DOI coverage of [docs/background/benchmark_target_catalog.md](docs/background/benchmark_target_catalog.md).
- **Diátaxis Onboarding & Documentation SSOT Overhaul:** Streamlined [README.md](README.md), [submissions/README.md](submissions/README.md) (3-step quickstart & full CLI reference first), [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) (collapsible ML & Quantum sections), [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md), `docs/protocol/`, `docs/background/`, and `docs/theory/`—standardizing `250 KiB (256,000 bytes)`, documenting native Linux `uv + micromamba` compute (demoting Docker polling to legacy optional fallback), and removing duplicated volatile metrics and internal process jargon.

### Fixed
- **Benchmark Manifest Curation Repairs (`v1.3`):** Pruned homologous/invalid legacy targets (`1B4A_1B4B_ARG`, `7DE1_7UXZ_GKP`, defective rigid negatives `9FHY`/`8BEZ`/`1QL0`), restored symmetric `1YGY_3DC2_SER` (`2 → 4` sites) and covalent `1E2X_1H9G_COA` atom unions, deduplicated `1NB4_2DXS_JTP` orthosteric anchors, and fixed `KIN_SRC` / `KIN_IGF1R` auxiliary kinase annotations.
- **Harness, Hygiene & Statistical Fixes (`src/evalpipe/`):** Repaired `naive_proximity` oligomeric distance calculation (unlocking `bond_to_bond_track_a` superiority vs. `naive_proximity`), fixed block-tie medoid selection, `N1`/`N2` `eps_matrix` construction, fixed-denominator crash accounting, directional Wilcoxon `r_rb` clamping, attractive `R3` non-covalent energies, full `MSE/SEC/PYL/SEP/TPO/PTR` modified-residue remapping, Axis-2 centered PR & rank-1 guards, disconnected CFB zero-flow, permutation-invariant specificity calibration, and overflow-safe Spearman correlation.
- **Baseline Fidelity & Invariance Fixes (`src/allostery/`):** Repaired `unisite_3d` native `R3` Cα backbone support and nearest-32 canonical tie-breaking, `essa_fpocket` official ProDy rounding and `LHD` tie-breaking, `seq2pocket`/`seq2pocket_cbs` `.eval()` determinism and spatial smoother gating, `sbsmma` exact Hinsen (2000) springs and per-site oligomer clamping, `bond_to_bond` source-edge exclusion and insertion-code parsing, `mef_allosite` deterministic volume RNG alignment, $C_n/D_n$ degenerate-multiplet $O(d)$ invariance, removal of silent `R3` fallbacks, and measured `raw_native_se3_drift` disclosure across all canonicalized solvers.

### Removed
- **Published-Formula Purity Retirements (`NR-008`):** Permanently retired `proflex_rigidity` (`ProFlexRigiditySolver`) and `stt_kirchhoff_compliance` (`STTKirchhoffComplianceSolver`) from `src/allostery/` (`44` active baselines total, `m_global = 42` active non-control baselines; permanently guarded in [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) and logged in [experiments/negative_results.md](experiments/negative_results.md)).
- **Dead Shims & One-Time Migration Debt:** Removed `evalpipe` legacy compatibility facades (`from_legacy_051`, `runner.__getattr__`), unused `canonicalize=` / `timeout=` solver kwargs, legacy `list_solver_names` / `get_solver_class` registry aliases, completed one-time `v1.2 → v1.3` migration code in `scripts/build_manifests.py`, and superseded `docs/theory/quantum_biophysics_roadmap.md` (migrated to [experiments/research/quantum_solution_roadmap.md](experiments/research/quantum_solution_roadmap.md)).

---

## [0.7.0] - 2026-12-16

### Added
- **`evalpipe 0.5.1` 5-Module Runtime Decomposition & Remote-QPU Readiness (`src/evalpipe/`):** Split the monolithic runner into five focused modules—`runner.py`, `watchdog.py` (thread-safe `contextvars` timeout plumbing plus Stage-2+ `liveness_mode="wall_clock"` opt-in for remote cloud QPU queues alongside default `cpu_progress`), `specificity.py`, `exporter.py` (complete ground-truth-free export parity including `sequence`, `residue_comps`, `cb_coords`, `ca_neighbors_10a`, `heavy_atoms`, and `eps_matrix`), and `scaffold.py` (aligned 1-to-1 with `submissions/_template/` and `test_solver.py`).
- **Centralized Core Registry & Shared Helpers (`src/allostery/`):** Added `src/allostery/_shared.py` and `src/allostery/registry.py` providing a single canonical solver registry across all `50` active `v1.2` baselines, alongside clean-checkout SHA-256 deterministic parity fixes across all `21/21` classical/zero-ML solvers.
- **Unified Benchmark Orchestrator (`scripts/run_benchmarks.py`):** Consolidated paradigm execution, distillation, and comparison workflows into a single CLI script replacing `run_{classical,learned,hybrid}_baselines.py`.
- **Strict CI-Enforced 1-to-1 Test Mirroring & Real-World Parity Verification (`tests/`):** Restructured `tests/` into strict 1-to-1 mirrored suites across `tests/evalpipe/` (`16` modules), `tests/allostery/` (`14` modules), and `tests/scripts/` (`6` modules, migrating `tests/reference/`), enforced automatically by `scripts/repo_hygiene_check.py`, with real-world `0.0`-drift smoke parity tests.
- **Dedicated Cross-Paradigm & Leakage Comparison Schemas (`experiments/results/`):** Extracted cross-paradigm champion comparisons into `experiments/results/cross_paradigm_champions.json` *(renamed to [cross_paradigm_tier1_champions.json](experiments/results/cross_paradigm_tier1_champions.json) in `0.8.0`)* and Deep Learning leakage subsets into [experiments/results/deep_learning_tier1_leakage_comparisons.json](experiments/results/deep_learning_tier1_leakage_comparisons.json), keeping every committed JSON under `<= 150 KB` (well below the `250 KB` CI cap).

### Changed
- **Repaired `v1.2` `tier1_dev` Biophysical Atlas (`25/25` `R1`, `data/structures/tier1_allostery_atlas.json`):** Fixed manifest `fallback_resolution_A` propagation in `scripts/profile_tier1_allostery.py` so all `25/25` targets parse at Tier `R1` (`0` `R2` downgrades) with `22/22` valid X-ray B-factors (`3` Cryo-EM strictly `False`), establishing `4` BH-FDR-significant (`q < 0.05`) apo→holo remodeling discriminants (`contact_loss_per_res`, `contact_net_per_res`, `delta_rmsd_A`, `contact_gain_per_res`) and `0` FDR-surviving univariate static-apo discriminants—strengthening the biophysical case for non-local, multi-scale Stage 2+ models.
- **SSOT Documentation Deduplication & 5 Semantic `docs/` Renames:** Eliminated cross-document boilerplate duplication across [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), [docs/README.md](docs/README.md), [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md), and [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md); semantically renamed five documentation files via `git mv`:
  - `docs/theory/allostery_first_principles_atlas.md` -> [docs/theory/tier1_biophysical_atlas.md](docs/theory/tier1_biophysical_atlas.md)
  - `docs/theory/biochemical_first_principles.md` -> [docs/theory/biophysical_foundations.md](docs/theory/biophysical_foundations.md)
  - `docs/theory/baseline_synthesis_and_open_problems.md` -> [docs/theory/baseline_findings_and_gaps.md](docs/theory/baseline_findings_and_gaps.md)
  - `docs/theory/literature_review_synthesis.md` -> [docs/theory/literature_survey.md](docs/theory/literature_survey.md)
  - `docs/background/target_structural_dossier.md` -> [docs/background/benchmark_target_catalog.md](docs/background/benchmark_target_catalog.md)
- **Complete Canonical Bibliography Overhaul ([docs/references.bib](docs/references.bib)):** Rebuilt and deduplicated `docs/references.bib` (`240 -> 237` verified entries, `0` duplicates, `0` `[BIB]` CI violations)—resolving all `15` semantic duplicate pairs, removing retracted and unrelated orphaned entries, fixing all non-ASCII keys, unescaped `&`, invalid `@article` `booktitle` fields, reversed-initial author entries, malformed journal strings, self-range pages, and year/DOI gaps, and adding all `31` missing cited papers (`6` Challenge seeds, `18` primary RCSB papers for `tier1_dev` `#1`–`#10`, and `7` Hybrid literature methods).
- **CI, Packaging & Hygiene Hardening:** Hardened `.github/workflows/ci.yml`, `Makefile`, `pyproject.toml`, `.gitignore`, and `scripts/repo_hygiene_check.py` (strict BibTeX validation, 1-to-1 test mirroring, private-hostname/jargon bans, global binary-extension ignores, and `submissions/` included in `testpaths`).

### Fixed
- **Documentation & Scientific Accuracy Fixes:** Resolved all `4` stale `OLS co-gate` claims (`README.md`, `ARCHITECTURE.md`, `docs/README.md` -> nonparametric prevalence-neutrality co-gate), fixed PDZ3 `25-fold -> 21-fold` (Petit et al. 2009), fixed broken `"Secondary Objective 4.2"` cross-references (`challenge_statement_and_scope.md` §2.2), aligned submission unit-test naming on `test_solver.py`, documented 3 transparent `v1.2` cosmetic manifest notes in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md) (required structure footprint `147.69 MB`), and repaired broken historical links in prior `CHANGELOG.md` entries.

### Removed
- **Orphaned & Duplicated Artifacts:** Removed orphaned `data/structures/{biochemical_profiles,pdb_metadata}.json`, unused `data/{cache,downloads}/.gitkeep`, duplicated `experiments/results/rigid_negatives_calibration.json` (data remains canonical inside each paradigm's `*_tier1_ablations.json`), legacy per-paradigm runner scripts `scripts/run_{classical,learned,hybrid}_baselines.py`, and all private hostnames and personal harness references from public documentation.

---

## [0.6.0] - 2026-12-16

### Added
- **`evalpipe 0.5.0` (`Protocol v3.4`) Fairness, Watchdog & Resolution Upgrades (`src/evalpipe/`):** Replaced the hard `900 s` wall-clock timeout with a **CPU-progress liveness watchdog** (`300 s` zero-CPU stall timeout / `7,200 s` active compute ceiling, tracking `failed_stall` and `failed_compute_ceiling` separately and propagating timeouts via `resolve_solver_timeout_sec()`), upgraded superiority testing to one-sided Wilcoxon superiority $p$-values with dual `m_paradigm` + `m_global = 48` Holm–Bonferroni and cluster-collapsed `n_eff = 24` reporting, added homo-oligomer **symmetry-collapsed `Top-5`** pocket projection (`project_symmetry_collapsed_top5_sites`), native discrete pocket level-set extraction (`extract_native_discrete_pocket_sites`), Hazen midpoint probit normal-scores, synthetic **`R1 -> R2` backbone+Cβ degradation** (`degrade_structure_to_r2`) alongside `R1 -> R3`, and single-patch symmetry-preserving Control 2A null with `ortho_buffer_A = 0.0`.
- **Locked `v1.2` 4-Tier Benchmark Suite (`71` Entries, `4/4` SHA-256 Locked, `data/benchmarks/`):** Upgraded all 4 manifests to `v1.2` with `0 / 1,773` cross-tier leakage (`max_seq_id = 0.2727 < 0.30`, `max_tm_score = 0.4199 < 0.50`): `tier1_dev` (`n = 25`: `16` preformed, `9` cryptic `36.0%`, `14` oligomeric `56.0%`, `24` effective CATH/Pfam clusters, med `612 aa`, SHA-256 `72a21818...`), `tier2_holdout` (`n = 25`: `17` preformed, `8` cryptic `32.0%`, `13` oligomeric `52.0%`, med `549.0 aa`, SHA-256 `5098f311...`; sealed one-shot), `tier3_challenge` (`n = 7`), and upgraded `aux_rigid_negatives` (`n = 14`: `12/14 = 85.7%` `Asm1` oligomers, med `776.0 aa`, max RMSD `0.4394 Å`, SHA-256 `735dfc79...`).
- **Complete 50-Solver `v1.2` Benchmark Certification & `NR-007`:** Achieved **`1,250 / 1,250 ok` (`0` failures)** and **`50 / 50` `SE(3) + Permutation` invariance PASS (`<= 6.28e-11`)** across all `50` active baselines (`25` Classical [`11` Track A + `14` Track B] + `2` Sanity Controls + `3` Traditional ML + `13` Pure DL + `7` Formal Hybrid; `48` non-control -> `m_global = 48`). Confirmed **`0 / 48 SUPERIOR`** against Track B Classical #1 (`pykvfinder = 0.1468`) on Full, `L2/L3-clean`, and `Strict-L0` subsets, with **`af2bind`** (`0.1933`, highest `AUROC = 0.7452`, `22/25` `L2/L3 = 0.1820`, `Size-Resid SepAUROC = 0.7714`) earning the sole within-paradigm `SUPERIOR` verdict against secondary Voronoi reference `fpocket_volume` (`p_Holm = 0.0271`, `p_Holm_global = 0.1002`). Refreshed all 4 living reports in `experiments/benchmarks/`, compact `<= 250 KB` JSONs in `experiments/results/`, and permanent falsification entry **`NR-007`** in [experiments/negative_results.md](experiments/negative_results.md).

### Changed
- **`allopred` (`H-CM`) Parallel ANM Acceleration (`src/allostery/hybrid/learned_hybrid.py`):** Parallelized per-pocket ProDy ANM perturbation scoring via `ProcessPoolExecutor` with single-threaded BLAS/OpenMP worker pinning (`ALLOPRED_WORKERS`) and parent ANM release, eliminating all large-assembly timeouts (`25/25 ok`, `PR-AUC = 0.1189`, `Top-5 = 28.0%`).
- **Full `v0.6.0` / `v1.2` / Protocol `v3.4` Documentation, Bibliography & Governance Sync:** Expanded [docs/references.bib](docs/references.bib), corrected `apop` citation (Kumar, Kaynak, Dorman, Doruker & Jernigan 2023, *Bioinformatics* `btad275`), and synchronized documentation to `v0.6.0` / `evalpipe 0.5.0` / Protocol `v3.4` / `v1.2`.

### Fixed
- **Four Wrapper Fidelity Fixes (`src/allostery/`):**
  1. **`vn_egnn` (`dl/geometric_gnn.py`):** Emitted raw DiceLoss segmentation logits matching official `BindingSitesWrapper.forward()` instead of `float32` `torch.sigmoid()`, eliminating `< -88.72` underflow collapses (`9/25` failures in `v1.1` -> `25/25 ok`, `PR-AUC = 0.1294`).
  2. **`frustratometer_awsem` (`classical/percolation_rigidity.py`):** Inverted upstream `write_5adens` placeholder chain IDs (`PDB_CHAIN_IDS[k] -> sorted_pdb_chains[k]`) on non-sequential multi-chain assemblies.
  3. **`fpocket` (`ml/pocket_descriptors.py`):** Added negative-PLS background sentinel (`min(pocket_scores) - 1.0` when any pocket has `p_score <= 0.0`) so negative `HEADER 0` PLS pockets are not clipped into non-pocket `0.0` background.
  4. **`ifsite` (`hybrid/learned_hybrid.py`) & `bindembed21` (`dl/plm_foundation.py`):** Enforced strict `reconstruct_missing_nc=False` backbone guard for `ifsite` `R3` compliance and updated explicit `training_source="PLM_ProtT5_BioLiP_DevSet1014"` on `bindembed21`.

### Removed
- **Published-Formula Purity Retirements (`bio3d_nma_cna` & `encom_nrgten`, `NR-007`):** Permanently retired `Bio3DNMACNASolver` (`bio3d_nma_cna`) and `EnCoMNRGTENSolver` (`encom_nrgten`) from `src/allostery/` because neither upstream package publishes an allosteric site scoring formula (reducing active solvers from `52` to `50` and non-control `m_global` from `50` to `48`; full forensic post-mortem recorded in [experiments/negative_results.md](experiments/negative_results.md) `NR-007`).

---

## [0.5.0] - 2026-12-14

### Added
- **`evalpipe 0.4.0` (`Protocol v3.3`) Adversarial Fairness Remediations (`src/evalpipe/`):** Resolved all `21` audited harness defects (`5 CRITICAL`, `10 HIGH`, `6 MEDIUM`), including manifest `fallback_resolution_A` propagation fixing silent `_asm1.cif -> R3` misclassification, native `evalpipe specificity` with Within-Protein Spatial Null-Z ($Z_{\text{spatial}}$) + `log(N_surf)` residualization + seeded `N/A (seed_required)` + 12-residue BFS pseudo-seed diagnostic, per-instance `(chain, resseq, comp)` multi-ligand Kabsch `DCA`/`DCC`, uniform `900.0 s` timeout across all solvers and null/invariance loops, distal-only variance check, unified `n_failed` (`status != "ok"`), locked `score_cohesion_sigma = 1.4` + uniform `n_surf` probit + persistent chain interleaving, dual `m_paradigm` + `m_global = 50` Holm–Bonferroni, `L1_HOMOLOG` Strict-L0 + `post-2010` temporal proxy, `len(ts) >= 3` site matching, secondary-site negative masking, symmetrical 4th-paradigm `hybrid` promotion (`HybridSubtype`), tolerance-aware `opposite_sign_cancellation < -0.03`, Control 2A nearest-ortho distance & per-site BFS patches, `ca_dist <= 4.5 Å` backbone guard, and cleared `cif_path` on synthetic SE(3)/R3 structures.
- **Locked `v1.1` 4-Tier Benchmark Suite (`71` Entries, `4/4` SHA-256 Locked, `data/benchmarks/`):** Pruned `14/25` defective `v1.0` `tier1_dev` entries and `7/14` defective/undersized `aux_rigid_negatives` (including allosteric serpin `6I7U`), fixed `7` systemic `scripts/build_manifests.py` curation bugs, and applied Weighted MIS deduplication (`<= 2,200 aa` cap) to lock `v1.1`: `25` `tier1_dev` (`14` preformed, `11` cryptic, `5` Cryo-EM) + `25` `tier2_holdout` (`15` preformed, `10` cryptic, `6` Cryo-EM; sealed one-shot) + `7` `tier3_challenge` + `14` size-matched `aux_rigid_negatives` (`50.0%` oligomeric, med `353 aa`), with `0 / 1,773` cross-tier leakage (`max_seq_id = 0.2541`, `max_tm_score = 0.4930`), pooled `MDE = 0.404`, and `93.4%` power at $d = 0.5$.
- **Five New Certified Baselines (`src/allostery/`):** Onboarded zero-ML `H-CC` hybrids **`apop`** (`PR-AUC = 0.1550`, #1 zero-ML solver overall) and **`essa_fpocket`** (`0.1098`) in `src/allostery/hybrid/classical_hybrid.py`, plus external-GPU-inferred **`deeppocket`** (`H-CD`, `0.1477`, #1 `max-JI@5 = 0.2034`), **`mef_allosite`** (`H-MD`, `0.1122`) in `src/allostery/hybrid/learned_hybrid.py`, and Pure DL **`af2bind`** (`0.1277`, `23/25` ZL `0.1308`) in `src/allostery/dl/plm_foundation.py`, alongside hybrid runner `scripts/run_hybrid_baselines.py` *(consolidated into [scripts/run_benchmarks.py](scripts/run_benchmarks.py) in `0.7.0`)*.
- **Unified 52-Solver `v1.1` Certification, 42-Paper Hybrid Synthesis & `NR-006`:** Certified all **52 active `v1.1` solvers** (`26` Pure Classical + `2` Controls, `3` Traditional ML, `13` Deep Learning, `8` Hybrid; `52/52` `SE(3) + Permutation` invariant; `0/50` `SUPERIOR` vs `pykvfinder = 0.1260`) across all 4 symmetric living reports in `experiments/benchmarks/`, compact `<= 250 KB` JSONs in `experiments/results/`, permanent post-mortem `NR-006` in [experiments/negative_results.md](experiments/negative_results.md), refreshed `v1.1` `tier1_dev` structural atlas ([docs/theory/tier1_biophysical_atlas.md](docs/theory/tier1_biophysical_atlas.md)), 42-paper Hybrid literature synthesis + 5 Open Problems, and [docs/references.bib](docs/references.bib).

### Changed
- **Symmetric 4-Paradigm Hybrid Naming (`cross_paradigm -> hybrid`):** Promoted `hybrid` symmetrically in `evalpipe 0.4.0` (`H-CC`, `H-CM`, `H-CD`, `H-MD`), reclassified `bio3d_nma_cna` from Classical to `hybrid (H-CC)`, renamed `src/allostery/hybrid/cross_paradigm.py` -> `src/allostery/hybrid/learned_hybrid.py`, and renamed `experiments/benchmarks/cross_paradigm_reference.md` -> [experiments/benchmarks/hybrid_methods.md](experiments/benchmarks/hybrid_methods.md) and `experiments/results/cross_paradigm_tier1_*.json` -> `experiments/results/hybrid_tier1_*.json`.
- **Full SSOT Documentation & Governance Overhaul:** Synchronized root files, `.github/` templates, `submissions/`, `experiments/`, and `docs/` to `v0.5.0` / `evalpipe 0.4.0` / Protocol `v3.3` / locked `v1.1`.
- **Clean GitHub vs. Local Workspace Boundary:** Excluded personal coding-agent files from Git tracking and upgraded [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) to guard against retired identifiers and untracked boundary leaks.

### Fixed
- **Bibliographic Corrections:** Corrected `deepallo` (*Bioinformatics* 2025, `10.1093/bioinformatics/btaf294`, `ASD2023`) and `ifsite` (*Journal of Cheminformatics* 2024, `10.1186/s13321-024-00821-4`) citations in living reports and [docs/references.bib](docs/references.bib).

### Removed
- **Disqualified & Deprecated Dead Code:** Permanently removed `src/allostery/classical/conformational_modes.py` (`STRESS` / `binding_leverage_stress`, disqualified -> `NR-006`), `CoVibAllAtomZigZagFPocketSolver` (`NR-004`), and retired quarantined `cross_paradigm` alias/code paths in `src/evalpipe/`.
- **Empty Stage 2–6 Placeholder Packages:** Removed empty stub directories `src/allostery/{quantum,coarsening,hardware,interpret}/` until Stage 2 implementation begins.

---

## [0.4.0] - 2026-12-12

### Added
- **`evalpipe 0.3.0` (`Protocol v3.2`) Adversarial Fairness & 4-Group Taxonomy (`src/evalpipe/`):** Implemented `12` audited fairness upgrades, including two-pass Holm–Bonferroni multiplicity correction, 4-group taxonomy (`classical`, `traditional_ml`, `deep_learning`, `cross_paradigm`), monotone-invariant Van der Waerden probit normal-scores projection (`score_cohesion_sigma = 1.0`) with chain-interleaved homodimer tie-breaking, distance-shell (`±5 Å`) contiguous BFS surface-patch `p_primary`, orthosteric-masked `N4`, multi-site `allosteric_sites` + Kabsch-aligned `DCA <= 4.0 Å` / `DCC <= 10.0 Å`, uniform `900.0 s` `SIGALRM` timeouts (`status="timeout"` / `"failed_degenerate"`), and zero `rsasa_array` on Tier `R3`.
- **Locked `v1.0` 4-Tier Benchmark Suite (`data/benchmarks/`) & Reproducible Builder:** Built and SHA-256 locked (`4/4` manifests, `0 / 1,727` cross-tier leakage, `max_seq_id = 0.2923 < 0.30`, `max_tm_score = 0.4592 < 0.50`, `0` PDB-chain CATH/Pfam/ECOD overlaps) the superfamily-unique `v1.0` suite: `tier1_dev.json` (`n = 25`: `18` preformed, `7` cryptic, `5` Cryo-EM), `tier2_holdout.json` (`n = 24`: `18` preformed, `6` cryptic, `6` Cryo-EM), `tier3_challenge.json` (`n = 7`), and `aux_rigid_negatives.json` (`n = 14`), backed by the self-contained 8-Gate hourglass builder ([scripts/build_manifests.py](scripts/build_manifests.py)) and refreshed `v1.0` `tier1_dev` (`n = 25`) structural atlas ([data/structures/tier1_allostery_atlas.json](data/structures/tier1_allostery_atlas.json), [docs/theory/tier1_biophysical_atlas.md](docs/theory/tier1_biophysical_atlas.md)).
- **New Pure Classical Baselines (`src/allostery/classical/`):** Onboarded `BindingLeverageSolver` (`binding_leverage_stress`, Mitternacht 2011 / `STRESS` 2016 in `conformational_modes.py`), `GNMTransferEntropySolver` (`gnm_transfer_entropy`, Hacisuleyman & Erman 2017 / Fasshauer 2026 in `elastic_networks.py`), and pure geometric Voronoi volume `FPocketVolumeSolver` (`fpocket_volume` in `cavity_geometry.py`).
- **New Pure Deep Learning Families (`5` Variants, `src/allostery/dl/`):** Onboarded `KalasantySolver` and `PUResNetSolver` (`voxel_cnn.py`), `UniSite3DSolver` (`geometric_gnn.py`), and `UniSite1DSolver`, `Seq2PocketSolver`, and `Seq2PocketCBSSolver` (`plm_foundation.py`).
- **Complete `v1.0` 4-Paradigm Living Reports, Compact JSONs & Field Synthesis:** Executed all `48` certified baselines (`30` Pure Classical, `3` Pure Traditional ML, `12` Pure Deep Learning, `3` Quarantined Cross-Paradigm) on `v1.0` `tier1_dev` (`n = 25`), synthetic `R1 -> R3`, and `aux_rigid_negatives` (`n = 14`). Published [classical_physics.md](experiments/benchmarks/classical_physics.md), [traditional_ml.md](experiments/benchmarks/traditional_ml.md), [deep_learning.md](experiments/benchmarks/deep_learning.md), `experiments/benchmarks/cross_paradigm_reference.md` *(renamed to [hybrid_methods.md](experiments/benchmarks/hybrid_methods.md) in `0.5.0`)*, compact `< 250 KB` summary/comparison/ablation JSONs *(including `rigid_negatives_calibration.json`, superseded by per-paradigm `*_tier1_ablations.json` in `0.7.0`)*, [baseline_findings_and_gaps.md](docs/theory/baseline_findings_and_gaps.md), permanent falsification entry `NR-005` in [experiments/negative_results.md](experiments/negative_results.md), and expanded [docs/references.bib](docs/references.bib).

### Changed
- **Clean 4-Paradigm `src/allostery/` Package Layout & 1-to-1 Test Mirroring:** Refactored `src/allostery/` into cleanly decoupled sibling domains — `classical/`, `ml/pocket_descriptors.py`, `dl/{voxel_cnn,geometric_gnn,plm_foundation}.py`, `hybrid/cross_paradigm.py`, and `src/allostery/_learned_shared.py` — with strict 1-to-1 mirrored tests under `tests/allostery/` and runner `scripts/run_learned_baselines.py` *(consolidated into [scripts/run_benchmarks.py](scripts/run_benchmarks.py) in `0.7.0`)*.
- **Entry Surface, Protocol & Governance Sync:** Updated root docs, `pyproject.toml`, [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md), `.github/` templates, `submissions/`, `docs/`, and [experiments/README.md](experiments/README.md) to `v0.4.0`, `evalpipe 0.3.0` (`Protocol v3.2`), the `v1.0` 4-tier suite, and the 4-paradigm package layout.
- **Automated Stale-Reference Hygiene Guard (`scripts/repo_hygiene_check.py`):** Expanded CI hygiene checks to flag accidental regressions to removed legacy tier names, obsolete report/script paths, and relocated personal workflow notes.

### Fixed
- **Day-1 Fidelity & Taxonomy Purity Fixes (`NR-005`):** Reclassified PLS-trained `FPocketPocketScoreSolver` (`HEADER 0`) from Classical to Traditional ML, quarantined `COVIBPaperFaithfulSolver` out of the pure-classical registry, added $C_4$-safe Gram-Schmidt PCA canonicalization fallback, restored `PyKVFinderSolver` to official cavity volume, and enforced `r3_policy="unsupported"` on `IFSiteSolver` and `PocketMinerSolver`.
- **Bibliography Accuracy:** Fixed `Atilgan (2009)` DOI and `DeepAllo` journal/author metadata in [docs/references.bib](docs/references.bib).

### Removed
- **Obsolete `v0.2.1` Split & Compatibility Debt:** Removed `data/benchmarks/tier2a_checkpoint.json`, `data/benchmarks/tier2b_holdout.json`, and all legacy `tier2a`/`tier2b` compatibility aliases and tests across `src/evalpipe/` and `tests/evalpipe/`.
- **Legacy Monolithic ML Layout & Reports:** Removed superseded `experiments/benchmarks/ml_dl.md`, `experiments/results/ml_tier1_*.json`, `scripts/run_ml_baselines.py`, and old `src/allostery/ml/{_shared,pocket_ml,geometric_dl,plm_foundation,voxel_cnn}.py`.
- **Personal Workflow Extraction & Cache Cleanup:** Moved personal staged workflow checklist out of tracked `docs/protocol/` and cleaned orphaned `*.pyc` artifacts.

---

## [0.3.0] - 2026-12-08

### Added
- **Certified 11-Model Track B-ML Benchmark (`src/allostery/ml/`):** Implemented, audited (`11/11` canonicalized `SE(3) + Permutation` invariant), and benchmarked **11** peer-reviewed ML/DL baselines (`fpocket_drug_score`, `p2rank`, `allopred`, `pocketminer`, `pesto`, `grasp`, `vn_egnn`, `bindembed21`, `deepallo`, `cryptobench`, `ifsite`) with unified runner (`scripts/run_ml_baselines.py`) and 1-to-1 mirrored unit tests (`tests/allostery/test_ml_*.py`).
- **Living ML/DL Report, Compact Summaries & `NR-004`:** Published `experiments/benchmarks/ml_dl.md` *(superseded in `0.4.0`)* backed by compact `< 250 KB` JSONs with mandatory Full + Zero-Leakage co-reporting, dual raw-vs-canonicalized SE(3) drift disclosure, synthetic `R1 -> R3` ablation, and permanent falsification entry `NR-004` in [experiments/negative_results.md](experiments/negative_results.md).
- **Complete Baseline Bibliography:** Expanded [docs/references.bib](docs/references.bib) to cover all 17 Classical Physics and 11 ML/DL benchmark primary papers.

### Changed
- **`evalpipe 0.2.1` Leakage-Aware Contract & Subset Comparison:** Added `"ml_dl"` paradigm, optional `training_source` and `leakage_clean_targets` metadata fields to `SolverMetadata`, `B (Physics)` vs. `B (ML)` leaderboard labeling, and `--target-ids` / `--exclude-targets` subset filtering to `evalpipe compare` for native Full vs. Zero-Leakage ML/DL co-reporting.
- **Tool-Agnostic Shared Repo Boundary:** Isolated tool-specific personal agent configs in `.gitignore` and `scripts/repo_hygiene_check.py`.
- **Full Documentation & Roadmap Sync:** Synchronized `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CITATION.cff`, `data/DATA_MANIFEST.md`, `docs/protocol/`, and `docs/theory/` to `v0.3.0` post-Stage-1 certified ceilings.

---

## [0.2.0] - 2026-12-07

### Added
- **Certified Classical Physics Baselines (17 Papers / 27 Solvers):** Full zero-ML classical benchmark suite organized into 5 semantic physics modules under `src/allostery/classical/` (`graph_diffusion.py`, `elastic_networks.py`, `percolation_rigidity.py`, `cavity_geometry.py`, `conformational_modes.py`) plus shared utilities (`_shared.py`), unified runner (`scripts/run_classical_baselines.py`), and 1-to-1 mirrored unit tests (`tests/allostery/test_classical_*.py`).
- **Living Classical Benchmark Report & Compact Machine-Verifiable Ledger:** Consolidated [experiments/benchmarks/classical_physics.md](experiments/benchmarks/classical_physics.md) backed by 3 compact summary JSONs (`< 250 KB` each) in `experiments/results/` (`classical_tier1_summary.json`, `classical_tier1_comparisons.json`, `classical_tier1_ablations.json`) and permanent falsification entries (`NR-000`–`NR-003`) in [experiments/negative_results.md](experiments/negative_results.md).
- **ML Baselines Package Skeleton:** Added `src/allostery/ml/` for upcoming supervised Track B-ML baselines.
- **Repository Governance & Community Health Metadata:** Added `CITATION.cff` (CFF 1.2.0), `CHANGELOG.md` (Keep a Changelog 1.1.0), structured YAML GitHub Issue Forms (`.github/ISSUE_TEMPLATE/`), and automated CI hygiene enforcement.
- **Canonical Bibliography Location:** Consolidated the canonical BibTeX bibliography at [docs/references.bib](docs/references.bib).

### Changed
- **`evalpipe` Protocol v3.1 Hardening (`HARNESS_VERSION = 0.2.0`):**
  - Updated size-neutral pocket scoring exponent to `beta = 0.5` and standardized `Top-K` hit-rate threshold to `JI >= 0.25`.
  - Upgraded Control 2A null from i.i.d. residue sampling to spatially coherent surface-patch sampling at matched orthosteric distance.
  - Hardened Average Precision (`PR-AUC`) with tie-averaged ranking to prevent deterministic sort-order bias on constant or tied scores.
  - Certified all 29 zero-ML solvers (`27` classical physics + `2` sanity controls) for `SE(3)` rigid-body and residue-permutation invariance.
- **Clean Shared vs. Local Workspace Boundary:** Separated local external biophysical binaries into gitignored `.tools/`; relocated bulky raw per-solver JSON runs to gitignored `outputs/`.
- **Documentation & PR Template Overhaul:** Upgraded `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `data/DATA_MANIFEST.md`, `submissions/README.md`, and all `docs/` files to reflect `0.2.0` architecture, verified classical ceilings, and portable repo-relative links.

---

## [0.1.0] - 2026-12-06

### Added
- **Locked 4-Tier Benchmark Suite:** SHA-256 locked manifests (`tier1_dev`: 19, `tier2a_checkpoint`: 11, `tier2b_holdout`: 12, `tier3_challenge`: 7) with verified `0 / 863` cross-tier homology leakage (`max_seq_id = 0.219 < 0.30`, `max_tm = 0.497 < 0.50`).
- **Initial `evalpipe` Harness (`src/evalpipe/`):** Blind evaluation runner, canonical `AllostericSolver` Dual-Track contract, holdout anti-peeking guards, resolution-tier hygiene (`R1`/`R2`/`R3`), size-invariant projection, statistical comparison CLI, and collaborator sandbox (`submissions/_template/`).
- **First-Principles Scientific Documentation (`docs/`):** Challenge scope, target structural dossier, biochemical foundations, allostery structural atlas, literature survey, quantum biophysics roadmap, benchmark design SOP, and evaluation protocol.

[1.0.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.8.0...v1.0.0
[0.8.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/George930502/Allosteric-Sites/releases/tag/v0.1.0
