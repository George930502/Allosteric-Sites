# Changelog

All notable changes to **Allosteric Sites** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-16

### Added
- **`evalpipe 0.5.0` (`Protocol v3.4`) Fairness, Watchdog & Resolution Upgrades (`src/evalpipe/`):** Replaced the hard `900 s` wall-clock timeout with a **CPU-progress liveness watchdog** (`300 s` zero-CPU stall timeout / `7,200 s` active compute ceiling, tracking `failed_stall` and `failed_compute_ceiling` separately and propagating timeouts via `resolve_solver_timeout_sec()`), upgraded superiority testing to one-sided Wilcoxon superiority $p$-values with dual `m_paradigm` + `m_global = 48` Holm–Bonferroni and cluster-collapsed `n_eff = 24` reporting, added homo-oligomer **symmetry-collapsed `Top-5`** pocket projection (`project_symmetry_collapsed_top5_sites`), native discrete pocket level-set extraction (`extract_native_discrete_pocket_sites`), Hazen midpoint probit normal-scores, synthetic **`R1 -> R2` backbone+Cβ degradation** (`degrade_structure_to_r2`) alongside `R1 -> R3`, and single-patch symmetry-preserving Control 2A null with `ortho_buffer_A = 0.0`.
- **Locked `v1.2` 4-Tier Benchmark Suite (`71` Entries, `4/4` SHA-256 Locked, `data/benchmarks/`):** Upgraded all 4 manifests to `v1.2` with `0 / 1,773` cross-tier leakage (`max_seq_id = 0.2727 < 0.30`, `max_tm_score = 0.4199 < 0.50`): `tier1_dev` (`n = 25`: `16` preformed, `9` cryptic `36.0%`, `14` oligomeric `56.0%`, `24` effective CATH/Pfam clusters, med `612 aa`, SHA-256 `72a21818...`), `tier2_holdout` (`n = 25`: `17` preformed, `8` cryptic `32.0%`, `13` oligomeric `52.0%`, med `549.0 aa`, SHA-256 `5098f311...`; sealed one-shot), `tier3_challenge` (`n = 7`), and upgraded `aux_rigid_negatives` (`n = 14`: `12/14 = 85.7%` `Asm1` oligomers, med `776.0 aa`, max RMSD `0.4394 Å`, SHA-256 `735dfc79...`).
- **Complete 50-Solver Wave 3 `v1.2` Benchmark Certification & `NR-007`:** Achieved **`1,250 / 1,250 ok` (`0` failures)** and **`50 / 50` `SE(3) + Permutation` invariance PASS (`<= 6.28e-11`)** across all `50` active baselines (`25` Classical [`11` Track A + `14` Track B] + `2` Sanity Controls + `3` Traditional ML + `13` Pure DL + `7` Formal Hybrid; `48` non-control -> `m_global = 48`). Confirmed **`0 / 48 SUPERIOR`** against Track B Classical #1 (`pykvfinder = 0.1468`) on Full, `L2/L3-clean`, and `Strict-L0` subsets, with **`af2bind`** (`0.1933`, highest `AUROC = 0.7452`, `22/25` `L2/L3 = 0.1820`, `Size-Resid SepAUROC = 0.7714`) earning the sole within-paradigm `SUPERIOR` verdict against secondary Voronoi reference `fpocket_volume` (`p_Holm = 0.0271`, `p_Holm_global = 0.1002`). Refreshed all 4 living reports in `experiments/benchmarks/`, 13 compact `<= 250 KB` JSONs in `experiments/results/`, and permanent falsification entry **`NR-007`** in [experiments/negative_results.md](experiments/negative_results.md).

### Changed
- **`allopred` (`H-CM`) Option A Parallelization (`src/allostery/hybrid/learned_hybrid.py`):** Parallelized per-pocket ProDy ANM perturbation scoring via `ProcessPoolExecutor` with single-threaded BLAS/OpenMP worker pinning (`ALLOPRED_WORKERS`) and parent ANM release, eliminating all large-assembly timeouts (`25/25 ok`, `PR-AUC = 0.1189`, `Top-5 = 28.0%`).
- **Full `v0.6.0` / `v1.2` / Protocol `v3.4` Documentation, Bibliography & Governance Sync:** Expanded [docs/references.bib](docs/references.bib) to `240` verified entries (`0` duplicates), corrected `apop` citation (Kumar, Kaynak, Dorman, Doruker & Jernigan 2023, *Bioinformatics* `btad275`), and synchronized [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CITATION.cff](CITATION.cff), [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md), `.github/` templates, `submissions/`, `experiments/`, and all `docs/` files to `v0.6.0` / `evalpipe 0.5.0` / Protocol `v3.4` / `v1.2`.

### Fixed
- **`A-D2` Four Wrapper Fidelity Fixes (`src/allostery/`):**
  1. **`vn_egnn` (`dl/geometric_gnn.py`):** Emitted raw DiceLoss segmentation logits matching official `BindingSitesWrapper.forward()` instead of `float32` `torch.sigmoid()`, eliminating `< -88.72` underflow collapses (`9/25` failures in `v1.1` -> `25/25 ok`, `PR-AUC = 0.1294`).
  2. **`frustratometer_awsem` (`classical/percolation_rigidity.py`):** Inverted upstream `write_5adens` placeholder chain IDs (`PDB_CHAIN_IDS[k] -> sorted_pdb_chains[k]`) on non-sequential multi-chain assemblies.
  3. **`fpocket` (`ml/pocket_descriptors.py`):** Added negative-PLS background sentinel (`min(pocket_scores) - 1.0` when any pocket has `p_score <= 0.0`) so negative `HEADER 0` PLS pockets are not clipped into non-pocket `0.0` background.
  4. **`ifsite` (`hybrid/learned_hybrid.py`) & `bindembed21` (`dl/plm_foundation.py`):** Enforced strict `reconstruct_missing_nc=False` backbone guard for `ifsite` `R3` compliance and updated explicit `training_source="PLM_ProtT5_BioLiP_DevSet1014"` on `bindembed21`.

### Removed
- **`A-D3` Option C Retirements (`bio3d_nma_cna` & `encom_nrgten`, `NR-007`):** Permanently retired `Bio3DNMACNASolver` (`bio3d_nma_cna`) and `EnCoMNRGTENSolver` (`encom_nrgten`) from `src/allostery/` under Option C strict methodological purity because neither upstream package publishes an allosteric site scoring formula (reducing active solvers from `52` to `50` and non-control `m_global` from `50` to `48`; full forensic post-mortem recorded in [experiments/negative_results.md](experiments/negative_results.md) `NR-007`).

---

## [0.5.0] - 2026-12-14

### Added
- **`evalpipe 0.4.0` (`Protocol v3.3`) Adversarial Fairness Remediations (`H-01`–`H-21`, `src/evalpipe/`):** Resolved all `21` audited harness defects (`5 CRITICAL`, `10 HIGH`, `6 MEDIUM`), including manifest `fallback_resolution_A` propagation fixing silent `_asm1.cif -> R3` misclassification (`H-01`), native `evalpipe specificity` with Within-Protein Spatial Null-Z ($Z_{\text{spatial}}$) + `log(N_surf)` residualization + seeded `N/A (seed_required)` + 12-residue BFS pseudo-seed diagnostic (`H-02`), per-instance `(chain, resseq, comp)` multi-ligand Kabsch `DCA`/`DCC` (`H-18`), uniform `900.0 s` timeout across all solvers and null/invariance loops (`H-03`), distal-only `F-RT-11` variance check (`H-04`), unified `n_failed` (`status != "ok"`, `H-05`), locked `score_cohesion_sigma = 1.4` + uniform `n_surf` probit + persistent `F-RT-12` chain interleaving (`H-06`), dual `m_paradigm` + `m_global = 50` Holm–Bonferroni (`H-07`), `L1_HOMOLOG` Strict-L0 + `post-2010` temporal proxy (`H-08`), `len(ts) >= 3` site matching (`H-09`), secondary-site negative masking (`H-10`), symmetrical 4th-paradigm `hybrid` promotion with `HybridSubtype = Literal["H-CC", "H-CM", "H-CD", "H-MD"]` (`H-11`), tolerance-aware `opposite_sign_cancellation < -0.03` (`H-19`), Control 2A nearest-ortho distance & per-site BFS patches (`H-20`), `ca_dist <= 4.5 Å` backbone guard (`H-13`), and cleared `cif_path` on synthetic SE(3)/R3 structures (`H-21`).
- **Locked `v1.1` 4-Tier Benchmark Suite (`71` Entries, `4/4` SHA-256 Locked, `data/benchmarks/`):** Pruned `14/25` defective `v1.0` `tier1_dev` entries and `7/14` defective/undersized `aux_rigid_negatives` (including allosteric serpin `6I7U`), fixed `7` systemic `scripts/build_manifests.py` curation bugs, and applied Weighted MIS deduplication (`<= 2,200 aa` cap) to lock `v1.1`: `25` `tier1_dev` (`14` preformed, `11` cryptic, `5` Cryo-EM) + `25` `tier2_holdout` (`15` preformed, `10` cryptic, `6` Cryo-EM; sealed one-shot) + `7` `tier3_challenge` + `14` size-matched `aux_rigid_negatives` (`50.0%` oligomeric, med `353 aa`), with `0 / 1,773` cross-tier leakage (`max_seq_id = 0.2541`, `max_tm_score = 0.4930`), pooled `MDE = 0.404`, and `93.4%` power at $d = 0.5$.
- **Five New Certified Baselines (`src/allostery/`):** Onboarded zero-ML `H-CC` hybrids **`apop`** (`PR-AUC = 0.1550`, #1 zero-ML solver overall) and **`essa_fpocket`** (`0.1098`) in `src/allostery/hybrid/classical_hybrid.py`, plus `lab-pro6000`-inferred **`deeppocket`** (`H-CD`, `0.1477`, #1 `max-JI@5 = 0.2034`), **`mef_allosite`** (`H-MD`, `0.1122`) in `src/allostery/hybrid/learned_hybrid.py`, and Pure DL **`af2bind`** (`0.1277`, `23/25` ZL `0.1308`) in `src/allostery/dl/plm_foundation.py`, alongside unified runner [scripts/run_hybrid_baselines.py](scripts/run_hybrid_baselines.py).
- **Unified 52-Solver `v1.1` Certification, 42-Paper Hybrid Synthesis & `NR-006`:** Certified all **52 active `v1.1` solvers** (`26` Pure Classical + `2` Controls, `3` Traditional ML, `13` Deep Learning, `8` Hybrid; `52/52` `SE(3) + Permutation` invariant; `0/50` `SUPERIOR` vs `pykvfinder = 0.1260`) across all 4 symmetric living reports in `experiments/benchmarks/`, 13 compact `<= 250 KB` JSONs in `experiments/results/`, permanent post-mortem `NR-006` in [experiments/negative_results.md](experiments/negative_results.md), refreshed `v1.1` `tier1_dev` structural atlas ([docs/theory/allostery_first_principles_atlas.md](docs/theory/allostery_first_principles_atlas.md)), 42-paper Hybrid literature synthesis + 5 Open Problems, and `200`-entry [docs/references.bib](docs/references.bib).

### Changed
- **Symmetric 4-Paradigm Hybrid Naming (`cross_paradigm -> hybrid`):** Promoted `hybrid` symmetrically in `evalpipe 0.4.0` (`H-CC`, `H-CM`, `H-CD`, `H-MD`), reclassified `bio3d_nma_cna` from Classical to `hybrid (H-CC)`, renamed `src/allostery/hybrid/cross_paradigm.py` -> `src/allostery/hybrid/learned_hybrid.py` (with 1-to-1 mirrored `tests/allostery/test_hybrid_learned_hybrid.py`), and renamed `experiments/benchmarks/cross_paradigm_reference.md` -> [experiments/benchmarks/hybrid_methods.md](experiments/benchmarks/hybrid_methods.md) and `experiments/results/cross_paradigm_tier1_*.json` -> `experiments/results/hybrid_tier1_*.json`.
- **Full SSOT Documentation & Governance Overhaul:** Synchronized [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CITATION.cff](CITATION.cff), [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md), `.github/` issue/PR templates, `submissions/`, `experiments/`, and all `10` Markdown documents under `docs/` to `v0.5.0` / `evalpipe 0.4.0` / Protocol `v3.3` / locked `v1.1` with zero stale version or path references.
- **Clean GitHub vs. Local Workspace Boundary:** Excluded personal coding-agent config `AGENTS.md` from Git tracking (alongside `.agents/`, `src/*/AGENTS.md`, `.local/`, `.internal/`, `docs_zh/`) and upgraded [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) to guard against retired identifiers and tracked personal harness files.

### Fixed
- **Bibliographic Corrections:** Corrected `deepallo` (*Bioinformatics* 2025, `10.1093/bioinformatics/btaf294`, `ASD2023`) and `ifsite` (*Journal of Cheminformatics* 2024, `10.1186/s13321-024-00821-4`) citations in living reports and expanded [docs/references.bib](docs/references.bib) to `200` verified entries (`0` duplicates).

### Removed
- **Disqualified & Deprecated Dead Code:** Permanently removed `src/allostery/classical/conformational_modes.py` (`STRESS` / `binding_leverage_stress`, Policy D3 disqualified -> `NR-006`), `CoVibAllAtomZigZagFPocketSolver` (`NR-004`), and retired quarantined `cross_paradigm` alias/code paths in `src/evalpipe/`.
- **Empty Stage 2–6 Placeholder Packages:** Removed empty stub directories `src/allostery/{quantum,coarsening,hardware,interpret}/` until Stage 2 implementation begins.

---

## [0.4.0] - 2026-12-12

### Added
- **`evalpipe 0.3.0` (`Protocol v3.2`) Adversarial Fairness & D4 Taxonomy (`src/evalpipe/`):** Implemented all `12` audited Wave 1 fairness upgrades (`F-RT-01`–`F-RT-12`, `F-RT-14`, `F-RT-17`), including two-pass Holm–Bonferroni multiplicity correction, D4 4-group taxonomy (`classical`, `traditional_ml`, `deep_learning`, `cross_paradigm` quarantine), monotone-invariant Van der Waerden probit normal-scores projection (`score_cohesion_sigma = 1.0`) with chain-interleaved homodimer tie-breaking, distance-shell (`±5 Å`) contiguous BFS surface-patch `p_primary`, orthosteric-masked `N4`, multi-site `allosteric_sites` + Kabsch-aligned `DCA <= 4.0 Å` / `DCC <= 10.0 Å`, uniform `900.0 s` `SIGALRM` timeouts (`status="timeout"` / `"failed_degenerate"`), and zero `rsasa_array` on Tier `R3`.
- **Locked `v1.0` 4-Tier Benchmark Suite (`data/benchmarks/`) & Reproducible Builder:** Built and SHA-256 locked (`4/4` manifests, `0 / 1,727` cross-tier leakage, `max_seq_id = 0.2923 < 0.30`, `max_tm_score = 0.4592 < 0.50`, `0` PDB-chain CATH/Pfam/ECOD overlaps) the superfamily-unique `v1.0` suite: `tier1_dev.json` (`n = 25`: `18` preformed, `7` cryptic, `5` Cryo-EM), `tier2_holdout.json` (`n = 24`: `18` preformed, `6` cryptic, `6` Cryo-EM), `tier3_challenge.json` (`n = 7`), and `aux_rigid_negatives.json` (`n = 14`), backed by the self-contained 8-Gate hourglass builder ([scripts/build_manifests.py](scripts/build_manifests.py)) and refreshed `v1.0` `tier1_dev` (`n = 25`) structural atlas ([data/structures/tier1_allostery_atlas.json](data/structures/tier1_allostery_atlas.json), [docs/theory/allostery_first_principles_atlas.md](docs/theory/allostery_first_principles_atlas.md)).
- **New Pure Classical Baselines (`src/allostery/classical/`):** Onboarded `BindingLeverageSolver` (`binding_leverage_stress`, Mitternacht 2011 / `STRESS` 2016 in `conformational_modes.py`), `GNMTransferEntropySolver` (`gnm_transfer_entropy`, Hacisuleyman & Erman 2017 / Fasshauer 2026 in `elastic_networks.py`), and pure geometric Voronoi volume `FPocketVolumeSolver` (`fpocket_volume` in `cavity_geometry.py`).
- **New Pure Deep Learning Families (`5` Variants, `src/allostery/dl/`):** Onboarded `KalasantySolver` and `PUResNetSolver` (`voxel_cnn.py`), `UniSite3DSolver` (`geometric_gnn.py`), and `UniSite1DSolver`, `Seq2PocketSolver`, and `Seq2PocketCBSSolver` (`plm_foundation.py`).
- **Complete `v1.0` 4-Paradigm Living Reports, Compact JSONs & Field Synthesis:** Executed all `48` certified baselines (`30` Pure Classical, `3` Pure Traditional ML, `12` Pure Deep Learning, `3` Quarantined Cross-Paradigm) on `v1.0` `tier1_dev` (`n = 25`), synthetic `R1 -> R3`, and `aux_rigid_negatives` (`n = 14`). Published [classical_physics.md](experiments/benchmarks/classical_physics.md), [traditional_ml.md](experiments/benchmarks/traditional_ml.md), [deep_learning.md](experiments/benchmarks/deep_learning.md), `experiments/benchmarks/cross_paradigm_reference.md` *(renamed to [hybrid_methods.md](experiments/benchmarks/hybrid_methods.md) in `0.5.0`)*, compact `< 250 KB` summary/comparison/ablation JSONs (including [rigid_negatives_calibration.json](experiments/results/rigid_negatives_calibration.json)), [baseline_synthesis_and_open_problems.md](docs/theory/baseline_synthesis_and_open_problems.md), permanent falsification entry `NR-005` in [experiments/negative_results.md](experiments/negative_results.md), and expanded `182`-entry [docs/references.bib](docs/references.bib).

### Changed
- **Clean 4-Paradigm `src/allostery/` Package Layout & 1-to-1 Test Mirroring:** Refactored `src/allostery/` into cleanly decoupled sibling domains — `classical/` (5 pure-physics modules), `ml/pocket_descriptors.py` (3 Traditional ML solvers), `dl/{voxel_cnn,geometric_gnn,plm_foundation}.py` (12 Deep Learning solvers), `hybrid/cross_paradigm.py` (3 quarantined cross-paradigm solvers + post-mortem `COVIBPaperFaithfulSolver`), and `src/allostery/_learned_shared.py` — with strict 1-to-1 mirrored tests under `tests/allostery/` and unified runner renamed to [scripts/run_learned_baselines.py](scripts/run_learned_baselines.py).
- **Entry Surface, Protocol & Governance Sync:** Updated [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), `AGENTS.md`, [CITATION.cff](CITATION.cff), [pyproject.toml](pyproject.toml), [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md), `.github/` issue/PR templates, `submissions/`, `docs/`, and [experiments/README.md](experiments/README.md) to `v0.4.0`, `evalpipe 0.3.0` (`Protocol v3.2`), the `v1.0` 4-tier suite, and the 4-paradigm package layout.
- **Automated Stale-Reference Hygiene Guard (`scripts/repo_hygiene_check.py`):** Expanded CI hygiene checks to flag accidental regressions to removed legacy tier names, obsolete report/script paths, and relocated personal workflow notes.

### Fixed
- **Day-1 Fidelity & Taxonomy Purity Fixes (`NR-005`):** Reclassified PLS-trained `FPocketPocketScoreSolver` (`HEADER 0`) from Classical to Traditional ML (`CF-01`), quarantined `COVIBPaperFaithfulSolver` out of the pure-classical registry (`CF-02`), added $C_4$-safe Gram-Schmidt PCA canonicalization fallback (`CF-03`), restored `PyKVFinderSolver` to official cavity volume (`HF-03`), and enforced `r3_policy="unsupported"` on `IFSiteSolver` (`HF-01`) and `PocketMinerSolver` (`HF-02`).
- **Bibliography Accuracy:** Fixed `Atilgan (2009)` DOI and `DeepAllo` journal/author metadata in [docs/references.bib](docs/references.bib).

### Removed
- **Obsolete `v0.2.1` Split & Compatibility Debt:** Removed `data/benchmarks/tier2a_checkpoint.json`, `data/benchmarks/tier2b_holdout.json`, and all legacy `tier2a`/`tier2b` compatibility aliases and tests across `src/evalpipe/` and `tests/evalpipe/`.
- **Legacy Monolithic ML Layout & Reports:** Removed superseded `experiments/benchmarks/ml_dl.md`, `experiments/results/ml_tier1_*.json`, `scripts/run_ml_baselines.py`, and old `src/allostery/ml/{_shared,pocket_ml,geometric_dl,plm_foundation,voxel_cnn}.py` (plus old `tests/allostery/test_ml_{pocket_ml,geometric_dl,plm_foundation,voxel_cnn}.py`).
- **Personal Workflow Extraction & Cache Cleanup:** Moved personal staged workflow checklist `docs/protocol/discovery_workflow.md` into gitignored `.local/discovery_workflow.md`, removed all tracked references, and cleaned orphaned `*.pyc` artifacts.

---

## [0.3.0] - 2026-12-08

### Added
- **Certified 11-Model Track B-ML Benchmark (`src/allostery/ml/`):** Implemented, audited (`0 CRITICAL / 0 MAJOR`, `DEF-GRASP-001` resolved, `11/11` canonicalized `SE(3) + Permutation` invariant), and benchmarked **11** peer-reviewed ML/DL baselines (`8` core + `3` secondary across `M1`–`M4`: `fpocket_drug_score`, `p2rank`, `allopred`, `pocketminer`, `pesto`, `grasp`, `vn_egnn`, `bindembed21`, `deepallo`, `cryptobench`, `ifsite`) with unified runner (`scripts/run_ml_baselines.py`) and 1-to-1 mirrored unit tests (`tests/allostery/test_ml_*.py`).
- **Living ML/DL Report, Compact Summaries & `NR-004`:** Published `experiments/benchmarks/ml_dl.md` *(superseded in `0.4.0` by the D4 4-paradigm reports `traditional_ml.md`, `deep_learning.md`, `cross_paradigm_reference.md`)* backed by 3 compact `< 250 KB` JSONs (`ml_tier1_summary.json`, `ml_tier1_comparisons.json`, `ml_tier1_ablations.json`) with mandatory Full + Zero-Leakage co-reporting, dual raw-vs-canonicalized SE(3) drift disclosure, synthetic `R1 -> R3` ablation, and permanent falsification entry `NR-004` in [experiments/negative_results.md](experiments/negative_results.md).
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

[0.6.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/George930502/Allosteric-Sites/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/George930502/Allosteric-Sites/releases/tag/v0.1.0
