# System Architecture

> **Design Objective:** Provide a domain-bounded, scientifically isolated, plug-and-play, and reproducible research software architecture for allosteric site discovery (`v1.0.0`). Every solver—classical physics, traditional ML, deep learning, hybrid, pure quantum, or collaborator submission—plugs into a single immutable evaluation harness (`evalpipe 0.6.0` / `Protocol v3.5`) governed by AST-enforced dependency isolation and 10-Factor Policy-as-Code automation.

---

## 1. Four-Layer Collaborative Architecture

The repository separates frozen evaluation infrastructure, validated core methods, collaborator sandboxes, and lightweight committed research ledgers:

```text
src/
├── evalpipe/                 # Layer 1: Frozen 21-Module Evaluation Harness (evalpipe 0.6.0 / Protocol v3.5)
│   ├── _version.py           # Canonical single source for HARNESS_VERSION, PROTOCOL_VERSION, DATASET_VERSION, DISTILLED_SCHEMA_VERSION
│   ├── _validation.py        # Strict real-float, non-bool, int64, constant-array, duplicate-JSON-key & target_ids validators
│   ├── cli.py                # Typer CLI wrapper (10 subcommands; see submissions/README.md)
│   ├── contract.py           # AllostericSolver Protocol, SolverMetadata/SolverOutput, 5-Paradigm/Quantum enums & schema v4.0.0 Distilled* models
│   ├── runner.py             # Dynamic importlib solver loader, holdout-guarded evaluator, target_ids subsetting & Nulls N1-N4
│   ├── connectivity.py       # 5-axis N x N connectivity validation, Kirchhoff CFB, Rice R^2, distance-stratified & residualized Axis 3, Axis 5 comparison
│   ├── invariance.py         # SE(3) + residue-permutation invariance (scores + connectivity_matrix), Two-Stage Quantum verification & overflow-safe Spearman
│   ├── testing.py            # Public collaborator test kit (build_synthetic_test_structure, assert_solver_contract, assert_se3_permutation_invariance)
│   ├── watchdog.py           # Thread-safe contextvars 3-mode liveness watchdog (cpu_progress | gpu_simulator | wall_clock; legacy optional Docker fallback)
│   ├── specificity.py        # Within-Protein Z_spatial & Studentized Annular Contrast H*_ann calibration with log(N_surf) residualization
│   ├── exporter.py           # Ground-truth-free export-inputs (--unseeded, invariance probes) & offline evaluate-predictions
│   ├── scaffold.py           # Canonical evalpipe init-solver generator emitting solver.py + test_solver.py (using evalpipe.testing)
│   ├── compare.py            # Fairness-guarded comparator, 5-Paradigm & Track A/B/C parity guard, SEED_REGIME_UNCOMPARABLE & dual-scale Holm
│   ├── sanity_solvers.py     # Built-in RandomNoiseSolver & NaiveProximitySolver (deduplicated min orthosteric distance)
│   ├── models.py             # BenchmarkEntry, TierManifest, ResidueInfo, ResolutionTier, ProjectedSite & ProjectionResult
│   ├── manifests.py          # SHA-256 verification (5/5 manifests), entry_seq_bounds, Needleman-Wunsch & Kabsch/TM-score utilities
│   ├── hygiene.py            # mmCIF parser (altLoc tie-breaking, modified-residue remapping), _asm1 fallback, R1/R2/R3 guardrails (attractive R3 eps_nc) & 300-pt rSASA
│   ├── projection.py         # Hazen-probit Projection Layer (score_cohesion_sigma = 1.4, block-tie medoid fix), symmetry-collapsed Top-5 & discrete pockets
│   ├── controls.py           # Control 1, single-patch symmetry-preserving Control 2A null, Z_spatial / H*_ann helpers & Nulls N1-N4
│   ├── metrics.py            # Tie-averaged PR-AUC, AUROC, EF@5%/10%, max-JI@Top-K (JI>=0.25), multi-ligand DCA/DCC & connectivity re-exports
│   └── stats.py              # Dual-scale Holm-Bonferroni, one-sided Wilcoxon (clamped r_rb), order-invariant BCa, TOST, anti-cancellation & prevalence neutrality
│
└── allostery/                # Layer 2: Validated Core Research Library (16 Modules + Packaged Data Catalog; __version__ = "1.0.0")
    ├── interface.py          # Re-export of canonical evalpipe.contract symbols
    ├── _shared.py            # Shared cross-paradigm helpers (SE(3) canonicalization, hashing, tempdir subprocess helpers, .tools/ resolution)
    ├── _ml_runtime.py        # Shared learned-solver runtime & provenance loader reading packaged solver_provenance_catalog.json via importlib.resources
    ├── registry.py           # Single-source active registry (get_solver_registry, list_solvers, get_solvers) + ablation_registry + public provenance accessors
    ├── data/
    │   └── solver_provenance_catalog.json  # Packaged v1.3 L2/L3 + Strict-L0 clean target lists & verified checkpoint SHA-256 digests
    ├── classical/            # Pure Classical Physics & Quantum-Inspired (5 modules; uses_external_ml=False)
    │   ├── _physics_math.py        # Classical coordinate, graph, spectral & binary utilities
    │   ├── graph_diffusion.py      # STT/Kirchhoff, GNM-Markov, Bond-to-Bond (Track A & BagPype), RIN Betweenness, QDGP (Saarinen 2024)
    │   ├── elastic_networks.py     # GNM/ANM PRS, ESSA (Track A & ProDy), SBSMMA (Hinsen 2000 springs), GNM Transfer Entropy
    │   ├── percolation_rigidity.py # Ohm stochastic percolation, AWSEM Frustratometer
    │   └── cavity_geometry.py      # Zero-ML FPocket Volume (HEADER 10), GHECOM, pyKVFinder, AutoSite/AutoGrid4
    ├── ml/                   # Pure Traditional Machine Learning (1 module; uses_external_ml=True)
    │   └── pocket_descriptors.py   # FPocket Pocket Score (HEADER 0), FPocket Drug Score (HEADER 1), P2Rank v2.5.1
    ├── dl/                   # Pure Deep Learning (3 modules; uses_external_ml=True)
    │   ├── voxel_cnn.py            # 3D Voxel CNNs: Kalasanty, PUResNet v1
    │   ├── geometric_gnn.py        # 3D Geometric GNNs/Transformers: PocketMiner, PeSTo, GrASP, VN-EGNN, UniSite-3D (R3-native)
    │   └── foundation_models.py    # PLM & Foundation Probes: BindEmbed21, CryptoBench, UniSite-1D, Seq2Pocket, Seq2Pocket-CBS, AF2BIND
    ├── hybrid/               # Formal 4th Paradigm: Hybrid Solvers (2 modules; H-CC..H-CMDQ)
    │   ├── classical_hybrid.py     # Zero-ML H-CC hybrids: APOP, ESSA+FPocket
    │   └── learned_hybrid.py       # Learned H-CM/H-CD/H-MD/H-CMD hybrids: AlloPred, DeepPocket, IFSite, DeepAllo, MEF-AlloSite
    └── quantum/              # Formal 5th Paradigm: Pure Quantum Solvers (1 module; uses_external_ml=False)
        └── quantum_walks.py        # CTQW-RIN (Mohtashim, Sajjan & Kais 2026; Eq. 17/30 pinching + K<=16 Qiskit/Aer equivalence + 2q gate accounting)

submissions/                  # Layer 3: Collaborator & Experimental Method Sandbox
├── README.md                 # 3-step quickstart, evalpipe CLI reference, native Linux setup & Track A/B/C reference
└── _template/                # Reference solver.py + structure-free test_solver.py (via public evalpipe.testing)

experiments/                  # Layer 4: Committed Research Progress Ledger (SSOT, every file <= 250 KiB)
├── README.md                 # Executive 5-paradigm leaderboard, cross-platform parity gate & research hub index
├── benchmarks/               # 5 strictly required living paradigm reports (classical_physics, traditional_ml, deep_learning, hybrid_methods, quantum)
├── results/                  # 29 Pydantic-validated schema v4.0.0 panel-separated JSONs (<= 250 KiB = 256,000 bytes each)
├── research/                 # Active Stage 2+ exploratory proposals, sweeps & quantum_solution_roadmap.md
└── negative_results.md       # Permanent falsification & negative-results ledger (NR-000-NR-008)

docs/                         # Evergreen Scientific & Engineering Documentation
├── background/               # Challenge scope & locked v1.3 benchmark target catalog
├── theory/                   # Biophysical foundations, tier1_dev atlas, literature survey & open problems
├── protocol/                 # Locked evaluation_protocol.md (Protocol v3.5) & benchmark_design_sop.md
├── adr/                      # Architecture Decision Records (ADR-0001..ADR-0005)
└── references.bib            # Canonical BibTeX bibliography (100% DOI coverage of benchmark_target_catalog.md)
```

*(Disqualified and retired solvers are permanently documented in [experiments/negative_results.md](experiments/negative_results.md) and guarded in [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py).)*

### Strict One-Way & Private-API Dependency Rules (AST-Enforced)

```mermaid
flowchart LR
    EVAL["src/evalpipe/<br/>(Frozen Harness + Public APIs)"]
    ALLO["src/allostery/<br/>(Core 5-Paradigm Solvers)"]
    SUB["submissions/ & scripts/<br/>(Collaborators & Automation)"]

    ALLO -- "static import: evalpipe.contract,<br/>hygiene, manifests" --> EVAL
    SUB -- "public APIs only<br/>(ZERO evalpipe._* / allostery._*)" --> EVAL
    SUB -- "public registry/accessors only" --> ALLO
    EVAL -. "dynamic importlib load only<br/>(ZERO static imports of solvers)" .-> ALLO
    EVAL -. "dynamic importlib load only<br/>(ZERO static imports of solvers)" .-> SUB
```

1. **`src/evalpipe/` never statically imports `allostery` or `submissions`.** `evalpipe.runner.load_solver` loads solvers dynamically at runtime so metrics, nulls, projection, and comparisons remain blind to solver internals.
2. **`src/*` never imports `scripts/` or `tests/`.** Subpackage registries under `src/allostery/{classical,ml,dl,hybrid,quantum}` are derived dynamically from the single-source `allostery.registry` (`get_solver_registry()`, `list_solvers()`, `get_solvers()`, and `ablation_registry`).
3. **`scripts/` and `submissions/` never import private `evalpipe._*` or `allostery._*` modules or single-underscore symbols** (allowing only `__version__`). Collaborator tests use public `evalpipe.testing`, and scripts read provenance via public `allostery.registry.{get_tier1_leakage_clean_targets,get_tier1_strict_l0_clean_targets,get_verified_checkpoint_sha256}`.
4. **Automated Enforcement:** [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) verifies all AST import and private-API boundaries on every `make hygiene` and `make check-ci` run.

---

## 2. `evalpipe 0.6.0` (`Protocol v3.5`) Contract & Data Flow

```mermaid
flowchart LR
    MAN["data/benchmarks/<br/>5 SHA-256 Locked v1.3 Tiers"]
    HYG["evalpipe.hygiene<br/>_asm1 Fallback + R1/R2/R3<br/>+ GraphBundle + Covariates"]
    SOL["AllostericSolver<br/>(allostery/* or submissions/*)<br/>evalpipe.watchdog (cpu / gpu / wall_clock)"]
    PROJ["evalpipe.projection<br/>Hazen Probit + Symmetry-Collapsed Top-5"]
    MET["evalpipe.{metrics,connectivity,invariance,controls,specificity,stats,compare}<br/>Tie-Avg PR-AUC, AUROC, Axis 1-5 Connectivity,<br/>Z_spatial & H*_ann Specificity, One-Sided Dual Holm"]

    MAN --> HYG --> SOL --> PROJ --> MET
```

### Canonical `AllostericSolver` Contract ([src/evalpipe/contract.py](src/evalpipe/contract.py))

Complete field definitions and Pydantic enum validators live in [src/evalpipe/contract.py](src/evalpipe/contract.py) and [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md). At a glance:

| Contract Component | Role | Key Fields / Guarantees |
| :--- | :--- | :--- |
| **`AllostericSolver`** | Runtime protocol | `metadata: SolverMetadata` and `solve(structure, graph, orthosteric_keys, *, seed=42) -> SolverOutput` |
| **`SolverMetadata` (Taxonomy & Track)** | Scientific classification | `solver_name`, `family`, `paradigm`, `taxonomy_group` (5 MECE paradigms + `sanity_control`), `hybrid_subtype` (12-value lattice), `track` (`A` \| `B` \| `C`), `uses_orthosteric_seed`, `uses_custom_graph`, `consumes_canonical_graph` |
| **`SolverMetadata` (ML & Leakage)** | External-training audit | `uses_external_ml`, `training_source`, `leakage_clean_targets` (backed by `src/allostery/data/solver_provenance_catalog.json` for core baselines) |
| **`SolverMetadata` (Quantum & Execution)** | Realism & runtime guards | `r3_policy`, `liveness_mode`, `invariance_mode` (`strict_deterministic` \| `hardware_two_stage`), `quantum_execution_mode`, `hardware_tier`, `coarsening_regime`, `coarsening_k_blocks`, `hardware_provenance`, `uses_se3_canonicalization`, `raw_native_se3_drift` |
| **`SolverOutput`** | Validated predictions | Finite `residue_keys` / `residue_scores`, optional symmetric $N \times N$ `connectivity_matrix` (Axis 1–5 + SE(3) invariance), optional `block_assignments`, `compute_breakdown`, `runtime_sec` |
| **`Distilled*` (Schema `v4.0.0`)** | Compact JSON panels | Panel-separated models powering `experiments/results/*.json`: `*_tier1_summary`, `*_tier1_comparisons`, `*_tier1_leakage_comparisons`, `*_tier1_ablations`, `*_aux_rigid_specificity`, `*_aux_kinase_summary`, `cross_paradigm_tier1_champions` |

### Protocol `v3.5` Runtime & Compute Safeguards
- **Holdout Anti-Peeking & Export Parity:** `tier2_holdout` and `tier3_challenge` raise `PermissionError` without explicit CLI unlock flags (`--confirm-one-shot-holdout`, `--unlock-tier3`). `evalpipe.exporter` exports ground-truth-free JSON bundles and evaluates offline predictions with exact parity to native Python runs.
- **Native Linux Compute (`uv + micromamba`):** External biophysical and ML/DL toolchains run natively on Linux inside `tempfile.TemporaryDirectory()` (`cwd=tmpdir`) using `.tools/` environments (`ALLOSTERY_TOOLS_DIR`). `evalpipe.watchdog` monitors process/descendant CPU (`cpu_progress`), GPU utilization (`gpu_simulator`), or cloud QPU wall time (`wall_clock`), retaining Docker polling solely as a legacy optional fallback when containers are used. See [ADR-0004](docs/adr/0004-native-linux-compute-and-zero-md-inference.md).

---

## 3. Repository Boundaries & 10-Factor Policy-as-Code Governance

### Git Commit Boundary vs. `.gitignore`

- **Committed to Git:** `src/` (including `src/allostery/data/solver_provenance_catalog.json`), `submissions/`, `tests/`, `scripts/`, `docs/` (including `docs/adr/` and `docs/references.bib`), `experiments/` (every file `<= 250 KiB = 256,000 bytes`), deterministic JSON manifests and structural atlases under `data/benchmarks/*.json` and `data/structures/*.json`, and root packaging/governance files.
- **Excluded via `.gitignore` (local artifacts & external toolchains):**
  - Structural & binary formats globally: `*.cif`, `*.pdb`, `*.sqlite`, `*.db`, `*.pdf`, plus `data/structures/alphafold/*` (preserving `.gitkeep`; reconstructed via `make fetch-structures`).
  - Raw benchmark runs, caches & external toolchains: `outputs/*` (preserving `.gitkeep`), `data/cache/`, `data/downloads/`, `data/corpus*/`, `.tools/`, `.licenses/`.
  - Local environments, caches & personal tooling: `.env`, `.venv/`, `.agents/`, `.local/`, `.internal/`, `docs_zh/`, `AGENTS.md`, `src/*/AGENTS.md`, build/test caches.

Full data provenance and reconstruction commands live in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).

### 10-Factor Policy-as-Code Gatekeeper ([scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py))

Every push and PR runs `make check-ci` (Python `3.11` & `3.13` plus a dedicated `quantum-circuit-tests` job in CI), which enforces the 10-Factor Policy-as-Code gates documented in [ADR-0005](docs/adr/0005-ten-factor-information-governance-and-policy-as-code.md):

1. **AST One-Way & Private-API Isolation:** Enforces `src/evalpipe` independence, `src/*` isolation from `scripts/`/`tests/`, and zero private `_` imports in `scripts/` and `submissions/`.
2. **Git Tracking & `250 KiB (256,000 bytes)` Size Cap:** Blocks forbidden prefixes/extensions from Git and caps every file under `experiments/` at `256,000` bytes.
3. **Semantic Naming & Zero Process Scars:** Bans versioned/temporal filename stems (`_v\d+`, `expansion`, `hardening`, `audit`, `draft`, `final`, `stage\d+_`) and internal process-ticket IDs across evergreen code, docs, living reports, and `CHANGELOG.md >= 0.8.0`.
4. **Portable Markdown Links & Stale/Host Guards:** Requires repo-relative links (zero `file://` URIs), verifies all link targets exist, and bans private workstation hostnames, local home paths, and retired solver identifiers.
5. **Cross-File Version Sync:** Asserts `pyproject.toml` == `allostery.__version__` == `CITATION.cff` and matches `src/evalpipe/_version.py` constants against every `experiments/results/*.json`.
6. **Schema `v4.0.0` Result JSON Provenance:** Enforces strict RFC-8259 JSON, panel-separated naming grammar, locked `manifest_sha256`, `schema_version == "4.0.0"`, and clean non-`-dirty` `git_commit_sha` on committed results.
7. **Automated MD-vs-JSON Numeric SSOT Parity:** Cross-checks primary `tier1_dev` leaderboard rows in `experiments/benchmarks/*.md` and `experiments/README.md` directly against `experiments/results/*_tier1_summary.json` with zero numerical drift.
8. **Canonical Bibliography & 100% DOI Coverage:** Validates `docs/references.bib` syntax, uniqueness, zero pruned orphan PDB keys, and 100% DOI traceability against [docs/background/benchmark_target_catalog.md](docs/background/benchmark_target_catalog.md).
9. **Strict 1-to-1 Test Mirroring:** Mirrors all `21` `src/evalpipe/` modules, `16` `src/allostery/` modules, `6` `scripts/` modules, and every `submissions/<method>/solver.py` → `test_solver.py`.
10. **Epistemic Lifecycle Tiering:** Enforces the 5 living paradigm reports under `experiments/benchmarks/`, while cleanly permitting exploratory Stage 2+ work under `experiments/research/` and architectural rationale under `docs/adr/`.

---

## 4. Key Architectural Decisions

Rationale, trade-offs, and consequences for core architectural choices are recorded as concise Architecture Decision Records under **[docs/adr/](docs/adr/README.md)**:

- **[ADR-0001](docs/adr/0001-mece-five-paradigm-taxonomy-and-quantum-contract.md):** MECE 5-Paradigm Taxonomy, Track A/B/C Parity & Quantum Realism Contract.
- **[ADR-0002](docs/adr/0002-holdout-sanctity-and-dual-zero-leakage-reporting.md):** Holdout Sanctity & Mandatory Dual Zero-Leakage (`L2/L3` + `Strict-L0`) Co-Reporting.
- **[ADR-0003](docs/adr/0003-distance-stratified-axis3-and-two-stage-invariance.md):** Distance-Stratified Axis 3 Anti-Proximity Gate & Two-Stage Quantum Invariance.
- **[ADR-0004](docs/adr/0004-native-linux-compute-and-zero-md-inference.md):** Native Linux Compute (`uv + micromamba`) & Zero-MD-at-Inference Parity.
- **[ADR-0005](docs/adr/0005-ten-factor-information-governance-and-policy-as-code.md):** 10-Factor Information Governance & Policy-as-Code Enforcement.
