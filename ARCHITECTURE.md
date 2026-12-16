# System Architecture

> **Design Objective:** Provide a domain-bounded, scientifically isolated, plug-and-play, and reproducible research software architecture for allosteric site discovery (`v0.7.0`). Every solver—classical physics, traditional ML, deep learning, hybrid, future Stage 2+ quantum propagator, or collaborator submission—plugs into a single immutable evaluation harness (`evalpipe 0.5.1` / `Protocol v3.4`) with AST-enforced one-way dependencies, Dual-Track & 4-Paradigm Taxonomy parity, and automated repository hygiene.

---

## 1. Four-Layer Collaborative Architecture

The repository separates frozen evaluation infrastructure, validated core methods, collaborator sandboxes, and lightweight committed research ledgers:

```text
src/
├── evalpipe/                 # Layer 1: Frozen 16-Module Evaluation Harness (evalpipe 0.5.1 / Protocol v3.4)
│   ├── cli.py                # Typer CLI (verify-manifests | inspect-structure | evaluate | compare | specificity | init-solver | export-inputs | evaluate-predictions)
│   ├── contract.py           # Canonical AllostericSolver Protocol, SolverMetadata/SolverOutput, HybridSubtype, LivenessMode & report schemas
│   ├── runner.py             # Dynamic importlib solver loader, holdout-guarded evaluator, SE(3)+permutation invariance & Nulls N1-N4 orchestration
│   ├── watchdog.py           # Thread-safe contextvars liveness watchdog (cpu_progress + Stage-2+ wall_clock remote-QPU mode), os.wait4 & Docker polling/teardown
│   ├── specificity.py        # Native Within-Protein Z_spatial calibration & co-primary log(N_surf)-residualized separation AUROC
│   ├── exporter.py           # Ground-truth-free export-inputs (full structural/chemical/energetic parity + --unseeded) & offline evaluate-predictions
│   ├── scaffold.py           # Canonical evalpipe init-solver starter solver & test_solver.py generator aligned with submissions/_template/
│   ├── compare.py            # Fairness-guarded comparator, 4-Paradigm Taxonomy & Track A/B parity guard, SEED_REGIME_UNCOMPARABLE, one-sided dual Holm
│   ├── sanity_solvers.py     # Built-in RandomNoiseSolver & NaiveProximitySolver sanity controls
│   ├── models.py             # BenchmarkEntry, TierManifest, ResidueInfo & ProjectionResult Pydantic schemas (v1.2 4-tier)
│   ├── manifests.py          # SHA-256 verification, Needleman-Wunsch alignment & multi-seed TM-score leakage audit
│   ├── hygiene.py            # mmCIF parser (altLoc tie-breaking, MSE->MET), _asm1.cif fallback resolution, R1/R2/R3 guardrails, synthetic R1->R2/R3 & 300-pt rSASA
│   ├── projection.py         # Hazen-probit Projection Layer (score_cohesion_sigma = 1.4), symmetry-collapsed Top-5 & native discrete pocket extraction
│   ├── controls.py           # Control 1, single-patch symmetry-preserving Control 2A null, Within-Protein Z_spatial helpers & Nulls N1-N4
│   ├── metrics.py            # Tie-averaged PR-AUC, AUROC, EF@5%/10%, max-JI@Top-K (JI>=0.25), per-instance multi-ligand DCA/DCC
│   └── stats.py              # Dual-scale Holm-Bonferroni, one-sided Wilcoxon, order-invariant BCa, TOST, tolerance-aware anti-cancellation & nonparametric prevalence neutrality
│
└── allostery/                # Layer 2: Validated Core Research Library (Symmetric 4-Paradigm Layout)
    ├── interface.py          # Re-export of canonical evalpipe.contract symbols
    ├── _shared.py            # Shared cross-paradigm helpers (SE(3) canonicalization, hashing, subprocess/tempdir helpers, .tools/ resolution)
    ├── _learned_shared.py    # Shared learned-solver utilities (v1.2 L2/L3 + Strict-L0 leakage registry, dual SE(3) drift, runtime adapters)
    ├── registry.py           # Centralized canonical solver registry & metadata lookup across all 50 active v1.2 baselines
    ├── classical/            # Pure Classical Physics (25 active zero-ML solvers + 2 sanity controls; 4 semantic modules + _shared.py)
    │   ├── _shared.py              # Classical-specific coordinate, graph & binary utilities
    │   ├── graph_diffusion.py      # STT/Kirchhoff resistance & compliance, GNM-Markov, Bond-to-Bond (Track A & BagPype), RIN Betweenness
    │   ├── elastic_networks.py     # GNM/ANM PRS, ESSA (Track A & ProDy), SBSMMA, GNM Transfer Entropy
    │   ├── percolation_rigidity.py # Ohm stochastic percolation, ProFlex/FIRST rigidity percolation, AWSEM Frustratometer
    │   └── cavity_geometry.py      # Zero-ML FPocket Volume (HEADER 10), GHECOM, pyKVFinder, AutoSite/AutoGrid4
    ├── ml/                   # Pure Traditional Machine Learning (3 solvers; uses_external_ml=True)
    │   └── pocket_descriptors.py   # FPocket Pocket Score (HEADER 0 PLS), FPocket Drug Score (GLM), P2Rank v2.5.1 (RF)
    ├── dl/                   # Pure Deep Learning (13 solvers across 3 architectural modules; uses_external_ml=True)
    │   ├── voxel_cnn.py            # 3D Voxel CNNs: Kalasanty, PUResNet v1
    │   ├── geometric_gnn.py        # 3D Geometric GNNs/Transformers: PocketMiner, PeSTo, GrASP, VN-EGNN, UniSite-3D
    │   └── plm_foundation.py       # PLM & Foundation Probes: BindEmbed21, CryptoBench, UniSite-1D, Seq2Pocket, Seq2Pocket-CBS, AF2BIND
    └── hybrid/               # Formal 4th Paradigm: Hybrid Solvers (7 active solvers across H-CC / H-CM / H-CD / H-MD)
        ├── classical_hybrid.py     # Zero-ML H-CC hybrids: APOP, ESSA+FPocket
        └── learned_hybrid.py       # Learned H-CM / H-CD / H-MD hybrids: AlloPred, DeepPocket, DeepAllo, MEF-AlloSite, IFSite

submissions/                  # Layer 3: Collaborator & Experimental Method Sandbox
├── README.md                 # Fixed-vs-Flexible Dual-Track guide, Python & JSON workflows, holdout rules
└── _template/                # Reference Track A/B solver.py + structure-free unit test

experiments/                  # Layer 4: Committed Research Progress Ledger (SSOT)
├── README.md                 # Executive 4-paradigm leaderboard, active roadmap & Stage 2+ extension contract
├── benchmarks/               # Single living report per paradigm (classical_physics.md, traditional_ml.md, deep_learning.md, hybrid_methods.md)
├── results/                  # Compact summary JSONs (<= 250 KB each; *_tier1_*.json, deep_learning_tier1_leakage_comparisons.json, cross_paradigm_champions.json)
└── negative_results.md       # Permanent falsification & negative-results ledger (NR-000-NR-007)
```

*(Empty Stage 2+ placeholder packages are intentionally omitted until implementation begins; disqualified/retired dead code is permanently documented in [experiments/negative_results.md](experiments/negative_results.md).)*

### Strict One-Way Dependency Rules (AST-Enforced)

```mermaid
flowchart LR
    EVAL["src/evalpipe/<br/>(Frozen Harness + evalpipe.contract)"]
    ALLO["src/allostery/<br/>(Core Validated Solvers)"]
    SUB["submissions/<br/>(Teammate & Prototype Solvers)"]

    ALLO -- "static import: evalpipe.contract,<br/>CleanedStructure, GraphBundle" --> EVAL
    SUB -- "static import: evalpipe.contract,<br/>CleanedStructure, GraphBundle" --> EVAL
    EVAL -. "dynamic importlib load only<br/>(ZERO static imports of solvers)" .-> ALLO
    EVAL -. "dynamic importlib load only<br/>(ZERO static imports of solvers)" .-> SUB
```

1. **`evalpipe` never statically imports `allostery` or `submissions`.** `evalpipe.runner` loads solvers dynamically via `importlib` at runtime so metrics, nulls, projection, and comparisons cannot inspect solver internals.
2. **`allostery` and `submissions` depend one-way on `evalpipe.contract` and `evalpipe.hygiene`**, guaranteeing identical structure cleaning and resolution guardrails (`R1`/`R2`/`R3`).
3. **`src/*` never imports `scripts/` or `tests/`.** Sibling paradigm packages under `src/allostery/{classical,ml,dl,hybrid}` stay cleanly decoupled via `_shared.py` and `_learned_shared.py`.
4. **Automated Enforcement:** [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) parses the Python AST of every file under `src/` on every `make hygiene` and `make check-ci` run.

---

## 2. `evalpipe 0.5.1` (`Protocol v3.4`) Contract & Data Flow

```mermaid
flowchart LR
    MAN["data/benchmarks/<br/>4 SHA-256 Locked v1.2 Tiers"]
    HYG["evalpipe.hygiene<br/>_asm1 Fallback + R1/R2/R3<br/>+ GraphBundle + Covariates"]
    SOL["AllostericSolver<br/>(allostery/* or submissions/*)<br/>evalpipe.watchdog (cpu_progress / wall_clock)"]
    PROJ["evalpipe.projection<br/>Hazen Probit + Symmetry-Collapsed Top-5"]
    MET["evalpipe.{metrics,controls,specificity,stats,compare}<br/>Tie-Avg PR-AUC, AUROC, Nonparametric Neutrality,<br/>Size-Residualized Z_spatial, One-Sided Dual Holm"]

    MAN --> HYG --> SOL --> PROJ --> MET
```

- **Canonical `AllostericSolver` Contract ([src/evalpipe/contract.py](src/evalpipe/contract.py)):**
  - `SolverMetadata`: immutable declaration of `solver_name`, `family`, `paradigm`, `taxonomy_group`, optional `hybrid_subtype` (`H-CC`/`H-CM`/`H-CD`/`H-MD`), `track` (`A`/`B`/`C`), `r3_policy`, `liveness_mode` (`"cpu_progress"` default or `"wall_clock"` for remote QPU queues), `uses_orthosteric_seed`, `uses_custom_graph`, `uses_external_ml`, optional `training_source` & `leakage_clean_targets`, `hyperparameters`, and `version`.
  - `SolverOutput`: validated per-residue scores (`residue_keys`, `residue_scores`), optional symmetric $N \times N$ `connectivity_matrix`, `metadata`, and `runtime_sec`; constant/non-finite distal outputs are flagged `failed_degenerate`.
  - `AllostericSolver.solve(structure, graph, orthosteric_keys, *, seed=42) -> SolverOutput`.
- **Protocol `v3.4` Safeguards (full mathematical spec in [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md)):**
  - **4-Paradigm Taxonomy & Parity:** Symmetrical evaluation of `classical`, `traditional_ml`, `deep_learning`, and `hybrid` under single static apo parity, runtime blind seed stripping (`effective_ortho = []` when `uses_orthosteric_seed = False`), `SEED_REGIME_UNCOMPARABLE` guard, and native `--target-ids` / `--exclude-targets` Zero-Leakage subset comparisons.
  - **Statistical Decision Contract:** One-sided superiority step-down Holm–Bonferroni (`m_paradigm` + `m_global = 48`) on tie-averaged `PR-AUC`, directional `AUROC` non-regression, **nonparametric prevalence-neutrality co-gate** (`prevalence_neutrality_nonparametric_check`), order-invariant BCa bootstrap (`n_resamples = 4000`), tolerance-aware anti-cancellation, 50/50 IPW non-regression, and stratum-pure cluster collapsing.
  - **Holdout Anti-Peeking & Export Parity:** `tier2_holdout` and `tier3_challenge` raise `PermissionError` without explicit unlock flags (`--confirm-one-shot-holdout`, `--unlock-tier3`). `evalpipe.exporter` exports complete ground-truth-free JSON bundles (`export-inputs`) and evaluates offline predictions (`evaluate-predictions --require-invariance`) identically to native Python runs.

---

## 3. Repository Directories, 1-to-1 Test Mirroring & Git Boundaries

### Shared Tracked Directories

| Directory | Purpose | Concrete Examples |
| :--- | :--- | :--- |
| **`src/evalpipe/`** | Frozen 16-module evaluation harness | `cli.py`, `contract.py`, `runner.py`, `watchdog.py`, `specificity.py`, `exporter.py`, `scaffold.py`, `compare.py`, `stats.py` |
| **`src/allostery/`** | Core 4-paradigm discovery library | `_shared.py`, `_learned_shared.py`, `registry.py`, `interface.py`, `classical/*.py`, `ml/pocket_descriptors.py`, `dl/*.py`, `hybrid/*.py` |
| **`submissions/<method>/`** | Collaborator & prototype solver sandboxes | `submissions/<method>/solver.py`, `submissions/<method>/test_solver.py` (scaffolded by `evalpipe init-solver`) |
| **`experiments/`** | Committed research progress hub (4 living reports + `<= 250 KB` JSONs) | `experiments/README.md`, `experiments/benchmarks/*.md`, `experiments/results/{*_tier1_*.json,cross_paradigm_champions.json}`, `experiments/negative_results.md` |
| **`data/benchmarks/`** | SHA-256 locked `v1.2` manifests & leakage audit | `tier1_dev.json`, `tier2_holdout.json`, `tier3_challenge.json`, `aux_rigid_negatives.json`, `manifest_hashes.json`, `leakage_audit.json` |
| **`docs/`** | Living scientific docs & canonical BibTeX bibliography | `docs/background/`, `docs/theory/`, `docs/protocol/`, `docs/references.bib` |
| **`tests/`** | **CI-enforced strict 1-to-1 semantic mirroring** | `tests/evalpipe/test_<mod>.py` (`16` files), `tests/allostery/test_[<domain>_]<mod>.py` (`14` files), `tests/scripts/test_<script>.py` (`6` files) |
| **`scripts/`** | Operational data, unified benchmark & hygiene scripts | `fetch_structures.py`, `build_manifests.py`, `run_benchmarks.py`, `profile_tier1_allostery.py`, `reference_biochemistry_r1.py`, `repo_hygiene_check.py` |

### Git Commit Boundary vs. `.gitignore`

- **Committed to Git:** `src/`, `submissions/`, `tests/`, `scripts/`, `docs/` (including `docs/references.bib`), `experiments/` (`README.md`, `benchmarks/*.md`, `results/*.json` `<= 250 KB` each, `negative_results.md`), deterministic JSON manifests & structural analyses under `data/benchmarks/*.json` and `data/structures/*.json`, and root governance/packaging files.
- **Excluded via `.gitignore` (local artifacts & external toolchains):**
  - Structural & binary formats globally: `*.cif`, `*.pdb`, `*.sqlite`, `*.db`, `*.pdf`, plus `data/structures/alphafold/*` (restored via `make fetch-structures`).
  - Raw benchmark runs & caches: `outputs/` (except `.gitkeep`), `data/cache/`, `data/downloads/`, `data/corpus*/`.
  - Local external solver binaries & pretrained checkpoints: `.tools/` (resolved by `src/allostery/_shared.py` and `src/allostery/_learned_shared.py`; wrappers execute external binaries inside `tempfile.TemporaryDirectory()` with `cwd=tmpdir` and skip cleanly in offline CI).
  - Secrets, virtual environments & build/test caches: `.env`, `.venv/`, `dist/`, `build/`, `.coverage`, `htmlcov/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/`.

Full data provenance and reconstruction commands live in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).

---

## 4. Key Engineering Design Decisions

1. **Domain-Bounded `src/{evalpipe,allostery}` Layout:** Keeps blind evaluation strictly decoupled from solver implementations, enabling fast structure-free CI without circular dependencies.
2. **Modular 5-Component `evalpipe` Runtime + Centralized `allostery.registry`:** Decomposes solver execution, liveness monitoring (`watchdog.py`), specificity calibration (`specificity.py`), cross-environment export (`exporter.py`), and scaffolding (`scaffold.py`) into focused, independently testable units while exposing all 50 active baselines through one canonical registry.
3. **CI-Enforced 1-to-1 Test Mirroring & Unified Runner:** Mirrors every module in `src/evalpipe/`, `src/allostery/`, and `scripts/` to its matching test module under `tests/` and consolidates all paradigm benchmark orchestration into `scripts/run_benchmarks.py`.
4. **Single-Source-of-Truth Living Ledgers:** Volatile benchmark numbers live exclusively in `experiments/results/*.json` (`<= 250 KB`), `experiments/README.md`, and `experiments/benchmarks/*.md`, while `ARCHITECTURE.md` stays strictly structural.
5. **Continuous Automated Hygiene in CI:** Enforces AST import isolation, Git tracking boundaries, compact JSON size caps, portable Markdown links, strict BibTeX compilation validity, retired-identifier bans, and 1-to-1 test mirroring on every push and PR via [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py).
