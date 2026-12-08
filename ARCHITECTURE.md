# System Architecture

> **Design Objective:** Provide a domain-bounded, scientifically isolated, plug-and-play, and reproducible research software architecture for allosteric site discovery. Every solver—whether a classical physics baseline, ML/DL model, quantum propagator, coarse-grained model, NISQ/FTQC circuit, hybrid prior, or collaborator submission—plugs into a single immutable evaluation and comparison harness (`evalpipe`) with strict AST-enforced one-way dependencies, Dual-Track parity enforcement, and automated repository hygiene.

---

## 1. Four-Layer Collaborative Architecture

The repository separates frozen evaluation infrastructure, validated core methods, collaborator sandboxes, and lightweight committed research ledgers:

```text
src/
├── evalpipe/                 # Layer 1: Frozen Evaluation & Comparison Harness (v0.2.1 / Protocol v3.1)
│   ├── cli.py                # Typer CLI (verify-manifests | inspect-structure | evaluate | compare | init-solver | export-inputs | evaluate-predictions)
│   ├── contract.py           # Canonical AllostericSolver Protocol, SolverMetadata/SolverOutput, EvalTaskInput & report schemas
│   ├── runner.py             # Dynamic importlib solver loader, holdout-guarded evaluator, JSON export/eval & scaffolder
│   ├── compare.py            # Fairness-guarded head-to-head comparator, Track A/B parity guard & Markdown/JSON leaderboard
│   ├── sanity_solvers.py     # Built-in RandomNoiseSolver & NaiveProximitySolver sanity controls
│   ├── models.py             # BenchmarkEntry, TierManifest, ResidueInfo & ProjectionResult Pydantic schemas
│   ├── manifests.py          # SHA-256 verification, Needleman-Wunsch alignment & multi-seed TM-score leakage audit
│   ├── hygiene.py            # mmCIF parser (altLoc tie-breaking), R1/R2/R3 guardrail, covariate flags & 300-pt rSASA
│   ├── projection.py         # Size-invariant Projection Layer (Score-Prioritized Cohesive Core + <=25% surface cap)
│   ├── controls.py           # Control 1, surface-patch Control 2A null (beta=0.5), distance-shell residue null & Nulls N1-N5
│   ├── metrics.py            # Tie-averaged PR-AUC, AUROC, EF@5%/10%, max-JI@Top-K (JI>=0.25) & N x N connectivity diagnostics
│   └── stats.py              # Paired Wilcoxon, Holm-Bonferroni, BCa bootstrap, TOST, 50/50 IPW, OLS co-gate & O'Brien-Fleming
│
└── allostery/                # Layer 2: Validated Core Research Library
    ├── interface.py          # Re-export of canonical evalpipe.contract symbols
    ├── classical/            # Certified 17-paper / 27-solver Classical Physics Baselines (5 semantic modules)
    │   ├── _shared.py              # Deduplicated SE(3) canonicalization, coord hashing, residue lookup & .tools/ path resolvers
    │   ├── graph_diffusion.py      # STT/Kirchhoff resistance & compliance, GNM-Markov, Bond-to-Bond (Track A & BagPype), RIN Betweenness
    │   ├── elastic_networks.py     # GNM/ANM PRS, ESSA (Track A & ProDy), SBSMMA, EnCoM/NRGTEN, Bio3D NMA-CNA
    │   ├── percolation_rigidity.py # Ohm stochastic percolation, ProFlex/FIRST rigidity percolation, AWSEM Frustratometer
    │   ├── cavity_geometry.py      # FPocket (pure geometric Pocket Score), GHECOM, pyKVFinder, AutoSite/ADFR
    │   └── conformational_modes.py # COVIB (OpenMM all-atom Lanczos HVP + ZIG-ZAG curvilinear flexing)
    ├── ml/                   # Certified 11-paper Track B-ML Baselines (uses_external_ml=True, Full + Zero-Leakage)
    │   ├── _shared.py              # ML manifest loader, .tools/ env resolver, tier1_dev leakage registry & dual SE(3) drift helper
    │   ├── pocket_ml.py            # M1: FPocket Drug Score, P2Rank 2.5.1, AlloPred (orthosteric-seeded SVM)
    │   ├── geometric_dl.py         # M2: PocketMiner (GVP-GNN), PeSTo (i_v4_1 ch3), GrASP (GAT), VN-EGNN
    │   └── plm_foundation.py       # M3/M4: BindEmbed21 (ProtT5), DeepAllo (ProtBert+AutoGluon), CryptoBench (ESM2-3B), IFSite (ESM-IF1)
    ├── quantum/              # Quantum & coherent propagation formulations (H_chem, CTQW, ENAQT-Thermo, Q-CoVib)
    ├── coarsening/           # Schur/Kron & Galerkin dynamic block compression
    ├── hardware/             # NISQ & Early-FTQC hardware formulations
    ├── hybrid/               # MD-free surface/cryptic prior fusion (Track B)
    └── interpret/            # 3D mmCIF overlays, PyMOL/ChimeraX bundles & Site Cards

submissions/                  # Layer 3: Collaborator & Experimental Method Sandbox
├── README.md                 # Fixed-vs-Flexible Dual-Track guide, Python & JSON workflows, holdout rules
└── _template/                # Reference Track A/B solver.py + structure-free CI unit test

experiments/                  # Layer 4: Committed Research Progress Ledger
├── README.md                 # Live benchmark ceilings & active paradigm roadmap
├── benchmarks/               # Single living benchmark report per paradigm (classical_physics.md, ml_dl.md)
├── results/                  # Compact, machine-verifiable summary JSONs (< 250 KB each)
└── negative_results.md       # Permanent falsification & negative-results ledger
```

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

1. **`evalpipe` never statically imports `allostery` or `submissions`.** Metrics, null models, Control 2A, and the Projection Layer cannot inspect solver internals or branch on algorithm identity. `evalpipe.runner` loads solvers dynamically via `importlib` at runtime.
2. **`allostery` and `submissions` depend one-way on `evalpipe.contract` and `evalpipe.hygiene`** (`AllostericSolver`, `SolverMetadata`, `SolverOutput`, `CleanedStructure`, `GraphBundle`), guaranteeing every solver consumes the exact same cleaned structure and resolution-guarded graph (`R1`/`R2`/`R3`).
3. **`src/*` never imports `scripts/` or `tests/`.**
4. **Automated Enforcement:** [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) parses the Python AST of every file under `src/` on every `make hygiene` and `make check-ci` run, failing immediately on any cross-boundary static import.

---

## 2. `evalpipe` `0.2.1` (`Protocol v3.1`) Hardening & Contract

`evalpipe` `0.2.1` implements **Protocol v3.1** (red-team certified; see [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md)):

- **Canonical `AllostericSolver` Contract ([src/evalpipe/contract.py](src/evalpipe/contract.py)):**
  - `SolverMetadata` (Pydantic `BaseModel`): immutable declaration of `solver_name`, `family`, `paradigm` (`"classical_physics" | "ml_dl" | "quantum_propagator" | "coarse_grained" | "hardware_nisq" | "hybrid_prior" | "sanity_control"`), `track` (`"A" | "B" | "C"`), `uses_orthosteric_seed`, `uses_custom_graph`, `uses_external_ml`, optional `training_source` & `leakage_clean_targets`, `hyperparameters`, and `version`. Declaring `track == "A"` with `uses_custom_graph=True` or `uses_external_ml=True` raises a `ValidationError`.
  - `SolverOutput` (Pydantic `BaseModel`): validated per-residue scores (`residue_keys`, `residue_scores`), optional symmetric $N \times N$ `connectivity_matrix`, `metadata`, and `runtime_sec`, rejecting empty outputs, length mismatches, or `NaN`/`Inf` entries.
  - `AllostericSolver.solve(structure, graph, orthosteric_keys, *, seed=42) -> SolverOutput`.
- **Protocol v3.1 Scientific-Neutral Hardening & `0.2.1` ML Parity:**
  - **Size-Neutral Composite Exponent (`beta = 0.5`):** Calibrates pocket scoring against site-size inflation while preserving sensitivity to compact allosteric pockets.
  - **Hit-Rate Threshold (`JI >= 0.25`):** Standardizes `Top-K` pocket hit detection alongside continuous `max-JI@Top-5`.
  - **Surface-Patch Control 2A Null:** Replaces naive i.i.d. residue shuffling with spatially coherent surface-patch sampling at matched orthosteric distance so spatially smooth solvers cannot artificially inflate Control 2A significance.
  - **Tie-Averaged Average Precision (AP):** Eliminates deterministic sort-order bias when solvers emit tied or constant residue scores.
  - **Native Zero-Leakage Subset Comparison (`0.2.1`):** `evalpipe compare` labels `B (Physics)` vs. `B (ML)` cleanly and supports `--target-ids` / `--exclude-targets` for native paired Holm-Bonferroni / Wilcoxon / BCa statistical tests on leakage-clean target subsets without altering any metric formula.
  - **Holdout Anti-Peeking Guard:** `tier1_dev` is open by default; `tier2a_checkpoint`, `tier2b_holdout`, and `tier3_challenge` raise `PermissionError` unless explicit unlock flags (`--unlock-tier2a`, `--confirm-one-shot-holdout`, `--unlock-tier3`) are passed and logged with Git SHA, dirty status, and solver SHA-256.
  - **Cross-Environment JSON Parity:** `evalpipe export-inputs` writes strictly ground-truth-free JSON bundles (zero `allosteric_residues`), and `evalpipe evaluate-predictions` feeds external JSON predictions into the exact same scoring, projection, control, and comparison pipeline.

---

## 3. Repository Naming, Mirroring & Workspace Boundaries

### Shared Tracked Directories

| Directory | Purpose | Concrete Examples |
| :--- | :--- | :--- |
| **`src/evalpipe/`** | Frozen evaluation & comparison harness | `cli.py`, `contract.py`, `runner.py`, `controls.py`, `metrics.py`, `stats.py` |
| **`src/allostery/`** | Core validated discovery library (semantic domains) | `classical/{_shared,graph_diffusion,elastic_networks,percolation_rigidity,cavity_geometry,conformational_modes}.py`, `ml/{_shared,pocket_ml,geometric_dl,plm_foundation}.py`, `quantum/` |
| **`submissions/<method>/`** | Collaborator & prototype solver sandboxes | `submissions/_template/solver.py`, `submissions/_template/test_template_solver.py` |
| **`experiments/`** | Committed research ledger (living reports + compact JSONs `< 250 KB`) | `experiments/benchmarks/{classical_physics,ml_dl}.md`, `experiments/results/*.json`, `experiments/negative_results.md` |
| **`data/benchmarks/`** | SHA-256 locked benchmark manifests & leakage audit | `tier1_dev.json`, `tier2a_checkpoint.json`, `tier2b_holdout.json`, `tier3_challenge.json`, `manifest_hashes.json` |
| **`docs/`** | Living scientific docs & canonical BibTeX bibliography | `docs/background/`, `docs/theory/`, `docs/protocol/`, `docs/references.bib` |
| **`tests/<pkg>/`** | Strict **1-to-1 semantic mirroring** of `src/<pkg>/` | `tests/evalpipe/test_evalpipe_*.py`, `tests/allostery/test_{classical,ml}_*.py`, `tests/allostery/test_interface.py` |
| **`scripts/`** | Operational data, benchmark-runner & hygiene scripts | `scripts/fetch_structures.py`, `scripts/run_{classical,ml}_baselines.py`, `scripts/repo_hygiene_check.py` |

### Local Gitignored Workspace Boundaries (`.tools/` & `.local/`)

To keep the shared repository clean, portable, and free of binary or personal-tooling bloat, two dedicated gitignored directories isolate non-shared local dependencies:

- **`.tools/` (Local External Solver Isolation):** Houses locally compiled or isolated third-party biophysical binaries, conda/micromamba environments, and downloaded ML/DL pretrained checkpoints (e.g., `fpocket`, `ProFlex`/`FIRST`, `ADFR`/`AutoSite`, `R`/`Bio3D`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `ESM2`, `ProtT5`) resolved by `src/allostery/{classical,ml}/_shared.py`. External binaries and model weights are never committed to Git; wrappers degrade gracefully or skip in structure-free CI.
- **`.local/` & `.agents/` (Personal Workspace Boundary):** Houses personal helper utilities, scratch tooling, private literature-harvesting configs, and tool-specific local agent customizations (`.agents/`, `src/*/AGENTS.md`) that are not part of the shared scientific codebase. Only the vendor-neutral root `AGENTS.md` is tracked in Git. Nothing under `.local/` or `.agents/` may be imported by `src/`, `tests/`, `scripts/`, or `submissions/`, nor linked from tracked documentation.

---

## 4. Git Commit Boundary vs. `.gitignore`

- **Committed to Git:**
  - `src/`, `submissions/`, `tests/`, `scripts/`, `docs/` (including `docs/references.bib`), `experiments/` (`README.md`, `benchmarks/*.md`, `results/*.json` `< 250 KB` each, `negative_results.md`), `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`, `AGENTS.md`, `LICENSE`, `pyproject.toml`, `uv.lock`, `Makefile`, `.gitignore`, `.gitattributes`, `.github/`.
  - Deterministic JSON manifests & structural profiles: `data/benchmarks/*.json` and `data/structures/*.json`.
- **Excluded via `.gitignore` (local working data):**
  - Structural binaries: `*.cif`, `data/benchmarks/structures/*.cif`, `data/structures/*.cif`, `data/structures/alphafold/*` (restored via `make fetch-structures`).
  - Heavy benchmark run outputs & caches: `outputs/` (including raw per-solver JSONs in `outputs/benchmarks/` and solver caches in `outputs/cache/`), `data/cache/`, `data/downloads/`, `data/corpus*/`.
  - External toolchains & personal workspaces: `.tools/`, `.local/`, `.agents/`, `src/*/AGENTS.md`, `.internal/`, `docs_zh/`.
  - Non-redistributable PDFs, virtual environments & secrets: `Challenge-Statement.pdf`, `.env`, `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/`.

Full provenance and reconstruction commands are documented in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).

---

## 5. Key Engineering Design Decisions

1. **Domain-Bounded `src/{evalpipe,allostery}` Layout:** Keeps blind evaluation strictly decoupled from solver implementations, enabling fast structure-free CI without circular dependencies.
2. **Semantic Physics Modules + 1-to-1 Test Mirroring:** Organizes core solvers by permanent biophysical domain (`graph_diffusion`, `elastic_networks`, `percolation_rigidity`, `cavity_geometry`, `conformational_modes`) rather than temporal project phases, with every module mirrored 1-to-1 in `tests/`.
3. **Lean Git Boundary + Compact Machine-Verifiable Ledgers:** Commits only distilled summary JSONs (`< 250 KB`) and one living benchmark report per paradigm in `experiments/`, while keeping raw per-solver JSONs (`outputs/benchmarks/`), mmCIF binaries, `.tools/`, and `.local/` strictly gitignored.
4. **Canonical Contract Inside `evalpipe.contract` + Dual-Track Guard:** Places `AllostericSolver`, `SolverMetadata`, and `SolverOutput` inside `evalpipe` so both `src/allostery/` and `submissions/` share one schema while `evalpipe` loads solvers dynamically via `importlib`, enforcing Track A vs. Track B parity automatically.
5. **Continuous Automated Hygiene in CI:** Enforces AST import isolation, Git tracking boundaries, portable Markdown link resolution, stale-identifier bans, and compact JSON size limits on every push and PR via [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py).
