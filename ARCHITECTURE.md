# System Architecture

> **Design Objective:** Provide a domain-bounded, scientifically isolated, plug-and-play, and reproducible research software architecture for allosteric site discovery. Every solver—whether a classical physics baseline, traditional ML model, deep learning model, cross-paradigm hybrid, quantum propagator, coarse-grained model, NISQ/FTQC circuit, or collaborator submission—plugs into a single immutable evaluation and comparison harness (`evalpipe`) with strict AST-enforced one-way dependencies, Dual-Track & D4 4-Group parity enforcement, and automated repository hygiene.

---

## 1. Four-Layer Collaborative Architecture

The repository separates frozen evaluation infrastructure, validated core methods, collaborator sandboxes, and lightweight committed research ledgers:

```text
src/
├── evalpipe/                 # Layer 1: Frozen Evaluation & Comparison Harness (evalpipe 0.3.0 / Protocol v3.2)
│   ├── cli.py                # Typer CLI (verify-manifests | inspect-structure | evaluate | compare | init-solver | export-inputs | evaluate-predictions)
│   ├── contract.py           # Canonical AllostericSolver Protocol, SolverMetadata/SolverOutput, EvalTaskInput & report schemas
│   ├── runner.py             # Dynamic importlib solver loader, uniform 900s SIGALRM timeout, holdout-guarded evaluator & JSON I/O
│   ├── compare.py            # Fairness-guarded comparator, D4 4-group taxonomy & Track A/B parity guard, Markdown/JSON leaderboard
│   ├── sanity_solvers.py     # Built-in RandomNoiseSolver & NaiveProximitySolver sanity controls
│   ├── models.py             # BenchmarkEntry, TierManifest, ResidueInfo & ProjectionResult Pydantic schemas (v1.0 4-tier)
│   ├── manifests.py          # SHA-256 verification, Needleman-Wunsch alignment & multi-seed TM-score leakage audit
│   ├── hygiene.py            # mmCIF parser (altLoc tie-breaking, MSE->MET), R1/R2/R3 guardrail, covariate flags & 300-pt rSASA
│   ├── projection.py         # Monotone-invariant Van der Waerden probit Projection Layer + chain-interleaved homodimer tie-breaking
│   ├── controls.py           # Control 1, distance-shell (+-5 A) contiguous BFS surface-patch Control 2A null & Nulls N1-N4
│   ├── metrics.py            # Tie-averaged PR-AUC, AUROC, EF@5%/10%, max-JI@Top-K (JI>=0.25), multi-site DCA/DCC & N x N diagnostics
│   └── stats.py              # Two-pass Holm-Bonferroni, Wilcoxon, order-invariant BCa, TOST, 50/50 IPW, OLS co-gate & stratum-pure clusters
│
└── allostery/                # Layer 2: Validated Core Research Library (4-Paradigm Layout)
    ├── interface.py          # Re-export of canonical evalpipe.contract symbols
    ├── _learned_shared.py    # Shared learned-solver utilities (.tools/ env resolvers, v1.0 leakage registry, dual SE(3) drift)
    ├── classical/            # Pure Classical Physics Baselines (18 papers / 28 active solvers + 2 controls; 5 semantic modules)
    │   ├── _shared.py              # SE(3) canonicalization, coord hashing, residue lookup & .tools/ binary resolvers
    │   ├── graph_diffusion.py      # STT/Kirchhoff resistance & compliance, GNM-Markov, Bond-to-Bond (Track A & BagPype), RIN Betweenness
    │   ├── elastic_networks.py     # GNM/ANM PRS, ESSA (Track A & ProDy), SBSMMA, EnCoM/NRGTEN, Bio3D NMA-CNA, GNM Transfer Entropy
    │   ├── percolation_rigidity.py # Ohm stochastic percolation, ProFlex/FIRST rigidity percolation, AWSEM Frustratometer
    │   ├── cavity_geometry.py      # Zero-ML FPocket Volume (HEADER 10), GHECOM, pyKVFinder, AutoSite/AutoGrid4
    │   └── conformational_modes.py # Binding Leverage / STRESS (Mitternacht & Berezovsky 2011; Clarke et al. 2016)
    ├── ml/                   # Pure Traditional Machine Learning (3 solvers; uses_external_ml=True, zero neural networks)
    │   └── pocket_descriptors.py   # FPocket Pocket Score (HEADER 0 PLS), FPocket Drug Score (GLM), P2Rank v2.5.1 (Random Forest)
    ├── dl/                   # Pure Deep Learning (12 solvers across 3 architectural modules; uses_external_ml=True)
    │   ├── voxel_cnn.py            # 3D Voxel CNNs: Kalasanty (3D U-Net), PUResNet v1 (3D ResNet-UNet)
    │   ├── geometric_gnn.py        # 3D Geometric GNNs/Transformers: PocketMiner, PeSTo, GrASP, VN-EGNN, UniSite-3D
    │   └── plm_foundation.py       # PLM & Spatial Smoothers: BindEmbed21, CryptoBench, UniSite-1D, Seq2Pocket (GBS), Seq2Pocket-CBS
    ├── hybrid/               # Quarantined Cross-Paradigm Reference & Future Quantum+AI Hybrids
    │   └── cross_paradigm.py       # Quarantined baselines: AlloPred, DeepAllo, IFSite + deprecated COVIB post-mortem
    ├── quantum/              # Stage 2-3: Quantum & coherent propagation formulations (H_chem, CTQW, ENAQT-Thermo, Q-CoVib)
    ├── coarsening/           # Stage 4: Schur/Kron & Galerkin dynamic block compression
    ├── hardware/             # Stage 5: NISQ & Early-FTQC hardware formulations
    └── interpret/            # Stage 6: 3D mmCIF overlays, PyMOL/ChimeraX bundles & Site Cards

submissions/                  # Layer 3: Collaborator & Experimental Method Sandbox
├── README.md                 # Fixed-vs-Flexible Dual-Track guide, Python & JSON workflows, holdout rules
└── _template/                # Reference Track A/B solver.py + structure-free CI unit test

experiments/                  # Layer 4: Committed Research Progress Ledger
├── README.md                 # Live v1.0 benchmark ceilings & active paradigm roadmap
├── benchmarks/               # Single living benchmark report per paradigm (classical_physics.md, traditional_ml.md, deep_learning.md, cross_paradigm_reference.md)
├── results/                  # Compact, machine-verifiable summary JSONs (< 250 KB each)
└── negative_results.md       # Permanent falsification & negative-results ledger (NR-000-NR-005)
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
3. **`src/*` never imports `scripts/` or `tests/`.** Sibling paradigm domains under `src/allostery/{classical,ml,dl,hybrid}` stay cleanly decoupled (shared learned-solver helpers live in `src/allostery/_learned_shared.py`).
4. **Automated Enforcement:** [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) parses the Python AST of every file under `src/` on every `make hygiene` and `make check-ci` run, failing immediately on any cross-boundary static import.

---

## 2. `evalpipe 0.3.0` (`Protocol v3.2`) Contract & `v1.0` 4-Tier Data Flow

`evalpipe 0.3.0` implements **Protocol `v3.2`** over the SHA-256 locked `v1.0` 4-tier benchmark suite (`70` entries: `25` `tier1_dev`, `24` `tier2_holdout`, `7` `tier3_challenge`, `14` `aux_rigid_negatives`; see [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md)):

```mermaid
flowchart LR
    MAN["data/benchmarks/<br/>4 SHA-256 Locked v1.0 Tiers<br/>(25 Dev / 24 Holdout / 7 Tier3 / 14 Aux)"]
    HYG["evalpipe.hygiene<br/>R1/R2/R3 Guardrails + MSE->MET<br/>+ GraphBundle + Covariates"]
    SOL["AllostericSolver<br/>(allostery/* or submissions/*)<br/>900s SIGALRM Timeout"]
    PROJ["evalpipe.projection<br/>Van der Waerden Probit<br/>+ Homodimer Tie-Break"]
    MET["evalpipe.{metrics,controls,stats}<br/>Tie-Avg PR-AUC, AUROC, OLS Co-Gate,<br/>BFS Surface-Patch C2A, Two-Pass Holm"]

    MAN --> HYG --> SOL --> PROJ --> MET
```

- **Canonical `AllostericSolver` Contract ([src/evalpipe/contract.py](src/evalpipe/contract.py)):**
  - `SolverMetadata` (Pydantic `BaseModel`): immutable declaration of `solver_name`, `family`, `paradigm`, `taxonomy_group` (`"classical" | "traditional_ml" | "deep_learning" | "cross_paradigm" | "quantum" | "sanity_control"`), `track` (`"A" | "B" | "C"`), `r3_policy`, `uses_orthosteric_seed`, `uses_custom_graph`, `uses_external_ml`, optional `training_source` & `leakage_clean_targets`, `hyperparameters`, and `version`. Declaring `track == "A"` with `uses_custom_graph=True` or `uses_external_ml=True` raises a `ValidationError`.
  - `SolverOutput` (Pydantic `BaseModel`): validated per-residue scores (`residue_keys`, `residue_scores`), optional symmetric $N \times N$ `connectivity_matrix`, `metadata`, and `runtime_sec`, rejecting empty outputs, length mismatches, or `NaN`/`Inf` entries; constant degenerate outputs (`np.ptp <= 1e-12`) are flagged `status="failed_degenerate"`.
  - `AllostericSolver.solve(structure, graph, orthosteric_keys, *, seed=42) -> SolverOutput`.
- **Protocol `v3.2` Scientific-Neutral Safeguards:**
  - **D4 4-Group Taxonomy & Quarantine:** Separates `classical`, `traditional_ml`, `deep_learning`, and quarantined `cross_paradigm` leaderboards with `(track, seed, ml)` parity guards and native `--target-ids` / `--exclude-targets` Zero-Leakage subset comparison.
  - **Two-Pass Holm–Bonferroni & Prevalence-Neutral Co-Gate:** Combines exact tie-averaged `PR-AUC`, unconditionally neutral `AUROC`, prevalence/size-adjusted OLS (`~ log(pi_p) + log(N_dist)`), order-invariant BCa bootstrap, 50/50 IPW non-regression, and stratum-pure cluster collapsing.
  - **Monotone-Invariant Projection & Surface-Patch Nulls:** Van der Waerden probit normal-scores cohesion (`score_cohesion_sigma = 1.0`), chain-interleaved homodimer tie-breaking, multi-site `max JI` (`JI >= 0.25`), Kabsch-aligned `DCA <= 4.0 Å` / `DCC <= 10.0 Å`, distance-shell (`±5 Å`) contiguous BFS surface-patch Control 2A null (`beta = 0.5`), and orthosteric-masked `N4`.
  - **Holdout Anti-Peeking Guard:** `tier1_dev` (`n = 25`) and `aux_rigid_negatives` (`n = 14`) are open for development and specificity calibration; `tier2_holdout` (`n = 24`) and `tier3_challenge` (`n = 7`) raise `PermissionError` unless explicit unlock flags (`--confirm-one-shot-holdout`, `--unlock-tier3`) are passed and logged with Git SHA, dirty status, and solver SHA-256.
  - **Cross-Environment JSON Parity:** `evalpipe export-inputs` writes strictly ground-truth-free JSON bundles (zero `allosteric_residues`), and `evalpipe evaluate-predictions` feeds external JSON predictions into the exact same scoring, projection, control, and comparison pipeline.

---

## 3. Repository Naming, Mirroring & Workspace Boundaries

### Shared Tracked Directories

| Directory | Purpose | Concrete Examples |
| :--- | :--- | :--- |
| **`src/evalpipe/`** | Frozen evaluation & comparison harness | `cli.py`, `contract.py`, `runner.py`, `controls.py`, `metrics.py`, `stats.py` |
| **`src/allostery/`** | Core validated discovery library (4-paradigm semantic domains) | `classical/{_shared,graph_diffusion,elastic_networks,percolation_rigidity,cavity_geometry,conformational_modes}.py`, `ml/pocket_descriptors.py`, `dl/{voxel_cnn,geometric_gnn,plm_foundation}.py`, `hybrid/cross_paradigm.py`, `quantum/` |
| **`submissions/<method>/`** | Collaborator & prototype solver sandboxes | `submissions/_template/solver.py`, `submissions/_template/test_template_solver.py` |
| **`experiments/`** | Committed research ledger (living reports + compact JSONs `< 250 KB`) | `experiments/benchmarks/{classical_physics,traditional_ml,deep_learning,cross_paradigm_reference}.md`, `experiments/results/*.json`, `experiments/negative_results.md` |
| **`data/benchmarks/`** | SHA-256 locked `v1.0` benchmark manifests & leakage audit | `tier1_dev.json`, `tier2_holdout.json`, `tier3_challenge.json`, `aux_rigid_negatives.json`, `manifest_hashes.json` |
| **`docs/`** | Living scientific docs & canonical BibTeX bibliography | `docs/background/`, `docs/theory/`, `docs/protocol/`, `docs/references.bib` |
| **`tests/<pkg>/`** | Strict **1-to-1 semantic mirroring** of `src/<pkg>/` | `tests/evalpipe/test_evalpipe_*.py`, `tests/allostery/test_{classical,ml,dl,hybrid}_*.py`, `tests/allostery/test_interface.py` |
| **`scripts/`** | Operational data, benchmark-runner & hygiene scripts | `scripts/fetch_structures.py`, `scripts/build_manifests.py`, `scripts/run_classical_baselines.py`, `scripts/run_learned_baselines.py`, `scripts/repo_hygiene_check.py` |

### Local Gitignored Workspace Boundaries (`.tools/` & `.local/`)

To keep the shared repository clean, portable, and free of binary or personal-tooling bloat, dedicated gitignored directories isolate non-shared local dependencies:

- **`.tools/` (Local External Solver Isolation):** Houses locally compiled or isolated third-party biophysical binaries, conda/micromamba environments, and downloaded ML/DL pretrained checkpoints (e.g., `fpocket`, `ProFlex`/`FIRST`, `ADFR`/`AutoSite`, `R`/`Bio3D`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `Kalasanty`, `PUResNet`, `UniSite`, `Seq2Pocket`, `ESM2`, `ProtT5`) resolved by `src/allostery/classical/_shared.py` and `src/allostery/_learned_shared.py`. External binaries and model weights are never committed to Git; wrappers run inside `tempfile.TemporaryDirectory()` and degrade gracefully or skip in structure-free CI.
- **`.local/` & `.agents/` (Personal Workspace Boundary):** Houses personal workflow notes, scratch tooling, private literature-harvesting configs, and tool-specific local agent customizations (`.agents/`, `src/*/AGENTS.md`) that are not part of the shared scientific codebase. Only the vendor-neutral root `AGENTS.md` is tracked in Git. Nothing under `.local/` or `.agents/` may be imported by `src/`, `tests/`, `scripts/`, or `submissions/`, nor linked from tracked documentation.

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
2. **4-Paradigm Semantic Modules + 1-to-1 Test Mirroring:** Organizes core solvers cleanly by permanent paradigm domain (`classical/`, `ml/`, `dl/`, `hybrid/`, plus Stage 2–6 `quantum/`, `coarsening/`, `hardware/`, `interpret/`) rather than temporal project phases, with every module mirrored 1-to-1 in `tests/`.
3. **Single-Source-of-Truth Living Ledgers:** Volatile benchmark numbers live exclusively in `experiments/results/*.json` (`< 250 KB`) and the 4 living reports in `experiments/benchmarks/`, while `ARCHITECTURE.md` stays strictly structural and free of duplicated score tables.
4. **Canonical Contract Inside `evalpipe.contract` + Dual-Track & D4 Guard:** Places `AllostericSolver`, `SolverMetadata`, and `SolverOutput` inside `evalpipe` so both `src/allostery/` and `submissions/` share one schema while `evalpipe` loads solvers dynamically via `importlib`, enforcing Track A vs. Track B and pure-paradigm vs. quarantined cross-paradigm parity automatically.
5. **Continuous Automated Hygiene in CI:** Enforces AST import isolation, Git tracking boundaries, portable Markdown link resolution, stale-identifier bans, and compact JSON size limits on every push and PR via [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py).
