# System Architecture

> **Design Objective:** Provide a domain-bounded, scientifically isolated, plug-and-play, and reproducible research software architecture for allosteric site discovery. Every solver—whether a classical physics baseline, quantum propagator, coarse-grained model, NISQ/FTQC circuit, hybrid prior, or collaborator submission—plugs into a single immutable evaluation and comparison harness (`evalpipe`) with strict one-way dependencies, Dual-Track parity enforcement, and automated repository hygiene.

---

## 1. Four-Layer Collaborative Architecture

The repository separates frozen evaluation infrastructure, validated core methods, collaborator sandboxes, and lightweight experimental records:

```text
src/
├── evalpipe/                 # Layer 1: Frozen Evaluation & Team Comparison Harness
│   ├── cli.py                # Typer CLI (verify-manifests | inspect-structure | evaluate | compare | init-solver | export-inputs | evaluate-predictions)
│   ├── contract.py           # Canonical AllostericSolver Protocol, SolverMetadata/SolverOutput, EvalTaskInput & report schemas
│   ├── runner.py             # Dynamic importlib solver loader, holdout-guarded evaluator, JSON export/eval & scaffolder
│   ├── compare.py            # Fairness-guarded head-to-head comparator, Track A/B parity guard & Markdown/JSON leaderboard
│   ├── sanity_solvers.py     # Built-in RandomNoiseSolver & NaiveProximitySolver sanity controls
│   ├── models.py             # BenchmarkEntry, TierManifest, ResidueInfo & ProjectionResult Pydantic schemas
│   ├── manifests.py          # SHA-256 verification, Needleman-Wunsch alignment & multi-seed TM-score leakage audit
│   ├── hygiene.py            # mmCIF parser (altLoc tie-breaking), R1/R2/R3 guardrail, covariate flags & 300-pt rSASA
│   ├── projection.py         # Size-invariant Projection Layer (Score-Prioritized Cohesive Core + <=25% surface cap)
│   ├── controls.py           # Control 1, distance-prioritized Control 2A, distance-shell residue null & Nulls N1-N5
│   ├── metrics.py            # PR-AUC, AUROC, EF@5%/10%, max-JI@Top-K & N x N connectivity diagnostics
│   └── stats.py              # Paired Wilcoxon, Holm-Bonferroni, BCa bootstrap, TOST, 50/50 IPW, OLS co-gate & O'Brien-Fleming
│
├── allostery/                # Layer 2: Validated Core Research Library (Stages 1-6)
│   ├── interface.py          # Re-export of canonical evalpipe.contract symbols
│   ├── classical/            # Stage 1: GNM/CTRW, ENM PRS, Kirchhoff R_ij/L_jj+, Bond-to-Bond M(beta)
│   ├── quantum/              # Stage 2-3: H_chem, Q-ENAQT-Thermo, H_osc, Q-CoVib
│   ├── coarsening/           # Stage 4: Schur/Kron & Galerkin dynamic block compression
│   ├── hardware/             # Stage 5: NISQ & Early-FTQC hardware formulations
│   ├── hybrid/               # Stage 6: MD-free surface/cryptic prior fusion (Track B)
│   └── interpret/            # 3D mmCIF overlays, PyMOL/ChimeraX bundles & Site Cards
│
└── litpipe/                  # Secondary Tooling: Rate-limited, cached literature retrieval pipeline
    ├── cli.py                # Typer CLI (uv run litpipe)
    ├── pipeline.py           # Search, deduplication & full-text download
    ├── s2_client.py          # Semantic Scholar Academic Graph client
    ├── sources.py            # Crossref, OpenAlex, Europe PMC, arXiv connectors
    ├── cache.py              # Persistent local HTTP/JSON cache
    ├── rate_limit.py         # Token-bucket rate limiter
    └── models.py             # Pydantic schemas for papers & curation metadata

submissions/                  # Layer 3: Collaborator & Experimental Method Sandbox
├── README.md                 # Fixed-vs-Flexible Dual-Track guide, Python & JSON workflows, holdout rules
└── _template/                # Reference Track A/B solver.py + structure-free CI unit test

experiments/                  # Layer 4: Committed Research Progress Ledger
├── README.md                 # Active stage tracker & experiment logging conventions
├── runs/                     # Lightweight JSON evaluation summaries for committed milestones
├── notes/                    # Research memos, method ideas & ablation write-ups
└── negative_results.md       # Permanent falsification & negative-results ledger
```

### Strict One-Way Dependency Rules (AST-Enforced)

```mermaid
flowchart LR
    LIT["src/litpipe/<br/>(Literature Tooling)"]
    EVAL["src/evalpipe/<br/>(Frozen Harness + evalpipe.contract)"]
    ALLO["src/allostery/<br/>(Core Validated Solvers)"]
    SUB["submissions/<br/>(Teammate & Prototype Solvers)"]

    ALLO -- "static import: evalpipe.contract,<br/>CleanedStructure, GraphBundle" --> EVAL
    SUB -- "static import: evalpipe.contract,<br/>CleanedStructure, GraphBundle" --> EVAL
    EVAL -. "dynamic importlib load only<br/>(ZERO static imports of solvers)" .-> ALLO
    EVAL -. "dynamic importlib load only<br/>(ZERO static imports of solvers)" .-> SUB
    LIT -. "ZERO runtime imports" .- EVAL
    LIT -. "ZERO runtime imports" .- ALLO
```

1. **`evalpipe` never statically imports `allostery`, `litpipe`, or `submissions`.** Metrics, null models, Control 2A, and the Projection Layer cannot inspect solver internals or branch on algorithm identity. `evalpipe.runner` loads solvers dynamically via `importlib` at runtime.
2. **`allostery` and `submissions` depend one-way on `evalpipe.contract` and `evalpipe.hygiene`** (`AllostericSolver`, `SolverMetadata`, `SolverOutput`, `CleanedStructure`, `GraphBundle`), guaranteeing every solver consumes the exact same cleaned structure and resolution-guarded graph (`R1`/`R2`/`R3`).
3. **`litpipe` is completely standalone** and shares zero runtime dependencies with `evalpipe`, `allostery`, or `submissions`.
4. **Automated Enforcement:** [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) parses the Python AST of every file under `src/` on every `make hygiene` and CI run, failing immediately on any cross-boundary static import.

---

## 2. Canonical `AllostericSolver` Contract (`src/evalpipe/contract.py`)

Every core solver (`src/allostery/`) and collaborator plug-in (`submissions/<method>/`) implements the `@runtime_checkable` `AllostericSolver` protocol defined in [contract.py](src/evalpipe/contract.py) (re-exported in [interface.py](src/allostery/interface.py)):

- **`SolverMetadata` (Pydantic `BaseModel`):** Immutable declaration of `solver_name`, `family`, `paradigm`, `track` (`"A" | "B" | "C"`), `uses_orthosteric_seed`, `uses_custom_graph`, `uses_external_ml`, `hyperparameters`, and `version`. Enforces Track A parity via `@model_validator`: declaring `track == "A"` with `uses_custom_graph=True` or `uses_external_ml=True` raises a `ValidationError`.
- **`SolverOutput` (Pydantic `BaseModel`):** Validated per-residue scores (`residue_keys`, `residue_scores`), optional symmetric $N \times N$ `connectivity_matrix`, `metadata`, and `runtime_sec`, rejecting empty outputs, length mismatches, or `NaN`/`Inf` entries.
- **`AllostericSolver.solve(...)`:**
  ```python
  def solve(
      self,
      structure: CleanedStructure,
      graph: GraphBundle,
      orthosteric_keys: Sequence[str],
      *,
      seed: int = 42,
  ) -> SolverOutput: ...
  ```
- **Holdout Anti-Peeking Guard:** `tier1_dev` is open by default; `tier2a_checkpoint`, `tier2b_holdout`, and `tier3_challenge` raise `PermissionError` unless explicit unlock flags (`--unlock-tier2a`, `--confirm-one-shot-holdout`, `--unlock-tier3`) are passed and logged with Git SHA, dirty status, and solver SHA-256.
- **Cross-Environment JSON Parity:** `evalpipe export-inputs` writes strictly ground-truth-free JSON bundles (zero `allosteric_residues`), and `evalpipe evaluate-predictions` feeds external JSON predictions into the exact same scoring, projection, control, and comparison pipeline.

---

## 3. Repository Naming & Directory Conventions

| Directory | Purpose | Concrete Examples |
| :--- | :--- | :--- |
| **`docs/background/`** | Challenge scope & structural dossiers | `challenge_statement_and_scope.md`, `target_structural_dossier.md` |
| **`docs/theory/`** | Domain theory, biophysics, allostery atlas & quantum roadmap | `literature_review_synthesis.md`, `biochemical_first_principles.md`, `allostery_first_principles_atlas.md`, `quantum_biophysics_roadmap.md` |
| **`docs/protocol/`** | Frozen evaluation protocol, benchmark SOP & research workflow | `evaluation_protocol.md`, `benchmark_design_sop.md`, `discovery_workflow.md` |
| **`docs/reference/`** | External API & tooling references | `semantic_scholar_api.md` |
| **`configs/`** | Declarative `litpipe_<domain>.yaml` specs | `configs/litpipe_quantum_allostery.yaml`, `configs/litpipe_biophysics.yaml` |
| **`curation_outputs/`** | Canonical literature dataset & BibTeX bibliography | `curation_outputs/curated_literature_dataset.json` (`129` papers), `curation_outputs/references.bib` (`146` entries) |
| **`submissions/<method>/`** | Collaborator & prototype solver directories | `submissions/_template/solver.py`, `submissions/_template/test_template_solver.py` |
| **`experiments/`** | Committed research ledger (runs, notes, negative results) | `experiments/README.md`, `experiments/negative_results.md`, `experiments/runs/`, `experiments/notes/` |
| **`tests/<pkg>/`** | Mirrors `src/<pkg>/` with `test_<pkg>_*.py` | `tests/evalpipe/test_evalpipe_*.py`, `tests/allostery/`, `tests/litpipe/`, `tests/reference/` |
| **`scripts/`** | Operational data & hygiene scripts | `scripts/fetch_structures.py`, `scripts/build_manifests.py`, `scripts/profile_tier1_allostery.py`, `scripts/repo_hygiene_check.py` |

---

## 4. Git Commit Boundary vs. `.gitignore`

To keep version control fast, reviewable, and free of binary bloat:

- **Committed to Git (`~3 MB`):**
  - `src/`, `submissions/`, `tests/`, `scripts/`, `configs/litpipe_*.yaml`, `docs/`, `experiments/`, `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `LICENSE`, `pyproject.toml`, `uv.lock`, `Makefile`, `.env.example`, `.gitignore`, `.gitattributes`, `.github/`.
  - Deterministic JSON & BibTeX artifacts: `data/benchmarks/*.json` (4 tier manifests, `manifest_hashes.json`, `leakage_audit.json`), `data/structures/*.json`, `curation_outputs/curated_literature_dataset.json`, and `curation_outputs/references.bib`.
- **Excluded via `.gitignore` (local working data):**
  - Structural binaries: `*.cif`, `data/benchmarks/structures/*.cif`, `data/structures/*.cif`, `data/structures/alphafold/*` (restored via `make fetch-structures`).
  - Ephemeral caches, raw corpora & heavy run dumps: `data/cache/`, `data/downloads/`, `data/corpus*/`, `outputs/`.
  - Local-only non-canonical mirrors & internal QA notes: `docs_zh/`, `.internal/`.
  - Non-redistributable PDFs, environments & secrets: `Challenge-Statement.pdf`, `.env`, `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/`.

Full provenance and reconstruction commands are documented in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).

---

## 5. Key Engineering Design Decisions

1. **Domain-Bounded `src/{evalpipe,allostery,litpipe}` Layout:** Keeps blind evaluation strictly decoupled from solver implementations and literature tooling, enabling fast structure-free CI without circular dependencies.
2. **Lean Git Boundary + Deterministic Reconstruction:** Follows established scientific-computing practices (Wilson et al., 2017; Cookiecutter Data Science) by separating immutable external binaries (`.cif`, PDFs) from lightweight SHA-256 locked manifests reconstructed via `make fetch-structures`.
3. **Single-Source-of-Truth Documentation & Literature Corpus:** Consolidates all curated references into a single deduplicated `curation_outputs/curated_literature_dataset.json` + `references.bib` and maintains each scientific document as a living file under semantic `docs/` folders.
4. **Canonical Contract Inside `evalpipe.contract` + Dual-Track Guard:** Places `AllostericSolver`, `SolverMetadata`, and `SolverOutput` inside `evalpipe` so both `src/allostery/` and `submissions/` share one schema while `evalpipe` loads solvers dynamically via `importlib`, enforcing Track A vs. Track B parity automatically.
5. **Continuous Automated Hygiene in CI:** Enforces AST import isolation, Git tracking boundaries, portable Markdown link resolution, stale-path bans, and curation JSON integrity on every push and PR via `scripts/repo_hygiene_check.py`.
