# System Architecture

> **Design Objective:** Provide a domain-bounded, scientifically isolated, plug-and-play, and reproducible research software architecture for allosteric site discovery (`v0.6.0`). Every solver—whether a classical physics baseline, traditional ML model, deep learning model, hybrid solver, future Stage 2+ quantum propagator, or collaborator submission—plugs into a single immutable evaluation and comparison harness (`evalpipe 0.5.0` / Protocol `v3.4`) with strict AST-enforced one-way dependencies, Dual-Track & Policy D2 4-Paradigm parity enforcement, and automated repository hygiene.

---

## 1. Four-Layer Collaborative Architecture

The repository separates frozen evaluation infrastructure, validated core methods, collaborator sandboxes, and lightweight committed research ledgers:

```text
src/
├── evalpipe/                 # Layer 1: Frozen Evaluation & Comparison Harness (evalpipe 0.5.0 / Protocol v3.4)
│   ├── cli.py                # Typer CLI (verify-manifests | inspect-structure | evaluate | compare | specificity | init-solver | export-inputs | evaluate-predictions)
│   ├── contract.py           # Canonical AllostericSolver Protocol, SolverMetadata/SolverOutput, HybridSubtype & report schemas
│   ├── runner.py             # Dynamic importlib solver loader, CPU-progress watchdog (300s stall / 7,200s compute ceiling), holdout-guarded evaluator & specificity runner
│   ├── compare.py            # Fairness-guarded comparator, Policy D2 4-paradigm & Track A/B parity guard, one-sided superiority + dual m_paradigm + m_global=48 Holm
│   ├── sanity_solvers.py     # Built-in RandomNoiseSolver & NaiveProximitySolver sanity controls
│   ├── models.py             # BenchmarkEntry, TierManifest, ResidueInfo & ProjectionResult Pydantic schemas (v1.2 4-tier)
│   ├── manifests.py          # SHA-256 verification, Needleman-Wunsch alignment & multi-seed TM-score leakage audit
│   ├── hygiene.py            # mmCIF parser (altLoc tie-breaking, MSE->MET), _asm1.cif fallback resolution, R1/R2/R3 guardrails, synthetic R1->R2/R3 & 300-pt rSASA
│   ├── projection.py         # Hazen probit Projection Layer (score_cohesion_sigma = 1.4), symmetry-collapsed Top-5 & native discrete pocket extraction
│   ├── controls.py           # Control 1, single-patch symmetry-preserving Control 2A null, Within-Protein Z_spatial & Nulls N1-N4
│   ├── metrics.py            # Tie-averaged PR-AUC, AUROC, EF@5%/10%, max-JI@Top-K (JI>=0.25), per-instance multi-ligand DCA/DCC
│   └── stats.py              # Dual-scale Holm-Bonferroni, one-sided Wilcoxon, order-invariant BCa, TOST, tolerance-aware anti-cancellation & OLS co-gate
│
└── allostery/                # Layer 2: Validated Core Research Library (Symmetric 4-Paradigm Layout)
    ├── interface.py          # Re-export of canonical evalpipe.contract symbols
    ├── _learned_shared.py    # Shared learned-solver utilities (.tools/ env resolvers, v1.2 L2/L3 + Strict-L0 leakage registry, dual SE(3) drift)
    ├── classical/            # Pure Classical Physics Baselines (25 active zero-ML solvers + 2 sanity controls; 4 active semantic modules)
    │   ├── _shared.py              # SE(3) canonicalization, coord hashing, residue lookup & .tools/ binary resolvers
    │   ├── graph_diffusion.py      # STT/Kirchhoff resistance & compliance, GNM-Markov, Bond-to-Bond (Track A & BagPype), RIN Betweenness
    │   ├── elastic_networks.py     # GNM/ANM PRS, ESSA (Track A & ProDy), SBSMMA, GNM Transfer Entropy
    │   ├── percolation_rigidity.py # Ohm stochastic percolation, ProFlex/FIRST rigidity percolation, AWSEM Frustratometer
    │   └── cavity_geometry.py      # Zero-ML FPocket Volume (HEADER 10), GHECOM, pyKVFinder, AutoSite/AutoGrid4
    ├── ml/                   # Pure Traditional Machine Learning (3 solvers; uses_external_ml=True, zero neural networks)
    │   └── pocket_descriptors.py   # FPocket Pocket Score (HEADER 0 PLS), FPocket Drug Score (GLM), P2Rank v2.5.1 (Random Forest)
    ├── dl/                   # Pure Deep Learning (13 solvers across 3 architectural modules; uses_external_ml=True)
    │   ├── voxel_cnn.py            # 3D Voxel CNNs: Kalasanty (3D U-Net), PUResNet v1 (3D ResNet-UNet)
    │   ├── geometric_gnn.py        # 3D Geometric GNNs/Transformers: PocketMiner, PeSTo, GrASP, VN-EGNN, UniSite-3D
    │   └── plm_foundation.py       # PLM & Foundation Probes: BindEmbed21, CryptoBench, UniSite-1D, Seq2Pocket (GBS), Seq2Pocket-CBS, AF2BIND
    └── hybrid/               # Formal 4th Paradigm: Hybrid & Cross-Paradigm Solvers (7 active solvers across H-CC / H-CM / H-CD / H-MD)
        ├── classical_hybrid.py     # Zero-ML H-CC hybrids: APOP, ESSA+FPocket
        └── learned_hybrid.py       # Learned H-CM / H-CD / H-MD hybrids: AlloPred, DeepPocket, DeepAllo, MEF-AlloSite, IFSite

submissions/                  # Layer 3: Collaborator & Experimental Method Sandbox
├── README.md                 # Fixed-vs-Flexible Dual-Track guide, Python & JSON workflows, holdout rules
└── _template/                # Reference Track A/B solver.py + structure-free CI unit test

experiments/                  # Layer 4: Committed Research Progress Ledger (SSOT)
├── README.md                 # Executive 4-paradigm leaderboard, active roadmap & Stage 2+ extension contract
├── benchmarks/               # Single living benchmark report per paradigm (classical_physics.md, traditional_ml.md, deep_learning.md, hybrid_methods.md)
├── results/                  # Compact, machine-verifiable summary JSONs (<= 250 KB each; *_tier1_*.json + rigid_negatives_calibration.json)
└── negative_results.md       # Permanent falsification & negative-results ledger (NR-000-NR-007)
```

*(Empty Stage 2–6 placeholder packages are intentionally omitted until implementation begins; disqualified `STRESS` / `NR-006`, retired wrapper-defined DCCM readouts / `NR-007`, and deprecated `COVIB` / `NR-004` dead code have been permanently removed from `src/allostery/` and preserved in [experiments/negative_results.md](experiments/negative_results.md).)*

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

1. **`evalpipe` never statically imports `allostery` or `submissions`.** Metrics, null models, Control 2A, specificity, and the Projection Layer cannot inspect solver internals or branch on algorithm identity. `evalpipe.runner` loads solvers dynamically via `importlib` at runtime.
2. **`allostery` and `submissions` depend one-way on `evalpipe.contract` and `evalpipe.hygiene`** (`AllostericSolver`, `SolverMetadata`, `SolverOutput`, `CleanedStructure`, `GraphBundle`), guaranteeing every solver consumes the exact same cleaned structure and resolution-guarded graph (`R1`/`R2`/`R3`).
3. **`src/*` never imports `scripts/` or `tests/`.** Sibling paradigm domains under `src/allostery/{classical,ml,dl,hybrid}` stay cleanly decoupled (shared learned-solver helpers live in `src/allostery/_learned_shared.py`).
4. **Automated Enforcement:** [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py) parses the Python AST of every file under `src/` on every `make hygiene` and `make check-ci` run, failing immediately on any cross-boundary static import.

---

## 2. `evalpipe 0.5.0` (`Protocol v3.4`) Contract & `v1.2` 4-Tier Data Flow

`evalpipe 0.5.0` implements **Protocol `v3.4`** over the SHA-256 locked **`v1.2` 4-tier benchmark suite** (`71` entries: `25` `tier1_dev`, `25` `tier2_holdout`, `7` `tier3_challenge`, `14` size-matched `aux_rigid_negatives`; see [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md)):

```mermaid
flowchart LR
    MAN["data/benchmarks/<br/>4 SHA-256 Locked v1.2 Tiers<br/>(25 Dev / 25 Holdout / 7 Tier3 / 14 Aux)"]
    HYG["evalpipe.hygiene<br/>_asm1 Fallback + R1/R2/R3 + MSE->MET<br/>+ GraphBundle + Covariates"]
    SOL["AllostericSolver<br/>(allostery/* or submissions/*)<br/>CPU Watchdog (300s Stall / 7200s Cap)"]
    PROJ["evalpipe.projection<br/>Hazen Probit (sigma=1.4)<br/>+ Symmetry-Collapsed Top-5"]
    MET["evalpipe.{metrics,controls,stats}<br/>Tie-Avg PR-AUC, AUROC, Per-Instance DCA/DCC,<br/>Z_spatial Specificity, One-Sided Dual Holm"]

    MAN --> HYG --> SOL --> PROJ --> MET
```

- **Canonical `AllostericSolver` Contract ([src/evalpipe/contract.py](src/evalpipe/contract.py)):**
  - `SolverMetadata` (Pydantic `BaseModel`): immutable declaration of `solver_name`, `family`, `paradigm`, `taxonomy_group` (`"classical" | "traditional_ml" | "deep_learning" | "hybrid" | "quantum_propagator" | "coarse_grained" | "hardware_nisq" | "sanity_control"`), optional `hybrid_subtype` (`"H-CC" | "H-CM" | "H-CD" | "H-MD"`, required whenever `taxonomy_group == "hybrid"`), `track` (`"A" | "B" | "C"`), `r3_policy` (`"native_ca" | "sequence_only" | "reconstructed_geometry" | "unsupported"`), `uses_orthosteric_seed`, `uses_custom_graph`, `uses_external_ml`, optional `training_source` & `leakage_clean_targets`, `hyperparameters`, and `version`. Declaring `track == "A"` with `uses_custom_graph=True` or `uses_external_ml=True` raises a `ValidationError`.
  - `SolverOutput` (Pydantic `BaseModel`): validated per-residue scores (`residue_keys`, `residue_scores`), optional symmetric $N \times N$ `connectivity_matrix`, `metadata`, and `runtime_sec`, rejecting empty outputs, length mismatches, or `NaN`/`Inf` entries; constant degenerate distal outputs (`np.ptp(distal_scores) <= 1e-12`) are flagged `status="failed_degenerate"`.
  - `AllostericSolver.solve(structure, graph, orthosteric_keys, *, seed=42) -> SolverOutput`.
- **Protocol `v3.4` Scientific-Neutral Safeguards:**
  - **Policy D2 4-Paradigm Taxonomy:** Symmetrically evaluates `classical`, `traditional_ml`, `deep_learning`, and `hybrid` (`H-CC`, `H-CM`, `H-CD`, `H-MD`) under single static apo parity, `(track, seed, ml)` parity guards, and native `--target-ids` / `--exclude-targets` Zero-Leakage (`L2/L3` & `Strict-L0`) subset comparisons.
  - **One-Sided Dual-Scale Holm–Bonferroni & Prevalence-Neutral Co-Gate:** Combines exact tie-averaged `PR-AUC` (one-sided superiority Wilcoxon $p$-values with both within-paradigm `m_paradigm` and global `m_global = 48` Holm–Bonferroni $p$-values), unconditionally neutral `AUROC`, prevalence/size-adjusted OLS (`~ log(pi_p) + log(N_dist)`), order-invariant BCa bootstrap, tolerance-aware `opposite_sign_cancellation < -0.03`, 50/50 IPW non-regression, and stratum-pure cluster collapsing (`n_eff = 24`).
  - **Hazen-Probit Projection, Symmetry-Collapsed `Top-5`, Per-Instance `DCA/DCC` & Native `Z_spatial` Specificity:** Hazen midpoint probit normal-scores cohesion locked at `score_cohesion_sigma = 1.4` over uniform `n_surf`, persistent chain-interleaved homodimer tie-breaking, symmetry-collapsed `Top-5` (`project_symmetry_collapsed_top5_sites`) & native discrete pocket extraction (`extract_native_discrete_pocket_sites`), `len(ts) >= 3` multi-site `max-JI@Top-5` (`JI >= 0.25`), per-instance `(chain, resseq, comp)` Kabsch-aligned `DCA <= 4.0 Å` / `DCC <= 10.0 Å`, single-patch symmetry-preserving Control 2A null (`beta = 0.5`), synthetic `R1 -> R2` & `R1 -> R3` degradation ablations, native `evalpipe specificity` Within-Protein $Z_{\text{spatial}}$ + `log(N_surf)` residualization, and orthosteric-masked `N4`.
  - **Holdout Anti-Peeking Guard:** `tier1_dev` (`n = 25`) and `aux_rigid_negatives` (`n = 14`) are open for development and specificity calibration; `tier2_holdout` (`n = 25`) and `tier3_challenge` (`n = 7`) raise `PermissionError` unless explicit unlock flags (`--confirm-one-shot-holdout`, `--unlock-tier3`) are passed and logged with Git SHA, dirty status, and solver SHA-256.
  - **Cross-Environment JSON Parity:** `evalpipe export-inputs` writes strictly ground-truth-free JSON bundles (zero `allosteric_residues`), and `evalpipe evaluate-predictions` feeds external JSON predictions into the exact same scoring, projection, control, and comparison pipeline.

---

## 3. Repository Naming, Mirroring & Workspace Boundaries

### Shared Tracked Directories

| Directory | Purpose | Concrete Examples |
| :--- | :--- | :--- |
| **`src/evalpipe/`** | Frozen evaluation & comparison harness | `cli.py`, `contract.py`, `runner.py`, `controls.py`, `metrics.py`, `stats.py` |
| **`src/allostery/`** | Core validated discovery library (symmetric 4-paradigm domains) | `classical/{_shared,graph_diffusion,elastic_networks,percolation_rigidity,cavity_geometry}.py`, `ml/pocket_descriptors.py`, `dl/{voxel_cnn,geometric_gnn,plm_foundation}.py`, `hybrid/{classical_hybrid,learned_hybrid}.py` |
| **`submissions/<method>/`** | Collaborator & prototype solver sandboxes | `submissions/_template/solver.py`, `submissions/_template/test_template_solver.py` |
| **`experiments/`** | Committed research progress hub (4 living reports + compact JSONs `<= 250 KB`) | `experiments/README.md`, `experiments/benchmarks/{classical_physics,traditional_ml,deep_learning,hybrid_methods}.md`, `experiments/results/{classical,traditional_ml,deep_learning,hybrid}_tier1_*.json`, `experiments/results/rigid_negatives_calibration.json`, `experiments/negative_results.md` |
| **`data/benchmarks/`** | SHA-256 locked `v1.2` benchmark manifests & leakage audit | `tier1_dev.json`, `tier2_holdout.json`, `tier3_challenge.json`, `aux_rigid_negatives.json`, `manifest_hashes.json`, `leakage_audit.json` |
| **`docs/`** | Living scientific docs & canonical BibTeX bibliography (`240` entries) | `docs/background/`, `docs/theory/`, `docs/protocol/`, `docs/references.bib` |
| **`tests/<pkg>/`** | Strict **1-to-1 semantic mirroring** of `src/<pkg>/` | `tests/evalpipe/test_evalpipe_*.py`, `tests/allostery/test_{classical,ml,dl,hybrid}_*.py`, `tests/allostery/test_interface.py` |
| **`scripts/`** | Operational data, benchmark-runner & hygiene scripts | `scripts/fetch_structures.py`, `scripts/build_manifests.py`, `scripts/run_classical_baselines.py`, `scripts/run_learned_baselines.py`, `scripts/run_hybrid_baselines.py`, `scripts/repo_hygiene_check.py` |

### Local Gitignored Workspace Boundaries (`.tools/` & Personal AI/Workspace Files)

To keep the shared repository clean, portable, and free of binary or personal-tooling bloat, dedicated gitignored paths isolate non-shared local dependencies:

- **`.tools/` (Local External Solver Isolation):** Houses locally compiled or isolated third-party biophysical binaries, conda/micromamba environments, and downloaded ML/DL pretrained checkpoints (e.g., `fpocket`, `ProFlex`/`FIRST`, `ADFR`/`AutoSite`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `Kalasanty`, `PUResNet`, `UniSite`, `Seq2Pocket`, `ESM2`, `ProtT5`, `AF2BIND`, `DeepPocket`, `MEF-AlloSite`, `DeepAllo`) resolved by `src/allostery/classical/_shared.py` and `src/allostery/_learned_shared.py`. External binaries and model weights are never committed to Git; wrappers run inside `tempfile.TemporaryDirectory()` with `cwd=tmpdir` and skip cleanly in structure-free CI.
- **Personal AI & Local Workspace Boundary (`AGENTS.md`, `.agents/`, `src/*/AGENTS.md`, `.local/`, `.internal/`, `docs_zh/`):** Houses personal coding-agent instructions, workflow skills/hooks, scratch tooling, private literature-harvesting configs, and local translations that are strictly excluded from the shared Git repository. Nothing in these local paths may be tracked in Git, imported by `src/`/`tests/`/`scripts/`/`submissions/`, or linked from tracked documentation.

---

## 4. Git Commit Boundary vs. `.gitignore`

- **Committed to Git:**
  - `src/`, `submissions/`, `tests/`, `scripts/`, `docs/` (including `docs/references.bib`), `experiments/` (`README.md`, `benchmarks/*.md`, `results/*.json` `<= 250 KB` each, `negative_results.md`), `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`, `LICENSE`, `pyproject.toml`, `uv.lock`, `Makefile`, `.gitignore`, `.gitattributes`, `.github/`.
  - Deterministic JSON manifests & structural profiles: `data/benchmarks/*.json` and `data/structures/*.json`.
- **Excluded via `.gitignore` (local working data & personal tooling):**
  - Structural binaries: `*.cif`, `data/benchmarks/structures/*.cif`, `data/structures/*.cif`, `data/structures/alphafold/*` (restored via `make fetch-structures`).
  - Heavy benchmark run outputs & caches: `outputs/` (including raw per-solver JSONs in `outputs/runs/` and demo outputs in `outputs/demo/`), `data/cache/`, `data/downloads/`, `data/corpus*/`.
  - External toolchains & personal AI/local workspaces: `.tools/`, `AGENTS.md`, `.agents/`, `src/*/AGENTS.md`, `.local/`, `.internal/`, `docs_zh/`.
  - Non-redistributable PDFs, virtual environments & secrets: `Challenge-Statement.pdf`, `.env`, `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/`.

Full provenance and reconstruction commands are documented in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).

---

## 5. Key Engineering Design Decisions

1. **Domain-Bounded `src/{evalpipe,allostery}` Layout:** Keeps blind evaluation strictly decoupled from solver implementations, enabling fast structure-free CI without circular dependencies.
2. **Symmetric 4-Paradigm Modules + 1-to-1 Test Mirroring:** Organizes active core solvers cleanly by permanent paradigm domain (`classical/`, `ml/`, `dl/`, `hybrid/{classical_hybrid,learned_hybrid}.py`) with zero dead code or empty stub directories, mirrored 1-to-1 in `tests/`.
3. **Single-Source-of-Truth Living Ledgers:** Volatile benchmark numbers live exclusively in `experiments/results/*.json` (`<= 250 KB`), `experiments/README.md`, and the 4 symmetric living reports in `experiments/benchmarks/`, while `ARCHITECTURE.md` stays strictly structural and free of duplicated score tables.
4. **Canonical Contract Inside `evalpipe.contract` + Dual-Track & Policy D2 Guard:** Places `AllostericSolver`, `SolverMetadata`, `HybridSubtype`, and `SolverOutput` inside `evalpipe` so both `src/allostery/` and `submissions/` share one schema while `evalpipe` loads solvers dynamically via `importlib`, enforcing Track A vs. Track B and Policy D2 4-paradigm parity automatically.
5. **Continuous Automated Hygiene in CI:** Enforces AST import isolation, Git tracking boundaries (including excluding personal `AGENTS.md`), portable Markdown link resolution, retired-identifier bans, and compact JSON size limits on every push and PR via [scripts/repo_hygiene_check.py](scripts/repo_hygiene_check.py).
