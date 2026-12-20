# ADR-0002: Holdout Sanctity & Dual Zero-Leakage Co-Reporting

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Benchmarking allosteric site predictors is vulnerable to two distinct forms of data leakage that routinely inflate apparent accuracy:

1. **Benchmark Holdout Peeking & Multiplicity Erosion:** Inspecting, debugging on, or iteratively selecting models against confirmatory holdout targets turns a blind generalization test into an overfit development split. Even modest unlogged multiplicity degrades exact discrete Wilcoxon signed-rank power (e.g., on `n = 26`, a single pre-registered champion `m = 1` attains `77.9%` exact Monte Carlo power at $d = 0.5$, whereas unpruned exploration collapses confirmatory power).
2. **Pretraining Corpus Overlap in Learned Solvers:** Published traditional ML, deep-learning, protein language model, and learned hybrid solvers (`uses_external_ml=True`) were trained on overlapping historical PDB, BioLiP, scPDB, CryptoBench, or ASD corpora. Evaluating those models only on full benchmark averages mixes out-of-distribution generalization with direct PDB memorization or close-homolog recall. Conversely, simply banning pretrained community baselines would leave researchers without realistic empirical ceilings.

## Decision

The repository enforces holdout isolation and learned-solver leakage transparency through locked manifests, hard runtime CLI gates, and a packaged provenance catalog:

### 1. SHA-256 Locked `v1.3` 5-Manifest Suite & Hard Holdout Gates

All five benchmark manifests (`89` entries total) are read-only and cryptographically locked in `data/benchmarks/manifest_hashes.json` (`5/5 OK` verified by `evalpipe verify-manifests` and automatically before every evaluation in `src/evalpipe/runner.py`):

- **Permitted Development & Calibration Panels Only:**
  - `tier1_dev.json` (`n = 27`: `17` preformed, `10` cryptic [`37.0%`, achieving exact global Holm–Bonferroni feasibility at `m_global = 42` since $42 \times 2^{-10} = 0.0410 < 0.05$]) — sole tier allowed for hyperparameter tuning, ablations, and solver iteration.
  - `aux_rigid_negatives.json` (`n = 11`, resolution- and size-matched multi-study rigid non-allosteric controls) — dedicated false-alarm and specificity calibration panel (`evalpipe specificity`), strictly segregated from primary `PR-AUC`/`AUROC` leaderboards.
  - `aux_kinase_allostery.json` (`n = 18`, human Type III/IV allosteric kinases across `5` KLIFS groups, zero overlap with Tier 3 `BCR-ABL1`) — auxiliary therapeutic-class generalization panel kept isolated from primary superfamily-unique tiers.
- **Hard-Gated Confirmatory & Challenge Panels:**
  - `tier2_holdout.json` (`n = 26`, aggregate-only metadata disclosed; individual identifiers redacted as `REDACTED_TIER2_HOLDOUT` in `data/benchmarks/leakage_audit.json`) is strictly **one-shot**. `_enforce_holdout_guard` in `src/evalpipe/runner.py` raises `PermissionError` unless `--confirm-one-shot-holdout` (or `confirm_one_shot_holdout=True`) is supplied explicitly after freezing all hyperparameters and recording provenance.
  - `tier3_challenge.json` (`n = 7`: `4` official Challenge targets plus `3` paired atomic/empty-apo scientific controls) raises `PermissionError` unless `--unlock-tier3` (or `unlock_tier3=True`) is explicitly passed.
  - Neither `tier2_holdout.json` nor `tier3_challenge.json` may be read, parsed, diffed, or tuned on during development, and solver PRs must never modify `data/benchmarks/*.json`.

### 2. Mandatory Dual Zero-Leakage Co-Reporting & Provenance Catalog

Every solver declaring `uses_external_ml=True`—across `traditional_ml`, `deep_learning`, and all `M`/`D`-bearing hybrids (`H-CM`, `H-CD`, `H-MD`, `H-CMD`, `H-CMQ`, `H-CDQ`, `H-MDQ`, `H-CMDQ`)—MUST satisfy three rules before benchmarking or reporting:

1. **Audited Corpus Provenance Catalog:** Audit the solver's training corpus against `tier1_dev.json` for exact PDB ID, UniProt accession, and sequence/structural homology overlap, and record both audited clean target lists and verified checkpoint SHA-256 digests in the single packaged catalog `src/allostery/data/solver_provenance_catalog.json` (`tier1_leakage_clean_targets`, `tier1_strict_l0_clean_targets`, `verified_checkpoint_sha256`). Public read-only accessors are exposed via `src/allostery/registry.py` (backed internally by `src/allostery/_ml_runtime.py`).
2. **Mandatory Side-by-Side 3-Panel Reporting:** Always co-report three evaluation views using native `evalpipe compare --target-ids` / `--exclude-targets` and persist dedicated `*_tier1_leakage_comparisons.json` artifacts:
   - **Full `tier1_dev` (`n = 27`):** Raw end-to-end ceiling across the full development split.
   - **`L2/L3`-Clean Subset:** Excludes targets with exact PDB or exact-protein overlap against the solver's training set, quantifying direct memorization inflation (`Full - Clean`).
   - **`Strict-L0` Subset:** Additionally excludes sequence/structural homolog overlaps (`>= 30%` seq-ID / homologous superfamily overlap), isolating true zero-homolog generalization.
3. **Explicit Small-$N$ Multiplicity Transparency:** When subset filtering yields small $n$ where $m \cdot 2^{-n} \ge 0.05$, `evalpipe.compare` explicitly emits `holm_mathematically_infeasible` and `global_holm_mathematically_infeasible` flags alongside effect sizes (`r_rb`), BCa intervals, and Bayesian signed-rank ROPE probabilities rather than silently interpreting unrejectable $p$-values as negative proof.

## Consequences

- **Benefits:**
  - Protects Stage 6 one-shot confirmatory evaluation on `tier2_holdout` from accidental leakage and silent manifest mutation (`5/5` SHA-256 verification on every run).
  - Enables honest comparison of pretrained ML/DL/hybrid baselines alongside zero-ML classical and quantum solvers by separating memorization inflation from out-of-distribution performance.
  - Centralizes checkpoint hashes and clean target lists in one versioned JSON catalog packaged inside `allostery`, eliminating hardcoded duplicate lists across solver modules and scripts.
- **Trade-offs & Constraints:**
  - Every new `uses_external_ml=True` solver incurs an upfront corpus-audit step before it can be benchmarked or merged.
  - On heavily overlapping pretrained models, `Strict-L0` subsets can become small ($n \le 4$), limiting frequentist hypothesis-test power and requiring careful co-interpretation with `L2/L3`-clean, Full, and `aux_kinase_allostery` results.

## References

- [src/evalpipe/runner.py](../../src/evalpipe/runner.py)
- [src/evalpipe/manifests.py](../../src/evalpipe/manifests.py)
- [src/evalpipe/cli.py](../../src/evalpipe/cli.py)
- [src/evalpipe/compare.py](../../src/evalpipe/compare.py)
- [src/allostery/data/solver_provenance_catalog.json](../../src/allostery/data/solver_provenance_catalog.json)
- [src/allostery/registry.py](../../src/allostery/registry.py)
- [data/benchmarks/manifest_hashes.json](../../data/benchmarks/manifest_hashes.json)
- [docs/protocol/benchmark_design_sop.md](../protocol/benchmark_design_sop.md)
- [docs/protocol/evaluation_protocol.md](../protocol/evaluation_protocol.md)
