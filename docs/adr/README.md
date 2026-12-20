# Architecture Decision Records (ADRs)

This directory records the durable architectural and methodological decisions governing **Allosteric Sites** (`v0.8.0` | `evalpipe 0.6.0` | `Protocol v3.5` | locked `v1.3` suite | result schema `v4.0.0`). Each ADR captures *why* a foundational constraint exists, the exact contract enforced in code, and its trade-offs so Stage 2+ contributors can extend the library without weakening scientific neutrality, holdout sanctity, or repository governance.

> For system structure and module boundaries see [ARCHITECTURE.md](../../ARCHITECTURE.md). For full mathematical and operational specifications see [evaluation_protocol.md](../protocol/evaluation_protocol.md), [benchmark_design_sop.md](../protocol/benchmark_design_sop.md), and the [docs/README.md](../README.md) index.

---

## Index

| ADR | Title | Status | Date | Summary |
| :-: | :--- | :-: | :-: | :--- |
| **0001** | [MECE 5-Paradigm Taxonomy & Orthogonal Quantum Realism Contract](0001-mece-five-paradigm-taxonomy-and-quantum-contract.md) | Accepted | 2026-12-20 | Enforces the MECE 5-paradigm taxonomy (`classical`, `traditional_ml`, `deep_learning`, `quantum`, `hybrid` with 12-subtype lattice `H-CC`–`H-CMDQ`, plus `sanity_control`), Track A/B/C parity, and elementary 1q/2q quantum hardware accounting (`opaque_multi_qubit_unitary=False`). |
| **0002** | [Holdout Sanctity & Dual Zero-Leakage Co-Reporting](0002-holdout-sanctity-and-dual-zero-leakage-reporting.md) | Accepted | 2026-12-20 | Locks `tier2_holdout` (`n = 26`) and `tier3_challenge` (`n = 7`) behind SHA-256 verification and explicit unlock flags, restricts development to `tier1_dev` + auxiliary panels, and mandates Full + `L2/L3`-clean + `Strict-L0` co-reporting for all `uses_external_ml=True` solvers. |
| **0003** | [Distance-Stratified Axis 3 Validation & Two-Stage Quantum Invariance](0003-distance-stratified-axis3-and-two-stage-invariance.md) | Accepted | 2026-12-20 | Pairs `strict_deterministic` (`<= 1e-6`) and `hardware_two_stage` (`shots >= 1000`) invariance on both `residue_scores` and `connectivity_matrix` with per-pair distance-stratified nonparametric-residualized Axis 3 validation, Rice $R^2$ anti-proximity checks, and exact Kirchhoff subset CFB. |
| **0004** | [Native Linux Compute & Zero-MD Inference Standard](0004-native-linux-compute-and-zero-md-inference.md) | Accepted | 2026-12-20 | Mandates static-structure-only inference (zero MD at inference under `R1`/`R2`/`R3` physics guardrails), native Linux `uv + micromamba` external toolchains inside `tempfile.TemporaryDirectory()`, and 3-mode liveness monitoring (`cpu_progress`, `gpu_simulator`, `wall_clock`), with Docker retained only as a legacy fallback. |
| **0005** | [10-Factor Information Governance & Policy-as-Code](0005-ten-factor-information-governance-and-policy-as-code.md) | Accepted | 2026-12-20 | Encodes AST isolation, `250 KiB` (`256,000 bytes`) ledger caps, semantic naming, version sync, schema `v4.0.0` JSON provenance, MD-vs-JSON numeric SSOT parity, canonical BibTeX DOI coverage, 1-to-1 test mirroring, and Epistemic Lifecycle Tiering in `scripts/repo_hygiene_check.py`. |

---

## Authoring & Lifecycle Rules

1. **Semantic Numbered Naming:** Name each record `NNNN-concise-semantic-slug.md` (zero versioned, temporal, or process stems). Never overwrite historical rationale—supersede an earlier ADR with a new record and update its `Status` line (`Proposed` → `Accepted` → `Deprecated` or `Superseded by ADR-NNNN`).
2. **Evergreen Clarity:** State the scientific or engineering invariant directly in plain technical prose without opaque internal ticket tokens, private hostnames, or local filesystem paths.
3. **Portable Links:** Use repository-relative Markdown links only (never non-portable URI schemes).

---

## Template (Stage 2+ Decisions)

Copy the template below into `docs/adr/NNNN-short-semantic-title.md` and register a row in the index table above:

```markdown
# ADR-NNNN: Short Descriptive Title

- **Status:** Proposed | Accepted | Deprecated | Superseded by ADR-XXXX
- **Date:** YYYY-MM-DD

## Context

State the technical, scientific, or operational problem, the constraints at play, and why an explicit architectural decision is required.

## Decision

Describe the chosen design concretely, including exact interfaces, invariants, thresholds, and owning modules or commands.

## Consequences

- **Benefits:** Key guarantees unlocked by this decision.
- **Trade-offs & Constraints:** Costs, operational requirements, or boundaries contributors must respect.

## References

- [Relative path to governing module or specification](../../path/to/file)
```
