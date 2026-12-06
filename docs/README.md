# Documentation Index

This directory contains the scientific background, first-principles allostery theory, evaluation protocol, and reference guides for **Allosteric Sites**.

> Looking to get started quickly with your own method? Start at the top-level [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md), and [submissions/README.md](../submissions/README.md).

---

## Evaluation Protocol & Research Workflow (`docs/protocol/`)

- **[evaluation_protocol.md](protocol/evaluation_protocol.md)** — Canonical mathematical specification of the scientific-neutral evaluation harness: `R1`/`R2`/`R3` resolution guardrails, size-invariant projection layer, prevalence-neutral metrics (`PR-AUC`, `AUROC`, OLS co-gate, `max-JI@Top-5`), Control 2A + `±3.0 Å` distance-shell null, Nulls `N1`–`N5`, and statistical superiority gates.
- **[benchmark_design_sop.md](protocol/benchmark_design_sop.md)** — Benchmark construction SOP, cross-tier homology de-leaking (`SeqID < 30%`, `TM < 0.50`), structural artifact audit, and phased expansion roadmap.
- **[discovery_workflow.md](protocol/discovery_workflow.md)** — End-to-end staged research workflow from classical biophysical baselines through quantum formulations, graph coarsening, hardware realism, and final holdout synthesis.

---

## Scientific & Quantum-Biophysical Theory (`docs/theory/`)

- **[allostery_first_principles_atlas.md](theory/allostery_first_principles_atlas.md)** — First-principles biophysical, chemical, structural, and dynamic analysis of allosteric vs. orthosteric vs. matched decoy pockets grounded empirically on `tier1_dev` (`n = 19`).
- **[biochemical_first_principles.md](theory/biochemical_first_principles.md)** — Ensemble thermodynamics, Kirchhoff/GNM compliance, heavy-atom physicochemical interaction networks, and target-specific biochemical mechanics.
- **[literature_review_synthesis.md](theory/literature_review_synthesis.md)** — Synthesis of the curated quantum-allostery literature corpus (`curation_outputs/curated_literature_dataset.json`, `129` unique papers).
- **[quantum_biophysics_roadmap.md](theory/quantum_biophysics_roadmap.md)** — Classical-to-quantum method roadmap (`H_chem`, ENAQT-Thermo, vibrational coupling, Schur/Kron coarsening, NISQ/FTQC resource trade-offs).

---

## Challenge Background & Target Dossiers (`docs/background/`)

- **[challenge_statement_and_scope.md](background/challenge_statement_and_scope.md)** — Challenge objectives, evaluation deliverables, and scope alignment across the 4-tier benchmark suite.
- **[target_structural_dossier.md](background/target_structural_dossier.md)** — Quantitative structural analysis of the Tier 3 Challenge Panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) and atomic-resolution paired controls.

---

## Tooling References (`docs/reference/`)

- **[semantic_scholar_api.md](reference/semantic_scholar_api.md)** — Reference notes for the Semantic Scholar Academic Graph API used by the secondary `litpipe` literature utility.
