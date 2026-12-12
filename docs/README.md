# Documentation Index

This directory contains the scientific background, first-principles allostery theory, evaluation protocol, and canonical bibliography for **Allosteric Sites**.

> Looking to get started quickly with your own method? Start at the top-level [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md), and [submissions/README.md](../submissions/README.md).

---

## Evaluation Protocol & Benchmark SOP (`docs/protocol/`)

- **[evaluation_protocol.md](protocol/evaluation_protocol.md)** — Canonical mathematical specification of the `evalpipe 0.3.0` (Protocol `v3.2`) evaluation harness: `R1`/`R2`/`R3` resolution guardrails, D4 4-group taxonomy, monotone-invariant Van der Waerden probit projection (`beta = 0.5`), two-pass Holm–Bonferroni, tie-averaged `PR-AUC`, `AUROC`, OLS co-gate, `max-JI@Top-5`, `Top-K` (`JI >= 0.25`), `DCA/DCC`, distance-shell surface-patch Control 2A null, and Nulls `N1`–`N4`.
- **[benchmark_design_sop.md](protocol/benchmark_design_sop.md)** — Mandatory 8-Gate apo benchmark establishment SOP, `v1.0` 4-tier suite (`70` locked entries: `25/24/7/14`; `0 / 1,727` cross-tier homology leakage), structural artifact gates, and Tier 3 dual-reporting controls.

---

## Scientific & Quantum-Biophysical Theory (`docs/theory/`)

- **[allostery_first_principles_atlas.md](theory/allostery_first_principles_atlas.md)** — First-principles biophysical, chemical, structural, and dynamic analysis of allosteric vs. orthosteric vs. matched decoy pockets grounded empirically on `v1.0` `tier1_dev` (`n = 25`).
- **[biochemical_first_principles.md](theory/biochemical_first_principles.md)** — Ensemble thermodynamics, Kirchhoff/GNM compliance, heavy-atom physicochemical interaction networks, and target-specific biochemical mechanics.
- **[baseline_synthesis_and_open_problems.md](theory/baseline_synthesis_and_open_problems.md)** — End-to-end 4-paradigm `v1.0` empirical ceiling synthesis (`48` certified baselines), physical & ML/DL bottlenecks, open problems, and Stage 2 quantum/hybrid solution-design hypotheses.
- **[literature_review_synthesis.md](theory/literature_review_synthesis.md)** — Synthesis of the curated quantum-allostery literature corpus (citations in [references.bib](references.bib)).
- **[quantum_biophysics_roadmap.md](theory/quantum_biophysics_roadmap.md)** — Classical-to-quantum method roadmap (`H_chem`, ENAQT-Thermo, vibrational coupling, Schur/Kron coarsening, NISQ/FTQC resource trade-offs).

---

## Challenge Background & Target Dossiers (`docs/background/`)

- **[challenge_statement_and_scope.md](background/challenge_statement_and_scope.md)** — Challenge objectives, evaluation deliverables, and scope alignment across the locked `v1.0` 4-tier benchmark suite.
- **[target_structural_dossier.md](background/target_structural_dossier.md)** — Quantitative structural analysis of the Tier 3 Challenge Panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) and atomic-resolution paired controls.

---

## Canonical Bibliography

- **[references.bib](references.bib)** — Consolidated BibTeX bibliography (`182` entries) covering all scientific documentation, evaluation protocol references, and all `48` certified baseline solvers across 4 paradigms (Pure Classical Physics, Pure Traditional ML, Pure Deep Learning, and Quarantined Cross-Paradigm Reference).
