# Documentation Index

This directory contains the scientific background, first-principles allostery theory, evaluation protocol, and canonical bibliography for **Allosteric Sites**.

> Looking to get started quickly with your own method? Start at the top-level [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md), [submissions/README.md](../submissions/README.md), and the live benchmark hub [experiments/README.md](../experiments/README.md).

---

## Evaluation Protocol & Benchmark SOP (`docs/protocol/`)

- **[evaluation_protocol.md](protocol/evaluation_protocol.md)** — Canonical mathematical specification of the `evalpipe 0.4.0` (Protocol `v3.3`) evaluation harness: `R1`/`R2`/`R3` resolution guardrails with `_asm1.cif` manifest fallback, Policy D2 4-paradigm taxonomy (`classical`, `traditional_ml`, `deep_learning`, `hybrid [H-CC, H-CM, H-CD, H-MD]`), monotone-invariant Van der Waerden probit projection (`beta = 0.5`, `score_cohesion_sigma = 1.4`), dual `m_paradigm` + `m_global = 50` Holm–Bonferroni, tie-averaged `PR-AUC`, `AUROC`, OLS co-gate, `opposite_sign_cancellation < -0.03`, `max-JI@Top-5`, per-instance `DCA/DCC`, native `evalpipe specificity` ($Z_{\text{spatial}}$ + `log(N_surf)` residualization), and Nulls `N1`–`N4`.
- **[benchmark_design_sop.md](protocol/benchmark_design_sop.md)** — Mandatory 8-Gate Weighted-MIS apo benchmark SOP, `v1.1` 4-tier suite (`71` locked entries: `25/25/7/14`; `0 / 1,773` cross-tier leakage; `MDE = 0.404`, `93.4%` power at $d=0.5$), size-matched `50%`-oligomeric rigid negatives, and Tier 3 dual-reporting controls.

---

## Scientific & Quantum-Biophysical Theory (`docs/theory/`)

- **[allostery_first_principles_atlas.md](theory/allostery_first_principles_atlas.md)** — First-principles biophysical, chemical, structural, and dynamic analysis of allosteric vs. orthosteric vs. matched decoy pockets grounded empirically on `tier1_dev` (`n = 25`).
- **[biochemical_first_principles.md](theory/biochemical_first_principles.md)** — Ensemble thermodynamics, Kirchhoff/GNM compliance, heavy-atom physicochemical interaction networks, and target-specific biochemical mechanics.
- **[baseline_synthesis_and_open_problems.md](theory/baseline_synthesis_and_open_problems.md)** — End-to-end 4-paradigm `v1.1` empirical ceiling synthesis (`52` active certified solvers), 42-paper Hybrid literature synthesis, 5 Open Problems (`OP-1`–`OP-5`), and Stage 2 quantum/hybrid solution-design targets.
- **[literature_review_synthesis.md](theory/literature_review_synthesis.md)** — Synthesis of the curated quantum-allostery and 42-paper Hybrid literature corpus (citations in [references.bib](references.bib)).
- **[quantum_biophysics_roadmap.md](theory/quantum_biophysics_roadmap.md)** — Classical-to-quantum method roadmap (`H_chem`, ENAQT-Thermo, vibrational coupling, Schur/Kron coarsening, NISQ/FTQC resource trade-offs).

---

## Challenge Background & Target Dossiers (`docs/background/`)

- **[challenge_statement_and_scope.md](background/challenge_statement_and_scope.md)** — Challenge objectives, evaluation deliverables, and scope alignment across the locked `v1.1` 4-tier benchmark suite.
- **[target_structural_dossier.md](background/target_structural_dossier.md)** — Quantitative structural analysis of the Tier 3 Challenge Panel (`KRAS`, `BCR-ABL1`, `MYH7`, `MYC-MAX`) and atomic-resolution paired controls.

---

## Canonical Bibliography

- **[references.bib](references.bib)** — Consolidated BibTeX bibliography (`200` entries, `0` duplicates) covering all scientific documentation, evaluation protocol references, 42-paper Hybrid review, and all `52` active certified `v1.1` solvers across 4 formal paradigms (Pure Classical Physics, Pure Traditional ML, Pure Deep Learning, and Hybrid & Cross-Paradigm).
