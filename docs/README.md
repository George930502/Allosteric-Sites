# Documentation Index

This directory contains the scientific background, biophysical theory, evaluation protocol, and canonical bibliography for **Allosteric Sites** (`v0.7.0`).

> Looking to get started quickly with your own method? Start at [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md), [submissions/README.md](../submissions/README.md), and the live benchmark hub [experiments/README.md](../experiments/README.md).

---

## Evaluation Protocol & Benchmark SOP (`docs/protocol/`)

- **[evaluation_protocol.md](protocol/evaluation_protocol.md)** — Canonical mathematical specification of the `evalpipe 0.5.1` (`Protocol v3.4`) evaluation harness: `R1`/`R2`/`R3` resolution physics & synthetic ablations, symmetric 4-Paradigm Taxonomy (`classical`, `traditional_ml`, `deep_learning`, `hybrid`), monotone-invariant Hazen-probit projection with symmetry-collapsed `Top-5`, `cpu_progress` and `wall_clock` watchdog modes, one-sided superiority dual-scale Holm–Bonferroni, directional `AUROC` non-regression, nonparametric prevalence-neutrality co-gate, native `evalpipe specificity` (`size_residualized_sep_auroc`), and Nulls `N1`/`N2`/`N4`.
- **[benchmark_design_sop.md](protocol/benchmark_design_sop.md)** — Sole SSOT for the locked `v1.2` 4-tier benchmark suite (`71` entries), 8-Gate + `G-E1B..G-E5B` curation criteria, statistical power tables, Tier 3 dual-reporting controls, and SHA-256 manifest digests.

---

## Scientific & Quantum-Biophysical Theory (`docs/theory/`)

- **[tier1_biophysical_atlas.md](theory/tier1_biophysical_atlas.md)** — Zero-leakage `v1.2` `tier1_dev` (`n = 25`, `25/25` `R1`) 4-way empirical biophysical atlas, BH-FDR cryptic-vs-preformed analysis, 3D exemplars, and Stage 2+ design rules.
- **[biophysical_foundations.md](theory/biophysical_foundations.md)** — First-principles ensemble thermodynamics, Debye–Waller B-factors, Kirchhoff/GNM compliance, heavy-atom physicochemical networks, and Challenge-target biochemical mechanisms.
- **[baseline_findings_and_gaps.md](theory/baseline_findings_and_gaps.md)** — High-level synthesis of certified `v1.2` 4-paradigm ceilings (`50` active baselines), five structural Open Problems (`OP-1`–`OP-5`), and Stage 2+ design targets.
- **[literature_survey.md](theory/literature_survey.md)** — Peer-reviewed survey of quantum-allostery propagation, ENM foundations, and the 42-paper Hybrid allosteric & cryptic site discovery literature (2011–2026).
- **[quantum_biophysics_roadmap.md](theory/quantum_biophysics_roadmap.md)** — Bio-physics-native quantum & hybrid candidate architectures (`A+` through `F`), Schur/Kron coarse-graining, and NISQ / Early-FTQC hardware trade-offs.

---

## Challenge Background & Target Catalog (`docs/background/`)

- **[challenge_statement_and_scope.md](background/challenge_statement_and_scope.md)** — Challenge objectives, required deliverables, constraints, and the 25 Challenge seed references.
- **[benchmark_target_catalog.md](background/benchmark_target_catalog.md)** — Complete structural catalog of `v1.2` `tier1_dev` (`n = 25`), `aux_rigid_negatives` (`n = 14`), and the `tier3_challenge` panel (`KRAS`, `BCR-ABL1`, `Cardiac Myosin`, `c-Myc/Max`) with exact contact maps and qubit scaling.

---

## Canonical Bibliography

- **[references.bib](references.bib)** — Clean, deduplicated canonical BibTeX bibliography covering all scientific documentation, evaluation protocol citations, Challenge seed references, the 42-paper Hybrid survey, all `50` active `v1.2` baselines, and `v1.2` structural targets.
