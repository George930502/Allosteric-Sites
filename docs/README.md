# Documentation Index

This directory contains the scientific background, biophysical theory, evaluation protocol, architecture decision records, and canonical bibliography for **Allosteric Sites** (`v1.0.0`).

> Looking to get started quickly with your own method? Start at [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md), [submissions/README.md](../submissions/README.md), and the live benchmark hub [experiments/README.md](../experiments/README.md).

---

## Evaluation Protocol & Benchmark Curation (`docs/protocol/`)

- **[evaluation_protocol.md](protocol/evaluation_protocol.md)** — Canonical mathematical specification of the `evalpipe 0.6.0` (`Protocol v3.5`, schema `v4.0.0`) evaluation harness: `R1`/`R2`/`R3` resolution physics & synthetic ablations, MECE 5-Paradigm Taxonomy (`classical`, `traditional_ml`, `deep_learning`, `quantum`, `hybrid` with 12-value `hybrid_subtype`, plus `sanity_control`), Two-Stage Quantum Invariance (`strict_deterministic` / `hardware_two_stage`) & `connectivity_matrix` invariance, 5-Axis connectivity validation (including per-pair distance-stratified nonparametric-residualized Axis 3 & Rice $R^2$ anti-proximity), geometry-faithful Hazen-probit projection, native Linux `uv + micromamba` execution & 3-mode watchdog, dual-scale Holm–Bonferroni superiority, native `evalpipe specificity` (`size_residualized_sep_auroc` & `H*_ann`), Nulls `N1`/`N2`/`N4`, and Negative Results policy.
- **[benchmark_design_sop.md](protocol/benchmark_design_sop.md)** — Sole SSOT for the locked `v1.3` 5-manifest benchmark suite (`89` entries: `27` `tier1_dev`, `26` `tier2_holdout`, `7` `tier3_challenge`, `11` `aux_rigid_negatives`, `18` `aux_kinase_allostery`), unified 8-Gate (`G-E1`–`G-E8`) zero-waiver curation criteria, exact discrete Wilcoxon statistical power tables, and Tier 3 dual-reporting controls (SHA-256 digests and hydration commands live in [data/DATA_MANIFEST.md](../data/DATA_MANIFEST.md)).

---

## Architecture Decision Records (`docs/adr/`)

- **[adr/README.md](adr/README.md)** — Index of accepted Architecture Decision Records (`ADR-0001`–`ADR-0005`) governing the MECE 5-Paradigm taxonomy & quantum contract, holdout sanctity & dual Zero-Leakage reporting, distance-stratified Axis 3 & two-stage invariance, native Linux compute & zero-MD inference, and 10-Factor Policy-as-Code repository hygiene.

---

## Stage 2+ Collaborative Research Hub (`experiments/research/`)

- **[experiments/research/README.md](../experiments/research/README.md)** — Collaborative Stage 2+ research workspace for pre-registration notes, exploratory sweeps, and prototype evaluations before promotion into `src/allostery/`.
- **[experiments/research/quantum_solution_roadmap.md](../experiments/research/quantum_solution_roadmap.md)** — Active Stage 2+ quantum & quantum-hybrid candidate architectures (`A+` through `F`), Schur/Kron coarse-graining, 6-tier MECE `HardwareTier` (`classical_cpu_gpu` / `5A_NISQ` / `5A_Mid_NISQ` / `5B_Early_FTQC` / `analog_qpu` / `annealer_qpu`) trade-offs, and promotion gates.

---

## Scientific & Biophysical Theory (`docs/theory/`)

- **[tier1_biophysical_atlas.md](theory/tier1_biophysical_atlas.md)** — Zero-leakage `v1.3` `tier1_dev` (`n = 27`, `27/27` `R1`) 4-way empirical biophysical atlas, BH-FDR cryptic-vs-preformed analysis, 3D exemplars, and Stage 2+ design rules.
- **[biophysical_foundations.md](theory/biophysical_foundations.md)** — First-principles ensemble thermodynamics, Debye–Waller B-factors, Kirchhoff/GNM compliance, heavy-atom physicochemical networks, and Challenge-target biochemical mechanisms.
- **[baseline_findings_and_gaps.md](theory/baseline_findings_and_gaps.md)** — Qualitative synthesis of 5-paradigm benchmark takeaways (linking to live numerical leaderboards in [experiments/README.md](../experiments/README.md) and `experiments/benchmarks/`), six structural Open Problems (`OP-1`–`OP-6`), and Stage 2+ design targets.
- **[literature_survey.md](theory/literature_survey.md)** — Peer-reviewed survey of quantum-allostery propagation, ENM foundations, the 42-paper Hybrid allosteric & cryptic site discovery literature (2011–2026), and the `126`-paper full-text Quantum & Quantum-Hybrid audit.

---

## Challenge Background & Target Catalog (`docs/background/`)

- **[challenge_statement_and_scope.md](background/challenge_statement_and_scope.md)** — Challenge objectives, required deliverables, constraints, and the 25 Challenge seed references.
- **[benchmark_target_catalog.md](background/benchmark_target_catalog.md)** — Complete structural catalog of `v1.3` `tier1_dev` (`n = 27`), `aux_rigid_negatives` (`n = 11`), `aux_kinase_allostery` (`n = 18`), aggregate-only `tier2_holdout` (`n = 26`), and the `tier3_challenge` panel (`n = 7`: `KRAS`, `BCR-ABL1`, `Cardiac Myosin`, `c-Myc/Max` plus paired controls `2G1T`, `1OPL` kinase-only `242–513`, and `9I8P`→`9GZ2`) with exact contact maps, Cα contact graph stats, and qubit scaling.

---

## Canonical Bibliography

- **[references.bib](references.bib)** — Clean, deduplicated canonical BibTeX bibliography covering scientific documentation, evaluation protocol citations, Challenge seed references, cited Hybrid and Quantum/Quantum-Hybrid survey works, all active `v1.3` baselines, and **100% of active `v1.3` structural target DOIs** from [benchmark_target_catalog.md](background/benchmark_target_catalog.md) (zero pruned legacy orphan keys; validated automatically in CI by [scripts/repo_hygiene_check.py](../scripts/repo_hygiene_check.py)).
