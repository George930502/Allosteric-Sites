# Data Provenance, Manifest & Reproducibility Guide

> **Core Principle:** This Git repository is intentionally kept **lean (~3 MB)** by tracking only deterministic JSON manifests, cryptographic SHA-256 digests, biochemical & allostery atlas outputs, normalized YAML curation configs, and the single canonical curated literature dataset + BibTeX bibliography. All large external binaries (`.cif` structures, AlphaFold models, HTTP/API caches, downloaded PDFs/XMLs, raw `data/corpus*/` dumps, and local-only `docs_zh/` translations) are **gitignored** and deterministically reconstructed via `make fetch-structures`.

---

## 1. Tracked Data Assets (Committed in Git)

| Path | Contents | Count / Scope | Verification / Role |
| :--- | :--- | :---: | :--- |
| [data/benchmarks/tier1_dev.json](benchmarks/tier1_dev.json) | Tier 1 Development benchmark manifest (`ASD v4.10` / `ASBench` `VERIFIED_ALLOSTERIC`) | **`19`** (`14` preformed, `5` cryptic) | Primary development set (Stages 1–5); SHA-256 locked |
| [data/benchmarks/tier2a_checkpoint.json](benchmarks/tier2a_checkpoint.json) | Tier 2A Interim OOD Checkpoint manifest | **`11`** (`7` preformed, `4` cryptic) | Strictly reserved for Stage 6A ($\alpha_1 = 0.005166$); SHA-256 locked |
| [data/benchmarks/tier2b_holdout.json](benchmarks/tier2b_holdout.json) | Tier 2B Sealed Confirmatory Holdout manifest | **`12`** (`8` preformed, `4` cryptic) | Strictly one-shot Stage 6B ($\alpha_2 = 0.047993$); SHA-256 locked |
| [data/benchmarks/tier3_challenge.json](benchmarks/tier3_challenge.json) | Tier 3 Official Challenge Panel + Dual-Reporting Controls | **`7`** (`4` official + `3` controls) | Zero-shot Stage 6B (`4OBE`, `1OPL`/`2G1T`, `5TBY`/`9I8P`, `1NKP`); SHA-256 locked |
| [data/benchmarks/manifest_hashes.json](benchmarks/manifest_hashes.json) | Cryptographic SHA-256 digests for all 4 tier manifests | **`4`** hashes | Verified by `uv run evalpipe verify-manifests` |
| [data/benchmarks/leakage_audit.json](benchmarks/leakage_audit.json) | Exhaustive pairwise cross-tier sequence identity & TM-score audit | **`863`** pairs | `0` violations (`max_seq_id = 0.2190 < 0.30`, `max_tm = 0.4965 < 0.50`) |
| [data/structures/pdb_metadata.json](structures/pdb_metadata.json) | RCSB Data API metadata for the initial 7 challenge PDB entries | **`7`** entries | Resolution, experimental method, chains, ligands |
| [data/structures/biochemical_profiles.json](structures/biochemical_profiles.json) | Per-residue biochemical & physicochemical profiles for reference targets | `R1` reference set | Input to [biochemical_first_principles.md](../docs/theory/biochemical_first_principles.md) |
| [data/structures/biochemical_analysis.json](structures/biochemical_analysis.json) | Reference Tier `R1` heavy-atom contact & energy analysis | `R1` reference set | Produced by [reference_biochemistry_r1.py](../scripts/reference_biochemistry_r1.py) |
| [data/structures/tier1_allostery_atlas.json](structures/tier1_allostery_atlas.json) | Zero-leakage `tier1_dev` (`n=19`) 4-way comparative biophysical & dynamic atlas | **`19`** dev targets | Produced by [profile_tier1_allostery.py](../scripts/profile_tier1_allostery.py) |
| [curation_outputs/curated_literature_dataset.json](../curation_outputs/curated_literature_dataset.json) | Single canonical, schema-normalized curated literature corpus (`0` duplicate DOIs/paper_ids) | **`129`** unique papers | Validated & merged by [litpipe_merge_curation.py](../scripts/litpipe_merge_curation.py) |
| [curation_outputs/references.bib](../curation_outputs/references.bib) | Consolidated BibTeX bibliography covering all curated waves | **`146`** BibTeX entries | Single tracked bibliography replacing scattered `data/corpus*/references.bib` |
| `configs/litpipe_*.yaml` | Declarative `litpipe` search/curation specifications (8 distinct domains) | **`8`** YAML configs | Reproducible literature query parameters |

### Locked Benchmark Manifest SHA-256 Digests

| Manifest | Entries | Locked SHA-256 |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 19 | `cd9ecc7c4af0710871b8996f871026f1cfb4d008ff2726077177e6d5ac24c48b` |
| `data/benchmarks/tier2a_checkpoint.json` | 11 | `6f4e5655314f42eed48dc490cee44671c8229ef5741b1e0cecaed500c7a6e1c2` |
| `data/benchmarks/tier2b_holdout.json` | 12 | `ce704e81d8738678d6457b210cc1563ebc3fd807ab1610236b2915fa5edf7766` |
| `data/benchmarks/tier3_challenge.json` | 7 | `0d71f73ae4067193a037933ed2c2233a4fa93248326c240664832a005b714bed` |

---

## 2. Gitignored External Binaries, Raw Corpora & Local-Only Files (Never Committed)

| Path Pattern | Approximate Local Size | Contents | How to Reconstruct |
| :--- | :---: | :--- | :--- |
| `data/benchmarks/structures/*.cif` | `~93 MB` (`90` files) | RCSB mmCIF coordinate files for all 49 benchmark entries (apo + holo pairs) | `make fetch-structures` (runs [fetch_structures.py](../scripts/fetch_structures.py)) |
| `data/structures/*.cif` | `~7 MB` (`7` files) | Official challenge PDB mmCIFs (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) | `make fetch-structures` |
| `data/structures/alphafold/*` | `~18 MB` (`15` files) | AlphaFold DB reference models & PAE JSONs for structural cross-checks | `make fetch-structures` |
| `data/cache/` | `~66 MB` | `litpipe` SQLite/HTTP API response cache (Semantic Scholar, Crossref, OpenAlex, Europe PMC) | Rebuilt automatically on `litpipe` runs |
| `data/downloads/` | `~507 MB` | Downloaded open-access full-text PDFs / JATS XMLs | Rebuilt on demand via `uv run litpipe` |
| `data/corpus*/` | `~58 MB` | Raw downloaded PDFs/XMLs, extracted full texts, raw S2 candidate dumps, and intermediate per-wave shortlists | Rebuilt via `uv run litpipe` using `configs/litpipe_*.yaml` (all unique BibTeX entries preserved in `curation_outputs/references.bib`) |
| `docs_zh/`, `.internal/` | local | Local-only Chinese mirror translations and internal QA dossiers (non-canonical; English `docs/` is authoritative) | Maintained locally; never committed to Git |
| `Challenge-Statement.pdf`, `outputs/` | local | Non-redistributable challenge PDF and ephemeral local experiment/demo/export outputs (`outputs/demo/`, `outputs/exported_inputs/`) | Local workspace only (`make demo-eval` / `evalpipe export-inputs`) |
| `.env`, `.venv/`, `.pytest_cache/`, `.ruff_cache/` | local | Secrets (`S2_API_KEY`, etc.), virtual environment, tool caches | `cp .env.example .env && uv sync --dev` |

---

## 3. Exact Reproducibility Workflow

After cloning a fresh checkout of the repository:

```bash
# 1. Install pinned Python environment (Python >= 3.11 via uv.lock)
uv sync --dev

# 2. Download all required RCSB mmCIF and AlphaFold structure files into data/benchmarks/structures/ and data/structures/
make fetch-structures
# (Equivalent direct command: uv run python scripts/fetch_structures.py)

# 3. Verify cryptographic SHA-256 integrity of all 4 locked benchmark manifests
uv run evalpipe verify-manifests

# 4. Run automated repository hygiene checks
make hygiene

# 5. Run fast sanity-control comparison demo (RandomNoise vs. NaiveProximity on tier1_dev)
make demo-eval

# 6. Run exact GitHub Actions CI checks (lint, manifests, hygiene, structure-free pytest)
make check-ci

# 7. Run full lint, hygiene, structure check, manifest verification, curation validation, and full test suite
make check-all
```

> **Ground-Truth-Free Export & Manifest Freeze Policy:** `uv run evalpipe export-inputs` exports strictly ground-truth-free JSON bundles (`CleanedStructure` + `orthosteric_keys` + `graph_edges`, **zero `allosteric_residues`**) into gitignored `outputs/exported_inputs/` for external GPU/Colab/non-Python runs. [build_manifests.py](../scripts/build_manifests.py) is preserved for provenance and auditability, and the 4 locked manifests in `data/benchmarks/` remain **frozen** (`4/4` SHA-256 locked). Do not overwrite them without a formal version bump and full verification.

---

## 4. Consolidated Literature Corpus Provenance (`129` Unique Curated Papers)

All domain theory, evaluation governance, benchmark-design SOPs, and assurance rules are grounded in a single schema-normalized, deduplicated corpus of **`129` unique curated papers** (`0` duplicate DOIs/paper_ids) in [curation_outputs/curated_literature_dataset.json](../curation_outputs/curated_literature_dataset.json), paired with **`146` unique BibTeX entries** in [curation_outputs/references.bib](../curation_outputs/references.bib). Cross-wave overlaps (`23` papers cited across multiple domains) are deduplicated cleanly with secondary domain tags preserved in each record's `secondary_pillars` field.

| Domain Config (`configs/`) | Wave / Primary Pillars | Primary Count | Domain Coverage |
| :--- | :--- | :---: | :--- |
| [litpipe_quantum_allostery.yaml](../configs/litpipe_quantum_allostery.yaml) | `wave1_quantum_allostery` (`P1`–`P4`) | `29` | Allostery & ENM (`5`), quantum propagation & NISQ (`12`), targets & benchmarks (`4`), static ML & hybrid QAI (`8`) |
| [litpipe_biophysics.yaml](../configs/litpipe_biophysics.yaml) | `wave2_biophysics` (`B1`–`B4`) | `18` | Ensemble thermodynamics (`3`), Kirchhoff topology & modes (`6`), physicochemical networks & frustration (`4`), disorder & target biochemistry (`5`) |
| [litpipe_benchmark_methodology.yaml](../configs/litpipe_benchmark_methodology.yaml) | `wave2_methodology` (`M1`–`M2`) | `11` | Benchmark datasets & de-leaking (`6`), evaluation metrics & controls (`5`) |
| [litpipe_discovery_workflow.yaml](../configs/litpipe_discovery_workflow.yaml) | `wave2_discovery` (`D1`–`D2`) | `7` | Quantum verification & dequantization (`4`), biophysics causality, power & coarse-graining (`3`) |
| [litpipe_assurance_ops.yaml](../configs/litpipe_assurance_ops.yaml) | `wave3_assurance` (`A1`–`A2`) + `wave4_assurance_v2` (`A3`–`A5`) | `21` (`8` + `13`) | Agile scientific discovery & V&V (`4`), AI-agent verification (`4`), multi-agent debiasing & adversarial verification (`4`), citation-entailment factuality (`4`), frontier AI-for-science ops (`5`) |
| [litpipe_allostery_determinants.yaml](../configs/litpipe_allostery_determinants.yaml) | `wave4_allostery_determinants` (`Q1`–`Q4`) | `24` *(31 incl. 7 cross-tagged)* | Allosteric vs. orthosteric/decoy pockets (`4`), cryptic vs. breathing cavities (`4`), environmental perturbations (`9`), bidirectional cooperativity (`7`) |
| [litpipe_benchmark_design.yaml](../configs/litpipe_benchmark_design.yaml) | `wave4_benchmark_design` (`BD1`–`BD3`) | `6` *(16 incl. 10 cross-tagged)* | Multi-scale de-leaking & clean splits (`4`), artifact filtering & physical validity (`2`), plus `10` core benchmark papers cross-tagged from `P3`/`P4`/`M1`/`M2`/`B2` |
| [litpipe_evaluation_neutrality.yaml](../configs/litpipe_evaluation_neutrality.yaml) | `wave4_evaluation_neutrality` (`E1`–`E3`) | `13` *(19 incl. 6 cross-tagged)* | Metric neutrality & prevalence bias (`7`), statistical benchmarking & ROPE (`4`), structural-bio benchmarking neutrality (`2`) |
| **Canonical Total** | **8 YAML specs / 26 active pillars** | **`129`** | **`0` duplicate DOIs/paper_ids; validated via `make merge-curation`** |
