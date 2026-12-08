# Data Provenance, Manifest & Reproducibility Guide

> **Core Principle:** This Git repository is intentionally kept **lean** by tracking only deterministic JSON manifests, cryptographic SHA-256 digests, biochemical & allostery atlas outputs, compact benchmark summary JSONs (`< 250 KB`), and the canonical BibTeX bibliography ([docs/references.bib](../docs/references.bib)). All large external binaries (`.cif` structures, AlphaFold models, raw `outputs/`, `.tools/` external solver binaries, `.local/` personal utilities, and local-only `docs_zh/` translations) are **gitignored** and deterministically reconstructed via `make fetch-structures`.

---

## 1. Tracked Data Assets (Committed in Git)

| Path | Contents | Count / Scope | Verification / Role |
| :--- | :--- | :---: | :--- |
| [data/benchmarks/tier1_dev.json](benchmarks/tier1_dev.json) | Tier 1 Development benchmark manifest (`ASD v4.10` / `ASBench` `VERIFIED_ALLOSTERIC`) | **`19`** (`14` preformed, `5` cryptic) | Primary development set; SHA-256 locked |
| [data/benchmarks/tier2a_checkpoint.json](benchmarks/tier2a_checkpoint.json) | Tier 2A Interim OOD Checkpoint manifest | **`11`** (`7` preformed, `4` cryptic) | Strictly reserved for Stage 6A ($\alpha_1 = 0.005166$); SHA-256 locked |
| [data/benchmarks/tier2b_holdout.json](benchmarks/tier2b_holdout.json) | Tier 2B Sealed Confirmatory Holdout manifest | **`12`** (`8` preformed, `4` cryptic) | Strictly one-shot Stage 6B ($\alpha_2 = 0.047993$); SHA-256 locked |
| [data/benchmarks/tier3_challenge.json](benchmarks/tier3_challenge.json) | Tier 3 Official Challenge Panel + Dual-Reporting Controls | **`7`** (`4` official + `3` controls) | Zero-shot Stage 6B (`4OBE`, `1OPL`/`2G1T`, `5TBY`/`9I8P`, `1NKP`); SHA-256 locked |
| [data/benchmarks/manifest_hashes.json](benchmarks/manifest_hashes.json) | Cryptographic SHA-256 digests for all 4 tier manifests | **`4`** hashes | Verified by `make verify-manifests` |
| [data/benchmarks/leakage_audit.json](benchmarks/leakage_audit.json) | Exhaustive pairwise cross-tier sequence identity & TM-score audit | **`863`** pairs | `0` violations (`max_seq_id = 0.2190 < 0.30`, `max_tm = 0.4965 < 0.50`) |
| [data/structures/pdb_metadata.json](structures/pdb_metadata.json) | RCSB Data API metadata for the initial 7 challenge PDB entries | **`7`** entries | Resolution, experimental method, chains, ligands |
| [data/structures/biochemical_profiles.json](structures/biochemical_profiles.json) | Per-residue biochemical & physicochemical profiles for reference targets | `R1` reference set | Input to [biochemical_first_principles.md](../docs/theory/biochemical_first_principles.md) |
| [data/structures/biochemical_analysis.json](structures/biochemical_analysis.json) | Reference Tier `R1` heavy-atom contact & energy analysis | `R1` reference set | Produced by [reference_biochemistry_r1.py](../scripts/reference_biochemistry_r1.py) |
| [data/structures/tier1_allostery_atlas.json](structures/tier1_allostery_atlas.json) | Zero-leakage `tier1_dev` (`n=19`) 4-way comparative biophysical & dynamic atlas | **`19`** dev targets | Produced by [profile_tier1_allostery.py](../scripts/profile_tier1_allostery.py) |
| [docs/references.bib](../docs/references.bib) | Canonical BibTeX bibliography covering all scientific docs & baseline papers | **`173`** BibTeX entries | Single tracked bibliography for the entire repository |

### Locked Benchmark Manifest SHA-256 Digests

| Manifest | Entries | Locked SHA-256 |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 19 | `cd9ecc7c4af0710871b8996f871026f1cfb4d008ff2726077177e6d5ac24c48b` |
| `data/benchmarks/tier2a_checkpoint.json` | 11 | `6f4e5655314f42eed48dc490cee44671c8229ef5741b1e0cecaed500c7a6e1c2` |
| `data/benchmarks/tier2b_holdout.json` | 12 | `ce704e81d8738678d6457b210cc1563ebc3fd807ab1610236b2915fa5edf7766` |
| `data/benchmarks/tier3_challenge.json` | 7 | `0d71f73ae4067193a037933ed2c2233a4fa93248326c240664832a005b714bed` |

---

## 2. Gitignored External Binaries, Raw Runs & Local Workspaces (Never Committed)

| Path Pattern | Approximate Local Size | Contents | How to Reconstruct |
| :--- | :---: | :--- | :--- |
| `data/benchmarks/structures/*.cif` | `~93 MB` (`90` files) | RCSB mmCIF coordinate files for all 49 benchmark entries (apo + holo pairs) | `make fetch-structures` (runs [fetch_structures.py](../scripts/fetch_structures.py)) |
| `data/structures/*.cif` | `~7 MB` (`7` files) | Official challenge PDB mmCIFs (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) | `make fetch-structures` |
| `data/structures/alphafold/*` | `~18 MB` (`15` files) | AlphaFold DB reference models & PAE JSONs for structural cross-checks | `make fetch-structures` |
| `outputs/` | local | Raw per-solver `evalpipe` JSONs (`outputs/benchmarks/`), solver caches (`outputs/cache/`), demo runs (`outputs/demo/`), and ground-truth-free exports (`outputs/exported_inputs/`) | Regenerated via `make demo-eval`, [run_classical_baselines.py](../scripts/run_classical_baselines.py), or [run_ml_baselines.py](../scripts/run_ml_baselines.py) |
| `.tools/` | local | Isolated local external biophysical binaries, conda/micromamba environments & ML checkpoints (`fpocket`, `ProFlex`, `ADFR`, `R`/`Bio3D`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `ESM2`, `ProtT5`) | Installed locally per provenance in [classical_physics.md](../experiments/benchmarks/classical_physics.md) & [ml_dl.md](../experiments/benchmarks/ml_dl.md) |
| `.local/`, `.agents/`, `src/*/AGENTS.md` | local | Personal workspace utilities, scratch tooling, and tool-specific local agent configs (strictly outside shared repo boundary) | Maintained locally; never committed or imported by `src/` |
| `data/cache/`, `data/downloads/`, `data/corpus*/` | local | Ephemeral HTTP caches and downloaded open-access full-text corpora | Local-only; canonical citations preserved in [docs/references.bib](../docs/references.bib) |
| `docs_zh/`, `.internal/` | local | Local-only Chinese mirror translations and internal QA dossiers (English `docs/` is authoritative) | Maintained locally; never committed to Git |
| `Challenge-Statement.pdf`, `.env`, `.venv/`, `.pytest_cache/`, `.ruff_cache/` | local | Non-redistributable challenge PDF, local secrets, virtual environment, tool caches | `make sync` restores `.venv/` |

---

## 3. Exact Reproducibility Workflow

After cloning a fresh checkout of the repository:

```bash
# 1. Install pinned Python environment (Python >= 3.11 via uv.lock)
make sync

# 2. Download all required RCSB mmCIF and AlphaFold structure files into data/benchmarks/structures/ and data/structures/
make fetch-structures
# (Equivalent direct command: uv run python scripts/fetch_structures.py)

# 3. Verify cryptographic SHA-256 integrity of all 4 locked benchmark manifests
make verify-manifests

# 4. Run automated repository hygiene checks
make hygiene

# 5. Run fast sanity-control comparison demo (RandomNoise vs. NaiveProximity on tier1_dev)
make demo-eval

# 6. Run exact GitHub Actions CI checks (lint, manifests, hygiene, structure-free pytest)
make check-ci

# 7. Run full lint, hygiene, structure check, manifest verification, and full test suite
make check-all
```

> **Ground-Truth-Free Export & Manifest Freeze Policy:** `uv run evalpipe export-inputs` exports strictly ground-truth-free JSON bundles (`CleanedStructure` + `orthosteric_keys` + `graph_edges`, **zero `allosteric_residues`**) into gitignored `outputs/exported_inputs/` for external GPU/Colab/non-Python runs. [build_manifests.py](../scripts/build_manifests.py) is preserved for provenance and auditability, and the 4 locked manifests in `data/benchmarks/` remain **frozen** (`4/4` SHA-256 locked). Do not overwrite them without a formal version bump and full verification.

---

## 4. Scientific Literature Provenance (`docs/references.bib`)

All domain theory, evaluation governance, benchmark-design SOPs, and Stage 1 Classical + ML/DL baseline implementations are grounded in **`173` consolidated BibTeX entries** in [docs/references.bib](../docs/references.bib) (`129` curated foundational papers + `27` additional primary baseline citations):

| Thematic Pillar | Primary Count | Domain Coverage |
| :--- | :---: | :--- |
| Quantum Allostery (`P1`–`P4`) | `29` | Allostery & ENM (`5`), quantum propagation & NISQ (`12`), targets & benchmarks (`4`), static ML & hybrid QAI (`8`) |
| Structural Biophysics (`B1`–`B4`) | `18` | Ensemble thermodynamics (`3`), Kirchhoff topology & modes (`6`), physicochemical networks & frustration (`4`), disorder & target biochemistry (`5`) |
| Benchmark Methodology (`M1`–`M2`) | `11` | Benchmark datasets & de-leaking (`6`), evaluation metrics & controls (`5`) |
| Discovery Workflow (`D1`–`D2`) | `7` | Quantum verification & dequantization (`4`), biophysics causality, power & coarse-graining (`3`) |
| Assurance & Verification (`A1`–`A5`) | `21` | Scientific V&V, adversarial verification, citation-entailment factuality, and AI-for-science operations |
| Allostery Determinants (`Q1`–`Q4`) | `24` *(31 incl. cross-tags)* | Allosteric vs. orthosteric/decoy pockets (`4`), cryptic vs. breathing cavities (`4`), environmental perturbations (`9`), bidirectional cooperativity (`7`) |
| Benchmark Design (`BD1`–`BD3`) | `6` *(16 incl. cross-tags)* | Multi-scale de-leaking & clean splits (`4`), artifact filtering & physical validity (`2`), plus cross-tagged benchmark papers |
| Evaluation Neutrality (`E1`–`E3`) | `13` *(19 incl. cross-tags)* | Metric neutrality & prevalence bias (`7`), statistical benchmarking & ROPE (`4`), structural-bio benchmarking neutrality (`2`) |
| **Canonical Total** | **`173` BibTeX entries** | **Consolidated in [docs/references.bib](../docs/references.bib)** |
