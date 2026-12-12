# Data Provenance, Manifest & Reproducibility Guide

> **Core Principle:** This Git repository is intentionally kept **lean** by tracking only deterministic JSON manifests, cryptographic SHA-256 digests, biochemical & allostery atlas outputs, compact benchmark summary JSONs (`< 250 KB`), and the canonical BibTeX bibliography ([docs/references.bib](../docs/references.bib)). All large external binaries (`.cif` structures, AlphaFold models, raw `outputs/`, `.tools/` external solver binaries, `.local/` personal utilities, and local-only `docs_zh/` translations) are **gitignored** and deterministically reconstructed via `make fetch-structures`.

---

## 1. Tracked Data Assets (Committed in Git)

| Path | Contents | Count / Scope | Verification / Role |
| :--- | :--- | :---: | :--- |
| [data/benchmarks/tier1_dev.json](benchmarks/tier1_dev.json) | Tier 1 Development benchmark manifest (`v1.0` `ASD2023` 8-Gate verified; `100%` superfamily-unique, intact `Assembly 1 <= 2,000 aa`) | **`25`** (`18` preformed, `7` cryptic; `5` Cryo-EM) | Primary development set; SHA-256 locked |
| [data/benchmarks/tier2_holdout.json](benchmarks/tier2_holdout.json) | Tier 2 Sealed Confirmatory Holdout manifest (`v1.0` 2-way split, single confirmatory test $\alpha = 0.05$) | **`24`** (`18` preformed, `6` cryptic; `6` Cryo-EM) | Strictly one-shot confirmatory holdout; SHA-256 locked |
| [data/benchmarks/tier3_challenge.json](benchmarks/tier3_challenge.json) | Tier 3 Official Challenge Panel + Dual-Reporting Controls | **`7`** (`4` official + `3` controls) | Zero-shot Challenge panel (`4OBE`, `1OPL`/`2G1T`, `5TBY`/`9I8P`, `1NKP`); SHA-256 locked |
| [data/benchmarks/aux_rigid_negatives.json](benchmarks/aux_rigid_negatives.json) | Auxiliary Rigid Non-Allosteric Specificity Panel (`>= 20` PDBs, `< 0.50 Å` global Cα RMSD, `0` ASD) | **`14`** (`14` rigid negatives) | Inter-protein false-alarm calibration ONLY (excluded from primary PR-AUC/AUROC gates); SHA-256 locked |
| [data/benchmarks/manifest_hashes.json](benchmarks/manifest_hashes.json) | Cryptographic SHA-256 digests for all 4 `v1.0` tier manifests | **`4`** hashes | Verified by `make verify-manifests` |
| [data/benchmarks/leakage_audit.json](benchmarks/leakage_audit.json) | Exhaustive pairwise cross-tier sequence identity, TM-score & superfamily audit | **`1,727`** pairs | `0` violations, `0` superfamily overlaps (`max_seq_id = 0.2923 < 0.30`, `max_tm = 0.4592 < 0.50`) |
| [data/structures/pdb_metadata.json](structures/pdb_metadata.json) | RCSB Data API metadata for the initial 7 challenge PDB entries | **`7`** entries | Resolution, experimental method, chains, ligands |
| [data/structures/biochemical_profiles.json](structures/biochemical_profiles.json) | Per-residue biochemical & physicochemical profiles for reference targets | `R1` reference set | Input to [biochemical_first_principles.md](../docs/theory/biochemical_first_principles.md) |
| [data/structures/biochemical_analysis.json](structures/biochemical_analysis.json) | Reference Tier `R1` heavy-atom contact & energy analysis | `R1` reference set | Produced by [reference_biochemistry_r1.py](../scripts/reference_biochemistry_r1.py) |
| [data/structures/tier1_allostery_atlas.json](structures/tier1_allostery_atlas.json) | Zero-leakage `v1.0` `tier1_dev` (`n = 25`) 4-way comparative biophysical & dynamic atlas | **`25`** dev targets | Produced by [profile_tier1_allostery.py](../scripts/profile_tier1_allostery.py) |
| [docs/references.bib](../docs/references.bib) | Canonical BibTeX bibliography covering all scientific docs & baseline papers | **`182`** BibTeX entries | Single tracked bibliography for the entire repository |

### Locked `v1.0` Benchmark Manifest SHA-256 Digests

| Manifest | Entries | Locked SHA-256 |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 25 | `82b02316336d498f5a15328b18babc5283a1727d9c30dada02ce9bb862fcaa9c` |
| `data/benchmarks/tier2_holdout.json` | 24 | `517fdc4b13bd8a0f881027c621d09fdd6222864ff150dbb912bcd6911ad3bba2` |
| `data/benchmarks/tier3_challenge.json` | 7 | `2618bf1708e636e20d9e1de304677ee74d559e90d50b90ddd94927caeda6543d` |
| `data/benchmarks/aux_rigid_negatives.json` | 14 | `db2225a602ad2007f61c90e3e84421acc94c0573fbe5c7c95bef5aafe6007c27` |

---

## 2. Gitignored External Binaries, Raw Runs & Local Workspaces (Never Committed)

| Path Pattern | Approximate Local Size | Contents | How to Reconstruct |
| :--- | :---: | :--- | :--- |
| `data/benchmarks/structures/*.cif` | `~120 MB` (`118` files) | RCSB mmCIF coordinate files for all `70` `v1.0` benchmark entries (apo + holo pairs, assembly-1 reconstructions & offline anchors) | `make fetch-structures` (runs [fetch_structures.py](../scripts/fetch_structures.py), `135` total required files) |
| `data/structures/*.cif` | `~7 MB` (`7` files) | Official challenge PDB mmCIFs (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) | `make fetch-structures` |
| `data/structures/alphafold/*` | `~18 MB` (`10` files) | AlphaFold DB `v6` reference models & PAE JSONs (`5` UniProts × `2` files) for Tier 3 structural cross-checks | `make fetch-structures` |
| `outputs/` | local | Raw per-solver `evalpipe` JSONs (`outputs/benchmarks/`), solver caches (`outputs/cache/`), demo runs (`outputs/demo/`), and ground-truth-free exports (`outputs/exported_inputs/`) | Regenerated via `make demo-eval`, [run_classical_baselines.py](../scripts/run_classical_baselines.py), or [run_learned_baselines.py](../scripts/run_learned_baselines.py) |
| `.tools/` | local | Isolated local external biophysical binaries, conda/micromamba environments & ML checkpoints (`fpocket`, `ProFlex`, `ADFR`, `R`/`Bio3D`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `ESM2`, `ProtT5`, `UniSite`, `Seq2Pocket`, `Kalasanty`, `PUResNet`) | Installed locally per provenance in [classical_physics.md](../experiments/benchmarks/classical_physics.md), [traditional_ml.md](../experiments/benchmarks/traditional_ml.md), [deep_learning.md](../experiments/benchmarks/deep_learning.md) & [cross_paradigm_reference.md](../experiments/benchmarks/cross_paradigm_reference.md) |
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

All domain theory, evaluation governance, benchmark-design SOPs, and Stage 1 Classical + Traditional ML + Deep Learning + Cross-Paradigm baseline implementations are grounded in **`182` consolidated BibTeX entries** in [docs/references.bib](../docs/references.bib) (`129` curated foundational papers + `53` additional primary baseline & method citations):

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
| **Canonical Total** | **`182` BibTeX entries** | **Consolidated in [docs/references.bib](../docs/references.bib)** |
