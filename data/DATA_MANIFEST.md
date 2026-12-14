# Data Provenance, Manifest & Reproducibility Guide

> **Core Principle:** This Git repository (`v0.5.0`) is intentionally kept **lean** by tracking only deterministic JSON manifests, cryptographic SHA-256 digests, biochemical & allostery atlas outputs, compact benchmark summary JSONs (`<= 250 KB`), and the canonical BibTeX bibliography ([docs/references.bib](../docs/references.bib)). All large external binaries (`.cif` structures, AlphaFold models, raw `outputs/runs/`, `.tools/` external solver binaries, and personal AI/local workspaces `AGENTS.md`, `.agents/`, `.local/`, `.internal/`, `docs_zh/`) are **gitignored** and deterministically reconstructed via `make fetch-structures`.

---

## 1. Tracked Data Assets (Committed in Git)

| Path | Contents | Count / Scope | Verification / Role |
| :--- | :--- | :---: | :--- |
| [data/benchmarks/tier1_dev.json](benchmarks/tier1_dev.json) | Tier 1 Development benchmark manifest (`v1.1` upgraded 8-Gate verified across ASD2023/ASBench/CryptoBench/RCSB; `100%` MIS superfamily-unique, zero cosolvents/AU-loops/glycans/lipids, intact `Assembly 1 <= 2,200 aa`) | **`25`** (`14` preformed, `11` cryptic; `5` Cryo-EM; `16` oligomeric, med `846 aa`) | Primary development set; SHA-256 locked |
| [data/benchmarks/tier2_holdout.json](benchmarks/tier2_holdout.json) | Tier 2 Sealed Confirmatory Holdout manifest (`v1.1` 50/50 stratified split, single confirmatory test $\alpha = 0.05$; aggregate stats only) | **`25`** (`15` preformed, `10` cryptic; `6` Cryo-EM; `17` oligomeric, med `739 aa`) | Strictly one-shot confirmatory holdout; SHA-256 locked |
| [data/benchmarks/tier3_challenge.json](benchmarks/tier3_challenge.json) | Tier 3 Official Challenge Panel + Dual-Reporting Controls (preserved verbatim) | **`7`** (`4` official + `3` controls) | Zero-shot Challenge panel (`4OBE`, `1OPL`/`2G1T`, `5TBY`/`9I8P`, `1NKP`); SHA-256 locked |
| [data/benchmarks/aux_rigid_negatives.json](benchmarks/aux_rigid_negatives.json) | Size-Matched Auxiliary Rigid Non-Allosteric Specificity Panel (`< 0.50 Å` global Cα RMSD, `0` organic cosolvents, non-membrane, `0` ASD, `0` distal BioLiP2 sites) | **`14`** (`7` monomers + `7` oligomers [`50.0%`]; med `353 aa`) | Inter-protein false-alarm calibration ONLY (`evalpipe specificity`, $Z_{\text{spatial}}$); SHA-256 locked |
| [data/benchmarks/manifest_hashes.json](benchmarks/manifest_hashes.json) | Cryptographic SHA-256 digests for all 4 `v1.1` tier manifests | **`4`** hashes | Verified by `make verify-manifests` (`4/4 OK`) |
| [data/benchmarks/leakage_audit.json](benchmarks/leakage_audit.json) | Exhaustive pairwise cross-tier sequence identity, TM-score & superfamily audit | **`1,773`** pairs | `0` violations, `0` superfamily overlaps (`max_seq_id = 0.2541 < 0.30`, `max_tm = 0.4930 < 0.50`) |
| [data/structures/pdb_metadata.json](structures/pdb_metadata.json) | RCSB Data API metadata for the initial 7 challenge PDB entries | **`7`** entries | Resolution, experimental method, chains, ligands |
| [data/structures/biochemical_profiles.json](structures/biochemical_profiles.json) | Per-residue biochemical & physicochemical profiles for reference targets | `R1` reference set | Input to [biochemical_first_principles.md](../docs/theory/biochemical_first_principles.md) |
| [data/structures/biochemical_analysis.json](structures/biochemical_analysis.json) | Reference Tier `R1` heavy-atom contact & energy analysis | `R1` reference set | Produced by [reference_biochemistry_r1.py](../scripts/reference_biochemistry_r1.py) |
| [data/structures/tier1_allostery_atlas.json](structures/tier1_allostery_atlas.json) | Zero-leakage `v1.1` `tier1_dev` (`n = 25`) 4-way comparative biophysical & dynamic atlas | **`25`** dev targets | Produced by [profile_tier1_allostery.py](../scripts/profile_tier1_allostery.py) |
| [docs/references.bib](../docs/references.bib) | Canonical BibTeX bibliography covering all scientific docs, 42-paper Hybrid review & all 52 certified solvers | **`200`** BibTeX entries (`0` duplicates) | Single tracked bibliography for the entire repository |

### Locked `v1.1` Benchmark Manifest SHA-256 Digests

| Manifest | Entries | Locked SHA-256 |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 25 | `fece854ad59b540ea510d1b5e57247c2450aa8b283fc75705029ec5bc23eeba2` |
| `data/benchmarks/tier2_holdout.json` | 25 | `d7b5e9b2d77c768432810973f001f4f47d7e5f0213c5b09da9d6dba75399bc45` |
| `data/benchmarks/tier3_challenge.json` | 7 | `2618bf1708e636e20d9e1de304677ee74d559e90d50b90ddd94927caeda6543d` |
| `data/benchmarks/aux_rigid_negatives.json` | 14 | `e1a5d6f79d97ede7131a5bc519be1106aeb33a6464a340d4f385ab141bb1549a` |

---

## 2. Gitignored External Binaries, Raw Runs & Local Workspaces (Never Committed)

| Path Pattern | Approximate Local Size | Contents | How to Reconstruct |
| :--- | :---: | :--- | :--- |
| `data/benchmarks/structures/*.cif` | `~200 MB` (`136` required files) | RCSB mmCIF coordinate files for all `71` `v1.1` benchmark entries (apo + holo pairs, assembly-1 reconstructions, companion asymmetric-unit `.cif` files for offline `G-E3` loop auditing & offline anchors) | `make fetch-structures` (runs [fetch_structures.py](../scripts/fetch_structures.py), `153` total required files) |
| `data/structures/*.cif` | `~7 MB` (`7` files) | Official challenge PDB mmCIFs (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) | `make fetch-structures` |
| `data/structures/alphafold/*` | `~18 MB` (`10` files) | AlphaFold DB `v6` reference models & PAE JSONs (`5` UniProts × `2` files) for Tier 3 structural cross-checks | `make fetch-structures` |
| `outputs/` | local | Raw per-solver `evalpipe 0.4.0` JSONs (`outputs/runs/<paradigm>/`), demo runs (`outputs/demo/`), and ground-truth-free exports (`outputs/exported_inputs/`) | Regenerated via `make demo-eval`, [run_classical_baselines.py](../scripts/run_classical_baselines.py), [run_learned_baselines.py](../scripts/run_learned_baselines.py), or [run_hybrid_baselines.py](../scripts/run_hybrid_baselines.py) |
| `.tools/` | local | Isolated local external biophysical binaries, conda/micromamba environments & ML/DL checkpoints (`fpocket`, `ProFlex`, `ADFR`, `R`/`Bio3D`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `ESM2`, `ProtT5`, `UniSite`, `Seq2Pocket`, `Kalasanty`, `PUResNet`, `AF2BIND`, `DeepPocket`, `MEF-AlloSite`, `DeepAllo`) | Installed locally per provenance in [classical_physics.md](../experiments/benchmarks/classical_physics.md), [traditional_ml.md](../experiments/benchmarks/traditional_ml.md), [deep_learning.md](../experiments/benchmarks/deep_learning.md) & [hybrid_methods.md](../experiments/benchmarks/hybrid_methods.md) |
| `AGENTS.md`, `.agents/`, `src/*/AGENTS.md`, `.local/` | local | Personal coding-agent harness rules/skills/hooks and private workspace utilities (strictly outside shared Git repo boundary) | Maintained locally; never committed or imported by `src/` |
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

# 3. Verify cryptographic SHA-256 integrity of all 4 locked v1.1 benchmark manifests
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

> **Ground-Truth-Free Export & Manifest Freeze Policy:** `uv run evalpipe export-inputs` exports strictly ground-truth-free JSON bundles (`CleanedStructure` + `orthosteric_keys` + `graph_edges`, **zero `allosteric_residues`**) into gitignored `outputs/exported_inputs/` for external GPU/Colab/non-Python runs. [build_manifests.py](../scripts/build_manifests.py) is preserved for provenance and auditability, and the 4 locked `v1.1` manifests in `data/benchmarks/` remain **frozen** (`4/4` SHA-256 locked). Do not overwrite them without a formal version bump and full verification.

---

## 4. Scientific Literature Provenance (`docs/references.bib`)

All domain theory, evaluation governance, benchmark-design SOPs, the 42-paper Hybrid literature review, and all **52 active certified `v1.1` baselines** across Classical Physics, Traditional ML, Deep Learning, and Hybrid paradigms are grounded in **`200` consolidated BibTeX entries** (`0` duplicates) in [docs/references.bib](../docs/references.bib) (`129` curated foundational papers + `71` primary baseline, Hybrid-review, and method citations):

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
| 4-Paradigm Baselines & 42-Paper Hybrid Review | `71` | Primary papers & DOIs for all `52` certified `v1.1` solvers (Classical, Traditional ML, Deep Learning, Hybrid `H-CC`/`H-CM`/`H-CD`/`H-MD`) and 2011–2026 Hybrid literature synthesis |
| **Canonical Total** | **`200` BibTeX entries** | **Consolidated in [docs/references.bib](../docs/references.bib) (`0` duplicates)** |
