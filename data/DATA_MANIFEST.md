# Data Provenance, Manifest & Reproducibility Guide

> **Core Principle:** This Git repository (`v0.6.0`, `evalpipe 0.5.0` / Protocol `v3.4`, locked `v1.2` manifests) is intentionally kept **lean** by tracking only deterministic JSON manifests, cryptographic SHA-256 digests, biochemical & allostery atlas outputs, compact benchmark summary JSONs (`<= 250 KB`), and the canonical BibTeX bibliography ([docs/references.bib](../docs/references.bib)). All large external binaries (`.cif` structures, AlphaFold models, raw `outputs/runs/`, `.tools/` external solver binaries, and personal AI/local workspaces `AGENTS.md`, `.agents/`, `.local/`, `.internal/`, `docs_zh/`) are **gitignored** and deterministically reconstructed via `make fetch-structures`.

---

## 1. Tracked Data Assets (Committed in Git)

| Path | Contents | Count / Scope | Verification / Role |
| :--- | :--- | :---: | :--- |
| [data/benchmarks/tier1_dev.json](benchmarks/tier1_dev.json) | Tier 1 Development benchmark manifest (`v1.2` 8-Gate + 5-Root-Cause-Gate `G-E1B..G-E5B` verified across ASD2023/ASBench/CryptoBench/RCSB; `100%` soluble `TM == 0`, WT ligand-free apo, peer-reviewed DOI, stoichiometry-matched `Assembly 1 <= 2,200 aa`, per-instance site split) | **`25`** (`16` preformed, `9` cryptic [`36.0%`]; `3` Cryo-EM; `14` oligomeric [`56.0%`], med `612.0 aa`) | Primary development set; SHA-256 locked |
| [data/benchmarks/tier2_holdout.json](benchmarks/tier2_holdout.json) | Tier 2 Sealed Confirmatory Holdout manifest (`v1.2` symmetric zero-waiver `G-E1B..G-E5B` verified, single confirmatory test $\alpha = 0.05$; aggregate stats only) | **`25`** (`17` preformed, `8` cryptic [`32.0%`]; `3` Cryo-EM; `13` oligomeric [`52.0%`], med `549.0 aa`, `min_allo_res >= 6`) | Strictly one-shot confirmatory holdout; SHA-256 locked |
| [data/benchmarks/tier3_challenge.json](benchmarks/tier3_challenge.json) | Tier 3 Official Challenge Panel + Dual-Reporting Controls (preserved verbatim) | **`7`** (`4` official + `3` controls) | Zero-shot Challenge panel (`4OBE`, `1OPL`/`2G1T`, `5TBY`/`9I8P`, `1NKP`); SHA-256 locked |
| [data/benchmarks/aux_rigid_negatives.json](benchmarks/aux_rigid_negatives.json) | Size-Matched Auxiliary Rigid Non-Allosteric Specificity Panel (`v1.2` `G-E1B..G-E5B`: max RMSD `0.4394 Å < 0.50 Å`, `seq_diffs == 0`, `n_pdbs >= 3`, UniProt SUBUNIT-consistent `Asm1`, `0` organic cosolvents, `TM == 0`, `0` ASD/distal BioLiP2 sites) | **`14`** (`2` monomers + `12` oligomers [`85.7%`]; med `776.0 aa`) | Inter-protein false-alarm calibration ONLY (`evalpipe specificity`, co-primary `size_residualized_sep_auroc`); SHA-256 locked |
| [data/benchmarks/manifest_hashes.json](benchmarks/manifest_hashes.json) | Cryptographic SHA-256 digests for all 4 `v1.2` tier manifests | **`4`** hashes | Verified by `make verify-manifests` (`4/4 OK`) |
| [data/benchmarks/leakage_audit.json](benchmarks/leakage_audit.json) | Exhaustive pairwise cross-tier sequence identity, TM-score & superfamily audit (holdout target IDs redacted) | **`1,773`** pairs | `0` violations, `0` superfamily overlaps (`max_seq_id = 0.2727 < 0.30`, `max_tm = 0.4199 < 0.50`) |
| [data/structures/pdb_metadata.json](structures/pdb_metadata.json) | RCSB Data API metadata for the initial 7 challenge PDB entries | **`7`** entries | Resolution, experimental method, chains, ligands |
| [data/structures/biochemical_profiles.json](structures/biochemical_profiles.json) | Per-residue biochemical & physicochemical profiles for reference targets | `R1` reference set | Input to [biochemical_first_principles.md](../docs/theory/biochemical_first_principles.md) |
| [data/structures/biochemical_analysis.json](structures/biochemical_analysis.json) | Reference Tier `R1` heavy-atom contact & energy analysis | `R1` reference set | Produced by [reference_biochemistry_r1.py](../scripts/reference_biochemistry_r1.py) |
| [data/structures/tier1_allostery_atlas.json](structures/tier1_allostery_atlas.json) | Zero-leakage `v1.2` `tier1_dev` (`n = 25`) 4-way comparative biophysical & dynamic atlas | **`25`** dev targets | Produced by [profile_tier1_allostery.py](../scripts/profile_tier1_allostery.py) |
| [docs/references.bib](../docs/references.bib) | Canonical BibTeX bibliography covering all scientific docs, 42-paper Hybrid review, all `50` active certified solvers (`48` non-control) & `v1.2` structural targets | **`240`** BibTeX entries (`0` duplicates) | Single tracked bibliography for the entire repository |

### Locked `v1.2` Benchmark Manifest SHA-256 Digests

| Manifest | Entries | Locked SHA-256 |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 25 | `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c` |
| `data/benchmarks/tier2_holdout.json` | 25 | `5098f31175070ef08aa3a3adc59e6401557dee02df4acd6e06725d5fb0a1841a` |
| `data/benchmarks/tier3_challenge.json` | 7 | `2618bf1708e636e20d9e1de304677ee74d559e90d50b90ddd94927caeda6543d` |
| `data/benchmarks/aux_rigid_negatives.json` | 14 | `735dfc7975b3309a9c56b3ad9f3c5cf0ee29620e9d73a061b458ff2ed8d63306` |

---

## 2. Gitignored External Binaries, Raw Runs & Local Workspaces (Never Committed)

| Path Pattern | Approximate Local Size | Contents | How to Reconstruct |
| :--- | :---: | :--- | :--- |
| `data/benchmarks/structures/*.cif` | `~250 MB` (`153` required files) | RCSB mmCIF coordinate files for all `71` `v1.2` benchmark entries (apo + holo pairs, assembly-1 reconstructions, companion asymmetric-unit `.cif` files for offline `G-E3` loop auditing & offline anchors) | `make fetch-structures` (runs [fetch_structures.py](../scripts/fetch_structures.py), `170` total required files) |
| `data/structures/*.cif` | `~7 MB` (`7` files) | Official challenge PDB mmCIFs (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) | `make fetch-structures` |
| `data/structures/alphafold/*` | `~18 MB` (`10` files) | AlphaFold DB `v6` reference models & PAE JSONs (`5` UniProts × `2` files) for Tier 3 structural cross-checks | `make fetch-structures` |
| `outputs/` | local | Raw per-solver `evalpipe 0.5.0` (Protocol `v3.4`) JSONs (`outputs/runs/<paradigm>/`), unified cross-paradigm comparisons (`outputs/runs/unified/`), demo runs (`outputs/demo/`), and ground-truth-free exports (`outputs/exported_inputs/`) | Regenerated via `make demo-eval`, [run_classical_baselines.py](../scripts/run_classical_baselines.py), [run_learned_baselines.py](../scripts/run_learned_baselines.py), or [run_hybrid_baselines.py](../scripts/run_hybrid_baselines.py) |
| `.tools/` | local | Isolated local external biophysical binaries, conda/micromamba environments & ML/DL checkpoints (`fpocket`, `ProFlex`, `ADFR`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `ESM2`, `ProtT5`, `UniSite`, `Seq2Pocket`, `Kalasanty`, `PUResNet`, `AF2BIND`, `DeepPocket`, `MEF-AlloSite`, `DeepAllo`) | Installed locally per provenance in [classical_physics.md](../experiments/benchmarks/classical_physics.md), [traditional_ml.md](../experiments/benchmarks/traditional_ml.md), [deep_learning.md](../experiments/benchmarks/deep_learning.md) & [hybrid_methods.md](../experiments/benchmarks/hybrid_methods.md) |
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

# 3. Verify cryptographic SHA-256 integrity of all 4 locked v1.2 benchmark manifests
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

> **Ground-Truth-Free Export & Manifest Freeze Policy:** `uv run evalpipe export-inputs` (and `--unseeded` for unconditioned solvers, stripping `orthosteric_keys: []` and stamping `seed_regime: "unseeded"`) exports strictly ground-truth-free JSON bundles (`CleanedStructure` + `graph_edges`, **zero `allosteric_residues`**) into gitignored `outputs/exported_inputs/` for external GPU/Colab/non-Python runs, scored locally via `evalpipe evaluate-predictions --require-invariance`. [build_manifests.py](../scripts/build_manifests.py) is preserved for provenance and auditability, and the 4 locked `v1.2` manifests in `data/benchmarks/` remain **frozen** (`4/4` SHA-256 locked). Do not overwrite them without a formal version bump and full verification.

---

## 4. Scientific Literature Provenance (`docs/references.bib`)

All domain theory, evaluation governance (`evalpipe 0.5.0` / Protocol `v3.4`), benchmark-design SOPs (`v1.2`), the 42-paper Hybrid literature review, all **`50` active certified `v1.2` baselines** (`25` Classical + `2` Sanity Controls + `3` Traditional ML + `13` Pure Deep Learning + `7` Hybrid; `48` non-control baselines -> `m_global = 48`), and newly curated `v1.2` structural targets are grounded in **`240` consolidated BibTeX entries** (`0` duplicates) in [docs/references.bib](../docs/references.bib):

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
| 4-Paradigm Baselines & 42-Paper Hybrid Review | `71` | Primary papers & DOIs for all `50` active certified `v1.2` solvers (`48` non-control across Classical, Traditional ML, Deep Learning, Hybrid `H-CC`/`H-CM`/`H-CD`/`H-MD`; incl. verified `APOP` `btad275`) and 2011–2026 Hybrid literature synthesis |
| `v1.2` Primary Structural Targets & Rigid Controls | `40` | Verbatim RCSB primary papers, DOIs & PMIDs for repaired/newly curated `v1.2` `tier1_dev` allosteric systems and size-matched `aux_rigid_negatives` controls |
| **Canonical Total** | **`240` BibTeX entries** | **Consolidated in [docs/references.bib](../docs/references.bib) (`0` duplicates)** |
