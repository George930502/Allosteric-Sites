# Data Provenance, Manifest & Reproducibility Guide

> **Core Principle:** This Git repository (`v0.8.0`, `evalpipe 0.6.0` / Protocol `v3.5`, locked `v1.3` 5-manifest suite) stays **lean** by tracking only deterministic JSON manifests, cryptographic SHA-256 digests, reference biochemistry & Tier 1 atlas outputs, compact schema `v4.0.0` benchmark result JSONs (`<= 250 KiB [256,000 bytes]`), directory placeholders (`data/benchmarks/structures/.gitkeep`, `data/structures/alphafold/.gitkeep`, `outputs/.gitkeep`), and the canonical BibTeX bibliography ([docs/references.bib](../docs/references.bib)). All large structure files (`.cif`, AlphaFold models), raw per-solver runs (`outputs/runs/`), and local external toolchains (`.tools/`) are **gitignored** and reconstructed deterministically via `make fetch-structures`.

---

## 1. Tracked Data Assets (Committed in Git)

| Path | Contents | Count / Scope | Verification / Role |
| :--- | :--- | :---: | :--- |
| [data/benchmarks/tier1_dev.json](benchmarks/tier1_dev.json) | Tier 1 Development benchmark manifest (`v1.3` zero-waiver curated; `100%` soluble `TM == 0`, WT ligand-free apo, peer-reviewed DOI across apo/holo/ortho, `Assembly 1 <= 2,200 aa`, symmetric multi-chain & covalent mapping, `27/27` unique clusters) | **`27`** (`17` preformed, **`10` cryptic [`37.0%`]**; `4` Cryo-EM; `16` oligomeric [`59.3%`], med `635.0 aa`) | Primary development set; SHA-256 locked |
| [data/benchmarks/tier2_holdout.json](benchmarks/tier2_holdout.json) | Tier 2 Sealed Confirmatory Holdout manifest (`v1.3` blind symmetric zero-waiver curated, single confirmatory test $\alpha = 0.05$; aggregate stats only) | **`26`** (`17` preformed, **`9` cryptic [`34.6%`]**; `4` Cryo-EM; `15` oligomeric [`57.7%`], med `635.5 aa`, `26/26` unique clusters) | Strictly one-shot confirmatory holdout; SHA-256 locked |
| [data/benchmarks/tier3_challenge.json](benchmarks/tier3_challenge.json) | Tier 3 Official Challenge Panel + Dual-Reporting Controls (preserved verbatim) | **`7`** (`4` official + `3` controls) | Zero-shot Challenge panel (`4OBE`, `1OPL`/`2G1T`, `5TBY`/`9I8P`, `1NKP`); SHA-256 locked |
| [data/benchmarks/aux_rigid_negatives.json](benchmarks/aux_rigid_negatives.json) | Resolution- & Size-Matched Multi-Study Rigid Non-Allosteric Specificity Panel (`v1.3`: `100%` `>= 2` independent publications, `seq_diffs == 0` zero terminal grace, metals-only, `0` toxins/ROAD, max RMSD `0.4737 Å < 0.50 Å`, **`MWU p = 0.8844`, `AUROC = 0.4832`** vs `tier1_dev`) | **`11`** (`2` monomers + `9` oligomers [`81.8%`]; med `808.0 aa`; `11/11` unique clusters) | Inter-protein false-alarm calibration ONLY (`evalpipe specificity`, co-primary `size_residualized_sep_auroc` & `H*_ann`); SHA-256 locked |
| [data/benchmarks/aux_kinase_allostery.json](benchmarks/aux_kinase_allostery.json) | Auxiliary Kinome Generalizability Panel (`v1.3` peer-reviewed KLIFS/ROAD human Type III/IV allosteric kinases across `5` groups: `TK` 8, `CMGC` 6, `CAMK` 2, `STE` 1, `Other` 1; `0` Tier 3 `P00519` overlap) | **`18`** (`15` preformed, **`3` cryptic [`16.7%`]**; med `297.5 aa`) | Auxiliary kinome generalizability ONLY (`0` seq/TM leaks vs primary/rigid tiers); SHA-256 locked |
| [data/benchmarks/manifest_hashes.json](benchmarks/manifest_hashes.json) | Cryptographic SHA-256 digests for all 5 `v1.3` tier manifests | **`5`** hashes | Verified by `make verify-manifests` (`5/5 OK`) |
| [data/benchmarks/leakage_audit.json](benchmarks/leakage_audit.json) | Exhaustive pairwise cross-tier (`1,733` pairs), within-tier (`731` pairs), rigid resolution/size matching, and kinase isolation audit (holdout target IDs redacted) | **`2,464`** core pairs + kinase isolation | `0` cross-tier violations (`max_seq_id = 0.2727`, `max_tm = 0.4199`), `0` within-tier violations, `0` kinase leaks |
| [data/structures/biochemical_analysis.json](structures/biochemical_analysis.json) | Reference Tier `R1` heavy-atom contact & exact Kirchhoff thermostatistics analysis | `R1` reference set | Produced by [reference_biochemistry_r1.py](../scripts/reference_biochemistry_r1.py) |
| [data/structures/tier1_allostery_atlas.json](structures/tier1_allostery_atlas.json) | Zero-leakage `v1.3` `tier1_dev` (`n = 27`, `27/27` `R1`, `23/23` X-ray valid B-factors) 4-way comparative biophysical atlas | **`27`** dev targets | Produced by [profile_tier1_allostery.py](../scripts/profile_tier1_allostery.py) |
| `experiments/results/*.json` | Unified schema `v4.0.0` compact benchmark result JSONs (`*_tier1_summary.json`, `*_tier1_comparisons.json`, `*_tier1_leakage_comparisons.json`, `*_tier1_ablations.json`, `*_aux_rigid_specificity.json`, `*_aux_kinase_summary.json`, `cross_paradigm_tier1_champions.json`) | Each `<= 250 KiB` (`256,000` bytes) | Strict RFC-8259, locked `manifest_sha256`, clean `git_commit_sha`, SSOT-checked in CI |
| [docs/references.bib](../docs/references.bib) | Canonical BibTeX bibliography covering full `v1.3` benchmark citations (`100%` DOI coverage of [benchmark_target_catalog.md](../docs/background/benchmark_target_catalog.md)), theory, protocol, surveys, and active baselines | Full `v1.3` coverage (`0` duplicates, `0` pruned legacy PDB entries) | Single tracked bibliography validated in CI by `scripts/repo_hygiene_check.py` |
| `data/benchmarks/structures/.gitkeep`, `data/structures/alphafold/.gitkeep`, `outputs/.gitkeep` | Tracked directory placeholders preserving empty local hydration/output mounts | `3` `.gitkeep` files | Only tracked files allowed inside those gitignored directories |

### Locked `v1.3` Benchmark Manifest SHA-256 Digests (SSOT)

| Manifest | Entries | Locked `v1.3` SHA-256 |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 27 | `add3388f34844f185c9fa6379729e06625056acf7d54ece22c10d15841565b40` |
| `data/benchmarks/tier2_holdout.json` | 26 | `55bfc5cbf730409f6cd2d69ae7c91be3502d0dd8b127f1829d3bcfb0078220ce` |
| `data/benchmarks/tier3_challenge.json` | 7 | `2618bf1708e636e20d9e1de304677ee74d559e90d50b90ddd94927caeda6543d` |
| `data/benchmarks/aux_rigid_negatives.json` | 11 | `44579175aa2d9480d544bfe4987a15515eea5364575d8f0b757e6faf4a2a14e5` |
| `data/benchmarks/aux_kinase_allostery.json` | 18 | `82192441397d6f9bdc4d3ff1257f97cb60ac589947a9aca82d1f6f3b34467387` |

---

## 2. Gitignored External Binaries, Raw Runs & Local Artifacts (Never Committed)

| Path Pattern | Required Local Size | Contents | How to Reconstruct |
| :--- | :---: | :--- | :--- |
| `data/benchmarks/structures/*` *(except `.gitkeep`)* | **`161.45 MiB`** (`193` required `.cif` files) | RCSB mmCIF coordinate files for all `89` `v1.3` benchmark entries (apo + holo pairs, assembly-1 reconstructions, companion asymmetric-unit `.cif` files for offline loop auditing, and offline reference anchors `1S1M`, `2QLL`, `31GZ`) | `make fetch-structures` ([fetch_structures.py](../scripts/fetch_structures.py), **`210`** total required files) |
| `data/structures/*.cif` | `7.02 MiB` (`7` files) | Official challenge PDB mmCIFs (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) | `make fetch-structures` |
| `data/structures/alphafold/*` *(except `.gitkeep`)* | `18.04 MiB` (`10` files) | AlphaFold DB `v6` reference models & PAE JSONs (`5` UniProts × `2` files) for Tier 3 structural cross-checks | `make fetch-structures` |
| `outputs/` *(except `.gitkeep`)* | local | Raw per-solver `evalpipe 0.6.0` (`Protocol v3.5`) JSONs (`outputs/runs/<paradigm>/`), demo runs (`outputs/demo/`), and ground-truth-free exports (`outputs/exported_inputs/`) | Regenerated via `make demo-eval` or unified [run_benchmarks.py](../scripts/run_benchmarks.py) |
| `.tools/` | local | Isolated native Linux `uv` + `micromamba` environments (zero Docker required), external biophysical binaries & pretrained ML/DL checkpoints (`fpocket`, `ADFR`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `ESM2`, `ProtT5`, `UniSite`, `Seq2Pocket`, `Kalasanty`, `PUResNet`, `AF2BIND`, `DeepPocket`, `MEF-AlloSite`, `DeepAllo`) | Provisioned natively under `ALLOSTERY_TOOLS_DIR` (defaults to `.tools/`); executed inside clean `tempfile.TemporaryDirectory()` working dirs |
| `Challenge-Statement.pdf`, `.env`, `.venv/`, caches | local | Non-redistributable challenge PDF, local secrets, virtual environment, tool caches, and ephemeral download/cache directories | `make sync` restores `.venv/` |

---

## 3. Structure Hydration & Manifest Verification Commands

For full onboarding and CI commands see [README.md](../README.md) and [CONTRIBUTING.md](../CONTRIBUTING.md). To hydrate, audit, and maintain local structure data:

```bash
# Download all 210 required RCSB mmCIF and AlphaFold v6 structure files
make fetch-structures

# Verify all required v1.3 structure & AlphaFold files are present locally
make check-structures

# Preview or remove unreferenced legacy structure files under data/
uv run python scripts/fetch_structures.py --prune --dry-run
make prune-structures

# Verify cryptographic SHA-256 integrity of all 5 locked v1.3 benchmark manifests (5/5 OK)
make verify-manifests
```

> **Ground-Truth-Free Export & Manifest Freeze Policy:** `uv run evalpipe export-inputs` (with `--unseeded` and `--with-invariance-probes`) exports strictly ground-truth-free, stratum-free JSON bundles into gitignored `outputs/exported_inputs/` for external GPU, Colab, cloud QPU, or non-Python runs, scored locally via `evalpipe evaluate-predictions --require-invariance`. [build_manifests.py](../scripts/build_manifests.py) is preserved for provenance; never overwrite the 5 SHA-256 locked `v1.3` manifests in `data/benchmarks/`.

---

## 4. Scientific Literature Provenance (`docs/references.bib`)

Core domain theory, evaluation protocol methodology (`evalpipe 0.6.0` / `Protocol v3.5`), benchmark curation criteria (`v1.3`), the 25 Challenge seed references, cited Hybrid and Quantum survey works, active baselines, databases, and **100% of active `v1.3` structural target DOIs** (matching every DOI in [docs/background/benchmark_target_catalog.md](../docs/background/benchmark_target_catalog.md), with zero pruned legacy orphan PDB keys) are consolidated in **[docs/references.bib](../docs/references.bib)** and validated automatically in CI by [scripts/repo_hygiene_check.py](../scripts/repo_hygiene_check.py).
