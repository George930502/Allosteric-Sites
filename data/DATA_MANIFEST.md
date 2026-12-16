# Data Provenance, Manifest & Reproducibility Guide

> **Core Principle:** This Git repository (`v0.7.0`, `evalpipe 0.5.1` / Protocol `v3.4`, locked `v1.2` manifests) stays **lean** by tracking only deterministic JSON manifests, cryptographic SHA-256 digests, reference biochemistry & Tier 1 atlas outputs, compact benchmark summary JSONs (`<= 250 KB`), and the canonical BibTeX bibliography ([docs/references.bib](../docs/references.bib)). All large structure files (`.cif`, AlphaFold models), raw per-solver runs (`outputs/runs/`), and local external toolchains (`.tools/`) are **gitignored** and reconstructed deterministically via `make fetch-structures`.

---

## 1. Tracked Data Assets (Committed in Git)

| Path | Contents | Count / Scope | Verification / Role |
| :--- | :--- | :---: | :--- |
| [data/benchmarks/tier1_dev.json](benchmarks/tier1_dev.json) | Tier 1 Development benchmark manifest (`v1.2` zero-waiver curated; `100%` soluble `TM == 0`, WT ligand-free apo, peer-reviewed DOI, stoichiometry-matched `Assembly 1 <= 2,200 aa`, per-instance site split) | **`25`** (`16` preformed, `9` cryptic [`36.0%`]; `3` Cryo-EM; `14` oligomeric [`56.0%`], med `612.0 aa`) | Primary development set; SHA-256 locked |
| [data/benchmarks/tier2_holdout.json](benchmarks/tier2_holdout.json) | Tier 2 Sealed Confirmatory Holdout manifest (`v1.2` symmetric zero-waiver curated, single confirmatory test $\alpha = 0.05$; aggregate stats only) | **`25`** (`17` preformed, `8` cryptic [`32.0%`]; `3` Cryo-EM; `13` oligomeric [`52.0%`], med `549.0 aa`, `min_allo_res >= 6`) | Strictly one-shot confirmatory holdout; SHA-256 locked |
| [data/benchmarks/tier3_challenge.json](benchmarks/tier3_challenge.json) | Tier 3 Official Challenge Panel + Dual-Reporting Controls (preserved verbatim) | **`7`** (`4` official + `3` controls) | Zero-shot Challenge panel (`4OBE`, `1OPL`/`2G1T`, `5TBY`/`9I8P`, `1NKP`); SHA-256 locked |
| [data/benchmarks/aux_rigid_negatives.json](benchmarks/aux_rigid_negatives.json) | Size-Matched Auxiliary Rigid Non-Allosteric Specificity Panel (`v1.2`: max RMSD `0.4394 Å < 0.50 Å`, `seq_diffs == 0`, `n_pdbs >= 3`, UniProt SUBUNIT-consistent `Asm1`, `0` organic cosolvents, `TM == 0`, `0` ASD/distal BioLiP2 sites) | **`14`** (`2` monomers + `12` oligomers [`85.7%`]; med `776.0 aa`) | Inter-protein false-alarm calibration ONLY (`evalpipe specificity`, co-primary `size_residualized_sep_auroc`); SHA-256 locked |
| [data/benchmarks/manifest_hashes.json](benchmarks/manifest_hashes.json) | Cryptographic SHA-256 digests for all 4 `v1.2` tier manifests | **`4`** hashes | Verified by `make verify-manifests` (`4/4 OK`) |
| [data/benchmarks/leakage_audit.json](benchmarks/leakage_audit.json) | Exhaustive pairwise cross-tier sequence identity, TM-score & superfamily audit (holdout target IDs redacted) | **`1,773`** pairs | `0` violations, `0` superfamily overlaps (`max_seq_id = 0.2727 < 0.30`, `max_tm = 0.4199 < 0.50`) |
| [data/structures/biochemical_analysis.json](structures/biochemical_analysis.json) | Reference Tier `R1` heavy-atom contact & exact Kirchhoff thermostatistics analysis | `R1` reference set | Produced by [reference_biochemistry_r1.py](../scripts/reference_biochemistry_r1.py) |
| [data/structures/tier1_allostery_atlas.json](structures/tier1_allostery_atlas.json) | Zero-leakage `v1.2` `tier1_dev` (`n = 25`, `25/25` `R1`, `22/22` X-ray valid B-factors) 4-way comparative biophysical atlas | **`25`** dev targets | Produced by [profile_tier1_allostery.py](../scripts/profile_tier1_allostery.py) |
| [docs/references.bib](../docs/references.bib) | Canonical BibTeX bibliography covering all scientific docs, Challenge seeds, 42-paper Hybrid survey, all `50` active `v1.2` baselines & `v1.2` structural targets | **`237`** verified entries (`0` duplicates) | Single tracked bibliography for the entire repository |

### Locked `v1.2` Benchmark Manifest SHA-256 Digests

| Manifest | Entries | Locked SHA-256 |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 25 | `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c` |
| `data/benchmarks/tier2_holdout.json` | 25 | `5098f31175070ef08aa3a3adc59e6401557dee02df4acd6e06725d5fb0a1841a` |
| `data/benchmarks/tier3_challenge.json` | 7 | `2618bf1708e636e20d9e1de304677ee74d559e90d50b90ddd94927caeda6543d` |
| `data/benchmarks/aux_rigid_negatives.json` | 14 | `735dfc7975b3309a9c56b3ad9f3c5cf0ee29620e9d73a061b458ff2ed8d63306` |

### Transparent `v1.2` Frozen-Manifest Cosmetic Notes (`tier1_dev.json`)

Because `data/benchmarks/tier1_dev.json` is cryptographically SHA-256 locked and never modified retroactively, three harmless cosmetic metadata quirks observed during code audits are documented transparently here (zero impact on evaluation scores or ground-truth masks):

| Entry / Field | Observed Cosmetic Quirk | Runtime Impact |
| :--- | :--- | :--- |
| `1NB4_2DXS_JTP` (`orthosteric_residues`) | Lists the `15` orthosteric residue keys twice (`30` array items, `15` unique keys). | **Zero:** `evalpipe` deduplicates orthosteric keys via `set()` before masking or seeding. |
| `scope_note` (`10` retained `v1.1` entries) | Retains historical `"v1.1 Tier R1..."` provenance wording in the free-text `scope_note` field. | **Zero:** All `25/25` entries passed the full `v1.2` curation gate suite (`G-E1..G-E8` + `G-E1B..G-E5B`). |
| `1XTT_1VST_GTP` (`scope_note` / `notes`) | Contains a truncated IUPAC ligand string (`...oxol`) and pre-split descriptive note text (`sites=1`, `5.845 A`). | **Zero:** Active structured fields carry the verified `v1.2` `4`-site per-instance split (`pocket_rmsd_A = 2.009 Å`). |

---

## 2. Gitignored External Binaries, Raw Runs & Local Artifacts (Never Committed)

| Path Pattern | Required Local Size | Contents | How to Reconstruct |
| :--- | :---: | :--- | :--- |
| `data/benchmarks/structures/*.cif` | **`147.69 MB`** (`153` required files) | RCSB mmCIF coordinate files for all `71` `v1.2` benchmark entries (apo + holo pairs, assembly-1 reconstructions, companion asymmetric-unit `.cif` files for offline loop auditing, and offline reference anchors `1S1M`, `2QLL`, `31GZ`) | `make fetch-structures` (runs [fetch_structures.py](../scripts/fetch_structures.py), `170` total required files) |
| `data/structures/*.cif` | `~7 MB` (`7` files) | Official challenge PDB mmCIFs (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) | `make fetch-structures` |
| `data/structures/alphafold/*` | `~18 MB` (`10` files) | AlphaFold DB `v6` reference models & PAE JSONs (`5` UniProts × `2` files) for Tier 3 structural cross-checks | `make fetch-structures` |
| `outputs/` | local | Raw per-solver `evalpipe 0.5.1` (`Protocol v3.4`) JSONs (`outputs/runs/<paradigm>/`), demo runs (`outputs/demo/`), and ground-truth-free exports (`outputs/exported_inputs/`) | Regenerated via `make demo-eval` or unified [run_benchmarks.py](../scripts/run_benchmarks.py) |
| `.tools/` | local | Isolated local external biophysical binaries, conda/micromamba environments & ML/DL pretrained checkpoints (`fpocket`, `ProFlex`, `ADFR`, `P2Rank`, `PeSTo`, `GrASP`, `PocketMiner`, `ESM2`, `ProtT5`, `UniSite`, `Seq2Pocket`, `Kalasanty`, `PUResNet`, `AF2BIND`, `DeepPocket`, `MEF-AlloSite`, `DeepAllo`) | Installed locally per provenance in `experiments/benchmarks/*.md` |
| `Challenge-Statement.pdf`, `.env`, `.venv/`, caches | local | Non-redistributable challenge PDF, local secrets, virtual environment, tool caches, and ephemeral download/cache directories | `make sync` restores `.venv/` |

---

## 3. Exact Reproducibility Workflow

After cloning a fresh checkout of the repository:

```bash
# 1. Install pinned Python environment (Python >= 3.11 via uv.lock)
make sync

# 2. Download all 170 required RCSB mmCIF and AlphaFold structure files
make fetch-structures

# 3. Verify cryptographic SHA-256 integrity of all 4 locked v1.2 benchmark manifests
make verify-manifests

# 4. Run automated repository hygiene checks
make hygiene

# 5. Run fast sanity-control comparison demo on tier1_dev
make demo-eval

# 6. Run exact GitHub Actions CI checks (lint, manifests, hygiene, offline pytest)
make check-ci

# 7. Run full verification including structure-dependent tests
make check-all
```

> **Ground-Truth-Free Export & Manifest Freeze Policy:** `uv run evalpipe export-inputs` (and `--unseeded` for unconditioned solvers) exports strictly ground-truth-free JSON bundles (`CleanedStructure`, `graph_edges`, `sequence`, `residue_comps`, `cb_coords`, `ca_neighbors_10a`, `heavy_atoms`, `eps_matrix`, and **zero `allosteric_residues`**) into gitignored `outputs/exported_inputs/` for external GPU, Colab, cloud QPU, or non-Python runs, scored locally via `evalpipe evaluate-predictions --require-invariance`. [build_manifests.py](../scripts/build_manifests.py) is preserved for provenance; never overwrite the 4 SHA-256 locked `v1.2` manifests in `data/benchmarks/`.

---

## 4. Scientific Literature Provenance (`docs/references.bib`)

All domain theory, evaluation protocol methodology (`evalpipe 0.5.1` / `Protocol v3.4`), benchmark curation criteria (`v1.2`), the 25 Challenge seed references, the 42-paper Hybrid literature survey, all **`50` active `v1.2` baselines**, and all primary RCSB citations for `tier1_dev` and `aux_rigid_negatives` are consolidated in **[docs/references.bib](../docs/references.bib)** (**`237` verified BibTeX entries, `0` duplicates**, `100%` ASCII keys with verified DOI or arXiv eprint, validated in CI by `scripts/repo_hygiene_check.py`).
