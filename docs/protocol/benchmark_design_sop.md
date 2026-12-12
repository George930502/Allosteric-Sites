# Scientific-Neutral Benchmark Design SOP (`v1.0` Locked Suite)

> **Status:** Locked **`v1.0` 4-Tier Benchmark Suite** (`70` Entries: `25` `tier1_dev` + `24` `tier2_holdout` + `7` `tier3_challenge` + `14` `aux_rigid_negatives`; `4/4` SHA-256 Locked; `0 / 1,727` Cross-Tier Leakage; $N_{\text{eff}} = 49$ Primary Superfamily-Unique).  
> **Scope Boundary:** Zero-solver-peeking structural/hygiene QC specification ONLY. **ZERO solver runs, ZERO hyperparameter tuning, ZERO feature selection on `tier2_holdout` or `tier3_challenge`.**  
> **Provenance & References:**  
> - **Curated Literature Foundation:** [references.bib](../references.bib)  
> - **Protocol, Builder & Leakage Audit:** [evaluation_protocol.md](evaluation_protocol.md) · [target_structural_dossier.md](../background/target_structural_dossier.md) · [build_manifests.py](../../scripts/build_manifests.py) · [leakage_audit.json](../../data/benchmarks/leakage_audit.json) · [negative_results.md](../../experiments/negative_results.md) (`NR-000`, `NR-001`, `NR-005`)

---

## Executive Summary

The locked **`v1.0` 4-tier benchmark suite** (`70` entries, `4/4` SHA-256 locked in `data/benchmarks/`) was constructed via an exhaustive live **8-Gate Apo Benchmark Hourglass** (`scripts/build_manifests.py`) across all `547` small-molecule `ASD2023` UniProts plus `AlloBench` (UniProt+M-CSA seed catalog only; true apo fetched from RCSB), `CASBench`, `BioLiP2`, `LIGYSIS`, and live RCSB PDB metadata. Grounded in `16` live-verified structural-biology benchmarking papers (§5), `v1.0` eliminates every structural, statistical-power, and homology-leakage blind spot falsified during pre-`v1.0` audits (`NR-000`, `NR-001`, `NR-005`):

- **Zero Cross-Tier Homology Leakage (`0 / 1,727` pairs):** Global `max_seq_id = 0.2923 < 0.30`, length-ratio-guarded `max_tm_score = 0.4592 < 0.50`, AND **`0` PDB-chain CATH / Pfam / ECOD superfamily overlaps** across all four tiers.
- **100% Primary Superfamily Uniqueness ($N_{\text{eff}} = 49$):** Every one of the `49` primary targets (`25` `tier1_dev`, `24` `tier2_holdout`) represents a distinct homologous superfamily (`1` representative per superfamily), maximizing effective sample size and statistical power (`92.9%` pooled power at $d = 0.5$, `MDE = 0.408`).
- **Feasible Cryptic-Stratum Non-Parametric Testing on Both Tiers:** `tier1_dev` (`n_cryptic = 7`, two-sided Wilcoxon `min_p = 0.015625 < 0.05`) and `tier2_holdout` (`n_cryptic = 6`, `min_p = 0.031250 < 0.05`) both support non-parametric significance testing without needing underpowered intermediate splits.
- **Zero Apo Pocket Cosolvents & Zero Flanking Missing Loops:** `0%` non-water organic cosolvents or polyatomic salts within `<= 4.5 Å` (`G-E2`) and `0%` missing loops `>= 3` residues flanking within `<= 5.0 Å` (`G-E3`) across all `49` primary targets.
- **Real Cryo-EM, Intact Biological Assemblies, Multi-Site Annotations & Specificity Controls:** `11 / 49` (`22.4%`) real Cryo-EM `R1/R2` apo structures (`5` Dev, `6` Holdout), intact `Assembly 1 <= 2,000 aa`, explicit `synthetic_drug_like` (`40`) vs. `endogenous_metabolite` (`9`) modulator labels, `6/49` LIGYSIS-style `known_secondary_allosteric_residues`, all `7` Tier 3 Challenge entries retained verbatim, and `14` `aux_rigid_negatives` for inter-protein false-alarm calibration.

---

## 1. First-Principles Apo Benchmark Eligibility Criteria & 8-Gate SOP

### 1.1 Can Any Apo Structure Serve as an Allosteric Benchmark?

**No.** A raw ligand-free PDB entry is **not** automatically a valid apo allosteric benchmark input. Across the structural-biology benchmarking literature (`ASD2023`, `ASBench`, `CASBench`, `AlloBench`, `CryptoSite`, `CryptoBench`, `BioLiP2`, `PoseBusters`), an apo structure fails as a scientifically neutral benchmark whenever:

1. **Holo-Memory / Cosolvent Confounding:** The "apo" structure was crystallized with an endogenous modulator, lipid, or crystallization additive (`GOL`, `EDO`, `PEG`, `PG4`, `MPD`, `DMS`, `ACT`, `SO4`, `PO4`) that **already sculpted or propped open** the allosteric cavity. Stripping the HETATM from coordinates *after* crystallization does **not** erase the conformational imprint left on backbone and side-chain coordinates (`CryptoBench` 2024; `BioLiP2` 2023).
2. **Structural Truncation / Unresolved Pocket Topology:** Missing internal loops (`_pdbx_unobs_or_zero_occ_residues`) or stubbed side chains inside or adjacent (`<= 5.0 Å`) to the allosteric pocket distort both elastic-network/graph Laplacian connectivity and Tier `R1` atomistic chemical-interaction edges (`PoseBusters` 2024).
3. **Oligomeric Context Mismatch:** Modeling a single monomer chain of an obligate dimer/tetramer/hexamer destroys inter-subunit allosteric interfaces and alters collective normal modes (`Wu et al. 2021`).
4. **Unverified Allosteric Function or Orthosteric Ambiguity:** A non-catalytic PDB ligand is not automatically an allosteric modulator (`BioLiP2` 2023; `CASBench` 2019). Both the **orthosteric/active site** and the **experimentally verified distal allosteric site** must be explicitly mapped (`>= 6.0 Å` heavy-atom separation, `ASD2023`).
5. **Evolutionary / Remote-Homolog Leakage:** Global sequence identity `< 30%` and even global `TM-score < 0.50` fail to prevent remote-homolog domain leakage without PDB-chain-level CATH/ECOD/Pfam disjointness (`DockGen`, `PLINDER`, `PDBbind-CleanSplit`, `LP-PDBBind`).

### 1.2 Mandatory 8-Gate Apo Benchmark Establishment SOP

Every primary apo–holo pair in `v1.0` (and any future benchmark expansion) MUST pass all **8 mandatory gates** in sequence before manifest inclusion:

| Gate | Requirement | Quantitative Pass Criterion | Literature Grounding (Verified DOI) |
| :---: | :--- | :--- | :--- |
| **G-E1** | **Authoritative Allosteric Provenance** | Holo modulator & UniProt ID verified in `ASD2023` / `ASBench` / `CASBench` / `AlloBench` / peer-reviewed pharmacology; dual annotation of **orthosteric** AND **distal allosteric** residues (`min_heavy_dist >= 6.0 Å`), plus explicit `modulator_class` (`synthetic_drug_like` vs. `endogenous_metabolite`). | `ASD2023` (`10.1093/nar/gkad915`); `ASBench` (`10.1093/bioinformatics/btv169`); `CASBench` (`10.32607/20758251-2019-11-1-74-80`) |
| **G-E2** | **True Apo Pocket Cleanliness (Zero Cosolvent Propping)** | **ZERO** non-water HETATMs (neither drug-like ligands NOR organic cosolvents `GOL`/`EDO`/`PEG`/`PG4`/`MPD`/`DMS`/`ACT` NOR polyatomic ions `SO4`/`PO4`) within `<= 4.5 Å` heavy-atom distance of mapped allosteric residues in the **raw** apo mmCIF. Exception: Tier 3 official entries with explicit `holo_memory_caveat=True` paired with a verified empty-apo control. | `BioLiP2` (`10.1093/nar/gkad630`); `CryptoBench` (`10.1093/bioinformatics/btae745`); `PoseBusters` (`10.1039/d3sc04185a`) |
| **G-E3** | **Coordinate, Loop & Side-Chain Completeness** | `0` missing residues inside the mapped allosteric site; `0` internal missing loops (`>= 3` unobserved residues) flanking `<= 5.0 Å` of the allosteric pocket; `<= 1` stubbed side chain among allosteric residues; deterministic `altLoc` resolution (highest occupancy, `'A'` tie-break). | `PoseBusters` (`10.1039/d3sc04185a`); `ASBench` (`10.1093/bioinformatics/btv169`) |
| **G-E4** | **Resolution Tier & Experimental Quality** | X-ray `<= 2.8 Å` or Cryo-EM `<= 3.5 Å` (**Tier `R1`**, with `b_factor_valid=False, z_b=0.0` for Cryo-EM); intermediate **Tier `R2`** (`3.5 Å < res <= 5.0 Å`, Cβ/centroid, `b_factor_valid=False`); **Tier `R3`** (`> 5.0 Å` / Cα-only) excluded from primary tiers and permitted only as explicit legacy challenge controls (`5TBY`) with paired atomic controls. | `PoseBusters` (`10.1039/d3sc04185a`); `evalpipe.hygiene` (`0.3.0`) |
| **G-E5** | **Biological Assembly Fidelity** | Apo input chains MUST match the intact functional biological assembly (`RCSB Assembly 1 <= 2,000 aa`) containing all chains within `<= 8.0 Å` of either the orthosteric or allosteric site (mandatory for obligate dimers/oligomers). | `Wu et al. 2021` (`10.1016/j.patter.2021.100408`); `AlloBench` (`10.1021/acsomega.5c01263`) |
| **G-E6** | **Quantitative Conformational-Change Stratification** | Kabsch-aligned apo→holo allosteric pocket heavy-atom RMSD: `preformed` (`< 2.0 Å`) vs. `cryptic` (`>= 2.0 Å`), verified deterministically against raw mmCIF coordinates (`max |diff| <= 0.01 Å`). | `CryptoSite` (`10.1016/j.jmb.2016.01.029`); `CryptoBench` (`10.1093/bioinformatics/btae745`) |
| **G-E7** | **Multi-Scale Cross-Split De-Leaking** | Across all tiers: (1) global `seq_id < 30%`, (2) length-ratio-guarded multi-seed `TM-score < 0.50`, (3) **PDB-chain/domain-resolved** `CATH` (H-level) / `ECOD` (T-level) / `Pfam` disjointness (never whole-polyprotein UniProt artifacts), and (4) within-tier deduplication to **1 representative per homologous superfamily** ($N_{\text{eff}} = N$). | `DockGen` (`10.48550/arxiv.2402.18396`); `PLINDER` (`10.1101/2024.07.17.603955`); `PDBbind-CleanSplit` (`10.1038/s42256-025-01124-5`); `LP-PDBBind` (`10.1021/acs.jpcb.5c08598`) |
| **G-E8** | **Multi-Site Completeness, Power & Negative Calibration** | Cross-check PDB/ASD/LIGYSIS records for the same UniProt ID to annotate secondary allosteric sites (`known_secondary_allosteric_residues`); ensure two-sided Wilcoxon feasibility (`min_p < 0.05`) on BOTH preformed and cryptic strata in Dev and Holdout; pair with an auxiliary rigid non-allosteric negative panel (`aux_rigid_negatives`) strictly separated from primary PR-AUC/AUROC gates. | `LIGYSIS` (`10.1186/s13321-024-00923-z`); `AlloReverse` (`10.1093/nar/gkad279`); `PocketMiner` (`10.1038/s41467-023-36699-3`) |

---

## 2. Realized `v1.0` 4-Tier Suite Composition & Statistical Power Certification

Exhaustive 8-Gate screening confirmed that `49` superfamily-unique, cosolvent-free, loop-complete primary allosteric targets represent the realistic experimental ceiling across current public PDB/ASD/AlloBench/CASBench/BioLiP2 archives (documenting in `NR-005` why an earlier aspirational `N >= 150` target is biophysically infeasible without violating `G-E2`/`G-E3`/`G-E7`).

### 2.1 Locked `v1.0` Tier Composition & Purity Summary

| Tier Manifest | Total ($N$) | $N_{\text{eff}}$ | Preformed / Cryptic | Cryo-EM (`R1/R2`) | Modulator Class (`Drug` / `Metab.`) | Hygiene & Leakage Guarantee |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`tier1_dev.json`** | **25** | **25** | `18` / `7` | `5` | `20` / `5` | `0%` cosolvents `<= 4.5 Å`; `0%` flanking loops `<= 5.0 Å`; `0` cross-tier overlaps |
| **`tier2_holdout.json`** | **24** | **24** | `18` / `6` | `6` | `20` / `4` | Strictly **one-shot** sealed holdout; `0%` cosolvents; `0%` flanking loops; `0` cross-tier overlaps |
| **`tier3_challenge.json`** | **7** | — | `3` / `3` / `1` blind | `1` `R3` (`5TBY`) + `1` `R1` (`9GZ2` holo) | Challenge panel | All `4` official Challenge targets + `3` atomic/empty-apo paired controls (§3) |
| **`aux_rigid_negatives.json`** | **14** | **14** | `14` `rigid_negative` | `0` | N/A | `>= 20` PDBs, `< 0.50 Å` global Cα RMSD, `0` ASD/BioLiP2 distal ligands, `0` cross-tier overlaps |
| **Total `v1.0` Suite** | **70** | **49** *(primary)* | `36` / `13` *(primary)* | `11 / 49` (`22.4%`) | `40` / `9` *(primary)* | **`0 / 1,727` cross-tier pairs** (`max_seq_id = 0.2923`, `max_tm_score = 0.4592`, `0` CATH/Pfam/ECOD); `6/49` LIGYSIS multi-site |

### 2.2 Statistical Power Certification (`v1.0` Primary Tiers)

| Stratum / Split | $n$ ($N_{\text{eff}}$) | Two-Sided $\alpha$ | Min Wilcoxon Two-Sided $p$ | Wilcoxon Feasible? | MDE (Cohen's $d$ @ 80% Power) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tier1_dev` **cryptic** | `7` | `0.0500` | **`0.015625`** | **YES** | Descriptive + feasible exact test |
| `tier1_dev` **preformed** | `18` | `0.0500` | `< 0.0001` | **YES** | — |
| `tier1_dev` **all** | **`25`** | `0.0500` | `< 1e-6` | **YES** | **`0.584`** |
| `tier2_holdout` **cryptic** | `6` | `0.0500` | **`0.031250`** | **YES** | Descriptive + feasible exact test |
| `tier2_holdout` **preformed** | `18` | `0.0500` | `< 0.0001` | **YES** | — |
| `tier2_holdout` **all** | **`24`** | `0.0500` | `< 1e-6` | **YES** | **`0.597`** |
| **Pooled primary (`Dev + Holdout`)** | **`49`** (`13` cryptic) | `0.0500` | `< 1e-6` (`0.000244` cry) | **YES** | **`0.408`** (`92.9%` power at $d=0.5$) |

### 2.3 Negative Control Protein Policy (`aux_rigid_negatives`)
- **Why Separate From Primary PR-AUC Gates:** Absence of a known PDB allosteric ligand is an open-world assumption rather than proof of biological non-allostery; mixing negative proteins into intra-protein `PR-AUC`/`AUROC` gates would confound localization metrics.
- **Role in `v1.0`:** `aux_rigid_negatives.json` (`n = 14` ultra-rigid monomeric proteins with `>= 20` PDBs, `< 0.50 Å` global RMSD, and `0` ASD/BioLiP2 distal ligands) serves exclusively as an **auxiliary inter-protein specificity and false-alarm calibration panel** (`experiments/results/rigid_negatives_calibration.json`), complementing intra-protein Control 2A surface-patch nulls.

---

## 3. Official 4-Target Retention & Dual-Reporting Control Comparison Matrix

**Policy Mandate:** **ALL FOUR official Challenge Statement targets (`KRAS G12C`, `BCR-ABL1`, `Cardiac Myosin`, `c-Myc / Max`) are strictly RETAINED in `tier3_challenge.json` (`7` total entries: `4` official + `3` scientific controls).** We never discard or silently substitute an official Challenge target; instead, every official target with an inherent structural caveat (`holo_memory`, low-resolution `R3` EM homology, or covalent/orthosteric overlap) is **dual-reported** alongside its paired atomic/empty-apo scientific control:

| Official Challenge Target | Official Entry (`is_control=False`) | Structural Caveat Identified by Audit | Paired Scientific Control (`is_control=True`) | Dual-Reporting Rule (Mandatory in All Reports) | Retained? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. KRAS G12C** (Oncology) | `KRAS_G12C_official`: `4OBE` (`B`, `1.24 Å`, `R1`) → `6OIM` (`MOV`, cryptic `3.672 Å`) | `4OBE` contains `GDP`/`MG` (`2.786 Å`) overlapping 4 covalent-anchor residues of the 21-aa full Sotorasib pocket (WT `GLY12` vs `CYS12`). | *(Dual ground-truth mask inside `KRAS_G12C_official`)*: **14-aa strictly distal Switch-II core** (`0` GDP overlap) alongside 21-aa full pocket. | Always report **both** 21-aa full Sotorasib pocket AND 14-aa strictly distal Switch-II core (`allosteric_residues_distal`). | **YES (Retained)** |
| **2. BCR-ABL1** (Oncology) | `BCR_ABL1_official`: `1OPL` (`A`, `3.42 Å`, `R1`, 451 aa SH3–SH2–Kinase) → `5MO4` (`AY7`, preformed `0.585 Å`) | **`holo_memory_caveat=True`**: raw `1OPL` contains endogenous myristate (`MYR` at `3.290 Å` contacting `16/20 = 80.0%` of pocket; kinked αI-helix `108.52°`) + low X-ray resolution (`3.42 Å`). | (i) `BCR_ABL1_control_empty_apo`: **`2G1T`** (`D`, `1.80 Å`, `R1`, truly myristoyl-empty, extended αI `25.62°`, cryptic `2.593 Å`); (ii) `BCR_ABL1_control_kinase_only`: `1OPL` (`242–513`, 272 aa domain ablation). | Report `1OPL` official alongside `2G1T` empty-apo control (isolating true cryptic discovery from holo memory) and `1OPL` kinase-only ablation (isolating SH3–SH2 regulatory domain coupling). | **YES (Retained)** |
| **3. Cardiac Myosin** (Cardiology) | `MYH7_official_5TBY`: `5TBY` (`A:1–780`, `20.0 Å`, **`R3` Cα-only**, 775 aa) → `6C1H` (`3.90 Å`, `R2`, Myosin-Ib, no Mavacamten) | `5TBY` is a 20.0 Å EM-fitted homology model (`heavy_atom_edge_count=0`, `b_factor_valid=False`); `6C1H` is a different isoform (`Q05096`) lacking Mavacamten. | `MYH7_control_atomic_9I8P`: **`9I8P`** (`A`, `2.601 Å` X-ray `R1`, human `P12883`, 704 aa) → **`9GZ2`** (`2.90 Å` Cryo-EM **`R1`**, `b_factor_valid=False`, `z_b=0.0`, `12` exact `XB2` Mavacamten contacts, preformed `1.812 Å`). | Report `5TBY` strictly under Tier `R3` Cα-only rules (verifying large-protein scalability) AND pair with `9I8P -> 9GZ2` for exact atomic-resolution human Mavacamten validation. | **YES (Retained)** |
| **4. c-Myc / Max** (Oncology, Blind) | `MYC_MAX_blind_1NKP`: `1NKP` (`A+B`, `1.80 Å`, `R1`, 171 aa heterodimer, DNA stripped, 29-aa pre-strip seed) | Blind discovery target (`stratum="blind"`, no holo small-molecule ground truth); RCSB Assembly 1 is a 4-chain heterotetramer (two dimers on DNA). | *(Prospective blind-discovery protocol)*: evaluated via Control 2A surface-decoy specificity, null-model falsification (`N1–N4`), and literature cross-check of known Myc–Max dimerization interface inhibitors. | Retain as primary blind discovery showcase on `1NKP` (`A+B`) with locked 29-aa DNA-contact seed and auto-geodesic hotspot mapping. | **YES (Retained)** |

---

## 4. Manifest Freeze Governance & Reproducibility

1. **Cryptographic Lock:** All four `v1.0` manifests (`tier1_dev.json`, `tier2_holdout.json`, `tier3_challenge.json`, `aux_rigid_negatives.json`) are SHA-256 locked in [manifest_hashes.json](../../data/benchmarks/manifest_hashes.json) and verified on every CI run via `uv run evalpipe verify-manifests` (`4/4 OK`). Exact digests and structure fetch commands are recorded in [data/DATA_MANIFEST.md](../../data/DATA_MANIFEST.md).
2. **Reproducible Construction:** The deterministic 8-Gate hourglass builder is maintained in [scripts/build_manifests.py](../../scripts/build_manifests.py) (`uv run python scripts/build_manifests.py --help`). Never overwrite locked `data/benchmarks/*.json` in solver PRs.
3. **Holdout Anti-Peeking Policy:** Develop, tune, and ablate strictly on `tier1_dev` (`n = 25`) and calibrate false-alarm thresholds on `aux_rigid_negatives` (`n = 14`). `tier2_holdout` (`n = 24`) is strictly **one-shot** (`--confirm-one-shot-holdout`) and `tier3_challenge` (`n = 7`) requires `--unlock-tier3`. Historical pre-`v1.0` falsifications and the full Wave 1–2 upgrade rationale are permanently preserved in [experiments/negative_results.md](../../experiments/negative_results.md) (`NR-000`–`NR-005`).

---

## 5. Verified Literature Provenance (`16 / 16` Live-Verified DOIs)

All methodological criteria in this SOP are grounded in `16` live-verified primary papers cataloged in [references.bib](../references.bib):

1. He et al. (2023), *Nucleic Acids Research* — **ASD2023**: [doi:10.1093/nar/gkad915](https://doi.org/10.1093/nar/gkad915)
2. Huang et al. (2015), *Bioinformatics* — **ASBench**: [doi:10.1093/bioinformatics/btv169](https://doi.org/10.1093/bioinformatics/btv169)
3. Zlobin et al. (2019), *Acta Naturae* — **CASBench**: [doi:10.32607/20758251-2019-11-1-74-80](https://doi.org/10.32607/20758251-2019-11-1-74-80)
4. Maity & Qiao (2025), *ACS Omega* — **AlloBench**: [doi:10.1021/acsomega.5c01263](https://doi.org/10.1021/acsomega.5c01263)
5. Škrhák et al. (2024), *Bioinformatics* — **CryptoBench**: [doi:10.1093/bioinformatics/btae745](https://doi.org/10.1093/bioinformatics/btae745)
6. Meller et al. (2023), *Nature Communications* — **PocketMiner**: [doi:10.1038/s41467-023-36699-3](https://doi.org/10.1038/s41467-023-36699-3)
7. Cimermančič et al. (2016), *Journal of Molecular Biology* — **CryptoSite**: [doi:10.1016/j.jmb.2016.01.029](https://doi.org/10.1016/j.jmb.2016.01.029)
8. Wu et al. (2021), *Patterns* — **Allosteric Benchmarking Critique**: [doi:10.1016/j.patter.2021.100408](https://doi.org/10.1016/j.patter.2021.100408)
9. Zha et al. (2023), *Nucleic Acids Research* — **AlloReverse**: [doi:10.1093/nar/gkad279](https://doi.org/10.1093/nar/gkad279)
10. Graber et al. (2025), *Nature Machine Intelligence* — **PDBbind-CleanSplit**: [doi:10.1038/s42256-025-01124-5](https://doi.org/10.1038/s42256-025-01124-5)
11. Li et al. (2026), *J. Phys. Chem. B* — **LP-PDBBind**: [doi:10.1021/acs.jpcb.5c08598](https://doi.org/10.1021/acs.jpcb.5c08598)
12. Corso et al. (2024), *ICLR* — **DockGen**: [doi:10.48550/arxiv.2402.18396](https://doi.org/10.48550/arxiv.2402.18396)
13. Durairaj et al. (2024), *bioRxiv / NeurIPS* — **PLINDER**: [doi:10.1101/2024.07.17.603955](https://doi.org/10.1101/2024.07.17.603955)
14. Utgés & Barton (2024), *Journal of Cheminformatics* — **LIGYSIS**: [doi:10.1186/s13321-024-00923-z](https://doi.org/10.1186/s13321-024-00923-z)
15. Buttenschoen et al. (2024), *Chemical Science* — **PoseBusters**: [doi:10.1039/d3sc04185a](https://doi.org/10.1039/d3sc04185a)
16. Zhang et al. (2023), *Nucleic Acids Research* — **BioLiP2**: [doi:10.1093/nar/gkad630](https://doi.org/10.1093/nar/gkad630)
