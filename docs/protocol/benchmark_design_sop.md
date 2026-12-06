# Scientific-Neutral Benchmark Design SOP & 49-Target Blind-Spot Audit

> **Status:** Living Benchmark Design SOP — **Frozen `49`-Target Suite (`42` primary + `7` Tier 3) with Native `evalpipe` Covariate Guardrails & Holdout Anti-Peeking Locks**  
> **Scope Boundary:** Structural/hygiene QC metadata audit ONLY across `tier1_dev` (`n=19`), `tier2a_checkpoint` (`n=11`), `tier2b_holdout` (`n=12`), and `tier3_challenge` (`n=7`). **ZERO solver runs, ZERO hyperparameter tuning, ZERO feature selection on Tier 2A/2B/3.**  
> **Provenance & References:**  
> - **Curated Literature Config & Corpus (`16` Live-Verified Papers inside our `129`-paper corpus):** [litpipe_benchmark_design.yaml](../../configs/litpipe_benchmark_design.yaml) · [curated_literature_dataset.json](../../curation_outputs/curated_literature_dataset.json)  
> - **Frozen Baseline & Protocol References:** [evaluation_protocol.md](evaluation_protocol.md) · [target_structural_dossier.md](../background/target_structural_dossier.md) · [leakage_audit.json](../../data/benchmarks/leakage_audit.json)

---

## Executive Summary

Stage 0 Gate `G0` (`v0.2.1`) successfully eliminated biological contamination (`42/42` `VERIFIED_ALLOSTERIC`), global sequence/fold cross-tier leakage (`0/863` pairs at `seq_id >= 30%` or `TM >= 0.50`), and Kabsch stratum-RMSD mismatches (`0/42`). However, a deeper **first-principles benchmark-hygiene audit** grounded in `16` live-verified structural-biology benchmarking papers (`ASD2023`, `ASBench`, `CASBench`, `AlloBench`, `CryptoBench`, `PocketMiner`, `CryptoSite`, `AlloReverse`, `LIGYSIS`, `BioLiP2`, `PoseBusters`, `PDBbind-CleanSplit`, `LP-PDBBind`, `DockGen`, `PLINDER`, and Wu et al. 2021) reveals **five omitted blind spots** in the locked `v0.2.1` `49`-target suite:

| Blind Spot ID | Omitted Dimension | Quantitative Finding (`v0.2.1`, `N = 49`) | Severity | Immediate Action (`Stages 1–5`) |
| :---: | :--- | :--- | :---: | :--- |
| **BS-4A** | **Cryptic-Stratum Statistical Power** | Per-tier cryptic strata (`n=5` Dev, `n=4` 2A, `n=4` 2B) have **two-sided Wilcoxon `min_p = 0.0625 / 0.125 > alpha`** (mathematically impossible to reach significance); paired $t$-test power at $d=0.8$ is `2.7%` (2A) / `19.9%` (2B) / `28.1%` (Dev). | **CRITICAL** | Report per-tier cryptic effect sizes + CIs; reserve non-parametric inferential tests for pooled cryptic (`n=13`) or Stage 6 (`n>=20`/tier). |
| **BS-2** | **Apo Pocket Cosolvent / Additive Occupancy (`<= 4.5 Å`)** | **`11 / 42` (`26.2%`)** primary (`14/49` incl. 3 mitigated Tier 3 entries) have raw apo HETATMs `<= 4.5 Å` of the pocket, decomposing into **`5/42` (`11.9%`) inorganic ions** (`3` `CL-`, `2` `SO4`) vs. **`6/42` (`14.3%`) organic cosolvents** (`4/42 = 9.5%` at `>= 25%` pocket coverage: `4E43` `ACT` `87.5%`, `6FWB` `PG4` `64.3%`, `3QWP` `GOL` `27.3%`, `5C90` `MPD` `26.8%`). Cryptic `5C90` (`MPD`, `3.958 Å`) and `7A6S` (`EDO`, `3.926 Å`) still undergo major apo→holo opening (partially contacted, not locked false-open). | **HIGH** | Flag the `4/42` high-coverage organic cosolvent entries via native `v0.3.0` `has_organic_cosolvent_in_pocket` covariate in sensitivity ablations; enforce hard `<= 4.5 Å` organic-cosolvent exclusion in Stage 6. |
| **BS-4B** | **Oligomeric Assembly Truncation & Zero `R2` Cryo-EM Coverage** | **`27 / 49` (`55.1%`)** entries model fewer chains than RCSB Biological Assembly 1 (`13/19` Dev, `8/11` 2A, `3/12` 2B, `3/7` Tier 3); **`48/49`** are Tier `R1`, **`0/49`** are Tier `R2` Cryo-EM, **`1/49`** is Tier `R3`; `0` EC 5/6/7 enzymes. | **HIGH** | Keep `v0.2.1` frozen for Stages 1–5 comparability; report assembly-truncation covariate; add `R2` Cryo-EM & full BIOMT assemblies in Stage 6. |
| **BS-5** | **Unannotated Secondary Allosteric Site Risk** | **`20 / 42` (`47.6%`)** primary UniProt IDs have `>= 20` PDB structures (up to `3,398` for `P0DTD1`, `441` for `P18031`, `101` for `P26663`, `95` for `P10275`), creating open-world false-negative label noise when a predictor recovers a real secondary allosteric site. | **MEDIUM** | Log top-ranked "false positive" pockets against UniProt/ASD multi-site records in Stage 1–5 error analyses; adopt LIGYSIS-style multi-holo aggregation in Stage 6. |
| **BS-3** | **Cross-Tier Superfamily & Local Pocket Similarity** | **`0`** shared Pfam domains and **`0`** shared EC numbers across tiers, but **`18`** cross-tier CATH/SUPFAM pairs (**`6` genuine remote-homolog pairs** incl. Rossmann `3.40.50.720` & ACT regulatory domain `3.30.70.260`; `12` viral polyprotein UniProt-mapping artifacts), **`23`** within-tier superfamily pairs (reducing $N_{\text{eff}}$), and **`8`** high local pocket-composition pairs (`aa_cos >= 0.72`). | **MEDIUM** | Do not break `v0.2.1` freeze; mandate PDB-chain-resolved CATH/ECOD + local pocket de-leaking in Stage 6. |
| **BS-1** | **Apo Missing Loops & Stubbed Side Chains (`<= 5.0 Å`)** | **`0 / 49`** missing allosteric residues, **`3 / 49`** targets (all FBPase in `tier1_dev`: `2FBP`, `5ET5`, `5LDZ`) have `4–13`-aa missing loops directly flanking the allosteric pocket (`min_dist = 0.0–5.18 Å`), and **`1 / 49`** (`tier2b: 6S2V`) has `4` stubbed charged allosteric side chains (`LYS`/`GLU`/`ASP`). | **MEDIUM** | Flag loop-adjacent & stubbed-sidechain targets via native `v0.3.0` `chain_breaks` covariates; enforce loop-completeness & side-chain completeness gates in Stage 6. |

**Bottom-Line Verdict:** **Keep the `49`-target manifests (`data/benchmarks/*.json`) cryptographically frozen (`4/4` SHA-256 locked) through Stages 1–5** while enforcing all preprocessing covariate flags (`assembly_truncated`, `stripped_metal_or_cofactor`, `has_organic_cosolvent_in_pocket`, `chain_breaks`, `4-FBPase` cluster) and holdout anti-peeking locks natively in `evalpipe` ([evaluation_protocol.md](evaluation_protocol.md)); retain **all 4 official Challenge targets alongside their paired controls**; and execute the **Stage 6 Generalizability Expansion Protocol** (`N >= 150`, `n_cryptic >= 20`/tier) for publication-grade external validity.

---

## 1. First-Principles Apo Benchmark Eligibility Criteria & Establishment SOP

### 1.1 Can Any Apo Structure Serve as an Allosteric Benchmark?

**No.** A raw ligand-free PDB entry is **not** automatically a valid apo allosteric benchmark input. Across the structural-biology benchmarking literature (`ASD2023` [doi:10.1093/nar/gkad915](https://doi.org/10.1093/nar/gkad915), `ASBench` [doi:10.1093/bioinformatics/btv169](https://doi.org/10.1093/bioinformatics/btv169), `CASBench` [doi:10.32607/20758251-2019-11-1-74-80](https://doi.org/10.32607/20758251-2019-11-1-74-80), `AlloBench` [doi:10.1021/acsomega.5c01263](https://doi.org/10.1021/acsomega.5c01263), `CryptoSite` [doi:10.1016/j.jmb.2016.01.029](https://doi.org/10.1016/j.jmb.2016.01.029), `CryptoBench` [doi:10.1093/bioinformatics/btae745](https://doi.org/10.1093/bioinformatics/btae745), `BioLiP2` [doi:10.1093/nar/gkad630](https://doi.org/10.1093/nar/gkad630), `PoseBusters` [doi:10.1039/d3sc04185a](https://doi.org/10.1039/d3sc04185a)), an apo structure fails as a scientifically neutral benchmark whenever:

1. **Holo-Memory Confounding:** The "apo" structure was crystallized with an endogenous modulator, lipid, or buffer molecule that **already sculpted or propped open** the allosteric cavity (e.g., `1OPL` crystallized with myristate `MYR`, or `4E43`/`6FWB` crystallized with `ACT`/`PG4` occupying `64–88%` of the pocket). Stripping the HETATM from the coordinate file *after* crystallization does **not** erase the conformational imprint left on backbone and side-chain coordinates (`CryptoBench` 2024; `BioLiP2` 2023).
2. **Structural Truncation / Unresolved Pocket Topology:** Missing internal loops (`_pdbx_unobs_or_zero_occ_residues`) or stubbed side chains inside or adjacent (`<= 5.0 Å`) to the allosteric pocket distort both elastic-network/graph Laplacian connectivity and Tier `R1` atomistic chemical-interaction edges (`PoseBusters` 2024).
3. **Oligomeric Context Mismatch:** Modeling a single monomer chain of an obligate dimer/tetramer/hexamer destroys inter-subunit allosteric interfaces and alters collective normal modes (`Wu et al. 2021`, *Patterns* [doi:10.1016/j.patter.2021.100408](https://doi.org/10.1016/j.patter.2021.100408)).
4. **Unverified Allosteric Function or Orthosteric Ambiguity:** A non-catalytic PDB ligand is not automatically an allosteric modulator (`BioLiP2` 2023; `CASBench` 2019). Both the **orthosteric/active site** and the **experimentally verified distal allosteric site** must be explicitly mapped (`>= 6.0 Å` heavy-atom separation, `ASD2023`).
5. **Evolutionary / Local-Pocket Leakage:** Global sequence identity `< 30%` and even global `TM-score < 0.50` fail to prevent remote-homolog domain leakage (`DockGen` [doi:10.48550/arxiv.2402.18396](https://doi.org/10.48550/arxiv.2402.18396); `PLINDER` [doi:10.1101/2024.07.17.603955](https://doi.org/10.1101/2024.07.17.603955); `PDBbind-CleanSplit` [doi:10.1038/s42256-025-01124-5](https://doi.org/10.1038/s42256-025-01124-5); `LP-PDBBind` [doi:10.1021/acs.jpcb.5c08598](https://doi.org/10.1021/acs.jpcb.5c08598)).

### 1.2 Mandatory 8-Gate Apo Benchmark Establishment SOP

Every candidate apo–holo pair proposed for future benchmark expansion (Stage 6 `v1.0` suite) MUST pass all **8 mandatory gates** in sequence before manifest inclusion:

| Gate | Requirement | Quantitative Pass Criterion | Literature Grounding (Verified DOI) |
| :---: | :--- | :--- | :--- |
| **G-E1** | **Authoritative Allosteric Provenance** | Holo modulator & UniProt ID verified in `ASD` / `ASBench` / `CASBench` / peer-reviewed pharmacology; dual annotation of **orthosteric** AND **distal allosteric** residues (`min_heavy_dist >= 6.0 Å`). | `ASD2023` (`10.1093/nar/gkad915`); `ASBench` (`10.1093/bioinformatics/btv169`); `CASBench` (`10.32607/20758251-2019-11-1-74-80`) |
| **G-E2** | **True Apo Pocket Cleanliness (Zero Cosolvent Propping)** | **ZERO** non-water HETATMs (neither drug-like ligands NOR organic cosolvents `GOL`/`EDO`/`PEG`/`PG4`/`MPD`/`DMS`/`ACT` NOR polyatomic ions `SO4`/`PO4`) within `<= 4.5 Å` heavy-atom distance of mapped allosteric residues in the **raw** apo mmCIF. Exception: explicit `holo_memory_caveat=True` paired with a verified empty-apo control. | `BioLiP2` (`10.1093/nar/gkad630`); `CryptoBench` (`10.1093/bioinformatics/btae745`); `PoseBusters` (`10.1039/d3sc04185a`) |
| **G-E3** | **Coordinate, Loop & Side-Chain Completeness** | `0` missing residues inside the mapped allosteric site; `0` internal missing loops (`>= 3` unobserved residues) flanking `<= 5.0 Å` of the allosteric pocket; `<= 1` stubbed side chain among allosteric residues; deterministic `altLoc` resolution (highest occupancy, `'A'` tie-break). | `PoseBusters` (`10.1039/d3sc04185a`); `ASBench` (`10.1093/bioinformatics/btv169`) |
| **G-E4** | **Resolution Tier & Experimental Quality** | X-ray `<= 2.5 Å` or Cryo-EM `<= 3.5 Å` (**Tier `R1`**, with `b_factor_valid=False, z_b=0.0` for Cryo-EM); intermediate **Tier `R2`** (`3.5 Å < res <= 5.0 Å`, Cβ/centroid, `b_factor_valid=False`); **Tier `R3`** (`> 5.0 Å` / Cα-only) excluded from primary training/holdout tiers and permitted only as explicit legacy challenge controls with paired atomic controls. | `PoseBusters` (`10.1039/d3sc04185a`); `evalpipe.hygiene` (`v0.3.0`) |
| **G-E5** | **Biological Assembly Fidelity** | Apo input chains MUST match the **minimum complete functional biological assembly** (`RCSB Assembly 1`) containing all chains within `<= 8.0 Å` of either the orthosteric or allosteric site (mandatory for obligate dimers/oligomers; any higher-order truncation explicitly tagged). | `Wu et al. 2021` (`10.1016/j.patter.2021.100408`); `AlloBench` (`10.1021/acsomega.5c01263`) |
| **G-E6** | **Quantitative Conformational-Change Stratification** | Kabsch-aligned apo→holo allosteric pocket heavy-atom RMSD (plus optional SASA/volume shift): `preformed` (`< 2.0 Å`) vs. `cryptic` (`>= 2.0 Å`), verified deterministically against raw mmCIF coordinates (`max |diff| <= 0.01 Å`). | `CryptoSite` (`10.1016/j.jmb.2016.01.029`); `CryptoBench` (`10.1093/bioinformatics/btae745`) |
| **G-E7** | **Multi-Scale Cross-Split De-Leaking** | Across dev / checkpoint / holdout tiers: (1) global `seq_id < 30%`, (2) global multi-seed `TM-score < 0.50`, (3) **PDB-chain/domain-resolved** `CATH` (H-level) / `ECOD` (T-level) / `Pfam` disjointness for the allosteric-bearing domain, and (4) within-tier deduplication to 1 representative per homologous superfamily to preserve $N_{\text{eff}}$. | `DockGen` (`10.48550/arxiv.2402.18396`); `PLINDER` (`10.1101/2024.07.17.603955`); `PDBbind-CleanSplit` (`10.1038/s42256-025-01124-5`); `LP-PDBBind` (`10.1021/acs.jpcb.5c08598`) |
| **G-E8** | **Multi-Site Completeness & Statistical Power Gate** | Cross-check all PDB/ASD complexes for the same UniProt ID (`LIGYSIS`-style aggregation) to annotate secondary allosteric sites as `known_secondary_allosteric` (preventing false-negative penalization); enforce minimum stratum size `n >= 20` per holdout stratum for $\ge 80\%$ power at $d \approx 0.66$. | `LIGYSIS` (`10.1186/s13321-024-00923-z`); `AlloReverse` (`10.1093/nar/gkad279`); `PocketMiner` (`10.1038/s41467-023-36699-3`) |

---

## 2. Official 4-Target Retention & Dual-Reporting Control Comparison Matrix

**Policy Mandate:** **ALL FOUR official Challenge Statement targets (`KRAS G12C`, `BCR-ABL1`, `Cardiac Myosin`, `c-Myc / Max`) are strictly RETAINED in `tier3_challenge.json` (`7` total entries: `4` official + `3` scientific controls).** We never discard or silently substitute an official Challenge target; instead, every official target with an inherent structural caveat (`holo_memory`, low-resolution `R3` EM homology, or covalent/orthosteric overlap) is **dual-reported** alongside its paired `v0.2.1` atomic/empty-apo scientific control:

| Official Challenge Target | Official `v0.2.1` Entry (`is_control=False`) | Structural Caveat Identified by Audit | Paired Scientific Control (`is_control=True`) | Dual-Reporting Rule (Mandatory in All Stage 1–6B Reports) | Retained? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. KRAS G12C** (Oncology) | `KRAS_G12C_official`: `4OBE` (`B`, `1.24 Å`, `R1`) → `6OIM` (`MOV`, cryptic `3.672 Å`) | `4OBE` contains `GDP`/`MG` (`2.786 Å`) overlapping 4 covalent-anchor residues of the 21-aa full Sotorasib pocket (WT `GLY12` vs `CYS12`). | *(Dual ground-truth mask inside `KRAS_G12C_official`)*: **14-aa strictly distal Switch-II core** (`0` GDP overlap) alongside 21-aa full pocket. | Always report **both** 21-aa full Sotorasib pocket AND 14-aa strictly distal Switch-II core (`allosteric_residues_distal`). | **YES (Retained)** |
| **2. BCR-ABL1** (Oncology) | `BCR_ABL1_official`: `1OPL` (`A`, `3.42 Å`, `R1`, 451 aa SH3–SH2–Kinase) → `5MO4` (`AY7`, preformed `0.585 Å`) | **`holo_memory_caveat=True`**: raw `1OPL` contains endogenous myristate (`MYR` at `3.290 Å` contacting `16/20 = 80.0%` of pocket; kinked αI-helix `108.52°`) + low X-ray resolution (`3.42 Å`). | (i) `BCR_ABL1_control_empty_apo`: **`2G1T`** (`D`, `1.80 Å`, `R1`, truly myristoyl-empty, extended αI `25.62°`, cryptic `2.593 Å`); (ii) `BCR_ABL1_control_kinase_only`: `1OPL` (`242–513`, 272 aa domain ablation). | Report `1OPL` official alongside `2G1T` empty-apo control (isolating true cryptic discovery from holo memory) and `1OPL` kinase-only ablation (isolating SH3–SH2 regulatory domain coupling). | **YES (Retained)** |
| **3. Cardiac Myosin** (Cardiology) | `MYH7_official_5TBY`: `5TBY` (`A:1–780`, `20.0 Å`, **`R3` Cα-only**, 775 aa) → `6C1H` (`3.90 Å`, `R2`, Myosin-Ib, no Mavacamten) | `5TBY` is a 20.0 Å EM-fitted homology model (`heavy_atom_edge_count=0`, `b_factor_valid=False`); `6C1H` is a different isoform (`Q05096`) lacking Mavacamten. | `MYH7_control_atomic_9I8P`: **`9I8P`** (`A`, `2.601 Å` X-ray `R1`, human `P12883`, 704 aa) → **`9GZ2`** (`2.90 Å` Cryo-EM **`R1`**, `b_factor_valid=False`, `z_b=0.0`, `12` exact `XB2` Mavacamten contacts, preformed `1.812 Å`). | Report `5TBY` strictly under Tier `R3` Cα-only rules (verifying large-protein scalability) AND pair with `9I8P -> 9GZ2` for exact atomic-resolution human Mavacamten validation. | **YES (Retained)** |
| **4. c-Myc / Max** (Oncology, Blind) | `MYC_MAX_blind_1NKP`: `1NKP` (`A+B`, `1.80 Å`, `R1`, 171 aa heterodimer, DNA stripped, 29-aa pre-strip seed) | Blind discovery target (`stratum="blind"`, no holo small-molecule ground truth); RCSB Assembly 1 is a 4-chain heterotetramer (two dimers on DNA). | *(Prospective blind-discovery protocol)*: evaluated via Control 2A surface-decoy specificity, null-model falsification (`N1–N5`), and literature cross-check of known Myc–Max dimerization interface inhibitors. | Retain as primary blind discovery showcase on `1NKP` (`A+B`) with locked 29-aa DNA-contact seed and auto-geodesic hotspot mapping. | **YES (Retained)** |

---

## 3. Quantitative Blind-Spot Audit of the Locked Suite (`42 + 7 = 49` Entries)

All numbers below were computed deterministically across all `49` raw `.cif` files plus live UniProtKB and RCSB PDB REST APIs (`49/49` structures parsed; `0` solver runs) and are now emitted natively as structured covariates by `evalpipe.hygiene` (`v0.3.0`).

### 3.1 Blind Spot 1: Apo Missing Loops, Chain Breaks & Stubbed Side Chains (`MEDIUM`)

- **Missing allosteric residues (`0 / 49`):** Stage 0 manifest mapping cleanly ensured zero allosteric residues are completely absent from apo coordinates.
- **Internal missing loops adjacent (`<= 5.0 Å` or sequence-adjacent) to the allosteric site (`3 / 49 = 6.1%`, all in `tier1_dev`):**

| Tier | Target ID | Stratum | Apo PDB | Missing Loop Span (Chain) | Missing Length | Min Dist to Allo Cα | Biophysical Impact |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `tier1_dev` | `2FBP_1KZ8_PFE` | `cryptic` | `2FBP` | `A:54–68`, `B:54–68` | `13 aa` × 2 | `5.182 Å` / `6.194 Å` | Dynamic catalytic/allosteric loop `52–72` unresolved in apo FBPase; severs local ENM/graph paths. |
| `tier1_dev` | `5ET5_3IFC_AMP` | `preformed` | `5ET5` | `A:19–29`, `A:140–148` | `9 aa`, `7 aa` | **`0.000 Å`** | Loop breaks directly abut AMP allosteric pocket residues (`ca_gap = 12.91 Å / 12.28 Å`). |
| `tier1_dev` | `5LDZ_5PZW_94J` | `preformed` | `5LDZ` | `A:22–28`, `B:22–27` | `5 aa`, `4 aa` | **`0.000 Å`** | Missing N-terminal allosteric loop directly flanks mapped pocket (`ca_gap = 9.45 Å / 6.07 Å`). |

- **Stubbed allosteric side chains (`1 / 49 = 2.0%`):** `tier2b_holdout: 6S2V_6S2U_GN3` (`6S2V`, cryptic, `2.96 Å`) has **`4` charged allosteric residues missing distal heavy atoms** (`A:251 LYS` `5/9`, `A:259 LYS` `6/9`, `A:263 GLU` `5/9`, `A:272 ASP` `5/8`), silently attenuating Tier `R1` electrostatic/salt-bridge interaction weights.

### 3.2 Blind Spot 2: Crystallization Additives / Cosolvents Occupying (`<= 4.5 Å`) the Apo Allosteric Pocket (`HIGH`)

While Stage 0 Gate `G0` (`F-01`) verified `0` *drug-like* apo HETATM violations and `hygiene.py` strips `SOLVENT_AND_BUFFERS` before solver input, **raw apo mmCIF inspection reveals `11 / 42` (`26.2%`) primary targets (`14 / 49 = 28.6%` including `3` already-mitigated Tier 3 official entries)** have non-water HETATMs within `<= 4.5 Å` of the mapped allosteric pocket. Decomposing cleanly by chemical class separates benign inorganic ions from substantive organic cosolvent occupancy:

- **Inorganic ions / salts (`5 / 42 = 11.9%` primary):** `3` monatomic `CL-` ions (`9AYI`, `5NN3`, `1GKX`) + `2` polyatomic `SO4` ions (`5LDZ`, `4YV8`) — low steric propping risk (except phosphate-mimetic `SO4` in `5LDZ`/`4YV8`).
- **Organic cosolvents / buffers (`6 / 42 = 14.3%` primary; `4 / 42 = 9.5%` at `>= 25%` pocket-residue coverage):** `4E43` (`ACT` `87.5%` + `GOL` `37.5%`), `6FWB` (`PG4` `64.3%`), `3QWP` (`GOL` `27.3%`), `5C90` (`MPD` `26.8%`), plus low-coverage edge contacts in `5OJJ` (`ACT` `10.0%`) and `7A6S` (`EDO` `4.5%`).
- **Tier 3 official caveats (`3 / 7`, already mitigated by paired controls):** `4OBE` (`GDP`/`MG` on covalent anchor, mitigated by 14-aa distal mask) and `1OPL` official & kinase-only (`MYR` `80.0%`/`76.5%`, mitigated by `2G1T` empty-apo control).

| Tier | Target ID | Stratum | Apo PDB | Raw Apo Occupant(s) (`<= 4.5 Å`) | Category | Min Dist (Å) | Allo Res. Contacted (`n / %`) | Risk Assessment |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| `tier1_dev` | **`5C90_5DL1_5C2`** | **`cryptic`** | `5C90` | `2× MPD` | Organic cosolvent | **`2.354`** / `3.007` | **`11` (`26.8%`)** | **MEDIUM-HIGH (Cosolvent-contacted; still opens `3.958 Å`)** |
| `tier1_dev` | `9AYI_1GZ3_FUM` | `cryptic` | `9AYI` | `2× CL` | Inorganic ion | `3.259` / `3.350` | `4` (`21.1%`) | LOW (Monatomic `CL-`) |
| `tier1_dev` | **`4E43_3KF0_4DX`** | `preformed` | `4E43` | `ACT` + `GOL` | Organic buffer/cosolvent | **`2.577`** / `3.010` | **`7` (`87.5%`)** / `3` (`37.5%`) | **HIGH (Pocket `87.5%` occupied)** |
| `tier1_dev` | `5NN3_5NN4_SC2` | `preformed` | `5NN3` | `2× CL` | Inorganic ion | `3.031` / `3.196` | `2` (`20.0%`) | LOW (Monatomic `CL-`) |
| `tier1_dev` | `5LDZ_5PZW_94J` | `preformed` | `5LDZ` | `2× SO4` | Polyatomic salt | `2.680` / `2.685` | `5` (`21.7%`) | MEDIUM (Phosphate-mimetic `SO4`) |
| `tier2a_checkpoint` | `7A6S_6PGR_8XY` | `cryptic` | `7A6S` | `EDO` | Organic cosolvent | `3.811` | `2` (`4.5%`) | LOW-MEDIUM (Edge cryoprotectant; still opens `3.926 Å`) |
| `tier2a_checkpoint` | `1GKX_3TZ5_CLT` | `preformed` | `1GKX` | `CL` | Inorganic ion | `3.321` | `3` (`23.1%`) | LOW (Monatomic `CL-`) |
| `tier2a_checkpoint` | `5OJJ_5NGZ_2BG` | `preformed` | `5OJJ` | `ACT` | Organic buffer | `3.820` | `1` (`10.0%`) | LOW (Edge contact) |
| `tier2b_holdout` | `3QWP_6YUH_POW` | `preformed` | `3QWP` | `GOL` | Organic cosolvent | `2.850` | `3` (`27.3%`) | MEDIUM (Glycerol `27.3%` coverage) |
| `tier2b_holdout` | `4YV8_5JA7_6HM` | `preformed` | `4YV8` | `SO4` | Polyatomic salt | `2.604` | `2` (`28.6%`) | MEDIUM (Sulfate in pocket) |
| `tier2b_holdout` | **`6FWB_8P1V_WIV`** | `preformed` | `6FWB` | `2× PG4` | Organic PEG chain | **`2.738`** / `4.041` | **`9` (`64.3%`)** | **HIGH (Large PEG `64.3%` coverage)** |
| `tier3_challenge` | `KRAS_G12C_official` | `cryptic` | `4OBE` | `GDP`, `MG` | Catalytic cofactor | `2.786` / `4.269` | `4` (`19.0%`) | *Mitigated by 14-aa distal mask* |
| `tier3_challenge` | `BCR_ABL1_official` | `preformed` | `1OPL` | `MYR` | Endogenous lipid | `3.290` | `16` (`80.0%`) | *Mitigated by `2G1T` empty control* |
| `tier3_challenge` | `BCR_ABL1_control_kinase_only` | `preformed` | `1OPL` | `MYR` | Endogenous lipid | `3.467` | `13` (`76.5%`) | *Mitigated by `2G1T` empty control* |

**Key Diagnostic Takeaway:** Excluding benign monatomic `CL-` and `SO4` salts (`5/42`), **`6 / 42` (`14.3%`)** primary targets harbor organic cosolvents (`MPD`, `ACT`, `GOL`, `EDO`, `PG4`) within `<= 4.5 Å` of the apo allosteric pocket, with **`4 / 42` (`9.5%`)** reaching `>= 25%` pocket-residue coverage (`4E43`, `6FWB`, `3QWP`, `5C90`). Crucially, the two cryptic entries (`5C90` `MPD` and `7A6S` `EDO`) still undergo major apo→holo cryptic rearrangement (`pocket_rmsd = 3.958 Å` and `3.926 Å`, respectively), proving they are **partially cosolvent-contacted rather than locked false-open pockets**, whereas preformed `4E43` (`87.5%` `ACT`+`GOL`) and `6FWB` (`64.3%` `PG4`) represent true high-occupancy cosolvent-propped cavities that warrant sensitivity flagging.

### 3.3 Blind Spot 3: Cross-Tier Superfamily Overlap & Local Pocket Similarity (`MEDIUM`)

Beyond Stage 0's global `seq_id < 30%` & `TM < 0.50` check (`0/863` violations, `max_seq_id = 0.219`, `max_tm = 0.4965`), live UniProtKB cross-referencing (`Gene3D/CATH`, `Pfam`, `SUPFAM`, `EC`) across all `49` entries found:

- **`0` cross-tier Pfam overlaps** and **`0` cross-tier 4-digit EC overlaps** — confirming zero direct family-level leakage across tiers.
- **`18` cross-tier CATH/Gene3D or SUPFAM superfamily overlaps**, decomposing cleanly into two distinct root causes:
  1. **Genuine Remote-Homolog / Shared-Superfamily Cross-Tier Overlaps (`6` pairs):**
     - **NAD(P)-binding Rossmann-fold (`CATH 3.40.50.720` / `SSF51735`, `3` pairs):** `tier1_dev` (`9AYI_1GZ3_FUM`, `1LLQ_1O0S_TTN`, `3ZZG_3ZZH_ARG`) ↔ `tier2a_checkpoint` (`1YGY_3DC2_SER`).
     - **ACT-like allosteric regulatory domain (`CATH 3.30.70.260` / `SSF55021`, `1` pair):** `tier2a_checkpoint` (`1YGY_3DC2_SER`) ↔ `tier2b_holdout` (`6S2V_6S2U_GN3`).
     - **FAD/NAD-linked superfamily (`SSF52467`, `1` pair):** `tier2a_checkpoint` (`7A6S_6PGR_8XY`) ↔ `tier2b_holdout` (`1PVD_2VK8_2OP`).
     - **Polymerase/nucleic-acid-binding superfamily (`CATH 3.30.70.270` / `SSF56672`):** `tier1_dev` (`4E43`, HIV-1 RT) ↔ `tier2a_checkpoint` (`1C2P`, `2XHV`, HCV NS5B; `2` pairs).
  2. **Viral Polyprotein Whole-UniProt Annotation Artifacts (`10–12` pairs):** `P0DTD1` (SARS-CoV-2 replicase polyprotein 1ab; PDB `12VU` is *only* the Mpro protease) and `P26663`/`O92972` (HCV polyprotein; `1C2P`/`2XHV` are *only* NS5B) carry whole-polyprotein `CATH 3.40.50.300` / `SSF52540` (helicase P-loop NTPase) annotations that falsely collide with `KRAS` (`P01116`) and `MYH7` (`P12883`). **SOP Rule:** Stage 6 de-leaking MUST resolve CATH/ECOD at the **PDB-chain/domain residue-range level**, never whole-UniProt entry level.
- **Within-Tier Superfamily Redundancy (`23` within-tier pairs):** Notably, `tier1_dev` contains **four FBPase class-1 homologs (`4 / 19 = 21.1%`)** — `2FBP_1KZ8_PFE` (*S. scrofa*, `P00636`), `2GQ1_2Q8M_BG6` (*E. coli*, `P0A993`), `5ET5_3IFC_AMP` (*H. sapiens* FBP2, `O00757`), and `5LDZ_5PZW_94J` (*H. sapiens* FBP1, `P09467`) — and `tier2a_checkpoint` contains **two HCV NS5B polymerases** (`1C2P`, `2XHV`), materially reducing effective independent sample size $N_{\text{eff}}$ on `tier1_dev`.
- **Local Pocket Chemical/Geometric Similarity (`8` cross-tier pairs at `aa_cos >= 0.72`, `chem_cos >= 0.96`, `|ΔRg| <= 2.0 Å`):** Highest cross-tier pair is `tier2a: 6LIO_2BU7_TF3` ↔ `tier2b: 3IDH_3VEY_0H5` (`aa_cos = 0.832`, `chem_cos = 0.991`, `|ΔRg| = 0.284 Å`) despite zero shared superfamily — illustrating convergent hydrophobic/amphipathic pocket chemistry across unrelated folds (`PLINDER` 2024).

### 3.4 Blind Spot 4: Resolution Tier, Oligomeric Assembly, Coverage & Cryptic Statistical Power (`CRITICAL` / `HIGH`)

1. **Resolution Tier & Quality Distribution (`49` entries):**
   - **Tiers:** `R1 = 48` (`98.0%`), **`R2 = 0` (`0.0%` — ZERO Cryo-EM apo inputs!)**, `R3 = 1` (`2.0%`, `5TBY`).
   - **Resolution Bins:** `< 2.0 Å`: `24` (`49.0%`); `2.0–2.5 Å`: `14` (`28.6%`); `2.5–3.0 Å`: `8` (`16.3%`); `> 3.0 Å`: `3` (`6.1%` — `1OPL` official & kinase-only `3.42 Å`, `5TBY` `20.0 Å`).
2. **Oligomeric Biological Assembly Truncation (`27 / 49 = 55.1%`):**
   - `tier1_dev`: **`13 / 19` (`68.4%`)** truncated relative to RCSB Assembly 1 (e.g., `2R98` `1→6-mer`, `5C90` `2→14-mer`, `5ET5` `1→4-mer`, `6CZL` `2→6-mer`, and `6` `obligate_dimer_ppi` entries modeled as `2→4-mer`: `2FBP`, `9AYI`, `1LLQ`, `3ZZG`, `5LDZ`, `5OEZ`).
   - `tier2a_checkpoint`: **`8 / 11` (`72.7%`)** truncated (e.g., `6LIO`, `12VU`, `1GKX`, `1C2P` `1→2-mer`; `1YGY`, `7A6S` `2→4-mer`).
   - `tier2b_holdout`: **`3 / 12` (`25.0%`)** truncated (`4YV8` `1→2-mer`; `1KY8`, `5ERX` `1→4-mer`).
   - `tier3_challenge`: **`3 / 7` (`42.9%`)** truncated (`2G1T` `1→2-mer`, `5TBY` `1→6-mer`, `1NKP` `2→4-mer` biological unit).
3. **Protein Size, Taxonomic & EC-Class Coverage (`Primary 42`):**
   - **Size (`n_residues_apo`):** min `99 aa`, median `490.0 aa`, mean `514.5 aa`, max `1,191 aa`.
   - **Superkingdoms:** Eukaryota `24` (`57.1%`, incl. *Homo sapiens* `17 = 40.5%`), Bacteria `11` (`26.2%`), Viruses `4` (`9.5%`), Archaea `1` (`2.4%`), Unreviewed/Unknown `2` (`4.8%`).
   - **EC Enzyme Classes:** Heavily concentrated in **EC 2 Transferases (`12`)** and **EC 3 Hydrolases (`12`)**, with EC 1 (`6`), EC 4 (`1`), Non-enzyme/Unannotated (`11`), and **ZERO EC 5 Isomerases, ZERO EC 6 Ligases, ZERO EC 7 Translocases**.
4. **Statistical Power Audit of Cryptic Strata (`CRITICAL`):**

| Stratum / Gate | $n$ | Two-Sided $\alpha$ | Min Wilcoxon Two-Sided $p$ | Wilcoxon Feasible? | Paired $t$ Power ($d=0.5 / 0.8 / 1.2$) | MDE (Cohen's $d$ @ 80% Power) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tier1_dev` **cryptic** | `5` | `0.050000` | **`0.062500`** | **NO** | `14.1%` / `28.1%` / `53.0%` | **`1.682`** |
| `tier1_dev` preformed | `14` | `0.050000` | `0.000122` | YES | `41.0%` / `79.0%` / `98.5%` | `0.810` |
| `tier1_dev` all | `19` | `0.050000` | `0.000004` | YES | `54.1%` / `90.9%` / `99.9%` | `0.680` |
| `tier2a` **cryptic** (OBF $\alpha_1$) | `4` | `0.005166` | **`0.125000`** | **NO** | **`1.3%` / `2.7%` / `6.0%`** | **`3.859`** |
| `tier2a` preformed (OBF $\alpha_1$) | `7` | `0.005166` | **`0.015625`** | **NO** | `3.3%` / `9.9%` / `28.1%` | `2.050` |
| `tier2a` all (OBF $\alpha_1$) | `11` | `0.005166` | `0.000977` | YES | `7.5%` / `26.1%` / `65.8%` | `1.369` |
| `tier2b` **cryptic** (OBF $\alpha_2$) | `4` | `0.047993` | **`0.125000`** | **NO** | **`10.7%` / `19.9%` / `37.3%`** | **`2.159`** |
| `tier2b` preformed (OBF $\alpha_2$) | `8` | `0.047993` | `0.007812` | YES | `22.6%` / `48.7%` / `82.1%` | `1.167` |
| `tier2b` all (OBF $\alpha_2$) | `12` | `0.047993` | `0.000488` | YES | `34.5%` / `70.6%` / `96.3%` | `0.896` |
| **Pooled primary cryptic** | **`13`** | `0.050000` | `0.000244` | **YES** | `38.2%` / `75.4%` / `97.7%` | **`0.847`** |
| **Pooled primary all** | **`42`** | `0.050000` | `< 1e-6` | **YES** | `88.6%` / `99.9%` / `100.0%` | **`0.443`** |

**Critical Mathematical Finding:** For `n = 4` (`tier2a` and `tier2b` cryptic) and `n = 5` (`tier1_dev` cryptic), **no two-sided Wilcoxon signed-rank test can mathematically achieve $p < 0.05$**, even if a method wins on `100%` of cryptic targets! Therefore, Stages 1–5 MUST treat per-tier cryptic statistics as **descriptive effect-size + confidence-interval readouts** and restrict formal non-parametric cryptic-stratum significance claims to either pooled primary analysis (`n = 13`) or the expanded Stage 6 benchmark (`n_cryptic >= 20` per holdout tier).

### 3.5 Blind Spot 5: Unannotated Secondary Allosteric Sites & Need for Negative Control Proteins (`MEDIUM`)

- **Open-World Multi-Site Label Incompleteness:** **`20 / 42` (`47.6%`)** primary targets belong to heavily crystallized UniProt proteins (`>= 20` PDB entries), led by SARS-CoV-2 Mpro (`P0DTD1`, `3,398` PDBs / `76` UniProt binding features), PTP1B (`P18031`, `441` PDBs), HCV NS5B (`P26663`, `101` PDBs; `O92972`, `58` PDBs), Androgen Receptor (`P10275`, `95` PDBs), DHS (`P49366`, `89` PDBs), Cathepsin K (`P43235`, `70` PDBs), and FBPase (`P00636` `67` PDBs / `P09467` `51` PDBs). Many of these proteins (e.g., HCV NS5B thumb/palm sites, Androgen Receptor BF3/AF2, SARS-CoV-2 Mpro dimer/distal clefts) possess **multiple experimentally validated allosteric sites** (`AlloReverse` 2023; `LIGYSIS` 2024). Penalizing a solver for ranking a true secondary allosteric site at Rank 1 creates systematic false-negative label noise.
- **Assessment of Negative (Non-Allosteric) Control Proteins:**
  - *Existing `v0.2.1` Strength:* **Control 2A (matched non-allosteric surface decoys)** already measures *intra-protein* specificity without making strong cross-protein open-world assumptions.
  - *Missing Dimension:* Control 2A cannot test whether a method blindly fires high absolute scores on rigid, non-allosteric proteins (`PocketMiner` 2023, [doi:10.1038/s41467-023-36699-3](https://doi.org/10.1038/s41467-023-36699-3)).
  - *SOP Verdict:* **Do NOT add negative control proteins to `v0.2.1` primary PR-AUC/AUROC gates** (because absence of a PDB allosteric ligand is an open-world assumption, not proof of biological non-allostery). Instead, introduce an **auxiliary Stage 6 Rigid Non-Allosteric Specificity Panel (`n = 10–15` ultra-rigid monomeric proteins with `>= 20` PDBs, `< 0.5 Å` global RMSD, and zero ASD/BioLiP2 distal ligands)** solely to audit calibration and false-alarm rate.

---

## 4. Phased Benchmark Expansion Roadmap (Frozen Suite → Stage 6 Scale-Up)

### Phase 1 — Stages 1–5: Frozen `49`-Target Manifests + Native `evalpipe` Covariate & Holdout Guardrails (ACTIVE)

- **ZERO edits** to `data/benchmarks/*.json` (`4/4` SHA-256 locked) during Stages 1–5 so all classical, ML, and quantum solvers evaluate on the identical pre-registered benchmark via `evalpipe evaluate` / `evalpipe compare` (with automatic holdout anti-peeking locks on `tier2a_checkpoint`, `tier2b_holdout`, and `tier3_challenge`).
- **Native `evalpipe` Reporting Guardrails (`evalpipe.hygiene`, `evalpipe.runner`, & `evalpipe.stats`, introduced in `v0.3.0` and surfaced per-run in `v0.4.0`):**
  1. Report per-tier cryptic (`n=5/4/4`) results as **effect sizes (Cliff's $\delta$ / Hedges' $g$) + bootstrap CIs** (never claiming per-tier cryptic Wilcoxon non-significance as "no effect").
  2. Emit native **Sensitivity Stratification** flags for `has_organic_cosolvent_in_pocket` (`4` `>= 25%`-coverage primary targets: `4E43`, `6FWB`, `3QWP`, `5C90`), `chain_breaks` (`3` loop-broken FBPase targets: `2FBP`, `5ET5`, `5LDZ`), `assembly_truncated`, `stripped_metal_or_cofactor`, and the `4/19` FBPase within-tier cluster in `tier1_dev` (`2FBP`, `2GQ1`, `5ET5`, `5LDZ`) — confirming winner rankings are not driven by crystal artifacts or single-family weighting.
  3. Cross-check any Rank-1 "false positive" on the `20` high-PDB-density proteins against `ASD2023`/UniProt multi-site records before counting it as a biophysical failure.

### Phase 2 — Optional Surgical Manifest Revision Trigger (Strictly Gated)

A manifest revision BEFORE Stage 6 is **NOT warranted today** and may ONLY be triggered if Stage 1–2 empirical ablations prove that high-coverage organic-cosolvent cavities (`4E43`, `6FWB`, `3QWP`, `5C90`) or FBPase loop breaks (`2FBP`, `5ET5`, `5LDZ`) **reverse the primary winner ranking** between geometry-based and physics-based baselines. Any manifest revision MUST re-pass full independent verification and re-lock `manifest_hashes.json`.

### Phase 3 — Stage 6 Large-Scale Generalizability Expansion Protocol (`N >= 150` Targets)

To establish publication-grade external validity across the druggable proteome after Stage 5 quantum–classical synthesis, Stage 6 will construct an expanded **`v1.0` Generalizability Suite** adhering strictly to all **8 SOP Gates (`G-E1`–`G-E8`)**:

| Expansion Dimension | `v0.2.1` Locked Baseline | Stage 6 (`v1.0`) Target Specification | Rationale |
| :--- | :--- | :--- | :--- |
| **Total Primary Targets** | `42` (`19` Dev / `11` 2A / `12` 2B) | **`>= 150`** (`60` Dev / `30` 2A / `60` 2B) | Achieves `> 90%` power for medium effect sizes ($d = 0.5$) on holdout. |
| **Cryptic Holdout Power** | `n = 4` (`2B`), MDE = `2.16` | **`n >= 20`** per holdout tier (MDE $\le 0.66$ @ 80% power) | Resolves `BS-4A` critical power gap for non-parametric Wilcoxon testing. |
| **Apo Cosolvent Hygiene** | `6/42` organic cosolvents `<= 4.5 Å` | **`0%`** non-water HETATMs `<= 4.5 Å` of apo pocket (`G-E2`) | Eliminates false-open cavity artifacts (`BS-2`). |
| **Superfamily De-Leaking** | Global `seq_id < 30%`, `TM < 0.50` | **PDB-chain CATH H-level / ECOD T-level disjoint** + 1/superfamily within tier (`G-E7`) | Eliminates remote-homolog Rossmann/ACT leakage & within-tier $N_{\text{eff}}$ inflation (`BS-3`). |
| **Resolution & Assembly** | `48` `R1`, **`0` `R2`**, `55%` truncated | **`>= 15%` Cryo-EM (`R1 <= 3.5 Å` with `b_factor_valid=False` & `R2 3.5–5.0 Å`)** + full functional BIOMT assembly (`G-E4`/`G-E5`) | Calibrates physics guardrails on real Cryo-EM & full oligomers (`BS-4B`). |
| **Proteome Coverage** | `0` EC 5/6/7; `40.5%` human | Balanced across **EC 1–7 + GPCRs/kinases/TFs/ion channels** | Prevents transferase/hydrolase overfitting. |
| **Multi-Site & Negative Controls** | Single-ligand GT; no neg. proteins | **LIGYSIS-style UniProt multi-site mask** + auxiliary **`n = 15` Rigid Non-Allosteric Specificity Panel** (`G-E8`) | Eliminates secondary-site false negatives (`BS-5`) & calibrates inter-protein specificity. |

---

## 5. Verified Literature Provenance (`16 / 16` Live-Verified DOIs)

All methodological criteria in this SOP are grounded in `16` live-verified primary papers consolidated in [curated_literature_dataset.json](../../curation_outputs/curated_literature_dataset.json) (config: [litpipe_benchmark_design.yaml](../../configs/litpipe_benchmark_design.yaml)):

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
