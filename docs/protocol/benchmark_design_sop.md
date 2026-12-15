# Scientific-Neutral Benchmark Design SOP (`v1.2` Locked Suite)

> **Status:** Locked **`v1.2` 4-Tier Benchmark Suite** (`71` Entries: `25` `tier1_dev` + `25` `tier2_holdout` + `7` `tier3_challenge` + `14` size-matched `aux_rigid_negatives`; `4/4` SHA-256 Locked; **`0 / 1,773` Cross-Tier Leakage**, `max_seq_id = 0.2727 < 0.30`, `max_tm_score = 0.4199 < 0.50`; zero-waiver `G-E1..G-E8` + `G-E1B..G-E5B` verified).  
> **Scope Boundary:** Zero-solver-peeking structural/hygiene QC specification ONLY. **ZERO solver runs, ZERO hyperparameter tuning, ZERO feature selection, and ZERO individual target-ID disclosure on `tier2_holdout` or `tier3_challenge`.**  
> **Provenance & References:**  
> - **Curated Literature Foundation:** [references.bib](../references.bib) (`240` consolidated BibTeX entries)  
> - **Protocol, Builder & Leakage Audit:** [evaluation_protocol.md](evaluation_protocol.md) · [target_structural_dossier.md](../background/target_structural_dossier.md) · [build_manifests.py](../../scripts/build_manifests.py) · [leakage_audit.json](../../data/benchmarks/leakage_audit.json) · [negative_results.md](../../experiments/negative_results.md) (`NR-000`, `NR-001`, `NR-005`, `NR-006`, `NR-007`)

---

## Executive Summary

The locked **`v1.2` 4-tier benchmark suite** (`71` entries, `4/4` SHA-256 locked in `data/benchmarks/`) was constructed via the unified **8-Gate Apo Benchmark Hourglass + 5 First-Principles Root-Cause Gates (`G-E1B`–`G-E5B`) with Weighted Maximum Independent Set (MIS) Deduplication** (`scripts/build_manifests.py`) across `ASD2023`, `ASBench`, `CASBench`, `AlloBench`, `CryptoBench`, `BioLiP2`, `LIGYSIS`, UniProt canonical sequences, and live RCSB PDB metadata. Every gate is wired symmetrically into BOTH `build_v1_manifests` and `_audit_single_manifest_entry_v12` (`--dry-run-v12`) with **zero split-brain** and **zero target-specific waivers**, and executed blindly and symmetrically across both `tier1_dev` and `tier2_holdout`:

- **Zero Cross-Tier Homology Leakage (`0 / 1,773` pairs):** Global `max_seq_id = 0.2727 < 0.30`, length-ratio-guarded `max_tm_score = 0.4199 < 0.50`, AND **`0` PDB-chain CATH / Pfam / ECOD cross-tier superfamily overlaps** across all four tiers (verified in [leakage_audit.json](../../data/benchmarks/leakage_audit.json) with holdout IDs strictly redacted as `REDACTED_TIER2_HOLDOUT`).
- **100% Soluble, Peer-Reviewed, WT Ligand-Free Primary Targets (`G-E1B`–`G-E4B`):** Eliminates every defect class surfaced by the Stage A adversarial audit (`NR-007`) — unpublished/preprint entries, catalytic substrates/cofactors, PEG detergents & guanidine buffers, apo point mutations (via direct canonical UniProt sequence diff + `\bmutant\b` title check), apo synthetic inhibitors or bound peptide agonists, transmembrane helices (`TM > 0` evaluated in vacuum), and apo/holo biological-assembly stoichiometry mismatches — across **`25/25` `tier1_dev`** (`16` preformed, `9` cryptic [`36.0%`], `14` oligomeric [`56.0%`], `3` Cryo-EM `R1`, med **`612.0 aa`**) and **`25/25` `tier2_holdout`** *(aggregate only: `17` preformed, `8` cryptic [`32.0%`], `13` oligomeric [`52.0%`], `3` Cryo-EM, med **`549.0 aa`**, `min_allo_res >= 6`)*.
- **Per-Instance Cognate Site Splitting (`G-E5B`):** Splits multi-ligand homo-oligomer binding pockets strictly per cognate ligand instance (`1XTT_1VST_GTP`: `1 -> 4` sites, max Cα diameter `30.57 -> 24.29 Å`; `8EMS_1EXV_700`: `1 -> 2` sites, `32.93 -> 25.94 Å`), removing cross-subunit lumping artifacts that previously capped even a perfect Oracle (`v1.2` `tier1_dev` Oracle certification: `25/25 ok`, `dcc_hit_10a = 25/25 [100%]`, `top5_hit = 24/25`, mean `oracle_ceiling_max_ji = 0.8546`).
- **Size-Matched, `100%`-WT Oligomeric Specificity Panel (`aux_rigid_negatives`, `n = 14`, `G-E5B = True`):** Upgraded to **`12/14` (`85.7%`) strict `Asm1` oligomers + `2` monomers**, **median `776.0 aa`** (`130–1,356 aa`, closing the prior `2.4×` length confounder against `tier1_dev` `612.0 aa`), `100%` `seq_diffs == 0` against canonical UniProt, `100%` `n_pdbs >= 3`, UniProt `SUBUNIT`-consistent stoichiometry, max full-chain Kabsch Cα RMSD **`0.4394 Å < 0.50 Å`**, `0` organic cosolvents, `TM == 0`, `0` ASD/distal BioLiP2 pockets, and `0` intra-panel TM leaks — paired with co-primary `size_residualized_sep_auroc` (`Z_spatial ~ 1 + log(N_surf)`) in `evalpipe 0.5.0`.

---

## 1. First-Principles Apo Benchmark Eligibility Criteria, 8-Gate SOP & 5 Root-Cause Gates (`G-E1B`–`G-E5B`)

### 1.1 Can Any Apo Structure Serve as an Allosteric Benchmark?

**No.** A raw ligand-free PDB entry is **not** automatically a valid apo allosteric benchmark input. Across the structural-biology benchmarking literature (`ASD2023`, `ASBench`, `CASBench`, `AlloBench`, `CryptoSite`, `CryptoBench`, `BioLiP2`, `PoseBusters`), an apo structure fails as a scientifically neutral benchmark whenever:

1. **Holo-Memory, Cosolvent or Synthetic-Inhibitor Confounding:** The "apo" structure was crystallized with an endogenous modulator, synthetic inhibitor, agonist peptide chain, detergent, or crystallization additive (`GOL`, `EDO`, `PEG`, `PG4`, `MPD`, `DMS`, `ACT`, `SO4`, `PO4`, `GAI`) that **already sculpted or propped open** the allosteric cavity. Stripping HETATMs post-crystallization does **not** erase conformational imprinting (`CryptoBench` 2024; `BioLiP2` 2023).
2. **Engineered or Clinical Apo Mutations:** Active-site, gain-of-function, or resistance mutations inside or near the allosteric site (`pdbx_mutation` OR unannotated diffs against canonical UniProt sequence) corrupt side-chain chemistry, artificially pre-open cryptic pockets, or sever elastic-network signaling.
3. **Transmembrane Vacuum Scope Violation:** Integral membrane proteins (`TM > 0` in the modeled span) evaluated in vacuum without a lipid bilayer confound solvation, SASA, and elastic-network boundary conditions.
4. **Structural Truncation or Oligomeric Stoichiometry Mismatch:** Missing internal loops (`_pdbx_unobs_or_zero_occ_residues`) flanking `<= 5.0 Å` of the pocket, or mismatched apo/holo `Assembly 1` stoichiometries (`A1` vs `A2`/`A4`), truncate inter-subunit allosteric interfaces and distort normal modes (`Wu et al. 2021`).
5. **Unverified Allosteric Function, Catalytic Overlap, or Homology Leakage:** Catalytic substrates/cofactors (`min_heavy_dist < 6.0 Å` or dual-site catalytic NTPs), unpublished/preprint depositions, or cross-tier sequence/TM/superfamily overlaps invalidate blind evaluation (`DockGen`, `PLINDER`, `PDBbind-CleanSplit`, `LP-PDBBind`).

### 1.2 Mandatory 8-Gate Base SOP (`G-E1`–`G-E8`)

Every primary apo–holo pair in `v1.2` MUST pass all **8 base gates** in sequence:

| Gate | Requirement | Quantitative Pass Criterion | Literature Grounding (Verified DOI) |
| :---: | :--- | :--- | :--- |
| **G-E1** | **Authoritative Allosteric Provenance & Separation** | Holo modulator & UniProt ID verified in `ASD2023` / `ASBench` / `CASBench` / `AlloBench` / peer-reviewed primary literature; dual annotation of **orthosteric** AND **distal allosteric** residues (`min_heavy_dist >= 6.0 Å`, `centroid_dist >= 10.0 Å`, `0` ortho/allo overlap), plus explicit `modulator_class` (`synthetic_drug_like` vs. `endogenous_metabolite`). | `ASD2023` (`10.1093/nar/gkad915`); `ASBench` (`10.1093/bioinformatics/btv169`); `CASBench` (`10.32607/20758251-2019-11-1-74-80`) |
| **G-E2** | **True Apo Pocket Cleanliness (Zero Cosolvent Propping)** | **ZERO** non-water HETATMs (neither drug-like ligands NOR organic cosolvents `GOL`/`EDO`/`PEG`/`PG4`/`MPD`/`DMS`/`ACT`/`GAI` NOR polyatomic ions `SO4`/`PO4`) within `<= 4.5 Å` heavy-atom distance of mapped allosteric residues in the **raw** apo mmCIF. Exception: Tier 3 official entries with explicit `holo_memory_caveat=True` paired with a verified empty-apo control. | `BioLiP2` (`10.1093/nar/gkad630`); `CryptoBench` (`10.1093/bioinformatics/btae745`); `PoseBusters` (`10.1039/d3sc04185a`) |
| **G-E3** | **Coordinate, Loop & Side-Chain Completeness** | `0` missing residues inside the mapped allosteric site; `0` AU-verified internal missing loops (`>= 3` unobserved residues) flanking `<= 5.0 Å` of the allosteric pocket; `<= 1` stubbed side chain among allosteric residues; deterministic `altLoc` resolution (highest occupancy, `'A'` tie-break). | `PoseBusters` (`10.1039/d3sc04185a`); `ASBench` (`10.1093/bioinformatics/btv169`) |
| **G-E4** | **Resolution Tier & Experimental Quality** | X-ray `<= 2.8 Å` or Cryo-EM `<= 3.5 Å` (**Tier `R1` apo**, with `b_factor_valid=False, z_b=0.0` for Cryo-EM); intermediate **Tier `R2`** (`3.5 Å < res <= 5.0 Å`, Cβ coarse-grained `cg_cbeta`, `b_factor_valid=False`) exercised via mandatory synthetic `R1 -> R2` ablation; **Tier `R3`** (`> 5.0 Å` / Cα-only) excluded from primary tiers and permitted only as explicit legacy challenge controls (`5TBY`) with paired atomic controls. | `PoseBusters` (`10.1039/d3sc04185a`); `evalpipe.hygiene` (`0.5.0`) |
| **G-E5** | **Biological Assembly Fidelity** | Apo input chains MUST match the intact functional biological assembly (`RCSB Assembly 1 <= 2,200 aa`, chaperone/Fab/nanobody/MBP-free, zero stripped DNA/RNA `<= 4.5 Å`) containing all chains within `<= 8.0 Å` of either site, with symmetric homo-oligomer site annotation and per-subunit centroids. | `Wu et al. 2021` (`10.1016/j.patter.2021.100408`); `AlloBench` (`10.1021/acsomega.5c01263`) |
| **G-E6** | **Quantitative Conformational-Change Stratification** | Kabsch-aligned apo→holo allosteric pocket heavy-atom RMSD: `preformed` (`< 2.0 Å`) vs. `cryptic` (`>= 2.0 Å`), verified deterministically against raw mmCIF coordinates (`max |diff| <= 0.01 Å`). | `CryptoSite` (`10.1016/j.jmb.2016.01.029`); `CryptoBench` (`10.1093/bioinformatics/btae745`) |
| **G-E7** | **Multi-Scale Cross-Split De-Leaking & Weighted MIS** | Across all four tiers: (1) global `seq_id < 30%`, (2) length-ratio-guarded multi-seed `TM-score < 0.50`, (3) **PDB-chain & UniProt-inherited** `CATH` (H-level) / `ECOD` (T-level) / `Pfam` cross-tier disjointness, and (4) within-tier **Weighted Maximum Independent Set (MIS)** deduplication without single-linkage percolation loss. | `DockGen` (`10.48550/arxiv.2402.18396`); `PLINDER` (`10.1101/2024.07.17.603955`); `PDBbind-CleanSplit` (`10.1038/s42256-025-01124-5`); `LP-PDBBind` (`10.1021/acs.jpcb.5c08598`) |
| **G-E8** | **Multi-Site Completeness & Size-Matched Specificity Calibration** | Cross-check PDB/ASD/LIGYSIS records for secondary allosteric sites (`known_secondary_allosteric_residues`, excluded across all 4 downstream stages in `evalpipe 0.5.0`); pair with size-matched `aux_rigid_negatives` evaluated via co-primary `size_residualized_sep_auroc` (`Z_spatial ~ 1 + log(N_surf)`). | `LIGYSIS` (`10.1186/s13321-024-00923-z`); `AlloReverse` (`10.1093/nar/gkad279`); `PocketMiner` (`10.1038/s41467-023-36699-3`) |

### 1.3 Five `v1.2` First-Principles Root-Cause Gates (`G-E1B`–`G-E5B`, `scripts/build_manifests.py`)

Hardened programmatically into BOTH `build_v1_manifests` and `_audit_single_manifest_entry_v12` with **zero waivers**:

| Root-Cause Gate | Function in `scripts/build_manifests.py` | Deterministic Pass Invariant Enforced in `v1.2` |
| :---: | :--- | :--- |
| **`G-E1B`** | `check_peer_reviewed_and_non_catalytic` | Both apo & holo PDBs MUST carry a peer-reviewed primary journal publication (`0` unpublished / `"To be published"` / preprint depositions); live RCSB `chem_comp` + `rcsb_chem_comp_info.atom_count_heavy` requires `formula_weight >= 75.0 Da` and `atom_count_heavy >= 6`, rejecting solvents/buffers (`GAI`), polyoxyethylene/alkyl-ether detergents (`LIPID_NAME_RE`), and bifunctional catalytic substrates/cofactors (`_check_holo_catalytic_ligand_in_ortho`). |
| **`G-E2B`** | `check_wt_apo_and_ligand_free_chains` | Direct canonical UniProt sequence diff along `rcsb_polymer_entity_align.aligned_regions` (zero unannotated engineered mutations, zero mutations near allosteric site, `0` internal mutations on rigid negatives), `\bmutant\b` title ban, zero non-buffer synthetic small-molecule inhibitors in apo structures, and zero non-target peptide agonist chains inside `apo_chains`. |
| **`G-E3B`** | `check_soluble_domain_tm_zero` | Verified `TM == 0` across the modeled UniProt residue span (`uniprot_tm_spans`), restricting primary Tiers 1–2 and `aux_rigid_negatives` strictly to soluble domains (eliminating vacuum-modeled integral membrane channels/GPCRs). |
| **`G-E4B`** | `check_stoichiometry_parity_and_asm1` | Exact apo/holo `Assembly 1` stoichiometry and chain-count parity (`a_stoich == h_stoich`, `len(apo_chains) == len(holo_chains) == asm1_inst`); on `aux_rigid_negatives`, additionally enforces `uniprot_n_pdbs >= 3` and UniProt `SUBUNIT` stoichiometry consistency against RCSB `Asm1`. |
| **`G-E5B`** | `check_rigid_panel_size_matching` + per-instance site splitting | (1) **Per-instance cognate site splitting:** preserves distinct per-ligand-instance `allosteric_sites` on multi-site homo-oligomers (`1XTT`, `8EMS`), preventing `> 30 Å` lumped multi-subunit sites; (2) **Rigid negative panel balance:** enforces `aux_rigid_negatives` size-matching (`median >= 500 aa`, realized `776.0 aa`), `>= 50%` true `Asm1` oligomers (realized `12/14 = 85.7%`), and `< 0.50 Å` global RMSD (realized max `0.4394 Å`). |

---

## 2. Realized `v1.2` 4-Tier Suite Composition & Statistical Power Certification

Executing the unified zero-waiver `G-E1..G-E8` + `G-E1B..G-E5B` pipeline symmetrically across all four tiers yielded **`71` locked `v1.2` entries** (`25` `tier1_dev` + `25` `tier2_holdout` [aggregate statistics ONLY below] + `7` `tier3_challenge` + `14` size-matched `aux_rigid_negatives`):

### 2.1 Locked `v1.2` Tier Composition & Purity Summary

| Tier Manifest | Total ($N$) | Preformed / Cryptic (`%`) | Cryo-EM (`R1`) | Oligomeric (`%`) & Med. Length | Hygiene, Purity & Leakage Guarantee |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`tier1_dev.json`** | **25** | `16` / **`9` (`36.0%`)** | `3` (`9SHM`, `8EMS`, `7PZR`) | **`14 / 25` (`56.0%`)**, med **`612.0 aa`** (`156–2,108 aa`) | `25/25` PASS `G-E1..G-E8` + `G-E1B..G-E5B` (`0` waivers); `24` unique clusters; `100%` soluble `TM == 0`, WT ligand-free apo; `0` cross-tier leaks |
| **`tier2_holdout.json`** *(aggregate only)* | **25** | `17` / **`8` (`32.0%`)** | `3` | **`13 / 25` (`52.0%`)**, med **`549.0 aa`**, `min_allo_res >= 6` | Strictly **one-shot** sealed holdout; `25/25` blind symmetric PASS (`0` waivers); `0` cross-tier leaks |
| **`tier3_challenge.json`** | **7** | `3` / `3` / `1` blind | `1` `R3` (`5TBY`) + `1` `R1` (`9GZ2`) | Challenge panel (verbatim) | All `4` official Challenge targets + `3` atomic/empty-apo paired controls (§3) |
| **`aux_rigid_negatives.json`** | **14** | `14` `rigid_negative` | `0` | **`12 / 14` (`85.7%`) `Asm1` oligomers**, med **`776.0 aa`** (`130–1,356 aa`) | `14/14` PASS (`G-E5B = True`); `seq_diffs == 0`, `n_pdbs >= 3`, max RMSD **`0.4394 Å < 0.50 Å`**, `0` cosolvents, `TM == 0`, `0` ASD/BioLiP2, `0` intra-panel/cross-tier leaks |
| **Total `v1.2` Suite** | **71** | `33` / **`17` (`34.0%`)** *(primary `50`)* | `6 / 50` (`12.0%`) | Size-matched oligomer balance | **`0 / 1,773` cross-tier pairs** (`max_seq_id = 0.2727 < 0.30`, `max_tm_score = 0.4199 < 0.50`) |

### 2.2 Statistical Power Certification (`v1.2` Primary Tiers, Paired Wilcoxon Signed-Rank)

Under `evalpipe 0.5.0` (Protocol `v3.4`), superiority hypothesis testing uses **one-sided `p_one_sided_greater`** (`α = 0.05`) in step-down Holm–Bonferroni (with two-sided `p_two_sided` reported descriptively):

| Stratum / Split | $n$ | Min $p$ (One-Sided / Two-Sided) | Max Holm $m$ (`@ 0.05`, 1s / 2s) | MDE@80% Power (Cohen's $d$, 1s / 2s) | Power at $d = 0.5$ (1s / 2s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tier1_dev` **cryptic** | **`9`** | `0.001953` / `0.003906` | **`25`** / `12` | `0.848` / `0.956` | `42.9%` / `31.1%` |
| `tier1_dev` **preformed** | **`16`** | `0.000015` / `0.000031` | `3,276` / `1,638` | `0.636` / `0.717` | `62.2%` / `49.8%` |
| `tier1_dev` **all** | **`25`** | `< 1e-6` / `< 1e-6` | — | **`0.509`** / `0.573` | **`78.8%`** / `68.5%` |
| `tier2_holdout` **cryptic** *(agg.)* | **`8`** | `0.003906` / `0.007812` | **`12`** / `6` | `0.900` / `1.014` | `39.6%` / `28.2%` |
| `tier2_holdout` **preformed** *(agg.)* | **`17`** | `0.000008` / `0.000015` | `6,553` / `3,276` | `0.617` / `0.695` | `64.4%` / `52.2%` |
| `tier2_holdout` **all** *(agg.)* | **`25`** | `< 1e-6` / `< 1e-6` | — | **`0.509`** / `0.573` | **`78.8%`** / `68.5%` |
| **Pooled primary (`Dev + Holdout`)** | **`50`** (`17` cry) | `< 1e-6` (`7.6e-6` cry 1s) | `6,553` (cry 1s) | **`0.360`** / `0.405` | **`96.5%`** / `93.3%` |

> **Confirmatory Holdout Power Guidance:** Exploratory development comparisons across all `48` non-control baselines apply dual `m_paradigm` and `m_global = 48` Holm control. For the one-shot confirmatory `tier2_holdout` evaluation (`n = 25`), pre-register a lean `m = 1–3` champion family so confirmatory power remains near `~75–79%` at $d = 0.5$ without suffering `m_global = 48` power collapse.

### 2.3 Negative Control Protein Policy (`aux_rigid_negatives`)
- **Why Separate From Primary `PR-AUC` Gates:** Absence of a known PDB allosteric ligand is an open-world assumption rather than proof of biological non-allostery; mixing negative proteins into intra-protein `PR-AUC`/`AUROC` gates would confound localization metrics.
- **Size-Matched Dual Defense in `v1.2`:** `aux_rigid_negatives.json` (`n = 14`: `12/14 = 85.7%` strict `Asm1` oligomers + `2` monomers, median **`776.0 aa`**, max RMSD **`0.4394 Å < 0.50 Å`**, `100%` `seq_diffs == 0`, `n_pdbs >= 3`, UniProt `SUBUNIT`-consistent, `0` organic cosolvents, `TM == 0`, `0` ASD/distal BioLiP2 pockets) is paired with native `evalpipe specificity` (`evalpipe 0.5.0`) co-primary **`size_residualized_sep_auroc`** (`Z_spatial ~ 1 + log(N_surf)`), eliminating residual length confounding from both dataset composition and statistical scoring.

---

## 3. Official 4-Target Retention & Dual-Reporting Control Comparison Matrix (`tier3_challenge.json`)

**Policy Mandate:** **ALL FOUR official Challenge Statement targets (`KRAS G12C`, `BCR-ABL1`, `Cardiac Myosin`, `c-Myc / Max`) are strictly RETAINED in `tier3_challenge.json` (`7` total entries: `4` official + `3` scientific controls, preserved verbatim in `v1.2`).** We never discard or silently substitute an official Challenge target; instead, every official target with an inherent structural caveat (`holo_memory`, low-resolution `R3` EM homology, or covalent/orthosteric overlap) is **dual-reported** alongside its paired atomic/empty-apo scientific control:

| Official Challenge Target | Official Entry (`is_control=False`) | Structural Caveat Identified by Audit | Paired Scientific Control (`is_control=True`) | Dual-Reporting Rule (Mandatory in All Reports) | Retained? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. KRAS G12C** (Oncology) | `KRAS_G12C_official`: `4OBE` (`B`, `1.24 Å`, `R1`) → `6OIM` (`MOV`, cryptic `3.672 Å`) | `4OBE` contains `GDP`/`MG` (`2.786 Å`) overlapping 4 covalent-anchor residues of the 21-aa full Sotorasib pocket (WT `GLY12` vs `CYS12`). | *(Dual ground-truth mask inside `KRAS_G12C_official`)*: **14-aa strictly distal Switch-II core** (`0` GDP overlap) alongside 21-aa full pocket. | Always report **both** 21-aa full Sotorasib pocket AND 14-aa strictly distal Switch-II core (`allosteric_residues_distal`). | **YES (Retained)** |
| **2. BCR-ABL1** (Oncology) | `BCR_ABL1_official`: `1OPL` (`A`, `3.42 Å`, `R1`, 451 aa SH3–SH2–Kinase) → `5MO4` (`AY7`, preformed `0.585 Å`) | **`holo_memory_caveat=True`**: raw `1OPL` contains endogenous myristate (`MYR` at `3.290 Å` contacting `16/20 = 80.0%` of pocket; kinked αI-helix `108.52°`) + low X-ray resolution (`3.42 Å`). | (i) `BCR_ABL1_control_empty_apo`: **`2G1T`** (`D`, `1.80 Å`, `R1`, truly myristoyl-empty, extended αI `25.62°`, cryptic `2.593 Å`); (ii) `BCR_ABL1_control_kinase_only`: `1OPL` (`242–513`, 272 aa domain ablation). | Report `1OPL` official alongside `2G1T` empty-apo control (isolating true cryptic discovery from holo memory) and `1OPL` kinase-only ablation (isolating SH3–SH2 regulatory domain coupling). | **YES (Retained)** |
| **3. Cardiac Myosin** (Cardiology) | `MYH7_official_5TBY`: `5TBY` (`A:1–780`, `20.0 Å`, **`R3` Cα-only**, 775 aa) → `6C1H` (`3.90 Å`, `R2`, Myosin-Ib, no Mavacamten) | `5TBY` is a 20.0 Å EM-fitted homology model (`heavy_atom_edge_count=0`, `b_factor_valid=False`); `6C1H` is a different isoform (`Q05096`) lacking Mavacamten. | `MYH7_control_atomic_9I8P`: **`9I8P`** (`A`, `2.601 Å` X-ray `R1`, human `P12883`, 704 aa) → **`9GZ2`** (`2.90 Å` Cryo-EM **`R1`**, `b_factor_valid=False`, `z_b=0.0`, `12` exact `XB2` Mavacamten contacts, preformed `1.812 Å`). | Report `5TBY` strictly under Tier `R3` Cα-only rules (verifying large-protein scalability) AND pair with `9I8P -> 9GZ2` for exact atomic-resolution human Mavacamten validation. | **YES (Retained)** |
| **4. c-Myc / Max** (Oncology, Blind) | `MYC_MAX_blind_1NKP`: `1NKP` (`A+B`, `1.80 Å`, `R1`, 171 aa heterodimer, DNA stripped, 29-aa pre-strip seed) | Blind discovery target (`stratum="blind"`, no holo small-molecule ground truth); RCSB Assembly 1 is a 4-chain heterotetramer (two dimers on DNA). | *(Prospective blind-discovery protocol)*: evaluated via Control 2A surface-decoy specificity, null-model falsification (`N1–N4`), and literature cross-check of known Myc–Max dimerization interface inhibitors. | Retain as primary blind discovery showcase on `1NKP` (`A+B`) with locked 29-aa DNA-contact seed and auto-geodesic hotspot mapping. | **YES (Retained)** |

---

## 4. Locked `v1.2` Manifest SHA-256 Digests, Freeze Governance & Reproducibility

1. **Cryptographic Lock (`4/4 OK` via `uv run evalpipe verify-manifests`):** All four `v1.2` manifests are SHA-256 locked in [manifest_hashes.json](../../data/benchmarks/manifest_hashes.json) and tracked in [data/DATA_MANIFEST.md](../../data/DATA_MANIFEST.md):

| Manifest | Entries | Locked `v1.2` SHA-256 Digest |
| :--- | :---: | :--- |
| `data/benchmarks/tier1_dev.json` | 25 | `72a218183cef192e684a582fd614271b61991bcd00f2d393e0952a1e43a3cb4c` |
| `data/benchmarks/tier2_holdout.json` | 25 | `5098f31175070ef08aa3a3adc59e6401557dee02df4acd6e06725d5fb0a1841a` |
| `data/benchmarks/tier3_challenge.json` | 7 | `2618bf1708e636e20d9e1de304677ee74d559e90d50b90ddd94927caeda6543d` |
| `data/benchmarks/aux_rigid_negatives.json` | 14 | `735dfc7975b3309a9c56b3ad9f3c5cf0ee29620e9d73a061b458ff2ed8d63306` |

2. **Reproducible Construction & Structure Hydration:** The deterministic 8-Gate + `G-E1B..G-E5B` builder lives in [scripts/build_manifests.py](../../scripts/build_manifests.py) (`uv run python scripts/build_manifests.py --help`); all `170` required mmCIF/AlphaFold files are fetched deterministically via `make fetch-structures` ([scripts/fetch_structures.py](../../scripts/fetch_structures.py)). Never overwrite locked `data/benchmarks/*.json` in solver PRs.
3. **Holdout Anti-Peeking Policy:** Develop, tune, and ablate strictly on `tier1_dev` (`n = 25`) and calibrate false-alarm thresholds on `aux_rigid_negatives` (`n = 14`). `tier2_holdout` (`n = 25`) is strictly **one-shot** (`--confirm-one-shot-holdout`) and `tier3_challenge` (`n = 7`) requires `--unlock-tier3`. Historical falsifications and the `v1.0 -> v1.1 -> v1.2` audit rationales are permanently preserved in [experiments/negative_results.md](../../experiments/negative_results.md) (`NR-000`–`NR-007`).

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
