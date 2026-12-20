# Benchmark Target Catalog (RCSB PDB Ground Truth — Locked `v1.3`)

Quantitative structural catalog of the locked **`v1.3` 5-Tier Benchmark Suite (`89` Entries)**—organized cleanly into **Part I** (the `v1.3` Tier 1 Development, Auxiliary Resolution-Matched Rigid Negatives, and Auxiliary Kinase Allostery panels, plus aggregate-only Tier 2 Holdout disclosure) and **Part II** (the Tier 3 Cleveland Clinic Challenge Panel and paired scientific controls)—sourced from the **RCSB Protein Data Bank** (`https://www.rcsb.org/pages/usage-policy`) and codified in [build_manifests.py](../../scripts/build_manifests.py), [benchmark_design_sop.md](../protocol/benchmark_design_sop.md), and [evaluation_protocol.md](../protocol/evaluation_protocol.md) (`evalpipe 0.6.0` / Protocol `v3.5`).

> **Locked `v1.3` Suite Summary (`5/5` SHA-256 Locked, `0 / 1,733` Cross-Tier Leakage, `0 / 731` Within-Tier Redundancy; full gate criteria & digests in [benchmark_design_sop.md](../protocol/benchmark_design_sop.md) and [data/DATA_MANIFEST.md](../../data/DATA_MANIFEST.md)):**
> - **`tier1_dev.json` (`n = 27`):** `17` preformed + **`10` cryptic (`37.0%`)**, `16` oligomeric (`59.3%`), `4` Cryo-EM (`9SHM`, `8EMS`, `7PZR`, `9XYJ`), median **`635.0 aa`** (`156–2,108 aa`), `27/27` unique CATH/Pfam clusters.
> - **`tier2_holdout.json` (`n = 26`, STRICTLY AGGREGATE ONLY):** `17` preformed + **`9` cryptic (`34.6%`)**, `15` oligomeric (`57.7%`), `4` Cryo-EM, median **`635.5 aa`**, `26/26` unique clusters, SHA-256 `55bfc5cbf730409f6cd2d69ae7c91be3502d0dd8b127f1829d3bcfb0078220ce`. *(Individual holdout target IDs, PDB IDs, and UniProt accessions are strictly sealed and never disclosed.)*
> - **`aux_rigid_negatives.json` (`n = 11`):** Resolution- & size-matched multi-study (`>= 2` pubs) `100%`-WT rigid non-allosteric specificity controls (`9/11 = 81.8%` `Asm1` oligomers, median **`808.0 aa`**, max RMSD `0.4737 Å`, **`MWU p = 0.8844`, `AUROC = 0.4832`** vs `tier1_dev`).
> - **`aux_kinase_allostery.json` (`n = 18`):** Peer-reviewed KLIFS/ROAD human Type III/IV allosteric kinases (`3` cryptic + `15` preformed across `5` groups, median **`297.5 aa`**, `0` Tier 3 `P00519` BCR-ABL1 overlap, `0` seq/TM leaks vs primary/rigid tiers).
> - **`tier3_challenge.json` (`n = 7`):** Preserved byte-for-byte verbatim (`4` official Challenge targets + `3` paired empty-apo / atomic controls).

---

## Part I: Locked `v1.3` Tier 1 Development, Specificity & Kinase Generalizability Catalog

### 1. `tier1_dev` Complete Structural Inventory (`n = 27`)

Every entry below satisfies all eight `v1.3` zero-waiver benchmark curation gates (`G-E1`–`G-E8` in [benchmark_design_sop.md](../protocol/benchmark_design_sop.md): `100%` peer-reviewed DOIs across apo, holo, and orthosteric references; soluble `TM == 0`; wild-type ligand-free apo purity; intact `Assembly 1 <= 2,200 aa` stoichiometry parity; symmetric multi-chain cognate mapping; covalent HETATM clustering; non-overlapping per-instance site splitting; and zero within-tier or cross-tier homology leakage). First-author citations are extracted from RCSB primary mmCIF headers.

| # | `v1.3` Target ID | Protein (Organism; UniProt) | Stoich / Method (`Apo / Holo Å`) | $N$ (`aa`) | Stratum (`RMSD`) | Sites / Allo / Ortho | Lig (`Class`) | Verbatim RCSB Primary Citations (`Apo`; `Holo`) |
| :-: | :--- | :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| 1 | `1SUG_1T49_892` | PTP1B (*H. sapiens*; `P18031`) | `A1` / X-ray (`1.95 / 1.90`) | `298` | **Cryptic** (`2.292 Å`) | `1` / `14` / `13` | `892` (Synth.) | Pedersen, A.K. (2004) *Acta Crystallogr. D* (`10.1107/S0907444904015094`); Wiesmann, C. (2004) *Nat. Struct. Mol. Biol.* (`10.1038/nsmb803`) |
| 2 | `1XTT_1VST_GTP` | UPRT (*S. solfataricus*; `Q980Q4`) | **`A4`** / X-ray (`1.80 / 2.80`) | `846` | **Cryptic** (`2.009 Å`) | `4` / `32` / `76` | `GTP` (Endog.) | Arent, S. (2005) *Biochemistry* (`10.1021/bi048041l`); Christoffersen, S. (2009) *J. Mol. Biol.* (`10.1016/j.jmb.2009.08.019`) |
| 3 | `2HIG_6QU3_JJ5` | PFK (*T. brucei*; `O15648`) | **`A4`** / X-ray (`2.40 / 2.35`) | `1,724` | Preformed (`1.874 Å`) | `4` / `68` / `72` | `JJ5` (Synth.) | Martinez-Oyanedel, J. (2007) *J. Mol. Biol.* (`10.1016/j.jmb.2006.10.019`); McNae, I.W. (2021) *Nat. Commun.* (`10.1038/s41467-021-21273-6`) |
| 4 | `4AVA_4AVB_CMP` | Acetyltransferase Pat Rv0998 (*M. tb*; `O05581`) | `A1` / X-ray (`1.698 / 1.80`) | `327` | **Cryptic** (`2.975 Å`) | `1` / `17` / `23` | `CMP` (Endog.) | Lee, H.J. (2012) *Nat. Struct. Mol. Biol.* (`10.1038/NSMB.2318`) |
| 5 | `9SHM_4PCU_SAM` | Cystathionine β-synthase (*H. sapiens*; `P35520`) | **`A2`** / **Cryo-EM** (`2.00` / `3.578` X-ray) | `1,014` | **Cryptic** (`3.351 Å`) | `2` / `32` / `46` | `SAM` (Endog.) | Mohammed, I. (2026) *Nat. Commun.* (`10.1038/s41467-026-73198-7`); Ereno-Orbea, J. (2014) *PNAS* (`10.1073/pnas.1414545111`) |
| 6 | `1YH2_5NGZ_2BG` | UBE2T (*H. sapiens*; `Q9NPD8`) | `A1` / X-ray (`2.00 / 2.40`) | `156` | Preformed (`0.285 Å`) | `1` / `10` / `10` | `2BG` (Synth.) | Sheng, Y. (2012) *Mol. Cell. Proteomics* (`10.1074/mcp.O111.013706`); Morreale, F.E. (2017) *J. Med. Chem.* (`10.1021/acs.jmedchem.7b00147`) |
| 7 | `2BTZ_6LIL_EGX` | PDK2 (*H. sapiens*; `Q15119`) | **`A2`** / X-ray (`2.20 / 1.93`) | `714` | Preformed (`0.943 Å`) | `2` / `16` / `34` *(sec `32`)* | `EGX` (Synth.) | Knoechel, T.R. (2006) *Biochemistry* (`10.1021/BI051402S`); Kang, J. (2020) *BBRC* (`10.1016/j.bbrc.2020.04.102`) |
| 8 | `2QXF_3HL8_BBP` | Exodeoxyribonuclease I `sbcB` (*E. coli*; `P04995`) | `A1` / X-ray (`1.50 / 1.55`) | `433` | Preformed (`0.859 Å`) | `1` / `10` / `11` | `BBP` (Synth.) | Busam, R.D. (2008) *Acta Crystallogr. D* (`10.1107/S090744490706012X`); Lu, D. (2010) *PNAS* (`10.1073/pnas.0909191107`) |
| 9 | `3ZCD_3ZOU_6H6` | FPPS (*P. aeruginosa*; `Q9HWY4`) | **`A2`** / X-ray (`1.55 / 1.55`) | `549` | Preformed (`0.972 Å`) | `2` / `16` / `28` *(sec `12`)* | `6H6` (Synth.) | Schmidberger, J.W. (2015) *Acta Crystallogr. D* (`10.1107/S1399004715001121`) |
| 10 | `6Y2E_7AGA_LZE` | Main Protease Mpro (SARS-CoV-2; `P0DTD1`) | **`A2`** / X-ray (`1.75 / 1.68`) | `612` | Preformed (`1.274 Å`) | `2` / `26` / `28` *(sec `24`)* | `LZE` (Synth.) | Zhang, L. (2020) *Science* (`10.1126/science.abb3405`); Gunther, S. (2021) *Science* (`10.1126/science.abf7945`) |
| 11 | `1VQQ_6Q9N_QLN` | PBP2a `mecA` (MRSA *S. aureus*; `Q93IC2`) | `A1` / X-ray (`1.80 / 2.50`) | `635` | Preformed (`0.717 Å`) | `1` / `5` / `18` | `QLN` (Synth.) | Lim, D. (2002) *Nat. Struct. Biol.* (`PMID:12389036`); Janardhanan, J. (2019) *Antimicrob. Agents Chemother.* (`10.1128/AAC.02637-18`) |
| 12 | `1NB4_2DXS_JTP` | NS5B ΔC21 Polymerase (HCV; `O92972`) | `A1` / X-ray (`2.00 / 2.20`) | `566` | Preformed (`0.822 Å`) | `1` / `16` / `15` | `JTP` (Synth.) | O'Farrell, D. (2003) *J. Mol. Biol.* (`10.1016/S0022-2836(02)01439-0`); Ikegashira, K. (2006) *J. Med. Chem.* (`10.1021/jm0610245`) |
| 13 | `4F91_5URJ_8LS` | Brr2 Helicase (*H. sapiens*; `O75643`) | `A1` / X-ray (`2.697 / 2.75`) | `1,724` | Preformed (`1.009 Å`) | `1` / `20` / `16` | `8LS` (Synth.) | Santos, K.F. (2012) *PNAS* (`10.1073/pnas.1208098109`); Iwatani-Yoshihara, M. (2017) *J. Med. Chem.* (`10.1021/acs.jmedchem.7b00461`) |
| 14 | `8EMS_1EXV_700` | Liver Glycogen Phosphorylase PYGL (*H. sapiens*; `P06737`) | **`A2`** / **Cryo-EM** (`2.65` / `2.40` X-ray) | `1,560` | Preformed (`0.902 Å`) | `2` / `42` / `30` | `700` (Synth.) | Su, C.C. (2023) *Cell Rep.* (`10.1016/j.celrep.2023.112609`); Rath, V.L. (2000) *Chem. Biol.* (`10.1016/S1074-5521(00)00004-1`) |
| 15 | `7PZR_7A8P_R4Q` | Mitochondrial RNA Polymerase POLRMT (*H. sapiens*; `O00411`) | `A1` / **Cryo-EM** (`3.00 / 3.50`) | `935` | **Cryptic** (`2.955 Å`) | `1` / `22` / `6` | `R4Q` (Synth.) | Zhu, X. (2022) *Cell* (`10.1016/j.cell.2022.05.006`); Bonekamp, N.A. (2020) *Nature* (`10.1038/s41586-020-03048-z`) |
| 16 | `9FSK_9FSJ_TJQ` | SMURF1 HECT E3 Ligase (*H. sapiens*; `Q9HCE7`) | `A1` / X-ray (`2.75 / 2.05`) | `371` | **Cryptic** (`2.378 Å`) | `1` / `22` / `7` | `TJQ` (Synth.) | Rothman, A.M.K. (2025) *Cell* (`10.1016/j.cell.2025.03.001`) |
| 17 | `3V55_7AK1_RJH` | MALT1 Paracaspase (*H. sapiens*; `Q9UDY8`) | `A1` / X-ray (`1.81 / 2.507`) | `368` | **Cryptic** (`2.338 Å`) | `1` / `20` / `19` | `RJH` (Synth.) | Wiesmann, C. (2012) *J. Mol. Biol.* (`10.1016/j.jmb.2012.02.018`); Pissot Soldermann, C. (2020) *J. Med. Chem.* (`10.1021/acs.jmedchem.0c01245`) |
| 18 | `4M5X_5N9R_8RN` | USP7 Deubiquitinase (*H. sapiens*; `Q93009`) | `A1` / X-ray (`2.187 / 2.23`) | `339` | **Cryptic** (`2.313 Å`) | `1` / `18` / `14` | `8RN` (Synth.) | Molland, K. (2014) *Acta Crystallogr. F* (`10.1107/S2053230X14002519`); Gavory, G. (2018) *Nat. Chem. Biol.* (`10.1038/nchembio.2528`) |
| 19 | `1YGY_3DC2_SER` | D-3-PGDH SerA (*M. tb*; `P9WNX3`) | **`A4`** / X-ray (`2.30 / 2.70`) | `2,108` | **Cryptic** (`2.188 Å`) | **`4` / `48`** / `48` | `SER` (Endog.) | Dey, S. (2005) *J. Biol. Chem.* (`10.1074/jbc.M414489200`); Dey, S. (2008) *Biochemistry* (`10.1021/bi800212b`) |
| 20 | `1NH7_1NH8_HIS` | ATP-PRTase HisG (*M. tb*; `P9WMN1`) | **`A2`** / X-ray (`2.70 / 1.80`) | `548` | Preformed (`0.928 Å`) | `2` / `14` / `32` | `HIS` (Endog.) | Cho, Y. (2003) *J. Biol. Chem.* (`10.1074/jbc.M212124200`) |
| 21 | `5DTI_1N5M_GMN` | Acetylcholinesterase (*M. musculus*; `P21836`) | **`A2`** / X-ray (`2.003 / 2.20`) | `1,068` | Preformed (`0.796 Å`) | `2` / `10` / `30` | `GMN` (Synth.) | Katz, F.S. (2015) *ChemBioChem* (`10.1002/cbic.201500348`); Bourne, Y. (2003) *EMBO J.* (`10.1093/emboj/cdg005`) |
| 22 | `7PND_7POQ_7WK` | Fragilysin BFT-3 (*B. fragilis*; `O86049`) | **`A2`** / X-ray (`1.85 / 1.85`) | `700` | Preformed (`0.664 Å`) | `2` / `24` / `10` | `7WK` (Synth.) | Jimenez-Alesanco, A. (2022) *Protein Sci.* (`10.1002/pro.4427`) |
| 23 | `1E2X_1H9G_COA` | Fatty Acid Regulator FadR (*E. coli*; `P0A8V6`) | **`A2`** / X-ray (`2.00 / 2.10`) | `444` | Preformed (`1.079 Å`) | `2` / **`54`** / `47` | `COA` (Endog.) | Van Aalten, D.M.F. (2000) *EMBO J.* (`10.1093/EMBOJ/19.19.5167`); Van Aalten, D.M.F. (2001) *EMBO J.* (`10.1093/EMBOJ/20.8.2041`) |
| 24 | `9XYJ_9XYH_A1CRQ` | Mitochondrial ClpP Protease (*H. sapiens*; `Q16740`) | **`A7`** / **Cryo-EM** (`3.20 / 3.40`) | `1,146` | **Cryptic** (`2.732 Å`) | `7` / `105` / `92` | `A1CRQ` (Synth.) | Goncalves, M.M. (2026) *Nat. Commun.* (`10.1038/s41467-026-78140-5`) |
| 25 | `1WCF_5KDF_6RU` | Inorganic Pyrophosphatase (*M. tb*; `P9WI55`) | **`A6`** / X-ray (`1.54 / 2.45`) | `972` | Preformed (`1.275 Å`) | `6` / `60` / `54` | `6RU` (Synth.) | Benini, S. (2011) *Acta Crystallogr. F* (`10.1107/S1744309111023323`); Pang, A.H. (2016) *ACS Chem. Biol.* (`10.1021/acschembio.6b00510`) |
| 26 | `1YFE_1FUQ_SIF` | Fumarate Hydratase Class II FumC (*E. coli*; `P05042`) | **`A4`** / X-ray (`2.19 / 2.00`) | `1,828` | Preformed (`1.785 Å`) | `4` / `24` / `80` | `SIF` (Synth.) | Weaver, T. (2005) *Acta Crystallogr. D* (`10.1107/S0907444905024194`); Weaver, T. (1996) *Biochemistry* (`10.1021/bi9614702`) |
| 27 | `5IL2_9RS1_A1JI8` | METTL3–METTL14 Methyltransferase (*H. sapiens*; `Q86U44`) | **`A1B1`** / X-ray (`1.606 / 1.73`) | `487` | Preformed (`1.433 Å`) | `1` / `18` / `20` | `A1JI8` (Synth.) | Wang, X. (2016) *Nature* (`10.1038/nature18298`); Corbeski, I. (2026) *ACS Bio Med Chem Au* (`10.1021/acsbiomedchemau.5c00184`) |

### 2. `aux_rigid_negatives` Resolution- & Size-Matched Multi-Study Specificity Panel (`n = 11`)

Every rigid negative satisfies canonical wild-type sequence parity with zero terminal grace (`seq_diffs == 0`), `>= 3` PDB depositions across **`>= 2` independent peer-reviewed publications**, UniProt `SUBUNIT`-consistent `Assembly 1` stoichiometry, soluble `TM == 0`, strict metals-only purity (`0` organic cosolvents, buffers, or oligosaccharides), zero conformational toxins/serpins, zero ROAD/ASD/distal BioLiP2 sites, zero intra-panel or cross-tier homology leaks (`11/11` unique clusters), max full-chain Kabsch Cα RMSD `0.4737 Å < 0.50 Å`, **`9/11` (`81.8%`) `Asm1` oligomers**, **median `808.0 aa`**, and **eliminated X-ray resolution confounder vs `tier1_dev`** (`MWU p = 0.8844`, `AUROC = 0.4832`; `tier1_dev` med `2.00 Å` vs rigid med `2.20 Å`):

| # | `v1.3` Target ID | Protein (UniProt) | `Asm1` | $N$ (`aa`) | Res (`Å`) | `nPDB` (`Pubs`) | RMSD (`Å`) | Verbatim RCSB Primary Citation (`DOI`, `PMID`) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `RIGID_1AVK_P46881` | *E. coli* Copper Amine Oxidase (`P46881`) | `A2` | `1,240` | `2.20` | `106` (`5`) | `0.4571` | Wilce, M.C. (1997) *Biochemistry* (`10.1021/bi971797i`, `PMID:9405045`) |
| 2 | `RIGID_1FTR_Q49610` | *M. kandleri* Formylmethanofuran:H4MPT formyltransferase (`Q49610`) | `A4` | `1,184` | `1.70` | `3` (`2`) | `0.4357` | Ermler, U. (1997) *Structure* (`10.1016/S0969-2126(97)00219-0`, `PMID:9195883`) |
| 3 | `RIGID_9HS0_Q89EJ6` | *B. diazoefficiens* Copper-containing nitrite reductase (`Q89EJ6`) | `A3` | `1,005` | `1.30` | `27` (`3`) | `0.3094` | Ramirez, C.S. (2025) *Arch. Biochem. Biophys.* (`10.1016/j.abb.2025.110467`, `PMID:40381977`) |
| 4 | `RIGID_3TH7_P05089` | Human Arginase-1 (`P05089`) | `A3` | `942` | `2.10` | `60` (`5`) | `0.2853` | D'Antonio, E.L. (2011) *Biochemistry* (`10.1021/bi201101t`, `PMID:21870783`) |
| 5 | `RIGID_1P5H_O06644` | *O. formigenes* Formyl-CoA transferase (`O06644`) | `A2` | `854` | `2.20` | `13` (`3`) | `0.4419` | Ricagno, S. (2003) *EMBO J.* (`10.1093/emboj/cdg333`, `PMID:12839984`) |
| 6 | `RIGID_1KUU_O27099` | *M. thermautotrophicus* IMP cyclohydrolase (`O27099`) | `A4` | `808` | `2.20` | `4` (`2`) | `0.3088` | Saridakis, V. (2002) *Proteins* (`10.1002/prot.10147`, `PMID:12012346`) |
| 7 | `RIGID_1N0J_P04179` | Human mitochondrial Mn-SOD2 (`P04179`) | `A4` | `792` | `2.20` | `48` (`4`) | `0.4737` | Borgstahl, G.E. (1992) *Cell* (`10.1016/0092-8674(92)90270-M`, `PMID:1394426`) |
| 8 | `RIGID_4D8G_O84835` | *C. trachomatis* NrdB ribonucleotide reductase R2 (`O84835`) | `A2` | `660` | `1.75` | `6` (`4`) | `0.4394` | Dassama, L.M. (2012) *J. Am. Chem. Soc.* (`10.1021/ja211314p`, `PMID:22242660`) |
| 9 | `RIGID_1QAE_P13717` | *S. marcescens* WT Extracellular Endonuclease (`P13717`) | `A2` | `480` | `2.05` | `5` (`3`) | `0.2059` | Miller, M.D. (1999) *J. Mol. Biol.* (`10.1006/jmbi.1999.2729`, `PMID:10329193`) |
| 10 | `RIGID_1D2K_P0CB51` | *C. immitis* Endochitinase 1 (`P0CB51`) | `A1` | `392` | `2.20` | `4` (`2`) | `0.4563` | Hollis, T. (2000) *Protein Sci.* (`PMID:10752616`) |
| 11 | `RIGID_1O8I_P11073` | *D. chrysanthemi* Pectate Lyase C (`P11073`) | `A1` | `352` | `2.20` | `15` (`2`) | `0.3085` | Herron, S.R. (2003) *J. Biol. Chem.* (`10.1074/JBC.M209306200`, `PMID:12540845`) |

### 3. `aux_kinase_allostery` Kinome Generalizability Panel (`n = 18`)

Strictly segregated from canonical superfamily-unique tiers (`0` Tier 3 `P00519` BCR-ABL1 overlap; `0` seq/TM leaks vs primary/rigid tiers), spanning `18` unique human protein kinases (`3` cryptic + `15` preformed; `TK` 8, `CMGC` 6, `CAMK` 2, `STE` 1, `Other` 1; Type III back-pocket & Type IV distal allosteric modulators; apo resolution `1.32–2.75 Å`, med `2.00 Å`; length `250–438 aa`, med `297.5 aa`):

| # | `v1.3` Target ID | Human Kinase (`KLIFS Group`; UniProt) | Res (`Apo / Holo Å`) | $N$ (`aa`) | Stratum (`RMSD`) | Sites / Allo / Ortho | Lig (Type) | Verbatim RCSB Primary Citations (`Apo`; `Holo`) |
| :-: | :--- | :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| 1 | `KIN_p38a_4E5B_4FA2_GG5` | p38α (`CMGC`; `Q16539`) | `2.00 / 2.00` | `324` | Preformed (`1.845 Å`) | `1` / `15` / `8` | `GG5` (Type IV) | Tzarum, N. (2012) *J. Mol. Biol.* (`10.1016/j.jmb.2012.10.007`); Watterson, D.M. (2013) *PLoS One* (`10.1371/journal.pone.0066226`) |
| 2 | `KIN_ERK2_2Y9Q_6NBS_KJ4` | ERK2 (`CMGC`; `P28482`) | `1.55 / 1.90` | `350` | Preformed (`0.496 Å`) | `1` / `9` / `11` | `KJ4` (Type IV) | Garai, A. (2012) *Sci. Signal.* (`10.1126/SCISIGNAL.2003004`); Sammons, R.M. (2019) *ACS Chem. Biol.* (`10.1021/acschembio.9b00093`) |
| 3 | `KIN_CDK2_1HCL_6Q4K_HHW` | CDK2 (`CMGC`; `P24941`) | `1.80 / 1.06` | `294` | Preformed (`0.378 Å`) | `2` / `13` / `20` | `HHW` (Type IV) | Schulze-Gahmen, U. (1996) *J. Med. Chem.* (`10.1021/jm960402a`); Wood, D.J. (2019) *J. Med. Chem.* (`10.1021/acs.jmedchem.9b00304`) |
| 4 | `KIN_CK2a1_1NA7_5CU4_54S` | CK2α1 (`CMGC`; `P68400`) | `2.40 / 1.56` | `326` | Preformed (`1.849 Å`) | `1` / `23` / `11` | `54S` (Type III) | Pechkova, E. (2003) *Acta Crystallogr. D* (`10.1107/S0907444903018900`); Brear, P. (2016) *Chem. Sci.* (`10.1039/c6sc02335e`) |
| 5 | `KIN_CK2a2_8QF1_9QAB_RA7` | CK2α2 (`CMGC`; `P19784`) | `1.32 / 0.95` | `323` | Preformed (`0.546 Å`) | `2` / `10` / `11` | `RA7` (Type III) | Werner, C. (2023) *Kinases Phosphatases* (`10.3390/kinasesphosphatases1040018`); Werner, C. (2026) *Kinases Phosphatases* (`10.3390/kinasesphosphatases4010001`) |
| 6 | `KIN_GSK3B_1GNG_4PTG_2WG` | GSK3β (`CMGC`; `P49841`) | `2.60 / 2.361` | `349` | Preformed (`1.288 Å`) | `1` / `18` / `11` | `2WG` (Type III) | Bax, B. (2001) *Structure* (`10.1016/S0969-2126(01)00679-7`); Sivaprakasam, P. (2015) *BMCL* (`10.1016/j.bmcl.2015.03.046`) |
| 7 | `KIN_MAP2K7_6YFZ_6YG2_1E8` | MAP2K7 (`STE`; `O14733`) | `1.90 / 2.00` | `296` | **Cryptic** (`2.043 Å`) | `1` / `16` / `17` | `1E8` (Type III) | Schroder, M. (2020) *Cell Chem. Biol.* (`10.1016/j.chembiol.2020.07.014`) |
| 8 | `KIN_BTK_1K2P_6X3N_5WE` | BTK (`TK`; `Q06187`) | `2.10 / 1.95` | `258` | **Cryptic** (`2.388 Å`) | `1` / `8` / `11` | `5WE` (Type IV) | Mao, C. (2001) *J. Biol. Chem.* (`10.1074/jbc.M104828200`); Liu, J. (2020) *BMCL* (`10.1016/j.bmcl.2020.127390`) |
| 9 | `KIN_EGFR_1M14_5D41_57N` | EGFR (`TK`; `P00533`) | `2.60 / 2.31` | `307` | **Cryptic** (`2.597 Å`) | `1` / `19` / `14` | `57N` (Type III, EAI045) | Stamos, J. (2002) *J. Biol. Chem.* (`10.1074/jbc.M207135200`); Jia, Y. (2016) *Nature* (`10.1038/nature17960`) |
| 10 | `KIN_IGF1R_1M7N_3LW0_CCX` | IGF1R (`TK`; `P08069`) | `2.70 / 1.79` | `299` | Preformed (`1.828 Å`) | `1` / `21` / `11` *(sec `14`)* | `CCX` (Type IV) | Munshi, S. (2002) *J. Biol. Chem.* (`10.1074/jbc.M205580200`); Heinrich, T. (2010) *ACS Med. Chem. Lett.* (`10.1021/ml100044h`) |
| 11 | `KIN_SYK_1XBA_3VF9_477` | SYK (`TK`; `P43405`) | `2.00 / 2.30` | `266` | Preformed (`0.532 Å`) | `1` / `13` / `11` | `477` (Type III) | Atwell, S. (2004) *J. Biol. Chem.* (`10.1074/jbc.M409792200`); McLean, L.R. (2012) *BMCL* (`10.1016/j.bmcl.2012.03.016`) |
| 12 | `KIN_FGFR4_4TYG_6JPE_BYU` | FGFR4 (`TK`; `P22455`) | `2.40 / 1.601` | `293` | Preformed (`1.260 Å`) | `1` / `23` / `11` | `BYU` (Type III) | Lesca, E. (2014) *J. Mol. Biol.* (`10.1016/j.jmb.2014.09.004`); Rezende Miranda, R. (2020) *J. Med. Chem.* (`10.1021/acs.jmedchem.0c00044`) |
| 13 | `KIN_MET_3Q6U_3F66_IHX` | MET (`TK`; `P08581`) | `1.60 / 1.40` | `287` | Preformed (`1.445 Å`) | `1` / `14` / `11` | `IHX` (Type III) | Rickert, K.W. (2011) *J. Biol. Chem.* (`10.1074/jbc.M110.204404`); Porter, J. (2009) *BMCL* (`10.1016/j.bmcl.2008.11.062`) |
| 14 | `KIN_CHK1_1IA8_3JVR_AGX` | CHK1 (`CAMK`; `O14757`) | `1.70 / 1.76` | `272` | Preformed (`1.136 Å`) | `1` / `12` / `11` | `AGX` (Type IV) | Chen, P. (2000) *Cell* (`10.1016/S0092-8674(00)80704-7`); Vanderpool, D. (2009) *Biochemistry* (`10.1021/bi900258v`) |
| 15 | `KIN_AurA_9KS6_5ORO_A5H` | Aurora A (`Other`; `O14965`) | `2.75 / 2.12` | `250` | Preformed (`0.690 Å`) | `1` / `8` / `8` | `A5H` (Type IV) | Ling, H. (2025) *J. Am. Chem. Soc.* (`10.1021/jacs.4c18006`); McIntyre, P.J. (2017) *ACS Chem. Biol.* (`10.1021/acschembio.7b00537`) |
| 16 | `KIN_SRC_1FMK_1Y57_MPZ` | c-Src (`TK`; `P12931`) | `1.50 / 1.91` | `438` | Preformed (`1.123 Å`) | `1` / `16` / `11` | `MPZ` (Type III) | Xu, W. (1997) *Nature* (`10.1038/385595a0`); Cowan-Jacob, S.W. (2005) *Structure* (`10.1016/j.str.2005.03.012`) |
| 17 | `KIN_INSR_1IRK_3EKN_GS3` | Insulin Receptor (`TK`; `P06213`) | `2.10 / 2.20` | `303` | Preformed (`1.078 Å`) | `1` / `18` / `13` | `GS3` (Type IV) | Hubbard, S.R. (1994) *Nature* (`10.1038/372746a0`); Chamberlain, S.D. (2009) *BMCL* (`10.1016/j.bmcl.2008.11.077`) |
| 18 | `KIN_AMPKa2_2H6D_6B1U_CG7` | AMPKα2 (`CAMK`; `P54646`) | `1.85 / 2.77` | `256` | Preformed (`1.029 Å`) | `1` / `11` / `10` | `CG7` (Type IV) | Littler, D.R. (2010) *Acta Crystallogr. F* (`10.1107/S1744309109052543`); Ngoei, K.R.W. (2018) *Cell Chem. Biol.* (`10.1016/j.chembiol.2018.03.008`) |

---

## Part II: Tier 3 Challenge Panel (`n = 7`) & Dual-Reporting Controls

### 4. Master Comparison & Qubit-Scaling Matrix

| Target (Disease Area) | Role | PDB ID | Method, Res. & Tier | Chains (Primary Catalytic Unit) | Resolved $N$ (Primary Unit / Total Cα) | 1-to-1 Qubits | Tier 5B Early-FTQC Log-Encoding ($\lceil\log_2 N\rceil$) | Tier 5A NISQ Coarse-Grained ($K \le 16$) | Bound Ligands (Non-Solvent) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **KRAS G12C** (Oncology) | Apo Input | `4OBE` | X-ray, 1.24 Å (**`R1`**) | `B` (WT `GLY12`, 170 aa; homodimer `A, B`) | **170** / 339 | 170 | **8 qubits** | $K \le 16$ hw-q | `GDP`, `MG` *(strip)* |
| **KRAS G12C** (Oncology) | Holo Val. | `6OIM` | X-ray, 1.65 Å (**`R1`**) | `A` (GTPase KRas, UniProt `P01116`) | **167** / 167 | 167 | **8 qubits** | $K \le 16$ hw-q | **`MOV` (Sotorasib / AMG 510)**, `GDP`, `MG` |
| **BCR-ABL1** (Oncology) | Apo Input (`holo_memory_caveat=True`) | `1OPL` | X-ray, 3.42 Å (**`R1`**) | `A` (SH3-SH2-Kinase, `P00519`, 451 aa; + kinase-only `242–513`) | **451** / 816 | 451 | **9 qubits** | $K \le 16$ hw-q | `MYR` (Myristate), `P16` *(strip)* |
| **BCR-ABL1** (Oncology) | Paired Apo Control (Empty Pocket) | **`2G1T`** | X-ray, 1.80 Å (**`R1`**) | `D` (Human `P00519` kinase domain `226–502`, truly myristoyl-empty, αI `25.62°`; 4 kinase chains `A–D` + peptides `E–H`) | **277** / 1,130 | 277 | **9 qubits** | $K \le 16$ hw-q | *(Myristoyl-empty control)* |
| **BCR-ABL1** (Oncology) | Holo Val. | `5MO4` | X-ray, 2.17 Å (**`R1`**) | `A` (ABL1 T334I/D382N, `P00519`, Isoform IB `+19 AA`) | **429** / 429 | 429 | **9 qubits** | $K \le 16$ hw-q | **`AY7` (Asciminib / ABL001)**, `NIL` (Nilotinib) |
| **Cardiac Myosin** (Cardiology) | Apo Input (Legacy EM) | `5TBY` | EM Homology, 20.0 Å (**`R3` Cα-only**) | `A` motor `1–780` (**775 aa**; full `A, B` 954/950 Cα/head) + `C–F` | **775** (motor) / 2,528 | 775 | **10 qubits** | $K \le 16$ hw-q | *(None; `heavy_atom_edge_count=0`, `b_factor_valid=False`, `z_b=0.0`)* |
| **Cardiac Myosin** (Cardiology) | Holo Val. (Legacy EM) | `6C1H` | Cryo-EM, 3.90 Å (**`R2`**) | `P` (Myosin-Ib `Q05096`, 729 aa) + `R` (CaM) + `A–E` (Actin) | **729** / 2,752 | 729 | **10 qubits** | $K \le 16$ hw-q | `ADP`, `MG` on Actin (`b_factor_valid=False`; no Mavacamten) |
| **Cardiac Myosin** (Cardiology) | Paired Atomic Apo Control | **`9I8P`** | X-ray, 2.601 Å (**`R1`**) | `A` (Human `P12883` β-cardiac myosin motor `30–780`, 704 aa) | **704** / 704 | 704 | **10 qubits** | $K \le 16$ hw-q | *(Preformed `1.812 Å` vs `9GZ2`)* |
| **Cardiac Myosin** (Cardiology) | Paired Atomic Holo Val. | **`9GZ2`** | Cryo-EM, 2.90 Å (**`R1`**, `b_factor_valid=False`) | `A` (Human `P12883` β-cardiac myosin motor `3–796`, 764 aa + **`XB2`**) | **764** / 764 | 764 | **10 qubits** | $K \le 16$ hw-q | **`XB2` (Mavacamten, `12` exact contacts)**; `b_factor_valid=False`, `z_b=0.0` |
| **c-Myc / Max** (Oncology) | Blind Target | `1NKP` | X-ray, 1.80 Å (**`R1`**) | `A` (Myc `897–984→P01106`, 88 aa) + `B` (Max `202–284→P61244`, 83 aa) + DNA `F–J` | **171** (dimer `A+B`) / 335 | 171 | **8 qubits** | $K \le 16$ hw-q | *(DNA duplex `F–J` stripped; locked pre-strip seed = **`29`** DNA-contacting residues `≤ 4.5 Å`)* |

> **Key Architectural Implication for Quantum Circuit Design (Protocol `v3.5` Hardware Tiers):**
> - **1-to-1 residue-to-qubit mapping** requires **167 to 775+ qubits** per catalytic domain—exceeding current NISQ coherence limits without coarse-graining.
> - **Tier 5B Early-FTQC (Full-$N$ Log-Encoded Circuits):** Amplitude/log-encoding ($\lceil \log_2 N \rceil$ qubits) fits **every Tier 3 catalytic domain in 8 to 10 qubits** (and all `27` `v1.3` `tier1_dev` targets up to `2,108 aa` in $\le 12$ qubits), classified under **Tier 5B Early-FTQC** due to deep gate-synthesis overhead for heterogeneous Hamiltonians.
> - **Tier 5A NISQ ($K \le 16$ Coarse-Grained Blocks):** Compressing $N$ residues into **$K \le 16$** dynamic blocks enables near-term **1-to-1 NISQ spin-network / XY / ENAQT circuits** on AWS Braket and Classiq, directly addressing Challenge Secondary Objective #2 (Scalability via Coarse-Graining; [challenge_statement_and_scope.md](challenge_statement_and_scope.md) §2.2).

---

### 5. Tier 3 Exact Ground-Truth Pocket Contact Maps (≤ 4.5 Å Heavy-Atom Cutoff)

#### 5.1 KRAS G12C (`4OBE` → `6OIM`)
- **Orthosteric Active Site (`GDP` in `6OIM`, Chain `A`, 18 residues):**
  `11, 12, 13, 14, 15, 16, 17, 18, 28, 30, 32, 116, 117, 119, 120, 145, 146, 147`
  *(P-loop 11–18, Switch-I 28–32, NKXD guanine motif 116–120, SAK motif 145–147)*
- **Cryptic Allosteric Switch-II Pocket (`MOV` = Sotorasib / AMG 510 in `6OIM`, Chain `A`, dual 21-aa full & 14-aa distal Switch-II, `3.672 Å` cryptic shift):**
  `9, 10, 11, 12, 13, 16, 34, 58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103`
  *(Covalent anchor Cys12 + Switch-II loop/α2 helix 58–72 + α3 helix 95–103; 14-aa distal non-overlapping allosteric core = `58–63, 68, 69, 72, 95, 96, 99, 100, 103`)*
- **Modeling Note:** In `4OBE` (Chain `B`, 170 aa, WT `GLY12`, Tier `R1`), strip `GDP`/`MG` so the Switch-II pocket is closed/cryptic (`3.672 Å` holo shift) at input.

#### 5.2 BCR-ABL1 (`1OPL` → `5MO4`)
- **Orthosteric ATP-Binding Site (`NIL` = Nilotinib in `5MO4`, Chain `A`, 26 residues):**
  `267, 272, 275, 288, 289, 290, 304, 305, 308, 309, 312, 317, 318, 332, 334, 336, 337, 340, 373, 378, 380, 389, 398, 399, 400, 401`
  *(Includes gatekeeper Thr334Ile, DFG motif 398–401, hinge 336–340)*
- **Distal Myristoyl Allosteric Pocket (`AY7` = Asciminib / ABL001 in `5MO4`, Chain `A`, 20 residues, preformed `0.585 Å`, Isoform IB `+19 AA`):**
  `351, 356, 359, 360, 363, 448, 451, 452, 453, 454, 456, 481, 482, 483, 484, 487, 512, 521, 525, 529`
  *(C-lobe helices αE, αF, αH, αI—zero residue overlap with the ATP site)*
- **Modeling Note:** `1OPL` (Chain `A`, 451 aa, Tier `R1`) contains endogenous myristate (`MYR`) and ATP inhibitor (`P16`). Strip `MYR`/`P16` per Challenge Scope and flag **`holo_memory_caveat=True`** (kinked αI-helix at `108.52°`). Pair with truly myristoyl-empty human `P00519` apo control **`2G1T`** (`Chain D`, `277 aa`, `1.80 Å` X-ray, Tier `R1`, extended αI-helix `25.62°`, cryptic `2.593 Å` shift) plus a **`1OPL` kinase-only (`242–513`)** ablation.

#### 5.3 Cardiac Myosin (`5TBY` → `6C1H`, Paired with Atomic `9I8P` → `9GZ2`) — Resolution Guardrails
- **`5TBY` (Legacy EM Input — Tier `R3` Cα-Only):** 20.0 Å EM-fitted homology model of human β-cardiac heavy meromyosin interacting-heads motif (IHM). Modeling the single catalytic motor domain (**`Chain A`, residues `1–780`, `775 aa`**; full `Chain A` head is `954 aa`) keeps scope within the catalytic domain under strict **Tier `R3` Cα-only** rules (`heavy_atom_edge_count = 0`, `b_factor_valid = False`, `z_b = 0.0`).
- **`6C1H` (Legacy Validation Entry — Tier `R2`):** 3.90 Å Cryo-EM structure of actin-bound Myosin-Ib (`Chain P`, 729 aa, `b_factor_valid = False`, no bound Mavacamten ligand).
- **Paired Atomic Human Controls (RCSB-Verified):** Tier 3 pairs `5TBY`/`6C1H` with **Tier `R1`** atomic apo **`9I8P`** (`Chain A`, `704 aa`, `2.601 Å` X-ray, preformed `1.812 Å`) → **`9GZ2`** (`Chain A`, `764 aa`, `2.90 Å` Cryo-EM, `b_factor_valid = False`, **`12` exact `XB2` Mavacamten contacts**).

#### 5.4 c-Myc / Max (`1NKP`) — Blind Discovery Target
- **Structure:** 1.80 Å X-ray crystal structure (**Tier `R1`**) of the Myc (`A`, 88 aa) / Max (`B`, 83 aa) bHLH-LZ heterodimer bound to E-box DNA (`F–J`), SIFTS-mapped `A:897–984 → P01106` and `B:202–284 → P61244`.
- **Modeling Strategy (Locked):** Use heterodimer `Chain A + Chain B` (**171 aa**, 8 log-qubits) with DNA `F–J` stripped. The locked pre-strip orthosteric seed consists of the **`29` DNA-contacting residues (`≤ 4.5 Å`)**, evaluated with **auto-geodesic clustering** along the HLH–leucine-zipper dimerization interface.

---

### 6. Tier 3 Primary-Unit & Paired-Control Cα Elastic Network Contact Graph Statistics

Computed directly from the local Tier 3 mmCIF files (`data/structures/pdb_0000*.cif` and `data/benchmarks/structures/pdb_0000*.cif`, hydrated via `make fetch-structures`) using `evalpipe.hygiene.load_and_clean_structure` (Euclidean Cα contact graph at `≤ 8 / 10 / 12 Å`):

| PDB ID (Locked Unit) | Nodes ($N$) | Edges @ 8 Å (Mean Deg.) | Edges @ 10 Å (Mean Deg.) | Edges @ 12 Å (Mean Deg.) | Connected @ 8 Å / 10 Å |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4OBE` (`B`, KRAS apo) | 170 | 813 (9.56) | 1,467 (17.26) | 2,412 (28.38) | 1 / 1 |
| `6OIM` (`A`, KRAS holo) | 167 | 796 (9.53) | 1,460 (17.49) | 2,372 (28.41) | 1 / 1 |
| `1OPL` (`A`, ABL1 apo) | 451 | 2,099 (9.31) | 3,904 (17.31) | 6,429 (28.51) | 1 / 1 |
| `2G1T` (`D`, ABL1 empty-apo ctrl) | 277 | 1,265 (9.13) | 2,346 (16.94) | 3,898 (28.14) | 1 / 1 |
| `5MO4` (`A`, ABL1 holo) | 429 | 1,999 (9.32) | 3,676 (17.14) | 6,015 (28.04) | 1 / 1 |
| `5TBY` (`A:1–780`, Myosin-7 motor)* | 775 | 3,417 (8.82) | 6,090 (15.72) | 10,205 (26.34) | 1 / 1 |
| `6C1H` (`P`, Myosin-Ib) | 729 | 3,426 (9.40) | 6,246 (17.14) | 10,469 (28.72) | 1 / 1 |
| `9I8P` (`A`, Myosin-7 atomic apo ctrl) | 704 | 3,323 (9.44) | 6,133 (17.42) | 10,443 (29.67) | 1 / 1 |
| `9GZ2` (`A`, Myosin-7 atomic holo ctrl) | 764 | 3,641 (9.53) | 6,716 (17.58) | 11,280 (29.53) | 1 / 1 |
| `1NKP` (`A+B`, Myc–Max heterodimer) | 171 | 748 (8.75) | 1,241 (14.51) | 1,851 (21.65) | 1 / 1 |

*\*`5TBY` scope clarification: the locked Tier 3 catalytic motor unit is `Chain A` residues `1–780` (`N = 775 aa`); profiling the full `Chain A` head including the lever arm (`6–959`, `N = 954 aa`) yields `4,104` edges (`8.60` deg) at `8 Å`, `7,040` (`14.76`) at `10 Å`, and `11,440` (`23.98`) at `12 Å` (`1 / 1` connected). All 10 locked primary and control units form a single connected component even at an 8 Å Cα cutoff, with sparse average degree `8.75–9.56` at 8 Å—ideal sparsity $d = O(10)$ for Hamiltonian simulation and CTQW Trotterization.*

---

### 7. Structure Hydration & Provenance

All required mmCIF and AlphaFold `v6` structure files across the locked `v1.3` 5-tier suite (including offline reference anchors `1S1M`, `2QLL`, and `31GZ`) are fetched deterministically via `make fetch-structures` ([fetch_structures.py](../../scripts/fetch_structures.py)) and verified via `uv run evalpipe verify-manifests` (`5/5 OK`). See [data/DATA_MANIFEST.md](../../data/DATA_MANIFEST.md) for exact file counts, MiB footprints, and reconstruction commands.
