# Benchmark Target Structural Dossier (RCSB PDB Ground Truth — Locked `v1.2`)

Quantitative structural inventory of the locked **`v1.2` 4-Tier Benchmark Suite (`71` Entries)** — covering **`tier1_dev` (`n = 25`)**, **`aux_rigid_negatives` (`n = 14`)**, **`tier3_challenge` (`n = 7` official Cleveland Clinic Challenge targets + paired atomic/empty-apo controls)**, and strictly **aggregate-only** certification statistics for the sealed **`tier2_holdout` (`n = 25`)** — downloaded directly from the **RCSB Protein Data Bank** (`https://www.rcsb.org/pages/usage-policy`) and codified in [build_manifests.py](../../scripts/build_manifests.py), [benchmark_design_sop.md](../protocol/benchmark_design_sop.md), and [evaluation_protocol.md](../protocol/evaluation_protocol.md) (`evalpipe 0.5.0` / Protocol `v3.4`).

> **Locked `v1.2` Benchmark Context (`71` Total Entries, `4/4` SHA-256 Locked, `0 / 1,773` Cross-Tier Leakage):**
> - **`tier1_dev.json` (`n = 25`):** `16` preformed + `9` cryptic (`36.0%`), `14` oligomeric (`56.0%`: `1` `A6`, `3` `A4`, `10` `A2`), `3` Cryo-EM (`9SHM`, `8EMS`, `7PZR`), median **`612.0 aa`** (`156–2,108 aa`), `100%` soluble (`TM == 0`), WT ligand-free apo, peer-reviewed DOI, stoichiometry-matched `Assembly 1 <= 2,200 aa`.
> - **`tier2_holdout.json` (`n = 25`, STRICTLY AGGREGATE ONLY):** `17` preformed + `8` cryptic (`32.0%`), `13` oligomeric (`52.0%`), `3` Cryo-EM, median **`549.0 aa`**, `min_allo_res >= 6`, SHA-256 `5098f31175070ef08aa3a3adc59e6401557dee02df4acd6e06725d5fb0a1841a`. *(Individual holdout target IDs, PDB IDs, and UniProt accessions are strictly sealed and never disclosed.)*
> - **`tier3_challenge.json` (`n = 7`):** `4` official Challenge Statement targets (`4OBE`, `1OPL`, `5TBY`, `1NKP`) + `3` paired leakage-free / atomic controls (`2G1T`, `1OPL` kinase-only, `9I8P`→`9GZ2`), preserved verbatim.
> - **`aux_rigid_negatives.json` (`n = 14`):** Size-matched `100%`-WT rigid non-allosteric specificity controls (`12/14 = 85.7%` strict `Asm1` oligomers + `2` monomers, median **`776.0 aa`**, range `130–1,356 aa`, max full-chain Kabsch Cα RMSD **`0.4394 Å < 0.50 Å`**, `seq_diffs == 0`, `n_pdbs >= 3`, `0` organic cosolvents, `TM == 0`, `0` ASD/distal BioLiP2 pockets).
> - **Cross-Tier Homology Leakage ([leakage_audit.json](../../data/benchmarks/leakage_audit.json)):** `0 / 1,773` violations (`max_seq_id = 0.2727 < 0.30`, `max_tm_score = 0.4199 < 0.50`).

---

## 1. Locked `v1.2` `tier1_dev` Complete Structural Inventory (`n = 25`)

Every entry below passed all `8` base gates (`G-E1`–`G-E8`) AND all `5` `v1.2` root-cause gates (`G-E1B`–`G-E5B`) with **zero waivers** (`10` retained clean + `4` verified in-place WT/stoichiometry repairs + `11` newly curated soluble WT systems). First-author citations are extracted verbatim from RCSB primary mmCIF headers (`_citation_author.name`) and consolidated in [references.bib](../references.bib).

| # | `v1.2` Target ID | Protein (Organism; UniProt) | Stoich / Method (`Apo / Holo Å`) | $N$ (`aa`) | Stratum (`RMSD`) | Sites / Allo / Ortho | Lig (`Class`) | Verbatim RCSB Primary Citations (`Apo`; `Holo`) |
| :-: | :--- | :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| 1 | `1SUG_1T49_892` | PTP1B (*H. sapiens*; `P18031`) | `A1` / X-ray (`1.95 / 1.90`) | `298` | **Cryptic** (`2.292 Å`) | `1` / `14` / `13` | `892` (Synth.) | Pedersen, A.K. (2004) *Acta Crystallogr. D* (`10.1107/S0907444904015094`); Wiesmann, C. (2004) *Nat. Struct. Mol. Biol.* (`10.1038/nsmb803`) |
| 2 | `1XTT_1VST_GTP` | UPRT (*S. solfataricus*; `Q980Q4`) | **`A4`** / X-ray (`1.80 / 2.80`) | `846` | **Cryptic** (`2.009 Å`) | `4` / `32` / `76` | `GTP` (Endog.) | Arent, S. (2005) *Biochemistry* (`10.1021/bi048041l`); Christoffersen, S. (2009) *J. Mol. Biol.* (`10.1016/j.jmb.2009.08.019`) |
| 3 | `2HIG_6QU3_JJ5` | PFK (*T. brucei*; `O15648`) | **`A4`** / X-ray (`2.40 / 2.35`) | `1,724` | **Cryptic** (`2.032 Å`) | `4` / `64` / `72` | `JJ5` (Synth.) | Martinez-Oyanedel, J. (2007) *J. Mol. Biol.* (`10.1016/j.jmb.2006.10.019`); McNae, I.W. (2021) *Nat. Commun.* (`10.1038/s41467-021-21273-6`) |
| 4 | `4AVA_4AVB_CMP` | Acetyltransferase Pat Rv0998 (*M. tb*; `O05581`) | `A1` / X-ray (`1.698 / 1.80`) | `327` | **Cryptic** (`2.975 Å`) | `1` / `17` / `23` | `CMP` (Endog.) | Lee, H.J. (2012) *Nat. Struct. Mol. Biol.* (`10.1038/NSMB.2318`) |
| 5 | `9SHM_4PCU_SAM` | Cystathionine β-synthase (*H. sapiens*; `P35520`) | **`A2`** / **Cryo-EM** (`2.00` / `3.578` X-ray) | `1,014` | **Cryptic** (`3.377 Å`) | `2` / `30` / `46` | `SAM` (Endog.) | Mohammed, I. (2026) *Nat. Commun.* (`10.1038/s41467-026-73198-7`); Ereno-Orbea, J. (2014) *PNAS* (`10.1073/pnas.1414545111`) |
| 6 | `1YH2_5NGZ_2BG` | UBE2T (*H. sapiens*; `Q9NPD8`) | `A1` / X-ray (`2.00 / 2.40`) | `156` | Preformed (`0.285 Å`) | `1` / `10` / `10` | `2BG` (Synth.) | Sheng, Y. (2012) *Mol. Cell. Proteomics* (`10.1074/mcp.O111.013706`); Morreale, F.E. (2017) *J. Med. Chem.* (`10.1021/acs.jmedchem.7b00147`) |
| 7 | `2BTZ_6LIL_EGX` | PDK2 (*H. sapiens*; `Q15119`) | **`A2`** / X-ray (`2.20 / 1.93`) | `716` | Preformed (`0.943 Å`) | `2` / `16` / `34` *(sec `32`)* | `EGX` (Synth.) | Knoechel, T.R. (2006) *Biochemistry* (`10.1021/BI051402S`); Kang, J. (2020) *BBRC* (`10.1016/j.bbrc.2020.04.102`) |
| 8 | `2QXF_3HL8_BBP` | Exodeoxyribonuclease I `sbcB` (*E. coli*; `P04995`) | `A1` / X-ray (`1.50 / 1.55`) | `433` | Preformed (`0.859 Å`) | `1` / `10` / `11` | `BBP` (Synth.) | Busam, R.D. (2008) *Acta Crystallogr. D* (`10.1107/S090744490706012X`); Lu, D. (2010) *PNAS* (`10.1073/pnas.0909191107`) |
| 9 | `3ZCD_3ZOU_6H6` | FPPS (*P. aeruginosa*; `Q9HWY4`) | **`A2`** / X-ray (`1.55 / 1.55`) | `549` | Preformed (`0.972 Å`) | `2` / `16` / `28` *(sec `12`)* | `6H6` (Synth.) | Schmidberger, J.W. (2015) *Acta Crystallogr. D* (`10.1107/S1399004715001121`) |
| 10 | `6Y2E_7AGA_LZE` | Main Protease Mpro (SARS-CoV-2; `P0DTD1`) | **`A2`** / X-ray (`1.75 / 1.68`) | `612` | Preformed (`1.274 Å`) | `2` / `26` / `28` *(sec `24`)* | `LZE` (Synth.) | Zhang, L. (2020) *Science* (`10.1126/science.abb3405`); Gunther, S. (2021) *Science* (`10.1126/science.abf7945`) |
| 11 | `1VQQ_6Q9N_QLN` | PBP2a `mecA` (MRSA *S. aureus*; `Q93IC2`) | `A1` / X-ray (`1.80 / 2.50`) | `635` | Preformed (`0.717 Å`) | `1` / `5` / `18` | `QLN` (Synth.) | Lim, D. (2002) *Nat. Struct. Biol.* (`PMID:12389036`); Janardhanan, J. (2019) *Antimicrob. Agents Chemother.* (`10.1128/AAC.02637-18`) |
| 12 | `1NB4_2DXS_JTP` | NS5B ΔC21 Polymerase (HCV; `O92972`) | `A1` / X-ray (`2.00 / 2.20`) | `566` | Preformed (`0.822 Å`) | `1` / `16` / `30` | `JTP` (Synth.) | O'Farrell, D. (2003) *J. Mol. Biol.* (`10.1016/S0022-2836(02)01439-0`); Ikegashira, K. (2006) *J. Med. Chem.* (`10.1021/jm0610245`) |
| 13 | `4F91_5URJ_8LS` | Brr2 Helicase (*H. sapiens*; `O75643`) | `A1` / X-ray (`2.697 / 2.75`) | `1,724` | Preformed (`1.009 Å`) | `1` / `20` / `16` | `8LS` (Synth.) | Santos, K.F. (2012) *PNAS* (`10.1073/pnas.1208098109`); Iwatani-Yoshihara, M. (2017) *J. Med. Chem.* (`10.1021/acs.jmedchem.7b00461`) |
| 14 | `8EMS_1EXV_700` | Liver Glycogen Phosphorylase PYGL (*H. sapiens*; `P06737`) | **`A2`** / **Cryo-EM** (`2.65` / `2.40` X-ray) | `1,560` | Preformed (`0.902 Å`) | `2` / `42` / `30` | `700` (Synth.) | Su, C.C. (2023) *Cell Rep.* (`10.1016/j.celrep.2023.112609`); Rath, V.L. (2000) *Chem. Biol.* (`10.1016/S1074-5521(00)00004-1`) |
| 15 | `7PZR_7A8P_R4Q` | Mitochondrial RNA Polymerase POLRMT (*H. sapiens*; `O00411`) | `A1` / **Cryo-EM** (`3.00 / 3.50`) | `935` | **Cryptic** (`2.955 Å`) | `1` / `22` / `6` | `R4Q` (Synth.) | Zhu, X. (2022) *Cell* (`10.1016/j.cell.2022.05.006`); Bonekamp, N.A. (2020) *Nature* (`10.1038/s41586-020-03048-z`) |
| 16 | `9FSK_9FSJ_TJQ` | SMURF1 HECT E3 Ligase (*H. sapiens*; `Q9HCE7`) | `A1` / X-ray (`2.75 / 2.05`) | `371` | **Cryptic** (`2.378 Å`) | `1` / `22` / `7` | `TJQ` (Synth.) | Rothman, A.M.K. (2025) *Cell* (`10.1016/j.cell.2025.03.001`) |
| 17 | `3V55_7AK1_RJH` | MALT1 Paracaspase (*H. sapiens*; `Q9UDY8`) | `A1` / X-ray (`1.81 / 2.507`) | `368` | **Cryptic** (`2.338 Å`) | `1` / `20` / `19` | `RJH` (Synth.) | Wiesmann, C. (2012) *J. Mol. Biol.* (`10.1016/j.jmb.2012.02.018`); Pissot Soldermann, C. (2020) *J. Med. Chem.* (`10.1021/acs.jmedchem.0c01245`) |
| 18 | `4M5X_5N9R_8RN` | USP7 Deubiquitinase (*H. sapiens*; `Q93009`) | `A1` / X-ray (`2.187 / 2.23`) | `339` | **Cryptic** (`2.313 Å`) | `1` / `18` / `14` | `8RN` (Synth.) | Molland, K. (2014) *Acta Crystallogr. F* (`10.1107/S2053230X14002519`); Gavory, G. (2018) *Nat. Chem. Biol.* (`10.1038/nchembio.2528`) |
| 19 | `1B4A_1B4B_ARG` | Arginine Repressor ArgR (*G. stearothermophilus*; `O31408`) | **`A6`** / X-ray (`2.50 / 2.20`) | `876` | Preformed (`1.647 Å`) | `12` / `84` / `102` | `ARG` (Endog.) | Ni, J. (1999) *Nat. Struct. Biol.* (`10.1038/8229`) |
| 20 | `1YGY_3DC2_SER` | D-3-PGDH SerA (*M. tb*; `P9WNX3`) | **`A4`** / X-ray (`2.30 / 2.70`) | `2,108` | Preformed (`0.925 Å`) | `2` / `24` / `48` | `SER` (Endog.) | Dey, S. (2005) *J. Biol. Chem.* (`10.1074/jbc.M414489200`); Dey, S. (2008) *Biochemistry* (`10.1021/bi800212b`) |
| 21 | `1NH7_1NH8_HIS` | ATP-PRTase HisG (*M. tb*; `P9WMN1`) | **`A2`** / X-ray (`2.70 / 1.80`) | `548` | Preformed (`0.928 Å`) | `2` / `14` / `32` | `HIS` (Endog.) | Cho, Y. (2003) *J. Biol. Chem.* (`10.1074/jbc.M212124200`) |
| 22 | `5DTI_1N5M_GMN` | Acetylcholinesterase (*M. musculus*; `P21836`) | **`A2`** / X-ray (`2.003 / 2.20`) | `1,068` | Preformed (`0.796 Å`) | `2` / `10` / `30` | `GMN` (Synth.) | Katz, F.S. (2015) *ChemBioChem* (`10.1002/cbic.201500348`); Bourne, Y. (2003) *EMBO J.* (`10.1093/emboj/cdg005`) |
| 23 | `7PND_7POQ_7WK` | Fragilysin BFT-3 (*B. fragilis*; `O86049`) | **`A2`** / X-ray (`1.85 / 1.85`) | `700` | Preformed (`0.637 Å`) | `2` / `22` / `10` | `7WK` (Synth.) | Jimenez-Alesanco, A. (2022) *Protein Sci.* (`10.1002/pro.4427`) |
| 24 | `1E2X_1H9G_COA` | Fatty Acid Regulator FadR (*E. coli*; `P0A8V6`) | **`A2`** / X-ray (`2.00 / 2.10`) | `444` | Preformed (`0.700 Å`) | `2` / `32` / `47` | `COA` (Endog.) | Van Aalten, D.M.F. (2000) *EMBO J.* (`10.1093/EMBOJ/19.19.5167`); Van Aalten, D.M.F. (2001) *EMBO J.* (`10.1093/EMBOJ/20.8.2041`) |
| 25 | `7DE1_7UXZ_GKP` | Nucleocapsid N-CTD (SARS-CoV-2; `P0DTC9`) | **`A2`** / X-ray (`2.00 / 1.733`) | `223` | Preformed (`1.834 Å`) | `2` / `16` / `16` | `GKP` (Synth.) | Yang, M. (2020) *Front. Chem.* (`10.3389/fchem.2020.624765`); Mercaldi, G.F. (2022) *Sci. Rep.* (`10.1038/s41598-022-22576-4`) |

---

## 2. Locked `v1.2` `aux_rigid_negatives` Size-Matched Specificity Panel (`n = 14`)

Every rigid negative passes `G-E1B`–`G-E5B` (`seq_diffs == 0` vs. canonical UniProt, `n_pdbs >= 3`, UniProt `SUBUNIT`-consistent `Asm1`, `TM == 0`, `0` organic cosolvents, `0` ASD/distal BioLiP2 sites, `0` intra-panel TM or cross-tier leaks, max RMSD `0.4394 Å < 0.50 Å`; **`12/14 = 85.7%` `Asm1` oligomers**, **median `776.0 aa`**):

| # | `v1.2` Target ID | Protein (UniProt) | `Asm1` | $N$ (`aa`) | Res (`Å`) | `nPDB` | RMSD (`Å`) | Verbatim RCSB Primary Citation (`DOI`, `PMID`) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `RIGID_7A19_P80402` | *A. oryzae* 2,3-Dihydroxybenzoate Decarboxylase (`P80402`) | `A4` | `1,356` | `1.21` | `6` | `0.1562` | Hofer, G. (2021) *ChemBioChem* (`10.1002/cbic.202000600`, `PMID:33090643`) |
| 2 | `RIGID_1ERZ_P60327` | *Agrobacterium* sp. N-carbamyl-D-amino acid amidohydrolase (`P60327`) | `A4` | `1,212` | `1.70` | `6` | `0.2231` | Nakai, T. (2000) *Structure Fold. Des.* (`10.1016/S0969-2126(00)00160-X`, `PMID:10903946`) |
| 3 | `RIGID_1FTR_Q49610` | *M. kandleri* Formylmethanofuran:H4MPT formyltransferase (`Q49610`) | `A4` | `1,184` | `1.70` | `3` | `0.4357` | Ermler, U. (1997) *Structure* (`10.1016/S0969-2126(97)00219-0`, `PMID:9195883`) |
| 4 | `RIGID_9HS0_Q89EJ6` | *B. diazoefficiens* Copper-containing nitrite reductase (`Q89EJ6`) | `A3` | `1,005` | `1.30` | `27` | `0.3094` | Ramirez, C.S. (2025) *Arch. Biochem. Biophys.* (`10.1016/j.abb.2025.110467`, `PMID:40381977`) |
| 5 | `RIGID_2ZAV_P05089` | Human Arginase-1 (`P05089`) | `A3` | `942` | `1.70` | `60` | `0.2679` | Di Costanzo, L. (2007) *J. Am. Chem. Soc.* (`10.1021/ja071567j`, `PMID:17469833`) |
| 6 | `RIGID_8BEZ_A7WK53` | *L. sphaericus* Tpp49Aa1 pesticidal protein (`A7WK53`) | `A2` | `832` | `1.75` | `4` | `0.1414` | Williamson, L.J. (2023) *PNAS* (`10.1073/pnas.2203241120`, `PMID:38015839`) |
| 7 | `RIGID_1N0J_P04179` | Human mitochondrial Mn-SOD2 (`P04179`) | `A4` | `792` | `2.20` | `48` | `0.4258` | Borgstahl, G.E. (1992) *Cell* (`10.1016/0092-8674(92)90270-M`, `PMID:1394426`) |
| 8 | `RIGID_9FHY_A0A173Y4C9` | *B. ovatus* polysaccharide lyase BoPL38 (`A0A173Y4C9`) | `A2` | `760` | `1.76` | `14` | `0.1863` | Tandrup, T. (2025) *J. Am. Chem. Soc.* (`10.1021/jacs.5c03557`, `PMID:40570315`) |
| 9 | `RIGID_4D8G_O84835` | *C. trachomatis* NrdB ribonucleotide reductase R2 (`O84835`) | `A2` | `660` | `1.75` | `6` | `0.4394` | Dassama, L.M. (2012) *J. Am. Chem. Soc.* (`10.1021/ja211314p`, `PMID:22242660`) |
| 10 | `RIGID_4M23_G9MBV2` | Non-heme iron oxygenase OrfP (`G9MBV2`) | `A2` | `646` | `1.76` | `10` | `0.2931` | Chang, C.Y. (2014) *Angew. Chem. Int. Ed.* (`10.1002/anie.201307989`, `PMID:24505011`) |
| 11 | `RIGID_3P8T_Q9V228` | *P. abyssi* Archaeal asparagine synthetase A (`Q9V228`) | `A2` | `588` | `1.78` | `6` | `0.2800` | Blaise, M. (2011) *J. Mol. Biol.* (`10.1016/j.jmb.2011.07.050`, `PMID:21820443`) |
| 12 | `RIGID_1QL0_P13717` | *S. marcescens* Endonuclease (`P13717`) | `A2` | `482` | `1.10` | `5` | `0.0682` | Shlyapnikov, S.V. (2000) *Acta Crystallogr. D* (`10.1107/S090744490000322X`, `PMID:10771425`) |
| 13 | `RIGID_2ILI_P00918` | Human Carbonic anhydrase II (`P00918`) | `A1` | `258` | `1.05` | `1,243` | `0.0983` | Fisher, S.Z. (2007) *Biochemistry* (`10.1021/bi062066y`, `PMID:17319692`) |
| 14 | `RIGID_2NWD_P61626` | Human Lysozyme C (`P61626`) | `A1` | `130` | `1.04` | `215` | `0.2420` | Durek, T. (2007) *PNAS* (`10.1073/pnas.0610630104`, `PMID:17360367`) |

---

## 3. Tier 3 Challenge Panel (`n = 7`) Master Comparison & Qubit-Scaling Matrix

| Target (Disease Area) | Role | PDB ID | Method, Res. & Tier | Chains (Primary Catalytic Unit) | Resolved $N$ (Primary Unit / Total Cα) | 1-to-1 Qubits | Tier 5B Early-FTQC Log-Encoding ($\lceil\log_2 N\rceil$) | Tier 5A NISQ Coarse-Grained ($K \le 16$) | Bound Ligands (Non-Solvent) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **KRAS G12C** (Oncology) | Apo Input | `4OBE` | X-ray, 1.24 Å (**`R1`**) | `B` (WT `GLY12`, 170 aa; homodimer `A, B`) | **170** / 339 | 170 | **8 qubits** | $K \le 16$ hw-q | `GDP`, `MG` *(strip)* |
| **KRAS G12C** (Oncology) | Holo Val. | `6OIM` | X-ray, 1.65 Å (**`R1`**) | `A` (GTPase KRas, UniProt `P01116`) | **167** / 167 | 167 | **8 qubits** | $K \le 16$ hw-q | **`MOV` (Sotorasib / AMG 510)**, `GDP`, `MG` |
| **BCR-ABL1** (Oncology) | Apo Input (`holo_memory_caveat=True`) | `1OPL` | X-ray, 3.42 Å (**`R1`**) | `A` (SH3-SH2-Kinase, `P00519`, 451 aa; + kinase-only `242–513`) | **451** / 816 | 451 | **9 qubits** | $K \le 16$ hw-q | `MYR` (Myristate), `P16` *(strip)* |
| **BCR-ABL1** (Oncology) | Paired Apo Control (Empty Pocket) | **`2G1T`** | X-ray, 1.80 Å (**`R1`**) | Human `P00519` kinase domain (truly myristoyl-empty, αI `25.62°`) | Kinase domain | — | **9 qubits** | $K \le 16$ hw-q | *(Myristoyl-empty control)* |
| **BCR-ABL1** (Oncology) | Holo Val. | `5MO4` | X-ray, 2.17 Å (**`R1`**) | `A` (ABL1 T334I/D382N, `P00519`, Isoform IB `+19 AA`) | **429** / 429 | 429 | **9 qubits** | $K \le 16$ hw-q | **`AY7` (Asciminib / ABL001)**, `NIL` (Nilotinib) |
| **Cardiac Myosin** (Cardiology) | Apo Input (Legacy EM) | `5TBY` | EM Homology, 20.0 Å (**`R3` Cα-only**) | `A` motor `1–780` (**775 aa**; full `A, B` 954 Cα/head) + `C–F` | **775** (motor) / 2,528 | 775 | **10 qubits** | $K \le 16$ hw-q | *(None; `heavy_atom_edge_count=0`, `b_factor_valid=False`, `z_b=0.0`)* |
| **Cardiac Myosin** (Cardiology) | Holo Val. (Legacy EM) | `6C1H` | Cryo-EM, 3.90 Å (**`R2`**) | `P` (Myosin-Ib `Q05096`, 729 aa) + `R` (CaM) + `A–E` (Actin) | **729** / 2,752 | 729 | **10 qubits** | $K \le 16$ hw-q | `ADP`, `MG` on Actin (`b_factor_valid=False`; no Mavacamten) |
| **Cardiac Myosin** (Cardiology) | Paired Atomic Apo Control | **`9I8P`** | X-ray, 2.601 Å (**`R1`**) | Human `P12883` β-cardiac myosin motor (live RCSB HTTP 200) | Motor domain | — | **10 qubits** | $K \le 16$ hw-q | *(Preformed `1.812 Å` vs `9GZ2`)* |
| **Cardiac Myosin** (Cardiology) | Paired Atomic Holo Val. | **`9GZ2`** | Cryo-EM, 2.90 Å (**`R1`**, `b_factor_valid=False`) | Human `P12883` β-cardiac myosin + **`XB2`** (live RCSB HTTP 200) | Motor domain | — | **10 qubits** | $K \le 16$ hw-q | **`XB2` (Mavacamten, `12` exact contacts)**; `b_factor_valid=False`, `z_b=0.0` |
| **c-Myc / Max** (Oncology) | Blind Target | `1NKP` | X-ray, 1.80 Å (**`R1`**) | `A` (Myc `897–984→P01106`, 88 aa) + `B` (Max `202–284→P61244`, 83 aa) + DNA `F–J` | **171** (dimer `A+B`) / 335 | 171 | **8 qubits** | $K \le 16$ hw-q | *(DNA duplex `F–J` stripped; locked pre-strip seed = **`29`** DNA-contacting residues `≤ 4.5 Å`)* |

> **Key Architectural Implication for Quantum Circuit Design (Protocol `v3.4` Hardware Tiers):**
> - **1-to-1 residue-to-qubit mapping** requires **167 to 775+ qubits** per catalytic domain — far exceeding current NISQ hardware coherence limits without coarse-graining.
> - **Tier 5B Early-FTQC (Full-$N$ Log-Encoded Circuits):** Amplitude / log-encoding ($\lceil \log_2 N \rceil$ qubits, as in Continuous-Time Quantum Walks on an $N$-node ENM graph or Babbush-style coupled classical oscillators) fits **every single Tier 3 catalytic domain in just 8 to 10 qubits** (and all `25` `v1.2` `tier1_dev` targets up to `2,108 aa` in $\le 12$ qubits), classified under **Tier 5B Early-FTQC** due to deep gate-synthesis overhead for heterogeneous protein Hamiltonians.
> - **Tier 5A NISQ ($K \le 16$ Coarse-Grained Blocks):** Compressing $N$ residues into **$K \le 16$** dynamic domains/stiff blocks enables near-term **1-to-1 NISQ spin-network / XY / zero-ancilla stochastic phase-kick or $M_{\text{eff}} \le 4$ tiered-bath ENAQT circuits** on AWS Braket and Classiq while directly addressing Secondary Objective 4.2 (Scalability via Coarse-Graining).

---

## 4. Tier 3 Exact Ground-Truth Pocket Contact Maps (≤ 4.5 Å Heavy-Atom Cutoff)

### 4.1 KRAS G12C (`4OBE` → `6OIM`)
- **Orthosteric Active Site (`GDP` in `6OIM`, Chain `A`, 18 residues):**
  `11, 12, 13, 14, 15, 16, 17, 18, 28, 30, 32, 116, 117, 119, 120, 145, 146, 147`
  *(P-loop 11–18, Switch-I 28–32, NKXD guanine motif 116–120, SAK motif 145–147)*
- **Cryptic Allosteric Switch-II Pocket (`MOV` = Sotorasib / AMG 510 in `6OIM`, Chain `A`, dual 21-aa full & 14-aa distal Switch-II, `3.672 Å` cryptic shift):**
  `9, 10, 11, 12, 13, 16, 34, 58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103`
  *(Covalent anchor Cys12 + Switch-II loop/α2 helix 58–72 + α3 helix 95–103; 14-aa distal non-overlapping allosteric core = `58–63, 68, 69, 72, 95, 96, 99, 100, 103`)*
- **Modeling Note (Verified):** In `4OBE` (Chain `B`, 170 aa, WT `GLY12`, Tier `R1`), strip `GDP`/`MG` so the Switch-II pocket is truly closed/cryptic (`3.672 Å` holo shift) at input.

### 4.2 BCR-ABL1 (`1OPL` → `5MO4`)
- **Orthosteric ATP-Binding Site (`NIL` = Nilotinib in `5MO4`, Chain `A`, 26 residues):**
  `267, 272, 275, 288, 289, 290, 304, 305, 308, 309, 312, 317, 318, 332, 334, 336, 337, 340, 373, 378, 380, 389, 398, 399, 400, 401`
  *(Includes gatekeeper Thr334Ile, DFG motif 398–401, hinge 336–340)*
- **Distal Myristoyl Allosteric Pocket (`AY7` = Asciminib / ABL001 in `5MO4`, Chain `A`, 20 residues, preformed `0.585 Å`, Isoform IB `+19 AA`):**
  `351, 356, 359, 360, 363, 448, 451, 452, 453, 454, 456, 481, 482, 483, 484, 487, 512, 521, 525, 529`
  *(C-lobe helices αE, αF, αH, αI — zero residue overlap with the ATP site, making BCR-ABL1 the purest long-range distal allostery test!)*
- **Modeling Note (Verified):** `1OPL` (Chain `A`, 451 aa, Tier `R1`) is the autoinhibited SH3–SH2–Kinase assembly containing endogenous myristate (`MYR`) and ATP inhibitor (`P16`). Strip `MYR`/`P16` per Challenge Scope and flag **`holo_memory_caveat=True`** (kinked αI-helix at `108.52°` retains myristate-bound memory). To eliminate holo-memory confounding, Tier 3 pairs `1OPL` with the truly myristoyl-empty human `P00519` apo control **`2G1T`** (`1.80 Å` X-ray, Tier `R1`, extended αI-helix `25.62°`, cryptic `2.593 Å` shift) plus a **`1OPL` kinase-only (`242–513`)** ablation.

### 4.3 Cardiac Myosin (`5TBY` → `6C1H`, Paired with Atomic `9I8P` → `9GZ2`) — Resolution Guardrails
- **`5TBY` (Legacy EM Input — Tier `R3` Cα-Only):** 20.0 Å EM-fitted homology model of human β-cardiac heavy meromyosin interacting-heads motif (IHM), containing two heavy-chain motor+lever heads (`A, B`, 954 Cα each) plus light chains (`C–F`). Modeling the single catalytic motor domain (**`Chain A`, residues `1–780`, `775 aa`**) keeps scope within the catalytic domain. Because 20.0 Å EM lacks atomic side-chain fidelity, `evalpipe 0.5.0` enforces a strict **Tier `R3` Cα-only** policy: `w = exp(-beta*eps)` with `eps_bb = -1.5, eps_nc = +d/3.8`, **`heavy_atom_edge_count = 0`**, **`b_factor_valid = False`**, and **`z_b = 0.0`**.
- **`6C1H` (Legacy Validation Entry — Tier `R2`):** 3.90 Å Cryo-EM structure of actin-bound Myosin-Ib (`Chain P`, 729 aa, `b_factor_valid = False`) + Calmodulin + 5 Actin subunits, containing `ADP`/`MG` on actin but **no bound Mavacamten ligand**.
- **Paired Atomic Human Controls (Verified, Live RCSB HTTP 200):** To provide atomic-resolution ground truth for human β-cardiac myosin (`P12883`), Tier 3 pairs `5TBY`/`6C1H` with **Tier `R1`** atomic apo **`9I8P`** (`2.601 Å` X-ray, preformed `1.812 Å`) → **`9GZ2`** (`2.90 Å` Cryo-EM, `b_factor_valid = False`, **`12` exact `XB2` Mavacamten contacts**); **`31GZ`** (`3.10 Å` Cryo-EM) is also live RCSB HTTP 200 verified.

### 4.4 c-Myc / Max (`1NKP`) — Blind Discovery Target
- **Structure:** 1.80 Å X-ray crystal structure (**Tier `R1`**) of two copies of the Myc (`A, D`, 88 aa) / Max (`B, E`, 83 aa) bHLH-LZ heterodimer bound to E-box DNA (`F–J`), with SIFTS mapping `A:897–984 → P01106` and `B:202–284 → P61244`.
- **Modeling Strategy (Locked):** Use one heterodimer (`Chain A + Chain B`, **171 aa**, 8 log-qubits) with DNA `F–J` stripped. The locked pre-strip orthosteric seed consists of the **`29` DNA-contacting residues (`≤ 4.5 Å`)** in the basic-region DNA-binding helices, evaluated with **auto-geodesic clustering** to map distal allosteric control hotspots along the HLH–leucine-zipper dimerization interface.

---

## 5. Tier 3 Primary-Chain Cα Elastic Network Contact Graph Statistics

Computed directly from the decompressed `.cif` files (for `5TBY`, full Chain `A` has 954 Cα while the catalytic motor crop `1–780` has **775 aa** under strict Tier `R3` Cα-only rules; see [biochemical_analysis.json](../../data/structures/biochemical_analysis.json) and [evaluation_protocol.md](../protocol/evaluation_protocol.md)):

| PDB ID (Chain) | Nodes ($N$) | Edges @ 8 Å (Mean Deg.) | Edges @ 10 Å (Mean Deg.) | Edges @ 12 Å (Mean Deg.) | Connected @ 8 Å / 10 Å |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4OBE` (`B`, KRAS apo) | 170 | 826 (9.72) | 1,646 (19.36) | 2,742 (32.26) | 1 / 1 |
| `6OIM` (`A`, KRAS holo) | 167 | 806 (9.65) | 1,603 (19.20) | 2,670 (31.98) | 1 / 1 |
| `1OPL` (`A`, ABL1 apo) | 451 | 2,135 (9.47) | 4,361 (19.34) | 7,498 (33.25) | 1 / 1 |
| `5MO4` (`A`, ABL1 holo) | 429 | 2,021 (9.42) | 4,094 (19.09) | 7,019 (32.72) | 1 / 1 |
| `5TBY` (`A`, Myosin-7) | 954 | 4,007 (8.40) | 7,969 (16.71) | 13,560 (28.43) | 1 / 1 |
| `6C1H` (`P`, Myosin-Ib) | 729 | 3,477 (9.54) | 7,168 (19.67) | 12,418 (34.07) | 1 / 1 |
| `1NKP` (`A`, Myc monomer) | 88 | 280 (6.36) | 501 (11.39) | 744 (16.91) | 1 / 1 |

*(All 7 primary chains form a single connected component even at an 8 Å Cα cutoff, with sparse average degree ~6.4–9.7 at 8 Å — ideal sparsity $d = O(10)$ for Hamiltonian simulation, CTQW Trotterization, and Babbush-style sparse-access quantum circuits.)*

---

## 6. RCSB PDB Query Provenance

Metadata for the initial 7 challenge PDB entries (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) was fetched via the RCSB Data API GraphQL `entries` endpoint into [pdb_metadata.json](../../data/structures/pdb_metadata.json) and decompressed mmCIF coordinates into `data/structures/`. All `170` required mmCIF/AlphaFold files across the locked `v1.2` 4-tier suite (`tier1_dev`, `tier2_holdout`, `tier3_challenge`, `aux_rigid_negatives`) are fetched deterministically via `make fetch-structures` ([fetch_structures.py](../../scripts/fetch_structures.py)) and validated via `uv run evalpipe verify-manifests` (`4/4 OK`).
