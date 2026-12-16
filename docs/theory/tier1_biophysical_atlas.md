# Tier 1 Biophysical & Structural Allostery Atlas
## Biophysical, Chemical, Cryptic, Environmental & Bidirectional Foundations + Zero-Leakage `v1.2` `tier1_dev` (`n = 25`) Empirical Atlas

> **Provenance & Invariants:**
> - **Literature Base:** Grounded in `31` verified primary papers across four root-cause pillars (`Q1`: `8`, `Q2`: `7`, `Q3`: `9`, `Q4`: `7`; consolidated in the canonical bibliography [references.bib](../references.bib)), directly extending our thermodynamic & structural-chemistry foundation ([biophysical_foundations.md](biophysical_foundations.md)).
> - **Zero-Leakage Empirical Boundary:** All structural computations in [profile_tier1_allostery.py](../../scripts/profile_tier1_allostery.py) and [tier1_allostery_atlas.json](../../data/structures/tier1_allostery_atlas.json) operate **strictly on locked `v1.2` `data/benchmarks/tier1_dev.json` (`n = 25`: `16` preformed + `9` cryptic [`36.0%`]; `22` X-ray + `3` Cryo-EM; `14` obligate dimers/PPI [`56.0%`] + `5` cryptic rearranged + `4` large multidomain + `2` compact globular; `18` synthetic drug-like + `7` endogenous metabolite; median `612 aa`, range `156–2,108 aa`; `100%` soluble `TM == 0`, peer-reviewed WT ligand-free apo biological assemblies across `24` distinct CATH/Pfam clusters)** using `evalpipe.hygiene` and `evalpipe.controls` (`evalpipe 0.5.1` / Protocol `v3.4`). Manifest `fallback_resolution_A` propagation parses all **`25/25`** targets at **Tier `R1`** (`0` `R2` downgrades), yielding **`22/22` X-ray valid B-factors** (`b_factor_valid = True`, `3` Cryo-EM targets strictly `False`, `22/22` paired apo+holo `delta_z_b` vs Control 2A/core/bg and `21` vs orthosteric). `tier2_holdout.json` and `tier3_challenge.json` were **never read**.

---

## 1. Executive Synthesis: Four Root-Cause Questions & Key Empirical Discoveries

Static geometry alone fails to separate true distal allosteric sites from non-allosteric surface cavities because allostery is a **thermodynamic two-site coupling phenomenon** ($Q_{ax} = K_{ia}/K_{ia/x}$, $\Delta\Delta G_{ax} = -RT \ln Q_{ax} = \Delta\Delta H_{ax} - T\Delta\Delta S_{ax}$; Fenton 2008, *Trends Biochem. Sci.*). Extending [biophysical_foundations.md](biophysical_foundations.md), our literature synthesis (`31` papers) and repaired **`v1.2` `tier1_dev` (`n = 25`, `25/25` Tier `R1`)** 4-way comparative atlas establish four decisive discoveries for Stage 2+ modeling:

1. **Q1 — Allosteric vs. Orthosteric vs. Control 2A Decoys vs. Buried Core (`v1.2`, `n = 25`, `25/25` `R1`):**
   - **Intermediate Mechanical-Rigidity Regime, `2.00×` Aromatic Enrichment, Depleted Charge & Higher Long-Range Topology Separate Distal Allosteric Sites from Matched Surface Decoys:** Across all `25` `v1.2` targets at full atomic `R1` resolution, distal allosteric pockets occupy a distinct mechanical hinge regime—**significantly stiffer in static-apo Kirchhoff 1-body compliance** (`z_compliance_b10 = -0.1850` vs `+0.1263` in Control 2A decoys, Wilcoxon $p = 2.21 \times 10^{-5}$, Cliff's $\delta = -0.472$; vs `+0.0044` background, $p = 0.0115$, $\delta = -0.507$) and **less thermally disordered across all `22/22` X-ray apo crystals** (`apo_z_b = -0.1031` vs `+0.1453` Control 2A, $p = 0.0209$, $\delta = -0.384$), yet **softer than the buried core** (`z_compliance_b10 = -0.5108`, $p = 8.08 \times 10^{-4}$, $\delta = +0.546$; `apo_z_b = -0.4425`, $p = 0.0019$, $\delta = +0.636$). Chemically and topologically, distal allosteric sites display a **`2.00×` enrichment in aromatic residues** (`aromatic_aa_frac = 0.2056` vs `0.1029` Control 2A, $p = 0.0013$, $\delta = +0.357$; vs `0.1053` background, $p = 0.0034$, $\delta = +0.360$), **depletion of charged surface residues** (`charged_aa_frac = 0.2019` vs `0.2586` Control 2A, $p = 0.0296$, $\delta = -0.360$), **more concave/packed long-range contact architecture** (`long_range_contact_frac = 0.4511` vs `0.3755`, $p = 0.0013$, $\delta = +0.434$; `mean_seq_sep = 42.3404` vs `29.3645`, $p = 0.0042$, $\delta = +0.344$; `ca_neighbors_10a = 19.0739` vs `17.6135`, $p = 0.0160$, $\delta = +0.318$; `rsasa_mean = 0.1996` vs `0.2425`, $p = 0.0105$, $\delta = -0.306$), and **lower effective resistance to the active site** (`eff_res_ortho = 0.1008` vs `0.1055` Control 2A, $p = 2.50 \times 10^{-4}$, $\delta = -0.162$).
   - **Distal Allosteric Sites Differ Sharply from Orthosteric Active Sites:** Compared with orthosteric active sites, distal allosteric pockets are strongly **more hydrophobic** (`hydrophobic_aa_frac = 0.4877` vs `0.3060`, $p = 2.87 \times 10^{-4}$, $\delta = +0.530$; `hydrophobic_contact_per_res = 2.3479` vs `1.4907`, $p = 0.0015$, $\delta = +0.626$) and **depleted in buried polar/charged residues** (`buried_polar_frac = 0.1532` vs `0.2360`, $p = 0.0264$, $\delta = -0.318$).
   - **Control 2A Distance Calibration & Mandatory 2-Body Distance Residualization:** Under `evalpipe 0.5.1`, Control 2A achieved strict distance matching on `19/25` (`76%`) targets (`2` `exact`, `14` `dist_strict_overlap_rel`, `3` `dist_strict_burial_rel`, plus `1` `dist_moderate`, `5` `relaxed_dist_10A`), matching weighted shortest paths (`0.9055` vs `0.8811`, $p = 0.4742$). Even at matched distances, raw unnormalized 2-body bond propensity decays steeply from the active site (`0.0003` vs `0.0005` Control 2A, $p = 0.0483$, $\delta = -0.155$; vs `0.0013` background, $p = 1.19 \times 10^{-7}$, $\delta = -0.856$), confirming that **distance-conditioned quantile regression / shell-residualization remains mathematically mandatory** for every classical or quantum propagator.
2. **Q2 — Cryptic (`n = 9`) vs. Preformed (`n = 16`) Allosteric Sites (`v1.2`, `25/25` `R1`):**
   - Once all `11` `_asm1.cif` oligomers parse faithfully at Tier `R1` (eliminating prior `R2` parsing artifacts), **exactly `4` biophysical features survive strict Benjamini–Hochberg FDR (`q < 0.05`) across `38` valid tests—and ALL `4` are apo→holo remodeling descriptors:**
     - `contact_loss_per_res`: **`1.9083`** vs `0.2614` (`7.30×` higher contact rupture, MWU $p = 0.000231$, **BH-FDR $q = 0.0068$**, $\delta = +0.9097$),
     - `contact_net_per_res`: **`-1.0798`** vs `-0.0467` (net contact loosening, $p = 0.000359$, **BH-FDR $q = 0.0068$**, $\delta = -0.8819$),
     - `delta_rmsd_A`: **`3.8329 Å`** vs `0.7139 Å` (`5.37×` larger backbone opening, $p = 0.000927$, **BH-FDR $q = 0.0117$**, $\delta = +0.8194$),
     - `contact_gain_per_res`: **`0.8285`** vs `0.2148` (`3.86×` more new holo wall contacts, $p = 0.003170$, **BH-FDR $q = 0.0301$**, $\delta = +0.7292$).
   - **Zero (`0`) Static-Apo Features Survive BH-FDR (`q < 0.05`) on Full `R1` Assemblies:** Static-apo `compliance_b10` (`0.0392` vs `0.0520`, $p = 0.0138, q = 0.0873, \delta = -0.6111$), `polar_aa_frac` (`0.1520` vs `0.3265`, $p = 0.0186, q = 0.1012, \delta = -0.5833$), `total_nc_deg_per_res` (`9.8789` vs `8.7000`, $p = 0.0235, q = 0.1116, \delta = +0.5625$), and `buried_frac_lt10` (`0.5124` vs `0.3268`, $p = 0.0313, q = 0.1320, \delta = +0.5347$) remain **nominal-only (`p < 0.05, q > 0.05`)**, and full-cohort X-ray B-factors (`n = 22`: `7` cryptic, `15` preformed) are non-significant (`apo_z_b`: $p = 0.2666, q = 0.5628$; `delta_z_b`: $p = 1.0000$).
   - **Why This Strengthens the Case for Stage 2+ Non-Local Models:** Because no single univariate static-apo local descriptor reliably distinguishes closed cryptic pockets from preformed pockets after multiplicity correction, detecting cryptic allosteric sites from a single static apo structure fundamentally requires **non-local, multi-scale dynamical or coherent propagation models** (e.g., ENAQT/CTQW coupled with multi-mode mechanical excitability) rather than simple local static thresholds.
3. **Q3 — Environmental & External Perturbations:**
   - Allosteric coupling $Q_{ax}$ is not an immutable topological constant: **pH / histidine protonation switches** (Webb et al. 2016, `10.1074/jbc.m116.736215`), **monovalent/divalent cation switches** (Dang & Di Cera 1996, `10.1073/pnas.93.20.10653`), **temperature-driven enthalpy–entropy compensation and sign inversion** (Tlapak-Simmons & Reinhart 1998, `10.1016/s0006-3495(98)77589-7`; Reinhart 2004, `10.1016/s0076-6879(04)80009-0`; Chodera & Mobley 2013, `10.1146/annurev-biophys-083012-130318`), **conserved water-bridge networks** (Colombo, Rau & Parsegian 1992, `10.1126/science.1585178`; Venkatakrishnan et al. 2019, `10.1073/pnas.1809251116`), **macromolecular crowding** (Zhou, Rivas & Minton 2008, `10.1146/annurev.biophys.37.032807.125817`), and **PTM codes** (Nussinov et al. 2012, `10.1016/j.tibs.2012.07.001`) can rewire, quench, or invert allosteric regulation.
4. **Q4 — Bidirectional Impact on Neighboring Pockets & Active Sites:**
   - Across `v1.2` `tier1_dev` (`n = 25`), allosteric ligand binding drives significant **net solvent-exposure opening** (`delta_rsasa = +0.0343` vs `+0.0069` Control 2A, $p = 0.0088$, $\delta = +0.309$; vs `+0.0065` background, $p = 0.0096$, $\delta = +0.347$), **apo→holo contact rupture & net loosening** (`contact_loss_per_res = 0.8543` vs `0.4987` background, $p = 0.0296$; `contact_net_per_res = -0.4186` vs `-0.1553` orthosteric, $p = 0.0264$, $\delta = -0.257$; vs `-0.1519` background, $p = 0.0125$, $\delta = -0.238$), and **apo→holo X-ray rigidification relative to background/core** (`delta_z_b = -0.1696` vs `+0.0458` background, $p = 0.0209$, `n = 22`), while simultaneously transmitting distal remodeling (`delta_rmsd_A = 2.0943 Å`, `contact_gain = 0.4592`/res, `contact_loss = 0.6144`/res) to the orthosteric active site (Popovych et al. 2006, `10.1038/nsmb1132`; Petit et al. 2009, `10.1073/pnas.0904492106`; Tzeng & Kalodimos 2012, `10.1038/nature11271`).

---

## 2. Deep Literature Synthesis Across Root-Cause Questions (Q1–Q4)

### 2.1 Q1: What Distinguishes Allosteric Pockets from Non-Allosteric Decoys & Orthosteric Sites?

Primary literature across large-scale allosteric databases (**ASBench**, Huang et al. 2015, `10.1093/bioinformatics/btv169`; **AlloBench**, Maity & Qiao 2025, `10.1021/acsomega.5c01263`) and physics-based predictors converges on **five physical discriminants** that separate true allosteric sites from both orthosteric active sites and non-allosteric surface cavities:

| Physical Discriminant | Orthosteric Active Site | Distal Allosteric Site | Non-Allosteric Surface Decoy | Primary Literature Provenance |
| :--- | :--- | :--- | :--- | :--- |
| **Pocket Geometry & Chemistry** | Deep, catalytically pre-organized cleft; enriched in polar/buried-polar catalytic residues (`buried_polar_frac = 0.236`, `30.6%` hydrophobic) | Hydrophobic/amphipathic cleft or inter-subunit hinge (`48.8%` hydrophobic); **`2.00×` enriched in aromatic residues** vs Control 2A (`0.206` vs `0.103`), depleted in surface charge | Shallow surface depressions or matched surface patches lacking aromatic/hinge lining (`25.9%` charged) | **Allosite** (Huang et al. 2013, `10.1093/bioinformatics/btt399`); **ASBench** (Huang et al. 2015, `10.1093/bioinformatics/btv169`) |
| **Normal-Mode Perturbation & Rigidity Regime** | Catalytically pre-organized; stiff local compliance (`apo_z_b = -0.190`, `z_compliance = -0.087`) | Intermediate hinge rigidity (`apo_z_b = -0.103`, `z_compliance = -0.185`) — stiffer than random surface yet softer than buried core (`-0.511`); shifts global low-frequency modes (**PARS**, **AlloPred**, **APOP**) | High local compliance / surface thermal disorder (`apo_z_b = +0.145`, `z_compliance = +0.126`); negligible global mode-frequency leverage | **PARS** (Panjkovich & Daura 2014, `10.1093/bioinformatics/btu002`); **AlloPred** (Greener & Sternberg 2015, `10.1186/s12859-015-0771-1`) |
| **Statistical-Mechanical Coupling ($\Delta g_i$)** | High bidirectional coupling to regulatory sites | High allosteric free-energy response $\Delta g_i$ upon orthosteric perturbation (**SBSMMA**) | Near-zero allosteric work $\Delta g_i \approx 0$ despite geometric pocket volume | **SBSMMA** (Guarnera & Berezovsky 2016, `10.1371/journal.pcbi.1004678`) |
| **Evolutionary Conservation & Dynamic Hotspots** | Maximally conserved across species (catalytic triad/motif) | Moderately conserved inter-species, but strongly constrained in **intra-species variation** & **SCA protein sectors** | Weak evolutionary constraint; tolerates surface mutations | Clarke et al. (2016, `10.1016/j.str.2016.03.008` — *evolutionary conservation analysis only; upstream `STRESS` solver disqualified in [NR-006](../../experiments/negative_results.md)*); Halabi & Ranganathan (2009); Faure & Lehner (2022, `ddPCA`) |
| **Residue Interaction Network (RIN) Centrality** | Primary hub of catalytic-site subgraph | High long-range contact fraction (`0.451` vs `0.376` Ctrl 2A) & multi-pathway RIN coupling bridging distal surface to active site | Peripheral / sequence-local RIN nodes (`mean_seq_sep = 29.4` vs `42.3`) | **Peter et al. (2026)** (`10.1021/acs.jcim.6c00526`, 45 μs GPCR RIN pathways); Amor & Barahona (2016) |

**Key Mechanistic Takeaway for Q1:** No single static geometric feature (volume, burial, or rSASA alone) separates allosteric pockets from matched surface decoys. True allosteric sites sit at the **intersection of (a) druggable hydrophobic/aromatic pocket chemistry, (b) intermediate hinge rigidity with long-range structural packing and dynamic mode-perturbation leverage, and (c) long-range thermodynamic/RIN coupling to the active site**.

---

### 2.2 Q2: What Separates Cryptic Allosteric Sites from Non-Allosteric Transient/Breathing Cavities?

Molecular dynamics simulations reveal dozens of transient surface cavities ("breathing motions") on any folded protein, yet only a small subset are **functional cryptic allosteric sites** (Bowman & Geissler 2012, `10.1073/pnas.1209309109`; Bowman et al. 2015, `10.1073/pnas.1417811112`). Seven verified studies clarify the physical boundary:

1. **Energetic Frustration, Plasticity & Packing Defects (Local Unfolding Propensity):**
   - **CryptoSite** (Cimermančič et al. 2016, `10.1016/j.jmb.2016.01.029`) analyzed 93 apo/holo cryptic pairs and established that cryptic sites are **less conserved than orthosteric sites but more conserved than random surface**, exhibit **protruding/flexible loops with lower packing density**, and harbor **energetically frustrated interactions** that lower the free-energy penalty of local opening.
   - **Beglov et al. (2018)** (`10.1073/pnas.1711490115`) proved across multi-crystal X-ray ensembles that true cryptic sites do **not** require rare global unfolding; instead, they occur adjacent to **pre-existing minor sub-pockets ("hot spots")** where modest side-chain/loop rearrangements (typically 2–6 Å) expose a druggable volume.
2. **Conformational Selection vs. Induced Fit:**
   - **Oleinikovas et al. (2016)** (`10.1021/jacs.6b05425`) showed via enhanced sampling (SWISH + Hamiltonian replica exchange) on TEM-1 β-lactamase, IL-2, PLK1, and p38α that cryptic pocket opening is a **hybrid of conformational selection and induced fit**: apo thermal fluctuations transiently sample partially open states (often $<1\text{–}5\%$ population), which hydrophobic/amphipathic probe molecules then stabilize and expand.
3. **Collective Mode Coupling to the Active Site (Functional vs. Silent Cryptic Pockets):**
   - **Bowman et al. (2015)** (`10.1073/pnas.1417811112`) combined Markov State Models (MSMs) with thiol-labeling experiments on TEM-1 β-lactamase to discover multiple hidden cryptic pockets and proved that **only pockets whose opening-closing transitions are dynamically correlated with active-site conformational states** modulate enzymatic catalysis.
   - **PocketMiner** (Meller et al. 2023, `10.1038/s41467-023-36699-3`) demonstrated that a geometric GNN trained on MD-derived pocket-opening labels predicts cryptic pocket locations from a **single static apo structure** (`ROC-AUC = 0.87`), confirming that multi-scale 3D neighborhood geometry encodes opening propensity even without MD.
   - **CryptoBench** (Škrhák et al. 2024, `10.1093/bioinformatics/btae745`) scaled cryptic benchmarking to **1,107 apo-holo cryptic structures**, confirming that apo-to-holo side-chain/loop remodeling is pervasive and that static holo-trained pocket detectors systematically fail on apo cryptic targets.

---

### 2.3 Q3: Environmental & External Perturbations Rewiring, Inverting, or Quenching Allostery

A static PDB structure represents a single thermodynamic micro-condition (cryogenic temperature, fixed crystal pH, specific counterions, stripped bulk solvent). Nine verified primary studies establish six physical axes where environmental perturbations fundamentally transform allosteric coupling $Q_{ax}$:

| Perturbation Axis | Physical Mechanism | Verified Quantitative / Experimental Evidence | Primary Reference (Verified DOI) |
| :--- | :--- | :--- | :--- |
| **1. Temperature & Enthalpy–Entropy Compensation** | $\Delta\Delta G_{ax}(T) = \Delta\Delta H_{ax} - T\Delta\Delta S_{ax}$; when $\Delta\Delta H_{ax}$ and $\Delta\Delta S_{ax}$ share the same sign, crossing $T^* = \Delta\Delta H_{ax}/\Delta\Delta S_{ax}$ **inverts an activator ($Q_{ax}>1$) into an inhibitor ($Q_{ax}<1$)** or quenches net coupling ($Q_{ax}=1$). | In *B. stearothermophilus* PFK across `6–40 °C` and `pH 5–9`, PEP/MgADP allosteric coupling is dominated by massive compensating $\Delta\Delta H$ and $T\Delta\Delta S$ terms; general linkage theory formalized by Reinhart (2004) & Chodera/Mobley (2013). | **Tlapak-Simmons & Reinhart (1998)** (`10.1016/s0006-3495(98)77589-7`); **Reinhart (2004)** (`10.1016/s0076-6879(04)80009-0`); **Chodera & Mobley (2013)** (`10.1146/annurev-biophys-083012-130318`) |
| **2. pH & Histidine Protonation Switches** | Protonation of buried/clustered His (`pKa ≈ 6.0–6.5`) or shifted Asp/Glu/Lys alters local electrostatic frustration and shifts conformational equilibria. | A cytoplasmic His cluster in the $\text{Na}^+/\text{H}^+$ exchanger **NHE1** confers sharp intracellular pH-sensitive phospholipid binding and allosterically gates transporter activity. | **Webb et al. (2016)** (`10.1074/jbc.m116.736215`) |
| **3. Monovalent & Divalent Ions (`Na+`, `Mg2+`, `Ca2+`)** | Specific cation coordination stabilizes catalytic loops or inter-domain salt-bridge networks, toggling between slow/fast allosteric states. | In vertebrate serine proteases (thrombin, factor Xa), a single residue (**Y225 vs P225**) creates a **`Na+`-binding allosteric switch** controlling catalytic specificity. | **Dang & Di Cera (1996)** (`10.1073/pnas.93.20.10653`) |
| **4. Conserved Water-Bridge Networks** | Buried structural waters act as polarizable, rearrangeable "molecular glue" in allosteric communication channels; osmotic water activity directly shifts $T \leftrightarrow R$ equilibria. | Hemoglobin's T→R transition couples linearly to water chemical potential (**~60 extra bound water molecules** in R vs T; Colombo 1992). Across **Class A GPCRs**, a conserved internal water network + `Na+` ion mediates activation (Venkatakrishnan 2019). | **Colombo, Rau & Parsegian (1992)** (`10.1126/science.1585178`); **Venkatakrishnan et al. (2019)** (`10.1073/pnas.1809251116`) |
| **5. Macromolecular Crowding & Confinement** | Excluded-volume effects ($300\text{–}400\text{ g/L}$ intracellular concentration) penalize expanded/disordered states, shifting equilibria toward compact or oligomeric allosteric states. | Quantitative statistical-mechanical theory shows crowding can alter association constants by orders of magnitude and bias open-vs-closed transitions. | **Zhou, Rivas & Minton (2008)** (`10.1146/annurev.biophys.37.032807.125817`) |
| **6. Post-Translational Modifications (PTMs) & Mutations** | Phosphorylation, acetylation, ubiquitination, and oncogenic mutations act as **covalent allosteric effectors** rewiring energy landscapes and switching sign/strength of coupling. | Combinatorial "allosteric PTM codes" dynamically shift conformational ensembles without orthosteric contact. | **Nussinov, Tsai, Xin & Radivojac (2012)** (`10.1016/j.tibs.2012.07.001`); Ciftci & Erman (2026) |

---

### 2.4 Q4: Bidirectional Impact on Neighboring Pockets, Active Sites & Residues

Because $\Delta\Delta G_{ax}$ is a thermodynamic state function, allosteric binding at $X$ exerts a **bidirectional, multi-modal impact** across the protein—not limited to rigid-body domain shifts:

1. **Rigidification vs. Softening (Dynamically Driven / Entropic Allostery):**
   - **Popovych et al. (2006)** (`10.1038/nsmb1132`) proved via NMR relaxation on Catabolite Activator Protein (**CAP**) that negative cooperativity between its two cAMP sites occurs **purely via conformational entropy** with zero mean structural change at the second site.
   - **Petit et al. (2009)** (`10.1073/pnas.0904492106`) demonstrated **"hidden dynamic allostery"** in **PDZ3**: removing the distal $\alpha 3$ helix causes zero structural change at the peptide-binding cleft yet reduces binding affinity **21-fold** purely by altering side-chain conformational entropy.
   - **Tzeng & Kalodimos (2012)** (`10.1038/nature11271`) generalized this across CAP mutants, proving that tuning conformational entropy alone can quantitatively dial DNA-binding affinity over orders of magnitude.
2. **Local Frustration Redistribution Across Conformational States:**
   - **Ferreiro et al. (2011)** (`10.1073/pnas.1018980108`) showed that while the structural core remains minimally frustrated, **clusters of highly frustrated contacts systematically redistribute** between apo/inactive and holo/active states—acting as movable energetic "springs" that store and release allosteric work.
3. **Active-Site Electrostatic Field Modulation:**
   - **Fried, Bagchi & Boxer (2014)** (`10.1126/science.1259802`) measured extreme active-site electric fields (`~144 MV/cm`) in ketosteroid isomerase via vibrational Stark spectroscopy and proved that **subtle sub-Ångström distal perturbations** shift active-site electric fields enough to alter transition-state stabilization by several kcal/mol.
4. **Allosteric-to-Allosteric & Orthosteric-Allosteric Cooperativity:**
   - **Nussinov & Tsai (2013)** (`10.1016/j.cell.2013.03.034`) and **Christopoulos (2014)** (`10.1124/mol.114.094342`) formalize multi-site allosteric cooperativity ($\alpha$ affinity cooperativity, $\beta$ efficacy cooperativity, probe dependence, and biased signaling).

---

## 3. Zero-Leakage Empirical Allostery Atlas on `v1.2` `tier1_dev` (`n = 25`, `25/25` Tier `R1`)

To empirically test Q1–Q4 without any leakage into `tier2_holdout` or `tier3_challenge`, [profile_tier1_allostery.py](../../scripts/profile_tier1_allostery.py) evaluates locked `v1.2` `data/benchmarks/tier1_dev.json` (`16` preformed + `9` cryptic; `22` X-ray + `3` Cryo-EM; `14` obligate dimers/PPI + `5` cryptic rearranged + `4` large multidomain + `2` compact globular; `18` synthetic drug-like + `7` endogenous metabolite; median `612 aa`; **`25/25` Tier `R1`** with manifest `fallback_resolution_A`; **`22/22` X-ray `b_factor_valid = True`**). All numbers below match [tier1_allostery_atlas.json](../../data/structures/tier1_allostery_atlas.json) verbatim.

### 3.1 4-Way Comparative Atlas Across All `v1.2` `tier1_dev` Targets (`n = 25`)

*All tests are two-sided paired Wilcoxon signed-rank tests (nominal `p`, unadjusted across 38 valid offline metrics) and Cliff's delta (`δ`, positive = Allosteric > Comparator) across all 25 locked `v1.2` targets (`n_pairs = 25`, except `apo_z_b` where `n_pairs = 22`, `delta_z_b` where `n_pairs = 22` vs Control 2A/core/bg and `21` vs ortho, and apo→holo remodeling vs ortho where `n_pairs = 24`). Control 2A achieved strict distance matching on `19/25` (`76%`) targets (`2` `exact`, `14` `dist_strict_overlap_rel`, `3` `dist_strict_burial_rel`, plus `1` `dist_moderate`, `5` `relaxed_dist_10A`).*

| Feature / Physical Axis | Distal Allosteric (`n=25`) | Orthosteric Active (`n=25`) | Control 2A Decoys (`n=25`) | Buried Core (`n=25`) | Allo vs. Ctrl 2A (`p` / `δ`) | Allo vs. Ortho (`p` / `δ`) | Allo vs. Core (`p` / `δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hydrophobic AA frac** | **`0.4877`** | `0.3060` | `0.4675` | `0.6872` | `0.5965` / `+0.149` | **`2.87e-04` / `+0.530`** | **`1.01e-05` / `-0.664`** |
| **Charged AA frac** | **`0.2019`** | `0.3010` | `0.2586` | `0.0768` | **`0.0296` / `-0.360`** | `0.1135` / `-0.302` | **`8.80e-05` / `+0.659`** |
| **Aromatic AA frac** | **`0.2056`** | `0.1439` | `0.1029` | `0.1446` | **`0.0013` / `+0.357`** | `0.2238` / `+0.235` | `0.1817` / `+0.114` |
| **Gly/Pro hinge frac** | `0.1059` | `0.1213` | `0.1078` | `0.0903` | `0.8740` / `+0.029` | `0.6639` / `-0.094` | `0.4578` / `+0.139` |
| **H-bonds / res** | `2.9528` | `2.9517` | `3.0834` | `3.4698` | `0.5424` / `-0.136` | `0.9789` / `-0.010` | **`0.0067` / `-0.360`** |
| **Salt bridges / res** | `0.0836` | `0.1685` | `0.0961` | `0.0585` | `0.3458` / `-0.238` | `0.1208` / `-0.293` | `0.4073` / `+0.037` |
| **Hydrophobic contacts / res** | **`2.3479`** | `1.4907` | `2.1020` | `3.6818` | `0.2304` / `+0.130` | **`0.0015` / `+0.626`** | **`1.13e-06` / `-0.827`** |
| **Total non-cov. deg / res** | **`9.1244`** | `8.9549` | `8.5543` | `11.5295` | **`0.0342` / `+0.216`** | `0.7510` / `+0.014` | **`5.96e-08` / `-0.955`** |
| **Mean rSASA** | **`0.1996`** | `0.2153` | `0.2425` | `0.0280` | **`0.0105` / `-0.306`** | `0.7510` / `-0.053` | **`5.96e-08` / `+1.000`** |
| **Surface frac (`rSASA ≥ 0.15`)** | `0.5056` | `0.5518` | `0.5712` | `0.0000` | `0.1199` / `-0.246` | `0.4578` / `-0.096` | **`1.22e-05` / `+1.000`** |
| **Buried frac (`rSASA < 0.10`)** | `0.3936` | `0.3380` | `0.3521` | `1.0000` | `0.4908` / `+0.109` | `0.3835` / `+0.134` | **`1.22e-05` / `-1.000`** |
| **Packing (`ca_neighbors_10a`)** | **`19.0739`** | `19.6968` | `17.6135` | `22.6969` | **`0.0160` / `+0.318`** | `0.5077` / `-0.171` | **`4.17e-06` / `-0.744`** |
| **Mean sequence sep.** | **`42.3404`** | `36.3384` | `29.3645` | `40.5839` | **`0.0042` / `+0.344`** | `0.1409` / `+0.133` | `0.8532` / `-0.101` |
| **Long-range contact frac** | **`0.4511`** | `0.4336` | `0.3755` | `0.5222` | **`0.0013` / `+0.434`** | `0.4578` / `+0.046` | **`5.56e-04` / `-0.437`** |
| **Apo Tier R1 B-factor $z_B$ (`n=22`)** | **`-0.1031`** | `-0.1904` | `+0.1453` | `-0.4425` | **`0.0209` / `-0.384`** | `0.4826` / `+0.186` | **`0.0019` / `+0.636`** |
| **Contact energy mean $\bar{\varepsilon}$** | `-1.0053` | `-0.9745` | `-1.0409` | `-0.9626` | `0.3525` / `+0.184` | `0.5782` / `-0.120` | `0.2200` / `-0.066` |
| **Frustration proxy $z$** | `-0.0292` | `+0.0055` | `-0.0631` | `+0.0156` | `0.3525` / `+0.197` | `0.5602` / `-0.168` | `0.2002` / `-0.091` |
| **Buried polar/charged frac** | **`0.1532`** | `0.2360` | `0.1159` | `0.2533` | `0.1199` / `+0.226` | **`0.0264` / `-0.318`** | **`3.76e-04` / `-0.661`** |
| **Kirchhoff 1-body $z(L_{jj}^+)$** | **`-0.1850`** | `-0.0867` | `+0.1263` | `-0.5108` | **`2.21e-05` / `-0.472`** | `0.5249` / `-0.123` | **`8.08e-04` / `+0.546`** |
| **Thermal sens. $\|dw/d\beta\|_{\text{norm}}$** | `2.0587` | `2.1032` | `1.9708` | `1.9180` | `0.5249` / `+0.088` | `0.7112` / `+0.005` | `0.0516` / `+0.270` |
| **Raw 2-body bond propensity** | `0.0003` | `0.0195` | `0.0005` | `0.0019` | **`0.0483` / `-0.155`** | **`5.96e-08` / `-1.000`** | **`5.96e-08` / `-0.942`** |
| **Effective resistance to ortho** | **`0.1008`** | `0.0791` | `0.1055` | `0.0861` | **`2.50e-04` / `-0.162`** | **`2.50e-04` / `+0.450`** | **`7.50e-05` / `+0.328`** |
| **Weighted shortest path** | `0.9055` | `0.0000` | `0.8811` | `0.6345` | `0.4742` / `+0.046` | **`5.96e-08` / `+1.000`** | **`1.03e-04` / `+0.472`** |
| **Min Cα dist to ortho (Å)** | `25.0804` | `0.0000` | `23.6959` | `17.5204` | **`1.40e-04` / `+0.133`** | **`5.96e-08` / `+1.000`** | **`7.50e-05` / `+0.606`** |
| **Apo→Holo $\Delta\text{RMSD}$ (Å)** | `1.8367` | `2.0943` | `2.3851` | `1.6196` | `0.6721` / `+0.040` | `0.1974` / `+0.111` | **`0.0074` / `+0.235`** |
| **Apo→Holo $\Delta\text{rSASA}$** | **`+0.0343`** | `+0.0162` | `+0.0069` | `+0.0136` | **`0.0088` / `+0.309`** | `0.1355` / `+0.215` | `0.1199` / `+0.190` |
| **Apo→Holo $\Delta z_B$ (`n=22/21`)** | `-0.1696` | `+0.0342` | `-0.0243` | `+0.0326` | `0.1659` / `-0.384` | `0.0822` / `-0.365` | **`0.0229` / `-0.566`** |
| **Apo→Holo contacts gained/res** | `0.4357` | `0.4592` | `0.3150` | `0.3732` | `0.2872` / `+0.048` | `0.6051` / `-0.069` | `0.7751` / `-0.027` |
| **Apo→Holo contacts lost/res** | `0.8543` | `0.6144` | `0.4958` | `0.5699` | `0.0551` / `+0.056` | `0.1808` / `+0.104` | `0.1645` / `+0.016` |
| **Apo→Holo net contacts/res** | **`-0.4186`** | `-0.1553` | `-0.1809` | `-0.1967` | `0.0626` / `-0.181` | **`0.0264` / `-0.257`** | **`0.0393` / `-0.197`** |

> **Allo vs. Background (`n = 25`) Key Significant Signals:** Distal allosteric sites exhibit **`1.95×` aromatic enrichment** (`0.2056` vs `0.1053`, $p = 0.0034$, $\delta = +0.360$), **lower surface charge** (`0.2019` vs `0.2588`, $p = 0.0255$, $\delta = -0.363$), **higher long-range contact fraction** (`0.4511` vs `0.3981`, $p = 0.0088$, $\delta = +0.338$), **stiffer Kirchhoff 1-body compliance** (`z_compliance_b10 = -0.1850` vs `+0.0044`, $p = 0.0115$, $\delta = -0.507$), **stronger apo→holo contact rupture, solvent opening & X-ray rigidification** (`contact_loss = 0.8543` vs `0.4987`, $p = 0.0296$; `contact_net = -0.4186` vs `-0.1519`, $p = 0.0125$; `delta_rsasa = +0.0343` vs `+0.0065`, $p = 0.0096$; `delta_z_b = -0.1696` vs `+0.0458`, $p = 0.0209$, `n = 22`), while raw unnormalized 2-body bond propensity remains suppressed relative to proximal background (`0.0003` vs `0.0013`, $p = 1.19 \times 10^{-7}$, $\delta = -0.856$).

---

### 3.2 Stratified Atlas: Cryptic (`n = 9`) vs. Preformed (`n = 16`) Allosteric Sites (`v1.2`, `25/25` `R1`)

*Two-sided Mann–Whitney U (nominal `p`, plus Benjamini–Hochberg FDR `q` across all 38 valid offline metrics) and Cliff's delta (`δ`, positive = Cryptic > Preformed) evaluated on `allosteric_distal` residues. **Multiplicity Disclosure:** With all `25/25` assemblies parsed at atomic `R1` resolution, **exactly `4` features survive BH-FDR (`q < 0.05`)—all four are apo→holo remodeling signatures (`contact_loss_per_res`, `contact_net_per_res`, `delta_rmsd_A`, `contact_gain_per_res`)—while `0` static-apo features survive BH-FDR (`q < 0.05`)**.*

| Metric on Allosteric Site | Cryptic (`n = 9`) | Preformed (`n = 16`) | MWU $p$ | BH-FDR $q$ | Cliff's $\delta$ | Biophysical Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Apo→Holo `contact_loss_per_res`** | **`1.9083`** | **`0.2614`** | **`0.000231`** | **`0.0068`** | **`+0.9097`** | **`7.30×`** more apo contacts ruptured as closed cryptic pocket opens (survives BH-FDR) |
| **Apo→Holo `contact_net_per_res`** | **`-1.0798`** | **`-0.0467`** | **`0.000359`** | **`0.0068`** | **`-0.8819`** | Net contact rupture on cryptic opening vs. near-neutral preformed docking (survives BH-FDR) |
| **Apo→Holo `delta_rmsd_A`** | **`3.8329 Å`** | **`0.7139 Å`** | **`0.000927`** | **`0.0117`** | **`+0.8194`** | **`5.37×`** larger local backbone opening upon effector binding (survives BH-FDR) |
| **Apo→Holo `contact_gain_per_res`** | **`0.8285`** | **`0.2148`** | **`0.003170`** | **`0.0301`** | **`+0.7292`** | **`3.86×`** more new holo contacts formed in rearranged cryptic walls (survives BH-FDR) |
| *Static `compliance_b10`* *(nominal)* | `0.0392` | `0.0520` | `0.0138` | `0.0873` | `-0.6111` | Nominal tendency toward stiffer pre-opening scaffold (`p < 0.05`, does not survive BH-FDR) |
| *Apo→Holo `delta_rsasa`* *(nominal)* | `+0.0702` | `+0.0141` | `0.0138` | `0.0873` | `+0.6111` | `4.98×` larger net solvent-exposure gain as cryptic cavity opens (nominal) |
| *Static `polar_aa_frac`* *(nominal)* | `0.1520` | `0.3265` | `0.0186` | `0.1012` | `-0.5833` | Depleted in exposed polar side chains relative to preformed pockets (nominal) |
| *Static `total_nc_deg_per_res`* *(nominal)* | `9.8789` | `8.7000` | `0.0235` | `0.1116` | `+0.5625` | Mildly denser non-covalent packing in closed apo state (nominal) |
| *Static `buried_frac_lt10`* *(nominal)* | `0.5124` | `0.3268` | `0.0313` | `0.1320` | `+0.5347` | Over half of cryptic-pocket residues are occluded (`rSASA < 0.10`) in static apo (nominal) |
| `rsasa_mean` | `0.1529` | `0.2259` | `0.0508` | `0.1833` | `-0.4861` | Borderline lower static solvent accessibility |
| `aromatic_aa_frac` | `0.1285` | `0.2490` | `0.0540` | `0.1833` | `-0.4792` | Preformed pockets carry `1.94×` higher static aromatic lining |
| `gnm_corr_ortho` | `0.0616` | `0.1111` | `0.0579` | `0.1833` | `-0.4722` | Borderline lower harmonic static-apo GNM correlation to active site |
| `apo_z_b` (`n=7/15` X-ray) | `-0.2783` | `-0.0213` | `0.2666` | `0.5628` | `-0.3143` | Full-cohort X-ray apo B-factors are non-significant between strata |
| `delta_z_b` (`n=7/15` X-ray) | `-0.1695` | `-0.1697` | `1.0000` | `1.0000` | `-0.0095` | Full-cohort apo→holo B-factor shift is identical across strata |

---

### 3.3 Cross-Validation Against Large-Scale Literature Meta-Statistics

| Empirical `v1.2` `tier1_dev` (`n=25`, `25/25` `R1`) Finding | Large-Scale Literature Meta-Statistic | Agreement / Nuance |
| :--- | :--- | :--- |
| **Hydrophobic enrichment vs. orthosteric (`0.488` vs `0.306`, $p = 2.87 \times 10^{-4}$), buried-polar depletion ($p = 0.0264$), and `2.00×` aromatic enrichment vs. Control 2A ($p = 0.0013$)** | **ASBench** (Huang et al. 2015) & **Allosite** (Huang et al. 2013): allosteric sites are more hydrophobic/aromatic and less polar-catalytic than orthosteric active sites | **Strong Concordance** |
| **Intermediate hinge-rigidity regime (`z_compliance = -0.185` vs `+0.126` Ctrl 2A, $p = 2.21 \times 10^{-5}$; `apo_z_b = -0.103` vs `+0.145` Ctrl 2A, $p = 0.0209$, `n=22`)** | **PARS** (Panjkovich & Daura 2014), **SBSMMA** (Guarnera 2016) & **APOP** (Kumar et al. 2023): functional allosteric sites sit at mechanically coupled hinge boundaries, stiffer than random surface loops yet softer than buried cores (`-0.511`) | **Strong Concordance** — directly explains why physics-guided mode-perturbation hybrids (`apop`) outperform bare geometric cavity volume |
| **Zero univariate static-apo features survive BH-FDR (`q < 0.05`) between cryptic and preformed sites (only nominal trends in `compliance_b10`, `total_nc_deg_per_res`, `buried_frac_lt10`, `polar_aa_frac`)** | **CryptoSite** (Cimermančič et al. 2016), **PocketMiner** (Meller et al. 2023) & **CryptoBench** (Škrhák et al. 2024): closed cryptic sites lack simple univariate static-apo markers and require multi-scale dynamic or learned 3D neighborhood representations | **Strong Concordance** — strengthens the biophysical mandate for non-local, multi-scale Stage 2+ models |
| **Massive apo→holo contact rupture (`1.91` vs `0.26`, $q = 0.0068$), backbone opening (`3.83 Å` vs `0.71 Å`, $q = 0.0117$), contact gain (`0.83` vs `0.21`, $q = 0.0301$), and net contact loosening (`-1.08` vs `-0.05`, $q = 0.0068$)** | **ASD v3.0** (Shen et al. 2016, `1,688` pairs): `92.6%` show local backbone motion; **CryptoBench** (`1,107` structures): cryptic opening driven by loop/side-chain remodeling | **Strong Concordance** |
| **Raw 2-body bond propensity decays with distance even under distance-matched Control 2A ($p = 0.0483$ vs Ctrl 2A, $p = 1.19 \times 10^{-7}$ vs bg)** | **Amor & Barahona (2016)** & **Wu et al. (2021, `432` structures)**: bond-to-bond propensity achieves `83.9%` ASBench recovery **only after quantile regression against distance from the active site** | **Exact Mathematical Confirmation** — confirms distance residualization is mandatory |

---

## 4. Nominated 3D Biomolecular Structure Viewer Exemplars (`v1.2` `tier1_dev`)

Two representative monomeric Tier `R1` X-ray exemplars (1 preformed, 1 cryptic) are nominated directly from [tier1_allostery_atlas.json](../../data/structures/tier1_allostery_atlas.json) for immediate 3D visual inspection (color-coding Orthosteric = red, Distal Allosteric = cyan/blue, Control 2A Matched Decoy Patch = yellow/gray):

### Exemplar 1 (Preformed): `2QXF_3HL8_BBP` — *Escherichia coli* (strain K12) Exodeoxyribonuclease I (`sbcB`)
- **UniProt:** `P04995` | **Stratum:** `preformed` (`compact_globular`, monomer Chain `A`, `N = 433` aa, `synthetic_drug_like`) | **Resolution:** `1.50 Å` X-ray (`Tier R1`) | **Pocket RMSD:** `0.859 Å` | **Control 2A Tolerance:** `dist_strict_overlap_rel`
- **Apo / Holo mmCIF (fetched via `make fetch-structures`):** `data/benchmarks/structures/pdb_00002qxf.cif` (Chain `A`) → `data/benchmarks/structures/pdb_00003hl8.cif` (synthetic allosteric inhibitor `BBP`)
- **Orthosteric Residues (11 aa):** `A:15, A:16, A:17, A:18, A:20, A:21, A:63, A:66, A:67, A:107, A:165`
- **Distal Allosteric Residues (10 aa):** `A:228, A:245, A:264, A:312, A:313, A:317, A:327, A:330, A:331, A:334`
- **Control 2A Representative Matched Decoy Patch (10 aa):** `A:375, A:376, A:378, A:379, A:380, A:382, A:383, A:396, A:397, A:398`

### Exemplar 2 (Cryptic): `4M5X_5N9R_8RN` — *Homo sapiens* Ubiquitin C-Terminal Hydrolase 7 (`USP7`)
- **UniProt:** `Q93009` | **Stratum:** `cryptic` (`cryptic_rearranged`, monomer Chain `A`, `N = 339` aa, `synthetic_drug_like`) | **Resolution:** `2.187 Å` X-ray (`Tier R1`) | **Pocket RMSD:** `2.313 Å` | **Control 2A Tolerance:** `dist_strict_overlap_rel`
- **Apo / Holo mmCIF (fetched via `make fetch-structures`):** `data/benchmarks/structures/pdb_00004m5x.cif` (Chain `A`) → `data/benchmarks/structures/pdb_00005n9r.cif` (synthetic cryptic allosteric inhibitor `8RN` / FT671)
- **Orthosteric Residues (14 aa):** `A:248, A:249, A:312, A:313, A:314, A:315, A:317, A:327, A:339, A:340, A:342, A:343, A:344, A:383`
- **Distal Allosteric Residues (18 aa):** `A:224, A:295, A:296, A:297, A:351, A:405, A:406, A:407, A:408, A:409, A:410, A:420, A:456, A:459, A:460, A:461, A:465, A:514`
- **Control 2A Representative Matched Decoy Patch (18 aa):** `A:209, A:213, A:214, A:215, A:216, A:217, A:266, A:267, A:268, A:269, A:270, A:271, A:272, A:273, A:274, A:275, A:483, A:485`

---

## 5. Concrete First-Principles Design Rules for Stage 2+ Modeling

Every physics-inspired graph/mode solver (Stage 2) and quantum-native simulator (Stage 2+: CTQW / ENAQT / coupled-oscillator Hamiltonian) MUST obey six engineering rules derived directly from Sections 2–3:

1. **Rule 1 — Mandatory Distance-Conditioned Residualization of All 2-Body Propagators:**
   - Because raw 2-body transfer-current propensity $M = \frac{1}{2}W B^T L^+ B$, heat kernels, and equilibrium random-walk probabilities decay monotonically with distance $d_j$ from the orthosteric seed (`0.0003` vs `0.0013` background, $p = 1.19 \times 10^{-7}$ on `v1.2` `tier1_dev`), **every Stage 2+ propagator MUST either generate genuine non-monotonic coherent resonance or apply distance-conditioned quantile regression / distance-shell $z$-scoring** ($s_j^{\text{adj}} = (s_j - \hat{\mu}(d_j))/\hat{\sigma}(d_j)$) before ranking distal sites.
2. **Rule 2 — Decouple 2-Body Communication Coupling from 1-Body Hinge Rigidity, Multi-Scale Packing & Pocket Chemistry:**
   - Distal allosteric pockets sit in an **intermediate hinge-rigidity regime** (`z_compliance_b10 = -0.1850` vs `+0.1263` Control 2A, $p = 2.21 \times 10^{-5}$; `apo_z_b = -0.1031` vs `+0.1453`, $p = 0.0209$, `n = 22`), are **strongly hydrophobic & `2.00×` aromatic** (`0.4877` vs `0.3060` ortho, $p = 2.87 \times 10^{-4}$; `0.2056` vs `0.1029` Control 2A, $p = 0.0013$), and exhibit **elevated long-range contact topology** (`long_range_contact_frac = 0.4511`, $p = 0.0013$). Because **zero** single static-apo features survive BH-FDR between cryptic and preformed strata, Stage 2+ architectures MUST fuse **orthogonal channels**: (i) **2-body orthosteric-to-distal coupling** (ENAQT / coherent transfer probability / distance-adjusted bond propensity) and (ii) **multi-scale 1-body hinge excitability & pocket chemistry** (aromatic/hydrophobic lining, intermediate mechanical compliance, collective low-frequency ANM/NMA leverage).
3. **Rule 3 — Physicochemical Energy-Weighted Graphs Over Bare $1/d^2$ Geometry (Respecting `R1`/`R2`/`R3`):**
   - Preserve `evalpipe.hygiene` resolution guardrails (`evalpipe 0.5.1`): on Tier `R1` X-ray structures, use heavy-atom physicochemical edge energies $\varepsilon_{ij}$ (H-bonds, salt bridges, hydrophobic, aromatic $\pi$, cation-$\pi$) so thermal sweeps $\beta \in [0.5, 2.0]$ resolve non-harmonic heat-capacity structure $C_V(\beta)$; verify intermediate-resolution robustness via `degrade_structure_to_r2` (Cβ `cg_cbeta`) and low-resolution robustness via `degrade_structure_to_r3` (Cα-only) with an honest `r3_policy`.
4. **Rule 4 — Temperature ($\beta$) & Dephasing ($\gamma$) as First-Class Physical Control Knobs:**
   - Grounded in Q3 (enthalpy–entropy compensation & thermal crossover) and ENAQT physics, sweep inverse temperature $\beta$ (classical Boltzmann weights) and local dephasing rates $\gamma_i$ (quantum Lindblad/ENAQT, optionally informed by `b_factor_valid`-gated Tier `R1` apo $z_B$ or AlphaFold pLDDT) rather than fixing a single arbitrary temperature or unitary-only evolution.
5. **Rule 5 — Guard Against Environmental & Solvation Blind Spots:**
   - Because static stripped apo structures omit buried structural waters (Colombo 1992, Venkatakrishnan 2019), `Na+`/`Mg2+` cofactors (Dang & Di Cera 1996), and pH-dependent His protonation states (Webb 2016), log all stripped cofactors/ions/waters as explicit provenance metadata and avoid over-penalizing pockets containing buried polar/His/charged clusters that coordinate water or ions in vivo.
6. **Rule 6 — Evaluate Bidirectional Reciprocity, Control 2A Symmetry-Preserving Null & Size-Residualized Specificity:**
   - Every candidate solver must pass **1-patch symmetry-preserving Control 2A + `±3.0 Å` distance-shell residue null**, **Core Nulls `N1`/`N2`/`N4`**, and native **`evalpipe specificity` (co-primary `size_residualized_sep_auroc` on `v1.2` `aux_rigid_negatives`)** (`evalpipe 0.5.1` / `Protocol v3.4`) on locked `v1.2` `tier1_dev` (`n = 25`), verifying that signal arises from **true long-range structural-thermodynamic coupling** rather than surface exposure, patch size, oligomer symmetry, protein length, or proximity to the active site.

---

## 6. Complete Verified Bibliography (`31` Curated Primary Papers)

Full BibTeX citations for all 31 primary papers are consolidated in [references.bib](../references.bib).

- **Q1 (8 papers):** Huang et al. (2013, `10.1093/bioinformatics/btt399`); Panjkovich & Daura (2014, `10.1093/bioinformatics/btu002`); Greener & Sternberg (2015, `10.1186/s12859-015-0771-1`); Huang et al. (2015, `10.1093/bioinformatics/btv169`); Clarke et al. (2016, `10.1016/j.str.2016.03.008` — *conservation theory only; solver disqualified in `NR-006`*); Guarnera & Berezovsky (2016, `10.1371/journal.pcbi.1004678`); Maity & Qiao (2025, `10.1021/acsomega.5c01263`); Peter et al. (2026, `10.1021/acs.jcim.6c00526`).
- **Q2 (7 papers):** Bowman & Geissler (2012, `10.1073/pnas.1209309109`); Bowman et al. (2015, `10.1073/pnas.1417811112`); Cimermančič et al. (2016, `10.1016/j.jmb.2016.01.029`); Oleinikovas et al. (2016, `10.1021/jacs.6b05425`); Beglov et al. (2018, `10.1073/pnas.1711490115`); Meller et al. (2023, `10.1038/s41467-023-36699-3`); Škrhák et al. (2024, `10.1093/bioinformatics/btae745`).
- **Q3 (9 papers):** Colombo, Rau & Parsegian (1992, `10.1126/science.1585178`); Dang & Di Cera (1996, `10.1073/pnas.93.20.10653`); Tlapak-Simmons & Reinhart (1998, `10.1016/s0006-3495(98)77589-7`); Reinhart (2004, `10.1016/s0076-6879(04)80009-0`); Zhou, Rivas & Minton (2008, `10.1146/annurev.biophys.37.032807.125817`); Nussinov et al. (2012, `10.1016/j.tibs.2012.07.001`); Chodera & Mobley (2013, `10.1146/annurev-biophys-083012-130318`); Webb et al. (2016, `10.1074/jbc.m116.736215`); Venkatakrishnan et al. (2019, `10.1073/pnas.1809251116`).
- **Q4 (7 papers):** Popovych et al. (2006, `10.1038/nsmb1132`); Petit et al. (2009, `10.1073/pnas.0904492106`); Ferreiro et al. (2011, `10.1073/pnas.1018980108`); Tzeng & Kalodimos (2012, `10.1038/nature11271`); Nussinov & Tsai (2013, `10.1016/j.cell.2013.03.034`); Christopoulos (2014, `10.1124/mol.114.094342`); Fried, Bagchi & Boxer (2014, `10.1126/science.1259802`).
