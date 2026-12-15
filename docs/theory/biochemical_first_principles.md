# First-Principles Bio-Chemical & Ensemble Framework for Protein Allostery
## Global Quantum + AI Challenge 2026 — Domain Foundation for Non-Biology Researchers

> **Evidence Base:** Grounded in the `47`-paper physics/biochemistry core slice (`P1–P4`: `29` + `B1–B4`: `18`) of our **`240`-entry canonical bibliography** ([references.bib](../references.bib)), live multi-database profiling across **UniProt, InterPro, AlphaFold v6, STRING, Reactome, and RCSB PDB** ([biochemical_profiles.json](../../data/structures/biochemical_profiles.json)), and local atomic-chemistry & exact Kirchhoff thermostatistics computations ([biochemical_analysis.json](../../data/structures/biochemical_analysis.json), zero classical MD inputs). For `Q1–Q4` mechanistic determinants, the zero-leakage **`v1.2` `tier1_dev` (`n = 25`)** 4-way empirical atlas (`evalpipe 0.5.0` / Protocol `v3.4` across `50` active baselines), and the 6 Stage 2–5 modeling design rules, see the companion dossier [allostery_first_principles_atlas.md](allostery_first_principles_atlas.md).

---

## 1. Why Static Geometry Fails: From "Lock-and-Key" to Conformational Ensembles

If you come from physics, computer science, or engineering, the most misleading mental model of a protein is a **rigid 3D CAD mesh** (a single static PDB crystal structure). In reality, a protein at physiological temperature ($T \approx 310\text{ K}$, $k_B T \approx 0.616\text{ kcal/mol}$) is a **fluctuating statistical-mechanical ensemble** of conformations distributed over a rugged free-energy landscape $G(\mathbf{x})$:

$$P(\mathbf{x}; T, \mu_L, \text{pH}, \text{mut}) = \frac{e^{-\beta G(\mathbf{x})}}{Z}, \qquad Z = \int e^{-\beta G(\mathbf{x})}\, d\mathbf{x}, \qquad \beta = \frac{1}{k_B T}$$

Because the energy gaps between functionally distinct conformational states are often only **$1\text{–}5\text{ kcal/mol}$** (a few $k_B T$ — comparable to 1–2 hydrogen bonds!), a protein does not sit in one fixed shape. Instead, it continuously samples a probability distribution of microstates. A PDB crystal structure is merely the **low-temperature, crystal-packed mode** of that distribution — and as **Motlagh, Wrabl, Li & Hilser (2014, *Nature*)** emphasize, cryogenic X-ray crystallography frequently **masks alternative, functionally critical conformations** that are populated at room temperature.

### 1.1 Fenton's Strict Thermodynamic Definition: The 4-Complex Box (2008)
A common engineering misconception is defining allostery as *"a shape change caused by binding one ligand."* **Aron W. Fenton (2008, *Trends Biochem. Sci.*, `PMC2574622`)** proved why that definition is fundamentally broken: binding *any* ligand can locally deform a protein without affecting anything else.

Strictly, **allostery ("the second secret of life") is a comparative thermodynamic coupling between two distinct binding sites** — an orthosteric active site ($A$) and a distal allosteric site ($X$). Because each site can be empty or occupied, rigorous allostery requires **four protein complexes** forming a closed thermodynamic cycle (`E`, `EA`, `EX`, `XEA`):

$$Q_{ax} = \frac{K_{ia}}{K_{ia/x}} = \frac{K_{ix}}{K_{ix/a}}, \qquad \Delta\Delta G_{ax} = -RT \ln Q_{ax} = \Delta\Delta H_{ax} - T \Delta\Delta S_{ax}$$

- **$Q_{ax} > 1$ ($\Delta\Delta G_{ax} < 0$):** Allosteric activation (binding $X$ increases affinity for $A$).
- **$Q_{ax} < 1$ ($\Delta\Delta G_{ax} > 0$):** Allosteric inhibition (binding $X$ decreases affinity for $A$).
- **$Q_{ax} = 1$ ($\Delta\Delta G_{ax} = 0$):** No net coupling — **even if** large compensating enthalpy and entropy changes occur ("silent" allosteric coupling via enthalpy–entropy compensation!).
- **Reciprocity (Thermodynamic Symmetry):** Because $\Delta\Delta G_{ax}$ is a state function around a closed cycle, the effect of $X$ on $A$ is **identically equal** to the effect of $A$ on $X$. That mathematical symmetry is why **seeding a signal at the known orthosteric site ($A$) and measuring response at distal surface sites ($X$)** is physically equivalent to asking which distal sites can regulate $A$!

### 1.2 Motlagh & Hilser's Ensemble Allostery Model (EAM, 2014)
**Motlagh et al. (2014, *Nature*, `PMC4224315`)** unified all historical allostery models (MWC concerted, KNF sequential, and dynamic/entropic allostery) into a single **Ensemble Allostery Model (EAM)**:
- Decompose a protein into coupled domains or cooperative units (e.g., 1 functional domain + 2 effector domains yield $2^3 = 8$ thermodynamic microstates), each with an intrinsic stability $\Delta G_i$ and inter-domain interaction free energy $\Delta g_{\text{int}}$.
- **Population Shift (not Mechanical Lever Pushing):** Binding an allosteric effector ($X$) does not "force" the protein into a brand-new geometry; it stabilizes a subset of **pre-existing** states (e.g., by $\sim 3\text{ kcal/mol}$), shifting the Boltzmann probability mass across the entire ensemble. Even a state populated at only **$1\text{–}5\%$** in the apo ensemble can cross the transition threshold and dominate once stabilized!
- **Dynamic / Entropic Allostery (Allostery Without Mean Shape Change):** Because $\Delta\Delta G_{ax} = \Delta\Delta H_{ax} - T\Delta\Delta S_{ax}$, a distal binding event can dramatically alter active-site affinity **with zero change in the average 3D crystal structure** simply by tightening or loosening vibrational/rotamer fluctuations ($\Delta\Delta S_{ax}$). For example, deleting the distal $\alpha 3$ helix of PDZ3 causes a **25-fold drop in peptide binding affinity** driven purely by conformational entropy, while hemoglobin's T-to-R transition couples to **~60 bound water molecules**!
- **Wodak et al. (2019, *Structure*, `PMC6688844`)** reinforce this synthesis: allostery is mediated by a spectrum ranging from rigid-body domain hinges to "soft" collective modes and local order–disorder transitions, and **Shen et al. (2016, *NAR*, ASD v3.0)** show across **1,688 apo/holo structural pairs** that **92.6% of allosteric sites exhibit local backbone motions** and **5.9% exhibit side-chain motions** upon modulator binding — proving that static apo pocket geometry alone systematically misses cryptic pockets unless backbone plasticity is modeled.

---

## 2. Condition Dependence & Temperature Factors ($T$, B-Factors, Mutations, Ligands)

Your team highlighted a central physical insight: **structural and geometric representations transform with conditions such as temperature, mutations, pH, and ligands.** Here is the exact first-principles physics connecting condition dependence to static PDB observables:

### 2.1 Crystallographic Temperature Factors (Debye–Waller B-Factors)
Every atom in an X-ray PDB/mmCIF file carries an isotropic thermal displacement parameter (`_atom_site.B_iso_or_equiv`):

$$B_i = \frac{8\pi^2}{3} \langle u_i^2 \rangle \qquad (\text{units: }\text{Å}^2)$$

where $\langle u_i^2 \rangle$ is the mean-square atomic displacement around its equilibrium position. In a harmonic Elastic Network Model (GNM/ANM), thermal equipartition directly links B-factors to the **diagonal of the graph Laplacian pseudoinverse**:

$$\langle u_i^2 \rangle = \frac{3 k_B T}{\gamma} \left( L^+ \right)_{ii}$$

Because absolute B-factors vary across crystals (different resolutions and lattice packing), comparing across apo and holo structures requires **per-chain $z$-scoring** ($z_i = (B_i - \mu_B)/\sigma_B$).

**Our Direct Empirical Verification on Benchmark PDBs ([biochemical_analysis.json](../../data/structures/biochemical_analysis.json)):**

| Target Transition | Region | Apo $z(B_{C\alpha})$ | Holo $z(B_{C\alpha})$ | Shift $\Delta z$ (Holo − Apo) | Physical Interpretation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **KRAS G12C** (`4OBE` B → `6OIM` A) | Orthosteric GDP site (18 aa) | `-0.1233` | `-0.4431` | **`-0.3198`** | Rigidified around GDP/P-loop upon covalent Sotorasib locking |
| **KRAS G12C** (`4OBE` B → `6OIM` A) | **Distal Switch-II Cryptic Core (14 aa)** | **`-0.4706`** | **`+1.0132`** | **`+1.4838`** *(side-chain `+1.4988`)* | **Massive thermal remodeling:** Apo Switch-II is packed/closed (`AUROC=0.244, p=0.0016` vs bg); Sotorasib opens and elevates Switch-II thermal mobility (`AUROC=0.747, p=0.0025`) |
| **BCR-ABL1** (`1OPL` A → `5MO4` A) | Orthosteric ATP site (26 aa) | `-0.1661` | `-0.1268` | `+0.0393` | Well-ordered active cleft in both states |
| **BCR-ABL1** (`1OPL` A → `5MO4` A) | **Distal Myristoyl Pocket (20 aa)** | `-0.4650` | `-0.1830` | **`+0.2820`** | Pre-formed hydrophobic C-lobe pocket remains comparatively well-ordered |

> **Resolution Guardrail on B-Factors (`evalpipe 0.5.0` / `evalpipe.hygiene`):** B-factor $z$-scores are enabled **only** for Tier `R1` X-ray crystal structures (`b_factor_valid = True`). All Cryo-EM (`9GZ2` and `v1.2` `tier1_dev` Cryo-EM entries `9SHM`, `8EMS`, `7PZR`) and Tier `R2`/`R3` structures (`6C1H`, `5TBY`, plus synthetic `R1 -> R2` Cβ and `R1 -> R3` Cα-only ablations) enforce `b_factor_valid = False` and `z_b = 0.0` (the historical pre-`R3` `mean = 2.34` B-factor diagnostic on 20.0 Å EM model `5TBY` was an unphysical modeling artifact that directly triggered the Tier `R3` hard ban).

### 2.2 Thermal Tuning ($\beta$), Heat Capacity ($C_V$), and Cryptic/Mutation Remodeling
In a finite-temperature Boltzmann-weighted protein network ($w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$):
- **High temperature (small $\beta$):** Weak non-covalent interactions (hydrophobic contacts, peripheral H-bonds) carry nearly equal statistical weight to stiff backbone bonds — the ensemble explores broad, delocalized pathways.
- **Low temperature (large $\beta$):** Weak interactions "freeze out" exponentially, collapsing signal flow onto the stiffest covalent/salt-bridge backbone — creating a **non-harmonic Schottky-like peak in heat capacity $C_V(\beta)$** (unlike a purely harmonic GNM where $C_V$ is constant!).
- **Single-point mutations (e.g., KRAS G12D/G12C):** Even when the global backbone crystal structure barely moves (`RMSD = 0.19 Å`, `TM-score = 0.998`), subtle sub-Ångström shifts redistribute internal channel probabilities by **15–35%** while global free energy and heat capacity remain buffered by cyclic redundancy (**Ciftci & Erman 2026**).

---

## 3. MD-Free Topology-to-Ensemble Bridges (Synthesis of All 5 Team Papers & Expanded Corpus)

A core question from your team was: ***"How does static protein topology connect to dynamical processes and ensemble properties without running classical MD?"*** Our `18` curated biophysics papers (`B1–B4`) establish **five exact mathematical bridges** that operate strictly on static structures:

| Framework & Paper | Core Mathematical Object (MD-Free!) | Key Quantitative Findings (Verbatim Grounded) | Actionable Insight for Our Challenge |
| :--- | :--- | :--- | :--- |
| **1. Spanning-Tree Thermostatistics (STT)** — **Ciftci & Erman (2026, *Phys. Biol.*)** | Boltzmann-weighted Cα graph ($r_c = 7.8\text{ Å}$, $w_{ij} = e^{-d_{ij}/kT}$). Exact canonical partition function via **Kirchhoff's Matrix-Tree Theorem**: $Z(\beta) = \det \tilde{L}_w(\beta)$. Path probabilities via **Burton–Pemantle Theorem** & pseudoinverse $L_w^+$. | On KRAS WT (`6GOD`) vs G12D (`6GOF`, RMSD `0.19 Å`): global `<E>` shifts `+0.13%`, `S +0.37%`, `C +0.50%`, and channel heat capacities cancel ($\Delta C_E + \Delta C_T + \Delta C_X \approx 0$, e.g., Ch7 `G12→Q61`: `+2.3445 + 2.4503 - 4.8021 = -0.0072`; max $|\Delta C| = 0.1366$ on Ch9 Table 2), yet **residue importance rewires dramatically**: `F156 +35.5%`, `A155 +29.1%`, `Q61 +22.7%`, `G12 -25.9%`, `E62 +19.3%`, `Y32 -15.9%`. | A single static PDB encodes an **exact analytical statistical-mechanical ensemble** of allosteric pathways via its weighted Laplacian $L_w(\beta)$, without MD or empirical ML training! |
| **2. Bond-to-Bond Propensity** — **Amor & Barahona (2016, *Nat. Commun.*)** & **Wu et al. (2021, *Patterns*)** | Atomistic physicochemical weak-bond graph (H-bonds, salt bridges, hydrophobic, water) with edge weights $W$ and incidence matrix $B$. Exact **2-body edge-to-edge transfer-current matrix**: $M = \frac{1}{2} W B^T L^+ B$ (computable in $O(E \log^2 N_a)$). | Recovers **19/20** SCOP proteins (`Amor 2016`; identifies H-Ras `Q99:HOH727` `0.9991` & `HOH727:S65` `0.9974`). Across **432 structures / 146 proteins** (`Wu 2021`): recovers **83.9%** of ASBench **without ligand** (`89.8%` with ligand) and **96.8%** of CASBench — vastly outperforming AllositePro (`51.7%`), AlloPred (`59%`), and PARS (`65%`). | **Crucial breakthrough:** 2-body edge-to-edge propensity $M = \frac{1}{2} W B^T L^+ B$ eliminates the 1-body rigidity bias of node effective resistance and uses the **exact same incidence matrix $B$** as quantum coupled-oscillator Hamiltonians! |
| **3. MD-Free Co-Vibrational Modes (`random-COVIB`)** — **Szalai et al. (2026, *bioRxiv*)** | All-atom mass-weighted Hessian ($M = 500$ lowest modes); random linear superpositions (100 trixer + 100 mixer) of the **20 most collectively flexible modes** + ZIG-ZAG curvilinear flexing (400 frames). | Runs in **~2 CPU-hours** on 32 cores vs **~47 Orion cloud-days** ($>400\,\mu\text{s}$ WE-MD). On KRAS (`4OBE`), recovers **8/8** aMD prospective sites, **7/8** WE-MD xenon sites, and 12 cryptic clusters (validated by photoaffinity MS & $^{15}\text{N}$ HSQC NMR). On STAT5B-NTD, discovers novel cryptic site `H-C3`/`C-C6`. | Collective low-frequency vibrational modes of a static apo structure directly expose **hidden cryptic pockets** orders of magnitude faster than MD (though COVIB does not score long-range coupling $Q_{ax}$ to the active site). |
| **4. Perturbation Percolation (`Ohm`)** — **Wang, Jain, Lee & Dokholyan (2020, *Nat. Commun.*)** | Heavy-atom static contact graph ($r_0 = 3.4\text{ Å}$, excluding $|i-j|=1$ backbone contacts); normalized contact probability $P_{ij} = 1 - e^{-\alpha N_{ij}}$ ($\alpha = 3.0$) propagated via stochastic perturbation percolation. | Across 20-protein SCOP benchmark: **`TPR = 0.57` vs `0.23`**, **`PPV = 0.72` vs `0.48`**; `TPR = 1.0` on 5 proteins including 868-aa tetramer `1XTT`; matches CheY CHESCA NMR (`47.6%`) and predicts Caspase-1/CheY mutant activity. | Heavy-atom side-chain contact density ($N_{ij} = C_{ij}/C_i$) captures chemical transmission pathways far more accurately than bare Cα distance graphs. |
| **5. Local Frustration, Protein Sectors & DMS Landscapes** — **Ferreiro & Wolynes (2014)**, **Halabi & Ranganathan (2009)**, **Faure & Lehner (2022)**, **Erman (2025)**, **Cao et al. (2026)** | Local energetic frustration index $F_{ij}$ (native contact energy vs decoy distribution); evolutionary coevolution sectors (SCA); multidimensional deep mutational scanning (`ddPCA` + MoCHI 3-state Boltzmann model); MaxEnt GNM. | In globular proteins, **~48%** of contacts are minimally frustrated (rigid fold core) while **~6–10%** are **highly frustrated** — clustered at binding/allosteric hinges (`Ferreiro 2014`). Frustration-guided MSA subsampling boosts alternative allosteric conformation recovery `+15.5 pp` (`Cao 2026`). `ddPCA` proves **40–55% of surface residues** harbor allosteric mutations, enriched at secondary-structure **Glycines (`OR = 20, p = 0.01`)** and **evolutionary sectors (`OR = 8.3, AUC = 0.78`)** (`Faure 2022`). | Allosteric sites are **energetic-frustration hotspots** sitting on top of minimally frustrated, evolutionarily conserved transmission cores — a chemical signature invisible to uniform Cα springs! |

---

## 4. Beyond Bare Cα Springs: Quantitative Structural Chemistry & Empirical Kirchhoff Benchmark

In baseline Cα elastic-network models, protein graphs use uniform Cα springs ($w_{ij} = 1/d_{ij}^2$ at $8\text{ Å}$). That treats a **strong electrostatic salt bridge ($\sim 3\text{–}5\text{ kcal/mol}$)**, a **directional hydrogen bond ($\sim 1.5\text{–}3\text{ kcal/mol}$)**, a **nonpolar hydrophobic contact ($\sim 0.3\text{–}1\text{ kcal/mol}$)**, and an **empty spatial proximity** identically!

To quantify what bare Cα graphs miss, we built [reference_biochemistry_r1.py](../../scripts/reference_biochemistry_r1.py) (strictly local, zero MD) and analyzed all 4 static apo benchmark targets ([biochemical_analysis.json](../../data/structures/biochemical_analysis.json)):

### 4.1 Physicochemical Non-Covalent Edge Inventories (Static Apo Catalytic Units)

| Static Apo Target (Chain) | $N$ aa | H-Bonds ($\le 3.5\text{ Å}$) | Salt Bridges ($\le 4.0\text{ Å}$) | Hydrophobic ($\le 4.5\text{ Å}$) | Aromatic $\pi$ ($\le 5.5\text{ Å}$) | Total Non-Cov. Edges | Chemical Signature |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **KRAS** (`4OBE` B) | 170 | 262 | 13 | 171 | 4 | **405** | Distal Switch-II cryptic core is **2.37× richer in hydrophobic packing** than random surface (`2.00` vs `0.845` hydrophobic partners/res; `28.6%` vs `14.1%` hydrophobic aa) |
| **BCR-ABL1** (`1OPL` A) | 451 | 613 | 19 | 453 | 24 | **982** | Distal Myristoyl pocket is **65.0% hydrophobic** (`3.50` hydrophobic & `3.80` H-bond partners/res vs bg `26.9%` hydrophobic, `1.86` hydrophobic partners) |
| **Cardiac Myosin** (`5TBY` A motor `1–780`, **Tier `R3` Cα-only**) | 775 | `0` *(historical pre-`R3`: 957)* | `0` *(pre-`R3`: 38)* | `0` *(pre-`R3`: 495)* | `0` *(pre-`R3`: 37)* | **`0` (`heavy_atom_edge_count=0`)** *(pre-`R3` diagnostic: 1,368)* | **Tier `R3` hard ban** on 20.0 Å EM heavy-atom edges & B-factors (`mean=2.34` historical diagnostic): `evalpipe` uses Cα-only `w = exp(-beta*eps)` (`eps_bb=-1.5, eps_nc=+d/3.8`, `b_factor_valid=False`, `z_b=0.0`), paired with atomic Tier `R1` `9I8P` (`2.601 Å` X-ray) → `9GZ2` (`12` exact `XB2` contacts) |
| **c-Myc / Max** (`1NKP` A+B) | 171 | 370 | 11 | 102 | 7 | **451** | **41.5% charged residues** & **`4.33` H-bonds/res** — electrostatic basic DNA-binding region + coiled-coil leucine-zipper dimerization |

### 4.2 Empirical Discovery: Exact Kirchhoff Spanning-Tree Thermostatistics on Static Apo Targets
Comparing bare Cα geometric Laplacians ($w_{ij} = 1/d_{ij}^2$, $8\text{ Å}$) against **physicochemical energy-weighted Laplacians** ($w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$) across inverse temperatures $\beta \in \{0.5, 1.0, 2.0\}$ revealed **two decisive first-principles results**:

| Static Apo Target | Model | $\beta$ | $F(\beta)$ | $S(\beta)$ | $C_V(\beta)$ | 1-Body Low-$R$ AUROC ($p$) | 1-Body High-$R$ Compliance AUROC ($p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | Geometric $1/d^2$ | any | `578.96` ($\beta=1$) | `879.76` | `0.00` | `0.6304` (`0.0490`) | `0.3696` |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | **Physicochemical** | **`0.5`** | `-2789.37` | `880.96` | `166.18` | **`0.6452` (`0.0284`)** | `0.3548` |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | Physicochemical | `1.0` | `-1982.02` | `681.44` | **`415.16`** *(peak!)* | `0.6149` (`0.0827`) | `0.3851` |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | Physicochemical | `2.0` | `-1710.21` | `372.59` | `389.81` | `0.4911` (`0.8939`) | `0.5089` |
| **KRAS** (`4OBE` B → Switch-II) | Geometric $1/d^2$ | any | `212.36` ($\beta=1$) | `335.36` | `0.00` | `0.3411` (`0.0508`) | `0.6589` (`0.0508`) |
| **KRAS** (`4OBE` B → Switch-II) | **Physicochemical** | `0.5` | `-1060.68` | `332.59` | `61.50` | `0.3349` (`0.0424`) | `0.6651` (`0.0424`) |
| **KRAS** (`4OBE` B → Switch-II) | **Physicochemical** | `1.0` | `-755.22` | `259.10` | `153.11` | `0.2795` (`0.0067`) | **`0.7205` (`0.0067`)** |
| **KRAS** (`4OBE` B → Switch-II) | **Physicochemical** | **`2.0`** | `-651.50` | `141.71` | **`154.96`** | `0.2215` (`0.0006`) | **`0.7785` (`0.000616`)** |

**What This Proves From First Principles:**
1. **Physicochemical energy weighting + temperature tuning beats bare $1/d^2$ geometry on BOTH targets** — and exhibits a genuine **non-harmonic heat-capacity peak $C_V(\beta)$** (whereas bare geometric $1/d^2$ has $C_V \equiv 0$, completely blind to thermal phase structure!). On BCR-ABL1, over-cooling to $\beta=2.0$ freezes out hydrophobic/H-bond pathways and destroys signal (`AUROC: 0.6452 → 0.4911`), proving empirically why temperature $\beta$ is a first-class physical control parameter!
2. **The 1-Body vs. 2-Body Dichotomy (Why Naive Resistance Splits Across Pocket Classes):** Node-to-node effective resistance $R_{ij} = L_{ii}^+ + L_{jj}^+ - 2L_{ij}^+$ is heavily influenced by the **1-body local compliance term $L_{jj}^+ \propto \langle \Delta r_j^2 \rangle$**.
   - A **pre-formed rigid allosteric pocket** (BCR-ABL1 Myristoyl, buried inside C-lobe α-helices) has *low* effective resistance to the ATP site (`low-R AUROC = 0.6452`).
   - A **cryptic flexible pocket** (KRAS Switch-II) is a locally frustrated, loosely packed loop/helix region with *high* local thermal compliance $L_{jj}^+$ (`high-R AUROC = 0.7785, p = 0.000616`)!
   - **Direct Architectural Consequence:** Any general allosteric scanner MUST **decouple** (a) **2-body off-diagonal / edge-to-edge transfer-current coupling** ($M = \frac{1}{2}W B^T L^+ B$ or orthosteric-conditioned quantum propagation) from (b) **1-body local compliance / cryptic opening propensity** ($L_{jj}^+$, COVIB mode amplitude, local frustration)!

---

## 5. Target-by-Target Bio-Chemical Case Studies (Multi-Database Grounding)

Integrating our audited live database profiles ([biochemical_profiles.json](../../data/structures/biochemical_profiles.json)), AlphaFold v6 pLDDT/PAE downloads (`data/structures/alphafold/`), and local chemistry metrics:

### 5.1 KRAS G12C (Oncology — GTPase, UniProt `P01116`, Apo `4OBE` → Holo `6OIM`)
- **Domain & Disorder Profile:** 189 aa total; folded G-domain spans **`1–166`** (ordered through `175`, mean pLDDT `94.03` on `1–58`, overall mean `91.52`, `77.78%` $\ge 90$; only the membrane-anchoring hypervariable region `176–189` is disordered). Critically, AlphaFold PAE shows an elevated inter-lobe `PAE(1–58, 59–166) = 5.72 Å` (vs intra-lobe `4.30 Å`) — capturing the **exact intrinsic plasticity between the effector lobe (P-loop `10–17`, Switch-I `32–40`) and the allosteric lobe (`59–166`)**!
- **Why Undruggable & Allosteric Mechanism:** Picomolar GTP/GDP affinity ($\text{EC 3.6.5.2}$, coordinated by `Mg2+` at `Ser17`/`Asp57` and P-loop `13–18`) makes competitive inhibition infeasible, and its effector PPI interface (`RALGDS`, `BRAF`, `RAF1`, `SOS1`, `PI3K` — `150` Reactome pathways) is flat. In our locked Tier 3 panel, apo `4OBE` (`Chain B`, 170 aa, WT `GLY12`, `GDP`/`MG` stripped, Tier `R1`) → `6OIM` Sotorasib (`MOV`, dual **21-aa full** & **14-aa distal Switch-II** pocket `58–63, 68–69, 72, 95–96, 99–100, 103`, **`3.672 Å`** cryptic shift, covalently anchored at `Cys12`) shifts the conformational ensemble toward the inactive GDP-bound state (`Cys12–Gly60` expands `3.8 Å → 9.0–12.8 Å`, distal Switch-II B-factor jumps $\Delta z = +1.4838$). Ciftci & Erman (2026) show oncogenic G12D rewires internal Kirchhoff hubs at **`F156 (+35.5%)`, `A155 (+29.1%)`, `Q61 (+22.7%)`, `E62 (+19.3%)`, `Y32 (-15.9%)`**.

### 5.2 BCR-ABL1 (Oncology — Tyrosine Kinase, UniProt `P00519`, Apo `1OPL` + Paired `2G1T` → Holo `5MO4`)
- **Domain & Disorder Profile:** 1,130 aa full-length with **two well-folded regions**: N-terminal **SH3–SH2–Kinase regulatory core (`61–493`, mean pLDDT `92.84`, Kinase `242–493` mean `92.43`)** and C-terminal **F-actin binding domain (`1026–1130`, `PF08919`, mean pLDDT `81.75`)**, separated by a long disordered linker (`518–996`; full-length `<70` pLDDT `53.72%`, `35` PTMs, `53` Reactome pathways, top STRING partners `GRB2`, `CRK`, `CBL`).
- **Allosteric Mechanism & Data-Hygiene Caveat:** Endogenous N-terminal myristate (`MYR`) docks into a deeply hydrophobic C-lobe pocket (`65.0%` hydrophobic residues across helices `αE, αF, αH, αI`), inducing a sharp kink in helix `αI` (`108.52°` in `1OPL`) that clamps SH3–SH2 onto the back of the kinase domain to lock it in an autoinhibited state. The BCR-ABL1 fusion deletes the myristoylated N-terminus, leaving the pocket empty; **Asciminib (`AY7` in `5MO4`, 20 aa, preformed `0.585 Å`)** mimics myristate to restore autoinhibition from a distance, bypassing orthosteric ATP-site resistance mutations (`T315I` = **`T334I`** in Isoform IB numbering).
- **Critical Numbering, Holo-Memory & Paired Apo Controls:** `1OPL` (Chain `A`, 451 aa, Tier `R1`) and `5MO4` use **Isoform IB (`P00519-2`) numbering (+19 AA offset vs canonical `P00519-1`)**. Stripping `MYR`/`P16` from `1OPL` still leaves a kinked `108.52°` αI-helix (**explicit `holo_memory_caveat=True`**), so Tier 3 pairs `1OPL` with the truly myristoyl-empty human `P00519` apo crystal structure **`2G1T`** (`1.80 Å` X-ray, Tier `R1`, extended αI-helix `25.62°`, cryptic `2.593 Å` shift) plus a **`1OPL` kinase-only (`242–513`)** ablation.

### 5.3 Cardiac β-Myosin (Cardiology — Motor Protein, UniProt `P12883`, Legacy `5TBY` → `6C1H`, Paired Atomic `9I8P` → `9GZ2`)
- **Domain & Disorder Profile:** 1,935 aa (`MYH7`, AlphaFold mean pLDDT `74.27`, `35.40%` `<70`, `9` PTMs); N-terminal globular motor domain (`1–780`, **775 aa** in `5TBY` Chain `A`) coupled via converter/lever-arm (`IQ` motifs) to a long coiled-coil tail. Reactome omits `MYH7` from `R-HSA-390522`, but live STRING enrichment with sarcomeric partners (`MYL3`, `ACTC1`, `MYL2`, `MYBPC3`) recovers **`HSA-390522` Striated Muscle Contraction (`FDR = 1.16e-07`)** and **`hsa05410` Hypertrophic Cardiomyopathy (`FDR = 7.17e-10`)**.
- **Allosteric Mechanism & Resolution Guardrails:** **Green et al. (2016, *Science*, `PMC4784435`)** proved MYK-461 inhibits cardiac myosin ATPase (`IC50 = 0.3 µM`, slowing rate-limiting phosphate release and suppressing HCM mutations `R403Q`, `R453C`, `R719W`), and **Anderson et al. (2018, *PNAS*)** showed Mavacamten stabilizes the folded-back **SRX-IHM**. Because challenge-listed `5TBY` is a 20.0 Å EM homology model (**Tier `R3` Cα-only**: `w = exp(-beta*eps)`, `eps_bb=-1.5, eps_nc=+d/3.8`, `heavy_atom_edge_count=0`, `b_factor_valid=False`, `z_b=0.0`) and `6C1H` is a 3.90 Å Cryo-EM Rat Myosin-1B (`Q05096`, **Tier `R2`**, `b_factor_valid=False`) with **no bound Mavacamten**, Tier 3 pairs them with live RCSB HTTP 200 verified **Tier `R1`** atomic human `P12883` **`9I8P`** (`2.601 Å` X-ray, preformed `1.812 Å`) → **`9GZ2`** (`2.90 Å` Cryo-EM, `b_factor_valid=False`, **`12` exact `XB2` Mavacamten contacts**); **`31GZ`** (`3.10 Å` Cryo-EM) is also live RCSB HTTP 200 verified.

### 5.4 c-Myc / Max Heterodimer (Oncology — Intrinsically Disordered TF, UniProt `P01106`/`P61244`, Blind `1NKP`)
- **Domain & Extreme Intrinsic Disorder Profile:** Full-length c-Myc (`P01106`, 454 aa, `28` curated PTMs including competing Thr58/Thr73 O-GlcNAc/phosphorylation degron, `71` Reactome pathways, top STRING partners `EP300`, `FBXW7`, `MAX`) is **predominantly an intrinsically disordered protein (IDP)**:
  - **N-terminal transactivation region (`1–360`)**: **95.56% of residues have pLDDT `<70` (mean `51.31`)** — a pure conformational ensemble with no stable folded pockets!
  - **C-terminal bHLH-LZ domain (`361–454`)**: **91.49% of residues have pLDDT `≥90` (mean `95.24`)** — undergoes **coupled folding-and-binding** with Max (`P61244`, 160 aa, mean pLDDT `81.33`) to form the coiled-coil dimer in `1NKP` (Chains `A+B`, 171 aa, Tier `R1`, `41.5%` charged residues, `4.33` H-bonds/res).
- **Disorder-Tuned Allostery (**Ferreon et al. 2013, *Nature*** & **Bugge et al. 2020**):** In IDPs, allostery operates via **population-shift tuning of folding-upon-binding equilibria** (even switching sign from positive to negative cooperativity!) rather than rigid-body hinges. For `1NKP` (SIFTS-mapped `A:897–984 → P01106`, `B:202–284 → P61244`, DNA `F–J` stripped), our locked Tier 3 manifest fixes the pre-strip orthosteric seed at the **`29` DNA-contacting residues (`≤ 4.5 Å`)** and applies **auto-geodesic clustering** to locate distal **HLH–leucine-zipper dimerization/frustration hotspots**.

---

## 6. Strict Challenge-Constraint Translation Matrix

Every bio-chemical insight above maps cleanly to a **Cleveland Clinic Challenge-compliant** (static apo PDB, **no classical MD**, catalytic domain, simple-node/proxy) representation:

| First-Principles Bio-Chemical Factor | Physical Reality | Challenge-Compliant Static-Apo / No-MD Proxy | Honest Physical Limitation |
| :--- | :--- | :--- | :--- |
| **Conformational Ensemble & Population Shift** (Motlagh 2014, Fenton 2008) | Boltzmann distribution over free-energy landscape $G(\mathbf{x})$; $\Delta\Delta G_{ax}$ | **Spanning-tree canonical ensemble** $Z(\beta) = \det\tilde{L}_w(\beta)$ + **quantum Gibbs / thermal / open-system (ENAQT) density matrices** | Approximates anharmonic barrier crossing via harmonic/topological mode superposition |
| **Temperature & Thermal Fluctuations** ($T$, B-factors) | $B_i = \frac{8\pi^2}{3}\langle u_i^2\rangle$; non-harmonic $C_V(\beta)$ | Sweep inverse temperature $\beta$ in $w_{ij}(\beta) = e^{-\beta\varepsilon_{ij}}$; use $z$-scored apo B-factors (gated by `b_factor_valid=True` for Tier `R1` X-ray; `z_b=0.0` for Tier `R2`/`R3` Cryo-EM/EM) & AlphaFold pLDDT as local compliance/dephasing priors $\gamma_i$ | Cryogenic crystal contacts can suppress loop B-factors (e.g., apo KRAS Switch-II) |
| **Cryptic Pocket Emergence** (Szalai 2026 COVIB, Shen 2016) | Transient local backbone/side-chain opening invisible in static apo PDB | **MD-free collective low-frequency normal/co-vibrational modes** + **1-body local compliance $L_{jj}^+$** + local hydrophobic-burial mismatch | Side-chain rotamer rearrangements require either local relaxation or softness proxy |
| **Atomic Interaction Chemistry** (Amor 2016, Wang 2020, Ferreiro 2014) | H-bonds, salt bridges, hydrophobic cores, $\pi$-stacks, local energetic frustration | **Physicochemical energy-weighted heavy-atom incidence/Laplacian graph** ($W, B, L_w$) + **2-body bond-to-bond propensity** $M = \frac{1}{2}W B^T L^+ B$ | Static heavy-atom cutoffs omit explicit hydrogens and dynamic H-bond switching |
| **Cofactors, Ions & Water** (`GDP`/`Mg2+`, `ATP`, `HOH`) | Stabilize catalytic clefts & mediate water-bridge pathways (e.g., H-Ras `Q99:HOH727:S65`) | Strip explicit solvent/ligands per spec; optionally model catalytic nucleotide/ion as a **single simple anchor node** (permitted by spec!) and encode orthosteric site via initial state $|\psi_{\text{active}}\rangle$ | Cannot directly capture transient buried water-bridge rearrangements |
| **Intrinsic Disorder & Oncogenic Mutations** (Ferreon 2013, Ciftci 2026) | Coupled folding-binding in c-Myc; sub-Ångström channel rewiring in KRAS G12C/D | **AlphaFold pLDDT/PAE disorder weighting** on `1NKP`; continuous exponential weights $w_{ij}(\beta)$ sensitive to sub-Ångström backbone/side-chain shifts | Full-length disordered N-terminus of c-Myc (`1–360`) lies outside `1NKP` bHLH-LZ coordinates |
