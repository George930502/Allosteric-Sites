# Biophysical & Ensemble Foundations of Protein Allostery
## First-Principles Domain Primer for Computational, Physical & Quantum Researchers

> **Evidence Base:** Grounded in primary structural-biophysics literature cataloged in [references.bib](../references.bib) and local atomic-chemistry & exact Kirchhoff thermostatistics computations ([biochemical_analysis.json](../../data/structures/biochemical_analysis.json), zero classical MD inputs). For `Q1–Q4` mechanistic determinants, the zero-leakage **`v1.3` `tier1_dev` (`n = 27`, `27/27` `R1`: `17` preformed, `10` cryptic, `4` Cryo-EM)** 4-way empirical atlas, and Stage 2+ design rules, see the companion atlas [tier1_biophysical_atlas.md](tier1_biophysical_atlas.md). For complete structural inventories of the benchmark targets and Tier 3 Challenge panel, see [benchmark_target_catalog.md](../background/benchmark_target_catalog.md).

---

## 1. Why Static Geometry Fails: From "Lock-and-Key" to Conformational Ensembles

A misleading mental model of a protein is a **rigid 3D CAD mesh** (a single static PDB crystal structure). In reality, a protein at physiological temperature ($T \approx 310\text{ K}$, $k_B T \approx 0.616\text{ kcal/mol}$) is a **fluctuating statistical-mechanical ensemble** of conformations distributed over a rugged free-energy landscape $G(\mathbf{x})$:

$$P(\mathbf{x}; T, \mu_L, \text{pH}, \text{mut}) = \frac{e^{-\beta G(\mathbf{x})}}{Z}, \qquad Z = \int e^{-\beta G(\mathbf{x})}\, d\mathbf{x}, \qquad \beta = \frac{1}{k_B T}$$

Because energy gaps between functionally distinct conformational states are often only **$1\text{–}5\text{ kcal/mol}$** (a few $k_B T$, comparable to 1–2 hydrogen bonds), a protein continuously samples a distribution of microstates. A PDB crystal structure is merely the **low-temperature, crystal-packed mode** of that distribution—and as **Motlagh, Wrabl, Li & Hilser (2014, *Nature*)** emphasize, cryogenic X-ray crystallography frequently **masks alternative, functionally critical conformations** that are populated at room temperature.

### 1.1 Fenton's Strict Thermodynamic Definition: The 4-Complex Box (2008)
Defining allostery merely as *"a shape change caused by binding one ligand"* is thermodynamically incomplete: **Aron W. Fenton (2008, *Trends Biochem. Sci.*)** showed that binding *any* ligand can locally deform a protein without functionally altering a distal site.

Strictly, **allostery is a comparative thermodynamic coupling between two distinct binding sites**—an orthosteric active site ($A$) and a distal allosteric site ($X$). Because each site can be empty or occupied, rigorous allostery requires **four protein complexes** forming a closed thermodynamic cycle (`E`, `EA`, `EX`, `XEA`):

$$Q_{ax} = \frac{K_{ia}}{K_{ia/x}} = \frac{K_{ix}}{K_{ix/a}}, \qquad \Delta\Delta G_{ax} = -RT \ln Q_{ax} = \Delta\Delta H_{ax} - T \Delta\Delta S_{ax}$$

- **$Q_{ax} > 1$ ($\Delta\Delta G_{ax} < 0$):** Allosteric activation (binding $X$ increases affinity for $A$).
- **$Q_{ax} < 1$ ($\Delta\Delta G_{ax} > 0$):** Allosteric inhibition (binding $X$ decreases affinity for $A$).
- **$Q_{ax} = 1$ ($\Delta\Delta G_{ax} = 0$):** No net coupling—**even if** large compensating enthalpy and entropy changes occur ("silent" allosteric coupling via enthalpy–entropy compensation).
- **Reciprocity (Thermodynamic Symmetry):** Because $\Delta\Delta G_{ax}$ is a state function around a closed cycle, the effect of $X$ on $A$ is **identically equal** to the effect of $A$ on $X$. That symmetry justifies **seeding a signal at the known orthosteric site ($A$) and measuring response at distal surface sites ($X$)** to identify distal regulatory sites.

### 1.2 Motlagh & Hilser's Ensemble Allostery Model (EAM, 2014)
**Motlagh et al. (2014, *Nature*)** unified classical allostery frameworks (MWC concerted, KNF sequential, and dynamic/entropic allostery) into a single **Ensemble Allostery Model (EAM)**:
- Decompose a protein into coupled domains or cooperative units (e.g., 1 functional domain + 2 effector domains yield $2^3 = 8$ thermodynamic microstates), each with intrinsic stability $\Delta G_i$ and inter-domain interaction free energy $\Delta g_{\text{int}}$.
- **Population Shift (not Mechanical Lever Pushing):** Binding an allosteric effector ($X$) stabilizes a subset of **pre-existing** states (e.g., by $\sim 3\text{ kcal/mol}$), shifting Boltzmann probability mass across the entire ensemble. Even a state populated at only **$1\text{–}5\%$** in the apo ensemble can dominate once stabilized.
- **Dynamic / Entropic Allostery (Allostery Without Mean Shape Change):** Because $\Delta\Delta G_{ax} = \Delta\Delta H_{ax} - T\Delta\Delta S_{ax}$, a distal binding event can dramatically alter active-site affinity **with zero change in the average 3D crystal structure** simply by tightening or loosening vibrational/rotamer fluctuations ($\Delta\Delta S_{ax}$). For example, deleting the distal $\alpha 3$ helix of PDZ3 causes a **21-fold drop in peptide binding affinity** driven purely by conformational entropy (Petit et al. 2009, *PNAS*), while hemoglobin's T-to-R transition couples to **~60 bound water molecules** (Colombo, Rau & Parsegian 1992, *Science*).
- **Wodak et al. (2019, *Structure*)** reinforce this synthesis: allostery spans a continuum from rigid-body domain hinges to soft collective modes and local order–disorder transitions, and **Shen et al. (2016, *Nucleic Acids Res.*, ASD v3.0)** show across **1,688 apo/holo structural pairs** that **92.6% of allosteric sites exhibit local backbone motions** and **5.9% exhibit side-chain motions** upon modulator binding—proving that static apo pocket geometry alone systematically misses cryptic pockets unless backbone plasticity is modeled.

---

## 2. Condition Dependence & Temperature Factors ($T$, B-Factors, Mutations, Ligands)

Protein structural and geometric representations transform continuously with environmental conditions including temperature, mutations, pH, and ligand occupancy. Below is the first-principles physics connecting condition dependence to static PDB observables.

### 2.1 Crystallographic Temperature Factors (Debye–Waller B-Factors)
Every atom in an X-ray PDB/mmCIF file carries an isotropic thermal displacement parameter (`_atom_site.B_iso_or_equiv`):

$$B_i = \frac{8\pi^2}{3} \langle u_i^2 \rangle \qquad (\text{units: }\text{Å}^2)$$

where $\langle u_i^2 \rangle$ is the mean-square atomic displacement around its equilibrium position. In a harmonic Elastic Network Model (GNM/ANM), thermal equipartition directly links B-factors to the **diagonal of the graph Laplacian pseudoinverse**:

$$\langle u_i^2 \rangle = \frac{3 k_B T}{\gamma} \left( L^+ \right)_{ii}$$

Because absolute B-factors vary across crystals (different resolutions and lattice packing), comparing across apo and holo structures requires **per-chain $z$-scoring** ($z_i = (B_i - \mu_B)/\sigma_B$).

**Direct Empirical Verification on Reference PDBs ([biochemical_analysis.json](../../data/structures/biochemical_analysis.json)):**

| Target Transition | Region | Apo $z(B_{C\alpha})$ | Holo $z(B_{C\alpha})$ | Shift $\Delta z$ (Holo − Apo) | Physical Interpretation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **KRAS G12C** (`4OBE` B → `6OIM` A) | Orthosteric GDP site (18 aa) | `-0.1233` | `-0.4431` | **`-0.3198`** | Rigidified around GDP/P-loop upon covalent Sotorasib locking |
| **KRAS G12C** (`4OBE` B → `6OIM` A) | **Distal Switch-II Cryptic Core (14 aa)** | **`-0.4706`** | **`+1.0132`** | **`+1.4838`** *(side-chain `+1.4988`)* | **Massive thermal remodeling:** Apo Switch-II is packed/closed (`AUROC=0.244, p=0.0016` vs bg); Sotorasib opens and elevates Switch-II thermal mobility (`AUROC=0.747, p=0.0025`) |
| **BCR-ABL1** (`1OPL` A → `5MO4` A) | Orthosteric ATP site (26 aa) | `-0.1661` | `-0.1268` | `+0.0393` | Well-ordered active cleft in both states |
| **BCR-ABL1** (`1OPL` A → `5MO4` A) | **Distal Myristoyl Pocket (20 aa)** | `-0.4650` | `-0.1830` | **`+0.2820`** | Pre-formed hydrophobic C-lobe pocket remains comparatively well-ordered |

> **Resolution Guardrail on B-Factors (`v0.8.0` / `evalpipe 0.6.0` / `Protocol v3.5` / `evalpipe.hygiene`):** B-factor $z$-scores are enabled **only** for Tier `R1` X-ray crystal structures (`b_factor_valid = True`). All Cryo-EM structures (`9GZ2` and all `4` `v1.3` `tier1_dev` Cryo-EM entries `9SHM`, `8EMS`, `7PZR`, `9XYJ`) and Tier `R2`/`R3` structures (`6C1H`, `5TBY`, plus synthetic `R1 -> R2` Cβ and `R1 -> R3` Cα-only ablations) enforce `b_factor_valid = False` and `z_b = 0.0` (blocking unphysical B-factor artifacts such as `mean = 2.34` in the 20.0 Å EM model `5TBY`).

### 2.2 Thermal Tuning ($\beta$), Heat Capacity ($C_V$), and Cryptic/Mutation Remodeling
In a finite-temperature Boltzmann-weighted protein network ($w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$):
- **High temperature (small $\beta$):** Weak non-covalent interactions (hydrophobic contacts, peripheral H-bonds) carry nearly equal statistical weight to stiff backbone bonds—the ensemble explores broad, delocalized pathways.
- **Low temperature (large $\beta$):** Weak interactions freeze out exponentially, collapsing signal flow onto the stiffest covalent/salt-bridge backbone—creating a **non-harmonic Schottky-like peak in heat capacity $C_V(\beta)$** (unlike a purely harmonic GNM where $C_V$ is constant).
- **Single-point mutations (e.g., KRAS G12D/G12C):** Even when the global backbone crystal structure barely moves (`RMSD = 0.19 Å`, `TM-score = 0.998`), subtle sub-Ångström shifts redistribute internal channel probabilities by **15–35%** while global free energy and heat capacity remain buffered by cyclic redundancy (**Ciftci & Erman 2026**).

---

## 3. MD-Free Topology-to-Ensemble Mathematical Bridges

A fundamental theoretical question for static-apo allosteric discovery is **how static protein topology connects to dynamical processes and ensemble properties without running classical MD**. Primary biophysics literature establishes **five exact mathematical bridges** operating strictly on static structures:

| Framework & Paper | Core Mathematical Object (MD-Free) | Key Quantitative Findings | Actionable Insight |
| :--- | :--- | :--- | :--- |
| **1. Spanning-Tree Thermostatistics (STT)** — **Ciftci & Erman (2026, *Phys. Biol.*)** | Boltzmann-weighted Cα graph ($r_c = 7.8\text{ Å}$, $w_{ij} = e^{-d_{ij}/kT}$). Exact canonical partition function via **Kirchhoff's Matrix-Tree Theorem**: $Z(\beta) = \det \tilde{L}_w(\beta)$. Path probabilities via **Burton–Pemantle Theorem** & pseudoinverse $L_w^+$. | On KRAS WT (`6GOD`) vs G12D (`6GOF`, RMSD `0.19 Å`): global `<E>` shifts `+0.13%`, `S +0.37%`, `C +0.50%`, and channel heat capacities cancel ($\Delta C_E + \Delta C_T + \Delta C_X \approx 0$), yet **residue importance rewires dramatically**: `F156 +35.5%`, `A155 +29.1%`, `Q61 +22.7%`, `G12 -25.9%`, `E62 +19.3%`, `Y32 -15.9%`. | A single static PDB encodes an **exact analytical statistical-mechanical ensemble** of allosteric pathways via its weighted Laplacian $L_w(\beta)$, without MD or empirical ML training. |
| **2. Bond-to-Bond Propensity** — **Amor & Barahona (2016, *Nat. Commun.*)** & **Wu et al. (2021, *Patterns*)** | Atomistic physicochemical weak-bond graph (H-bonds, salt bridges, hydrophobic, water) with edge weights $W$ and incidence matrix $B$. Exact **2-body edge-to-edge transfer-current matrix**: $M = \frac{1}{2} W B^T L^+ B$ ($O(E \log^2 N_a)$). | Recovers **19/20** SCOP proteins (`Amor 2016`; identifies H-Ras `Q99:HOH727` `0.9991` & `HOH727:S65` `0.9974`). Across **432 structures / 146 proteins** (`Wu 2021`): recovers **83.9%** of ASBench **without ligand** (`89.8%` with ligand) and **96.8%** of CASBench. | 2-body edge-to-edge propensity $M = \frac{1}{2} W B^T L^+ B$ eliminates the 1-body rigidity bias of node effective resistance and shares the **exact same incidence matrix $B$** as quantum coupled-oscillator Hamiltonians. |
| **3. MD-Free Collective Vibrational Modes** — **Gerek & Ozkan (2011)**; **Kaynak et al. (2020)**; **Kumar et al. (2023)**; **Szalai et al. (2026, *bioRxiv*)** | Low-frequency normal-mode superpositions (ANM/GNM/all-atom Hessian) and perturbation response scanning (PRS / ESSA / APOP). *(Note: unreviewed `COVIB` wrapper retired in [NR-004/NR-005](../../experiments/negative_results.md).)* | Low-frequency collective modes of a static apo structure expose hidden cryptic flexibility and mechanically coupled pockets orders of magnitude faster than MD (`APOP` leads all zero-ML `v1.3` baselines). | Collective low-frequency normal modes capture conformational excitability from static coordinates, though linear harmonic modes must be coupled to long-range allosteric signaling. |
| **4. Perturbation Percolation (`Ohm`)** — **Wang, Jain, Lee & Dokholyan (2020, *Nat. Commun.*)** | Heavy-atom static contact graph ($r_0 = 3.4\text{ Å}$, excluding $\lvert i-j\rvert=1$ backbone contacts); normalized contact probability $P_{ij} = 1 - e^{-\alpha N_{ij}}$ ($\alpha = 3.0$) propagated via stochastic perturbation percolation. | Across 20-protein SCOP benchmark: **`TPR = 0.57` vs `0.23`**, **`PPV = 0.72` vs `0.48`**; `TPR = 1.0` on 5 proteins including 868-aa tetramer `1XTT`; matches CheY CHESCA NMR (`47.6%`). | Heavy-atom side-chain contact density ($N_{ij} = C_{ij}/C_i$) captures chemical transmission pathways more faithfully than bare Cα distance graphs. |
| **5. Local Frustration, Protein Sectors & DMS Landscapes** — **Ferreiro & Wolynes (2014)**, **Halabi & Ranganathan (2009)**, **Faure & Lehner (2022)**, **Erman (2025)**, **Cao et al. (2026)** | Local energetic frustration index $F_{ij}$ (native contact energy vs decoy distribution); evolutionary coevolution sectors (SCA); multidimensional deep mutational scanning (`ddPCA` + MoCHI 3-state Boltzmann model). | In globular proteins, **~48%** of contacts are minimally frustrated (rigid fold core) while **~6–10%** are **highly frustrated**—clustered at binding/allosteric hinges (`Ferreiro 2014`). `ddPCA` proves **40–55% of surface residues** harbor allosteric mutations, enriched at secondary-structure **Glycines (`OR = 20, p = 0.01`)** and **evolutionary sectors (`OR = 8.3, AUC = 0.78`)** (`Faure 2022`). | Allosteric sites are **energetic-frustration hotspots** sitting on top of minimally frustrated, evolutionarily conserved transmission cores—a chemical signature invisible to uniform Cα springs. |

---

## 4. Beyond Bare Cα Springs: Quantitative Structural Chemistry & Empirical Kirchhoff Benchmark

In baseline Cα elastic-network models, protein graphs use uniform Cα springs ($w_{ij} = 1/d_{ij}^2$ at $8\text{ Å}$), treating a **strong electrostatic salt bridge ($\sim 3\text{–}5\text{ kcal/mol}$)**, a **directional hydrogen bond ($\sim 1.5\text{–}3\text{ kcal/mol}$)**, a **nonpolar hydrophobic contact ($\sim 0.3\text{–}1\text{ kcal/mol}$)**, and bare spatial proximity identically.

To quantify what bare Cα graphs miss, [reference_biochemistry_r1.py](../../scripts/reference_biochemistry_r1.py) (strictly local, zero MD) profiled the static apo Challenge reference targets ([biochemical_analysis.json](../../data/structures/biochemical_analysis.json)), whereas Table 4.1 enforces the production `evalpipe 0.6.0` Tier `R3` hard-ban `0` heavy-atom counts on the 20.0 Å EM model `5TBY`:

### 4.1 Physicochemical Non-Covalent Edge Inventories (Static Apo Catalytic Units)

| Static Apo Target (Chain) | $N$ aa | H-Bonds ($\le 3.5\text{ Å}$) | Salt Bridges ($\le 4.0\text{ Å}$) | Hydrophobic ($\le 4.5\text{ Å}$) | Aromatic $\pi$ ($\le 5.5\text{ Å}$) | Total Non-Cov. Edges | Chemical Signature |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **KRAS** (`4OBE` B) | 170 | 262 | 13 | 171 | 4 | **405** | Distal Switch-II cryptic core is **2.37× richer in hydrophobic packing** than random surface (`2.00` vs `0.845` hydrophobic partners/res; `28.6%` vs `14.1%` hydrophobic aa) |
| **BCR-ABL1** (`1OPL` A) | 451 | 613 | 19 | 453 | 24 | **982** | Distal Myristoyl pocket is **65.0% hydrophobic** (`3.50` hydrophobic & `3.80` H-bond partners/res vs bg `26.9%` hydrophobic, `1.86` hydrophobic partners) |
| **Cardiac Myosin** (`5TBY` A motor `1–780`, **Tier `R3` Cα-only**) | 775 | `0` | `0` | `0` | `0` | **`0`** | **Tier `R3` hard ban** on 20.0 Å EM heavy-atom edges & B-factors (`evalpipe 0.6.0` / `Protocol v3.5`): Cα-only `w = exp(-beta * eps)` (`ca_cutoff_r3 = 10.0 Å`, `eps_bb = -1.5`, stabilizing negative `eps_nc = -clip(exp(-d/3.8), 0.05, 1.0)`, `b_factor_valid = False`, `z_b = 0.0`), paired with atomic Tier `R1` `9I8P` → `9GZ2` |
| **c-Myc / Max** (`1NKP` A+B) | 171 | 370 | 11 | 102 | 7 | **451** | **41.5% charged residues** & **`4.33` H-bonds/res** — electrostatic basic DNA-binding region + coiled-coil leucine-zipper dimerization |

> **Provenance Note (`5TBY` Tier `R3` Guardrail vs. Pre-Guardrail Oracle JSON):** Consistent with the scope note in [reference_biochemistry_r1.py](../../scripts/reference_biochemistry_r1.py), [biochemical_analysis.json](../../data/structures/biochemical_analysis.json) retains the pre-guardrail historical exploratory heavy-atom counts for `5TBY` (`1,368` edges: `957` H-bond, `38` salt-bridge, `495` hydrophobic, `37` aromatic). In production `evalpipe 0.6.0` (`Protocol v3.5`) evaluation, `5TBY` runs strictly under the Tier `R3` Cα-only hard ban (`0` heavy-atom edges, `b_factor_valid = False`, `z_b = 0.0`), which is what Table 4.1 reports.

### 4.2 Empirical Discovery: Exact Kirchhoff Spanning-Tree Thermostatistics on Static Apo Targets
Comparing bare Cα geometric Laplacians ($w_{ij} = 1/d_{ij}^2$, $8\text{ Å}$) against **physicochemical energy-weighted Laplacians** ($w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$) across inverse temperatures $\beta \in \{0.5, 1.0, 2.0\}$ revealed **two decisive first-principles results**:

| Static Apo Target | Model | $\beta$ | $F(\beta)$ | $S(\beta)$ | $C_V(\beta)$ | 1-Body Low-$R$ AUROC ($p$) | 1-Body High-$R$ Compliance AUROC ($p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | Geometric $1/d^2$ | any | `578.96` ($\beta=1$) | `879.76` | `0.00` | `0.6304` (`0.0490`) | `0.3696` |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | **Physicochemical** | **`0.5`** | `-2789.37` | `880.96` | `166.18` | **`0.6452` (`0.0284`)** | `0.3548` |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | Physicochemical | `1.0` | `-1982.02` | `681.44` | **`415.16`** *(peak)* | `0.6149` (`0.0827`) | `0.3851` |
| **BCR-ABL1** (`1OPL` A → Myristoyl) | Physicochemical | `2.0` | `-1710.21` | `372.59` | `389.81` | `0.4911` (`0.8939`) | `0.5089` |
| **KRAS** (`4OBE` B → Switch-II) | Geometric $1/d^2$ | any | `212.36` ($\beta=1$) | `335.36` | `0.00` | `0.3411` (`0.0508`) | `0.6589` (`0.0508`) |
| **KRAS** (`4OBE` B → Switch-II) | **Physicochemical** | `0.5` | `-1060.68` | `332.59` | `61.50` | `0.3349` (`0.0424`) | `0.6651` (`0.0424`) |
| **KRAS** (`4OBE` B → Switch-II) | **Physicochemical** | `1.0` | `-755.22` | `259.10` | `153.11` | `0.2795` (`0.0067`) | **`0.7205` (`0.0067`)** |
| **KRAS** (`4OBE` B → Switch-II) | **Physicochemical** | **`2.0`** | `-651.50` | `141.71` | **`154.96`** | `0.2215` (`0.0006`) | **`0.7785` (`0.000616`)** |

**What This Proves From First Principles:**
1. **Physicochemical energy weighting + temperature tuning beats bare $1/d^2$ geometry on BOTH targets** and exhibits a genuine **non-harmonic heat-capacity peak $C_V(\beta)$** (whereas bare geometric $1/d^2$ has $C_V \equiv 0$). On BCR-ABL1, over-cooling to $\beta=2.0$ freezes out hydrophobic/H-bond pathways and destroys signal (`AUROC: 0.6452 → 0.4911`), proving empirically why temperature $\beta$ is a first-class physical control parameter.
2. **The 1-Body vs. 2-Body Dichotomy:** Node-to-node effective resistance $R_{ij} = L_{ii}^+ + L_{jj}^+ - 2L_{ij}^+$ is heavily influenced by the **1-body local compliance term $L_{jj}^+ \propto \langle \Delta r_j^2 \rangle$**:
   - A **pre-formed rigid allosteric pocket** (BCR-ABL1 Myristoyl, buried inside C-lobe α-helices) has *low* effective resistance to the ATP site (`low-R AUROC = 0.6452`).
   - A **cryptic flexible pocket** (KRAS Switch-II) is a locally frustrated loop/helix region with *high* local thermal compliance $L_{jj}^+$ (`high-R AUROC = 0.7785, p = 0.000616`).
   - **Direct Architectural Consequence:** Any general allosteric scanner MUST **decouple** (a) **2-body off-diagonal / edge-to-edge transfer-current coupling** ($M = \frac{1}{2}W B^T L^+ B$ or orthosteric-conditioned quantum propagation) from (b) **1-body local compliance / cryptic opening propensity** ($L_{jj}^+$, collective normal-mode amplitude, local frustration).

---

## 5. Challenge-Target Biochemical Mechanisms (Summary)

Full atomic coordinates, residue contact maps, resolution guardrails, and dual-reporting controls for all four official Challenge targets are maintained in [benchmark_target_catalog.md](../background/benchmark_target_catalog.md). Their distinct allosteric mechanisms span the full biophysical spectrum:

1. **KRAS G12C (`P01116`, `4OBE` → `6OIM`) — Cryptic Conformational Locking:** Picomolar GTP/GDP affinity and flat effector PPI interfaces render the active site undruggable. AlphaFold PAE (`5.72 Å` inter-lobe vs `4.30 Å` intra-lobe) captures intrinsic plasticity between the effector lobe (`1–58`) and allosteric lobe (`59–166`). Covalent Sotorasib (`MOV`) opens the cryptic Switch-II pocket (`3.672 Å` shift, $\Delta z_B = +1.4838$) to lock the inactive GDP-bound ensemble; oncogenic G12D rewires internal Kirchhoff hubs at `F156`, `A155`, `Q61`, `E62`, and `Y32` (Ciftci & Erman 2026).
2. **BCR-ABL1 (`P00519`, `1OPL` + `2G1T` → `5MO4`) — Long-Range Inter-Domain Autoinhibition:** Endogenous myristate (`MYR`) docks into a deeply hydrophobic C-lobe pocket (`65.0%` hydrophobic), kinking helix `αI` (`108.52°` in `1OPL` vs `25.62°` in myristoyl-empty `2G1T`) to clamp SH3–SH2 onto the kinase domain. Asciminib (`AY7`) mimics myristate to restore autoinhibition distally, bypassing orthosteric ATP-site resistance mutations (`T315I` / Isoform IB `T334I`).
3. **Cardiac β-Myosin (`P12883`, `5TBY` → `6C1H` paired with `9I8P` → `9GZ2`) — Allosteric Motor-State Stabilization:** Mavacamten (`MYK-461` / `XB2`) inhibits cardiac myosin ATPase (`IC50 = 0.3 µM`, Green et al. 2016) and stabilizes the folded-back super-relaxed interacting-heads motif (SRX-IHM, Anderson et al. 2018), suppressing hypertrophic cardiomyopathy mutations (`R403Q`, `R453C`, `R719W`). Because `5TBY` is a 20.0 Å EM model (`Tier R3` Cα-only), it is dual-reported alongside atomic human `9I8P → 9GZ2`.
4. **c-Myc / Max Heterodimer (`P01106` / `P61244`, Blind `1NKP`) — Disorder-Tuned Coupled Folding-and-Binding:** Full-length c-Myc is an intrinsically disordered protein (`1–360` mean pLDDT `51.31`), whereas its C-terminal bHLH-LZ domain (`361–454`, mean pLDDT `95.24`) undergoes coupled folding-and-binding with Max to form a highly charged coiled-coil dimer (`41.5%` charged, `4.33` H-bonds/res). Allostery in IDPs operates via population-shift tuning of folding-upon-binding equilibria (Ferreon et al. 2013; Bugge et al. 2020).

---

## 6. Strict Challenge-Constraint Translation Matrix

Every biophysical factor above maps cleanly to a **static-apo, zero-MD** representation compliant with the Cleveland Clinic Challenge constraints:

| Biophysical Factor | Physical Reality | Static-Apo / Zero-MD Proxy | Honest Physical Limitation |
| :--- | :--- | :--- | :--- |
| **Conformational Ensemble & Population Shift** (Motlagh 2014, Fenton 2008) | Boltzmann distribution over free-energy landscape $G(\mathbf{x})$; $\Delta\Delta G_{ax}$ | **Spanning-tree canonical ensemble** $Z(\beta) = \det\tilde{L}_w(\beta)$ + **open-system (ENAQT) density matrices** | Approximates anharmonic barrier crossing via harmonic/topological mode superposition |
| **Temperature & Thermal Fluctuations** ($T$, B-factors) | $B_i = \frac{8\pi^2}{3}\langle u_i^2\rangle$; non-harmonic $C_V(\beta)$ | Sweep inverse temperature $\beta$ in $w_{ij}(\beta) = e^{-\beta\varepsilon_{ij}}$; use `b_factor_valid`-gated Tier `R1` apo $z_B$ & AlphaFold pLDDT as local dephasing priors $\gamma_i$ | Cryogenic crystal contacts can suppress loop B-factors (e.g., apo KRAS Switch-II) |
| **Cryptic Pocket Emergence** (Shen 2016, Cimermančič 2016) | Transient local backbone/side-chain opening invisible in static apo PDB | **MD-free collective low-frequency normal modes** + **1-body local compliance $L_{jj}^+$** + hydrophobic-burial mismatch | Side-chain rotamer rearrangements require either local relaxation or softness proxy |
| **Atomic Interaction Chemistry** (Amor 2016, Wang 2020, Ferreiro 2014) | H-bonds, salt bridges, hydrophobic cores, $\pi$-stacks, local energetic frustration | **Physicochemical energy-weighted heavy-atom incidence/Laplacian graph** ($W, B, L_w$) + **2-body bond-to-bond propensity** $M = \frac{1}{2}W B^T L^+ B$ | Static heavy-atom cutoffs omit explicit hydrogens and dynamic H-bond switching |
| **Cofactors, Ions & Water** (`GDP`/`Mg2+`, `ATP`, `HOH`) | Stabilize catalytic clefts & mediate water-bridge pathways | Strip explicit solvent/ligands per spec; encode orthosteric site via initial state $\lvert\psi_{\text{active}}\rangle$ (optional single-node anchor if compared symmetrically) | Cannot directly capture transient buried water-bridge rearrangements |
| **Intrinsic Disorder & Oncogenic Mutations** (Ferreon 2013, Ciftci 2026) | Coupled folding-binding in c-Myc; sub-Ångström channel rewiring in KRAS | **AlphaFold pLDDT/PAE disorder weighting** on `1NKP`; continuous exponential weights $w_{ij}(\beta)$ sensitive to sub-Ångström shifts | Disordered N-terminus of c-Myc (`1–360`) lies outside `1NKP` bHLH-LZ coordinates |
