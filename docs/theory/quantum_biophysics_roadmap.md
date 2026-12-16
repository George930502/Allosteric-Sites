# Bio-Physics-Native Quantum & Hybrid Algorithm Roadmap
## Reformulating the Allosteric Scanner from First Principles

> **Context:** Building on [literature_survey.md](literature_survey.md), [biophysical_foundations.md](biophysical_foundations.md), the repaired `25/25` `R1` empirical atlas ([tier1_biophysical_atlas.md](tier1_biophysical_atlas.md)), and certified `v1.2` open problems ([baseline_findings_and_gaps.md](baseline_findings_and_gaps.md)), this roadmap defines our 6 bio-physics-native quantum and hybrid candidate architectures (**`A+` through `F`**) for Stage 2+ development—strictly obeying every challenge constraint (static apo PDB inputs, **zero classical MD inputs**, catalytic domains, credible near-term/FTQC hardware path on AWS Braket / Classiq / Qiskit) and [evaluation_protocol.md](../protocol/evaluation_protocol.md).

---

## 1. The Grand Mathematical Unification: From Statistical Thermodynamics to Quantum Incidence Circuits

Across the primary biophysics and quantum-simulation literature consolidated in [references.bib](../references.bib), an **exact mathematical identity** unites the strongest MD-free bio-chemical allostery theories with the strongest proven quantum simulation speedups:

1. **Exact Kirchhoff Spanning-Tree Thermostatistics (Ciftci & Erman 2026):**
   Given a protein graph $G=(V,E)$ with Boltzmann physicochemical edge weights $w_e(\beta) = e^{-\beta \varepsilon_e}$ and oriented vertex-edge incidence matrix $B \in \mathbb{R}^{|V|\times |E|}$ (scaled as $B_w(\beta) = B\, W(\beta)^{1/2}$):
   $$L_w(\beta) = B_w(\beta)\, B_w(\beta)^T, \qquad Z(\beta) = \det \tilde{L}_w(\beta), \qquad Y(\beta) = B_w(\beta)^T L_w(\beta)^+ B_w(\beta)$$
   where $Y(\beta)$ is the **Burton–Pemantle transfer-current matrix** giving exact spanning-tree inclusion probabilities ($p_e = Y_{ee}$) and multi-edge path probabilities across the entire combinatorial ensemble.
2. **Atomistic Bond-to-Bond Allosteric Propensity (Amor & Barahona 2016; Wu et al. 2021 — 83.9% ligand-free ASBench / 96.8% CASBench):**
   $$M(\beta) = \frac{1}{2} W(\beta)\, B^T L_w(\beta)^+ B = \frac{1}{2} W(\beta)^{1/2}\, Y(\beta)\, W(\beta)^{-1/2}$$
   measuring how a force/energy perturbation at orthosteric bonds propagates to distal bonds—**eliminating the 1-body local rigidity bias** that confounded naive node-to-node effective resistance.
3. **Exponentially Fast Quantum Coupled Harmonic Oscillators & CTQW Equivalence (Babbush et al. 2023; Zschetzsche et al. 2025):**
   $$H_{\text{osc}}(\beta) = -\begin{bmatrix} 0 & B_w(\beta) \\ B_w(\beta)^\dagger & 0 \end{bmatrix}, \qquad H_{\text{osc}}(\beta)^2 = \begin{bmatrix} L_w(\beta) & 0 \\ 0 & B_w(\beta)^\dagger B_w(\beta) \end{bmatrix}$$
   The **exact same weighted incidence operator $B_w(\beta)$** that defines the Kirchhoff spanning-tree partition function $Z(\beta)$ and bond-to-bond propensity $M(\beta)$ is the **off-diagonal block of the quantum oscillator Hamiltonian $H_{\text{osc}}(\beta)$**, fitting in **$q = \lceil \log_2(|V| + |E|) \rceil + 1$ qubits** (or $\lceil \log_2 N \rceil \in \{8, 9, 10\}$ qubits in the vertex CTQW representation—classified as **Tier 5B Early-FTQC** for full-$N$ log-encoded circuits, paired with **Tier 5A NISQ** at $K \le 16$ coarse-grained blocks).

### Why Empirical Biophysics Demands Decoupled Multi-Scale Signals
Two empirical findings from this repository reinforce the same architectural mandate:
- **Kirchhoff 1-Body Dichotomy ([biophysical_foundations.md](biophysical_foundations.md) §4.2):** On reference targets ([biochemical_analysis.json](../../data/structures/biochemical_analysis.json)), low effective resistance enriches the pre-formed BCR-ABL1 Myristoyl pocket (`AUROC = 0.6452`, $\beta=0.5$), whereas *high* local compliance $L_{jj}^+$ enriches the cryptic KRAS Switch-II pocket (`AUROC = 0.7785`, $\beta=2.0$).
- **Repaired `v1.2` `tier1_dev` Atlas (`25/25` `R1`, [tier1_biophysical_atlas.md](tier1_biophysical_atlas.md)):** All `4` BH-FDR-significant (`q < 0.05`) cryptic-vs-preformed discriminants are apo→holo remodeling descriptors (`contact_loss_per_res`, `contact_net_per_res`, `delta_rmsd_A`, `contact_gain_per_res`), while **`0` univariate static-apo descriptors survive BH-FDR**. Detecting both pre-formed and closed cryptic sites from a single static apo structure therefore demands combining **(1) 2-body directional orthosteric-to-distal coupling** with **(2) multi-scale 1-body hinge excitability and local pocket chemistry**.

---

## 2. Bio-Chemical Quantum & Hybrid Candidate Architectures (A+ through D+)

### Candidate A+ (`Q-AlloWalk-Chem`): Chemically Weighted Orthosteric-Seeded CTQW
- **Formulation:**
  - Replace uniform bare Cα weights ($1/d_{ij}^2$ at $8\text{ Å}$) with a **physicochemical interaction Hamiltonian** $H_{\text{chem}}(\beta)$ built from static apo heavy-atom contacts on **Tier `R1` atomic structures** (H-bonds, salt bridges, hydrophobic contacts, aromatic $\pi$-stacks, covalent backbone) weighted by $w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$ (inspired by Amor 2016, Wang/Ohm 2020, and Ciftci 2026). For **Tier `R3` low-resolution EM structures (`5TBY`)**, Protocol `v3.4` enforces a hard ban on heavy-atom edges (`heavy_atom_edge_count = 0`) and uses Cα-only Boltzmann weights (`w = exp(-beta*eps)`, `eps_bb = -1.5, eps_nc = +d/3.8`).
  - Seed $|\psi_0\rangle = |\psi_{\text{active}}\rangle$ uniformly over orthosteric residues and compute the **degree- and distance-normalized Cesàro-averaged quantum connectivity matrix** $C_{ij}^{(Q)}(\beta) = \frac{1}{L}\sum_{\ell=1}^L |\langle j | e^{-i H_{\text{chem}}(\beta) t_\ell} | i \rangle|^2$ in **$8\text{–}10$ log-qubits (Tier 5B Early-FTQC)** or **$K \le 16$ coarse-grained blocks (Tier 5A NISQ)**.
- **Physical Advantage:** Preserves directional H-bond/salt-bridge/hydrophobic relay specificity while retaining the shallowest near-term circuit path (Mohtashim et al. 2026 *JACS*).

### Candidate B+ (`Q-ENAQT-Thermo`): Physically Grounded Open-System Lindblad / ENAQT Propagator
- **Formulation:**
  - Assign **site-specific physical dephasing rates $\gamma_i$** directly from static-apo observables (with B-factors gated by `b_factor_valid`; `z_b = 0.0` for Tier `R2`/`R3` Cryo-EM/EM):
    $$\gamma_i = \gamma_0 \left( 1 + \alpha_s \cdot \text{SASA\_proxy}_i + \alpha_B \cdot \mathbb{I}[\text{b\_factor\_valid}] \cdot \max(0, z(B_i)) + \alpha_d \cdot (1 - \text{pLDDT}_i/100) \right)$$
  - **First-Principles Justification:** Buried, minimally frustrated hydrophobic cores experience low solvent dephasing and support coherent wave-like propagation; solvent-exposed loops and disordered flanks (e.g., c-Myc/Max) experience stronger thermal bath coupling.
  - **Circuit Path (Protocol `v3.4` Locked):** Implement dephasing strictly via **zero-ancilla stochastic phase kicks** (diagonal $R_Z(\phi_i^{(r)})$ averaged over trajectory draws) or **$M_{\text{eff}} \le 4$ tiered bath channels** (grouping residues into $\le 4$ exposure/flexibility tiers; never $M = N$ jump operators) on **Tier 5A NISQ ($K \le 16$)** or **Tier 5B Early-FTQC (full-$N$ log-encoded)**—turning NISQ hardware decoherence into a physically meaningful ENAQT bath.

### Candidate C+ (`Q-CoarseChem-Cut`): Domain-, Frustration- & Chemistry-Preserving Coarse-Graining + Gate Cutting
- **Formulation:**
  - Replace naive geometric k-means Cα clustering with **bio-chemically constrained hierarchical coarse-graining** (Schur-complement / Kron or energy-preserving Galerkin reduction) into **$K \le 16$ dynamic blocks (Tier 5A NISQ)** (with $K \in \{24, 32\}$ as scaling ablations) that:
    1. Respect **InterPro domain boundaries** (e.g., KRAS effector lobe `1–58` vs allosteric lobe `59–166`; BCR-ABL1 SH3, SH2, N-lobe, C-lobe; Myosin motor subdomains),
    2. Preserve dense minimally frustrated hydrophobic cores intact, and
    3. Place **inter-block edges across high-frustration / hinge interfaces**—which are sparse and directly amenable to **Mitarai & Fujii (2021) quasiprobability gate cutting**.
  - Compute 1-to-1 XY/Heisenberg **Quantum Mutual Information** $I(a:b) = S(\rho_a) + S(\rho_b) - S(\rho_{ab})$ and quantitatively verify compression fidelity ($\text{Spearman } \rho$ & Top-5 recall retention down to $K \le 16$).

### Candidate D+ (`Q-Hybrid-Prior`): Quantum Allosteric Coupling × MD-Free Cryptic Druggability Prior
- **Formulation:**
  - Fuse the **non-local quantum coupling score** $S_j^{(Q)}$ (from A+, B+, or E) with a strictly **MD-free bio-chemical surface druggability & cryptic-plasticity prior**:
    $$\Phi_j = \sigma\left( w_1 \cdot \text{SurfaceExposure}_j + w_2 \cdot \text{LocalHydrophobicEnrichment}_j + w_3 \cdot \text{LocalCompliance}_j(L_{jj}^+) + w_4 \cdot \text{GlyProFrustration}_j \right)$$
  - Directly encodes Faure & Lehner (2022) (`40–55%` surface allosteric sites, secondary-structure Glycine `OR=20`), Ferreiro & Wolynes (2014) (frustrated hinges), and our reference chemistry finding ([biophysical_foundations.md](biophysical_foundations.md) §4.1) that cryptic pockets (KRAS Switch-II) are **2.37× enriched in local hydrophobic packing** relative to random surface.

---

## 3. Thermostatic Incidence & Vibrational Ensemble Formulations (Candidates E & F)

### Candidate E (`Q-Kirchhoff-Thermo`): Temperature-Parameterized Quantum Kirchhoff & Transfer-Current Framework
- **First-Principles Origin:** Unifies **Ciftci & Erman (2026)** (exact Kirchhoff Matrix-Tree thermostatistics & Burton–Pemantle path ensembles), **Amor & Barahona (2016) / Wu et al. (2021)** (bond-to-bond propensity $M = \frac{1}{2} W B^T L^+ B$), and **Babbush (2023) / Zschetzsche (2025)** (quantum incidence Hamiltonian $H_{\text{osc}}$).
- **Exact Formulation:**
  1. Construct the static-apo **physicochemical weighted incidence matrix** $B_w(\beta) \in \mathbb{R}^{N \times |E|}$ where $w_e(\beta) = e^{-\beta \varepsilon_e}$ encodes H-bonds, salt bridges, hydrophobic contacts, aromatic stacks, and backbone springs.
  2. Encode the bipartite **quantum incidence Hamiltonian** $H_{\text{osc}}(\beta) = -\begin{bmatrix} 0 & B_w(\beta) \\ B_w(\beta)^\dagger & 0 \end{bmatrix}$ in $q = \lceil \log_2(N + |E|) \rceil + 1$ qubits (**Tier 5B Early-FTQC**: KRAS `11` qubits, c-Myc/Max `11` qubits, BCR-ABL1 `12` qubits; or `8–10` qubits in vertex-folded log-encoding), paired with **$K \le 16$ coarse-grained blocks (Tier 5A NISQ)**.
  3. **Decoupled Dual Observable (Resolves the KRAS vs. BCR-ABL1 1-Body Split):**
     - **Channel 1 — 2-Body Bond-to-Bond / Transfer-Current Coupling ($M_{\text{active}\to e}(\beta)$):** Prepare an initial superposition over orthosteric edges $|e_{\text{active}}\rangle$ in the edge subspace of $H_{\text{osc}}(\beta)$ and measure edge-space amplitude transfer to distal edges $e$ (quantum analog of $B_w^T L_w^+ B_w$).
     - **Channel 2 — 1-Body Thermal Compliance & Virtual-Clamping Free-Energy Shift ($\Delta F_j(\beta), \Delta C_V(\beta)$):** Sweep $\beta$ across the Schottky heat-capacity window ($\beta \in [0.3, 1.5]$) to measure local compliance ($L_{jj}^+$) and thermal susceptibility ($\partial p_e / \partial \beta$).
- **Unique Challenge Fit:** Brings *temperature*, *free energy*, *entropy*, *heat capacity*, and *exact spanning-tree pathway statistics* directly into a quantum incidence Hamiltonian—with an exact classical analog ($M = \frac{1}{2}W B^T L^+ B$ + Kirchhoff $\det\tilde{L}_w$) satisfying Challenge Secondary Objective #4 (Classical Analog Benchmarking; [challenge_statement_and_scope.md](../background/challenge_statement_and_scope.md) §2.2).

### Candidate F (`Q-CoVib-Ensemble`): Pure Cα/CG-ANM Boltzmann Frame-Averaging Cryptic-Pocket Scanner
- **First-Principles Origin:** Combines collective low-frequency normal-mode superposition (motivated by ANM/PRS and the general co-vibrational concept in Szalai et al. 2026 *bioRxiv*—*note: the unreviewed preprint's all-atom `COVIB` wrapper was permanently retired in [NR-004/NR-005](../../experiments/negative_results.md); Candidate F relies strictly on clean, self-contained Cα/CG-ANM modes*), **Motlagh & Hilser (2014) / Fenton (2008)** (ensemble population shift & $\Delta\Delta G_{ax}$), and **Ferreon (2013) / Bugge (2020)** (disorder-tuned allostery for c-Myc/Max) using **pure Cα/CG-ANM Boltzmann frame averaging (zero MD, zero QITE)**.
- **Exact Formulation (Protocol `v3.4` Locked):**
  1. **MD-Free Static Cα/CG-ANM Ensemble Basis:** Compute the $K_{\text{mode}} \in [16, 32]$ lowest-frequency collective Cα/coarse-grained anisotropic normal modes (Cα/CG-ANM, **zero MD, zero QITE**) and generate a compact micro-ensemble of $M \in [8, 16]$ static perturbed conformers weighted by harmonic Boltzmann factors $p_m \propto e^{-\beta E_m}$ and AlphaFold pLDDT disorder weights.
  2. **Boltzmann Frame-Averaged Quantum/Kirchhoff Propagation:** Evaluate the orthosteric-seeded propagator (Candidate A+/B+/E on **Tier 5A NISQ $K \le 16$ blocks** or **Tier 5B Early-FTQC full-$N$ log-qubits**) on each frame $m$ and form the **Boltzmann frame-averaged observable** $\bar{S}_j = \sum_{m=1}^M p_m S_j^{(m)}$ (avoiding QITE measurement overhead).
  3. **Thermodynamic Coupling Observable ($\Delta\Delta G_{ax}^{(Q)}$):** Compute the frame-averaged coupling shift when virtually stiffening ("binding") the orthosteric site ($H^{(m)} \to H^{(m)} + \Delta H_{\text{ortho}}$), estimating **Fenton's 4-complex coupling $Q_{ax}$** across the Cα/CG-ANM ensemble.

---

## 4. Master Trade-Off & Challenge-Compliance Decision Matrix (Candidates A+ through F)

| Dimension | **A+ (`Q-AlloWalk-Chem`)** | **B+ (`Q-ENAQT-Thermo`)** | **C+ (`Q-CoarseChem-Cut`)** | **D+ (`Q-Hybrid-Prior`)** | **E (`Q-Kirchhoff-Thermo`)** | **F (`Q-CoVib-Ensemble`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core Quantum Primitive** | Orthosteric CTQW on $H_{\text{chem}}(\beta)$ | ENAQT via **zero-ancilla stochastic phase kicks** or **$M_{\text{eff}} \le 4$ tiered bath channels** | 1-to-1 XY spin network ($K \le 16$) + Mitarai–Fujii cutting | Quantum coupling $\times$ MD-free chemical/cryptic prior | Quantum incidence $H_{\text{osc}}(\beta)$ + $\beta$-sweep transfer current | **Pure Cα/CG-ANM Boltzmann frame averaging (zero MD, zero QITE)** |
| **Bio-Chemical Fidelity** | High (Tier `R1` atomistic $\varepsilon_{ij}$; Tier `R3` Cα-only) | Very High (chemistry + `b_factor_valid`-gated bath $\gamma_i$) | Medium-High (domain/core-preserving blocks) | Very High (coupling + surface cryptic druggability) | **Highest (exact thermostatistics, $F, S, C_V$, 2-body $M$ + 1-body $L_{jj}^+$)** | **Highest for Cryptic/IDP** (collective ANM modes + $\Delta\Delta G_{ax}$) |
| **Static-Apo / No-MD Compliant?** | **100% Yes** | **100% Yes** | **100% Yes** | **100% Yes** | **100% Yes** | **100% Yes** (Cα/CG-ANM modes only; zero MD, zero QITE) |
| **Qubit Count (Protocol `v3.4` Tiers)** | **5A NISQ:** $K \le 16$; **5B Early-FTQC:** `8–10` log-q | **5A NISQ:** $K \le 16$ (+0 or $\le 2$ bath ancillae); **5B Early-FTQC:** `8–10` log-q | **5A NISQ:** $K \le 16$ hw-q (cut into `8–12`q sub-circuits) | **5A NISQ:** $K \le 16$; **5B Early-FTQC:** `8–10` log-q (+ classical prior) | **5A NISQ:** $K \le 16$ coarse blocks; **5B Early-FTQC:** `11–13` log-q (`8–10`q vertex-folded) | **5A NISQ:** $K \le 16$/frame; **5B Early-FTQC:** `8–10` log-q/frame |
| **NISQ vs. FTQC Hardware Path** | **Dual:** 5A NISQ ($K \le 16$) + 5B Early-FTQC | **Dual:** 5A NISQ ($K \le 16$) + 5B Early-FTQC | **Tier 5A NISQ** (1-to-1 hardware demo + cutting) | **Dual:** 5A NISQ ($K \le 16$) + 5B Early-FTQC | **Dual:** 5A NISQ ($K \le 16$) + 5B Early-FTQC (full-$N$ $H_{\text{osc}}$) | **Dual:** 5A NISQ ($K \le 16$) + 5B Early-FTQC (classical frame averaging) |
| **Noise Resilience** | Moderate (ZNE / M3 readout mitigation) | **Intrinsic** (hardware noise $\approx$ ENAQT dephasing) | Moderate (gate-cutting overhead $W(U)^2$) | High (prior stabilizes noisy tails) | High (Cesàro + $\beta$-integrated observables average out phase noise) | High (Boltzmann frame averaging dampens single-circuit noise) |
| **Mandatory Classical Analogs** | CTRW & Eigenvector Centrality on $H_{\text{chem}}$ | Markov walk + GNM (Chennubhotla 2007) | Classical coarse-grained GNM / modularity | `FPocket` / `PocketMiner` / `P2Rank` | **Exact Kirchhoff $Z(\beta)$, $R_{ij}$, Bond-to-Bond $M$, Ohm** | **Cα/CG-ANM collective modes + PRS (Gerek 2011) + ANM** |
| **Best Benchmark Targets** | KRAS, BCR-ABL1, Myosin | BCR-ABL1, Myosin (long-range) | BCR-ABL1 (SH3-SH2-Kinase), Myosin (coarse-graining proof) | **All 4 targets** (suppresses buried core false positives) | **KRAS + BCR-ABL1 + Myosin** (unifies cryptic + pre-formed) | **KRAS Switch-II + c-Myc/Max `1NKP`** (cryptic & IDP) |

---

## 5. Stage 2+ Prototyping & Execution Sequence

All **50 active `v1.2` baselines** across our **4-Paradigm Taxonomy** are certified under **`evalpipe 0.5.1` (`Protocol v3.4`)** on locked `v1.2` `tier1_dev` (`n = 25`) and `aux_rigid_negatives` (`n = 14`), establishing the quantitative ceilings in **[experiments/README.md](../../experiments/README.md)** and open problems `OP-1`–`OP-5` in **[baseline_findings_and_gaps.md](baseline_findings_and_gaps.md)** (`0 / 48` non-control solvers `SUPERIOR` vs `pykvfinder`; `100%` all-atom collapse on `Tier R3`; `0` univariate static-apo features surviving BH-FDR between cryptic and preformed pockets).

**Stage 2 (Quantum Operator & Coherent Propagation) is now unlocked.** Every propagator implements `evalpipe.contract.AllostericSolver` (prototyped in `submissions/` and promoted to `src/allostery/` as implementations land, using `liveness_mode="wall_clock"` when submitting to remote cloud QPUs) and is benchmarked head-to-head via `uv run evalpipe evaluate`, `evalpipe compare`, and `evalpipe specificity`:

1. **Flagship Core Engine — `Candidate E + B+ + D+` Unified Architecture (`Q-Kirchhoff-ENAQT`):**
   - Build the **physicochemical weighted incidence operator $B_w(\beta)$** (Tier `R1` atomic energies; Tier `R3` Cα-only fallback for `5TBY`) from static apo PDBs.
   - Run **orthosteric-seeded quantum propagation** under $H_{\text{osc}}(\beta)$ / $H_{\text{chem}}(\beta)$ with `Q-ENAQT-Thermo` dephasing (**zero-ancilla stochastic phase kicks** or **$M_{\text{eff}} \le 4$ tiered bath channels**, `b_factor_valid`-gated) across **Tier 5A NISQ ($K \le 16$)** and **Tier 5B Early-FTQC (full-$N$ `8–12` log-qubits)** to extract the **2-body $N \times N$ quantum connectivity matrix**.
   - Combine the 2-body quantum coupling score with the **1-body local compliance ($L_{jj}^+$) + pure Cα/CG-ANM Boltzmann frame-averaged cryptic/hydrophobic surface prior (`D+` / `F`, zero MD, zero QITE)** to cover pre-formed, cryptic, large oligomeric, and disordered targets simultaneously.
2. **Dedicated Scalability & Tier 5A NISQ Hardware Proof — `Candidate C+`:**
   - Demonstrate chemically constrained coarse-graining down to **$K \le 16$ dynamic blocks** + Mitarai–Fujii domain cutting across BCR-ABL1's SH3–SH2–Kinase hinges and c-Myc/Max's bHLH–LZ interface, proving $\text{Spearman } \rho$ and Top-5 recall retention under realistic NISQ noise models.
3. **Rigorous Classical Analog & Cross-Paradigm Benchmark Suite:**
   - Benchmark head-to-head across the locked **`v1.2` `71`-target suite** (`tier1_dev`, sealed one-shot `tier2_holdout`, `tier3_challenge`, and size-matched `aux_rigid_negatives`) against the certified 4-paradigm champions documented in [experiments/README.md](../../experiments/README.md).
