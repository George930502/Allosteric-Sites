# Bio-Physics-Native Quantum & Hybrid Algorithm Roadmap

> **Status:** `ACTIVE_PROPOSAL`  
> **Target Stage:** Stages 2–6 | **Hypotheses:** `H1`–`H6` (`Candidates A+` through `F`) | **Linked Reports:** [experiments/README.md](../README.md), [quantum.md](../benchmarks/quantum.md), [classical_physics.md](../benchmarks/classical_physics.md), [hybrid_methods.md](../benchmarks/hybrid_methods.md), [negative_results.md](../negative_results.md)  
> **Scientific Background:** [literature_survey.md](../../docs/theory/literature_survey.md) · [biophysical_foundations.md](../../docs/theory/biophysical_foundations.md) · [tier1_biophysical_atlas.md](../../docs/theory/tier1_biophysical_atlas.md) · [baseline_findings_and_gaps.md](../../docs/theory/baseline_findings_and_gaps.md) · [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md) · [references.bib](../../docs/references.bib)

---

## 1. First-Principles Mathematical Unification & Four Binding Walls

Across the primary biophysics and quantum-simulation literature consolidated in [docs/references.bib](../../docs/references.bib), an **exact mathematical identity** unites the strongest MD-free biochemical allostery theories with the strongest proven quantum simulation speedups:

1. **Exact Kirchhoff Spanning-Tree Thermostatistics (Ciftci & Erman, 2026):**
   Given a protein graph $G=(V,E)$ with Boltzmann physicochemical edge weights $w_e(\beta) = e^{-\beta \varepsilon_e}$ and oriented vertex-edge incidence matrix $B \in \mathbb{R}^{|V|\times |E|}$ (scaled as $B_w(\beta) = B\, W(\beta)^{1/2}$):
   $$L_w(\beta) = B_w(\beta)\, B_w(\beta)^T, \qquad Z(\beta) = \det \tilde{L}_w(\beta), \qquad Y(\beta) = B_w(\beta)^T L_w(\beta)^+ B_w(\beta)$$
   where $Y(\beta)$ is the **Burton–Pemantle transfer-current matrix** giving exact spanning-tree inclusion probabilities ($p_e = Y_{ee}$) and multi-edge path probabilities across the entire combinatorial ensemble.
2. **Atomistic Bond-to-Bond Allosteric Propensity (Amor & Barahona, 2016; Wu et al., 2021):**
   $$M(\beta) = \frac{1}{2} W(\beta)\, B^T L_w(\beta)^+ B = \frac{1}{2} W(\beta)^{1/2}\, Y(\beta)\, W(\beta)^{-1/2}$$
   measuring how a force/energy perturbation at orthosteric bonds propagates to distal bonds — eliminating the 1-body local rigidity bias that confounds unconditioned node-to-node effective resistance (and driving the sole statistically certified Track A superiority over `naive_proximity` documented in [classical_physics.md](../benchmarks/classical_physics.md)).
3. **Quantum Coupled Harmonic Oscillators & CTQW Equivalence (Babbush et al., 2023, *PRX* `13:041041`; Zschetzsche et al., 2026, *PRA* `114:062418`):**
   $$H_{\text{osc}}(\beta) = -\begin{bmatrix} 0 & B_w(\beta) \\ B_w(\beta)^\dagger & 0 \end{bmatrix}, \qquad H_{\text{osc}}(\beta)^2 = \begin{bmatrix} L_w(\beta) & 0 \\ 0 & B_w(\beta)^\dagger B_w(\beta) \end{bmatrix}$$
   The **exact same weighted incidence operator $B_w(\beta)$** that defines the Kirchhoff spanning-tree partition function $Z(\beta)$ and bond-to-bond propensity $M(\beta)$ is the **off-diagonal block of the quantum oscillator Hamiltonian $H_{\text{osc}}(\beta)$**, fitting in $q = \lceil \log_2(|V| + |E|) \rceil + 1$ qubits (or $\lceil \log_2 N \rceil$ qubits in vertex-folded log encoding — classified as **`5B_Early_FTQC`** at full $N$, paired with **`5A_NISQ`** at $K \le 16$ coarse-grained blocks).

### Four Binding Empirical & Theoretical Walls Governing Stage 2+ Design

Every Stage 2+ candidate architecture below is designed explicitly to overcome four walls verified across the certified `v1.3` baselines ([experiments/README.md](../README.md), [quantum.md](../benchmarks/quantum.md), [negative_results.md](../negative_results.md)) and our 126-paper full-text quantum/hybrid literature audit:

1. **Wall 1 — Barren Plateaus & Poly-DLA Classical Simulability:** Barren-plateau-free PQCs with polynomial dynamical Lie algebra are classically simulable (`Cerezo et al., 2025`, *Nat. Commun.*), and quantum kernels concentrate exponentially (`Thanasilp et al., 2024`). Generic variational QNNs and quantum kernels are ruled out in favor of physics-native Hamiltonian, open-system ENAQT, and nonlocal Green's-function simulation.
2. **Wall 2 — Unitary Localization & Unseeded Hub Centrality on Dense 3D RINs:** High steric clustering ($C \in [0.3, 0.7]$) localizes purely unitary walks (`Böttcher & Porter, 2025`, *Phys. Rev. E* `112(6):L062301`), while unseeded CTQW centrality closely mirrors classical eigenvector centrality (`Wang et al., 2022`). Certified `v1.3` floors in [quantum.md](../benchmarks/quantum.md) (`ctqw_rin_mohtashim`) and [classical_physics.md](../benchmarks/classical_physics.md) (`qdgp_saarinen`) confirm this wall directly: unseeded walks lift only on compact single-domain kinases (`aux_kinase_allostery`), whereas short-time un-detrended seeded unitary walks exhibit strong proximity anti-bias. Breaking this wall requires **orthosteric seeding combined with distance-conditioned or open-system ENAQT dephasing** (`Lawrence, Wang & Segal, 2026`).
3. **Wall 3 — Non-Periodic Globular-Protein QROM Data-Loading Barrier ($\Omega(N)$):** Heterogeneous protein contact maps incur an $\Omega(N)$ data-loading gate floor (`Liu et al., 2024`; `Shukla & Vedula, 2024` prefix state prep), placing full-$N$ log-encoded circuits strictly in **`5B_Early_FTQC`** (see elementary gate accounting in [quantum.md](../benchmarks/quantum.md)). Protocol `v3.5` ([evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md)) enforces the 6-value MECE `HardwareTier` ladder, prohibits opaque multi-qubit unitaries (`opaque_multi_qubit_unitary = False`), and enforces the Two-Stage Quantum Invariance Gate (`strict_deterministic <= 1e-6` or `hardware_two_stage` at `shots >= 1000` across both `residue_scores` and `connectivity_matrix`).
4. **Wall 4 — Zero Univariate Cryptic Biomarkers & Empty `H-*Q` White Space:** On the `v1.3` `tier1_dev` empirical atlas ([tier1_biophysical_atlas.md](../../docs/theory/tier1_biophysical_atlas.md)), distal allosteric sites exhibit significant aromatic enrichment and intermediate hinge compliance relative to Control 2A decoys, yet zero univariate static-apo features survive BH-FDR separation between cryptic and preformed pockets; meanwhile, zero audited Quantum-Hybrid (`H-*Q`) papers globally ship reproducible pretrained checkpoints (`H-MDQ` and `H-CMDQ` remain empty white space). Detecting both preformed and cryptic sites demands uniting **2-body directional orthosteric-to-distal quantum coupling** with **`R3`-safe multiscale excitability and aromatic/hydrophobic surface chemistry**.

---

## 2. Pre-Registered Stage 2+ Hypotheses (`H1`–`H6`) & Candidate Architectures (`A+`–`F`)

Each hypothesis below is pre-registered for evaluation strictly on locked `v1.3` `tier1_dev`, `aux_rigid_negatives`, and `aux_kinase_allostery` (zero holdout access before Stage 6), with mandatory head-to-head paired tests against the certified paradigm leaders in [experiments/README.md](../README.md) and exact classical analogs. Any falsified hypothesis is logged permanently in [negative_results.md](../negative_results.md) citing its `H1`–`H6` identifier.

### `H1` — Candidate `A+` (`Q-AlloWalk-Chem`): Chemically Weighted Orthosteric-Seeded CTQW & Nonlocal Green's Function
- **Pre-Registered Hypothesis (`H1`):** Replacing uniform unseeded Cα weights ($1/d_{ij}^2$ at $8\text{ Å}$) with an orthosteric-seeded physicochemical Hamiltonian $H_{\text{chem}}(\beta)$ plus distance-conditioned time-averaged transfer / spectral Green's function $G_{\text{ortho}\to j}(\omega)$ significantly improves distal allosteric localization on `tier1_dev` over both unseeded `ctqw_rin_mohtashim` and short-time seeded `qdgp_saarinen`, while passing Axis 1–3 connectivity validation (including distance-stratified anti-proximity).
- **Formulation:**
  - Build a **physicochemical interaction Hamiltonian** $H_{\text{chem}}(\beta)$ from static-apo heavy-atom contacts on **Tier `R1` atomic structures** (H-bonds, salt bridges, hydrophobic contacts, aromatic $\pi$-stacks, covalent backbone) weighted by $w_{ij}(\beta) = e^{-\beta \varepsilon_{ij}}$ (inspired by Amor & Barahona, 2016; Wang et al., 2020; Ciftci & Erman, 2026). On **Tier `R3` low-resolution Cα-only structures**, enforce zero heavy-atom edges (`heavy_atom_edge_count = 0`) with attractive Cα-only Boltzmann weights ($w = e^{-\beta \varepsilon}$, $\varepsilon_{\text{bb}} = -1.5$, $\varepsilon_{\text{nc}} = -\operatorname{clip}(e^{-d / 3.8}, 0.05, 1.0)$).
  - Seed $|\psi_0\rangle = |\psi_{\text{active}}\rangle$ uniformly over orthosteric residues and compute the **degree- and distance-conditioned time-averaged quantum transition matrix** $T_{ij}^{(Q)}(\beta)$ (degenerate-eigenspace orthogonal projector pinching) and spectral **QPE nonlocal Green's function** $G_{\text{ortho}\to j}(\omega)$ (`Danz et al., 2025`) in `8–12` log-qubits (**`5B_Early_FTQC`**) or $K \le 16$ coarse-grained blocks (**`5A_NISQ`**).
- **Classical Analogs:** `qdgp_saarinen`, `ctqw_rin_mohtashim`, `rin_betweenness`, `bond_to_bond_track_a`.

### `H2` — Candidate `B+` (`Q-ENAQT-Thermo`): Physically Grounded Open-System Lindblad / ENAQT Propagator
- **Pre-Registered Hypothesis (`H2`):** Introducing physically grounded, site-dependent open-system dephasing $\gamma_i$ (`Q-ENAQT-Thermo`) breaks destructive Anderson localization on high-clustering 3D protein RINs (`Böttcher & Porter, 2025`), outperforming both the purely unitary ($\gamma_0 = 0$) limit and classical diffusive/Markovian (`gnm_markov`) transport on distal allosteric signal delivery, especially on large multi-domain oligomers.
- **Formulation:**
  - Assign **site-specific physical dephasing rates $\gamma_i$** directly from static-apo observables (`Lawrence, Wang & Segal, 2026`; crystallographic B-factors gated strictly by `b_factor_valid`, setting $z_B = 0.0$ for Cryo-EM/EM):
    $$\gamma_i = \gamma_0 \left( 1 + \alpha_s \cdot \text{SASA\_proxy}_i + \alpha_B \cdot \mathbb{I}[\text{b\_factor\_valid}] \cdot \max(0, z(B_i)) + \alpha_d \cdot (1 - \text{pLDDT}_i / 100) \right)$$
  - **First-Principles Mechanism:** Buried, minimally frustrated hydrophobic cores experience weak solvent dephasing and support coherent wave-like transfer; solvent-exposed loops and disordered flanks experience stronger thermal bath coupling, suppressing destructive interference traps.
  - **Circuit Realization (Protocol `v3.5` Compliant):** Implement open-system dephasing via **zero-ancilla stochastic phase kicks** (diagonal $R_Z(\phi_i^{(r)})$ trajectory averaging), **postselection-free 1-ancilla trajectory averaging** (`Liu et al., 2026`, *PRA* `114:012436`), **stochastic-phase bath reduction** for non-Markovian transport (`Huang, Lin & Xie, 2026`), or $M_{\text{eff}} \le 4$ tiered bath channels on **`5A_NISQ`** ($K \le 16$), **`5A_Mid_NISQ`**, or **`5B_Early_FTQC`** (full-$N$ log-encoded), paired with symmetry-encoded hardware verification (`Dubovitskii et al., 2026`, *npj Quantum Inf.* `12:186`).
- **Classical Analogs:** `gnm_markov`, `essa_track_a`, unitary $\gamma_0 = 0$ ablation.

### `H3` — Candidate `C+` (`Q-CoarseChem-Cut`): Domain- & Chemistry-Preserving Schur/Kron Coarsening + Gate Cutting (`5A_NISQ`)
- **Pre-Registered Hypothesis (`H3`):** Chemically and domain-constrained Schur-complement / Kron (or energy-preserving Galerkin) graph coarsening down to **$K \le 16$ dynamic blocks** compresses full-$N$ protein propagation from `5B_Early_FTQC` into executable **`5A_NISQ`** elementary `{rz, sx, x, cx}` gate budgets while retaining high rank-correlation fidelity ($\text{Spearman } \rho$ and Top-5 recall vs full-$N$ reference) and passing the **`hardware_two_stage` invariance gate** (`shots >= 1000`).
- **Formulation:**
  - Replace naive geometric k-means Cα clustering with **biochemically constrained hierarchical Schur/Kron coarsening** into $K \le 16$ blocks (`5A_NISQ`; with $K \in \{24, 32\}$ as scaling ablations; also compatible with `analog_qpu` Rydberg embeddings and `annealer_qpu` benchmarks) that:
    1. Respect domain boundaries (e.g., KRAS effector vs allosteric lobes; BCR-ABL1 SH3, SH2, N-lobe, C-lobe; Myosin motor subdomains),
    2. Keep dense minimally frustrated hydrophobic cores intact, and
    3. Place sparse inter-block couplings across high-frustration / hinge interfaces amenable to **Mitarai & Fujii (2021) quasiprobability gate cutting**.
  - Extract 1-to-1 XY/Heisenberg **Quantum Mutual Information** $I(a:b) = S(\rho_a) + S(\rho_b) - S(\rho_{ab})$ and lift block-level coupling back to residue coordinates deterministically (canonical block labeling ensuring exact permutation invariance).
- **Classical Analogs:** Classical coarse-grained GNM / Schur-reduced Kirchhoff diffusion (`stt_kirchhoff`).

### `H4` — Candidate `D+` (`Q-Hybrid-Prior`): Zero-MD `R3`-Safe Quantum-Hybrid Fusion (`H-CQ` / `H-CDQ` / `H-CMDQ`)
- **Pre-Registered Hypothesis (`H4`):** Fusing nonlocal 2-body quantum coupling $S_j^{(Q)}$ (from `A+`, `B+`, or `E`) with a strictly zero-MD, `R3`-safe static-apo surface chemistry and hinge-compliance prior (and optionally leak-audited neural structural/sequence priors for `H-CDQ`/`H-CMDQ`) improves both preformed and cryptic `tier1_dev` localization over Pure Classical and Pure Quantum leaders while preserving `0%` failure on Cα-only `Tier R3` and passing dual Zero-Leakage (`L2/L3` and `Strict-L0`) co-reporting when `uses_external_ml = True`.
- **Formulation:**
  - Combine the nonlocal quantum coupling score $S_j^{(Q)}$ with a strictly **MD-free, `R3`-safe biochemical surface & plasticity prior** informed by [tier1_biophysical_atlas.md](../../docs/theory/tier1_biophysical_atlas.md) (aromatic/hydrophobic enrichment, intermediate hinge compliance, Gly/Pro frustration) and optional implicit solvation cues:
    $$\Phi_j = \sigma\left( w_1 \cdot \text{SurfaceExposure}_j + w_2 \cdot \text{AromaticHydrophobicEnrichment}_j + w_3 \cdot \text{HingeCompliance}_j(L_{jj}^+) + w_4 \cdot \text{GlyProFrustration}_j \right)$$
  - Directly occupies the confirmed empty `H-*Q` (`H-CQ`, `H-CDQ`, `H-CMDQ`) research space (`0` audited reproducible checkpoints globally; see [quantum.md](../benchmarks/quantum.md)) with full zero-MD compliance.
- **Classical / Hybrid Analogs:** `apop` (`H-CC`), `pykvfinder`, `af2bind`, `grasp`, `unisite_3d`, `deepallo` (`H-CMD`).

### `H5` — Candidate `E` (`Q-Kirchhoff-Thermo`): Temperature-Parameterized Quantum Kirchhoff & Transfer-Current Framework
- **Pre-Registered Hypothesis (`H5`):** Encoding the temperature-parameterized bipartite physicochemical incidence operator $H_{\text{osc}}(\beta)$ and extracting decoupled dual observables — (1) 2-body edge-space transfer-current coupling $M_{\text{active}\to e}(\beta)$ and (2) 1-body thermal compliance $\Delta F_j(\beta), \Delta C_V(\beta)$ across the Schottky window $\beta \in [0.3, 1.5]$ — resolves the 1-body vs 2-body dichotomy across compact single-domain enzymes and large multi-chain oligomers.
- **Formulation:**
  - Construct the static-apo weighted incidence matrix $B_w(\beta) \in \mathbb{R}^{N \times |E|}$ with $w_e(\beta) = e^{-\beta \varepsilon_e}$ (Tier `R1` atomic energies; Tier `R3` attractive Cα-only fallback).
  - Encode $H_{\text{osc}}(\beta)$ in $q = \lceil \log_2(N + |E|) \rceil + 1$ qubits (**`5B_Early_FTQC`**) or $K \le 16$ Schur/Kron coarse-grained blocks (**`5A_NISQ`**).
  - Extract Channel 1 (edge-space orthosteric-to-distal amplitude transfer, quantum analog of $B_w^T L_w^+ B_w$) and Channel 2 (local compliance $L_{jj}^+$ and thermal susceptibility $\partial p_e / \partial \beta$ across $\beta \in [0.3, 1.5]$).
- **Classical Analogs:** `stt_kirchhoff`, `bond_to_bond_track_a`, `bond_to_bond_bagpype`, `ohm`.

### `H6` — Candidate `F` (`Q-CoVib-Ensemble`): Pure Cα/CG-ANM Boltzmann Frame-Averaged Cryptic-Pocket Scanner
- **Pre-Registered Hypothesis (`H6`):** Averaging orthosteric-seeded quantum propagation over a compact static Cα/CG-ANM harmonic Boltzmann micro-ensemble (zero MD, zero QITE) with orthosteric virtual-clamping shifts $\Delta\Delta G_{ax}^{(Q)}$ improves cryptic-pocket sensitivity over single-conformer static propagation without violating zero-MD inference or `SE(3)+Permutation` invariance.
- **Formulation:**
  - Compute the $K_{\text{mode}} \in [16, 32]$ lowest-frequency collective Cα/coarse-grained anisotropic normal modes (strictly static, zero MD, zero QITE) to generate $M \in [8, 16]$ static perturbed conformers weighted by harmonic Boltzmann factors $p_m \propto e^{-\beta E_m}$ and AlphaFold pLDDT disorder weights.
  - Evaluate the orthosteric-seeded propagator (`A+`, `B+`, or `E`) on each frame $m$ to compute the Boltzmann-averaged score $\bar{S}_j = \sum_{m=1}^M p_m S_j^{(m)}$ and the virtual-clamping coupling shift $H^{(m)} \to H^{(m)} + \Delta H_{\text{ortho}}$ (estimating Fenton's thermodynamic coupling $Q_{ax}$).
- **Classical Analogs:** `enm_prs_anm`, `sbsmma`, `apop`.

---

## 3. Master Trade-Off & Compliance Matrix (`Candidates A+` through `F`)

| Dimension | **`A+` (`H1`: `Q-AlloWalk-Chem`)** | **`B+` (`H2`: `Q-ENAQT-Thermo`)** | **`C+` (`H3`: `Q-CoarseChem-Cut`)** | **`D+` (`H4`: `Q-Hybrid-Prior`)** | **`E` (`H5`: `Q-Kirchhoff-Thermo`)** | **`F` (`H6`: `Q-CoVib-Ensemble`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core Quantum Primitive** | Orthosteric CTQW on $H_{\text{chem}}(\beta)$ + QPE $G_{uv}(\omega)$ | Site-dependent ENAQT (zero-ancilla kicks / 1-ancilla trajectory / stochastic bath) | 1-to-1 XY spin network ($K \le 16$) + Mitarai–Fujii cutting | Quantum coupling $\times$ zero-MD `R3`-safe surface/hinge prior (`H-*Q`) | Quantum incidence $H_{\text{osc}}(\beta)$ + $\beta$-sweep transfer current | Pure Cα/CG-ANM Boltzmann frame averaging (zero MD, zero QITE) |
| **Biochemical Fidelity** | High (`R1` atomistic $\varepsilon_{ij}$; `R3` attractive Cα) | Very High (chemistry + `b_factor_valid`-gated bath $\gamma_i$) | Medium-High (domain/core-preserving blocks) | Very High (2-body coupling + aromatic/hinge cryptic prior) | Highest (exact thermostatistics, $F, S, C_V$, 2-body $M$ + 1-body $L_{jj}^+$) | Highest for cryptic / disordered targets (collective ANM modes + $\Delta\Delta G_{ax}$) |
| **Zero-MD Static-Apo Compliant?** | Yes | Yes | Yes | Yes | Yes | Yes (Cα/CG-ANM modes only) |
| **Protocol `v3.5` `HardwareTier`** | `5A_NISQ` ($K \le 16$) & `5B_Early_FTQC` | `5A_NISQ` / `5A_Mid_NISQ` ($K \le 16$) & `5B_Early_FTQC` | `5A_NISQ` ($K \le 16$, cut to `8–12`q; + `analog_qpu` / `annealer_qpu`) | `5A_NISQ` / `5B_Early_FTQC` (+ classical/learned `H-*Q` prior) | `5A_NISQ` ($K \le 16$) & `5B_Early_FTQC` | `5A_NISQ` ($K \le 16$/frame) & `5B_Early_FTQC` |
| **Invariance & Gate Realism** | `opaque_multi_qubit_unitary = False`; `strict_deterministic` / `hardware_two_stage` | Intrinsic noise-as-bath resilience; symmetry-encoded postselection | `hardware_two_stage` (`shots >= 1000`); cutting overhead $W(U)^2$ | Prior stabilizes noisy tails; `0%` `R3` failure | Cesàro + $\beta$-integrated observables average phase noise | Boltzmann frame averaging dampens single-circuit noise |
| **Mandatory Classical Analogs** | `qdgp_saarinen`, `ctqw_rin_mohtashim`, `rin_betweenness` | `gnm_markov`, `essa_track_a` | Coarse-grained GNM / Schur Kirchhoff | `apop`, `pykvfinder`, `af2bind`, `grasp`, `unisite_3d` | `stt_kirchhoff`, `bond_to_bond_track_a`, `ohm` | `enm_prs_anm`, `sbsmma`, `apop` |

---

## 4. Stage 2+ Milestone Gates & Verification Protocol

Every Stage 2+ solver is prototyped under [submissions/](../../submissions/README.md) implementing `evalpipe.contract.AllostericSolver` ([src/evalpipe/contract.py](../../src/evalpipe/contract.py)) — declaring exact `quantum_execution_mode`, `hardware_tier`, `coarsening_regime`, `invariance_mode`, `liveness_mode`, `opaque_multi_qubit_unitary = False`, and separated `data_loading_2q_gates` / `evolution_2q_gates` — and must pass each sequential milestone gate strictly on `tier1_dev`, `aux_rigid_negatives`, and `aux_kinase_allostery` before promotion to `src/allostery/`:

| Gate | Focus | Core Deliverable | Quantitative Exit Criteria |
| :---: | :--- | :--- | :--- |
| **Gate `M2.1`** | **Orthosteric Physicochemical Hamiltonians (`H1`, `H5`)** | `Q-AlloWalk-Chem` (`A+`) & `Q-Kirchhoff-Thermo` (`E`) in `subspace_reference_sim` (`R1` atomic + `R3` attractive Cα) | `27/27 ok` on `tier1_dev` (`R1`/`R2`/`R3`); `<= 1e-6` SE(3)+Perm drift on scores AND `connectivity_matrix`; passes Axis 1–3 anti-proximity; beats `ctqw_rin_mohtashim` & `qdgp_saarinen` in paired `evalpipe compare` without proximity anti-bias. |
| **Gate `M2.2`** | **Open-System ENAQT Dephasing (`H2`)** | `Q-ENAQT-Thermo` (`B+`) with `b_factor_valid`-gated $\gamma_i$ via zero-ancilla stochastic phase kicks / 1-ancilla trajectory averaging | Strictly improves distal `tier1_dev` `PR-AUC` & `AUROC` over the matched $\gamma_0 = 0$ unitary ablation (`p_1sided < 0.05` on paired Wilcoxon); verified `hardware_two_stage` or `strict_deterministic` invariance; native `{rz, sx, x, cx}` Qiskit/Aer parity at $K \le 16$. |
| **Gate `M2.3`** | **`5A_NISQ` $K \le 16$ Schur/Kron Coarsening & Gate Cutting (`H3`)** | `Q-CoarseChem-Cut` (`C+`) hierarchical domain/chemistry coarsening + Mitarai–Fujii cutting | Compresses full-$N$ `tier1_dev` targets to $K \le 16$ qubits within `5A_NISQ` elementary gate budgets; high full-vs-coarsened rank retention ($\text{Spearman } \rho$ & Top-5 recall); passes `hardware_two_stage` invariance (`shots >= 1000`) & live Qiskit/Aer circuit equivalence (`<= 1e-6` statevector / shot-calibrated noisy parity). |
| **Gate `M2.4`** | **Zero-MD Quantum-Hybrid Fusion (`H4`, `H6`)** | `Q-Hybrid-Prior` (`D+`: `H-CQ` / `H-CDQ` / `H-CMDQ`) & `Q-CoVib-Ensemble` (`F`) | `0%` `Tier R3` failure on `H-CQ` / `F`; competitive or `SUPERIOR` against certified paradigm champions in [experiments/README.md](../README.md) across Full, `L2/L3`-clean, and `Strict-L0` (when `uses_external_ml = True`), `aux_rigid_negatives` (`Z_spatial` & `H*_ann`), and `aux_kinase_allostery`. |
| **Gate `M2.5`** | **Stage 6 Holdout Freeze** | Freeze final `m = 1–3` candidate solvers & hyperparameters | Zero further tuning; execute one-shot blind evaluation on locked `tier2_holdout` and `tier3_challenge` under `evalpipe 0.6.0` (`Protocol v3.5`), distill schema `v4.0.0` ledgers, and log any falsified `H1`–`H6` branches as `NR-XXX` in [negative_results.md](../negative_results.md). |

---

## 5. Immediate Execution Priority

1. **Flagship Core Engine (`H1` + `H2` + `H5` -> `Q-Kirchhoff-ENAQT`):** Construct the physicochemical weighted incidence operator $B_w(\beta)$ (`R1` atomic energies; `R3` attractive Cα fallback) and compare orthosteric-seeded unitary propagation (`A+`/`E`) directly against `Q-ENAQT-Thermo` open-system dephasing (`B+`) on `tier1_dev`, `aux_rigid_negatives`, and `aux_kinase_allostery`, logging exact classical-analog parity against `stt_kirchhoff`, `bond_to_bond_track_a`, `gnm_markov`, and `ctqw_rin_mohtashim` ([src/allostery/quantum/quantum_walks.py](../../src/allostery/quantum/quantum_walks.py)).
2. **`5A_NISQ` Hardware & Scalability Proof (`H3`):** Benchmark chemically constrained Schur/Kron coarsening down to $K \le 16$ dynamic blocks + Mitarai–Fujii gate cutting with live Qiskit/Aer `{rz, sx, x, cx}` equivalence and `hardware_two_stage` invariance (`shots >= 1000`).
3. **Zero-MD Quantum-Hybrid Synthesis (`H4` + `H6`):** Fuse the winning 2-body quantum propagator with the `R3`-safe aromatic/hydrophobic & hinge-compliance prior (`D+`) and static Cα/CG-ANM Boltzmann frame averaging (`F`) to occupy the `H-CQ` / `H-CMDQ` research space without compromising `Tier R3` robustness.
