# Domain Knowledge Synthesis & Quantum-Allostery Foundations
## Quantum Simulation of Allosteric Signal Propagation

**Evidence Base:** Synthesizes the **`P1–P4` quantum-allostery core slice (`29` full-text papers)** of our **`182`-entry canonical BibTeX bibliography** (`0` duplicates; [references.bib](../references.bib)), paired with our locked **`v1.0` `70`-target benchmark suite** (`49` primary superfamily-unique `VERIFIED_ALLOSTERIC` targets + `7` `tier3_challenge` entries + `14` `aux_rigid_negatives`; `0 / 1,727` cross-tier leakage; [target_structural_dossier.md](../background/target_structural_dossier.md), [evaluation_protocol.md](../protocol/evaluation_protocol.md)) and official specification ([challenge_statement_and_scope.md](../background/challenge_statement_and_scope.md)).

---

## 1. Executive Synthesis: The Scientific Opportunity

The Cleveland Clinic enterprise challenge asks for a quantum-enabled **"allosteric scanner"** that takes a single **unbound (apo) static PDB structure** (with **no classical Molecular Dynamics trajectories** as inputs) and outputs:
1. an $N \times N$ quantum connectivity matrix,
2. a top-5 ranked hit list of distal allosteric sites, and
3. an interpretable physical/3D report demonstrating **noise resilience**, **scalable coarse-graining**, and rigorous comparison to **classical analogs**.

Across our core biophysical literature slice (`P1–P4`: 29 full-text papers) and the Tier 3 challenge structures, **five decisive domain insights** emerge:

1. **Static ML Predictors Fail Out-of-Distribution Because They Ignore Long-Range Coupling:** On the UniRef50-de-leaked 100-protein `AlloBench` benchmark (Maity et al. 2025), **all 10 existing allosteric site predictors** (including PASSer, AlloSitePro, AlloPred, STRESS, and Ohm) scored **<60% accuracy at Jaccard Index > 0** and **≤18% at JI > 0.5**. Pocket-based ML methods (`PASSer`, `DeepAllo`, `MEF-AlloSite`) rely on `FPocket` (missing closed/cryptic pockets like KRAS Switch-II), while single-structure GNNs (`PocketMiner`, `SIMORGH`) detect local pocket-opening propensity without modeling **long-range allosteric coupling to the active site**.
2. **Orthosteric Conditioning Is a Game-Changer:** Conditioning residue-level predictions on the known active/orthosteric site boosts pLM AUC-ROC from `0.82–0.88` to **`0.932–0.948`** and recall to **`78.8–83.6%`** (Eccleston et al. 2025), directly confirming Tsai & Nussinov (2014): a **pre-existing correlated communication channel to the functional site** is the necessary physical signature of an allosteric site.
3. **Exact Mathematical Bridge Between Protein Elastic Networks and Quantum Walks / Coupled Oscillators:**
   - Chennubhotla & Bahar (2007) proved that Markov hitting/commute times on a protein contact Laplacian $\Gamma = D - A$ are directly proportional to Gaussian Network Model (GNM) equilibrium fluctuations.
   - **Babbush et al. (2023)** proved an **exponential quantum speedup** (and BQP-completeness) for simulating $2^n$ coupled classical harmonic oscillators (mathematically identical to protein Elastic Network Models!) in $O(\log N)$ qubits via incidence-matrix block encoding $H = -\begin{bmatrix}0 & B\\ B^\dagger & 0\end{bmatrix}$.
   - **Zschetzsche et al. (2025)** proved a **direct, structure-preserving bidirectional equivalence** between Continuous-Time Quantum Walks (CTQWs) and coupled classical harmonic oscillators ($A = B^\dagger B$ with sign-split doubling).
   - **Mohtashim et al. (2026, *JACS*)** demonstrated **Continuous-Time Quantum-Walk (CTQW) centrality** directly on ~150 protein Cα Residue Interaction Networks ($< 8\text{ Å}$, $w_{ij} = 1/d_{ij}^2$, $H = A$) using only $q = \lceil \log_2 N \rceil$ qubits, achieving systematically larger quantum spectral gaps ($\Delta_Q - \Delta_{\text{cl}} \approx 0.60\text{–}0.75$), outperforming classical eigenvector centrality on Protein Kinase A functional sites (`16.75%` vs `15.21%` KeyScore), and executing on real IBM superconducting hardware (`ibm_kingston`)!
4. **Every Single Challenge Catalytic Domain Fits in 8–10 Log-Qubits (Tier 5B Early-FTQC) and $K \le 16$ Coarse Blocks (Tier 5A NISQ):** Direct parsing of the benchmark mmCIF files reveals catalytic domain sizes of **167–170 aa** (KRAS G12C, **8 log-qubits**), **171 aa** (c-Myc/Max dimer, **8 log-qubits**), **429–451 aa** (BCR-ABL1, **9 log-qubits**), and **729–775 aa** (Cardiac Myosin motor domain `1–780`, **10 log-qubits**; full `5TBY` heavy chain `954 aa`), all forming single connected graphs with sparse average degree $d \approx 6.4\text{–}9.7$ at an 8 Å Cα cutoff! Under Protocol `v3.2`, full-$N$ log-encoded circuits are classified as **Tier 5B Early-FTQC**, while **Tier 5A NISQ** targets $K \le 16$ coarse-grained blocks.
5. **The Open-System / Dissipative Frontier Is Wide Open:** Purely unitary CTQWs lack environmental dephasing and damping, whereas biological allostery is inherently dissipative and non-equilibrium. Recent 2022–2026 breakthroughs — **postselection-free 1-ancilla Lindblad trajectory averaging** (Liu et al. 2025), **fixed-depth stochastic Magnus VQS** (Huang et al. 2025), **SVD 1-ancilla diagonal dilation** (Schlimgen et al. 2022; Oh & Head-Marsden 2024), **Stinespring-dilated high-order Hamiltonian simulation** (Ding et al. 2024), and **LCHS dissipative non-Markovian coupled oscillators** (Schade et al. 2026) — make **dissipative / Environment-Assisted Quantum Transport (ENAQT) allosteric scanning** directly realizable on NISQ and fault-tolerant hardware.

---

## 2. Pillar 1 Synthesis: Allostery Theory, ENMs & Non-MD Classical Baselines

| Study | Paradigm | MD Required? | Protein Graph / Representation | Propagation / Scoring Metric | Key Strengths & Limitations for Challenge |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Tsai & Nussinov (2014)** | Unified Allosteric Two-State Model (ATSM) | No | Two-state free-energy ensemble ($R \leftrightarrow R^*$) coupled by residue channels | Efficacy $\alpha$, $\Delta\Delta G_{1\to 2} = -RT\ln\alpha$ | Establishes pre-existing correlated channel as necessary condition for allostery; no standalone coordinate algorithm. |
| **Chennubhotla & Bahar (2007)** | Markov Walk ↔ GNM | No | Weighted heavy-atom RIN ($r_c = 4\text{ Å}$), $a_{ij} = N_{ij}/\sqrt{N_i N_j}$, Laplacian $\Gamma = D - A$ | Hit time $H(j,i)$, commute time $C(i,j) \propto \langle \Delta r_{ij}^2\rangle$, effective distance $s_{\text{eff}}$ | Exact physics bridge between graph walks & GNM fluctuations; **limitation:** dominated by local packing/rigidity (one-body term), weaker separation of distal binding sites vs catalytic residues. |
| **Gerek & Ozkan (2011)** | Perturbation Response Scanning (PRS) | No | Cutoff-free 3D Cα ENM ($c_b = 1$, $c_{nb} = 8/r_{ij}^2$), full $3N\times 3N$ Hessian $H$ | Linear response $\Delta R = H^{-1}\Delta F$, response ratio $\chi_j > 1.0$, eigenvector alignment $\cos\theta \ge 0.98$ | Captures dynamic allostery from a single apo structure (`6/10` PDZ2 $p=0.029$, `8/11` PDZ3 $p=0.0015$, `82%` MD overlap); **limitation:** linear harmonic response & requires $H^{-1}$. |
| **Das et al. (2014)** | Two-State ANM (`ANMPathway`) | No | Cα harmonic springs ($R_c = 15\text{ Å}$, $k=0.1$) with min-mixing $U = \min(U_A, U_B)$ | Cusp-surface minimum-energy path & mode correlation cosine | Shows Cα topology recovers intermediates (~1.0 Å RMSD in LeuT), **but** subtle rearrangements need hundreds of modes (not just lowest modes) and requires 2 endpoint structures. |
| **Koseki et al. (2025)** | `CrypToth` (MSMD + Persistent Homology) | **Yes** | All-atom MSMD (6 probes × 20 × 40 ns) + Cα DAIS persistent homology | Feature-Point Frequency (FF) score | Ranks cryptic pockets #1 in `7/9` SiteMap-invisible targets (beating PocketMiner `2/9`), proving **perturbation frequency > amplitude**; **violates No-MD constraint** (heavy HPC cost). |

### Mandatory Classical Analog Baselines for Quantum Benchmarking
To satisfy Secondary Objective 4.2 rigorously, our quantum algorithm must be benchmarked head-to-head on all 4 challenge targets against:
1. **GNM / Markov Hitting & Commute Time** (Chennubhotla & Bahar 2007) — classical diffusive walk analog on the exact same Cα contact graph.
2. **Distance-Weighted ENM Perturbation Response Scanning (PRS)** (Gerek & Ozkan 2011) — classical linear-response Hessian analog seeded at the orthosteric site.
3. **Classical Continuous-Time Random Walk (CTRW) & Eigenvector Centrality** on weighted RIN ($w_{ij} = 1/d_{ij}^2$, $r_c = 8\text{ Å}$) — direct classical control against CTQW interference effects.
4. **Static ML / Geometry Baselines** (`FPocket` druggability + `PASSer` / `PocketMiner` scores where applicable).

---

## 3. Pillar 2 Synthesis: Quantum Propagation, Coupled Oscillators & Open Quantum Simulation

| Study | Quantum Primitive | Qubit Scaling | Depth / Noise Profile | Direct Relevance to Allosteric Scanner |
| :--- | :--- | :---: | :--- | :--- |
| **Mohtashim et al. (2026, *JACS*)** | CTQW on weighted Cα RIN ($H = A$, $r_c < 8\text{ Å}$, $w_{ij}=1/d_{ij}^2$) | $\lceil \log_2 N \rceil$ (7–10 q for 100–1000 aa) | Demonstrated on `ibm_kingston` (4q oxytocin); Cesàro mean over $L=40$ times; $\Delta_Q - \Delta_{\text{cl}} \approx 0.6\text{–}0.75$ | **Immediate Phase 3 cornerstone:** Extend from uniform initial state $|\psi_0\rangle$ (global centrality) to **orthosteric-localized initial states** $|\psi_{\text{active}}\rangle$ for directed allosteric $N\times N$ connectivity! |
| **Zschetzsche et al. (2025)** | Exact bidirectional CTQW ↔ Coupled Harmonic Oscillators | $\lceil \log_2(|V|+|E|) \rceil + 1$ | Exact locality-preserving mapping via $A = B^\dagger B$ + sign-split doubling | Mathematically unifies protein ENM mass-spring physics with CTQW vertex/edge probabilities; unitary (no damping). |
| **Babbush et al. (2023)** | Coupled classical oscillators via incidence block-encoding + QSP | $2n + r + 4$ ($O(\log N)$) | Fault-tolerant; proven exponential query speedup $O(t\sqrt{\aleph d})$ vs $2^{\Omega(n)}$ classical | Theoretical ceiling for quantum ENM energy propagation; measuring local kinetic/potential energy avoids full state tomography. |
| **Luangsirapornchai et al. (2025)** | Gate-level Qiskit Block-Encoding + QSVT + ROAA for oscillators | $\lceil\log_2 N\rceil + 1 + a_H + 3$ | $O(N\log N)$ gates for heterogeneous springs/masses; deep QSVT+ROAA needs FTQC | Crucial reality check: full QSVT block-encoding is too deep for near-term NISQ on heterogeneous proteins → motivates Trotter/Pauli-sparse CTQW or coarse-grained circuits. |
| **Schade et al. (2026)** | LCHS dissipative non-Markovian coupled oscillators (Prony embedding) | $\lceil \log_2 N \rceil + O(\log\dots)$ | Fault-tolerant LCHS; proves at most quartic $O(t^4)$ speedup in 3D local lattices, lost under uniform strong damping | **Key physical design rule:** Damping must be weak/structured (or non-local modes exploited) so quantum interference survives across the protein! |
| **Liu et al. (2025)** | Postselection-free 1-ancilla Lindblad trajectory averaging | $L$ system + **1 resettable ancilla** | Success probability $P=1$ (no postselection decay); depth $O(M\lambda^2 t^2/\epsilon)$ | Ideal NISQ/early-FTQC circuit primitive for **open-system dissipative CTQW / ENAQT** on coarse-grained protein networks using mid-circuit reset. |
| **Huang et al. (2025)** | Stochastic Magnus VQS for unraveled Lindblad QSD | $\lceil \log_2 N \rceil$ + 1 ancilla | Fixed-depth HVA ($m=3$ layers); validated on noisy `FakeBelemV2` + M3 readout mitigation; trajectory averaging gives intrinsic noise resilience | Best near-term NISQ recipe for **noise-resilient dissipative propagation** in $\lceil \log_2 N \rceil$ qubits (demonstrated on FMO pigment-protein complex!). |
| **Oh & Head-Marsden (2024) & Schlimgen et al. (2022)** | 1-ancilla SVD diagonal unitary dilation of non-unitary $M = e^{\mathcal{L}t}$ | $k+1$ (Liouville $2\lceil\log_2 r\rceil + 1$) | Halves depth vs dense Sz.-Nagy; IBMQ Lagos fidelity `0.99 ± 0.01`; dense $U, V^\dagger$ scales $O(d^2 2^{2d-1})$ | Directly cited in Challenge Spec [11]; practical on small coarse-grained protein blocks ($r \le 8\text{–}16$ domains) where exact non-unitary propagator SVD is tractable. |
| **Ding et al. (2024)** | High-order Itô-Taylor Stinespring-dilated Hamiltonian simulation | $m + O(k\log(J+1))$ | $P=1$ deterministic (no postselection), sharp $O(\Delta t^k)$ error up to $k=3$ | Clean high-order bridge reducing Lindblad propagation directly to unitary Hamiltonian simulation. |
| **Kamakari et al. (2021)** | QITE Lindblad simulation (Alg I vectorized / Alg II purification) | $2n+1$ or $n$ qubits | Demonstrated on IBM QPUs (`mumbai`/`casablanca`/`guadalupe`); trades width for $O((n/D)4^D)$ measurements | Viable NISQ open-system alternative when ancilla resets are unavailable, though Pauli measurement cost limits domain size $D$. |
| **Mitarai & Fujii (2021)** | Single-step quasiprobability gate cutting for non-local channels | Partitioned sub-circuits | Overhead $W(U)^2$ with $W(U) \le 8.87$ ($3$ for controlled-Pauli, $7$ for SWAP) | Directly cited in Challenge Spec [10]; enables **domain-level circuit cutting** across sparse inter-domain protein interfaces (e.g., SH3–SH2–Kinase in BCR-ABL1 or Myc–Max dimer!). |

---

## 4. Pillar 3 Synthesis: Benchmark Targets, Structural Ground Truth & Evaluation Metrics

Combining our curated target papers (`Ostrem 2013`, `Wylie 2017 SI`, `Anderson 2018`, `ASD2023`) with our locked structural ground truth ([target_structural_dossier.md](../background/target_structural_dossier.md), [evaluation_protocol.md](../protocol/evaluation_protocol.md)):

1. **KRAS G12C (`4OBE` → `6OIM`, 170 aa, Tier `R1`, 8 log-qubits):** Gold-standard **cryptic** allosteric benchmark. `4OBE` (Chain `B`, 170 aa, WT `GLY12`, `GDP`/`MG` stripped) → `6OIM` (`MOV` Sotorasib, dual **21-aa full** & **14-aa distal Switch-II** contacts, **`3.672 Å`** cryptic pocket shift). Ostrem et al. (2013) proved the Switch-II pocket (`9–13, 16, 34, 58–63, 68–69, 72, 95–96, 99–100, 103`) is closed in apo/GDP structures and shifts Cys12–Gly60 spacing (`3.8–3.9 Å` → `9.0–12.8 Å`).
2. **BCR-ABL1 (`1OPL` → `5MO4`, paired with `2G1T`, Tier `R1`, 9 log-qubits):** Gold-standard **long-range distal** benchmark. Wylie et al. (2017) co-crystallized `5MO4` (2.17 Å, Isoform IB `+19 AA`) with orthosteric nilotinib (`NIL`, 26 contacts) and distal myristate-pocket asciminib (`AY7`, 20 contacts, preformed **`0.585 Å`** — zero residue overlap with ATP site). *Data Hygiene:* strip `MYR`/`P16` from `1OPL` (Chain `A`, 451 aa, explicit `holo_memory_caveat=True`, αI-helix `108.52°`) and pair with truly myristoyl-empty human `P00519` **`2G1T`** (`1.80 Å` X-ray, αI-helix `25.62°`, cryptic `2.593 Å`) plus `1OPL` kinase-only (`242–513`).
3. **Cardiac Myosin (`5TBY` → `6C1H`, paired with `9I8P` → `9GZ2`, 10 log-qubits):** Anderson et al. (2018) proved Mavacamten stabilizes the folded-back SRX-IHM (`26% → ~100%`, rescuing HCM mutations `R403Q`, `R663H`). *Resolution Guardrails:* `5TBY` (Chain `A` motor `1–780`, **775 aa**, 20.0 Å EM) is strictly **Tier `R3` Cα-only** (`w = exp(-beta*eps)`, `eps_bb=-1.5, eps_nc=+d/3.8`, `heavy_atom_edge_count=0`, `b_factor_valid=False`, `z_b=0.0`), and `6C1H` (3.90 Å Cryo-EM, **Tier `R2`**, `b_factor_valid=False`) has no bound Mavacamten. Both are paired with live RCSB HTTP 200 verified **Tier `R1`** atomic human `P12883` **`9I8P`** (`2.601 Å` X-ray, preformed `1.812 Å`) → **`9GZ2`** (`2.90 Å` Cryo-EM, `b_factor_valid=False`, **`12` exact `XB2` contacts**), with **`31GZ`** (`3.10 Å` Cryo-EM) also live RCSB HTTP 200 verified.
4. **c-Myc / Max (`1NKP`, Chains `A+B`, 171 aa, Tier `R1`, 8 log-qubits):** Blind discovery target; strip E-box DNA (`F–J`). Locked pre-strip orthosteric seed = **`29` DNA-contacting residues** (`≤ 4.5 Å`), SIFTS-mapped (`A:897–984→P01106`, `B:202–284→P61244`), evaluated with **auto-geodesic clustering** along the HLH–leucine-zipper dimerization interface.
5. **Generalizability Benchmarks & Evaluation Rigor (`ASD v4.10` / `ASBench` & `AlloBench`):**
   - `ASD2023` provides `3,102` protein–modulator complexes and `480` ASBench core structures across `2,422` allosteric proteins (while noting `<10%` of the human proteome has experimentally verified sites).
   - In our locked `v1.0` benchmark suite, this is codified into **`70` targets** (`49` primary superfamily-unique `VERIFIED_ALLOSTERIC` targets: `tier1_dev = 25` [`18` pre / `7` cry, `5` Cryo-EM], `tier2_holdout = 24` [`18` pre / `6` cry, `6` Cryo-EM], plus `7` `tier3_challenge` entries and `14` `aux_rigid_negatives`; `0 / 1,727` cross-tier leakage), evaluated via `evalpipe evaluate` / `evalpipe compare` (`PR-AUC` + `AUROC`/`log(pi_p)` OLS co-gate, two-pass Holm–Bonferroni, blocking 50/50 IPW non-regression, `max-JI@Top-5`, and distance-shell surface-patch Control 2A).

---

## 5. Pillar 4 Synthesis: Static ML/GNN/PLM Benchmarks & Hybrid Quantum+AI

| Study | Method | Input | Best Reported Benchmark | Critical Blind Spot vs. Quantum Propagation |
| :--- | :--- | :--- | :--- | :--- |
| **PASSer (2023)** | FPocket + XGBoost/GCNN / AutoGluon / LambdaMART | Static PDB | Top-1 `59.5–65.1%`, Top-3 `82.7–84.9%` on ASD/ASBench (1–2 s) | Fails on closed/cryptic pockets (`FPocket` >10 Å dropped); local descriptors only; drops to `18%` at JI>0.5 on de-leaked `AlloBench`. |
| **MEF-AlloSite (2024)** | FPocket + 9,460 seq/struct features + AutoGluon | Static PDB | Mean AP `0.620` (single-chain) → `0.452` (multi-chain); AUROC `0.866 → 0.803` | Tied to `FPocket`; sharp multi-chain degradation; no dynamical coupling. |
| **DeepAllo (2025)** | Multitask ProtBERT-BFD + FPocket + AutoGluon | Seq + Static PDB | F1 `89.66%`, Top-3 `90.5%` on 42 ASD test proteins | Standalone pLM F1 only `0.2999`; depends on pre-formed `FPocket` cavities. |
| **PocketMiner (2023)** | Equivariant GVP-GNN trained on 2,400 MD trajectories | Single Static Apo PDB | Experimental cryptic-pocket ROC-AUC `0.87` (<1 s); predicts cryptic pockets in `29.4%` of pocketless human structures | Predicts local opening propensity only — **zero modeling of long-range allosteric coupling to active sites**. |
| **SIMORGH (2026)** | SE(3)-equivariant graph transformer + $O(K)$ consensus attention | Apo / Generative Ensemble ($K\approx 8$) | CryptoBench apo PR-AUC `0.46` (vs P2Rank `0.37`, PocketMiner `0.28`) | Degrades under large ligand-induced rearrangements (`pRMSD > 5 Å`) and multi-chain assemblies (`0.46 → 0.36`). |
| **Eccleston et al. (2025)** | LoRA-tuned ESM-2 3B / Ankh-large + **orthosteric mask conditioning** | Sequence + Orthosteric Mask | **AUC-ROC `0.932–0.948`**, Recall `78.8–83.6%` (vs `0.82–0.88` unconditioned) | Low precision (`0.33–0.46`, over-prediction); lacks explicit 3D physics/energetics. |
| **Schatzki et al. (2024)** | $S_n$-Equivariant Quantum Neural Networks (Geometric QML) | $n$-node Graph States | Proves $\Theta(n^3)$ Lie algebra, **no barren plateaus**, $O(n^3)$ overparametrization & generalization | Assumes noiseless all-to-all $ZZ$ gates (trapped-ion / neutral-atom); trainability depends on input state isotypic variance. |

---

## 6. Cross-Pillar Gap Analysis & Stage 2 Quantum Algorithm Roadmap

### Key Scientific Gaps Identified Across the Core Literature Slice (`P1–P4`: 29 Papers)
1. **Unidirectional / Global-Only Quantum Walks:** Mohtashim et al. (2026) only evaluated uniform initial states $|\psi_0\rangle$ (global centrality), NOT **orthosteric-seeded $N \times N$ allosteric connectivity** $C_{ij}$ between active-site residues and distal surface pockets.
2. **Unitary vs. Dissipative Gap:** Unitary CTQWs (`Mohtashim 2026`, `Zschetzsche 2025`, `Babbush 2023`) oscillate indefinitely without physical dephasing/damping, whereas real proteins exhibit **Environment-Assisted Quantum Transport (ENAQT)** where moderate dephasing suppresses destructive Anderson localization and enhances directional signal arrival!
3. **Coarse-Graining Provenance Gap:** No existing study simultaneously proves **topological signal preservation under coarse-graining** (reducing 167–954 residues to NISQ-friendly 16–32 domains or 4–5 log-qubits) AND benchmarks against classical ENM/PRS/Markov analogs on KRAS G12C, BCR-ABL1, Cardiac Myosin, and c-Myc.
4. **Disconnected ML & Physics (Empirically Confirmed in Stage 1):** Our certified `tier1_dev` ML/DL benchmarks ([traditional_ml.md](../../experiments/benchmarks/traditional_ml.md), [deep_learning.md](../../experiments/benchmarks/deep_learning.md), [baseline_synthesis_and_open_problems.md](baseline_synthesis_and_open_problems.md)) confirm that strictly zero-leakage ML/DL predictors trail or fail to achieve `SUPERIOR` against pure-classical cavity physics, all heavy-atom ML/DL leaders collapse `100%` on Cα-only `Tier R3`, and task-aligned training overlap induces severe `+0.10–0.17` PR-AUC inflation — highlighting a major opening for non-local quantum propagation.

---

### Recommended Candidate Architectures (Initial `P1–P4` Synthesis; Upgraded to `A+`–`F` in [quantum_biophysics_roadmap.md](quantum_biophysics_roadmap.md))

*(Note: Under Protocol `v3.2` hardware tiers, full-$N$ log-encoded circuits are classified as **Tier 5B Early-FTQC**, while **Tier 5A NISQ** operates on $K \le 16$ coarse-grained blocks; `Q-ENAQT` uses zero-ancilla stochastic phase kicks or $M_{\text{eff}} \le 4$ tiered bath channels rather than $M=N$ jump operators.)*

#### Candidate A (Primary Flagship — Near-Term + Fault-Tolerant Path): **Orthosteric-Seeded Continuous-Time Quantum Walk & Coupled-Oscillator Propagator (`Q-AlloWalk`)**
- **Encoding:** Logarithmic amplitude encoding in **$q = \lceil \log_2 N \rceil \in \{8, 9, 10\}$ qubits** (fits full catalytic domains of KRAS, BCR-ABL1, Myosin, and c-Myc without losing single-residue resolution!).
- **Hamiltonian:** Distance-weighted Cα contact / ENM-derived Hermitian operator $H = A$ (with $w_{ij} = 1/d_{ij}^2$ or inverse-square ANM spring weights, $r_c \in \{8, 10\}\text{ Å}$) plus exact Zschetzsche/Babbush coupled-oscillator incidence Hamiltonian $H_{\text{osc}} = -\begin{bmatrix}0 & B\\ B^\dagger & 0\end{bmatrix}$ for direct energy-transfer comparison.
- **Quantum Connectivity Metric ($N \times N$ Matrix):**
  $$C_{ij}^{(Q)} = \frac{1}{L} \sum_{\ell=1}^{L} \left| \langle j | e^{-i H t_\ell} | i \rangle \right|^2$$
  (finite-time Cesàro-averaged transition probability from residue $i$ to $j$, or orthosteric-superposition arrival score $S_j = \frac{1}{L}\sum_\ell |\langle j | e^{-i H t_\ell} | \psi_{\text{active}} \rangle|^2$, normalized against distance/degree background to isolate **non-local constructive interference** over trivial short-range diffusion!).
- **Circuit Path:** Sparse Pauli / Trotter-Suzuki evolution on **Qiskit / AWS Braket / Classiq** (with Classiq high-level synthesis for sparse Hamiltonian simulation & gate-depth optimization) + ZNE / M3 readout error mitigation.

#### Candidate B (Physics Upgrade — Open Quantum Biology): **Dissipative / ENAQT Lindblad Allosteric Propagator (`Q-ENAQT`)**
- **Motivation:** Directly addresses Challenge Spec [11] (Oh & Head-Marsden 2024) and leverages **Liu et al. (2025)** (1-ancilla deterministic trajectory averaging) and **Huang et al. (2025)** (fixed-depth stochastic Magnus VQS on $\lceil \log_2 N \rceil$ qubits).
- **Physics:** Introduce tunable local dephasing rate $\gamma$ ($\mathcal{L}(\rho) = -i[H, \rho] + \gamma \sum_k (L_k \rho L_k^\dagger - \frac{1}{2}\{L_k^\dagger L_k, \rho\})$) to test whether **intermediate dephasing (ENAQT regime)** outperforms both purely ballistic unitary CTQW ($\gamma = 0$) and purely classical diffusive Markov walk ($\gamma \to \infty$, Chennubhotla & Bahar 2007)!
- **Bonus Noise Resilience:** Hardware decoherence naturally mimics dephasing — making an ENAQT metric intrinsically **noise-resilient** on NISQ hardware!

#### Candidate C (Coarse-Graining Proof for 1-to-1 NISQ Hardware): **Hierarchical Spectral/Community Coarse-Grained Spin/XY Propagator + Quasiprobability Domain Cutting**
- **Coarse-Graining:** Compress $N$-residue protein graphs into $K \in \{12, 16, 24\}$ dynamic communities/stiff blocks (via GNM/spectral clustering or modularity maximization), preserving inter-community spring stiffness $K_{ab}$.
- **Quantum Metric:** Run 1-to-1 XY/Heisenberg spin-exchange circuits (or **Mitarai & Fujii 2021** gate-cutting across sparse domain boundaries!) and compute **pairwise Quantum Mutual Information (QMI)** $I(a:b) = S(\rho_a) + S(\rho_b) - S(\rho_{ab})$ and **single-excitation transition probabilities**, then quantitatively prove compression fidelity ($\text{Spearman } \rho$ & Top-5 recall retention as $K$ varies from $N \to 32 \to 16 \to 12$).

#### Candidate D (Quantum + AI Hybrid Differentiator): **Orthosteric-Coupled Quantum Propagation + Static Surface/Geometric Prior**
- **Architecture:** Combine the **non-local quantum connectivity score** $S_j^{(Q)}$ (from Candidate A/B) with a **lightweight MD-free local surface/pocketability prior** (solvent exposure / cavity curvature / static GNN or pLM prior, inspired by `PocketMiner` & `Eccleston 2025`) — or an **$S_n$-equivariant QNN** (`Schatzki 2024`) over coarse-grained pocket graphs — to suppress buried rigid-core false positives and surface **druggable, mechanistically coupled cryptic pockets**!

---

## 7. Methodological Transparency & Excluded Non-OA Papers (`P1–P4` Shortlist)
In strict adherence to the Zero-Mock and Open-Access policies, **11 of the 40 initial (`P1–P4`) shortlisted papers** could not be retrieved in open-access full text during initial curation and were NOT extracted from memory or abstracts *(note: `Motlagh et al. 2014` and `Green et al. 2016` were subsequently recovered in full text via PMC Open Access during `B1–B4` biophysics curation)*:
- **P1 (6):** Zheng (2023, `10.1063/5.0141630`), Motlagh et al. (2014, `10.1038/nature13001` — *later recovered in `B1–B4`*), Nussinov & Tsai (2013, `10.1016/j.cell.2013.03.034`), Gunasekaran et al. (2004, `10.1002/prot.20232`), Stock & Hamm (2018, `10.1098/rstb.2017.0187`), Ensemble NMA (2016, `10.1021/acs.jpcb.6b01991`).
- **P3 (4):** Schoepfer et al. (2018, `10.1021/acs.jmedchem.8b01040`), Canon et al. (2019, `10.1038/s41586-019-1694-1`), Dang et al. (2017, `10.1038/nrc.2017.36`), Green et al. (2016, `10.1126/science.aad3456` — *later recovered in `B1–B4`*).
- **P4 (1):** Nerín-Fonz et al. (2024, `10.1016/j.sbi.2024.102774`).

*(These `29` `P1–P4` records form the quantum-allostery core of our **`182`-entry consolidated canonical bibliography** — `0` duplicates — cataloged in [references.bib](../references.bib).)*
