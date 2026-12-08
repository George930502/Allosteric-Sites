# Master Stage-Gated Scientific Discovery Blueprint
## Iterative Hypothesis, Falsification & Bounded Rollback Workflow

> **Design Philosophy:** Every subcomponent below is governed by an explicit **falsifiable hypothesis ($H_k$)**, **controlled inputs** ([evaluation_protocol.md](evaluation_protocol.md)), a **power-grounded quantitative Go/No-Go gate ($G_k$)**, independent verification, and a **bounded max-2-iteration rollback loop** back to the exact upstream stage whose assumption was falsified.  
> **Evidence & Status:** Grounded in our canonical curated bibliography ([references.bib](../references.bib)). The foundation evaluation harness (`evalpipe v0.2.1` / Protocol v3.1), **Stage 1A Classical Physics Baselines** (`17` papers / `29` zero-ML solvers; [classical_physics.md](../../experiments/benchmarks/classical_physics.md)), and **Stage 1B Supervised ML/DL Baselines** (`11` papers across `M1`–`M4`, Full + Zero-Leakage dual reporting; [ml_dl.md](../../experiments/benchmarks/ml_dl.md)) are complete and red-team certified; **Stage 2–3 Quantum Operator & Coherent Propagation is now UNLOCKED**.

---

## 1. Visual Architecture: Bounded Stage-Gated Discovery Workflow

```mermaid
flowchart TD
    S0["Foundation: Hygiene, Covariates, R1/R2/R3, Plug-in Harness & Locked 19/11/12/7 Suite"] --> G0{"Foundation Gate: Zero Leakage, Physical B-Factor, Control 2A & Clean Hygiene?"}
    G0 -- "PASS" --> S1["Stage 1 (COMPLETED / CERTIFIED): Classical Physics (17 papers) + Track B-ML (11 papers) Baselines (Tier 1, n=19)"]
    G0 -- "FAIL (attempt 1)" --> S0
    G0 -- "FAIL (attempt 2: CAP)" --> ESC0["STOP: Escalate Data Hygiene & PDB/SIFTS Audit"]

    S1 --> G1{"Gate G1 (PASSED): Classical + ML/DL Ceilings Certified (beta=0.5, SE(3)<=1e-6, Zero-Leakage & R1->R3)?"}
    G1 -- "PASS" --> S2["Stage 2 (NEXT / UNLOCKED): Quantum Operator, NxN Invariants & Damping Verification"]
    G1 -- "FAIL: Projection Defect (attempt 1)" --> S0
    G1 -- "FAIL: Graph Weights (attempt 1)" --> S1
    G1 -- "FAIL (attempt 2: CAP)" --> PIV1["Lock Best Classical Reference & Proceed"]
    PIV1 --> S2

    S2 --> G2{"Gate G2: Exact Invariants, NxN Symmetry/Rank & Tier 5A/5B Audit?"}
    G2 -- "PASS" --> S3["Stage 3: Noiseless Quantum vs Matched Classical (Track A, n=19)"]
    G2 -- "FAIL (attempt 1)" --> S2
    G2 -- "FAIL (attempt 2: CAP)" --> PRUNE2["Prune Unstable Family; Advance Valid Ops"]
    PRUNE2 --> S3

    S3 --> G3{"Gate G3 (HARD): Dual-Axis (3A OR 3B) + 3-Item Hardware Box + N4 + NxN?"}
    G3 -- "PASS" --> S4["Stage 4: Kron/Galerkin Coarse-Graining & Bounded Gate Cutting (Track C)"]
    G3 -- "FAIL: Interference / Observable (attempt 1)" --> S2
    G3 -- "FAIL: Graph Bottleneck (attempt 1)" --> S1
    G3 -- "FAIL (attempt 2: CAP)" --> NEG3["Log Negative Result & Pivot to Honest Hybrid/Scaling Track"]
    NEG3 --> S4

    S4 --> G4{"Gate G4: RBO@25% >= 0.75, Spectral/QMI/NxN & Non-Inferiority?"}
    G4 -- "PASS" --> S5["Stage 5: Bifurcated NISQ (5A) / Early-FTQC (5B) & Shot Accounting"]
    G4 -- "FAIL: Cryptic Loop Lost (attempt 1)" --> S4
    G4 -- "FAIL: Hinge Graph Missing (attempt 1)" --> S1
    G4 -- "FAIL (attempt 2: CAP)" --> PIV4["Pivot to O(log N) Early-FTQC + K<=16 NISQ Demo"]
    PIV4 --> S5

    S5 --> G5{"Gate G5: Tier 5A/5B Ceilings, NxN Noise <= 0.15 & Control 2A p < 0.05?"}
    G5 -- "PASS" --> S6A["Stage 6A: Frozen OOD Eval on Tier 2A Checkpoint (n=11)"]
    G5 -- "FAIL: Depth / Cut Collapse (attempt 1)" --> S4
    G5 -- "FAIL: Trotter / Damping Error (attempt 1)" --> S2
    G5 -- "FAIL (attempt 2: CAP)" --> PIV5["Report NISQ Limit + Compiled Early-FTQC Resource Est"]
    PIV5 --> S6A

    S6A --> G6A{"Gate G6A: Tier 2A OOD Drop <= 0.08 & Continuous PR-AUC/JI Beats Baselines?"}
    G6A -- "PASS" --> S6B["Stage 6B: One-Shot Locked Tier 2B (n=12) & Tier 3 (n=7) Zero-Shot Eval"]
    G6A -- "FAIL: BIOMT Assembly (Iter 1)" --> S0
    G6A -- "FAIL: OOD Drop > 0.08 (Iter 1 -> v2)" --> S1
    G6A -- "FAIL (Iter 2: CAP)" --> S6B

    S6B --> G6I{"Gate G6-Interp: 3D Score/CI Overlays, Site Cards & 5/5 Readability?"}
    G6I -- "PASS" --> DONE["Freeze Artifacts, 3D Visuals & Final Submission Report"]
    G6I -- "FAIL (attempt 1)" --> S6B
    G6I -- "FAIL (attempt 2: CAP)" --> ESC6["STOP: Fix 3D Actionability & Zero-Jargon Cards Before Submission"]
```

---

## 2. Detailed Stage-by-Stage Specifications (`Stage 0` → `Stage 6B` + `G6-Interp`)

### Foundation — Benchmark Hygiene, Resolution Guardrail & Locked 4-Manifest Harness *(STATUS: Completed)*
- **Goal:** Maintain and freeze the scientific-neutral evaluation & team comparison harness (`src/evalpipe/`) and locked Tier 1 (`n=19`), Tier 2A (`n=11`), Tier 2B (`n=12`), and Tier 3 (`n=7`) manifests (`49` total = `42/42` primary `VERIFIED_ALLOSTERIC` from ASD v4.10 / ASBench + `7` Tier 3) BEFORE running any modeling experiments.
- **Controlled Inputs:** RCSB mmCIF files for Tier 1 (`n=19`: `14` preformed + `5` cryptic; `6 / 1 / 4 / 8`), Tier 2A (`n=11`: `7` preformed + `4` cryptic; `3 / 1 / 5 / 2`), Tier 2B (`n=12`: `8` preformed + `4` cryptic; `3 / 3 / 3 / 3`) + Tier 3 Challenge Targets (`n=7`: `4OBE→6OIM` dual 21/14 aa, `1OPL→5MO4` `holo_memory_caveat=True` + `2G1T` empty-apo + `1OPL` kinase-only, `5TBY` Tier `R3` Cα-only → `6C1H` Tier `R2` + atomic `9I8P→9GZ2` `12` exact `XB2` contacts, and blind `1NKP` with `29` locked DNA `F–J` contacts).
- **Key Deliverables:**
  1. Verified `0/863` cross-tier leakage (`max_seq_id = 0.2190 < 0.30`, `max_tm_score = 0.4965 < 0.50`, oracle `0.4953 < 0.50`).
  2. **Resolution-Aware Structural Physics Guardrail (`R1`/`R2`/`R3`)**, **Physical B-Factor Contract**, **Mandatory Preprocessing Covariate Flags** (`assembly_truncated`, `stripped_metal_or_cofactor`, `has_organic_cosolvent_in_pocket`, `chain_breaks`, `4-FBPase` cluster), and **Synthetic `R1 → R3` Dev Ablation** (`hygiene.py`).
  3. **Distance-Prioritized Control 2A + `±3.0 Å` Distance-Shell Residue Null** (`controls.py`), **Size-Invariant Projection Layer** with small-protein `k_cand <= 25%` cap (`projection.py`, fixing `4E43`), **`AUROC` + `log(pi_p)` OLS Co-Gate**, and **Blocking Opposite-Sign Cancellation + 50/50 IPW Non-Regression** (`stats.py`).
  4. **Plug-and-Play Team Comparison Harness & Collaboration Infrastructure:** Canonical `evalpipe.contract` (`AllostericSolver` + Track A parity guard), `evalpipe evaluate | compare | init-solver | export-inputs | evaluate-predictions`, built-in sanity controls (`RandomNoiseSolver`, `NaiveProximitySolver`), holdout anti-peeking locks (`runner.py`, `compare.py`), `submissions/` plug-in sandbox, `CONTRIBUTING.md`, PR checklist, and automated CI.
- **Verification:** `make check-ci` (`ruff`, `evalpipe verify-manifests` `4/4 OK`, `make hygiene` `0` violations, structure-free pytest) and `make test` (full structure-backed suite).
- **Bounded Rollback (`G0 FAIL`):** Attempt 1 → fix defect & retry `Stage 0`. Attempt 2 (Hard Cap) → **HARD STOP / ESCALATE** upstream PDB/SIFTS audit before any modeling.

---

### Stage 1 — Classical Physics & ML/DL Baselines *(Tier 1 Dev, $n = 19$ — STATUS: `COMPLETED / CERTIFIED`)*
- **Completed Deliverables:** Full zero-ML classical physics benchmark (`17` papers / `29` solvers in `src/allostery/classical/`; [classical_physics.md](../../experiments/benchmarks/classical_physics.md)) and Track B-ML benchmark (`11` papers across `M1`–`M4` in `src/allostery/ml/`; [ml_dl.md](../../experiments/benchmarks/ml_dl.md)), with `40/40` `SE(3)+Permutation` invariance (`<= 1e-6`), dual Full + Zero-Leakage comparisons, and synthetic `R1 -> R3` degradation ablations (`NR-003`, `NR-004`).
- **Core Falsifiable Hypothesis ($H_1$):** Replacing bare Cα $1/d^2$ springs with **physicochemical energy-weighted heavy-atom edges** ($w_e(\beta) = e^{-\beta \varepsilon_e}$ on Tier `R1` structures) AND **decoupling distance-residualized 2-body edge-to-edge transfer current** ($M = \frac{1}{2}W B^T L_w^+ B$) from **1-body local thermal compliance** ($L_{jj}^+$) significantly improves distal allosteric prediction across BOTH preformed ($n=14$) and cryptic ($n=5$) strata on Tier 1 Dev (`n=19`).
- **Controlled Procedure:** Benchmark on **Track A (Tier 1 Dev, 100% ligand-stripped apo)**: bare Cα GNM/Markov, CTRW, ENM PRS, Ohm heavy-atom percolation, Kirchhoff 1-body $R_{ij}$ & $L_{jj}^+$, and distance-residualized Bond-to-Bond $M(\beta)$ across $\beta \in \{0.2, 0.5, 0.8, 1.0, 1.5\}$ (monitoring $p_e^{\max} < 0.95$). Run pre-registered OAT + 16-pt Latin-Hypercube sweeps AND the mandatory **synthetic `R1 → R3` degraded-physics ablation**.
- **Gate `G1` Pass Criteria *(Protocol `v3.0` 5-Condition Neutrality Contract)*:**
  - Winning physicochemical representation beats bare Cα $1/d^2$ on Tier 1 Dev (`n=19`): Holm-adjusted paired Wilcoxon **$p_{\text{Holm}} < 0.05$** (`PR-AUC`) **AND** mean $\Delta\text{PR-AUC} \ge +0.04$ **AND** signed **$r_{rb} \ge 0.45$** **AND** 95% BCa LCL $> 0$ **AND** **Prevalence-Neutrality Co-Gate** (`AUROC` $\Delta \ge 0$ + `log(pi_p)` OLS intercept $\hat{\beta}_0 > 0, p < 0.05$) **AND** **Blocking 50/50 IPW Non-Regression** (`opposite_sign_cancellation == False`).
  - **Negative Controls & Core Nulls:** Passes Control 1, **`F-02`-fixed Control 2A** (`median z ≥ 1.65`, $p < 0.05$), AND **Null Models `N1`** (Maslov–Sneppen rewiring, $\Delta\text{AUROC} \ge +0.08, p < 0.01$) and **`N2`** (distance-shell shuffle, $p < 0.05$). *(Null `N3` logged as `Optional Diagnostic`.)*
- **Bounded Rollback (`G1 FAIL`):** Attempt 1 → if projection defect, rollback to `Stage 0`; if graph chemistry weak, recalibrate $\varepsilon_{ij}$ / $r_c$ / projection rule and retry `Stage 1`. Attempt 2 (Hard Cap) → **PIVOT:** lock best classical reference (`Bond-to-Bond M`) as Track A baseline and document limitation before advancing to `Stage 2`.

---

### Stage 2 — Quantum Hamiltonian, $N \times N$ Matrix Invariants & Resource Audit *(STATUS: `NEXT / UNLOCKED`)*
- **Core Falsifiable Hypothesis ($H_2$):** The winning Stage 1 physicochemical network $W(\beta)$ maps **bit-for-bit** into bounded, numerically stable quantum operators — $H_{\text{chem}}(\beta)$ (`A+`), physically grounded `Q-ENAQT-Thermo` (`B+`, using zero-ancilla stochastic phase kicks for pure dephasing or $M_{\text{eff}} \le 4$ tiered bath channels), bipartite incidence $H_{\text{osc}}(\beta)$ (`E`), and MD-free pure Cα/CG-ANM `Q-CoVib-Ensemble` (`F`, Boltzmann-weighted shallow-circuit frame averaging; zero QITE, zero force-field minimization) — satisfying exact mathematical and $N \times N$ matrix invariants.
- **Gate `G2` Pass Criteria:**
  - `100%` of operator unit tests pass: Hermiticity $\|H - H^\dagger\| < 10^{-12}$, trace preservation $|\text{Tr}(\rho)-1| < 10^{-10}$, $\|H\|_2 \le 10$, zero-mode projection ($|\langle\mathbf{1}|\psi_{\text{active}}\rangle|^2 = 0$ if using $L_w$, or use $A_w$/$H_{\text{osc}}$), Trotter error $\|e^{-iHT} - U_{\text{Trotter}}\|_2 \le 0.05$, Cesàro convergence (`Spearman ρ ≥ 0.98` between $L=20$ and $L=40$), and **`Schade 2026` weak-core damping bound** ($\gamma_{\text{core}} / \|H\|_2 \le 0.05$, $M_{\text{eff}} \le 4$ or zero-ancilla stochastic dephasing).
  - **$N \times N$ Connectivity Matrix Invariants (§6.1B):** $\eta_{\text{sym}}(C) \le 10^{-6}$ (symmetric operators), anti-rank-1 effective rank $\text{PR}_\sigma(C) \ge \min(5.0, 0.05 N)$, `0` `NaN`/`Inf`, $\text{IQR}(C_{\text{off-diag}}) > 0$.
  - **Pre-Compilation Resource Audit:** Emit exact Pauli-term & 2-qubit gate count audit classifying every candidate circuit into **Tier 5A (Genuine NISQ)** or **Tier 5B (Early-FTQC)**.
- **Bounded Rollback (`G2 FAIL`):** Attempt 1 → fix spectral normalization, zero-mode projection, damping floor, or $T_{\max}$ and retry `Stage 2`. Attempt 2 (Hard Cap) → **PRUNE** unstable operator family and advance only invariant-passing families to `Stage 3`.

---

### Stage 3 — Strict Scientific Falsification Gate: Dual-Axis `G3` & Anti-Dequantization Audit *(Track A, $n = 19$ — HARD BLOCKING GATE)*
- **Core Falsifiable Hypothesis ($H_3$):** On **identical cleaned apo Tier 1 Dev graphs** (Track A, zero ML priors), standalone quantum propagation satisfies either **Axis A** (mechanistic & empirical quantum divergence via ENAQT/interference/multi-excitation) OR **Axis B** (exact linear equivalence via TOST/ROPE + verified compiled quantum scaling proof), while passing all $N \times N$ long-range, causal-null, and anti-quantum-theater checks.
- **Gate `G3` Pass Criteria *(Dual-Axis + Strict `AND` + Anti-Quantum-Theater)*:**
  Every candidate MUST pre-register under **Axis A** or **Axis B** (or both) AND pass **ALL** shared mandatory checks:
  - **Axis A (Mechanistic & Empirical Quantum Divergence — e.g., `B+`, `A+`, `C+`):**
    1. *Matched-Input Superiority (`AND`):* Holm-adjusted paired Wilcoxon **$p_{\text{Holm}} < 0.05$** (primary `PR-AUC`, $m \le 4$) **AND** mean $\Delta\text{PR-AUC} \ge +0.03$ (or $\Delta\text{AUROC} \ge +0.04$) **AND** signed **$r_{rb} \ge 0.45$** **AND** 95% BCa LCL $> 0$ **AND** neither stratum drops $> 0.03$ AUROC (95% BCa LCL $\ge -0.05$).
    2. *Causal Quantum-Physical Proof (at least one):* (i) ENAQT non-monotonic peak $\gamma^* > 0$ beats both $\gamma=0$ and $\gamma\to\infty$ ($p_{\text{Holm}} < 0.05, r_{rb} \ge 0.45$); (ii) distance-controlled constructive interference $I_{\text{coh}} > 1$ vs. matched decoys ($p < 0.05$); or (iii) multi-excitation/QMI beats single-excitation harmonic restriction by $\Delta\text{PR-AUC} \ge +0.02$.
  - **Axis B (Exact Linear Equivalence + Compiled Scaling Proof — e.g., linear `E`, harmonic `A+`):**
    1. *Formal TOST / ROPE Equivalence (Replaces broken `|ΔAUROC| ≤ 0.01`):* **90% BCa CI** of $\Delta\text{AUROC} \subset [-0.04, +0.04]$ and $\Delta\text{PR-AUC} \subset [-0.03, +0.03]$ (or one-sided 95% BCa LCL $\ge -0.03$), AND residue-ranking `Spearman ρ ≥ 0.92` vs. exact `Bond-to-Bond M`.
    2. *Honest Scaling Proof:* Explicitly states classical $L_w^+$ is exact in ms for $N \le 1000$; bans `QubitUnitary(expm(-iHt))` and $O(N^3)$ classical SVD; compiles Classiq + Qiskit circuits across $N \in \{16..954\}$ separating **data-loading** vs. **evolution** gates. *(Standalone $\Delta_Q > \Delta_{\text{cl}}$ is explicitly BANNED as a pass criterion!)*
  - **Shared Mandatory Checks (Both Axes):**
    1. **3-Item Hardware Realism Box** signed 3/3 ([evaluation_protocol.md](evaluation_protocol.md) §4 Track C).
    2. **$N \times N$ Long-Range Separation & Relay Coherence (§6.1B):** Distance-matched $d_{ax}>12\text{ Å}$ Mann-Whitney U $p < 0.05$, Cliff's $\delta \ge 0.25$ on $C^{\perp}$, anti-proximity $|\rho(C_{ij},-d_{ij})| < 0.85$, AND intermediate relay-hub `AUROC ≥ 0.65` (or $p < 0.05$).
    3. **Null Models & Controls:** Passes **`F-02`-fixed Control 2A** ($p < 0.05$) and **Null `N4`** (random-seed specificity, $p < 0.05$). *(Null `N5` virtual clamping logged as Track A `Optional Diagnostic`.)*
- **Bounded Rollback (`G3 FAIL` — NO ML COVER-UP!):**
  - Attempt 1 → log negative result; if localization/observable failure, rollback to `Stage 2`; if graph bottleneck, rollback to `Stage 1`.
  - Attempt 2 (Hard Cap) → **SCIENTIFIC PIVOT:** permanently log formal Negative Result in `experiments/negative_results.md`; pivot submission transparently to **Axis B Scaling/Interpretability** or **Honest Hybrid Track B** with explicit disclosure that standalone Track A quantum did not surpass classical.

---

### Stage 4 — Quantum-Topological Coarse-Graining & Bounded Domain Cutting *(Track C)*
- **Core Falsifiable Hypothesis ($H_4$):** Compressing $N$-residue protein networks ($170\text{–}954$ aa) into $K \in \{32, 24, 16, 12\}$ **Schur-complement / Kron-reduced (or energy-preserving Galerkin isometry)** dynamic blocks respecting InterPro domains, hydrophobic cores, and high-compliance cryptic surface loops — paired with bounded native small-angle Mitarai–Fujii gate cutting ($J_{\text{cut}} T \le 1.0$) — preserves both allosteric tail ranking and quantum operator/QMI structure.
- **Gate `G4` Pass Criteria *(All 5 Criteria Required at $K \in \{32, 24, 16\}$)*:**
  1. **Tail-Weighted & Distance-Residualized Ranking:** Top-25% surface **`RBO@25% ≥ 0.75`** (`p=0.9`), distance-residualized **`Spearman ρ_resid ≥ 0.70`**, Top-10% weighted Kendall **`τ_w ≥ 0.75`**, AND **continuous paired non-inferiority** (`95% BCa LCL` of $\Delta\text{PR-AUC}$ and $\Delta\text{AUROC} \ge -0.035$, Top-5 drop $\le 2$ proteins on $n=19$).
  2. **Spectral & Low-Frequency Subspace Fidelity:** Relative Fiedler gap distortion $\le 25\%$ AND 5-mode principal-angle overlap $\ge 0.80$.
  3. **Operator-Norm Lumpability:** Relative commutator defect $\eta_{\text{comm}} = \|(H_{\text{eff}} P - P H^{(K)})\Pi_{\text{low}}\|_2 / \|H_{\text{eff}}\Pi_{\text{low}}\|_2 \le 0.20$.
  4. **QMI Retention + DPI & $N \times N$ Fidelity:** QMI retention $\ge 0.75$ across $K=32 \to 16$, obeys Data Processing Inequality ($I^{(16)} \le I^{(32)} + \epsilon_{\text{shot}}$), AND **$N \times N$ off-diagonal Mantel $\rho(C_{\text{ideal}}, \hat{C}^{(K)}) \ge 0.75$** ($d_{ij}>8\text{ Å}$).
  5. **Controls:** Outperforms naive geometric k-means, **radial-shell binning**, and random partitioning ($p_{\text{Holm}} < 0.05, r_{rb} \ge 0.45$).
- **Bounded Rollback (`G4 FAIL`):** Attempt 1 → if cryptic loop lost, constrain high-$L_{jj}^+$ boundary blocks and retry `Stage 4`; if graph lacks hinge structure, rollback to `Stage 1`. Attempt 2 (Hard Cap) → **ENCODING PIVOT:** pivot full-$N$ path to Early-FTQC $O(\log N)$ encoding and retain $K \le 16$ specifically for Tier 5A NISQ hardware demos.

---

### Stage 5 — Bifurcated Noisy NISQ (`Tier 5A`) vs. Early-FTQC (`Tier 5B`) & Finite-Shot Readout *(Track C)*
- **Core Falsifiable Hypothesis ($H_5$):** Compiled Qiskit / Classiq / AWS Braket circuits remain predictive under realistic NISQ noise and finite shot budgets via Randomized Cesàro + 3-Tier $N \times N$ Readout (`R1` $K\times K$ + Overlapping Pauli Shadows; `R2` Anchor Nyström; `R3` Statevector + Subspace Energy) without exceeding physical capability regions.
- **Gate `G5` Pass Criteria *(Bifurcated by Hardware Realism)*:**
  - **Tier 5A (Genuine NISQ — $K \le 16$ 1-to-1 XY/ENAQT or $q \le 5$ HVA/Magnus):**
    - $N_{2q} \le 400$ (SC) / $\le 150$ (ion), $D_{2q} \le 120$ (SC) / $\le 60$ (ion), survival fidelity $F_{\text{est}} \ge 0.25$, gate-cutting $J_{\text{cut}} T \le 1.0$ ($\gamma_{\text{cut}}^2 \le 55\times$) or $r \cdot N_{\text{inter}} \le 3$, total shots $\le 5 \times 10^5$/protein (reporting **raw** AND **ZNE+M3** separately).
    - Continuous paired non-inferiority vs. ideal (`95% BCa LCL` of $\Delta\text{PR-AUC}$ and $\Delta\text{AUROC} \ge -0.035$, Top-5 drop $\le 2$ proteins on $n=19$), **Control 2A** $p < 0.05$, AND **$N \times N$ Matrix Noise Stability**: relative Frobenius error $\le 0.15$, Mantel $\rho \ge 0.85$, symmetry drift $\eta_{\text{sym}} \le 0.05$.
  - **Tier 5B (Early-FTQC / Classiq — Full-$N$, $N=170\text{–}954, q=8\text{–}13$):**
    - Explicit compiled table ($N_{2q}$, $T$/Toffoli, logical+ancilla qubits, depth, separated data-loading vs. evolution) across $N \in \{16..954\}$; shot-noisy emulation at $S \in \{10^4, 10^5\}$ preserves $\Delta\text{AUROC} \le 0.02$ & Control 2A $p < 0.05$; zero "NISQ-ready" claim if $N_{2q} > 2,000$.
- **Bounded Rollback (`G5 FAIL`):** Attempt 1 → if depth/cut collapse, rollback to `Stage 4`; if Trotter/damping error, rollback to `Stage 2`. Attempt 2 (Hard Cap) → **HARDWARE PIVOT:** report NISQ noise breakdown transparently alongside compiled Early-FTQC resource estimates and advance to `Stage 6A`.

---

### Stage 6A & 6B — Tier 2A/2B Anti-Peeking OOD Generalizability, Tier 3 Zero-Shot Eval & Gate `G6-Interp`
- **Core Falsifiable Hypothesis ($H_6$):** Fusing the Stage 3/5 verified quantum connectivity matrix with our MD-free surface/cryptic prior (`D+`, calibrated strictly on Tier 1 Dev and frozen) generalizes out-of-distribution to unseen **Tier 2A/2B** proteins, achieves statistically significant zero-shot discovery on **Tier 3** (all 4 official targets + Dual-Reporting Controls + UQ), and delivers actionable 3D medicinal-chemistry outputs (**Secondary Objective 3**).
- **Stage 6A (Tier 2A OOD Checkpoint, $n = 11$ — Max 2 Global Iterations):**
  - Freeze all parameters (commit SHA + config hash), evaluate **once** on **Tier 2A (`n=11`)** (Track A + Track B vs. `FPocket`/`P2Rank`/`PASSer`/`PocketMiner`/`SIMORGH`).
  - **Gate `G6A` Pass Criteria:** Mean `AUROC` drop vs. Tier 1 is **`≤ 0.08`** (eliminating v1.0's `(0.08, 0.10]` dead-zone!) AND outperforms static `FPocket`/`PASSer` on continuous **`PR-AUC`, `AUROC`, and `max-JI@Top-5`** ($p_{\text{Holm}} < 0.05, r_{rb} \ge 0.45$; binary `JI > 0` / `JI ≥ 0.5` reported descriptively with Wilson 95% CIs).
  - **Bounded Rollback (`G6A FAIL`):** Iter 1 → if multi-chain BIOMT failure, rollback to `Stage 0`; if OOD drop **`> 0.08`**, open **at most ONE** cleanly versioned **Iteration v2** starting at `Stage 1` on Tier 1 Dev (leaving Tier 2B **100% untouched**!). Iter 2 (Hard Cap) → freeze best candidate and proceed to one-shot `Stage 6B` reporting the exact OOD gap transparently.
- **Stage 6B (Strictly One-Shot Confirmatory Tier 2B `n=12` + Tier 3 `n=7` Zero-Shot Eval):**
  - Unlock and evaluate **Tier 2B (`n=12`)** **EXACTLY ONCE** (zero rollbacks permitted after opening; if pooling Tier 2A+2B sequentially, enforce exact O'Brien–Fleming **$\alpha_1 = 0.005166, \alpha_2 = 0.047993$**) and emit the **4-Factor Ablation Table**.
  - Run one-shot zero-shot evaluation on **Tier 3 (`n=7`)**: official `4OBE→6OIM` (dual 21/14 aa cryptic `3.672 Å`), stripped `1OPL→5MO4` (`holo_memory_caveat=True` + `2G1T` empty-apo cryptic `2.593 Å` + `1OPL` kinase-only `242–513`), `5TBY→6C1H` (Tier R3 Cα-only + coordinate-jitter UQ $\sigma\in\{1,2\}\text{ Å}$ + live-verified Tier R1 atomic `9I8P→9GZ2` `12` exact `XB2` contacts), and blind `1NKP` (`29` locked DNA `F–J` contacts, auto-geodesic + 4-proxy validation + cross-paradigm consensus & 16-pt Latin-Hypercube $\ge 75\%$ UQ).
- **Mandatory Sub-Gate `G6-Interp` (Secondary Objective 3 — Interpretability & 3D Actionability):**
  - `100%` automated pass on 3D `<target>_connectivity_overlay.cif` and `<target>_uncertainty_overlay.cif` (`[0, 100]`, zero `NaN`/`Inf`), PyMOL/ChimeraX pathway bundles, sum-to-1.0 (`± 1e-4`) Medicinal Chemist Site Cards, 100% SIFTS/UniProt alignment, and **`5/5` zero-jargon readability scorecard** on all 4 official targets. Attempt 1 fail → fix overlays/cards & retry `Stage 6B`; Attempt 2 fail → **STOP** until all 3D actionability defects are fixed.

---

## 3. Bounded Max-2-Iteration Rollback Policy & Diagnostic Decision Matrix

Every stage tracks `attempt_count ∈ {1, 2}` in gitignored `outputs/benchmarks/<paradigm>/<run_id>.json` (distilled into compact `< 250 KB` summary JSONs under `experiments/results/`). **No stage may exceed 2 attempts** (1 initial run + at most 1 rollback retry):

| Observed Failure Signature | Most Likely Scientific Root Cause | Attempt 1 Rollback Target | Attempt 2 (Hard Cap) Terminal Action |
| :--- | :--- | :---: | :--- |
| Pre-formed passes, cryptic fails (opposite-sign cancellation) | 1-body rigidity bias dominating signal | **Stage 1 / Stage 2** | Lock best classical reference (`G1`) or log negative result & pivot (`G3`) |
| Unitary CTQW (`γ=0`) loses to classical CTRW / Bond-to-Bond $M$ | Anderson localization on disordered graph (Mohseni 2008) | **Stage 2** (activate ENAQT $\gamma_i$ / $H_{\text{osc}}$) | Log formal negative result in `experiments/negative_results.md` & pivot (`G3`) |
| High AUROC but poor `PR-AUC` / `1OPL` clipped / `<5` clusters | Surface filter clipping `1OPL` or projection scale distortion | **Stage 0** (audit Step P2/P3) | Escalate harness audit (`G0`) |
| Fails `N1`–`N5` null models or $N \times N$ anti-proximity guard | Degree hub bias, distance decay, or non-causal correlation | **Stage 1 / Stage 2** | Prune operator (`G2`) or log negative result (`G3`) |
| Coarse-graining (`K=16`) fails `RBO@25%`, spectral, or QMI/DPI | Cryptic surface loop merged into rigid core block | **Stage 4** (or **Stage 1** if hinge missing) | Pivot full-$N$ to Early-FTQC $O(\log N)$; restrict $K \le 16$ to NISQ demo |
| Noisy NISQ drops `>0.035` LCL or $N \times N$ Frobenius `>0.15` | Excessive 2q depth, cut overhead ($J_{\text{cut}} T > 1$), or Trotter error | **Stage 4** (depth/cuts) / **Stage 2** (Trotter) | Report NISQ limit + compiled Early-FTQC resource estimate |
| Strong Tier 1 Dev, Tier 2A OOD drop `> 0.08` | Multi-chain BIOMT mismatch (`→ S0`) or fold shift (`→ S1` Iter v2) | **Stage 0 / Stage 1** (Iter v2, Tier 2B untouched) | Freeze best candidate & run strictly one-shot Tier 2B + Tier 3 |

---

## 4. Experiment Pre-Registration, Reproducibility & Negative-Result Governance

Every stage execution MUST emit a raw run ledger in `outputs/benchmarks/<paradigm>/<run_id>.json` and distill committed milestone summaries (`< 250 KB`) into `experiments/results/`, recording:
1. **Git commit SHA, frozen YAML config hash, and `attempt_count ∈ {1, 2}`** (`r_c, β, ε_ij, γ_i, K`, projection thresholds).
2. **Exact Tier manifest SHA-256** (Tier 1, 2A, 2B, 3) and `5` fixed seeds (`42, 137, 256, 512, 1024`; `seed=42` deterministic primary).
3. **Full denominator accounting** (`0.0` for failed/zero-pocket proteins + explicit `n_failed` and `fpocket_insufficient` counts).
4. **Signed 3-Item Hardware Realism Box**, **Automated Repository Hygiene (`make hygiene`: `0` violations)**, and permanent [negative_results.md](../../experiments/negative_results.md) retaining every falsified hypothesis (`NR-000`, `NR-001`, ...).

---

## 5. Foundation Completion & Stage 1 Kickoff (Next Actionable Step)

- **Foundation (Completed):** `src/evalpipe/` (scientific-neutral protocol + Plug-and-Play Comparison Harness `contract.py`/`runner.py`/`compare.py`/`sanity_solvers.py`), locked 4-tier manifests (`19 / 11 / 12 / 7`, `42/42` `VERIFIED_ALLOSTERIC`, `0/863` leakage), Size-Invariant Projection Layer (`k_cand <= 25%`), distance-prioritized Control 2A + `±3.0 Å` shell null, `AUROC` + `log(pi_p)` OLS co-gate, blocking 50/50 IPW non-regression, preprocessing covariate flags, `submissions/` sandbox, and automated CI hygiene.
- **Stage 1 — `NEXT`:** Execute Classical Physics & Bio-Chemical Representation Baselines strictly on locked **`tier1_dev.json` (`n = 19`: `14` preformed, `5` cryptic)** via `uv run evalpipe evaluate` & `evalpipe compare`, keeping `tier2a_checkpoint.json` (`n = 11`) and `tier2b_holdout.json` (`n = 12`) holdout-locked until Stages 6A/6B.
