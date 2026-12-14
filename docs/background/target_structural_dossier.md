# Benchmark Target Structural Dossier (RCSB PDB Ground Truth)

Quantitative structural analysis of the **Tier 3 Challenge Panel (`7` Tier 3 benchmark entries)** anchored by the official PDB entries specified in `Challenge-Statement.pdf` and their atomic-resolution paired controls, downloaded directly from the **RCSB Protein Data Bank** (`https://www.rcsb.org/pages/usage-policy`) into `data/structures/` and codified in [build_manifests.py](../../scripts/build_manifests.py) and [evaluation_protocol.md](../protocol/evaluation_protocol.md).

> **Locked `v1.1` Benchmark Context (`71` Total Targets, `0 / 1,773` Cross-Tier Leakage):** This dossier documents the **`tier3_challenge` (`7` entries)** panel alongside our **`50` primary superfamily-unique `VERIFIED_ALLOSTERIC`** targets (`tier1_dev = 25` [`14` pre / `11` cry, `5` Cryo-EM], `tier2_holdout = 25` [`15` pre / `10` cry, `6` Cryo-EM]; $N_{\text{eff}} = 50$, `max_seq_id = 0.2541`, `max_tm_score = 0.4930`) and **`14` size-matched `aux_rigid_negatives`** (`50.0%` oligomeric, med `353 aa`) inter-protein specificity controls.

---

## 1. Master Target Comparison & Qubit-Scaling Matrix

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

> **Key Architectural Implication for Quantum Circuit Design (Protocol `v3.3` Hardware Tiers):**
> - **1-to-1 residue-to-qubit mapping** requires **167 to 775+ qubits** per catalytic domain — far exceeding current NISQ hardware coherence limits without coarse-graining.
> - **Tier 5B Early-FTQC (Full-$N$ Log-Encoded Circuits):** Amplitude / log-encoding ($\lceil \log_2 N \rceil$ qubits, as in Continuous-Time Quantum Walks on an $N$-node ENM graph or Babbush-style coupled classical oscillators) fits **every single benchmark catalytic domain in just 8 to 10 qubits**, classified under **Tier 5B Early-FTQC** due to deep gate-synthesis overhead for heterogeneous protein Hamiltonians.
> - **Tier 5A NISQ ($K \le 16$ Coarse-Grained Blocks):** Compressing $N$ residues into **$K \le 16$** dynamic domains/stiff blocks enables near-term **1-to-1 NISQ spin-network / XY / zero-ancilla stochastic phase-kick or $M_{\text{eff}} \le 4$ tiered-bath ENAQT circuits** on AWS Braket and Classiq while directly addressing Secondary Objective 4.2 (Scalability via Coarse-Graining).

---

## 2. Exact Ground-Truth Pocket Contact Maps (≤ 4.5 Å Heavy-Atom Cutoff)

### 2.1 KRAS G12C (`4OBE` → `6OIM`)
- **Orthosteric Active Site (`GDP` in `6OIM`, Chain `A`, 18 residues):**
  `11, 12, 13, 14, 15, 16, 17, 18, 28, 30, 32, 116, 117, 119, 120, 145, 146, 147`
  *(P-loop 11–18, Switch-I 28–32, NKXD guanine motif 116–120, SAK motif 145–147)*
- **Cryptic Allosteric Switch-II Pocket (`MOV` = Sotorasib / AMG 510 in `6OIM`, Chain `A`, dual 21-aa full & 14-aa distal Switch-II, `3.672 Å` cryptic shift):**
  `9, 10, 11, 12, 13, 16, 34, 58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103`
  *(Covalent anchor Cys12 + Switch-II loop/α2 helix 58–72 + α3 helix 95–103; 14-aa distal non-overlapping allosteric core = `58–63, 68, 69, 72, 95, 96, 99, 100, 103`)*
- **Modeling Note (Verified):** In `4OBE` (Chain `B`, 170 aa, WT `GLY12`, Tier `R1`), strip `GDP`/`MG` so the Switch-II pocket is truly closed/cryptic (`3.672 Å` holo shift) at input.

### 2.2 BCR-ABL1 (`1OPL` → `5MO4`)
- **Orthosteric ATP-Binding Site (`NIL` = Nilotinib in `5MO4`, Chain `A`, 26 residues):**
  `267, 272, 275, 288, 289, 290, 304, 305, 308, 309, 312, 317, 318, 332, 334, 336, 337, 340, 373, 378, 380, 389, 398, 399, 400, 401`
  *(Includes gatekeeper Thr334Ile, DFG motif 398–401, hinge 336–340)*
- **Distal Myristoyl Allosteric Pocket (`AY7` = Asciminib / ABL001 in `5MO4`, Chain `A`, 20 residues, preformed `0.585 Å`, Isoform IB `+19 AA`):**
  `351, 356, 359, 360, 363, 448, 451, 452, 453, 454, 456, 481, 482, 483, 484, 487, 512, 521, 525, 529`
  *(C-lobe helices αE, αF, αH, αI — zero residue overlap with the ATP site, making BCR-ABL1 the purest long-range distal allostery test!)*
- **Modeling Note (Verified):** `1OPL` (Chain `A`, 451 aa, Tier `R1`) is the autoinhibited SH3–SH2–Kinase assembly containing endogenous myristate (`MYR`) and ATP inhibitor (`P16`). Strip `MYR`/`P16` per Challenge Scope and flag **`holo_memory_caveat=True`** (kinked αI-helix at `108.52°` retains myristate-bound memory). To eliminate holo-memory confounding, Tier 3 pairs `1OPL` with the truly myristoyl-empty human `P00519` apo control **`2G1T`** (`1.80 Å` X-ray, Tier `R1`, extended αI-helix `25.62°`, cryptic `2.593 Å` shift) plus a **`1OPL` kinase-only (`242–513`)** ablation.

### 2.3 Cardiac Myosin (`5TBY` → `6C1H`, Paired with Atomic `9I8P` → `9GZ2`) — Resolution Guardrails
- **`5TBY` (Legacy EM Input — Tier `R3` Cα-Only):** 20.0 Å EM-fitted homology model of human β-cardiac heavy meromyosin interacting-heads motif (IHM), containing two heavy-chain motor+lever heads (`A, B`, 954 Cα each) plus light chains (`C–F`). Modeling the single catalytic motor domain (**`Chain A`, residues `1–780`, `775 aa`**) keeps scope within the catalytic domain. Because 20.0 Å EM lacks atomic side-chain fidelity, `evalpipe` enforces a strict **Tier `R3` Cα-only** policy: `w = exp(-beta*eps)` with `eps_bb = -1.5, eps_nc = +d/3.8`, **`heavy_atom_edge_count = 0`**, **`b_factor_valid = False`**, and **`z_b = 0.0`**.
- **`6C1H` (Legacy Validation Entry — Tier `R2`):** 3.90 Å Cryo-EM structure of actin-bound Myosin-Ib (`Chain P`, 729 aa, `b_factor_valid = False`) + Calmodulin + 5 Actin subunits, containing `ADP`/`MG` on actin but **no bound Mavacamten ligand**.
- **Paired Atomic Human Controls (Verified, Live RCSB HTTP 200):** To provide atomic-resolution ground truth for human β-cardiac myosin (`P12883`), Tier 3 pairs `5TBY`/`6C1H` with **Tier `R1`** atomic apo **`9I8P`** (`2.601 Å` X-ray, preformed `1.812 Å`) → **`9GZ2`** (`2.90 Å` Cryo-EM, `b_factor_valid = False`, **`12` exact `XB2` Mavacamten contacts**); **`31GZ`** (`3.10 Å` Cryo-EM) is also live RCSB HTTP 200 verified.

### 2.4 c-Myc / Max (`1NKP`) — Blind Discovery Target
- **Structure:** 1.80 Å X-ray crystal structure (**Tier `R1`**) of two copies of the Myc (`A, D`, 88 aa) / Max (`B, E`, 83 aa) bHLH-LZ heterodimer bound to E-box DNA (`F–J`), with SIFTS mapping `A:897–984 → P01106` and `B:202–284 → P61244`.
- **Modeling Strategy (Locked):** Use one heterodimer (`Chain A + Chain B`, **171 aa**, 8 log-qubits) with DNA `F–J` stripped. The locked pre-strip orthosteric seed consists of the **`29` DNA-contacting residues (`≤ 4.5 Å`)** in the basic-region DNA-binding helices, evaluated with **auto-geodesic clustering** to map distal allosteric control hotspots along the HLH–leucine-zipper dimerization interface.

---

## 3. Primary-Chain Cα Elastic Network Contact Graph Statistics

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

*(All 7 primary chains form a single connected component even at an 8 Å Cα cutoff, with sparse average degree ~6.4–9.7 at 8 Å — ideal sparsity $d = O(10)$ for Hamiltonian simulation, CTQW Trotterization, and Babbush-style sparse-access quantum circuits!)*

---

## 4. RCSB PDB Query Provenance
Metadata for the initial 7 challenge PDB entries (`4OBE`, `6OIM`, `1OPL`, `5MO4`, `5TBY`, `6C1H`, `1NKP`) was fetched via the RCSB Data API GraphQL `entries` endpoint into [pdb_metadata.json](../../data/structures/pdb_metadata.json) and decompressed mmCIF coordinates into `data/structures/`. Paired atomic controls (**`2G1T`**, **`9I8P`**, **`9GZ2`**, and **`31GZ`**) were live RCSB HTTP 200 verified and integrated into the locked manifest pipeline ([build_manifests.py](../../scripts/build_manifests.py)).
