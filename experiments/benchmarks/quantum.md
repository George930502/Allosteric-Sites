# Pure Quantum Baselines (5th Formal Paradigm) — Benchmark Report (`evalpipe Protocol v3.5`, `v1.3`)

> **Status:** `V1.3_LOCKED` (`HARNESS_VERSION = 0.6.0` | `Protocol v3.5` | schema `v4.0.0` | `1 / 1` Active Pure Quantum Baseline `27/27 ok` & `SE(3) + Permutation` Invariant on Both Scores and `connectivity_matrix` | `uses_external_ml = False` | `m_global = 42`)  
> **Scope & Artifacts:** **1 peer-reviewed Tier-1 Pure Quantum baseline** (`ctqw_rin_mohtashim`, Mohtashim, Sajjan & Kais 2026, *J. Am. Chem. Soc.* `148(27):29206–29219`, DOI `10.1021/jacs.6c08053`, `arXiv:2604.17486`, MIT `IshmamShah/CTQW_RIN`) implemented in [src/allostery/quantum/quantum_walks.py](../../src/allostery/quantum/quantum_walks.py) (`tests/allostery/test_quantum_quantum_walks.py`) and evaluated on locked `v1.3` `tier1_dev` (`n = 27`: `17` preformed, `10` cryptic [`37.0%`]; `eval_mode = full`, `beta = 0.5`, `seed = 42`, `0` holdout access), `aux_rigid_negatives` (`n = 11`), and `aux_kinase_allostery` (`n = 18`) via [scripts/run_benchmarks.py](../../scripts/run_benchmarks.py). Results: [summary](../results/quantum_tier1_summary.json) · [comparisons](../results/quantum_tier1_comparisons.json) · [ablations](../results/quantum_tier1_ablations.json) · [specificity](../results/quantum_aux_rigid_specificity.json) · [aux kinase](../results/quantum_aux_kinase_summary.json) · [cross-paradigm hub](../README.md) · [Stage-2 roadmap](../research/quantum_solution_roadmap.md) · [protocol](../../docs/protocol/evaluation_protocol.md) · [negative results](../negative_results.md).

---

## Executive Summary

1. **Global Literature Boundary (`1` Tier-1 Pure Quantum, `0 / 70` Tier-1 Quantum-Hybrid):** An exhaustive multi-database full-text survey (`126` full-text papers audited end-to-end across OpenAlex, arXiv, Europe PMC, PubMed, and bioRxiv through December 2026: `56` Pure Quantum + `70` Quantum-Hybrid, plus `40` live repositories) confirmed that **Mohtashim, Sajjan & Kais (2026, *JACS*)** is the **sole peer-reviewed, open-source, static-apo, zero-MD, continuous-scoring Tier-1 Pure Quantum baseline** globally, while **`0 / 70`** Quantum-Hybrid (`H-*Q`) papers ship official reproducible pretrained checkpoints (`0 / 20` live author GitHub repos contain pretrained site-prediction weights; `H-MDQ = 0` and `H-CMDQ = 0` are confirmed empty white space). Purely classical CPU quantum-inspired algorithms (`qdgp_saarinen`, `VQIL`, `RinQ` [disqualified: `dimod` SA-only + asymmetric-$Q$ bug]) are strictly excluded from `quantum` (`qdgp_saarinen` lives in [classical_physics.md](classical_physics.md)).
2. **`tier1_dev` (`n = 27`) Baseline Floor (`PR-AUC = 0.0606`, `AUROC = 0.5165`):** Unseeded global CTQW centrality **`ctqw_rin_mohtashim`** completes **`27 / 27` (`100.0%`)** targets in median `0.33 s` (`1.04 s` mean) with exact `0.00e+00` SE(3)+permutation drift on **both** `residue_scores` AND the Eq. (30) $N \times N$ time-averaged transition matrix $T^{(Q)}_{ij}$ (`27/27` Axis-1 PASS, `24/27` Axis-2 centered-PR PASS [`median = 7.8571`]). Because it is **unseeded** (`uses_orthosteric_seed = False`) and evolves purely unitarily on a high-clustering 3D Cα RIN ($w_{ij} = 1/d_{ij}^2$, $d_{ij} < 8.0\text{ Å}$), it sits just above `random_noise` (`0.0546`) with **`PR-AUC = 0.0606`** (Preformed `0.0519`, Cryptic `0.0753`, `max-JI@5 = 0.0615`, `Top-5 = 0.0%`, `DCA = 3.7%`, `DCC = 18.5%`, Control 2A patch $z = +0.1105$ [`0/27` $p < 0.05$], res $z = +0.4181$ [`8/27`]) and trails Track B leaders `pykvfinder` (`Δ = -0.0866`), `fpocket_volume` (`Δ = -0.0601`), and `p2rank` (`Δ = -0.0665`).
3. **`2.05×` Lift on Compact Single-Domain Kinases (`aux_kinase_allostery`, `n = 18`: `PR-AUC = 0.1245`):** Consistent with Mohtashim et al. (2026)'s Protein Kinase A showcase, `ctqw_rin_mohtashim` doubles its performance on `aux_kinase_allostery` (`n = 18`, median `297.5 aa`), reaching **`PR-AUC = 0.1245`**, **`AUROC = 0.5993`**, **`max-JI@5 = 0.1414`**, **`Top-5 = 22.2%`**, and **`DCC <= 10 Å = 44.4%`** (peaking at `KIN_MAP2K7` `PR-AUC = 0.3910, AUROC = 0.8434` and `KIN_CHK1` `0.2922, AUROC = 0.8675`)—outperforming `fpocket_volume` (`0.1174`), `fpocket` (`0.1223`), `bindembed21` (`0.1077`), `pesto` (`0.1044`), and `pocketminer` (`0.0960`) on the kinase panel.
4. **Exact `R1/R2/R3` Cα Invariance, Specificity (`n = 11`) & Elementary-Gate `5B_Early_FTQC` Verification:** As a native Cα-only propagator (`r3_policy = "native_ca"`), `ctqw_rin_mohtashim` is **bit-for-bit invariant across `R1`, `R2`, and `R3`** (`0.0606 -> 0.0606`, `Δ = +0.0000`, `27/27 ok`). On `aux_rigid_negatives` (`n = 11`), it records `Z_spatial = 0.4343` (`Size-Resid Z = 0.4680`, `FAR = 81.8%`) and `Size-Resid H*_ann = 0.5960` (`FAR_ann = 45.5%`). Live Qiskit `2.6.3` + Aer `0.18.4` statevector tests (`tests/allostery/test_quantum_quantum_walks.py`, `15/15 PASSED`) verify strictly native superconducting **`{rz, sx, x, cx}`** circuits (`opaque_multi_qubit_unitary = False`) match exact unitary evolution $e^{-i A_p t}|\psi_0\rangle$ to `<= 1e-6` for all $K \le 16$ (including 4-qubit oxytocin $n = 9$). Cross-Platform Parity passes strictly (`max|diff| = 2.47e-15`); see the authoritative parity table in [experiments/README.md](../README.md#cross-platform-numerical-parity-gate-local-macos-arm64-vs-remote-linux-x86_64).

### Upstream Forensic Audit (Wrapper Alignment Fixes, Provenance Disclosures & Anti-Quantum-Theater Contract)

- **Wrapper Alignment Fixes in [quantum_walks.py](../../src/allostery/quantum/quantum_walks.py):** (1) Replaced upstream `build_rin_from_pdb()` bare-integer `resseq` keys and intra-chain-only edges with biological-order canonical `(chain_id, auth_seq_id, ins_code, key)` full-assembly indexing (fixing silent chain collisions across `59.3%` oligomeric `tier1_dev` targets and eliminating lexicographic-ordering CX inflation); (2) implemented exact Eq. (17) degenerate-eigenspace orthogonal projector pinching $\bar{P}(i) = \sum_\alpha |\langle i|\Pi_\alpha|\psi_0\rangle|^2$ and Eq. (30) transition matrix $T^{(Q)}_{ij} = \sum_\alpha (\Pi_\alpha)_{ij}^2$ (guaranteeing basis-independent `0.00e+00` permutation invariance even under exact spectral degeneracies); (3) replaced upstream's unscalable dense `qml.QubitUnitary` ($O(4^q)$ CNOT trap) with exact Shukla–Vedula (2024) binary-prefix state preparation (`<= 3q` CX, zero ancillas) + 2nd-order Suzuki–Trotter Pauli synthesis compiled strictly into native superconducting `{rz, sx, x, cx}` (`K <= 16` live Qiskit/Aer circuit equivalence) and explicit sparse 2-level Givens-edge elementary-gate resource accounting (`{rz, sx, x, cx}`).
- **Hygiene & Upstream Behavior Disclosures:** 100% static-apo, zero-MD, zero-ML, `27/27` zero-leakage; upstream `CTWQ_real_device.ipynb` contained a leaked plaintext IBM token, so zero upstream notebook cells were copied. Five non-cheating upstream paper-vs-code discrepancies (`L=40` text vs `L=60` code, diagonal-only spectral loop, $T = 20\pi$ vs convergence times $t^* \in [266, 3010]$, undisclosed intra-chain graph, and sorted-list correlation cell) remain documented verbatim.

---

## 1. Baseline Catalog, Hardware Tier & Elementary-Gate Resource Accounting

| Solver | Method (Author, Year) | Venue & Verified DOI | Execution Mode | Hardware Tier | `R3` Policy | SE(3) Canon (`Raw Drift`) | Opaque `>2q` Unitary? |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `ctqw_rin_mohtashim` | **CTQW-RIN** (Mohtashim, Sajjan & Kais, 2026) | *J. Am. Chem. Soc.* `148(27):29206–29219` — `10.1021/jacs.6c08053` (`PMID:42361045`, `arXiv:2604.17486`) | `subspace_reference_sim` | `5B_Early_FTQC` | `native_ca` | False (0.0000) | `False` (`{rz, sx, x, cx}`) |

### Protocol `v3.5` 3-Item Hardware Realism & Elementary-Gate Resource Box (`trotter_steps = 10`)

Per Protocol `v3.5` (`contract.py`), `ctqw_rin_mohtashim` reports separated **data-loading** (Shukla–Vedula prefix state prep + sparse QROM edge-loading floor $2|E|q$, reflecting the $\Omega(N)$ non-periodic globular-protein QROM barrier of Liu et al. 2024) versus **evolution** (sparse 2-level Givens-edge Trotter layers) elementary 2-qubit gate counts across every evaluated target (`opaque_multi_qubit_unitary = False`):

| Benchmark Panel | $N$ Range (`aa`) | Log-Qubits $q = \lceil\log_2 N\rceil$ | RIN Edges $\lvert E \rvert$ (`min / med / max`) | `data_loading_2q_gates` (`min / med / max`) | `evolution_2q_gates` (`min / med / max`) | Total `n_2q_gates` (`min / med / max`) | `depth_2q` (`min / med / max`) | Live Qiskit/Aer `K<=16` Parity |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`tier1_dev` (`n = 27`)** | `156–2,108` | `8–12` (med `10`) | `764 / 3,201 / 11,202` | `12,233 / 64,039 / 268,863` | `410,280 / 2,241,540 / 9,686,500` | `422,513 / 2,305,579 / 9,955,363` | `413,345 / 2,254,363 / 9,731,323` | `15/15 PASS (<= 1e-6)` |
| **`aux_kinase_allostery` (`n = 18`)** | `250–438` | `8–9` (med `9`) | `1,164 / 1,388.5 / 2,050` | `18,624 / 25,003.5 / 36,915` | `621,300 / 855,700 / 1,264,160` | `639,924 / 880,703.5 / 1,301,075` | `625,956 / 861,958.5 / 1,273,400` | `15/15 PASS (<= 1e-6)` |
| **Metadata Ref. (`N = 700`, `n_1q = 3,124,954`)** | `700` | `10` | `2,790` | `55,815` | `1,910,040` | `1,965,855` | `1,921,215` | `5B_Early_FTQC` |

---

## 2. Locked `v1.3` `tier1_dev` Leaderboard (`n = 27`, `beta = 0.5`, `--mode full`)

Verbatim from [quantum_tier1_summary.json](../results/quantum_tier1_summary.json) (fixed-denominator `n = 27`, Oracle `max-JI = 0.8448`, `uses_external_ml = False` [`27/27` Zero-Leakage & Strict-L0 clean]).

| Rank | Solver | Track | Seeded? | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | Inv. Drift (`Cmat`) | Med / Mean RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `ctqw_rin_mohtashim` | B | No | 27/27 | 0.0606 | 0.5165 | 0.0615 | 0.0% (0.0%) | 3.7% | 18.5% | 0.0519 | 0.0753 | +0.1105 (0/27) / +0.4181 | `0.00e+00` (`0.00e+00`) | 0.33s / 1.04s |

---

## 3. Pre-Registered Native `evalpipe compare` Paired Tests (`m_paradigm = 1`, `m_global = 42`)

Verbatim from [quantum_tier1_comparisons.json](../results/quantum_tier1_comparisons.json) (Protocol `v3.5` one-sided superiority Holm; zero-ML `27/27` Full = `L2/L3` = `Strict-L0`).

| Comparison Baseline | Base `PR-AUC` | Cand `PR-AUC` | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=1)` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | Bay `P(C>B)` / `P(B>C)` | `P(rank=1)` | Verdict |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Track B Classical #1 (`pykvfinder`) | 0.1472 | 0.0606 | -0.0866 | 1.0000 | 1.0000 | 1.0000 | -0.7619 | `[-0.1580, -0.0467]` | -0.1874 | -0.0939 | 0.0000 / 0.8772 | 0.0000 | `NOT_SUPERIOR` |
| Track B Voronoi Ref (`fpocket_volume`) | 0.1207 | 0.0606 | -0.0601 | 1.0000 | 1.0000 | 1.0000 | -0.3810 | `[-0.1234, -0.0179]` | -0.1151 | -0.0587 | 0.0030 / 0.6502 | 0.0045 | `NOT_SUPERIOR` |
| Traditional ML Ref (`p2rank`) | 0.1271 | 0.0606 | -0.0665 | 1.0000 | 1.0000 | 1.0000 | -0.6402 | `[-0.1116, -0.0326]` | -0.1641 | -0.0704 | 0.0000 / 0.9303 | 0.0000 | `NOT_SUPERIOR` |

---

## 4. Synthetic `R1 -> R2` Cβ & `R1 -> R3` Cα Ablations (`n = 27`) and `aux_rigid_negatives` Specificity (`n = 11`)

Verbatim from [quantum_tier1_ablations.json](../results/quantum_tier1_ablations.json) (`R1 -> R2` / `R1 -> R3`) and [quantum_aux_rigid_specificity.json](../results/quantum_aux_rigid_specificity.json) (`aux_rigid_negatives` specificity).

| Solver | `R3` Policy | `R1->R2` (`ok/27`: PR / `ΔPR`) | `R1->R3` (`ok/27`: PR / `ΔPR`) | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded Pseudo-Seed |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `ctqw_rin_mohtashim` | `native_ca` | 27/27: 0.0606 (+0.0000) | 27/27: 0.0606 (+0.0000) | 0.4343 | **0.4680** | 0.4714 | **0.5960** | 81.8% (9/11) | 45.5% (5/11) | — |

---

## 5. Auxiliary Kinome Generalizability Panel (`aux_kinase_allostery`, `n = 18`)

Verbatim from [quantum_aux_kinase_summary.json](../results/quantum_aux_kinase_summary.json).

| Rank | Solver | Track | `ok/18` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` | `DCA<=4A` | `DCC<=10A` | Pre (`n=15`) | Cry (`n=3`) | `C2A Patch z` (`p<0.05`) | Inv. Drift | Med RT |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `ctqw_rin_mohtashim` | B | 18/18 | 0.1245 | 0.5993 | 0.1414 | 22.2% | 16.7% | 44.4% | 0.1180 | 0.1570 | +0.4411 (0/18) | `0.00e+00` | 0.07s |

---

## 6. Mechanistic Takeaways & Next-Generation Quantum Design Mandates

The certified floor of `ctqw_rin_mohtashim` (`0.0606` on `tier1_dev`, `0.1245` on `aux_kinase_allostery`) paired with classical quantum-inspired `qdgp_saarinen` (`0.0337` on `tier1_dev`) empirically confirms three theoretical walls documented in [quantum_solution_roadmap.md](../research/quantum_solution_roadmap.md):
1. **Unseeded Uniform Walks Track Global Structural Hubs, Not Distal Allosteric Sites (`H1` / `H5`):** Without orthosteric conditioning ($|\psi_0\rangle = |\psi_{\text{ortho}}\rangle$), CTQW centrality prioritizes compact geometric cores (matching classical eigenvector centrality at $\bar{\tau} = 0.967$; Wang et al. 2022), which partially overlaps buried hinge/back pockets in compact single-domain kinases (`0.1245`) but diffuses away on large multi-chain oligomers (`0.0606`).
2. **Unitary Localization on Dense 3D Protein Graphs Demands Open-System ENAQT (`H2`):** High steric clustering ($C \in [0.3, 0.7]$) traps purely unitary walks (`Böttcher & Porter 2025`), motivating site-dependent open-system dephasing (**`Candidate B+` `Q-ENAQT-Thermo`**, Lawrence, Wang & Segal 2026) and orthosteric-seeded physicochemical incidence Hamiltonians (**`Candidate A+`/`E`**).
3. **Coarse-Grained `5A_NISQ` ($K \le 16$) & Zero-MD Hybrid Coupling (`H3` / `H4` / `H6`):** Full-$N$ log-encoded walks require `4.23e5–9.96e6` elementary 2q gates (`5B_Early_FTQC`); Schur/Kron domain coarsening (`Candidate C+`, $K \le 16$) and zero-MD surface/cryptic priors (`Candidate D+`/`F`) provide the rigorous path to fill the verified `0/70` Quantum-Hybrid (`H-MDQ`/`H-CMDQ`) white space.
