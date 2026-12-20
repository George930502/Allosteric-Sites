# Global Quantum + AI Challenge 2026 — Challenge Background & Specification

- **Source Document:** `Challenge-Statement.pdf` (Cleveland Clinic Enterprise Challenge Statement, released by Quantum Insider)
- **Challenge Title:** *Unlocking undruggable targets: quantum simulation of allosteric signal propagation*

---

## 1. Executive Summary & Industrial Context

- **The Problem ("Undruggable" Proteome):** Over **85%** of disease-causing proteins are currently considered undruggable because their active sites are flat, featureless, solvent-exposed, or sit at Protein-Protein Interfaces (PPIs), making classical small-molecule docking ineffective.
- **Therapeutic Strategy (Allostery):** Identify hidden distal regulatory ("cryptic" / allosteric) pockets on the protein surface that, when bound by a small molecule, transmit a mechanical/conformational/dynamic signal across the protein structure to modulate or shut down the active site from a distance.
- **Pharmaceutical R&D Bottleneck:** Addresses **Eroom's Law** (inflation-adjusted drug development cost doubling roughly every 9 years since the 1950s, driven heavily by clinical trial attrition from poor target validation; Scannell et al. 2012). High-throughput screening (HTS) of millions of compounds is prohibitively expensive if performed blindly.
- **Operational Workflow Role:** Insert a quantum-enabled **"allosteric scanner"** directly upstream of classical screening. Given static PDB structures of historically "failed" targets, it outputs a **dynamic probability map of cryptic/allosteric binding sites**, guiding medicinal chemists to mechanistically validated surface regions before library design or physical screening.
- **Why Classical Methods Struggle:** Detecting hidden allosteric channels classically requires months of Molecular Dynamics (MD) simulations to sample rare signal-transmitting fluctuations; faster classical approximations are often too linear to capture complex, non-linear signal propagation.
- **Quantum Hypothesis:** Quantum computers naturally simulate **non-local correlations and interference effects**, analogous to biological signal propagation through a complex protein network. Participants must hypothesize and demonstrate that quantum information propagation can identify allosteric pathways more accurately or efficiently than classical diffusive models.

---

## 2. Challenge Objectives

### 2.1 Primary Objective
- **Maximize predictive accuracy** of a quantum algorithm in identifying experimentally validated allosteric sites from static unbound (apo) protein structures.
- Build a quantum circuit simulating signal propagation through the protein structure and output a residue ranking based on dynamic connectivity (typically to an active site).
- **Success Criterion:** Statistically significantly higher scores assigned to known distal regulatory residues compared to random background residues and non-functional surface pockets.
- Participants are free to hypothesize and define the specific **quantum metric** serving as proxy for biological signal propagation.

### 2.2 Secondary Objectives
1. **Noise Resilience:** Stability of the signal propagation metric despite NISQ gate errors and limited coherence times.
2. **Scalability via Coarse-Graining:** Since relevant proteins exceed 1-to-1 residue-to-qubit capacity on current quantum devices, demonstrate a **coarse-graining** method and prove that compression retains the essential topological signal.
3. **Interpretability & 3D Actionability:** Lower the barrier for medicinal chemists without quantum training — prioritize **3D visualization** of quantum connectivity maps and clear physical/biological logic linking the quantum metric to allostery.
4. **Classical Analog Benchmarking:** Analyze and compare performance against relevant classical analogs (e.g., ENM/GNM/ANM, diffusive/Markov models, network centrality).

---

## 3. Problem Definition & Required Deliverables

- **Inputs:** Structural data (unbound / apo static structures) for benchmark proteins from the **RCSB Protein Data Bank (PDB)**.
- **Required Outputs:**
  1. **Connectivity Matrix ($N \times N$):** Entry $(i, j)$ represents calculated quantum connectivity strength between residue $i$ and residue $j$.
  2. **Hit List:** Ranked list of the **top 5 predicted allosteric sites** (residue indices) for each target protein.
  3. **Methodological Report:** Explanation of the chosen quantum metric and why it serves as a proxy for biological signal transmission.

---

## 4. Constraints, Infrastructure, Scope & Assumptions

### Constraints
1. **Hardware Path:** Gate-based quantum, quantum-inspired, or hybrid approaches are permitted, provided the proposal demonstrates a **credible path to execution on near-term or fault-tolerant quantum hardware**.
2. **Circuit Depth:** Must demonstrate awareness of coherence-time limitations; deep, unoptimized circuits that cannot run on near-term hardware are penalized.
3. **No Classical MD Inputs:** Solutions **cannot rely on classical MD trajectories as inputs**. Dynamics must be predicted *ab initio* from static topology.
4. **Compute Infrastructure:** Free participant access to **AWS Braket** and **Classiq**; open-source frameworks such as **Qiskit** are encouraged for reproducibility.

### Scope & Assumptions
- **Included:** Catalytic domains of the proteins.
- **Excluded:** Solvents (water molecules), co-factors, and complex post-translational modifications (unless modeled as simple nodes).
- **Core Modeling Assumption:** **Elastic Network Hypothesis** — the topology of the residue contact network is the primary driver of signal propagation, abstracting away specific atomic force fields.

---

## 5. Benchmark Targets (Minimum Submission Set + Generalizability)

Participants must take the **unbound (apo)** PDB structure as input and **blind-predict** the location of the allosteric pocket known to exist in the **drug-bound (holo)** validation structure.

| Target (Disease Area) | Protein Class | Challenge Objective | Input (Apo PDB) | Validation (Holo PDB) | Key References |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **KRAS G12C** (Oncology) | GTPase | Identify the cryptic **"Switch-II"** pocket locked by Sotorasib (AMG 510) | `4OBE` | `6OIM` | [18, 19] |
| **BCR-ABL1** (Oncology) | Tyrosine Kinase | Identify the distal **"Myristoyl"** pocket used by Asciminib (ABL001) to bypass resistance | `1OPL` | `5MO4` | [20, 21] |
| **Cardiac Myosin** (Cardiology) | Motor Protein | Identify the mechanical site where Mavacamten stabilizes the **"super-relaxed state"** | `5TBY` | `6C1H` | [22, 23] |
| **c-Myc** (Oncology) | Disordered Transcription Factor | Blind discovery on **cMyc/Max heterodimer** (dysregulated in >50% of cancers; no FDA-approved allosteric inhibitors). Evaluated by consensus across winning teams & theoretical docking viability. | `1NKP` | *(Blind / Consensus + Docking)* | [24] |

- **Additional Generalizability Targets (Highly Encouraged):** Select additional validated allosteric proteins from the **Allosteric Database (ASD)** [25] to demonstrate generalizability and scalability.

> **Locked `v1.3` Benchmark Alignment:** Beyond the 4 minimum Challenge targets above, our evaluation suite (`v0.8.0` / `evalpipe 0.6.0` / Protocol `v3.5`, [evaluation_protocol.md](../protocol/evaluation_protocol.md)) expands to **`89` SHA-256 locked targets across 5 manifests** (`27` `tier1_dev`, `26` sealed `tier2_holdout`, `7` `tier3_challenge` adding atomic/empty-apo paired controls, `11` resolution- & size-matched `aux_rigid_negatives`, and `18` `aux_kinase_allostery`, with `0 / 1,733` cross-tier homology violations and `0 / 731` within-tier redundancy violations), benchmarked symmetrically across **5 MECE paradigms** (`classical`, `traditional_ml`, `deep_learning`, `hybrid`, and `quantum`; live leaderboards in [experiments/README.md](../../experiments/README.md) and [experiments/benchmarks/quantum.md](../../experiments/benchmarks/quantum.md)). Full target inventories, curation gates, and SHA-256 digests live in [benchmark_target_catalog.md](benchmark_target_catalog.md), [benchmark_design_sop.md](../protocol/benchmark_design_sop.md), and [data/DATA_MANIFEST.md](../../data/DATA_MANIFEST.md).

---

## 6. Seed References from `Challenge-Statement.pdf` (25 Papers)

| # | Authors (Year) | Title | Venue | DOI | Domain |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | Zheng W (2023) | Predicting allosteric sites using fast conformational sampling as guided by coarse-grained normal modes | J Chem Phys 158:124127 | `10.1063/5.0141630` | Allostery / ENM |
| 2 | Koseki J et al. (2025) | CrypToth: Cryptic Pocket Detection through Mixed-Solvent Molecular Dynamics Simulations-Based Topological Data Analysis | J Chem Inf Model 65:5567–5575 | `10.1021/acs.jcim.4c02111` | Allostery / Cryptic |
| 3 | Nussinov R, Tsai C-J (2013) | Allostery in disease and in drug discovery | Cell 153:293–305 | `10.1016/j.cell.2013.03.034` | Allostery |
| 4 | Motlagh HN et al. (2014) | The ensemble nature of allostery | Nature 508:331–339 | `10.1038/nature13001` | Allostery |
| 5 | Changeux J-P, Edelstein SJ (2005) | Allosteric Mechanisms of Signal Transduction | Science 308:1424–1428 | `10.1126/science.1108595` | Allostery |
| 6 | Tsai C-J, Nussinov R (2014) | A unified view of "how allostery works." | PLoS Comput Biol 10:e1003394 | `10.1371/journal.pcbi.1003394` | Allostery |
| 7 | Stock G, Hamm P (2018) | A non-equilibrium approach to allosteric communication | Philos Trans R Soc Lond B 373 | `10.1098/rstb.2017.0187` | Allostery |
| 8 | Chennubhotla C, Bahar I (2007) | Signal propagation in proteins and relation to equilibrium fluctuations | PLoS Comput Biol 3:1716–1726 | `10.1371/journal.pcbi.0030172` | ENM / Markov |
| 9 | Gunasekaran K, Ma B, Nussinov R (2004) | Is allostery an intrinsic property of all dynamic proteins? | Proteins 57:433–443 | `10.1002/prot.20232` | Allostery |
| 10 | Mitarai K, Fujii K (2021) | Overhead for simulating a non-local channel with local channels by quasiprobability sampling | Quantum 5:388 | `10.22331/q-2021-01-28-388` | Quantum Circuits |
| 11 | Oh EK, Krogmeier TJ, Schlimgen AW, Head-Marsden K (2024) | Singular Value Decomposition Quantum Algorithm for Quantum Biology | ACS Phys Chem Au 4:393–399 | `10.1021/acsphyschemau.4c00018` | Open Quantum |
| 12 | Scannell JW et al. (2012) | Diagnosing the decline in pharmaceutical R&D efficiency | Nat Rev Drug Discov 11:191–200 | `10.1038/nrd3681` | R&D Context |
| 13 | wwPDB consortium / Burley SK et al. (2019) | Protein Data Bank: the single global archive for 3D macromolecular structure data | Nucleic Acids Res 47:D520–D528 | `10.1093/nar/gky949` | Structural Data |
| 14 | Lu S, Li S, Zhang J (2014) | Harnessing allostery: a novel approach to drug discovery | Med Res Rev 34:1242–1285 | `10.1002/med.21317` | Allostery |
| 15 | Das A, Gur M, Cheng MH, Jo S, Bahar I, Roux B (2014) | Exploring the conformational transitions of biomolecular systems using a simple two-state anisotropic network model | PLoS Comput Biol 10:e1003521 | `10.1371/journal.pcbi.1003521` | ENM |
| 16 | Erman B (2006) | The gaussian network model: precise prediction of residue fluctuations and application to binding problems | Biophys J 91:3589–3599 | `10.1529/biophysj.106.090803` | ENM |
| 17 | Javadi-Abhari A et al. (2024) | Quantum computing with Qiskit | arXiv [quant-ph] | `10.48550/arXiv.2405.08810` | Quantum SDK |
| 18 | Ostrem JM et al. (2013) | K-Ras(G12C) inhibitors allosterically control GTP affinity and effector interactions | Nature 503:548–551 | `10.1038/nature12796` | Target: KRAS |
| 19 | Canon J et al. (2019) | The clinical KRAS(G12C) inhibitor AMG 510 drives anti-tumour immunity | Nature 575:217–223 | `10.1038/s41586-019-1694-1` | Target: KRAS |
| 20 | Wylie AA et al. (2017) | The allosteric inhibitor ABL001 enables dual targeting of BCR–ABL1 | Nature 543:733–737 | `10.1038/nature21702` | Target: BCR-ABL1 |
| 21 | Schoepfer J et al. (2018) | Discovery of Asciminib (ABL001), an Allosteric Inhibitor of the Tyrosine Kinase Activity of BCR-ABL1 | J Med Chem 61:8120–8135 | `10.1021/acs.jmedchem.8b01040` | Target: BCR-ABL1 |
| 22 | Green EM et al. (2016) | A small-molecule inhibitor of sarcomere contractility suppresses hypertrophic cardiomyopathy in mice | Science 351:617–621 | `10.1126/science.aad3456` | Target: Myosin |
| 23 | Anderson RL et al. (2018) | Deciphering the super relaxed state of human β-cardiac myosin and the mode of action of mavacamten from myosin molecules to muscle fibers | PNAS 115:E8143–E8152 | `10.1073/pnas.1809540115` | Target: Myosin |
| 24 | Dang CV, Reddy EP, Shokat KM, Soucek L (2017) | Drugging the "undruggable" cancer targets | Nat Rev Cancer 17:502–508 | `10.1038/nrc.2017.36` | Target: c-Myc |
| 25 | Shen Q et al. (2016) | ASD v3.0: unraveling allosteric regulation with structural mechanisms and biological networks | Nucleic Acids Res 44:D527–D535 | `10.1093/nar/gkv902` | Benchmark DB |

*(Full BibTeX records for all 25 seed references and the broader literature corpus are maintained in [references.bib](../references.bib).)*
