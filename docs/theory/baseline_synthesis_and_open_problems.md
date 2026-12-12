# Baseline Synthesis, Physical & ML Bottlenecks, Open Problems, and Stage 2 Solution Design

> **Scope & Provenance:** End-to-end scientific synthesis of the **48-baseline, 4-paradigm `v1.0` benchmark** evaluated under `evalpipe Protocol v3.2` (`HARNESS_VERSION = 0.3.0`, `beta = 0.5`, `timeout_sec = 900.0`) strictly on `v1.0` `tier1_dev` (`n = 25`, $N_{\text{eff}} = 25$: `18` preformed, `7` cryptic, `5` Cryo-EM `R1/R2`, `20` synthetic drug-like, `5` endogenous metabolites; SHA-256 `82b02316...`) and `aux_rigid_negatives` (`n = 14`). Strictly zero access to `tier2_holdout.json` or `tier3_challenge.json`.  
> **Living Paradigm Reports:** [Classical Physics](../../experiments/benchmarks/classical_physics.md) · [Traditional ML](../../experiments/benchmarks/traditional_ml.md) · [Deep Learning](../../experiments/benchmarks/deep_learning.md) · [Cross-Paradigm Reference](../../experiments/benchmarks/cross_paradigm_reference.md) · [Negative-Results Ledger](../../experiments/negative_results.md) (`NR-000`–`NR-005`).  
> **Canonical Bibliography:** [docs/references.bib](../references.bib).

---

## 1. Strict 4-Paradigm Taxonomy & Methodological Coverage (`v1.0`)

Following the Wave 1 multi-agent adversarial audit (`NR-005`), all baselines are partitioned into **three pure paradigms** plus one **quarantined cross-paradigm reference** evaluated through the identical `evalpipe 0.3.0` (`Protocol v3.2`) contract (`0` MD at inference, `0` MSA/PSSM at inference, single static apo PDB input, `SE(3) + Permutation` invariance verified on monomers and oligomers, and uniform `900.0 s` `SIGALRM` timeout):

1. **Pure Classical Physics, Graph Theory & Geometry (`28` active solvers + `2` sanity controls, `src/allostery/classical/`, `uses_external_ml = False`):**
   - *Graph Diffusion & Thermostatistics (`classical/graph_diffusion.py`):* Spanning-Tree Thermostatistics (`STT/Kirchhoff`, Ciftci & Erman 2026), `GNM-Markov` hitting/commute times (Chennubhotla & Bahar 2007), `Bond-to-Bond` / `BagPype` (Amor & Barahona 2016), and `RIN Betweenness` (del Sol et al. 2006).
   - *Elastic Networks (`classical/elastic_networks.py`):* `ENM-PRS` / `DFI` (Atilgan 2009; Gerek & Ozkan 2011), `ESSA` (Kaynak, Bahar & Doruker 2020), `SBSMMA` (Guarnera & Berezovsky 2016), `EnCoM/NRGTEN` (Frappier & Najmanovich 2014; Mailhot 2021), `Bio3D NMA+CNA` (Grant 2006; Skjærven et al. 2014), and **Analytical GNM Transfer Entropy (`gnm_transfer_entropy`)** (Hacisuleyman & Erman 2017; Hacisuleyman & Fasshauer 2026).
   - *Conformational Modes & Mechanical Leverage (`classical/conformational_modes.py`):* **Binding Leverage / `STRESS` (`binding_leverage_stress`)** (Mitternacht & Berezovsky 2011; Clarke et al. 2016).
   - *Percolation, Rigidity & Frustration (`classical/percolation_rigidity.py`):* `Ohm` atom-contact percolation (Wang et al. 2020), `FIRST/ProFlex` pebble-game rigidity (Jacobs et al. 2001), and `AWSEM Frustratometer` (Ferreiro et al. 2007; Parra et al. 2016).
   - *Zero-ML Cavity Geometry & Affinity Grids (`classical/cavity_geometry.py`):* Unsupervised Voronoi volume **`fpocket_volume`** (`HEADER 10`, replacing PLS-contaminated `HEADER 0`), `pyKVFinder` official cavity volume (Guerra et al. 2021), `GHECOM` multiscale morphology (Kawabata 2010), and `AutoSite/AutoGrid4` force-field affinity grids (Ravindranath & Sanner 2016).
2. **Pure Traditional Machine Learning (`3` solvers, `src/allostery/ml/pocket_descriptors.py`, `uses_external_ml = True`, zero neural networks):**
   - `fpocket` (`HEADER 0 Pocket Score`, Le Guilloux et al. 2009 supervised PLS regression, reclassified from Classical per `NR-005` `CF-01`), `fpocket_drug_score` (Schmidtke & Barril 2010 logistic regression), and `p2rank` (Krivák & Hoksza 2018 200-tree Random Forest, `v2.5.1`).
3. **Pure Deep Learning (`12` solvers across 3 architectural modules in `src/allostery/dl/`, `uses_external_ml = True`, zero classical ML/NMA):**
   - *3D Voxel Segmentation CNNs (`dl/voxel_cnn.py`):* `kalasanty` (Stepniewska-Dziubinska et al. 2020) and `puresnet_v1` (Kandel et al. 2021).
   - *3D Geometric GNNs / Transformers (`dl/geometric_gnn.py`):* `pocketminer` (Meller et al. 2023), `pesto` (Krapp et al. 2023), `grasp` (Smith et al. 2024), `vn_egnn` (Sestak et al. 2025), and `unisite_3d` (Fan et al. 2025, NeurIPS 2025 Spotlight).
   - *Protein Language Models & Spatial Smoothers (`dl/plm_foundation.py`):* `bindembed21` (Littmann et al. 2021), `cryptobench` (Škrhák et al. 2024), `unisite_1d` (Fan et al. 2025), `seq2pocket` (`GBS + Smoother`, Škrhák et al. 2026), and `seq2pocket_cbs` (`CBS + Smoother`, Škrhák et al. 2026).
4. **Quarantined Cross-Paradigm Reference (`3` active ML+Physics hybrids + deprecated `COVIB`, `src/allostery/hybrid/cross_paradigm.py`):**
   - `allopred` (ANM + FPocket + SVM-light; Greener & Sternberg 2015), `deepallo` (ProtBert + FPocket + AutoGluon; Khokhar et al. 2025), and `ifsite` (ESM-IF1 + LightGBM; Carbery et al. 2024), strictly isolated from pure-paradigm leaderboards via `taxonomy_group = "cross_paradigm"`. (`COVIBPaperFaithfulSolver`, Kolossváry 2024 / Szalai et al. 2026 preprint, is quarantined per `NR-005` `CF-02`.)

---

## 2. Unified `v1.0` Empirical Ceilings Across All 4 Paradigms (`tier1_dev`, `n = 25`)

All numbers below match [classical_tier1_summary.json](../../experiments/results/classical_tier1_summary.json), [traditional_ml_tier1_summary.json](../../experiments/results/traditional_ml_tier1_summary.json), [deep_learning_tier1_summary.json](../../experiments/results/deep_learning_tier1_summary.json), [cross_paradigm_tier1_summary.json](../../experiments/results/cross_paradigm_tier1_summary.json), and [rigid_negatives_calibration.json](../../experiments/results/rigid_negatives_calibration.json) verbatim (`0 / 18` ML/DL/Cross-Paradigm solvers achieve `SUPERIOR` vs pure-classical `fpocket_volume = 0.1203`; Pure Champions `m = 3` all `NOT_SUPERIOR`):

| Paradigm | Track | Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5 (JI>=0.25)` | Zero-Leakage (`N_clean`: `PR-AUC` / `AUROC`) | Cryptic (`n=7`) `PR-AUC` | `R3` Cα-Only `PR-AUC` | Rigid-Neg Sep. `AUROC` / FAR |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Pure Classical (Fixed-Graph)** | **A** | `essa_track_a` (`classical/elastic_networks`) | `0.0618` | `0.6270` | `0.0945` | `4.0%` | `25/25` *(zero ML)* | `0.0331` | `0.0673` | `0.8943` / `0.0%` |
| **Pure Classical (Track B #1)** | **B** | `fpocket_volume` (`classical/cavity_geometry`) | `0.1203` | `0.6994` | `0.1562` | `36.0%` | `25/25` *(zero ML)* | `0.0710` | `0.0000` *(25 fail)* | `0.7414` / `0.0%` |
| **Pure Classical (Cryptic / Mono)** | **B** | `pykvfinder` (`classical/cavity_geometry`) | `0.1100` | `0.6969` | `0.1413` | `28.0%` | `25/25` *(zero ML)* | `0.1167` | `0.0000` *(25 fail)* | `0.7557` / `0.0%` |
| **Pure Traditional ML (#1)** | **B** | `fpocket_drug_score` (`ml/pocket_descriptors`) | `0.1255` | `0.7026` | `0.1428` | `32.0%` | `UNDISCLOSED` | `0.0534` | `0.0000` *(25 fail)* | `0.8036` / `28.6%` |
| **Pure Traditional ML (Auditable)** | **B** | `p2rank` (`ml/pocket_descriptors`, `v2.5.1`) | `0.1180` | `0.6944` | `0.1334` | `24.0%` | `23/25`: `0.1140` / `0.6832` | `0.0414` | `0.0000` *(25 fail)* | **`0.8679`** / `7.1%` |
| **Pure Deep Learning (Full #1)** | **B** | `unisite_3d` (`dl/geometric_gnn`) | **`0.1886`** | `0.7252` | **`0.2204`** | **`52.0%`** | `7/25`: `0.0733` / `0.5833` *(+0.1601 infl.)* | `0.1790` | `0.0000` *(25 fail)* | `0.5643` / `42.9%` |
| **Pure Deep Learning (AUROC / R3 #1)** | **B** | `seq2pocket` (`dl/plm_foundation`, GBS) | `0.1421` | **`0.7606`** | `0.1528` | `24.0%` | `7/25`: `0.0664` / `0.6555` *(+0.1051 infl.)* | **`0.2159`** | **`0.1421`** *(0 fail)* | `0.7714` / `21.4%` |
| **Pure Deep Learning (Zero-Leakage #1)** | **B** | `seq2pocket_cbs` (`dl/plm_foundation`, CBS) | `0.1387` | `0.7270` | `0.1537` | `20.0%` | **`14/25`: `0.1483` / `0.6988`** *(-0.0219 infl.)* | `0.2038` | `0.1387` *(0 fail)* | `0.7029` / `21.4%` |
| **Pure Deep Learning (0-Overlap)** | **B** | `bindembed21` (`dl/plm_foundation`) | `0.1045` | `0.6330` | `0.0983` | `20.0%` | `25/25`: `0.1045` / `0.6330` | `0.1456` | `0.1045` *(0 fail)* | `0.6171` / `35.7%` |
| **Quarantined Cross-Paradigm** | **B** | `deepallo` (`hybrid/cross_paradigm`) | `0.1763` | `0.7244` | `0.1769` | `36.0%` | `13/25`: `0.1016` / `0.7117` *(+0.1555 infl.)* | `0.1958` | `0.0000` *(25 fail)* | `0.6964` / `14.3%` |

> **Key `v1.0` Cross-Paradigm Takeaways:**
> 1. **Zero Statistically `SUPERIOR` Winner Over Pure-Classical `fpocket_volume` (`0.1203`):** Under two-pass Holm–Bonferroni (`Protocol v3.2`), **`0 / 18`** ML/DL/Cross-Paradigm solvers achieve `SUPERIOR` against zero-ML `fpocket_volume` (`unisite_3d`: `Δ = +0.0683`, `p_Holm = 0.4943`; `fpocket_drug_score`: `Δ = +0.0052`, `p_Holm = 0.8092`).
> 2. **Severe Leakage Collapse Across All-Atom DL Leaders:** `unisite_3d` collapses from `0.2334` (`18` leaked) to **`0.0733`** (`7` clean, `+0.1601` inflation); `grasp` collapses from `0.2316` to **`0.0643`** (`+0.1673`); `deepallo` collapses from `0.2571` to **`0.1016`** (`+0.1555`). Conversely, `seq2pocket_cbs` is the **#1 Zero-Leakage Pure DL model (`0.1483` on `14/25` clean, `-0.0219` inflation)** while maintaining **`100%` `Tier R3` invariance (`0.1387`)**.
> 3. **Rigid-Negative Calibration (`aux_rigid_negatives`, `n = 14`):** Unseeded cavity leaders `pykvfinder` (`0.7557` / `0.0%` FAR), `fpocket_volume` (`0.7414` / `0.0%` FAR), and `p2rank` (`0.8679` / `7.1%` FAR) show low false-alarm rates, whereas high-scoring all-atom DL models fire aggressively on rigid non-allosteric proteins (`grasp` `57.1%` FAR, `unisite_3d` `42.9%` FAR, `unisite_1d` `71.4%` FAR). *(Note: `random_noise` `SepAUROC = 0.9343` transparently flags an extreme-value protein-size confounder across `tier1_dev` vs compact monomeric negatives.)*

---

## 3. Fundamental Physical & Machine-Learning Bottlenecks

Synthesizing full-text literature audits across classical biophysics (`Wodak et al. 2019`, `Wu, Strömich & Yaliraki 2021`, `Mitternacht & Berezovsky 2011`, `Guarnera & Berezovsky 2016`, `Amor et al. 2016`, `Kaynak et al. 2020`, `Wang et al. 2020`, `Ciftci & Erman 2026`, `Kolossváry 2024`, `Szalai et al. 2026`) and ML/DL structural biology (`Meller et al. 2023`, `Škrhák et al. 2024/2026`, `Fan et al. 2025`, `Portnoi et al. 2026`) with our certified benchmark ablations exposes **seven interlocking bottlenecks**:

### 3.1 Classical Static-Apo Physics Bottlenecks
1. **Monotonic Diffusive Proximity Anti-Bias (`AUROC < 0.50` on Raw Seeded Propagators):** Classical equilibrium Green's functions ($L_w^+$, $H^{-1}$, Markov hitting times, Ohm stochastic percolation) decay monotonically with Euclidean/graph distance from the orthosteric source. Because genuine distal allosteric sites reside far from the orthosteric pocket, raw propagators systematically *anti-rank* true allosteric sites unless rescued by post-hoc distance detrending (PAVA or conditional quantile regression).
2. **Core-Relay vs. Surface-Pocket Mismatch on Fixed Graphs:** Pure residue-graph centralities and elastic propagators highlight buried hinge/relay cores rather than cohesive ligandable surface patches, limiting Track A `Top-5 (JI >= 0.25)` localization.
3. **Static Geometry Blindness to Cryptic & Entropic Allostery:** Static apo geometric cavity finders (`fpocket_volume`, `pykvfinder`, `ghecom`, `autosite`) cannot observe transiently opening cryptic pockets without conformational sampling, while harmonic ENMs miss purely entropic / side-chain-packing allostery (`Mitternacht & Berezovsky 2011`; `Wodak et al. 2019`).
4. **Oligomeric Interface Amplification & Monomeric Fragility:** Both static cavity finders and surface GNNs derive disproportionate `PR-AUC` from deep inter-subunit dimer clefts while losing over half their precision on shallow monomeric pockets.

### 3.2 Machine Learning & Deep Learning Bottlenecks
5. **Task-Aligned Memorization vs. Orthosteric Label Bias:** Task-aligned training overlap (allosteric/cryptic corpora such as ASD or CryptoBench) induces severe leakage inflation (`NR-004`), whereas generic single-complex holo-pocket datasets (`sc-PDB`, `Binding MOAD`) label only the *orthosteric* active site and treat unliganded distal allosteric sites as false-negative background—a structural bias directly targeted by UniProt-centric cross-structure training (`UniSite-DS`, Fan et al. 2025).
6. **Tiny-N Allosteric Overfitting & Inter-Protein False-Alarm Calibration:** Dedicated allosteric ML models train on small protein-family pools (`< 400` UniProts), risking superfamily memorization and high false-alarm rates on rigid non-allosteric proteins (`aux_rigid_negatives`).
7. **Universal `Tier R3` (Cα-Only / Low-Resolution Cryo-EM) Collapse of All-Atom Leaders:** Every all-atom cavity, rigidity, frustration, voxel-CNN, and heavy-atom GNN baseline collapses `100%` when side-chain coordinates are absent, leaving Cα-native physics (`essa_track_a`, `sbsmma`, `binding_leverage_stress`, `gnm_transfer_entropy`) and Cα/sequence DL models (`seq2pocket`, `unisite_1d`, `pocketminer`, `bindembed21`) as the only viable regimes for low-resolution Cryo-EM targets (e.g., `5TBY`).

---

## 4. Open Problems & Stage 2 Quantum / Hybrid Solution Design

The empirical ceilings and bottlenecks above define four concrete, falsifiable design targets for **Stage 2–5 quantum, coherent-transport, and hybrid formulations** (`src/allostery/{quantum,coarsening,hardware,hybrid}/`):

1. **Break Monotonic $1/r$ Decay via Non-Monotonic Coherent Resonance (`Track A`):** Construct a chemical-potential-augmented graph Hamiltonian $H_{\text{chem}} = L_w + \alpha V_{\text{chem}}$ evolved under continuous-time quantum walks (CTQW) and **Environment-Assisted Quantum Transport (ENAQT)** with controlled Lindblad dephasing ($\gamma_\phi$). Unlike classical diffusive Green's functions, constructive wave interference between energy-matched orthosteric and distal sites can peak *non-monotonically* at long range—tested strictly on `Track A` parity against `essa_track_a`, `gnm_transfer_entropy`, and `random_noise` without post-hoc distance cheating.
2. **Unify Long-Range Coherent Coupling with Local Mechanical Excitability:** The strongest non-pocket classical physics signals—local mode-dispersion strain (`essa`), signed harmonic conformational work (`sbsmma`), mechanical pocket leverage (`binding_leverage_stress`), and directional information flow (`gnm_transfer_entropy`)—are physically complementary. Encoding local excitability directly into on-site potentials $V_i$ or coupling operators bridges distal propagation with local druggable susceptibility while retaining **`0%` failure on `Tier R3`**.
3. **Calibrated Specificity on `aux_rigid_negatives`:** Any new quantum or hybrid solver must demonstrate not only superior intra-protein distal localization (`PR-AUC`, `AUROC`, `max-JI@5`, `DCA/DCC`) on `tier1_dev`, but also low adaptive false-alarm rate and positive cross-protein separation on `aux_rigid_negatives` (`n = 14`).
4. **Honest Coarsening & Hardware Realism (`Track C`):** Preserve distal resonant transport under Schur-complement / Kron and Galerkin coarsening ($N \to K \in \{12, 16, 24, 32\}$) and report separated data-loading vs. evolution gate budgets under the 3-Item Hardware Realism Box ([evaluation_protocol.md](../protocol/evaluation_protocol.md)).
