# Collaborative Research Workspace (`experiments/research/`)

> **Scope:** Active work-in-progress (WIP) research proposals, pre-registered Stage 2+ hypothesis roadmaps, parameter/coarsening/dephasing sweeps, and exploratory ablation analyses prior to solver promotion into `src/allostery/` and certified reporting under [experiments/benchmarks/](../benchmarks/).

---

## Epistemic Lifecycle Tiering

This repository separates research artifacts strictly by epistemic maturity so collaborators can iterate rapidly without contaminating locked datasets or certified benchmark ledgers:

| Directory / File | Epistemic Tier | Mutability & Governance |
| :--- | :--- | :--- |
| [data/benchmarks/](../../data/benchmarks/) | **Locked Ground Truth** | Read-only SHA-256 verified `v1.3` manifests (`tier1_dev`, `aux_rigid_negatives`, `aux_kinase_allostery`, plus sealed `tier2_holdout` / `tier3_challenge` never inspected during development). |
| [experiments/benchmarks/](../benchmarks/) & [experiments/results/](../results/) | **Certified Baselines (SSOT)** | Living 5-paradigm benchmark reports + schema `v4.0.0` Pydantic-validated compact JSONs (`0` numeric drift against `*_tier1_summary.json`, strictly `<= 250 KiB (256,000 bytes)` per file). |
| `experiments/research/` *(this directory)* | **Active Research & Proposals (WIP)** | Collaborative Stage 2+ hypothesis designs, pre-registration roadmaps, exploratory sweeps, and ablation notes (`<= 250 KiB (256,000 bytes)` per file; bulky raw traces stay in gitignored `outputs/`). |
| [experiments/negative_results.md](../negative_results.md) | **Permanent Falsification Ledger** | Append-only `NR-XXX` scientific falsifications, scaling walls, and invalidated hypotheses — never deleted or buried. |

---

## Contribution & Governance Rules

Every document committed under `experiments/research/` MUST follow these lightweight hygiene rules, distinguishing automated CI checks in [scripts/repo_hygiene_check.py](../../scripts/repo_hygiene_check.py) from human/PR-review standards:

### Automatically Enforced in CI (`scripts/repo_hygiene_check.py`)

1. **Required `Status:` Frontmatter Header:** Start every non-`README.md` research document with a valid lifecycle status token directly under the H1 title (`ACTIVE_PROPOSAL`, `WIP`, `GRADUATED`, or `FALSIFIED`):
   ```markdown
   > **Status:** `ACTIVE_PROPOSAL` | `WIP` | `GRADUATED` | `FALSIFIED`
   > **Target Stage:** Stage `<2..6>` | **Hypotheses:** `H1..Hk` | **Linked Reports:** [experiments/README.md](../README.md)
   ```
2. **Strict `250 KiB (256,000 bytes)` File Cap:** Keep every committed research note strictly `<= 250 KiB (256,000 bytes)`. Store raw `evalpipe` runs, parameter grids, and large trajectory dumps strictly in gitignored `outputs/`.
3. **Permanent Semantic Filenames:** Name files by scientific topic (e.g., `quantum_solution_roadmap.md`, `enaqt_dephasing_sweep.md`). Never use versioned or process stems (`_v2`, `draft`, `final`, `tmp`, `backup`, `audit`, `expansion`, `hardening`, or `stage2_`).
4. **Portable Relative Links, Privacy & Zero Process-Ticket Scars:** Use portable repo-relative links ONLY (never `file://` URIs), verify all local links resolve inside the repository root, avoid private workstation hostnames or local home paths, and avoid internal process ticket IDs.

### Enforced by Human / PR Review

5. **SSOT Non-Duplication Discipline:** Never duplicate raw certified leaderboard tables inside research notes — link to [experiments/README.md](../README.md) and [experiments/benchmarks/](../benchmarks/) instead.
6. **Holdout Sanctity:** Develop and analyze exclusively against `tier1_dev`, `aux_rigid_negatives`, `aux_kinase_allostery`, and non-holdout reference proteins. Never inspect, cite individual targets from, or tune on `tier2_holdout` or `tier3_challenge`.

---

## Graduation & Falsification Path

```text
experiments/research/<proposal>.md   (Status: ACTIVE_PROPOSAL -> WIP)
        │
        ├──[1] Prototype solver in submissions/<method>/solver.py (+ test_solver.py)
        ├──[2] Pass Day-1 Fidelity Gate (SE(3)+Perm / connectivity / hardware_two_stage <= 1e-6,
        │      zero MD at inference, elementary gate accounting, ML leakage audit if applicable)
        │
        ├──► PASS -> Promote to src/allostery/<paradigm>/<module>.py + tests/allostery/
        │            Register in src/allostery/registry.py
        │            Run scripts/run_benchmarks.py -> distill schema v4.0.0 JSONs
        │            Update experiments/benchmarks/<paradigm>.md & experiments/README.md
        │            Mark research doc Status: GRADUATED
        │
        └──► FAIL -> Record permanent NR-XXX entry in experiments/negative_results.md
                     Mark research doc Status: FALSIFIED
```

---

## Active Research Documents

| Document | Status | Scope & Hypotheses |
| :--- | :---: | :--- |
| [quantum_solution_roadmap.md](quantum_solution_roadmap.md) | `ACTIVE_PROPOSAL` | First-principles Stage 2+ bio-physics-native quantum & quantum-hybrid architectures (`Candidates A+`–`F`), pre-registered hypotheses `H1`–`H6`, and milestone gates (`5A_NISQ` $K \le 16$ coarsening, `Q-ENAQT-Thermo` open-system dephasing, orthosteric physicochemical Hamiltonians, zero-MD `H-CQ`/`H-CMDQ` hybrids). |
