# Experiments & Research Progress Ledger

This directory is the committed research log for **Allosteric Sites**. It tracks milestone evaluation summaries, experimental memos, ablations, and falsified hypotheses across Stages 1–6 while keeping heavy local artifacts out of Git.

---

## Directory Structure

| Path | What Belongs Here (Committed in Git) | What Does **NOT** Belong Here |
| :--- | :--- | :--- |
| `experiments/runs/` | Lightweight `evalpipe evaluate` / `evalpipe compare` JSON summaries for milestone baselines and validated solvers | Temporary scratch runs, raw trajectories, or large intermediate dumps (put those in gitignored `outputs/`) |
| `experiments/notes/` | Concise Markdown research notes, method design sketches, ablation write-ups, and Stage 1–6 progress logs | Personal local-only scratchpads or unverified drafts |
| [experiments/negative_results.md](negative_results.md) | Permanent ledger of falsified hypotheses, failed methodological assumptions, and scientific lessons learned | Never delete or hide negative results |

---

## Active Research Tracker

| Stage | Milestone | Status | Primary Benchmark Tier |
| :--- | :--- | :---: | :--- |
| **Foundation** | Locked 4-tier benchmark (`19/11/12/7`), `evalpipe` harness, Dual-Track sandbox, `tier1_dev` allostery atlas | **Completed** | `tier1_dev` (`n = 19`) |
| **Stage 1** | Classical biophysical baselines (GNM/CTRW, ENM PRS, Kirchhoff resistance, bond-to-bond transfer) | **Next** | `tier1_dev` (`n = 19`) |
| **Stage 2–3** | Quantum & coherent propagation formulations (`H_chem`, ENAQT-Thermo, vibrational coupling) | Planned | `tier1_dev` (`n = 19`) |
| **Stage 4–5** | Graph coarsening (Schur/Kron, Galerkin) & NISQ / Early-FTQC hardware realism | Planned | `tier1_dev` (`n = 19`) |
| **Stage 6** | Hybrid priors, 3D interpretability, OOD checkpoint (`tier2a`) & one-shot holdout (`tier2b` / `tier3`) | Planned | `tier2a` / `tier2b` / `tier3` |

---

## Recording a New Milestone Run

1. Develop and iterate in `submissions/<method>/` (or `src/allostery/` once promoted) strictly on `tier1_dev`, writing temporary outputs to gitignored `outputs/`.
2. Once a method milestone is reproducible and passes `make check-ci`, run `evalpipe evaluate` (`--mode full`) and `evalpipe compare`, then save the lightweight summary JSON under `experiments/runs/<stage>_<solver>_tier1.json`.
3. Add a brief note in `experiments/notes/` summarizing the hypothesis, key hyperparameters, and findings—or record a falsified hypothesis in [negative_results.md](negative_results.md).
