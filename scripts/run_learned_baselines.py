"""ML/DL & Cross-Paradigm Allosteric Baselines benchmark runner on v1.0 tier1_dev (n=25).

Executes all 18 ML/DL/Cross-Paradigm solvers (3 Pure Traditional ML + 12 Pure Deep Learning
+ 3 Quarantined Cross-Paradigm Reference) strictly sequentially (24 GB RAM guard with
``gc.collect()`` between solvers) on locked ``v1.0`` ``tier1_dev`` with certified
``evalpipe`` (``seed=42``, ``beta=0.5``, ``mode="full"``, ``timeout_sec=900.0``,
``verify_invariance=True``).

Also runs:
- Pre-registered ``evalpipe compare`` families (Full + per-model Zero-Leakage):
  * Pure Traditional ML (m=3) vs fpocket_volume & Track B Pure Classical #1 leader
  * Pure Deep Learning (m=12) vs fpocket_volume, Track B Pure Classical #1 leader, & p2rank
  * Quarantined Cross-Paradigm Reference (m=3) isolated vs fpocket_volume & Classical #1
  * Pure Champions Head-to-Head (m=3): Classical #1 vs Traditional ML #1 vs Deep Learning #1
- Leaked-Only vs. Clean inflation diagnostic
- Protocol §3.6 synthetic ``R1 -> R3`` resolution degradation ablation (n=25)
- ``aux_rigid_negatives`` (n=14) Cross-Protein Top-1 Separation AUROC & Adaptive False-Alarm Rate
- Compact ``<= 250 KB`` distillation into ``experiments/results/``

NEVER reads or evaluates tier2_holdout or tier3_challenge.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from allostery.classical._shared import degrade_structure_to_r3
from allostery.dl import DEEP_LEARNING_SOLVER_REGISTRY, DEEP_LEARNING_SOLVERS
from allostery.hybrid import CROSS_PARADIGM_ACTIVE_SOLVERS, HYBRID_SOLVER_REGISTRY
from allostery.ml import TRADITIONAL_ML_SOLVER_REGISTRY, TRADITIONAL_ML_SOLVERS
from evalpipe.compare import compare_runs
from evalpipe.contract import EvaluationRunReport, SolverOutput
from evalpipe.hygiene import build_structural_graph, load_and_clean_structure
from evalpipe.projection import project_cleaned_structure
from evalpipe.runner import (
    HARNESS_VERSION,
    _entry_seq_bounds,
    _evaluate_single_target,
    _load_and_verify_tier_manifest,
    _summarize_records,
    evaluate_solver,
    load_solver,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCKED_TIER = "tier1_dev"
RIGID_NEG_TIER = "aux_rigid_negatives"
DEFAULT_SEED = 42
DEFAULT_BETA = 0.5
DEFAULT_TIMEOUT_SEC = 900.0
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "benchmarks" / "ml"
DEFAULT_CLASSICAL_RUNS_DIR = REPO_ROOT / "outputs" / "benchmarks" / "classical" / "runs"
DEFAULT_CLASSICAL_RIGID_NEG = (
    REPO_ROOT / "outputs" / "benchmarks" / "classical" / "rigid_negatives_classical.json"
)
EXPERIMENTS_RESULTS_DIR = REPO_ROOT / "experiments" / "results"
MAX_EXPERIMENT_JSON_BYTES = 250_000

CROSS_PARADIGM_SOLVERS: tuple[str, ...] = CROSS_PARADIGM_ACTIVE_SOLVERS

ALL_SOLVER_ORDER: tuple[str, ...] = (
    *TRADITIONAL_ML_SOLVERS,
    *DEEP_LEARNING_SOLVERS,
    *CROSS_PARADIGM_SOLVERS,
)

SOLVER_SPECS: dict[str, str] = {
    **{
        name: f"allostery.ml:{cls.__name__}"
        for name, cls in TRADITIONAL_ML_SOLVER_REGISTRY.items()
    },
    **{
        name: f"allostery.dl:{cls.__name__}"
        for name, cls in DEEP_LEARNING_SOLVER_REGISTRY.items()
    },
    **{
        name: f"allostery.hybrid:{HYBRID_SOLVER_REGISTRY[name].__name__}"
        for name in CROSS_PARADIGM_SOLVERS
    },
}


def _taxonomy_group(solver_name: str) -> str:
    if solver_name in TRADITIONAL_ML_SOLVERS:
        return "traditional_ml"
    if solver_name in DEEP_LEARNING_SOLVERS:
        return "deep_learning"
    if solver_name in CROSS_PARADIGM_SOLVERS:
        return "cross_paradigm"
    return "unknown"


def _report_path(out_dir: Path, solver_name: str, mode: str = "full") -> Path:
    return out_dir / "runs" / f"{solver_name}_tier1_{mode}.json"


def _classical_report_path(
    classical_runs_dir: Path,
    solver_name: str,
    mode: str = "full",
) -> Path:
    p = classical_runs_dir / f"{solver_name}_tier1_{mode}.json"
    if p.exists():
        return p
    alt = classical_runs_dir / f"classical_{solver_name}_tier1_{mode}.json"
    return alt if alt.exists() else p


def _git_commit_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _fmt_metric(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "   N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _binary_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Compute exact Mann-Whitney U AUROC (ties averaged) for pos (1) vs neg (0)."""
    if not pos_scores or not neg_scores:
        return None
    y_score = np.asarray(list(pos_scores) + list(neg_scores), dtype=np.float64)
    if not np.all(np.isfinite(y_score)):
        return None
    ranks = rankdata(y_score, method="average")
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    u_pos = float(np.sum(ranks[:n_pos]) - n_pos * (n_pos + 1) / 2.0)
    return float(u_pos / (n_pos * n_neg))


def _detect_classical_leader(
    classical_runs_dir: Path,
    mode: str = "full",
) -> str:
    """Auto-detect Track B Pure Classical #1 leader by mean PR-AUC."""
    summary_path = EXPERIMENTS_RESULTS_DIR / "classical_tier1_summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        best_name: str | None = None
        best_pr = -1.0
        for row in data.get("solvers", []):
            if (
                row.get("track") == "B"
                and row.get("taxonomy_group", "classical_physics") == "classical_physics"
                and row.get("solver_name") not in {"random_noise", "naive_proximity"}
            ):
                pr = row.get("mean_pr_auc")
                if pr is None and isinstance(row.get("overall"), dict):
                    pr = row["overall"].get("mean_pr_auc")
                if pr is not None and float(pr) > best_pr:
                    best_pr = float(pr)
                    best_name = str(row["solver_name"])
        if best_name:
            return best_name

    # Fallback: scan classical_runs_dir directly
    best_name = None
    best_pr = -1.0
    for p in sorted(classical_runs_dir.glob(f"*_tier1_{mode}.json")):
        rep = EvaluationRunReport.model_validate_json(p.read_text(encoding="utf-8"))
        meta = rep.solver_metadata
        if (
            meta.track == "B"
            and not meta.uses_external_ml
            and meta.solver_name not in {"random_noise", "naive_proximity"}
        ):
            pr = rep.aggregate_summary.get("overall", {}).get("mean_pr_auc")
            if pr is not None and float(pr) > best_pr:
                best_pr = float(pr)
                best_name = meta.solver_name
    if not best_name:
        raise FileNotFoundError(
            f"Could not detect Track B Pure Classical #1 leader in {classical_runs_dir}"
        )
    return best_name


def _evaluate_one_solver(
    solver_name: str,
    *,
    out_dir: Path,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    verify_invariance: bool = True,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Evaluate a single ML/DL solver on tier1_dev strictly sequentially."""
    out_path = _report_path(out_dir, solver_name, mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if skip_existing and out_path.exists():
        rep = EvaluationRunReport.model_validate_json(out_path.read_text(encoding="utf-8"))
        ov = rep.aggregate_summary.get("overall", {})
        return {
            "solver_name": solver_name,
            "skipped": True,
            "taxonomy_group": _taxonomy_group(solver_name),
            "track": rep.solver_metadata.track,
            "uses_external_ml": rep.solver_metadata.uses_external_ml,
            "n_evaluated": rep.n_evaluated,
            "n_failed": rep.n_failed,
            "mean_pr_auc": ov.get("mean_pr_auc"),
            "mean_auroc": ov.get("mean_auroc"),
            "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
            "top5_hit_rate": ov.get("top5_hit_rate"),
            "invariance_passed": (
                rep.invariance_check.get("passed") if rep.invariance_check else None
            ),
            "wall_sec": 0.0,
        }

    spec = SOLVER_SPECS[solver_name]
    t0 = time.perf_counter()
    solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
    report = evaluate_solver(
        solver_obj,
        tier=LOCKED_TIER,
        mode=mode,
        beta=beta,
        seed=seed,
        timeout_sec=timeout_sec,
        verify_invariance=verify_invariance,
        base_dir=REPO_ROOT,
        solver_spec=spec,
        solver_sha256=solver_sha,
        output_path=out_path,
    )
    wall_sec = time.perf_counter() - t0

    if report.tier != LOCKED_TIER:
        raise RuntimeError(f"{solver_name}: unexpected tier {report.tier!r}")
    if report.eval_mode != mode:
        raise RuntimeError(f"{solver_name}: unexpected eval_mode {report.eval_mode!r}")
    if not report.solver_metadata.uses_external_ml:
        raise RuntimeError(f"{solver_name}: uses_external_ml must be True")
    if verify_invariance and not (
        report.invariance_check and report.invariance_check.get("passed") is True
    ):
        raise RuntimeError(
            f"{solver_name}: invariance check failed: {report.invariance_check}"
        )

    ov = report.aggregate_summary.get("overall", {})
    summary = {
        "solver_name": solver_name,
        "skipped": False,
        "taxonomy_group": _taxonomy_group(solver_name),
        "track": report.solver_metadata.track,
        "uses_external_ml": report.solver_metadata.uses_external_ml,
        "n_evaluated": report.n_evaluated,
        "n_failed": report.n_failed,
        "mean_pr_auc": ov.get("mean_pr_auc"),
        "mean_auroc": ov.get("mean_auroc"),
        "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
        "top5_hit_rate": ov.get("top5_hit_rate"),
        "invariance_passed": (
            report.invariance_check.get("passed") if report.invariance_check else None
        ),
        "wall_sec": round(wall_sec, 2),
    }

    del solver_obj, report
    gc.collect()
    return summary


def _extract_metrics(ov: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean_pr_auc": ov.get("mean_pr_auc"),
        "mean_auroc": ov.get("mean_auroc"),
        "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
        "top5_hit_rate": ov.get("top5_hit_rate"),
        "top5_any_overlap_rate": ov.get("top5_any_overlap_rate"),
    }


def _diff_metrics(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in (
        "mean_pr_auc",
        "mean_auroc",
        "mean_max_ji_top5",
        "top5_hit_rate",
        "top5_any_overlap_rate",
    ):
        va, vb = a.get(k), b.get(k)
        out[k] = float(va - vb) if (va is not None and vb is not None) else None
    return out


def _best_solver_in_group(
    out_dir: Path,
    solvers: tuple[str, ...],
    mode: str = "full",
) -> str:
    best_name: str | None = None
    best_pr = -1.0
    for name in solvers:
        rep = EvaluationRunReport.model_validate_json(
            _report_path(out_dir, name, mode).read_text(encoding="utf-8")
        )
        pr = rep.aggregate_summary.get("overall", {}).get("mean_pr_auc")
        if pr is not None and float(pr) > best_pr:
            best_pr = float(pr)
            best_name = name
    assert best_name is not None
    return best_name


def _holm_bonferroni(p_values: list[float | None]) -> list[float | None]:
    """Apply Holm-Bonferroni step-down adjustment to a list of p-values (preserving Nones)."""
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    m = len(valid)
    out: list[float | None] = [None] * len(p_values)
    if m == 0:
        return out
    valid.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(valid):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out


def run_comparisons(
    *,
    out_dir: Path,
    classical_runs_dir: Path,
    classical_leader: str | None = None,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run pre-registered evalpipe compare families (Full + Zero-Leakage) & inflation."""
    leader_name = classical_leader or _detect_classical_leader(classical_runs_dir, mode=mode)
    fpocket_vol_path = _classical_report_path(classical_runs_dir, "fpocket_volume", mode=mode)
    classical_leader_path = _classical_report_path(classical_runs_dir, leader_name, mode=mode)
    p2rank_path = _report_path(out_dir, "p2rank", mode)

    all_ml_paths = [_report_path(out_dir, name, mode) for name in ALL_SOLVER_ORDER]
    for p in (fpocket_vol_path, classical_leader_path, p2rank_path, *all_ml_paths):
        if not p.exists():
            raise FileNotFoundError(f"Missing required evaluation report: {p}")

    comp_dir = out_dir / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)

    trad_paths = [_report_path(out_dir, name, mode) for name in TRADITIONAL_ML_SOLVERS]
    dl_paths = [_report_path(out_dir, name, mode) for name in DEEP_LEARNING_SOLVERS]
    xp_paths = [_report_path(out_dir, name, mode) for name in CROSS_PARADIGM_SOLVERS]

    # Pre-registered Family 1: Pure Traditional ML (m=3)
    trad_vs_fpv = compare_runs(
        baseline_path=fpocket_vol_path,
        candidate_paths=trad_paths,
        out_md=comp_dir / "traditional_ml_vs_fpocket_volume_full.md",
        out_json=comp_dir / "traditional_ml_vs_fpocket_volume_full.json",
        seed=seed,
    )
    trad_vs_cl = compare_runs(
        baseline_path=classical_leader_path,
        candidate_paths=trad_paths,
        out_md=comp_dir / f"traditional_ml_vs_{leader_name}_full.md",
        out_json=comp_dir / f"traditional_ml_vs_{leader_name}_full.json",
        seed=seed,
    )

    # Pre-registered Family 2: Pure Deep Learning (m=12)
    dl_vs_fpv = compare_runs(
        baseline_path=fpocket_vol_path,
        candidate_paths=dl_paths,
        out_md=comp_dir / "deep_learning_vs_fpocket_volume_full.md",
        out_json=comp_dir / "deep_learning_vs_fpocket_volume_full.json",
        seed=seed,
    )
    dl_vs_cl = compare_runs(
        baseline_path=classical_leader_path,
        candidate_paths=dl_paths,
        out_md=comp_dir / f"deep_learning_vs_{leader_name}_full.md",
        out_json=comp_dir / f"deep_learning_vs_{leader_name}_full.json",
        seed=seed,
    )
    dl_vs_p2rank = compare_runs(
        baseline_path=p2rank_path,
        candidate_paths=dl_paths,
        out_md=comp_dir / "deep_learning_vs_p2rank_full.md",
        out_json=comp_dir / "deep_learning_vs_p2rank_full.json",
        seed=seed,
    )

    # Pre-registered Family 3: Quarantined Cross-Paradigm Reference (m=3, isolated!)
    xp_vs_fpv = compare_runs(
        baseline_path=fpocket_vol_path,
        candidate_paths=xp_paths,
        out_md=comp_dir / "cross_paradigm_vs_fpocket_volume_full.md",
        out_json=comp_dir / "cross_paradigm_vs_fpocket_volume_full.json",
        seed=seed,
    )
    xp_vs_cl = compare_runs(
        baseline_path=classical_leader_path,
        candidate_paths=xp_paths,
        out_md=comp_dir / f"cross_paradigm_vs_{leader_name}_full.md",
        out_json=comp_dir / f"cross_paradigm_vs_{leader_name}_full.json",
        seed=seed,
    )

    # Pre-registered Family 4: Pure Champions Head-to-Head (m=3)
    trad_leader = _best_solver_in_group(out_dir, TRADITIONAL_ML_SOLVERS, mode=mode)
    dl_leader = _best_solver_in_group(out_dir, DEEP_LEARNING_SOLVERS, mode=mode)
    trad_leader_path = _report_path(out_dir, trad_leader, mode)
    dl_leader_path = _report_path(out_dir, dl_leader, mode)

    champ_pairs = [
        ("trad_vs_classical", classical_leader_path, trad_leader_path, leader_name, trad_leader),
        ("dl_vs_classical", classical_leader_path, dl_leader_path, leader_name, dl_leader),
        ("dl_vs_trad", trad_leader_path, dl_leader_path, trad_leader, dl_leader),
    ]
    champions_full: list[dict[str, Any]] = []
    raw_p_pr: list[float | None] = []
    raw_p_au: list[float | None] = []
    for pair_id, base_p, cand_p, b_name, c_name in champ_pairs:
        res = compare_runs(baseline_path=base_p, candidate_paths=[cand_p], seed=seed)
        c0 = res.comparisons[0].model_dump(mode="json")
        champions_full.append(
            {
                "pair_id": pair_id,
                "baseline": b_name,
                "candidate": c_name,
                "comparison": c0,
            }
        )
        nsg = c0.get("neutral_superiority_gate") or {}
        raw_p_pr.append((nsg.get("pr_auc_gate") or {}).get("wilcoxon", {}).get("p_two_sided"))
        raw_p_au.append((nsg.get("auroc_gate") or {}).get("wilcoxon", {}).get("p_two_sided"))

    holm_pr = _holm_bonferroni(raw_p_pr)
    holm_au = _holm_bonferroni(raw_p_au)
    for row, hp, ha in zip(champions_full, holm_pr, holm_au):
        row["holm_m3_pr_auc_p_adj"] = hp
        row["holm_m3_auroc_p_adj"] = ha

    # Zero-Leakage Champions Head-to-Head (intersection of clean sets)
    trad_rep = EvaluationRunReport.model_validate_json(trad_leader_path.read_text(encoding="utf-8"))
    dl_rep = EvaluationRunReport.model_validate_json(dl_leader_path.read_text(encoding="utf-8"))
    t_clean = trad_rep.solver_metadata.leakage_clean_targets
    d_clean = dl_rep.solver_metadata.leakage_clean_targets
    champions_zl: list[dict[str, Any]] = []
    zl_p_pr: list[float | None] = []
    zl_p_au: list[float | None] = []
    for pair_id, base_p, cand_p, b_name, c_name in champ_pairs:
        if pair_id == "trad_vs_classical":
            tids = list(t_clean) if t_clean is not None else None
        elif pair_id == "dl_vs_classical":
            tids = list(d_clean) if d_clean is not None else None
        else:
            if t_clean is not None and d_clean is not None:
                d_set = set(d_clean)
                tids = [t for t in t_clean if t in d_set]
            else:
                tids = None
        if tids:
            res = compare_runs(
                baseline_path=base_p,
                candidate_paths=[cand_p],
                target_ids=tids,
                seed=seed,
            )
            c0 = res.comparisons[0].model_dump(mode="json")
            champions_zl.append(
                {
                    "pair_id": pair_id,
                    "baseline": b_name,
                    "candidate": c_name,
                    "n_clean": len(tids),
                    "comparison": c0,
                }
            )
            nsg = c0.get("neutral_superiority_gate") or {}
            zl_p_pr.append((nsg.get("pr_auc_gate") or {}).get("wilcoxon", {}).get("p_two_sided"))
            zl_p_au.append((nsg.get("auroc_gate") or {}).get("wilcoxon", {}).get("p_two_sided"))
        else:
            champions_zl.append(
                {
                    "pair_id": pair_id,
                    "baseline": b_name,
                    "candidate": c_name,
                    "n_clean": None,
                    "comparison": None,
                }
            )
            zl_p_pr.append(None)
            zl_p_au.append(None)
    for row, hp, ha in zip(champions_zl, _holm_bonferroni(zl_p_pr), _holm_bonferroni(zl_p_au)):
        row["holm_m3_pr_auc_p_adj"] = hp
        row["holm_m3_auroc_p_adj"] = ha

    # Per-model Zero-Leakage comparisons & Leaked-Only vs Clean inflation diagnostic
    _, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    fpv_rep = EvaluationRunReport.model_validate_json(fpocket_vol_path.read_text(encoding="utf-8"))

    zero_leakage_entries: list[dict[str, Any]] = []
    inflation_entries: list[dict[str, Any]] = []

    for solver_name in ALL_SOLVER_ORDER:
        rep_path = _report_path(out_dir, solver_name, mode)
        rep = EvaluationRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
        clean_targets = rep.solver_metadata.leakage_clean_targets
        all_target_ids = [r.target_id for r in rep.records]
        full_ov = rep.aggregate_summary.get("overall", {})
        tax = _taxonomy_group(solver_name)

        if clean_targets is None:
            zero_leakage_entries.append(
                {
                    "solver_name": solver_name,
                    "taxonomy_group": tax,
                    "leakage_status": "undisclosed_split",
                    "n_total": len(all_target_ids),
                    "n_clean": None,
                    "n_leaked": None,
                    "vs_fpocket_volume": None,
                    "vs_classical_leader": None,
                    "vs_p2rank": None,
                }
            )
            inflation_entries.append(
                {
                    "solver_name": solver_name,
                    "taxonomy_group": tax,
                    "leakage_status": "undisclosed_split",
                    "n_total": len(all_target_ids),
                    "n_clean": None,
                    "n_leaked": None,
                    "full": _extract_metrics(full_ov),
                    "clean": None,
                    "leaked": None,
                    "inflation_leaked_minus_clean": None,
                    "full_minus_clean": None,
                }
            )
            continue

        clean_set = set(clean_targets)
        leaked_targets = [tid for tid in all_target_ids if tid not in clean_set]

        comp_fpv = compare_runs(
            baseline_path=fpocket_vol_path,
            candidate_paths=[rep_path],
            target_ids=list(clean_targets),
            seed=seed,
        )
        comp_cl = compare_runs(
            baseline_path=classical_leader_path,
            candidate_paths=[rep_path],
            target_ids=list(clean_targets),
            seed=seed,
        )
        comp_p2r = None
        if tax == "deep_learning":
            comp_p2r = compare_runs(
                baseline_path=p2rank_path,
                candidate_paths=[rep_path],
                target_ids=list(clean_targets),
                seed=seed,
            ).comparisons[0].model_dump(mode="json")

        zero_leakage_entries.append(
            {
                "solver_name": solver_name,
                "taxonomy_group": tax,
                "leakage_status": "zero_leakage" if not leaked_targets else "partial_overlap",
                "n_total": len(all_target_ids),
                "n_clean": len(clean_targets),
                "n_leaked": len(leaked_targets),
                "vs_fpocket_volume": comp_fpv.comparisons[0].model_dump(mode="json"),
                "vs_classical_leader": comp_cl.comparisons[0].model_dump(mode="json"),
                "vs_p2rank": comp_p2r,
            }
        )

        clean_records = [r for r in rep.records if r.target_id in clean_set]
        leaked_records = [r for r in rep.records if r.target_id not in clean_set]
        clean_agg, _ = _summarize_records(clean_records)
        clean_m = _extract_metrics(clean_agg["overall"])
        full_m = _extract_metrics(full_ov)

        fpv_clean_agg, _ = _summarize_records(
            [r for r in fpv_rep.records if r.target_id in clean_set]
        )
        fpv_clean_m = _extract_metrics(fpv_clean_agg["overall"])

        leaked_m = None
        fpv_leaked_m = None
        inflation_diff = None
        fpv_diff = None
        if leaked_records:
            leaked_agg, _ = _summarize_records(leaked_records)
            leaked_m = _extract_metrics(leaked_agg["overall"])
            inflation_diff = _diff_metrics(leaked_m, clean_m)
            fpv_leaked_agg, _ = _summarize_records(
                [r for r in fpv_rep.records if r.target_id not in clean_set]
            )
            fpv_leaked_m = _extract_metrics(fpv_leaked_agg["overall"])
            fpv_diff = _diff_metrics(fpv_leaked_m, fpv_clean_m)

        inflation_entries.append(
            {
                "solver_name": solver_name,
                "taxonomy_group": tax,
                "leakage_status": "zero_leakage" if not leaked_targets else "partial_overlap",
                "n_total": len(all_target_ids),
                "n_clean": len(clean_targets),
                "n_leaked": len(leaked_targets),
                "full": full_m,
                "clean": clean_m,
                "leaked": leaked_m,
                "inflation_leaked_minus_clean": inflation_diff,
                "full_minus_clean": _diff_metrics(full_m, clean_m),
                "fpocket_volume_control_clean": fpv_clean_m,
                "fpocket_volume_control_leaked": fpv_leaked_m,
                "fpocket_volume_control_leaked_minus_clean": fpv_diff,
            }
        )

    ts_now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    bundle = {
        "harness_version": HARNESS_VERSION,
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": ts_now,
        "tier": LOCKED_TIER,
        "eval_mode": mode,
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "classical_leader": leader_name,
        "traditional_ml_leader": trad_leader,
        "deep_learning_leader": dl_leader,
        "families_full": {
            "traditional_ml_vs_fpocket_volume": trad_vs_fpv.model_dump(mode="json"),
            "traditional_ml_vs_classical_leader": trad_vs_cl.model_dump(mode="json"),
            "deep_learning_vs_fpocket_volume": dl_vs_fpv.model_dump(mode="json"),
            "deep_learning_vs_classical_leader": dl_vs_cl.model_dump(mode="json"),
            "deep_learning_vs_p2rank": dl_vs_p2rank.model_dump(mode="json"),
            "cross_paradigm_vs_fpocket_volume": xp_vs_fpv.model_dump(mode="json"),
            "cross_paradigm_vs_classical_leader": xp_vs_cl.model_dump(mode="json"),
        },
        "pure_champions_head_to_head": {
            "family_size_m": 3,
            "champions": {
                "classical_physics": leader_name,
                "traditional_ml": trad_leader,
                "deep_learning": dl_leader,
            },
            "full": champions_full,
            "zero_leakage": champions_zl,
        },
        "zero_leakage": zero_leakage_entries,
        "leakage_inflation": inflation_entries,
    }
    (out_dir / "ml_comparisons_bundle_v1.json").write_text(
        json.dumps(bundle, indent=2) + "\n",
        encoding="utf-8",
    )
    return bundle


def run_r1_to_r3_ablation(
    *,
    out_dir: Path,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    solvers: list[str] | None = None,
) -> dict[str, Any]:
    """Protocol §3.6 synthetic R1 -> R3 dev ablation on tier1_dev across all 18 solvers."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    solver_list = list(solvers) if solvers else list(ALL_SOLVER_ORDER)

    degraded_targets: list[tuple[Any, Any, Any]] = []
    for entry in manifest.entries:
        cif_path = REPO_ROOT / entry.apo_cif_path
        min_seq, max_seq = _entry_seq_bounds(entry)
        struct_r1 = load_and_clean_structure(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
        )
        struct_r3, graph_r3 = degrade_structure_to_r3(struct_r1, beta=beta)
        degraded_targets.append((entry, struct_r3, graph_r3))

    solver_results: list[dict[str, Any]] = []
    for solver_name in solver_list:
        spec = SOLVER_SPECS[solver_name]
        solver_obj, _ = load_solver(spec, base_dir=REPO_ROOT)

        r1_path = _report_path(out_dir, solver_name, mode)
        r1_rep = EvaluationRunReport.model_validate_json(r1_path.read_text(encoding="utf-8"))
        r1_ov = r1_rep.aggregate_summary.get("overall", {})

        t0 = time.perf_counter()
        r3_records = []
        error_samples: list[str] = []
        for entry, struct_r3, graph_r3 in degraded_targets:
            solver_out: SolverOutput | None = None
            err_msg: str | None = None
            ts = time.perf_counter()
            try:
                raw_out = solver_obj.solve(
                    struct_r3,
                    graph_r3,
                    list(entry.orthosteric_residues),
                    seed=seed,
                )
                solver_out = SolverOutput.model_validate(raw_out)
                if solver_out.runtime_sec == 0.0:
                    solver_out = solver_out.model_copy(
                        update={"runtime_sec": max(0.0, time.perf_counter() - ts)}
                    )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                if len(error_samples) < 2:
                    error_samples.append(f"{entry.target_id}: {err_msg}")

            rec = _evaluate_single_target(
                entry,
                struct_r3,
                graph_r3,
                solver_out,
                error_message=err_msg,
                mode="fast",
                seed=seed,
                base_dir=REPO_ROOT,
                solver=None,
            )
            r3_records.append(rec)

        r3_agg, _ = _summarize_records(r3_records)
        r3_ov = r3_agg["overall"]
        n_total = len(r3_records)
        n_failed = int(r3_agg["n_failed"])
        n_ok = n_total - n_failed
        wall_sec = time.perf_counter() - t0

        r1_pr = r1_ov.get("mean_pr_auc")
        r3_pr = r3_ov.get("mean_pr_auc")
        r1_au = r1_ov.get("mean_auroc")
        r3_au = r3_ov.get("mean_auroc")
        r1_ji = r1_ov.get("mean_max_ji_top5")
        r3_ji = r3_ov.get("mean_max_ji_top5")

        r3_compat = (
            "incompatible" if n_failed == n_total else ("partial" if n_failed > 0 else "native")
        )
        row = {
            "solver_name": solver_name,
            "taxonomy_group": _taxonomy_group(solver_name),
            "r3_policy": solver_obj.metadata.r3_policy,
            "track": solver_obj.metadata.track,
            "family": solver_obj.metadata.family,
            "r3_compatibility": r3_compat,
            "n_targets_total": n_total,
            "r1_n_failed": r1_rep.n_failed,
            "r3_n_ok": n_ok,
            "r3_n_failed": n_failed,
            "r3_failure_rate": round(n_failed / n_total, 4) if n_total else 0.0,
            "r1_mean_pr_auc": r1_pr,
            "r3_mean_pr_auc": r3_pr,
            "delta_pr_auc": (
                float(r3_pr - r1_pr) if (r1_pr is not None and r3_pr is not None) else None
            ),
            "r1_mean_auroc": r1_au,
            "r3_mean_auroc": r3_au,
            "delta_auroc": (
                float(r3_au - r1_au) if (r1_au is not None and r3_au is not None) else None
            ),
            "r1_mean_max_ji_top5": r1_ji,
            "r3_mean_max_ji_top5": r3_ji,
            "delta_max_ji_top5": (
                float(r3_ji - r1_ji) if (r1_ji is not None and r3_ji is not None) else None
            ),
            "r1_top5_hit_rate": r1_ov.get("top5_hit_rate"),
            "r3_top5_hit_rate": r3_ov.get("top5_hit_rate"),
            "r3_preformed_pr_auc": r3_agg["preformed"].get("mean_pr_auc"),
            "r3_cryptic_pr_auc": r3_agg["cryptic"].get("mean_pr_auc"),
            "wall_sec": round(wall_sec, 2),
            "error_samples": error_samples,
        }
        solver_results.append(row)
        print(
            f"[R1->R3] {solver_name:20s} ({row['r3_policy']:13s}) ok={n_ok:2d}/{n_total} "
            f"PR-AUC: {_fmt_metric(r1_pr)} -> {_fmt_metric(r3_pr)} "
            f"({_fmt_metric(row['delta_pr_auc'], signed=True)}) ({wall_sec:.1f}s)",
            flush=True,
        )

        del solver_obj, r1_rep, r3_records
        gc.collect()

    payload = {
        "harness_version": HARNESS_VERSION,
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "eval_mode": mode,
        "ablation": "synthetic_r1_to_r3_protocol_sec3_6",
        "manifest_sha256": manifest_sha,
        "beta": float(beta),
        "seed": int(seed),
        "n_targets": len(degraded_targets),
        "solvers": solver_results,
    }
    out_path = out_dir / "ml_r1_to_r3_ablation_tier1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_rigid_negatives_audit(
    *,
    out_dir: Path,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    solvers: list[str] | None = None,
) -> dict[str, Any]:
    """Run aux_rigid_negatives (n=14) false-alarm & cross-protein separation audit."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, RIGID_NEG_TIER)
    solver_list = list(solvers) if solvers else list(ALL_SOLVER_ORDER)

    rigid_targets: list[tuple[Any, Any, Any]] = []
    for entry in manifest.entries:
        cif_path = REPO_ROOT / entry.apo_cif_path
        min_seq, max_seq = _entry_seq_bounds(entry)
        struct = load_and_clean_structure(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
        )
        graph = build_structural_graph(struct, beta=beta)
        rigid_targets.append((entry, struct, graph))

    results: list[dict[str, Any]] = []
    for solver_name in solver_list:
        spec = SOLVER_SPECS[solver_name]
        solver_obj, _ = load_solver(spec, base_dir=REPO_ROOT)

        tier1_path = _report_path(out_dir, solver_name, mode)
        tier1_rep = EvaluationRunReport.model_validate_json(tier1_path.read_text(encoding="utf-8"))

        # Collect tier1_dev Top-1 projected site scores and true-hit Top-1 scores
        t1_top1_scores: list[float] = []
        t1_true_hit_scores: list[float] = []
        for rec in tier1_rep.records:
            if rec.status == "ok" and rec.top5_sites:
                site0 = rec.top5_sites[0]
                s0 = float(site0["score"] if isinstance(site0, dict) else site0.score)
                if math.isfinite(s0):
                    t1_top1_scores.append(s0)
                    if rec.top5_hit:
                        t1_true_hit_scores.append(s0)

        if t1_true_hit_scores:
            threshold = float(np.median(t1_true_hit_scores))
            threshold_basis = "tier1_dev_median_true_hit_top1_site_score"
        elif t1_top1_scores:
            threshold = float(np.median(t1_top1_scores))
            threshold_basis = "tier1_dev_median_top1_site_score_fallback_zero_hits"
        else:
            threshold = None
            threshold_basis = "unavailable"

        t0 = time.perf_counter()
        neg_top1_scores: list[float] = []
        n_ok = 0
        n_failed = 0
        per_target: list[dict[str, Any]] = []

        for entry, struct, graph in rigid_targets:
            try:
                raw_out = solver_obj.solve(struct, graph, [], seed=seed)
                out = SolverOutput.model_validate(raw_out)
                proj = project_cleaned_structure(struct, out.residue_scores, [])
                top1 = float(proj.sites[0].score) if proj.sites else 0.0
                if not math.isfinite(top1):
                    top1 = 0.0
                neg_top1_scores.append(top1)
                n_ok += 1
                per_target.append(
                    {
                        "target_id": entry.target_id,
                        "status": "ok",
                        "top1_site_score": round(top1, 6),
                        "exceeds_threshold": (
                            bool(top1 > threshold) if threshold is not None else None
                        ),
                    }
                )
            except Exception as exc:
                n_failed += 1
                per_target.append(
                    {
                        "target_id": entry.target_id,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}"[:200],
                    }
                )

        sep_auroc = _binary_auroc(t1_top1_scores, neg_top1_scores)
        n_exceed = (
            sum(1 for s in neg_top1_scores if threshold is not None and s > threshold)
            if threshold is not None
            else 0
        )
        far = (n_exceed / len(neg_top1_scores)) if (neg_top1_scores and threshold is not None) else None
        wall_sec = time.perf_counter() - t0

        row = {
            "solver_name": solver_name,
            "taxonomy_group": _taxonomy_group(solver_name),
            "track": solver_obj.metadata.track,
            "n_rigid_total": len(rigid_targets),
            "n_rigid_ok": n_ok,
            "n_rigid_failed": n_failed,
            "n_tier1_top1": len(t1_top1_scores),
            "n_tier1_true_hits": len(t1_true_hit_scores),
            "tier1_median_top1_score": (
                round(float(np.median(t1_top1_scores)), 6) if t1_top1_scores else None
            ),
            "adaptive_threshold": round(threshold, 6) if threshold is not None else None,
            "threshold_basis": threshold_basis,
            "rigid_median_top1_score": (
                round(float(np.median(neg_top1_scores)), 6) if neg_top1_scores else None
            ),
            "cross_protein_top1_separation_auroc": (
                round(sep_auroc, 4) if sep_auroc is not None else None
            ),
            "adaptive_false_alarm_count": n_exceed if threshold is not None else None,
            "adaptive_false_alarm_rate": round(far, 4) if far is not None else None,
            "wall_sec": round(wall_sec, 2),
            "per_target": per_target,
        }
        results.append(row)
        print(
            f"[RIGID-NEG] {solver_name:20s} ok={n_ok:2d}/{len(rigid_targets)} "
            f"SepAUROC={_fmt_metric(sep_auroc)} FAR={_fmt_metric(far)} "
            f"(thr={_fmt_metric(threshold)}) ({wall_sec:.1f}s)",
            flush=True,
        )
        del solver_obj, tier1_rep
        gc.collect()

    payload = {
        "harness_version": HARNESS_VERSION,
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": RIGID_NEG_TIER,
        "manifest_sha256": manifest_sha,
        "n_targets": len(rigid_targets),
        "solvers": results,
    }
    out_path = out_dir / "rigid_negatives_ml.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _compact_comparison_entry(c: dict[str, Any] | None) -> dict[str, Any] | None:
    """Distill a PairwiseComparison dict to compact headline stats (<= 250 KB JSON budget)."""
    if not isinstance(c, dict):
        return None
    nsg = c.get("neutral_superiority_gate") or {}
    pr_g = nsg.get("pr_auc_gate") or {}
    au_g = nsg.get("auroc_gate") or {}
    ols = nsg.get("prevalence_ols") or {}
    return {
        "baseline_name": c.get("baseline_name"),
        "candidate_name": c.get("candidate_name"),
        "parity_status": c.get("parity_status"),
        "n_paired_targets": c.get("n_paired_targets"),
        "n_family_tests": c.get("n_family_tests"),
        "underpowered_subset_warning": c.get("underpowered_subset_warning"),
        "mean_pr_auc_baseline": c.get("mean_pr_auc_baseline"),
        "mean_pr_auc_candidate": c.get("mean_pr_auc_candidate"),
        "delta_pr_auc": c.get("delta_pr_auc"),
        "mean_auroc_baseline": c.get("mean_auroc_baseline"),
        "mean_auroc_candidate": c.get("mean_auroc_candidate"),
        "delta_auroc": c.get("delta_auroc"),
        "mean_max_ji_top5_baseline": c.get("mean_max_ji_top5_baseline"),
        "mean_max_ji_top5_candidate": c.get("mean_max_ji_top5_candidate"),
        "delta_max_ji_top5": c.get("delta_max_ji_top5"),
        "verdict": c.get("verdict"),
        "pr_auc_gate": {
            "passed": pr_g.get("passed"),
            "p_holm": pr_g.get("p_holm"),
            "p_two_sided": (pr_g.get("wilcoxon") or {}).get("p_two_sided"),
            "r_rb": pr_g.get("r_rb"),
            "bca_ci": [
                (pr_g.get("bca_ci") or {}).get("ci_low"),
                (pr_g.get("bca_ci") or {}).get("ci_high"),
            ],
            "ipw_mean_diff": pr_g.get("ipw_mean_diff"),
        },
        "auroc_gate": {
            "passed": au_g.get("passed"),
            "p_holm": au_g.get("p_holm"),
            "p_two_sided": (au_g.get("wilcoxon") or {}).get("p_two_sided"),
            "r_rb": au_g.get("r_rb"),
            "bca_ci": [
                (au_g.get("bca_ci") or {}).get("ci_low"),
                (au_g.get("bca_ci") or {}).get("ci_high"),
            ],
        },
        "prevalence_neutral_pass": ols.get("prevalence_neutral_pass"),
    }


def _compact_compare_report(rep: dict[str, Any]) -> dict[str, Any]:
    return {
        "baseline_solver": rep.get("baseline_solver"),
        "n_family_tests": len(rep.get("comparisons", [])),
        "comparisons": [_compact_comparison_entry(c) for c in rep.get("comparisons", [])],
    }


def _compact_champions(ch: dict[str, Any]) -> dict[str, Any]:
    return {
        "family_size_m": ch.get("family_size_m"),
        "champions": ch.get("champions"),
        "full": [
            {
                "pair_id": row["pair_id"],
                "baseline": row["baseline"],
                "candidate": row["candidate"],
                "holm_m3_pr_auc_p_adj": row.get("holm_m3_pr_auc_p_adj"),
                "holm_m3_auroc_p_adj": row.get("holm_m3_auroc_p_adj"),
                "comparison": _compact_comparison_entry(row.get("comparison")),
            }
            for row in ch.get("full", [])
        ],
        "zero_leakage": [
            {
                "pair_id": row["pair_id"],
                "baseline": row["baseline"],
                "candidate": row["candidate"],
                "n_clean": row.get("n_clean"),
                "holm_m3_pr_auc_p_adj": row.get("holm_m3_pr_auc_p_adj"),
                "holm_m3_auroc_p_adj": row.get("holm_m3_auroc_p_adj"),
                "comparison": _compact_comparison_entry(row.get("comparison")),
            }
            for row in ch.get("zero_leakage", [])
        ],
    }


def _write_compact_json(path: Path, payload: dict[str, Any]) -> int:
    text = json.dumps(payload, indent=2) + "\n"
    size = len(text.encode("utf-8"))
    if size > MAX_EXPERIMENT_JSON_BYTES:
        text = json.dumps(payload, separators=(",", ":")) + "\n"
        size = len(text.encode("utf-8"))
    if size > MAX_EXPERIMENT_JSON_BYTES:
        raise ValueError(f"{path} exceeds 250 KB cap ({size} bytes)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return size


def distill_results(
    *,
    out_dir: Path,
    classical_rigid_neg_path: Path = DEFAULT_CLASSICAL_RIGID_NEG,
    mode: str = "full",
) -> dict[str, int]:
    """Distill compact <= 250 KB JSONs for the 3 paradigms + merged rigid-negative calibration."""
    comp_bundle = json.loads((out_dir / "ml_comparisons_bundle_v1.json").read_text(encoding="utf-8"))
    r3_bundle = json.loads((out_dir / "ml_r1_to_r3_ablation_tier1.json").read_text(encoding="utf-8"))
    rigid_ml = json.loads((out_dir / "rigid_negatives_ml.json").read_text(encoding="utf-8"))

    zl_by_solver = {row["solver_name"]: row for row in comp_bundle["zero_leakage"]}
    inf_by_solver = {row["solver_name"]: row for row in comp_bundle["leakage_inflation"]}
    r3_by_solver = {row["solver_name"]: row for row in r3_bundle["solvers"]}
    rn_by_solver = {row["solver_name"]: row for row in rigid_ml["solvers"]}

    groups: list[tuple[str, tuple[str, ...]]] = [
        ("traditional_ml", TRADITIONAL_ML_SOLVERS),
        ("deep_learning", DEEP_LEARNING_SOLVERS),
        ("cross_paradigm", CROSS_PARADIGM_SOLVERS),
    ]
    written: dict[str, int] = {}

    for prefix, solver_tuple in groups:
        solver_summaries: list[dict[str, Any]] = []
        for name in solver_tuple:
            rep = EvaluationRunReport.model_validate_json(
                _report_path(out_dir, name, mode).read_text(encoding="utf-8")
            )
            agg = rep.aggregate_summary
            inf = inf_by_solver.get(name, {})
            r3 = r3_by_solver.get(name, {})
            rn = rn_by_solver.get(name, {})
            solver_summaries.append(
                {
                    "solver_name": name,
                    "metadata": rep.solver_metadata.model_dump(mode="json"),
                    "n_evaluated": rep.n_evaluated,
                    "n_failed": rep.n_failed,
                    "invariance_check": rep.invariance_check,
                    "overall": agg.get("overall", {}),
                    "preformed": agg.get("preformed", {}),
                    "cryptic": agg.get("cryptic", {}),
                    "by_archetype": agg.get("by_archetype", {}),
                    "by_resolution_tier": agg.get("by_resolution_tier", {}),
                    "zero_leakage_summary": {
                        "leakage_status": inf.get("leakage_status"),
                        "n_clean": inf.get("n_clean"),
                        "n_leaked": inf.get("n_leaked"),
                        "clean": inf.get("clean"),
                        "leaked": inf.get("leaked"),
                        "inflation_leaked_minus_clean": inf.get("inflation_leaked_minus_clean"),
                    },
                    "r1_to_r3_summary": {
                        "r3_policy": r3.get("r3_policy"),
                        "r3_compatibility": r3.get("r3_compatibility"),
                        "r3_n_ok": r3.get("r3_n_ok"),
                        "r3_mean_pr_auc": r3.get("r3_mean_pr_auc"),
                        "delta_pr_auc": r3.get("delta_pr_auc"),
                    },
                    "rigid_negatives_summary": {
                        "cross_protein_top1_separation_auroc": rn.get(
                            "cross_protein_top1_separation_auroc"
                        ),
                        "adaptive_false_alarm_rate": rn.get("adaptive_false_alarm_rate"),
                        "adaptive_false_alarm_count": rn.get("adaptive_false_alarm_count"),
                        "n_rigid_ok": rn.get("n_rigid_ok"),
                    },
                }
            )

        base_meta = {
            "schema_version": "1.0",
            "harness_version": comp_bundle["harness_version"],
            "git_commit_sha": comp_bundle["git_commit_sha"],
            "timestamp_utc": comp_bundle["timestamp_utc"],
            "dataset_tier": LOCKED_TIER,
            "manifest_sha256": comp_bundle["manifest_sha256"],
            "eval_mode": mode,
            "seed": comp_bundle["seed"],
            "taxonomy_group": prefix,
        }

        summary_path = EXPERIMENTS_RESULTS_DIR / f"{prefix}_tier1_summary.json"
        written[summary_path.name] = _write_compact_json(
            summary_path,
            {**base_meta, "solvers": solver_summaries},
        )

        # Comparisons JSON per paradigm (compacted to stay well under 250 KB)
        fams = comp_bundle["families_full"]
        comp_payload: dict[str, Any] = {
            **base_meta,
            "classical_leader": comp_bundle["classical_leader"],
            "vs_fpocket_volume_full": _compact_compare_report(
                fams[f"{prefix}_vs_fpocket_volume"]
            ),
            "vs_classical_leader_full": _compact_compare_report(
                fams[f"{prefix}_vs_classical_leader"]
            ),
            "zero_leakage": [
                {
                    "solver_name": zl_by_solver[n]["solver_name"],
                    "taxonomy_group": zl_by_solver[n]["taxonomy_group"],
                    "leakage_status": zl_by_solver[n]["leakage_status"],
                    "n_total": zl_by_solver[n]["n_total"],
                    "n_clean": zl_by_solver[n]["n_clean"],
                    "n_leaked": zl_by_solver[n]["n_leaked"],
                    "vs_fpocket_volume": _compact_comparison_entry(
                        zl_by_solver[n].get("vs_fpocket_volume")
                    ),
                    "vs_classical_leader": _compact_comparison_entry(
                        zl_by_solver[n].get("vs_classical_leader")
                    ),
                    "vs_p2rank": _compact_comparison_entry(
                        zl_by_solver[n].get("vs_p2rank")
                    ),
                }
                for n in solver_tuple
            ],
        }
        if prefix == "deep_learning":
            comp_payload["vs_p2rank_full"] = _compact_compare_report(
                fams["deep_learning_vs_p2rank"]
            )
            comp_payload["pure_champions_head_to_head"] = _compact_champions(
                comp_bundle["pure_champions_head_to_head"]
            )
        elif prefix == "traditional_ml":
            comp_payload["pure_champions_head_to_head"] = _compact_champions(
                comp_bundle["pure_champions_head_to_head"]
            )

        comp_path = EXPERIMENTS_RESULTS_DIR / f"{prefix}_tier1_comparisons.json"
        written[comp_path.name] = _write_compact_json(comp_path, comp_payload)

        # Ablations JSON per paradigm (R1->R3 + Leakage Inflation)
        ablation_path = EXPERIMENTS_RESULTS_DIR / f"{prefix}_tier1_ablations.json"
        written[ablation_path.name] = _write_compact_json(
            ablation_path,
            {
                **base_meta,
                "r1_to_r3_ablation": [r3_by_solver[n] for n in solver_tuple],
                "leakage_inflation": [inf_by_solver[n] for n in solver_tuple],
            },
        )

    # Merged rigid_negatives_calibration.json (Classical + ML/DL/Cross-Paradigm)
    merged_rows: list[dict[str, Any]] = []
    classical_meta: dict[str, Any] | None = None
    if classical_rigid_neg_path.exists():
        c_data = json.loads(classical_rigid_neg_path.read_text(encoding="utf-8"))
        classical_meta = {
            "source": str(classical_rigid_neg_path.relative_to(REPO_ROOT)),
            "n_solvers": len(c_data.get("solvers", [])),
        }
        for row in c_data.get("solvers", []):
            compact = {k: v for k, v in row.items() if k != "per_target"}
            compact.setdefault("taxonomy_group", "classical_physics")
            merged_rows.append(compact)

    for row in rigid_ml["solvers"]:
        compact = {k: v for k, v in row.items() if k != "per_target"}
        merged_rows.append(compact)

    rn_path = EXPERIMENTS_RESULTS_DIR / "rigid_negatives_calibration.json"
    written[rn_path.name] = _write_compact_json(
        rn_path,
        {
            "schema_version": "1.0",
            "harness_version": rigid_ml["harness_version"],
            "git_commit_sha": rigid_ml["git_commit_sha"],
            "timestamp_utc": rigid_ml["timestamp_utc"],
            "dataset_tier": RIGID_NEG_TIER,
            "manifest_sha256": rigid_ml["manifest_sha256"],
            "n_targets": rigid_ml["n_targets"],
            "classical_source": classical_meta,
            "solvers": merged_rows,
        },
    )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all 18 ML/DL/Cross-Paradigm Baselines sequentially on v1.0 tier1_dev."
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=list(ALL_SOLVER_ORDER),
        default=list(ALL_SOLVER_ORDER),
        help="Subset of ML/DL/Cross-Paradigm solvers to evaluate (default: all 18).",
    )
    parser.add_argument("--mode", choices=["fast", "full"], default="full")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--verify-invariance",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--classical-runs-dir",
        type=Path,
        default=DEFAULT_CLASSICAL_RUNS_DIR,
    )
    parser.add_argument(
        "--classical-leader",
        type=str,
        default=None,
        help="Track B Pure Classical #1 leader solver name (auto-detected if omitted).",
    )
    parser.add_argument(
        "--classical-rigid-neg",
        type=Path,
        default=DEFAULT_CLASSICAL_RIGID_NEG,
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--run-compare", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-r1-to-r3", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--run-rigid-negatives",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--distill", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--only-compare", action="store_true")
    parser.add_argument("--only-r3", action="store_true")
    parser.add_argument("--only-rigid-negatives", action="store_true")
    parser.add_argument("--only-distill", action="store_true")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    solvers_to_run = list(args.solvers)

    only_post = (
        args.only_compare or args.only_r3 or args.only_rigid_negatives or args.only_distill
    )
    if not only_post:
        print(
            f"=== ML/DL/Cross-Paradigm Baselines v1.0 tier1_dev (n=25, seed={args.seed}, "
            f"beta={args.beta}, mode={args.mode}, timeout={args.timeout_sec}s, "
            f"verify_invariance={args.verify_invariance}) ===",
            flush=True,
        )
        print(f"Traditional ML ({len(TRADITIONAL_ML_SOLVERS)}): {', '.join(TRADITIONAL_ML_SOLVERS)}", flush=True)
        print(f"Deep Learning ({len(DEEP_LEARNING_SOLVERS)}): {', '.join(DEEP_LEARNING_SOLVERS)}", flush=True)
        print(f"Cross-Paradigm ({len(CROSS_PARADIGM_SOLVERS)}): {', '.join(CROSS_PARADIGM_SOLVERS)}", flush=True)
        for idx, name in enumerate(solvers_to_run, start=1):
            res = _evaluate_one_solver(
                name,
                out_dir=out_dir,
                mode=args.mode,
                seed=args.seed,
                beta=args.beta,
                timeout_sec=args.timeout_sec,
                verify_invariance=args.verify_invariance,
                skip_existing=args.skip_existing,
            )
            print(
                f"[{idx:2d}/{len(solvers_to_run)}] {res['solver_name']:20s} "
                f"({res['taxonomy_group']:14s}) ok={res['n_evaluated']:2d} fail={res['n_failed']:2d} "
                f"PR-AUC={_fmt_metric(res['mean_pr_auc'])} "
                f"AUROC={_fmt_metric(res['mean_auroc'])} "
                f"JI@5={_fmt_metric(res['mean_max_ji_top5'])} "
                f"Hit@5={_fmt_metric(res['top5_hit_rate'])} "
                f"inv={res['invariance_passed']} ({res['wall_sec']}s)",
                flush=True,
            )

    if args.only_compare or args.run_compare:
        print("=== Running pre-registered evalpipe compare families (Full + Zero-Leakage) ===", flush=True)
        run_comparisons(
            out_dir=out_dir,
            classical_runs_dir=args.classical_runs_dir.resolve(),
            classical_leader=args.classical_leader,
            mode=args.mode,
            seed=args.seed,
        )
        print("Pre-registered comparison & leakage inflation reports written.", flush=True)

    if args.only_r3 or args.run_r1_to_r3:
        print("=== Running Protocol §3.6 Synthetic R1 -> R3 Dev Ablation ===", flush=True)
        run_r1_to_r3_ablation(
            out_dir=out_dir,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
            solvers=solvers_to_run,
        )
        print("Synthetic R1 -> R3 ablation written.", flush=True)

    if args.only_rigid_negatives or args.run_rigid_negatives:
        print("=== Running aux_rigid_negatives (n=14) Calibration Audit ===", flush=True)
        run_rigid_negatives_audit(
            out_dir=out_dir,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
            solvers=solvers_to_run,
        )
        print("Rigid negatives calibration written.", flush=True)

    if args.only_distill or args.distill:
        print("=== Distilling Compact <= 250 KB JSONs into experiments/results/ ===", flush=True)
        sizes = distill_results(
            out_dir=out_dir,
            classical_rigid_neg_path=args.classical_rigid_neg.resolve(),
            mode=args.mode,
        )
        for fname, sz in sorted(sizes.items()):
            print(f"  {fname:45s} {sz:7d} bytes", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
