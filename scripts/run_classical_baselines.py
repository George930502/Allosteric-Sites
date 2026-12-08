"""Classical Physics Baselines benchmark runner on tier1_dev (n=19).

Executes all 29 classical baseline solvers (2 sanity controls + 11 Track A + 16 Track B-Physics,
spanning all 17 papers' classical baselines) strictly on locked `tier1_dev` with certified
`evalpipe` (`seed=42`, `beta=0.5`, `mode="full"`, `verify_invariance=True`),
generates Track A / Track B-Physics / detrending comparison reports, and runs the
Protocol §3.6 synthetic R1 -> R3 degradation ablation across all 21 standard solvers.

NEVER reads or evaluates tier2a_checkpoint, tier2b_holdout, or tier3_challenge.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from allostery.classical import (
    CLASSICAL_DETRENDED_PAIRS,
    CLASSICAL_SOLVER_REGISTRY,
    CLASSICAL_STANDARD_SOLVERS,
    CLASSICAL_TRACK_A_SOLVERS,
    CLASSICAL_TRACK_B_SOLVERS,
)
from allostery.classical._shared import degrade_structure_to_r3
from evalpipe.compare import compare_runs
from evalpipe.contract import EvaluationRunReport, SolverOutput
from evalpipe.hygiene import load_and_clean_structure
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
DEFAULT_SEED = 42
DEFAULT_BETA = 0.5

R3_FALLBACK_SOLVERS: frozenset[str] = frozenset(
    {
        "bond_to_bond_bagpype",
        "essa_prody",
        "ohm",
        "covib_allatom_zigzag_fpocket",
        "encom_nrgten",
    }
)

SANITY_SPECS: dict[str, str] = {
    "random_noise": "evalpipe.sanity_solvers:RandomNoiseSolver",
    "naive_proximity": "evalpipe.sanity_solvers:NaiveProximitySolver",
}

SOLVER_SPECS: dict[str, str] = {
    **SANITY_SPECS,
    **{
        name: f"allostery.classical:{cls.__name__}"
        for name, cls in CLASSICAL_SOLVER_REGISTRY.items()
    },
}

ALL_SOLVER_ORDER: tuple[str, ...] = (
    "random_noise",
    "naive_proximity",
    *CLASSICAL_TRACK_A_SOLVERS,
    *CLASSICAL_TRACK_B_SOLVERS,
)


def _full_report_path(solver_name: str) -> Path:
    return REPO_ROOT / "outputs" / "benchmarks" / "classical" / "runs" / f"{solver_name}_tier1_full.json"


def _milestone_report_path(solver_name: str) -> Path:
    return REPO_ROOT / "experiments" / "runs" / f"classical_{solver_name}_tier1_full.json"


def _fmt_metric(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "   N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _make_lightweight_report(report: EvaluationRunReport) -> EvaluationRunReport:
    """Create a lean, schema-valid EvaluationRunReport for git tracking under experiments/runs/.

    Omits verbose per-target `top5_sites` residue lists (retained in full under
    gitignored `outputs/benchmarks/classical/runs/`) while preserving all scalar metrics, controls,
    nulls, connectivity validation, invariance checks, and covariates.
    """
    lean_records = [rec.model_copy(update={"top5_sites": []}) for rec in report.records]
    return report.model_copy(update={"records": lean_records})


def _evaluate_one_solver(
    solver_name: str,
    *,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Evaluate a single solver on tier1_dev (mode='full', verify_invariance=True)."""
    full_path = _full_report_path(solver_name)
    milestone_path = _milestone_report_path(solver_name)

    if skip_existing and full_path.exists() and milestone_path.exists():
        rep = EvaluationRunReport.model_validate_json(milestone_path.read_text(encoding="utf-8"))
        ov = rep.aggregate_summary.get("overall", {})
        return {
            "solver_name": solver_name,
            "skipped": True,
            "track": rep.solver_metadata.track,
            "n_evaluated": rep.n_evaluated,
            "n_failed": rep.n_failed,
            "mean_pr_auc": ov.get("mean_pr_auc"),
            "mean_auroc": ov.get("mean_auroc"),
            "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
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
        mode="full",
        beta=beta,
        seed=seed,
        verify_invariance=True,
        base_dir=REPO_ROOT,
        solver_spec=spec,
        solver_sha256=solver_sha,
        output_path=full_path,
    )
    lean = _make_lightweight_report(report)
    milestone_path.parent.mkdir(parents=True, exist_ok=True)
    milestone_path.write_text(lean.model_dump_json(indent=2) + "\n", encoding="utf-8")
    wall_sec = time.perf_counter() - t0

    ov = report.aggregate_summary.get("overall", {})
    return {
        "solver_name": solver_name,
        "skipped": False,
        "track": report.solver_metadata.track,
        "n_evaluated": report.n_evaluated,
        "n_failed": report.n_failed,
        "mean_pr_auc": ov.get("mean_pr_auc"),
        "mean_auroc": ov.get("mean_auroc"),
        "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
        "invariance_passed": (
            report.invariance_check.get("passed") if report.invariance_check else None
        ),
        "wall_sec": round(wall_sec, 2),
    }


def _extract_control2a_and_conn_stats(report: EvaluationRunReport) -> dict[str, Any]:
    """Extract Control 2A and N x N connectivity validation summary metrics from a report."""
    non_blind = [r for r in report.records if r.stratum != "blind"]
    c2a_z: list[float] = []
    c2a_emp_pass = 0
    c2a_patch_z: list[float] = []
    c2a_patch_pass = 0
    c2a_mwu_pass = 0
    c2a_cliffs: list[float] = []
    c2a_total = 0

    conn_total = 0
    conn_all_pass = 0
    axis3_pass = 0
    axis3_rho: list[float] = []

    for rec in non_blind:
        if rec.control2a:
            c2a_total += 1
            z = rec.control2a.get("z_score")
            if z is not None and np.isfinite(z):
                c2a_z.append(float(z))
            p_emp = rec.control2a.get("p_empirical")
            if p_emp is not None and float(p_emp) < 0.05:
                c2a_emp_pass += 1
            pz = rec.control2a.get("patch_z_score")
            if pz is not None and np.isfinite(pz):
                c2a_patch_z.append(float(pz))
            p_patch = rec.control2a.get("p_empirical_contiguous_patch")
            if p_patch is not None and float(p_patch) < 0.05:
                c2a_patch_pass += 1
            p_mwu = rec.control2a.get("mwu_p_greater")
            if p_mwu is not None and float(p_mwu) < 0.05:
                c2a_mwu_pass += 1
            cd = rec.control2a.get("cliffs_delta")
            if cd is not None and np.isfinite(cd):
                c2a_cliffs.append(float(cd))

        if rec.connectivity_validation:
            conn_total += 1
            if rec.connectivity_validation.get("all_axes_passed"):
                conn_all_pass += 1
            ax3 = rec.connectivity_validation.get("axis3") or {}
            if ax3.get("passed"):
                axis3_pass += 1
            for key in ("spearman_rho", "rho_dist", "distance_spearman_rho", "partial_rho"):
                val = ax3.get(key)
                if val is not None and np.isfinite(val):
                    axis3_rho.append(float(val))
                    break

    return {
        "c2a_n": c2a_total,
        "c2a_mean_z": float(np.mean(c2a_z)) if c2a_z else None,
        "c2a_emp_pass_rate": (c2a_emp_pass / c2a_total) if c2a_total else None,
        "c2a_patch_mean_z": float(np.mean(c2a_patch_z)) if c2a_patch_z else None,
        "c2a_patch_pass_rate": (c2a_patch_pass / c2a_total) if c2a_total else None,
        "c2a_mwu_pass_rate": (c2a_mwu_pass / c2a_total) if c2a_total else None,
        "c2a_mean_cliffs_delta": float(np.mean(c2a_cliffs)) if c2a_cliffs else None,
        "conn_n": conn_total,
        "conn_all_axes_pass_rate": (conn_all_pass / conn_total) if conn_total else None,
        "axis3_pass_rate": (axis3_pass / conn_total) if conn_total else None,
        "axis3_mean_rho": float(np.mean(axis3_rho)) if axis3_rho else None,
    }


def run_comparisons(seed: int = DEFAULT_SEED) -> None:
    """Generate Track A, Track B-Physics, and Raw-vs-Detrended comparison artifacts."""
    runs_dir = REPO_ROOT / "experiments" / "runs"
    out_dir = REPO_ROOT / "outputs" / "benchmarks" / "classical"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Track A leaderboard (baseline = random_noise)
    track_a_cands = [
        _milestone_report_path(name)
        for name in (*CLASSICAL_TRACK_A_SOLVERS, "naive_proximity")
    ]
    compare_runs(
        baseline_path=_milestone_report_path("random_noise"),
        candidate_paths=track_a_cands,
        out_md=out_dir / "track_a_leaderboard.md",
        out_json=runs_dir / "classical_track_a_compare_tier1.json",
        seed=seed,
    )

    # Pairwise Track A vs naive_proximity check
    compare_runs(
        baseline_path=_milestone_report_path("naive_proximity"),
        candidate_paths=[_milestone_report_path(name) for name in CLASSICAL_TRACK_A_SOLVERS],
        out_md=out_dir / "track_a_vs_proximity_leaderboard.md",
        out_json=runs_dir / "classical_track_a_vs_proximity_tier1.json",
        seed=seed,
    )

    # 2. Track B-Physics leaderboard (baseline = fpocket, plus random_noise reference)
    track_b_cands = [
        _milestone_report_path(name)
        for name in (*[s for s in CLASSICAL_TRACK_B_SOLVERS if s != "fpocket"], "random_noise")
    ]
    compare_runs(
        baseline_path=_milestone_report_path("fpocket"),
        candidate_paths=track_b_cands,
        out_md=out_dir / "track_b_leaderboard.md",
        out_json=runs_dir / "classical_track_b_compare_tier1.json",
        seed=seed,
    )

    # 3. Raw vs. Distance-Detrended paired ablation summary
    _, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    detrend_pairs_out: list[dict[str, Any]] = []
    for raw_name, det_name in CLASSICAL_DETRENDED_PAIRS:
        raw_path = _milestone_report_path(raw_name)
        det_path = _milestone_report_path(det_name)
        raw_rep = EvaluationRunReport.model_validate_json(raw_path.read_text(encoding="utf-8"))
        det_rep = EvaluationRunReport.model_validate_json(det_path.read_text(encoding="utf-8"))
        comp_rep = compare_runs(
            baseline_path=raw_path,
            candidate_paths=[det_path],
            seed=seed,
        )
        pair_comp = comp_rep.comparisons[0]
        raw_diag = _extract_control2a_and_conn_stats(raw_rep)
        det_diag = _extract_control2a_and_conn_stats(det_rep)

        def _delta(a: float | None, b: float | None) -> float | None:
            if a is None or b is None:
                return None
            return float(b - a)

        detrend_pairs_out.append(
            {
                "raw_solver": raw_name,
                "detrended_solver": det_name,
                "track": raw_rep.solver_metadata.track,
                "n_paired_targets": pair_comp.n_paired_targets,
                "raw_mean_pr_auc": pair_comp.mean_pr_auc_baseline,
                "detrended_mean_pr_auc": pair_comp.mean_pr_auc_candidate,
                "delta_pr_auc": pair_comp.delta_pr_auc,
                "raw_mean_auroc": pair_comp.mean_auroc_baseline,
                "detrended_mean_auroc": pair_comp.mean_auroc_candidate,
                "delta_auroc": pair_comp.delta_auroc,
                "raw_mean_max_ji_top5": pair_comp.mean_max_ji_top5_baseline,
                "detrended_mean_max_ji_top5": pair_comp.mean_max_ji_top5_candidate,
                "delta_max_ji_top5": pair_comp.delta_max_ji_top5,
                "stratum_summary": pair_comp.stratum_summary,
                "verdict": pair_comp.verdict,
                "neutral_superiority_gate": pair_comp.neutral_superiority_gate,
                "control2a": {
                    "raw_mean_z": raw_diag["c2a_mean_z"],
                    "detrended_mean_z": det_diag["c2a_mean_z"],
                    "delta_mean_z": _delta(raw_diag["c2a_mean_z"], det_diag["c2a_mean_z"]),
                    "raw_emp_pass_rate": raw_diag["c2a_emp_pass_rate"],
                    "detrended_emp_pass_rate": det_diag["c2a_emp_pass_rate"],
                    "delta_emp_pass_rate": _delta(
                        raw_diag["c2a_emp_pass_rate"], det_diag["c2a_emp_pass_rate"]
                    ),
                    "raw_patch_mean_z": raw_diag["c2a_patch_mean_z"],
                    "detrended_patch_mean_z": det_diag["c2a_patch_mean_z"],
                    "delta_patch_mean_z": _delta(
                        raw_diag["c2a_patch_mean_z"], det_diag["c2a_patch_mean_z"]
                    ),
                    "raw_patch_pass_rate": raw_diag["c2a_patch_pass_rate"],
                    "detrended_patch_pass_rate": det_diag["c2a_patch_pass_rate"],
                    "delta_patch_pass_rate": _delta(
                        raw_diag["c2a_patch_pass_rate"], det_diag["c2a_patch_pass_rate"]
                    ),
                    "raw_mwu_pass_rate": raw_diag["c2a_mwu_pass_rate"],
                    "detrended_mwu_pass_rate": det_diag["c2a_mwu_pass_rate"],
                    "raw_mean_cliffs_delta": raw_diag["c2a_mean_cliffs_delta"],
                    "detrended_mean_cliffs_delta": det_diag["c2a_mean_cliffs_delta"],
                },
                "connectivity": {
                    "raw_axis3_pass_rate": raw_diag["axis3_pass_rate"],
                    "detrended_axis3_pass_rate": det_diag["axis3_pass_rate"],
                    "delta_axis3_pass_rate": _delta(
                        raw_diag["axis3_pass_rate"], det_diag["axis3_pass_rate"]
                    ),
                    "raw_all_axes_pass_rate": raw_diag["conn_all_axes_pass_rate"],
                    "detrended_all_axes_pass_rate": det_diag["conn_all_axes_pass_rate"],
                    "delta_all_axes_pass_rate": _delta(
                        raw_diag["conn_all_axes_pass_rate"],
                        det_diag["conn_all_axes_pass_rate"],
                    ),
                },
            }
        )

    detrend_payload = {
        "harness_version": HARNESS_VERSION,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "eval_mode": "full",
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "pairs": detrend_pairs_out,
    }
    (runs_dir / "classical_detrend_ablation_tier1.json").write_text(
        json.dumps(detrend_payload, indent=2) + "\n",
        encoding="utf-8",
    )


def run_r1_to_r3_ablation(
    *,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
) -> dict[str, Any]:
    """Protocol §3.6 synthetic R1 -> R3 dev ablation on tier1_dev across 21 standard solvers."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)

    # Pre-load and degrade all 19 tier1_dev structures in memory (never mutates manifests/files).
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
    for solver_name in CLASSICAL_STANDARD_SOLVERS:
        spec = SOLVER_SPECS[solver_name]
        solver_obj, _ = load_solver(spec, base_dir=REPO_ROOT)

        # Load R1 reference from committed milestone full report
        r1_rep = EvaluationRunReport.model_validate_json(
            _milestone_report_path(solver_name).read_text(encoding="utf-8")
        )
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

        if n_failed == n_total:
            r3_compat = "incompatible"
        elif n_failed > 0:
            r3_compat = "partial"
        elif solver_name in R3_FALLBACK_SOLVERS:
            r3_compat = "fallback"
        else:
            r3_compat = "native"

        row = {
            "solver_name": solver_name,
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
            "r1_top5_any_overlap_rate": r1_ov.get("top5_any_overlap_rate"),
            "r3_top5_any_overlap_rate": r3_ov.get("top5_any_overlap_rate"),
            "r3_preformed_pr_auc": r3_agg["preformed"].get("mean_pr_auc"),
            "r3_cryptic_pr_auc": r3_agg["cryptic"].get("mean_pr_auc"),
            "r3_mean_runtime_sec": r3_agg.get("mean_runtime_sec"),
            "wall_sec": round(wall_sec, 2),
            "error_samples": error_samples,
        }
        solver_results.append(row)
        print(
            f"[R1->R3] {solver_name:30s} compat={r3_compat:12s} "
            f"ok={n_ok:2d}/{n_total} PR-AUC: {_fmt_metric(r1_pr)} -> {_fmt_metric(r3_pr)} "
            f"({_fmt_metric(row['delta_pr_auc'], signed=True)}) "
            f"AUROC: {_fmt_metric(r1_au)} -> {_fmt_metric(r3_au)} ({wall_sec:.1f}s)",
            flush=True,
        )

    payload = {
        "harness_version": HARNESS_VERSION,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "eval_mode": "full",
        "ablation": "synthetic_r1_to_r3_protocol_sec3_6",
        "manifest_sha256": manifest_sha,
        "beta": float(beta),
        "seed": int(seed),
        "n_targets": len(degraded_targets),
        "solvers": solver_results,
    }
    out_path = REPO_ROOT / "experiments" / "runs" / "classical_r1_to_r3_ablation_tier1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Classical Physics Baselines on tier1_dev.")
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=list(ALL_SOLVER_ORDER),
        default=list(ALL_SOLVER_ORDER),
        help="Subset of solvers to evaluate (default: all 29).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker processes for solver evaluation (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=DEFAULT_BETA,
        help="Inverse temperature beta for canonical GraphBundle (default: 0.5).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip solver evaluation if full + milestone JSONs already exist.",
    )
    parser.add_argument(
        "--only-compare",
        action="store_true",
        help="Only run evalpipe compare & detrending summary (requires existing run JSONs).",
    )
    parser.add_argument(
        "--only-r3",
        action="store_true",
        help="Only run Protocol §3.6 synthetic R1->R3 ablation.",
    )
    parser.add_argument(
        "--skip-compare",
        action="store_true",
        help="Skip comparison stage.",
    )
    parser.add_argument(
        "--skip-r3",
        action="store_true",
        help="Skip synthetic R1->R3 ablation stage.",
    )
    args = parser.parse_args(argv)

    if not args.only_compare and not args.only_r3:
        # Run covib_allatom_zigzag_fpocket sequentially (it already parallelizes internally)
        # and run the remaining solvers with the requested worker pool.
        solvers_to_run = list(args.solvers)
        heavy_solvers = [s for s in solvers_to_run if s == "covib_allatom_zigzag_fpocket"]
        pool_solvers = [s for s in solvers_to_run if s != "covib_allatom_zigzag_fpocket"]

        print(
            f"=== Classical Baselines tier1_dev (n=19, seed={args.seed}, beta={args.beta}, mode=full) ===",
            flush=True,
        )
        if pool_solvers:
            if args.workers <= 1 or len(pool_solvers) == 1:
                for name in pool_solvers:
                    res = _evaluate_one_solver(
                        name,
                        seed=args.seed,
                        beta=args.beta,
                        skip_existing=args.skip_existing,
                    )
                    print(
                        f"[EVAL] {res['solver_name']:32s} Track={res['track']} "
                        f"ok={res['n_evaluated']:2d} fail={res['n_failed']:2d} "
                        f"PR-AUC={_fmt_metric(res['mean_pr_auc'])} "
                        f"AUROC={_fmt_metric(res['mean_auroc'])} "
                        f"JI@5={_fmt_metric(res['mean_max_ji_top5'])} "
                        f"inv={res['invariance_passed']} ({res['wall_sec']}s)",
                        flush=True,
                    )
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    fut_map = {
                        ex.submit(
                            _evaluate_one_solver,
                            name,
                            seed=args.seed,
                            beta=args.beta,
                            skip_existing=args.skip_existing,
                        ): name
                        for name in pool_solvers
                    }
                    for fut in as_completed(fut_map):
                        res = fut.result()
                        print(
                            f"[EVAL] {res['solver_name']:32s} Track={res['track']} "
                            f"ok={res['n_evaluated']:2d} fail={res['n_failed']:2d} "
                            f"PR-AUC={_fmt_metric(res['mean_pr_auc'])} "
                            f"AUROC={_fmt_metric(res['mean_auroc'])} "
                            f"JI@5={_fmt_metric(res['mean_max_ji_top5'])} "
                            f"inv={res['invariance_passed']} ({res['wall_sec']}s)",
                            flush=True,
                        )

        for name in heavy_solvers:
            res = _evaluate_one_solver(
                name,
                seed=args.seed,
                beta=args.beta,
                skip_existing=args.skip_existing,
            )
            print(
                f"[EVAL] {res['solver_name']:32s} Track={res['track']} "
                f"ok={res['n_evaluated']:2d} fail={res['n_failed']:2d} "
                f"PR-AUC={_fmt_metric(res['mean_pr_auc'])} "
                f"AUROC={_fmt_metric(res['mean_auroc'])} "
                f"JI@5={_fmt_metric(res['mean_max_ji_top5'])} "
                f"inv={res['invariance_passed']} ({res['wall_sec']}s)",
                flush=True,
            )

    if not args.only_r3 and not args.skip_compare:
        print("=== Running evalpipe compare & detrending ablation ===", flush=True)
        run_comparisons(seed=args.seed)
        print("Comparison reports written.", flush=True)

    if not args.only_compare and not args.skip_r3:
        print("=== Running Protocol §3.6 Synthetic R1 -> R3 Dev Ablation ===", flush=True)
        run_r1_to_r3_ablation(seed=args.seed, beta=args.beta)
        print("Synthetic R1 -> R3 ablation written.", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
