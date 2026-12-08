"""ML/DL Allosteric Baselines benchmark runner on tier1_dev (n=19).

Executes all 11 ML/DL baseline solvers (8 core + 3 secondary) strictly sequentially
(24 GB RAM guard with ``gc.collect()`` between solvers) on locked ``tier1_dev`` with
certified ``evalpipe`` (``seed=42``, ``beta=0.5``, ``mode="full"``,
``verify_invariance=True``), runs native ``evalpipe compare`` (Full ``n=19`` and
per-model Zero-Leakage subsets via ``target_ids``), computes the Leaked-Only vs.
Clean inflation diagnostic, and runs the Protocol §3.6 synthetic ``R1 -> R3``
resolution degradation ablation.

NEVER reads or evaluates tier2a_checkpoint, tier2b_holdout, or tier3_challenge.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from allostery.classical._shared import degrade_structure_to_r3
from allostery.ml import (
    ML_CORE_SOLVERS,
    ML_SECONDARY_SOLVERS,
    ML_SOLVER_REGISTRY,
)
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
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "benchmarks" / "ml"

FPOCKET_BASELINE_PATH = (
    REPO_ROOT / "outputs" / "benchmarks" / "classical" / "stage1_fpocket_tier1_full.json"
)
PYKVFINDER_BASELINE_PATH = (
    REPO_ROOT / "outputs" / "benchmarks" / "classical" / "stage1_pykvfinder_tier1_full.json"
)

ALL_SOLVER_ORDER: tuple[str, ...] = tuple(ML_SOLVER_REGISTRY.keys())

SOLVER_SPECS: dict[str, str] = {
    name: f"allostery.ml:{cls.__name__}"
    for name, cls in ML_SOLVER_REGISTRY.items()
}


def _report_path(out_dir: Path, solver_name: str, mode: str = "full") -> Path:
    return out_dir / f"ml_{solver_name}_tier1_{mode}.json"


def _fmt_metric(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "   N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _evaluate_one_solver(
    solver_name: str,
    *,
    out_dir: Path,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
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
            "tier_group": "core" if solver_name in ML_CORE_SOLVERS else "secondary",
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
        verify_invariance=verify_invariance,
        base_dir=REPO_ROOT,
        solver_spec=spec,
        solver_sha256=solver_sha,
        output_path=out_path,
    )
    wall_sec = time.perf_counter() - t0

    # Integrity checks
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
        "tier_group": "core" if solver_name in ML_CORE_SOLVERS else "secondary",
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


def run_comparisons(
    *,
    out_dir: Path,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    solvers: list[str] | None = None,
) -> None:
    """Run native evalpipe compare (Full + Zero-Leakage) and leakage inflation diagnostic."""
    solver_list = list(solvers) if solvers else list(ALL_SOLVER_ORDER)
    cand_paths = [_report_path(out_dir, name, mode) for name in solver_list]

    for p in (FPOCKET_BASELINE_PATH, PYKVFINDER_BASELINE_PATH, *cand_paths):
        if not p.exists():
            raise FileNotFoundError(f"Missing required evaluation report: {p}")

    # 1. Full tier1_dev (n=19) comparisons vs fpocket and pykvfinder
    compare_runs(
        baseline_path=FPOCKET_BASELINE_PATH,
        candidate_paths=cand_paths,
        out_md=out_dir / "ml_compare_vs_fpocket_full.md",
        out_json=out_dir / "ml_compare_vs_fpocket_full.json",
        seed=seed,
    )
    compare_runs(
        baseline_path=PYKVFINDER_BASELINE_PATH,
        candidate_paths=cand_paths,
        out_md=out_dir / "ml_compare_vs_pykvfinder_full.md",
        out_json=out_dir / "ml_compare_vs_pykvfinder_full.json",
        seed=seed,
    )

    # 2. Per-model Zero-Leakage subsets (via native evalpipe compare target_ids)
    #    and Leaked-Only vs Clean inflation diagnostic
    _, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    fpocket_rep = EvaluationRunReport.model_validate_json(
        FPOCKET_BASELINE_PATH.read_text(encoding="utf-8")
    )

    zero_leakage_entries: list[dict[str, Any]] = []
    inflation_entries: list[dict[str, Any]] = []

    for solver_name in solver_list:
        rep_path = _report_path(out_dir, solver_name, mode)
        rep = EvaluationRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
        clean_targets = rep.solver_metadata.leakage_clean_targets
        all_target_ids = [r.target_id for r in rep.records]
        full_ov = rep.aggregate_summary.get("overall", {})

        if clean_targets is None:
            zero_leakage_entries.append(
                {
                    "solver_name": solver_name,
                    "tier_group": "core" if solver_name in ML_CORE_SOLVERS else "secondary",
                    "leakage_status": "undisclosed_split",
                    "n_total": len(all_target_ids),
                    "n_clean": None,
                    "n_leaked": None,
                    "clean_target_ids": None,
                    "vs_fpocket": None,
                    "vs_pykvfinder": None,
                }
            )
            inflation_entries.append(
                {
                    "solver_name": solver_name,
                    "tier_group": "core" if solver_name in ML_CORE_SOLVERS else "secondary",
                    "leakage_status": "undisclosed_split",
                    "n_total": len(all_target_ids),
                    "n_clean": None,
                    "n_leaked": None,
                    "full": {
                        "mean_pr_auc": full_ov.get("mean_pr_auc"),
                        "mean_auroc": full_ov.get("mean_auroc"),
                        "mean_max_ji_top5": full_ov.get("mean_max_ji_top5"),
                        "top5_hit_rate": full_ov.get("top5_hit_rate"),
                    },
                    "clean": None,
                    "leaked": None,
                    "inflation_leaked_minus_clean": None,
                    "full_minus_clean": None,
                }
            )
            continue

        clean_set = set(clean_targets)
        leaked_targets = [tid for tid in all_target_ids if tid not in clean_set]

        comp_fp = compare_runs(
            baseline_path=FPOCKET_BASELINE_PATH,
            candidate_paths=[rep_path],
            target_ids=list(clean_targets),
            seed=seed,
        )
        comp_kv = compare_runs(
            baseline_path=PYKVFINDER_BASELINE_PATH,
            candidate_paths=[rep_path],
            target_ids=list(clean_targets),
            seed=seed,
        )

        zero_leakage_entries.append(
            {
                "solver_name": solver_name,
                "tier_group": "core" if solver_name in ML_CORE_SOLVERS else "secondary",
                "leakage_status": "zero_leakage" if not leaked_targets else "partial_overlap",
                "n_total": len(all_target_ids),
                "n_clean": len(clean_targets),
                "n_leaked": len(leaked_targets),
                "clean_target_ids": list(clean_targets),
                "leaked_target_ids": leaked_targets,
                "vs_fpocket": comp_fp.comparisons[0].model_dump(mode="json"),
                "vs_pykvfinder": comp_kv.comparisons[0].model_dump(mode="json"),
            }
        )

        clean_records = [r for r in rep.records if r.target_id in clean_set]
        leaked_records = [r for r in rep.records if r.target_id not in clean_set]
        clean_agg, _ = _summarize_records(clean_records)
        clean_ov = clean_agg["overall"]

        fp_clean_agg, _ = _summarize_records(
            [r for r in fpocket_rep.records if r.target_id in clean_set]
        )
        fp_clean_ov = fp_clean_agg["overall"]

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

        clean_m = _extract_metrics(clean_ov)
        full_m = _extract_metrics(full_ov)
        leaked_m: dict[str, Any] | None = None
        fp_leaked_m: dict[str, Any] | None = None
        inflation_diff: dict[str, float | None] | None = None
        fp_diff: dict[str, float | None] | None = None

        if leaked_records:
            leaked_agg, _ = _summarize_records(leaked_records)
            leaked_m = _extract_metrics(leaked_agg["overall"])
            inflation_diff = _diff_metrics(leaked_m, clean_m)

            fp_leaked_agg, _ = _summarize_records(
                [r for r in fpocket_rep.records if r.target_id not in clean_set]
            )
            fp_leaked_m = _extract_metrics(fp_leaked_agg["overall"])
            fp_diff = _diff_metrics(fp_leaked_m, _extract_metrics(fp_clean_ov))

        inflation_entries.append(
            {
                "solver_name": solver_name,
                "tier_group": "core" if solver_name in ML_CORE_SOLVERS else "secondary",
                "leakage_status": "zero_leakage" if not leaked_targets else "partial_overlap",
                "n_total": len(all_target_ids),
                "n_clean": len(clean_targets),
                "n_leaked": len(leaked_targets),
                "clean_target_ids": list(clean_targets),
                "leaked_target_ids": leaked_targets,
                "full": full_m,
                "clean": clean_m,
                "leaked": leaked_m,
                "inflation_leaked_minus_clean": inflation_diff,
                "full_minus_clean": _diff_metrics(full_m, clean_m),
                "fpocket_control_clean": _extract_metrics(fp_clean_ov),
                "fpocket_control_leaked": fp_leaked_m,
                "fpocket_control_leaked_minus_clean": fp_diff,
            }
        )

    ts_now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    zero_leakage_payload = {
        "harness_version": HARNESS_VERSION,
        "timestamp_utc": ts_now,
        "tier": LOCKED_TIER,
        "eval_mode": mode,
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "baselines": {
            "fpocket": str(FPOCKET_BASELINE_PATH.relative_to(REPO_ROOT)),
            "pykvfinder": str(PYKVFINDER_BASELINE_PATH.relative_to(REPO_ROOT)),
        },
        "models": zero_leakage_entries,
    }
    (out_dir / "ml_compare_zero_leakage.json").write_text(
        json.dumps(zero_leakage_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    inflation_payload = {
        "harness_version": HARNESS_VERSION,
        "timestamp_utc": ts_now,
        "tier": LOCKED_TIER,
        "eval_mode": mode,
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "models": inflation_entries,
    }
    (out_dir / "ml_leakage_inflation_tier1.json").write_text(
        json.dumps(inflation_payload, indent=2) + "\n",
        encoding="utf-8",
    )


def run_r1_to_r3_ablation(
    *,
    out_dir: Path,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    solvers: list[str] | None = None,
) -> dict[str, Any]:
    """Protocol §3.6 synthetic R1 -> R3 dev ablation on tier1_dev across ML/DL baselines."""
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

        if n_failed == n_total:
            r3_compat = "incompatible"
        elif n_failed > 0:
            r3_compat = "partial"
        else:
            r3_compat = "native"

        row = {
            "solver_name": solver_name,
            "tier_group": "core" if solver_name in ML_CORE_SOLVERS else "secondary",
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
            f"[R1->R3] {solver_name:22s} compat={r3_compat:12s} "
            f"ok={n_ok:2d}/{n_total} PR-AUC: {_fmt_metric(r1_pr)} -> {_fmt_metric(r3_pr)} "
            f"({_fmt_metric(row['delta_pr_auc'], signed=True)}) "
            f"AUROC: {_fmt_metric(r1_au)} -> {_fmt_metric(r3_au)} ({wall_sec:.1f}s)",
            flush=True,
        )

        del solver_obj, r1_rep, r3_records
        gc.collect()

    payload = {
        "harness_version": HARNESS_VERSION,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ML/DL Baselines sequentially on tier1_dev (24 GB RAM safe)."
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=list(ALL_SOLVER_ORDER),
        default=list(ALL_SOLVER_ORDER),
        help="Subset of ML/DL solvers to evaluate (default: all 11).",
    )
    parser.add_argument(
        "--mode",
        choices=["fast", "full"],
        default="full",
        help="Evaluation mode (default: full).",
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
        "--verify-invariance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run SE(3)+permutation invariance check (default: True).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for raw ML benchmark JSONs (default: outputs/benchmarks/ml).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip solver evaluation if output JSON already exists.",
    )
    parser.add_argument(
        "--run-compare",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run native evalpipe compare (Full + Zero-Leakage) & leakage inflation diagnostic.",
    )
    parser.add_argument(
        "--run-r1-to-r3",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run Protocol §3.6 synthetic R1 -> R3 degradation ablation.",
    )
    parser.add_argument(
        "--only-compare",
        action="store_true",
        help="Skip evaluation and run only native evalpipe compare + leakage diagnostic.",
    )
    parser.add_argument(
        "--only-r3",
        action="store_true",
        help="Skip evaluation and run only synthetic R1 -> R3 ablation.",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    solvers_to_run = list(args.solvers)

    if not args.only_compare and not args.only_r3:
        print(
            f"=== ML/DL Baselines tier1_dev (n=19, seed={args.seed}, beta={args.beta}, "
            f"mode={args.mode}, verify_invariance={args.verify_invariance}) ===",
            flush=True,
        )
        print(
            f"Core ({len(ML_CORE_SOLVERS)}): {', '.join(ML_CORE_SOLVERS)}",
            flush=True,
        )
        print(
            f"Secondary ({len(ML_SECONDARY_SOLVERS)}): {', '.join(ML_SECONDARY_SOLVERS)}",
            flush=True,
        )
        for idx, name in enumerate(solvers_to_run, start=1):
            res = _evaluate_one_solver(
                name,
                out_dir=out_dir,
                mode=args.mode,
                seed=args.seed,
                beta=args.beta,
                verify_invariance=args.verify_invariance,
                skip_existing=args.skip_existing,
            )
            print(
                f"[{idx:2d}/{len(solvers_to_run)}] {res['solver_name']:20s} "
                f"({res['tier_group']:9s}) ok={res['n_evaluated']:2d} fail={res['n_failed']:2d} "
                f"PR-AUC={_fmt_metric(res['mean_pr_auc'])} "
                f"AUROC={_fmt_metric(res['mean_auroc'])} "
                f"JI@5={_fmt_metric(res['mean_max_ji_top5'])} "
                f"Hit@5={_fmt_metric(res['top5_hit_rate'])} "
                f"inv={res['invariance_passed']} ({res['wall_sec']}s)",
                flush=True,
            )

    if args.only_compare or args.run_compare:
        print("=== Running native evalpipe compare (Full + Zero-Leakage) ===", flush=True)
        run_comparisons(
            out_dir=out_dir,
            mode=args.mode,
            seed=args.seed,
            solvers=solvers_to_run,
        )
        print("Comparison & leakage inflation reports written.", flush=True)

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

    return 0


if __name__ == "__main__":
    sys.exit(main())
