"""Classical Physics Baselines benchmark runner on tier1_dev (n=25) & aux_rigid_negatives (n=14).

Executes all 27 classical/control baseline solvers (2 sanity controls + 11 Track A + 14 Track B
Pure Classical) strictly on locked ``tier1_dev`` with certified ``evalpipe`` (``seed=42``,
``beta=0.5``, ``mode="full"``, ``verify_invariance=True``, ``timeout_sec=7200.0``,
``stall_timeout_sec=300.0``).

Uses native ``evalpipe.runner.evaluate_specificity`` (Within-Protein ``Z_spatial`` for
unseeded + ``N/A`` primary & pseudo-seed diagnostic for seeded solvers) and passes both
within-paradigm ``holm_family_size`` and ``global_holm_family_size=48`` on all
``compare_runs`` calls.

Writes bulky raw evaluation reports strictly to gitignored ``outputs/benchmarks/classical/``
(NEVER to ``experiments/runs/``) and distills compact ``<= 250 KB`` summary, comparison,
and ablation JSONs into ``experiments/results/classical_tier1_*.json``.

NEVER reads or evaluates ``tier2_holdout.json`` or ``tier3_challenge.json``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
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
from evalpipe.contract import EvaluationRunReport, SolverOutput, SpecificityReport
from evalpipe.hygiene import load_and_clean_structure
from evalpipe.runner import (
    HARNESS_VERSION,
    _entry_seq_bounds,
    _evaluate_single_target,
    _load_and_verify_tier_manifest,
    _summarize_records,
    evaluate_solver,
    evaluate_specificity,
    load_solver,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCKED_TIER = "tier1_dev"
RIGID_NEG_TIER = "aux_rigid_negatives"
DEFAULT_SEED = 42
DEFAULT_BETA = 0.5
DEFAULT_TIMEOUT_SEC = 7200.0
DEFAULT_STALL_TIMEOUT_SEC = 300.0
GLOBAL_HOLM_FAMILY_SIZE = 48  # 25 Classical + 3 Trad ML + 13 Pure DL + 7 Hybrid (+ 2 Controls = 50 total)

RAW_OUT_DIR = REPO_ROOT / "outputs" / "benchmarks" / "classical"
RAW_RUNS_DIR = RAW_OUT_DIR / "runs"
RESULTS_DIR = REPO_ROOT / "experiments" / "results"

R3_FALLBACK_SOLVERS: frozenset[str] = frozenset(
    {
        "bond_to_bond_bagpype",
        "essa_prody",
        "ohm",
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
    return RAW_RUNS_DIR / f"{solver_name}_tier1_full.json"


def _rigid_neg_report_path(solver_name: str) -> Path:
    return RAW_OUT_DIR / "rigid_negatives" / f"{solver_name}_rigid_neg.json"


def _fmt_metric(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "   N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _git_commit_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _compute_auroc_binary(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact rank-based AUROC separating positive scores from negative scores."""
    if not pos_scores or not neg_scores:
        return None
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    # Pairwise comparison with 0.5 credit for ties
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def _stall_kwargs(fn: Any, stall_timeout_sec: float) -> dict[str, Any]:
    if "stall_timeout_sec" in inspect.signature(fn).parameters:
        return {"stall_timeout_sec": stall_timeout_sec}
    return {}


def _evaluate_one_solver(
    solver_name: str,
    *,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Evaluate a single solver on v1.2 tier1_dev (mode='full', verify_invariance=True)."""
    full_path = _full_report_path(solver_name)
    full_path.parent.mkdir(parents=True, exist_ok=True)

    if skip_existing and full_path.exists():
        rep = EvaluationRunReport.model_validate_json(full_path.read_text(encoding="utf-8"))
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
        timeout_sec=timeout_sec,
        verify_invariance=True,
        base_dir=REPO_ROOT,
        solver_spec=spec,
        solver_sha256=solver_sha,
        output_path=full_path,
        **_stall_kwargs(evaluate_solver, stall_timeout_sec),
    )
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
    non_blind = [r for r in report.records if r.stratum not in ("blind", "rigid_negative")]
    c2a_z: list[float] = []
    c2a_emp_pass = 0
    c2a_patch_z: list[float] = []
    c2a_patch_pass = 0
    c2a_patch_p: list[float] = []
    c2a_iid_p: list[float] = []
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
            if p_emp is not None and np.isfinite(p_emp):
                c2a_iid_p.append(float(p_emp))
                if float(p_emp) < 0.05:
                    c2a_emp_pass += 1
            pz = rec.control2a.get("patch_z_score")
            if pz is not None and np.isfinite(pz):
                c2a_patch_z.append(float(pz))
            p_patch = rec.control2a.get("p_empirical_contiguous_patch")
            if p_patch is not None and np.isfinite(p_patch):
                c2a_patch_p.append(float(p_patch))
                if float(p_patch) < 0.05:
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
        "c2a_iid_mean_p": float(np.mean(c2a_iid_p)) if c2a_iid_p else None,
        "c2a_emp_pass_rate": (c2a_emp_pass / c2a_total) if c2a_total else None,
        "c2a_patch_mean_z": float(np.mean(c2a_patch_z)) if c2a_patch_z else None,
        "c2a_patch_mean_p": float(np.mean(c2a_patch_p)) if c2a_patch_p else None,
        "c2a_patch_pass_count": c2a_patch_pass,
        "c2a_patch_pass_rate": (c2a_patch_pass / c2a_total) if c2a_total else None,
        "c2a_mwu_pass_rate": (c2a_mwu_pass / c2a_total) if c2a_total else None,
        "c2a_mean_cliffs_delta": float(np.mean(c2a_cliffs)) if c2a_cliffs else None,
        "conn_n": conn_total,
        "conn_all_axes_pass_rate": (conn_all_pass / conn_total) if conn_total else None,
        "axis3_pass_rate": (axis3_pass / conn_total) if conn_total else None,
        "axis3_mean_rho": float(np.mean(axis3_rho)) if axis3_rho else None,
    }


def run_comparisons(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run pre-registered evalpipe compare families and detrending ablation."""
    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)

    # Family 1: Track A (m=11) vs random_noise
    comp_ta_rand = compare_runs(
        baseline_path=_full_report_path("random_noise"),
        candidate_paths=[_full_report_path(name) for name in CLASSICAL_TRACK_A_SOLVERS],
        holm_family_size=len(CLASSICAL_TRACK_A_SOLVERS),
        global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
        out_md=RAW_OUT_DIR / "track_a_vs_random.md",
        out_json=RAW_OUT_DIR / "track_a_vs_random.json",
        seed=seed,
    )

    # Family 2: Track A (m=11) vs naive_proximity
    comp_ta_prox = compare_runs(
        baseline_path=_full_report_path("naive_proximity"),
        candidate_paths=[_full_report_path(name) for name in CLASSICAL_TRACK_A_SOLVERS],
        holm_family_size=len(CLASSICAL_TRACK_A_SOLVERS),
        global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
        out_md=RAW_OUT_DIR / "track_a_vs_proximity.md",
        out_json=RAW_OUT_DIR / "track_a_vs_proximity.json",
        seed=seed,
    )

    # Family 3: Track B Pure Classical (m=14 non-anchor) vs fpocket_volume
    tb_non_anchor = [s for s in CLASSICAL_TRACK_B_SOLVERS if s != "fpocket_volume"]
    comp_tb_fpvol = compare_runs(
        baseline_path=_full_report_path("fpocket_volume"),
        candidate_paths=[_full_report_path(name) for name in tb_non_anchor],
        holm_family_size=len(tb_non_anchor),
        global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
        out_md=RAW_OUT_DIR / "track_b_vs_fpocket_volume.md",
        out_json=RAW_OUT_DIR / "track_b_vs_fpocket_volume.json",
        seed=seed,
    )

    # Family 4: Track B Pure Classical (m=15) vs random_noise
    comp_tb_rand = compare_runs(
        baseline_path=_full_report_path("random_noise"),
        candidate_paths=[_full_report_path(name) for name in CLASSICAL_TRACK_B_SOLVERS],
        holm_family_size=len(CLASSICAL_TRACK_B_SOLVERS),
        global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
        out_md=RAW_OUT_DIR / "track_b_vs_random.md",
        out_json=RAW_OUT_DIR / "track_b_vs_random.json",
        seed=seed,
    )

    # Raw vs. Distance-Detrended paired ablation (6 pairs)
    detrend_pairs_out: list[dict[str, Any]] = []
    for raw_name, det_name in CLASSICAL_DETRENDED_PAIRS:
        raw_path = _full_report_path(raw_name)
        det_path = _full_report_path(det_name)
        raw_rep = EvaluationRunReport.model_validate_json(raw_path.read_text(encoding="utf-8"))
        det_rep = EvaluationRunReport.model_validate_json(det_path.read_text(encoding="utf-8"))
        comp_rep = compare_runs(
            baseline_path=raw_path,
            candidate_paths=[det_path],
            holm_family_size=len(CLASSICAL_DETRENDED_PAIRS),
            global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
            seed=seed,
        )
        pair_comp = comp_rep.comparisons[0]
        raw_diag = _extract_control2a_and_conn_stats(raw_rep)
        det_diag = _extract_control2a_and_conn_stats(det_rep)

        def _delta(a: float | None, b: float | None) -> float | None:
            return float(b - a) if (a is not None and b is not None) else None

        pr_gate = (pair_comp.neutral_superiority_gate or {}).get("pr_auc_gate") or {}
        pr_wilc = pr_gate.get("wilcoxon") or {}
        detrend_pairs_out.append(
            {
                "raw_solver": raw_name,
                "detrended_solver": det_name,
                "track": raw_rep.solver_metadata.track,
                "n_paired_targets": pair_comp.n_paired_targets,
                "raw_mean_pr_auc": round(pair_comp.mean_pr_auc_baseline, 6),
                "detrended_mean_pr_auc": round(pair_comp.mean_pr_auc_candidate, 6),
                "delta_pr_auc": round(pair_comp.delta_pr_auc, 6),
                "p_wilcoxon_pr_auc": pr_wilc.get("p_two_sided"),
                "p_holm_pr_auc": pr_gate.get("p_holm"),
                "raw_mean_auroc": round(pair_comp.mean_auroc_baseline, 6),
                "detrended_mean_auroc": round(pair_comp.mean_auroc_candidate, 6),
                "delta_auroc": round(pair_comp.delta_auroc, 6),
                "raw_mean_max_ji_top5": round(pair_comp.mean_max_ji_top5_baseline, 6),
                "detrended_mean_max_ji_top5": round(pair_comp.mean_max_ji_top5_candidate, 6),
                "delta_max_ji_top5": round(pair_comp.delta_max_ji_top5, 6),
                "verdict": pair_comp.verdict,
                "control2a": {
                    "raw_patch_mean_z": raw_diag["c2a_patch_mean_z"],
                    "detrended_patch_mean_z": det_diag["c2a_patch_mean_z"],
                    "delta_patch_mean_z": _delta(
                        raw_diag["c2a_patch_mean_z"], det_diag["c2a_patch_mean_z"]
                    ),
                    "raw_patch_pass_rate": raw_diag["c2a_patch_pass_rate"],
                    "detrended_patch_pass_rate": det_diag["c2a_patch_pass_rate"],
                },
                "connectivity": {
                    "raw_axis3_pass_rate": raw_diag["axis3_pass_rate"],
                    "detrended_axis3_pass_rate": det_diag["axis3_pass_rate"],
                    "raw_all_axes_pass_rate": raw_diag["conn_all_axes_pass_rate"],
                    "detrended_all_axes_pass_rate": det_diag["conn_all_axes_pass_rate"],
                },
            }
        )

    def _compact_comp(rep: Any) -> list[dict[str, Any]]:
        rows = []
        for c in rep.comparisons:
            pr_g = (c.neutral_superiority_gate or {}).get("pr_auc_gate") or {}
            pr_w = pr_g.get("wilcoxon") or {}
            pr_ci = pr_g.get("bca_ci") or {}
            au_g = (c.neutral_superiority_gate or {}).get("auroc_gate") or {}
            au_w = au_g.get("wilcoxon") or {}
            rows.append(
                {
                    "candidate_solver": c.candidate_name,
                    "baseline_solver": c.baseline_name,
                    "n_paired_targets": c.n_paired_targets,
                    "n_family_tests": c.n_family_tests,
                    "global_holm_family_size": c.global_holm_family_size,
                    "global_p_holm_pr_auc": c.global_p_holm_pr_auc,
                    "global_p_holm_auroc": c.global_p_holm_auroc,
                    "mean_pr_auc_candidate": round(c.mean_pr_auc_candidate, 6),
                    "mean_pr_auc_baseline": round(c.mean_pr_auc_baseline, 6),
                    "delta_pr_auc": round(c.delta_pr_auc, 6),
                    "ci95_pr_auc": (
                        [round(float(pr_ci["ci_low"]), 6), round(float(pr_ci["ci_high"]), 6)]
                        if "ci_low" in pr_ci and "ci_high" in pr_ci
                        else None
                    ),
                    "r_rb_pr_auc": round(float(pr_g["r_rb"]), 6) if pr_g.get("r_rb") is not None else None,
                    "p_wilcoxon_pr_auc": pr_w.get("p_two_sided"),
                    "p_holm_pr_auc": pr_g.get("p_holm"),
                    "mean_auroc_candidate": round(c.mean_auroc_candidate, 6),
                    "delta_auroc": round(c.delta_auroc, 6),
                    "p_wilcoxon_auroc": au_w.get("p_two_sided"),
                    "p_holm_auroc": au_g.get("p_holm"),
                    "mean_max_ji_top5_candidate": round(c.mean_max_ji_top5_candidate, 6),
                    "delta_max_ji_top5": round(c.delta_max_ji_top5, 6),
                    "verdict": c.verdict,
                    "parity_status": c.parity_status,
                    "seed_parity": c.seed_parity,
                    "ml_parity": c.ml_parity,
                }
            )
        return rows

    comparisons_payload = {
        "schema_version": "2.0.0",
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "eval_mode": "full",
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "families": {
            "track_a_vs_random_noise": {
                "m": len(CLASSICAL_TRACK_A_SOLVERS),
                "baseline": "random_noise",
                "comparisons": _compact_comp(comp_ta_rand),
            },
            "track_a_vs_naive_proximity": {
                "m": len(CLASSICAL_TRACK_A_SOLVERS),
                "baseline": "naive_proximity",
                "comparisons": _compact_comp(comp_ta_prox),
            },
            "track_b_vs_fpocket_volume": {
                "m": len(tb_non_anchor),
                "baseline": "fpocket_volume",
                "comparisons": _compact_comp(comp_tb_fpvol),
            },
            "track_b_vs_random_noise": {
                "m": len(CLASSICAL_TRACK_B_SOLVERS),
                "baseline": "random_noise",
                "comparisons": _compact_comp(comp_tb_rand),
            },
        },
        "detrending_ablation_pairs": detrend_pairs_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "classical_tier1_comparisons.json").write_text(
        json.dumps(comparisons_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return comparisons_payload


def run_r1_to_r3_ablation(
    *,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
) -> dict[str, Any]:
    """Protocol §3.6 synthetic R1 -> R3 dev ablation on v1.2 tier1_dev (n=25)."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)

    degraded_targets: list[tuple[Any, Any, Any]] = []
    for entry in manifest.entries:
        cif_path = REPO_ROOT / entry.apo_cif_path
        min_seq, max_seq = _entry_seq_bounds(entry)
        struct_r1 = load_and_clean_structure(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        struct_r3, graph_r3 = degrade_structure_to_r3(struct_r1, beta=beta)
        degraded_targets.append((entry, struct_r3, graph_r3))

    solver_results: list[dict[str, Any]] = []
    for solver_name in CLASSICAL_STANDARD_SOLVERS:
        spec = SOLVER_SPECS[solver_name]
        solver_obj, _ = load_solver(spec, base_dir=REPO_ROOT)

        r1_rep = EvaluationRunReport.model_validate_json(
            _full_report_path(solver_name).read_text(encoding="utf-8")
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
            "r3_policy": solver_obj.metadata.r3_policy,
            "r3_compatibility": r3_compat,
            "n_targets_total": n_total,
            "r1_n_failed": r1_rep.n_failed,
            "r3_n_ok": n_ok,
            "r3_n_failed": n_failed,
            "r3_failure_rate": round(n_failed / n_total, 4) if n_total else 0.0,
            "r1_mean_pr_auc": round(r1_pr, 6) if r1_pr is not None else None,
            "r3_mean_pr_auc": round(r3_pr, 6) if r3_pr is not None else None,
            "delta_pr_auc": (
                round(float(r3_pr - r1_pr), 6) if (r1_pr is not None and r3_pr is not None) else None
            ),
            "r1_mean_auroc": round(r1_au, 6) if r1_au is not None else None,
            "r3_mean_auroc": round(r3_au, 6) if r3_au is not None else None,
            "delta_auroc": (
                round(float(r3_au - r1_au), 6) if (r1_au is not None and r3_au is not None) else None
            ),
            "r1_mean_max_ji_top5": round(r1_ji, 6) if r1_ji is not None else None,
            "r3_mean_max_ji_top5": round(r3_ji, 6) if r3_ji is not None else None,
            "delta_max_ji_top5": (
                round(float(r3_ji - r1_ji), 6) if (r1_ji is not None and r3_ji is not None) else None
            ),
            "r3_preformed_pr_auc": (
                round(r3_agg["preformed"]["mean_pr_auc"], 6)
                if r3_agg["preformed"].get("mean_pr_auc") is not None
                else None
            ),
            "r3_cryptic_pr_auc": (
                round(r3_agg["cryptic"]["mean_pr_auc"], 6)
                if r3_agg["cryptic"].get("mean_pr_auc") is not None
                else None
            ),
            "wall_sec": round(wall_sec, 2),
            "error_samples": error_samples,
        }
        solver_results.append(row)
        print(
            f"[R1->R3] {solver_name:30s} compat={r3_compat:12s} "
            f"ok={n_ok:2d}/{n_total} PR-AUC: {_fmt_metric(r1_pr)} -> {_fmt_metric(r3_pr)} "
            f"({_fmt_metric(row['delta_pr_auc'], signed=True)}) ({wall_sec:.1f}s)",
            flush=True,
        )

    payload = {
        "harness_version": HARNESS_VERSION,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "ablation": "synthetic_r1_to_r3_protocol_sec3_6",
        "manifest_sha256": manifest_sha,
        "beta": float(beta),
        "seed": int(seed),
        "n_targets": len(degraded_targets),
        "solvers": solver_results,
    }
    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_OUT_DIR / "classical_r1_to_r3_ablation.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def run_rigid_negatives_calibration(
    *,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_spatial_permutations: int = 50,
) -> dict[str, Any]:
    """Evaluate classical standard solvers + controls via native evalpipe evaluate_specificity (H-02)."""
    _, rn_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, RIGID_NEG_TIER)
    solvers_to_eval = ("random_noise", "naive_proximity", *CLASSICAL_STANDARD_SOLVERS)
    rows: list[dict[str, Any]] = []

    for solver_name in solvers_to_eval:
        spec = SOLVER_SPECS[solver_name]
        solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
        rn_path = _rigid_neg_report_path(solver_name)
        rn_path.parent.mkdir(parents=True, exist_ok=True)

        sp_rep: SpecificityReport = evaluate_specificity(
            solver_obj,
            positive_tier=LOCKED_TIER,
            negative_tier=RIGID_NEG_TIER,
            beta=beta,
            seed=seed,
            timeout_sec=timeout_sec,
            n_spatial_permutations=n_spatial_permutations,
            base_dir=REPO_ROOT,
            solver_spec=spec,
            solver_sha256=solver_sha,
            output_path=rn_path,
            **_stall_kwargs(evaluate_specificity, stall_timeout_sec),
        )

        row = {
            "solver_name": solver_name,
            "taxonomy_group": sp_rep.solver_metadata.taxonomy_group,
            "track": sp_rep.solver_metadata.track,
            "uses_orthosteric_seed": sp_rep.solver_metadata.uses_orthosteric_seed,
            "status": sp_rep.status,
            "reason": sp_rep.reason,
            "n_rigid_negatives": sp_rep.n_negative_total,
            "n_rn_failed": sp_rep.n_negative_failed,
            "n_positive_total": sp_rep.n_positive_total,
            "n_positive_failed": sp_rep.n_positive_failed,
            "z_spatial_sep_auroc": sp_rep.z_spatial_sep_auroc,
            "size_residualized_sep_auroc": sp_rep.size_residualized_sep_auroc,
            "raw_top1_sep_auroc_confounded_diagnostic": sp_rep.raw_top1_sep_auroc_confounded_diagnostic,
            "adaptive_z_threshold": sp_rep.adaptive_z_threshold,
            "threshold_source": sp_rep.adaptive_threshold_source,
            "adaptive_false_alarm_rate": sp_rep.adaptive_far,
            "n_false_alarms": sp_rep.n_false_alarms,
            "pseudo_seed_diagnostic": sp_rep.pseudo_seed_diagnostic,
        }
        rows.append(row)
        print(
            f"[SPEC] {solver_name:28s} status={sp_rep.status:28s} "
            f"Z_spatial_AUROC={_fmt_metric(sp_rep.z_spatial_sep_auroc)} "
            f"FAR={_fmt_metric(sp_rep.adaptive_far)}",
            flush=True,
        )

    payload = {
        "schema_version": "2.0.0",
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "positive_tier": LOCKED_TIER,
        "tier": RIGID_NEG_TIER,
        "manifest_sha256": rn_sha,
        "seed": int(seed),
        "beta": float(beta),
        "n_spatial_permutations": int(n_spatial_permutations),
        "n_targets": 14,
        "solvers": rows,
    }
    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_OUT_DIR / "rigid_negatives_classical.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def distill_compact_results(
    *,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Distill compact <= 250 KB summary and ablation JSONs into experiments/results/."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    entry_map = {e.target_id: e for e in manifest.entries}
    n_targets = len(manifest.entries)
    n_cryptic = sum(1 for e in manifest.entries if e.stratum == "cryptic")
    n_preformed = sum(1 for e in manifest.entries if e.stratum == "preformed")
    n_oligo = sum(1 for e in manifest.entries if len(e.apo_chains) > 1)
    n_mono = n_targets - n_oligo
    ref_rep = EvaluationRunReport.model_validate_json(
        _full_report_path("random_noise").read_text(encoding="utf-8")
    )
    n_r3 = sum(1 for r in ref_rep.records if r.resolution_tier == "R3")
    n_r1 = n_targets - n_r3
    clusters = {e.homolog_cluster or e.target_id for e in manifest.entries}

    solvers_summary: dict[str, Any] = {}
    for solver_name in ALL_SOLVER_ORDER:
        rep = EvaluationRunReport.model_validate_json(
            _full_report_path(solver_name).read_text(encoding="utf-8")
        )
        ov = rep.aggregate_summary.get("overall", {})
        pr_ov = rep.aggregate_summary.get("preformed", {})
        cr_ov = rep.aggregate_summary.get("cryptic", {})
        diag = _extract_control2a_and_conn_stats(rep)

        oligo_recs = [r for r in rep.records if len(entry_map[r.target_id].apo_chains) > 1]
        mono_recs = [r for r in rep.records if len(entry_map[r.target_id].apo_chains) <= 1]
        oligo_agg, _ = _summarize_records(oligo_recs)
        mono_agg, _ = _summarize_records(mono_recs)

        inv = rep.invariance_check or {}
        meta = rep.solver_metadata
        total_rt = sum(float(r.runtime_sec) for r in rep.records)
        solvers_summary[solver_name] = {
            "track": meta.track,
            "taxonomy_group": meta.taxonomy_group,
            "family": meta.family,
            "uses_external_ml": meta.uses_external_ml,
            "uses_custom_graph": meta.uses_custom_graph,
            "uses_orthosteric_seed": meta.uses_orthosteric_seed,
            "r3_policy": meta.r3_policy,
            "uses_se3_canonicalization": meta.uses_se3_canonicalization,
            "invariance_passed": inv.get("passed"),
            "invariance_max_drift": inv.get("max_abs_score_drift"),
            "n_evaluated": rep.n_evaluated,
            "n_failed": rep.n_failed,
            "runtime_total_s": round(total_rt, 4),
            "runtime_mean_s": round(total_rt / max(len(rep.records), 1), 4),
            "mean_pr_auc": round(ov["mean_pr_auc"], 6) if ov.get("mean_pr_auc") is not None else None,
            "median_pr_auc": (
                round(ov["median_pr_auc"], 6) if ov.get("median_pr_auc") is not None else None
            ),
            "mean_auroc": round(ov["mean_auroc"], 6) if ov.get("mean_auroc") is not None else None,
            "mean_max_ji_at_5": (
                round(ov["mean_max_ji_top5"], 6) if ov.get("mean_max_ji_top5") is not None else None
            ),
            "top5_hit_rate_ji025": (
                round(ov["top5_hit_rate"], 6) if ov.get("top5_hit_rate") is not None else None
            ),
            "top5_hit_rate_ji000": (
                round(ov["top5_any_overlap_rate"], 6)
                if ov.get("top5_any_overlap_rate") is not None
                else None
            ),
            "dca_hit_4a_rate": (
                round(ov["dca_hit_4a_rate"], 6) if ov.get("dca_hit_4a_rate") is not None else None
            ),
            "dcc_hit_10a_rate": (
                round(ov["dcc_hit_10a_rate"], 6) if ov.get("dcc_hit_10a_rate") is not None else None
            ),
            "cryptic_pr_auc": (
                round(cr_ov["mean_pr_auc"], 6) if cr_ov.get("mean_pr_auc") is not None else None
            ),
            "cryptic_auroc": (
                round(cr_ov["mean_auroc"], 6) if cr_ov.get("mean_auroc") is not None else None
            ),
            "preformed_pr_auc": (
                round(pr_ov["mean_pr_auc"], 6) if pr_ov.get("mean_pr_auc") is not None else None
            ),
            "preformed_auroc": (
                round(pr_ov["mean_auroc"], 6) if pr_ov.get("mean_auroc") is not None else None
            ),
            "oligomeric_pr_auc": (
                round(oligo_agg["overall"]["mean_pr_auc"], 6)
                if oligo_agg["overall"].get("mean_pr_auc") is not None
                else None
            ),
            "monomeric_pr_auc": (
                round(mono_agg["overall"]["mean_pr_auc"], 6)
                if mono_agg["overall"].get("mean_pr_auc") is not None
                else None
            ),
            "c2a_patch_mean_z": (
                round(diag["c2a_patch_mean_z"], 6) if diag["c2a_patch_mean_z"] is not None else None
            ),
            "c2a_patch_pass_count": diag["c2a_patch_pass_count"],
            "c2a_patch_pass_rate": (
                round(diag["c2a_patch_pass_rate"], 6)
                if diag["c2a_patch_pass_rate"] is not None
                else None
            ),
            "axis3_pass_rate": (
                round(diag["axis3_pass_rate"], 6) if diag["axis3_pass_rate"] is not None else None
            ),
            "conn_all_axes_pass_rate": (
                round(diag["conn_all_axes_pass_rate"], 6)
                if diag["conn_all_axes_pass_rate"] is not None
                else None
            ),
        }

    # Identify Track B Pure Classical #1 leader
    tb_ranked = sorted(
        CLASSICAL_TRACK_B_SOLVERS,
        key=lambda s: solvers_summary[s]["mean_pr_auc"] or -1.0,
        reverse=True,
    )
    tb_leader = tb_ranked[0]

    summary_payload = {
        "schema_version": "2.0.0",
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "mode": "full",
        "n_targets": n_targets,
        "n_eff_clusters": len(clusters),
        "n_cryptic": n_cryptic,
        "n_preformed": n_preformed,
        "n_oligomeric": n_oligo,
        "n_monomeric": n_mono,
        "n_r1_all_atom": n_r1,
        "n_r3_ca_only": n_r3,
        "beta": float(beta),
        "seed": int(seed),
        "timeout_sec": DEFAULT_TIMEOUT_SEC,
        "manifest_sha256": manifest_sha,
        "n_solvers": len(ALL_SOLVER_ORDER),
        "track_b_pure_classical_leader": {
            "solver_name": tb_leader,
            "mean_pr_auc": solvers_summary[tb_leader]["mean_pr_auc"],
            "mean_auroc": solvers_summary[tb_leader]["mean_auroc"],
            "mean_max_ji_at_5": solvers_summary[tb_leader]["mean_max_ji_at_5"],
        },
        "solvers": solvers_summary,
    }

    r3_path = RAW_OUT_DIR / "classical_r1_to_r3_ablation.json"
    rn_path = RAW_OUT_DIR / "rigid_negatives_classical.json"
    r3_data = json.loads(r3_path.read_text(encoding="utf-8")) if r3_path.exists() else {}
    rn_data = json.loads(rn_path.read_text(encoding="utf-8")) if rn_path.exists() else {}

    ablations_payload = {
        "schema_version": "2.0.0",
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "manifest_sha256": manifest_sha,
        "seed": int(seed),
        "r1_to_r3_ablation": r3_data.get("solvers", []),
        "aux_rigid_negatives_calibration": rn_data.get("solvers", []),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "classical_tier1_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    (RESULTS_DIR / "classical_tier1_ablations.json").write_text(
        json.dumps(ablations_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_payload, ablations_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Pure Classical Baselines on v1.2 tier1_dev (n=25) & aux_rigid_negatives (n=14)."
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=list(ALL_SOLVER_ORDER),
        default=list(ALL_SOLVER_ORDER),
        help=f"Subset of solvers to evaluate (default: all {len(ALL_SOLVER_ORDER)}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Parallel worker processes for solver evaluation (default: 3).",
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
        "--timeout-sec",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Uniform per-target compute ceiling in seconds (default: 7200.0).",
    )
    parser.add_argument(
        "--stall-timeout-sec",
        type=float,
        default=DEFAULT_STALL_TIMEOUT_SEC,
        help="CPU-progress stall liveness timeout in seconds (default: 300.0).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip solver evaluation if raw full JSON already exists.",
    )
    parser.add_argument(
        "--only-compare",
        action="store_true",
        help="Only run evalpipe compare & compact distillation.",
    )
    parser.add_argument(
        "--only-r3",
        action="store_true",
        help="Only run synthetic R1->R3 ablation.",
    )
    parser.add_argument(
        "--only-rigid-neg",
        action="store_true",
        help="Only run aux_rigid_negatives calibration.",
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
    parser.add_argument(
        "--skip-rigid-neg",
        action="store_true",
        help="Skip aux_rigid_negatives calibration stage.",
    )
    args = parser.parse_args(argv)

    run_all_stages = not (args.only_compare or args.only_r3 or args.only_rigid_neg)

    if run_all_stages:
        solvers_to_run = list(args.solvers)
        print(
            f"=== Pure Classical Baselines v1.2 tier1_dev (n=25, seed={args.seed}, "
            f"beta={args.beta}, mode=full, timeout={args.timeout_sec}s) ===",
            flush=True,
        )
        if args.workers <= 1 or len(solvers_to_run) == 1:
            for name in solvers_to_run:
                res = _evaluate_one_solver(
                    name,
                    seed=args.seed,
                    beta=args.beta,
                    timeout_sec=args.timeout_sec,
                    stall_timeout_sec=args.stall_timeout_sec,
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
                        timeout_sec=args.timeout_sec,
                        stall_timeout_sec=args.stall_timeout_sec,
                        skip_existing=args.skip_existing,
                    ): name
                    for name in solvers_to_run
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

    if (run_all_stages and not args.skip_compare) or args.only_compare:
        print("=== Running pre-registered evalpipe compare ===", flush=True)
        run_comparisons(seed=args.seed)
        print("Comparison reports written.", flush=True)

    if (run_all_stages and not args.skip_r3) or args.only_r3:
        print("=== Running Protocol §3.6 Synthetic R1 -> R3 Ablation (n=25) ===", flush=True)
        run_r1_to_r3_ablation(seed=args.seed, beta=args.beta)
        print("Synthetic R1 -> R3 ablation written.", flush=True)

    if (run_all_stages and not args.skip_rigid_neg) or args.only_rigid_neg:
        print("=== Running aux_rigid_negatives Calibration (n=14) ===", flush=True)
        run_rigid_negatives_calibration(
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
            stall_timeout_sec=args.stall_timeout_sec,
        )
        print("Rigid-negatives calibration written.", flush=True)

    if run_all_stages or args.only_compare:
        print("=== Distilling compact <250 KB experiments/results/classical_tier1_*.json ===", flush=True)
        summary, _ = distill_compact_results(seed=args.seed, beta=args.beta)
        leader = summary["track_b_pure_classical_leader"]
        print(
            f"[DONE] Track B Pure Classical #1 Leader: {leader['solver_name']} "
            f"(PR-AUC={leader['mean_pr_auc']:.4f}, AUROC={leader['mean_auroc']:.4f}, "
            f"JI@5={leader['mean_max_ji_at_5']:.4f})",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
