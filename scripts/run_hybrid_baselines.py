"""Formal Hybrid Paradigm (D2) Baselines benchmark runner on tier1_dev (n=25) & aux_rigid_negatives (n=14).

Executes all 7 active verified published-formula Hybrid solvers spanning all four Policy D2 subtypes:
- ``H-CC`` (Classical + Classical, zero ML): ``essa_fpocket``, ``apop``
- ``H-CM`` (Classical + Traditional ML): ``allopred``
- ``H-CD`` (Classical + Deep Learning): ``deeppocket``
- ``H-MD`` (Traditional ML + Deep Learning, incl. 3-way C+M+D): ``mef_allosite``, ``deepallo``, ``ifsite``

Uses certified ``evalpipe`` (``mode="full"``, ``seed=42``, ``beta=0.5``,
``timeout_sec=7200.0``, ``stall_timeout_sec=300.0``, ``verify_invariance=True``), native
``evalpipe.runner.evaluate_specificity`` (Within-Protein ``Z_spatial`` for unseeded +
``N/A`` primary & pseudo-seed diagnostic for seeded solvers), synthetic ``R1 -> R3``
ablation, and pre-registered ``compare_runs`` with both within-paradigm
``holm_family_size=7`` (``m_paradigm``) and ``global_holm_family_size=48`` (``m_global``)
on Full ``tier1_dev``, ``L2/L3``-clean Zero-Leakage, and ``L1``-homolog-clean
(``Strict-L0``) subsets.

NEVER reads or evaluates ``tier2_holdout`` or ``tier3_challenge``.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from allostery._learned_shared import (
    get_leakage_clean_targets,
    get_strict_l0_clean_targets,
)
from allostery.classical._shared import degrade_structure_to_r3
from allostery.hybrid import (
    HYBRID_ACTIVE_SOLVERS,
    HYBRID_SOLVER_REGISTRY,
)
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
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "benchmarks" / "hybrid"
DEFAULT_CLASSICAL_RUNS_DIR = REPO_ROOT / "outputs" / "benchmarks" / "classical" / "runs"
EXPERIMENTS_RESULTS_DIR = REPO_ROOT / "experiments" / "results"
MAX_EXPERIMENT_JSON_BYTES = 250_000

# Pre-registered multiplicity family sizes (H-07):
# 25 Pure Classical + 3 Traditional ML + 13 Pure Deep Learning + 7 Hybrid = 48 active non-control baselines (+ 2 Controls = 50 total)
PARADIGM_HOLM_FAMILY_SIZE = len(HYBRID_ACTIVE_SOLVERS)  # m_paradigm = 7
GLOBAL_HOLM_FAMILY_SIZE = 48  # m_global = 48

SOLVER_SPECS: dict[str, str] = {
    name: f"allostery.hybrid:{HYBRID_SOLVER_REGISTRY[name].__name__}"
    for name in HYBRID_ACTIVE_SOLVERS
}


def _report_path(out_dir: Path, solver_name: str, mode: str = "full") -> Path:
    return out_dir / "runs" / f"{solver_name}_tier1_{mode}.json"


def _specificity_path(out_dir: Path, solver_name: str) -> Path:
    return out_dir / "specificity" / f"{solver_name}_specificity.json"


def _classical_report_path(classical_runs_dir: Path, solver_name: str, mode: str = "full") -> Path:
    p = classical_runs_dir / f"{solver_name}_tier1_{mode}.json"
    if p.exists():
        return p
    alt = classical_runs_dir / f"classical_{solver_name}_tier1_{mode}.json"
    return alt if alt.exists() else p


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


def _fmt_metric(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "   N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _detect_classical_leader(classical_runs_dir: Path, mode: str = "full") -> str:
    summary_path = EXPERIMENTS_RESULTS_DIR / "classical_tier1_summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            solvers = data.get("solvers", {})
            best_name: str | None = None
            best_pr = -1.0
            for sname, srec in solvers.items():
                if srec.get("track") != "B" or srec.get("taxonomy_group") not in {
                    "classical",
                    "classical_physics",
                }:
                    continue
                pr = (srec.get("overall") or {}).get("mean_pr_auc")
                if pr is not None and float(pr) > best_pr:
                    best_pr = float(pr)
                    best_name = sname
            if best_name and _classical_report_path(classical_runs_dir, best_name, mode).exists():
                return best_name
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return "fpocket_volume"


def _extract_metrics(ov: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean_pr_auc": ov.get("mean_pr_auc"),
        "median_pr_auc": ov.get("median_pr_auc"),
        "mean_auroc": ov.get("mean_auroc"),
        "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
        "top1_hit_rate": ov.get("top1_hit_rate"),
        "top5_hit_rate": ov.get("top5_hit_rate"),
        "dca_hit_4a_rate": ov.get("dca_hit_4a_rate"),
        "dcc_hit_10a_rate": ov.get("dcc_hit_10a_rate"),
    }


def _stall_kwargs(fn: Any, stall_timeout_sec: float) -> dict[str, Any]:
    if "stall_timeout_sec" in inspect.signature(fn).parameters:
        return {"stall_timeout_sec": stall_timeout_sec}
    return {}


def evaluate_solvers(
    solver_names: list[str],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = True,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Run evalpipe 0.5.0 evaluation sequentially across selected Hybrid solvers."""
    summaries: list[dict[str, Any]] = []
    for solver_name in solver_names:
        spec = SOLVER_SPECS[solver_name]
        rep_path = _report_path(out_dir, solver_name, mode)
        rep_path.parent.mkdir(parents=True, exist_ok=True)

        if skip_existing and rep_path.exists():
            rep = EvaluationRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
            ov = rep.aggregate_summary.get("overall", {})
            summaries.append(
                {
                    "solver_name": solver_name,
                    "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
                    "skipped": True,
                    "n_evaluated": rep.n_evaluated,
                    "n_failed": rep.n_failed,
                    "mean_pr_auc": ov.get("mean_pr_auc"),
                    "invariance_passed": (rep.invariance_check or {}).get("passed"),
                }
            )
            print(
                f"[SKIP] {solver_name:18s} ({rep.solver_metadata.hybrid_subtype}) "
                f"PR-AUC={_fmt_metric(ov.get('mean_pr_auc'))} failed={rep.n_failed}",
                flush=True,
            )
            continue

        t0 = time.perf_counter()
        solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
        rep = evaluate_solver(
            solver_obj,
            tier=LOCKED_TIER,
            mode=mode,  # type: ignore[arg-type]
            beta=beta,
            seed=seed,
            timeout_sec=timeout_sec,
            verify_invariance=verify_invariance,
            base_dir=REPO_ROOT,
            solver_spec=spec,
            solver_sha256=solver_sha,
            output_path=rep_path,
            **_stall_kwargs(evaluate_solver, stall_timeout_sec),
        )
        wall = time.perf_counter() - t0
        ov = rep.aggregate_summary.get("overall", {})
        inv = rep.invariance_check or {}
        summaries.append(
            {
                "solver_name": solver_name,
                "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
                "skipped": False,
                "n_evaluated": rep.n_evaluated,
                "n_failed": rep.n_failed,
                "mean_pr_auc": ov.get("mean_pr_auc"),
                "invariance_passed": inv.get("passed"),
                "invariance_max_drift": inv.get("max_drift"),
                "wall_sec": round(wall, 2),
            }
        )
        print(
            f"[DONE] {solver_name:18s} ({rep.solver_metadata.hybrid_subtype}) "
            f"PR-AUC={_fmt_metric(ov.get('mean_pr_auc'))} AUROC={_fmt_metric(ov.get('mean_auroc'))} "
            f"inv={inv.get('passed')}({inv.get('max_drift')}) failed={rep.n_failed} ({wall:.1f}s)",
            flush=True,
        )
        gc.collect()
    return summaries


def run_comparisons(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    classical_runs_dir: Path = DEFAULT_CLASSICAL_RUNS_DIR,
    classical_leader: str | None = None,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run pre-registered Full, L2/L3-clean, and Strict-L0 comparisons with m_paradigm=8 & m_global=50."""
    leader_name = classical_leader or _detect_classical_leader(classical_runs_dir, mode=mode)
    fpv_path = _classical_report_path(classical_runs_dir, "fpocket_volume", mode=mode)
    cl_path = _classical_report_path(classical_runs_dir, leader_name, mode=mode)
    hybrid_paths = [_report_path(out_dir, s, mode) for s in HYBRID_ACTIVE_SOLVERS]

    for p in (fpv_path, cl_path, *hybrid_paths):
        if not p.exists():
            raise FileNotFoundError(f"Missing required evaluation report for hybrid comparison: {p}")

    comp_dir = out_dir / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)

    full_vs_fpv = compare_runs(
        baseline_path=fpv_path,
        candidate_paths=hybrid_paths,
        holm_family_size=PARADIGM_HOLM_FAMILY_SIZE,
        global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
        out_md=comp_dir / "hybrid_vs_fpocket_volume_full.md",
        out_json=comp_dir / "hybrid_vs_fpocket_volume_full.json",
        seed=seed,
    )
    full_vs_cl = compare_runs(
        baseline_path=cl_path,
        candidate_paths=hybrid_paths,
        holm_family_size=PARADIGM_HOLM_FAMILY_SIZE,
        global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
        out_md=comp_dir / f"hybrid_vs_{leader_name}_full.md",
        out_json=comp_dir / f"hybrid_vs_{leader_name}_full.json",
        seed=seed,
    )

    _, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    zl_entries: list[dict[str, Any]] = []
    strict_l0_entries: list[dict[str, Any]] = []

    for solver_name in HYBRID_ACTIVE_SOLVERS:
        rep_path = _report_path(out_dir, solver_name, mode)
        rep = EvaluationRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
        all_tids = [r.target_id for r in rep.records]
        uses_ml = rep.solver_metadata.uses_external_ml

        clean_l2_l3 = list(all_tids) if not uses_ml else get_leakage_clean_targets(solver_name)
        clean_strict_l0 = list(all_tids) if not uses_ml else get_strict_l0_clean_targets(solver_name)

        def _pair_subset(tids: list[str] | None, *, cand_path: Path = rep_path) -> dict[str, Any] | None:
            if not tids:
                return None
            c_fpv = compare_runs(
                baseline_path=fpv_path,
                candidate_paths=[cand_path],
                target_ids=tids,
                holm_family_size=PARADIGM_HOLM_FAMILY_SIZE,
                global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
                seed=seed,
            ).comparisons[0].model_dump(mode="json")
            c_cl = compare_runs(
                baseline_path=cl_path,
                candidate_paths=[cand_path],
                target_ids=tids,
                holm_family_size=PARADIGM_HOLM_FAMILY_SIZE,
                global_holm_family_size=GLOBAL_HOLM_FAMILY_SIZE,
                seed=seed,
            ).comparisons[0].model_dump(mode="json")
            return {
                "n_clean": len(tids),
                "vs_fpocket_volume": c_fpv,
                "vs_classical_leader": c_cl,
            }

        zl_entries.append(
            {
                "solver_name": solver_name,
                "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
                "uses_external_ml": uses_ml,
                "n_total": len(all_tids),
                "l2_l3_clean_targets": clean_l2_l3,
                "results": _pair_subset(clean_l2_l3),
            }
        )
        strict_l0_entries.append(
            {
                "solver_name": solver_name,
                "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
                "uses_external_ml": uses_ml,
                "n_total": len(all_tids),
                "strict_l0_clean_targets": clean_strict_l0,
                "results": _pair_subset(clean_strict_l0),
            }
        )

    payload = {
        "schema_version": "2.0.0",
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "manifest_sha256": manifest_sha,
        "classical_leader": leader_name,
        "holm_family_size": PARADIGM_HOLM_FAMILY_SIZE,
        "global_holm_family_size": GLOBAL_HOLM_FAMILY_SIZE,
        "full_vs_fpocket_volume": full_vs_fpv.model_dump(mode="json"),
        "full_vs_classical_leader": full_vs_cl.model_dump(mode="json"),
        "zero_leakage_l2_l3": zl_entries,
        "zero_leakage_strict_l0": strict_l0_entries,
    }
    (out_dir / "hybrid_comparisons.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_r1_to_r3_ablation(
    solver_names: list[str],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Protocol §3.6 synthetic R1 -> R3 degradation ablation across selected Hybrid solvers."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    degraded: list[tuple[Any, Any, Any]] = []
    for entry in manifest.entries:
        min_seq, max_seq = _entry_seq_bounds(entry)
        struct = load_and_clean_structure(
            REPO_ROOT / entry.apo_cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        r3_s, r3_g = degrade_structure_to_r3(struct, beta=beta)
        degraded.append((entry, r3_s, r3_g))

    rows: list[dict[str, Any]] = []
    for solver_name in solver_names:
        spec = SOLVER_SPECS[solver_name]
        solver_obj, _ = load_solver(spec, base_dir=REPO_ROOT)
        t0 = time.perf_counter()
        records = []
        for entry, r3_s, r3_g in degraded:
            solver_out: SolverOutput | None = None
            err_msg: str | None = None
            ts = time.perf_counter()
            try:
                raw_out = solver_obj.solve(
                    r3_s,
                    r3_g,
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

            rec = _evaluate_single_target(
                entry,
                r3_s,
                r3_g,
                solver_out,
                error_message=err_msg,
                mode="fast",
                seed=seed,
                base_dir=REPO_ROOT,
                solver=None,
                timeout_sec=timeout_sec,
            )
            records.append(rec)
        wall = time.perf_counter() - t0
        r3_agg, _ = _summarize_records(records)
        r3_ov = r3_agg["overall"]
        n_ok = sum(1 for r in records if r.status == "ok")

        r1_pr = None
        rp = _report_path(out_dir, solver_name, mode)
        if rp.exists():
            r1_rep = EvaluationRunReport.model_validate_json(rp.read_text(encoding="utf-8"))
            r1_pr = r1_rep.aggregate_summary.get("overall", {}).get("mean_pr_auc")
        r3_pr = r3_ov.get("mean_pr_auc")
        rows.append(
            {
                "solver_name": solver_name,
                "hybrid_subtype": solver_obj.metadata.hybrid_subtype,
                "r3_policy": solver_obj.metadata.r3_policy,
                "n_targets": len(records),
                "n_ok": n_ok,
                "n_failed": len(records) - n_ok,
                "r1_mean_pr_auc": r1_pr,
                "r3_mean_pr_auc": r3_pr,
                "delta_pr_auc": (float(r3_pr - r1_pr) if r1_pr is not None and r3_pr is not None else None),
                "wall_sec": round(wall, 2),
            }
        )
        print(
            f"[R1->R3] {solver_name:18s} policy={solver_obj.metadata.r3_policy:12s} "
            f"ok={n_ok:2d}/{len(records)} PR-AUC: {_fmt_metric(r1_pr)} -> {_fmt_metric(r3_pr)}",
            flush=True,
        )
        gc.collect()

    payload = {
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "manifest_sha256": manifest_sha,
        "seed": int(seed),
        "beta": float(beta),
        "n_targets": len(degraded),
        "solvers": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hybrid_r1_to_r3_ablation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_specificity(
    solver_names: list[str],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_spatial_permutations: int = 50,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Run native evalpipe 0.5.0 evaluate_specificity (Z_spatial + seed-honest N/A/pseudo-seed)."""
    rows: list[dict[str, Any]] = []
    for solver_name in solver_names:
        spec = SOLVER_SPECS[solver_name]
        sp_path = _specificity_path(out_dir, solver_name)
        sp_path.parent.mkdir(parents=True, exist_ok=True)

        if skip_existing and sp_path.exists():
            rep = SpecificityReport.model_validate_json(sp_path.read_text(encoding="utf-8"))
        else:
            solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
            rep = evaluate_specificity(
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
                output_path=sp_path,
                **_stall_kwargs(evaluate_specificity, stall_timeout_sec),
            )
            gc.collect()

        row = {
            "solver_name": solver_name,
            "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
            "uses_orthosteric_seed": rep.solver_metadata.uses_orthosteric_seed,
            "status": rep.status,
            "reason": rep.reason,
            "z_spatial_sep_auroc": rep.z_spatial_sep_auroc,
            "size_residualized_sep_auroc": rep.size_residualized_sep_auroc,
            "raw_top1_sep_auroc_confounded_diagnostic": rep.raw_top1_sep_auroc_confounded_diagnostic,
            "adaptive_z_threshold": rep.adaptive_z_threshold,
            "adaptive_far": rep.adaptive_far,
            "n_false_alarms": rep.n_false_alarms,
            "n_positive_failed": rep.n_positive_failed,
            "n_negative_failed": rep.n_negative_failed,
            "pseudo_seed_diagnostic": rep.pseudo_seed_diagnostic,
        }
        rows.append(row)
        print(
            f"[SPEC] {solver_name:18s} status={rep.status:28s} "
            f"Z_spatial_AUROC={_fmt_metric(rep.z_spatial_sep_auroc)} "
            f"FAR={_fmt_metric(rep.adaptive_far)}",
            flush=True,
        )

    payload = {
        "schema_version": "2.0.0",
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "positive_tier": LOCKED_TIER,
        "negative_tier": RIGID_NEG_TIER,
        "seed": int(seed),
        "beta": float(beta),
        "n_spatial_permutations": int(n_spatial_permutations),
        "solvers": rows,
    }
    (out_dir / "hybrid_specificity.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def distill_compact_results(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
) -> dict[str, Any]:
    """Distill compact <= 250 KB Hybrid paradigm summary into experiments/results/hybrid_tier1_summary.json."""
    _, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    solvers_out: dict[str, Any] = {}
    for solver_name in HYBRID_ACTIVE_SOLVERS:
        rp = _report_path(out_dir, solver_name, mode)
        if not rp.exists():
            continue
        rep = EvaluationRunReport.model_validate_json(rp.read_text(encoding="utf-8"))
        inv = rep.invariance_check or {}
        solvers_out[solver_name] = {
            "taxonomy_group": rep.solver_metadata.taxonomy_group,
            "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
            "track": rep.solver_metadata.track,
            "uses_orthosteric_seed": rep.solver_metadata.uses_orthosteric_seed,
            "uses_external_ml": rep.solver_metadata.uses_external_ml,
            "r3_policy": rep.solver_metadata.r3_policy,
            "checkpoint_sha256": rep.solver_metadata.hyperparameters.get("checkpoint_sha256"),
            "n_evaluated": rep.n_evaluated,
            "n_failed": rep.n_failed,
            "invariance_passed": inv.get("passed"),
            "invariance_max_drift": inv.get("max_drift"),
            "overall": _extract_metrics(rep.aggregate_summary.get("overall", {})),
            "preformed": _extract_metrics(rep.aggregate_summary.get("preformed", {})),
            "cryptic": _extract_metrics(rep.aggregate_summary.get("cryptic", {})),
            "by_archetype": rep.aggregate_summary.get("by_archetype", {}),
            "by_resolution_tier": rep.aggregate_summary.get("by_resolution_tier", {}),
            "l2_l3_clean_targets": get_leakage_clean_targets(solver_name)
            if rep.solver_metadata.uses_external_ml
            else None,
            "strict_l0_clean_targets": get_strict_l0_clean_targets(solver_name)
            if rep.solver_metadata.uses_external_ml
            else None,
        }

    summary = {
        "schema_version": "2.0.0",
        "harness_version": HARNESS_VERSION,
        "protocol_version": "3.3",
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": LOCKED_TIER,
        "manifest_sha256": manifest_sha,
        "seed": int(seed),
        "beta": float(beta),
        "holm_family_size": PARADIGM_HOLM_FAMILY_SIZE,
        "global_holm_family_size": GLOBAL_HOLM_FAMILY_SIZE,
        "solvers": solvers_out,
    }
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = EXPERIMENTS_RESULTS_DIR / "hybrid_tier1_summary.json"
    encoded = json.dumps(summary, indent=2) + "\n"
    if len(encoded.encode("utf-8")) > MAX_EXPERIMENT_JSON_BYTES:
        raise ValueError(f"Distilled hybrid summary exceeds {MAX_EXPERIMENT_JSON_BYTES} bytes cap.")
    target_path.write_text(encoded, encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Formal Hybrid Paradigm (D2) benchmarks on v1.2 tier1_dev.")
    parser.add_argument(
        "--stage",
        type=str,
        default="evaluate,compare,r1_to_r3,specificity,distill",
        help="Comma-separated stages: evaluate,compare,r1_to_r3,specificity,distill",
    )
    parser.add_argument(
        "--solvers",
        type=str,
        default=",".join(HYBRID_ACTIVE_SOLVERS),
        help="Comma-separated subset of active Hybrid solvers to run",
    )
    parser.add_argument("--mode", choices=["fast", "full"], default="full")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--stall-timeout-sec", type=float, default=DEFAULT_STALL_TIMEOUT_SEC)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--classical-runs-dir", type=Path, default=DEFAULT_CLASSICAL_RUNS_DIR)
    parser.add_argument("--classical-leader", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-verify-invariance", action="store_true")
    args = parser.parse_args(argv)

    stages = [s.strip() for s in args.stage.split(",") if s.strip()]
    solver_names = [s.strip() for s in args.solvers.split(",") if s.strip()]
    unknown = [s for s in solver_names if s not in SOLVER_SPECS]
    if unknown:
        raise SystemExit(f"Unknown Hybrid solver(s): {unknown}. Valid: {list(SOLVER_SPECS)}")

    if "evaluate" in stages:
        evaluate_solvers(
            solver_names,
            out_dir=args.out_dir,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
            stall_timeout_sec=args.stall_timeout_sec,
            verify_invariance=not args.no_verify_invariance,
            skip_existing=args.skip_existing,
        )
    if "compare" in stages:
        run_comparisons(
            out_dir=args.out_dir,
            classical_runs_dir=args.classical_runs_dir,
            classical_leader=args.classical_leader,
            mode=args.mode,
            seed=args.seed,
        )
    if "r1_to_r3" in stages:
        run_r1_to_r3_ablation(
            solver_names,
            out_dir=args.out_dir,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
        )
    if "specificity" in stages:
        run_specificity(
            solver_names,
            out_dir=args.out_dir,
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
            stall_timeout_sec=args.stall_timeout_sec,
            skip_existing=args.skip_existing,
        )
    if "distill" in stages:
        distill_compact_results(
            out_dir=args.out_dir,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
