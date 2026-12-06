"""Paired statistical comparison, track-parity guard, and leaderboard generation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rich.table import Table

from evalpipe.contract import (
    ComparisonReport,
    EvaluationRunReport,
    PairwiseComparisonResult,
    TargetEvalRecord,
)
from evalpipe.runner import HARNESS_VERSION
from evalpipe.stats import evaluate_neutral_superiority_gate


def _load_run_report(path: str | Path) -> EvaluationRunReport:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation run report not found: {p}")
    return EvaluationRunReport.model_validate_json(p.read_text(encoding="utf-8"))


def _extract_paired_records(
    baseline: EvaluationRunReport,
    candidate: EvaluationRunReport,
) -> list[tuple[TargetEvalRecord, TargetEvalRecord]]:
    """Align non-blind target records by ``target_id`` in baseline order."""
    base_non_blind = [r for r in baseline.records if r.stratum != "blind"]
    cand_by_id = {r.target_id: r for r in candidate.records if r.stratum != "blind"}

    base_ids = [r.target_id for r in base_non_blind]
    if set(base_ids) != set(cand_by_id.keys()):
        missing = sorted(set(base_ids) - set(cand_by_id.keys()))
        extra = sorted(set(cand_by_id.keys()) - set(base_ids))
        raise ValueError(
            f"Target ID mismatch between baseline and candidate '{candidate.solver_metadata.solver_name}': "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    return [(r, cand_by_id[r.target_id]) for r in base_non_blind]


def _pair_subset_summary(
    pairs: list[tuple[TargetEvalRecord, TargetEvalRecord]],
) -> dict[str, Any]:
    if not pairs:
        return {
            "n": 0,
            "mean_pr_auc_baseline": None,
            "mean_pr_auc_candidate": None,
            "delta_pr_auc": None,
            "mean_auroc_baseline": None,
            "mean_auroc_candidate": None,
            "delta_auroc": None,
            "mean_max_ji_top5_baseline": None,
            "mean_max_ji_top5_candidate": None,
            "delta_max_ji_top5": None,
        }
    pr_b = np.asarray([float(b.pr_auc or 0.0) for b, _ in pairs], dtype=np.float64)
    pr_c = np.asarray([float(c.pr_auc or 0.0) for _, c in pairs], dtype=np.float64)
    au_b = np.asarray([float(b.auroc if b.auroc is not None else 0.5) for b, _ in pairs], dtype=np.float64)
    au_c = np.asarray([float(c.auroc if c.auroc is not None else 0.5) for _, c in pairs], dtype=np.float64)
    ji_b = np.asarray([float(b.max_ji_top5 or 0.0) for b, _ in pairs], dtype=np.float64)
    ji_c = np.asarray([float(c.max_ji_top5 or 0.0) for _, c in pairs], dtype=np.float64)
    return {
        "n": len(pairs),
        "mean_pr_auc_baseline": float(np.mean(pr_b)),
        "mean_pr_auc_candidate": float(np.mean(pr_c)),
        "delta_pr_auc": float(np.mean(pr_c - pr_b)),
        "mean_auroc_baseline": float(np.mean(au_b)),
        "mean_auroc_candidate": float(np.mean(au_c)),
        "delta_auroc": float(np.mean(au_c - au_b)),
        "mean_max_ji_top5_baseline": float(np.mean(ji_b)),
        "mean_max_ji_top5_candidate": float(np.mean(ji_c)),
        "delta_max_ji_top5": float(np.mean(ji_c - ji_b)),
    }


def _track_parity(
    base_track: str,
    cand_track: str,
) -> tuple[Literal["same_track_A", "same_track_B", "same_track_C", "cross_track_warning"], bool]:
    if base_track == cand_track:
        if base_track == "A":
            return "same_track_A", True
        if base_track == "B":
            return "same_track_B", True
        return "same_track_C", True
    return "cross_track_warning", False


def compare_runs(
    baseline_path: str | Path,
    candidate_paths: Sequence[str | Path],
    *,
    out_md: str | Path | None = None,
    out_json: str | Path | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> ComparisonReport:
    """Compare one or more candidate ``EvaluationRunReport`` JSONs against a baseline.

    Enforces:
    1. Hard fairness guard: ``tier``, ``manifest_sha256``, and ``eval_mode`` MUST match.
    2. Track parity guard: comparing Track B against Track A sets
       ``parity_status="cross_track_warning"``, ``parity_comparable=False``, and blocks
       a parity superiority verdict.
    3. Prevalence-neutral superiority gate (``PR-AUC`` Strict AND + blocking stratum guard
       + 50/50 IPW + ``AUROC`` co-gate + ``log(pi_p)``/``log(N_dist)`` OLS).
    """
    if not candidate_paths:
        raise ValueError("candidate_paths must contain at least one candidate run report.")

    base_p = Path(baseline_path)
    cand_ps = [Path(p) for p in candidate_paths]
    baseline = _load_run_report(base_p)
    candidates = [_load_run_report(p) for p in cand_ps]

    # Hard fairness checks across all runs.
    for cand_p, cand in zip(cand_ps, candidates, strict=True):
        if cand.tier != baseline.tier:
            raise ValueError(
                f"Fairness mismatch: baseline tier='{baseline.tier}' != candidate tier='{cand.tier}' ({cand_p})."
            )
        if cand.manifest_sha256 != baseline.manifest_sha256:
            raise ValueError(
                f"Fairness mismatch: baseline manifest_sha256='{baseline.manifest_sha256}' != "
                f"candidate manifest_sha256='{cand.manifest_sha256}' ({cand_p})."
            )
        if cand.eval_mode != baseline.eval_mode:
            raise ValueError(
                f"Fairness mismatch: baseline eval_mode='{baseline.eval_mode}' != "
                f"candidate eval_mode='{cand.eval_mode}' ({cand_p})."
            )

    base_overall = baseline.aggregate_summary.get("overall", {})
    leaderboard: list[dict[str, Any]] = [
        {
            "role": "baseline",
            "solver_name": baseline.solver_metadata.solver_name,
            "family": baseline.solver_metadata.family,
            "paradigm": baseline.solver_metadata.paradigm,
            "track": baseline.solver_metadata.track,
            "mean_pr_auc": base_overall.get("mean_pr_auc"),
            "mean_auroc": base_overall.get("mean_auroc"),
            "mean_max_ji_top5": base_overall.get("mean_max_ji_top5"),
            "delta_pr_auc": 0.0,
            "delta_auroc": 0.0,
            "delta_max_ji_top5": 0.0,
            "n_failed": baseline.n_failed,
            "parity_status": f"same_track_{baseline.solver_metadata.track}",
            "verdict": "BASELINE",
        }
    ]

    comparisons: list[PairwiseComparisonResult] = []
    for idx, cand in enumerate(candidates):
        pairs = _extract_paired_records(baseline, cand)
        if not pairs:
            raise ValueError(
                f"No non-blind paired targets available to compare '{cand.solver_metadata.solver_name}'."
            )

        pr_base = np.asarray([float(b.pr_auc or 0.0) for b, _ in pairs], dtype=np.float64)
        pr_cand = np.asarray([float(c.pr_auc or 0.0) for _, c in pairs], dtype=np.float64)
        au_base = np.asarray(
            [float(b.auroc if b.auroc is not None else 0.5) for b, _ in pairs], dtype=np.float64
        )
        au_cand = np.asarray(
            [float(c.auroc if c.auroc is not None else 0.5) for _, c in pairs], dtype=np.float64
        )
        ji_base = np.asarray([float(b.max_ji_top5 or 0.0) for b, _ in pairs], dtype=np.float64)
        ji_cand = np.asarray([float(c.max_ji_top5 or 0.0) for _, c in pairs], dtype=np.float64)
        pi_vals = np.asarray(
            [float(b.pi_p if b.pi_p is not None and b.pi_p > 0.0 else 1e-4) for b, _ in pairs],
            dtype=np.float64,
        )
        n_dist_vals = np.asarray(
            [float(max(1, b.n_distal_eligible)) for b, _ in pairs],
            dtype=np.float64,
        )
        strata = [b.stratum for b, _ in pairs]

        gate = evaluate_neutral_superiority_gate(
            pr_cand,
            pr_base,
            au_cand,
            au_base,
            pi_vals,
            n_dist_vals,
            strata=strata,
            n_resamples=n_resamples,
            seed=seed + idx * 1000,
        )

        parity_status, parity_comparable = _track_parity(
            baseline.solver_metadata.track,
            cand.solver_metadata.track,
        )
        verdict: Literal["SUPERIOR", "NOT_SUPERIOR", "CROSS_TRACK_UNCOMPARABLE"]
        if not parity_comparable:
            verdict = "CROSS_TRACK_UNCOMPARABLE"
        elif gate["passed"]:
            verdict = "SUPERIOR"
        else:
            verdict = "NOT_SUPERIOR"

        stratum_summary = {
            "preformed": _pair_subset_summary([p for p in pairs if p[0].stratum == "preformed"]),
            "cryptic": _pair_subset_summary([p for p in pairs if p[0].stratum == "cryptic"]),
        }
        covariate_summary = {
            "assembly_truncated_true": _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("assembly_truncated") is True]
            ),
            "stripped_metal_or_cofactor_true": _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("stripped_metal_or_cofactor") is True]
            ),
            "has_organic_cosolvent_true": _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("has_organic_cosolvent_in_pocket") is True]
            ),
            "FBPase_class1": _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("homolog_cluster") == "FBPase_class1"]
            ),
        }

        comp = PairwiseComparisonResult(
            baseline_name=baseline.solver_metadata.solver_name,
            candidate_name=cand.solver_metadata.solver_name,
            baseline_track=baseline.solver_metadata.track,
            candidate_track=cand.solver_metadata.track,
            parity_status=parity_status,
            parity_comparable=parity_comparable,
            n_paired_targets=len(pairs),
            mean_pr_auc_baseline=float(np.mean(pr_base)),
            mean_pr_auc_candidate=float(np.mean(pr_cand)),
            delta_pr_auc=float(np.mean(pr_cand - pr_base)),
            mean_auroc_baseline=float(np.mean(au_base)),
            mean_auroc_candidate=float(np.mean(au_cand)),
            delta_auroc=float(np.mean(au_cand - au_base)),
            mean_max_ji_top5_baseline=float(np.mean(ji_base)),
            mean_max_ji_top5_candidate=float(np.mean(ji_cand)),
            delta_max_ji_top5=float(np.mean(ji_cand - ji_base)),
            neutral_superiority_gate=gate,
            verdict=verdict,
            stratum_summary=stratum_summary,
            covariate_summary=covariate_summary,
        )
        comparisons.append(comp)

        leaderboard.append(
            {
                "role": "candidate",
                "solver_name": cand.solver_metadata.solver_name,
                "family": cand.solver_metadata.family,
                "paradigm": cand.solver_metadata.paradigm,
                "track": cand.solver_metadata.track,
                "mean_pr_auc": comp.mean_pr_auc_candidate,
                "mean_auroc": comp.mean_auroc_candidate,
                "mean_max_ji_top5": comp.mean_max_ji_top5_candidate,
                "delta_pr_auc": comp.delta_pr_auc,
                "delta_auroc": comp.delta_auroc,
                "delta_max_ji_top5": comp.delta_max_ji_top5,
                "n_failed": cand.n_failed,
                "parity_status": comp.parity_status,
                "verdict": comp.verdict,
            }
        )

    report = ComparisonReport(
        harness_version=HARNESS_VERSION,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        tier=baseline.tier,
        eval_mode=baseline.eval_mode,
        manifest_sha256=baseline.manifest_sha256,
        baseline_path=str(base_p),
        candidate_paths=[str(p) for p in cand_ps],
        leaderboard=leaderboard,
        comparisons=comparisons,
    )

    if out_md is not None:
        md_p = Path(out_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_comparison_markdown(report), encoding="utf-8")

    if out_json is not None:
        json_p = Path(out_json)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        json_p.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return report


def _fmt_float(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def render_comparison_rich_table(report: ComparisonReport) -> Table:
    """Build a Rich terminal table summarizing the comparison leaderboard."""
    table = Table(
        title=(
            f"evalpipe v{report.harness_version} Comparison Leaderboard — "
            f"tier={report.tier}, mode={report.eval_mode}"
        )
    )
    table.add_column("Solver", style="bold")
    table.add_column("Track")
    table.add_column("PR-AUC", justify="right")
    table.add_column("ΔPR-AUC", justify="right")
    table.add_column("AUROC", justify="right")
    table.add_column("ΔAUROC", justify="right")
    table.add_column("max-JI@5", justify="right")
    table.add_column("Failed", justify="right")
    table.add_column("Parity")
    table.add_column("Verdict")

    for row in report.leaderboard:
        verdict = str(row["verdict"])
        if verdict == "SUPERIOR":
            v_str = "[green]SUPERIOR[/green]"
        elif verdict == "CROSS_TRACK_UNCOMPARABLE":
            v_str = "[yellow]CROSS_TRACK_UNCOMPARABLE[/yellow]"
        elif verdict == "BASELINE":
            v_str = "[cyan]BASELINE[/cyan]"
        else:
            v_str = "[red]NOT_SUPERIOR[/red]"

        table.add_row(
            str(row["solver_name"]),
            str(row["track"]),
            _fmt_float(row["mean_pr_auc"]),
            _fmt_float(row["delta_pr_auc"], signed=True),
            _fmt_float(row["mean_auroc"]),
            _fmt_float(row["delta_auroc"], signed=True),
            _fmt_float(row["mean_max_ji_top5"]),
            str(row["n_failed"]),
            str(row["parity_status"]),
            v_str,
        )
    return table


def render_comparison_markdown(report: ComparisonReport) -> str:
    """Render a clean Markdown leaderboard and per-stratum/covariate comparison report."""
    lines: list[str] = [
        f"# evalpipe v{report.harness_version} Comparison Leaderboard",
        "",
        f"- **Tier:** `{report.tier}`",
        f"- **Eval Mode:** `{report.eval_mode}`",
        f"- **Manifest SHA-256:** `{report.manifest_sha256}`",
        f"- **Timestamp (UTC):** `{report.timestamp_utc}`",
        "",
        "## Leaderboard",
        "",
        "| Solver | Track | PR-AUC | ΔPR-AUC | AUROC | ΔAUROC | max-JI@Top-5 | Δmax-JI@Top-5 | Failed | Parity | Verdict |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in report.leaderboard:
        lines.append(
            f"| `{row['solver_name']}` | {row['track']} | "
            f"{_fmt_float(row['mean_pr_auc'])} | {_fmt_float(row['delta_pr_auc'], signed=True)} | "
            f"{_fmt_float(row['mean_auroc'])} | {_fmt_float(row['delta_auroc'], signed=True)} | "
            f"{_fmt_float(row['mean_max_ji_top5'])} | {_fmt_float(row['delta_max_ji_top5'], signed=True)} | "
            f"{row['n_failed']} | `{row['parity_status']}` | **{row['verdict']}** |"
        )

    for comp in report.comparisons:
        crit = comp.neutral_superiority_gate.get("criteria", {})
        lines.extend(
            [
                "",
                f"## Pairwise Details: `{comp.candidate_name}` vs. `{comp.baseline_name}`",
                "",
                f"- **Parity:** `{comp.parity_status}` (`parity_comparable={comp.parity_comparable}`)",
                f"- **Verdict:** **{comp.verdict}** (`n_paired_targets={comp.n_paired_targets}`)",
                f"- **Neutral Superiority Gate:** PR-AUC Gate=`{crit.get('pass_pr_auc_gate')}`, "
                f"AUROC Co-Gate=`{crit.get('pass_auroc_co_gate')}`, "
                f"Prevalence OLS=`{crit.get('pass_prevalence_ols')}`",
                "",
                "### Per-Stratum Summary",
                "",
                "| Stratum | N | Base PR-AUC | Cand PR-AUC | ΔPR-AUC | Base AUROC | Cand AUROC | ΔAUROC | Δmax-JI@Top-5 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s_name, s_data in comp.stratum_summary.items():
            lines.append(
                f"| `{s_name}` | {s_data['n']} | "
                f"{_fmt_float(s_data['mean_pr_auc_baseline'])} | {_fmt_float(s_data['mean_pr_auc_candidate'])} | "
                f"{_fmt_float(s_data['delta_pr_auc'], signed=True)} | "
                f"{_fmt_float(s_data['mean_auroc_baseline'])} | {_fmt_float(s_data['mean_auroc_candidate'])} | "
                f"{_fmt_float(s_data['delta_auroc'], signed=True)} | "
                f"{_fmt_float(s_data['delta_max_ji_top5'], signed=True)} |"
            )

        lines.extend(
            [
                "",
                "### Preprocessing & Covariate Sensitivity Breakdown",
                "",
                "| Covariate Slice | N | Base PR-AUC | Cand PR-AUC | ΔPR-AUC | ΔAUROC | Δmax-JI@Top-5 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for c_name, c_data in comp.covariate_summary.items():
            lines.append(
                f"| `{c_name}` | {c_data['n']} | "
                f"{_fmt_float(c_data['mean_pr_auc_baseline'])} | {_fmt_float(c_data['mean_pr_auc_candidate'])} | "
                f"{_fmt_float(c_data['delta_pr_auc'], signed=True)} | "
                f"{_fmt_float(c_data['delta_auroc'], signed=True)} | "
                f"{_fmt_float(c_data['delta_max_ji_top5'], signed=True)} |"
            )

    lines.append("")
    return "\n".join(lines)
