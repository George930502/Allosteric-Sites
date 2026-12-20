"""Paired statistical comparison, track-parity guard, and leaderboard generation."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from rich.table import Table

from evalpipe._validation import loads_json_no_duplicate_keys as _loads_json_no_duplicate_keys
from evalpipe._version import HARNESS_VERSION
from evalpipe.contract import (
    CRASH_FAILURE_STATUSES,
    FAILED_STATUSES,
    TIMEOUT_FAILURE_STATUSES,
    ComparisonReport,
    EvaluationRunReport,
    PairwiseComparisonResult,
    SolverMetadata,
    TargetEvalRecord,
    TaxonomyGroup,
)
from evalpipe.stats import (
    bayesian_signed_rank_rope,
    bootstrap_rank1_stability,
    evaluate_neutral_superiority_gate,
    holm_bonferroni,
    paired_wilcoxon_signed_rank,
    tost_rope_equivalence,
)

VALID_TAXONOMY_GROUPS: frozenset[str] = frozenset(get_args(TaxonomyGroup))


def _load_run_report(path: str | Path) -> EvaluationRunReport:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation run report not found: {p}")
    raw_doc = _loads_json_no_duplicate_keys(p.read_text(encoding="utf-8"))
    return EvaluationRunReport.model_validate(raw_doc)


def _assert_unique_record_target_ids(report: EvaluationRunReport, *, role: str) -> None:
    """Fail closed if an ``EvaluationRunReport`` contains duplicate ``target_id`` records."""
    seen: set[str] = set()
    dups: set[str] = set()
    for rec in report.records:
        if rec.target_id in seen:
            dups.add(rec.target_id)
        seen.add(rec.target_id)
    if dups:
        raise ValueError(f"Duplicate target_id(s) in {role} '{report.solver_metadata.solver_name}': {sorted(dups)[:5]}")


def _extract_paired_records(
    baseline: EvaluationRunReport,
    candidate: EvaluationRunReport,
) -> list[tuple[TargetEvalRecord, TargetEvalRecord]]:
    """Align non-blind target records by ``target_id`` in baseline order."""
    _assert_unique_record_target_ids(baseline, role="baseline")
    _assert_unique_record_target_ids(candidate, role="candidate")
    base_non_blind = [r for r in baseline.records if r.stratum not in ("blind", "rigid_negative")]
    cand_by_id = {r.target_id: r for r in candidate.records if r.stratum not in ("blind", "rigid_negative")}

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


def _collapse_pairs_by_cluster_stratum(
    pairs: list[tuple[TargetEvalRecord, TargetEvalRecord]],
) -> tuple[
    dict[str, list[tuple[TargetEvalRecord, TargetEvalRecord]]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
]:
    """Collapse pairs by ``(homolog_cluster, stratum)`` for strict stratum purity (Protocol v3.5)."""
    clusters: dict[str, list[tuple[TargetEvalRecord, TargetEvalRecord]]] = {}
    for b, c in pairs:
        base_cid = str(b.covariates.get("homolog_cluster") or b.target_id)
        cid = f"{base_cid}::{b.stratum}"
        clusters.setdefault(cid, []).append((b, c))

    c_pr_b: list[float] = []
    c_pr_c: list[float] = []
    c_au_b: list[float] = []
    c_au_c: list[float] = []
    c_ji_b: list[float] = []
    c_ji_c: list[float] = []
    c_hit_b: list[float] = []
    c_hit_c: list[float] = []
    c_pi: list[float] = []
    c_ndist: list[float] = []
    c_strata: list[str] = []

    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        c_pr_b.append(float(np.mean([float(b.pr_auc or 0.0) for b, _ in members])))
        c_pr_c.append(float(np.mean([float(c.pr_auc or 0.0) for _, c in members])))
        c_au_b.append(float(np.mean([float(b.auroc if b.auroc is not None else 0.5) for b, _ in members])))
        c_au_c.append(float(np.mean([float(c.auroc if c.auroc is not None else 0.5) for _, c in members])))
        c_ji_b.append(float(np.mean([float(b.max_ji_top5 or 0.0) for b, _ in members])))
        c_ji_c.append(float(np.mean([float(c.max_ji_top5 or 0.0) for _, c in members])))
        c_hit_b.append(float(np.mean([1.0 if b.top5_hit else 0.0 for b, _ in members])))
        c_hit_c.append(float(np.mean([1.0 if c.top5_hit else 0.0 for _, c in members])))
        c_pi.append(
            float(np.mean([float(b.pi_p if b.pi_p is not None and b.pi_p > 0.0 else 1e-4) for b, _ in members]))
        )
        c_ndist.append(float(np.mean([float(max(1, b.n_distal_eligible)) for b, _ in members])))
        c_strata.append(members[0][0].stratum)

    return (
        clusters,
        np.asarray(c_pr_b, dtype=np.float64),
        np.asarray(c_pr_c, dtype=np.float64),
        np.asarray(c_au_b, dtype=np.float64),
        np.asarray(c_au_c, dtype=np.float64),
        np.asarray(c_ji_b, dtype=np.float64),
        np.asarray(c_ji_c, dtype=np.float64),
        np.asarray(c_hit_b, dtype=np.float64),
        np.asarray(c_hit_c, dtype=np.float64),
        np.asarray(c_pi, dtype=np.float64),
        np.asarray(c_ndist, dtype=np.float64),
        c_strata,
    )


def _cluster_collapsed_paired_comparison(
    pairs: list[tuple[TargetEvalRecord, TargetEvalRecord]],
    *,
    n_resamples: int,
    seed: int,
    p_holm_pr_auc: float | None = None,
    p_holm_auroc: float | None = None,
) -> dict[str, Any]:
    """Stratum-pure family-cluster-collapsed paired comparison with Holm-Bonferroni correction (Protocol v3.5)."""
    if not pairs:
        return {
            "n_clusters": 0,
            "n_paired_targets": 0,
            "multi_member_clusters": {},
            "mean_pr_auc_baseline": None,
            "mean_pr_auc_candidate": None,
            "delta_pr_auc": None,
            "mean_auroc_baseline": None,
            "mean_auroc_candidate": None,
            "delta_auroc": None,
            "mean_max_ji_top5_baseline": None,
            "mean_max_ji_top5_candidate": None,
            "delta_max_ji_top5": None,
            "top5_hit_rate_baseline": None,
            "top5_hit_rate_candidate": None,
            "delta_top5_hit_rate": None,
            "neutral_superiority_gate": None,
        }

    (
        clusters,
        pr_b_arr,
        pr_c_arr,
        au_b_arr,
        au_c_arr,
        ji_b_arr,
        ji_c_arr,
        hit_b_arr,
        hit_c_arr,
        pi_arr,
        ndist_arr,
        c_strata,
    ) = _collapse_pairs_by_cluster_stratum(pairs)

    gate_collapsed = (
        evaluate_neutral_superiority_gate(
            pr_c_arr,
            pr_b_arr,
            au_c_arr,
            au_b_arr,
            pi_arr,
            ndist_arr,
            strata=c_strata,
            p_holm_pr_auc=p_holm_pr_auc,
            p_holm_auroc=p_holm_auroc,
            n_resamples=n_resamples,
            seed=seed,
        )
        if len(clusters) >= 2
        else None
    )

    return {
        "n_clusters": len(clusters),
        "n_paired_targets": len(pairs),
        "multi_member_clusters": {cid: len(members) for cid, members in clusters.items() if len(members) > 1},
        "mean_pr_auc_baseline": float(np.mean(pr_b_arr)),
        "mean_pr_auc_candidate": float(np.mean(pr_c_arr)),
        "delta_pr_auc": float(np.mean(pr_c_arr - pr_b_arr)),
        "mean_auroc_baseline": float(np.mean(au_b_arr)),
        "mean_auroc_candidate": float(np.mean(au_c_arr)),
        "delta_auroc": float(np.mean(au_c_arr - au_b_arr)),
        "mean_max_ji_top5_baseline": float(np.mean(ji_b_arr)),
        "mean_max_ji_top5_candidate": float(np.mean(ji_c_arr)),
        "delta_max_ji_top5": float(np.mean(ji_c_arr - ji_b_arr)),
        "top5_hit_rate_baseline": float(np.mean(hit_b_arr)),
        "top5_hit_rate_candidate": float(np.mean(hit_c_arr)),
        "delta_top5_hit_rate": float(np.mean(hit_c_arr - hit_b_arr)),
        "neutral_superiority_gate": gate_collapsed,
    }


def _format_track_label(
    track: str,
    uses_external_ml: bool,
    paradigm: str | None = None,
    taxonomy_group: str | None = None,
    hybrid_subtype: str | None = None,
    hardware_tier: str | None = None,
) -> str:
    """Render a clear MECE 5-Paradigm Track label distinguishing classical, ML/DL, hybrid, and quantum solvers."""
    is_quantum = (paradigm == "quantum") or (taxonomy_group == "quantum")
    q_tag = str(hardware_tier) if hardware_tier and hardware_tier != "classical_cpu_gpu" else "Quantum"
    h_tag = f"Hybrid:{hybrid_subtype}" if hybrid_subtype else "Hybrid"

    if track == "A":
        if is_quantum:
            return f"A ({q_tag})"
        if paradigm == "hybrid_prior" or taxonomy_group == "hybrid":
            return f"A ({h_tag})"
        return "A"
    if track == "B":
        if is_quantum:
            return f"B ({q_tag})"
        if paradigm == "hybrid_prior" or taxonomy_group == "hybrid":
            return f"B ({h_tag})"
        if uses_external_ml or paradigm == "ml_dl" or taxonomy_group in ("traditional_ml", "deep_learning"):
            return "B (ML)"
        return "B (Physics)"
    if track == "C":
        if is_quantum:
            return f"C ({q_tag})"
        if paradigm == "hybrid_prior" or taxonomy_group == "hybrid":
            return f"C ({h_tag})"
        if uses_external_ml or paradigm == "ml_dl" or taxonomy_group in ("traditional_ml", "deep_learning"):
            return "C (ML)"
        return "C"
    return track


def _records_subset_rates(recs: list[TargetEvalRecord]) -> dict[str, Any]:
    """Compute full-N and completed-subset summary metrics + runtime stats over non-blind records."""
    if not recs:
        return {
            "n_total": 0,
            "n_ok": 0,
            "completion_rate": 0.0,
            "mean_pr_auc": None,
            "mean_auroc": None,
            "mean_max_ji_top5": None,
            "top5_hit_rate": None,
            "top5_any_overlap_rate": None,
            "completed_mean_pr_auc": None,
            "completed_mean_auroc": None,
            "completed_mean_max_ji_top5": None,
            "median_runtime_sec": 0.0,
            "mean_runtime_sec": 0.0,
            "n_failed": 0,
            "n_timeout": 0,
            "n_failed_stall": 0,
            "n_failed_compute_ceiling": 0,
            "n_failed_crash": 0,
            "n_failed_degenerate": 0,
        }
    ok_recs = [r for r in recs if r.status == "ok"]
    runtimes = [float(r.runtime_sec) for r in recs]
    return {
        "n_total": len(recs),
        "n_ok": len(ok_recs),
        "completion_rate": float(len(ok_recs) / len(recs)),
        "mean_pr_auc": float(np.mean([float(r.pr_auc or 0.0) for r in recs])),
        "mean_auroc": float(np.mean([float(r.auroc if r.auroc is not None else 0.5) for r in recs])),
        "mean_max_ji_top5": float(np.mean([float(r.max_ji_top5 or 0.0) for r in recs])),
        "top5_hit_rate": float(np.mean([1.0 if r.top5_hit else 0.0 for r in recs])),
        "top5_any_overlap_rate": float(np.mean([1.0 if r.top5_any_overlap else 0.0 for r in recs])),
        "completed_mean_pr_auc": (float(np.mean([float(r.pr_auc or 0.0) for r in ok_recs])) if ok_recs else None),
        "completed_mean_auroc": (
            float(np.mean([float(r.auroc if r.auroc is not None else 0.5) for r in ok_recs])) if ok_recs else None
        ),
        "completed_mean_max_ji_top5": (
            float(np.mean([float(r.max_ji_top5 or 0.0) for r in ok_recs])) if ok_recs else None
        ),
        "median_runtime_sec": float(np.median(runtimes)),
        "mean_runtime_sec": float(np.mean(runtimes)),
        "n_failed": sum(1 for r in recs if r.status in FAILED_STATUSES),
        "n_timeout": sum(1 for r in recs if r.status in TIMEOUT_FAILURE_STATUSES),
        "n_failed_stall": sum(1 for r in recs if r.status == "failed_stall"),
        "n_failed_compute_ceiling": sum(1 for r in recs if r.status == "failed_compute_ceiling"),
        "n_failed_crash": sum(1 for r in recs if r.status in CRASH_FAILURE_STATUSES),
        "n_failed_degenerate": sum(1 for r in recs if r.status == "failed_degenerate"),
    }


def _track_parity(
    base_meta: SolverMetadata,
    cand_meta: SolverMetadata,
) -> tuple[
    Literal[
        "same_track_A",
        "same_track_B",
        "same_track_C",
        "track_C_vs_A_coarsened_canonical",
        "track_C_vs_B_hardware_constrained",
        "cross_track_warning",
        "seed_mismatch_warning",
        "ml_vs_physics_warning",
    ],
    bool,
    Literal["same_seed_regime", "seeded_vs_unseeded_warning"],
    Literal["same_ml_regime", "ml_vs_physics_cross_paradigm"],
]:
    """Evaluate symmetric Track, Seed, and ML parity across all 5 formal paradigms (Protocol v3.5).

    Track A (Fixed-Graph) vs Track B (Custom/ML) remains strictly ``cross_track_warning``.
    Track C (Coarse-Graining / Finite-Shot / Hardware-Realism) is comparable against:
    - Track A (``track_C_vs_A_coarsened_canonical``) iff the Track C solver consumes the
      canonical ``GraphBundle`` without custom graphs or external ML and matches seed regime;
    - Track B (``track_C_vs_B_hardware_constrained``) under matching seed regime.
    """
    seed_parity: Literal["same_seed_regime", "seeded_vs_unseeded_warning"] = (
        "same_seed_regime"
        if base_meta.uses_orthosteric_seed == cand_meta.uses_orthosteric_seed
        else "seeded_vs_unseeded_warning"
    )
    ml_parity: Literal["same_ml_regime", "ml_vs_physics_cross_paradigm"] = (
        "same_ml_regime" if base_meta.uses_external_ml == cand_meta.uses_external_ml else "ml_vs_physics_cross_paradigm"
    )

    tracks = {base_meta.track, cand_meta.track}
    if len(tracks) == 1:
        if seed_parity != "same_seed_regime":
            return "seed_mismatch_warning", False, seed_parity, ml_parity
        if ml_parity == "ml_vs_physics_cross_paradigm":
            return "ml_vs_physics_warning", True, seed_parity, ml_parity
        if base_meta.track == "A":
            return "same_track_A", True, seed_parity, ml_parity
        if base_meta.track == "B":
            return "same_track_B", True, seed_parity, ml_parity
        return "same_track_C", True, seed_parity, ml_parity

    if tracks == {"A", "C"}:
        c_meta = cand_meta if cand_meta.track == "C" else base_meta
        c_consumes_canon = (
            bool(c_meta.consumes_canonical_graph)
            if c_meta.consumes_canonical_graph is not None
            else (not c_meta.uses_custom_graph)
        )
        if (not c_meta.uses_custom_graph) and (not c_meta.uses_external_ml) and c_consumes_canon:
            if seed_parity != "same_seed_regime":
                return "seed_mismatch_warning", False, seed_parity, ml_parity
            return "track_C_vs_A_coarsened_canonical", True, seed_parity, ml_parity
        return "cross_track_warning", False, seed_parity, ml_parity

    if tracks == {"B", "C"}:
        if seed_parity != "same_seed_regime":
            return "seed_mismatch_warning", False, seed_parity, ml_parity
        return "track_C_vs_B_hardware_constrained", True, seed_parity, ml_parity

    return "cross_track_warning", False, seed_parity, ml_parity


def _apply_holm_with_family_size(
    raw_p_values: Sequence[float],
    family_size: int | None = None,
) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values for an explicit family size m."""
    if family_size is not None and int(family_size) <= 0:
        raise ValueError(f"family_size must be a positive integer (>= 1), got {family_size}.")
    if not raw_p_values:
        return []
    m_eff = max(len(raw_p_values), int(family_size)) if family_size is not None else len(raw_p_values)
    padded = list(raw_p_values) + [1.0] * (m_eff - len(raw_p_values))
    adj = holm_bonferroni(padded)
    return [float(adj[i]) for i in range(len(raw_p_values))]


def compare_runs(
    baseline_path: str | Path,
    candidate_paths: Sequence[str | Path],
    *,
    target_ids: Sequence[str] | None = None,
    exclude_targets: Sequence[str] | None = None,
    taxonomy_group: str | None = None,
    holm_family_size: int | None = None,
    global_holm_family_size: int | None = None,
    out_md: str | Path | None = None,
    out_json: str | Path | None = None,
    base_dir: str | Path | None = None,
    n_resamples: int = 4000,
    seed: int = 42,
) -> ComparisonReport:
    """Compare one or more candidate ``EvaluationRunReport`` JSONs against a baseline.

    Enforces (Protocol v3.5):
    1. Hard fairness guard: ``tier``, ``manifest_sha256``, ``eval_mode``, ``beta``,
       ``harness_version``, ``seed``, and ``invariance_check.passed`` parity MUST match
       (and no run with ``invariance_check.passed == False`` may be compared).
    2. Symmetric Track, Seed, and ML parity guard across all formal paradigms:
       cross-track mismatches emit ``CROSS_TRACK_UNCOMPARABLE``; same-track seed-regime
       mismatches emit distinct ``SEED_REGIME_UNCOMPARABLE``.
    3. Two-pass one-sided superiority Holm-Bonferroni multiplicity correction
       (``p_one_sided_greater``, clamped to ``1.0`` whenever ``mean_diff <= 0`` or
       ``r_rb <= 0`` so inferior solvers can NEVER consume top Holm multipliers)
       in BOTH primary and family-cluster-collapsed comparisons, plus optional global
       ``m_global`` co-reporting.
    4. Stratum-pure ``(homolog_cluster, stratum)`` collapsing, order-invariant BCa
       bootstrap seeding (``n_resamples=4000``), and co-reported Full-N + Completed-Subset
       + Median/Mean Runtime columns.
    """
    if not candidate_paths:
        raise ValueError("candidate_paths must contain at least one candidate run report.")
    if holm_family_size is not None:
        if (
            isinstance(holm_family_size, (bool, np.bool_))
            or not isinstance(holm_family_size, (int, np.integer))
            or int(holm_family_size) <= 0
        ):
            raise ValueError(
                f"holm_family_size must be a positive integer (>= 1), not "
                f"{type(holm_family_size).__name__} ({holm_family_size!r})."
            )
    if global_holm_family_size is not None:
        if (
            isinstance(global_holm_family_size, (bool, np.bool_))
            or not isinstance(global_holm_family_size, (int, np.integer))
            or int(global_holm_family_size) <= 0
        ):
            raise ValueError(
                f"global_holm_family_size must be a positive integer (>= 1), not "
                f"{type(global_holm_family_size).__name__} ({global_holm_family_size!r})."
            )

    if (
        isinstance(n_resamples, (bool, np.bool_))
        or not isinstance(n_resamples, (int, np.integer))
        or int(n_resamples) <= 0
    ):
        raise ValueError(
            f"n_resamples must be a positive integer (>= 1), not {type(n_resamples).__name__} ({n_resamples!r})."
        )
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer (not bool), got {type(seed).__name__} ({seed!r}).")

    base_p = Path(baseline_path)
    cand_ps = [Path(p) for p in candidate_paths]
    baseline = _load_run_report(base_p)
    candidates = [_load_run_report(p) for p in cand_ps]

    if baseline.invariance_check is not None and baseline.invariance_check.get("passed") is not True:
        raise ValueError(
            f"Fairness guard: baseline '{baseline.solver_metadata.solver_name}' failed invariance_check ({base_p})."
        )
    base_inv_passed = baseline.invariance_check is not None and baseline.invariance_check.get("passed") is True

    _assert_unique_record_target_ids(baseline, role="baseline")
    if isinstance(baseline.beta, (bool, np.bool_)) or not math.isfinite(float(baseline.beta)):
        raise ValueError(
            f"Fairness guard: baseline '{baseline.solver_metadata.solver_name}' has invalid non-finite "
            f"beta={baseline.beta!r} ({base_p})."
        )
    base_beta = float(baseline.beta)

    # Hard fairness checks across all runs.
    for cand_p, cand in zip(cand_ps, candidates, strict=True):
        _assert_unique_record_target_ids(cand, role="candidate")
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
        if isinstance(cand.beta, (bool, np.bool_)) or not math.isfinite(float(cand.beta)):
            raise ValueError(
                f"Fairness mismatch: candidate '{cand.solver_metadata.solver_name}' has invalid non-finite "
                f"beta={cand.beta!r} ({cand_p})."
            )
        if abs(float(cand.beta) - base_beta) > 1e-9:
            raise ValueError(
                f"Fairness mismatch: baseline beta={baseline.beta} != candidate beta={cand.beta} ({cand_p})."
            )
        if cand.harness_version != baseline.harness_version:
            raise ValueError(
                f"Fairness mismatch: baseline harness_version='{baseline.harness_version}' != "
                f"candidate harness_version='{cand.harness_version}' ({cand_p})."
            )
        if int(cand.seed) != int(baseline.seed):
            raise ValueError(
                f"Fairness mismatch: baseline seed={baseline.seed} != candidate seed={cand.seed} ({cand_p})."
            )
        if cand.invariance_check is not None and cand.invariance_check.get("passed") is not True:
            raise ValueError(
                f"Fairness guard: candidate '{cand.solver_metadata.solver_name}' failed invariance_check ({cand_p})."
            )
        cand_inv_passed = cand.invariance_check is not None and cand.invariance_check.get("passed") is True
        if cand_inv_passed != base_inv_passed:
            raise ValueError(
                f"Fairness mismatch: baseline invariance_check.passed={base_inv_passed} != "
                f"candidate invariance_check.passed={cand_inv_passed} ({cand_p})."
            )

    # Validate and apply optional taxonomy_group filtering.
    if taxonomy_group is not None and taxonomy_group != "all":
        if taxonomy_group not in VALID_TAXONOMY_GROUPS:
            valid_list = ", ".join(sorted(["all", *VALID_TAXONOMY_GROUPS]))
            raise ValueError(f"Invalid taxonomy_group '{taxonomy_group}'. Valid values: {valid_list}.")
        filtered = [
            (p, c)
            for p, c in zip(cand_ps, candidates, strict=True)
            if c.solver_metadata.taxonomy_group == taxonomy_group
        ]
        cand_ps = [p for p, _ in filtered]
        candidates = [c for _, c in filtered]

    subset_active = (target_ids is not None) or (exclude_targets is not None)
    base_non_blind = [r for r in baseline.records if r.stratum not in ("blind", "rigid_negative")]
    selected_id_set: set[str] | None = None
    target_subset_applied: dict[str, Any] | None = None
    selected_base_records = base_non_blind

    if subset_active:
        include_set = {str(t).strip() for t in target_ids if str(t).strip()} if target_ids is not None else None
        exclude_set = (
            {str(t).strip() for t in exclude_targets if str(t).strip()} if exclude_targets is not None else set()
        )
        all_base_ids = {r.target_id for r in baseline.records}
        if include_set is not None:
            unknown_ids = sorted(include_set - all_base_ids)
            if unknown_ids:
                raise ValueError(f"Unknown target_ids not found in baseline report: {unknown_ids[:5]}")
        selected_base_records = [
            r
            for r in base_non_blind
            if (include_set is None or r.target_id in include_set) and r.target_id not in exclude_set
        ]
        selected_ids = [r.target_id for r in selected_base_records]
        if not selected_ids:
            raise ValueError("Target subset filter selected 0 non-blind targets for comparison.")
        selected_id_set = set(selected_ids)
        excluded_ids = [r.target_id for r in base_non_blind if r.target_id not in selected_id_set]
        target_subset_applied = {
            "n_selected": len(selected_ids),
            "target_ids": selected_ids,
            "excluded_ids": excluded_ids,
        }

    base_rates = _records_subset_rates(selected_base_records)
    base_meta = baseline.solver_metadata
    leaderboard: list[dict[str, Any]] = [
        {
            "role": "baseline",
            "solver_name": base_meta.solver_name,
            "family": base_meta.family,
            "paradigm": base_meta.paradigm,
            "taxonomy_group": base_meta.taxonomy_group,
            "hybrid_subtype": base_meta.hybrid_subtype,
            "track": base_meta.track,
            "track_label": _format_track_label(
                base_meta.track,
                base_meta.uses_external_ml,
                base_meta.paradigm,
                base_meta.taxonomy_group,
                base_meta.hybrid_subtype,
                base_meta.hardware_tier,
            ),
            "uses_orthosteric_seed": base_meta.uses_orthosteric_seed,
            "uses_external_ml": base_meta.uses_external_ml,
            "training_source": base_meta.training_source,
            "n_total": base_rates["n_total"],
            "n_ok": base_rates["n_ok"],
            "completion_rate": base_rates["completion_rate"],
            "mean_pr_auc": base_rates["mean_pr_auc"],
            "mean_auroc": base_rates["mean_auroc"],
            "mean_max_ji_top5": base_rates["mean_max_ji_top5"],
            "completed_mean_pr_auc": base_rates["completed_mean_pr_auc"],
            "completed_mean_auroc": base_rates["completed_mean_auroc"],
            "completed_mean_max_ji_top5": base_rates["completed_mean_max_ji_top5"],
            "top5_hit_rate": base_rates["top5_hit_rate"],
            "top5_any_overlap_rate": base_rates["top5_any_overlap_rate"],
            "delta_pr_auc": 0.0,
            "delta_auroc": 0.0,
            "delta_max_ji_top5": 0.0,
            "median_runtime_sec": base_rates["median_runtime_sec"],
            "mean_runtime_sec": base_rates["mean_runtime_sec"],
            "n_failed": base_rates["n_failed"],
            "parity_status": f"same_track_{base_meta.track}",
            "verdict": "BASELINE",
        }
    ]
    # Pass 1: Extract paired arrays, parity, and raw Wilcoxon p-values across all
    # comparable candidates so exact Holm-Bonferroni correction is applied identically
    # to both primary and cluster-collapsed comparisons.
    prepared: list[dict[str, Any]] = []
    comparable_indices: list[int] = []
    raw_pr_pvals: list[float] = []
    raw_au_pvals: list[float] = []
    cc_raw_pr_pvals: list[float] = []
    cc_raw_au_pvals: list[float] = []

    for idx, cand in enumerate(candidates):
        pairs = _extract_paired_records(baseline, cand)
        if selected_id_set is not None:
            pairs = [(b, c) for b, c in pairs if b.target_id in selected_id_set]
        if not pairs:
            raise ValueError(f"No non-blind paired targets available to compare '{cand.solver_metadata.solver_name}'.")

        pr_base = np.asarray([float(b.pr_auc or 0.0) for b, _ in pairs], dtype=np.float64)
        pr_cand = np.asarray([float(c.pr_auc or 0.0) for _, c in pairs], dtype=np.float64)
        au_base = np.asarray([float(b.auroc if b.auroc is not None else 0.5) for b, _ in pairs], dtype=np.float64)
        au_cand = np.asarray([float(c.auroc if c.auroc is not None else 0.5) for _, c in pairs], dtype=np.float64)
        ji_base = np.asarray([float(b.max_ji_top5 or 0.0) for b, _ in pairs], dtype=np.float64)
        ji_cand = np.asarray([float(c.max_ji_top5 or 0.0) for _, c in pairs], dtype=np.float64)
        for arr_label, arr_vec in (
            ("pr_auc (baseline)", pr_base),
            ("pr_auc (candidate)", pr_cand),
            ("auroc (baseline)", au_base),
            ("auroc (candidate)", au_cand),
            ("max_ji_top5 (baseline)", ji_base),
            ("max_ji_top5 (candidate)", ji_cand),
        ):
            if not np.all(np.isfinite(arr_vec)):
                raise ValueError(
                    f"Non-finite values in {arr_label} for candidate '{cand.solver_metadata.solver_name}'."
                )
        for b_rec, _ in pairs:
            if b_rec.pi_p is not None and not math.isfinite(float(b_rec.pi_p)):
                raise ValueError(f"Non-finite pi_p={b_rec.pi_p!r} for target '{b_rec.target_id}'.")
        pi_vals = np.asarray(
            [float(b.pi_p if b.pi_p is not None and b.pi_p > 0.0 else 1e-4) for b, _ in pairs],
            dtype=np.float64,
        )
        n_dist_vals = np.asarray(
            [float(max(1, b.n_distal_eligible)) for b, _ in pairs],
            dtype=np.float64,
        )
        strata = [b.stratum for b, _ in pairs]

        parity_status, parity_comparable, seed_parity, ml_parity = _track_parity(
            baseline.solver_metadata,
            cand.solver_metadata,
        )
        # Use one-sided superiority p-values (clamped to 1.0 whenever mean_diff <= 0
        # or r_rb <= 0) for step-down Holm-Bonferroni so inferior solvers never
        # consume top Holm multipliers.
        w_pr_raw = float(paired_wilcoxon_signed_rank(pr_cand, pr_base)["p_one_sided_greater"])
        w_au_raw = float(paired_wilcoxon_signed_rank(au_cand, au_base)["p_one_sided_greater"])

        cc_tuple = _collapse_pairs_by_cluster_stratum(pairs)
        cc_clusters = cc_tuple[0]
        if len(cc_clusters) >= 2:
            cc_w_pr_raw = float(paired_wilcoxon_signed_rank(cc_tuple[2], cc_tuple[1])["p_one_sided_greater"])
            cc_w_au_raw = float(paired_wilcoxon_signed_rank(cc_tuple[4], cc_tuple[3])["p_one_sided_greater"])
        else:
            cc_w_pr_raw = 1.0
            cc_w_au_raw = 1.0

        if parity_comparable:
            comparable_indices.append(idx)
            raw_pr_pvals.append(w_pr_raw)
            raw_au_pvals.append(w_au_raw)
            cc_raw_pr_pvals.append(cc_w_pr_raw)
            cc_raw_au_pvals.append(cc_w_au_raw)

        prepared.append(
            {
                "cand": cand,
                "pairs": pairs,
                "pr_base": pr_base,
                "pr_cand": pr_cand,
                "au_base": au_base,
                "au_cand": au_cand,
                "ji_base": ji_base,
                "ji_cand": ji_cand,
                "pi_vals": pi_vals,
                "n_dist_vals": n_dist_vals,
                "strata": strata,
                "parity_status": parity_status,
                "parity_comparable": parity_comparable,
                "seed_parity": seed_parity,
                "ml_parity": ml_parity,
                "w_pr_raw": w_pr_raw,
                "w_au_raw": w_au_raw,
                "cc_w_pr_raw": cc_w_pr_raw,
                "cc_w_au_raw": cc_w_au_raw,
            }
        )

    n_family_tests = (
        max(len(comparable_indices), int(holm_family_size))
        if holm_family_size is not None
        else max(1, len(comparable_indices))
    )
    adj_pr_list = _apply_holm_with_family_size(raw_pr_pvals, family_size=holm_family_size)
    adj_au_list = _apply_holm_with_family_size(raw_au_pvals, family_size=holm_family_size)
    cc_adj_pr_list = _apply_holm_with_family_size(cc_raw_pr_pvals, family_size=holm_family_size)
    cc_adj_au_list = _apply_holm_with_family_size(cc_raw_au_pvals, family_size=holm_family_size)

    resolved_global_m = (
        max(n_family_tests, int(global_holm_family_size)) if global_holm_family_size is not None else None
    )
    global_adj_pr_list = (
        _apply_holm_with_family_size(raw_pr_pvals, family_size=resolved_global_m)
        if resolved_global_m is not None
        else None
    )
    global_adj_au_list = (
        _apply_holm_with_family_size(raw_au_pvals, family_size=resolved_global_m)
        if resolved_global_m is not None
        else None
    )
    global_cc_adj_pr_list = (
        _apply_holm_with_family_size(cc_raw_pr_pvals, family_size=resolved_global_m)
        if resolved_global_m is not None
        else None
    )
    global_cc_adj_au_list = (
        _apply_holm_with_family_size(cc_raw_au_pvals, family_size=resolved_global_m)
        if resolved_global_m is not None
        else None
    )
    comp_idx_to_pos = {c_idx: pos for pos, c_idx in enumerate(comparable_indices)}

    # Pass 2: Evaluate gates with exact Holm-Bonferroni p-values & order-invariant seeds.
    comparisons: list[PairwiseComparisonResult] = []
    for idx, item in enumerate(prepared):
        cand: EvaluationRunReport = item["cand"]
        pairs = item["pairs"]
        pr_base = item["pr_base"]
        pr_cand = item["pr_cand"]
        au_base = item["au_base"]
        au_cand = item["au_cand"]
        ji_base = item["ji_base"]
        ji_cand = item["ji_cand"]
        pi_vals = item["pi_vals"]
        n_dist_vals = item["n_dist_vals"]
        strata = item["strata"]
        parity_status = item["parity_status"]
        parity_comparable = item["parity_comparable"]
        seed_parity = item["seed_parity"]
        ml_parity = item["ml_parity"]

        if idx in comp_idx_to_pos:
            pos = comp_idx_to_pos[idx]
            p_holm_pr = adj_pr_list[pos]
            p_holm_au = adj_au_list[pos]
            cc_p_holm_pr = cc_adj_pr_list[pos]
            cc_p_holm_au = cc_adj_au_list[pos]
            g_p_holm_pr = global_adj_pr_list[pos] if global_adj_pr_list is not None else None
            g_p_holm_au = global_adj_au_list[pos] if global_adj_au_list is not None else None
            g_cc_p_holm_pr = global_cc_adj_pr_list[pos] if global_cc_adj_pr_list is not None else None
            g_cc_p_holm_au = global_cc_adj_au_list[pos] if global_cc_adj_au_list is not None else None
        else:
            p_holm_pr = item["w_pr_raw"]
            p_holm_au = item["w_au_raw"]
            cc_p_holm_pr = item["cc_w_pr_raw"]
            cc_p_holm_au = item["cc_w_au_raw"]
            g_p_holm_pr = None
            g_p_holm_au = None
            g_cc_p_holm_pr = None
            g_cc_p_holm_au = None

        # Use fixed seed independent of candidate argument index for order invariance.
        gate = evaluate_neutral_superiority_gate(
            pr_cand,
            pr_base,
            au_cand,
            au_base,
            pi_vals,
            n_dist_vals,
            strata=strata,
            p_holm_pr_auc=p_holm_pr,
            p_holm_auroc=p_holm_au,
            n_resamples=n_resamples,
            seed=seed,
        )

        verdict: Literal[
            "SUPERIOR",
            "NOT_SUPERIOR",
            "CROSS_TRACK_UNCOMPARABLE",
            "SEED_REGIME_UNCOMPARABLE",
        ]
        if parity_status == "seed_mismatch_warning":
            verdict = "SEED_REGIME_UNCOMPARABLE"
        elif not parity_comparable:
            verdict = "CROSS_TRACK_UNCOMPARABLE"
        elif gate["passed"]:
            verdict = "SUPERIOR"
        else:
            verdict = "NOT_SUPERIOR"

        stratum_counts = {s: strata.count(s) for s in set(strata)}
        min_stratum_n = min(stratum_counts.values()) if stratum_counts else 0
        underpowered_warning = bool(len(pairs) < 10 or min_stratum_n < 3)

        # Flag exact Wilcoxon sign-rank Holm mathematical infeasibility (p_min * m >= 0.05).
        n_paired = len(pairs)
        p_min_exact = 2.0 ** (-n_paired) if n_paired > 0 else 1.0
        holm_infeasible = bool(n_paired <= 0 or (float(n_family_tests) * p_min_exact >= 0.05))
        global_holm_infeasible = bool(
            resolved_global_m is not None and (n_paired <= 0 or (float(resolved_global_m) * p_min_exact >= 0.05))
        )

        # Wire TOST/ROPE equivalence and Benavoli Bayesian signed-rank ROPE.
        tost_res: dict[str, Any] | None = None
        bayes_res: dict[str, float] | None = None
        if n_paired >= 2:
            tost_res = tost_rope_equivalence(
                au_cand - au_base,
                pr_cand - pr_base,
                n_resamples=n_resamples,
                seed=seed + 200,
            )
            bayes_res = bayesian_signed_rank_rope(
                pr_cand - pr_base,
                rope=(-0.03, 0.03),
                prior_strength=0.5,
                n_mc_samples=n_resamples,
                seed=seed + 300,
            )

        stratum_summary = {
            "preformed": _pair_subset_summary([p for p in pairs if p[0].stratum == "preformed"]),
            "cryptic": _pair_subset_summary([p for p in pairs if p[0].stratum == "cryptic"]),
        }
        covariate_summary: dict[str, dict[str, Any]] = {
            "assembly_truncated_true": _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("assembly_truncated") is True]
            ),
            "stripped_metal_or_cofactor_true": _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("stripped_metal_or_cofactor") is True]
            ),
            "has_organic_cosolvent_true": _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("has_organic_cosolvent_in_pocket") is True]
            ),
        }
        cluster_counts = Counter(
            str(p[0].covariates.get("homolog_cluster")) for p in pairs if p[0].covariates.get("homolog_cluster")
        )
        for cid in sorted(c for c, cnt in cluster_counts.items() if cnt >= 2):
            covariate_summary[cid] = _pair_subset_summary(
                [p for p in pairs if p[0].covariates.get("homolog_cluster") == cid]
            )
        cluster_collapsed_summary = _cluster_collapsed_paired_comparison(
            pairs,
            n_resamples=n_resamples,
            seed=seed + 500,
            p_holm_pr_auc=cc_p_holm_pr,
            p_holm_auroc=cc_p_holm_au,
        )

        comp = PairwiseComparisonResult(
            baseline_name=baseline.solver_metadata.solver_name,
            candidate_name=cand.solver_metadata.solver_name,
            baseline_track=baseline.solver_metadata.track,
            candidate_track=cand.solver_metadata.track,
            baseline_uses_orthosteric_seed=baseline.solver_metadata.uses_orthosteric_seed,
            candidate_uses_orthosteric_seed=cand.solver_metadata.uses_orthosteric_seed,
            baseline_taxonomy_group=baseline.solver_metadata.taxonomy_group,
            candidate_taxonomy_group=cand.solver_metadata.taxonomy_group,
            baseline_hybrid_subtype=baseline.solver_metadata.hybrid_subtype,
            candidate_hybrid_subtype=cand.solver_metadata.hybrid_subtype,
            parity_status=parity_status,
            seed_parity=seed_parity,
            ml_parity=ml_parity,
            parity_comparable=parity_comparable,
            n_paired_targets=n_paired,
            n_family_tests=n_family_tests,
            global_holm_family_size=resolved_global_m,
            global_p_holm_pr_auc=g_p_holm_pr,
            global_p_holm_auroc=g_p_holm_au,
            global_cc_p_holm_pr_auc=g_cc_p_holm_pr,
            global_cc_p_holm_auroc=g_cc_p_holm_au,
            holm_mathematically_infeasible=holm_infeasible,
            global_holm_mathematically_infeasible=global_holm_infeasible,
            underpowered_subset_warning=underpowered_warning,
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
            tost_rope_equivalence=tost_res,
            bayesian_signed_rank=bayes_res,
            verdict=verdict,
            stratum_summary=stratum_summary,
            covariate_summary=covariate_summary,
            cluster_collapsed_summary=cluster_collapsed_summary,
        )
        comparisons.append(comp)

        cand_rates = _records_subset_rates([c for _, c in pairs])
        cand_meta = cand.solver_metadata
        row_entry = {
            "role": "candidate",
            "solver_name": cand_meta.solver_name,
            "family": cand_meta.family,
            "paradigm": cand_meta.paradigm,
            "taxonomy_group": cand_meta.taxonomy_group,
            "hybrid_subtype": cand_meta.hybrid_subtype,
            "track": cand_meta.track,
            "track_label": _format_track_label(
                cand_meta.track,
                cand_meta.uses_external_ml,
                cand_meta.paradigm,
                cand_meta.taxonomy_group,
                cand_meta.hybrid_subtype,
                cand_meta.hardware_tier,
            ),
            "uses_orthosteric_seed": cand_meta.uses_orthosteric_seed,
            "uses_external_ml": cand_meta.uses_external_ml,
            "training_source": cand_meta.training_source,
            "n_total": cand_rates["n_total"],
            "n_ok": cand_rates["n_ok"],
            "completion_rate": cand_rates["completion_rate"],
            "mean_pr_auc": cand_rates["mean_pr_auc"],
            "mean_auroc": cand_rates["mean_auroc"],
            "mean_max_ji_top5": cand_rates["mean_max_ji_top5"],
            "completed_mean_pr_auc": cand_rates["completed_mean_pr_auc"],
            "completed_mean_auroc": cand_rates["completed_mean_auroc"],
            "completed_mean_max_ji_top5": cand_rates["completed_mean_max_ji_top5"],
            "top5_hit_rate": cand_rates["top5_hit_rate"],
            "top5_any_overlap_rate": cand_rates["top5_any_overlap_rate"],
            "delta_pr_auc": comp.delta_pr_auc,
            "delta_auroc": comp.delta_auroc,
            "delta_max_ji_top5": comp.delta_max_ji_top5,
            "median_runtime_sec": cand_rates["median_runtime_sec"],
            "mean_runtime_sec": cand_rates["mean_runtime_sec"],
            "n_failed": cand_rates["n_failed"],
            "parity_status": comp.parity_status,
            "verdict": comp.verdict,
        }
        leaderboard.append(row_entry)

    # Wiesenfarth (2021) challengeR bootstrap P(rank=1) stability over paired PR-AUC matrix.
    rank1_stability: dict[str, float] | None = None
    if prepared and len(selected_base_records) >= 2:
        rank_names: list[str] = [base_meta.solver_name]
        rank_rows: list[np.ndarray] = [
            np.asarray([float(r.pr_auc or 0.0) for r in selected_base_records], dtype=np.float64)
        ]
        all_names: set[str] = {base_meta.solver_name} | {item["cand"].solver_metadata.solver_name for item in prepared}
        seen_names: set[str] = {base_meta.solver_name}
        for item in prepared:
            cname = item["cand"].solver_metadata.solver_name
            if cname not in seen_names:
                label_name = cname
            else:
                k = 2
                while f"{cname}#{k}" in seen_names or f"{cname}#{k}" in all_names:
                    k += 1
                label_name = f"{cname}#{k}"
            seen_names.add(label_name)
            rank_names.append(label_name)
            rank_rows.append(item["pr_cand"])
        if len(rank_rows) >= 2:
            rank1_stability = bootstrap_rank1_stability(
                np.vstack(rank_rows),
                solver_names=rank_names,
                n_resamples=n_resamples,
                seed=seed + 900,
            )

    # Explicit audit warnings for unverified invariance and live-vs-offline null asymmetry.
    unverified_inv_warning = bool(not base_inv_passed)
    offline_nulls_asym_warning = bool(
        baseline.eval_mode == "full" and any(c.nulls_mode != baseline.nulls_mode for c in candidates)
    )

    report = ComparisonReport(
        harness_version=HARNESS_VERSION,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        tier=baseline.tier,
        eval_mode=baseline.eval_mode,
        manifest_sha256=baseline.manifest_sha256,
        baseline_solver=base_meta.solver_name,
        baseline_path=str(base_p),
        candidate_paths=[str(p) for p in cand_ps],
        taxonomy_group_filter=taxonomy_group,
        target_subset_applied=target_subset_applied,
        unverified_invariance_warning=unverified_inv_warning,
        offline_nulls_asymmetry_warning=offline_nulls_asym_warning,
        rank1_stability=rank1_stability,
        leaderboard=leaderboard,
        comparisons=comparisons,
    )

    out_root = Path(base_dir).resolve() if base_dir is not None else None
    if out_md is not None:
        md_p = Path(out_md)
        if not md_p.is_absolute() and out_root is not None:
            md_p = out_root / md_p
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_comparison_markdown(report), encoding="utf-8")

    if out_json is not None:
        json_p = Path(out_json)
        if not json_p.is_absolute() and out_root is not None:
            json_p = out_root / json_p
        json_p.parent.mkdir(parents=True, exist_ok=True)
        json_p.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return report


def _fmt_float(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def render_comparison_rich_table(report: ComparisonReport) -> Table:
    """Build a Rich terminal table summarizing the comparison leaderboard."""
    subset_suffix = (
        f", subset={report.target_subset_applied['n_selected']}" if report.target_subset_applied is not None else ""
    )
    table = Table(
        title=(
            f"evalpipe v{report.harness_version} Comparison Leaderboard — "
            f"tier={report.tier}, mode={report.eval_mode}{subset_suffix}"
        )
    )
    table.add_column("Solver", style="bold")
    table.add_column("Track")
    table.add_column("Seeded", justify="center")
    table.add_column("ok/N", justify="right")
    table.add_column("PR-AUC", justify="right")
    table.add_column("PR-AUC (OK)", justify="right")
    table.add_column("ΔPR-AUC", justify="right")
    table.add_column("AUROC", justify="right")
    table.add_column("ΔAUROC", justify="right")
    table.add_column("max-JI@5", justify="right")
    table.add_column("Med/Mean RT(s)", justify="right")
    table.add_column("Parity")
    table.add_column("Verdict")

    for row in report.leaderboard:
        verdict = str(row["verdict"])
        if verdict == "SUPERIOR":
            v_str = "[green]SUPERIOR[/green]"
        elif verdict in ("CROSS_TRACK_UNCOMPARABLE", "SEED_REGIME_UNCOMPARABLE"):
            v_str = f"[yellow]{verdict}[/yellow]"
        elif verdict == "BASELINE":
            v_str = "[cyan]BASELINE[/cyan]"
        else:
            v_str = "[red]NOT_SUPERIOR[/red]"

        track_display = str(
            row.get("track_label")
            or _format_track_label(
                str(row["track"]),
                bool(row.get("uses_external_ml", False)),
                row.get("paradigm"),
                row.get("taxonomy_group"),
            )
        )
        seeded_str = "Yes" if row.get("uses_orthosteric_seed") else "No"
        n_ok = row.get("n_ok")
        n_tot = row.get("n_total")
        ok_n_str = f"{n_ok}/{n_tot}" if (n_ok is not None and n_tot is not None) else f"-/{row['n_failed']}f"
        med_rt = row.get("median_runtime_sec")
        mean_rt = row.get("mean_runtime_sec")
        rt_str = f"{med_rt:.2f}/{mean_rt:.2f}" if (med_rt is not None and mean_rt is not None) else "N/A"
        table.add_row(
            str(row["solver_name"]),
            track_display,
            seeded_str,
            ok_n_str,
            _fmt_float(row["mean_pr_auc"]),
            _fmt_float(row.get("completed_mean_pr_auc")),
            _fmt_float(row["delta_pr_auc"], signed=True),
            _fmt_float(row["mean_auroc"]),
            _fmt_float(row["delta_auroc"], signed=True),
            _fmt_float(row["mean_max_ji_top5"]),
            rt_str,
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
    ]
    if report.target_subset_applied is not None:
        n_sel = report.target_subset_applied.get("n_selected", 0)
        n_exc = len(report.target_subset_applied.get("excluded_ids", []))
        lines.append(f"- **Target Subset:** `n_selected={n_sel}` (`{n_exc}` excluded)")
    lines.extend(
        [
            "",
            "## Leaderboard",
            "",
            "| Solver | Track | Seeded | ok/N | PR-AUC | PR-AUC (OK) | ΔPR-AUC | AUROC | ΔAUROC | max-JI@Top-5 | Δmax-JI@Top-5 | Med/Mean RT (s) | Failed | Parity | Verdict |",
            "| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in report.leaderboard:
        track_display = str(
            row.get("track_label")
            or _format_track_label(
                str(row["track"]),
                bool(row.get("uses_external_ml", False)),
                row.get("paradigm"),
                row.get("taxonomy_group"),
            )
        )
        seeded_str = "Yes" if row.get("uses_orthosteric_seed") else "No"
        n_ok = row.get("n_ok")
        n_tot = row.get("n_total")
        ok_n_str = f"{n_ok}/{n_tot}" if (n_ok is not None and n_tot is not None) else "N/A"
        med_rt = row.get("median_runtime_sec")
        mean_rt = row.get("mean_runtime_sec")
        rt_str = f"{med_rt:.2f}/{mean_rt:.2f}" if (med_rt is not None and mean_rt is not None) else "N/A"
        lines.append(
            f"| `{row['solver_name']}` | {track_display} | {seeded_str} | {ok_n_str} | "
            f"{_fmt_float(row['mean_pr_auc'])} | {_fmt_float(row.get('completed_mean_pr_auc'))} | "
            f"{_fmt_float(row['delta_pr_auc'], signed=True)} | "
            f"{_fmt_float(row['mean_auroc'])} | {_fmt_float(row['delta_auroc'], signed=True)} | "
            f"{_fmt_float(row['mean_max_ji_top5'])} | {_fmt_float(row['delta_max_ji_top5'], signed=True)} | "
            f"{rt_str} | {row['n_failed']} | `{row['parity_status']}` | **{row['verdict']}** |"
        )

    for comp in report.comparisons:
        crit = comp.neutral_superiority_gate.get("criteria", {})
        lines.extend(
            [
                "",
                f"## Pairwise Details: `{comp.candidate_name}` vs. `{comp.baseline_name}`",
                "",
                f"- **Parity:** `{comp.parity_status}` (`parity_comparable={comp.parity_comparable}`, `ml_parity={comp.ml_parity}`)",
                f"- **Verdict:** **{comp.verdict}** (`n_paired_targets={comp.n_paired_targets}`, `m_within={comp.n_family_tests}`"
                + (
                    f", `m_global={comp.global_holm_family_size}`, "
                    f"`p_holm_global_pr_auc={_fmt_float(comp.global_p_holm_pr_auc)}`"
                    if comp.global_holm_family_size is not None
                    else ""
                )
                + ")",
                f"- **Neutral Superiority Gate:** PR-AUC Gate=`{crit.get('pass_pr_auc_gate')}`, "
                f"AUROC Co-Gate=`{crit.get('pass_auroc_co_gate')}`, "
                f"Prevalence Neutrality=`{crit.get('pass_prevalence_neutrality')}`",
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

        cc = comp.cluster_collapsed_summary
        if cc and cc.get("n_clusters", 0) > 0:
            cc_gate = cc.get("neutral_superiority_gate") or {}
            lines.extend(
                [
                    "",
                    "### Family-Cluster-Collapsed Summary",
                    "",
                    f"- **Effective Clusters (`N_eff`):** `{cc['n_clusters']}` "
                    f"(from `n={cc['n_paired_targets']}`; multi-member: `{cc.get('multi_member_clusters', {})}`)",
                    f"- **Cluster-Collapsed ΔPR-AUC:** `{_fmt_float(cc.get('delta_pr_auc'), signed=True)}` "
                    f"(base `{_fmt_float(cc.get('mean_pr_auc_baseline'))}` → cand `{_fmt_float(cc.get('mean_pr_auc_candidate'))}`), "
                    f"**ΔAUROC:** `{_fmt_float(cc.get('delta_auroc'), signed=True)}`, "
                    f"**Δmax-JI@Top-5:** `{_fmt_float(cc.get('delta_max_ji_top5'), signed=True)}`, "
                    f"**Gate Passed:** `{cc_gate.get('passed')}`",
                ]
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
