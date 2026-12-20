"""Unit and regression tests for ``scripts/run_benchmarks.py`` (evalpipe 0.6.0 / v1.3 / schema v4.0.0)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import run_benchmarks as rb

from allostery.registry import (
    ABLATION_COMPANION_PAIRS,
    get_solver_spec,
    get_tier1_leakage_clean_targets,
    get_tier1_strict_l0_clean_targets,
    list_solvers,
    register_solver,
    resolve_solver,
    unregister_solver,
)
from evalpipe.contract import (
    ComparisonReport,
    DistilledComparisonEntry,
    DistilledComparisonReport,
    DistilledCrossParadigmChampions,
    DistilledLeakageComparisonReport,
    DistilledParadigmComparisonsReport,
    DistilledSolverSummary,
    DistilledSpecificityPanelReport,
    EvaluationRunReport,
    PairwiseComparisonResult,
    SolverMetadata,
    SolverOutput,
    SpecificityReport,
    SpecificityTargetRecord,
    TargetEvalRecord,
)

_REAL_GIT_COMMIT_SHA = rb._git_commit_sha
_CACHED_MANIFEST_SHAS: dict[str, str] = {}


@pytest.fixture(autouse=True)
def _clean_git_and_external_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pin deterministic clean git SHA and isolate dynamic external solver cache across tests."""
    monkeypatch.setattr(rb, "_git_commit_sha", lambda *a, **k: "abc1234")
    rb.clear_external_solver_cache()
    try:
        yield
    finally:
        rb.clear_external_solver_cache()


def _locked_manifest_sha(tier: str) -> str:
    if tier not in _CACHED_MANIFEST_SHAS:
        _, sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, tier)
        _CACHED_MANIFEST_SHAS[tier] = sha
    return _CACHED_MANIFEST_SHAS[tier]


def _make_manifest_aligned_run(
    solver_name: str,
    target_ids: list[str],
    pr_auc: float,
    *,
    tier: str = "tier1_dev",
    manifest_sha256: str | None = None,
) -> EvaluationRunReport:
    meta = resolve_solver(solver_name, include_ablations=True)().metadata
    sha = manifest_sha256 if manifest_sha256 is not None else _locked_manifest_sha(tier)
    recs = [
        TargetEvalRecord(
            target_id=tid,
            tier=tier,
            stratum="preformed" if idx % 2 == 0 else "cryptic",
            archetype="compact_globular",
            apo_pdb="1AAA",
            resolution_tier="R1",
            b_factor_valid=True,
            n_residues=200,
            status="ok",
            runtime_sec=0.1,
            pr_auc=pr_auc,
            auroc=0.65,
            max_ji_top5=0.20,
            pi_p=0.05,
            n_distal_eligible=150,
            n_allosteric_distal=10,
        )
        for idx, tid in enumerate(target_ids)
    ]
    blk = {
        "n": len(recs),
        "n_ok": len(recs),
        "n_failed": 0,
        "completion_rate": 1.0,
        "mean_pr_auc": pr_auc,
        "mean_auroc": 0.65,
        "mean_max_ji_top5": 0.20,
    }
    return EvaluationRunReport(
        timestamp_utc="2026-12-19T00:00:00Z",
        git_commit_sha="deadbeef",
        tier=tier,  # type: ignore[arg-type]
        eval_mode="full",
        nulls_mode="live_full",
        beta=0.5,
        seed=42,
        manifest_sha256=sha,
        solver_spec=rb.solver_spec_string(solver_name),
        solver_sha256="b" * 64,
        solver_metadata=meta,
        n_targets_total=len(recs),
        n_evaluated=len(recs),
        n_failed=0,
        invariance_check={
            "target_id": target_ids[0],
            "targets_checked": [target_ids[0]],
            "invariance_mode": meta.invariance_mode,
            "max_abs_score_drift": 0.0,
            "max_abs_cmat_drift": None,
            "cmat_checked": False,
            "passed": True,
            "error": None,
        },
        aggregate_summary={"overall": blk, "preformed": blk, "cryptic": blk},
        records=recs,
    )


def _make_specificity_report_with_records(
    solver_name: str,
    n_pos: int,
    n_neg: int,
    z_sep: float,
    *,
    pos_ids: list[str] | None = None,
    neg_ids: list[str] | None = None,
    positive_manifest_sha256: str | None = None,
    negative_manifest_sha256: str | None = None,
) -> SpecificityReport:
    meta = resolve_solver(solver_name, include_ablations=True)().metadata
    p_ids = pos_ids if pos_ids is not None else [f"P{i}" for i in range(n_pos)]
    n_ids = neg_ids if neg_ids is not None else [f"N{i}" for i in range(n_neg)]
    pos_sha = positive_manifest_sha256 if positive_manifest_sha256 is not None else _locked_manifest_sha(rb.LOCKED_TIER)
    neg_sha = (
        negative_manifest_sha256 if negative_manifest_sha256 is not None else _locked_manifest_sha(rb.RIGID_NEG_TIER)
    )
    return SpecificityReport(
        timestamp_utc="2026-12-19T00:00:00Z",
        git_commit_sha="deadbeef",
        positive_manifest_sha256=pos_sha,
        negative_manifest_sha256=neg_sha,
        solver_metadata=meta,
        status="ok",
        n_positive_total=len(p_ids),
        n_negative_total=len(n_ids),
        z_spatial_sep_auroc=z_sep,
        positive_records=[
            SpecificityTargetRecord(
                target_id=tid,
                cohort="positive",
                tier="tier1_dev",
                n_residues=200,
                n_surface_eligible=120,
                status="ok",
            )
            for tid in p_ids
        ],
        negative_records=[
            SpecificityTargetRecord(
                target_id=tid,
                cohort="rigid_negative",
                tier="aux_rigid_negatives",
                n_residues=200,
                n_surface_eligible=120,
                status="ok",
            )
            for tid in n_ids
        ],
    )


def _make_dummy_manifest_entry(target_id: str = "T1") -> Any:
    return type(
        "_DummyEntry",
        (),
        {
            "target_id": target_id,
            "apo_cif_path": f"{target_id}.cif",
            "apo_chains": ["A"],
            "apo_resolution_A": 2.0,
            "orthosteric_residues": ["A:10", "A:11"],
            "min_seq": None,
            "max_seq": None,
            "scope_note": "",
            "notes": "",
        },
    )()


def _patch_ablation_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pr_auc_fn: Callable[[Any, Any, SolverOutput | None], float] | float = 0.10,
    auroc: float = 0.60,
    max_ji_top5: float = 0.10,
    manifest_entries: list[Any] | None = None,
    manifest_sha: str = "sha",
    solver_loader: Callable[[str, Any], tuple[Any, str]] | None = None,
    patch_invoke: bool = True,
) -> None:
    """Shared stub for resolution-degradation (R1->R2 / R1->R3) pipeline tests."""
    if manifest_entries is not None:
        monkeypatch.setattr(
            rb,
            "_load_and_verify_tier_manifest",
            lambda *a, **k: (type("_M", (), {"entries": manifest_entries})(), manifest_sha, {}),
        )
    monkeypatch.setattr(rb, "load_and_clean_structure", lambda *a, **k: "STRUCT_R1")
    monkeypatch.setattr(rb, "degrade_structure_to_r2", lambda s: "STRUCT_R2")
    monkeypatch.setattr(rb, "degrade_structure_to_r3", lambda s: "STRUCT_R3")
    monkeypatch.setattr(rb, "build_structural_graph", lambda s, beta=0.5: f"GRAPH_{s}")
    if solver_loader is not None:
        monkeypatch.setattr(rb, "load_solver", solver_loader)
    if patch_invoke:
        monkeypatch.setattr(
            rb,
            "_invoke_solver_safely",
            lambda solver_obj, *a, **k: (
                SolverOutput(
                    target_id="T1",
                    residue_keys=["A:1"],
                    residue_scores=[0.5],
                    metadata=solver_obj.metadata,
                ),
                None,
                None,
                0.05,
            ),
        )

    def _fake_score(entry: Any, struct: Any, out: SolverOutput | None, **kw: Any) -> TargetEvalRecord:
        pr = pr_auc_fn(entry, struct, out) if callable(pr_auc_fn) else float(pr_auc_fn)
        return TargetEvalRecord(
            target_id=entry.target_id,
            tier=rb.LOCKED_TIER,
            stratum="preformed",
            archetype="compact_globular",
            apo_pdb="1AAA",
            resolution_tier="R2" if struct == "STRUCT_R2" else "R3",
            b_factor_valid=False,
            n_residues=100,
            status="ok",
            pr_auc=pr,
            auroc=auroc,
            max_ji_top5=max_ji_top5,
        )

    monkeypatch.setattr(rb, "_score_degraded_target", _fake_score)


def _make_sample_run_report(
    *,
    solver_name: str = "grasp",
    taxonomy_group: str = "deep_learning",
    paradigm: str = "ml_dl",
    tier: str = "tier1_dev",
    uses_external_ml: bool = True,
    uses_se3_canonicalization: bool = True,
    raw_native_se3_drift: float | None = 0.864613,
    training_source: str | None = "Crystal_Holo_scPDB2017",
    mean_pr_auc: float = 0.245228,
    target_ids: list[str] | None = None,
    manifest_sha256: str | None = None,
) -> EvaluationRunReport:
    meta = SolverMetadata(
        solver_name=solver_name,
        family="gatv2_surface_graph",
        paradigm=paradigm,  # type: ignore[arg-type]
        taxonomy_group=taxonomy_group,  # type: ignore[arg-type]
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=uses_external_ml,
        r3_policy="unsupported",
        uses_se3_canonicalization=uses_se3_canonicalization,
        raw_native_se3_drift=raw_native_se3_drift,
        training_source=training_source,
    )
    c2a_specs = [
        (0.010, 0.001, 2.10, 5.20),
        (0.020, 0.002, 1.80, 4.80),
        (0.040, 0.005, 1.50, 4.10),
        (0.250, 0.010, 0.50, 2.30),
        (0.600, 0.400, -0.20, 0.80),
    ]
    eff_tids = target_ids if target_ids is not None else [f"T{idx + 1}" for idx in range(len(c2a_specs))]
    eff_sha = manifest_sha256 if manifest_sha256 is not None else "deadbeef"
    records: list[TargetEvalRecord] = []
    for idx, tid in enumerate(eff_tids):
        c2a: dict[str, Any] | None = None
        if idx < len(c2a_specs):
            p_prim, p_emp, patch_z, res_z = c2a_specs[idx]
            c2a = {
                "p_primary": p_prim,
                "p_empirical_contiguous_patch": p_prim,
                "p_empirical": p_emp,
                "patch_z_score": patch_z,
                "z_score": res_z,
                "patch_null_strategy": "single_patch_symmetry_preserving",
            }
        records.append(
            TargetEvalRecord(
                target_id=tid,
                tier=tier,
                stratum="preformed" if idx < 3 else "cryptic",
                archetype="compact_globular",
                apo_pdb=f"1AA{idx % 10}",
                resolution_tier="R1",
                b_factor_valid=True,
                n_residues=200,
                status="ok",
                runtime_sec=1.5,
                pr_auc=mean_pr_auc,
                auroc=0.69,
                max_ji_top5=0.16,
                top1_hit=idx == 0,
                top3_hit=idx < 2,
                top5_hit=idx < 2,
                control2a=c2a,
            )
        )
    block = {
        "n": len(records),
        "n_ok": len(records),
        "n_failed": 0,
        "completion_rate": 1.0,
        "mean_pr_auc": mean_pr_auc,
        "median_pr_auc": mean_pr_auc,
        "mean_auroc": 0.69,
        "mean_max_ji_top5": 0.16,
        "top1_hit_rate": 0.2,
        "top3_hit_rate": 0.4,
        "top5_hit_rate": 0.4,
        "median_runtime_sec": 1.5,
        "mean_runtime_sec": 1.5,
    }
    return EvaluationRunReport(
        timestamp_utc="2026-12-18T00:00:00Z",
        git_commit_sha="abc1234",
        tier=tier,  # type: ignore[arg-type]
        eval_mode="full",
        nulls_mode="live_full",
        manifest_sha256=eff_sha,
        solver_metadata=meta,
        n_targets_total=len(records),
        n_evaluated=len(records),
        n_failed=0,
        invariance_check={
            "passed": True,
            "invariance_mode": "strict_deterministic",
            "max_abs_score_drift": 1.2e-12,
            "max_abs_cmat_drift": 0.0,
        },
        aggregate_summary={"overall": block, "preformed": block, "cryptic": block},
        records=records,
    )


def _make_sample_comparison(
    *,
    baseline_name: str = "fpocket_volume",
    candidate_name: str = "grasp",
    p_one_sided_pr: float = 0.001,
    p_one_sided_au: float = 0.002,
    global_p_holm_pr: float | None = 0.0412,
    global_p_holm_au: float | None = 0.0824,
) -> PairwiseComparisonResult:
    return PairwiseComparisonResult(
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        baseline_track="B",
        candidate_track="B",
        baseline_uses_orthosteric_seed=False,
        candidate_uses_orthosteric_seed=False,
        baseline_taxonomy_group="classical",
        candidate_taxonomy_group="deep_learning",
        parity_status="ml_vs_physics_warning",
        seed_parity="same_seed_regime",
        ml_parity="ml_vs_physics_cross_paradigm",
        parity_comparable=True,
        n_paired_targets=27,
        n_family_tests=13,
        global_holm_family_size=42,
        global_p_holm_pr_auc=global_p_holm_pr,
        global_p_holm_auroc=global_p_holm_au,
        mean_pr_auc_baseline=0.1304,
        mean_pr_auc_candidate=0.2452,
        delta_pr_auc=0.1148,
        mean_auroc_baseline=0.6195,
        mean_auroc_candidate=0.6876,
        delta_auroc=0.0681,
        mean_max_ji_top5_baseline=0.1349,
        mean_max_ji_top5_candidate=0.1588,
        delta_max_ji_top5=0.0239,
        neutral_superiority_gate={
            "passed": True,
            "criteria": {
                "pass_pr_auc_gate": True,
                "pass_auroc_co_gate": True,
                "pass_prevalence_neutrality": True,
            },
            "pr_auc_gate": {
                "passed": True,
                "p_holm": min(1.0, p_one_sided_pr * 13),
                "r_rb": 0.72,
                "ipw_mean_diff": 0.11,
                "thresholds": {"alpha": 0.05, "enforce_stratum_guard": True},
                "criteria": {
                    "pass_p_holm": True,
                    "pass_practical_delta": True,
                    "pass_r_rb": True,
                    "pass_bca_lcl": True,
                    "pass_no_stratum_cancellation": True,
                    "pass_ipw_positive": True,
                    "pass_stratum_non_regression": True,
                },
                "wilcoxon": {
                    "p_one_sided_greater": p_one_sided_pr,
                    "p_two_sided": min(1.0, 2.0 * p_one_sided_pr),
                },
                "bca_ci": {"ci_low": 0.05, "ci_high": 0.18},
            },
            "auroc_gate": {
                "passed": True,
                "p_holm": min(1.0, p_one_sided_au * 13),
                "r_rb": 0.65,
                "ipw_mean_diff": 0.06,
                "wilcoxon": {
                    "p_one_sided_greater": p_one_sided_au,
                    "p_two_sided": min(1.0, 2.0 * p_one_sided_au),
                },
                "bca_ci": {"ci_low": 0.01, "ci_high": 0.12},
            },
            "prevalence_neutrality": {"prevalence_neutral_pass": True},
        },
        tost_rope_equivalence={"equivalent": False, "non_inferior": True},
        bayesian_signed_rank={"p_left": 0.01, "p_rope": 0.04, "p_right": 0.95},
        verdict="SUPERIOR",
    )


def test_parse_token_list_comma_and_space_separated() -> None:
    assert rb.parse_token_list(None) is None
    assert rb.parse_token_list(["pykvfinder,apop", "p2rank"]) == ["pykvfinder", "apop", "p2rank"]
    assert rb.parse_token_list(["a, b , a", "c"]) == ["a", "b", "c"]


def test_resolve_stages_validation_and_expansion() -> None:
    assert rb.resolve_stages(["all"]) == ["full", "specificity", "ablations", "kinase", "compare", "distill"]
    assert rb.resolve_stages(["full,r1_to_r2,r1_to_r3", "kinase", "compare"]) == [
        "full",
        "r1_to_r2",
        "r1_to_r3",
        "kinase",
        "compare",
    ]
    with pytest.raises(ValueError, match="Unknown stage"):
        rb.resolve_stages(["bogus_stage"])


def test_resolve_solvers_and_paradigms_5_paradigm_and_ablations() -> None:
    solvers, paradigms = rb.resolve_solvers_and_paradigms("all", ["pykvfinder,apop", "p2rank", "ctqw_rin_mohtashim"])
    assert solvers == ["pykvfinder", "apop", "p2rank", "ctqw_rin_mohtashim"]
    assert paradigms == ["classical", "hybrid", "traditional_ml", "quantum"]

    # Default canonical run evaluates all registered active solvers across all 5 paradigms dynamically
    expected_active = list_solvers(include_sanity=True, include_ablations=False)
    expected_non_ctrl = list_solvers(include_sanity=False, include_ablations=False)
    expected_with_abl = list_solvers(include_sanity=True, include_ablations=True)

    all_solvers, all_paradigms = rb.resolve_solvers_and_paradigms("all", None)
    assert len(all_solvers) == len(expected_active)
    assert set(all_solvers) == set(expected_active)
    assert all_paradigms == list(rb.CORE_PARADIGMS)
    assert rb.global_holm_family_size() == len(expected_non_ctrl)

    # --include-ablations adds quarantined PAVA-detrended companions while m_global stays unchanged
    all_with_abl, _ = rb.resolve_solvers_and_paradigms("all", None, include_ablations=True)
    assert len(all_with_abl) == len(expected_with_abl)
    assert set(all_with_abl) == set(expected_with_abl)
    assert rb.global_holm_family_size() == len(expected_non_ctrl)
    for _, det_name in ABLATION_COMPANION_PAIRS:
        assert det_name in all_with_abl
        assert det_name not in all_solvers

    # Explicit ablation solver resolves even when include_ablations=False
    first_det = ABLATION_COMPANION_PAIRS[0][1]
    exp_abl, exp_p = rb.resolve_solvers_and_paradigms("all", [first_det])
    assert exp_abl == [first_det]
    assert exp_p == ["classical"]

    q_solvers, q_paradigms = rb.resolve_solvers_and_paradigms("quantum", None)
    assert q_solvers == list(list_solvers("quantum", include_ablations=False))
    assert len(q_solvers) >= 1
    assert q_paradigms == ["quantum"]

    # Unknown and retired solvers are rejected
    with pytest.raises(ValueError, match="Unknown solver"):
        rb.resolve_solvers_and_paradigms("all", ["not_a_real_solver"])
    with pytest.raises(ValueError, match="Unknown solver"):
        rb.resolve_solvers_and_paradigms("all", ["proflex_" + "rigidity"])
    with pytest.raises(ValueError, match="Unknown solver"):
        rb.resolve_solvers_and_paradigms("all", ["stt_kirchhoff_" + "compliance"])


def test_uniform_output_paths_kinase_tier_and_v13_stamps(tmp_path: Path) -> None:
    assert rb.run_report_path(tmp_path, "pykvfinder") == (
        tmp_path / "classical" / "runs" / "pykvfinder_tier1_full.json"
    )
    assert rb.run_report_path(tmp_path, "random_noise") == (
        tmp_path / "classical" / "runs" / "random_noise_tier1_full.json"
    )
    assert rb.run_report_path(tmp_path, "ctqw_rin_mohtashim") == (
        tmp_path / "quantum" / "runs" / "ctqw_rin_mohtashim_tier1_full.json"
    )
    assert rb.kinase_report_path(tmp_path, "ctqw_rin_mohtashim") == (
        tmp_path / "quantum" / "kinase" / "ctqw_rin_mohtashim_aux_kinase_full.json"
    )
    assert rb.specificity_report_path(tmp_path, "apop") == (
        tmp_path / "hybrid" / "specificity" / "apop_specificity.json"
    )
    assert rb.ablation_report_path(tmp_path, "deep_learning", "r1_to_r2") == (
        tmp_path / "deep_learning" / "ablations" / "deep_learning_r1_to_r2_ablation.json"
    )
    assert rb.ablation_report_path(tmp_path, "quantum", "r1_to_r3") == (
        tmp_path / "quantum" / "ablations" / "quantum_r1_to_r3_ablation.json"
    )

    with pytest.raises(ValueError, match="Unsupported benchmark tier"):
        rb.run_report_path(tmp_path, "pykvfinder", tier="tier2_holdout")  # type: ignore[arg-type]

    stamp = rb._base_stamp(manifest_sha256="abc123")
    assert stamp["protocol_version"] == rb.PROTOCOL_VERSION
    assert stamp["harness_version"] == rb.HARNESS_VERSION
    assert stamp["dataset_version"] == rb.DATASET_VERSION
    assert stamp["schema_version"] == rb.DISTILLED_SCHEMA_VERSION == "4.0.0"


def test_distillation_preserves_control2a_and_se3_canonicalization(
    tmp_path: Path,
) -> None:
    """Control 2A n_p_lt_005 > 0, patch_z vs residue_z, and uses_se3_canonicalization=True survive v4.0.0 distillation."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    _, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    kin_manifest, kin_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    kin_ids = [e.target_id for e in kin_manifest.entries]

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    rep = _make_sample_run_report(
        solver_name="grasp",
        taxonomy_group="deep_learning",
        paradigm="ml_dl",
        uses_external_ml=True,
        uses_se3_canonicalization=True,
        raw_native_se3_drift=0.864613,
        training_source="Crystal_Holo_scPDB2017",
        target_ids=t1_ids,
        manifest_sha256=t1_sha,
    )
    rep_path = rb.run_report_path(out_dir, "grasp", "full")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(rep.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Companion aux_kinase_allostery run to verify kinase distillation
    krep = _make_sample_run_report(
        solver_name="grasp",
        taxonomy_group="deep_learning",
        paradigm="ml_dl",
        tier="aux_kinase_allostery",
        uses_external_ml=True,
        uses_se3_canonicalization=True,
        raw_native_se3_drift=0.864613,
        training_source="Crystal_Holo_scPDB2017",
        mean_pr_auc=0.3125,
        target_ids=kin_ids,
        manifest_sha256=kin_sha,
    )
    krep_path = rb.kinase_report_path(out_dir, "grasp", "full")
    krep_path.parent.mkdir(parents=True, exist_ok=True)
    krep_path.write_text(krep.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Write R1->R2 and specificity summaries with canonical provenance stamps
    r2_path = rb.ablation_report_path(out_dir, "deep_learning", "r1_to_r2")
    r2_path.parent.mkdir(parents=True, exist_ok=True)
    r2_path.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "solvers": [
                    {
                        "solver_name": "grasp",
                        "r2_compatibility": "native",
                        "r2_n_ok": len(t1_ids),
                        "r2_mean_pr_auc": 0.0884,
                        "delta_pr_auc": -0.1568,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sp_path = rb.specificity_summary_path(out_dir, "deep_learning")
    sp_path.parent.mkdir(parents=True, exist_ok=True)
    sp_path.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=rn_sha, tier=rb.RIGID_NEG_TIER, eval_mode="full"),
                "positive_manifest_sha256": t1_sha,
                "n_spatial_permutations": rb.DEFAULT_N_SPATIAL_PERMUTATIONS,
                "solvers": [
                    {
                        "solver_name": "grasp",
                        "status": "ok",
                        "z_spatial_sep_auroc": 0.72,
                        "size_residualized_sep_auroc": 0.70,
                        "h_star_annular_sep_auroc": 0.78,
                        "adaptive_far": 0.18,
                        "n_false_alarms": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    written = rb.distill_compact_results(
        ["deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
    )
    assert "deep_learning_tier1_summary.json" in written
    assert "deep_learning_aux_rigid_specificity.json" in written
    assert "deep_learning_aux_kinase_summary.json" in written
    assert all(nbytes <= rb.MAX_EXPERIMENT_JSON_BYTES for nbytes in written.values())

    summary_json = json.loads((res_dir / "deep_learning_tier1_summary.json").read_text(encoding="utf-8"))
    assert summary_json["schema_version"] == "4.0.0"
    assert summary_json["dataset_version"] == rb.DATASET_VERSION
    assert summary_json["protocol_version"] == rb.PROTOCOL_VERSION
    assert summary_json["global_holm_family_size"] == rb.global_holm_family_size()

    # Compact to_compact_dict() omits permanently-None keys while remaining DistilledSolverSummary-valid
    raw_grasp = summary_json["solvers"]["grasp"]
    assert "hybrid_subtype" not in raw_grasp
    assert "quantum_execution_mode" not in raw_grasp
    assert "r1_to_r3_summary" not in raw_grasp
    distilled = DistilledSolverSummary.model_validate(raw_grasp)
    assert distilled.uses_se3_canonicalization is True
    assert distilled.raw_native_se3_drift == pytest.approx(0.864613)
    assert distilled.training_source == "Crystal_Holo_scPDB2017"
    assert distilled.control2a.n_evaluated == 5
    assert distilled.control2a.n_p_lt_005 == 3
    assert distilled.control2a.n_p_residue_lt_005 == 4
    assert distilled.control2a.mean_patch_z_score == pytest.approx(1.14)
    assert distilled.control2a.mean_residue_z_score == pytest.approx(3.44)
    assert distilled.control2a.patch_null_strategy == "single_patch_symmetry_preserving"
    assert distilled.r1_to_r2_summary is not None
    assert distilled.r1_to_r2_summary["r2_mean_pr_auc"] == pytest.approx(0.0884)
    assert distilled.specificity_summary is not None
    assert distilled.specificity_summary["h_star_annular_sep_auroc"] == pytest.approx(0.78)

    kinase_json = json.loads((res_dir / "deep_learning_aux_kinase_summary.json").read_text(encoding="utf-8"))
    assert kinase_json["dataset_tier"] == "aux_kinase_allostery"
    assert kinase_json["n_targets"] == len(kin_ids)
    raw_k = kinase_json["solvers"]["grasp"]
    assert "zero_leakage_summary" not in raw_k
    assert "r1_to_r2_summary" not in raw_k
    assert "specificity_summary" not in raw_k
    k_distilled = DistilledSolverSummary.model_validate(raw_k)
    assert k_distilled.mean_pr_auc == pytest.approx(0.3125)
    assert k_distilled.uses_se3_canonicalization is True
    assert k_distilled.control2a.n_p_lt_005 == 3
    assert k_distilled.zero_leakage_summary is None


def test_compact_comparison_distillation_preserves_p_holm_global_and_baseline_solver() -> None:
    """Pydantic comparison distillation preserves p_holm_global, TOST/ROPE, and non-empty baseline_solver."""
    comp = _make_sample_comparison(
        baseline_name="fpocket_volume",
        candidate_name="grasp",
        global_p_holm_pr=0.0412,
        global_p_holm_au=0.0824,
    )
    report = ComparisonReport(
        timestamp_utc="2026-12-18T00:00:00Z",
        tier="tier1_dev",
        eval_mode="full",
        manifest_sha256="deadbeef",
        baseline_solver="",  # Intentionally empty to test fallback from comparisons[0].baseline_name
        baseline_path="outputs/runs/classical/runs/fpocket_volume_tier1_full.json",
        candidate_paths=["outputs/runs/deep_learning/runs/grasp_tier1_full.json"],
        rank1_stability={"grasp": 0.91, "fpocket_volume": 0.09},
        comparisons=[comp],
    )

    compact_entry = rb._compact_comparison_entry(comp.model_dump(mode="json"))
    assert compact_entry is not None
    validated_entry = DistilledComparisonEntry.model_validate(compact_entry)
    assert validated_entry.pr_auc_gate["p_holm_global"] == pytest.approx(0.0412)
    assert validated_entry.auroc_gate["p_holm_global"] == pytest.approx(0.0824)
    assert validated_entry.auroc_gate["ipw_mean_diff"] == pytest.approx(0.06)
    assert validated_entry.tost_rope_equivalence == {"equivalent": False, "non_inferior": True}
    assert validated_entry.bayesian_signed_rank == {"p_left": 0.01, "p_rope": 0.04, "p_right": 0.95}

    compact_rep = rb._compact_compare_report(report.model_dump(mode="json"))
    validated_rep = DistilledComparisonReport.model_validate(compact_rep)
    assert validated_rep.baseline_solver == "fpocket_volume"
    assert validated_rep.n_family_tests == 13
    assert validated_rep.rank1_stability == {"grasp": 0.91, "fpocket_volume": 0.09}
    assert validated_rep.comparisons[0].pr_auc_gate["p_holm_global"] == pytest.approx(0.0412)

    # SEED_REGIME_UNCOMPARABLE entries must NOT inflate top-level n_family_tests
    comp_a = _make_sample_comparison(candidate_name="grasp").model_copy(update={"n_family_tests": 2})
    comp_b = _make_sample_comparison(candidate_name="p2rank").model_copy(update={"n_family_tests": 2})
    comp_uncomp = PairwiseComparisonResult.model_validate(
        {
            **_make_sample_comparison(candidate_name="essa_track_a").model_dump(mode="json"),
            "parity_comparable": False,
            "parity_status": "seed_mismatch_warning",
            "seed_parity": "seeded_vs_unseeded_warning",
            "verdict": "SEED_REGIME_UNCOMPARABLE",
            "n_family_tests": 2,
        }
    )
    mixed_report = ComparisonReport.model_validate(
        ComparisonReport(
            timestamp_utc="2026-12-18T00:00:00Z",
            tier="tier1_dev",
            eval_mode="full",
            manifest_sha256="deadbeef",
            baseline_solver="fpocket_volume",
            baseline_path="base.json",
            candidate_paths=["a.json", "b.json", "c.json"],
            comparisons=[comp_a, comp_b, comp_uncomp],
        ).model_dump(mode="json")
    )
    mixed_distilled = DistilledComparisonReport.model_validate(rb._compact_compare_report(mixed_report))
    assert len(mixed_distilled.comparisons) == 3
    assert mixed_distilled.n_family_tests == 2


def test_stepdown_holm_avoids_single_candidate_bonferroni_degradation() -> None:
    """Step-down Holm across 2 pairs yields [0.04, 0.04], NOT Bonferroni [0.04, 0.06]."""
    c1 = _make_sample_comparison(
        candidate_name="grasp",
        p_one_sided_pr=0.02,
        p_one_sided_au=0.01,
        global_p_holm_pr=None,
        global_p_holm_au=None,
    ).model_dump(mode="json")
    c2 = _make_sample_comparison(
        candidate_name="unisite_3d",
        p_one_sided_pr=0.03,
        p_one_sided_au=0.04,
        global_p_holm_pr=None,
        global_p_holm_au=None,
    ).model_dump(mode="json")

    adjusted = rb._apply_stepdown_holm_to_pair_dicts([c1, c2], global_m=42)
    assert len(adjusted) == 2
    assert adjusted[0]["n_family_tests"] == 2
    assert adjusted[0]["global_holm_family_size"] == 42
    assert adjusted[0]["neutral_superiority_gate"]["pr_auc_gate"]["p_holm"] == pytest.approx(0.04)
    assert adjusted[1]["neutral_superiority_gate"]["pr_auc_gate"]["p_holm"] == pytest.approx(0.04)
    assert adjusted[1]["verdict"] == "SUPERIOR"
    assert adjusted[0]["global_p_holm_pr_auc"] == pytest.approx(0.84)


def test_r1_to_r2_and_r1_to_r3_enforce_seed_stripping_and_watchdog(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both R1->R2 and R1->R3 strip orthosteric seeds for unseeded solvers and route via watchdog."""
    seen_calls: list[tuple[str, list[str]]] = []

    class _DummyUnseededSolver:
        def __init__(self) -> None:
            self.metadata = SolverMetadata(
                solver_name="pykvfinder",
                family="cavity",
                paradigm="classical_physics",
                taxonomy_group="classical",
                track="B",
                uses_orthosteric_seed=False,
                uses_custom_graph=True,
                uses_external_ml=False,
                r3_policy="unsupported",
            )

        def solve(self, *args: Any, **kwargs: Any) -> SolverOutput:
            raise AssertionError("Raw solver.solve() must NEVER bypass run_solver_with_watchdog!")

    _patch_ablation_pipeline(
        monkeypatch,
        pr_auc_fn=0.11,
        auroc=0.61,
        max_ji_top5=0.15,
        manifest_entries=[_make_dummy_manifest_entry("T1")],
        solver_loader=lambda spec, base_dir=None: (_DummyUnseededSolver(), "sha"),
        patch_invoke=False,
    )

    def _fake_watchdog(
        solver_obj: Any, structure: Any, graph: Any, ortho_keys: list[str], **kwargs: Any
    ) -> SolverOutput:
        seen_calls.append((str(structure), list(ortho_keys)))
        return SolverOutput(
            target_id="T1",
            residue_keys=["A:1"],
            residue_scores=[0.5],
            metadata=solver_obj.metadata,
        )

    monkeypatch.setattr(rb, "run_solver_with_watchdog", _fake_watchdog)

    r2_written = rb.run_r1_to_r2_ablations(["pykvfinder"], output_dir=tmp_path)
    r3_written = rb.run_r1_to_r3_ablations(["pykvfinder"], output_dir=tmp_path)

    assert seen_calls == [("STRUCT_R2", []), ("STRUCT_R3", [])]
    assert r2_written["classical"]["ablation"] == "synthetic_r1_to_r2"
    assert r2_written["classical"]["solvers"][0]["r2_mean_pr_auc"] == pytest.approx(0.11)
    assert r3_written["classical"]["ablation"] == "synthetic_r1_to_r3"
    assert r3_written["classical"]["solvers"][0]["r3_mean_pr_auc"] == pytest.approx(0.11)


def test_score_degraded_target_alignment_error_degenerate_and_secondary_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_score_degraded_target scores cleanly via public evalpipe APIs, flags alignment/degenerate failures, and masks secondary sites."""
    meta = resolve_solver("pykvfinder")().metadata
    entry = type(
        "_Entry",
        (),
        {
            "target_id": "T1",
            "tier": "tier1_dev",
            "stratum": "preformed",
            "archetype": "compact_globular",
            "apo_pdb": "1AAA",
            "orthosteric_residues": ["A:1"],
            "allosteric_residues": ["A:10", "A:11"],
            "allosteric_residues_distal": ["A:11"],
            "allosteric_sites": [["A:11"]],
            "known_secondary_allosteric_residues": ["A:11", "A:12"],
        },
    )()
    res_tier = type("_RT", (), {"value": "R3"})()
    struct = type(
        "_Struct",
        (),
        {
            "resolution_tier": res_tier,
            "b_factor_valid": False,
            "residues": [type("_R", (), {"key": k})() for k in ("A:1", "A:10", "A:11", "A:12")],
            "key_to_idx": {"A:1": 0, "A:10": 1, "A:11": 2, "A:12": 3},
            "ca_coords": np.zeros((4, 3), dtype=np.float64),
            "heavy_atoms_by_idx": [np.zeros((1, 3), dtype=np.float64)] * 4,
            "rsasa_array": np.ones(4, dtype=np.float64),
            "ca_neighbors_10a_array": np.ones(4, dtype=np.int32),
        },
    )()

    monkeypatch.setattr(
        rb,
        "build_surface_and_distal_mask",
        lambda *a, **k: (np.array([False, True, True, True]), np.ones(4, dtype=bool), np.ones(4, dtype=bool)),
    )

    # 1. Alignment ValueError -> failed_crash with fixed-denominator penalty scores
    bad_out = SolverOutput(target_id="T1", residue_keys=["A:999"], residue_scores=[1.0], metadata=meta)
    monkeypatch.setattr(rb, "align_solver_output", lambda *a, **k: (_ for _ in ()).throw(ValueError("Missing keys")))
    rec_err = rb._score_degraded_target(entry, struct, bad_out, error_message=None, elapsed_runtime_sec=0.2)
    assert rec_err.status == "failed_crash"
    assert "Missing keys" in (rec_err.error_message or "")
    assert rec_err.pr_auc == 0.0
    assert rec_err.auroc == 0.5

    # 2. Constant distal scores -> failed_degenerate
    monkeypatch.setattr(rb, "align_solver_output", lambda *a, **k: (np.array([0.9, 0.5, 0.5, 0.1]), None))
    rec_deg = rb._score_degraded_target(entry, struct, bad_out, error_message=None, elapsed_runtime_sec=0.2)
    assert rec_deg.status == "failed_degenerate"
    assert rec_deg.pr_auc == 0.0
    assert rec_deg.auroc == 0.5

    # 3. Valid distinct distal scores -> A:11 subtracted from secondary_keys ["A:11", "A:12"] => ["A:12"]
    seen_exclude: list[list[str]] = []
    monkeypatch.setattr(rb, "align_solver_output", lambda *a, **k: (np.array([0.0, 0.1, 0.9, 0.5]), None))

    def _fake_project(s: Any, scores: np.ndarray, *, ortho_keys: Any, exclude_keys: list[str]) -> Any:
        seen_exclude.append(list(exclude_keys))
        return type(
            "_Proj",
            (),
            {
                "distal_mask": np.array([False, True, True, True]),
                "per_residue_scores": scores,
                "sites": [],
            },
        )()

    monkeypatch.setattr(rb, "project_cleaned_structure", _fake_project)
    rec_ok = rb._score_degraded_target(entry, struct, bad_out, error_message=None, elapsed_runtime_sec=0.2)
    assert rec_ok.status == "ok"
    assert seen_exclude == [["A:12"]]
    assert rec_ok.pr_auc == pytest.approx(1.0)
    assert rec_ok.auroc == pytest.approx(1.0)


def test_detect_classical_leader_top_level_and_nested_ignores_ablations(tmp_path: Path) -> None:
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    (out_dir / "classical" / "runs").mkdir(parents=True)
    res_dir.mkdir(parents=True)

    # Corrupt "{}" raw files MUST NOT be accepted even when classical_tier1_summary.json exists
    for sname in ("pykvfinder", "fpocket_volume", "ohm_detrended"):
        (out_dir / "classical" / "runs" / f"{sname}_tier1_full.json").write_text("{}", encoding="utf-8")

    (res_dir / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "solvers": {
                    "fpocket_volume": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.14},
                    "pykvfinder": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.18},
                    "ohm_detrended": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.99},
                    "essa_track_a": {"track": "A", "taxonomy_group": "classical", "mean_pr_auc": 0.99},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(out_dir, res_dir)

    # With valid provenance-matched raw reports, unseeded Track B pykvfinder wins and ablations/Track A are ignored
    for sname, pr in (
        ("fpocket_volume", 0.14),
        ("pykvfinder", 0.18),
        ("ohm_detrended", 0.99),
        ("essa_track_a", 0.99),
    ):
        p = rb.run_report_path(out_dir, sname, "full")
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )
    assert rb.detect_classical_leader(out_dir, res_dir) == "pykvfinder"


def test_invariance_max_drift_and_specificity_normalization(tmp_path: Path) -> None:
    assert rb._extract_invariance_max_drift({"max_abs_score_drift": 1.25e-11, "passed": True}) == pytest.approx(
        1.25e-11
    )
    assert rb._extract_invariance_max_drift({"max_drift": 0.5}) is None

    normalized = rb._normalize_specificity_row(
        {
            "solver_name": "pykvfinder",
            "taxonomy_group": "classical_physics",
            "adaptive_false_alarm_rate": 0.1429,
            "per_target": [{"should": "be_dropped"}],
        }
    )
    assert normalized["adaptive_far"] == pytest.approx(0.1429)
    assert "adaptive_false_alarm_rate" not in normalized
    assert "per_target" not in normalized
    assert normalized["taxonomy_group"] == "classical"

    # Enforce 256,000 byte cap
    oversized = {"blob": "x" * (rb.MAX_EXPERIMENT_JSON_BYTES + 100)}
    with pytest.raises(ValueError, match="exceeds"):
        rb._write_compact_json(tmp_path / "too_big.json", oversized)


def test_cli_help_and_flags() -> None:
    parser = rb.build_parser()
    args = parser.parse_args(
        ["--paradigm", "quantum", "--tier", "aux_kinase_allostery", "--include-ablations", "--stages", "kinase,distill"]
    )
    assert args.paradigm == "quantum"
    assert args.tier == "aux_kinase_allostery"
    assert args.include_ablations is True
    assert rb.resolve_stages(args.stages) == ["kinase", "distill"]

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_include_ablations_preserves_holm_and_kinase_quarantine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--include-ablations never injects *_detrended into primary Holm families or aux_kinase solvers."""
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    kin_manifest, kin_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    kin_ids = [e.target_id for e in kin_manifest.entries]

    # Populate minimal classical active + quarantined ablation run & kinase reports
    for sname in ("random_noise", "fpocket_volume", "stt_kirchhoff", "stt_kirchhoff_detrended", "ohm", "ohm_detrended"):
        p_run = rb.run_report_path(out_dir, sname, "full")
        p_run.parent.mkdir(parents=True, exist_ok=True)
        rep = _make_sample_run_report(
            solver_name=sname,
            taxonomy_group="classical",
            paradigm="classical_physics",
            uses_external_ml=False,
            training_source=None,
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        p_run.write_text(rep.model_dump_json() + "\n", encoding="utf-8")

        p_kin = rb.kinase_report_path(out_dir, sname, "full")
        p_kin.parent.mkdir(parents=True, exist_ok=True)
        krep = _make_sample_run_report(
            solver_name=sname,
            taxonomy_group="classical",
            paradigm="classical_physics",
            tier="aux_kinase_allostery",
            uses_external_ml=False,
            training_source=None,
            target_ids=kin_ids,
            manifest_sha256=kin_sha,
        )
        p_kin.write_text(krep.model_dump_json() + "\n", encoding="utf-8")

    primary_cand_stems: list[list[str]] = []

    def _fake_compare_runs(
        *,
        baseline_path: Path,
        candidate_paths: list[Path],
        out_json: Path | None = None,
        **kwargs: Any,
    ) -> ComparisonReport:
        if out_json is not None:
            primary_cand_stems.append([p.stem for p in candidate_paths])
        comps = [
            _make_sample_comparison(
                baseline_name=baseline_path.stem.split("_tier1_")[0],
                candidate_name=p.stem.split("_tier1_")[0],
            )
            for p in candidate_paths
        ]
        return ComparisonReport(
            timestamp_utc="2026-12-18T00:00:00Z",
            tier="tier1_dev",
            eval_mode="full",
            manifest_sha256="sha",
            baseline_solver=baseline_path.stem.split("_tier1_")[0],
            baseline_path=str(baseline_path),
            candidate_paths=[str(p) for p in candidate_paths],
            comparisons=comps,
        )

    monkeypatch.setattr(rb, "compare_runs", _fake_compare_runs)
    rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader="fpocket_volume",
        include_ablations=True,
    )
    assert primary_cand_stems  # At least one primary family ran
    for stems in primary_cand_stems:
        assert all("_detrended" not in s for s in stems)

    rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        include_ablations=True,
    )
    kin_json = json.loads((res_dir / "classical_aux_kinase_summary.json").read_text(encoding="utf-8"))
    assert all("_detrended" not in s for s in kin_json["solvers"])
    assert kin_json["n_solvers"] == len(kin_json["solvers"])
    assert set(kin_json["ablation_solvers"]) == {"stt_kirchhoff_detrended", "ohm_detrended"}
    assert kin_json["n_ablation_solvers"] == 2


def test_stepdown_holm_recomputes_cluster_collapsed_nsg_booleans() -> None:
    """Step-down Holm flipping p_holm from 0.03 -> 0.06 must flip cluster_collapsed_summary NSG booleans."""

    def _make_with_cc(name: str) -> dict[str, Any]:
        c = _make_sample_comparison(
            candidate_name=name,
            p_one_sided_pr=0.03,
            p_one_sided_au=0.03,
            global_p_holm_pr=None,
            global_p_holm_au=None,
        ).model_dump(mode="json")
        # Initialize both primary & cluster_collapsed NSG as passed at raw p=0.03 < 0.05
        c["neutral_superiority_gate"]["pr_auc_gate"]["p_holm"] = 0.03
        c["cluster_collapsed_summary"] = {
            "n_clusters": 20,
            "neutral_superiority_gate": json.loads(json.dumps(c["neutral_superiority_gate"])),
        }
        return c

    adjusted = rb._apply_stepdown_holm_to_pair_dicts(
        [_make_with_cc("s1"), _make_with_cc("s2")],
        global_m=rb.global_holm_family_size(),
    )
    for row in adjusted:
        assert row["neutral_superiority_gate"]["pr_auc_gate"]["p_holm"] == pytest.approx(0.06)
        assert row["neutral_superiority_gate"]["pr_auc_gate"]["criteria"]["pass_p_holm"] is False
        assert row["neutral_superiority_gate"]["pr_auc_gate"]["passed"] is False
        assert row["neutral_superiority_gate"]["passed"] is False
        assert row["verdict"] == "NOT_SUPERIOR"

        cc_nsg = row["cluster_collapsed_summary"]["neutral_superiority_gate"]
        assert cc_nsg["pr_auc_gate"]["p_holm"] == pytest.approx(0.06)
        assert cc_nsg["pr_auc_gate"]["criteria"]["pass_p_holm"] is False
        assert cc_nsg["pr_auc_gate"]["passed"] is False
        assert cc_nsg["criteria"]["pass_pr_auc_gate"] is False
        assert cc_nsg["passed"] is False


def test_targets_subset_filters_r1_baseline_and_zero_leakage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--targets subset recomputes R1 baseline on subset AND filters zero-leakage comparison targets."""
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    # Part (a): R1 report has T1 (PR-AUC 0.40) and T2 (PR-AUC 0.10), overall mean 0.25.
    r1_rep = _make_sample_run_report(
        solver_name="pykvfinder",
        taxonomy_group="classical",
        paradigm="classical_physics",
        uses_external_ml=False,
        training_source=None,
        target_ids=["T1", "T2"],
    )
    r1_rep.records = [
        r1_rep.records[0].model_copy(update={"target_id": "T1", "pr_auc": 0.40, "auroc": 0.80, "max_ji_top5": 0.20}),
        r1_rep.records[1].model_copy(update={"target_id": "T2", "pr_auc": 0.10, "auroc": 0.50, "max_ji_top5": 0.04}),
    ]
    r1_rep.aggregate_summary["overall"]["mean_pr_auc"] = 0.25
    r1_rep.aggregate_summary["overall"]["mean_auroc"] = 0.65
    r1_rep.aggregate_summary["overall"]["mean_max_ji_top5"] = 0.12
    p_r1 = rb.run_report_path(out_dir, "pykvfinder", "full")
    p_r1.parent.mkdir(parents=True, exist_ok=True)
    p_r1.write_text(r1_rep.model_dump_json() + "\n", encoding="utf-8")

    class _DummySolver:
        metadata = r1_rep.solver_metadata

    _patch_ablation_pipeline(
        monkeypatch,
        pr_auc_fn=0.35,
        auroc=0.75,
        max_ji_top5=0.18,
        manifest_entries=[_make_dummy_manifest_entry("T1"), _make_dummy_manifest_entry("T2")],
        manifest_sha="deadbeef",
        solver_loader=lambda spec, base_dir=None: (_DummySolver(), "sha"),
    )

    r2_res = rb._run_resolution_degradation_ablation(
        ["pykvfinder"], degradation="r2", output_dir=out_dir, target_ids=["T1"]
    )
    row = r2_res["classical"]["solvers"][0]
    assert row["r1_mean_pr_auc"] == pytest.approx(0.40)
    assert row["delta_pr_auc"] == pytest.approx(-0.05)
    assert row["r1_mean_auroc"] == pytest.approx(0.80)
    assert row["delta_auroc"] == pytest.approx(-0.05)

    # Part (b): run_comparisons_stage respects target_ids for zero_leakage_l2_l3 & zero_leakage_strict_l0
    part_b_entries = [_make_dummy_manifest_entry(f"T{idx + 1}") for idx in range(5)]
    monkeypatch.setattr(
        rb,
        "_load_and_verify_tier_manifest",
        lambda *a, **k: (type("_M", (), {"entries": part_b_entries})(), "deadbeef", {}),
    )
    dl_rep = _make_sample_run_report(solver_name="grasp", taxonomy_group="deep_learning", paradigm="ml_dl")
    for name, tg, par, ml in (
        ("fpocket_volume", "classical", "classical_physics", False),
        ("grasp", "deep_learning", "ml_dl", True),
    ):
        p = rb.run_report_path(out_dir, name, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        r = (
            dl_rep
            if name == "grasp"
            else _make_sample_run_report(
                solver_name=name, taxonomy_group=tg, paradigm=par, uses_external_ml=ml, training_source=None
            )
        )
        p.write_text(r.model_dump_json() + "\n", encoding="utf-8")

    monkeypatch.setattr(rb, "_resolve_clean_targets", lambda *a, **k: ["T1", "T2", "T3", "T4"])
    seen_zl_tids: list[list[str]] = []

    def _spy_compare(
        *,
        baseline_path: Path,
        candidate_paths: list[Path],
        target_ids: list[str] | None = None,
        out_json: Path | None = None,
        **kw: Any,
    ) -> ComparisonReport:
        if out_json is None and target_ids is not None:
            seen_zl_tids.append(list(target_ids))
        return ComparisonReport(
            timestamp_utc="2026-12-18T00:00:00Z",
            tier="tier1_dev",
            eval_mode="full",
            manifest_sha256="sha",
            baseline_solver="fpocket_volume",
            baseline_path=str(baseline_path),
            candidate_paths=[str(p) for p in candidate_paths],
            comparisons=[_make_sample_comparison(candidate_name="grasp")],
        )

    monkeypatch.setattr(rb, "compare_runs", _spy_compare)
    cmp_out = rb.run_comparisons_stage(
        ["deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader="fpocket_volume",
        target_ids=["T1", "T2"],
    )
    assert seen_zl_tids  # Zero-leakage subset comparisons ran
    assert all(tids == ["T1", "T2"] for tids in seen_zl_tids)
    assert cmp_out["paradigms"]["deep_learning"]["zero_leakage_l2_l3"][0]["n_clean"] == 2
    assert cmp_out["paradigms"]["deep_learning"]["zero_leakage_strict_l0"][0]["n_clean"] == 2


def test_detrending_ablation_quarantine_and_holm_family_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Gate detrending_ablation_pairs on include_ablations and use comparable-only Holm family_size=None."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    for sname in ("fpocket_volume", "stt_kirchhoff", "stt_kirchhoff_detrended", "ohm", "ohm_detrended"):
        p_run = rb.run_report_path(out_dir, sname, "full")
        p_run.parent.mkdir(parents=True, exist_ok=True)
        rep = _make_sample_run_report(
            solver_name=sname,
            taxonomy_group="classical",
            paradigm="classical_physics",
            uses_external_ml=False,
            training_source=None,
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        p_run.write_text(rep.model_dump_json() + "\n", encoding="utf-8")

    compared_pairs: list[tuple[str, list[str]]] = []

    def _fake_compare_runs(
        *,
        baseline_path: Path,
        candidate_paths: list[Path],
        out_json: Path | None = None,
        **kwargs: Any,
    ) -> ComparisonReport:
        base_name = baseline_path.stem.split("_tier1_")[0]
        cand_names = [p.stem.split("_tier1_")[0] for p in candidate_paths]
        compared_pairs.append((base_name, cand_names))
        comps: list[PairwiseComparisonResult] = []
        for cname in cand_names:
            if cname == "stt_kirchhoff_detrended":
                comps.append(
                    _make_sample_comparison(
                        baseline_name=base_name,
                        candidate_name=cname,
                        p_one_sided_pr=0.04,
                        p_one_sided_au=0.04,
                        global_p_holm_pr=None,
                        global_p_holm_au=None,
                    )
                )
            elif cname == "ohm_detrended":
                comps.append(
                    PairwiseComparisonResult.model_validate(
                        {
                            **_make_sample_comparison(
                                baseline_name=base_name,
                                candidate_name=cname,
                                p_one_sided_pr=0.5,
                                p_one_sided_au=0.5,
                                global_p_holm_pr=None,
                                global_p_holm_au=None,
                            ).model_dump(mode="json"),
                            "parity_comparable": False,
                            "parity_status": "seed_mismatch_warning",
                            "seed_parity": "seeded_vs_unseeded_warning",
                            "verdict": "SEED_REGIME_UNCOMPARABLE",
                        }
                    )
                )
            else:
                comps.append(_make_sample_comparison(baseline_name=base_name, candidate_name=cname))
        return ComparisonReport(
            timestamp_utc="2026-12-19T00:00:00Z",
            tier="tier1_dev",
            eval_mode="full",
            manifest_sha256="sha",
            baseline_solver=base_name,
            baseline_path=str(baseline_path),
            candidate_paths=[str(p) for p in candidate_paths],
            comparisons=comps,
        )

    monkeypatch.setattr(rb, "compare_runs", _fake_compare_runs)

    # include_ablations=False must NEVER invoke compare_runs on *_detrended or emit ablation pairs
    out_no_abl = rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader="fpocket_volume",
        include_ablations=False,
    )
    assert out_no_abl["paradigms"]["classical"]["detrending_ablation_pairs"] == []
    assert all("_detrended" not in base and all("_detrended" not in c for c in cands) for base, cands in compared_pairs)

    # include_ablations=True uses family_size=None so 1 comparable + 1 uncomparable -> m=1, p_holm=0.04
    compared_pairs.clear()
    out_with_abl = rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader="fpocket_volume",
        include_ablations=True,
    )
    det_pairs = out_with_abl["paradigms"]["classical"]["detrending_ablation_pairs"]
    assert len(det_pairs) == 2
    stt_pair = next(p for p in det_pairs if p["candidate_name"] == "stt_kirchhoff_detrended")
    ohm_pair = next(p for p in det_pairs if p["candidate_name"] == "ohm_detrended")
    assert stt_pair["n_family_tests"] == 1
    assert ohm_pair["n_family_tests"] == 1
    assert stt_pair["neutral_superiority_gate"]["pr_auc_gate"]["p_holm"] == pytest.approx(0.04)

    # distill with include_ablations=False drops detrending_ablation_pairs even if bundle came from include_ablations=True
    rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        include_ablations=False,
    )
    comp_no_abl = json.loads((res_dir / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))
    DistilledParadigmComparisonsReport.model_validate(comp_no_abl)
    assert comp_no_abl["detrending_ablation_pairs"] == []

    rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        include_ablations=True,
    )
    comp_with_abl = json.loads((res_dir / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))
    DistilledParadigmComparisonsReport.model_validate(comp_with_abl)
    assert len(comp_with_abl["detrending_ablation_pairs"]) == 2


def test_distill_filters_quarantined_ablation_solvers_from_ablations_and_specificity(
    tmp_path: Path,
) -> None:
    """distill_compact_results quarantines *_detrended rows in tier1_ablations and aux_rigid_specificity panels."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    _, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    for sname in ("pykvfinder", "ohm", "ohm_detrended", "stt_kirchhoff_detrended"):
        p_run = rb.run_report_path(out_dir, sname, "full")
        p_run.parent.mkdir(parents=True, exist_ok=True)
        rep = _make_sample_run_report(
            solver_name=sname,
            taxonomy_group="classical",
            paradigm="classical_physics",
            uses_external_ml=False,
            training_source=None,
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        p_run.write_text(rep.model_dump_json() + "\n", encoding="utf-8")

    # Seed raw r1_to_r2, r1_to_r3, and specificity JSONs with mixed active + quarantined ablation rows
    r2_path = rb.ablation_report_path(out_dir, "classical", "r1_to_r2")
    r3_path = rb.ablation_report_path(out_dir, "classical", "r1_to_r3")
    sp_path = rb.specificity_summary_path(out_dir, "classical")
    r2_path.parent.mkdir(parents=True, exist_ok=True)
    sp_path.parent.mkdir(parents=True, exist_ok=True)

    r2_path.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "solvers": [
                    {"solver_name": "pykvfinder", "r2_compatibility": "native", "r2_mean_pr_auc": 0.06},
                    {"solver_name": "ohm_detrended", "r2_compatibility": "native", "r2_mean_pr_auc": 0.05},
                ],
            }
        ),
        encoding="utf-8",
    )
    r3_path.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "solvers": [
                    {"solver_name": "ohm", "r3_compatibility": "incompatible", "r3_mean_pr_auc": 0.0},
                    {"solver_name": "stt_kirchhoff_detrended", "r3_compatibility": "native", "r3_mean_pr_auc": 0.04},
                ],
            }
        ),
        encoding="utf-8",
    )
    sp_path.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=rn_sha, tier=rb.RIGID_NEG_TIER, eval_mode="full"),
                "positive_manifest_sha256": t1_sha,
                "n_spatial_permutations": rb.DEFAULT_N_SPATIAL_PERMUTATIONS,
                "solvers": [
                    {"solver_name": "pykvfinder", "taxonomy_group": "classical", "status": "ok"},
                    {"solver_name": "ohm_detrended", "taxonomy_group": "classical", "status": "ok"},
                ],
            }
        ),
        encoding="utf-8",
    )

    # include_ablations=False -> ZERO quarantined ablation rows anywhere; specificity lives in dedicated panel
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, include_ablations=False)
    abl_off = json.loads((res_dir / "classical_tier1_ablations.json").read_text(encoding="utf-8"))
    assert "aux_rigid_negatives_calibration" not in abl_off
    assert [r["solver_name"] for r in abl_off["r1_to_r2_ablation"]] == ["pykvfinder"]
    assert [r["solver_name"] for r in abl_off["r1_to_r3_ablation"]] == ["ohm"]
    assert "ablation_solvers" not in abl_off

    sp_off = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(sp_off)
    assert [r["solver_name"] for r in sp_off["solvers"]] == ["pykvfinder"]
    assert "ablation_solvers" not in sp_off

    # include_ablations=True -> primary lists still active-only; quarantined rows isolated under ablation_solvers
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, include_ablations=True)
    abl_on = json.loads((res_dir / "classical_tier1_ablations.json").read_text(encoding="utf-8"))
    assert "aux_rigid_negatives_calibration" not in abl_on
    assert [r["solver_name"] for r in abl_on["r1_to_r2_ablation"]] == ["pykvfinder"]
    assert [r["solver_name"] for r in abl_on["r1_to_r3_ablation"]] == ["ohm"]
    assert [r["solver_name"] for r in abl_on["ablation_solvers"]["r1_to_r2_ablation"]] == ["ohm_detrended"]
    assert [r["solver_name"] for r in abl_on["ablation_solvers"]["r1_to_r3_ablation"]] == ["stt_kirchhoff_detrended"]
    assert "aux_rigid_negatives_calibration" not in abl_on["ablation_solvers"]

    sp_on = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(sp_on)
    assert [r["solver_name"] for r in sp_on["solvers"]] == ["pykvfinder"]
    assert [r["solver_name"] for r in sp_on["ablation_solvers"]] == ["ohm_detrended"]


def test_target_ids_recomputes_classical_leader_and_champions_on_subset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """run_comparisons_stage(target_ids=...) selects classical_leader & champions over target_ids."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    sub_ids = t1_ids[:2]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    def _write_full_cohort_report(
        solver_name: str,
        taxonomy_group: str,
        paradigm: str,
        uses_ml: bool,
        sub_pr: float,
        rest_pr: float,
    ) -> None:
        pr_by_target = {tid: (sub_pr if tid in sub_ids else rest_pr) for tid in t1_ids}
        mean_all = sum(pr_by_target.values()) / len(pr_by_target)
        rep = _make_sample_run_report(
            solver_name=solver_name,
            taxonomy_group=taxonomy_group,
            paradigm=paradigm,
            uses_external_ml=uses_ml,
            training_source="mock_corpus" if uses_ml else None,
            mean_pr_auc=mean_all,
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        rep.records = [rec.model_copy(update={"pr_auc": pr_by_target[rec.target_id]}) for rec in rep.records]
        p = rb.run_report_path(out_dir, solver_name, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rep.model_dump_json() + "\n", encoding="utf-8")

    # Full-cohort leaders: fpocket_volume (> pykvfinder) & grasp (> unisite_3d)
    # Subset sub_ids leaders: pykvfinder (0.45 > 0.10) & unisite_3d (0.55 > 0.15)
    _write_full_cohort_report("fpocket_volume", "classical", "classical_physics", False, 0.10, 0.90)
    _write_full_cohort_report("pykvfinder", "classical", "classical_physics", False, 0.45, 0.05)
    _write_full_cohort_report("grasp", "deep_learning", "ml_dl", True, 0.15, 1.00)
    _write_full_cohort_report("unisite_3d", "deep_learning", "ml_dl", True, 0.55, 0.05)

    # Plant a full-cohort summary pointing to fpocket_volume to prove target_ids bypasses full summary
    (res_dir / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "fpocket_volume": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.50},
                    "pykvfinder": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.25},
                }
            }
        ),
        encoding="utf-8",
    )

    def _fake_compare_runs(
        *,
        baseline_path: Path,
        candidate_paths: list[Path],
        **kwargs: Any,
    ) -> ComparisonReport:
        base_name = baseline_path.stem.split("_tier1_")[0]
        comps = [
            _make_sample_comparison(baseline_name=base_name, candidate_name=p.stem.split("_tier1_")[0])
            for p in candidate_paths
        ]
        return ComparisonReport(
            timestamp_utc="2026-12-19T00:00:00Z",
            tier="tier1_dev",
            eval_mode="full",
            manifest_sha256="sha",
            baseline_solver=base_name,
            baseline_path=str(baseline_path),
            candidate_paths=[str(p) for p in candidate_paths],
            comparisons=comps,
        )

    monkeypatch.setattr(rb, "compare_runs", _fake_compare_runs)
    monkeypatch.setattr(rb, "_resolve_clean_targets", lambda *a, **k: list(t1_ids))

    sub_out = rb.run_comparisons_stage(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader=None,
        target_ids=sub_ids,
    )
    assert sub_out["classical_leader"] == "pykvfinder"
    assert sub_out["cross_paradigm_champions"]["champions"]["classical"] == "pykvfinder"
    assert sub_out["cross_paradigm_champions"]["champions"]["deep_learning"] == "unisite_3d"

    full_out = rb.run_comparisons_stage(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader=None,
        target_ids=None,
    )
    assert full_out["classical_leader"] == "fpocket_volume"
    assert full_out["cross_paradigm_champions"]["champions"]["classical"] == "fpocket_volume"
    assert full_out["cross_paradigm_champions"]["champions"]["deep_learning"] == "grasp"


def test_cli_kinase_stage_forwards_targets_without_tier_flag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--stages kinase --targets <KIN_ID> forwards target_ids without requiring --tier aux_kinase_allostery."""
    kinase_calls: list[list[str] | None] = []
    full_calls: list[tuple[str, list[str] | None]] = []

    monkeypatch.setattr(
        rb,
        "run_kinase_evaluations",
        lambda solvers, **kw: kinase_calls.append(kw.get("target_ids")) or [],
    )
    monkeypatch.setattr(
        rb,
        "run_full_evaluations",
        lambda solvers, **kw: full_calls.append((str(kw.get("tier")), kw.get("target_ids"))) or [],
    )
    monkeypatch.setattr(rb, "distill_compact_results", lambda *a, **k: {})

    # 1. --stages kinase --targets <KIN_ID> on default --tier tier1_dev -> forwards target_ids!
    rc1 = rb.main(
        [
            "--paradigm",
            "classical",
            "--solvers",
            "pykvfinder",
            "--stages",
            "kinase",
            "--targets",
            "KIN_EGFR_1M14_5D41_57N",
            "--output-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "res"),
        ]
    )
    assert rc1 == 0
    assert kinase_calls == [["KIN_EGFR_1M14_5D41_57N"]]

    # 2. --stages kinase,distill --targets <KIN_ID> is refused upfront (explicit distill + --targets -> rc=2)
    kinase_calls.clear()
    rc2 = rb.main(
        [
            "--paradigm",
            "classical",
            "--solvers",
            "pykvfinder",
            "--stages",
            "kinase,distill",
            "--targets",
            "KIN_EGFR_1M14_5D41_57N",
            "--output-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "res"),
        ]
    )
    assert rc2 == 2
    assert kinase_calls == []

    # 2b. --tier aux_kinase_allostery --stages kinase --targets <KIN_ID> -> forwards target_ids!
    kinase_calls.clear()
    rc2b = rb.main(
        [
            "--paradigm",
            "classical",
            "--solvers",
            "pykvfinder",
            "--tier",
            "aux_kinase_allostery",
            "--stages",
            "kinase",
            "--targets",
            "KIN_EGFR_1M14_5D41_57N",
            "--output-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "res"),
        ]
    )
    assert rc2b == 0
    assert kinase_calls == [["KIN_EGFR_1M14_5D41_57N"]]

    # 3. --stages full,kinase --targets <TIER1_ID> on default --tier blocks cross-tier explicit kinase (rc=2)
    kinase_calls.clear()
    full_calls.clear()
    rc3 = rb.main(
        [
            "--paradigm",
            "classical",
            "--solvers",
            "pykvfinder",
            "--stages",
            "full,kinase",
            "--targets",
            "1SUG_1T49_892",
            "--output-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "res"),
        ]
    )
    assert rc3 == 2
    assert full_calls == []
    assert kinase_calls == []


def test_run_specificity_stage_preserves_all_specificity_report_scalar_fields(
    tmp_path: Path,
) -> None:
    """run_specificity_stage preserves all SpecificityReport scalar fields including the 7 OLS/resid fields."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    meta = SolverMetadata(
        solver_name="pykvfinder",
        family="geometry_pockets",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=False,
        r3_policy="unsupported",
    )
    spec_rep = SpecificityReport(
        timestamp_utc="2026-12-19T00:00:00Z",
        git_commit_sha="abc1234",
        positive_manifest_sha256=t1_sha,
        negative_manifest_sha256=rn_sha,
        solver_spec="allostery.classical.cavity_geometry:PyKVFinderSolver",
        solver_sha256="solsha",
        solver_metadata=meta,
        status="ok",
        n_positive_total=len(t1_ids),
        n_negative_total=len(rn_ids),
        z_spatial_sep_auroc=0.612,
        size_residualized_sep_auroc=0.645,
        h_star_annular_sep_auroc=0.701,
        h_star_annular_size_residualized_sep_auroc=0.715,
        z_spatial_annular_sep_auroc=0.688,
        z_spatial_annular_size_residualized_sep_auroc=0.692,
        raw_top1_size_residualized_sep_auroc=0.581,
        raw_top1_sep_auroc_confounded_diagnostic=0.554,
        adaptive_z_threshold=1.75,
        adaptive_threshold_source="positive_top5_hit_median_z_spatial",
        adaptive_far=0.1818,
        n_false_alarms=2,
        adaptive_z_resid_threshold=0.225,
        adaptive_far_size_residualized=0.0909,
        n_false_alarms_size_residualized=1,
        adaptive_annular_threshold=4.12,
        adaptive_far_annular=0.0909,
        n_false_alarms_annular=1,
        size_ols_slope_log_nsurf=-0.1234,
        size_ols_r_squared=0.0456,
        z_spatial_size_ols_slope_log_nsurf=0.0789,
        z_spatial_size_ols_r_squared=0.0123,
        z_spatial_neg_only_ols_slope_log_nsurf=-0.3456,
        positive_records=[
            SpecificityTargetRecord(
                target_id=tid, cohort="positive", tier="tier1_dev", n_residues=200, n_surface_eligible=120, status="ok"
            )
            for tid in t1_ids
        ],
        negative_records=[
            SpecificityTargetRecord(
                target_id=tid,
                cohort="rigid_negative",
                tier="aux_rigid_negatives",
                n_residues=200,
                n_surface_eligible=120,
                status="ok",
            )
            for tid in rn_ids
        ],
    )
    sp_solver_path = rb.specificity_report_path(out_dir, "pykvfinder")
    sp_solver_path.parent.mkdir(parents=True, exist_ok=True)
    sp_solver_path.write_text(spec_rep.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Also write a full-cohort provenance-aligned run report so distill_compact_results emits specificity panel
    run_rep = _make_sample_run_report(
        solver_name="pykvfinder",
        taxonomy_group="classical",
        paradigm="classical_physics",
        uses_external_ml=False,
        training_source=None,
        target_ids=t1_ids,
        manifest_sha256=t1_sha,
    )
    run_path = rb.run_report_path(out_dir, "pykvfinder", "full")
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(run_rep.model_dump_json() + "\n", encoding="utf-8")

    written = rb.run_specificity_stage(["pykvfinder"], output_dir=out_dir, skip_existing=True)
    row = written["classical"]["solvers"][0]

    expected_scalar_fields = set(SpecificityReport.model_fields) - rb._SPECIFICITY_ROW_EXCLUDED_FIELDS
    assert expected_scalar_fields.issubset(row.keys())
    assert row["raw_top1_size_residualized_sep_auroc"] == pytest.approx(0.581)
    assert row["adaptive_z_resid_threshold"] == pytest.approx(0.225)
    assert row["size_ols_slope_log_nsurf"] == pytest.approx(-0.1234)
    assert row["size_ols_r_squared"] == pytest.approx(0.0456)
    assert row["z_spatial_size_ols_slope_log_nsurf"] == pytest.approx(0.0789)
    assert row["z_spatial_size_ols_r_squared"] == pytest.approx(0.0123)
    assert row["z_spatial_neg_only_ols_slope_log_nsurf"] == pytest.approx(-0.3456)

    # Confirm all scalar fields survive distillation into dedicated classical_aux_rigid_specificity.json
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir)
    sp_json = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    sp_panel = DistilledSpecificityPanelReport.model_validate(sp_json)
    cal_row = sp_json["solvers"][0]
    assert expected_scalar_fields.issubset(sp_panel.solvers[0].model_dump().keys())
    assert cal_row["raw_top1_size_residualized_sep_auroc"] == pytest.approx(0.581)
    assert cal_row["adaptive_z_resid_threshold"] == pytest.approx(0.225)
    assert cal_row["size_ols_slope_log_nsurf"] == pytest.approx(-0.1234)
    assert cal_row["size_ols_r_squared"] == pytest.approx(0.0456)
    assert cal_row["z_spatial_size_ols_slope_log_nsurf"] == pytest.approx(0.0789)
    assert cal_row["z_spatial_size_ols_r_squared"] == pytest.approx(0.0123)
    assert cal_row["z_spatial_neg_only_ols_slope_log_nsurf"] == pytest.approx(-0.3456)


def test_specificity_strips_pseudo_seed_diagnostic_records_under_256kb_cap(
    tmp_path: Path,
) -> None:
    """Strip negative_records & positive_records inside pseudo_seed_diagnostic and stay < 256 KB."""
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    neg_records = [
        SpecificityTargetRecord(
            target_id=f"RIGID_{idx:02d}",
            cohort="rigid_negative",
            tier="aux_rigid_negatives",
            n_residues=600,
            n_surface_eligible=320,
            status="ok",
            runtime_sec=0.5,
            top1_score=0.45,
            z_spatial=1.25,
            z_spatial_penalized=1.25,
            z_spatial_size_residualized=0.12,
            h_star_annular_max=2.15,
            h_star_annular_size_residualized=0.22,
            z_spatial_annular=1.10,
            z_spatial_annular_size_residualized=0.18,
            perm_mean=0.31,
            perm_sd=0.09,
            n_spatial_permutations=50,
            pseudo_orthosteric_keys=[f"A:{k}" for k in range(10, 34)],
        )
        for idx in range(11)
    ]

    # Unit check on both _specificity_report_to_summary_row and _normalize_specificity_row
    seeded_meta = SolverMetadata(
        solver_name="stt_kirchhoff",
        family="kirchhoff",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=True,
        uses_custom_graph=False,
        uses_external_ml=False,
    )
    pseudo_diag = {
        "protocol_role": "secondary_pseudo_seed_diagnostic",
        "pseudo_patch_size": 12,
        "n_negative_total": 11,
        "n_negative_failed": 0,
        "z_spatial_sep_auroc": 0.5512,
        "adaptive_far": 0.1818,
        "size_ols_slope_log_nsurf": 0.0123,
        "negative_records": [r.model_dump() for r in neg_records],
        "positive_records": [r.model_dump() for r in neg_records[:2]],
    }
    sp_rep = SpecificityReport(
        timestamp_utc="2026-12-19T00:00:00Z",
        git_commit_sha="abc1234",
        positive_manifest_sha256="possha",
        negative_manifest_sha256="negsha",
        solver_metadata=seeded_meta,
        status="not_applicable_seed_required",
        reason="seeded",
        n_positive_total=27,
        n_negative_total=11,
        pseudo_seed_diagnostic=pseudo_diag,
    )
    row = rb._specificity_report_to_summary_row("stt_kirchhoff", sp_rep, wall_sec=1.5)
    assert "negative_records" not in row["pseudo_seed_diagnostic"]
    assert "positive_records" not in row["pseudo_seed_diagnostic"]
    assert row["pseudo_seed_diagnostic"]["z_spatial_sep_auroc"] == pytest.approx(0.5512)
    assert row["pseudo_seed_diagnostic"]["adaptive_far"] == pytest.approx(0.1818)
    assert row["pseudo_seed_diagnostic"]["size_ols_slope_log_nsurf"] == pytest.approx(0.0123)

    # Bloated row passed directly into _normalize_specificity_row is also stripped
    normalized = rb._normalize_specificity_row(
        {
            "solver_name": "stt_kirchhoff",
            "taxonomy_group": "classical",
            "positive_records": [{"id": 1}],
            "negative_records": [{"id": 2}],
            "pseudo_seed_diagnostic": pseudo_diag,
        }
    )
    assert "positive_records" not in normalized
    assert "negative_records" not in normalized
    assert "negative_records" not in normalized["pseudo_seed_diagnostic"]
    assert "positive_records" not in normalized["pseudo_seed_diagnostic"]
    assert normalized["pseudo_seed_diagnostic"]["z_spatial_sep_auroc"] == pytest.approx(0.5512)

    # Full classical distillation (active + quarantined ablations) with include_ablations=True
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    real_pos_records = [
        SpecificityTargetRecord(
            target_id=tid,
            cohort="positive",
            tier="tier1_dev",
            n_residues=200,
            n_surface_eligible=120,
            status="ok",
        )
        for tid in t1_ids
    ]
    real_neg_records = [
        neg_records[idx % len(neg_records)].model_copy(update={"target_id": tid}) for idx, tid in enumerate(rn_ids)
    ]
    real_pseudo_diag = {
        **pseudo_diag,
        "negative_records": [r.model_dump() for r in real_neg_records],
    }
    active_classical = list(rb.solvers_for_paradigm("classical", include_sanity=True, include_ablations=False))
    ablation_classical = [det for _, det in ABLATION_COMPANION_PAIRS]
    all_classical = active_classical + ablation_classical
    r2_rows: list[dict[str, Any]] = []
    r3_rows: list[dict[str, Any]] = []
    for sname in all_classical:
        meta = resolve_solver(sname, include_ablations=True)().metadata
        run_rep = _make_sample_run_report(
            solver_name=sname,
            taxonomy_group=meta.taxonomy_group,
            paradigm=meta.paradigm,
            uses_external_ml=False,
            training_source=None,
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(run_rep.model_dump_json() + "\n", encoding="utf-8")

        r2_rows.append({"solver_name": sname, "r2_compatibility": "native", "r2_mean_pr_auc": 0.08})
        r3_rows.append({"solver_name": sname, "r3_compatibility": "native", "r3_mean_pr_auc": 0.07})

        solver_sp = SpecificityReport(
            timestamp_utc="2026-12-19T00:00:00Z",
            git_commit_sha="abc1234",
            positive_manifest_sha256=t1_sha,
            negative_manifest_sha256=rn_sha,
            solver_metadata=meta,
            status="not_applicable_seed_required" if meta.uses_orthosteric_seed else "ok",
            n_positive_total=len(t1_ids),
            n_negative_total=len(rn_ids),
            z_spatial_sep_auroc=None if meta.uses_orthosteric_seed else 0.61,
            positive_records=real_pos_records,
            negative_records=[] if meta.uses_orthosteric_seed else real_neg_records,
            pseudo_seed_diagnostic=real_pseudo_diag if meta.uses_orthosteric_seed else None,
        )
        spp = rb.specificity_report_path(out_dir, sname)
        spp.parent.mkdir(parents=True, exist_ok=True)
        spp.write_text(solver_sp.model_dump_json() + "\n", encoding="utf-8")

    for kind, rows in (("r1_to_r2", r2_rows), ("r1_to_r3", r3_rows)):
        ap = rb.ablation_report_path(out_dir, "classical", kind)
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(
            json.dumps(
                {
                    **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                    "n_targets": len(t1_ids),
                    "solvers": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    rb.run_specificity_stage(all_classical, output_dir=out_dir, skip_existing=True)
    written = rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        include_ablations=True,
    )
    abl_bytes = written["classical_tier1_ablations.json"]
    sp_bytes = written["classical_aux_rigid_specificity.json"]
    assert abl_bytes < 150_000 < rb.MAX_EXPERIMENT_JSON_BYTES
    assert sp_bytes < 150_000 < rb.MAX_EXPERIMENT_JSON_BYTES
    sp_text = (res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8")
    assert len(sp_text.splitlines()) > 50  # Cleanly indented, not forced onto 1 minified line
    sp_data = json.loads(sp_text)
    DistilledSpecificityPanelReport.model_validate(sp_data)
    for cal_row in sp_data["solvers"] + sp_data["ablation_solvers"]:
        psd = cal_row.get("pseudo_seed_diagnostic")
        if isinstance(psd, dict):
            assert "negative_records" not in psd
            assert "positive_records" not in psd
            assert psd["z_spatial_sep_auroc"] == pytest.approx(0.5512)


def test_distill_gates_zero_leakage_summary_on_tier1_dev_and_evaluated_records(
    tmp_path: Path,
) -> None:
    """Never stamp tier1_dev clean-target counts onto aux_kinase_allostery or exceed evaluated records."""
    l2_clean = get_tier1_leakage_clean_targets()
    l0_clean = get_tier1_strict_l0_clean_targets()

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    tier1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    kinase_manifest, kin_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in tier1_manifest.entries]
    kin_ids = [e.target_id for e in kinase_manifest.entries]
    assert len(t1_ids) == 27
    assert len(kin_ids) == 18

    def _build_report_for_ids(solver_name: str, tier: str, target_ids: list[str]) -> EvaluationRunReport:
        sha = t1_sha if tier == rb.LOCKED_TIER else kin_sha
        base = _make_sample_run_report(
            solver_name=solver_name,
            taxonomy_group="deep_learning",
            paradigm="ml_dl",
            tier=tier,
            uses_external_ml=True,
            training_source="BioLiP",
            manifest_sha256=sha,
        )
        template = base.records[0]
        recs = [template.model_copy(update={"target_id": tid, "tier": tier}) for tid in target_ids]
        return base.model_copy(
            update={
                "tier": tier,
                "n_targets_total": len(recs),
                "n_evaluated": len(recs),
                "records": recs,
            }
        )

    # 1. aux_kinase_allostery (n=18) for bindembed21 (27 clean on tier1_dev) & pocketminer (25/24 on tier1_dev)
    for sname in ("bindembed21", "pocketminer"):
        krep = _build_report_for_ids(sname, rb.AUX_KINASE_TIER, kin_ids)
        kp = rb.kinase_report_path(out_dir, sname, "full")
        kp.parent.mkdir(parents=True, exist_ok=True)
        kp.write_text(krep.model_dump_json() + "\n", encoding="utf-8")

    # 2. Full tier1_dev (n=27) for bindembed21 + partial subset tier1_dev (n=3) for pocketminer
    t1_full = _build_report_for_ids("bindembed21", rb.LOCKED_TIER, t1_ids)
    t1_sub_ids = t1_ids[:3]
    t1_sub = _build_report_for_ids("pocketminer", rb.LOCKED_TIER, t1_sub_ids)
    for sname, rep in (("bindembed21", t1_full), ("pocketminer", t1_sub)):
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(rep.model_dump_json() + "\n", encoding="utf-8")

    rb.distill_compact_results(["deep_learning"], output_dir=out_dir, results_dir=res_dir)

    ksum = json.loads((res_dir / "deep_learning_aux_kinase_summary.json").read_text(encoding="utf-8"))
    for sname in ("bindembed21", "pocketminer"):
        assert "zero_leakage_summary" not in ksum["solvers"][sname]
        k_distilled = DistilledSolverSummary.model_validate(ksum["solvers"][sname])
        assert k_distilled.n_evaluated == 18
        assert k_distilled.zero_leakage_summary is None

    t1sum = json.loads((res_dir / "deep_learning_tier1_summary.json").read_text(encoding="utf-8"))
    b_dist = DistilledSolverSummary.model_validate(t1sum["solvers"]["bindembed21"])
    assert b_dist.zero_leakage_summary == {
        "n_l2_l3_clean": len(l2_clean["bindembed21"]),
        "n_strict_l0_clean": len(l0_clean["bindembed21"]),
    }
    # Partial 3-target report is rejected by distill_compact_results, while _build_distilled_solver_entry
    # still intersects clean target counts with evaluated records directly.
    assert "pocketminer" not in t1sum["solvers"]
    p_dist = DistilledSolverSummary.model_validate(rb._build_distilled_solver_entry(t1_sub))
    expected_l2_sub = len(set(l2_clean["pocketminer"]) & set(t1_sub_ids))
    expected_l0_sub = len(set(l0_clean["pocketminer"]) & set(t1_sub_ids))
    assert p_dist.zero_leakage_summary == {
        "n_l2_l3_clean": expected_l2_sub,
        "n_strict_l0_clean": expected_l0_sub,
    }
    assert expected_l2_sub <= 3
    assert expected_l0_sub <= 3


def test_resolve_clean_targets_handles_none_and_unregistered_ml_solver(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unregistered uses_external_ml=True solver falls back to meta.leakage_clean_targets cleanly."""
    meta_with_clean = SolverMetadata(
        solver_name="custom_dl_probe",
        family="custom_gnn",
        paradigm="ml_dl",
        taxonomy_group="deep_learning",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=True,
        training_source="CustomCorpus2026",
        leakage_clean_targets=["T1", "T2"],
    )
    assert rb._resolve_clean_targets("custom_dl_probe", meta_with_clean, strict_l0=False) == ["T1", "T2"]
    assert rb._resolve_clean_targets("custom_dl_probe", meta_with_clean, strict_l0=True) is None

    meta_without_clean = meta_with_clean.model_copy(update={"leakage_clean_targets": None})
    assert rb._resolve_clean_targets("custom_dl_probe", meta_without_clean, strict_l0=False) is None
    assert rb._resolve_clean_targets("custom_dl_probe", meta_without_clean, strict_l0=True) is None

    class _CustomMLSolver:
        def __init__(self) -> None:
            self.metadata = meta_with_clean

        def solve(self, *args: Any, **kwargs: Any) -> SolverOutput:
            raise AssertionError("Not invoked during distill/compare")

    register_solver("custom_dl_probe", _CustomMLSolver, taxonomy_group="deep_learning", track="B")
    try:
        t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
        t1_ids = [e.target_id for e in t1_manifest.entries]
        out_dir = tmp_path / "runs"
        res_dir = tmp_path / "results"

        rep = _make_sample_run_report(
            solver_name="custom_dl_probe",
            taxonomy_group="deep_learning",
            paradigm="ml_dl",
            uses_external_ml=True,
            training_source="CustomCorpus2026",
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        rep = rep.model_copy(
            update={"solver_metadata": rep.solver_metadata.model_copy(update={"leakage_clean_targets": t1_ids[:2]})}
        )
        rp = rb.run_report_path(out_dir, "custom_dl_probe", "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(rep.model_dump_json() + "\n", encoding="utf-8")

        base_rep = _make_sample_run_report(
            solver_name="fpocket_volume",
            taxonomy_group="classical",
            paradigm="classical_physics",
            uses_external_ml=False,
            training_source=None,
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        bp = rb.run_report_path(out_dir, "fpocket_volume", "full")
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text(base_rep.model_dump_json() + "\n", encoding="utf-8")

        monkeypatch.setattr(
            rb,
            "compare_runs",
            lambda *, baseline_path, candidate_paths, **kw: ComparisonReport(
                timestamp_utc="2026-12-19T00:00:00Z",
                tier="tier1_dev",
                eval_mode="full",
                manifest_sha256="sha",
                baseline_solver="fpocket_volume",
                baseline_path=str(baseline_path),
                candidate_paths=[str(p) for p in candidate_paths],
                comparisons=[_make_sample_comparison(candidate_name="custom_dl_probe")],
            ),
        )

        cmp_out = rb.run_comparisons_stage(
            ["deep_learning"],
            output_dir=out_dir,
            results_dir=res_dir,
            classical_leader="fpocket_volume",
        )
        zl = cmp_out["paradigms"]["deep_learning"]["zero_leakage_l2_l3"]
        s0 = cmp_out["paradigms"]["deep_learning"]["zero_leakage_strict_l0"]
        assert zl[0]["solver_name"] == "custom_dl_probe"
        assert zl[0]["n_clean"] == 2
        assert s0[0]["n_clean"] == 0

        rb.distill_compact_results(["deep_learning"], output_dir=out_dir, results_dir=res_dir)
        dl_sum = json.loads((res_dir / "deep_learning_tier1_summary.json").read_text(encoding="utf-8"))
        distilled = DistilledSolverSummary.model_validate(dl_sum["solvers"]["custom_dl_probe"])
        assert distilled.zero_leakage_summary == {"n_l2_l3_clean": 2, "n_strict_l0_clean": None}
    finally:
        unregister_solver("custom_dl_probe")


def test_incremental_solver_subset_merges_specificity_and_r2_r3_ablations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Incremental --solvers subset merges into existing paradigm JSONs without wiping other solvers."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    # Part (a): specificity incremental merge + distill preservation
    for sname, z_sep in (("pykvfinder", 0.61), ("fpocket_volume", 0.67)):
        run_rep = _make_sample_run_report(
            solver_name=sname,
            taxonomy_group="classical",
            paradigm="classical_physics",
            uses_external_ml=False,
            training_source=None,
            target_ids=t1_ids,
            manifest_sha256=t1_sha,
        )
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(run_rep.model_dump_json() + "\n", encoding="utf-8")

        sp_rep = _make_specificity_report_with_records(
            sname,
            len(t1_ids),
            len(rn_ids),
            z_sep,
            pos_ids=t1_ids,
            neg_ids=rn_ids,
            positive_manifest_sha256=t1_sha,
            negative_manifest_sha256=rn_sha,
        )
        spp = rb.specificity_report_path(out_dir, sname)
        spp.parent.mkdir(parents=True, exist_ok=True)
        spp.write_text(sp_rep.model_dump_json() + "\n", encoding="utf-8")

    rb.run_specificity_stage(["pykvfinder", "fpocket_volume"], output_dir=out_dir, skip_existing=True)

    # Update ONLY pykvfinder's specificity file and run incremental single-solver refresh
    pyk_path = rb.specificity_report_path(out_dir, "pykvfinder")
    pyk_rep = SpecificityReport.model_validate_json(pyk_path.read_text(encoding="utf-8")).model_copy(
        update={"z_spatial_sep_auroc": 0.74}
    )
    pyk_path.write_text(pyk_rep.model_dump_json() + "\n", encoding="utf-8")

    rb.run_specificity_stage(["pykvfinder"], output_dir=out_dir, skip_existing=True)
    sp_agg = json.loads(rb.specificity_summary_path(out_dir, "classical").read_text(encoding="utf-8"))
    assert [r["solver_name"] for r in sp_agg["solvers"]] == ["fpocket_volume", "pykvfinder"]
    by_name = {r["solver_name"]: r for r in sp_agg["solvers"]}
    assert by_name["fpocket_volume"]["z_spatial_sep_auroc"] == pytest.approx(0.67)
    assert by_name["pykvfinder"]["z_spatial_sep_auroc"] == pytest.approx(0.74)

    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir)
    dist_sum = json.loads((res_dir / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    dist_sp = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(dist_sp)
    assert [r["solver_name"] for r in dist_sp["solvers"]] == [
        "fpocket_volume",
        "pykvfinder",
    ]
    assert dist_sum["solvers"]["fpocket_volume"]["specificity_summary"]["z_spatial_sep_auroc"] == pytest.approx(0.67)
    assert dist_sum["solvers"]["pykvfinder"]["specificity_summary"]["z_spatial_sep_auroc"] == pytest.approx(0.74)

    # Part (b): R1->R2 and R1->R3 incremental merge + partial-target non-clobber guard
    def _fake_load_solver(spec: str, base_dir: Any = None) -> tuple[Any, str]:
        sname = "pykvfinder" if "PyKVFinder" in spec else "fpocket_volume"
        meta = SolverMetadata(
            solver_name=sname,
            family="cavity",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
        )
        return type("_S", (), {"metadata": meta})(), "sha"

    deg_pr_map = {"fpocket_volume": 0.12, "pykvfinder": 0.19}
    _patch_ablation_pipeline(
        monkeypatch,
        pr_auc_fn=lambda entry, struct, out: deg_pr_map[out.metadata.solver_name],
        auroc=0.62,
        max_ji_top5=0.14,
        manifest_entries=[_make_dummy_manifest_entry("T1")],
        manifest_sha="sha",
        solver_loader=_fake_load_solver,
    )

    rb.run_r1_to_r2_ablations(["pykvfinder", "fpocket_volume"], output_dir=out_dir)
    rb.run_r1_to_r3_ablations(["pykvfinder", "fpocket_volume"], output_dir=out_dir)

    # Refresh only pykvfinder with a new score
    deg_pr_map["pykvfinder"] = 0.27
    rb.run_r1_to_r2_ablations(["pykvfinder"], output_dir=out_dir)
    rb.run_r1_to_r3_ablations(["pykvfinder"], output_dir=out_dir)

    for kind, col in (("r1_to_r2", "r2_mean_pr_auc"), ("r1_to_r3", "r3_mean_pr_auc")):
        data = json.loads(rb.ablation_report_path(out_dir, "classical", kind).read_text(encoding="utf-8"))
        assert [r["solver_name"] for r in data["solvers"]] == ["fpocket_volume", "pykvfinder"]
        rows_by_s = {r["solver_name"]: r for r in data["solvers"]}
        assert rows_by_s["fpocket_volume"][col] == pytest.approx(0.12)
        assert rows_by_s["pykvfinder"][col] == pytest.approx(0.27)

    # Partial-target (--targets T1) smoke run MUST NOT clobber the full-cohort aggregate JSON on disk
    deg_pr_map["pykvfinder"] = 0.99
    sub_r2 = rb.run_r1_to_r2_ablations(["pykvfinder"], output_dir=out_dir, target_ids=["T1"])
    assert sub_r2["classical"]["target_subset_applied"] is True
    assert sub_r2["classical"]["solvers"][0]["r2_mean_pr_auc"] == pytest.approx(0.99)
    on_disk_r2 = json.loads(rb.ablation_report_path(out_dir, "classical", "r1_to_r2").read_text(encoding="utf-8"))
    assert [r["solver_name"] for r in on_disk_r2["solvers"]] == ["fpocket_volume", "pykvfinder"]
    assert next(r for r in on_disk_r2["solvers"] if r["solver_name"] == "pykvfinder")[
        "r2_mean_pr_auc"
    ] == pytest.approx(0.27)


def test_detect_classical_leader_prefers_fresh_raw_runs_and_honors_eval_mode(
    tmp_path: Path,
) -> None:
    """detect_classical_leader scans fresh raw reports first and enforces eval_mode & provenance on fallback."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Stale summary says fpocket_volume (0.25) > pykvfinder (0.10) in eval_mode="full"
    (res_dir / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "solvers": {
                    "fpocket_volume": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.25},
                    "pykvfinder": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.10},
                },
            }
        ),
        encoding="utf-8",
    )

    # Fresh raw runs for BOTH full and fast have pykvfinder (0.50) > fpocket_volume (0.10)
    for eval_mode in ("full", "fast"):
        for sname, pr in (("fpocket_volume", 0.10), ("pykvfinder", 0.50)):
            rep = _make_sample_run_report(
                solver_name=sname,
                taxonomy_group="classical",
                paradigm="classical_physics",
                uses_external_ml=False,
                training_source=None,
                mean_pr_auc=pr,
                target_ids=t1_ids,
                manifest_sha256=t1_sha,
            ).model_copy(update={"eval_mode": eval_mode})
            p = rb.run_report_path(out_dir, sname, eval_mode)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(rep.model_dump_json() + "\n", encoding="utf-8")

    assert rb.detect_classical_leader(out_dir, res_dir, mode="full") == "pykvfinder"
    assert rb.detect_classical_leader(out_dir, res_dir, mode="fast") == "pykvfinder"

    # Fallback mode-guard & raw validation: unparseable stubs in output_dir are rejected for BOTH modes
    stub_out = tmp_path / "stub_runs"
    (stub_out / "classical" / "runs").mkdir(parents=True, exist_ok=True)
    for eval_mode in ("full", "fast"):
        for sname in ("fpocket_volume", "pykvfinder"):
            (stub_out / "classical" / "runs" / f"{sname}_tier1_{eval_mode}.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(stub_out, res_dir, mode="full")
    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(stub_out, res_dir, mode="fast")


def test_comparisons_stage_merges_paradigms_and_isolates_target_subsets(
    tmp_path: Path,
) -> None:
    """Incremental compare merges paradigms in comparisons_bundle.json & --targets never clobbers full."""
    manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"

    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.18), ("p2rank", 0.15), ("pesto", 0.21)):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_make_manifest_aligned_run(sname, t1_ids, pr).model_dump_json(), encoding="utf-8")

    # (a) Incremental per-paradigm compare preserves earlier paradigms for downstream distillation
    rb.run_comparisons_stage(["classical"], output_dir=out_dir, results_dir=res_dir)
    rb.run_comparisons_stage(["deep_learning"], output_dir=out_dir, results_dir=res_dir)
    bundle_path = rb.unified_dir(out_dir) / "comparisons_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert list(bundle["paradigms"].keys()) == ["classical", "deep_learning"]
    assert "target_subset_applied" not in bundle

    written = rb.distill_compact_results(["classical", "deep_learning"], output_dir=out_dir, results_dir=res_dir)
    assert "classical_tier1_comparisons.json" in written
    assert "deep_learning_tier1_comparisons.json" in written

    # (b) Partial-target --targets compare stamps target_subset_applied, writes under unified/subsets/,
    #     and NEVER overwrites existing full-cohort comparisons_bundle.json or unified/*.json
    dl_full_cmp_path = rb.unified_dir(out_dir) / "deep_learning_vs_fpocket_volume_full.json"
    orig_dl_cmp_text = dl_full_cmp_path.read_text(encoding="utf-8")
    sub_out = rb.run_comparisons_stage(
        ["deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        target_ids=t1_ids[:2],
    )
    assert sub_out["target_subset_applied"] is True
    assert sub_out["target_ids"] == t1_ids[:2]
    assert sub_out["paradigms"]["deep_learning"]["vs_fpocket_volume_full"]["comparisons"][0]["n_paired_targets"] == 2

    sub_bundle_path = rb.unified_dir(out_dir) / "subsets" / "comparisons_bundle.json"
    assert sub_bundle_path.exists()
    assert json.loads(sub_bundle_path.read_text(encoding="utf-8"))["target_subset_applied"] is True

    intact_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert list(intact_bundle["paradigms"].keys()) == ["classical", "deep_learning"]
    assert intact_bundle["paradigms"]["deep_learning"]["vs_fpocket_volume_full"]["comparisons"][0][
        "n_paired_targets"
    ] == len(t1_ids)
    assert "target_subset_applied" not in intact_bundle
    assert dl_full_cmp_path.read_text(encoding="utf-8") == orig_dl_cmp_text

    # (c) Defense-in-depth: distill refuses a manually planted subset-tagged comparisons_bundle.json
    res_sub = tmp_path / "results_sub"
    bundle_path.write_text(json.dumps({**sub_out, "target_subset_applied": True}), encoding="utf-8")
    written_sub = rb.distill_compact_results(["deep_learning"], output_dir=out_dir, results_dir=res_sub)
    assert "deep_learning_tier1_comparisons.json" not in written_sub
    assert "cross_paradigm_tier1_champions.json" not in written_sub


def test_partial_target_isolation_skip_existing_cohort_check_and_distill_guards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Close all partial-target leakage paths across full/kinase/specificity/distill."""
    t1_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    kin_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    kin_ids = [e.target_id for e in kin_manifest.entries]
    assert len(t1_ids) == 27
    assert len(rn_ids) == 11
    assert len(kin_ids) == 18

    # (a) Specificity subset run MUST NOT overwrite canonical per-solver or full aggregate JSON
    out_dir = tmp_path / "runs"
    for sname, z_sep in (("fpocket_volume", 0.67), ("pykvfinder", 0.74)):
        spp = rb.specificity_report_path(out_dir, sname)
        spp.parent.mkdir(parents=True, exist_ok=True)
        spp.write_text(
            _make_specificity_report_with_records(
                sname, 27, 11, z_sep, pos_ids=t1_ids, neg_ids=rn_ids
            ).model_dump_json(),
            encoding="utf-8",
        )
    rb.run_specificity_stage(["fpocket_volume", "pykvfinder"], output_dir=out_dir, skip_existing=True)

    monkeypatch.setattr(rb, "load_solver", lambda spec, base_dir=rb.REPO_ROOT: (resolve_solver("pykvfinder")(), "sha"))

    def _fake_spec_subset(solver_obj: Any, *, output_path: Path | None = None, **kw: Any) -> SpecificityReport:
        rep = _make_specificity_report_with_records("pykvfinder", 1, 1, 0.99, pos_ids=[t1_ids[0]], neg_ids=[rn_ids[0]])
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_specificity", _fake_spec_subset)
    rb.run_specificity_stage(
        ["pykvfinder"],
        output_dir=out_dir,
        target_ids=[t1_ids[0]],
        neg_target_ids=[rn_ids[0]],
    )
    assert rb.subset_specificity_report_path(out_dir, "pykvfinder").exists()
    canon_sp = SpecificityReport.model_validate_json(
        rb.specificity_report_path(out_dir, "pykvfinder").read_text(encoding="utf-8")
    )
    assert (canon_sp.n_positive_total, canon_sp.n_negative_total, canon_sp.z_spatial_sep_auroc) == (27, 11, 0.74)

    rb.run_specificity_stage(["fpocket_volume", "pykvfinder"], output_dir=out_dir, skip_existing=True)
    agg_sp = json.loads(rb.specificity_summary_path(out_dir, "classical").read_text(encoding="utf-8"))
    pyk_row = next(r for r in agg_sp["solvers"] if r["solver_name"] == "pykvfinder")
    assert (pyk_row["n_positive_total"], pyk_row["n_negative_total"], pyk_row["z_spatial_sep_auroc"]) == (27, 11, 0.74)

    # (b) --skip-existing on full specificity MUST reject a manually planted partial 1x1 file and re-evaluate
    rb.specificity_report_path(out_dir, "pykvfinder").write_text(
        _make_specificity_report_with_records(
            "pykvfinder", 1, 1, 0.99, pos_ids=[t1_ids[0]], neg_ids=[rn_ids[0]]
        ).model_dump_json(),
        encoding="utf-8",
    )
    spec_rerun_called: list[str] = []

    def _fake_eval_spec(solver_obj: Any, *, output_path: Path | None = None, **kw: Any) -> SpecificityReport:
        spec_rerun_called.append(solver_obj.metadata.solver_name)
        rep = _make_specificity_report_with_records("pykvfinder", 27, 11, 0.75, pos_ids=t1_ids, neg_ids=rn_ids)
        if output_path is not None:
            output_path.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_specificity", _fake_eval_spec)
    rb.run_specificity_stage(["pykvfinder"], output_dir=out_dir, skip_existing=True)
    assert spec_rerun_called == ["pykvfinder"]
    repaired_sp = json.loads(rb.specificity_summary_path(out_dir, "classical").read_text(encoding="utf-8"))
    repaired_row = next(r for r in repaired_sp["solvers"] if r["solver_name"] == "pykvfinder")
    assert (
        repaired_row["n_positive_total"],
        repaired_row["n_negative_total"],
        repaired_row["z_spatial_sep_auroc"],
    ) == (
        27,
        11,
        0.75,
    )

    # (c) run_full_evaluations (tier1_dev & aux_kinase_allostery): subset writes to subsets/ without clobbering
    #     canonical report, and --skip-existing rejects partial cached reports
    for tier, full_ids in ((rb.LOCKED_TIER, t1_ids), (rb.AUX_KINASE_TIER, kin_ids)):
        canon_rp = rb.run_report_path(out_dir, "pykvfinder", "full", tier=tier)
        canon_rp.parent.mkdir(parents=True, exist_ok=True)
        canon_rp.write_text(
            _make_manifest_aligned_run("pykvfinder", full_ids, 0.16, tier=tier).model_dump_json(),
            encoding="utf-8",
        )

        def _fake_sub_eval(
            solver_obj: Any, *, target_ids: list[str], tier: str = tier, output_path: Path | None = None, **kw: Any
        ) -> EvaluationRunReport:
            rep = _make_manifest_aligned_run("pykvfinder", target_ids, 0.99, tier=tier)
            if output_path is not None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(rep.model_dump_json(), encoding="utf-8")
            return rep

        monkeypatch.setattr(rb, "evaluate_solver", _fake_sub_eval)
        rb.run_full_evaluations(["pykvfinder"], output_dir=out_dir, tier=tier, target_ids=[full_ids[0]])
        assert rb.subset_run_report_path(out_dir, "pykvfinder", "full", tier=tier).exists()
        canon_after_sub = EvaluationRunReport.model_validate_json(canon_rp.read_text(encoding="utf-8"))
        assert len(canon_after_sub.records) == len(full_ids)
        assert canon_after_sub.aggregate_summary["overall"]["mean_pr_auc"] == pytest.approx(0.16)

        # Plant partial report at canonical path -> full --skip-existing MUST re-run evaluate_solver
        canon_rp.write_text(
            _make_manifest_aligned_run("pykvfinder", [full_ids[0]], 0.99, tier=tier).model_dump_json(),
            encoding="utf-8",
        )
        full_rerun_tiers: list[str] = []

        def _fake_full_eval(
            solver_obj: Any,
            *,
            tier: str = tier,
            output_path: Path | None = None,
            _full_ids: list[str] = full_ids,
            _rerun_tiers: list[str] = full_rerun_tiers,
            **kw: Any,
        ) -> EvaluationRunReport:
            _rerun_tiers.append(tier)
            rep = _make_manifest_aligned_run("pykvfinder", _full_ids, 0.17, tier=tier)
            if output_path is not None:
                output_path.write_text(rep.model_dump_json(), encoding="utf-8")
            return rep

        monkeypatch.setattr(rb, "evaluate_solver", _fake_full_eval)
        sums = rb.run_full_evaluations(["pykvfinder"], output_dir=out_dir, tier=tier, skip_existing=True)
        assert full_rerun_tiers == [tier]
        assert sums[0]["skipped"] is False
        assert sums[0]["mean_pr_auc"] == pytest.approx(0.17)

    # (d) distill_compact_results refuses target_subset_applied=True R2/R3/specificity aggregates AND
    #     per-solver specificity fallback with n_negative_total=1 (< 11)
    out_b, res_b = tmp_path / "runs_b", tmp_path / "res_b"
    rp = rb.run_report_path(out_b, "pykvfinder", "full")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(_make_manifest_aligned_run("pykvfinder", t1_ids, 0.15).model_dump_json(), encoding="utf-8")

    for kind, prefix in (("r1_to_r2", "r2"), ("r1_to_r3", "r3")):
        ap = rb.ablation_report_path(out_b, "classical", kind)
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(
            json.dumps(
                {
                    "paradigm": "classical",
                    "n_targets": 1,
                    "target_subset_applied": True,
                    "solvers": [
                        {
                            "solver_name": "pykvfinder",
                            f"{prefix}_compatibility": "native",
                            f"{prefix}_n_ok": 1,
                            f"{prefix}_mean_pr_auc": 0.99,
                            "delta_pr_auc": 0.84,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    sp_agg_b = rb.specificity_summary_path(out_b, "classical")
    sp_agg_b.parent.mkdir(parents=True, exist_ok=True)
    sp_agg_b.write_text(
        json.dumps(
            {
                "paradigm": "classical",
                "target_subset_applied": True,
                "solvers": [
                    {
                        "solver_name": "pykvfinder",
                        "status": "ok",
                        "n_positive_total": 1,
                        "n_negative_total": 1,
                        "z_spatial_sep_auroc": 0.99,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    per_sp = rb.specificity_report_path(out_b, "pykvfinder")
    per_sp.parent.mkdir(parents=True, exist_ok=True)
    per_sp.write_text(
        _make_specificity_report_with_records(
            "pykvfinder", 27, 1, 0.98, pos_ids=t1_ids, neg_ids=[rn_ids[0]]
        ).model_dump_json(),
        encoding="utf-8",
    )

    rb.distill_compact_results(["classical"], output_dir=out_b, results_dir=res_b)
    dsum = json.loads((res_b / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    dabl = json.loads((res_b / "classical_tier1_ablations.json").read_text(encoding="utf-8"))
    dsp = json.loads((res_b / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(dsp)
    assert "r1_to_r2_summary" not in dsum["solvers"]["pykvfinder"]
    assert "r1_to_r3_summary" not in dsum["solvers"]["pykvfinder"]
    assert "specificity_summary" not in dsum["solvers"]["pykvfinder"]
    assert dabl["r1_to_r2_ablation"] == []
    assert dabl["r1_to_r3_ablation"] == []
    assert "aux_rigid_negatives_calibration" not in dabl
    assert dsp["solvers"] == []


def test_detect_classical_leader_excludes_seeded_track_b_solvers(
    tmp_path: Path,
) -> None:
    """detect_classical_leader filters Track B classical leaders to unseeded solvers only."""
    manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"

    # (a) Raw-report scan: seeded sbsmma (0.30) > unseeded pykvfinder (0.15) > fpocket_volume (0.12)
    for sname, pr in (
        ("fpocket_volume", 0.12),
        ("pykvfinder", 0.15),
        ("sbsmma", 0.30),
        ("p2rank", 0.20),
        ("pesto", 0.25),
    ):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_make_manifest_aligned_run(sname, t1_ids, pr).model_dump_json(), encoding="utf-8")

    leader = rb.detect_classical_leader(out_dir, res_dir, mode="full")
    assert leader == "pykvfinder"

    cmp_out = rb.run_comparisons_stage(["traditional_ml", "deep_learning"], output_dir=out_dir, results_dir=res_dir)
    assert cmp_out["classical_leader"] == "pykvfinder"
    ml_cmp = cmp_out["paradigms"]["traditional_ml"]["vs_classical_leader_full"]["comparisons"][0]
    dl_cmp = cmp_out["paradigms"]["deep_learning"]["vs_classical_leader_full"]["comparisons"][0]
    assert ml_cmp["parity_comparable"] is True
    assert ml_cmp["verdict"] != "SEED_REGIME_UNCOMPARABLE"
    assert dl_cmp["parity_comparable"] is True
    assert dl_cmp["verdict"] != "SEED_REGIME_UNCOMPARABLE"

    # (b) Summary fallback: corrupt raw files are rejected and seeded Track B entries are excluded
    _, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    stub_out, stub_res = tmp_path / "stub_runs", tmp_path / "stub_res"
    (stub_out / "classical" / "runs").mkdir(parents=True, exist_ok=True)
    stub_res.mkdir(parents=True, exist_ok=True)
    for sname in ("fpocket_volume", "pykvfinder", "sbsmma", "ohm"):
        (stub_out / "classical" / "runs" / f"{sname}_tier1_full.json").write_text("{}", encoding="utf-8")
    (stub_res / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "solvers": {
                    "fpocket_volume": {
                        "track": "B",
                        "taxonomy_group": "classical",
                        "uses_orthosteric_seed": False,
                        "mean_pr_auc": 0.12,
                    },
                    "pykvfinder": {
                        "track": "B",
                        "taxonomy_group": "classical",
                        "uses_orthosteric_seed": False,
                        "mean_pr_auc": 0.15,
                    },
                    "sbsmma": {
                        "track": "B",
                        "taxonomy_group": "classical",
                        "uses_orthosteric_seed": True,
                        "mean_pr_auc": 0.30,
                    },
                    "ohm": {
                        "track": "B",
                        "taxonomy_group": "classical",
                        "metadata": {"uses_orthosteric_seed": True},
                        "mean_pr_auc": 0.28,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(stub_out, stub_res, mode="full")


def test_partial_target_subset_pipeline_wiring_and_no_stale_mixing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unify --targets lookup across full, r1_to_r3, detect_classical_leader, and compare without stale mixing."""
    manifest, manifest_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    sub_ids = t1_ids[:2]
    other_sub_ids = t1_ids[2:4]

    def _make_run_with_params(
        solver_name: str,
        target_ids: list[str],
        pr_auc: float,
        *,
        eval_mode: str = "fast",
        seed: int = 42,
        beta: float = 0.5,
        with_invariance: bool = False,
    ) -> EvaluationRunReport:
        rep = _make_manifest_aligned_run(solver_name, target_ids, pr_auc)
        inv = rep.invariance_check if with_invariance else None
        return rep.model_copy(
            update={
                "eval_mode": eval_mode,
                "nulls_mode": "not_run" if eval_mode == "fast" else "live_full",
                "seed": seed,
                "beta": beta,
                "manifest_sha256": manifest_sha,
                "invariance_check": inv,
            }
        )

    # Part (a): Clean directory multi-stage --targets pipeline (full -> r1_to_r3 -> compare)
    out_a, res_a = tmp_path / "runs_a", tmp_path / "res_a"
    fresh_r1_pr = {
        "random_noise": 0.05,
        "stt_kirchhoff": 0.20,
        "pykvfinder": 0.40,
        "pesto": 0.55,
    }

    def _fake_load_solver(spec: str, base_dir: Any = None) -> tuple[Any, str]:
        for sname in ("random_noise", "stt_kirchhoff", "pykvfinder", "pesto", "fpocket_volume", "p2rank"):
            if rb.solver_spec_string(sname) == spec:
                return resolve_solver(sname)(), "sha"
        raise AssertionError(f"Unexpected solver spec: {spec}")

    def _fake_eval_subset(
        solver_obj: Any,
        *,
        target_ids: list[str],
        mode: str = "fast",
        seed: int = 42,
        beta: float = 0.5,
        verify_invariance: bool = False,
        output_path: Path | None = None,
        **kw: Any,
    ) -> EvaluationRunReport:
        sname = solver_obj.metadata.solver_name
        rep = _make_run_with_params(
            sname,
            target_ids,
            fresh_r1_pr[sname],
            eval_mode=mode,
            seed=seed,
            beta=beta,
            with_invariance=verify_invariance,
        )
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return rep

    r3_pr_map = {"random_noise": 0.05, "stt_kirchhoff": 0.15, "pykvfinder": 0.0}
    monkeypatch.setattr(rb, "evaluate_solver", _fake_eval_subset)
    _patch_ablation_pipeline(
        monkeypatch,
        pr_auc_fn=lambda entry, struct, out: r3_pr_map[out.metadata.solver_name],
        auroc=0.60,
        max_ji_top5=0.10,
        solver_loader=_fake_load_solver,
    )

    rb.run_full_evaluations(
        ["random_noise", "stt_kirchhoff", "pykvfinder", "pesto"],
        output_dir=out_a,
        target_ids=sub_ids,
        mode="fast",
        verify_invariance=False,
    )
    for sname in ("random_noise", "stt_kirchhoff", "pykvfinder", "pesto"):
        assert rb.subset_run_report_path(out_a, sname, "fast").exists()
        assert not rb.run_report_path(out_a, sname, "fast").exists()

    r3_out = rb.run_r1_to_r3_ablations(
        ["random_noise", "stt_kirchhoff", "pykvfinder"],
        output_dir=out_a,
        target_ids=sub_ids,
        mode="fast",
    )
    r3_by_name = {r["solver_name"]: r for r in r3_out["classical"]["solvers"]}
    assert r3_by_name["random_noise"]["r1_mean_pr_auc"] == pytest.approx(0.05)
    assert r3_by_name["random_noise"]["delta_pr_auc"] == pytest.approx(0.0)
    assert r3_by_name["stt_kirchhoff"]["r1_mean_pr_auc"] == pytest.approx(0.20)
    assert r3_by_name["stt_kirchhoff"]["delta_pr_auc"] == pytest.approx(-0.05)
    assert r3_by_name["pykvfinder"]["r1_mean_pr_auc"] == pytest.approx(0.40)
    assert r3_by_name["pykvfinder"]["delta_pr_auc"] == pytest.approx(-0.40)

    assert rb.detect_classical_leader(out_a, res_a, mode="fast", target_ids=sub_ids) == "pykvfinder"

    cmp_a = rb.run_comparisons_stage(
        ["classical", "deep_learning"],
        output_dir=out_a,
        results_dir=res_a,
        target_ids=sub_ids,
        mode="fast",
    )
    assert cmp_a["target_subset_applied"] is True
    assert cmp_a["classical_leader"] == "pykvfinder"
    assert cmp_a["paradigms"]["classical"]["track_a_vs_random_noise"]["comparisons"][0]["n_paired_targets"] == 2
    assert cmp_a["paradigms"]["deep_learning"]["vs_classical_leader_full"]["baseline_solver"] == "pykvfinder"
    assert cmp_a["cross_paradigm_champions"]["champions"] == {
        "classical": "pykvfinder",
        "deep_learning": "pesto",
    }
    assert len(cmp_a["cross_paradigm_champions"]["pairs"]) == 1
    assert (rb.unified_dir(out_a) / "fast" / "subsets" / "comparisons_bundle.json").exists()
    assert not (rb.unified_dir(out_a) / "fast" / "comparisons_bundle.json").exists()
    assert not (rb.unified_dir(out_a) / "comparisons_bundle.json").exists()

    # Part (b): Stale full-cohort runs in runs/ (with DIFFERENT invariance_check & stale PR-AUC)
    #           MUST NEVER mix with fresh subset runs in runs/subsets/
    for sname, stale_pr in (
        ("fpocket_volume", 0.95),
        ("pykvfinder", 0.05),
        ("p2rank", 0.99),
    ):
        rp = rb.run_report_path(out_a, sname, "fast")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_run_with_params(
                sname,
                t1_ids,
                stale_pr,
                eval_mode="fast",
                with_invariance=True,  # Would trigger compare_runs Fairness mismatch if mixed!
            ).model_dump_json(),
            encoding="utf-8",
        )

    # r1_to_r3 still reads fresh subset R1 (0.40), NOT stale full-cohort R1 (0.05)
    r3_fresh = rb.run_r1_to_r3_ablations(["pykvfinder"], output_dir=out_a, target_ids=sub_ids, mode="fast")
    assert r3_fresh["classical"]["solvers"][0]["r1_mean_pr_auc"] == pytest.approx(0.40)

    # detect_classical_leader still selects fresh subset pykvfinder, NOT stale full-cohort fpocket_volume (0.95)
    assert rb.detect_classical_leader(out_a, res_a, mode="fast", target_ids=sub_ids) == "pykvfinder"

    # compare on classical succeeds with zero Fairness mismatch and zero stale fpocket_volume / p2rank leakage
    cmp_no_mix = rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_a,
        results_dir=res_a,
        target_ids=sub_ids,
        mode="fast",
    )
    assert cmp_no_mix["classical_leader"] == "pykvfinder"
    assert "track_b_vs_fpocket_volume" not in cmp_no_mix["paradigms"]["classical"]
    assert "traditional_ml" not in cmp_no_mix["cross_paradigm_champions"]["champions"]
    assert cmp_no_mix["cross_paradigm_champions"]["champions"] == {
        "classical": "pykvfinder",
        "deep_learning": "pesto",
    }

    # Part (c): Fallback to full-cohort runs/ ONLY when NO matching subset report exists for target_ids
    #           (even if runs/subsets/ holds a subset report for DIFFERENT target_ids)
    out_c, res_c = tmp_path / "runs_c", tmp_path / "res_c"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.30)):
        rp = rb.run_report_path(out_c, sname, "fast")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_run_with_params(sname, t1_ids, pr, eval_mode="fast", with_invariance=True).model_dump_json(),
            encoding="utf-8",
        )
    # Plant a non-matching subset report (for other_sub_ids) under runs/subsets/
    stale_sub_p = rb.subset_run_report_path(out_c, "fpocket_volume", "fast")
    stale_sub_p.parent.mkdir(parents=True, exist_ok=True)
    stale_sub_p.write_text(
        _make_run_with_params(
            "fpocket_volume", other_sub_ids, 0.99, eval_mode="fast", with_invariance=False
        ).model_dump_json(),
        encoding="utf-8",
    )

    resolved_p, _ = rb._resolve_verified_run_report(
        out_c,
        "fpocket_volume",
        "fast",
        target_ids=sub_ids,
        seed=42,
        beta=0.5,
        manifest_sha256=manifest_sha,
        harness_version=rb.HARNESS_VERSION,
        expected_target_ids=t1_ids,
    )
    assert resolved_p == rb.run_report_path(out_c, "fpocket_volume", "fast")
    assert rb.detect_classical_leader(out_c, res_c, mode="fast", target_ids=sub_ids) == "pykvfinder"
    cmp_c = rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_c,
        results_dir=res_c,
        target_ids=sub_ids,
        mode="fast",
    )
    assert cmp_c["classical_leader"] == "pykvfinder"
    assert cmp_c["paradigms"]["classical"]["track_b_vs_fpocket_volume"]["comparisons"][0]["n_paired_targets"] == 2


def test_ablation_eval_mode_filtering_in_distill_and_merge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Enforce eval_mode matching on r1_to_r2/r1_to_r3 in both distill_compact_results and _merge_paradigm_rows."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    assert len(t1_ids) == 27

    # Part (a): distill_compact_results(mode="full") MUST reject "eval_mode": "fast" ablation JSONs
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
    rp_full = rb.run_report_path(out_dir, "pykvfinder", "full")
    rp_full.parent.mkdir(parents=True, exist_ok=True)
    rp_full.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.18).model_dump_json(),
        encoding="utf-8",
    )
    rp_fast = rb.run_report_path(out_dir, "pykvfinder", "fast")
    rp_fast.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.18)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )

    for kind, prefix in (("r1_to_r2", "r2"), ("r1_to_r3", "r3")):
        ap = rb.ablation_report_path(out_dir, "classical", kind)
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(
            json.dumps(
                {
                    **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="fast"),
                    "paradigm": "classical",
                    "n_targets": 27,
                    "solvers": [
                        {
                            "solver_name": "pykvfinder",
                            f"{prefix}_compatibility": "native",
                            "n_targets_total": 27,
                            f"{prefix}_n_ok": 27,
                            "r1_mean_pr_auc": None,
                            f"{prefix}_mean_pr_auc": 0.42,
                            "delta_pr_auc": None,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, mode="full")
    dsum = json.loads((res_dir / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    dabl = json.loads((res_dir / "classical_tier1_ablations.json").read_text(encoding="utf-8"))
    assert "r1_to_r2_summary" not in dsum["solvers"]["pykvfinder"]
    assert "r1_to_r3_summary" not in dsum["solvers"]["pykvfinder"]
    assert dabl["r1_to_r2_ablation"] == []
    assert dabl["r1_to_r3_ablation"] == []

    # Matching mode="fast" distillation DOES ingest the "eval_mode": "fast" ablation JSONs
    res_fast = tmp_path / "results_fast"
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_fast, mode="fast")
    dsum_fast = json.loads((res_fast / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    dabl_fast = json.loads((res_fast / "classical_tier1_ablations.json").read_text(encoding="utf-8"))
    assert dsum_fast["solvers"]["pykvfinder"]["r1_to_r3_summary"]["r3_mean_pr_auc"] == pytest.approx(0.42)
    assert len(dabl_fast["r1_to_r3_ablation"]) == 1

    # Symmetric check: "eval_mode": "full" ablation JSONs are rejected during mode="fast" distillation
    for kind in ("r1_to_r2", "r1_to_r3"):
        ap = rb.ablation_report_path(out_dir, "classical", kind)
        data = json.loads(ap.read_text(encoding="utf-8"))
        data["eval_mode"] = "full"
        ap.write_text(json.dumps(data), encoding="utf-8")

    res_fast2 = tmp_path / "results_fast2"
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_fast2, mode="fast")
    dsum_fast2 = json.loads((res_fast2 / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert "r1_to_r2_summary" not in dsum_fast2["solvers"]["pykvfinder"]
    assert "r1_to_r3_summary" not in dsum_fast2["solvers"]["pykvfinder"]

    # Part (b): _merge_paradigm_rows & run_r1_to_r3_ablations never merge across incompatible eval_mode
    out_m = tmp_path / "runs_merge"
    _patch_ablation_pipeline(
        monkeypatch,
        pr_auc_fn=lambda entry, struct, out: 0.12 if out.metadata.solver_name == "fpocket_volume" else 0.19,
        auroc=0.60,
        max_ji_top5=0.10,
        manifest_entries=[_make_dummy_manifest_entry("T1")],
        manifest_sha="sha",
        solver_loader=lambda spec, base_dir=None: (
            resolve_solver("pykvfinder" if "PyKVFinder" in spec else "fpocket_volume")(),
            "sha",
        ),
    )

    # Plant an existing "fast" ablation with fpocket_volume, then run "full" for pykvfinder
    rb.run_r1_to_r3_ablations(["fpocket_volume"], output_dir=out_m, mode="fast")
    rb.run_r1_to_r3_ablations(["pykvfinder"], output_dir=out_m, mode="full")
    on_disk = json.loads(rb.ablation_report_path(out_m, "classical", "r1_to_r3").read_text(encoding="utf-8"))
    assert on_disk["eval_mode"] == "full"
    assert [r["solver_name"] for r in on_disk["solvers"]] == ["pykvfinder"]

    # Compatible "full" + "full" merges cleanly
    rb.run_r1_to_r3_ablations(["fpocket_volume"], output_dir=out_m, mode="full")
    on_disk_merged = json.loads(rb.ablation_report_path(out_m, "classical", "r1_to_r3").read_text(encoding="utf-8"))
    assert on_disk_merged["eval_mode"] == "full"
    assert [r["solver_name"] for r in on_disk_merged["solvers"]] == ["fpocket_volume", "pykvfinder"]

    # Subsequent "fast" run does NOT merge existing "full" rows
    rb.run_r1_to_r3_ablations(["pykvfinder"], output_dir=out_m, mode="fast")
    on_disk_fast = json.loads(rb.ablation_report_path(out_m, "classical", "r1_to_r3").read_text(encoding="utf-8"))
    assert on_disk_fast["eval_mode"] == "fast"
    assert [r["solver_name"] for r in on_disk_fast["solvers"]] == ["pykvfinder"]


def test_skip_existing_validates_seed_beta_invariance_and_permutations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--skip-existing validates seed, beta, verify_invariance, and n_spatial_permutations."""
    t1_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    sub_ids = t1_ids[:2]

    out_dir = tmp_path / "runs"

    # Part (a): run_full_evaluations --skip-existing checks seed, beta, and verify_invariance
    eval_calls: list[tuple[int, float, bool]] = []

    monkeypatch.setattr(
        rb,
        "load_solver",
        lambda spec, base_dir=rb.REPO_ROOT: (
            resolve_solver("random_noise" if "RandomNoise" in spec else "pykvfinder")(),
            "sha",
        ),
    )

    def _fake_eval_sub(
        solver_obj: Any,
        *,
        target_ids: list[str],
        mode: str = "fast",
        seed: int = 42,
        beta: float = 0.5,
        verify_invariance: bool = True,
        output_path: Path | None = None,
        **kw: Any,
    ) -> EvaluationRunReport:
        eval_calls.append((seed, beta, verify_invariance))
        base = _make_manifest_aligned_run(solver_obj.metadata.solver_name, target_ids, 0.10)
        rep = base.model_copy(
            update={
                "eval_mode": mode,
                "seed": seed,
                "beta": beta,
                "invariance_check": base.invariance_check if verify_invariance else None,
            }
        )
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json() + "\n", encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_solver", _fake_eval_sub)

    # Initial run: seed=7, beta=0.5, verify_invariance=False
    s0 = rb.run_full_evaluations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=7,
        beta=0.5,
        verify_invariance=False,
        skip_existing=False,
    )
    assert s0[0]["skipped"] is False
    assert s0[0]["invariance_passed"] is None
    assert eval_calls == [(7, 0.5, False)]

    # Identical parameters with skip_existing=True -> MUST skip
    s_hit = rb.run_full_evaluations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=7,
        beta=0.5,
        verify_invariance=False,
        skip_existing=True,
    )
    assert s_hit[0]["skipped"] is True
    assert len(eval_calls) == 1

    # Different seed -> MUST re-evaluate
    s_seed = rb.run_full_evaluations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=42,
        beta=0.5,
        verify_invariance=False,
        skip_existing=True,
    )
    assert s_seed[0]["skipped"] is False
    assert eval_calls[-1] == (42, 0.5, False)

    # Different beta -> MUST re-evaluate
    s_beta = rb.run_full_evaluations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=42,
        beta=0.8,
        verify_invariance=False,
        skip_existing=True,
    )
    assert s_beta[0]["skipped"] is False
    assert eval_calls[-1] == (42, 0.8, False)

    # verify_invariance=True on invariance_check=None cache -> MUST re-evaluate
    s_inv = rb.run_full_evaluations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=42,
        beta=0.8,
        verify_invariance=True,
        skip_existing=True,
    )
    assert s_inv[0]["skipped"] is False
    assert s_inv[0]["invariance_passed"] is True
    assert eval_calls[-1] == (42, 0.8, True)

    # Re-running with matching verified cache -> skips cleanly
    s_inv_hit = rb.run_full_evaluations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=42,
        beta=0.8,
        verify_invariance=True,
        skip_existing=True,
    )
    assert s_inv_hit[0]["skipped"] is True
    assert s_inv_hit[0]["invariance_passed"] is True
    assert len(eval_calls) == 4

    # Part (b): run_specificity_stage --skip-existing checks seed, beta, and n_spatial_permutations
    spec_calls: list[tuple[int, float, int]] = []

    def _fake_eval_spec(
        solver_obj: Any,
        *,
        seed: int = 42,
        beta: float = 0.5,
        n_spatial_permutations: int = 50,
        output_path: Path | None = None,
        **kw: Any,
    ) -> SpecificityReport:
        spec_calls.append((seed, beta, n_spatial_permutations))
        rep = _make_specificity_report_with_records(
            solver_obj.metadata.solver_name, 27, 11, 0.72, pos_ids=t1_ids, neg_ids=rn_ids
        ).model_copy(
            update={
                "seed": seed,
                "beta": beta,
                "n_spatial_permutations": n_spatial_permutations,
            }
        )
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json() + "\n", encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_specificity", _fake_eval_spec)

    rb.run_specificity_stage(
        ["pykvfinder"],
        output_dir=out_dir,
        seed=7,
        beta=0.5,
        n_spatial_permutations=20,
        skip_existing=False,
    )
    assert spec_calls == [(7, 0.5, 20)]

    # Exact match -> skips
    rb.run_specificity_stage(
        ["pykvfinder"],
        output_dir=out_dir,
        seed=7,
        beta=0.5,
        n_spatial_permutations=20,
        skip_existing=True,
    )
    assert len(spec_calls) == 1

    # Changed seed -> re-runs
    rb.run_specificity_stage(
        ["pykvfinder"],
        output_dir=out_dir,
        seed=42,
        beta=0.5,
        n_spatial_permutations=20,
        skip_existing=True,
    )
    assert spec_calls[-1] == (42, 0.5, 20)

    # Changed beta -> re-runs
    rb.run_specificity_stage(
        ["pykvfinder"],
        output_dir=out_dir,
        seed=42,
        beta=0.8,
        n_spatial_permutations=20,
        skip_existing=True,
    )
    assert spec_calls[-1] == (42, 0.8, 20)

    # Changed n_spatial_permutations -> re-runs
    rb.run_specificity_stage(
        ["pykvfinder"],
        output_dir=out_dir,
        seed=42,
        beta=0.8,
        n_spatial_permutations=50,
        skip_existing=True,
    )
    assert spec_calls[-1] == (42, 0.8, 50)

    # Exact match after update -> skips
    rb.run_specificity_stage(
        ["pykvfinder"],
        output_dir=out_dir,
        seed=42,
        beta=0.8,
        n_spatial_permutations=50,
        skip_existing=True,
    )
    assert len(spec_calls) == 4


def test_incremental_comparisons_bundle_preserves_per_paradigm_classical_leader(
    tmp_path: Path,
) -> None:
    """Store per-paradigm classical_leader in comparisons_bundle.json so merges never contradict preserved paradigms."""
    manifest, manifest_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"

    for sname, pr in (
        ("fpocket_volume", 0.12),
        ("pykvfinder", 0.18),
        ("p2rank", 0.15),
        ("pesto", 0.21),
    ):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        rep = _make_manifest_aligned_run(sname, t1_ids, pr).model_copy(update={"manifest_sha256": manifest_sha})
        p.write_text(rep.model_dump_json(), encoding="utf-8")

    # Part (a): classical uses pykvfinder, then deep_learning uses fpocket_volume
    rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader="pykvfinder",
        mode="full",
    )
    rb.run_comparisons_stage(
        ["deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        classical_leader="fpocket_volume",
        mode="full",
    )

    bundle_path = rb.unified_dir(out_dir) / "comparisons_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert bundle["paradigms"]["classical"]["classical_leader"] == "pykvfinder"
    assert bundle["paradigms"]["classical"]["track_b_vs_classical_leader"]["baseline_solver"] == "pykvfinder"
    assert bundle["paradigms"]["deep_learning"]["classical_leader"] == "fpocket_volume"
    assert bundle["paradigms"]["deep_learning"]["vs_classical_leader_full"]["baseline_solver"] == "fpocket_volume"

    rb.distill_compact_results(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
    )
    cl_comp = json.loads((res_dir / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))
    dl_comp = json.loads((res_dir / "deep_learning_tier1_comparisons.json").read_text(encoding="utf-8"))
    dl_leak = json.loads((res_dir / "deep_learning_tier1_leakage_comparisons.json").read_text(encoding="utf-8"))
    DistilledParadigmComparisonsReport.model_validate(cl_comp)
    DistilledParadigmComparisonsReport.model_validate(dl_comp)
    DistilledLeakageComparisonReport.model_validate(dl_leak)
    assert cl_comp["classical_leader"] == "pykvfinder"
    assert cl_comp["families"]["track_b_vs_classical_leader"]["baseline_solver"] == "pykvfinder"
    assert dl_comp["classical_leader"] == "fpocket_volume"
    assert dl_comp["families"]["vs_classical_leader_full"]["baseline_solver"] == "fpocket_volume"
    assert dl_leak["classical_leader"] == "fpocket_volume"

    # Part (b): Reverse merge order (deep_learning with pykvfinder, then classical with fpocket_volume)
    #           preserves pykvfinder in BOTH deep_learning_tier1_comparisons.json AND deep_learning_tier1_leakage_comparisons.json
    bundle_path.unlink()
    res_rev = tmp_path / "results_rev"
    rb.run_comparisons_stage(
        ["deep_learning"],
        output_dir=out_dir,
        results_dir=res_rev,
        classical_leader="pykvfinder",
        mode="full",
    )
    rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_rev,
        classical_leader="fpocket_volume",
        mode="full",
    )
    rb.distill_compact_results(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_rev,
        mode="full",
    )
    cl_rev = json.loads((res_rev / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))
    dl_rev = json.loads((res_rev / "deep_learning_tier1_comparisons.json").read_text(encoding="utf-8"))
    dl_leak_rev = json.loads((res_rev / "deep_learning_tier1_leakage_comparisons.json").read_text(encoding="utf-8"))
    assert cl_rev["classical_leader"] == "fpocket_volume"
    assert dl_rev["classical_leader"] == "pykvfinder"
    assert dl_rev["families"]["vs_classical_leader_full"]["baseline_solver"] == "pykvfinder"
    assert dl_leak_rev["classical_leader"] == "pykvfinder"

    # Part (c): Legacy bundle lacking per-paradigm classical_leader backfills on merge and falls back in distill
    legacy_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    legacy_bundle["classical_leader"] = "pykvfinder"
    legacy_bundle["paradigms"] = {"classical": dict(bundle["paradigms"]["classical"])}
    legacy_bundle["paradigms"]["classical"].pop("classical_leader", None)
    bundle_path.write_text(json.dumps(legacy_bundle), encoding="utf-8")

    # Direct distill of legacy bundle falls back cleanly to top-level classical_leader
    res_leg1 = tmp_path / "results_leg1"
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_leg1, mode="full")
    assert (
        json.loads((res_leg1 / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))["classical_leader"]
        == "pykvfinder"
    )

    # Merging a new paradigm with a different leader backfills legacy classical's leader before overwriting top-level
    res_leg2 = tmp_path / "results_leg2"
    rb.run_comparisons_stage(
        ["deep_learning"],
        output_dir=out_dir,
        results_dir=res_leg2,
        classical_leader="fpocket_volume",
        mode="full",
    )
    rb.distill_compact_results(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_leg2,
        mode="full",
    )
    assert (
        json.loads((res_leg2 / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))["classical_leader"]
        == "pykvfinder"
    )
    assert (
        json.loads((res_leg2 / "deep_learning_tier1_comparisons.json").read_text(encoding="utf-8"))["classical_leader"]
        == "fpocket_volume"
    )


def test_skip_existing_symmetric_invariance_and_provenance_cache_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Enforce symmetric verify_invariance and full provenance cache keys on --skip-existing."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    sub_ids = t1_ids[:2]

    rep_inv_true = _make_manifest_aligned_run("pykvfinder", t1_ids, 0.20, manifest_sha256=t1_sha).model_copy(
        update={"eval_mode": "fast", "nulls_mode": "not_run"}
    )
    rep_inv_none = rep_inv_true.model_copy(update={"invariance_check": None})

    # Symmetric invariance checks
    assert rb._is_complete_run_report(
        rep_inv_true,
        tier=rb.LOCKED_TIER,
        mode="fast",
        expected_n=len(t1_ids),
        expected_target_ids=t1_ids,
        expected_manifest_sha256=t1_sha,
        expected_harness_version=rb.HARNESS_VERSION,
        expected_solver_name="pykvfinder",
        seed=42,
        beta=0.5,
        verify_invariance=True,
    )
    assert not rb._is_complete_run_report(
        rep_inv_true,
        tier=rb.LOCKED_TIER,
        mode="fast",
        expected_n=len(t1_ids),
        verify_invariance=False,
    )
    assert rb._is_complete_run_report(
        rep_inv_none,
        tier=rb.LOCKED_TIER,
        mode="fast",
        expected_n=len(t1_ids),
        verify_invariance=False,
    )
    assert not rb._is_complete_run_report(
        rep_inv_none,
        tier=rb.LOCKED_TIER,
        mode="fast",
        expected_n=len(t1_ids),
        verify_invariance=True,
    )
    for bad_inv in ({"passed": None}, {"passed": False}, {"passed": "yes"}, {"passed": 1}, {}):
        bad_rep = rep_inv_true.model_copy(update={"invariance_check": bad_inv})
        assert not rb._is_complete_run_report(
            bad_rep,
            tier=rb.LOCKED_TIER,
            mode="fast",
            expected_n=len(t1_ids),
            verify_invariance=True,
        )

    # Full provenance checks: tier, eval_mode, manifest_sha256, harness_version, solver_name, exact target set
    assert not rb._is_complete_run_report(rep_inv_true, expected_tier=rb.AUX_KINASE_TIER, expected_n=len(t1_ids))
    assert not rb._is_complete_run_report(rep_inv_true, expected_eval_mode="full", expected_n=len(t1_ids))
    assert not rb._is_complete_run_report(
        rep_inv_true.model_copy(update={"manifest_sha256": "0" * 64}),
        expected_n=len(t1_ids),
        expected_manifest_sha256=t1_sha,
    )
    assert not rb._is_complete_run_report(
        rep_inv_true.model_copy(update={"harness_version": "0.5.0"}),
        expected_n=len(t1_ids),
        expected_harness_version=rb.HARNESS_VERSION,
    )
    assert not rb._is_complete_run_report(
        rep_inv_true,
        expected_n=len(t1_ids),
        expected_solver_name="fpocket_volume",
    )
    fake_27_rep = _make_manifest_aligned_run(
        "pykvfinder", [f"FAKE_{i}" for i in range(len(t1_ids))], 0.20, manifest_sha256=t1_sha
    ).model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
    assert not rb._is_complete_run_report(
        fake_27_rep,
        tier=rb.LOCKED_TIER,
        mode="fast",
        expected_n=len(t1_ids),
        expected_target_ids=t1_ids,
        verify_invariance=True,
    )

    # End-to-end run_full_evaluations(--no-verify-invariance --skip-existing) downgrades inv=True -> inv=None
    # so downstream compare_runs never crashes with Fairness mismatch, and rejects stale manifest/target/harness caches
    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"
    p_rn = rb.subset_run_report_path(out_dir, "random_noise", "fast")
    p_rn.parent.mkdir(parents=True, exist_ok=True)
    p_rn.write_text(
        _make_manifest_aligned_run("random_noise", sub_ids, 0.05, manifest_sha256=t1_sha)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )
    p_stt = rb.subset_run_report_path(out_dir, "stt_kirchhoff", "fast")
    p_stt.write_text(
        _make_manifest_aligned_run("stt_kirchhoff", sub_ids, 0.15, manifest_sha256=t1_sha)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run", "invariance_check": None})
        .model_dump_json(),
        encoding="utf-8",
    )

    rerun_solvers: list[str] = []
    monkeypatch.setattr(
        rb,
        "load_solver",
        lambda spec, base_dir=rb.REPO_ROOT: (
            resolve_solver("random_noise" if "RandomNoise" in spec else "stt_kirchhoff")(),
            "sha",
        ),
    )

    def _fake_eval_sub(
        solver_obj: Any,
        *,
        target_ids: list[str],
        mode: str = "fast",
        seed: int = 42,
        beta: float = 0.5,
        verify_invariance: bool = True,
        output_path: Path | None = None,
        **kw: Any,
    ) -> EvaluationRunReport:
        sname = solver_obj.metadata.solver_name
        rerun_solvers.append(sname)
        base = _make_manifest_aligned_run(sname, target_ids, 0.06, manifest_sha256=t1_sha)
        rep = base.model_copy(
            update={
                "eval_mode": mode,
                "nulls_mode": "not_run" if mode == "fast" else "live_full",
                "seed": seed,
                "beta": beta,
                "invariance_check": base.invariance_check if verify_invariance else None,
            }
        )
        if output_path is not None:
            output_path.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_solver", _fake_eval_sub)
    sums = rb.run_full_evaluations(
        ["random_noise", "stt_kirchhoff"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        verify_invariance=False,
        skip_existing=True,
    )
    assert rerun_solvers == ["random_noise"]  # random_noise downgraded inv=True -> inv=None; stt_kirchhoff skipped
    assert [s["skipped"] for s in sums] == [False, True]

    # Compare now runs cleanly without Fairness mismatch!
    cmp_out = rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        target_ids=sub_ids,
        mode="fast",
    )
    assert cmp_out["paradigms"]["classical"]["track_a_vs_random_noise"]["comparisons"][0]["n_paired_targets"] == 2

    # Stale manifest_sha256 on full-cohort cache also forces re-evaluation via run_full_evaluations
    p_full = rb.run_report_path(out_dir, "stt_kirchhoff", "fast")
    p_full.parent.mkdir(parents=True, exist_ok=True)
    p_full.write_text(
        _make_manifest_aligned_run("stt_kirchhoff", t1_ids, 0.15, manifest_sha256="0" * 64)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )
    full_reruns: list[str] = []

    def _fake_full_eval(solver_obj: Any, *, output_path: Path | None = None, **kw: Any) -> EvaluationRunReport:
        full_reruns.append(solver_obj.metadata.solver_name)
        rep = _make_manifest_aligned_run(
            solver_obj.metadata.solver_name, t1_ids, 0.16, manifest_sha256=t1_sha
        ).model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        if output_path is not None:
            output_path.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_solver", _fake_full_eval)
    rb.run_full_evaluations(
        ["stt_kirchhoff"], output_dir=out_dir, mode="fast", verify_invariance=True, skip_existing=True
    )
    assert full_reruns == ["stt_kirchhoff"]


def test_resolution_ablation_subset_isolation_and_r1_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """r1_to_r2/r1_to_r3 never mixes fresh subsets/ with stale runs/ and verifies R1 provenance."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    sub_ids = t1_ids[:2]
    out_dir = tmp_path / "runs"

    # Plant stale full-cohort R1 reports (pr_auc=0.99) for BOTH solvers, plus fresh subset report ONLY for random_noise
    for sname in ("random_noise", "stt_kirchhoff"):
        canon_p = rb.run_report_path(out_dir, sname, "fast")
        canon_p.parent.mkdir(parents=True, exist_ok=True)
        canon_p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, 0.99, manifest_sha256=t1_sha)
            .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
            .model_dump_json(),
            encoding="utf-8",
        )
    sub_p = rb.subset_run_report_path(out_dir, "random_noise", "fast")
    sub_p.parent.mkdir(parents=True, exist_ok=True)
    sub_p.write_text(
        _make_manifest_aligned_run("random_noise", sub_ids, 0.15, manifest_sha256=t1_sha)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )

    _patch_ablation_pipeline(
        monkeypatch,
        pr_auc_fn=0.10,
        auroc=0.60,
        max_ji_top5=0.10,
        solver_loader=lambda spec, base_dir=rb.REPO_ROOT: (
            resolve_solver("random_noise" if "RandomNoise" in spec else "stt_kirchhoff")(),
            "sha",
        ),
    )

    # (a) Subset run uses subsets_only=True -> random_noise gets fresh 0.15, stt_kirchhoff gets None (NEVER stale 0.99!)
    r3_sub = rb.run_r1_to_r3_ablations(
        ["random_noise", "stt_kirchhoff"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=42,
        beta=0.5,
    )
    rows_sub = {r["solver_name"]: r for r in r3_sub["classical"]["solvers"]}
    assert rows_sub["random_noise"]["r1_mean_pr_auc"] == pytest.approx(0.15)
    assert rows_sub["random_noise"]["delta_pr_auc"] == pytest.approx(-0.05)
    assert rows_sub["stt_kirchhoff"]["r1_mean_pr_auc"] is None
    assert rows_sub["stt_kirchhoff"]["delta_pr_auc"] is None

    # (b) Mismatched seed / beta / manifest_sha256 on R1 baseline -> warns & leaves r1_* / delta_* as None
    capsys.readouterr()
    r3_bad_seed = rb.run_r1_to_r3_ablations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=99,
        beta=0.5,
    )
    err_seed = capsys.readouterr().err
    assert "Skipping mismatched R1 baseline" in err_seed
    assert r3_bad_seed["classical"]["solvers"][0]["r1_mean_pr_auc"] is None
    assert r3_bad_seed["classical"]["solvers"][0]["delta_pr_auc"] is None

    # Mismatched manifest_sha256 on BOTH subset and canonical reports -> warns & leaves r1_* / delta_* as None
    # (when only subset has stale SHA, lookup cleanly falls back to valid canonical report!)
    sub_p.write_text(
        _make_manifest_aligned_run("random_noise", sub_ids, 0.15, manifest_sha256="0" * 64)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )
    rb.run_report_path(out_dir, "random_noise", "fast").write_text(
        _make_manifest_aligned_run("random_noise", t1_ids, 0.99, manifest_sha256="0" * 64)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )
    capsys.readouterr()
    r3_bad_sha = rb.run_r1_to_r3_ablations(
        ["random_noise"],
        output_dir=out_dir,
        target_ids=sub_ids,
        mode="fast",
        seed=42,
        beta=0.5,
    )
    assert "Skipping mismatched R1 baseline" in capsys.readouterr().err
    assert r3_bad_sha["classical"]["solvers"][0]["r1_mean_pr_auc"] is None
    assert r3_bad_sha["classical"]["solvers"][0]["delta_pr_auc"] is None


def test_cli_targets_blocks_explicit_distill_and_skips_implicit_all_distill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--targets/--neg-targets returns exit code 2 for explicit distill, and skips implicit --stages all distill."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    sub_ids = t1_ids[:2]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"

    # Plant stale full-cohort report on disk (seed=7, beta=1.5)
    p_full = rb.run_report_path(out_dir, "random_noise", "fast")
    p_full.parent.mkdir(parents=True, exist_ok=True)
    p_full.write_text(
        _make_manifest_aligned_run("random_noise", t1_ids, 0.11, manifest_sha256=t1_sha)
        .model_copy(
            update={"eval_mode": "fast", "nulls_mode": "not_run", "seed": 7, "beta": 1.5, "invariance_check": None}
        )
        .model_dump_json(),
        encoding="utf-8",
    )

    # (a) Explicit --stages full,distill with --targets -> exit code 2, results_dir untouched
    capsys.readouterr()
    rc_exp = rb.main(
        [
            "--solvers",
            "random_noise",
            "--targets",
            ",".join(sub_ids),
            "--stages",
            "full,distill",
            "--mode",
            "fast",
            "--seed",
            "99",
            "--beta",
            "0.8",
            "--no-verify-invariance",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    err_exp = capsys.readouterr().err
    assert rc_exp == 2
    assert "distill" in err_exp.lower()
    assert not (res_dir / "classical_tier1_summary.json").exists()

    # (b) Explicit --stages distill with --neg-targets -> exit code 2
    rc_neg = rb.main(
        [
            "--solvers",
            "random_noise",
            "--neg-targets",
            "RIGID_1O8I_P11073",
            "--stages",
            "distill",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_neg == 2

    # (c) Implicit --stages all with --targets -> skips distill with warning & rc=0, never calls distill_compact_results
    called_stages: list[str] = []
    monkeypatch.setattr(rb, "run_full_evaluations", lambda *a, **k: called_stages.append("full") or [])
    monkeypatch.setattr(rb, "run_kinase_evaluations", lambda *a, **k: called_stages.append("kinase") or [])
    monkeypatch.setattr(rb, "run_specificity_stage", lambda *a, **k: called_stages.append("specificity") or {})
    monkeypatch.setattr(rb, "run_r1_to_r2_ablations", lambda *a, **k: called_stages.append("r2") or {})
    monkeypatch.setattr(rb, "run_r1_to_r3_ablations", lambda *a, **k: called_stages.append("r3") or {})
    monkeypatch.setattr(rb, "run_comparisons_stage", lambda *a, **k: called_stages.append("compare") or {})
    monkeypatch.setattr(
        rb,
        "distill_compact_results",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("distill must be skipped under --targets --stages all")),
    )
    capsys.readouterr()
    rc_all = rb.main(
        [
            "--solvers",
            "random_noise",
            "--targets",
            ",".join(sub_ids),
            "--stages",
            "all",
            "--mode",
            "fast",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    err_all = capsys.readouterr().err
    assert rc_all == 0
    assert "Skipping 'distill' stage" in err_all
    assert "Skipping 'kinase' stage" in err_all
    assert called_stages == ["full", "specificity", "r2", "r3", "compare"]
    assert not (res_dir / "classical_tier1_summary.json").exists()


def test_cross_paradigm_champions_provenance_isolation_and_unseeded_classical(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """cross_paradigm_champions filters provenance/invariance parity and restricts classical to unseeded Track B."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"

    def _write(
        sname: str,
        pr: float,
        *,
        seed: int = 42,
        beta: float = 0.5,
        sha: str = t1_sha,
        hv: str = rb.HARNESS_VERSION,
        with_inv: bool = True,
    ) -> None:
        base = _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=sha)
        rep = base.model_copy(
            update={
                "eval_mode": "fast",
                "nulls_mode": "not_run",
                "seed": seed,
                "beta": beta,
                "harness_version": hv,
                "invariance_check": base.invariance_check if with_inv else None,
            }
        )
        p = rb.run_report_path(out_dir, sname, "fast")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rep.model_dump_json(), encoding="utf-8")

    # Active classical (including seeded Track B sbsmma outscoring unseeded pykvfinder) + compatible ML & DL
    _write("fpocket_volume", 0.12)
    _write("pykvfinder", 0.18)
    _write("sbsmma", 0.35)  # Seeded Track B classical -> MUST be excluded from unseeded classical champion!
    _write("p2rank", 0.22)
    _write("pesto", 0.28)
    # Incompatible unrequested paradigms: stale seed in quantum, mismatched invariance in hybrid
    _write("ctqw_rin_mohtashim", 0.15, seed=7)
    _write("apop", 0.40, with_inv=False)

    capsys.readouterr()
    cmp_out = rb.run_comparisons_stage(
        ["classical", "traditional_ml", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="fast",
        seed=42,
        beta=0.5,
    )
    warn_err = capsys.readouterr().err
    assert "ctqw_rin_mohtashim" in warn_err
    assert "apop" in warn_err

    champs = cmp_out["cross_paradigm_champions"]
    assert cmp_out["classical_leader"] == "pykvfinder"
    assert champs["champions"] == {
        "classical": "pykvfinder",
        "traditional_ml": "p2rank",
        "deep_learning": "pesto",
    }
    assert "quantum" not in champs["champions"]
    assert "hybrid" not in champs["champions"]
    for pair in champs["pairs"]:
        assert pair["comparison"]["parity_comparable"] is True
        assert pair["comparison"]["verdict"] != "SEED_REGIME_UNCOMPARABLE"


def test_mode_isolated_comparison_bundles_and_provenance_gated_merges(
    tmp_path: Path,
) -> None:
    """Isolate fast vs full comparison bundles and gate incremental merges on full provenance."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"

    # (a) Mode isolation: full -> unified/, fast -> unified/fast/, fast subset -> unified/fast/subsets/
    for eval_mode in ("full", "fast"):
        for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.18), ("pesto", 0.25)):
            p = rb.run_report_path(out_dir, sname, eval_mode)
            p.parent.mkdir(parents=True, exist_ok=True)
            rep = _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_copy(
                update={"eval_mode": eval_mode, "nulls_mode": "live_full" if eval_mode == "full" else "not_run"}
            )
            p.write_text(rep.model_dump_json(), encoding="utf-8")

    rb.run_comparisons_stage(["classical", "deep_learning"], output_dir=out_dir, results_dir=res_dir, mode="full")
    rb.run_comparisons_stage(["classical"], output_dir=out_dir, results_dir=res_dir, mode="fast")
    rb.run_comparisons_stage(["classical"], output_dir=out_dir, results_dir=res_dir, target_ids=t1_ids[:2], mode="fast")

    full_bp = rb.comparisons_bundle_path(out_dir, mode="full", is_subset=False)
    fast_bp = rb.comparisons_bundle_path(out_dir, mode="fast", is_subset=False)
    fast_sub_bp = rb.comparisons_bundle_path(out_dir, mode="fast", is_subset=True)
    assert full_bp == rb.unified_dir(out_dir) / "comparisons_bundle.json"
    assert fast_bp == rb.unified_dir(out_dir) / "fast" / "comparisons_bundle.json"
    assert fast_sub_bp == rb.unified_dir(out_dir) / "fast" / "subsets" / "comparisons_bundle.json"
    assert full_bp.exists() and fast_bp.exists() and fast_sub_bp.exists()

    full_bundle = json.loads(full_bp.read_text(encoding="utf-8"))
    fast_bundle = json.loads(fast_bp.read_text(encoding="utf-8"))
    assert full_bundle["eval_mode"] == "full"
    assert list(full_bundle["paradigms"].keys()) == ["classical", "deep_learning"]
    assert fast_bundle["eval_mode"] == "fast"
    assert list(fast_bundle["paradigms"].keys()) == ["classical"]

    written_full = rb.distill_compact_results(
        ["classical", "deep_learning"], output_dir=out_dir, results_dir=res_dir, mode="full"
    )
    assert "classical_tier1_comparisons.json" in written_full
    assert "deep_learning_tier1_comparisons.json" in written_full
    assert "cross_paradigm_tier1_champions.json" in written_full

    res_fast = tmp_path / "results_fast"
    written_fast = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_fast, mode="fast")
    assert "classical_tier1_comparisons.json" in written_fast

    # Backward-compatible fallback: remove unified/fast/comparisons_bundle.json -> full bundle is NOT reused for fast,
    # while a legacy unified/comparisons_bundle.json stamped eval_mode="fast" IS accepted for fast
    fast_bp.unlink()
    res_fast_no_fb = tmp_path / "results_fast_no_fb"
    written_no_fb = rb.distill_compact_results(
        ["classical"], output_dir=out_dir, results_dir=res_fast_no_fb, mode="fast"
    )
    assert "classical_tier1_comparisons.json" not in written_no_fb

    full_bp.write_text(json.dumps({**fast_bundle, "eval_mode": "fast"}), encoding="utf-8")
    res_fast_fb = tmp_path / "results_fast_fb"
    written_fb = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_fast_fb, mode="fast")
    assert "classical_tier1_comparisons.json" in written_fb

    # (b) Provenance-gated incremental merge in run_comparisons_stage (seed/beta mismatch prevents merge)
    out_m, res_m = tmp_path / "runs_m", tmp_path / "res_m"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.18)):
        p = rb.run_report_path(out_m, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha)
            .model_copy(update={"seed": 7, "beta": 1.0})
            .model_dump_json(),
            encoding="utf-8",
        )
    rb.run_comparisons_stage(["classical"], output_dir=out_m, results_dir=res_m, mode="full", seed=7, beta=1.0)
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.18), ("pesto", 0.25)):
        p = rb.run_report_path(out_m, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha)
            .model_copy(update={"seed": 42, "beta": 0.5})
            .model_dump_json(),
            encoding="utf-8",
        )
    rb.run_comparisons_stage(["deep_learning"], output_dir=out_m, results_dir=res_m, mode="full", seed=42, beta=0.5)
    m_bundle = json.loads(rb.comparisons_bundle_path(out_m, mode="full").read_text(encoding="utf-8"))
    assert list(m_bundle["paradigms"].keys()) == ["deep_learning"]

    # (c) Provenance-gated incremental merge in _merge_paradigm_rows (seed, beta, manifest_sha256, harness_version, n_spatial_permutations)
    sp_path = rb.specificity_summary_path(out_m, "classical")
    sp_path.parent.mkdir(parents=True, exist_ok=True)
    sp_path.write_text(
        json.dumps(
            {
                "harness_version": rb.HARNESS_VERSION,
                "eval_mode": "full",
                "seed": 7,
                "beta": 1.0,
                "manifest_sha256": "sha_old",
                "n_spatial_permutations": 10,
                "solvers": [{"solver_name": "fpocket_volume", "status": "ok", "z_spatial_sep_auroc": 0.61}],
            }
        ),
        encoding="utf-8",
    )
    new_row = [{"solver_name": "pykvfinder", "status": "ok", "z_spatial_sep_auroc": 0.72}]
    for kw in (
        {"seed": 42, "beta": 1.0, "manifest_sha256": "sha_old", "n_spatial_permutations": 10},
        {"seed": 7, "beta": 0.5, "manifest_sha256": "sha_old", "n_spatial_permutations": 10},
        {"seed": 7, "beta": 1.0, "manifest_sha256": "sha_new", "n_spatial_permutations": 10},
        {"seed": 7, "beta": 1.0, "manifest_sha256": "sha_old", "n_spatial_permutations": 50},
    ):
        merged, should_w = rb._merge_paradigm_rows(
            sp_path, new_row, "classical", is_subset=False, eval_mode="full", **kw
        )
        assert should_w is True
        assert [r["solver_name"] for r in merged] == ["pykvfinder"]

    merged_ok, _ = rb._merge_paradigm_rows(
        sp_path,
        new_row,
        "classical",
        is_subset=False,
        eval_mode="full",
        seed=7,
        beta=1.0,
        manifest_sha256="sha_old",
        n_spatial_permutations=10,
    )
    assert [r["solver_name"] for r in merged_ok] == ["fpocket_volume", "pykvfinder"]


def test_legacy_bundle_classical_leader_backfill_prefers_embedded_baseline(
    tmp_path: Path,
) -> None:
    """Legacy bundle leader backfill checks embedded baseline_solver before top-level fallback."""
    # Direct unit priority checks
    assert (
        rb._infer_paradigm_classical_leader(
            {
                "vs_classical_leader_full": {"baseline_solver": "pykvfinder"},
                "track_b_vs_classical_leader": {"baseline_solver": "ohm"},
            },
            fallback_leader="fpocket_volume",
        )
        == "pykvfinder"
    )
    assert (
        rb._infer_paradigm_classical_leader(
            {"track_b_vs_classical_leader": {"baseline_solver": "pykvfinder"}},
            fallback_leader="fpocket_volume",
        )
        == "pykvfinder"
    )
    assert (
        rb._infer_paradigm_classical_leader(
            {"vs_classical_leader_zero_leakage": {"baseline_solver": "pykvfinder"}},
            fallback_leader="fpocket_volume",
        )
        == "pykvfinder"
    )
    assert rb._infer_paradigm_classical_leader({}, fallback_leader="fpocket_volume") == "fpocket_volume"

    # End-to-end legacy bundle distillation + merge backfill
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.18), ("pesto", 0.25)):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(), encoding="utf-8"
        )

    rb.run_comparisons_stage(
        ["deep_learning"], output_dir=out_dir, results_dir=res_dir, classical_leader="pykvfinder", mode="full"
    )
    bp = rb.comparisons_bundle_path(out_dir, mode="full")
    legacy = json.loads(bp.read_text(encoding="utf-8"))
    legacy["classical_leader"] = "fpocket_volume"  # Corrupted top-level leader on legacy bundle
    legacy["paradigms"]["deep_learning"].pop("classical_leader", None)
    bp.write_text(json.dumps(legacy), encoding="utf-8")

    rb.distill_compact_results(["deep_learning"], output_dir=out_dir, results_dir=res_dir, mode="full")
    dl_cmp = json.loads((res_dir / "deep_learning_tier1_comparisons.json").read_text(encoding="utf-8"))
    dl_leak = json.loads((res_dir / "deep_learning_tier1_leakage_comparisons.json").read_text(encoding="utf-8"))
    assert dl_cmp["classical_leader"] == "pykvfinder"
    assert dl_cmp["families"]["vs_classical_leader_full"]["baseline_solver"] == "pykvfinder"
    assert dl_leak["classical_leader"] == "pykvfinder"

    # Merging classical into legacy bundle backfills deep_learning's classical_leader from embedded baseline_solver
    rb.run_comparisons_stage(
        ["classical"], output_dir=out_dir, results_dir=res_dir, classical_leader="fpocket_volume", mode="full"
    )
    merged = json.loads(bp.read_text(encoding="utf-8"))
    assert merged["paradigms"]["deep_learning"]["classical_leader"] == "pykvfinder"
    assert merged["paradigms"]["classical"]["classical_leader"] == "fpocket_volume"


def test_distill_filters_per_solver_eval_mode_and_tier(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """distill_compact_results checks rep.eval_mode and rep.tier on tier1_dev and aux_kinase reports."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    kin_manifest, kin_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    kin_ids = [e.target_id for e in kin_manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"

    # Plant mismatched fast report and mismatched aux_kinase tier report at tier1_full paths
    p_fast = rb.run_report_path(out_dir, "pykvfinder", "full")
    p_fast.parent.mkdir(parents=True, exist_ok=True)
    p_fast.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.22, manifest_sha256=t1_sha)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )
    p_wrong_tier = rb.run_report_path(out_dir, "fpocket_volume", "full")
    p_wrong_tier.write_text(
        _make_manifest_aligned_run(
            "fpocket_volume", kin_ids, 0.20, tier=rb.AUX_KINASE_TIER, manifest_sha256=kin_sha
        ).model_dump_json(),
        encoding="utf-8",
    )

    capsys.readouterr()
    written_empty = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, mode="full")
    err_t1 = capsys.readouterr().err
    assert "Skipping mismatched report for pykvfinder" in err_t1
    assert "Skipping mismatched report for fpocket_volume" in err_t1
    assert "classical_tier1_summary.json" not in written_empty
    assert not (res_dir / "classical_tier1_summary.json").exists()

    # Add one valid tier1_dev full report -> only the valid report is distilled
    p_ok = rb.run_report_path(out_dir, "stt_kirchhoff", "full")
    p_ok.write_text(
        _make_manifest_aligned_run("stt_kirchhoff", t1_ids, 0.14, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )
    # Also plant mismatched tier & mode kinase reports alongside one valid aux_kinase_allostery full report
    kp_wrong_tier = rb.kinase_report_path(out_dir, "fpocket_volume", "full")
    kp_wrong_tier.parent.mkdir(parents=True, exist_ok=True)
    kp_wrong_tier.write_text(
        _make_manifest_aligned_run(
            "fpocket_volume", t1_ids, 0.12, tier=rb.LOCKED_TIER, manifest_sha256=t1_sha
        ).model_dump_json(),
        encoding="utf-8",
    )
    kp_wrong_mode = rb.kinase_report_path(out_dir, "pykvfinder", "full")
    kp_wrong_mode.write_text(
        _make_manifest_aligned_run("pykvfinder", kin_ids, 0.19, tier=rb.AUX_KINASE_TIER, manifest_sha256=kin_sha)
        .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run"})
        .model_dump_json(),
        encoding="utf-8",
    )
    kp_ok = rb.kinase_report_path(out_dir, "stt_kirchhoff", "full")
    kp_ok.write_text(
        _make_manifest_aligned_run(
            "stt_kirchhoff", kin_ids, 0.25, tier=rb.AUX_KINASE_TIER, manifest_sha256=kin_sha
        ).model_dump_json(),
        encoding="utf-8",
    )

    written_ok = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, mode="full")
    assert "classical_tier1_summary.json" in written_ok
    assert "classical_aux_kinase_summary.json" in written_ok
    t1_sum = json.loads((res_dir / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    kin_sum = json.loads((res_dir / "classical_aux_kinase_summary.json").read_text(encoding="utf-8"))
    assert list(t1_sum["solvers"].keys()) == ["stt_kirchhoff"]
    assert list(kin_sum["solvers"].keys()) == ["stt_kirchhoff"]


def test_cli_validates_classical_leader_upfront(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unknown --classical-leader exits cleanly with code 2 instead of raising KeyError."""
    capsys.readouterr()
    rc = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "compare",
            "--classical-leader",
            "not_a_solver",
            "--output-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "res"),
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert "Unknown --classical-leader solver" in err

    rc_blank = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "compare",
            "--classical-leader",
            "   ",
            "--output-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "res"),
        ]
    )
    assert rc_blank == 2

    with pytest.raises(ValueError, match="Unknown --classical-leader solver"):
        rb.run_comparisons_stage(
            ["classical"],
            output_dir=tmp_path / "runs",
            results_dir=tmp_path / "res",
            classical_leader="not_a_solver",
        )


def test_native_subset_forwarding_and_specificity_cache_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Subset evaluation routes natively to evaluate_solver/evaluate_specificity and specificity cache validates full provenance."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    # Part (a): run_full_evaluations & run_specificity_stage forward target_ids directly to native evalpipe APIs
    out_fwd = tmp_path / "runs_fwd"
    sub_pos = t1_ids[:2]
    sub_neg = rn_ids[:2]
    seen_eval_kw: dict[str, Any] = {}
    seen_spec_kw: dict[str, Any] = {}

    monkeypatch.setattr(rb, "load_solver", lambda spec, base_dir=rb.REPO_ROOT: (resolve_solver("pykvfinder")(), "sha"))

    def _spy_eval_solver(solver_obj: Any, **kw: Any) -> EvaluationRunReport:
        seen_eval_kw.update(kw)
        rep = _make_manifest_aligned_run("pykvfinder", list(kw["target_ids"]), 0.21, manifest_sha256=t1_sha)
        out_p = kw.get("output_path")
        if out_p is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    def _spy_eval_spec(solver_obj: Any, **kw: Any) -> SpecificityReport:
        seen_spec_kw.update(kw)
        rep = _make_specificity_report_with_records(
            "pykvfinder",
            len(kw["target_ids"]),
            len(kw["negative_target_ids"]),
            0.72,
            pos_ids=list(kw["target_ids"]),
            neg_ids=list(kw["negative_target_ids"]),
            positive_manifest_sha256=t1_sha,
            negative_manifest_sha256=rn_sha,
        )
        out_p = kw.get("output_path")
        if out_p is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_solver", _spy_eval_solver)
    monkeypatch.setattr(rb, "evaluate_specificity", _spy_eval_spec)

    rb.run_full_evaluations(["pykvfinder"], output_dir=out_fwd, target_ids=sub_pos, mode="fast")
    assert seen_eval_kw["target_ids"] == sub_pos
    assert seen_eval_kw["output_path"] == rb.subset_run_report_path(out_fwd, "pykvfinder", "fast")

    rb.run_specificity_stage(["pykvfinder"], output_dir=out_fwd, target_ids=sub_pos, neg_target_ids=sub_neg)
    assert seen_spec_kw["target_ids"] == sub_pos
    assert seen_spec_kw["negative_target_ids"] == sub_neg
    assert seen_spec_kw["output_path"] == rb.subset_specificity_report_path(out_fwd, "pykvfinder")

    # Part (b): _is_complete_specificity_report & run_specificity_stage validate tier, solver_name, and manifest SHAs
    good_sp = _make_specificity_report_with_records(
        "pykvfinder",
        len(t1_ids),
        len(rn_ids),
        0.72,
        pos_ids=t1_ids,
        neg_ids=rn_ids,
        positive_manifest_sha256=t1_sha,
        negative_manifest_sha256=rn_sha,
    )
    assert rb._is_complete_specificity_report(
        good_sp,
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_positive_tier=rb.LOCKED_TIER,
        expected_negative_tier=rb.RIGID_NEG_TIER,
        expected_solver_name="pykvfinder",
        expected_positive_manifest_sha256=t1_sha,
        expected_negative_manifest_sha256=rn_sha,
    )
    # Wrong positive_tier / negative_tier / solver_name / manifest SHAs / harness_version all fail
    assert not rb._is_complete_specificity_report(
        good_sp.model_copy(update={"positive_tier": rb.AUX_KINASE_TIER}),
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
    )
    assert not rb._is_complete_specificity_report(
        good_sp.model_copy(update={"negative_tier": rb.LOCKED_TIER}),
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
    )
    assert not rb._is_complete_specificity_report(
        good_sp,
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_solver_name="fpocket_volume",
    )
    assert not rb._is_complete_specificity_report(
        good_sp.model_copy(update={"positive_manifest_sha256": "0" * 64}),
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_positive_manifest_sha256=t1_sha,
    )
    assert not rb._is_complete_specificity_report(
        good_sp.model_copy(update={"negative_manifest_sha256": "0" * 64}),
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_negative_manifest_sha256=rn_sha,
    )

    # End-to-end run_specificity_stage(--skip-existing) rejects stale manifest SHA and forces re-evaluation
    out_sp = tmp_path / "runs_sp"
    sp_p = rb.specificity_report_path(out_sp, "pykvfinder")
    sp_p.parent.mkdir(parents=True, exist_ok=True)
    sp_p.write_text(
        good_sp.model_copy(update={"positive_manifest_sha256": "0" * 64}).model_dump_json(),
        encoding="utf-8",
    )
    reran: list[str] = []

    def _fake_eval_spec(solver_obj: Any, *, output_path: Path | None = None, **kw: Any) -> SpecificityReport:
        reran.append(solver_obj.metadata.solver_name)
        if output_path is not None:
            output_path.write_text(good_sp.model_dump_json(), encoding="utf-8")
        return good_sp

    monkeypatch.setattr(rb, "evaluate_specificity", _fake_eval_spec)
    rb.run_specificity_stage(["pykvfinder"], output_dir=out_sp, skip_existing=True)
    assert reran == ["pykvfinder"]
    # Second call with valid SHAs hits cache
    rb.run_specificity_stage(["pykvfinder"], output_dir=out_sp, skip_existing=True)
    assert reran == ["pykvfinder"]


def test_canonical_provenance_loaders_and_distill_anti_forgery(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Canonical provenance loaders block forged/stale/partial/corrupt artifacts during distillation."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    kin_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    kin_ids = [e.target_id for e in kin_manifest.entries]

    # Direct loader checks: finite beta, strict int seed, corrupt JSON, subset flag
    good_rep = _make_manifest_aligned_run("pykvfinder", t1_ids, 0.25, manifest_sha256=t1_sha)
    p_good = tmp_path / "good.json"
    p_good.write_text(good_rep.model_dump_json(), encoding="utf-8")
    assert (
        rb._load_verified_run_report(
            p_good,
            expected_tier=rb.LOCKED_TIER,
            expected_eval_mode="full",
            expected_seed=42,
            expected_beta=0.5,
            expected_manifest_sha256=t1_sha,
            expected_solver_name="pykvfinder",
            expected_target_ids=t1_ids,
            expected_invariance_passed=True,
        )
        is not None
    )
    assert (
        rb._load_verified_run_report(
            p_good,
            expected_tier=rb.LOCKED_TIER,
            expected_eval_mode="full",
            expected_seed=42,
            expected_beta=float("nan"),
            expected_manifest_sha256=t1_sha,
        )
        is None
    )
    p_corrupt = tmp_path / "corrupt.json"
    p_corrupt.write_text("{bad json", encoding="utf-8")
    assert (
        rb._load_verified_run_report(
            p_corrupt,
            expected_tier=rb.LOCKED_TIER,
            expected_eval_mode="full",
            expected_seed=42,
            expected_beta=0.5,
            expected_manifest_sha256=t1_sha,
        )
        is None
    )
    assert (
        rb._load_verified_aggregate(
            p_corrupt,
            expected_eval_mode="full",
            expected_seed=42,
            expected_beta=0.5,
            expected_manifest_sha256=t1_sha,
        )
        is None
    )

    # End-to-end distill rejects stale/partial tier1, kinase, bundle, ablation, and specificity fallback
    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"
    bad_t1 = _make_manifest_aligned_run("pykvfinder", t1_ids[:3], 0.88, manifest_sha256="0" * 64).model_copy(
        update={
            "seed": 7,
            "beta": 1.0,
            "harness_version": "0.5.0",
            "solver_metadata": _make_manifest_aligned_run("fpocket_volume", t1_ids[:3], 0.1).solver_metadata,
        }
    )
    p_t1 = rb.run_report_path(out_dir, "pykvfinder", "full")
    p_t1.parent.mkdir(parents=True, exist_ok=True)
    p_t1.write_text(bad_t1.model_dump_json(), encoding="utf-8")

    bad_kin = _make_manifest_aligned_run(
        "pykvfinder", kin_ids[:2], 0.77, tier=rb.AUX_KINASE_TIER, manifest_sha256="1" * 64
    ).model_copy(update={"seed": 7, "beta": 1.0, "harness_version": "0.5.0"})
    p_kin = rb.kinase_report_path(out_dir, "pykvfinder", "full")
    p_kin.parent.mkdir(parents=True, exist_ok=True)
    p_kin.write_text(bad_kin.model_dump_json(), encoding="utf-8")

    # Plant a valid seed=7, beta=1.0 comparisons_bundle WITH cross_paradigm_champions
    out_s7, res_s7 = tmp_path / "runs7", tmp_path / "res7"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25), ("pesto", 0.35)):
        rp7 = rb.run_report_path(out_s7, sname, "full")
        rp7.parent.mkdir(parents=True, exist_ok=True)
        rp7.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha)
            .model_copy(update={"seed": 7, "beta": 1.0})
            .model_dump_json(),
            encoding="utf-8",
        )
    b7 = rb.run_comparisons_stage(
        ["classical", "deep_learning"], output_dir=out_s7, results_dir=res_s7, mode="full", seed=7, beta=1.0
    )
    assert len(b7["cross_paradigm_champions"]["pairs"]) == 1
    bp = rb.comparisons_bundle_path(out_dir, mode="full")
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(json.dumps(b7), encoding="utf-8")

    capsys.readouterr()
    written_bad = rb.distill_compact_results(
        ["classical"], output_dir=out_dir, results_dir=res_dir, mode="full", seed=42, beta=0.5
    )
    assert written_bad == {}
    assert not (res_dir / "classical_tier1_summary.json").exists()
    assert not (res_dir / "classical_aux_kinase_summary.json").exists()
    assert not (res_dir / "cross_paradigm_tier1_champions.json").exists()

    # Valid tier1 report + corrupt r1_to_r3 JSON + stale seed=7/beta=1.0 per-solver specificity fallback
    p_t1.write_text(good_rep.model_dump_json(), encoding="utf-8")
    r3_p = rb.ablation_report_path(out_dir, "classical", "r1_to_r3")
    r3_p.parent.mkdir(parents=True, exist_ok=True)
    r3_p.write_text("{corrupt json", encoding="utf-8")

    sp_bad = _make_specificity_report_with_records(
        "pykvfinder", len(t1_ids), len(rn_ids), 0.88, pos_ids=t1_ids, neg_ids=rn_ids
    ).model_copy(update={"seed": 7, "beta": 1.0})
    sp_f = rb.specificity_report_path(out_dir, "pykvfinder")
    sp_f.parent.mkdir(parents=True, exist_ok=True)
    sp_f.write_text(sp_bad.model_dump_json(), encoding="utf-8")

    written_ok = rb.distill_compact_results(
        ["classical"], output_dir=out_dir, results_dir=res_dir, mode="full", seed=42, beta=0.5
    )
    assert "classical_tier1_summary.json" in written_ok
    assert "classical_tier1_comparisons.json" not in written_ok
    assert "cross_paradigm_tier1_champions.json" not in written_ok
    dsum = json.loads((res_dir / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert "r1_to_r3_summary" not in dsum["solvers"]["pykvfinder"]
    assert "specificity_summary" not in dsum["solvers"]["pykvfinder"]


def test_compare_and_leader_provenance_and_no_fairness_crash(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Full provenance checks across leader fallback, subset resolution, and compare_runs prevent forgery & crashes."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    sub_ids = t1_ids[:2]

    # (a) Summary fallback respects seed/beta/sha/hv and raw report provenance
    out_a, res_a = tmp_path / "runs_a", tmp_path / "res_a"
    for sname, pr, sd in (("pykvfinder", 0.25, 42), ("pesto", 0.30, 99)):
        p = rb.run_report_path(out_a, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha)
            .model_copy(update={"seed": sd})
            .model_dump_json(),
            encoding="utf-8",
        )
    res_a.mkdir(parents=True, exist_ok=True)
    (res_a / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full", seed=42, beta=0.5),
                "solvers": {
                    "pykvfinder": {
                        "solver_name": "pykvfinder",
                        "track": "B",
                        "taxonomy_group": "classical",
                        "uses_external_ml": False,
                        "uses_orthosteric_seed": False,
                        "mean_pr_auc": 0.25,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(
            out_a, res_a, mode="full", seed=99, beta=0.5, manifest_sha256=t1_sha, harness_version=rb.HARNESS_VERSION
        )
    cmp_a = rb.run_comparisons_stage(["deep_learning"], output_dir=out_a, results_dir=res_a, mode="full", seed=99)
    assert cmp_a["classical_leader"] is None

    # (b) All-stale reports produce zero comparisons (never forge fresh bundle provenance)
    out_b, res_b = tmp_path / "runs_b", tmp_path / "res_b"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25), ("pesto", 0.35)):
        p = rb.run_report_path(out_b, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256="0" * 64)
            .model_copy(update={"seed": 7, "beta": 1.0})
            .model_dump_json(),
            encoding="utf-8",
        )
    cmp_b = rb.run_comparisons_stage(
        ["classical", "deep_learning"], output_dir=out_b, results_dir=res_b, mode="full", seed=42, beta=0.5
    )
    assert cmp_b["classical_leader"] is None
    assert "vs_fpocket_volume_full" not in cmp_b["paradigms"]["deep_learning"]
    assert cmp_b["cross_paradigm_champions"]["champions"] == {}

    # (c) Single stale-seed solver (ghecom) & wrong-mode baseline skip cleanly with [WARN:compare]
    out_c, res_c = tmp_path / "runs_c", tmp_path / "res_c"
    for sname, pr, sd in (("fpocket_volume", 0.12, 42), ("pykvfinder", 0.25, 42), ("ghecom", 0.18, 7)):
        p = rb.run_report_path(out_c, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha)
            .model_copy(update={"seed": sd})
            .model_dump_json(),
            encoding="utf-8",
        )
    capsys.readouterr()
    cmp_c = rb.run_comparisons_stage(["classical"], output_dir=out_c, results_dir=res_c, mode="full", seed=42)
    err_c = capsys.readouterr().err
    assert "[WARN:compare]" in err_c and "ghecom" in err_c
    assert [
        c["candidate_name"] for c in cmp_c["paradigms"]["classical"]["track_b_vs_fpocket_volume"]["comparisons"]
    ] == ["pykvfinder"]

    # (d) Stale seed=7 subset reports do NOT hide valid seed=42 full-cohort reports
    out_d, res_d = tmp_path / "runs_d", tmp_path / "res_d"
    for sname, full_pr, stale_pr in (("fpocket_volume", 0.12, 0.90), ("pykvfinder", 0.25, 0.80)):
        pf = rb.run_report_path(out_d, sname, "fast")
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(
            _make_manifest_aligned_run(sname, t1_ids, full_pr, manifest_sha256=t1_sha)
            .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run", "seed": 42})
            .model_dump_json(),
            encoding="utf-8",
        )
        ps = rb.subset_run_report_path(out_d, sname, "fast")
        ps.parent.mkdir(parents=True, exist_ok=True)
        ps.write_text(
            _make_manifest_aligned_run(sname, sub_ids, stale_pr, manifest_sha256=t1_sha)
            .model_copy(update={"eval_mode": "fast", "nulls_mode": "not_run", "seed": 7})
            .model_dump_json(),
            encoding="utf-8",
        )
    cmp_d = rb.run_comparisons_stage(
        ["classical"], output_dir=out_d, results_dir=res_d, target_ids=sub_ids, mode="fast", seed=42
    )
    tb = cmp_d["paradigms"]["classical"]["track_b_vs_fpocket_volume"]["comparisons"][0]
    assert tb["mean_pr_auc_baseline"] == pytest.approx(0.12)
    assert tb["mean_pr_auc_candidate"] == pytest.approx(0.25)


def test_main_cross_tier_targets_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--targets never drops to None on cross-tier stages; explicit conflicts exit 2 and --stages all skips with WARN."""
    t1_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    kin_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    sub_t1 = [e.target_id for e in t1_manifest.entries][:2]
    sub_kin = [kin_manifest.entries[0].target_id]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"

    calls: dict[str, dict[str, Any]] = {}
    monkeypatch.setattr(rb, "run_full_evaluations", lambda *a, **k: calls.setdefault("full", k) or [])
    monkeypatch.setattr(rb, "run_kinase_evaluations", lambda *a, **k: calls.setdefault("kinase", k) or [])
    monkeypatch.setattr(rb, "run_specificity_stage", lambda *a, **k: calls.setdefault("specificity", k) or {})
    monkeypatch.setattr(rb, "run_r1_to_r2_ablations", lambda *a, **k: calls.setdefault("r2", k) or {})
    monkeypatch.setattr(rb, "run_r1_to_r3_ablations", lambda *a, **k: calls.setdefault("r3", k) or {})
    monkeypatch.setattr(rb, "run_comparisons_stage", lambda *a, **k: calls.setdefault("compare", k) or {})

    # 1. Explicit --tier tier1_dev --stages kinase (or full,kinase) with --targets -> exit code 2
    for st_arg in ("kinase", "full,kinase"):
        calls.clear()
        capsys.readouterr()
        rc = rb.main(
            [
                "--tier",
                "tier1_dev",
                "--solvers",
                "random_noise",
                "--targets",
                ",".join(sub_t1),
                "--stages",
                st_arg,
                "--output-dir",
                str(out_dir),
                "--results-dir",
                str(res_dir),
            ]
        )
        assert rc == 2
        assert calls == {}
        assert "kinase" in capsys.readouterr().err.lower()

    # 2. Implicit --tier tier1_dev --stages all --targets -> skips kinase with [WARN:kinase], never passes target_ids=None
    calls.clear()
    capsys.readouterr()
    rc_t1_all = rb.main(
        [
            "--tier",
            "tier1_dev",
            "--solvers",
            "random_noise",
            "--targets",
            ",".join(sub_t1),
            "--stages",
            "all",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    err_t1_all = capsys.readouterr().err
    assert rc_t1_all == 0
    assert "[WARN:kinase]" in err_t1_all
    assert "kinase" not in calls
    assert set(calls.keys()) == {"full", "specificity", "r2", "r3", "compare"}
    assert all(k.get("target_ids") == sub_t1 for k in calls.values())

    # 3. Explicit --tier aux_kinase_allostery with tier1_dev-only stages + --targets -> exit code 2
    for bad_stage in ("specificity", "ablations", "r1_to_r2", "r1_to_r3", "compare", "full,compare"):
        calls.clear()
        capsys.readouterr()
        rc_bad = rb.main(
            [
                "--tier",
                "aux_kinase_allostery",
                "--solvers",
                "random_noise",
                "--targets",
                ",".join(sub_kin),
                "--stages",
                bad_stage,
                "--output-dir",
                str(out_dir),
                "--results-dir",
                str(res_dir),
            ]
        )
        assert rc_bad == 2
        assert calls == {}
        assert "aux_kinase_allostery" in capsys.readouterr().err

    # 4. Implicit --tier aux_kinase_allostery --stages all --targets -> runs ONLY full(kinase subset) and skips tier1 stages
    calls.clear()
    capsys.readouterr()
    rc_kin_all = rb.main(
        [
            "--tier",
            "aux_kinase_allostery",
            "--solvers",
            "random_noise",
            "--targets",
            ",".join(sub_kin),
            "--stages",
            "all",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    err_kin_all = capsys.readouterr().err
    assert rc_kin_all == 0
    assert list(calls.keys()) == ["full"]
    assert calls["full"]["tier"] == rb.AUX_KINASE_TIER
    assert calls["full"]["target_ids"] == sub_kin
    for warn_tok in ("[WARN:specificity]", "[WARN:ablations]", "[WARN:compare]", "[WARN:distill]"):
        assert warn_tok in err_kin_all


def test_resolution_ablation_rejects_stale_harness_solver_partial_and_stale_subset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R1 baseline check enforces harness_version, solver_name, full cohort, and provenance-checked subsets."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]
    sub_ids = t1_ids[:2]
    out_dir = tmp_path / "runs"

    # Plant partial 3-target + old harness_version + wrong solver_name R1 report at canonical full path
    bad_r1 = _make_manifest_aligned_run("pykvfinder", t1_ids[:3], 0.95, manifest_sha256=t1_sha).model_copy(
        update={
            "harness_version": "0.5.0",
            "solver_metadata": resolve_solver("fpocket_volume")().metadata,
        }
    )
    rp = rb.run_report_path(out_dir, "pykvfinder", "full")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(bad_r1.model_dump_json(), encoding="utf-8")

    _patch_ablation_pipeline(
        monkeypatch,
        pr_auc_fn=0.10,
        auroc=0.55,
        max_ji_top5=0.05,
        solver_loader=lambda spec, base_dir=rb.REPO_ROOT: (resolve_solver("pykvfinder")(), "sha"),
    )

    capsys.readouterr()
    r3_full = rb.run_r1_to_r3_ablations(["pykvfinder"], output_dir=out_dir, target_ids=None, mode="full")
    err = capsys.readouterr().err
    assert "Skipping mismatched R1 baseline for pykvfinder" in err
    row = r3_full["classical"]["solvers"][0]
    assert row["r1_mean_pr_auc"] is None
    assert row["delta_pr_auc"] is None

    # Stale seed=7 subset R1 report does NOT hide valid seed=42 full-cohort R1 report under --targets
    rp.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.30, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )
    sp = rb.subset_run_report_path(out_dir, "pykvfinder", "full")
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(
        _make_manifest_aligned_run("pykvfinder", sub_ids, 0.99, manifest_sha256=t1_sha)
        .model_copy(update={"seed": 7})
        .model_dump_json(),
        encoding="utf-8",
    )
    r3_sub = rb.run_r1_to_r3_ablations(
        ["pykvfinder"], output_dir=out_dir, target_ids=sub_ids, mode="full", seed=42, beta=0.5
    )
    assert r3_sub["classical"]["solvers"][0]["r1_mean_pr_auc"] == pytest.approx(0.30)
    assert r3_sub["classical"]["solvers"][0]["delta_pr_auc"] == pytest.approx(-0.20)


def test_cross_paradigm_champions_excludes_sanity_parity_and_seeded_all_paradigms(
    tmp_path: Path,
) -> None:
    """sanity_control never poisons active_inv_parity and seeded Track B solvers (incl. allopred) are excluded."""
    manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in manifest.entries]

    # (a) random_noise(inv=None) + all Track B(inv=True) -> active_inv_parity=True, all 3 champions preserved
    out_a, res_a = tmp_path / "runs_a", tmp_path / "res_a"
    for sname, pr, with_inv in (
        ("random_noise", 0.05, False),
        ("fpocket_volume", 0.12, True),
        ("pykvfinder", 0.25, True),
        ("p2rank", 0.22, True),
        ("pesto", 0.30, True),
    ):
        base = _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha)
        rep = base.model_copy(
            update={
                "eval_mode": "fast",
                "nulls_mode": "not_run",
                "invariance_check": base.invariance_check if with_inv else None,
            }
        )
        p = rb.run_report_path(out_a, sname, "fast")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rep.model_dump_json(), encoding="utf-8")

    cmp_a = rb.run_comparisons_stage(
        ["classical", "traditional_ml", "deep_learning"], output_dir=out_a, results_dir=res_a, mode="fast"
    )
    assert cmp_a["cross_paradigm_champions"]["champions"] == {
        "classical": "pykvfinder",
        "traditional_ml": "p2rank",
        "deep_learning": "pesto",
    }
    assert len(cmp_a["cross_paradigm_champions"]["pairs"]) == 3

    # (b) Seeded hybrid allopred (0.45) outscoring unseeded deepallo (0.28) is excluded from cross_paradigm_champions
    out_b, res_b = tmp_path / "runs_b", tmp_path / "res_b"
    for sname, pr in (("pykvfinder", 0.25), ("deepallo", 0.28), ("allopred", 0.45)):
        rep = _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_copy(
            update={"eval_mode": "fast", "nulls_mode": "not_run"}
        )
        p = rb.run_report_path(out_b, sname, "fast")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rep.model_dump_json(), encoding="utf-8")

    cmp_b = rb.run_comparisons_stage(["classical", "hybrid"], output_dir=out_b, results_dir=res_b, mode="fast")
    assert cmp_b["cross_paradigm_champions"]["champions"] == {"classical": "pykvfinder", "hybrid": "deepallo"}
    pair = cmp_b["cross_paradigm_champions"]["pairs"][0]
    assert pair["comparison"]["parity_comparable"] is True
    assert pair["comparison"]["verdict"] != "SEED_REGIME_UNCOMPARABLE"


def test_bundle_harness_version_and_specificity_positive_manifest_sha(tmp_path: Path) -> None:
    """_bundle_provenance_matches enforces harness_version and specificity aggregates track positive_manifest_sha256."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    # harness_version mismatch or positive_manifest_sha256 mismatch blocks merge
    sp_agg_path = tmp_path / "classical_specificity.json"
    sp_agg_path.write_text(
        json.dumps(
            {
                "harness_version": "0.5.0",
                "eval_mode": "full",
                "seed": 42,
                "beta": 0.5,
                "manifest_sha256": rn_sha,
                "positive_manifest_sha256": t1_sha,
                "n_spatial_permutations": 50,
                "solvers": [{"solver_name": "fpocket_volume", "status": "ok", "z_spatial_sep_auroc": 0.51}],
            }
        ),
        encoding="utf-8",
    )
    merged_hv, _ = rb._merge_paradigm_rows(
        sp_agg_path,
        [{"solver_name": "pykvfinder", "status": "ok", "z_spatial_sep_auroc": 0.72}],
        "classical",
        is_subset=False,
        eval_mode="full",
        seed=42,
        beta=0.5,
        manifest_sha256=rn_sha,
        positive_manifest_sha256=t1_sha,
        n_spatial_permutations=50,
    )
    assert [r["solver_name"] for r in merged_hv] == ["pykvfinder"]

    sp_agg_path.write_text(
        json.dumps(
            {
                "harness_version": rb.HARNESS_VERSION,
                "eval_mode": "full",
                "seed": 42,
                "beta": 0.5,
                "manifest_sha256": rn_sha,
                "positive_manifest_sha256": "0" * 64,
                "n_spatial_permutations": 50,
                "solvers": [{"solver_name": "fpocket_volume", "status": "ok", "z_spatial_sep_auroc": 0.51}],
            }
        ),
        encoding="utf-8",
    )
    merged_pos, _ = rb._merge_paradigm_rows(
        sp_agg_path,
        [{"solver_name": "pykvfinder", "status": "ok", "z_spatial_sep_auroc": 0.72}],
        "classical",
        is_subset=False,
        eval_mode="full",
        seed=42,
        beta=0.5,
        manifest_sha256=rn_sha,
        positive_manifest_sha256=t1_sha,
        n_spatial_permutations=50,
    )
    assert [r["solver_name"] for r in merged_pos] == ["pykvfinder"]

    # run_specificity_stage records positive_manifest_sha256 on disk
    out_dir = tmp_path / "runs"
    spp = rb.specificity_report_path(out_dir, "pykvfinder")
    spp.parent.mkdir(parents=True, exist_ok=True)
    spp.write_text(
        _make_specificity_report_with_records(
            "pykvfinder", len(t1_ids), len(rn_ids), 0.72, pos_ids=t1_ids, neg_ids=rn_ids
        ).model_dump_json(),
        encoding="utf-8",
    )
    written = rb.run_specificity_stage(["pykvfinder"], output_dir=out_dir, skip_existing=True)
    assert written["classical"]["positive_manifest_sha256"] == t1_sha
    on_disk = json.loads(rb.specificity_summary_path(out_dir, "classical").read_text(encoding="utf-8"))
    assert on_disk["positive_manifest_sha256"] == t1_sha
    assert on_disk["harness_version"] == rb.HARNESS_VERSION


def test_specificity_completeness_rejects_empty_records_and_wrong_target_ids() -> None:
    """_is_complete_specificity_report rejects empty records and enforces exact target-ID sets."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    good_sp = _make_specificity_report_with_records(
        "pykvfinder", len(t1_ids), len(rn_ids), 0.72, pos_ids=t1_ids, neg_ids=rn_ids
    )
    assert rb._is_complete_specificity_report(
        good_sp,
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_pos_target_ids=t1_ids,
        expected_neg_target_ids=rn_ids,
        seed=42,
        beta=0.5,
        n_spatial_permutations=50,
        expected_solver_name="pykvfinder",
        expected_positive_manifest_sha256=t1_sha,
        expected_negative_manifest_sha256=rn_sha,
    )
    # Empty positive_records or empty negative_records on unseeded report MUST fail
    assert not rb._is_complete_specificity_report(
        good_sp.model_copy(update={"positive_records": []}),
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
    )
    assert not rb._is_complete_specificity_report(
        good_sp.model_copy(update={"negative_records": []}),
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
    )
    # Wrong full-cohort target IDs MUST fail when expected_pos_target_ids / expected_neg_target_ids supplied
    wrong_pos = _make_specificity_report_with_records(
        "pykvfinder", len(t1_ids), len(rn_ids), 0.72, pos_ids=[f"FAKE_{i}" for i in range(len(t1_ids))], neg_ids=rn_ids
    )
    assert not rb._is_complete_specificity_report(
        wrong_pos,
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_pos_target_ids=t1_ids,
        expected_neg_target_ids=rn_ids,
    )
    # Seeded (not_applicable_seed_required) report requires positive_records AND pseudo_seed_diagnostic.negative_records
    seeded_meta = resolve_solver("stt_kirchhoff")().metadata
    seeded_sp = good_sp.model_copy(
        update={
            "solver_metadata": seeded_meta,
            "status": "not_applicable_seed_required",
            "negative_records": [],
            "pseudo_seed_diagnostic": {
                "n_negative_total": len(rn_ids),
                "negative_records": [r.model_dump() for r in good_sp.negative_records],
            },
        }
    )
    assert rb._is_complete_specificity_report(
        seeded_sp,
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_pos_target_ids=t1_ids,
        expected_neg_target_ids=rn_ids,
        expected_solver_name="stt_kirchhoff",
    )
    assert not rb._is_complete_specificity_report(
        seeded_sp.model_copy(
            update={"pseudo_seed_diagnostic": {"n_negative_total": len(rn_ids), "negative_records": []}}
        ),
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_pos_target_ids=t1_ids,
        expected_neg_target_ids=rn_ids,
        expected_solver_name="stt_kirchhoff",
    )


def test_validate_classical_leader_unseeded_track_b_classical_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """validate_classical_leader strictly accepts active unseeded Track B Pure Classical solvers."""
    all_registered = list_solvers(include_sanity=True, include_ablations=True)
    valid_count = 0
    invalid_count = 0
    for sname in all_registered:
        spec = get_solver_spec(sname, include_ablations=True)
        meta = resolve_solver(sname, include_ablations=True)().metadata
        is_eligible = (
            not spec.is_ablation
            and spec.taxonomy_group == "classical"
            and spec.track == "B"
            and not meta.uses_orthosteric_seed
            and not meta.uses_external_ml
        )
        if is_eligible:
            assert rb.validate_classical_leader(sname) == sname
            valid_count += 1
        else:
            with pytest.raises(ValueError):
                rb.validate_classical_leader(sname)
            invalid_count += 1
    assert valid_count > 0
    assert invalid_count > 0

    capsys.readouterr()
    rc = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "compare",
            "--classical-leader",
            "sbsmma",
            "--output-dir",
            str(tmp_path / "runs"),
            "--results-dir",
            str(tmp_path / "res"),
        ]
    )
    assert rc == 2
    assert "sbsmma" in capsys.readouterr().err


def test_full_cohort_enforcement_in_leader_compare_and_distill(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Enforce full-cohort target sets in detect_classical_leader, run_comparisons_stage, and distill."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"

    for sname, pr in (
        ("fpocket_volume", 0.12),
        ("pykvfinder", 0.25),
        ("p2rank", 0.22),
        ("pesto", 0.30),
    ):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(), encoding="utf-8"
        )
    # Truncated 3-target report with artificially high PR-AUC
    p_trunc = rb.run_report_path(out_dir, "ghecom", "full")
    p_trunc.write_text(
        _make_manifest_aligned_run("ghecom", t1_ids[:3], 0.95, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )

    # (a) detect_classical_leader ignores truncated 3-target ghecom (raw scan & summary fallback)
    assert rb.detect_classical_leader(out_dir, res_dir, mode="full") == "pykvfinder"

    out_fb, res_fb = tmp_path / "runs_fb", tmp_path / "res_fb"
    p_fb = rb.run_report_path(out_fb, "ghecom", "full")
    p_fb.parent.mkdir(parents=True, exist_ok=True)
    p_fb.write_text(
        _make_manifest_aligned_run("ghecom", t1_ids[:3], 0.95, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )
    res_fb.mkdir(parents=True, exist_ok=True)
    (res_fb / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "solvers": {
                    "ghecom": {
                        "track": "B",
                        "taxonomy_group": "classical",
                        "uses_external_ml": False,
                        "uses_orthosteric_seed": False,
                        "mean_pr_auc": 0.95,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(out_fb, res_fb, mode="full")

    # (b) run_comparisons_stage ignores truncated ghecom, preserves all 3 champions/pairs, and stamps n_targets
    bundle = rb.run_comparisons_stage(
        ["classical", "traditional_ml", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
    )
    assert bundle["n_targets"] == len(t1_ids)
    assert bundle["classical_leader"] == "pykvfinder"
    assert "track_b_vs_classical_leader" in bundle["paradigms"]["classical"]
    assert "vs_classical_leader_full" in bundle["paradigms"]["deep_learning"]
    assert bundle["cross_paradigm_champions"]["champions"] == {
        "classical": "pykvfinder",
        "traditional_ml": "p2rank",
        "deep_learning": "pesto",
    }
    assert len(bundle["cross_paradigm_champions"]["pairs"]) == 3

    sub_bundle = rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        target_ids=t1_ids[:5],
        mode="full",
    )
    assert sub_bundle["n_targets"] == 5

    # (c) distill_compact_results rejects both n_targets != 27 AND forged n_targets=27 with n_paired_targets=5
    bp = rb.comparisons_bundle_path(out_dir, mode="full")
    bp.write_text(json.dumps({**sub_bundle, "target_subset_applied": False}), encoding="utf-8")
    res_bad1 = tmp_path / "res_bad1"
    w1 = rb.distill_compact_results(
        ["classical", "deep_learning"], output_dir=out_dir, results_dir=res_bad1, mode="full"
    )
    assert "classical_tier1_comparisons.json" not in w1
    assert "cross_paradigm_tier1_champions.json" not in w1

    # Forged header n_targets=27 wrapping 5-target paired comparisons
    forged_sub = rb.run_comparisons_stage(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        target_ids=t1_ids[:5],
        mode="full",
    )
    forged_payload = {k: v for k, v in forged_sub.items() if k not in ("target_subset_applied", "target_ids")}
    forged_payload["n_targets"] = len(t1_ids)
    bp.write_text(json.dumps(forged_payload), encoding="utf-8")
    capsys.readouterr()
    res_bad2 = tmp_path / "res_bad2"
    w2 = rb.distill_compact_results(
        ["classical", "deep_learning"], output_dir=out_dir, results_dir=res_bad2, mode="full"
    )
    err2 = capsys.readouterr().err
    assert "n_paired_targets" in err2
    assert "classical_tier1_comparisons.json" not in w2
    assert "deep_learning_tier1_comparisons.json" not in w2
    assert "cross_paradigm_tier1_champions.json" not in w2


def test_distill_enforces_n_spatial_permutations_across_aggregate_and_fallback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """distill_compact_results enforces n_spatial_permutations on aggregate and per-solver fallback."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    out_dir, res50, res5 = tmp_path / "runs", tmp_path / "res50", tmp_path / "res5"

    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25)):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(), encoding="utf-8"
        )

    # 5-perm pykvfinder (and 5-perm aggregate classical_specificity.json) + 50-perm fpocket_volume fallback
    sp_pyk = rb.specificity_report_path(out_dir, "pykvfinder")
    sp_pyk.parent.mkdir(parents=True, exist_ok=True)
    sp_pyk.write_text(
        _make_specificity_report_with_records(
            "pykvfinder",
            len(t1_ids),
            len(rn_ids),
            0.91,
            pos_ids=t1_ids,
            neg_ids=rn_ids,
            positive_manifest_sha256=t1_sha,
            negative_manifest_sha256=rn_sha,
        )
        .model_copy(update={"n_spatial_permutations": 5})
        .model_dump_json(),
        encoding="utf-8",
    )
    rb.run_specificity_stage(["pykvfinder"], output_dir=out_dir, n_spatial_permutations=5, skip_existing=True)

    sp_fpv = rb.specificity_report_path(out_dir, "fpocket_volume")
    sp_fpv.write_text(
        _make_specificity_report_with_records(
            "fpocket_volume",
            len(t1_ids),
            len(rn_ids),
            0.55,
            pos_ids=t1_ids,
            neg_ids=rn_ids,
            positive_manifest_sha256=t1_sha,
            negative_manifest_sha256=rn_sha,
        )
        .model_copy(update={"n_spatial_permutations": 50})
        .model_dump_json(),
        encoding="utf-8",
    )

    capsys.readouterr()
    rc50 = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--n-spatial-permutations",
            "50",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res50),
        ]
    )
    assert rc50 == 0
    assert "n_perm=5" in capsys.readouterr().err
    dsum50 = json.loads((res50 / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    dsp50 = json.loads((res50 / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(dsp50)
    assert "specificity_summary" not in dsum50["solvers"]["pykvfinder"]
    assert dsum50["solvers"]["fpocket_volume"]["specificity_summary"]["z_spatial_sep_auroc"] == pytest.approx(0.55)
    assert [r["solver_name"] for r in dsp50["solvers"]] == ["fpocket_volume"]

    # Requesting --n-spatial-permutations 5 selects ONLY 5-perm pykvfinder and rejects 50-perm fpocket_volume
    rc5 = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--n-spatial-permutations",
            "5",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res5),
        ]
    )
    assert rc5 == 0
    dsum5 = json.loads((res5 / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    dsp5 = json.loads((res5 / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(dsp5)
    assert dsum5["solvers"]["pykvfinder"]["specificity_summary"]["z_spatial_sep_auroc"] == pytest.approx(0.91)
    assert "specificity_summary" not in dsum5["solvers"]["fpocket_volume"]
    assert [r["solver_name"] for r in dsp5["solvers"]] == ["pykvfinder"]


def test_distill_guards_malformed_aggregates_and_cross_paradigm_solver_leakage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Distill handles malformed aggregate containers gracefully and filters rows to paradigm registry."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    _, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"

    p = rb.run_report_path(out_dir, "pykvfinder", "full")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.25, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )

    # (a) solvers=null in r1_to_r3 and solvers=dict in r1_to_r2 -> no crash, logs [WARN:distill]
    r3_p = rb.ablation_report_path(out_dir, "classical", "r1_to_r3")
    r2_p = rb.ablation_report_path(out_dir, "classical", "r1_to_r2")
    r3_p.parent.mkdir(parents=True, exist_ok=True)
    r3_p.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "solvers": None,
            }
        ),
        encoding="utf-8",
    )
    r2_p.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "solvers": {"bad": 1},
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir)
    err_a = capsys.readouterr().err
    assert "[WARN:distill]" in err_a

    # (b) comparisons_bundle with valid n_targets=27 and malformed paradigms=["bad"] -> no crash
    bp = rb.comparisons_bundle_path(out_dir, mode="full")
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "paradigms": ["bad"],
                "cross_paradigm_champions": ["bad_champs"],
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    w_b = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir)
    assert "[WARN:distill]" in capsys.readouterr().err
    assert "classical_tier1_comparisons.json" not in w_b
    assert "cross_paradigm_tier1_champions.json" not in w_b

    # (c) comparisons_bundle with valid n_targets=27 and corrupt comparison report / champion entry -> no crash
    bp.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "paradigms": {
                    "classical": {
                        "track_b_vs_fpocket_volume": {"corrupt": True},
                        "detrending_ablation_pairs": [{"corrupt": True}],
                    }
                },
                "cross_paradigm_champions": {
                    "champions": {"classical": "pykvfinder"},
                    "pairs": [
                        {
                            "pair_id": "dl_vs_cl",
                            "baseline_paradigm": "classical",
                            "baseline_solver": "pykvfinder",
                            "candidate_paradigm": "deep_learning",
                            "candidate_solver": "pesto",
                            "comparison": {"corrupt": True},
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    w_c = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, include_ablations=True)
    assert "[WARN:distill]" in capsys.readouterr().err
    assert "classical_tier1_comparisons.json" not in w_c
    assert "cross_paradigm_tier1_champions.json" not in w_c

    # (d) Cross-paradigm (pesto) and unregistered (ghost_retired_solver) rows filtered out of r2/r3/specificity
    bp.unlink()
    for p_abl in (r2_p, r3_p):
        p_abl.write_text(
            json.dumps(
                {
                    **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                    "n_targets": len(t1_ids),
                    "solvers": [
                        {"solver_name": "pykvfinder", "n_targets_total": len(t1_ids)},
                        {"solver_name": "pesto", "n_targets_total": len(t1_ids)},
                        {"solver_name": "ghost_retired_solver", "n_targets_total": len(t1_ids)},
                    ],
                }
            ),
            encoding="utf-8",
        )
    sp_p = rb.specificity_summary_path(out_dir, "classical")
    sp_p.parent.mkdir(parents=True, exist_ok=True)
    sp_p.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=rn_sha, tier=rb.RIGID_NEG_TIER, eval_mode="full"),
                "positive_manifest_sha256": t1_sha,
                "n_spatial_permutations": rb.DEFAULT_N_SPATIAL_PERMUTATIONS,
                "solvers": [
                    {"solver_name": "pykvfinder", "status": "ok"},
                    {"solver_name": "pesto", "status": "ok"},
                    {"solver_name": "ghost_retired_solver", "status": "ok"},
                ],
            }
        ),
        encoding="utf-8",
    )
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir)
    dabl = json.loads((res_dir / "classical_tier1_ablations.json").read_text(encoding="utf-8"))
    dsp = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(dsp)
    assert "aux_rigid_negatives_calibration" not in dabl
    assert [r["solver_name"] for r in dabl["r1_to_r2_ablation"]] == ["pykvfinder"]
    assert [r["solver_name"] for r in dabl["r1_to_r3_ablation"]] == ["pykvfinder"]
    assert [r["solver_name"] for r in dsp["solvers"]] == ["pykvfinder"]


def test_cli_rejects_empty_token_filters_and_abbreviated_tier_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject empty --targets/--neg-targets/--solvers with exit 2 and disable argparse flag abbreviations."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"

    p = rb.run_report_path(out_dir, "pykvfinder", "full")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.25, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )

    # (a) Empty / comma-only --targets or --neg-targets returns exit 2 and never touches results_dir
    for flag, val in (("--targets", " , "), ("--targets", ""), ("--neg-targets", " , "), ("--solvers", " , ")):
        capsys.readouterr()
        rc = rb.main(
            [
                "--paradigm",
                "classical",
                flag,
                val,
                "--stages",
                "distill",
                "--output-dir",
                str(out_dir),
                "--results-dir",
                str(res_dir),
            ]
        )
        assert rc == 2
        assert flag in capsys.readouterr().err
        assert not (res_dir / "classical_tier1_summary.json").exists()

    # (b) resolve_solvers_and_paradigms rejects non-None empty solver lists directly
    with pytest.raises(ValueError, match="--solvers"):
        rb.resolve_solvers_and_paradigms("all", [" , "])
    with pytest.raises(ValueError, match="--solvers"):
        rb.resolve_solvers_and_paradigms("all", [""])

    # (c) --tier defaults to None and allow_abbrev=False rejects abbreviated --tie flag cleanly
    parser = rb.build_parser()
    assert parser.parse_args([]).tier is None
    with pytest.raises(SystemExit) as exc:
        rb.main(
            [
                "--tie",
                "tier1_dev",
                "--solvers",
                "pykvfinder",
                "--stages",
                "kinase",
                "--targets",
                t1_ids[0],
                "--output-dir",
                str(out_dir),
                "--results-dir",
                str(res_dir),
            ]
        )
    assert exc.value.code == 2


def test_leader_fallback_rejects_none_prauc_and_compare_honors_verify_invariance(
    tmp_path: Path,
) -> None:
    """Summary fallback requires non-None raw PR-AUC and --no-verify-invariance pins compare parity to False."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]

    # (a) detect_classical_leader summary fallback rejects raw report with mean_pr_auc=None
    out_a, res_a = tmp_path / "runs_a", tmp_path / "res_a"
    res_a.mkdir(parents=True)
    raw_none = _make_manifest_aligned_run("pykvfinder", t1_ids, 0.0, manifest_sha256=t1_sha).model_copy(
        update={"aggregate_summary": {"overall": {"mean_pr_auc": None}}}
    )
    p_a = rb.run_report_path(out_a, "pykvfinder", "full")
    p_a.parent.mkdir(parents=True, exist_ok=True)
    p_a.write_text(raw_none.model_dump_json(), encoding="utf-8")
    (res_a / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "solvers": {
                    "pykvfinder": {
                        "track": "B",
                        "taxonomy_group": "classical",
                        "uses_external_ml": False,
                        "uses_orthosteric_seed": False,
                        "mean_pr_auc": 0.25,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(out_a, res_a, mode="full")

    # (b) Explicit verify_invariance=False (and CLI --no-verify-invariance) pins active_inv_parity=False
    out_b, res_b = tmp_path / "runs_b", tmp_path / "res_b"
    for sname, pr, with_inv in (
        ("fpocket_volume", 0.12, False),
        ("pykvfinder", 0.25, False),
        ("ghecom", 0.18, True),
    ):
        base = _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha)
        rep = base.model_copy(update={"invariance_check": base.invariance_check if with_inv else None})
        p_b = rb.run_report_path(out_b, sname, "full")
        p_b.parent.mkdir(parents=True, exist_ok=True)
        p_b.write_text(rep.model_dump_json(), encoding="utf-8")

    bundle = rb.run_comparisons_stage(
        ["classical"],
        output_dir=out_b,
        results_dir=res_b,
        mode="full",
        verify_invariance=False,
    )
    assert bundle["classical_leader"] == "pykvfinder"
    assert "track_b_vs_fpocket_volume" in bundle["paradigms"]["classical"]
    cands = [c["candidate_name"] for c in bundle["paradigms"]["classical"]["track_b_vs_fpocket_volume"]["comparisons"]]
    assert cands == ["pykvfinder"]

    # End-to-end via CLI --no-verify-invariance
    rc = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "compare",
            "--no-verify-invariance",
            "--output-dir",
            str(out_b),
            "--results-dir",
            str(res_b),
        ]
    )
    assert rc == 0
    cli_bundle = json.loads(rb.comparisons_bundle_path(out_b, mode="full").read_text(encoding="utf-8"))
    assert cli_bundle["classical_leader"] == "pykvfinder"
    assert "track_b_vs_fpocket_volume" in cli_bundle["paradigms"]["classical"]


def test_blank_and_comma_only_stages_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--stages defaults to None (all only when omitted) and rejects blank/comma-only input with exit 2."""
    parser = rb.build_parser()
    assert parser.parse_args([]).stages is None
    assert rb.resolve_stages(None) == ["full", "specificity", "ablations", "kinase", "compare", "distill"]

    for bad_stages in ([""], [" , "], [",,,"], ["", "  ,  "], []):
        with pytest.raises(ValueError, match="empty stage list"):
            rb.resolve_stages(bad_stages)

    called: list[str] = []
    monkeypatch.setattr(rb, "run_full_evaluations", lambda *a, **k: called.append("full"))
    monkeypatch.setattr(rb, "run_kinase_evaluations", lambda *a, **k: called.append("kinase"))
    monkeypatch.setattr(rb, "run_specificity_stage", lambda *a, **k: called.append("specificity"))
    monkeypatch.setattr(rb, "run_r1_to_r2_ablations", lambda *a, **k: called.append("r1_to_r2"))
    monkeypatch.setattr(rb, "run_r1_to_r3_ablations", lambda *a, **k: called.append("r1_to_r3"))
    monkeypatch.setattr(rb, "run_comparisons_stage", lambda *a, **k: called.append("compare"))
    monkeypatch.setattr(rb, "distill_compact_results", lambda *a, **k: (called.append("distill"), {})[1])

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "res"
    for raw_flag in ("", " , ", ",,,"):
        rc = rb.main(
            [
                "--paradigm",
                "quantum",
                "--stages",
                raw_flag,
                "--output-dir",
                str(out_dir),
                "--results-dir",
                str(res_dir),
            ]
        )
        assert rc == 2
        assert called == []

    # Omitting --stages still expands to all stages cleanly
    rc_default = rb.main(
        [
            "--paradigm",
            "quantum",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_default == 0
    assert called == ["full", "kinase", "specificity", "r1_to_r2", "r1_to_r3", "compare", "distill"]


def test_canonical_runs_enforces_full_cohort_during_subset_lookup(tmp_path: Path) -> None:
    """Canonical runs/ reports MUST match full_tier1_ids even when slicing a target subset."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    sub3 = t1_ids[:3]

    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"
    for sname, pr, tids in (
        ("fpocket_volume", 0.12, t1_ids),
        ("pykvfinder", 0.25, t1_ids),
        ("p2rank", 0.22, t1_ids),
        ("pesto", 0.30, t1_ids),
        ("ghecom", 0.95, t1_ids[:5]),  # Truncated 5-target report planted in canonical runs/
    ):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, tids, pr, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )

    # Canonical lookup rejects truncated ghecom while accepting full 27-target pykvfinder
    ghecom_p, _ = rb._resolve_verified_run_report(
        out_dir,
        "ghecom",
        "full",
        target_ids=sub3,
        seed=42,
        beta=0.5,
        manifest_sha256=t1_sha,
        harness_version=rb.HARNESS_VERSION,
        expected_target_ids=t1_ids,
    )
    assert ghecom_p is None
    pyk_p, _ = rb._resolve_verified_run_report(
        out_dir,
        "pykvfinder",
        "full",
        target_ids=sub3,
        seed=42,
        beta=0.5,
        manifest_sha256=t1_sha,
        harness_version=rb.HARNESS_VERSION,
        expected_target_ids=t1_ids,
    )
    assert pyk_p == rb.run_report_path(out_dir, "pykvfinder", "full")
    assert rb.detect_classical_leader(out_dir, res_dir, mode="full", target_ids=sub3) == "pykvfinder"

    bundle = rb.run_comparisons_stage(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        target_ids=sub3,
        mode="full",
    )
    assert bundle["classical_leader"] == "pykvfinder"
    assert "track_b_vs_classical_leader" in bundle["paradigms"]["classical"]
    assert "vs_classical_leader_full" in bundle["paradigms"]["deep_learning"]
    assert bundle["cross_paradigm_champions"]["champions"] == {
        "classical": "pykvfinder",
        "traditional_ml": "p2rank",
        "deep_learning": "pesto",
    }
    pair_ids = [p["pair_id"] for p in bundle["cross_paradigm_champions"]["pairs"]]
    assert set(pair_ids) == {
        "traditional_ml_vs_classical",
        "deep_learning_vs_classical",
        "deep_learning_vs_traditional_ml",
    }


def test_subset_invariance_parity_prevents_stale_subset_shadowing(tmp_path: Path) -> None:
    """_has_matching_subset_reports enforces expected_invariance_passed and rejects failed invariance."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    sub3 = t1_ids[:3]

    for stale_inv in (None, False):
        out_dir = tmp_path / f"runs_{stale_inv}"
        res_dir = tmp_path / f"res_{stale_inv}"
        for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25)):
            p = rb.run_report_path(out_dir, sname, "full")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
                encoding="utf-8",
            )

        base_sub = _make_manifest_aligned_run("pykvfinder", sub3, 0.25, manifest_sha256=t1_sha)
        if stale_inv is None:
            stale_sub = base_sub.model_copy(update={"invariance_check": None})
        else:
            bad_inv = dict(base_sub.invariance_check or {})
            bad_inv["passed"] = False
            stale_sub = base_sub.model_copy(update={"invariance_check": bad_inv})
        sp = rb.subset_run_report_path(out_dir, "pykvfinder", "full")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(stale_sub.model_dump_json(), encoding="utf-8")

        assert (
            rb._has_matching_subset_reports(
                out_dir,
                "classical",
                mode="full",
                target_ids=sub3,
                manifest_sha256=t1_sha,
                expected_invariance_passed=True,
            )
            is False
        )
        if stale_inv is False:
            # Failed invariance (passed=False) MUST be rejected even when expected_invariance_passed is None
            assert (
                rb._has_matching_subset_reports(
                    out_dir,
                    "classical",
                    mode="full",
                    target_ids=sub3,
                    manifest_sha256=t1_sha,
                    expected_invariance_passed=None,
                )
                is False
            )

        assert (
            rb.detect_classical_leader(out_dir, res_dir, mode="full", target_ids=sub3, expected_invariance_passed=True)
            == "pykvfinder"
        )
        bundle = rb.run_comparisons_stage(
            ["classical"],
            output_dir=out_dir,
            results_dir=res_dir,
            target_ids=sub3,
            mode="full",
            verify_invariance=True,
        )
        assert bundle["classical_leader"] == "pykvfinder"
        assert "track_b_vs_fpocket_volume" in bundle["paradigms"]["classical"]
        assert "track_b_vs_classical_leader" in bundle["paradigms"]["classical"]


def test_leader_summary_fallback_guards_non_dict_metadata(tmp_path: Path) -> None:
    """detect_classical_leader summary fallback must not crash on non-dict metadata fields."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    _ = t1_manifest
    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"
    res_dir.mkdir(parents=True)
    (res_dir / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "solvers": {
                    "pykvfinder": {"metadata": "corrupt_string_not_dict", "mean_pr_auc": 0.25},
                    "fpocket_volume": {"metadata": ["not", "a", "dict"], "mean_pr_auc": 0.12},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        rb.detect_classical_leader(out_dir, res_dir, mode="full")


def test_distill_compact_zl_filters_paradigm_n_paired_and_all_null_rows(tmp_path: Path) -> None:
    """_compact_zl restricts solvers to paradigm, checks n_paired_targets == n_clean, and drops all-null n>=2 rows."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]

    # (a) Foreign solver + in-paradigm solver with all-corrupt vs_* entries -> neither comparisons JSON written
    out_a, res_a = tmp_path / "runs_a", tmp_path / "res_a"
    p_pesto = rb.run_report_path(out_a, "pesto", "full")
    p_pesto.parent.mkdir(parents=True, exist_ok=True)
    p_pesto.write_text(
        _make_manifest_aligned_run("pesto", t1_ids, 0.30, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )
    bp_a = rb.comparisons_bundle_path(out_a, mode="full")
    bp_a.parent.mkdir(parents=True, exist_ok=True)
    bp_a.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "paradigms": {
                    "deep_learning": {
                        "classical_leader": "pykvfinder",
                        "zero_leakage_l2_l3": [
                            {
                                "solver_name": "ghost_foreign_solver",
                                "uses_external_ml": True,
                                "n_clean": 15,
                                "vs_fpocket_volume": {"corrupt": True},
                            },
                            {
                                "solver_name": "pesto",
                                "uses_external_ml": True,
                                "n_clean": 15,
                                "vs_fpocket_volume": {"corrupt": True},
                                "vs_classical_leader": {"corrupt": True},
                                "vs_p2rank": {"corrupt": True},
                            },
                        ],
                        "zero_leakage_strict_l0": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    w_a = rb.distill_compact_results(["deep_learning"], output_dir=out_a, results_dir=res_a, mode="full")
    assert "deep_learning_tier1_comparisons.json" not in w_a
    assert "deep_learning_tier1_leakage_comparisons.json" not in w_a

    # (b) Forged n_clean=20 wrapping a 5-target PairwiseComparisonResult -> rejected via expected_n_paired=20
    out_b, res_b = tmp_path / "runs_b", tmp_path / "res_b"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25), ("p2rank", 0.22), ("pesto", 0.30)):
        p = rb.run_report_path(out_b, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )
    sample_5 = _make_sample_comparison(candidate_name="pesto").model_copy(update={"n_paired_targets": 5})
    bp_b = rb.comparisons_bundle_path(out_b, mode="full")
    bp_b.parent.mkdir(parents=True, exist_ok=True)
    bp_b.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "paradigms": {
                    "deep_learning": {
                        "classical_leader": "pykvfinder",
                        "zero_leakage_l2_l3": [
                            {
                                "solver_name": "pesto",
                                "uses_external_ml": True,
                                "n_clean": 20,
                                "vs_fpocket_volume": sample_5.model_dump(mode="json"),
                                "vs_classical_leader": sample_5.model_dump(mode="json"),
                                "vs_p2rank": sample_5.model_dump(mode="json"),
                            }
                        ],
                        "zero_leakage_strict_l0": [
                            {
                                "solver_name": "pesto",
                                "uses_external_ml": True,
                                "n_clean": 1,
                                "vs_fpocket_volume": None,
                                "vs_classical_leader": None,
                                "vs_p2rank": None,
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    w_b = rb.distill_compact_results(["deep_learning"], output_dir=out_b, results_dir=res_b, mode="full")
    assert "deep_learning_tier1_leakage_comparisons.json" in w_b
    leak_b = json.loads((res_b / "deep_learning_tier1_leakage_comparisons.json").read_text(encoding="utf-8"))
    DistilledLeakageComparisonReport.model_validate(leak_b)
    # Forged n_clean=20 row with n_paired_targets=5 was dropped; valid n_clean=1 strict-L0 row was kept
    assert leak_b["zero_leakage_l2_l3"] == []
    assert len(leak_b["zero_leakage_strict_l0"]) == 1
    assert leak_b["zero_leakage_strict_l0"][0]["solver_name"] == "pesto"
    assert leak_b["zero_leakage_strict_l0"][0]["n_clean"] == 1


def test_subset_scoping_and_unregistered_leader_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Scope _has_matching_subset_reports to allowed registered solvers & ignore ghost leaders."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    sub3 = t1_ids[:3]

    # (a) Ablation, sanity, or unregistered reports in subsets/ MUST NOT shadow canonical full-cohort runs
    for label, rogue_name, use_real in (
        ("ablation", "stt_kirchhoff_detrended", True),
        ("sanity", "random_noise", True),
        ("unregistered", "ghost_unregistered_solver", False),
    ):
        out_dir = tmp_path / f"runs_{label}"
        res_dir = tmp_path / f"res_{label}"
        for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25)):
            p = rb.run_report_path(out_dir, sname, "full")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
                encoding="utf-8",
            )
        if use_real:
            sp = rb.subset_run_report_path(out_dir, rogue_name, "full")
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(
                _make_manifest_aligned_run(rogue_name, sub3, 0.30, manifest_sha256=t1_sha).model_dump_json(),
                encoding="utf-8",
            )
        else:
            base_r = _make_manifest_aligned_run("pykvfinder", sub3, 0.99, manifest_sha256=t1_sha)
            ghost_r = base_r.model_copy(
                update={"solver_metadata": base_r.solver_metadata.model_copy(update={"solver_name": rogue_name})}
            )
            sp = out_dir / "classical" / "runs" / "subsets" / f"{rogue_name}_tier1_full.json"
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(ghost_r.model_dump_json(), encoding="utf-8")

        assert (
            rb._has_matching_subset_reports(
                out_dir,
                "classical",
                mode="full",
                target_ids=sub3,
                manifest_sha256=t1_sha,
                expected_invariance_passed=True,
            )
            is False
        )
        if label == "ablation":
            assert (
                rb._has_matching_subset_reports(
                    out_dir,
                    "classical",
                    mode="full",
                    target_ids=sub3,
                    manifest_sha256=t1_sha,
                    expected_invariance_passed=True,
                    include_ablations=True,
                )
                is True
            )
        assert rb.detect_classical_leader(out_dir, res_dir, mode="full", target_ids=sub3) == "pykvfinder"
        bundle = rb.run_comparisons_stage(
            ["classical"],
            output_dir=out_dir,
            results_dir=res_dir,
            target_ids=sub3,
            include_ablations=False,
            mode="full",
            verify_invariance=True,
        )
        assert "track_b_vs_fpocket_volume" in bundle["paradigms"]["classical"]
        assert "track_b_vs_classical_leader" in bundle["paradigms"]["classical"]

    # (b) Unregistered ghost_canon_solver in canonical runs/ is ignored cleanly (no KeyError crash)
    out_g, res_g = tmp_path / "runs_ghost", tmp_path / "res_ghost"
    p_fpv = rb.run_report_path(out_g, "fpocket_volume", "full")
    p_fpv.parent.mkdir(parents=True, exist_ok=True)
    p_fpv.write_text(
        _make_manifest_aligned_run("fpocket_volume", t1_ids, 0.12, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )
    base_g = _make_manifest_aligned_run("pykvfinder", t1_ids, 0.99, manifest_sha256=t1_sha)
    ghost_canon = base_g.model_copy(
        update={"solver_metadata": base_g.solver_metadata.model_copy(update={"solver_name": "ghost_canon_solver"})}
    )
    (out_g / "classical" / "runs" / "ghost_canon_solver_tier1_full.json").write_text(
        ghost_canon.model_dump_json(), encoding="utf-8"
    )
    assert rb.detect_classical_leader(out_g, res_g, mode="full") == "fpocket_volume"
    b_g = rb.run_comparisons_stage(
        ["classical"], output_dir=out_g, results_dir=res_g, mode="full", verify_invariance=True
    )
    assert b_g["classical_leader"] == "fpocket_volume"

    # (c) Unrelated ablation subset report does NOT drop random_noise R1 baseline in R1->R3 ablation
    out_r3 = tmp_path / "runs_r3_scope"
    sub1 = t1_ids[:1]
    p_rn = rb.run_report_path(out_r3, "random_noise", "full")
    p_rn.parent.mkdir(parents=True, exist_ok=True)
    p_rn.write_text(
        _make_manifest_aligned_run("random_noise", t1_ids, 0.15, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )
    sp_abl = rb.subset_run_report_path(out_r3, "stt_kirchhoff_detrended", "full")
    sp_abl.parent.mkdir(parents=True, exist_ok=True)
    sp_abl.write_text(
        _make_manifest_aligned_run("stt_kirchhoff_detrended", sub1, 0.20, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )
    _patch_ablation_pipeline(monkeypatch, pr_auc_fn=0.10, auroc=0.50, max_ji_top5=0.10)
    r3_out = rb.run_r1_to_r3_ablations(["random_noise"], output_dir=out_r3, target_ids=sub1, mode="full")
    row_rn = r3_out["classical"]["solvers"][0]
    assert row_rn["r1_mean_pr_auc"] == pytest.approx(0.15)
    assert row_rn["delta_pr_auc"] == pytest.approx(-0.05)


def test_comparisons_bundle_invariance_verified_provenance(tmp_path: Path) -> None:
    """comparisons_bundle.json stamps invariance_verified and blocks inv=True/False silent merges."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]

    # Unit checks on _bundle_provenance_matches
    assert (
        rb._bundle_provenance_matches({"invariance_verified": True}, harness_version=None, invariance_verified=True)
        is True
    )
    assert (
        rb._bundle_provenance_matches({"invariance_verified": True}, harness_version=None, invariance_verified=False)
        is False
    )
    assert (
        rb._bundle_provenance_matches({"invariance_verified": None}, harness_version=None, invariance_verified=True)
        is False
    )
    assert rb._bundle_provenance_matches({}, harness_version=None, invariance_verified=False) is False
    assert (
        rb._bundle_provenance_matches({"invariance_verified": 1}, harness_version=None, invariance_verified=True)
        is False
    )

    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25), ("pesto", 0.30)):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )
    # (a) Same invariance parity (True + True) merges cleanly
    b1 = rb.run_comparisons_stage(
        ["classical"], output_dir=out_dir, results_dir=res_dir, mode="full", verify_invariance=True
    )
    assert b1["invariance_verified"] is True
    b1_merged = rb.run_comparisons_stage(
        ["deep_learning"], output_dir=out_dir, results_dir=res_dir, mode="full", verify_invariance=True
    )
    assert b1_merged["invariance_verified"] is True
    assert set(b1_merged["paradigms"].keys()) == {"classical", "deep_learning"}

    # (b) Opposite invariance parity (False) MUST NOT merge with existing inv=True paradigms
    pq = rb.run_report_path(out_dir, "ctqw_rin_mohtashim", "full")
    pq.parent.mkdir(parents=True, exist_ok=True)
    q_rep = _make_manifest_aligned_run("ctqw_rin_mohtashim", t1_ids, 0.20, manifest_sha256=t1_sha).model_copy(
        update={"invariance_check": None}
    )
    pq.write_text(q_rep.model_dump_json(), encoding="utf-8")
    b2 = rb.run_comparisons_stage(
        ["quantum"], output_dir=out_dir, results_dir=res_dir, mode="full", verify_invariance=False
    )
    assert b2["invariance_verified"] is False
    assert list(b2["paradigms"].keys()) == ["quantum"]
    assert "classical" not in b2["paradigms"]
    assert "deep_learning" not in b2["paradigms"]


def test_distill_validates_embedded_comparison_identity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Distill validates PairwiseComparisonResult baseline_name/candidate_name across ZL, reports, and champions."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]

    out_dir, res_dir = tmp_path / "runs", tmp_path / "res"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25), ("ghecom", 0.15), ("pesto", 0.30)):
        p = rb.run_report_path(out_dir, sname, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )

    rep_10 = rb.compare_runs(
        baseline_path=rb.run_report_path(out_dir, "pykvfinder", "full"),
        candidate_paths=[rb.run_report_path(out_dir, "ghecom", "full")],
        target_ids=t1_ids[:10],
        seed=42,
    )
    rep_27 = rb.compare_runs(
        baseline_path=rb.run_report_path(out_dir, "pykvfinder", "full"),
        candidate_paths=[rb.run_report_path(out_dir, "ghecom", "full")],
        seed=42,
    )
    rep_fpv_pykv = rb.compare_runs(
        baseline_path=rb.run_report_path(out_dir, "fpocket_volume", "full"),
        candidate_paths=[rb.run_report_path(out_dir, "pykvfinder", "full")],
        seed=42,
    )

    bp = rb.comparisons_bundle_path(out_dir, mode="full")
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "paradigms": {
                    "deep_learning": {
                        "classical_leader": "pykvfinder",
                        "vs_fpocket_volume_full": rep_27.model_dump(mode="json"),
                        "zero_leakage_l2_l3": [
                            {
                                "solver_name": "pesto",
                                "uses_external_ml": True,
                                "n_clean": 10,
                                "vs_fpocket_volume": rep_10.comparisons[0].model_dump(mode="json"),
                                "vs_classical_leader": None,
                                "vs_p2rank": None,
                            }
                        ],
                        "zero_leakage_strict_l0": [],
                    }
                },
                "cross_paradigm_champions": {
                    "champions": {"classical": "pykvfinder", "deep_learning": "pesto"},
                    "family_size_m": 1,
                    "global_holm_family_size": rb.global_holm_family_size(),
                    "pairs": [
                        {
                            "pair_id": "deep_learning_vs_classical",
                            "baseline_paradigm": "classical",
                            "baseline_solver": "pykvfinder",
                            "candidate_paradigm": "deep_learning",
                            "candidate_solver": "pesto",
                            "comparison": rep_fpv_pykv.comparisons[0].model_dump(mode="json"),
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    capsys.readouterr()
    written = rb.distill_compact_results(["deep_learning"], output_dir=out_dir, results_dir=res_dir, mode="full")
    stderr_out = capsys.readouterr().err
    assert "deep_learning_tier1_comparisons.json" not in written
    assert "deep_learning_tier1_leakage_comparisons.json" not in written
    assert "cross_paradigm_tier1_champions.json" not in written
    assert "[WARN:distill]" in stderr_out
    assert "baseline" in stderr_out


def test_cli_rejects_invalid_numeric_args_and_forbids_nan_json(tmp_path: Path) -> None:
    """main() exits 2 upfront on non-finite/non-positive numeric flags and JSON dumps forbid NaN."""
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "res"

    bad_invocations = [
        ["--beta", "nan", "--paradigm", "quantum", "--stages", "compare"],
        ["--beta", "inf", "--paradigm", "quantum", "--stages", "distill"],
        ["--beta=-inf", "--paradigm", "quantum", "--stages", "distill"],
        ["--beta", "-1.0", "--paradigm", "quantum", "--stages", "distill"],
        ["--beta", "0.0", "--paradigm", "quantum", "--stages", "distill"],
        ["--n-spatial-permutations", "0", "--paradigm", "quantum", "--stages", "distill"],
        ["--n-spatial-permutations", "1", "--paradigm", "quantum", "--stages", "distill"],
        ["--n-spatial-permutations", "-5", "--paradigm", "quantum", "--stages", "distill"],
        ["--timeout-sec", "0", "--paradigm", "quantum", "--stages", "distill"],
        ["--timeout-sec", "-1", "--paradigm", "quantum", "--stages", "distill"],
        ["--timeout-sec", "nan", "--paradigm", "quantum", "--stages", "distill"],
        ["--stall-timeout-sec", "0", "--paradigm", "quantum", "--stages", "distill"],
        ["--stall-timeout-sec", "inf", "--paradigm", "quantum", "--stages", "distill"],
    ]
    for argv in bad_invocations:
        rc = rb.main([*argv, "--output-dir", str(out_dir), "--results-dir", str(res_dir)])
        assert rc == 2, f"Expected exit 2 for {argv}, got {rc}"

    assert not rb.comparisons_bundle_path(out_dir, mode="full").exists()

    with pytest.raises(ValueError):
        rb._write_compact_json(tmp_path / "nan.json", {"beta": float("nan")})
    with pytest.raises(ValueError):
        rb._write_compact_json(tmp_path / "inf.json", {"beta": float("inf")})


def test_distill_enforces_verify_invariance_and_rejects_failed_invariance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """distill_compact_results enforces verify_invariance and always rejects passed=False reports."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    kin_manifest, kin_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    kin_ids = [e.target_id for e in kin_manifest.entries]

    out_dir = tmp_path / "runs"
    res_verified = tmp_path / "res_verified"
    res_unverified = tmp_path / "res_unverified"
    res_default = tmp_path / "res_default"

    specs = [
        ("pykvfinder", {"passed": True, "max_abs_score_drift": 0.0}),
        ("fpocket_volume", {"passed": False, "max_abs_score_drift": 9.99}),
        ("autosite", None),
    ]
    for sname, inv in specs:
        base_t1 = _make_manifest_aligned_run(sname, t1_ids, 0.15, manifest_sha256=t1_sha).model_copy(
            update={"invariance_check": inv}
        )
        p_t1 = rb.run_report_path(out_dir, sname, "full")
        p_t1.parent.mkdir(parents=True, exist_ok=True)
        p_t1.write_text(base_t1.model_dump_json(indent=2), encoding="utf-8")

        base_kin = _make_manifest_aligned_run(
            sname, kin_ids, 0.15, tier=rb.AUX_KINASE_TIER, manifest_sha256=kin_sha
        ).model_copy(update={"invariance_check": inv})
        p_kin = rb.kinase_report_path(out_dir, sname, "full")
        p_kin.parent.mkdir(parents=True, exist_ok=True)
        p_kin.write_text(base_kin.model_dump_json(indent=2), encoding="utf-8")

    # Build a valid unverified comparison report (invariance_check=None pair) wrapped in an unverified bundle
    tmp_fpv_unv = tmp_path / "fpv_unv.json"
    tmp_fpv_unv.write_text(
        _make_manifest_aligned_run("fpocket_volume", t1_ids, 0.12, manifest_sha256=t1_sha)
        .model_copy(update={"invariance_check": None})
        .model_dump_json(indent=2),
        encoding="utf-8",
    )
    rep_cmp = rb.compare_runs(
        baseline_path=tmp_fpv_unv,
        candidate_paths=[rb.run_report_path(out_dir, "autosite", "full")],
        seed=42,
    )
    bp = rb.comparisons_bundle_path(out_dir, mode="full", is_subset=False)
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "invariance_verified": False,
                "classical_leader": "pykvfinder",
                "paradigms": {
                    "classical": {
                        "classical_leader": "pykvfinder",
                        "track_b_vs_fpocket_volume": rep_cmp.model_dump(mode="json"),
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # (a) CLI --verify-invariance --stages distill keeps ONLY passed=True and skips invariance_verified=False bundle
    capsys.readouterr()
    rc_ver = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--verify-invariance",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_verified),
        ]
    )
    assert rc_ver == 0
    sum_ver = json.loads((res_verified / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    kin_ver = json.loads((res_verified / "classical_aux_kinase_summary.json").read_text(encoding="utf-8"))
    assert list(sum_ver["solvers"].keys()) == ["pykvfinder"]
    assert sum_ver["solvers"]["pykvfinder"]["invariance_passed"] is True
    assert list(kin_ver["solvers"].keys()) == ["pykvfinder"]
    assert not (res_verified / "classical_tier1_comparisons.json").exists()

    # (b) CLI --no-verify-invariance --stages distill keeps ONLY invariance_check=None + invariance_verified=False bundle
    rc_unv = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--no-verify-invariance",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_unverified),
        ]
    )
    assert rc_unv == 0
    sum_unv = json.loads((res_unverified / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert list(sum_unv["solvers"].keys()) == ["autosite"]
    assert "invariance_passed" not in sum_unv["solvers"]["autosite"]
    assert DistilledSolverSummary.model_validate(sum_unv["solvers"]["autosite"]).invariance_passed is None
    assert (res_unverified / "classical_tier1_comparisons.json").exists()

    # (c) Direct distill_compact_results(verify_invariance=None) STILL rejects failed passed=False reports
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_default, mode="full")
    sum_def = json.loads((res_default / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert "fpocket_volume" not in sum_def["solvers"]
    assert set(sum_def["solvers"].keys()) == {"pykvfinder", "autosite"}


def test_detect_classical_leader_ignores_seeded_subset_reports(tmp_path: Path) -> None:
    """Seeded Track B classical subset reports MUST NOT shadow canonical unseeded leaders."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    sub_ids = t1_ids[:3]

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.22)):
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )

    assert (
        rb.detect_classical_leader(out_dir, res_dir, mode="full", target_ids=sub_ids, expected_invariance_passed=True)
        == "pykvfinder"
    )

    # Drop valid subset reports for all 4 seeded Track B classical solvers
    for seeded_name in ("ohm", "sbsmma", "enm_prs_anm", "bond_to_bond_bagpype"):
        sp = rb.subset_run_report_path(out_dir, seeded_name, "full")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(
            _make_manifest_aligned_run(seeded_name, sub_ids, 0.45, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )

    assert (
        rb.detect_classical_leader(out_dir, res_dir, mode="full", target_ids=sub_ids, expected_invariance_passed=True)
        == "pykvfinder"
    )


def test_distill_validates_classical_leader_champions_and_rejects_nan_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Distill rejects seeded/invalid classical_leader, invalid champion pairs/maps, and NaN JSON."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    n_t1 = len(t1_ids)

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    for sname, pr in (
        ("fpocket_volume", 0.12),
        ("pykvfinder", 0.22),
        ("ohm", 0.35),
        ("stt_kirchhoff", 0.30),
        ("grasp", 0.25),
        ("pesto", 0.28),
        ("allopred", 0.32),
    ):
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
            encoding="utf-8",
        )

    def _cmp_rep(base: str, cand: str) -> dict[str, Any]:
        return rb.compare_runs(
            baseline_path=rb.run_report_path(out_dir, base, "full"),
            candidate_paths=[rb.run_report_path(out_dir, cand, "full")],
            seed=42,
        ).model_dump(mode="json")

    bp = rb.comparisons_bundle_path(out_dir, mode="full", is_subset=False)
    bp.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
        "n_targets": n_t1,
        "invariance_verified": True,
        "classical_leader": "ohm",
        "paradigms": {
            "classical": {
                "classical_leader": "ohm",
                "track_b_vs_classical_leader": _cmp_rep("ohm", "pykvfinder"),
            },
            "deep_learning": {
                "classical_leader": "pesto",
                "vs_fpocket_volume_full": _cmp_rep("fpocket_volume", "grasp"),
                "vs_classical_leader_full": _cmp_rep("pesto", "grasp"),
                "zero_leakage_l2_l3": [],
                "zero_leakage_strict_l0": [],
            },
        },
        "cross_paradigm_champions": {
            "champions": {
                "classical": "stt_kirchhoff",
                "hybrid": "allopred",
                "bogus_paradigm": 12345,
            },
            "family_size_m": 999,
            "global_holm_family_size": 10,
            "pairs": [
                {
                    "pair_id": "hybrid_vs_classical_seeded",
                    "baseline_paradigm": "classical",
                    "baseline_solver": "stt_kirchhoff",
                    "candidate_paradigm": "hybrid",
                    "candidate_solver": "allopred",
                    "comparison": _cmp_rep("stt_kirchhoff", "allopred")["comparisons"][0],
                },
                {
                    "pair_id": "same_paradigm_classical",
                    "baseline_paradigm": "classical",
                    "baseline_solver": "pykvfinder",
                    "candidate_paradigm": "classical",
                    "candidate_solver": "fpocket_volume",
                    "comparison": _cmp_rep("pykvfinder", "fpocket_volume")["comparisons"][0],
                },
            ],
        },
    }
    bp.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    capsys.readouterr()
    written = rb.distill_compact_results(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
        verify_invariance=True,
    )
    err = capsys.readouterr().err
    assert "[WARN:distill]" in err
    assert "classical_tier1_comparisons.json" not in written
    assert "cross_paradigm_tier1_champions.json" not in written

    dl_cmp = json.loads((res_dir / "deep_learning_tier1_comparisons.json").read_text(encoding="utf-8"))
    dl_leak = json.loads((res_dir / "deep_learning_tier1_leakage_comparisons.json").read_text(encoding="utf-8"))
    assert "classical_leader" not in dl_cmp
    assert DistilledParadigmComparisonsReport.model_validate(dl_cmp).classical_leader is None
    assert "classical_leader" not in dl_leak
    assert DistilledLeakageComparisonReport.model_validate(dl_leak).classical_leader is None
    assert "vs_classical_leader_full" not in dl_cmp["families"]

    # Valid distinct-paradigm unseeded pair with bogus key in champions strips bogus key cleanly
    res_valid = tmp_path / "results_valid"
    bundle["cross_paradigm_champions"] = {
        "champions": {"classical": "pykvfinder", "deep_learning": "pesto", "bogus_paradigm": 12345},
        "family_size_m": "not_an_int",
        "global_holm_family_size": True,
        "pairs": [
            {
                "pair_id": "deep_learning_vs_classical",
                "baseline_paradigm": "classical",
                "baseline_solver": "pykvfinder",
                "candidate_paradigm": "deep_learning",
                "candidate_solver": "pesto",
                "comparison": _cmp_rep("pykvfinder", "pesto")["comparisons"][0],
            }
        ],
    }
    bp.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    w_valid = rb.distill_compact_results(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_valid,
        mode="full",
        verify_invariance=True,
    )
    assert "cross_paradigm_tier1_champions.json" in w_valid
    champs_out = json.loads((res_valid / "cross_paradigm_tier1_champions.json").read_text(encoding="utf-8"))
    DistilledCrossParadigmChampions.model_validate(champs_out)
    assert champs_out["n_targets"] == n_t1
    assert champs_out["champions"] == {"classical": "pykvfinder", "deep_learning": "pesto"}
    assert champs_out["family_size_m"] == 1
    assert champs_out["global_holm_family_size"] == rb.global_holm_family_size()

    # Non-standard NaN in comparisons_bundle.json logs [WARN:distill] and skips cleanly instead of crashing
    res_nan = tmp_path / "results_nan"
    bp.write_text(
        json.dumps(bundle, indent=2).replace('"not_an_int"', "NaN"),
        encoding="utf-8",
    )
    capsys.readouterr()
    w_nan = rb.distill_compact_results(
        ["classical", "deep_learning"],
        output_dir=out_dir,
        results_dir=res_nan,
        mode="full",
        verify_invariance=True,
    )
    err_nan = capsys.readouterr().err
    assert "[WARN:distill]" in err_nan
    assert "NaN" in err_nan
    assert "cross_paradigm_tier1_champions.json" not in w_nan
    assert "deep_learning_tier1_comparisons.json" not in w_nan


def test_cli_rejects_negative_and_bool_seed(tmp_path: Path) -> None:
    """validate_cli_numeric_args and main() enforce integer --seed >= 0."""
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "res"

    with pytest.raises(ValueError, match="--seed"):
        rb.validate_cli_numeric_args(
            seed=-1, beta=0.5, timeout_sec=60.0, stall_timeout_sec=30.0, n_spatial_permutations=50
        )
    with pytest.raises(ValueError, match="--seed"):
        rb.validate_cli_numeric_args(
            seed=True,
            beta=0.5,
            timeout_sec=60.0,
            stall_timeout_sec=30.0,
            n_spatial_permutations=50,  # type: ignore[arg-type]
        )
    # seed=0 is valid
    rb.validate_cli_numeric_args(seed=0, beta=0.5, timeout_sec=60.0, stall_timeout_sec=30.0, n_spatial_permutations=50)

    rc_neg = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--seed",
            "-1",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_neg == 2
    rc_zero = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--seed",
            "0",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_zero == 0


def test_strict_rfc8259_json_rejects_nonfinite_and_duplicate_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All report/specificity/aggregate JSON loaders reject NaN/Infinity and duplicate keys."""
    rb_src = (rb.REPO_ROOT / "scripts" / "run_benchmarks.py").read_text(encoding="utf-8")
    assert ".model_validate_json(" not in rb_src

    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    clean_rep = _make_manifest_aligned_run("fpocket_volume", t1_ids, 0.20, manifest_sha256=t1_sha)
    raw_json = clean_rep.model_dump_json(indent=2)
    p_rep = rb.run_report_path(out_dir, "fpocket_volume", "full")
    p_rep.parent.mkdir(parents=True, exist_ok=True)

    # (a) NaN / Infinity inside untyped dict fields rejected by _load_verified_run_report & distill
    nan_payloads = [
        raw_json.replace('"max_abs_score_drift": 0.0', '"max_abs_score_drift": NaN', 1),
        raw_json.replace('"mean_pr_auc": 0.2', '"mean_pr_auc": NaN', 1),
        raw_json.replace('"mean_auroc": 0.65', '"mean_auroc": Infinity', 1),
        raw_json.replace('"seed": 42,', '"seed": 99,\n  "seed": 42,', 1),
    ]
    for idx, bad_txt in enumerate(nan_payloads):
        p_rep.write_text(bad_txt, encoding="utf-8")
        assert (
            rb._load_verified_run_report(
                p_rep,
                expected_tier=rb.LOCKED_TIER,
                expected_eval_mode="full",
                expected_seed=42,
                expected_beta=0.5,
                expected_manifest_sha256=t1_sha,
                expected_solver_name="fpocket_volume",
                expected_target_ids=t1_ids,
                expected_invariance_passed=True,
            )
            is None
        ), f"Payload #{idx} should have been rejected"

    # (b) In-memory NaN inside aggregate_summary / invariance_check rejected by _is_complete_run_report
    bad_agg_rep = clean_rep.model_copy(update={"aggregate_summary": {"overall": {"mean_pr_auc": float("nan")}}})
    assert not rb._is_complete_run_report(
        bad_agg_rep,
        tier=rb.LOCKED_TIER,
        mode="full",
        expected_n=len(t1_ids),
        seed=42,
        beta=0.5,
        verify_invariance=True,
        expected_target_ids=t1_ids,
        expected_manifest_sha256=t1_sha,
        expected_solver_name="fpocket_volume",
    )

    # (c) skip_existing in run_full_evaluations MUST NOT trust NaN or duplicate-key cached reports
    recomputed: list[str] = []
    monkeypatch.setattr(rb, "load_solver", lambda spec, base_dir=None: (object(), "0" * 64))
    monkeypatch.setattr(
        rb,
        "evaluate_solver",
        lambda *a, **k: recomputed.append(k["output_path"].name) or clean_rep,
    )
    p_rep.write_text(nan_payloads[1], encoding="utf-8")
    rb.run_full_evaluations(["fpocket_volume"], output_dir=out_dir, mode="full", skip_existing=True)
    assert recomputed == ["fpocket_volume_tier1_full.json"]
    p_rep.write_text(nan_payloads[3], encoding="utf-8")
    rb.run_full_evaluations(["fpocket_volume"], output_dir=out_dir, mode="full", skip_existing=True)
    assert len(recomputed) == 2

    # (d) NaN inside SpecificityReport.pseudo_seed_diagnostic and duplicate keys rejected in both
    #     run_specificity_stage(skip_existing=True) and distill_compact_results per-solver fallback
    ta_solver = list_solvers("classical", track="A", include_ablations=False)[0]
    ta_rep = _make_manifest_aligned_run(ta_solver, t1_ids, 0.18, manifest_sha256=t1_sha)
    p_ta = rb.run_report_path(out_dir, ta_solver, "full")
    p_ta.write_text(ta_rep.model_dump_json(indent=2), encoding="utf-8")
    p_rep.write_text(raw_json, encoding="utf-8")

    sp_base = _make_specificity_report_with_records(
        ta_solver,
        len(t1_ids),
        len(rn_ids),
        0.55,
        pos_ids=t1_ids,
        neg_ids=rn_ids,
        positive_manifest_sha256=t1_sha,
        negative_manifest_sha256=rn_sha,
    )
    sp_ta = sp_base.model_copy(
        update={
            "status": "not_applicable_seed_required",
            "z_spatial_sep_auroc": None,
            "negative_records": [],
            "pseudo_seed_diagnostic": {
                "protocol_role": "secondary_pseudo_seed_diagnostic",
                "n_negative_total": len(rn_ids),
                "z_spatial_sep_auroc": 0.55,
                "negative_records": [r.model_dump() for r in sp_base.negative_records],
            },
        }
    )
    sp_nan_txt = sp_ta.model_dump_json(indent=2).replace('"z_spatial_sep_auroc": 0.55', '"z_spatial_sep_auroc": NaN')
    sp_path = rb.specificity_report_path(out_dir, ta_solver)
    sp_path.parent.mkdir(parents=True, exist_ok=True)
    sp_path.write_text(sp_nan_txt, encoding="utf-8")

    # In-memory _is_complete_specificity_report also rejects NaN in pseudo_seed_diagnostic
    sp_nan_mem = sp_ta.model_copy(
        update={
            "pseudo_seed_diagnostic": {
                **(sp_ta.pseudo_seed_diagnostic or {}),
                "z_spatial_sep_auroc": float("nan"),
            }
        }
    )
    assert not rb._is_complete_specificity_report(
        sp_nan_mem,
        expected_n_pos=len(t1_ids),
        expected_n_neg=len(rn_ids),
        expected_pos_target_ids=t1_ids,
        expected_neg_target_ids=rn_ids,
        seed=42,
        beta=0.5,
        n_spatial_permutations=50,
        expected_solver_name=ta_solver,
        expected_positive_manifest_sha256=t1_sha,
        expected_negative_manifest_sha256=rn_sha,
    )

    # distill fallback skips the NaN specificity file
    rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, verify_invariance=True)
    sp_panel = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(sp_panel)
    assert sp_panel["solvers"] == []

    # run_specificity_stage(skip_existing=True) recomputes when cached file has NaN or duplicate keys
    spec_recomputed: list[str] = []
    monkeypatch.setattr(
        rb,
        "evaluate_specificity",
        lambda *a, **k: spec_recomputed.append(k["output_path"].name) or sp_ta,
    )
    rb.run_specificity_stage([ta_solver], output_dir=out_dir, skip_existing=True)
    assert spec_recomputed == [f"{ta_solver}_specificity.json"]

    sp_dup_txt = sp_ta.model_dump_json(indent=2).replace('"seed": 42,', '"seed": 7,\n  "seed": 42,', 1)
    sp_path.write_text(sp_dup_txt, encoding="utf-8")
    rb.run_specificity_stage([ta_solver], output_dir=out_dir, skip_existing=True)
    assert len(spec_recomputed) == 2

    # (e) Aggregate JSON loader and _merge_paradigm_rows also reject duplicate keys
    dup_agg = tmp_path / "dup_agg.json"
    dup_agg.write_text('{"solvers": [], "solvers": [{"solver_name": "pykvfinder"}]}', encoding="utf-8")
    assert rb._load_verified_aggregate(dup_agg) is None
    merged_rows, should_w = rb._merge_paradigm_rows(
        dup_agg, [{"solver_name": "fpocket_volume"}], "classical", is_subset=False
    )
    assert should_w is True
    assert [r["solver_name"] for r in merged_rows] == ["fpocket_volume"]


def test_distill_cross_paradigm_champions_strict_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Enforce non-empty covering champions map, pair/paradigm dedup, and family_size_m >= n_comp_valid."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir = tmp_path / "runs"

    for sn, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25), ("ctqw_rin_mohtashim", 0.10), ("grasp", 0.28)):
        p = rb.run_report_path(out_dir, sn, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sn, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(indent=2),
            encoding="utf-8",
        )

    def _pair_cmp(base: str, cand: str) -> dict[str, Any]:
        return (
            rb.compare_runs(
                baseline_path=rb.run_report_path(out_dir, base, "full"),
                candidate_paths=[rb.run_report_path(out_dir, cand, "full")],
                seed=42,
            )
            .comparisons[0]
            .model_dump(mode="json")
        )

    bp = rb.comparisons_bundle_path(out_dir, mode="full", is_subset=False)
    bp.parent.mkdir(parents=True, exist_ok=True)

    def _write_bundle(champs_block: dict[str, Any]) -> None:
        bp.write_text(
            json.dumps(
                {
                    **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                    "n_targets": len(t1_ids),
                    "invariance_verified": True,
                    "classical_leader": "pykvfinder",
                    "paradigms": {},
                    "cross_paradigm_champions": champs_block,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # (a) Empty champions dict + family_size_m=0 + duplicate contradictory pair_id -> rejected completely
    _write_bundle(
        {
            "champions": {},
            "family_size_m": 0,
            "global_holm_family_size": rb.global_holm_family_size(),
            "pairs": [
                {
                    "pair_id": "quantum_vs_classical",
                    "baseline_paradigm": "classical",
                    "baseline_solver": "fpocket_volume",
                    "candidate_paradigm": "quantum",
                    "candidate_solver": "ctqw_rin_mohtashim",
                    "comparison": _pair_cmp("fpocket_volume", "ctqw_rin_mohtashim"),
                },
                {
                    "pair_id": "quantum_vs_classical",
                    "baseline_paradigm": "classical",
                    "baseline_solver": "pykvfinder",
                    "candidate_paradigm": "quantum",
                    "candidate_solver": "ctqw_rin_mohtashim",
                    "comparison": _pair_cmp("pykvfinder", "ctqw_rin_mohtashim"),
                },
            ],
        }
    )
    res_a = tmp_path / "res_a"
    capsys.readouterr()
    w_a = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_a, verify_invariance=True)
    assert "cross_paradigm_tier1_champions.json" not in w_a
    assert "[WARN:distill]" in capsys.readouterr().err

    # (b) Partial champions map rejects pairs referencing missing paradigm; duplicate pair_id AND
    #     reversed unordered paradigm pair are deduplicated; family_size_m=0 (< n_comp_valid=1) falls back to 1
    _write_bundle(
        {
            "champions": {"classical": "pykvfinder", "quantum": "ctqw_rin_mohtashim"},
            "family_size_m": 0,
            "global_holm_family_size": rb.global_holm_family_size(),
            "pairs": [
                {
                    "pair_id": "quantum_vs_classical",
                    "baseline_paradigm": "classical",
                    "baseline_solver": "pykvfinder",
                    "candidate_paradigm": "quantum",
                    "candidate_solver": "ctqw_rin_mohtashim",
                    "comparison": _pair_cmp("pykvfinder", "ctqw_rin_mohtashim"),
                },
                {
                    "pair_id": "quantum_vs_classical",
                    "baseline_paradigm": "classical",
                    "baseline_solver": "pykvfinder",
                    "candidate_paradigm": "quantum",
                    "candidate_solver": "ctqw_rin_mohtashim",
                    "comparison": _pair_cmp("pykvfinder", "ctqw_rin_mohtashim"),
                },
                {
                    "pair_id": "classical_vs_quantum_reversed",
                    "baseline_paradigm": "quantum",
                    "baseline_solver": "ctqw_rin_mohtashim",
                    "candidate_paradigm": "classical",
                    "candidate_solver": "pykvfinder",
                    "comparison": _pair_cmp("ctqw_rin_mohtashim", "pykvfinder"),
                },
                {
                    "pair_id": "dl_vs_classical_missing_champ",
                    "baseline_paradigm": "classical",
                    "baseline_solver": "pykvfinder",
                    "candidate_paradigm": "deep_learning",
                    "candidate_solver": "grasp",
                    "comparison": _pair_cmp("pykvfinder", "grasp"),
                },
            ],
        }
    )
    res_b = tmp_path / "res_b"
    capsys.readouterr()
    w_b = rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_b, verify_invariance=True)
    assert "cross_paradigm_tier1_champions.json" in w_b
    champs_b = json.loads((res_b / "cross_paradigm_tier1_champions.json").read_text(encoding="utf-8"))
    DistilledCrossParadigmChampions.model_validate(champs_b)
    assert [p["pair_id"] for p in champs_b["pairs"]] == ["quantum_vs_classical"]
    assert champs_b["family_size_m"] == 1
    assert champs_b["n_targets"] == len(t1_ids)
    assert champs_b["champions"] == {"classical": "pykvfinder", "quantum": "ctqw_rin_mohtashim"}


def test_invariance_gating_on_ablations_distillation_and_r1_baseline_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate *_tier1_ablations.json & *_aux_rigid_specificity.json on verified R1 reports and thread verify_invariance."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"

    # (a) fpocket_volume passed invariance; pykvfinder failed invariance; autosite unverified (None);
    #     ohm_detrended (ablation companion) failed invariance
    rep_specs = [
        ("fpocket_volume", {"passed": True, "max_abs_score_drift": 0.0}),
        ("pykvfinder", {"passed": False, "max_abs_score_drift": 0.5}),
        ("autosite", None),
        ("ohm_detrended", {"passed": False, "max_abs_score_drift": 0.4}),
    ]
    for sname, inv in rep_specs:
        p_r1 = rb.run_report_path(out_dir, sname, "full")
        p_r1.parent.mkdir(parents=True, exist_ok=True)
        rep = _make_manifest_aligned_run(sname, t1_ids, 0.15, manifest_sha256=t1_sha).model_copy(
            update={"invariance_check": inv}
        )
        p_r1.write_text(rep.model_dump_json(indent=2), encoding="utf-8")

    for kind in ("r1_to_r2", "r1_to_r3"):
        p_abl = rb.ablation_report_path(out_dir, "classical", kind)
        p_abl.parent.mkdir(parents=True, exist_ok=True)
        p_abl.write_text(
            json.dumps(
                {
                    **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                    "n_targets": len(t1_ids),
                    "solvers": [
                        {"solver_name": s, "n_targets_total": len(t1_ids), "r3_mean_pr_auc": 0.1} for s, _ in rep_specs
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    p_sp = rb.specificity_summary_path(out_dir, "classical")
    p_sp.parent.mkdir(parents=True, exist_ok=True)
    p_sp.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=rn_sha, tier=rb.RIGID_NEG_TIER, eval_mode="full"),
                "positive_manifest_sha256": t1_sha,
                "n_spatial_permutations": rb.DEFAULT_N_SPATIAL_PERMUTATIONS,
                "solvers": [
                    {
                        "solver_name": s,
                        "status": "ok",
                        "n_positive_total": len(t1_ids),
                        "n_negative_total": len(rn_ids),
                    }
                    for s, _ in rep_specs
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        include_ablations=True,
        verify_invariance=True,
    )
    sum_json = json.loads((res_dir / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    abl_json = json.loads((res_dir / "classical_tier1_ablations.json").read_text(encoding="utf-8"))
    sp_json = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(sp_json)
    assert list(sum_json["solvers"].keys()) == ["fpocket_volume"]
    assert [r["solver_name"] for r in abl_json["r1_to_r2_ablation"]] == ["fpocket_volume"]
    assert [r["solver_name"] for r in abl_json["r1_to_r3_ablation"]] == ["fpocket_volume"]
    assert "aux_rigid_negatives_calibration" not in abl_json
    assert "ablation_solvers" not in abl_json
    assert [r["solver_name"] for r in sp_json["solvers"]] == ["fpocket_volume"]
    assert "ablation_solvers" not in sp_json

    # (b) verify_invariance threaded through run_r1_to_r2_ablations, run_r1_to_r3_ablations, and CLI main()
    sub_tid = [t1_ids[0]]
    _patch_ablation_pipeline(monkeypatch, pr_auc_fn=0.11, auroc=0.55, max_ji_top5=0.1)

    # autosite has invariance_check=None -> verify_invariance=True refuses to use it as R1 baseline
    r3_strict = rb.run_r1_to_r3_ablations(
        ["autosite"], output_dir=out_dir, target_ids=sub_tid, mode="full", verify_invariance=True
    )
    assert r3_strict["classical"]["solvers"][0]["r1_mean_pr_auc"] is None

    # verify_invariance=False allows unverified autosite R1 baseline
    r3_loose = rb.run_r1_to_r3_ablations(
        ["autosite"], output_dir=out_dir, target_ids=sub_tid, mode="full", verify_invariance=False
    )
    assert r3_loose["classical"]["solvers"][0]["r1_mean_pr_auc"] == pytest.approx(0.15)

    # Verified fpocket_volume IS used when verify_invariance=True
    r2_strict = rb.run_r1_to_r2_ablations(
        ["fpocket_volume"], output_dir=out_dir, target_ids=sub_tid, mode="full", verify_invariance=True
    )
    assert r2_strict["classical"]["solvers"][0]["r1_mean_pr_auc"] == pytest.approx(0.15)

    # CLI dispatch passes args.verify_invariance to both run_r1_to_r2_ablations and run_r1_to_r3_ablations
    seen_flags: dict[str, bool] = {}
    monkeypatch.setattr(
        rb, "run_r1_to_r2_ablations", lambda *a, **k: seen_flags.setdefault("r2", k["verify_invariance"]) and {}
    )
    monkeypatch.setattr(
        rb, "run_r1_to_r3_ablations", lambda *a, **k: seen_flags.setdefault("r3", k["verify_invariance"]) and {}
    )
    rc_on = rb.main(
        [
            "--solvers",
            "fpocket_volume",
            "--stages",
            "ablations",
            "--verify-invariance",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_on == 0
    assert seen_flags == {"r2": True, "r3": True}

    seen_flags.clear()
    rc_off = rb.main(
        [
            "--solvers",
            "fpocket_volume",
            "--stages",
            "ablations",
            "--no-verify-invariance",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_off == 0
    assert seen_flags == {"r2": False, "r3": False}


def test_secondary_schema_invariants_dedup_bool_and_invariance_parity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Deduplicate candidates & ZL solvers, require bool uses_external_ml, harden _report_invariance_parity."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "res"

    # (a) _report_invariance_parity checks drift finiteness, non-negativity, non-bool, tolerance, and per_target
    base_rep = _make_manifest_aligned_run("fpocket_volume", t1_ids, 0.15, manifest_sha256=t1_sha)
    assert rb._report_invariance_parity(base_rep) is True
    assert rb._report_invariance_parity(base_rep.model_copy(update={"invariance_check": None})) is False

    bad_invs: list[dict[str, Any]] = [
        {"passed": True},  # missing max_abs_score_drift
        {"passed": True, "max_abs_score_drift": None},
        {"passed": True, "max_abs_score_drift": True},
        {"passed": True, "max_abs_score_drift": -1e-9},
        {"passed": True, "max_abs_score_drift": float("nan")},
        {"passed": True, "max_abs_score_drift": 99.0},
        {"passed": True, "max_abs_score_drift": 2e-6, "tolerance": 1e-6},
        {"passed": True, "max_abs_score_drift": 0.0, "per_target": []},
        {"passed": True, "max_abs_score_drift": 0.0, "per_target": [{"target_id": "X", "passed": False}]},
        {
            "passed": True,
            "max_abs_score_drift": 0.0,
            "per_target": [{"target_id": "X", "passed": True, "max_abs_score_drift": 0.1}],
        },
    ]
    for bad_inv in bad_invs:
        assert rb._report_invariance_parity(base_rep.model_copy(update={"invariance_check": bad_inv})) is None

    # Valid explicit tolerance & hardware_two_stage pass
    assert (
        rb._report_invariance_parity(
            base_rep.model_copy(
                update={
                    "invariance_check": {
                        "passed": True,
                        "max_abs_score_drift": 5e-7,
                        "tolerance": 1e-6,
                        "per_target": [{"target_id": t1_ids[0], "passed": True, "max_abs_score_drift": 5e-7}],
                    }
                }
            )
        )
        is True
    )
    assert (
        rb._report_invariance_parity(
            base_rep.model_copy(
                update={
                    "invariance_check": {
                        "passed": True,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": 0.02,
                        "per_target": [{"target_id": t1_ids[0], "passed": True, "max_abs_score_drift": 0.02}],
                    }
                }
            )
        )
        is True
    )

    # (b) Duplicate candidate_name in _safe_compact_report + duplicate solver_name & non-bool uses_external_ml in _compact_zl
    for sn, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.25), ("pesto", 0.30), ("grasp", 0.32)):
        p = rb.run_report_path(out_dir, sn, "full")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _make_manifest_aligned_run(sn, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(indent=2),
            encoding="utf-8",
        )

    rep_cmp_pesto = rb.compare_runs(
        baseline_path=rb.run_report_path(out_dir, "fpocket_volume", "full"),
        candidate_paths=[rb.run_report_path(out_dir, "pesto", "full")],
        seed=42,
    ).model_dump(mode="json")
    rep_cmp_grasp = rb.compare_runs(
        baseline_path=rb.run_report_path(out_dir, "fpocket_volume", "full"),
        candidate_paths=[rb.run_report_path(out_dir, "grasp", "full")],
        seed=42,
    ).model_dump(mode="json")
    rep_cmp_dup = json.loads(json.dumps(rep_cmp_pesto))
    rep_cmp_dup["comparisons"].append(rep_cmp_dup["comparisons"][0])

    bp = rb.comparisons_bundle_path(out_dir, mode="full", is_subset=False)
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(
        json.dumps(
            {
                **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                "n_targets": len(t1_ids),
                "invariance_verified": True,
                "classical_leader": "pykvfinder",
                "paradigms": {
                    "deep_learning": {
                        "classical_leader": "pykvfinder",
                        "vs_fpocket_volume_full": rep_cmp_dup,
                        "vs_classical_leader_full": rb.compare_runs(
                            baseline_path=rb.run_report_path(out_dir, "pykvfinder", "full"),
                            candidate_paths=[rb.run_report_path(out_dir, "grasp", "full")],
                            seed=42,
                        ).model_dump(mode="json"),
                        "zero_leakage_l2_l3": [
                            {
                                "solver_name": "pesto",
                                "uses_external_ml": "NOT_A_BOOL",
                                "n_clean": len(t1_ids),
                                "vs_fpocket_volume": rep_cmp_pesto["comparisons"][0],
                            },
                            {
                                "solver_name": "pesto",
                                "uses_external_ml": True,
                                "n_clean": len(t1_ids),
                                "vs_fpocket_volume": rep_cmp_pesto["comparisons"][0],
                            },
                            {
                                "solver_name": "grasp",
                                "uses_external_ml": True,
                                "n_clean": len(t1_ids),
                                "vs_fpocket_volume": rep_cmp_grasp["comparisons"][0],
                            },
                            {
                                "solver_name": "grasp",
                                "uses_external_ml": False,
                                "n_clean": len(t1_ids),
                                "vs_fpocket_volume": rep_cmp_grasp["comparisons"][0],
                            },
                        ],
                        "zero_leakage_strict_l0": [],
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    capsys.readouterr()
    rb.distill_compact_results(["deep_learning"], output_dir=out_dir, results_dir=res_dir, verify_invariance=True)
    err = capsys.readouterr().err
    assert "duplicate candidate_name" in err
    assert "uses_external_ml must be bool" in err
    assert "duplicate solver_name" in err

    dl_cmp = json.loads((res_dir / "deep_learning_tier1_comparisons.json").read_text(encoding="utf-8"))
    dl_leak = json.loads((res_dir / "deep_learning_tier1_leakage_comparisons.json").read_text(encoding="utf-8"))
    DistilledParadigmComparisonsReport.model_validate(dl_cmp)
    DistilledLeakageComparisonReport.model_validate(dl_leak)
    assert "vs_fpocket_volume_full" not in dl_cmp["families"]
    assert "vs_classical_leader_full" in dl_cmp["families"]
    assert [(r["solver_name"], r["uses_external_ml"]) for r in dl_leak["zero_leakage_l2_l3"]] == [("grasp", True)]


def test_external_submissions_solver_spec_loading_and_routing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Load collaborator submissions/<name>/solver.py:ClassName via --external-solver or --solvers without touching registry."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    sub_dir = tmp_path / "submissions" / "demo_quantum_probe"
    sub_dir.mkdir(parents=True)
    solver_file = sub_dir / "solver.py"
    solver_file.write_text(
        """
from __future__ import annotations

from collections.abc import Sequence

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


class DemoQuantumProbeSolver:
    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="demo_quantum_probe",
            family="quantum_walks",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
            consumes_canonical_graph=True,
            uses_external_ml=False,
            hardware_tier="5A_NISQ",
            quantum_execution_mode="statevector",
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 6,
                "n_1q_gates": 120,
                "n_2q_gates": 60,
                "depth_2q": 24,
                "gate_basis": ["rz", "sx", "x", "cx"],
                "opaque_multi_qubit_unitary": False,
            },
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_residues: Sequence[str],
        *,
        resolution_tier: ResolutionTier = "R1",
        seed: int = 42,
    ) -> SolverOutput:
        return SolverOutput(
            target_id="T",
            residue_keys=list(structure.residue_keys),
            residue_scores=[0.5] * len(structure.residue_keys),
            metadata=self.metadata,
        )
""".lstrip(),
        encoding="utf-8",
    )
    ext_spec = f"{solver_file}:DemoQuantumProbeSolver"
    assert rb.is_external_solver_spec(ext_spec) is True
    assert rb.is_external_solver_spec("pkg.mod:CustomSolver") is True
    assert rb.is_external_solver_spec("pykvfinder") is False

    # (a) Both --solvers <spec> and --external-solver <spec> resolve without mutating allostery.registry
    reg_before = list_solvers(include_sanity=True, include_ablations=True)
    solvers_a, paradigms_a = rb.resolve_solvers_and_paradigms("all", [ext_spec])
    assert solvers_a == ["demo_quantum_probe"]
    assert paradigms_a == ["quantum"]
    assert list_solvers(include_sanity=True, include_ablations=True) == reg_before

    rb.clear_external_solver_cache()
    solvers_b, paradigms_b = rb.resolve_solvers_and_paradigms("all", None, raw_external_solvers=[ext_spec])
    assert solvers_b == ["demo_quantum_probe"]
    assert paradigms_b == ["quantum"]
    assert rb.solver_paradigm_dir("demo_quantum_probe") == "quantum"
    assert rb.solver_spec_string("demo_quantum_probe") == ext_spec

    # (b) Full evaluation, specificity, R1->R3 ablation, and comparison routing use outputs/runs/quantum/...
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    ext_meta = rb._EXTERNAL_SOLVERS["demo_quantum_probe"].metadata

    def _make_ext_run(target_ids: list[str], pr_auc: float) -> EvaluationRunReport:
        base = _make_manifest_aligned_run("ctqw_rin_mohtashim", target_ids, pr_auc, manifest_sha256=t1_sha)
        return base.model_copy(
            update={
                "solver_spec": ext_spec,
                "solver_metadata": ext_meta,
            }
        )

    def _fake_eval(
        solver_obj: Any, *, output_path: Path | None = None, target_ids: list[str] | None = None, **kw: Any
    ) -> EvaluationRunReport:
        rep = _make_ext_run(list(target_ids or t1_ids), 0.31)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json() + "\n", encoding="utf-8")
        return rep

    def _fake_spec(solver_obj: Any, *, output_path: Path | None = None, **kw: Any) -> SpecificityReport:
        rep = _make_specificity_report_with_records(
            "ctqw_rin_mohtashim",
            len(t1_ids),
            len(rn_ids),
            0.66,
            pos_ids=t1_ids,
            neg_ids=rn_ids,
            positive_manifest_sha256=t1_sha,
            negative_manifest_sha256=rn_sha,
        ).model_copy(update={"solver_metadata": ext_meta, "solver_spec": ext_spec})
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json() + "\n", encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_solver", _fake_eval)
    monkeypatch.setattr(rb, "evaluate_specificity", _fake_spec)

    eval_rows = rb.run_full_evaluations([ext_spec], output_dir=out_dir, mode="full")
    assert eval_rows[0]["solver_name"] == "demo_quantum_probe"
    assert eval_rows[0]["taxonomy_group"] == "quantum"
    assert rb.run_report_path(out_dir, "demo_quantum_probe", "full").exists()

    spec_out = rb.run_specificity_stage([ext_spec], output_dir=out_dir)
    assert spec_out["quantum"]["solvers"][0]["solver_name"] == "demo_quantum_probe"
    assert rb.specificity_report_path(out_dir, "demo_quantum_probe").exists()

    _patch_ablation_pipeline(monkeypatch, pr_auc_fn=0.25, auroc=0.60, max_ji_top5=0.12)
    r3_out = rb.run_r1_to_r3_ablations([ext_spec], output_dir=out_dir, target_ids=t1_ids[:2], mode="full")
    assert r3_out["quantum"]["solvers"][0]["solver_name"] == "demo_quantum_probe"
    assert r3_out["quantum"]["solvers"][0]["r1_mean_pr_auc"] == pytest.approx(0.31)

    # Plant classical baseline reports and compare external quantum Track C submission
    for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.19)):
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(), encoding="utf-8"
        )

    cmp_out = rb.run_comparisons_stage(
        ["classical", "quantum"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
        extra_solvers=["demo_quantum_probe"],
    )
    q_cands = [c["candidate_name"] for c in cmp_out["paradigms"]["quantum"]["vs_fpocket_volume_full"]["comparisons"]]
    assert q_cands == ["demo_quantum_probe"]
    assert cmp_out["cross_paradigm_champions"]["champions"]["quantum"] == "demo_quantum_probe"
    assert cmp_out["cross_paradigm_champions"]["track_c_champions"] == {"quantum": "demo_quantum_probe"}

    # (c) CLI rejects empty/malformed --external-solver cleanly with exit code 2
    for bad_spec in (" , ", "not_a_spec_without_colon"):
        capsys.readouterr()
        rc = rb.main(
            [
                "--external-solver",
                bad_spec,
                "--stages",
                "full",
                "--output-dir",
                str(out_dir),
                "--results-dir",
                str(res_dir),
            ]
        )
        assert rc == 2
        assert capsys.readouterr().err


def test_cross_paradigm_champions_supports_track_a_b_c_and_track_c_champions(
    tmp_path: Path,
) -> None:
    """Allow unseeded Track A/B/C solvers as paradigm champions and emit optional track_c_champions."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]

    unseeded_tc_meta = SolverMetadata(
        solver_name="probe_track_c_quantum",
        family="quantum_walks",
        paradigm="quantum",
        taxonomy_group="quantum",
        track="C",
        uses_orthosteric_seed=False,
        uses_custom_graph=False,
        consumes_canonical_graph=True,
        uses_external_ml=False,
        hardware_tier="5A_NISQ",
        quantum_execution_mode="statevector",
        hardware_provenance={
            "platform": "superconducting",
            "n_qubits": 6,
            "n_1q_gates": 120,
            "n_2q_gates": 60,
            "depth_2q": 24,
            "gate_basis": ["rz", "sx", "x", "cx"],
            "opaque_multi_qubit_unitary": False,
        },
    )
    seeded_tc_meta = unseeded_tc_meta.model_copy(
        update={"solver_name": "probe_seeded_track_c_quantum", "uses_orthosteric_seed": True}
    )

    class _UnseededTrackC:
        def __init__(self) -> None:
            self.metadata = unseeded_tc_meta

    class _SeededTrackC:
        def __init__(self) -> None:
            self.metadata = seeded_tc_meta

    register_solver("probe_track_c_quantum", _UnseededTrackC, taxonomy_group="quantum", track="C")
    register_solver("probe_seeded_track_c_quantum", _SeededTrackC, taxonomy_group="quantum", track="C")
    try:
        # Track C quantum solver is NEVER a valid classical_leader
        with pytest.raises(ValueError):
            rb.validate_classical_leader("probe_track_c_quantum")

        out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
        for sname, pr in (
            ("fpocket_volume", 0.12),
            ("pykvfinder", 0.18),
            ("ctqw_rin_mohtashim", 0.14),
            ("probe_track_c_quantum", 0.26),
            ("probe_seeded_track_c_quantum", 0.45),  # Seeded Track C -> MUST be excluded!
            ("pesto", 0.24),
        ):
            rp = rb.run_report_path(out_dir, sname, "full")
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(
                _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
                encoding="utf-8",
            )

        cmp_out = rb.run_comparisons_stage(
            ["classical", "quantum", "deep_learning"],
            output_dir=out_dir,
            results_dir=res_dir,
            mode="full",
        )
        assert cmp_out["classical_leader"] == "pykvfinder"
        assert cmp_out["cross_paradigm_champions"]["champions"] == {
            "classical": "pykvfinder",
            "deep_learning": "pesto",
            "quantum": "probe_track_c_quantum",
        }
        assert cmp_out["cross_paradigm_champions"]["track_c_champions"] == {"quantum": "probe_track_c_quantum"}

        written = rb.distill_compact_results(
            ["classical", "quantum", "deep_learning"],
            output_dir=out_dir,
            results_dir=res_dir,
            mode="full",
        )
        assert "cross_paradigm_tier1_champions.json" in written
        assert "cross_paradigm_champions.json" not in written
        champs = json.loads((res_dir / "cross_paradigm_tier1_champions.json").read_text(encoding="utf-8"))
        champs_model = DistilledCrossParadigmChampions.model_validate(champs)
        assert champs_model.n_targets == len(t1_ids)
        assert champs_model.champions["quantum"] == "probe_track_c_quantum"
        assert champs_model.track_c_champions == {"quantum": "probe_track_c_quantum"}

        # Without Track C reports, track_c_champions is omitted cleanly from compact JSON
        out_no_c, res_no_c = tmp_path / "runs_no_c", tmp_path / "results_no_c"
        for sname, pr in (("fpocket_volume", 0.12), ("pykvfinder", 0.18), ("ctqw_rin_mohtashim", 0.14)):
            rp = rb.run_report_path(out_no_c, sname, "full")
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(
                _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
                encoding="utf-8",
            )
        rb.run_comparisons_stage(["classical", "quantum"], output_dir=out_no_c, results_dir=res_no_c, mode="full")
        rb.distill_compact_results(["classical", "quantum"], output_dir=out_no_c, results_dir=res_no_c, mode="full")
        champs_no_c = json.loads((res_no_c / "cross_paradigm_tier1_champions.json").read_text(encoding="utf-8"))
        assert "track_c_champions" not in champs_no_c
        assert DistilledCrossParadigmChampions.model_validate(champs_no_c).track_c_champions is None
    finally:
        unregister_solver("probe_track_c_quantum")
        unregister_solver("probe_seeded_track_c_quantum")


def test_git_commit_sha_dirty_detection_and_allow_dirty_gating(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_git_commit_sha appends -dirty on uncommitted changes and distill refuses dirty trees without --allow-dirty."""

    # (a) Unit tests against mocked subprocess.run for clean vs dirty trees
    def _mock_git(status_stdout: str) -> Any:
        def _runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            if "rev-parse" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="1234567\n", stderr="")
            if "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=status_stdout, stderr="")
            raise AssertionError(f"Unexpected git command: {cmd}")

        return _runner

    monkeypatch.setattr(rb.subprocess, "run", _mock_git(""))
    assert _REAL_GIT_COMMIT_SHA(repo_root=tmp_path) == "1234567"

    monkeypatch.setattr(rb.subprocess, "run", _mock_git(" M scripts/run_benchmarks.py\n"))
    assert _REAL_GIT_COMMIT_SHA(repo_root=tmp_path) == "1234567-dirty"

    # (b) Real isolated tmp_path git repo: clean -> gitignored stays clean -> tracked edit becomes -dirty
    monkeypatch.undo()
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True, capture_output=True)
    (repo / ".gitignore").write_text("ignored.tmp\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "tracked.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    clean_sha = _REAL_GIT_COMMIT_SHA(repo_root=repo)
    assert not clean_sha.endswith("-dirty")
    assert len(clean_sha) >= 7

    (repo / "ignored.tmp").write_text("scratch\n", encoding="utf-8")
    assert _REAL_GIT_COMMIT_SHA(repo_root=repo) == clean_sha

    (repo / "tracked.txt").write_text("v2\n", encoding="utf-8")
    assert _REAL_GIT_COMMIT_SHA(repo_root=repo) == f"{clean_sha}-dirty"

    # (c) distill_compact_results & CLI --allow-dirty gating
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
    rp = rb.run_report_path(out_dir, "pykvfinder", "full")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.22, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )

    monkeypatch.setattr(rb, "_git_commit_sha", lambda *a, **k: "9876543-dirty")
    with pytest.raises(RuntimeError, match="allow-dirty"):
        rb.distill_compact_results(["classical"], output_dir=out_dir, results_dir=res_dir, allow_dirty=False)
    assert not (res_dir / "classical_tier1_summary.json").exists()

    capsys.readouterr()
    rc_refused = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_refused == 2
    assert "dirty" in capsys.readouterr().err.lower()
    assert not (res_dir / "classical_tier1_summary.json").exists()

    rc_allowed = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--allow-dirty",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert rc_allowed == 0
    dist_sum = json.loads((res_dir / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert dist_sum["git_commit_sha"] == "9876543-dirty"


def test_schema_v4_panel_separation_all_five_paradigms(tmp_path: Path) -> None:
    """End-to-end Schema v4.0.0 panel separation across all 5 paradigms with strict evalpipe model validation."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    kin_manifest, kin_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.AUX_KINASE_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    kin_ids = [e.target_id for e in kin_manifest.entries]

    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
    paradigm_solvers: dict[str, list[tuple[str, float]]] = {
        "classical": [("fpocket_volume", 0.12), ("pykvfinder", 0.20)],
        "traditional_ml": [("p2rank", 0.22)],
        "deep_learning": [("pesto", 0.28)],
        "hybrid": [("deepallo", 0.26)],
        "quantum": [("ctqw_rin_mohtashim", 0.16)],
    }

    for pdir, items in paradigm_solvers.items():
        r2_rows: list[dict[str, Any]] = []
        r3_rows: list[dict[str, Any]] = []
        sp_rows: list[dict[str, Any]] = []
        for sname, pr in items:
            rp = rb.run_report_path(out_dir, sname, "full")
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(
                _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(),
                encoding="utf-8",
            )
            kp = rb.kinase_report_path(out_dir, sname, "full")
            kp.parent.mkdir(parents=True, exist_ok=True)
            kp.write_text(
                _make_manifest_aligned_run(
                    sname, kin_ids, pr + 0.02, tier=rb.AUX_KINASE_TIER, manifest_sha256=kin_sha
                ).model_dump_json(),
                encoding="utf-8",
            )
            r2_rows.append(
                {
                    "solver_name": sname,
                    "n_targets_total": len(t1_ids),
                    "r2_compatibility": "native",
                    "r2_mean_pr_auc": pr - 0.01,
                    "delta_pr_auc": -0.01,
                }
            )
            r3_rows.append(
                {
                    "solver_name": sname,
                    "n_targets_total": len(t1_ids),
                    "r3_compatibility": "native",
                    "r3_mean_pr_auc": pr - 0.02,
                    "delta_pr_auc": -0.02,
                }
            )
            sp_rep = _make_specificity_report_with_records(
                sname,
                len(t1_ids),
                len(rn_ids),
                0.65,
                pos_ids=t1_ids,
                neg_ids=rn_ids,
                positive_manifest_sha256=t1_sha,
                negative_manifest_sha256=rn_sha,
            )
            sp_rows.append(rb._specificity_report_to_summary_row(sname, sp_rep, wall_sec=1.0))

        for kind, rows in (("r1_to_r2", r2_rows), ("r1_to_r3", r3_rows)):
            ap = rb.ablation_report_path(out_dir, pdir, kind)
            ap.parent.mkdir(parents=True, exist_ok=True)
            ap.write_text(
                json.dumps(
                    {
                        **rb._base_stamp(manifest_sha256=t1_sha, tier=rb.LOCKED_TIER, eval_mode="full"),
                        "n_targets": len(t1_ids),
                        "solvers": rows,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        spp = rb.specificity_summary_path(out_dir, pdir)
        spp.parent.mkdir(parents=True, exist_ok=True)
        spp.write_text(
            json.dumps(
                {
                    **rb._base_stamp(manifest_sha256=rn_sha, tier=rb.RIGID_NEG_TIER, eval_mode="full"),
                    "positive_manifest_sha256": t1_sha,
                    "n_spatial_permutations": rb.DEFAULT_N_SPATIAL_PERMUTATIONS,
                    "solvers": sp_rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    bundle = rb.run_comparisons_stage(list(rb.CORE_PARADIGMS), output_dir=out_dir, results_dir=res_dir, mode="full")
    # Pure zero-ML quantum paradigm omits duplicate zero-leakage sections in bundle
    assert "zero_leakage_l2_l3" not in bundle["paradigms"]["quantum"]
    assert "zero_leakage_strict_l0" not in bundle["paradigms"]["quantum"]

    written = rb.distill_compact_results(list(rb.CORE_PARADIGMS), output_dir=out_dir, results_dir=res_dir, mode="full")
    assert "cross_paradigm_tier1_champions.json" in written
    assert "cross_paradigm_champions.json" not in written

    # Validate global provenance stamps on EVERY emitted file
    for fname in written:
        data = json.loads((res_dir / fname).read_text(encoding="utf-8"))
        assert data["schema_version"] == "4.0.0"
        assert data["harness_version"] == rb.HARNESS_VERSION
        assert data["protocol_version"] == rb.PROTOCOL_VERSION
        assert data["dataset_version"] == rb.DATASET_VERSION

    # Validate per-paradigm separated panels
    ml_bearing = {"traditional_ml", "deep_learning", "hybrid"}
    for pdir in rb.CORE_PARADIGMS:
        t1_sum = json.loads((res_dir / f"{pdir}_tier1_summary.json").read_text(encoding="utf-8"))
        for sdata in t1_sum["solvers"].values():
            DistilledSolverSummary.model_validate(sdata)
            assert all(v is not None for v in sdata.values())

        kin_sum = json.loads((res_dir / f"{pdir}_aux_kinase_summary.json").read_text(encoding="utf-8"))
        for sdata in kin_sum["solvers"].values():
            DistilledSolverSummary.model_validate(sdata)
            assert "zero_leakage_summary" not in sdata

        abl = json.loads((res_dir / f"{pdir}_tier1_ablations.json").read_text(encoding="utf-8"))
        assert "aux_rigid_negatives_calibration" not in abl
        assert len(abl["r1_to_r2_ablation"]) == len(paradigm_solvers[pdir])
        assert len(abl["r1_to_r3_ablation"]) == len(paradigm_solvers[pdir])

        sp_panel = json.loads((res_dir / f"{pdir}_aux_rigid_specificity.json").read_text(encoding="utf-8"))
        sp_model = DistilledSpecificityPanelReport.model_validate(sp_panel)
        assert sp_model.n_solvers == len(paradigm_solvers[pdir])

        cmp_json = json.loads((res_dir / f"{pdir}_tier1_comparisons.json").read_text(encoding="utf-8"))
        cmp_model = DistilledParadigmComparisonsReport.model_validate(cmp_json)
        assert isinstance(cmp_json["families"], dict) and len(cmp_json["families"]) > 0
        assert "zero_leakage_l2_l3" not in cmp_json
        assert "zero_leakage_strict_l0" not in cmp_json

        leak_fname = f"{pdir}_tier1_leakage_comparisons.json"
        if pdir in ml_bearing:
            assert leak_fname in written
            assert cmp_model.zero_leakage_comparisons_ref == leak_fname
            leak_json = json.loads((res_dir / leak_fname).read_text(encoding="utf-8"))
            DistilledLeakageComparisonReport.model_validate(leak_json)
            if pdir == "traditional_ml":
                for row in leak_json["zero_leakage_l2_l3"] + leak_json["zero_leakage_strict_l0"]:
                    assert "vs_p2rank" not in row
        else:
            assert leak_fname not in written
            assert "zero_leakage_comparisons_ref" not in cmp_json

    champs_json = json.loads((res_dir / "cross_paradigm_tier1_champions.json").read_text(encoding="utf-8"))
    champs_model = DistilledCrossParadigmChampions.model_validate(champs_json)
    assert champs_model.n_targets == len(t1_ids)
    assert set(champs_model.champions.keys()) == set(rb.CORE_PARADIGMS)
    assert champs_model.champions == {
        "classical": "pykvfinder",
        "traditional_ml": "p2rank",
        "deep_learning": "pesto",
        "hybrid": "deepallo",
        "quantum": "ctqw_rin_mohtashim",
    }


def test_external_solver_collision_with_builtin_registry_is_rejected(tmp_path: Path) -> None:
    """External solver declaring a built-in solver_name must raise ValueError and never shadow built-ins."""
    builtin_spec_before = rb.solver_spec_string("fpocket_volume")
    for colliding_name in ("fpocket_volume", "ohm_detrended", "random_noise"):
        solver_file = tmp_path / f"collide_{colliding_name}.py"
        solver_file.write_text(
            f"""
from __future__ import annotations
from evalpipe.contract import SolverMetadata, SolverOutput

class CollidingSolver:
    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name={colliding_name!r},
            family="test",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
        )
    def solve(self, structure, graph, orthosteric_residues, *, resolution_tier="R1", seed=42):
        return SolverOutput(target_id="T", residue_keys=[], residue_scores=[], metadata=self.metadata)
""".lstrip(),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="collides with a built-in"):
            rb.resolve_external_solver_spec(f"{solver_file}:CollidingSolver")
        assert colliding_name not in rb._EXTERNAL_SOLVERS

    assert rb.solver_spec_string("fpocket_volume") == builtin_spec_before


def test_git_commit_sha_fails_closed_when_git_status_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Non-zero exit from ``git status --porcelain`` must append ``-dirty`` rather than assuming clean."""

    def _mock_git_status_fail(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="deadbee\n", stderr="")
        if "status" in cmd:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="fatal: index locked")
        raise AssertionError(f"Unexpected git command: {cmd}")

    monkeypatch.setattr(rb.subprocess, "run", _mock_git_status_fail)
    assert _REAL_GIT_COMMIT_SHA(repo_root=tmp_path) == "deadbee-dirty"


def test_external_solver_authorized_in_distillation_and_subset_discovery(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """External solvers are authorized in _has_matching_subset_reports and distill_compact_results without dropping built-ins."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    sub_ids = t1_ids[:3]

    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    ext_spec = "submissions/_template/solver.py:TemplateSolver"
    binding = rb.resolve_external_solver_spec(ext_spec)
    assert binding.solver_name == "template_solver"

    # Build a second unseeded external Track B quantum solver to verify non-classical & champions distillation
    q_file = tmp_path / "ext_q.py"
    q_file.write_text(
        """
from __future__ import annotations
from evalpipe.contract import SolverMetadata, SolverOutput

class ExtQuantumSolver:
    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="ext_quantum_candidate",
            family="quantum_walks",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
            consumes_canonical_graph=True,
            uses_external_ml=False,
            hardware_tier="5A_NISQ",
            quantum_execution_mode="statevector",
            hardware_provenance={
                "platform": "superconducting",
                "n_qubits": 4,
                "n_1q_gates": 20,
                "n_2q_gates": 10,
                "depth_2q": 5,
                "gate_basis": ["rz", "sx", "x", "cx"],
                "opaque_multi_qubit_unitary": False,
            },
        )
    def solve(self, structure, graph, orthosteric_residues, *, resolution_tier="R1", seed=42):
        return SolverOutput(target_id="T", residue_keys=[], residue_scores=[], metadata=self.metadata)
""".lstrip(),
        encoding="utf-8",
    )
    q_spec = f"{q_file}:ExtQuantumSolver"
    q_binding = rb.resolve_external_solver_spec(q_spec)

    # (a) _has_matching_subset_reports recognizes provenance-valid external subset reports
    sub_rep = _make_manifest_aligned_run("stt_kirchhoff", sub_ids, 0.25, manifest_sha256=t1_sha).model_copy(
        update={"solver_spec": ext_spec, "solver_metadata": binding.metadata}
    )
    sub_path = rb.subset_run_report_path(out_dir, "template_solver", "full")
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.write_text(sub_rep.model_dump_json(indent=2), encoding="utf-8")

    assert (
        rb._has_matching_subset_reports(
            out_dir,
            "classical",
            mode="full",
            target_ids=sub_ids,
            manifest_sha256=t1_sha,
            expected_invariance_passed=True,
            allowed_solvers=["template_solver"],
        )
        is True
    )
    assert (
        rb._has_matching_subset_reports(
            out_dir,
            "classical",
            mode="full",
            target_ids=sub_ids,
            manifest_sha256=t1_sha,
            expected_invariance_passed=True,
            extra_solvers=["template_solver"],
        )
        is True
    )

    # (b) Full compare + distill with external Track A classical + external Track C quantum solvers
    for sname, pr in (
        ("random_noise", 0.05),
        ("naive_proximity", 0.04),
        ("stt_kirchhoff", 0.10),
        ("fpocket_volume", 0.12),
        ("pykvfinder", 0.18),
        ("ctqw_rin_mohtashim", 0.08),
    ):
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(indent=2),
            encoding="utf-8",
        )
    ext_t1_rep = _make_manifest_aligned_run("stt_kirchhoff", t1_ids, 0.16, manifest_sha256=t1_sha).model_copy(
        update={"solver_spec": ext_spec, "solver_metadata": binding.metadata}
    )
    ext_t1_path = rb.run_report_path(out_dir, "template_solver", "full")
    ext_t1_path.parent.mkdir(parents=True, exist_ok=True)
    ext_t1_path.write_text(ext_t1_rep.model_dump_json(indent=2), encoding="utf-8")

    ext_q_rep = _make_manifest_aligned_run("ctqw_rin_mohtashim", t1_ids, 0.24, manifest_sha256=t1_sha).model_copy(
        update={"solver_spec": q_spec, "solver_metadata": q_binding.metadata}
    )
    ext_q_path = rb.run_report_path(out_dir, "ext_quantum_candidate", "full")
    ext_q_path.parent.mkdir(parents=True, exist_ok=True)
    ext_q_path.write_text(ext_q_rep.model_dump_json(indent=2), encoding="utf-8")

    rb.run_comparisons_stage(
        ["classical", "quantum"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
        extra_solvers=[ext_spec, q_spec],
    )
    capsys.readouterr()
    written = rb.distill_compact_results(
        ["classical", "quantum"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
        verify_invariance=True,
    )
    err = capsys.readouterr().err
    assert "unauthorized candidate_name" not in err
    assert "classical_tier1_comparisons.json" in written
    assert "quantum_tier1_comparisons.json" in written
    assert "cross_paradigm_tier1_champions.json" in written

    cl_cmp = json.loads((res_dir / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))
    DistilledParadigmComparisonsReport.model_validate(cl_cmp)
    ta_cands = {c["candidate_name"] for c in cl_cmp["families"]["track_a_vs_naive_proximity"]["comparisons"]}
    assert {"stt_kirchhoff", "template_solver"} <= ta_cands

    q_cmp = json.loads((res_dir / "quantum_tier1_comparisons.json").read_text(encoding="utf-8"))
    DistilledParadigmComparisonsReport.model_validate(q_cmp)
    q_cands = {c["candidate_name"] for c in q_cmp["families"]["vs_fpocket_volume_full"]["comparisons"]}
    assert {"ctqw_rin_mohtashim", "ext_quantum_candidate"} <= q_cands

    champs = json.loads((res_dir / "cross_paradigm_tier1_champions.json").read_text(encoding="utf-8"))
    DistilledCrossParadigmChampions.model_validate(champs)
    assert champs["champions"]["quantum"] == "ext_quantum_candidate"
    assert champs["track_c_champions"] == {"quantum": "ext_quantum_candidate"}

    # Fresh cache with explicit extra_solvers argument to distill_compact_results also succeeds
    rb.clear_external_solver_cache()
    res_dir_2 = tmp_path / "results_2"
    written_2 = rb.distill_compact_results(
        ["classical", "quantum"],
        output_dir=out_dir,
        results_dir=res_dir_2,
        mode="full",
        verify_invariance=True,
        extra_solvers=[ext_spec, q_spec],
    )
    assert "classical_tier1_comparisons.json" in written_2
    assert "cross_paradigm_tier1_champions.json" in written_2


def test_track_c_classical_canonical_vs_custom_graph_routing(tmp_path: Path) -> None:
    """Canonical-graph Track C classical solvers route to Track A families; custom-graph Track C route to Track B."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]

    canon_tc_meta = SolverMetadata(
        solver_name="builtin_track_c_canon_classical",
        family="coarsened_graph",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="C",
        uses_orthosteric_seed=True,
        uses_custom_graph=False,
        consumes_canonical_graph=True,
        uses_external_ml=False,
    )
    custom_tc_meta = SolverMetadata(
        solver_name="builtin_track_c_custom_classical",
        family="coarsened_custom",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="C",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        consumes_canonical_graph=False,
        uses_external_ml=False,
    )

    class _CanonTrackC:
        def __init__(self) -> None:
            self.metadata = canon_tc_meta

    class _CustomTrackC:
        def __init__(self) -> None:
            self.metadata = custom_tc_meta

    register_solver("builtin_track_c_canon_classical", _CanonTrackC, taxonomy_group="classical", track="C")
    register_solver("builtin_track_c_custom_classical", _CustomTrackC, taxonomy_group="classical", track="C")
    try:
        out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
        for sname, pr in (
            ("random_noise", 0.05),
            ("naive_proximity", 0.04),
            ("fpocket_volume", 0.12),
            ("pykvfinder", 0.18),
            ("builtin_track_c_canon_classical", 0.14),
            ("builtin_track_c_custom_classical", 0.15),
        ):
            rp = rb.run_report_path(out_dir, sname, "full")
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(
                _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(indent=2),
                encoding="utf-8",
            )

        cmp_out = rb.run_comparisons_stage(
            ["classical"],
            output_dir=out_dir,
            results_dir=res_dir,
            mode="full",
        )
        ta_prox = cmp_out["paradigms"]["classical"]["track_a_vs_naive_proximity"]["comparisons"]
        tb_fpv = cmp_out["paradigms"]["classical"]["track_b_vs_fpocket_volume"]["comparisons"]
        ta_map = {c["candidate_name"]: c for c in ta_prox}
        tb_map = {c["candidate_name"]: c for c in tb_fpv}

        assert "builtin_track_c_canon_classical" in ta_map
        assert ta_map["builtin_track_c_canon_classical"]["parity_comparable"] is True
        assert ta_map["builtin_track_c_canon_classical"]["parity_status"] == "track_C_vs_A_coarsened_canonical"
        assert "builtin_track_c_canon_classical" not in tb_map

        assert "builtin_track_c_custom_classical" in tb_map
        assert tb_map["builtin_track_c_custom_classical"]["parity_comparable"] is True
        assert "builtin_track_c_custom_classical" not in ta_map

        written = rb.distill_compact_results(
            ["classical"],
            output_dir=out_dir,
            results_dir=res_dir,
            mode="full",
            verify_invariance=True,
        )
        assert "classical_tier1_comparisons.json" in written
        cl_cmp = json.loads((res_dir / "classical_tier1_comparisons.json").read_text(encoding="utf-8"))
        assert any(
            c["candidate_name"] == "builtin_track_c_canon_classical"
            for c in cl_cmp["families"]["track_a_vs_naive_proximity"]["comparisons"]
        )
        assert any(
            c["candidate_name"] == "builtin_track_c_custom_classical"
            for c in cl_cmp["families"]["track_b_vs_fpocket_volume"]["comparisons"]
        )
    finally:
        unregister_solver("builtin_track_c_canon_classical")
        unregister_solver("builtin_track_c_custom_classical")


def test_specificity_per_solver_fallback_sums_per_record_runtime_sec(tmp_path: Path) -> None:
    """When aggregate *_specificity.json is absent/skipped, distillation sums positive, negative, and pseudo-seed runtime_sec."""
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, rn_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
    for sname, pr in (("pykvfinder", 0.18), ("stt_kirchhoff", 0.08)):
        rp = rb.run_report_path(out_dir, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(indent=2),
            encoding="utf-8",
        )

    # Unseeded solver: positive_records (27 * 1.5s = 40.5s) + negative_records (11 * 2.0s = 22.0s) = 62.5s
    sp_unseeded = _make_specificity_report_with_records(
        "pykvfinder",
        len(t1_ids),
        len(rn_ids),
        0.70,
        pos_ids=t1_ids,
        neg_ids=rn_ids,
        positive_manifest_sha256=t1_sha,
        negative_manifest_sha256=rn_sha,
    )
    sp_unseeded = sp_unseeded.model_copy(
        update={
            "positive_records": [r.model_copy(update={"runtime_sec": 1.5}) for r in sp_unseeded.positive_records],
            "negative_records": [r.model_copy(update={"runtime_sec": 2.0}) for r in sp_unseeded.negative_records],
        }
    )
    sp_u_path = rb.specificity_report_path(out_dir, "pykvfinder")
    sp_u_path.parent.mkdir(parents=True, exist_ok=True)
    sp_u_path.write_text(sp_unseeded.model_dump_json(indent=2), encoding="utf-8")

    # Seeded solver: positive_records (27 * 1.0s = 27.0s) + pseudo_seed_diagnostic.negative_records (11 * 0.5s = 5.5s) = 32.5s
    sp_seeded_base = _make_specificity_report_with_records(
        "stt_kirchhoff",
        len(t1_ids),
        len(rn_ids),
        0.55,
        pos_ids=t1_ids,
        neg_ids=rn_ids,
        positive_manifest_sha256=t1_sha,
        negative_manifest_sha256=rn_sha,
    )
    sp_seeded = sp_seeded_base.model_copy(
        update={
            "status": "not_applicable_seed_required",
            "z_spatial_sep_auroc": None,
            "positive_records": [r.model_copy(update={"runtime_sec": 1.0}) for r in sp_seeded_base.positive_records],
            "negative_records": [],
            "pseudo_seed_diagnostic": {
                "protocol_role": "secondary_pseudo_seed_diagnostic",
                "n_negative_total": len(rn_ids),
                "z_spatial_sep_auroc": 0.55,
                "negative_records": [{"target_id": tid, "runtime_sec": 0.5} for tid in rn_ids],
            },
        }
    )
    sp_s_path = rb.specificity_report_path(out_dir, "stt_kirchhoff")
    sp_s_path.parent.mkdir(parents=True, exist_ok=True)
    sp_s_path.write_text(sp_seeded.model_dump_json(indent=2), encoding="utf-8")

    # Intentionally omit aggregate classical_specificity.json to force per-solver fallback
    written = rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_dir,
        mode="full",
        verify_invariance=True,
    )
    assert "classical_aux_rigid_specificity.json" in written
    sp_panel = json.loads((res_dir / "classical_aux_rigid_specificity.json").read_text(encoding="utf-8"))
    DistilledSpecificityPanelReport.model_validate(sp_panel)
    wall_by_solver = {r["solver_name"]: r["wall_sec"] for r in sp_panel["solvers"]}
    assert wall_by_solver["pykvfinder"] == pytest.approx(27 * 1.5 + 11 * 2.0)
    assert wall_by_solver["stt_kirchhoff"] == pytest.approx(27 * 1.0 + 11 * 0.5)


def test_git_commit_sha_status_timeout_and_distill_rejects_unknown_sha(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """git status timeout/OSError fails closed as <sha>-dirty, and distill rejects unknown/non-hex SHAs."""

    def _mock_status_timeout(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="deadbee\n", stderr="")
        if "status" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        raise AssertionError(f"Unexpected git command: {cmd}")

    monkeypatch.setattr(rb.subprocess, "run", _mock_status_timeout)
    assert _REAL_GIT_COMMIT_SHA(repo_root=tmp_path) == "deadbee-dirty"

    def _mock_status_oserror(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="deadbee\n", stderr="")
        if "status" in cmd:
            raise OSError("git executable unavailable")
        raise AssertionError(f"Unexpected git command: {cmd}")

    monkeypatch.setattr(rb.subprocess, "run", _mock_status_oserror)
    assert _REAL_GIT_COMMIT_SHA(repo_root=tmp_path) == "deadbee-dirty"

    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir, res_dir = tmp_path / "runs", tmp_path / "results"
    rp = rb.run_report_path(out_dir, "pykvfinder", "full")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.22, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )

    for bad_sha in ("unknown", "", "not-a-sha", "ABCDEF1", "abc12"):
        monkeypatch.setattr(rb, "_git_commit_sha", lambda *a, _s=bad_sha, **k: _s)
        for allow_dirty in (False, True):
            with pytest.raises(RuntimeError, match="invalid or unknown git_commit_sha"):
                rb.distill_compact_results(
                    ["classical"],
                    output_dir=out_dir,
                    results_dir=res_dir,
                    allow_dirty=allow_dirty,
                )
    assert not (res_dir / "classical_tier1_summary.json").exists()


def test_duplicate_external_solver_name_rejected_and_bindings_scoped_across_calls(
    tmp_path: Path,
) -> None:
    """Distinct external specs sharing a solver_name raise ValueError, and main/distill never leak external bindings."""
    header_src = "from __future__ import annotations\nfrom evalpipe.contract import SolverMetadata, SolverOutput\n\n"
    class_src = """
class {cls_name}:
    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name={solver_name!r},
            family="test",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
            consumes_canonical_graph=True,
            uses_external_ml=False,
        )
    def solve(self, structure, graph, orthosteric_residues, *, resolution_tier="R1", seed=42):
        return SolverOutput(target_id="T", residue_keys=[], residue_scores=[], metadata=self.metadata)
""".lstrip()

    f_a = tmp_path / "ext_a.py"
    f_b = tmp_path / "ext_b.py"
    f_a.write_text(
        header_src
        + class_src.format(cls_name="SolverA", solver_name="dup_ext_name")
        + "\n"
        + class_src.format(cls_name="SolverA2", solver_name="dup_ext_name"),
        encoding="utf-8",
    )
    f_b.write_text(
        header_src + class_src.format(cls_name="SolverB", solver_name="dup_ext_name"),
        encoding="utf-8",
    )

    spec_a = f"{f_a}:SolverA"
    spec_a_dup_cls = f"{f_a}:SolverA2"
    spec_b = f"{f_b}:SolverB"

    # 1. Idempotent re-resolution of identical canonical (file_path, class_name) succeeds
    b1 = rb.resolve_external_solver_spec(spec_a)
    b2 = rb.resolve_external_solver_spec(f"{f_a.resolve()}:SolverA")
    assert b1.canonical_identity == b2.canonical_identity

    # 2. Same solver_name from different file OR different class in same file raises ValueError
    with pytest.raises(ValueError, match="Duplicate external solver_name"):
        rb.resolve_external_solver_spec(spec_b)
    with pytest.raises(ValueError, match="Duplicate external solver_name"):
        rb.resolve_external_solver_spec(spec_a_dup_cls)
    assert rb._EXTERNAL_SOLVERS["dup_ext_name"].canonical_identity == b1.canonical_identity

    # 3. CLI rejects two distinct --external-solver specs declaring the same solver_name
    rc_dup = rb.main(
        [
            "--external-solver",
            spec_a,
            spec_b,
            "--stages",
            "distill",
            "--output-dir",
            str(tmp_path / "runs_dup"),
            "--results-dir",
            str(tmp_path / "res_dup"),
        ]
    )
    assert rc_dup == 2
    assert rb._EXTERNAL_SOLVERS == {}

    # 4. Consecutive distill_compact_results & main() calls scope external bindings without leaking
    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    out_dir = tmp_path / "runs_scope"
    res_with_ext = tmp_path / "res_with_ext"
    res_without_ext = tmp_path / "res_without_ext"
    res_main_clean = tmp_path / "res_main_clean"

    pykv_p = rb.run_report_path(out_dir, "pykvfinder", "full")
    pykv_p.parent.mkdir(parents=True, exist_ok=True)
    pykv_p.write_text(
        _make_manifest_aligned_run("pykvfinder", t1_ids, 0.18, manifest_sha256=t1_sha).model_dump_json(),
        encoding="utf-8",
    )

    ext_spec = "submissions/_template/solver.py:TemplateSolver"
    ext_binding = rb.resolve_external_solver_spec(ext_spec)
    ext_rep = _make_manifest_aligned_run("stt_kirchhoff", t1_ids, 0.15, manifest_sha256=t1_sha).model_copy(
        update={"solver_spec": ext_spec, "solver_metadata": ext_binding.metadata}
    )
    ext_p = rb.run_report_path(out_dir, "template_solver", "full")
    ext_p.parent.mkdir(parents=True, exist_ok=True)
    ext_p.write_text(ext_rep.model_dump_json(), encoding="utf-8")

    # Clear global cache, run Call 1 with extra_solvers=[ext_spec], then Call 2 without extra_solvers
    rb.clear_external_solver_cache()
    rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_with_ext,
        mode="full",
        verify_invariance=True,
        extra_solvers=[ext_spec],
    )
    assert rb._EXTERNAL_SOLVERS == {}
    sum1 = json.loads((res_with_ext / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert "template_solver" in sum1["solvers"]

    rb.distill_compact_results(
        ["classical"],
        output_dir=out_dir,
        results_dir=res_without_ext,
        mode="full",
        verify_invariance=True,
    )
    sum2 = json.loads((res_without_ext / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert "template_solver" not in sum2["solvers"]
    assert "pykvfinder" in sum2["solvers"]

    # Even if an external solver was pre-cached globally, main() without --external-solver clears it
    rb.resolve_external_solver_spec(ext_spec)
    assert "template_solver" in rb._EXTERNAL_SOLVERS
    rc_clean = rb.main(
        [
            "--paradigm",
            "classical",
            "--stages",
            "distill",
            "--output-dir",
            str(out_dir),
            "--results-dir",
            str(res_main_clean),
        ]
    )
    assert rc_clean == 0
    assert rb._EXTERNAL_SOLVERS == {}
    sum_main = json.loads((res_main_clean / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert "template_solver" not in sum_main["solvers"]
    assert "pykvfinder" in sum_main["solvers"]


def test_programmatic_stage_calls_scope_external_solvers_without_leaking(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Consecutive programmatic stage calls with distinct external files sharing a solver_name never collide or leak."""
    solver_src = (
        "from __future__ import annotations\n"
        "from evalpipe.contract import SolverMetadata, SolverOutput\n\n"
        "class ExtSolver:\n"
        "    def __init__(self) -> None:\n"
        "        self.metadata = SolverMetadata(\n"
        "            solver_name='shared_ext_stage_name',\n"
        "            family='test',\n"
        "            paradigm='classical_physics',\n"
        "            taxonomy_group='classical',\n"
        "            track='A',\n"
        "            uses_orthosteric_seed=False,\n"
        "            uses_custom_graph=False,\n"
        "            consumes_canonical_graph=True,\n"
        "            uses_external_ml=False,\n"
        "        )\n"
        "    def solve(self, structure, graph, orthosteric_residues, *, resolution_tier='R1', seed=42):\n"
        "        return SolverOutput(\n"
        "            target_id=structure.pdb_id,\n"
        "            residue_keys=[r.key for r in structure.residues],\n"
        "            residue_scores=[0.1] * len(structure.residues),\n"
        "            metadata=self.metadata,\n"
        "        )\n"
    )
    dir_a = tmp_path / "ext_a"
    dir_b = tmp_path / "ext_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "solver.py").write_text(solver_src, encoding="utf-8")
    (dir_b / "solver.py").write_text(solver_src, encoding="utf-8")
    spec_a = f"{dir_a / 'solver.py'}:ExtSolver"
    spec_b = f"{dir_b / 'solver.py'}:ExtSolver"

    t1_manifest, t1_sha, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.LOCKED_TIER)
    rn_manifest, _, _ = rb._load_and_verify_tier_manifest(rb.REPO_ROOT, rb.RIGID_NEG_TIER)
    t1_ids = [e.target_id for e in t1_manifest.entries]
    rn_ids = [e.target_id for e in rn_manifest.entries]

    rb.clear_external_solver_cache()
    assert rb._EXTERNAL_SOLVERS == {}

    # 1. Consecutive run_comparisons_stage calls with colliding external solver_names succeed & do not leak
    out_cmp = tmp_path / "runs_cmp"
    res_cmp = tmp_path / "res_cmp"
    for sname, pr in (("random_noise", 0.05), ("naive_proximity", 0.03), ("pykvfinder", 0.15)):
        rp = rb.run_report_path(out_cmp, sname, "full")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            _make_manifest_aligned_run(sname, t1_ids, pr, manifest_sha256=t1_sha).model_dump_json(), encoding="utf-8"
        )
    ext_meta = rb.resolve_external_solver_spec(spec_a).metadata
    ext_rp = rb.run_report_path(out_cmp, "shared_ext_stage_name", "full")
    rb.clear_external_solver_cache()
    ext_rep = _make_manifest_aligned_run("rin_betweenness", t1_ids, 0.12, manifest_sha256=t1_sha).model_copy(
        update={"solver_spec": spec_a, "solver_metadata": ext_meta}
    )
    ext_rp.parent.mkdir(parents=True, exist_ok=True)
    ext_rp.write_text(ext_rep.model_dump_json(), encoding="utf-8")

    rb.run_comparisons_stage(["classical"], output_dir=out_cmp, results_dir=res_cmp, extra_solvers=[spec_a])
    assert rb._EXTERNAL_SOLVERS == {}
    rb.run_comparisons_stage(["classical"], output_dir=out_cmp, results_dir=res_cmp, extra_solvers=[spec_b])
    assert rb._EXTERNAL_SOLVERS == {}

    # Subsequent distill_compact_results without extra_solvers MUST NOT inherit the external solver
    rb.distill_compact_results(["classical"], output_dir=out_cmp, results_dir=res_cmp, verify_invariance=True)
    assert rb._EXTERNAL_SOLVERS == {}
    dist_sum = json.loads((res_cmp / "classical_tier1_summary.json").read_text(encoding="utf-8"))
    assert "shared_ext_stage_name" not in dist_sum["solvers"]

    # Passing both colliding specs in ONE call still raises ValueError and leaves global cache clean
    with pytest.raises(ValueError, match="Duplicate external solver_name"):
        rb.run_comparisons_stage(["classical"], output_dir=out_cmp, results_dir=res_cmp, extra_solvers=[spec_a, spec_b])
    assert rb._EXTERNAL_SOLVERS == {}

    # 2. Consecutive run_full_evaluations calls with spec_a then spec_b succeed & do not leak
    def _fake_eval(solver_obj: Any, *, output_path: Path | None = None, **kw: Any) -> EvaluationRunReport:
        rep = _make_manifest_aligned_run("rin_betweenness", t1_ids, 0.11, manifest_sha256=t1_sha).model_copy(
            update={"solver_metadata": solver_obj.metadata}
        )
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_solver", _fake_eval)
    rb.run_full_evaluations([spec_a], output_dir=tmp_path / "runs_full_a")
    assert rb._EXTERNAL_SOLVERS == {}
    rb.run_full_evaluations([spec_b], output_dir=tmp_path / "runs_full_b")
    assert rb._EXTERNAL_SOLVERS == {}

    # 3. Consecutive run_specificity_stage calls with spec_a then spec_b succeed & do not leak
    def _fake_spec(solver_obj: Any, *, output_path: Path | None = None, **kw: Any) -> SpecificityReport:
        rep = _make_specificity_report_with_records(
            "rin_betweenness", 27, 11, 0.65, pos_ids=t1_ids, neg_ids=rn_ids
        ).model_copy(update={"solver_metadata": solver_obj.metadata})
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rep.model_dump_json(), encoding="utf-8")
        return rep

    monkeypatch.setattr(rb, "evaluate_specificity", _fake_spec)
    rb.run_specificity_stage([spec_a], output_dir=tmp_path / "runs_spec_a")
    assert rb._EXTERNAL_SOLVERS == {}
    rb.run_specificity_stage([spec_b], output_dir=tmp_path / "runs_spec_b")
    assert rb._EXTERNAL_SOLVERS == {}

    # 4. Consecutive _run_resolution_degradation_ablation calls with spec_a then spec_b succeed & do not leak
    dummy_struct = SimpleNamespace(pdb_id=t1_ids[0], residues=[SimpleNamespace(key="A:1")])
    monkeypatch.setattr(rb, "load_and_clean_structure", lambda *a, **k: dummy_struct)
    monkeypatch.setattr(rb, "degrade_structure_to_r2", lambda s: s)
    monkeypatch.setattr(rb, "build_structural_graph", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(
        rb,
        "_score_degraded_target",
        lambda *a, **k: SimpleNamespace(
            target_id=t1_ids[0],
            stratum="preformed",
            status="ok",
            pr_auc=0.10,
            auroc=0.55,
            max_ji_top5=0.10,
            runtime_sec=0.01,
        ),
    )
    rb._run_resolution_degradation_ablation(
        [spec_a], degradation="r2", output_dir=tmp_path / "runs_abl_a", target_ids=[t1_ids[0]]
    )
    assert rb._EXTERNAL_SOLVERS == {}
    rb._run_resolution_degradation_ablation(
        [spec_b], degradation="r2", output_dir=tmp_path / "runs_abl_b", target_ids=[t1_ids[0]]
    )
    assert rb._EXTERNAL_SOLVERS == {}
