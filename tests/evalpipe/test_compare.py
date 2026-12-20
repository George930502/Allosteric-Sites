"""Unit tests for evalpipe.compare paired comparisons, parity guards, Holm correction, and rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rich.console import Console

from evalpipe import HARNESS_VERSION
from evalpipe.compare import (
    _extract_paired_records,
    _format_track_label,
    _records_subset_rates,
    compare_runs,
    render_comparison_markdown,
    render_comparison_rich_table,
)
from evalpipe.contract import EvaluationRunReport, SolverMetadata, TargetEvalRecord
from evalpipe.runner import _summarize_records


def test_compare_runs_fairness_and_track_parity_guards(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    rng = np.random.default_rng(7)
    base_pr = (0.10 + rng.uniform(0.0, 0.03, size=18)).tolist()
    cand_pr = [v + 0.12 for v in base_pr]
    base_au = (0.50 + rng.uniform(-0.02, 0.02, size=18)).tolist()
    cand_au = [v + 0.15 for v in base_au]
    base_ji = [0.05] * 18
    cand_ji = [0.35] * 18

    base_rep = make_synthetic_run_report(
        solver_name="base_a", track="A", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    cand_a_rep = make_synthetic_run_report(
        solver_name="cand_a", track="A", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    cand_b_rep = make_synthetic_run_report(
        solver_name="cand_b", track="B", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    wrong_mode_rep = make_synthetic_run_report(
        solver_name="cand_full", track="A", eval_mode="full", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )

    p_base = tmp_path / "base.json"
    p_cand_a = tmp_path / "cand_a.json"
    p_cand_b = tmp_path / "cand_b.json"
    p_wrong_mode = tmp_path / "wrong_mode.json"
    for p, r in [
        (p_base, base_rep),
        (p_cand_a, cand_a_rep),
        (p_cand_b, cand_b_rep),
        (p_wrong_mode, wrong_mode_rep),
    ]:
        p.write_text(r.model_dump_json(indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="eval_mode"):
        compare_runs(p_base, [p_wrong_mode])

    out_md = tmp_path / "leaderboard.md"
    out_json = tmp_path / "comparison.json"
    cmp = compare_runs(p_base, [p_cand_a, p_cand_b], out_md=out_md, out_json=out_json, n_resamples=500)

    assert len(cmp.comparisons) == 2
    c_a, c_b = cmp.comparisons
    assert c_a.parity_status == "same_track_A"
    assert c_a.parity_comparable is True
    assert c_a.verdict == "SUPERIOR"

    assert c_b.parity_status == "cross_track_warning"
    assert c_b.parity_comparable is False
    assert c_b.verdict == "CROSS_TRACK_UNCOMPARABLE"
    assert out_md.exists() and "CROSS_TRACK_UNCOMPARABLE" in out_md.read_text(encoding="utf-8")
    assert out_json.exists()


def test_compare_invalid_taxonomy_group_raises_value_error(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """Invalid taxonomy_group raises ValueError rather than silently filtering candidates to []."""
    n = 12
    base = make_synthetic_run_report(
        solver_name="base_b", track="B", pr_aucs=[0.12] * n, aurocs=[0.55] * n, max_jis=[0.1] * n
    )
    cand = make_synthetic_run_report(
        solver_name="cand_b", track="B", pr_aucs=[0.24] * n, aurocs=[0.70] * n, max_jis=[0.3] * n
    )
    p_base = tmp_path / "base.json"
    p_cand = tmp_path / "cand.json"
    p_base.write_text(base.model_dump_json(), encoding="utf-8")
    p_cand.write_text(cand.model_dump_json(), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid taxonomy_group"):
        compare_runs(p_base, [p_cand], taxonomy_group="clasical", n_resamples=200)

    # Valid taxonomy_group filters cleanly
    cmp_ok = compare_runs(p_base, [p_cand], taxonomy_group="classical", n_resamples=200)
    assert len(cmp_ok.comparisons) == 1


def test_format_track_label_covers_physics_ml_hybrid_and_quantum_tracks() -> None:
    assert _format_track_label("A", False, "classical_physics", "classical") == "A"
    assert _format_track_label("A", False, "quantum", "quantum", hardware_tier="5B_Early_FTQC") == "A (5B_Early_FTQC)"
    assert _format_track_label("B", False, "classical_physics", "classical") == "B (Physics)"
    assert _format_track_label("B", True, "ml_dl", "deep_learning") == "B (ML)"
    assert _format_track_label("B", False, "hybrid_prior", "hybrid") == "B (Hybrid)"
    assert _format_track_label("B", True, "hybrid_prior", "hybrid", hybrid_subtype="H-CMD") == "B (Hybrid:H-CMD)"
    assert _format_track_label("B", False, "quantum", "quantum") == "B (Quantum)"
    assert _format_track_label("C", False, "quantum", "quantum", hardware_tier="5A_NISQ") == "C (5A_NISQ)"
    assert _format_track_label("C", False, "quantum", "quantum") == "C (Quantum)"
    assert _format_track_label("C", False, "hybrid_prior", "hybrid", hybrid_subtype="H-CQ") == "C (Hybrid:H-CQ)"


def test_family_cluster_collapsed_summary_and_dynamic_homolog_covariates(tmp_path: Path) -> None:
    """Homolog-cluster targets collapse into N_eff clusters and dynamic multi-member cluster covariates appear."""
    cluster_pdbs = ["FAM1", "FAM2", "FAM3", "FAM4"]

    def _make_report(name: str, boost_unique: float, boost_cluster: float) -> EvaluationRunReport:
        recs: list[TargetEvalRecord] = []
        for idx in range(20):
            is_cluster = idx < 4
            pdb = cluster_pdbs[idx] if is_cluster else f"U{idx:03d}"
            cluster = "CustomCluster_Z" if is_cluster else f"UNIPROT_{idx:03d}"
            stratum = "preformed" if idx < 14 else "cryptic"
            pr = (0.10 + boost_cluster) if is_cluster else (0.20 + boost_unique)
            au = (0.55 + boost_cluster) if is_cluster else (0.65 + boost_unique)
            recs.append(
                TargetEvalRecord(
                    target_id=f"{pdb}_T{idx}",
                    tier="tier1_dev",
                    stratum=stratum,
                    archetype="compact_globular",
                    apo_pdb=pdb,
                    resolution_tier="R1",
                    b_factor_valid=True,
                    n_residues=300,
                    status="ok",
                    pr_auc=pr,
                    auroc=au,
                    ef_5pct=2.0,
                    ef_10pct=1.5,
                    max_ji_top5=0.30 if not is_cluster else 0.10,
                    top1_hit=not is_cluster,
                    top3_hit=not is_cluster,
                    top5_hit=not is_cluster,
                    top1_any_overlap=True,
                    top3_any_overlap=True,
                    top5_any_overlap=True,
                    pi_p=0.04,
                    n_distal_eligible=280,
                    n_allosteric_distal=11,
                    covariates={"homolog_cluster": cluster},
                )
            )
        agg, cov = _summarize_records(recs)
        return EvaluationRunReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc="2026-12-06T00:00:00Z",
            git_commit_sha="deadbeef",
            tier="tier1_dev",
            eval_mode="fast",
            beta=0.5,
            seed=42,
            manifest_sha256="abc123",
            solver_metadata=SolverMetadata(
                solver_name=name,
                family="test",
                paradigm="classical_physics",
                track="A",
                uses_orthosteric_seed=False,
            ),
            n_targets_total=20,
            n_evaluated=20,
            aggregate_summary=agg,
            covariate_breakdowns=cov,
            records=recs,
        )

    rep_base = _make_report("base_solver", 0.0, 0.0)
    rep_cand = _make_report("cand_solver", 0.08, 0.02)

    cc_base = rep_base.aggregate_summary["cluster_collapsed"]
    assert cc_base["n_clusters"] == 17
    assert cc_base["n_targets"] == 20
    assert cc_base["multi_member_clusters"] == {"CustomCluster_Z::preformed": 4}
    assert cc_base["mean_pr_auc"] == pytest.approx(3.30 / 17.0, abs=1e-12)

    p_base = tmp_path / "base.json"
    p_cand = tmp_path / "cand.json"
    p_base.write_text(rep_base.model_dump_json(), encoding="utf-8")
    p_cand.write_text(rep_cand.model_dump_json(), encoding="utf-8")

    comp_rep = compare_runs(p_base, [p_cand], n_resamples=200, seed=42)
    comp = comp_rep.comparisons[0]
    cc_pair = comp.cluster_collapsed_summary
    assert cc_pair["n_clusters"] == 17
    assert cc_pair["n_paired_targets"] == 20
    assert cc_pair["delta_pr_auc"] == pytest.approx(1.30 / 17.0, abs=1e-12)
    assert cc_pair["neutral_superiority_gate"] is not None
    assert "CustomCluster_Z" in comp.covariate_summary
    assert "FBPase_class1" not in comp.covariate_summary
    assert "Family-Cluster-Collapsed Summary" in render_comparison_markdown(comp_rep)


def test_compare_runs_target_subset_python_api(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    base_pr = [0.40, 0.40] + [0.10] * 10
    cand_pr = [0.05, 0.05] + [0.30] * 10
    base_au = [0.75, 0.75] + [0.50] * 10
    cand_au = [0.40, 0.40] + [0.72] * 10
    base_ji = [0.30, 0.30] + [0.05] * 10
    cand_ji = [0.00, 0.00] + [0.35] * 10

    base_rep = make_synthetic_run_report(
        solver_name="phys_b", track="B", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    cand_rep = make_synthetic_run_report(
        solver_name="ml_b", track="B", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    cand_rep = cand_rep.model_copy(
        update={
            "solver_metadata": cand_rep.solver_metadata.model_copy(
                update={
                    "paradigm": "ml_dl",
                    "taxonomy_group": "deep_learning",
                    "uses_external_ml": True,
                    "training_source": "ASD_v4",
                }
            )
        }
    )

    p_base = tmp_path / "base.json"
    p_cand = tmp_path / "cand.json"
    p_base.write_text(base_rep.model_dump_json(indent=2), encoding="utf-8")
    p_cand.write_text(cand_rep.model_dump_json(indent=2), encoding="utf-8")

    cmp_excl = compare_runs(p_base, [p_cand], exclude_targets=["T00", "T01"], n_resamples=300, seed=42)
    assert cmp_excl.target_subset_applied == {
        "n_selected": 10,
        "target_ids": [f"T{i:02d}" for i in range(2, 12)],
        "excluded_ids": ["T00", "T01"],
    }
    comp = cmp_excl.comparisons[0]
    assert comp.n_paired_targets == 10
    assert comp.mean_pr_auc_baseline == pytest.approx(0.10, abs=1e-12)
    assert comp.mean_pr_auc_candidate == pytest.approx(0.30, abs=1e-12)
    assert comp.delta_pr_auc == pytest.approx(0.20, abs=1e-12)
    assert comp.stratum_summary["preformed"]["n"] == 4
    assert comp.stratum_summary["cryptic"]["n"] == 6
    assert cmp_excl.leaderboard[0]["mean_pr_auc"] == pytest.approx(0.10, abs=1e-12)

    clean_ids = [f"T{i:02d}" for i in range(2, 12)]
    cmp_incl = compare_runs(p_base, [p_cand], target_ids=clean_ids, n_resamples=300, seed=42)
    assert cmp_incl.target_subset_applied == cmp_excl.target_subset_applied
    assert cmp_incl.comparisons[0].delta_pr_auc == pytest.approx(comp.delta_pr_auc, abs=1e-12)

    with pytest.raises(ValueError, match="Unknown target_ids"):
        compare_runs(p_base, [p_cand], target_ids=["DOES_NOT_EXIST"])

    with pytest.raises(ValueError, match="selected 0"):
        compare_runs(p_base, [p_cand], target_ids=["T00"], exclude_targets=["T00"])


def test_track_b_physics_vs_ml_leaderboard_rendering_and_parity(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    rng = np.random.default_rng(11)
    base_pr = (0.12 + rng.uniform(0.0, 0.02, size=12)).tolist()
    cand_pr = [v + 0.14 for v in base_pr]
    base_au = (0.52 + rng.uniform(-0.02, 0.02, size=12)).tolist()
    cand_au = [v + 0.16 for v in base_au]
    base_ji = [0.08] * 12
    cand_ji = [0.32] * 12

    base_rep = make_synthetic_run_report(
        solver_name="fpocket_phys", track="B", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    ml_rep = make_synthetic_run_report(
        solver_name="allopred_ml", track="B", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    ml_rep = ml_rep.model_copy(
        update={
            "solver_metadata": ml_rep.solver_metadata.model_copy(
                update={
                    "paradigm": "ml_dl",
                    "taxonomy_group": "traditional_ml",
                    "uses_external_ml": True,
                    "training_source": "ASD_v3.0",
                }
            )
        }
    )
    track_a_rep = make_synthetic_run_report(
        solver_name="enm_a", track="A", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )

    p_base = tmp_path / "base_b.json"
    p_ml = tmp_path / "ml_b.json"
    p_a = tmp_path / "enm_a.json"
    p_base.write_text(base_rep.model_dump_json(), encoding="utf-8")
    p_ml.write_text(ml_rep.model_dump_json(), encoding="utf-8")
    p_a.write_text(track_a_rep.model_dump_json(), encoding="utf-8")

    cmp_rep = compare_runs(p_base, [p_ml, p_a], n_resamples=300, seed=42)
    c_ml, c_a = cmp_rep.comparisons
    assert c_ml.parity_status == "ml_vs_physics_warning"
    assert c_ml.ml_parity == "ml_vs_physics_cross_paradigm"
    assert c_ml.parity_comparable is True
    assert c_ml.verdict == "SUPERIOR"
    assert c_a.parity_status == "cross_track_warning"
    assert c_a.parity_comparable is False

    row_base, row_ml, row_a = cmp_rep.leaderboard
    assert row_base["track_label"] == "B (Physics)"
    assert row_ml["track_label"] == "B (ML)"
    assert row_ml["training_source"] == "ASD_v3.0"
    assert row_a["track_label"] == "A"

    md = render_comparison_markdown(cmp_rep)
    assert "| `fpocket_phys` | B (Physics) |" in md
    assert "| `allopred_ml` | B (ML) |" in md
    assert "| `enm_a` | A |" in md

    console = Console(record=True, width=160)
    console.print(render_comparison_rich_table(cmp_rep))
    rendered_rich = console.export_text()
    assert "B (Physics)" in rendered_rich
    assert "B (ML)" in rendered_rich


def test_holm_bonferroni_hybrid_parity_global_holm_and_order_invariance(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """Two-pass one-sided Holm, symmetric hybrid parity, seed mismatch verdict, global Holm, and order invariance."""
    n = 12
    base_pr, base_au, base_ji = [0.10] * n, [0.55] * n, [0.10] * n
    cand1_pr = [0.22 + 0.01 * (i % 3) for i in range(n)]
    cand1_au = [0.72 + 0.01 * (i % 3) for i in range(n)]
    cand1_ji = [0.35] * n
    cand2_pr = [0.12 + 0.01 * (i % 2) for i in range(n)]
    cand2_au = [0.58 + 0.01 * (i % 2) for i in range(n)]
    cand2_ji = [0.15] * n

    base_rep = make_synthetic_run_report(
        solver_name="fpocket_volume", track="B", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    cand1_rep = make_synthetic_run_report(
        solver_name="pure_dl_a", track="B", pr_aucs=cand1_pr, aurocs=cand1_au, max_jis=cand1_ji
    )
    cand2_rep = make_synthetic_run_report(
        solver_name="pure_dl_b", track="B", pr_aucs=cand2_pr, aurocs=cand2_au, max_jis=cand2_ji
    )
    hybrid_rep = make_synthetic_run_report(
        solver_name="deepallo_hybrid", track="B", pr_aucs=cand1_pr, aurocs=cand1_au, max_jis=cand1_ji
    ).model_copy(
        update={
            "solver_metadata": SolverMetadata(
                solver_name="deepallo_hybrid",
                family="plm_foundation",
                paradigm="hybrid_prior",
                taxonomy_group="hybrid",
                hybrid_subtype="H-MD",
                track="B",
                uses_orthosteric_seed=False,
                uses_custom_graph=True,
                uses_external_ml=True,
                training_source="ASD_v4.10",
            )
        }
    )
    seeded_rep = make_synthetic_run_report(
        solver_name="seeded_b", track="B", pr_aucs=cand1_pr, aurocs=cand1_au, max_jis=cand1_ji
    )
    seeded_rep = seeded_rep.model_copy(
        update={"solver_metadata": seeded_rep.solver_metadata.model_copy(update={"uses_orthosteric_seed": True})}
    )

    p_base, p_c1, p_c2, p_hyb, p_seed = (
        tmp_path / "base.json",
        tmp_path / "c1.json",
        tmp_path / "c2.json",
        tmp_path / "hyb.json",
        tmp_path / "seed.json",
    )
    for p, rep in [(p_base, base_rep), (p_c1, cand1_rep), (p_c2, cand2_rep), (p_hyb, hybrid_rep), (p_seed, seeded_rep)]:
        p.write_text(rep.model_dump_json(), encoding="utf-8")

    cmp1 = compare_runs(p_base, [p_c1, p_c2, p_hyb, p_seed], n_resamples=300, seed=42)
    cmp2 = compare_runs(p_base, [p_c2, p_c1, p_hyb, p_seed], n_resamples=300, seed=42)

    by_name1 = {c.candidate_name: c for c in cmp1.comparisons}
    by_name2 = {c.candidate_name: c for c in cmp2.comparisons}

    c1 = by_name1["pure_dl_a"]
    assert c1.n_family_tests == 3
    raw_p = c1.neutral_superiority_gate["pr_auc_gate"]["wilcoxon"]["p_one_sided_greater"]
    assert c1.neutral_superiority_gate["pr_auc_gate"]["p_holm"] == pytest.approx(min(1.0, raw_p * 3.0), abs=1e-12)
    cc_gate = c1.cluster_collapsed_summary["neutral_superiority_gate"]
    assert cc_gate["pr_auc_gate"]["p_holm"] == pytest.approx(
        min(1.0, cc_gate["pr_auc_gate"]["wilcoxon"]["p_one_sided_greater"] * 3.0), abs=1e-12
    )
    assert (
        c1.neutral_superiority_gate["pr_auc_gate"]["bca_ci"]["ci_low"]
        == by_name2["pure_dl_a"].neutral_superiority_gate["pr_auc_gate"]["bca_ci"]["ci_low"]
    )
    assert by_name1["deepallo_hybrid"].candidate_taxonomy_group == "hybrid"
    assert by_name1["deepallo_hybrid"].candidate_hybrid_subtype == "H-MD"
    assert by_name1["deepallo_hybrid"].parity_comparable is True
    assert by_name1["seeded_b"].parity_status == "seed_mismatch_warning"
    assert by_name1["seeded_b"].verdict == "SEED_REGIME_UNCOMPARABLE"

    # Symmetric hybrid-as-baseline + global_holm_family_size
    cmp_sym = compare_runs(p_hyb, [p_c1], holm_family_size=4, global_holm_family_size=20, n_resamples=300, seed=42)
    cs = cmp_sym.comparisons[0]
    assert cs.parity_comparable is True
    assert cs.parity_status == "ml_vs_physics_warning"
    assert cs.baseline_hybrid_subtype == "H-MD"
    assert cs.n_family_tests == 4
    assert cs.global_holm_family_size == 20
    raw_ps = cs.neutral_superiority_gate["pr_auc_gate"]["wilcoxon"]["p_one_sided_greater"]
    assert cs.neutral_superiority_gate["pr_auc_gate"]["p_holm"] == pytest.approx(min(1.0, raw_ps * 4.0))
    assert cs.global_p_holm_pr_auc == pytest.approx(min(1.0, raw_ps * 20.0))


def test_compare_fairness_guards_dual_columns_and_subset_rates(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """compare_runs guards harness_version/seed/invariance_check and co-reports Seeded, Full-N, OK-subset, RT."""
    n = 10
    base = make_synthetic_run_report(
        solver_name="base_b", track="B", pr_aucs=[0.12] * n, aurocs=[0.60] * n, max_jis=[0.15] * n
    ).model_copy(update={"invariance_check": {"passed": True, "max_abs_score_drift": 0.0}})
    cand_ok = make_synthetic_run_report(
        solver_name="cand_ok", track="B", pr_aucs=[0.20] * n, aurocs=[0.68] * n, max_jis=[0.25] * n
    ).model_copy(update={"invariance_check": {"passed": True, "max_abs_score_drift": 0.0}})

    recs = [r.model_copy(update={"runtime_sec": float(i + 1)}) for i, r in enumerate(cand_ok.records)]
    recs[0] = recs[0].model_copy(update={"status": "failed_stall", "pr_auc": 0.0, "auroc": 0.5, "max_ji_top5": 0.0})
    recs[1] = recs[1].model_copy(update={"status": "failed_stall", "pr_auc": 0.0, "auroc": 0.5, "max_ji_top5": 0.0})
    cand_ok = cand_ok.model_copy(update={"records": recs, "n_evaluated": 8, "n_failed": 2})

    sub_rates = _records_subset_rates(recs)
    assert sub_rates["n_failed"] == 2
    assert sub_rates["n_timeout"] == 2

    p_base = tmp_path / "base.json"
    p_cand = tmp_path / "cand.json"
    p_base.write_text(base.model_dump_json(), encoding="utf-8")
    p_cand.write_text(cand_ok.model_dump_json(), encoding="utf-8")

    p_ver = tmp_path / "ver.json"
    p_ver.write_text(cand_ok.model_copy(update={"harness_version": "0.2.0"}).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="harness_version"):
        compare_runs(p_base, [p_ver], n_resamples=200)

    p_seed = tmp_path / "seed.json"
    p_seed.write_text(cand_ok.model_copy(update={"seed": 99}).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="seed"):
        compare_runs(p_base, [p_seed], n_resamples=200)

    p_inv_fail = tmp_path / "inv_fail.json"
    p_inv_fail.write_text(
        cand_ok.model_copy(
            update={"invariance_check": {"passed": False, "max_abs_score_drift": 0.1}}
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invariance_check"):
        compare_runs(p_base, [p_inv_fail], n_resamples=200)

    p_inv_none = tmp_path / "inv_none.json"
    p_inv_none.write_text(cand_ok.model_copy(update={"invariance_check": None}).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="invariance_check"):
        compare_runs(p_base, [p_inv_none], n_resamples=200)

    md_path = tmp_path / "lb.md"
    cmp_rep = compare_runs(p_base, [p_cand], out_md=md_path, n_resamples=200)
    cand_row = cmp_rep.leaderboard[1]
    assert cand_row["uses_orthosteric_seed"] is False
    assert cand_row["n_ok"] == 8 and cand_row["n_total"] == 10
    assert cand_row["mean_pr_auc"] == pytest.approx(0.16)
    assert cand_row["completed_mean_pr_auc"] == pytest.approx(0.20)
    assert cand_row["median_runtime_sec"] == pytest.approx(5.5)
    assert cand_row["mean_runtime_sec"] == pytest.approx(5.5)
    md_text = md_path.read_text(encoding="utf-8")
    assert "| Seeded |" in md_text
    assert "| PR-AUC (OK) |" in md_text
    assert "| Med/Mean RT (s) |" in md_text


def test_compare_track_c_parity_holm_infeasibility_tost_bayesian_rank1_and_warnings(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """Track C vs A/B parity, Holm infeasibility flag, TOST+Bayesian+rank1, and audit warnings."""
    n = 10
    base_pr = [0.15] * n
    cand_pr = [0.28 + 0.01 * (i % 3) for i in range(n)]
    base_au = [0.60] * n
    cand_au = [0.74 + 0.01 * (i % 3) for i in range(n)]
    ji = [0.25] * n

    nisq_prov = {
        "backend_name": "ibm_mock",
        "shots_per_circuit": 4096,
        "n_qubits": 12,
        "n_1q_gates": 60,
        "n_2q_gates": 48,
        "depth_2q": 16,
        "gate_basis": "ecr_rz_sx",
    }
    base_a = make_synthetic_run_report(
        solver_name="ideal_a", track="A", eval_mode="full", pr_aucs=base_pr, aurocs=base_au, max_jis=ji
    ).model_copy(update={"nulls_mode": "live_full"})
    # Canonical-graph Track C quantum solver -> comparable vs Track A!
    cand_c_canon = make_synthetic_run_report(
        solver_name="coarse_c_canon", track="C", eval_mode="full", pr_aucs=cand_pr, aurocs=cand_au, max_jis=ji
    ).model_copy(
        update={
            "nulls_mode": "offline_omitted",
            "solver_metadata": SolverMetadata(
                solver_name="coarse_c_canon",
                family="ctqw",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                uses_custom_graph=False,
                consumes_canonical_graph=True,
                quantum_execution_mode="statevector",
                coarsening_regime="schur_kron",
                coarsening_k_blocks=12,
                hardware_tier="5A_NISQ",
                hardware_provenance=nisq_prov,
            ),
        }
    )
    # Custom-graph Track C solver -> NOT comparable vs Track A, YES comparable vs Track B!
    cand_c_custom = make_synthetic_run_report(
        solver_name="custom_c", track="C", eval_mode="full", pr_aucs=cand_pr, aurocs=cand_au, max_jis=ji
    ).model_copy(
        update={
            "nulls_mode": "live_full",
            "solver_metadata": SolverMetadata(
                solver_name="custom_c",
                family="qaoa",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                uses_custom_graph=True,
                consumes_canonical_graph=False,
                quantum_execution_mode="statevector",
                hardware_tier="5A_NISQ",
                hardware_provenance=nisq_prov,
            ),
        }
    )
    base_b = make_synthetic_run_report(
        solver_name="base_b", track="B", eval_mode="full", pr_aucs=base_pr, aurocs=base_au, max_jis=ji
    ).model_copy(update={"nulls_mode": "live_full"})
    # Add a failed blind record to base_b to verify non-blind n_failed stays 0
    blind_fail = base_b.records[0].model_copy(
        update={"target_id": "BLIND_0", "stratum": "blind", "status": "failed_crash", "pr_auc": None, "auroc": None}
    )
    base_b = base_b.model_copy(update={"records": [*base_b.records, blind_fail], "n_failed": 1})

    p_a = tmp_path / "a.json"
    p_cc = tmp_path / "cc.json"
    p_cu = tmp_path / "cu.json"
    p_b = tmp_path / "b.json"
    for p, rep in [(p_a, base_a), (p_cc, cand_c_canon), (p_cu, cand_c_custom), (p_b, base_b)]:
        p.write_text(rep.model_dump_json(), encoding="utf-8")

    # Compare vs Track A with global_holm_family_size=55 on n=10 -> 55 * 2^-10 = 0.0537 >= 0.05
    cmp_a = compare_runs(p_a, [p_cc, p_cu], global_holm_family_size=55, n_resamples=300, seed=42)
    assert cmp_a.baseline_solver == "ideal_a"
    assert cmp_a.unverified_invariance_warning is True
    assert cmp_a.offline_nulls_asymmetry_warning is True
    assert cmp_a.rank1_stability is not None
    assert sum(cmp_a.rank1_stability.values()) == pytest.approx(1.0)

    c_canon, c_cust = cmp_a.comparisons
    assert c_canon.parity_status == "track_C_vs_A_coarsened_canonical"
    assert c_canon.parity_comparable is True
    assert c_canon.holm_mathematically_infeasible is False
    assert c_canon.global_holm_mathematically_infeasible is True
    assert c_canon.tost_rope_equivalence is not None
    assert c_canon.bayesian_signed_rank is not None
    assert c_canon.bayesian_signed_rank["p_candidate_greater"] > 0.90

    assert c_cust.parity_status == "cross_track_warning"
    assert c_cust.parity_comparable is False
    assert c_cust.verdict == "CROSS_TRACK_UNCOMPARABLE"

    # Compare custom Track C vs Track B -> comparable! And blind failure does NOT corrupt non-blind n_failed!
    cmp_b = compare_runs(p_b, [p_cu], n_resamples=300, seed=42)
    assert cmp_b.comparisons[0].parity_status == "track_C_vs_B_hardware_constrained"
    assert cmp_b.comparisons[0].parity_comparable is True
    assert cmp_b.leaderboard[0]["n_failed"] == 0

    # holm_family_size <= 0 and global_holm_family_size <= 0 MUST raise ValueError
    with pytest.raises(ValueError, match="holm_family_size"):
        compare_runs(p_a, [p_cu], holm_family_size=0, n_resamples=100, seed=42)
    with pytest.raises(ValueError, match="holm_family_size"):
        compare_runs(p_a, [p_cc], holm_family_size=-2, n_resamples=100, seed=42)
    with pytest.raises(ValueError, match="global_holm_family_size"):
        compare_runs(p_a, [p_cc], global_holm_family_size=0, n_resamples=100, seed=42)

    # compare_runs docstring reflects r_rb <= 0 (not stale median_diff <= 0)
    assert "median_diff <= 0" not in (compare_runs.__doc__ or "")
    assert "r_rb <= 0" in (compare_runs.__doc__ or "")


def test_compare_rejects_duplicate_target_ids_and_nonfinite_beta(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """compare_runs fails closed on duplicate target_id in baseline/candidate and NaN/Inf beta."""
    base_ok = make_synthetic_run_report(
        solver_name="dup_base",
        track="A",
        pr_aucs=[0.20] * 6,
        aurocs=[0.70] * 6,
        max_jis=[0.30] * 6,
    )
    cand_ok = make_synthetic_run_report(
        solver_name="dup_cand",
        track="A",
        pr_aucs=[0.40] * 6,
        aurocs=[0.80] * 6,
        max_jis=[0.45] * 6,
    )

    # 1. Duplicate target_id in candidate MUST raise ValueError (never silently overwrite)
    dup_first = cand_ok.records[0].model_copy(update={"pr_auc": 0.01})
    cand_dup = cand_ok.model_copy(
        update={
            "records": [dup_first, *cand_ok.records],
            "n_targets_total": len(cand_ok.records) + 1,
            "n_evaluated": len(cand_ok.records) + 1,
        }
    )
    p_base = tmp_path / "base_ok.json"
    p_cand_dup = tmp_path / "cand_dup.json"
    p_base.write_text(base_ok.model_dump_json(), encoding="utf-8")
    p_cand_dup.write_text(cand_dup.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate target_id"):
        _extract_paired_records(base_ok, cand_dup)
    with pytest.raises(ValueError, match="Duplicate target_id"):
        compare_runs(p_base, [p_cand_dup], n_resamples=100, seed=42)

    # 2. Duplicate target_id in baseline MUST raise ValueError (never inflate paired N)
    base_dup = base_ok.model_copy(
        update={
            "records": [*base_ok.records, *base_ok.records],
            "n_targets_total": 2 * len(base_ok.records),
            "n_evaluated": 2 * len(base_ok.records),
        }
    )
    p_base_dup = tmp_path / "base_dup.json"
    p_cand_ok = tmp_path / "cand_ok.json"
    p_base_dup.write_text(base_dup.model_dump_json(), encoding="utf-8")
    p_cand_ok.write_text(cand_ok.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate target_id"):
        _extract_paired_records(base_dup, cand_ok)
    with pytest.raises(ValueError, match="Duplicate target_id"):
        compare_runs(p_base_dup, [p_cand_ok], n_resamples=100, seed=42)

    # 3. NaN / Inf beta in candidate or baseline JSON MUST fail closed (never bypass beta parity)
    for bad_beta in (float("nan"), float("inf"), float("-inf")):
        raw_c = json.loads(cand_ok.model_dump_json())
        raw_c["beta"] = bad_beta
        p_bad_c = tmp_path / f"cand_beta_{bad_beta}.json"
        p_bad_c.write_text(json.dumps(raw_c), encoding="utf-8")
        with pytest.raises(ValueError, match="beta"):
            compare_runs(p_base, [p_bad_c], n_resamples=100, seed=42)

        raw_b = json.loads(base_ok.model_dump_json())
        raw_b["beta"] = bad_beta
        p_bad_b = tmp_path / f"base_beta_{bad_beta}.json"
        p_bad_b.write_text(json.dumps(raw_b), encoding="utf-8")
        with pytest.raises(ValueError, match="beta"):
            compare_runs(p_bad_b, [p_cand_ok], n_resamples=100, seed=42)


def test_compare_nonfinite_metrics_name_collision_and_bool_holm(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """Reject NaN max_ji_top5, disambiguate colliding solver names, and reject bool/float Holm family sizes."""
    base_foo = make_synthetic_run_report(
        solver_name="foo", track="A", pr_aucs=[0.20] * 6, aurocs=[0.70] * 6, max_jis=[0.30] * 6
    )
    cand_foo2 = make_synthetic_run_report(
        solver_name="foo#2", track="A", pr_aucs=[0.50] * 6, aurocs=[0.85] * 6, max_jis=[0.55] * 6
    )
    cand_foo_dup = make_synthetic_run_report(
        solver_name="foo", track="A", pr_aucs=[0.35] * 6, aurocs=[0.78] * 6, max_jis=[0.40] * 6
    )
    cand_foo3 = make_synthetic_run_report(
        solver_name="foo#3", track="A", pr_aucs=[0.25] * 6, aurocs=[0.72] * 6, max_jis=[0.32] * 6
    )

    p_base = tmp_path / "base_foo.json"
    p_foo2 = tmp_path / "cand_foo2.json"
    p_foo_dup = tmp_path / "cand_foo_dup.json"
    p_foo3 = tmp_path / "cand_foo3.json"
    for path, rep in (
        (p_base, base_foo),
        (p_foo2, cand_foo2),
        (p_foo_dup, cand_foo_dup),
        (p_foo3, cand_foo3),
    ):
        path.write_text(rep.model_dump_json(), encoding="utf-8")

    # JSON with NaN max_ji_top5 MUST be rejected cleanly (never emit unloadable NaN/null report)
    raw_nan_ji = json.loads(cand_foo2.model_dump_json())
    raw_nan_ji["records"][0]["max_ji_top5"] = float("nan")
    p_nan_ji = tmp_path / "cand_nan_ji.json"
    p_nan_ji.write_text(json.dumps(raw_nan_ji), encoding="utf-8")
    with pytest.raises(ValueError, match="max_ji_top5"):
        compare_runs(p_base, [p_nan_ji], n_resamples=100, seed=42)

    # Duplicate solver names colliding with existing foo#2 / foo#3 disambiguate collision-free
    cmp_order1 = compare_runs(p_base, [p_foo2, p_foo_dup], n_resamples=100, seed=42)
    assert cmp_order1.rank1_stability is not None
    assert set(cmp_order1.rank1_stability.keys()) == {"foo", "foo#2", "foo#3"}
    assert sum(cmp_order1.rank1_stability.values()) == pytest.approx(1.0)
    json.dumps(cmp_order1.model_dump(), allow_nan=False)

    cmp_order2 = compare_runs(p_base, [p_foo_dup, p_foo2, p_foo3], n_resamples=100, seed=42)
    assert cmp_order2.rank1_stability is not None
    assert set(cmp_order2.rank1_stability.keys()) == {"foo", "foo#2", "foo#3", "foo#4"}
    assert sum(cmp_order2.rank1_stability.values()) == pytest.approx(1.0)

    # bool / np.bool_ / float holm_family_size & global_holm_family_size MUST raise ValueError
    for bad_m in (True, False, np.bool_(True), 2.5):
        with pytest.raises(ValueError, match="holm_family_size"):
            compare_runs(p_base, [p_foo2], holm_family_size=bad_m, n_resamples=50, seed=42)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="global_holm_family_size"):
            compare_runs(p_base, [p_foo2], global_holm_family_size=bad_m, n_resamples=50, seed=42)  # type: ignore[arg-type]


def test_compare_dup_json_keys_strict_inv_bool_and_records_leaderboard(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """Reject duplicate JSON keys in run reports, require strict bool passed, and derive leaderboard from records."""
    base = make_synthetic_run_report(
        solver_name="base_s", track="A", pr_aucs=[0.10] * 6, aurocs=[0.60] * 6, max_jis=[0.20] * 6
    )
    cand = make_synthetic_run_report(
        solver_name="cand_s", track="A", pr_aucs=[0.50] * 6, aurocs=[0.80] * 6, max_jis=[0.40] * 6
    )
    p_base = tmp_path / "base.json"
    p_cand = tmp_path / "cand.json"
    p_base.write_text(base.model_dump_json(), encoding="utf-8")
    p_cand.write_text(cand.model_dump_json(), encoding="utf-8")

    # 1. Duplicate JSON object key shadowing invariance_check in run report fails closed
    dup_json = '{"invariance_check": {"passed": false}, ' + base.model_dump_json()[1:]
    p_dup = tmp_path / "base_dup.json"
    p_dup.write_text(dup_json, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        compare_runs(p_dup, [p_cand], n_resamples=50, seed=42)
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        EvaluationRunReport.model_validate_json(dup_json)

    # 2. Truthy non-bool invariance_check.passed ('false', 1) MUST fail closed on baseline & candidate
    for bad_passed in ("false", "true", 1, None):
        b_doc = json.loads(base.model_dump_json())
        b_doc["invariance_check"] = {"passed": bad_passed}
        p_b_bad = tmp_path / f"base_inv_{bad_passed}.json"
        p_b_bad.write_text(json.dumps(b_doc), encoding="utf-8")
        with pytest.raises(ValueError, match="failed invariance_check"):
            compare_runs(p_b_bad, [p_cand], n_resamples=50, seed=42)

        c_doc = json.loads(cand.model_dump_json())
        c_doc["invariance_check"] = {"passed": bad_passed}
        p_c_bad = tmp_path / f"cand_inv_{bad_passed}.json"
        p_c_bad.write_text(json.dumps(c_doc), encoding="utf-8")
        with pytest.raises(ValueError, match="failed invariance_check"):
            compare_runs(p_base, [p_c_bad], n_resamples=50, seed=42)

    # 3. Stale/tampered aggregate_summary['overall'] is ignored; leaderboard strictly reflects records
    b_stale = json.loads(base.model_dump_json())
    c_stale = json.loads(cand.model_dump_json())
    for rec in b_stale["records"]:
        rec["top5_hit"] = False
        rec["top5_any_overlap"] = False
    for rec in c_stale["records"]:
        rec["top5_hit"] = False
        rec["top5_any_overlap"] = False
    for doc in (b_stale, c_stale):
        doc["aggregate_summary"]["overall"]["mean_pr_auc"] = 0.9999
        doc["aggregate_summary"]["overall"]["mean_auroc"] = 0.9999
        doc["aggregate_summary"]["overall"]["mean_max_ji_top5"] = 0.9999
        doc["aggregate_summary"]["overall"]["top5_hit_rate"] = 1.0
        doc["aggregate_summary"]["overall"]["top5_any_overlap_rate"] = 1.0
    p_b_stale = tmp_path / "base_stale.json"
    p_c_stale = tmp_path / "cand_stale.json"
    p_b_stale.write_text(json.dumps(b_stale), encoding="utf-8")
    p_c_stale.write_text(json.dumps(c_stale), encoding="utf-8")
    cmp_rep = compare_runs(p_b_stale, [p_c_stale], n_resamples=100, seed=42)
    rb, rc = cmp_rep.leaderboard[0], cmp_rep.leaderboard[1]
    assert rb["mean_pr_auc"] == pytest.approx(0.10, abs=1e-12)
    assert rb["mean_auroc"] == pytest.approx(0.60, abs=1e-12)
    assert rb["mean_max_ji_top5"] == pytest.approx(0.20, abs=1e-12)
    assert rb["top5_hit_rate"] == pytest.approx(0.0, abs=1e-12)
    assert rb["top5_any_overlap_rate"] == pytest.approx(0.0, abs=1e-12)
    assert rc["mean_pr_auc"] == pytest.approx(0.50, abs=1e-12)
    assert rc["top5_hit_rate"] == pytest.approx(0.0, abs=1e-12)
    assert rc["top5_any_overlap_rate"] == pytest.approx(0.0, abs=1e-12)
    assert rc["mean_pr_auc"] - rb["mean_pr_auc"] == pytest.approx(rc["delta_pr_auc"], abs=1e-12)


def test_compare_runs_rejects_bool_seed_and_n_resamples(
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """compare_runs rejects bool seed and bool/non-positive n_resamples."""
    base = make_synthetic_run_report(
        solver_name="base_b", track="B", pr_aucs=[0.2] * 6, aurocs=[0.6] * 6, max_jis=[0.2] * 6
    )
    cand = make_synthetic_run_report(
        solver_name="cand_b", track="B", pr_aucs=[0.5] * 6, aurocs=[0.8] * 6, max_jis=[0.4] * 6
    )
    p_base = tmp_path / "seed_base.json"
    p_cand = tmp_path / "seed_cand.json"
    p_base.write_text(base.model_dump_json(), encoding="utf-8")
    p_cand.write_text(cand.model_dump_json(), encoding="utf-8")

    with pytest.raises(ValueError, match="seed"):
        compare_runs(p_base, [p_cand], n_resamples=50, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        compare_runs(p_base, [p_cand], n_resamples=50, seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_resamples"):
        compare_runs(p_base, [p_cand], n_resamples=True, seed=42)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_resamples"):
        compare_runs(p_base, [p_cand], n_resamples=0, seed=42)
