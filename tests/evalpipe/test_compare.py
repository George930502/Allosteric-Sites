"""Unit tests for evalpipe.compare paired comparisons, parity guards, Holm correction, and rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rich.console import Console

from evalpipe import HARNESS_VERSION
from evalpipe.compare import (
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
    assert _format_track_label("B", False, "classical_physics", "classical") == "B (Physics)"
    assert _format_track_label("B", True, "ml_dl", "deep_learning") == "B (ML)"
    assert _format_track_label("B", False, "hybrid_prior", "hybrid") == "B (Hybrid)"
    assert _format_track_label("B", False, "coarse_grained", "coarse_grained") == "B (Coarse-Grained)"
    assert _format_track_label("B", False, "quantum_propagator", "quantum_propagator") == "B (Quantum)"
    assert _format_track_label("C", False, "hardware_nisq", "hardware_nisq") == "C (NISQ)"
    assert _format_track_label("C", False, "quantum_propagator", "quantum_propagator") == "C (Quantum)"
    assert _format_track_label("C", False, "hybrid_prior", "hybrid") == "C (Hybrid)"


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
                update={"paradigm": "ml_dl", "uses_external_ml": True, "training_source": "ASD_v4"}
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
                update={"paradigm": "ml_dl", "uses_external_ml": True, "training_source": "ASD_v3.0"}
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
    cmp_sym = compare_runs(
        p_hyb, [p_c1], holm_family_size=4, global_holm_family_size=20, n_resamples=300, seed=42
    )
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
        cand_ok.model_copy(update={"invariance_check": {"passed": False, "max_abs_score_drift": 0.1}}).model_dump_json(),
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
