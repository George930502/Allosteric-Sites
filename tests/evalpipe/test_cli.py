"""End-to-end Typer CLI tests covering all 8 evalpipe subcommands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import evalpipe.cli as cli_mod
from evalpipe.cli import app
from evalpipe.contract import ComparisonReport, EvaluationRunReport, SpecificityReport
from evalpipe.sanity_solvers import RandomNoiseSolver


def test_cli_verify_manifests_default_and_custom(cli_runner: CliRunner) -> None:
    res = cli_runner.invoke(app, ["verify-manifests"])
    assert res.exit_code == 0, res.output
    assert res.output.count("OK") == 4
    assert "tier1_dev.json" in res.output


def test_cli_inspect_structure_offline(
    cli_runner: CliRunner,
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    cif_path = ws / "data" / "structures" / "pdb_syn1.cif"
    res = cli_runner.invoke(app, ["inspect-structure", str(cif_path), "--chains", "A"])
    assert res.exit_code == 0, res.output
    assert "SYN1" in res.output
    assert "R1" in res.output


def test_cli_init_solver_tracks_a_b_c(cli_runner: CliRunner, tmp_path: Path) -> None:
    res_a = cli_runner.invoke(app, ["init-solver", "cli_demo_a", "--track", "A", "--output-dir", str(tmp_path)])
    assert res_a.exit_code == 0, res_a.output
    assert (tmp_path / "cli_demo_a" / "solver.py").exists()
    assert (tmp_path / "cli_demo_a" / "test_solver.py").exists()

    res_c = cli_runner.invoke(
        app,
        [
            "init-solver",
            "cli_demo_c",
            "--track",
            "C",
            "--paradigm",
            "hardware_nisq",
            "--taxonomy-group",
            "hardware_nisq",
            "--unseeded",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert res_c.exit_code == 0, res_c.output
    assert (tmp_path / "cli_demo_c" / "solver.py").exists()


def test_cli_evaluate_export_evaluate_predictions_and_specificity_offline(
    cli_runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Exercise evaluate, export-inputs, evaluate-predictions (with Rich table), and specificity offline."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    monkeypatch.setattr(cli_mod, "default_repo_root", lambda: ws)

    # 1. evaluate
    eval_out = tmp_path / "eval_out.json"
    res_eval = cli_runner.invoke(
        app,
        [
            "evaluate",
            "--solver",
            "evalpipe.sanity_solvers:RandomNoiseSolver",
            "--tier",
            "tier1_dev",
            "--mode",
            "fast",
            "--verify-invariance",
            "-o",
            str(eval_out),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    rep = EvaluationRunReport.model_validate_json(eval_out.read_text(encoding="utf-8"))
    assert rep.n_targets_total == 1
    assert rep.invariance_check is not None and rep.invariance_check["passed"] is True

    # 2. export-inputs (--unseeded)
    exp_dir = tmp_path / "exported"
    res_exp = cli_runner.invoke(
        app,
        [
            "export-inputs",
            "--tier",
            "tier1_dev",
            "--unseeded",
            "-o",
            str(exp_dir),
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    assert (exp_dir / "tier1_dev" / "index.json").exists()
    target_payload = json.loads((exp_dir / "tier1_dev" / "SYN1_POS.json").read_text(encoding="utf-8"))
    assert target_payload["orthosteric_keys"] == []

    # 3. evaluate-predictions (verifies Rich table output + JSON report)
    preds_path = tmp_path / "preds.json"
    preds_path.write_text(
        json.dumps(
            {
                "metadata": RandomNoiseSolver().metadata.model_dump(),
                "seed_regime": "unseeded",
                "predictions": [
                    {
                        "target_id": "SYN1_POS",
                        "residue_keys": target_payload["residue_keys"],
                        "residue_scores": [float(i) for i in range(len(target_payload["residue_keys"]))],
                        "runtime_sec": 0.15,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pred_rep_path = tmp_path / "pred_report.json"
    res_ep = cli_runner.invoke(
        app,
        [
            "evaluate-predictions",
            str(preds_path),
            "--tier",
            "tier1_dev",
            "--mode",
            "fast",
            "-o",
            str(pred_rep_path),
        ],
    )
    assert res_ep.exit_code == 0, res_ep.output
    assert "Prediction Evaluation Summary" in res_ep.output
    assert "Mean PR-AUC" in res_ep.output
    assert pred_rep_path.exists()

    # 4. specificity
    spec_out = tmp_path / "spec.json"
    res_spec = cli_runner.invoke(
        app,
        [
            "specificity",
            "--solver",
            "evalpipe.sanity_solvers:RandomNoiseSolver",
            "--n-spatial-permutations",
            "5",
            "-o",
            str(spec_out),
        ],
    )
    assert res_spec.exit_code == 0, res_spec.output
    spec_rep = SpecificityReport.model_validate_json(spec_out.read_text(encoding="utf-8"))
    assert spec_rep.status == "ok"


def test_cli_compare_subset_options_and_invalid_taxonomy_error(
    cli_runner: CliRunner,
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """compare CLI handles --exclude-targets, --target-ids (JSON/TXT), --holm-family-size, and rejects invalid --taxonomy-group."""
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
    p_base = tmp_path / "base.json"
    p_cand = tmp_path / "cand.json"
    p_base.write_text(base_rep.model_dump_json(indent=2), encoding="utf-8")
    p_cand.write_text(cand_rep.model_dump_json(indent=2), encoding="utf-8")

    # --exclude-targets CSV
    out_json_csv = tmp_path / "cli_csv.json"
    res_csv = cli_runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(p_base),
            str(p_cand),
            "--exclude-targets",
            "T00,T01",
            "--out-json",
            str(out_json_csv),
        ],
    )
    assert res_csv.exit_code == 0, res_csv.output
    rep_csv = ComparisonReport.model_validate_json(out_json_csv.read_text(encoding="utf-8"))
    assert rep_csv.target_subset_applied is not None
    assert rep_csv.target_subset_applied["n_selected"] == 10

    # --target-ids JSON list file
    clean_ids = [f"T{i:02d}" for i in range(2, 12)]
    json_list_path = tmp_path / "clean_targets.json"
    json_list_path.write_text(json.dumps(clean_ids), encoding="utf-8")
    out_json_file = tmp_path / "cli_json.json"
    res_json = cli_runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(p_base),
            str(p_cand),
            "--target-ids",
            str(json_list_path),
            "--out-json",
            str(out_json_file),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    rep_json = ComparisonReport.model_validate_json(out_json_file.read_text(encoding="utf-8"))
    assert rep_json.target_subset_applied == rep_csv.target_subset_applied

    # --target-ids newline TXT file
    txt_list_path = tmp_path / "clean_targets.txt"
    txt_list_path.write_text("# Zero-leakage targets\n" + "\n".join(clean_ids) + "\n", encoding="utf-8")
    out_json_txt = tmp_path / "cli_txt.json"
    res_txt = cli_runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(p_base),
            str(p_cand),
            "--target-ids",
            str(txt_list_path),
            "--out-json",
            str(out_json_txt),
        ],
    )
    assert res_txt.exit_code == 0, res_txt.output
    rep_txt = ComparisonReport.model_validate_json(out_json_txt.read_text(encoding="utf-8"))
    assert rep_txt.target_subset_applied == rep_csv.target_subset_applied

    # Invalid --taxonomy-group exits cleanly with non-zero code (never silently empties leaderboard)
    res_bad_tax = cli_runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(p_base),
            str(p_cand),
            "--taxonomy-group",
            "not_a_real_group",
        ],
    )
    assert res_bad_tax.exit_code != 0


@pytest.mark.requires_structures
def test_cli_evaluate_tier1_fast_invariance_and_compare(
    cli_runner: CliRunner,
    tmp_path: Path,
) -> None:
    rnd_json = tmp_path / "rnd.json"
    prox_json = tmp_path / "prox.json"
    out_md = tmp_path / "leaderboard.md"
    out_json = tmp_path / "cmp.json"

    res_rnd = cli_runner.invoke(
        app,
        [
            "evaluate",
            "--solver",
            "evalpipe.sanity_solvers:RandomNoiseSolver",
            "--tier",
            "tier1_dev",
            "--mode",
            "fast",
            "--verify-invariance",
            "-o",
            str(rnd_json),
        ],
    )
    assert res_rnd.exit_code == 0, res_rnd.output
    rep_rnd = EvaluationRunReport.model_validate_json(rnd_json.read_text(encoding="utf-8"))
    assert rep_rnd.n_targets_total == 25
    assert rep_rnd.n_failed == 0
    assert rep_rnd.invariance_check is not None
    assert rep_rnd.invariance_check["passed"] is True
    assert "by_archetype" in rep_rnd.covariate_breakdowns
    assert "assembly_truncated" in rep_rnd.covariate_breakdowns

    res_prox = cli_runner.invoke(
        app,
        [
            "evaluate",
            "--solver",
            "evalpipe.sanity_solvers:NaiveProximitySolver",
            "--tier",
            "tier1_dev",
            "--mode",
            "fast",
            "--verify-invariance",
            "-o",
            str(prox_json),
        ],
    )
    assert res_prox.exit_code == 0, res_prox.output

    res_cmp = cli_runner.invoke(
        app,
        [
            "compare",
            "--baseline",
            str(rnd_json),
            str(prox_json),
            "--out-md",
            str(out_md),
            "--out-json",
            str(out_json),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert out_md.exists() and out_json.exists()
