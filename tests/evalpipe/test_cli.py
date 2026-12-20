"""End-to-end Typer CLI tests covering all evalpipe subcommands."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import evalpipe.cli as cli_mod
from evalpipe.cli import _parse_target_list_option, app
from evalpipe.contract import ComparisonReport, EvaluationRunReport, SpecificityReport
from evalpipe.sanity_solvers import RandomNoiseSolver

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def test_cli_verify_manifests_default_and_custom(cli_runner: CliRunner) -> None:
    res = cli_runner.invoke(app, ["verify-manifests"])
    assert res.exit_code == 0, res.output
    assert res.output.count("OK") >= 4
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
            "quantum",
            "--taxonomy-group",
            "quantum",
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
    """Exercise evaluate, export-inputs, evaluate-predictions, specificity, and compare-connectivity offline."""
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

    # 5. export-inputs (--no-heavy-atoms --with-invariance-probes), specificity-predictions, & compare-connectivity
    exp_compact = tmp_path / "exp_compact"
    res_exp_c = cli_runner.invoke(
        app,
        [
            "export-inputs",
            "--tier",
            "tier1_dev",
            "--unseeded",
            "--no-heavy-atoms",
            "--with-invariance-probes",
            "-o",
            str(exp_compact),
        ],
    )
    assert res_exp_c.exit_code == 0, res_exp_c.output
    compact_doc = json.loads((exp_compact / "tier1_dev" / "SYN1_POS.json").read_text(encoding="utf-8"))
    assert "heavy_atoms" not in compact_doc
    assert (exp_compact / "tier1_dev" / "invariance_probes" / "SYN1_POS__rot0.json").exists()

    # Export rigid negatives and test specificity-predictions CLI
    exp_neg = tmp_path / "exp_neg"
    res_exp_n = cli_runner.invoke(
        app, ["export-inputs", "--tier", "aux_rigid_negatives", "--unseeded", "-o", str(exp_neg)]
    )
    assert res_exp_n.exit_code == 0, res_exp_n.output
    neg_doc = json.loads((exp_neg / "aux_rigid_negatives" / "SYN1_NEG.json").read_text(encoding="utf-8"))
    neg_preds_path = tmp_path / "neg_preds.json"
    neg_preds_path.write_text(
        json.dumps(
            {
                "metadata": RandomNoiseSolver().metadata.model_dump(),
                "seed_regime": "unseeded",
                "predictions": [
                    {
                        "target_id": "SYN1_NEG",
                        "residue_keys": neg_doc["residue_keys"],
                        "residue_scores": [float(i) for i in range(len(neg_doc["residue_keys"]))],
                        "runtime_sec": 0.05,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    spec_off_out = tmp_path / "spec_offline.json"
    res_spec_off = cli_runner.invoke(
        app,
        [
            "specificity-predictions",
            "--pos-predictions",
            str(preds_path),
            "--neg-predictions",
            str(neg_preds_path),
            "--n-spatial-permutations",
            "5",
            "-o",
            str(spec_off_out),
        ],
    )
    assert res_spec_off.exit_code == 0, res_spec_off.output
    assert SpecificityReport.model_validate_json(spec_off_out.read_text(encoding="utf-8")).status == "ok"

    # Save connectivity via evaluate --save-connectivity-dir and run compare-connectivity CLI
    conn_ideal = tmp_path / "conn_ideal"
    conn_approx = tmp_path / "conn_approx"
    res_save1 = cli_runner.invoke(
        app,
        [
            "evaluate",
            "--solver",
            "evalpipe.sanity_solvers:NaiveProximitySolver",
            "--tier",
            "tier1_dev",
            "--mode",
            "fast",
            "--save-connectivity-dir",
            str(conn_ideal),
        ],
    )
    assert res_save1.exit_code == 0, res_save1.output
    res_save2 = cli_runner.invoke(
        app,
        [
            "evaluate",
            "--solver",
            "evalpipe.sanity_solvers:NaiveProximitySolver",
            "--tier",
            "tier1_dev",
            "--mode",
            "fast",
            "--save-connectivity-dir",
            str(conn_approx),
        ],
    )
    assert res_save2.exit_code == 0, res_save2.output
    cmp_conn_json = tmp_path / "axis5.json"
    res_cc = cli_runner.invoke(
        app,
        [
            "compare-connectivity",
            "--ideal-dir",
            str(conn_ideal),
            "--approx-dir",
            str(conn_approx),
            "-o",
            str(cmp_conn_json),
        ],
    )
    assert res_cc.exit_code == 0, res_cc.output
    axis5_doc = json.loads(cmp_conn_json.read_text(encoding="utf-8"))
    assert axis5_doc["n_targets"] == 1
    assert axis5_doc["coarsening_fidelity_pass_rate"] == pytest.approx(1.0)
    assert axis5_doc["noise_fidelity_pass_rate"] == pytest.approx(1.0)


def test_cli_compare_subset_options_and_invalid_taxonomy_error(
    cli_runner: CliRunner,
    tmp_path: Path,
    make_synthetic_run_report: Any,
) -> None:
    """compare CLI handles --exclude-targets, --target-ids (JSON/TXT), and rejects invalid --taxonomy-group."""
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
    assert rep_rnd.n_targets_total == 27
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


def test_cli_compare_connectivity_error_exit_and_json_output_wiring(
    cli_runner: CliRunner,
    tmp_path: Path,
) -> None:
    """compare-connectivity CLI wraps validation errors into clean exit code 1 and writes JSON on success."""
    n = 12
    rng = np.random.default_rng(3)
    cmat = rng.uniform(0.1, 1.0, size=(n, n))
    cmat = 0.5 * (cmat + cmat.T)
    np.fill_diagonal(cmat, 0.0)
    coords = np.column_stack([np.arange(n) * 3.8, np.zeros(n), np.zeros(n)])
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    keys = np.array([f"A:{i + 1}" for i in range(n)])

    # Validation error from compare_connectivity_directories maps to clean SystemExit(1)
    d_bad_i = tmp_path / "ideal_nodmat"
    d_bad_a = tmp_path / "approx_nodmat"
    d_bad_i.mkdir()
    d_bad_a.mkdir()
    np.savez(d_bad_i / "T1.npz", cmat=cmat, residue_keys=keys)
    np.savez(d_bad_a / "T1.npz", cmat=cmat, residue_keys=keys)
    res_err = cli_runner.invoke(
        app, ["compare-connectivity", "--ideal-dir", str(d_bad_i), "--approx-dir", str(d_bad_a)]
    )
    assert res_err.exit_code == 1
    assert isinstance(res_err.exception, SystemExit)
    assert "ca_dmat" in res_err.output

    # Valid permuted .npz inputs write Axis 5 summary JSON cleanly
    perm = rng.permutation(n)
    d_ok_i = tmp_path / "ideal_ok"
    d_ok_a = tmp_path / "approx_ok"
    d_ok_i.mkdir()
    d_ok_a.mkdir()
    np.savez(d_ok_i / "T1.npz", cmat=cmat, residue_keys=keys)
    np.savez(
        d_ok_a / "T1.npz",
        cmat=cmat[np.ix_(perm, perm)],
        residue_keys=keys[perm],
        ca_dmat=dmat[np.ix_(perm, perm)],
    )
    out_j = tmp_path / "axis5_ok.json"
    res_ok = cli_runner.invoke(
        app,
        ["compare-connectivity", "--ideal-dir", str(d_ok_i), "--approx-dir", str(d_ok_a), "--out-json", str(out_j)],
    )
    assert res_ok.exit_code == 0, res_ok.output
    data = json.loads(out_j.read_text(encoding="utf-8"))
    assert data["n_targets"] == 1
    assert data["noise_fidelity_pass_rate"] == pytest.approx(1.0)


def test_cli_specificity_pseudo_patch_option_and_duplicate_json_target_list(
    cli_runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """specificity-predictions exposes --pseudo-patch-size and _parse_target_list_option rejects duplicate JSON keys."""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)

    res_help = cli_runner.invoke(app, ["specificity-predictions", "--help"])
    assert res_help.exit_code == 0
    assert "\x1b[" not in res_help.output
    assert "--pseudo-patch-size" in _ANSI_ESCAPE_RE.sub("", res_help.output)

    dup_file = tmp_path / "dup_targets.json"
    dup_file.write_text('{"target_ids": ["T1"], "target_ids": ["T2"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        _parse_target_list_option(str(dup_file))
