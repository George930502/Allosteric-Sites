"""Unit and integration tests for evalpipe.exporter input export and external prediction evaluation."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evalpipe.contract import SolverMetadata
from evalpipe.exporter import evaluate_predictions_file, export_tier_inputs
from evalpipe.runner import evaluate_solver
from evalpipe.sanity_solvers import RandomNoiseSolver


def test_exporter_beta_defaults_and_holdout_guards(tmp_path: Path) -> None:
    assert inspect.signature(export_tier_inputs).parameters["beta"].default == 0.5
    assert inspect.signature(evaluate_predictions_file).parameters["beta"].default == 0.5

    for locked_tier in ("tier2_holdout", "tier3_challenge"):
        with pytest.raises(PermissionError):
            export_tier_inputs(tier=locked_tier, output_dir=tmp_path)  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            evaluate_predictions_file(tmp_path / "dummy.json", tier=locked_tier)  # type: ignore[arg-type]


def test_export_inputs_complete_structural_and_graph_fields_zero_leakage(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """export_tier_inputs exports full structural/graph parity (sequence, cb, heavy_atoms, eps_matrix) with zero allosteric leakage."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path, with_secondary=True)
    exp_dir = export_tier_inputs(
        tier="tier1_dev",
        output_dir=tmp_path / "exp_unseeded",
        include_orthosteric_keys=False,
        base_dir=ws,
    )
    index_json = json.loads((exp_dir / "index.json").read_text(encoding="utf-8"))
    assert index_json["n_targets"] == 1
    assert index_json["include_orthosteric_keys"] is False

    raw_text = (exp_dir / "SYN1_POS.json").read_text(encoding="utf-8")
    assert "allosteric_residues" not in raw_text
    assert "known_secondary_allosteric_residues" not in raw_text
    obj = json.loads(raw_text)
    n = obj["n_residues"]
    assert n == 36
    assert obj["orthosteric_keys"] == []
    assert obj["seed_regime"] == "unseeded"
    # Full parity fields required by external GPU/PLM/GNN/quantum solvers
    assert len(obj["residue_comps"]) == n
    assert len(obj["sequence"]) == n
    assert obj["sequence"] == "A" * n
    assert len(obj["cb_coords"]) == n
    assert len(obj["ca_neighbors_10a"]) == n
    assert len(obj["heavy_atoms"]) == n
    assert len(obj["heavy_atoms"][0]) == 5  # N, CA, C, O, CB
    assert len(obj["graph_edges"]) > 0
    # Each edge carries [i, j, weight, eps, is_backbone]
    assert len(obj["graph_edges"][0]) == 5
    assert isinstance(obj["eps_matrix"], dict)
    assert len(obj["eps_matrix"]) > 0


def test_evaluate_predictions_seed_regime_invariance_and_offline_full_nulls(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """evaluate_predictions_file validates seed_regime, invariance drift, and marks offline full-mode nulls honestly."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path, with_secondary=True)
    exp_dir = export_tier_inputs(
        tier="tier1_dev",
        output_dir=tmp_path / "exp",
        include_orthosteric_keys=False,
        base_dir=ws,
    )
    target_json = json.loads((exp_dir / "SYN1_POS.json").read_text(encoding="utf-8"))
    meta = SolverMetadata(
        solver_name="ext_unseeded",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    pred_base = {
        "metadata": meta.model_dump(),
        "seed_regime": "seeded",  # inconsistent with uses_orthosteric_seed=False
        "predictions": [
            {
                "target_id": "SYN1_POS",
                "residue_keys": target_json["residue_keys"],
                "residue_scores": [float(i) for i in range(len(target_json["residue_keys"]))],
                "runtime_sec": 0.42,
            }
        ],
    }
    p_bad_seed = tmp_path / "preds_bad_seed.json"
    p_bad_seed.write_text(json.dumps(pred_base), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed-regime inconsistency"):
        evaluate_predictions_file(p_bad_seed, tier="tier1_dev", base_dir=ws)

    pred_bad_inv = {
        **pred_base,
        "seed_regime": "unseeded",
        "invariance_check": {"passed": True, "max_abs_score_drift": 1e-3},
    }
    p_bad_inv = tmp_path / "preds_bad_inv.json"
    p_bad_inv.write_text(json.dumps(pred_bad_inv), encoding="utf-8")
    with pytest.raises(ValueError, match="max_abs_score_drift"):
        evaluate_predictions_file(p_bad_inv, tier="tier1_dev", base_dir=ws)

    pred_good = {
        **pred_base,
        "seed_regime": "unseeded",
        "invariance_check": {"passed": True, "max_abs_score_drift": 0.0},
    }
    p_good = tmp_path / "preds_good.json"
    p_good.write_text(json.dumps(pred_good), encoding="utf-8")
    rep_ext = evaluate_predictions_file(
        p_good, tier="tier1_dev", mode="full", require_invariance=True, base_dir=ws
    )
    assert rep_ext.invariance_check is not None
    assert rep_ext.invariance_check["passed"] is True
    assert rep_ext.records[0].runtime_sec == pytest.approx(0.42)
    assert rep_ext.records[0].nulls is not None
    assert rep_ext.records[0].nulls["N1_maslov_sneppen"]["not_applicable_reason"] == "external_predictions_offline"
    assert rep_ext.records[0].nulls["N2_distance_shell_shuffle"]["not_applicable_reason"] == "external_predictions_offline"


@pytest.mark.requires_structures
def test_export_inputs_zero_leakage_and_evaluate_predictions_parity(tmp_path: Path) -> None:
    export_dir = export_tier_inputs(tier="tier1_dev", output_dir=tmp_path / "exported", beta=1.0)
    index_data = json.loads((export_dir / "index.json").read_text(encoding="utf-8"))
    assert index_data["n_targets"] == 25

    rnd = RandomNoiseSolver()
    rep_direct = evaluate_solver(rnd, tier="tier1_dev", mode="fast", beta=1.0, seed=42)

    preds: list[dict[str, Any]] = []
    for item in index_data["targets"]:
        raw_text = (export_dir / item["file"]).read_text(encoding="utf-8")
        assert "allosteric_residues" not in raw_text
        obj = json.loads(raw_text)
        keys = obj["residue_keys"]
        canon_order = sorted(range(len(keys)), key=lambda i: keys[i])
        rng = np.random.default_rng(42)
        draws = rng.normal(0.0, 1.0, size=len(keys))
        scores = [0.0] * len(keys)
        for d_idx, orig_idx in enumerate(canon_order):
            scores[orig_idx] = float(draws[d_idx])
        preds.append(
            {
                "target_id": obj["target_id"],
                "residue_keys": keys,
                "residue_scores": scores,
                "connectivity_matrix": None,
                "runtime_sec": 0.0,
            }
        )

    pred_file = tmp_path / "preds.json"
    pred_file.write_text(
        json.dumps({"metadata": rnd.metadata.model_dump(), "predictions": preds}),
        encoding="utf-8",
    )
    rep_json = evaluate_predictions_file(pred_file, tier="tier1_dev", mode="fast", beta=1.0, seed=42)
    assert rep_json.n_failed == 0
    for r_dir, r_js in zip(rep_direct.records, rep_json.records, strict=True):
        assert r_dir.target_id == r_js.target_id
        assert math.isclose(float(r_dir.pr_auc or 0.0), float(r_js.pr_auc or 0.0), abs_tol=0.0)
        assert math.isclose(float(r_dir.auroc or 0.5), float(r_js.auroc or 0.5), abs_tol=0.0)

    pred_missing = tmp_path / "preds_missing.json"
    pred_missing.write_text(
        json.dumps({"metadata": rnd.metadata.model_dump(), "predictions": preds[1:]}),
        encoding="utf-8",
    )
    rep_missing = evaluate_predictions_file(pred_missing, tier="tier1_dev", mode="fast", beta=1.0, seed=42)
    assert rep_missing.n_targets_total == 25
    assert rep_missing.n_failed == 1
    assert rep_missing.records[0].status == "failed_crash"
    assert rep_missing.records[0].pr_auc == 0.0
    assert rep_missing.records[0].auroc == 0.5
