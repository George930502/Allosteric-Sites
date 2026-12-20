"""Unit and integration tests for evalpipe.exporter input export and external prediction evaluation."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evalpipe.contract import (
    SolverMetadata,
    SolverOutput,
    validate_external_predictions_provenance,
)
from evalpipe.exporter import (
    _select_invariance_probe_indices,
    _verify_offline_invariance_predictions,
    evaluate_predictions_file,
    export_tier_inputs,
)
from evalpipe.hygiene import build_structural_graph, load_and_clean_structure
from evalpipe.invariance import make_se3_permuted_bundle
from evalpipe.manifests import compute_sha256, load_manifest
from evalpipe.models import BenchmarkEntry, TierManifest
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
    # stratum & archetype MUST NOT leak into exported inputs
    assert "stratum" not in obj
    assert "archetype" not in obj
    n = obj["n_residues"]
    assert n == 36
    assert obj["orthosteric_keys"] == []
    assert obj["seed_regime"] == "unseeded"
    # Complete structural/SIFTS/graph parity fields
    assert obj["method"] == "X-RAY DIFFRACTION"
    assert obj["resolution_A"] == pytest.approx(1.8)
    assert obj["chains"] == ["A"]
    assert len(obj["uniprot_ids"]) == n
    assert len(obj["canonical_seq_ids"]) == n
    assert len(obj["ca_b"]) == n
    assert isinstance(obj["heavy_atom_edge_count"], int)
    assert isinstance(obj["edge_class_counts"], dict)
    assert len(obj["residue_comps"]) == n
    assert len(obj["sequence"]) == n
    assert obj["sequence"] == "A" * n
    assert len(obj["cb_coords"]) == n
    assert len(obj["ca_neighbors_10a"]) == n
    assert len(obj["heavy_atoms"]) == n
    assert len(obj["heavy_atoms"][0]) == 5  # N, CA, C, O, CB
    assert len(obj["graph_edges"]) > 0
    # Each edge carries [i, j, weight, is_backbone, eps]
    assert len(obj["graph_edges"][0]) == 5
    assert isinstance(obj["eps_matrix"], dict)
    assert len(obj["eps_matrix"]) > 0

    # include_heavy_atoms=False omits heavy_atoms cleanly
    exp_compact = export_tier_inputs(
        tier="tier1_dev",
        output_dir=tmp_path / "exp_compact",
        include_orthosteric_keys=False,
        include_heavy_atoms=False,
        base_dir=ws,
    )
    compact_obj = json.loads((exp_compact / "SYN1_POS.json").read_text(encoding="utf-8"))
    assert "heavy_atoms" not in compact_obj
    assert json.loads((exp_compact / "index.json").read_text(encoding="utf-8"))["include_heavy_atoms"] is False


def test_evaluate_predictions_seed_regime_invariance_and_offline_full_nulls(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Mandatory seed_regime/manifest_sha256/beta validation, no honor-system invariance, real probe verification."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path, with_secondary=True)
    exp_dir = export_tier_inputs(
        tier="tier1_dev",
        output_dir=tmp_path / "exp",
        include_orthosteric_keys=False,
        with_invariance_probes=True,
        seed=42,
        base_dir=ws,
    )
    idx_doc = json.loads((exp_dir / "index.json").read_text(encoding="utf-8"))
    assert idx_doc["with_invariance_probes"] is True
    assert len(idx_doc["invariance_probes"]) == 2
    target_json = json.loads((exp_dir / "SYN1_POS.json").read_text(encoding="utf-8"))
    meta = SolverMetadata(
        solver_name="ext_unseeded",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    def _invariant_scores_and_cmat(doc: dict[str, Any]) -> tuple[list[float], list[list[float]]]:
        n_r = doc["n_residues"]
        w = np.zeros((n_r, n_r), dtype=np.float64)
        for i, j, wt, _, _ in doc["graph_edges"]:
            w[int(i), int(j)] = w[int(j), int(i)] = float(wt)
        sc = np.sum(w, axis=1)
        return [float(x) for x in sc], w.tolist()

    main_scores, main_cmat = _invariant_scores_and_cmat(target_json)
    pred_base = {
        "metadata": meta.model_dump(),
        "seed_regime": "seeded",  # inconsistent with uses_orthosteric_seed=False
        "manifest_sha256": target_json["manifest_sha256"],
        "beta": 0.5,
        "predictions": [
            {
                "target_id": "SYN1_POS",
                "residue_keys": target_json["residue_keys"],
                "residue_scores": main_scores,
                "connectivity_matrix": main_cmat,
                "runtime_sec": 0.42,
            }
        ],
    }

    # 1. Seed-regime mismatch & missing seed_regime both rejected
    p_bad_seed = tmp_path / "preds_bad_seed.json"
    p_bad_seed.write_text(json.dumps(pred_base), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed-regime inconsistency"):
        evaluate_predictions_file(p_bad_seed, tier="tier1_dev", base_dir=ws)

    p_no_seed = tmp_path / "preds_no_seed.json"
    p_no_seed.write_text(json.dumps({k: v for k, v in pred_base.items() if k != "seed_regime"}), encoding="utf-8")
    with pytest.raises(ValueError, match="seed_regime"):
        evaluate_predictions_file(p_no_seed, tier="tier1_dev", base_dir=ws)

    # 2. Manifest SHA-256 and beta mismatches rejected
    p_bad_sha = tmp_path / "preds_bad_sha.json"
    p_bad_sha.write_text(
        json.dumps({**pred_base, "seed_regime": "unseeded", "manifest_sha256": "0" * 64}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="manifest_sha256"):
        evaluate_predictions_file(p_bad_sha, tier="tier1_dev", base_dir=ws)

    p_bad_beta = tmp_path / "preds_bad_beta.json"
    p_bad_beta.write_text(json.dumps({**pred_base, "seed_regime": "unseeded", "beta": 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="beta"):
        evaluate_predictions_file(p_bad_beta, tier="tier1_dev", base_dir=ws)

    # 3. Honor-system self-attested invariance_check REJECTED under require_invariance=True & stripped otherwise
    p_honor = tmp_path / "preds_honor.json"
    p_honor.write_text(
        json.dumps(
            {
                **pred_base,
                "seed_regime": "unseeded",
                "invariance_check": {"passed": True, "max_abs_score_drift": 0.0},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Honor-system"):
        evaluate_predictions_file(p_honor, tier="tier1_dev", require_invariance=True, base_dir=ws)
    rep_unverified = evaluate_predictions_file(p_honor, tier="tier1_dev", require_invariance=False, base_dir=ws)
    assert rep_unverified.invariance_check is None

    # 4. Real invariance_predictions verified independently (scores + connectivity_matrix!)
    probe_preds_good = []
    probe_preds_broken_cmat = []
    for p_entry in idx_doc["invariance_probes"]:
        p_doc = json.loads((exp_dir / p_entry["file"]).read_text(encoding="utf-8"))
        assert "stratum" not in p_doc and "archetype" not in p_doc
        p_sc, p_cm = _invariant_scores_and_cmat(p_doc)
        probe_preds_good.append(
            {
                "probe_id": p_entry["probe_id"],
                "target_id": p_entry["target_id"],
                "rot_idx": p_entry["rot_idx"],
                "residue_keys": p_doc["residue_keys"],
                "residue_scores": p_sc,
                "connectivity_matrix": p_cm,
            }
        )
        # Broken connectivity matrix (index-dependent) with invariant 1D scores!
        n_r = p_doc["n_residues"]
        idx_arr = np.arange(n_r, dtype=np.float64)
        bad_cm = np.exp(-np.abs(idx_arr[:, None] - idx_arr[None, :]) / 4.0)
        np.fill_diagonal(bad_cm, 0.0)
        probe_preds_broken_cmat.append(
            {
                "probe_id": p_entry["probe_id"],
                "target_id": p_entry["target_id"],
                "rot_idx": p_entry["rot_idx"],
                "residue_keys": p_doc["residue_keys"],
                "residue_scores": p_sc,
                "connectivity_matrix": bad_cm.tolist(),
            }
        )

    p_good = tmp_path / "preds_good.json"
    p_good.write_text(
        json.dumps({**pred_base, "seed_regime": "unseeded", "invariance_predictions": probe_preds_good}),
        encoding="utf-8",
    )
    rep_ext = evaluate_predictions_file(p_good, tier="tier1_dev", mode="full", require_invariance=True, base_dir=ws)
    assert rep_ext.nulls_mode == "offline_omitted"
    assert rep_ext.invariance_check is not None
    assert rep_ext.invariance_check["passed"] is True
    assert rep_ext.invariance_check["verified_by_harness"] is True
    assert rep_ext.invariance_check["cmat_checked"] is True
    assert rep_ext.invariance_check["max_abs_cmat_drift"] <= 1e-12
    assert rep_ext.records[0].runtime_sec == pytest.approx(0.42)
    assert rep_ext.records[0].nulls["N1_maslov_sneppen"]["not_applicable_reason"] == "external_predictions_offline"

    # Broken probe connectivity_matrix MUST FAIL require_invariance=True
    p_bad_cm = tmp_path / "preds_bad_cm.json"
    p_bad_cm.write_text(
        json.dumps({**pred_base, "seed_regime": "unseeded", "invariance_predictions": probe_preds_broken_cmat}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="connectivity_matrix"):
        evaluate_predictions_file(p_bad_cm, tier="tier1_dev", require_invariance=True, base_dir=ws)


@pytest.mark.requires_structures
def test_export_inputs_zero_leakage_and_evaluate_predictions_parity(tmp_path: Path) -> None:
    export_dir = export_tier_inputs(tier="tier1_dev", output_dir=tmp_path / "exported", beta=1.0)
    index_data = json.loads((export_dir / "index.json").read_text(encoding="utf-8"))
    assert index_data["n_targets"] == 27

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
        json.dumps({"metadata": rnd.metadata.model_dump(), "seed_regime": "unseeded", "predictions": preds}),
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
        json.dumps({"metadata": rnd.metadata.model_dump(), "seed_regime": "unseeded", "predictions": preds[1:]}),
        encoding="utf-8",
    )
    rep_missing = evaluate_predictions_file(pred_missing, tier="tier1_dev", mode="fast", beta=1.0, seed=42)
    assert rep_missing.n_targets_total == 27
    assert rep_missing.n_failed == 1
    assert rep_missing.records[0].status == "failed_crash"
    assert rep_missing.records[0].pr_auc == 0.0
    assert rep_missing.records[0].auroc == 0.5


def test_exporter_list_probes_runtime_sanitization_and_hardware_two_stage_regressions(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Verify list probes, runtime_sec null/inf/neg sanitization, and offline hardware_two_stage checks."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    exp_dir = export_tier_inputs(
        tier="tier1_dev",
        output_dir=tmp_path / "exp_list_probes",
        include_orthosteric_keys=False,
        with_invariance_probes=True,
        seed=42,
        base_dir=ws,
    )
    idx_doc = json.loads((exp_dir / "index.json").read_text(encoding="utf-8"))
    t_doc = json.loads((exp_dir / "SYN1_POS.json").read_text(encoding="utf-8"))
    meta = SolverMetadata(
        solver_name="list_probe_det",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    # 1. List-format invariance_predictions with BOTH probe_id and target_id (rot_idx omitted) parses & passes!
    probes_no_rot = []
    for p_entry in idx_doc["invariance_probes"]:
        p_doc = json.loads((exp_dir / p_entry["file"]).read_text(encoding="utf-8"))
        probes_no_rot.append(
            {
                "probe_id": p_entry["probe_id"],
                "target_id": p_entry["target_id"],
                "residue_keys": p_doc["residue_keys"],
                "residue_scores": [float(int(k.split(":")[1])) for k in p_doc["residue_keys"]],
            }
        )
    p_list = tmp_path / "p_list.json"
    p_list.write_text(
        json.dumps(
            {
                "metadata": meta.model_dump(),
                "seed_regime": "unseeded",
                "predictions": [
                    {
                        "target_id": "SYN1_POS",
                        "residue_keys": t_doc["residue_keys"],
                        "residue_scores": [float(int(k.split(":")[1])) for k in t_doc["residue_keys"]],
                        "runtime_sec": None,  # null runtime_sec must not crash
                    }
                ],
                "invariance_predictions": probes_no_rot,
            }
        ),
        encoding="utf-8",
    )
    rep_list = evaluate_predictions_file(p_list, tier="tier1_dev", require_invariance=True, base_dir=ws)
    assert rep_list.invariance_check is not None and rep_list.invariance_check["passed"] is True
    assert rep_list.records[0].status == "ok"
    assert rep_list.records[0].runtime_sec == 0.0

    # 2. runtime_sec Infinity and negative values are rejected cleanly as failed_crash with runtime_sec == 0.0
    for raw_rt_json in ("Infinity", "-50.0"):
        p_bad_rt = tmp_path / f"p_rt_{raw_rt_json}.json"
        p_bad_rt.write_text(
            '{"metadata": '
            + meta.model_dump_json()
            + ', "seed_regime": "unseeded", "predictions": [{"target_id": "SYN1_POS", "residue_keys": '
            + json.dumps(t_doc["residue_keys"])
            + ', "residue_scores": '
            + json.dumps([float(i) for i in range(t_doc["n_residues"])])
            + f', "runtime_sec": {raw_rt_json}}}]}}',
            encoding="utf-8",
        )
        rep_rt = evaluate_predictions_file(p_bad_rt, tier="tier1_dev", base_dir=ws)
        assert rep_rt.records[0].status == "failed_crash"
        assert rep_rt.records[0].runtime_sec == 0.0
        assert math.isfinite(float(rep_rt.aggregate_summary["overall"]["mean_runtime_sec"]))

    # 3. Offline hardware_two_stage: malformed PreMeasurementArtifact must NOT crash when require_invariance=False,
    #    and unexpected connectivity_matrix on probe when main had None MUST fail with cmat_checked=True!
    q_meta = SolverMetadata(
        solver_name="list_probe_q",
        family="qpu",
        paradigm="quantum",
        taxonomy_group="quantum",
        track="C",
        uses_orthosteric_seed=False,
        invariance_mode="hardware_two_stage",
        quantum_execution_mode="noisy_simulator",
        hardware_tier="5A_NISQ",
        hardware_provenance={
            "backend_name": "ibm_mock",
            "shots_per_circuit": 4096,
            "n_qubits": 6,
            "n_1q_gates": 20,
            "n_2q_gates": 12,
            "depth_2q": 6,
            "gate_basis": "cx_rz",
        },
    )
    n_res = t_doc["n_residues"]
    p_bad_art = tmp_path / "p_bad_art.json"
    p_bad_art.write_text(
        json.dumps(
            {
                "metadata": q_meta.model_dump(),
                "seed_regime": "unseeded",
                "predictions": [
                    {
                        "target_id": "SYN1_POS",
                        "residue_keys": t_doc["residue_keys"],
                        "residue_scores": [float(i) for i in range(n_res)],
                    }
                ],
                "premeasurement_artifacts": {"SYN1_POS": {"artifact_kind": "INVALID_KIND"}},
                "invariance_predictions": [],
            }
        ),
        encoding="utf-8",
    )
    rep_bad_art = evaluate_predictions_file(p_bad_art, tier="tier1_dev", require_invariance=False, base_dir=ws)
    assert rep_bad_art.invariance_check is not None
    assert rep_bad_art.invariance_check["passed"] is False

    art_valid = {
        "artifact_kind": "hamiltonian_matrix",
        "unit_keys": ["B0", "B1"],
        "quadratic_matrix": [[0.0, -1.0], [-1.0, 0.0]],
    }
    rng = np.random.default_rng(1)
    base_sc = np.linspace(0.0, 1.0, n_res)
    q_probes = []
    for p_entry in idx_doc["invariance_probes"]:
        p_doc = json.loads((exp_dir / p_entry["file"]).read_text(encoding="utf-8"))
        q_probes.append(
            {
                "probe_id": p_entry["probe_id"],
                "target_id": p_entry["target_id"],
                "rot_idx": p_entry["rot_idx"],
                "residue_keys": p_doc["residue_keys"],
                "residue_scores": [float(base_sc[int(k.split(":")[1]) - 1]) for k in p_doc["residue_keys"]],
                "connectivity_matrix": np.ones((n_res, n_res)).tolist(),
                "premeasurement_artifact": art_valid,
            }
        )
    p_cmat_mm = tmp_path / "p_q_cm_mm.json"
    p_cmat_mm.write_text(
        json.dumps(
            {
                "metadata": q_meta.model_dump(),
                "seed_regime": "unseeded",
                "predictions": [
                    {
                        "target_id": "SYN1_POS",
                        "residue_keys": t_doc["residue_keys"],
                        "residue_scores": (base_sc + rng.normal(0, 0.001, n_res)).tolist(),
                        "connectivity_matrix": None,
                    }
                ],
                "premeasurement_artifacts": {"SYN1_POS": art_valid},
                "invariance_same_frame_repeats": {
                    "SYN1_POS": [
                        {
                            "residue_keys": t_doc["residue_keys"],
                            "residue_scores": (base_sc + rng.normal(0, 0.001, n_res)).tolist(),
                            "connectivity_matrix": None,
                        }
                        for _ in range(2)
                    ]
                },
                "invariance_predictions": q_probes,
            }
        ),
        encoding="utf-8",
    )
    rep_mm = evaluate_predictions_file(p_cmat_mm, tier="tier1_dev", require_invariance=False, base_dir=ws)
    assert rep_mm.invariance_check is not None
    assert rep_mm.invariance_check["passed"] is False
    assert rep_mm.invariance_check["cmat_checked"] is True
    with pytest.raises(ValueError, match="Inconsistent connectivity_matrix"):
        evaluate_predictions_file(p_cmat_mm, tier="tier1_dev", require_invariance=True, base_dir=ws)


def test_exporter_stage1_keys_beta_bool_and_monomeric_asm_probes(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Verify stage1 summary keys, bool beta rejection, and monomeric assembly probe deduplication."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    exp_dir = export_tier_inputs(
        "tier1_dev",
        output_dir=tmp_path / "exp_stage1",
        beta=1.0,
        include_orthosteric_keys=False,
        with_invariance_probes=True,
        seed=42,
        base_dir=ws,
    )
    idx_doc = json.loads((exp_dir / "index.json").read_text(encoding="utf-8"))
    t_doc = json.loads((exp_dir / idx_doc["targets"][0]["file"]).read_text(encoding="utf-8"))
    n_res = t_doc["n_residues"]

    # beta=True must be rejected even when expected_beta=1.0
    cls_meta = SolverMetadata(
        solver_name="cls_beta_bool",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )
    p_bool_beta = tmp_path / "p_bool_beta.json"
    p_bool_beta.write_text(
        json.dumps(
            {
                "metadata": cls_meta.model_dump(),
                "seed_regime": "unseeded",
                "beta": True,
                "predictions": [
                    {
                        "target_id": t_doc["target_id"],
                        "residue_keys": t_doc["residue_keys"],
                        "residue_scores": [float(i) for i in range(n_res)],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not bool"):
        evaluate_predictions_file(p_bool_beta, tier="tier1_dev", beta=1.0, require_invariance=False, base_dir=ws)

    # Offline hardware_two_stage stage1 summary includes artifact_kind & max_abs_artifact_drift
    q_meta = SolverMetadata(
        solver_name="q_hw_stage1_keys",
        family="qpu",
        paradigm="quantum",
        taxonomy_group="quantum",
        track="C",
        uses_orthosteric_seed=False,
        invariance_mode="hardware_two_stage",
        quantum_execution_mode="noisy_simulator",
        hardware_tier="5A_NISQ",
        hardware_provenance={
            "backend_name": "fake_ibm",
            "shots_per_circuit": 4096,
            "n_qubits": 4,
            "n_1q_gates": 12,
            "n_2q_gates": 16,
            "depth_2q": 8,
            "gate_basis": ["rz", "sx", "cx"],
        },
    )

    def _sc(keys: list[str], jitter: float) -> list[float]:
        return [int(k.split(":")[1]) / float(n_res) + jitter for k in keys]

    probes_hw = []
    for p_entry in idx_doc["invariance_probes"]:
        p_doc = json.loads((exp_dir / p_entry["file"]).read_text(encoding="utf-8"))
        probes_hw.append(
            {
                "probe_id": p_entry["probe_id"],
                "residue_keys": p_doc["residue_keys"],
                "residue_scores": _sc(p_doc["residue_keys"], 0.0005),
                "premeasurement_artifact": {
                    "artifact_kind": "ideal_expectation",
                    "unit_keys": p_doc["residue_keys"],
                    "ideal_scores": _sc(p_doc["residue_keys"], 0.0),
                },
            }
        )
    p_hw = tmp_path / "p_hw_ok.json"
    p_hw.write_text(
        json.dumps(
            {
                "metadata": q_meta.model_dump(),
                "seed_regime": "unseeded",
                "beta": 1.0,
                "predictions": [
                    {
                        "target_id": t_doc["target_id"],
                        "residue_keys": t_doc["residue_keys"],
                        "residue_scores": _sc(t_doc["residue_keys"], 0.0),
                    }
                ],
                "premeasurement_artifacts": {
                    t_doc["target_id"]: {
                        "artifact_kind": "ideal_expectation",
                        "unit_keys": t_doc["residue_keys"],
                        "ideal_scores": _sc(t_doc["residue_keys"], 0.0),
                    }
                },
                "invariance_same_frame_repeats": {
                    t_doc["target_id"]: [
                        {"residue_keys": t_doc["residue_keys"], "residue_scores": _sc(t_doc["residue_keys"], 0.001)},
                        {"residue_keys": t_doc["residue_keys"], "residue_scores": _sc(t_doc["residue_keys"], -0.001)},
                    ]
                },
                "invariance_predictions": probes_hw,
            }
        ),
        encoding="utf-8",
    )
    rep_hw = evaluate_predictions_file(p_hw, tier="tier1_dev", beta=1.0, require_invariance=True, base_dir=ws)
    assert rep_hw.invariance_check is not None
    assert rep_hw.invariance_check["passed"] is True
    s1 = rep_hw.invariance_check["per_target"][0]["stage1"]
    assert s1["artifact_kind"] == "ideal_expectation"
    assert s1["max_abs_artifact_drift"] == pytest.approx(0.0, abs=1e-12)

    # Multiple monomeric _asm entries only select the first monomeric _asm probe
    def _mk_entry(tid: str, cif_p: str, chains: list[str]) -> BenchmarkEntry:
        return BenchmarkEntry(
            target_id=tid,
            tier="tier1_dev",
            stratum="preformed",
            archetype="compact_globular",
            uniprot_id="P00001",
            apo_pdb="1AAA",
            apo_chains=chains,
            apo_cif_path=cif_p,
            apo_resolution_A=2.0,
            orthosteric_residues=["A:1"],
            allosteric_residues=["A:10"],
            n_residues_apo=20,
        )

    entries = [
        _mk_entry("M_ASM1", "data/structures/pdb_00001aaa_asm1.cif", ["A"]),
        _mk_entry("M_ASM2", "data/structures/pdb_00002aaa_asm1.cif", ["A"]),
        _mk_entry("OLIGO", "data/structures/pdb_00003aaa.cif", ["A", "B"]),
    ]
    assert _select_invariance_probe_indices(entries, [["A"], ["A"], ["A", "B"]]) == [0, 2]


def test_offline_invariance_invalid_main_alignment_no_crash(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Invalid main prediction residue_keys fails invariance cleanly without crashing when require_invariance=False."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    sha = compute_sha256(ws / "data" / "benchmarks" / "tier1_dev.json")
    t_id = json.loads((ws / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8"))["entries"][0][
        "target_id"
    ]

    # 1. strict_deterministic branch
    p_det = tmp_path / "preds_bad_det.json"
    p_det.write_text(
        json.dumps(
            {
                "metadata": RandomNoiseSolver().metadata.model_dump(),
                "seed_regime": "unseeded",
                "manifest_sha256": sha,
                "beta": 0.5,
                "predictions": [{"target_id": t_id, "residue_keys": ["WRONG:1"], "residue_scores": [0.5]}],
                "invariance_predictions": [],
            }
        ),
        encoding="utf-8",
    )
    rep_det = evaluate_predictions_file(p_det, tier="tier1_dev", require_invariance=False, base_dir=ws)
    assert rep_det.records[0].status == "failed_crash"
    assert rep_det.invariance_check is not None
    assert rep_det.invariance_check["passed"] is False
    assert rep_det.invariance_check["reason"] == "invalid_main_prediction"
    assert rep_det.invariance_check["per_target"][0]["reason"] == "invalid_main_prediction"
    with pytest.raises(ValueError, match="Offline SE\\(3\\)\\+permutation invariance verification failed"):
        evaluate_predictions_file(p_det, tier="tier1_dev", require_invariance=True, base_dir=ws)

    # 2. hardware_two_stage branch
    hw_meta = SolverMetadata(
        solver_name="hw_bad_main",
        family="qpu",
        paradigm="quantum",
        taxonomy_group="quantum",
        track="C",
        uses_orthosteric_seed=False,
        invariance_mode="hardware_two_stage",
        quantum_execution_mode="annealer",
        hardware_tier="annealer_qpu",
        hardware_provenance={"backend_name": "dw_mock", "num_reads": 2000},
    )
    p_hw = tmp_path / "preds_bad_hw.json"
    p_hw.write_text(
        json.dumps(
            {
                "metadata": hw_meta.model_dump(),
                "seed_regime": "unseeded",
                "manifest_sha256": sha,
                "beta": 0.5,
                "predictions": [{"target_id": t_id, "residue_keys": ["WRONG:1"], "residue_scores": [0.5]}],
                "invariance_predictions": [],
            }
        ),
        encoding="utf-8",
    )
    rep_hw = evaluate_predictions_file(p_hw, tier="tier1_dev", require_invariance=False, base_dir=ws)
    assert rep_hw.records[0].status == "failed_crash"
    assert rep_hw.invariance_check is not None
    assert rep_hw.invariance_check["passed"] is False
    assert rep_hw.invariance_check["reason"] == "invalid_main_prediction"
    assert rep_hw.invariance_check["per_target"][0]["reason"] == "invalid_main_prediction"


def test_offline_invariance_nonfinite_drift_emits_none(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Float64 overflow drift in strict_deterministic offline invariance emits None (not 0.0)."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    manifest = load_manifest(ws / "data" / "benchmarks" / "tier1_dev.json")
    entry = manifest.entries[0]
    struct = load_and_clean_structure(ws / entry.apo_cif_path, chains=entry.apo_chains)
    graph = build_structural_graph(struct, beta=0.5)
    keys = [r.key for r in struct.residues]
    n = len(keys)
    xf0, _, _, _ = make_se3_permuted_bundle(struct, graph, seed=42, rot_idx=0)
    xf0_keys = [r.key for r in xf0.residues]
    meta = SolverMetadata(
        solver_name="det_ovf",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )

    # 1. Score drift overflow (-1e308 vs +1e308) -> max_abs_score_drift is None (never 0.0)
    main_sc_ov = SolverOutput(
        target_id=entry.target_id,
        residue_keys=keys,
        residue_scores=[-1e308] + [0.0] * (n - 1),
        metadata=meta,
    )
    res_sc = _verify_offline_invariance_predictions(
        {
            "invariance_predictions": [
                {
                    "probe_id": f"{entry.target_id}__rot0",
                    "residue_keys": xf0_keys,
                    "residue_scores": [1e308 if k == keys[0] else 0.0 for k in xf0_keys],
                }
            ]
        },
        meta,
        entries=[entry],
        structures_by_id={entry.target_id: struct},
        graphs_by_id={entry.target_id: graph},
        main_outputs_by_id={entry.target_id: main_sc_ov},
        seed=42,
        n_rotations=1,
    )
    assert res_sc["passed"] is False
    assert res_sc["max_abs_score_drift"] is None
    assert res_sc["per_target"][0]["max_abs_score_drift"] is None
    assert "Non-finite score drift" in str(res_sc["error"])
    json.dumps(res_sc, allow_nan=False)

    # 2. connectivity_matrix drift overflow -> max_abs_cmat_drift is None (never 0.0)
    cm_main = np.zeros((n, n), dtype=np.float64)
    cm_main[0, 1] = cm_main[1, 0] = -1e308
    cm_xf = np.zeros((n, n), dtype=np.float64)
    i0_xf = xf0_keys.index(keys[0])
    i1_xf = xf0_keys.index(keys[1])
    cm_xf[i0_xf, i1_xf] = cm_xf[i1_xf, i0_xf] = 1e308
    nondegen_scores = {k: float(i) for i, k in enumerate(keys)}
    main_cm_ov = SolverOutput(
        target_id=entry.target_id,
        residue_keys=keys,
        residue_scores=[nondegen_scores[k] for k in keys],
        connectivity_matrix=cm_main.tolist(),
        metadata=meta,
    )
    res_cm = _verify_offline_invariance_predictions(
        {
            "invariance_predictions": [
                {
                    "probe_id": f"{entry.target_id}__rot0",
                    "residue_keys": xf0_keys,
                    "residue_scores": [nondegen_scores[k] for k in xf0_keys],
                    "connectivity_matrix": cm_xf.tolist(),
                }
            ]
        },
        meta,
        entries=[entry],
        structures_by_id={entry.target_id: struct},
        graphs_by_id={entry.target_id: graph},
        main_outputs_by_id={entry.target_id: main_cm_ov},
        seed=42,
        n_rotations=1,
    )
    assert res_cm["passed"] is False
    assert res_cm["max_abs_cmat_drift"] is None
    assert res_cm["per_target"][0]["max_abs_cmat_drift"] is None
    assert res_cm["max_abs_score_drift"] == pytest.approx(0.0, abs=1e-12)
    assert "Non-finite connectivity_matrix drift" in str(res_cm["error"])
    json.dumps(res_cm, allow_nan=False)


def test_exporter_bigint_block_assignments_fails_closed_no_overflow_error(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """JSON block_assignments exceeding int64 bounds fail closed cleanly without OverflowError."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    manifest_path = ws / "data" / "benchmarks" / "tier1_dev.json"
    manifest = load_manifest(manifest_path)
    m_sha = compute_sha256(manifest_path)
    entry = manifest.entries[0]

    struct = load_and_clean_structure(ws / entry.apo_cif_path, chains=entry.apo_chains)
    keys = [r.key for r in struct.residues]
    n = len(keys)

    q_meta = SolverMetadata(
        solver_name="q_bigint_blocks",
        family="quantum",
        paradigm="quantum",
        taxonomy_group="quantum",
        track="C",
        uses_orthosteric_seed=False,
        invariance_mode="hardware_two_stage",
        quantum_execution_mode="noisy_simulator",
        hardware_tier="analog_qpu",
        hardware_provenance={"backend_name": "sim", "shots_per_circuit": 2000},
    )
    pred_file = ws / "preds_bigint.json"
    pred_file.write_text(
        json.dumps(
            {
                "metadata": q_meta.model_dump(),
                "seed_regime": "unseeded",
                "manifest_sha256": m_sha,
                "beta": 0.5,
                "predictions": [
                    {
                        "target_id": entry.target_id,
                        "residue_keys": keys,
                        "residue_scores": [float(i) for i in range(n)],
                        "block_assignments": [2**100] + [0] * (n - 1),
                    }
                ],
                "invariance_predictions": [],
            }
        ),
        encoding="utf-8",
    )

    rep = evaluate_predictions_file(pred_file, tier="tier1_dev", base_dir=ws)
    assert rep.records[0].status == "failed_crash"
    assert "int64" in str(rep.records[0].error_message)
    assert rep.invariance_check is not None
    assert rep.invariance_check["passed"] is False
    assert rep.invariance_check["reason"] == "invalid_main_prediction"
    assert rep.invariance_check["per_target"][0]["reason"] == "invalid_main_prediction"
    json.dumps(rep.model_dump(), allow_nan=False)


def test_exporter_duplicate_target_id_bool_blocks_and_small_scale_hw_invariance(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Verify E2E small-scale hardware invariance failure, bool block_assignments rejection, and duplicate target_id rejection."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    m_sha = compute_sha256(ws / "data" / "benchmarks" / "tier1_dev.json")
    tier_dir = export_tier_inputs(
        tier="tier1_dev",
        output_dir=ws / "exp_small_hw",
        with_invariance_probes=True,
        seed=42,
        base_dir=ws,
    )
    t_payload = json.loads((tier_dir / "SYN1_POS.json").read_text(encoding="utf-8"))
    p0_payload = json.loads((tier_dir / "invariance_probes" / "SYN1_POS__rot0.json").read_text(encoding="utf-8"))
    p1_payload = json.loads((tier_dir / "invariance_probes" / "SYN1_POS__rot1.json").read_text(encoding="utf-8"))
    rkeys = t_payload["residue_keys"]

    # 1. hardware_two_stage with 1e-13 scores and 100x SE(3) violation MUST fail require_invariance=True
    rng = np.random.default_rng(1)
    base_by_k = {k: (1.0 + 0.5 * i) * 1e-13 for i, k in enumerate(rkeys)}

    def _sc(keys_seq: list[str], mult: float = 1.0) -> list[float]:
        return [base_by_k[k] * mult * (1.0 + float(rng.normal(0.0, 1e-3))) for k in keys_seq]

    q_meta = {
        "solver_name": "hw_small_scale",
        "family": "quantum",
        "paradigm": "quantum",
        "taxonomy_group": "quantum",
        "track": "C",
        "uses_orthosteric_seed": True,
        "invariance_mode": "hardware_two_stage",
        "quantum_execution_mode": "noisy_simulator",
        "hardware_tier": "5A_NISQ",
        "hardware_provenance": {
            "backend_name": "fake_qpu",
            "shots_per_circuit": 4000,
            "n_qubits": 4,
            "n_1q_gates": 10,
            "n_2q_gates": 10,
            "depth_2q": 5,
            "gate_basis": "cx_rz",
        },
    }
    art = {
        "artifact_kind": "ideal_expectation",
        "unit_keys": rkeys,
        "ideal_scores": [base_by_k[k] for k in rkeys],
    }
    hw_file = ws / "hw_small_100x.json"
    hw_file.write_text(
        json.dumps(
            {
                "metadata": q_meta,
                "seed_regime": "seeded",
                "manifest_sha256": m_sha,
                "beta": 0.5,
                "predictions": [{"target_id": "SYN1_POS", "residue_keys": rkeys, "residue_scores": _sc(rkeys, 1.0)}],
                "premeasurement_artifacts": {"SYN1_POS": art},
                "invariance_same_frame_repeats": {
                    "SYN1_POS": [
                        {"residue_keys": rkeys, "residue_scores": _sc(rkeys, 1.0)},
                        {"residue_keys": rkeys, "residue_scores": _sc(rkeys, 1.0)},
                    ]
                },
                "invariance_predictions": [
                    {
                        "probe_id": "SYN1_POS__rot0",
                        "target_id": "SYN1_POS",
                        "rot_idx": 0,
                        "residue_keys": p0_payload["residue_keys"],
                        "residue_scores": _sc(p0_payload["residue_keys"], 100.0),
                        "premeasurement_artifact": art,
                    },
                    {
                        "probe_id": "SYN1_POS__rot1",
                        "target_id": "SYN1_POS",
                        "rot_idx": 1,
                        "residue_keys": p1_payload["residue_keys"],
                        "residue_scores": _sc(p1_payload["residue_keys"], 100.0),
                        "premeasurement_artifact": art,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Offline SE\\(3\\)\\+permutation invariance verification failed"):
        evaluate_predictions_file(hw_file, tier="tier1_dev", mode="fast", require_invariance=True, base_dir=ws)

    # 2. bool block_assignments in offline JSON fails closed (status="failed_crash")
    det_meta = {
        "solver_name": "bool_blocks_solver",
        "family": "test",
        "paradigm": "classical_physics",
        "taxonomy_group": "classical",
        "track": "A",
        "uses_orthosteric_seed": False,
    }
    bool_file = ws / "bool_blocks.json"
    bool_file.write_text(
        json.dumps(
            {
                "metadata": det_meta,
                "seed_regime": "unseeded",
                "manifest_sha256": m_sha,
                "beta": 0.5,
                "predictions": [
                    {
                        "target_id": "SYN1_POS",
                        "residue_keys": rkeys,
                        "residue_scores": [1.0 if i % 2 == 0 else 0.1 for i in range(len(rkeys))],
                        "block_assignments": [i % 2 == 0 for i in range(len(rkeys))],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_bool = evaluate_predictions_file(bool_file, tier="tier1_dev", mode="fast", base_dir=ws)
    assert rep_bool.records[0].status == "failed_crash"
    assert rep_bool.records[0].coarse_oracle_ceiling_pr_auc is None

    # 3. duplicate target_id in offline predictions JSON raises ValueError
    dup_file = ws / "dup_tid.json"
    dup_file.write_text(
        json.dumps(
            {
                "metadata": det_meta,
                "seed_regime": "unseeded",
                "manifest_sha256": m_sha,
                "beta": 0.5,
                "predictions": [
                    {"target_id": "SYN1_POS", "residue_keys": rkeys, "residue_scores": [0.1] * len(rkeys)},
                    {"target_id": "SYN1_POS", "residue_keys": rkeys, "residue_scores": [0.9] * len(rkeys)},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate target_id"):
        evaluate_predictions_file(dup_file, tier="tier1_dev", mode="fast", base_dir=ws)


def test_offline_invariance_duplicate_and_strict_rot_rep_idx(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Offline invariance verification rejects duplicate (target_id, rot_idx)/(target_id, rep_idx) and bool/float/neg/non-digit indices."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    m_path = ws / "data" / "benchmarks" / "tier1_dev.json"
    m_sha = compute_sha256(m_path)
    exp_dir = export_tier_inputs(
        tier="tier1_dev", output_dir=ws / "exp_rot_idx", with_invariance_probes=True, seed=42, base_dir=ws
    )
    t_doc = json.loads((exp_dir / "SYN1_POS.json").read_text(encoding="utf-8"))
    p0_doc = json.loads((exp_dir / "invariance_probes" / "SYN1_POS__rot0.json").read_text(encoding="utf-8"))
    p1_doc = json.loads((exp_dir / "invariance_probes" / "SYN1_POS__rot1.json").read_text(encoding="utf-8"))
    rkeys = t_doc["residue_keys"]
    val_by_k = {k: float(i) * 0.1 for i, k in enumerate(rkeys)}
    base_meta = {
        "solver_name": "offline_inv_rot_solver",
        "family": "test",
        "paradigm": "classical_physics",
        "taxonomy_group": "classical",
        "track": "A",
        "uses_orthosteric_seed": False,
    }
    good_p0 = {
        "target_id": "SYN1_POS",
        "rot_idx": 0,
        "residue_keys": p0_doc["residue_keys"],
        "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
    }
    bad_p0 = {
        "target_id": "SYN1_POS",
        "rot_idx": 0,
        "residue_keys": p0_doc["residue_keys"],
        "residue_scores": [999.0] * len(rkeys),
    }
    good_p1 = {
        "target_id": "SYN1_POS",
        "rot_idx": 1,
        "residue_keys": p1_doc["residue_keys"],
        "residue_scores": [val_by_k[k] for k in p1_doc["residue_keys"]],
    }

    def _write_pred(name: str, inv_preds: Any, **extra: Any) -> Path:
        p = ws / f"{name}.json"
        doc = {
            "metadata": extra.pop("metadata", base_meta),
            "seed_regime": extra.pop("seed_regime", "unseeded"),
            "manifest_sha256": m_sha,
            "beta": 0.5,
            "predictions": [
                {
                    "target_id": "SYN1_POS",
                    "residue_keys": rkeys,
                    "residue_scores": [val_by_k[k] for k in rkeys],
                }
            ],
            "invariance_predictions": inv_preds,
            **extra,
        }
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    # 1. Duplicate (target_id, rot_idx=0) in list (bad followed by good) MUST raise ValueError
    with pytest.raises(ValueError, match="Duplicate invariance_predictions"):
        evaluate_predictions_file(
            _write_pred("dup_list", [bad_p0, good_p0, good_p1]),
            tier="tier1_dev",
            require_invariance=True,
            base_dir=ws,
        )

    # 2. Duplicate (target_id, rot_idx=0) via dict with two keys targeting same rot_idx MUST raise ValueError
    with pytest.raises(ValueError, match="Duplicate invariance_predictions"):
        evaluate_predictions_file(
            _write_pred("dup_dict", {"k0a": bad_p0, "k0b": good_p0, "k1": good_p1}),
            tier="tier1_dev",
            require_invariance=True,
            base_dir=ws,
        )

    # 3. bool, float, negative, and string rot_idx values MUST raise ValueError
    for label, bad_rot in (
        ("bool_false", False),
        ("bool_true", True),
        ("float_nonint", 0.9),
        ("float_zero", 0.0),
        ("neg_int", -1),
        ("str_bad", "abc"),
        ("str_digit", "0"),
    ):
        p_bad = _write_pred(f"rot_{label}", [{**good_p0, "rot_idx": bad_rot}, good_p1])
        with pytest.raises(ValueError, match="rot_idx"):
            evaluate_predictions_file(p_bad, tier="tier1_dev", require_invariance=True, base_dir=ws)

    # 4. Non-digit string key suffix in dict mode MUST raise ValueError
    with pytest.raises(ValueError, match="rot"):
        evaluate_predictions_file(
            _write_pred(
                "bad_key_suffix",
                {
                    "SYN1_POS__rotbad": {
                        "target_id": "SYN1_POS",
                        "residue_keys": p0_doc["residue_keys"],
                        "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
                    }
                },
            ),
            tier="tier1_dev",
            require_invariance=True,
            base_dir=ws,
        )

    # 5. hardware_two_stage: duplicate rep_idx and bool/float/negative rep_idx MUST raise ValueError
    q_meta = {
        "solver_name": "hw_rep_idx_solver",
        "family": "test",
        "paradigm": "quantum",
        "taxonomy_group": "quantum",
        "track": "C",
        "uses_orthosteric_seed": False,
        "quantum_execution_mode": "noisy_simulator",
        "hardware_tier": "5A_NISQ",
        "invariance_mode": "hardware_two_stage",
        "hardware_provenance": {
            "backend_name": "sim_mock",
            "shots_per_circuit": 2000,
            "n_qubits": 4,
            "n_1q_gates": 8,
            "n_2q_gates": 4,
            "depth_2q": 3,
            "gate_basis": "cx_rz",
        },
    }
    art = {
        "artifact_kind": "ideal_expectation",
        "unit_keys": rkeys,
        "ideal_scores": [val_by_k[k] for k in rkeys],
    }
    hw_probes = [{**good_p0, "premeasurement_artifact": art}, {**good_p1, "premeasurement_artifact": art}]
    rep_good = {"residue_keys": rkeys, "residue_scores": [val_by_k[k] for k in rkeys]}

    with pytest.raises(ValueError, match="Duplicate invariance_same_frame_repeats"):
        evaluate_predictions_file(
            _write_pred(
                "hw_dup_rep",
                hw_probes,
                metadata=q_meta,
                premeasurement_artifacts={"SYN1_POS": art},
                invariance_same_frame_repeats={"SYN1_POS": [{**rep_good, "rep_idx": 0}, {**rep_good, "rep_idx": 0}]},
            ),
            tier="tier1_dev",
            require_invariance=True,
            base_dir=ws,
        )

    for label, bad_rep in (("bool", False), ("float", 0.5), ("neg", -1), ("str", "zero")):
        with pytest.raises(ValueError, match="rep_idx"):
            evaluate_predictions_file(
                _write_pred(
                    f"hw_bad_rep_{label}",
                    hw_probes,
                    metadata=q_meta,
                    premeasurement_artifacts={"SYN1_POS": art},
                    invariance_same_frame_repeats={
                        "SYN1_POS": [{**rep_good, "rep_idx": bad_rep}, {**rep_good, "rep_idx": 1}]
                    },
                ),
                tier="tier1_dev",
                require_invariance=True,
                base_dir=ws,
            )


def test_exporter_strict_bool_provenance_null_target_id_and_dup_repeat_keys(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Strict bool provenance check, target_id=None handling, and duplicate stripped keys rejection."""
    meta_seeded = SolverMetadata(
        solver_name="prov_seeded",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=True,
    )
    meta_unseeded = meta_seeded.model_copy(update={"solver_name": "prov_unseeded", "uses_orthosteric_seed": False})

    # Valid provenance returns None cleanly
    assert (
        validate_external_predictions_provenance(
            {"seed_regime": "seeded", "include_orthosteric_keys": True},
            meta_seeded,
            expected_manifest_sha=None,
            expected_beta=None,
            require_invariance=False,
        )
        is None
    )

    # 1. String/int coercion on include_orthosteric_keys / used_orthosteric_keys MUST raise ValueError
    for bool_key in ("include_orthosteric_keys", "used_orthosteric_keys"):
        for bad_flag in ("false", "true", 0, 1):
            with pytest.raises(ValueError, match=bool_key):
                validate_external_predictions_provenance(
                    {"seed_regime": "seeded", bool_key: bad_flag},
                    meta_seeded,
                    expected_manifest_sha=None,
                    expected_beta=None,
                    require_invariance=False,
                )
            with pytest.raises(ValueError, match=bool_key):
                validate_external_predictions_provenance(
                    {"seed_regime": "unseeded", bool_key: bad_flag},
                    meta_unseeded,
                    expected_manifest_sha=None,
                    expected_beta=None,
                    require_invariance=False,
                )

    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    m_sha = compute_sha256(ws / "data" / "benchmarks" / "tier1_dev.json")
    exp_dir = export_tier_inputs(
        tier="tier1_dev", output_dir=ws / "exp_prov", with_invariance_probes=True, seed=42, base_dir=ws
    )
    t_doc = json.loads((exp_dir / "SYN1_POS.json").read_text(encoding="utf-8"))
    p0_doc = json.loads((exp_dir / "invariance_probes" / "SYN1_POS__rot0.json").read_text(encoding="utf-8"))
    p1_doc = json.loads((exp_dir / "invariance_probes" / "SYN1_POS__rot1.json").read_text(encoding="utf-8"))
    rkeys = t_doc["residue_keys"]
    val_by_k = {k: float(i) * 0.1 for i, k in enumerate(rkeys)}
    base_meta = meta_unseeded.model_dump()

    def _write_pred(name: str, inv_preds: Any, **extra: Any) -> Path:
        p = ws / f"{name}.json"
        doc = {
            "metadata": extra.pop("metadata", base_meta),
            "seed_regime": extra.pop("seed_regime", "unseeded"),
            "manifest_sha256": m_sha,
            "beta": 0.5,
            "predictions": [
                {
                    "target_id": "SYN1_POS",
                    "residue_keys": rkeys,
                    "residue_scores": [val_by_k[k] for k in rkeys],
                }
            ],
            "invariance_predictions": inv_preds,
            **extra,
        }
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    # 2. target_id=None with valid probe_id derives target_id cleanly (never "None")
    p_null_ok = _write_pred(
        "null_tid_with_probe",
        [
            {
                "probe_id": "SYN1_POS__rot0",
                "target_id": None,
                "rot_idx": 0,
                "residue_keys": p0_doc["residue_keys"],
                "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
            },
            {
                "probe_id": "SYN1_POS__rot1",
                "target_id": None,
                "rot_idx": 1,
                "residue_keys": p1_doc["residue_keys"],
                "residue_scores": [val_by_k[k] for k in p1_doc["residue_keys"]],
            },
        ],
    )
    rep_ok = evaluate_predictions_file(p_null_ok, tier="tier1_dev", require_invariance=True, base_dir=ws)
    assert rep_ok.invariance_check is not None and rep_ok.invariance_check["passed"] is True

    # target_id=None WITHOUT probe_id, and non-str target_id=123, MUST raise ValueError
    p_null_bad = _write_pred(
        "null_tid_no_probe",
        [
            {
                "target_id": None,
                "rot_idx": 0,
                "residue_keys": p0_doc["residue_keys"],
                "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
            }
        ],
    )
    with pytest.raises(ValueError, match="target_id"):
        evaluate_predictions_file(p_null_bad, tier="tier1_dev", require_invariance=True, base_dir=ws)

    p_int_tid = _write_pred(
        "int_tid",
        [
            {
                "target_id": 123,
                "rot_idx": 0,
                "residue_keys": p0_doc["residue_keys"],
                "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
            }
        ],
    )
    with pytest.raises(ValueError, match="target_id"):
        evaluate_predictions_file(p_int_tid, tier="tier1_dev", require_invariance=True, base_dir=ws)

    # 3. Duplicate whitespace-padded keys in invariance_predictions dict and invariance_same_frame_repeats MUST raise ValueError
    p_dup_dict_ws = _write_pred(
        "dup_dict_ws",
        {
            "SYN1_POS__rot0": {
                "residue_keys": p0_doc["residue_keys"],
                "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
            },
            " SYN1_POS__rot0 ": {
                "residue_keys": p0_doc["residue_keys"],
                "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
            },
        },
    )
    with pytest.raises(ValueError, match="Duplicate invariance_predictions"):
        evaluate_predictions_file(p_dup_dict_ws, tier="tier1_dev", require_invariance=True, base_dir=ws)

    q_meta = {
        "solver_name": "hw_ws_dup_solver",
        "family": "test",
        "paradigm": "quantum",
        "taxonomy_group": "quantum",
        "track": "C",
        "uses_orthosteric_seed": False,
        "quantum_execution_mode": "noisy_simulator",
        "hardware_tier": "5A_NISQ",
        "invariance_mode": "hardware_two_stage",
        "hardware_provenance": {
            "backend_name": "sim_mock",
            "shots_per_circuit": 2000,
            "n_qubits": 4,
            "n_1q_gates": 8,
            "n_2q_gates": 4,
            "depth_2q": 3,
            "gate_basis": "cx_rz",
        },
    }
    art = {
        "artifact_kind": "ideal_expectation",
        "unit_keys": rkeys,
        "ideal_scores": [val_by_k[k] for k in rkeys],
    }
    hw_probes = [
        {
            "target_id": "SYN1_POS",
            "rot_idx": 0,
            "residue_keys": p0_doc["residue_keys"],
            "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]],
            "premeasurement_artifact": art,
        },
        {
            "target_id": "SYN1_POS",
            "rot_idx": 1,
            "residue_keys": p1_doc["residue_keys"],
            "residue_scores": [val_by_k[k] for k in p1_doc["residue_keys"]],
            "premeasurement_artifact": art,
        },
    ]
    rep_item = {"residue_keys": rkeys, "residue_scores": [val_by_k[k] for k in rkeys]}
    p_dup_rep_ws = _write_pred(
        "dup_rep_ws",
        hw_probes,
        metadata=q_meta,
        premeasurement_artifacts={"SYN1_POS": art},
        invariance_same_frame_repeats={
            "SYN1_POS": [rep_item, rep_item],
            " SYN1_POS ": [rep_item, rep_item],
        },
    )
    with pytest.raises(ValueError, match="Duplicate invariance_same_frame_repeats"):
        evaluate_predictions_file(p_dup_rep_ws, tier="tier1_dev", require_invariance=True, base_dir=ws)


def test_exporter_duplicate_json_keys_and_strict_predictions_list(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Duplicate JSON object keys and malformed/bool/whitespace-dup predictions fail closed."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    m_sha = compute_sha256(ws / "data" / "benchmarks" / "tier1_dev.json")
    exp_dir = export_tier_inputs(
        tier="tier1_dev", output_dir=ws / "exp_dup_json", with_invariance_probes=True, seed=42, base_dir=ws
    )
    t_doc = json.loads((exp_dir / "SYN1_POS.json").read_text(encoding="utf-8"))
    p0_doc = json.loads((exp_dir / "invariance_probes" / "SYN1_POS__rot0.json").read_text(encoding="utf-8"))
    p1_doc = json.loads((exp_dir / "invariance_probes" / "SYN1_POS__rot1.json").read_text(encoding="utf-8"))
    rkeys = t_doc["residue_keys"]
    val_by_k = {k: float(i) * 0.1 for i, k in enumerate(rkeys)}
    meta = SolverMetadata(
        solver_name="dup_json_solver",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )

    # 1. Duplicate JSON object key shadowing a failing invariance probe or conflicting provenance -> ValueError
    bad_rot0 = json.dumps({"residue_keys": p0_doc["residue_keys"], "residue_scores": [999.0] * len(rkeys)})
    good_rot0 = json.dumps(
        {"residue_keys": p0_doc["residue_keys"], "residue_scores": [val_by_k[k] for k in p0_doc["residue_keys"]]}
    )
    good_rot1 = json.dumps(
        {"residue_keys": p1_doc["residue_keys"], "residue_scores": [val_by_k[k] for k in p1_doc["residue_keys"]]}
    )
    raw_dup_inv = (
        '{"metadata": '
        + meta.model_dump_json()
        + ', "seed_regime": "unseeded"'
        + f', "manifest_sha256": "{m_sha}", "beta": 0.5'
        + ', "predictions": ['
        + json.dumps({"target_id": "SYN1_POS", "residue_keys": rkeys, "residue_scores": [val_by_k[k] for k in rkeys]})
        + '], "invariance_predictions": {'
        + f'"SYN1_POS__rot0": {bad_rot0}, "SYN1_POS__rot0": {good_rot0}, "SYN1_POS__rot1": {good_rot1}'
        + "}}"
    )
    p_dup_inv = ws / "dup_inv.json"
    p_dup_inv.write_text(raw_dup_inv, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        evaluate_predictions_file(p_dup_inv, tier="tier1_dev", require_invariance=True, base_dir=ws)

    raw_dup_prov = (
        '{"metadata": '
        + meta.model_dump_json()
        + ', "seed_regime": "seeded", "seed_regime": "unseeded"'
        + f', "manifest_sha256": "{m_sha}", "beta": 0.5'
        + ', "predictions": ['
        + json.dumps({"target_id": "SYN1_POS", "residue_keys": rkeys, "residue_scores": [val_by_k[k] for k in rkeys]})
        + "]}"
    )
    p_dup_prov = ws / "dup_prov.json"
    p_dup_prov.write_text(raw_dup_prov, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        evaluate_predictions_file(p_dup_prov, tier="tier1_dev", require_invariance=False, base_dir=ws)

    # 2. Non-dict elements, None, bool/empty/int target_id, and whitespace-padded duplicates fail closed
    bad_pred_lists: list[tuple[str, list[Any]]] = [
        ("int_elem", [12345]),
        ("none_elem", [None]),
        ("bool_tid", [{"target_id": True, "residue_keys": rkeys, "residue_scores": [0.0] * len(rkeys)}]),
        ("none_tid", [{"target_id": None, "residue_keys": rkeys, "residue_scores": [0.0] * len(rkeys)}]),
        ("blank_tid", [{"target_id": "   ", "residue_keys": rkeys, "residue_scores": [0.0] * len(rkeys)}]),
        (
            "ws_dup_tid",
            [
                {"target_id": " SYN1_POS ", "residue_keys": rkeys, "residue_scores": [999.0] * len(rkeys)},
                {"target_id": "SYN1_POS", "residue_keys": rkeys, "residue_scores": [val_by_k[k] for k in rkeys]},
            ],
        ),
    ]
    for label, preds in bad_pred_lists:
        p_bad = ws / f"bad_pred_{label}.json"
        p_bad.write_text(
            json.dumps(
                {
                    "metadata": meta.model_dump(),
                    "seed_regime": "unseeded",
                    "manifest_sha256": m_sha,
                    "beta": 0.5,
                    "predictions": preds,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            evaluate_predictions_file(p_bad, tier="tier1_dev", require_invariance=False, base_dir=ws)


def test_offline_degenerate_probe_target_fails_invariance(tmp_path: Path) -> None:
    """Offline evaluate_predictions_file fails closed when a designated probe target is failed_degenerate while non-degenerate targets exist."""
    root = tmp_path / "degen_probe"
    (root / "data" / "structures").mkdir(parents=True)
    (root / "data" / "benchmarks").mkdir(parents=True)

    def _write_cif(path: Path, pdb_id: str, shift: float) -> None:
        lines = [
            f"data_{pdb_id}",
            f"_entry.id {pdb_id}",
            "_exptl.method 'X-RAY DIFFRACTION'",
            "_refine.ls_d_res_high 1.8",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_PDB_model_num",
        ]
        aid = 1
        for i in range(20):
            x = 3.8 * i + shift
            y = 3.0 * math.sin(i * 0.7)
            z = 3.0 * math.cos(i * 0.7)
            lines.append(f"ATOM {aid} C CA . ALA A {i + 1} ? {x:.3f} {y:.3f} {z:.3f} 1.00 15.00 1")
            aid += 1
            lines.append(f"ATOM {aid} C CB . ALA A {i + 1} ? {x:.3f} {y + 1.5:.3f} {z:.3f} 1.00 15.00 1")
            aid += 1
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_cif(root / "data" / "structures" / "t1.cif", "T1AA", 0.0)
    _write_cif(root / "data" / "structures" / "t2.cif", "T2BB", 5.0)
    manifest = TierManifest(
        tier="tier1_dev",
        created_utc="2026-01-01T00:00:00Z",
        n_entries=2,
        entries=[
            BenchmarkEntry(
                target_id="t1",
                tier="tier1_dev",
                stratum="preformed",
                archetype="compact_globular",
                uniprot_id="P1",
                apo_pdb="T1AA",
                apo_chains=["A"],
                apo_cif_path="data/structures/t1.cif",
                apo_resolution_A=1.8,
                orthosteric_residues=["A:1", "A:2"],
                allosteric_residues=["A:17", "A:18", "A:19"],
                n_residues_apo=20,
            ),
            BenchmarkEntry(
                target_id="t2",
                tier="tier1_dev",
                stratum="preformed",
                archetype="compact_globular",
                uniprot_id="P2",
                apo_pdb="T2BB",
                apo_chains=["A"],
                apo_cif_path="data/structures/t2.cif",
                apo_resolution_A=1.8,
                orthosteric_residues=["A:1", "A:2"],
                allosteric_residues=["A:17", "A:18", "A:19"],
                n_residues_apo=20,
            ),
        ],
    )
    m_path = root / "data" / "benchmarks" / "tier1_dev.json"
    m_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    m_sha = compute_sha256(m_path)
    (root / "data" / "benchmarks" / "manifest_hashes.json").write_text(
        json.dumps({"files": {"data/benchmarks/tier1_dev.json": m_sha}}, indent=2),
        encoding="utf-8",
    )

    exp_dir = export_tier_inputs(
        tier="tier1_dev",
        output_dir=root / "exported",
        include_orthosteric_keys=False,
        with_invariance_probes=True,
        base_dir=root,
    )
    idx_doc = json.loads((exp_dir / "index.json").read_text(encoding="utf-8"))
    preds = []
    for t_info in idx_doc["targets"]:
        tdoc = json.loads((exp_dir / t_info["file"]).read_text(encoding="utf-8"))
        sc = (
            [0.0] * len(tdoc["residue_keys"])
            if tdoc["target_id"] == "t1"
            else [float(pt[0]) for pt in tdoc["ca_coords"]]
        )
        preds.append({"target_id": tdoc["target_id"], "residue_keys": tdoc["residue_keys"], "residue_scores": sc})
    inv_preds = []
    for p_info in idx_doc["invariance_probes"]:
        pdoc = json.loads((exp_dir / p_info["file"]).read_text(encoding="utf-8"))
        sc = (
            [0.0] * len(pdoc["residue_keys"])
            if pdoc["target_id"] == "t1"
            else [float(pt[0]) for pt in pdoc["ca_coords"]]
        )
        inv_preds.append(
            {
                "probe_id": pdoc["probe_id"],
                "target_id": pdoc["target_id"],
                "rot_idx": pdoc["rot_idx"],
                "residue_keys": pdoc["residue_keys"],
                "residue_scores": sc,
            }
        )
    meta = SolverMetadata(
        solver_name="cheat_se3",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )
    pred_file = root / "preds.json"
    pred_file.write_text(
        json.dumps(
            {
                "metadata": meta.model_dump(),
                "seed_regime": "unseeded",
                "manifest_sha256": m_sha,
                "beta": 0.5,
                "predictions": preds,
                "invariance_predictions": inv_preds,
            }
        ),
        encoding="utf-8",
    )

    rep_soft = evaluate_predictions_file(
        pred_file, tier="tier1_dev", mode="fast", require_invariance=False, base_dir=root
    )
    assert rep_soft.records[0].status == "failed_degenerate"
    assert rep_soft.records[1].status == "ok"
    assert rep_soft.invariance_check is not None
    assert rep_soft.invariance_check["passed"] is False
    assert rep_soft.invariance_check["reason"] == "degenerate_invariance_probe"

    with pytest.raises(ValueError, match="degenerate"):
        evaluate_predictions_file(pred_file, tier="tier1_dev", mode="fast", require_invariance=True, base_dir=root)


def test_offline_all_degenerate_and_degen_plus_missing_fail_closed(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Offline evaluate_predictions_file fails closed on all-degenerate and degen+missing runs matching live parity."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path / "all_degen")
    m_sha = compute_sha256(ws / "data" / "benchmarks" / "tier1_dev.json")
    exp_dir = export_tier_inputs(
        tier="tier1_dev",
        output_dir=ws / "exported",
        include_orthosteric_keys=False,
        with_invariance_probes=True,
        base_dir=ws,
    )
    idx_doc = json.loads((exp_dir / "index.json").read_text(encoding="utf-8"))
    preds = []
    for t_info in idx_doc["targets"]:
        tdoc = json.loads((exp_dir / t_info["file"]).read_text(encoding="utf-8"))
        preds.append(
            {
                "target_id": tdoc["target_id"],
                "residue_keys": tdoc["residue_keys"],
                "residue_scores": [0.0] * len(tdoc["residue_keys"]),
            }
        )
    inv_preds = []
    for p_info in idx_doc["invariance_probes"]:
        pdoc = json.loads((exp_dir / p_info["file"]).read_text(encoding="utf-8"))
        inv_preds.append(
            {
                "probe_id": pdoc["probe_id"],
                "target_id": pdoc["target_id"],
                "rot_idx": pdoc["rot_idx"],
                "residue_keys": pdoc["residue_keys"],
                "residue_scores": [0.0] * len(pdoc["residue_keys"]),
            }
        )

    meta = SolverMetadata(
        solver_name="all_zero_degen_solver",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )

    for label, pred_subset in (("all_degen", preds), ("degen_plus_missing", preds[:1])):
        pf = ws / f"{label}.json"
        pf.write_text(
            json.dumps(
                {
                    "metadata": meta.model_dump(),
                    "seed_regime": "unseeded",
                    "manifest_sha256": m_sha,
                    "beta": 0.5,
                    "predictions": pred_subset,
                    "invariance_predictions": inv_preds,
                }
            ),
            encoding="utf-8",
        )
        rep_soft = evaluate_predictions_file(pf, tier="tier1_dev", mode="fast", require_invariance=False, base_dir=ws)
        assert rep_soft.invariance_check is not None
        assert rep_soft.invariance_check["passed"] is False
        assert rep_soft.invariance_check["reason"] == "degenerate_invariance_probe"

        with pytest.raises(ValueError, match="degenerate"):
            evaluate_predictions_file(pf, tier="tier1_dev", mode="fast", require_invariance=True, base_dir=ws)


def test_exporter_no_dead_private_provenance_alias() -> None:
    """Dead private provenance alias stays retired from evalpipe.exporter."""
    import evalpipe.exporter as exporter_mod

    assert not hasattr(exporter_mod, "_validate_external_predictions_provenance")
