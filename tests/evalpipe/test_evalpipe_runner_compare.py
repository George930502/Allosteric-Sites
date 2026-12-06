"""Unit and integration tests for evalpipe contract, runner, compare, export/import, and CLI."""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from evalpipe.cli import app
from evalpipe.compare import compare_runs
from evalpipe.contract import (
    AllostericSolver,
    EvalTaskInput,
    EvaluationRunReport,
    SolverMetadata,
    SolverOutput,
    TargetEvalRecord,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResidueInfo, ResolutionTier
from evalpipe.runner import (
    evaluate_predictions_file,
    evaluate_solver,
    export_tier_inputs,
    load_solver,
    scaffold_solver,
)
from evalpipe.sanity_solvers import NaiveProximitySolver, RandomNoiseSolver

REPO_ROOT = Path(__file__).resolve().parents[2]
cli_runner = CliRunner()


def _make_synthetic_struct_and_graph(n: int = 8) -> tuple[CleanedStructure, GraphBundle]:
    coords = np.array([[float(i) * 3.8, float((i % 3) * 1.5), 0.0] for i in range(n)], dtype=np.float64)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=2,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic test protein",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 2.0, dtype=np.float64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    w = np.zeros((n, n), dtype=np.float64)
    bb = np.zeros((n, n), dtype=bool)
    for i in range(n - 1):
        w[i, i + 1] = w[i + 1, i] = 1.0
        bb[i, i + 1] = bb[i + 1, i] = True
    graph = GraphBundle(
        resolution_tier=ResolutionTier.R1,
        n_residues=n,
        beta=1.0,
        backbone_mask=bb,
        noncovalent_mask=np.zeros((n, n), dtype=bool),
        eps_matrix=w.copy(),
        weight_matrix=w,
        heavy_atom_edge_count=0,
        edge_class_counts={"backbone": n - 1},
    )
    return struct, graph


def _make_synthetic_run_report(
    *,
    solver_name: str,
    track: str,
    tier: str = "tier1_dev",
    eval_mode: str = "fast",
    manifest_sha256: str = "abc123",
    pr_aucs: list[float],
    aurocs: list[float],
    max_jis: list[float],
) -> EvaluationRunReport:
    n = len(pr_aucs)
    strata = ["preformed" if i < n // 2 else "cryptic" for i in range(n)]
    records: list[TargetEvalRecord] = []
    for i in range(n):
        records.append(
            TargetEvalRecord(
                target_id=f"T{i:02d}",
                tier=tier,
                stratum=strata[i],  # type: ignore[arg-type]
                archetype="compact_globular",
                apo_pdb=f"1A{i:02d}",
                resolution_tier="R1",
                b_factor_valid=True,
                n_residues=200,
                status="ok",
                runtime_sec=0.01,
                pr_auc=pr_aucs[i],
                auroc=aurocs[i],
                ef_5pct=2.0,
                ef_10pct=1.5,
                max_ji_top5=max_jis[i],
                top1_hit=max_jis[i] > 0.0,
                top3_hit=max_jis[i] > 0.0,
                top5_hit=max_jis[i] > 0.0,
                pi_p=0.04 + 0.005 * (i % 5),
                n_distal_eligible=140 + 10 * (i % 4),
                n_allosteric_distal=8,
                covariates={
                    "assembly_truncated": i % 2 == 0,
                    "stripped_metal_or_cofactor": i % 3 == 0,
                    "has_organic_cosolvent_in_pocket": False,
                    "homolog_cluster": "FBPase_class1" if i < 4 else f"P000{i}",
                },
            )
        )
    meta = SolverMetadata(
        solver_name=solver_name,
        family="test",
        paradigm="classical_physics",
        track=track,  # type: ignore[arg-type]
        uses_orthosteric_seed=False,
        uses_custom_graph=(track == "B"),
        uses_external_ml=False,
    )
    return EvaluationRunReport(
        timestamp_utc="2026-12-06T00:00:00Z",
        git_commit_sha="deadbeef",
        git_dirty=False,
        tier=tier,  # type: ignore[arg-type]
        eval_mode=eval_mode,  # type: ignore[arg-type]
        manifest_sha256=manifest_sha256,
        solver_metadata=meta,
        n_targets_total=n,
        n_evaluated=n,
        n_blind=0,
        n_failed=0,
        aggregate_summary={
            "overall": {
                "n": n,
                "mean_pr_auc": float(np.mean(pr_aucs)),
                "mean_auroc": float(np.mean(aurocs)),
                "mean_max_ji_top5": float(np.mean(max_jis)),
            }
        },
        records=records,
    )


def test_solver_metadata_track_a_parity_guard() -> None:
    meta_a = SolverMetadata(
        solver_name="valid_a",
        family="enm",
        paradigm="sanity_control",
        track="A",
        uses_orthosteric_seed=False,
    )
    assert meta_a.uses_custom_graph is False
    assert meta_a.uses_external_ml is False

    with pytest.raises(ValidationError, match="uses_custom_graph"):
        SolverMetadata(
            solver_name="invalid_a_graph",
            family="enm",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
        )

    with pytest.raises(ValidationError, match="uses_external_ml"):
        SolverMetadata(
            solver_name="invalid_a_ml",
            family="gnn",
            paradigm="hybrid_prior",
            track="A",
            uses_orthosteric_seed=False,
            uses_external_ml=True,
        )

    meta_b = SolverMetadata(
        solver_name="valid_b",
        family="gnn",
        paradigm="hybrid_prior",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=True,
    )
    assert meta_b.track == "B"


def test_eval_task_input_frozen() -> None:
    task = EvalTaskInput(
        target_id="T1",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        n_residues=100,
        orthosteric_keys=["A:1", "A:2"],
    )
    with pytest.raises(ValidationError):
        task.seed = 99  # type: ignore[misc]


def test_sanity_solvers_protocol_determinism_and_permutation_invariance() -> None:
    struct, graph = _make_synthetic_struct_and_graph(8)
    rnd = RandomNoiseSolver()
    prox = NaiveProximitySolver()
    assert isinstance(rnd, AllostericSolver)
    assert isinstance(prox, AllostericSolver)

    out1 = rnd.solve(struct, graph, ["A:1"], seed=42)
    out2 = rnd.solve(struct, graph, ["A:1"], seed=42)
    assert out1.residue_scores == out2.residue_scores
    assert out1.connectivity_matrix is None

    # Reverse residue order and confirm canonical-key determinism for RandomNoiseSolver
    rev_residues = list(reversed(struct.residues))
    rev_struct = CleanedStructure(
        pdb_id=struct.pdb_id,
        cif_path=struct.cif_path,
        chains=struct.chains,
        method=struct.method,
        resolution_A=struct.resolution_A,
        title=struct.title,
        resolution_tier=struct.resolution_tier,
        b_factor_valid=struct.b_factor_valid,
        b_factor_reason=struct.b_factor_reason,
        stripped_het_counts={},
        residues=rev_residues,
        ca_coords=struct.ca_coords[::-1].copy(),
        cb_coords=struct.cb_coords[::-1].copy(),
        rsasa_array=struct.rsasa_array[::-1].copy(),
        ca_neighbors_10a_array=struct.ca_neighbors_10a_array[::-1].copy(),
        z_b_array=struct.z_b_array[::-1].copy(),
        ca_dmat=struct.ca_dmat[::-1, ::-1].copy(),
        key_to_idx={r.key: idx for idx, r in enumerate(rev_residues)},
        heavy_atoms_by_idx=list(reversed(struct.heavy_atoms_by_idx)),
    )
    out_rev = rnd.solve(rev_struct, graph, ["A:1"], seed=42)
    assert out_rev.residue_scores == list(reversed(out1.residue_scores))

    prox_out = prox.solve(struct, graph, ["A:1"], seed=42)
    assert prox_out.connectivity_matrix is not None
    c_mat = np.asarray(prox_out.connectivity_matrix, dtype=np.float64)
    assert c_mat.shape == (8, 8)
    assert np.allclose(c_mat, c_mat.T)
    assert np.allclose(np.diag(c_mat), 0.0)
    assert prox_out.residue_scores[0] > prox_out.residue_scores[-1]


def test_load_solver_module_file_and_errors(tmp_path: Path) -> None:
    s_mod, sha_mod = load_solver("evalpipe.sanity_solvers:RandomNoiseSolver")
    assert isinstance(s_mod, AllostericSolver)
    assert len(sha_mod) == 64

    solver_path, _ = scaffold_solver("unit_demo", track="A", output_dir=tmp_path)
    s_file, sha_file = load_solver(f"{solver_path}:UnitDemoSolver")
    assert isinstance(s_file, AllostericSolver)
    assert s_file.metadata.solver_name == "unit_demo"
    assert s_file.metadata.track == "A"
    assert len(sha_file) == 64

    with pytest.raises(ValueError, match="Invalid solver spec"):
        load_solver("not_a_valid_spec")

    bad_file = tmp_path / "bad_solver.py"
    bad_file.write_text("class NotASolver:\n    pass\n", encoding="utf-8")
    with pytest.raises(TypeError, match="AllostericSolver"):
        load_solver(f"{bad_file}:NotASolver")


def test_holdout_anti_peeking_guard(tmp_path: Path) -> None:
    rnd = RandomNoiseSolver()
    for locked_tier in ("tier2a_checkpoint", "tier2b_holdout", "tier3_challenge"):
        with pytest.raises(PermissionError):
            evaluate_solver(rnd, tier=locked_tier, mode="fast")  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            export_tier_inputs(tier=locked_tier, output_dir=tmp_path)  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            evaluate_predictions_file(tmp_path / "dummy.json", tier=locked_tier)  # type: ignore[arg-type]


def test_scaffold_solver_track_a_and_b(tmp_path: Path) -> None:
    sp_a, tp_a = scaffold_solver("alpha_enm", track="A", output_dir=tmp_path)
    assert sp_a.exists() and tp_a.exists()
    solver_a, _ = load_solver(f"{sp_a}:AlphaEnmSolver")
    assert solver_a.metadata.track == "A"
    assert solver_a.metadata.uses_custom_graph is False

    sp_b, tp_b = scaffold_solver("beta_gnn", track="B", output_dir=tmp_path)
    assert sp_b.exists() and tp_b.exists()
    solver_b, _ = load_solver(f"{sp_b}:BetaGnnSolver")
    assert solver_b.metadata.track == "B"
    assert solver_b.metadata.uses_custom_graph is True

    res = cli_runner.invoke(app, ["init-solver", "cli_demo", "--track", "A", "--output-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "cli_demo" / "solver.py").exists()


def test_compare_runs_fairness_and_track_parity_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base_pr = (0.10 + rng.uniform(0.0, 0.03, size=18)).tolist()
    cand_pr = [v + 0.12 for v in base_pr]
    base_au = (0.50 + rng.uniform(-0.02, 0.02, size=18)).tolist()
    cand_au = [v + 0.15 for v in base_au]
    base_ji = [0.05] * 18
    cand_ji = [0.35] * 18

    base_rep = _make_synthetic_run_report(
        solver_name="base_a", track="A", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    cand_a_rep = _make_synthetic_run_report(
        solver_name="cand_a", track="A", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    cand_b_rep = _make_synthetic_run_report(
        solver_name="cand_b", track="B", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    wrong_mode_rep = _make_synthetic_run_report(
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

    # Fairness guard blocks eval_mode mismatch
    with pytest.raises(ValueError, match="eval_mode"):
        compare_runs(p_base, [p_wrong_mode])

    # Same-track A passes superiority; cross-track B vs A is blocked from parity superiority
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


def test_evalpipe_isolation_forbids_allostery_litpipe_submissions() -> None:
    evalpipe_dir = REPO_ROOT / "src" / "evalpipe"
    forbidden = {"allostery", "litpipe", "submissions"}
    violations: list[str] = []
    for py_file in sorted(evalpipe_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        violations.append(f"{py_file.name}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    violations.append(f"{py_file.name}:{node.lineno} imports from {node.module}")
    assert violations == []


@pytest.mark.requires_structures
def test_evaluate_solver_tier1_fast_invariance_and_compare_cli(tmp_path: Path) -> None:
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
    assert rep_rnd.n_targets_total == 19
    assert rep_rnd.n_failed == 0
    assert rep_rnd.invariance_check is not None
    assert rep_rnd.invariance_check["passed"] is True
    assert rep_rnd.covariate_breakdowns["FBPase_class1"]["in_cluster"]["n"] == 4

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


@pytest.mark.requires_structures
def test_fixed_full_denominator_on_crashing_and_mismatched_solver() -> None:
    class _FlakySolver:
        def __init__(self) -> None:
            self.metadata = SolverMetadata(
                solver_name="flaky_test",
                family="test",
                paradigm="sanity_control",
                track="A",
                uses_orthosteric_seed=False,
            )
            self._count = 0

        def solve(
            self,
            structure: CleanedStructure,
            graph: GraphBundle,
            orthosteric_keys: Sequence[str],
            *,
            seed: int = 42,
        ) -> SolverOutput:
            self._count += 1
            if self._count == 1:
                raise RuntimeError("Simulated crash")
            if self._count == 2:
                return SolverOutput(
                    target_id=structure.pdb_id,
                    residue_keys=["WRONG:999"],
                    residue_scores=[1.0],
                    metadata=self.metadata,
                )
            keys = [r.key for r in structure.residues]
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[0.0] * len(keys),
                metadata=self.metadata,
            )

    rep = evaluate_solver(_FlakySolver(), tier="tier1_dev", mode="fast", seed=42)
    assert rep.n_targets_total == 19
    assert rep.n_failed == 2
    assert rep.records[0].status == "failed"
    assert rep.records[0].pr_auc == 0.0
    assert rep.records[0].auroc == 0.5
    assert rep.records[0].max_ji_top5 == 0.0
    assert rep.records[1].status == "failed"
    assert rep.records[1].pr_auc == 0.0


@pytest.mark.requires_structures
def test_tier3_blind_1nkp_handling() -> None:
    rep = evaluate_solver(
        NaiveProximitySolver(),
        tier="tier3_challenge",
        mode="fast",
        unlock_tier3=True,
        seed=42,
    )
    assert rep.n_targets_total == 7
    assert rep.n_blind == 1
    blind_recs = [r for r in rep.records if r.target_id == "MYC_MAX_blind_1NKP"]
    assert len(blind_recs) == 1
    b = blind_recs[0]
    assert b.status == "blind_predicted"
    assert b.pr_auc is None
    assert b.auroc is None
    assert len(b.top5_sites) > 0
    assert b.connectivity_validation is not None
    assert b.connectivity_validation["axis3"]["anti_proximity_passed"] is False


@pytest.mark.requires_structures
def test_export_inputs_zero_leakage_and_evaluate_predictions_parity(tmp_path: Path) -> None:
    export_dir = export_tier_inputs(tier="tier1_dev", output_dir=tmp_path / "exported", beta=1.0)
    index_data = json.loads((export_dir / "index.json").read_text(encoding="utf-8"))
    assert index_data["n_targets"] == 19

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

    # Missing target in predictions JSON -> fixed full denominator failure (0.0 / 0.5)
    pred_missing = tmp_path / "preds_missing.json"
    pred_missing.write_text(
        json.dumps({"metadata": rnd.metadata.model_dump(), "predictions": preds[1:]}),
        encoding="utf-8",
    )
    rep_missing = evaluate_predictions_file(pred_missing, tier="tier1_dev", mode="fast", beta=1.0, seed=42)
    assert rep_missing.n_targets_total == 19
    assert rep_missing.n_failed == 1
    assert rep_missing.records[0].status == "failed"
    assert rep_missing.records[0].pr_auc == 0.0
    assert rep_missing.records[0].auroc == 0.5
