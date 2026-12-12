"""Unit and integration tests for evalpipe contract, runner, compare, export/import, and CLI."""

from __future__ import annotations

import ast
import inspect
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
from evalpipe.compare import (
    compare_runs,
    render_comparison_markdown,
    render_comparison_rich_table,
)
from evalpipe.contract import (
    AllostericSolver,
    ComparisonReport,
    EvalTaskInput,
    EvaluationRunReport,
    SolverMetadata,
    SolverOutput,
    TargetEvalRecord,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph, downgrade_structure_to_r3_synthetic
from evalpipe.models import BenchmarkEntry, ResidueInfo, ResolutionTier
from evalpipe.projection import build_surface_and_distal_mask
from evalpipe.runner import (
    HARNESS_VERSION,
    _evaluate_single_target,
    _run_full_mode_nulls,
    _summarize_records,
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
    for locked_tier in ("tier2_holdout", "tier3_challenge"):
        with pytest.raises(PermissionError):
            evaluate_solver(rnd, tier=locked_tier, mode="fast")  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            export_tier_inputs(tier=locked_tier, output_dir=tmp_path)  # type: ignore[arg-type]
        with pytest.raises(PermissionError):
            evaluate_predictions_file(tmp_path / "dummy.json", tier=locked_tier)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown tier"):
        evaluate_solver(rnd, tier="unknown_tier", mode="fast")  # type: ignore[arg-type]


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


def test_evalpipe_isolation_forbids_allostery_and_submissions() -> None:
    evalpipe_dir = REPO_ROOT / "src" / "evalpipe"
    forbidden = {"allostery", "submissions"}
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
    assert rep_rnd.n_targets_total == 25
    assert rep_rnd.n_failed == 0
    assert rep_rnd.invariance_check is not None
    assert rep_rnd.invariance_check["passed"] is True
    assert "FBPase_class1" in rep_rnd.covariate_breakdowns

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
                residue_scores=[float(i) for i in range(len(keys))],
                metadata=self.metadata,
            )

    rep = evaluate_solver(_FlakySolver(), tier="tier1_dev", mode="fast", seed=42)
    assert rep.n_targets_total == 25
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

    # Missing target in predictions JSON -> fixed full denominator failure (0.0 / 0.5)
    pred_missing = tmp_path / "preds_missing.json"
    pred_missing.write_text(
        json.dumps({"metadata": rnd.metadata.model_dump(), "predictions": preds[1:]}),
        encoding="utf-8",
    )
    rep_missing = evaluate_predictions_file(pred_missing, tier="tier1_dev", mode="fast", beta=1.0, seed=42)
    assert rep_missing.n_targets_total == 25
    assert rep_missing.n_failed == 1
    assert rep_missing.records[0].status == "failed"
    assert rep_missing.records[0].pr_auc == 0.0
    assert rep_missing.records[0].auroc == 0.5

def _make_sphere_points(n: int, radius: float = 20.0) -> np.ndarray:
    """Deterministic Fibonacci sphere points in 3D."""
    idx = np.arange(n, dtype=np.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / max(1, n - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * idx
    x = np.cos(theta) * r
    z = np.sin(theta) * r
    return np.column_stack([x, y, z]) * radius



def test_harness_version_and_beta_defaults() -> None:
    """Protocol v3.2 (0.3.0): HARNESS_VERSION='0.3.0' and default beta=0.5."""
    assert HARNESS_VERSION == "0.3.0"
    assert EvalTaskInput.model_fields["beta"].default == 0.5
    assert EvaluationRunReport.model_fields["beta"].default == 0.5
    assert EvaluationRunReport.model_fields["harness_version"].default == "0.3.0"
    assert ComparisonReport.model_fields["harness_version"].default == "0.3.0"

    assert inspect.signature(build_structural_graph).parameters["beta"].default == 0.5
    assert inspect.signature(downgrade_structure_to_r3_synthetic).parameters["beta"].default == 0.5
    assert inspect.signature(evaluate_solver).parameters["beta"].default == 0.5
    assert inspect.signature(export_tier_inputs).parameters["beta"].default == 0.5
    assert inspect.signature(evaluate_predictions_file).parameters["beta"].default == 0.5



def test_fh2_nulls_n1_n2_gated_for_custom_graph_and_sanity_controls() -> None:
    """F-H2: N1/N2 run ONLY when not uses_custom_graph and paradigm != 'sanity_control'."""
    coords = _make_sphere_points(30, radius=14.0)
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
            ca_neighbors_10a=4,
        )
        for i in range(30)
    ]
    struct = CleanedStructure(
        pdb_id="SYN2",
        cif_path="syn2.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(30, 0.5),
        ca_neighbors_10a_array=np.full(30, 4.0),
        z_b_array=np.zeros(30),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(30)],
    )
    graph = build_structural_graph(struct)
    entry = BenchmarkEntry(
        target_id="SYN2_TEST",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        apo_pdb="SYN2",
        apo_chains=["A"],
        apo_cif_path="syn2.cif",
        apo_resolution_A=2.0,
        n_residues_apo=30,
        holo_pdb="SYN2",
        holo_chains=["A"],
        holo_cif_path="syn2.cif",
        uniprot_id="P00001",
        orthosteric_residues=["A:1", "A:2"],
        allosteric_residues=["A:20", "A:21", "A:22"],
        allosteric_residues_distal=["A:20", "A:21", "A:22"],
        notes="",
    )

    class _CountingSolver:
        def __init__(self, metadata: SolverMetadata) -> None:
            self.metadata = metadata
            self.calls = 0

        def solve(self, structure: CleanedStructure, graph: GraphBundle, orthosteric_keys: list[str], *, seed: int = 42) -> SolverOutput:
            self.calls += 1
            sc = np.sum(graph.weight_matrix, axis=1)
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=[r.key for r in structure.residues],
                residue_scores=[float(x) for x in sc],
                metadata=self.metadata,
            )

    # 1. Track B custom graph -> N1/N2 skipped, 0 solver calls
    s_track_b = _CountingSolver(
        SolverMetadata(
            solver_name="custom_b",
            family="pocket",
            paradigm="classical_physics",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
        )
    )
    nulls_b = _run_full_mode_nulls(
        struct, graph, entry, [0, 1], [19, 20, 21], [True] * 30, s_track_b, seed=42, n_replicates=2
    )
    assert s_track_b.calls == 0
    for key in ("N1_maslov_sneppen", "N2_distance_shell_shuffle"):
        assert nulls_b[key] == {
            "n_replicates": 0,
            "mean_pr_auc": None,
            "evaluated": False,
            "not_applicable_reason": "ignores canonical GraphBundle",
        }

    # 2. Sanity control -> N1/N2 skipped, 0 solver calls
    s_sanity = _CountingSolver(
        SolverMetadata(
            solver_name="sanity_ctrl",
            family="sanity",
            paradigm="sanity_control",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
        )
    )
    nulls_s = _run_full_mode_nulls(
        struct, graph, entry, [0, 1], [19, 20, 21], [True] * 30, s_sanity, seed=42, n_replicates=2
    )
    assert s_sanity.calls == 0
    assert nulls_s["N1_maslov_sneppen"]["evaluated"] is False
    assert nulls_s["N1_maslov_sneppen"]["not_applicable_reason"] == "ignores canonical GraphBundle"

    # 3. Track A physics solver -> N1/N2 evaluated
    s_track_a = _CountingSolver(
        SolverMetadata(
            solver_name="track_a_phys",
            family="gnm",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
        )
    )
    nulls_a = _run_full_mode_nulls(
        struct, graph, entry, [0, 1], [19, 20, 21], [True] * 30, s_track_a, seed=42, n_replicates=2
    )
    assert s_track_a.calls == 4
    assert nulls_a["N1_maslov_sneppen"]["evaluated"] is True
    assert nulls_a["N2_distance_shell_shuffle"]["evaluated"] is True
    assert nulls_a["N1_maslov_sneppen"]["mean_pr_auc"] is not None



def test_fh4_family_cluster_collapsed_summary_and_compare(tmp_path: Path) -> None:
    """F-H4: 4 homolog-cluster targets + 16 unique targets collapse into N_eff=17 in runner & compare."""
    cluster_pdbs = ["FAM1", "FAM2", "FAM3", "FAM4"]

    def _make_report(name: str, boost_unique: float, boost_cluster: float) -> EvaluationRunReport:
        recs: list[TargetEvalRecord] = []
        for idx in range(20):
            is_cluster = idx < 4
            pdb = cluster_pdbs[idx] if is_cluster else f"U{idx:03d}"
            cluster = "FBPase_class1" if is_cluster else f"UNIPROT_{idx:03d}"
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
    assert cc_base["multi_member_clusters"] == {"FBPase_class1::preformed": 4}
    # Expected cluster-collapsed mean PR-AUC = (1 * 0.10 + 16 * 0.20) / 17 = 3.30 / 17
    assert cc_base["mean_pr_auc"] == pytest.approx(3.30 / 17.0, abs=1e-12)

    p_base = tmp_path / "base.json"
    p_cand = tmp_path / "cand.json"
    p_base.write_text(rep_base.model_dump_json(), encoding="utf-8")
    p_cand.write_text(rep_cand.model_dump_json(), encoding="utf-8")

    comp_rep = compare_runs(p_base, [p_cand], n_resamples=200, seed=42)
    cc_pair = comp_rep.comparisons[0].cluster_collapsed_summary
    assert cc_pair["n_clusters"] == 17
    assert cc_pair["n_paired_targets"] == 20
    # Expected cluster-collapsed delta PR-AUC = (1 * 0.02 + 16 * 0.08) / 17 = 1.30 / 17
    assert cc_pair["delta_pr_auc"] == pytest.approx(1.30 / 17.0, abs=1e-12)
    assert cc_pair["neutral_superiority_gate"] is not None
    md = render_comparison_markdown(comp_rep)
    assert "Family-Cluster-Collapsed Summary" in md



def test_fh6_runner_distal_mask_denominator_alignment(tmp_path: Path) -> None:
    """F-H6: runner.py logs n_distal_eligible and pi_p on exact distal_mask, n_surface_eligible separately."""
    # Create a structure with 20 surface residues and 5 buried distal residues (including 1 buried allo).
    n = 25
    coords = _make_sphere_points(n, radius=15.0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    rsasa = np.full(n, 0.5, dtype=float)
    neigh = np.full(n, 5.0, dtype=float)
    # Mark indices 23..24 (top 8% > 90th pct) as strictly buried
    rsasa[23:] = 0.0
    neigh[23:] = 50.0

    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=float(rsasa[i]),
            ca_neighbors_10a=int(neigh[i]),
        )
        for i in range(n)
    ]
    cif_stub = tmp_path / "stub.cif"
    cif_stub.write_text("data_STUB\n", encoding="utf-8")
    struct = CleanedStructure(
        pdb_id="SYN6",
        cif_path=str(cif_stub),
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic F-H6",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=rsasa,
        ca_neighbors_10a_array=neigh,
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    graph = build_structural_graph(struct)
    entry = BenchmarkEntry(
        target_id="SYN6_FH6",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        apo_pdb="SYN6",
        apo_chains=["A"],
        apo_cif_path="stub.cif",
        apo_resolution_A=2.0,
        n_residues_apo=25,
        holo_pdb="SYN6",
        holo_chains=["A"],
        holo_cif_path="stub.cif",
        uniprot_id="P00006",
        orthosteric_residues=["A:1", "A:2"],
        allosteric_residues=["A:15", "A:16", "A:24"],  # A:24 is buried distal!
        allosteric_residues_distal=["A:15", "A:16", "A:24"],
        notes="",
    )
    distal_mask, _, eligible_mask = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        [0, 1],
    )
    assert int(distal_mask.sum()) == 23
    assert int(eligible_mask.sum()) < 23

    out = SolverOutput(
        target_id="SYN6",
        residue_keys=[r.key for r in struct.residues],
        residue_scores=[float(i) for i in range(n)],
        metadata=SolverMetadata(
            solver_name="dummy",
            family="dummy",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        ),
    )
    rec = _evaluate_single_target(
        entry, struct, graph, out, error_message=None, mode="fast", seed=42, base_dir=tmp_path
    )
    assert rec.n_distal_eligible == int(distal_mask.sum()) == 23
    assert rec.covariates["n_surface_eligible"] == int(eligible_mask.sum())
    assert rec.n_allosteric_distal == 3
    assert rec.pi_p == pytest.approx(3.0 / 23.0, abs=1e-12)


def test_ml_dl_solver_metadata_and_track_a_guard() -> None:
    """Protocol v3.2: SolverMetadata supports paradigm='ml_dl', training_source, and leakage_clean_targets."""
    meta_ml = SolverMetadata(
        solver_name="pas_ser_v2",
        family="ml_pocket_ranker",
        paradigm="ml_dl",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=True,
        training_source="ASD_v4.10 (1,949 entries)",
        leakage_clean_targets=["T00", "T01", "T02"],
    )
    assert meta_ml.paradigm == "ml_dl"
    assert meta_ml.training_source == "ASD_v4.10 (1,949 entries)"
    assert meta_ml.leakage_clean_targets == ["T00", "T01", "T02"]

    # Optional fields default to None
    meta_phys = SolverMetadata(
        solver_name="fpocket_v4",
        family="cavity_geometry",
        paradigm="classical_physics",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
    )
    assert meta_phys.training_source is None
    assert meta_phys.leakage_clean_targets is None

    # Track A still strictly forbids uses_external_ml=True even with paradigm='ml_dl'
    with pytest.raises(ValidationError, match="uses_external_ml"):
        SolverMetadata(
            solver_name="illegal_track_a_ml",
            family="ml_pocket_ranker",
            paradigm="ml_dl",
            track="A",
            uses_orthosteric_seed=False,
            uses_external_ml=True,
            training_source="ASD",
        )


def test_backwards_compatible_legacy_report_deserialization() -> None:
    """Protocol v3.2: Minimal legacy JSON reports without optional fields validate cleanly."""
    legacy_run_payload: dict[str, Any] = {
        "harness_version": "0.2.0",
        "timestamp_utc": "2026-12-06T00:00:00Z",
        "git_commit_sha": "deadbeef",
        "git_dirty": False,
        "tier": "tier1_dev",
        "eval_mode": "full",
        "beta": 0.5,
        "seed": 42,
        "manifest_sha256": "abc123",
        "solver_metadata": {
            "solver_name": "legacy_fpocket",
            "family": "cavity_geometry",
            "paradigm": "classical_physics",
            "track": "B",
            "uses_orthosteric_seed": False,
            "uses_custom_graph": True,
            "uses_external_ml": False,
        },
        "n_targets_total": 1,
        "n_evaluated": 1,
        "n_blind": 0,
        "n_failed": 0,
        "aggregate_summary": {"overall": {"n": 1, "mean_pr_auc": 0.25}},
        "records": [
            {
                "target_id": "T00",
                "tier": "tier1_dev",
                "stratum": "preformed",
                "archetype": "compact_globular",
                "apo_pdb": "1A00",
                "resolution_tier": "R1",
                "b_factor_valid": True,
                "n_residues": 200,
                "status": "ok",
                "pr_auc": 0.25,
                "auroc": 0.72,
                "max_ji_top5": 0.40,
            }
        ],
    }
    parsed_run = EvaluationRunReport.model_validate_json(json.dumps(legacy_run_payload))
    assert parsed_run.harness_version == "0.2.0"
    assert parsed_run.solver_metadata.training_source is None
    assert parsed_run.solver_metadata.leakage_clean_targets is None

    legacy_cmp_payload: dict[str, Any] = {
        "harness_version": "0.2.0",
        "timestamp_utc": "2026-12-06T00:00:00Z",
        "tier": "tier1_dev",
        "eval_mode": "full",
        "manifest_sha256": "abc123",
        "baseline_path": "base.json",
        "candidate_paths": ["cand.json"],
        "leaderboard": [
            {
                "role": "baseline",
                "solver_name": "legacy_fpocket",
                "family": "cavity_geometry",
                "paradigm": "classical_physics",
                "track": "B",
                "mean_pr_auc": 0.25,
                "mean_auroc": 0.72,
                "mean_max_ji_top5": 0.40,
                "delta_pr_auc": 0.0,
                "delta_auroc": 0.0,
                "delta_max_ji_top5": 0.0,
                "n_failed": 0,
                "parity_status": "same_track_B",
                "verdict": "BASELINE",
            }
        ],
        "comparisons": [],
    }
    parsed_cmp = ComparisonReport.model_validate_json(json.dumps(legacy_cmp_payload))
    assert parsed_cmp.harness_version == "0.2.0"
    assert parsed_cmp.target_subset_applied is None
    assert "B (Physics)" in render_comparison_markdown(parsed_cmp)


def test_compare_runs_target_subset_and_cli_options(tmp_path: Path) -> None:
    """Protocol v3.2: target_ids / exclude_targets filter paired stats & record target_subset_applied."""
    # 12 targets: T00..T05 preformed, T06..T11 cryptic.
    # Make candidate beat baseline strongly on T02..T11, but lose on T00..T01.
    base_pr = [0.40, 0.40] + [0.10] * 10
    cand_pr = [0.05, 0.05] + [0.30] * 10
    base_au = [0.75, 0.75] + [0.50] * 10
    cand_au = [0.40, 0.40] + [0.72] * 10
    base_ji = [0.30, 0.30] + [0.05] * 10
    cand_ji = [0.00, 0.00] + [0.35] * 10

    base_rep = _make_synthetic_run_report(
        solver_name="phys_b", track="B", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    cand_rep = _make_synthetic_run_report(
        solver_name="ml_b", track="B", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    cand_rep = cand_rep.model_copy(
        update={
            "solver_metadata": cand_rep.solver_metadata.model_copy(
                update={
                    "paradigm": "ml_dl",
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

    # 1. Python API: exclude_targets=["T00", "T01"] -> 10 clean targets
    cmp_excl = compare_runs(
        p_base,
        [p_cand],
        exclude_targets=["T00", "T01"],
        n_resamples=300,
        seed=42,
    )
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
    assert comp.mean_auroc_baseline == pytest.approx(0.50, abs=1e-12)
    assert comp.mean_auroc_candidate == pytest.approx(0.72, abs=1e-12)
    assert comp.delta_auroc == pytest.approx(0.22, abs=1e-12)
    assert comp.stratum_summary["preformed"]["n"] == 4
    assert comp.stratum_summary["cryptic"]["n"] == 6
    assert comp.cluster_collapsed_summary["n_paired_targets"] == 10
    # Baseline leaderboard row must also reflect the subset mean
    assert cmp_excl.leaderboard[0]["mean_pr_auc"] == pytest.approx(0.10, abs=1e-12)

    # 2. Python API: target_ids=["T02".."T11"] matches exclude_targets=["T00", "T01"]
    clean_ids = [f"T{i:02d}" for i in range(2, 12)]
    cmp_incl = compare_runs(
        p_base,
        [p_cand],
        target_ids=clean_ids,
        n_resamples=300,
        seed=42,
    )
    assert cmp_incl.target_subset_applied == cmp_excl.target_subset_applied
    assert cmp_incl.comparisons[0].delta_pr_auc == pytest.approx(comp.delta_pr_auc, abs=1e-12)

    # Unknown target_id raises ValueError
    with pytest.raises(ValueError, match="Unknown target_ids"):
        compare_runs(p_base, [p_cand], target_ids=["DOES_NOT_EXIST"])

    # Empty selection raises ValueError
    with pytest.raises(ValueError, match="selected 0"):
        compare_runs(p_base, [p_cand], target_ids=["T00"], exclude_targets=["T00"])

    # 3. CLI: --target-ids as comma-separated, JSON list file, and newline txt file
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
    assert rep_csv.target_subset_applied["excluded_ids"] == ["T00", "T01"]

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


def test_track_b_physics_vs_ml_leaderboard_rendering_and_parity(tmp_path: Path) -> None:
    """Protocol v3.2: Render B (Physics) vs B (ML) clearly while preserving same_track_B comparability."""
    from rich.console import Console

    rng = np.random.default_rng(11)
    base_pr = (0.12 + rng.uniform(0.0, 0.02, size=12)).tolist()
    cand_pr = [v + 0.14 for v in base_pr]
    base_au = (0.52 + rng.uniform(-0.02, 0.02, size=12)).tolist()
    cand_au = [v + 0.16 for v in base_au]
    base_ji = [0.08] * 12
    cand_ji = [0.32] * 12

    base_rep = _make_synthetic_run_report(
        solver_name="fpocket_phys", track="B", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    ml_rep = _make_synthetic_run_report(
        solver_name="allopred_ml", track="B", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )
    ml_rep = ml_rep.model_copy(
        update={
            "solver_metadata": ml_rep.solver_metadata.model_copy(
                update={
                    "paradigm": "ml_dl",
                    "uses_external_ml": True,
                    "training_source": "ASD_v3.0",
                }
            )
        }
    )
    track_a_rep = _make_synthetic_run_report(
        solver_name="enm_a", track="A", pr_aucs=cand_pr, aurocs=cand_au, max_jis=cand_ji
    )

    p_base = tmp_path / "base_b.json"
    p_ml = tmp_path / "ml_b.json"
    p_a = tmp_path / "enm_a.json"
    p_base.write_text(base_rep.model_dump_json(), encoding="utf-8")
    p_ml.write_text(ml_rep.model_dump_json(), encoding="utf-8")
    p_a.write_text(track_a_rep.model_dump_json(), encoding="utf-8")

    cmp_rep = compare_runs(p_base, [p_ml, p_a], n_resamples=300, seed=42)

    # Track B physics vs Track B ML preserves same_track_B paired comparability
    c_ml, c_a = cmp_rep.comparisons
    assert c_ml.parity_status == "same_track_B"
    assert c_ml.parity_comparable is True
    assert c_ml.verdict == "SUPERIOR"
    assert c_a.parity_status == "cross_track_warning"
    assert c_a.parity_comparable is False

    # Leaderboard rows expose uses_external_ml, training_source, and track_label
    row_base, row_ml, row_a = cmp_rep.leaderboard
    assert row_base["track"] == "B"
    assert row_base["track_label"] == "B (Physics)"
    assert row_base["uses_external_ml"] is False
    assert row_base["training_source"] is None

    assert row_ml["track"] == "B"
    assert row_ml["track_label"] == "B (ML)"
    assert row_ml["uses_external_ml"] is True
    assert row_ml["training_source"] == "ASD_v3.0"

    assert row_a["track"] == "A"
    assert row_a["track_label"] == "A"
    assert row_a["uses_external_ml"] is False

    # Markdown & Rich rendering both show B (Physics) and B (ML)
    md = render_comparison_markdown(cmp_rep)
    assert "| `fpocket_phys` | B (Physics) |" in md
    assert "| `allopred_ml` | B (ML) |" in md
    assert "| `enm_a` | A |" in md

    rich_table = render_comparison_rich_table(cmp_rep)
    console = Console(record=True, width=160)
    console.print(rich_table)
    rendered_rich = console.export_text()
    assert "B (Physics)" in rendered_rich
    assert "B (ML)" in rendered_rich


def test_v32_holm_bonferroni_and_d4_quarantine_and_order_invariance(tmp_path: Path) -> None:
    """Protocol v3.2 (F-RT-01, F-RT-02, F-RT-14): Two-pass Holm-Bonferroni, D4 quarantine, seed parity & order invariance."""
    n = 12
    base_pr = [0.10] * n
    base_au = [0.55] * n
    base_ji = [0.10] * n

    cand1_pr = [0.22 + 0.01 * (i % 3) for i in range(n)]
    cand1_au = [0.72 + 0.01 * (i % 3) for i in range(n)]
    cand1_ji = [0.35] * n

    cand2_pr = [0.12 + 0.01 * (i % 2) for i in range(n)]
    cand2_au = [0.58 + 0.01 * (i % 2) for i in range(n)]
    cand2_ji = [0.15] * n

    base_rep = _make_synthetic_run_report(
        solver_name="fpocket_volume", track="B", pr_aucs=base_pr, aurocs=base_au, max_jis=base_ji
    )
    cand1_rep = _make_synthetic_run_report(
        solver_name="pure_dl_a", track="B", pr_aucs=cand1_pr, aurocs=cand1_au, max_jis=cand1_ji
    )
    cand2_rep = _make_synthetic_run_report(
        solver_name="pure_dl_b", track="B", pr_aucs=cand2_pr, aurocs=cand2_au, max_jis=cand2_ji
    )
    hybrid_rep = _make_synthetic_run_report(
        solver_name="deepallo_hybrid", track="B", pr_aucs=cand1_pr, aurocs=cand1_au, max_jis=cand1_ji
    )
    hybrid_rep = hybrid_rep.model_copy(
        update={
            "solver_metadata": hybrid_rep.solver_metadata.model_copy(
                update={"paradigm": "ml_dl", "taxonomy_group": "cross_paradigm", "uses_external_ml": True}
            )
        }
    )
    seeded_rep = _make_synthetic_run_report(
        solver_name="seeded_b", track="B", pr_aucs=cand1_pr, aurocs=cand1_au, max_jis=cand1_ji
    )
    seeded_rep = seeded_rep.model_copy(
        update={
            "solver_metadata": seeded_rep.solver_metadata.model_copy(
                update={"uses_orthosteric_seed": True}
            )
        }
    )

    p_base = tmp_path / "base.json"
    p_c1 = tmp_path / "c1.json"
    p_c2 = tmp_path / "c2.json"
    p_hyb = tmp_path / "hyb.json"
    p_seed = tmp_path / "seed.json"
    for p, rep in [(p_base, base_rep), (p_c1, cand1_rep), (p_c2, cand2_rep), (p_hyb, hybrid_rep), (p_seed, seeded_rep)]:
        p.write_text(rep.model_dump_json(), encoding="utf-8")

    # Compare in both orders: BCa CI and Holm p-values must be strictly order-invariant
    cmp1 = compare_runs(p_base, [p_c1, p_c2, p_hyb, p_seed], n_resamples=300, seed=42)
    cmp2 = compare_runs(p_base, [p_c2, p_c1, p_hyb, p_seed], n_resamples=300, seed=42)

    by_name1 = {c.candidate_name: c for c in cmp1.comparisons}
    by_name2 = {c.candidate_name: c for c in cmp2.comparisons}

    # F-RT-01: Holm-Bonferroni applied across comparable family (m=2: pure_dl_a, pure_dl_b)
    c1 = by_name1["pure_dl_a"]
    assert c1.n_family_tests == 2
    raw_p = c1.neutral_superiority_gate["pr_auc_gate"]["wilcoxon"]["p_two_sided"]
    holm_p = c1.neutral_superiority_gate["pr_auc_gate"]["p_holm"]
    assert holm_p == pytest.approx(min(1.0, raw_p * 2.0), abs=1e-12)
    # Cluster-collapsed gate also gets Holm-Bonferroni
    cc_gate = c1.cluster_collapsed_summary["neutral_superiority_gate"]
    cc_raw = cc_gate["pr_auc_gate"]["wilcoxon"]["p_two_sided"]
    cc_holm = cc_gate["pr_auc_gate"]["p_holm"]
    assert cc_holm == pytest.approx(min(1.0, cc_raw * 2.0), abs=1e-12)

    # F-RT-14: Order-invariant BCa CI
    assert (
        c1.neutral_superiority_gate["pr_auc_gate"]["bca_ci"]["ci_low"]
        == by_name2["pure_dl_a"].neutral_superiority_gate["pr_auc_gate"]["bca_ci"]["ci_low"]
    )

    # F-RT-02: Cross-paradigm quarantined out of main leaderboard & seed mismatch blocked
    assert by_name1["deepallo_hybrid"].parity_status == "cross_paradigm_quarantined"
    assert by_name1["deepallo_hybrid"].verdict == "QUARANTINED_CROSS_PARADIGM"
    assert all(r["solver_name"] != "deepallo_hybrid" for r in cmp1.leaderboard)
    assert len(cmp1.quarantined_leaderboard) == 1
    assert by_name1["seeded_b"].parity_status == "seed_mismatch_warning"
    assert by_name1["seeded_b"].verdict == "CROSS_TRACK_UNCOMPARABLE"


def test_v32_probit_monotone_invariance_and_homodimer_tie_symmetry() -> None:
    """Protocol v3.2 (F-RT-06, F-RT-12): Monotone-invariant probit projection & homodimer tie symmetry."""
    from evalpipe.metrics import evaluate_top5_hits
    from evalpipe.projection import project_to_top5_sites

    rng = np.random.default_rng(123)
    n = 120
    ca = _make_sphere_points(n, radius=20.0)
    keys = [f"A:{i + 1}" for i in range(60)] + [f"B:{i + 1}" for i in range(60)]
    rsasa = np.full(n, 0.5)
    neigh = np.full(n, 5.0)

    # F-RT-06: Monotone transform exp(1.5*z) vs z must yield identical Top-5 sites
    z = rng.normal(0.0, 1.0, size=n)
    z[10:20] += 2.5
    ht = np.exp(np.clip(1.5 * z, -10.0, 10.0))
    p_z = project_to_top5_sites(z, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    p_ht = project_to_top5_sites(ht, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    assert [s.residue_keys for s in p_z.sites] == [s.residue_keys for s in p_ht.sites]

    # F-RT-06: Exact 0.0 vs 1e-6 background must yield identical sites
    sp0 = np.zeros(n)
    sp0[10:20] = 2.0
    sp0[70:80] = 1.5
    speps = np.where(sp0 == 0.0, 1e-6, sp0)
    p_0 = project_to_top5_sites(sp0, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    p_eps = project_to_top5_sites(speps, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    assert [s.residue_keys for s in p_0.sites] == [s.residue_keys for s in p_eps.sites]

    # F-RT-12: Tied homodimer Chain A & B scores must admit both chains symmetrically
    tied = np.zeros(n)
    tied[10:35] = 1.0  # 25 Chain A
    tied[70:95] = 1.0  # 25 Chain B (total 50 tied, > base k_cand=30)
    p_tied = project_to_top5_sites(tied, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    emitted_keys = [k for s in p_tied.sites for k in s.residue_keys]
    n_a = sum(1 for k in emitted_keys if k.startswith("A:"))
    n_b = sum(1 for k in emitted_keys if k.startswith("B:"))
    assert n_a > 0 and n_b > 0

    # F-RT-10: Multi-site allosteric_sites evaluates max JI over sites (oracle = 1.0, not 1/k)
    site1 = {"residue_keys": [f"A:{i}" for i in range(1, 16)], "centroid_xyz": (0.0, 0.0, 0.0)}
    site2 = {"residue_keys": [f"B:{i}" for i in range(1, 16)], "centroid_xyz": (30.0, 0.0, 0.0)}
    hits_multi = evaluate_top5_hits(
        [site1, site2],
        site1["residue_keys"] + site2["residue_keys"],
        true_sites=[site1["residue_keys"], site2["residue_keys"]],
    )
    assert hits_multi["max_ji_top5"] == pytest.approx(1.0)
    assert hits_multi["top1_hit"] is True


def test_v32_degenerate_constant_zero_loophole_and_r3_rsasa() -> None:
    """Protocol v3.2 (F-RT-07, F-RT-11): Constant-zero vector scored as failed_degenerate; R3 rsasa=0.0."""
    n = 20
    coords = _make_sphere_points(n, radius=15.0)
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
            ca_neighbors_10a=5,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="SYN0",
        cif_path="synthetic.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.5),
        ca_neighbors_10a_array=np.full(n, 5, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    # F-RT-07: R3 downgrade sets rsasa_array to 0.0
    r3_s, _ = downgrade_structure_to_r3_synthetic(struct, beta=0.5)
    assert np.all(r3_s.rsasa_array == 0.0)

    # F-RT-11: Constant [0.0]*N output is flagged failed_degenerate with pr_auc=0.0, ef=0.0
    graph = build_structural_graph(struct, beta=0.5)
    entry = BenchmarkEntry(
        target_id="SYN0_T",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00000",
        apo_pdb="SYN0",
        apo_chains=["A"],
        apo_cif_path="synthetic.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=["A:1", "A:2"],
        allosteric_residues=["A:15", "A:16", "A:17"],
        n_residues_apo=n,
    )
    meta = SolverMetadata(
        solver_name="zero_loophole",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )
    zero_out = SolverOutput(
        target_id="SYN0",
        residue_keys=[r.key for r in residues],
        residue_scores=[0.0] * n,
        metadata=meta,
    )
    rec = _evaluate_single_target(
        entry,
        struct,
        graph,
        zero_out,
        error_message=None,
        mode="fast",
        seed=42,
        base_dir=Path("."),
    )
    assert rec.status == "failed_degenerate"
    assert rec.pr_auc == 0.0
    assert rec.ef_5pct == 0.0
    assert rec.auroc == 0.5



