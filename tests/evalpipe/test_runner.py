"""Unit and integration tests for evalpipe.runner orchestration, re-exports, isolation, and holo alignment."""

from __future__ import annotations

import ast
import inspect
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import evalpipe
import evalpipe.runner as runner_mod
from evalpipe import HARNESS_VERSION
from evalpipe.contract import AllostericSolver, SolverMetadata, SolverOutput, TargetEvalRecord
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.manifests import load_manifest
from evalpipe.metrics import evaluate_top5_hits
from evalpipe.models import BenchmarkEntry, ProjectedSite, ResidueInfo, ResolutionTier
from evalpipe.projection import build_surface_and_distal_mask
from evalpipe.runner import (
    _entry_seq_bounds,
    _evaluate_single_target,
    _extract_holo_ligand_in_apo_frame,
    _run_full_mode_nulls,
    _run_se3_permutation_invariance_check,
    _summarize_records,
    evaluate_solver,
    load_solver,
)
from evalpipe.sanity_solvers import NaiveProximitySolver, RandomNoiseSolver
from evalpipe.scaffold import scaffold_solver
from evalpipe.specificity import evaluate_specificity


def test_evalpipe_ast_isolation_forbids_allostery_and_submissions(repo_paths: dict[str, Path]) -> None:
    evalpipe_dir = repo_paths["root"] / "src" / "evalpipe"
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


def test_backward_compatible_reexports_and_runner_defaults() -> None:
    assert runner_mod.HARNESS_VERSION == HARNESS_VERSION
    assert evalpipe.HARNESS_VERSION == HARNESS_VERSION
    for name in (
        "TaxonomyGroup",
        "R3Policy",
        "BenchmarkTier",
        "degrade_structure_to_r2",
        "degrade_structure_to_r3",
        "evaluate_specificity",
        "export_tier_inputs",
        "evaluate_predictions_file",
        "scaffold_solver",
        "run_monitored_subprocess",
    ):
        assert hasattr(evalpipe, name), f"Missing top-level export evalpipe.{name}"

    for name in (
        "evaluate_specificity",
        "export_tier_inputs",
        "evaluate_predictions_file",
        "scaffold_solver",
        "run_monitored_subprocess",
        "SolverStallError",
        "SolverComputeCeilingError",
        "_compute_within_protein_spatial_null_z",
        "_compute_specificity_summary",
    ):
        assert hasattr(runner_mod, name), f"Missing backward-compatible re-export evalpipe.runner.{name}"

    assert inspect.signature(evaluate_solver).parameters["beta"].default == 0.5
    assert inspect.signature(evaluate_solver).parameters["timeout_sec"].default == 7200.0
    assert inspect.signature(evaluate_solver).parameters["stall_timeout_sec"].default == 300.0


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


def test_holdout_anti_peeking_guard_and_unknown_tier() -> None:
    rnd = RandomNoiseSolver()
    for locked_tier in ("tier2_holdout", "tier3_challenge"):
        with pytest.raises(PermissionError):
            evaluate_solver(rnd, tier=locked_tier, mode="fast")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown tier"):
        evaluate_solver(rnd, tier="unknown_tier", mode="fast")  # type: ignore[arg-type]


def test_declarative_entry_seq_bounds_without_hardcoded_target_ids() -> None:
    """_entry_seq_bounds reads explicit min_seq/max_seq fields and scope_note annotations for any target_id."""
    common: dict[str, Any] = {
        "tier": "tier1_dev",
        "stratum": "preformed",
        "archetype": "compact_globular",
        "apo_chains": ["A"],
        "apo_resolution_A": 2.0,
        "orthosteric_residues": [],
        "allosteric_residues": [],
    }
    e_explicit = BenchmarkEntry(
        target_id="ARBITRARY_TARGET_1",
        uniprot_id="P10001",
        apo_pdb="1AAA",
        apo_cif_path="a.cif",
        min_seq=10,
        max_seq=350,
        n_residues_apo=340,
        **common,
    )
    assert _entry_seq_bounds(e_explicit) == (10, 350)

    e_scope_range = BenchmarkEntry(
        target_id="ARBITRARY_TARGET_2",
        uniprot_id="P10002",
        apo_pdb="1BBB",
        apo_cif_path="b.cif",
        scope_note="Kinase-domain control cropped to residues 242-513",
        n_residues_apo=272,
        **common,
    )
    assert _entry_seq_bounds(e_scope_range) == (242, 513)

    e_motor = BenchmarkEntry(
        target_id="ARBITRARY_TARGET_3",
        uniprot_id="P10003",
        apo_pdb="1CCC",
        apo_cif_path="c.cif",
        scope_note="Motor domain residues 1-780 only",
        n_residues_apo=775,
        **common,
    )
    assert _entry_seq_bounds(e_motor) == (1, 780)

    e_unbounded = BenchmarkEntry(
        target_id="ARBITRARY_TARGET_4",
        uniprot_id="P10004",
        apo_pdb="1DDD",
        apo_cif_path="d.cif",
        scope_note="Full-length apo crystal structure",
        n_residues_apo=200,
        **common,
    )
    assert _entry_seq_bounds(e_unbounded) == (None, None)


def test_nulls_n1_n2_gated_for_custom_graph_and_sanity_controls(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """N1/N2 run ONLY when not uses_custom_graph and paradigm != 'sanity_control'."""
    struct, graph = make_synthetic_struct_and_graph(n=30, radius=14.0)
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

        def solve(
            self, structure: CleanedStructure, g: GraphBundle, ortho: list[str], *, seed: int = 42
        ) -> SolverOutput:
            self.calls += 1
            sc = np.sum(g.weight_matrix, axis=1)
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=[r.key for r in structure.residues],
                residue_scores=[float(x) for x in sc],
                metadata=self.metadata,
            )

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


def test_dynamic_homolog_cluster_breakdown_and_failure_accounting() -> None:
    """_summarize_records dynamically reports any multi-member homolog_cluster and removes duplicate n_degenerate."""

    def _rec(
        tid: str, status: str, pr: float, arch: str, rtier: str, dca: bool | None, dcc: bool | None, cluster: str
    ) -> TargetEvalRecord:
        return TargetEvalRecord(
            target_id=tid,
            tier="tier1_dev",
            stratum="preformed",
            archetype=arch,
            apo_pdb="1AAA",
            resolution_tier=rtier,
            b_factor_valid=True,
            n_residues=100,
            status=status,  # type: ignore[arg-type]
            pr_auc=pr,
            auroc=0.6 if status == "ok" else 0.5,
            ef_5pct=2.0 if status == "ok" else 0.0,
            ef_10pct=1.5 if status == "ok" else 0.0,
            max_ji_top5=0.4 if status == "ok" else 0.0,
            top1_hit=(status == "ok"),
            top3_hit=(status == "ok"),
            top5_hit=(status == "ok"),
            top1_any_overlap=(status == "ok"),
            top3_any_overlap=(status == "ok"),
            top5_any_overlap=(status == "ok"),
            dca_hit_4a=dca,
            dcc_hit_10a=dcc,
            covariates={"homolog_cluster": cluster},
        )

    recs = [
        _rec("T1", "ok", 0.60, "compact_globular", "R1", True, True, "Kinase_family_X"),
        _rec("T2", "ok", 0.20, "large_multidomain", "R2", False, True, "Kinase_family_X"),
        _rec("T3", "timeout", 0.0, "compact_globular", "R1", False, False, "U003"),
        _rec("T4", "failed_degenerate", 0.0, "large_multidomain", "R1", False, False, "U004"),
        _rec("T5", "failed", 0.0, "compact_globular", "R1", False, False, "U005"),
    ]
    agg, cov = _summarize_records(recs)
    overall = agg["overall"]
    assert overall["n"] == 5
    assert overall["n_failed"] == 3
    assert overall["n_timeout"] == 1
    assert overall["n_failed_degenerate"] == 1
    assert "n_degenerate" not in overall
    assert "n_degenerate" not in agg
    assert agg["n_failed"] == 3
    assert agg["n_timeout"] == 1
    assert agg["n_failed_degenerate"] == 1
    assert overall["median_pr_auc"] == pytest.approx(0.0)
    assert overall["dca_hit_4a_rate"] == pytest.approx(1.0 / 5.0)
    assert overall["dcc_hit_10a_rate"] == pytest.approx(2.0 / 5.0)
    assert set(agg["by_archetype"].keys()) == {"compact_globular", "large_multidomain"}
    assert set(agg["by_resolution_tier"].keys()) == {"R1", "R2"}
    assert "Kinase_family_X" in cov
    assert "FBPase_class1" not in cov


def test_distal_mask_denominator_alignment(tmp_path: Path, make_sphere_points: Any) -> None:
    """Runner logs n_distal_eligible and pi_p on distal_mask and n_surface_eligible separately."""
    n = 25
    coords = make_sphere_points(n, radius=15.0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    rsasa = np.full(n, 0.5, dtype=float)
    neigh = np.full(n, 5, dtype=np.int64)
    rsasa[23:] = 0.0
    neigh[23:] = 50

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
        title="Synthetic distal mask",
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
        target_id="SYN6_DISTAL",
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
        allosteric_residues=["A:15", "A:16", "A:24"],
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


def test_degenerate_constant_zero_ortho_only_and_secondary_masking(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Constant-zero & ortho-only score vectors fail as failed_degenerate; secondary sites excluded from negatives."""
    struct, graph = make_synthetic_struct_and_graph(n=30, radius=16.0)
    entry = BenchmarkEntry(
        target_id="SYN_DEGEN",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00001",
        apo_pdb="SYN1",
        apo_chains=["A"],
        apo_cif_path="syn.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=["A:1", "A:2", "A:3"],
        allosteric_residues=["A:15", "A:16", "A:17"],
        known_secondary_allosteric_residues=["A:25", "A:26", "A:27", "A:28"],
        n_residues_apo=30,
    )
    meta = SolverMetadata(
        solver_name="degen_probe",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    # Constant zeros -> failed_degenerate
    out_zero = SolverOutput(
        target_id="SYN1",
        residue_keys=[r.key for r in struct.residues],
        residue_scores=[0.0] * 30,
        metadata=meta,
    )
    rec_zero = _evaluate_single_target(
        entry, struct, graph, out_zero, error_message=None, mode="fast", seed=42, base_dir=Path(".")
    )
    assert rec_zero.status == "failed_degenerate"
    assert rec_zero.pr_auc == 0.0
    assert rec_zero.ef_5pct == 0.0
    assert rec_zero.auroc == 0.5

    # Ortho-only non-zero -> failed_degenerate
    out_cheat = SolverOutput(
        target_id="SYN1",
        residue_keys=[r.key for r in struct.residues],
        residue_scores=[1.0 if i < 3 else 0.0 for i in range(30)],
        metadata=meta,
    )
    rec_cheat = _evaluate_single_target(
        entry, struct, graph, out_cheat, error_message=None, mode="fast", seed=42, base_dir=Path(".")
    )
    assert rec_cheat.status == "failed_degenerate"
    assert rec_cheat.pr_auc == 0.0
    assert rec_cheat.covariates["n_secondary_masked"] == 4
    assert rec_cheat.n_distal_eligible == 23

    # High scores on secondary allosteric residues do not count as false positives
    scores_sec = [0.1] * 30
    for idx in (14, 15, 16):
        scores_sec[idx] = 0.8
    for idx in (24, 25, 26, 27):
        scores_sec[idx] = 1.0
    out_sec = SolverOutput(
        target_id="SYN1",
        residue_keys=[r.key for r in struct.residues],
        residue_scores=scores_sec,
        metadata=meta,
    )
    rec_sec = _evaluate_single_target(
        entry, struct, graph, out_sec, error_message=None, mode="fast", seed=42, base_dir=Path(".")
    )
    assert rec_sec.status == "ok"
    assert rec_sec.pr_auc == pytest.approx(1.0)
    assert rec_sec.auroc == pytest.approx(1.0)
    assert rec_sec.covariates["n_secondary_masked"] == 4


def test_invariance_check_cif_stripping_timeout_null_failures_and_all_failed_report(
    tmp_path: Path,
    make_synthetic_struct_and_graph: Any,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Invariance strips cif_path, enforces timeout, nulls track n_null_failed, and all-failing run emits failed invariance_check."""
    struct, graph = make_synthetic_struct_and_graph(n=24, radius=16.0, cif_path="/disk/secret_unrotated.cif")
    entry = BenchmarkEntry(
        target_id="SYN_INV",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00001",
        apo_pdb="SYN1",
        apo_chains=["A"],
        apo_cif_path="syn.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=["A:1", "A:2"],
        allosteric_residues=["A:15", "A:16", "A:17"],
        n_residues_apo=24,
    )
    meta = SolverMetadata(
        solver_name="probe_solver",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    seen_paths: list[str] = []

    class _InspectPathSolver:
        metadata = meta

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            seen_paths.append(st.cif_path)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(np.sum(gr.weight_matrix[i])) for i in range(len(st.residues))],
                metadata=meta,
            )

    orig_sc = np.asarray([float(np.sum(graph.weight_matrix[i])) for i in range(24)], dtype=np.float64)
    chk_ok = _run_se3_permutation_invariance_check(
        _InspectPathSolver(), struct, graph, entry, orig_sc, seed=42, n_rotations=1, timeout_sec=10.0
    )
    assert chk_ok["passed"] is True
    assert seen_paths == ["<in-memory-transformed>"]

    class _SlowSolver:
        metadata = meta

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            time.sleep(0.5)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(i) for i in range(len(st.residues))],
                metadata=meta,
            )

    chk_to = _run_se3_permutation_invariance_check(
        _SlowSolver(), struct, graph, entry, orig_sc, seed=42, n_rotations=1, timeout_sec=0.05
    )
    assert chk_to["passed"] is False
    assert "timeout" in str(chk_to["error"]).lower() or "ceiling" in str(chk_to["error"]).lower()

    class _CrashSolver:
        metadata = meta

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            raise RuntimeError("boom in null replicate")

    nulls = _run_full_mode_nulls(
        struct, graph, entry, [0, 1], [14, 15, 16], [True] * 24, _CrashSolver(), seed=42, n_replicates=3, timeout_sec=5.0
    )
    assert nulls["N1_maslov_sneppen"]["n_null_failed"] == 3
    assert nulls["N1_maslov_sneppen"]["n_null_ok"] == 0
    assert nulls["N1_maslov_sneppen"]["mean_pr_auc"] is None
    assert nulls["N1_maslov_sneppen"]["evaluated"] is False

    # Regression: when verify_invariance=True and all targets crash, invariance_check MUST be passed=False (not None)
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    rep_all_fail = evaluate_solver(
        _CrashSolver(), tier="tier1_dev", mode="fast", verify_invariance=True, base_dir=ws
    )
    assert rep_all_fail.n_failed == 1
    assert rep_all_fail.invariance_check is not None
    assert rep_all_fail.invariance_check["passed"] is False
    assert "error" in rep_all_fail.invariance_check


def test_blind_seed_stripping_and_secondary_mask_chaining(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Unseeded solvers physically receive [] and secondary allosteric sites are masked across all 4 stages."""
    ws, ortho_keys, allo_keys, sec_keys = write_mini_benchmark_workspace(tmp_path, with_secondary=True)
    assert len(ortho_keys) == 4 and len(sec_keys) == 5

    seen_ortho_unseeded: list[list[str]] = []

    class _UnseededSpy:
        metadata = SolverMetadata(
            solver_name="unseeded_spy",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            seen_ortho_unseeded.append(list(ortho))
            scores = []
            for r in st.residues:
                if r.key in sec_keys:
                    scores.append(100.0)
                elif r.key in allo_keys:
                    scores.append(10.0)
                else:
                    scores.append(0.1 * (r.auth_seq_id % 3))
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=scores,
                metadata=self.metadata,
            )

    rep = evaluate_solver(_UnseededSpy(), tier="tier1_dev", mode="fast", verify_invariance=True, base_dir=ws)
    assert len(seen_ortho_unseeded) >= 3
    assert all(len(o) == 0 for o in seen_ortho_unseeded)
    rec = rep.records[0]
    assert rec.status == "ok"
    emitted_keys = {k for s in rec.top5_sites for k in s.residue_keys}
    assert emitted_keys.isdisjoint(set(sec_keys))
    assert rec.top1_hit is True
    assert rec.control2a is not None
    assert rec.control2a["n_secondary_excluded"] == len(sec_keys)
    assert rec.oracle_ceiling_max_ji == pytest.approx(1.0)
    assert rec.symmetry_collapsed_top5_hit is True
    assert rec.native_pocket_max_ji_top5 == pytest.approx(1.0)

    class _SecondaryOnlySolver:
        metadata = SolverMetadata(
            solver_name="sec_only",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[50.0 if r.key in sec_keys else 0.0 for r in st.residues],
                metadata=self.metadata,
            )

    rep_sec_only = evaluate_solver(_SecondaryOnlySolver(), tier="tier1_dev", mode="fast", base_dir=ws)
    spec_sec_only = evaluate_specificity(_SecondaryOnlySolver(), base_dir=ws, n_spatial_permutations=5)
    assert rep_sec_only.records[0].status == "failed_degenerate"
    assert spec_sec_only.positive_records[0].status == "failed_degenerate"


def test_extract_holo_ligand_asm1_renamed_and_swapped_homodimer_chains(tmp_path: Path) -> None:
    """_extract_holo_ligand_in_apo_frame aligns _asm1.cif, renamed chains, swapped homodimers, and monomeric holo."""
    aa_seq = ["ALA", "VAL", "LEU", "ILE", "PHE", "TRP", "TYR", "SER", "THR", "ASP"]

    def _build_chain_pts(x_off: float, y_off: float, z_off: float) -> list[np.ndarray]:
        return [
            np.array(
                [x_off + float(i) * 3.8, y_off + 1.5 * math.sin(float(i)), z_off + 1.5 * math.cos(float(i))],
                dtype=np.float64,
            )
            for i in range(len(aa_seq))
        ]

    def _write_holo(path: Path, chains_dict: dict[str, list[np.ndarray]], lig_pts: list[tuple[str, np.ndarray]]) -> None:
        lines = [
            "data_HOLO",
            "_entry.id HOLO",
            "loop_",
            "_atom_site.group_PDB",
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
        for ch, pts in chains_dict.items():
            for i, (comp, pt) in enumerate(zip(aa_seq, pts, strict=True)):
                lines.append(f"ATOM C CA . {comp} {ch} {i + 1} ? {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 20.0 1")
        for idx_l, (ch, pt) in enumerate(lig_pts):
            lines.append(f"HETATM C C{idx_l + 1} . LIG {ch} 501 ? {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 20.0 1")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 1. Renamed holo chain R -> apo assembly chains A & A-2
    holo_r = tmp_path / "holo_r.cif"
    _write_holo(
        holo_r,
        {"R": _build_chain_pts(0.0, 0.0, 0.0)},
        [("R", np.array([3.8, 3.5, 0.8])), ("R", np.array([4.8, 3.5, 0.8]))],
    )
    apo_res: list[ResidueInfo] = []
    apo_ca_list: list[np.ndarray] = []
    for ch, z_shift in (("A", 10.0), ("A-2", -30.0)):
        for i, (comp, pt) in enumerate(zip(aa_seq, _build_chain_pts(0.0, 0.0, z_shift), strict=True)):
            apo_ca_list.append(pt)
            apo_res.append(
                ResidueInfo(
                    key=f"{ch}:{i + 1}",
                    chain=ch,
                    auth_seq_id=i + 1,
                    comp=comp,
                    ca_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    cb_or_centroid_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    rsasa=0.5,
                    ca_neighbors_10a=3,
                )
            )
    apo_ca = np.vstack(apo_ca_list)
    apo_asm = CleanedStructure(
        pdb_id="APO1",
        cif_path="apo_asm1.cif",
        chains=["A", "A-2"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Symmetric assembly",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=apo_res,
        ca_coords=apo_ca,
        cb_coords=apo_ca.copy(),
        rsasa_array=np.full(len(apo_res), 0.5),
        ca_neighbors_10a_array=np.full(len(apo_res), 3, dtype=np.int64),
        z_b_array=np.zeros(len(apo_res)),
        ca_dmat=np.linalg.norm(apo_ca[:, None, :] - apo_ca[None, :, :], axis=-1),
        key_to_idx={r.key: i for i, r in enumerate(apo_res)},
        heavy_atoms_by_idx=[[("CA", "C", apo_ca[i])] for i in range(len(apo_res))],
    )
    entry_asm = BenchmarkEntry(
        target_id="APO1_HOLO_LIG",
        tier="tier1_dev",
        stratum="preformed",
        archetype="obligate_dimer_ppi",
        uniprot_id="P99999",
        apo_pdb="APO1",
        apo_chains=["A", "A-2"],
        apo_cif_path="apo_asm1.cif",
        apo_resolution_A=2.0,
        holo_pdb="HOLO",
        holo_chains=["R"],
        holo_cif_path="holo_r.cif",
        allosteric_ligand_comp="LIG",
        orthosteric_residues=["A:1"],
        allosteric_residues=["A:2", "A-2:2"],
        n_residues_apo=len(apo_res),
    )
    instances = _extract_holo_ligand_in_apo_frame(entry_asm, apo_asm, tmp_path)
    assert instances is not None and len(instances) == 2
    centroids = sorted(float(inst.mean(axis=0)[2]) for inst in instances)
    assert centroids[0] == pytest.approx(-30.0 + 0.8, abs=0.2)
    assert centroids[1] == pytest.approx(10.0 + 0.8, abs=0.2)

    # 2. Swapped homodimer chains (A <-> B) and AU homodimer (apo=['A','B'] vs holo=['A'])
    apo_pts_a = _build_chain_pts(0.0, 0.0, 20.0)
    apo_pts_b = _build_chain_pts(0.0, 0.0, -20.0)
    homo_res: list[ResidueInfo] = []
    homo_ca_list: list[np.ndarray] = []
    for ch, pts in (("A", apo_pts_a), ("B", apo_pts_b)):
        for i, (comp, pt) in enumerate(zip(aa_seq, pts, strict=True)):
            homo_ca_list.append(pt)
            homo_res.append(
                ResidueInfo(
                    key=f"{ch}:{i + 1}",
                    chain=ch,
                    auth_seq_id=i + 1,
                    comp=comp,
                    ca_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    cb_or_centroid_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    rsasa=0.5,
                    ca_neighbors_10a=3,
                )
            )
    homo_ca = np.vstack(homo_ca_list)
    apo_homo = CleanedStructure(
        pdb_id="APOH",
        cif_path="apo_homodimer.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Homodimer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=homo_res,
        ca_coords=homo_ca,
        cb_coords=homo_ca.copy(),
        rsasa_array=np.full(len(homo_res), 0.5),
        ca_neighbors_10a_array=np.full(len(homo_res), 3, dtype=np.int64),
        z_b_array=np.zeros(len(homo_res)),
        ca_dmat=np.linalg.norm(homo_ca[:, None, :] - homo_ca[None, :, :], axis=-1),
        key_to_idx={r.key: i for i, r in enumerate(homo_res)},
        heavy_atoms_by_idx=[[("CA", "C", homo_ca[i])] for i in range(len(homo_res))],
    )

    holo_swapped = tmp_path / "holo_swapped.cif"
    _write_holo(
        holo_swapped,
        {"A": apo_pts_b, "B": apo_pts_a},
        [("A", np.array([3.8, 3.5, -19.2])), ("A", np.array([4.8, 3.5, -19.2]))],
    )
    entry_swap = BenchmarkEntry(
        target_id="SWAP_TEST",
        tier="tier1_dev",
        stratum="preformed",
        archetype="obligate_dimer_ppi",
        uniprot_id="P11111",
        apo_pdb="APOH",
        apo_chains=["A", "B"],
        apo_cif_path="apo_homodimer.cif",
        apo_resolution_A=2.0,
        holo_pdb="HOLO",
        holo_chains=["A", "B"],
        holo_cif_path="holo_swapped.cif",
        allosteric_ligand_comp="LIG",
        orthosteric_residues=["A:1"],
        allosteric_residues=["B:2", "B:3", "B:4"],
        n_residues_apo=len(homo_res),
    )
    ligs_swap = _extract_holo_ligand_in_apo_frame(entry_swap, apo_homo, tmp_path)
    assert ligs_swap is not None and len(ligs_swap) == 2
    oracle_b = ProjectedSite(
        rank=1,
        score=1.0,
        centroid_xyz=(4.3, 2.5, -19.2),
        residue_keys=["B:2", "B:3", "B:4"],
        n_residues=3,
        max_diameter_A=8.0,
    )
    hits_swap = evaluate_top5_hits([oracle_b], ["B:2", "B:3", "B:4"], holo_ligand_atoms=ligs_swap)
    assert hits_swap["dcc_min"] is not None and hits_swap["dcc_min"] <= 4.0
    assert hits_swap["dcc_hit_10a"] is True

    holo_mono = tmp_path / "holo_mono.cif"
    _write_holo(
        holo_mono,
        {"A": apo_pts_a},
        [("A", np.array([3.8, 3.5, 20.8])), ("A", np.array([4.8, 3.5, 20.8]))],
    )
    entry_au = entry_swap.model_copy(
        update={"target_id": "AU_HOMO_TEST", "holo_chains": ["A"], "holo_cif_path": "holo_mono.cif"}
    )
    ligs_au = _extract_holo_ligand_in_apo_frame(entry_au, apo_homo, tmp_path)
    assert ligs_au is not None and len(ligs_au) == 2
    zs = sorted(float(inst.mean(axis=0)[2]) for inst in ligs_au)
    assert zs[0] == pytest.approx(-19.2, abs=0.2)
    assert zs[1] == pytest.approx(20.8, abs=0.2)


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
    assert rep.records[0].status == "failed_crash"
    assert rep.records[0].pr_auc == 0.0
    assert rep.records[0].auroc == 0.5
    assert rep.records[0].max_ji_top5 == 0.0
    assert rep.records[1].status == "failed_crash"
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
def test_live_tier1_dev_holo_ligand_alignment_and_oracle_dcc(repo_paths: dict[str, Path]) -> None:
    """All 25 tier1_dev holo ligands align and ground-truth oracle achieves dcc_hit_10a on 25/25."""
    root_dir = repo_paths["root"]
    manifest = load_manifest(repo_paths["bench_dir"] / "tier1_dev.json")
    n_aligned = 0
    for entry in manifest.entries:
        struct = load_and_clean_structure(
            root_dir / entry.apo_cif_path,
            chains=entry.apo_chains,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        ligs = _extract_holo_ligand_in_apo_frame(entry, struct, root_dir)
        assert ligs is not None and len(ligs) >= 1, f"{entry.target_id} holo ligand alignment returned None"
        n_aligned += 1

        site_lists = (
            [s for s in entry.allosteric_sites if len(s) >= 3]
            if entry.allosteric_sites
            else [entry.allosteric_residues]
        )
        oracle_sites: list[ProjectedSite] = []
        for s_rank, s_keys in enumerate(site_lists[:5], start=1):
            s_idx = [struct.key_to_idx[k] for k in s_keys if k in struct.key_to_idx]
            if not s_idx:
                continue
            c = struct.ca_coords[s_idx].mean(axis=0)
            oracle_sites.append(
                ProjectedSite(
                    rank=s_rank,
                    score=1.0,
                    centroid_xyz=(float(c[0]), float(c[1]), float(c[2])),
                    residue_keys=list(s_keys),
                    n_residues=len(s_keys),
                    max_diameter_A=12.0,
                )
            )
        hits = evaluate_top5_hits(
            oracle_sites,
            entry.allosteric_residues,
            holo_ligand_atoms=ligs,
            true_sites=entry.allosteric_sites,
            ca_coords_by_key={r.key: struct.ca_coords[i] for i, r in enumerate(struct.residues)},
        )
        assert hits["dcc_hit_10a"] is True, f"{entry.target_id} oracle failed DCC<=10A"
        if len(entry.apo_chains) >= 2 and len(site_lists) >= 2:
            assert len(ligs) >= 2
    assert n_aligned == 25
