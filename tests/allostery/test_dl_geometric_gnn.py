"""Unit and integration tests mirroring ``src/allostery/dl/geometric_gnn.py`` 1-to-1."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from allostery._learned_shared import (
    measure_raw_vs_canonical_se3_drift,
    ml_env_python,
    ml_tool_path,
)
from allostery._shared import degrade_structure_to_r3
from allostery.dl import DEEP_LEARNING_SOLVER_REGISTRY, DEEP_LEARNING_SOLVERS
from allostery.dl import geometric_gnn as ggnn
from allostery.dl.geometric_gnn import (
    PESTO_LIGAND_CHANNEL,
    GrASPSolver,
    PeSToSolver,
    PocketMinerSolver,
    UniSite3DSolver,
    VNEGNNSolver,
    aggregate_grasp_surface_probs_to_residues,
    build_pocketminer_backbone_tensors,
    extract_pesto_ligand_scores,
    group_chains_for_vnegnn,
)
from allostery.interface import AllostericSolver
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


def test_deep_learning_registry_completeness() -> None:
    assert tuple(DEEP_LEARNING_SOLVER_REGISTRY) == DEEP_LEARNING_SOLVERS
    assert len(DEEP_LEARNING_SOLVER_REGISTRY) == 13
    for name in ("pocketminer", "pesto", "grasp", "vn_egnn", "unisite_3d", "af2bind"):
        assert name in DEEP_LEARNING_SOLVER_REGISTRY


@pytest.mark.parametrize(
    ("cls", "expected_name", "expected_source", "expected_r3", "expected_r3_policy"),
    [
        (PocketMinerSolver, "pocketminer", "MD_Trajectory_Labels", False, "unsupported"),
        (PeSToSolver, "pesto", "BioLiP_PDB_114k", False, "unsupported"),
        (GrASPSolver, "grasp", "Crystal_Holo_scPDB2017", False, "unsupported"),
        (VNEGNNSolver, "vn_egnn", "Crystal_Holo_scPDB2017", True, "native_ca"),
        (UniSite3DSolver, "unisite_3d", "UniSite_DS_UniProt_CrossStructure", False, "unsupported"),
    ],
)
def test_geometric_gnn_solver_metadata_contract(
    cls: type[AllostericSolver],
    expected_name: str,
    expected_source: str,
    expected_r3: bool,
    expected_r3_policy: str,
) -> None:
    solver = cls()
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == expected_name
    assert meta.paradigm == "ml_dl"
    assert meta.taxonomy_group == "deep_learning"
    assert meta.track == "B"
    assert meta.uses_external_ml is True
    assert meta.uses_custom_graph is True
    assert meta.uses_orthosteric_seed is False
    assert meta.training_source == expected_source
    assert meta.r3_policy == expected_r3_policy
    assert meta.hyperparameters["R3_ca_compatible"] is expected_r3
    assert "checkpoint_sha256" in meta.hyperparameters
    assert isinstance(meta.hyperparameters["checkpoint_sha256"], dict)
    assert len(meta.hyperparameters["checkpoint_sha256"]) >= 1
    if expected_name == "pocketminer":
        assert "implementation_note" in meta.hyperparameters
        assert all("lf09" not in k for k in meta.hyperparameters)


def test_pocketminer_backbone_tensors_units_and_r3_rejection(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct_r1, _ = make_synthetic_structure(n_residues=4, tier=ResolutionTier.R1)
    x_nm, seq_ids, mask, order = build_pocketminer_backbone_tensors(struct_r1)
    assert x_nm.shape == (1, 4, 4, 3)
    assert seq_ids.shape == (1, 4)
    assert mask.shape == (1, 4)
    assert np.all(mask == 1.0)
    assert order == [0, 1, 2, 3]
    np.testing.assert_allclose(x_nm[0, 1, 1, :], struct_r1.ca_coords[1] / 10.0, atol=1e-6)

    struct_r3, _ = make_synthetic_structure(n_residues=4, tier=ResolutionTier.R3)
    with pytest.raises(RuntimeError, match="Tier R3"):
        build_pocketminer_backbone_tensors(struct_r3)


def test_extract_pesto_ligand_scores_sink_stripping() -> None:
    rng = np.random.default_rng(7)
    probs_exact = rng.uniform(0.0, 1.0, size=(5, 5))
    out_exact = extract_pesto_ligand_scores(probs_exact, expected_n_residues=5)
    np.testing.assert_allclose(out_exact, probs_exact[:, PESTO_LIGAND_CHANNEL])

    probs_with_sink = np.vstack([probs_exact, np.full((1, 5), 0.99)])
    out_stripped = extract_pesto_ligand_scores(probs_with_sink, expected_n_residues=5)
    np.testing.assert_allclose(out_stripped, probs_exact[:, PESTO_LIGAND_CHANNEL])

    with pytest.raises(ValueError, match="mismatch"):
        extract_pesto_ligand_scores(probs_exact, expected_n_residues=3)

    bad = probs_exact.copy()
    bad[0, PESTO_LIGAND_CHANNEL] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        extract_pesto_ligand_scores(bad, expected_n_residues=5)


def test_aggregate_grasp_surface_probs_multichain_collision_free(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R1, multichain=True)
    all_coords = [xyz for atoms in struct.heavy_atoms_by_idx for _an, _el, xyz in atoms]
    coords_arr = np.vstack(all_coords)

    surf_idx = np.array([0, 4, 15], dtype=np.int64)
    surf_probs = np.array([0.25, 0.82, 0.61], dtype=np.float64)

    res_scores = aggregate_grasp_surface_probs_to_residues(
        coords_arr, surf_idx, surf_probs, struct
    )
    assert res_scores.shape == (6,)
    assert res_scores[0] == pytest.approx(0.82)
    assert res_scores[1] == pytest.approx(0.0)
    assert res_scores[3] == pytest.approx(0.61)


def test_group_chains_for_vnegnn_multichain(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R1, multichain=True)
    chains, ca_coords, order = group_chains_for_vnegnn(struct, canonical_order=True)
    assert len(chains) == 2
    assert chains[0][0] == "A" and len(chains[0][1]) == 3
    assert chains[1][0] == "B" and len(chains[1][1]) == 3
    assert ca_coords.shape == (6, 3)
    assert order == [0, 1, 2, 3, 4, 5]


def test_vnegnn_raw_seg_logits_no_float32_sigmoid_underflow(
    monkeypatch: pytest.MonkeyPatch,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """Regression test: extreme negative DiceLoss seg_logits must NOT underflow to 0.0."""
    assert "torch.sigmoid(seg_logits" not in ggnn._VNEGNN_WORKER_SCRIPT

    struct, graph = make_synthetic_structure(n_residues=3, tier=ResolutionTier.R1)
    extreme_logits = np.array([-450.0, -200.0, 10.0], dtype=np.float64)

    def _fake_run_script(
        python_exe: object,
        script_source: str,
        tmpdir: Path,
        *,
        env: object,
        timeout: float | None = None,
        label: str,
    ) -> subprocess.CompletedProcess[str]:
        del python_exe, script_source, env, timeout, label
        np.savez(
            Path(tmpdir) / "vnegnn_out.npz",
            seg_logits=extreme_logits,
            vn_conf=np.full(8, 0.5, dtype=np.float64),
        )
        return subprocess.CompletedProcess(["python"], 0, "", "")

    monkeypatch.setattr(ggnn, "_run_subprocess_script", _fake_run_script)
    out = VNEGNNSolver().solve(struct, graph, [], seed=42)
    scores = np.asarray(out.residue_scores, dtype=np.float64)
    assert scores.tolist() == pytest.approx([-450.0, -200.0, 10.0])
    assert scores[0] != 0.0 and scores[1] != 0.0
    assert scores[0] < scores[1] < scores[2]
    assert float(np.ptp(scores)) > 400.0


@pytest.mark.parametrize(
    "solver_cls",
    [PocketMinerSolver, PeSToSolver, GrASPSolver, UniSite3DSolver],
)
def test_all_atom_solvers_reject_r3_cleanly_offline(
    solver_cls: type[AllostericSolver],
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct_r3, graph_r3 = make_synthetic_structure(n_residues=4, tier=ResolutionTier.R3)
    with pytest.raises(RuntimeError, match=r"R3|all-atom|backbone"):
        solver_cls().solve(struct_r3, graph_r3, [], seed=42)


@pytest.mark.requires_structures
@pytest.mark.parametrize(
    ("cls", "env_name", "r3_ok", "prob_bounded", "extra_path"),
    [
        (PocketMinerSolver, "ml_tf2", False, True, "repos/pocketminer/src"),
        (PeSToSolver, "ml_torch", False, True, "repos/PeSTo"),
        (GrASPSolver, "ml_torch", False, True, "repos/GrASP"),
        (VNEGNNSolver, "ml_torch", True, False, "models/vnegnn/best_model.ckpt"),
        (UniSite3DSolver, "ml_torch", False, True, "models/unisite/uniste_3d_all.pth"),
    ],
)
def test_geometric_gnn_real_model_reference_se3_and_r3(
    cls: type[AllostericSolver],
    env_name: str,
    r3_ok: bool,
    prob_bounded: bool,
    extra_path: str,
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
) -> None:
    if not ml_env_python(env_name).exists() or not ml_tool_path(extra_path).exists():
        pytest.skip(f"ML environment {env_name} or {extra_path} not provisioned")

    struct, graph, _ortho = reference_structure_r1

    raw_solver = cls(canonicalize_se3=False)
    canon_solver = cls(canonicalize_se3=True)

    out = canon_solver.solve(struct, graph, [], seed=42)
    arr = np.asarray(out.residue_scores, dtype=np.float64)
    assert arr.shape == (len(struct.residues),)
    assert np.all(np.isfinite(arr))
    if prob_bounded:
        assert float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0
    assert float(np.std(arr)) > 1e-3

    drift = measure_raw_vs_canonical_se3_drift(
        lambda st: raw_solver.solve(st, graph, [], seed=42),
        lambda st: canon_solver.solve(st, graph, [], seed=42),
        struct,
        seed=42,
    )
    assert drift["canonical_passed"] is True
    assert drift["canonicalized_se3_drift"] <= 1e-6

    struct_r3, graph_r3 = degrade_structure_to_r3(struct)
    if r3_ok:
        r3_out = canon_solver.solve(struct_r3, graph_r3, [], seed=42)
        r3_arr = np.asarray(r3_out.residue_scores, dtype=np.float64)
        assert r3_arr.shape == (len(struct.residues),)
        assert np.all(np.isfinite(r3_arr))
    else:
        with pytest.raises(RuntimeError):
            canon_solver.solve(struct_r3, graph_r3, [], seed=42)
