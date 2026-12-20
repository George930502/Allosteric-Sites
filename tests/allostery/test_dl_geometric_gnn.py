"""Unit and integration tests mirroring ``src/allostery/dl/geometric_gnn.py`` 1-to-1."""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from allostery._ml_runtime import (
    measure_raw_vs_canonical_se3_drift,
    ml_env_python,
    ml_tool_path,
)
from allostery._shared import degrade_structure_to_r3
from allostery.dl import (
    DEEP_LEARNING_SOLVER_REGISTRY,
    DEEP_LEARNING_SOLVERS,
    DL_SOLVER_REGISTRY,
)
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
    build_unisite3d_radius_graph_edges,
    extract_pesto_ligand_scores,
    group_chains_for_vnegnn,
)
from allostery.interface import AllostericSolver
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


def test_deep_learning_registry_completeness() -> None:
    assert DEEP_LEARNING_SOLVER_REGISTRY is DL_SOLVER_REGISTRY
    assert tuple(DEEP_LEARNING_SOLVER_REGISTRY) == DEEP_LEARNING_SOLVERS
    assert len(DEEP_LEARNING_SOLVER_REGISTRY) >= 1
    for name in ("pocketminer", "pesto", "grasp", "vn_egnn", "unisite_3d", "af2bind"):
        assert name in DEEP_LEARNING_SOLVER_REGISTRY


@pytest.mark.parametrize(
    ("cls", "expected_name", "expected_source", "expected_r3", "expected_r3_policy"),
    [
        (PocketMinerSolver, "pocketminer", "MD_Trajectory_Labels", False, "unsupported"),
        (PeSToSolver, "pesto", "RCSB_PDB_BioAssemblies_114k", False, "unsupported"),
        (GrASPSolver, "grasp", "Crystal_Holo_scPDB2017", False, "unsupported"),
        (VNEGNNSolver, "vn_egnn", "Crystal_Holo_scPDB2017", True, "native_ca"),
        (UniSite3DSolver, "unisite_3d", "UniSite_DS_UniProt_CrossStructure", True, "native_ca"),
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
    assert meta.hardware_tier == "classical_cpu_gpu"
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
    if expected_name == "pesto":
        assert "checkpoint_selection_note" in meta.hyperparameters
    if expected_name == "unisite_3d":
        assert meta.hyperparameters["spatial_edge_cap_policy"] == "nearest_32_canonical_tiebreak"
        assert meta.hyperparameters["spatial_edge_max_num_neighbors"] == 32
        assert meta.uses_se3_canonicalization is True
        assert meta.raw_native_se3_drift == pytest.approx(0.999250)
        assert "raw_native_se3_drift_ref" in meta.hyperparameters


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


def test_pocketminer_missing_backbone_atom_sets_mask_zero_and_finite_coords(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """Missing [N, CA, C, O] atom masks residue to 0.0 with finite coordinates."""
    from dataclasses import replace

    struct_r1, _ = make_synthetic_structure(n_residues=4, tier=ResolutionTier.R1)
    modified = [list(atoms) for atoms in struct_r1.heavy_atoms_by_idx]
    # Drop backbone O on residue index 2 (mimicking crystal missing terminal/loop atom)
    modified[2] = [(an, el, xyz) for an, el, xyz in modified[2] if an != "O"]
    struct_partial = replace(struct_r1, heavy_atoms_by_idx=modified)

    x_nm, _seq_ids, mask, _order = build_pocketminer_backbone_tensors(struct_partial)
    assert np.all(np.isfinite(x_nm))
    assert mask[0].tolist() == pytest.approx([1.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(x_nm[0, 2, 3, :], 0.0, atol=1e-7)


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

    res_scores = aggregate_grasp_surface_probs_to_residues(coords_arr, surf_idx, surf_probs, struct)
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


def test_unisite3d_accepts_r3_ca_only_offline(
    monkeypatch: pytest.MonkeyPatch,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """UniSite-3D (AlphaCarbonNode C-alpha only) accepts Tier R3 without crashing."""
    import json

    struct_r3, graph_r3 = make_synthetic_structure(n_residues=5, tier=ResolutionTier.R3)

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
        (Path(tmpdir) / "unisite_3d_out.json").write_text(
            json.dumps(
                {
                    "chains": [
                        {
                            "res_nums": [1, 2, 3, 4, 5],
                            "probs": [0.1, 0.4, 0.8, 0.2, 0.05],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(["python"], 0, "", "")

    monkeypatch.setattr(ggnn, "_run_subprocess_script", _fake_run_script)
    out = UniSite3DSolver().solve(struct_r3, graph_r3, [], seed=42)
    assert out.metadata.r3_policy == "native_ca"
    assert len(out.residue_scores) == 5
    assert out.residue_scores == pytest.approx([0.1, 0.4, 0.8, 0.2, 0.05])


def test_unisite3d_radius_graph_nearest_32_se3_and_permutation_invariant() -> None:
    """Nearest-32 radius capping is exact, SE(3)-invariant, permutation-invariant, and deduplicated in worker."""
    ast.parse(ggnn._UNISITE_3D_WORKER_SCRIPT)
    assert "def build_unisite3d_radius_graph_edges(" in ggnn._UNISITE_3D_WORKER_SCRIPT
    # Construct 45 nodes inside a 4.0 A ball with intentional exact distance ties on rings
    coords_list = [[0.0, 0.0, 0.0]]
    for ring_r, n_pts in ((1.5, 16), (2.5, 20), (3.4, 8)):
        for k in range(n_pts):
            ang = 2.0 * np.pi * k / n_pts
            coords_list.append([ring_r * np.cos(ang), ring_r * np.sin(ang), 0.1 * (k % 3)])
    coords = np.asarray(coords_list, dtype=np.float64)
    n = coords.shape[0]
    assert n == 45
    canon_ranks = np.arange(n, dtype=np.int64)

    # Uncapped mode finds >32 neighbors for the center node
    edges_uncapped = build_unisite3d_radius_graph_edges(
        coords,
        radius=4.5,
        max_num_neighbors=32,
        canonical_ranks=canon_ranks,
        cap_mode="uncapped",
    )
    center_deg_uncapped = int(np.sum(edges_uncapped[1] == 0))
    assert center_deg_uncapped == 44

    # Default nearest-32 mode caps every dense node at <= 32 strictly nearest neighbors
    edges_orig = build_unisite3d_radius_graph_edges(
        coords,
        radius=4.5,
        max_num_neighbors=32,
        canonical_ranks=canon_ranks,
        cap_mode="nearest",
    )
    assert int(np.sum(edges_orig[1] == 0)) == 32
    for dst in range(n):
        src_nodes = edges_orig[0, edges_orig[1] == dst]
        dists_all = np.linalg.norm(coords - coords[dst], axis=1)
        dists_all[dst] = np.inf
        within_radius = int(np.sum(dists_all <= 4.5 + 1e-12))
        assert len(src_nodes) == min(32, within_radius)
        if within_radius > 32:
            selected_max = float(np.max(dists_all[src_nodes]))
            unselected = np.setdiff1d(np.arange(n), np.append(src_nodes, dst))
            unselected_min = float(np.min(dists_all[unselected]))
            assert selected_max <= unselected_min + 1e-12

    # Apply random proper 3D rotation + translation + node permutation
    rng = np.random.default_rng(2026)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    translation = np.array([17.3, -42.1, 8.9], dtype=np.float64)
    perm = rng.permutation(n)
    coords_xform = (coords @ q.T + translation)[perm]
    canon_ranks_xform = canon_ranks[perm]

    edges_xform = build_unisite3d_radius_graph_edges(
        coords_xform,
        radius=4.5,
        max_num_neighbors=32,
        canonical_ranks=canon_ranks_xform,
        cap_mode="nearest",
    )
    # Map permuted edge endpoints back to original node IDs and verify exact edge-set identity
    orig_edge_set = {(int(s), int(d)) for s, d in zip(edges_orig[0], edges_orig[1])}
    mapped_xform_set = {(int(perm[s]), int(perm[d])) for s, d in zip(edges_xform[0], edges_xform[1])}
    assert mapped_xform_set == orig_edge_set


@pytest.mark.parametrize(
    "solver_cls",
    [PocketMinerSolver, PeSToSolver, GrASPSolver],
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
        (UniSite3DSolver, "ml_torch", True, True, "models/unisite/uniste_3d_all.pth"),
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
