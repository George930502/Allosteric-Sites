"""Unit and integration tests for allostery.classical.graph_diffusion and shared utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._shared import (
    REPO_ROOT,
    biophys_python_path,
    canonicalize_se3_structure,
    degrade_structure_to_r3,
    write_cleaned_pdb,
)
from allostery.classical._shared import (
    compute_laplacian_pinv,
    conditional_quantile_score,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
)
from allostery.classical.graph_diffusion import (
    BondToBondBagPypeSolver,
    BondToBondTrackADetrendedSolver,
    BondToBondTrackASolver,
    GNMMarkovDetrendedSolver,
    GNMMarkovSolver,
    RINBetweennessSolver,
    STTKirchhoffComplianceSolver,
    STTKirchhoffDetrendedSolver,
    STTKirchhoffSolver,
)
from allostery.interface import AllostericSolver, SolverOutput
from evalpipe.hygiene import GraphBundle
from evalpipe.models import ResolutionTier

# ---------------------------------------------------------------------------
# _shared.py tests
# ---------------------------------------------------------------------------


def test_write_cleaned_pdb_ter_chain_remap_and_bijection(
    tmp_path: Path, make_synthetic_protein: Any, se3_permute: Any
) -> None:
    struct, graph, _ = make_synthetic_protein(n_res=16, chain_break_at=7, multi_char_chain=True)
    pdb_a = tmp_path / "a.pdb"
    res_map_a = write_cleaned_pdb(struct, pdb_a)
    text_a = pdb_a.read_text(encoding="utf-8")

    # Zero HETATM/water leakage
    assert "HETATM" not in text_a
    assert "HOH" not in text_a
    # TER inserted for chain break (at 7), chain switch (CH1->CH2), and final chain end (>= 3 TER lines)
    ter_lines = [ln for ln in text_a.splitlines() if ln.startswith("TER")]
    assert len(ter_lines) >= 3
    # Deterministic single-char chain remapping
    assert all(len(d["pdb_chain"]) == 1 for d in res_map_a)
    # Bijective map covers all residues
    assert len(res_map_a) == len(struct.residues)
    assert len({(d["pdb_chain"], d["resseq"], d["icode"]) for d in res_map_a}) == len(struct.residues)
    assert {d["key"] for d in res_map_a} == {r.key for r in struct.residues}

    # Permutation invariance of PDB ordering (with pure permutation, no rotation)
    perm_struct, _, _ = se3_permute(struct, graph, seed=42)
    pdb_b = tmp_path / "b.pdb"
    res_map_b = write_cleaned_pdb(perm_struct, pdb_b)
    assert [d["key"] for d in res_map_a] == [d["key"] for d in res_map_b]
    assert [d["pdb_chain"] for d in res_map_a] == [d["pdb_chain"] for d in res_map_b]


def test_compute_laplacian_pinv_disconnected_and_permutation_invariant() -> None:
    # Two disconnected components: triangle (0,1,2) and edge (3,4)
    W = np.zeros((5, 5), dtype=np.float64)
    W[0, 1] = W[1, 0] = 2.0
    W[1, 2] = W[2, 1] = 1.5
    W[0, 2] = W[2, 0] = 1.0
    W[3, 4] = W[4, 3] = 3.0
    keys = [f"A:{i+1}" for i in range(5)]

    L = np.diag(W.sum(axis=1)) - W
    Lp = compute_laplacian_pinv(W, keys=keys)

    # Moore-Penrose axioms: L L+ L = L and L+ L L+ = L+
    assert np.allclose(L @ Lp @ L, L, atol=1e-10)
    assert np.allclose(Lp @ L @ Lp, Lp, atol=1e-10)
    assert np.allclose(Lp, Lp.T, atol=1e-12)
    # Zero coupling between disconnected components
    assert np.allclose(Lp[:3, 3:], 0.0, atol=1e-12)

    # Exact permutation invariance
    perm = np.array([4, 2, 0, 3, 1])
    inv_perm = np.argsort(perm)
    Lp_perm = compute_laplacian_pinv(W[np.ix_(perm, perm)], keys=[keys[i] for i in perm])
    assert np.allclose(Lp_perm[np.ix_(inv_perm, inv_perm)], Lp, atol=1e-12)


def test_isotonic_distance_detrend_removes_pure_proximity(make_synthetic_protein: Any) -> None:
    struct, _, ortho_keys = make_synthetic_protein(n_res=20)
    ortho_idx = [struct.key_to_idx[k] for k in ortho_keys]
    min_d = np.min(struct.ca_dmat[:, ortho_idx], axis=1)

    # Pure negative distance score -> detrended residual must be identically 0
    raw_scores = -min_d
    det_scores = isotonic_distance_detrend_scores(raw_scores, struct.ca_dmat, ortho_idx)
    assert np.max(np.abs(det_scores)) <= 1e-12

    # Pure distance-decay matrix -> detrended matrix must be identically 0
    C_decay = np.exp(-struct.ca_dmat / 10.0)
    np.fill_diagonal(C_decay, 0.0)
    C_det = isotonic_distance_detrend_matrix(C_decay, struct.ca_dmat)
    assert np.max(np.abs(C_det)) <= 1e-12
    assert np.allclose(C_det, C_det.T, atol=1e-12)


def test_write_cleaned_pdb_normalizes_selenomethionine_se_to_sd(
    tmp_path: Path, make_synthetic_protein: Any
) -> None:
    struct, _, _ = make_synthetic_protein(n_res=6)
    struct.residues[2] = struct.residues[2].model_copy(update={"comp": "MET"})
    ca = struct.ca_coords[2]
    struct.heavy_atoms_by_idx[2].append(("SE", "SE", ca + np.array([1.5, 0.2, -0.4])))
    pdb_path = tmp_path / "met_se.pdb"
    write_cleaned_pdb(struct, pdb_path)
    text = pdb_path.read_text(encoding="utf-8")
    met_lines = [ln for ln in text.splitlines() if ln.startswith("ATOM") and " MET " in ln]
    assert any(" SD  MET " in ln and ln.rstrip().endswith("S") for ln in met_lines)
    assert not any(" SE  MET " in ln for ln in met_lines)


def test_canonicalize_se3_structure_zero_drift(
    tmp_path: Path, make_synthetic_protein: Any, se3_permute: Any
) -> None:
    struct, graph, _ = make_synthetic_protein(n_res=20)
    x_struct, _, inv_perm = se3_permute(struct, graph, seed=314)
    c1 = canonicalize_se3_structure(struct)
    c2 = canonicalize_se3_structure(x_struct)
    assert np.allclose(c2.ca_coords[inv_perm], c1.ca_coords, atol=1e-10)
    p1 = tmp_path / "c1.pdb"
    p2 = tmp_path / "c2.pdb"
    write_cleaned_pdb(c1, p1)
    write_cleaned_pdb(c2, p2)
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")


def test_conditional_quantile_score_removes_exponential_decay_and_perm_invariant() -> None:
    rng = np.random.default_rng(11)
    n = 60
    dists = np.linspace(4.0, 40.0, n)
    # Exponential distance decay + small noise + one strong distal outlier at index 50
    vals = np.exp(-0.08 * dists + 0.05 * rng.normal(size=n))
    vals[50] *= 8.0
    p1 = conditional_quantile_score(vals, dists)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    # Outlier at distal index 50 must rank #1
    assert int(np.argmax(p1)) == 50

    # Strict permutation invariance
    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    p2 = conditional_quantile_score(vals[perm], dists[perm])[inv_perm]
    assert float(np.max(np.abs(p2 - p1))) <= 1e-12


def test_degrade_structure_to_r3(make_synthetic_protein: Any) -> None:
    struct, _, _ = make_synthetic_protein(n_res=12)
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=1.0)
    assert r3_struct.resolution_tier == ResolutionTier.R3
    assert r3_struct.b_factor_valid is False
    assert np.allclose(r3_struct.z_b_array, 0.0)
    assert all(len(atoms) == 1 and atoms[0][0] == "CA" for atoms in r3_struct.heavy_atoms_by_idx)
    assert r3_graph.resolution_tier == ResolutionTier.R3
    assert r3_graph.heavy_atom_edge_count == 0


# ---------------------------------------------------------------------------
# Pure-Python Track A Graph Diffusion + BagPype R3 fallback solver tests
# ---------------------------------------------------------------------------

GRAPH_DIFFUSION_SOLVERS: list[Any] = [
    STTKirchhoffSolver(),
    STTKirchhoffDetrendedSolver(),
    STTKirchhoffComplianceSolver(),
    GNMMarkovSolver(),
    GNMMarkovDetrendedSolver(),
    BondToBondTrackASolver(),
    BondToBondTrackADetrendedSolver(),
    RINBetweennessSolver(),
]


@pytest.mark.parametrize("solver", GRAPH_DIFFUSION_SOLVERS, ids=lambda s: s.metadata.solver_name)
def test_graph_diffusion_contract_and_se3_permutation_invariance(
    solver: Any, make_synthetic_protein: Any, se3_permute: Any
) -> None:
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.paradigm == "classical_physics"
    assert solver.metadata.uses_external_ml is False

    struct, graph, ortho_keys = make_synthetic_protein(n_res=24)
    out1 = solver.solve(struct, graph, ortho_keys, seed=42)
    validated1 = SolverOutput.model_validate(out1)
    scores1 = np.asarray(validated1.residue_scores, dtype=np.float64)

    # Symmetry check whenever connectivity matrix is emitted
    if validated1.connectivity_matrix is not None:
        C1 = np.asarray(validated1.connectivity_matrix, dtype=np.float64)
        assert C1.shape == (len(struct.residues), len(struct.residues))
        assert np.allclose(C1, C1.T, atol=1e-10)
        assert np.allclose(np.diag(C1), 0.0, atol=1e-12)

    # SE(3) rotation + translation + residue permutation invariance
    x_struct, x_graph, inv_perm = se3_permute(struct, graph, seed=99)
    out2 = solver.solve(x_struct, x_graph, ortho_keys, seed=42)
    validated2 = SolverOutput.model_validate(out2)
    scores2 = np.asarray(validated2.residue_scores, dtype=np.float64)[inv_perm]

    max_drift = float(np.max(np.abs(scores2 - scores1)))
    assert max_drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={max_drift}"


def test_stt_kirchhoff_exact_path_resistance_and_polarity(make_synthetic_protein: Any) -> None:
    """On a uniform unit-weight path 0-1-2-3-4, R(0, k) = k, so conductance decreases with k."""
    struct, graph, _ = make_synthetic_protein(n_res=5)
    W = np.zeros((5, 5), dtype=np.float64)
    for i in range(4):
        W[i, i + 1] = W[i + 1, i] = 1.0
    graph_path = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=5,
        beta=1.0,
        backbone_mask=W > 0,
        noncovalent_mask=np.zeros((5, 5), dtype=bool),
        eps_matrix=-W,
        weight_matrix=W,
        heavy_atom_edge_count=0,
        edge_class_counts={},
    )
    out = STTKirchhoffSolver(eps=0.0).solve(struct, graph_path, [struct.residues[0].key])
    C = np.asarray(out.connectivity_matrix, dtype=np.float64)
    # R(0, k) = k => C[0, k] = 1/k
    for k in range(1, 5):
        assert math.isclose(C[0, k], 1.0 / k, rel_tol=1e-9)
    # Scores strictly decrease away from seed 0: score[1] > score[2] > score[3] > score[4]
    s = out.residue_scores
    assert s[1] > s[2] > s[3] > s[4] > 0.0


def test_gnm_markov_commute_time_identity_and_polarity(make_synthetic_protein: Any) -> None:
    """Verify H(i,j)+H(j,i) = vol(G)*R_ij and faster arrival yields higher score."""
    struct, graph, _ = make_synthetic_protein(n_res=5)
    W = np.zeros((5, 5), dtype=np.float64)
    for i in range(4):
        W[i, i + 1] = W[i + 1, i] = 1.0
    graph_path = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=5,
        beta=1.0,
        backbone_mask=W > 0,
        noncovalent_mask=np.zeros((5, 5), dtype=bool),
        eps_matrix=-W,
        weight_matrix=W,
        heavy_atom_edge_count=0,
        edge_class_counts={},
    )
    # vol(G) = sum of degrees = 1 + 2 + 2 + 2 + 1 = 8; R(0, k) = k => Comm(0, k) = 8*k
    out = GNMMarkovSolver(eps=0.0).solve(struct, graph_path, [struct.residues[0].key])
    C = np.asarray(out.connectivity_matrix, dtype=np.float64)
    for k in range(1, 5):
        assert math.isclose(C[0, k], 1.0 / (8.0 * k), rel_tol=1e-9)
    s = out.residue_scores
    assert s[1] > s[2] > s[3] > s[4] > 0.0


def test_rin_betweenness_identifies_bridge_node(make_synthetic_protein: Any) -> None:
    """In a barbell graph (clique 0-1-2) -- 3 -- (clique 4-5-6), bridge node 3 has max betweenness."""
    struct, graph, _ = make_synthetic_protein(n_res=7)
    W = np.zeros((7, 7), dtype=np.float64)
    for u, v in [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (4, 6)]:
        W[u, v] = W[v, u] = 1.0
    g_barbell = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=7,
        beta=1.0,
        backbone_mask=W > 0,
        noncovalent_mask=np.zeros((7, 7), dtype=bool),
        eps_matrix=-W,
        weight_matrix=W,
        heavy_atom_edge_count=0,
        edge_class_counts={},
    )
    out = RINBetweennessSolver().solve(struct, g_barbell, [])
    assert int(np.argmax(out.residue_scores)) == 3


def test_bagpype_r3_fallback_runs_without_subprocess(make_synthetic_protein: Any) -> None:
    struct, _, ortho_keys = make_synthetic_protein(n_res=16)
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=0.5)
    solver = BondToBondBagPypeSolver()
    assert solver.metadata.hyperparameters.get("r3_native") is False
    out = solver.solve(r3_struct, r3_graph, ortho_keys)
    assert out.metadata.hyperparameters.get("r3_fallback_triggered") is True
    assert len(out.residue_scores) == len(r3_struct.residues)
    # Must match Track A bond-to-bond on the same R3 graph
    ref = BondToBondTrackASolver().solve(r3_struct, r3_graph, ortho_keys)
    assert np.allclose(out.residue_scores, ref.residue_scores, atol=1e-12)


# ---------------------------------------------------------------------------
# Structure-backed integration tests (Tier 1 dev only — NEVER holdout/challenge)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_tier1_dev_graph_diffusion_integration(reference_structure_r1: Any) -> None:
    struct, graph, ortho_keys = reference_structure_r1
    for solver in GRAPH_DIFFUSION_SOLVERS:
        out = solver.solve(struct, graph, ortho_keys, seed=42)
        validated = SolverOutput.model_validate(out)
        assert len(validated.residue_scores) == len(struct.residues)
        assert np.std(validated.residue_scores) > 0.0


@pytest.mark.requires_structures
def test_tier1_dev_bagpype_integration(reference_structure_r1: Any, se3_permute: Any) -> None:
    py_exe = biophys_python_path()
    if not py_exe.exists():
        pytest.skip("Isolated .tools/envs/biophys/bin/python not installed")

    struct, graph, ortho_keys = reference_structure_r1
    x_struct, x_graph, inv_perm = se3_permute(struct, graph, seed=77)

    bp_solver = BondToBondBagPypeSolver()
    bp_out1 = SolverOutput.model_validate(bp_solver.solve(struct, graph, ortho_keys, seed=42))
    bp_out2 = SolverOutput.model_validate(bp_solver.solve(x_struct, x_graph, ortho_keys, seed=42))
    bp_s1 = np.asarray(bp_out1.residue_scores, dtype=np.float64)
    bp_s2 = np.asarray(bp_out2.residue_scores, dtype=np.float64)[inv_perm]
    assert len(bp_s1) == len(struct.residues)
    assert np.std(bp_s1) > 0.0
    assert float(np.max(np.abs(bp_s2 - bp_s1))) <= 1e-6
    assert not (REPO_ROOT / "atoms.csv").exists()
    assert not (REPO_ROOT / "bonds.csv").exists()
