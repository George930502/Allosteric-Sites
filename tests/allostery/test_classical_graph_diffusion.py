"""Unit and integration tests for allostery.classical.graph_diffusion and shared utilities."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.linalg import expm

from allostery._shared import (
    REPO_ROOT,
    biophys_python_path,
    canonicalize_se3_structure,
    degrade_structure_to_r3,
    write_cleaned_pdb,
)
from allostery.classical import (
    CLASSICAL_ABLATION_SOLVER_REGISTRY,
    CLASSICAL_SOLVER_REGISTRY,
    graph_diffusion,
)
from allostery.classical._physics_math import (
    compute_laplacian_pinv,
    conditional_quantile_score,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
)
from allostery.classical.graph_diffusion import (
    _BAGPYPE_WORKER_SCRIPT,
    BondToBondBagPypeSolver,
    BondToBondTrackADetrendedSolver,
    BondToBondTrackASolver,
    GNMMarkovDetrendedSolver,
    GNMMarkovSolver,
    QDGPSaarinenSolver,
    RINBetweennessSolver,
    STTKirchhoffDetrendedSolver,
    STTKirchhoffSolver,
    _compute_bond_to_bond_track_a,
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
    keys = [f"A:{i + 1}" for i in range(5)]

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


def test_write_cleaned_pdb_normalizes_selenomethionine_se_to_sd(tmp_path: Path, make_synthetic_protein: Any) -> None:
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


def test_canonicalize_se3_structure_zero_drift(tmp_path: Path, make_synthetic_protein: Any, se3_permute: Any) -> None:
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
# Pure-Python Track A Graph Diffusion + BagPype Track B solver tests
# ---------------------------------------------------------------------------

GRAPH_DIFFUSION_SOLVERS: list[Any] = [
    STTKirchhoffSolver(),
    STTKirchhoffDetrendedSolver(),
    GNMMarkovSolver(),
    GNMMarkovDetrendedSolver(),
    BondToBondTrackASolver(),
    BondToBondTrackADetrendedSolver(),
    RINBetweennessSolver(),
    QDGPSaarinenSolver(),
]


@pytest.mark.parametrize("solver", GRAPH_DIFFUSION_SOLVERS, ids=lambda s: s.metadata.solver_name)
def test_graph_diffusion_contract_and_se3_permutation_invariance(
    solver: Any, make_synthetic_protein: Any, se3_permute: Any
) -> None:
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.paradigm == "classical_physics"
    assert solver.metadata.taxonomy_group == "classical"
    assert solver.metadata.uses_external_ml is False

    struct, graph, ortho_keys = make_synthetic_protein(n_res=24)
    out1 = solver.solve(struct, graph, ortho_keys, seed=42)
    validated1 = SolverOutput.model_validate(out1)
    scores1 = np.asarray(validated1.residue_scores, dtype=np.float64)

    # Symmetry check whenever connectivity matrix is emitted
    C1: np.ndarray | None = None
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

    if C1 is not None and validated2.connectivity_matrix is not None:
        C2 = np.asarray(validated2.connectivity_matrix, dtype=np.float64)
        C2_aligned = C2[np.ix_(inv_perm, inv_perm)]
        max_c_drift = float(np.max(np.abs(C2_aligned - C1)))
        assert max_c_drift <= 1e-6, f"{solver.metadata.solver_name} connectivity_matrix SE(3)+perm drift={max_c_drift}"


def test_retired_compliance_solver_absent_from_registries() -> None:
    assert "stt_kirchhoff_compliance" not in CLASSICAL_SOLVER_REGISTRY
    assert "stt_kirchhoff_compliance" not in CLASSICAL_ABLATION_SOLVER_REGISTRY
    assert "STTKirchhoffComplianceSolver" not in dir(graph_diffusion)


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
    solver = RINBetweennessSolver()
    citation = str(solver.metadata.hyperparameters["citation_note"])
    assert "Amitai 2004" in citation and "Sethi 2009" in citation and "Rivalta 2012" in citation
    assert "distinct from del Sol 2006" in citation
    out = solver.solve(struct, g_barbell, [])
    assert int(np.argmax(out.residue_scores)) == 3


def test_bond_to_bond_track_a_excludes_source_edges(make_synthetic_protein: Any) -> None:
    """Source edges incident to orthosteric residues must be excluded from propensity scoring."""
    struct, graph, _ = make_synthetic_protein(n_res=6)
    W = np.zeros((6, 6), dtype=np.float64)
    for i in range(5):
        W[i, i + 1] = W[i + 1, i] = 1.0
    # Add non-covalent shortcut edges (0, 2) [source] and (1, 4) [non-source across cycle]
    W[0, 2] = W[2, 0] = 0.8
    W[1, 4] = W[4, 1] = 0.8
    nc_mask = np.zeros((6, 6), dtype=bool)
    nc_mask[0, 2] = nc_mask[2, 0] = True
    nc_mask[1, 4] = nc_mask[4, 1] = True
    g_test = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=6,
        beta=1.0,
        backbone_mask=(W > 0) & (~nc_mask),
        noncovalent_mask=nc_mask,
        eps_matrix=-W,
        weight_matrix=W,
        heavy_atom_edge_count=2,
        edge_class_counts={},
    )
    # Seed is residue 0 only; its incident non-covalent edge (0, 2) is a source edge.
    # The ONLY non-source weak edge is (1, 4), which carries nonzero current across the
    # cycle 0-1-4-3-2, so raw_pi must place 0.0 on residues 0 & 2 (zero M_{s,s} leak onto
    # the 1-hop non-orthosteric neighbor 2!) and 1.0 on residues 1 & 4.
    raw_pi, _ = _compute_bond_to_bond_track_a(struct, g_test, [struct.residues[0].key], use_qr=False, detrend=False)
    assert raw_pi[0] == pytest.approx(0.0, abs=1e-12)
    assert raw_pi[2] == pytest.approx(0.0, abs=1e-12)
    assert raw_pi[1] == pytest.approx(1.0, abs=1e-12)
    assert raw_pi[4] == pytest.approx(1.0, abs=1e-12)


def test_qdgp_saarinen_exact_ctqw_non_mutation_and_r3_native(
    make_synthetic_protein: Any,
) -> None:
    """Verify QDGPSaarinenSolver matches exact dense expm(-i*t*(A + alpha*diag(1_S))),
    never mutates graph.weight_matrix in place, and runs natively on Tier R3."""
    struct, graph, ortho_keys = make_synthetic_protein(n_res=10)
    W_before = graph.weight_matrix.copy()
    solver = QDGPSaarinenSolver(t=0.45, alpha=5.0)
    assert solver.metadata.taxonomy_group == "classical"
    assert solver.metadata.track == "A"
    assert solver.metadata.r3_policy == "native_ca"
    assert solver.metadata.uses_se3_canonicalization is False
    assert solver.metadata.raw_native_se3_drift == pytest.approx(0.0)
    assert solver.metadata.hyperparameters["is_quantum_inspired"] is True
    assert "qdgp_saarinen" in CLASSICAL_SOLVER_REGISTRY

    out = SolverOutput.model_validate(solver.solve(struct, graph, ortho_keys, seed=42))
    # Must NOT mutate input adjacency matrix in place (fixes upstream markgolds/qdgp H += D bug)
    assert np.array_equal(graph.weight_matrix, W_before)

    # Analytical dense reference: A_S = A_sym + alpha * diag(1_S)
    W_sym = 0.5 * (W_before + W_before.T)
    np.fill_diagonal(W_sym, 0.0)
    ortho_idx = [struct.key_to_idx[k] for k in ortho_keys]
    H_ref = W_sym.copy()
    for s in ortho_idx:
        H_ref[s, s] += 5.0
    U_ref = expm(-1j * 0.45 * H_ref)
    P_ref = np.abs(U_ref) ** 2
    scores_ref = np.sum(P_ref[:, ortho_idx], axis=1)
    C_ref = 0.5 * (P_ref + P_ref.T)
    np.fill_diagonal(C_ref, 0.0)

    assert np.allclose(out.residue_scores, scores_ref, atol=1e-10)
    assert out.connectivity_matrix is not None
    assert np.allclose(np.asarray(out.connectivity_matrix), C_ref, atol=1e-10)

    # Empty-seed fallback returns finite non-negative scores without raising
    out_empty = SolverOutput.model_validate(solver.solve(struct, graph, [], seed=42))
    assert len(out_empty.residue_scores) == len(struct.residues)
    assert np.all(np.isfinite(out_empty.residue_scores))

    # Tier R3 native execution
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=0.5)
    out_r3 = SolverOutput.model_validate(solver.solve(r3_struct, r3_graph, ortho_keys, seed=42))
    assert len(out_r3.residue_scores) == len(r3_struct.residues)
    assert float(np.std(out_r3.residue_scores)) > 0.0


def test_bagpype_r3_unsupported_raises_runtime_error(make_synthetic_protein: Any) -> None:
    struct, _, ortho_keys = make_synthetic_protein(n_res=16)
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=0.5)
    solver = BondToBondBagPypeSolver()
    assert solver.metadata.r3_policy == "unsupported"
    assert solver.metadata.uses_se3_canonicalization is True
    assert solver.metadata.raw_native_se3_drift == pytest.approx(0.69)
    assert solver.metadata.hyperparameters["r3_compatible"] is False
    assert solver.metadata.hyperparameters["exclude_source_edges"] is True
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(r3_struct, r3_graph, ortho_keys)


def test_bagpype_insertion_code_parsing_and_preserve_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_protein: Any,
) -> None:
    """Verify _BAGPYPE_WORKER_SCRIPT parses insertion codes ('100A') without int() crash
    and canonicalize_se3=False preserves input residue order in written PDB."""
    # Verify exact regex embedded in worker script handles insertion codes and negative resseq
    assert "_RNUM_ICODE_RE" in _BAGPYPE_WORKER_SCRIPT
    assert "src_edge_mask" in _BAGPYPE_WORKER_SCRIPT
    rnum_re = re.compile(r"^(-?\d+)([A-Za-z]?)$")
    for raw, exp in [("100A", (100, "A")), ("-5", (-5, "")), ("42B", (42, "B"))]:
        m = rnum_re.match(raw)
        assert m is not None
        assert (int(m.group(1)), m.group(2)) == exp

    struct, graph, _ = make_synthetic_protein(n_res=6)
    # Give residue 2 an insertion code ('100A') and reverse structure order to test preserve_order
    struct.residues[2] = struct.residues[2].model_copy(
        update={"auth_seq_id": 100, "ins_code": "A", "key": f"{struct.residues[2].chain}:100A"}
    )
    struct.key_to_idx = {r.key: i for i, r in enumerate(struct.residues)}
    ortho_keys = [struct.residues[0].key]

    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setattr(graph_diffusion, "biophys_python_path", lambda: fake_py)

    observed_preserve: list[bool] = []
    orig_write = graph_diffusion.write_cleaned_pdb

    def spy_write(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        observed_preserve.append(bool(kwargs.get("preserve_order", False)))
        return orig_write(*args, **kwargs)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_json = Path(cmd[4])
        out_json.write_text(
            json.dumps({"residue_pi": {"A|100|A": 0.75}, "n_atom_edges": 10, "n_weak_edges": 3}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(graph_diffusion, "write_cleaned_pdb", spy_write)
    monkeypatch.setattr(subprocess, "run", fake_run)

    out = SolverOutput.model_validate(BondToBondBagPypeSolver(canonicalize_se3=False).solve(struct, graph, ortho_keys))
    assert observed_preserve == [True]
    assert len(out.residue_scores) == 6
    assert np.isfinite(out.residue_scores[2])
    assert out.residue_scores[2] >= max(out.residue_scores) - 1e-12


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
