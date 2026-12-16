"""Unit and integration tests for allostery.classical.elastic_networks."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.linalg import eigh

from allostery._shared import (
    DEFAULT_SOLVER_TIMEOUT_SEC,
    biophys_python_path,
    degrade_structure_to_r3,
    resolve_solver_timeout_sec,
)
from allostery.classical import CLASSICAL_SOLVER_REGISTRY
from allostery.classical.elastic_networks import (
    ENMPRSANMDetrendedSolver,
    ENMPRSANMSolver,
    ENMPRSTrackADetrendedSolver,
    ENMPRSTrackASolver,
    ESSAProDySolver,
    ESSATrackASolver,
    GNMTransferEntropySolver,
    SBSMMASolver,
    compute_gnm_transfer_entropy,
)
from allostery.hybrid import HYBRID_SOLVER_REGISTRY
from allostery.interface import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph
from evalpipe.models import ResidueInfo, ResolutionTier

# ---------------------------------------------------------------------------
# Pure-Python Elastic Network solver tests
# ---------------------------------------------------------------------------

PURE_PYTHON_ENM_SOLVERS: list[Any] = [
    ENMPRSTrackASolver(),
    ENMPRSTrackADetrendedSolver(),
    ESSATrackASolver(),
    SBSMMASolver(),
    GNMTransferEntropySolver(),
]


@pytest.mark.parametrize("solver", PURE_PYTHON_ENM_SOLVERS, ids=lambda s: s.metadata.solver_name)
def test_elastic_networks_contract_and_se3_permutation_invariance(
    solver: Any,
    make_synthetic_protein: Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]],
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.paradigm == "classical_physics"
    assert solver.metadata.uses_external_ml is False

    struct, graph, ortho_keys = make_synthetic_protein(n_res=24)
    out1 = solver.solve(struct, graph, ortho_keys, seed=42)
    validated1 = SolverOutput.model_validate(out1)
    scores1 = np.asarray(validated1.residue_scores, dtype=np.float64)

    if validated1.connectivity_matrix is not None:
        C1 = np.asarray(validated1.connectivity_matrix, dtype=np.float64)
        assert C1.shape == (len(struct.residues), len(struct.residues))
        assert np.allclose(C1, C1.T, atol=1e-10)
        assert np.allclose(np.diag(C1), 0.0, atol=1e-12)

    x_struct, x_graph, inv_perm = se3_permute(struct, graph, seed=99)
    out2 = solver.solve(x_struct, x_graph, ortho_keys, seed=42)
    validated2 = SolverOutput.model_validate(out2)
    scores2 = np.asarray(validated2.residue_scores, dtype=np.float64)[inv_perm]

    max_drift = float(np.max(np.abs(scores2 - scores1)))
    assert max_drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={max_drift}"


def test_essa_prody_r3_fallback_runs_without_subprocess(
    make_synthetic_protein: Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]],
) -> None:
    struct, _, ortho_keys = make_synthetic_protein(n_res=16)
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=0.5)
    solver = ESSAProDySolver()
    assert solver.metadata.hyperparameters.get("r3_native") is False
    out = solver.solve(r3_struct, r3_graph, ortho_keys)
    assert out.metadata.hyperparameters.get("r3_fallback_triggered") is True
    assert len(out.residue_scores) == len(r3_struct.residues)
    ref = ESSATrackASolver(n_modes=solver.n_modes).solve(r3_struct, r3_graph, ortho_keys)
    assert np.allclose(out.residue_scores, ref.residue_scores, atol=1e-12)


def test_sbsmma_signed_delta_h_and_metadata(
    make_synthetic_protein: Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]],
) -> None:
    struct, graph, ortho_keys = make_synthetic_protein(n_res=24)
    solver = SBSMMASolver()
    assert solver.metadata.hyperparameters["hessian_cutoff_A"] == 25.0
    assert solver.metadata.hyperparameters["local_pot_cutoff_A"] == 11.0
    assert solver.metadata.hyperparameters["signed_delta_h"] is True
    out = solver.solve(struct, graph, ortho_keys)
    s = np.asarray(out.residue_scores, dtype=np.float64)
    assert abs(float(np.mean(s))) <= 1e-10
    assert np.any(s > 0.0) and np.any(s < 0.0)


def test_removed_wrapper_defined_solvers_absent_and_timeout_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "encom_nrgten" not in CLASSICAL_SOLVER_REGISTRY
    assert "bio3d_nma_cna" not in CLASSICAL_SOLVER_REGISTRY
    assert "bio3d_nma_cna" not in HYBRID_SOLVER_REGISTRY
    assert len(CLASSICAL_SOLVER_REGISTRY) == 25
    assert len(HYBRID_SOLVER_REGISTRY) == 7

    monkeypatch.delenv("EVALPIPE_SOLVER_TIMEOUT_SEC", raising=False)
    assert resolve_solver_timeout_sec() == pytest.approx(DEFAULT_SOLVER_TIMEOUT_SEC)
    assert resolve_solver_timeout_sec() == pytest.approx(7200.0)

    monkeypatch.setenv("EVALPIPE_SOLVER_TIMEOUT_SEC", "1800")
    assert resolve_solver_timeout_sec() == pytest.approx(1800.0)
    assert resolve_solver_timeout_sec(45.0) == pytest.approx(45.0)

    monkeypatch.setenv("EVALPIPE_SOLVER_TIMEOUT_SEC", "not-a-number")
    assert resolve_solver_timeout_sec() == pytest.approx(7200.0)

    with pytest.raises(ValueError, match="positive finite"):
        resolve_solver_timeout_sec(-10.0)


# ---------------------------------------------------------------------------
# Structure-backed integration tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_tier1_dev_elastic_networks_integration(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
) -> None:
    struct, graph, ortho_keys = reference_structure_r1
    for solver in PURE_PYTHON_ENM_SOLVERS:
        out = solver.solve(struct, graph, ortho_keys, seed=42)
        validated = SolverOutput.model_validate(out)
        assert len(validated.residue_scores) == len(struct.residues)
        assert np.std(validated.residue_scores) > 0.0


@pytest.mark.requires_structures
def test_tier1_dev_prody_integration(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    py_exe = biophys_python_path()
    if not py_exe.exists():
        pytest.skip("Isolated .tools/envs/biophys/bin/python not installed")

    struct, graph, ortho_keys = reference_structure_r1
    x_struct, x_graph, inv_perm = se3_permute(struct, graph, seed=77)

    for solver in (
        ENMPRSANMSolver(),
        ENMPRSANMDetrendedSolver(),
        ESSAProDySolver(),
    ):
        out1 = SolverOutput.model_validate(solver.solve(struct, graph, ortho_keys, seed=42))
        out2 = SolverOutput.model_validate(solver.solve(x_struct, x_graph, ortho_keys, seed=42))
        s1 = np.asarray(out1.residue_scores, dtype=np.float64)
        s2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
        assert np.std(s1) > 0.0
        assert float(np.max(np.abs(s2 - s1))) <= 1e-5


# ---------------------------------------------------------------------------
# GNMTransferEntropySolver (Info-GNM-RST)
# ---------------------------------------------------------------------------


def test_gnm_transfer_entropy_matlab_equivalence_asymmetry_and_invariance(
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    assert "gnm_transfer_entropy" in CLASSICAL_SOLVER_REGISTRY
    solver = GNMTransferEntropySolver()
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.taxonomy_group == "classical"
    assert solver.metadata.uses_external_ml is False
    assert solver.metadata.r3_policy == "native_ca"
    assert solver.metadata.uses_se3_canonicalization is False

    # Asymmetric 24-residue 3D fold so T_{i->j} != T_{j->i}
    rng = np.random.default_rng(2026)
    n = 24
    pts = np.cumsum(rng.normal(scale=2.4, size=(n, 3)), axis=0)
    net_te, tr_mut, tau = compute_gnm_transfer_entropy(pts, cutoff_A=7.5)

    # Exact scalar reference matching Zenodo 22079486 GNM_path_TE_CMI_MI_sidechain.m L172-243
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    K = -(d <= 7.5).astype(np.float64)
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(K, -np.sum(K, axis=1))
    l_vals, U = eigh(K)
    nz = l_vals > 1e-8
    G0 = (U[:, nz] / l_vals[nz]) @ U[:, nz].T
    cell_a = [
        (np.outer(U[:, k], U[:, k]) / l_vals[k]) if l_vals[k] > 0.01 else np.zeros((n, n))
        for k in range(n)
    ]
    ti_ref = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            a_ek = sum(cell_a[k][j, j] * math.exp(-l_vals[k] * tau) for k in range(n))
            b_ek = sum(cell_a[k][i, j] * math.exp(-l_vals[k] * tau) for k in range(n))
            a = G0[j, j] ** 2 - a_ek**2
            b = G0[i, i] * (G0[j, j] ** 2)
            c = 2.0 * G0[i, j] * a_ek * b_ek
            dd = -(b_ek**2 + G0[i, j] ** 2) * G0[j, j] - (a_ek**2) * G0[i, i]
            f = G0[j, j]
            g = G0[i, i] * G0[j, j] - G0[i, j] ** 2
            if a > 0 and (b + c + dd) > 0 and f > 0 and g > 0:
                ti_ref[i, j] = max(0.0, 0.5 * math.log(a) - 0.5 * math.log(b + c + dd) - 0.5 * math.log(f) + 0.5 * math.log(g))

            a_ek = sum(cell_a[k][i, i] * math.exp(-l_vals[k] * tau) for k in range(n))
            b_ek = sum(cell_a[k][j, i] * math.exp(-l_vals[k] * tau) for k in range(n))
            a = G0[i, i] ** 2 - a_ek**2
            b = G0[j, j] * (G0[i, i] ** 2)
            c = 2.0 * G0[j, i] * a_ek * b_ek
            dd = -(b_ek**2 + G0[j, i] ** 2) * G0[i, i] - (a_ek**2) * G0[j, j]
            f = G0[i, i]
            g = G0[j, j] * G0[i, i] - G0[j, i] ** 2
            if a > 0 and (b + c + dd) > 0 and f > 0 and g > 0:
                ti_ref[j, i] = max(0.0, 0.5 * math.log(a) - 0.5 * math.log(b + c + dd) - 0.5 * math.log(f) + 0.5 * math.log(g))

    assert float(np.max(np.abs(tr_mut - ti_ref))) <= 1e-12
    assert float(np.max(np.abs(tr_mut - tr_mut.T))) > 1e-4
    assert np.allclose(net_te, np.sum(ti_ref - ti_ref.T, axis=1), atol=1e-12)

    # Full SolverOutput + SE(3) & permutation invariance on R3
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            ins_code="",
            comp="GLY",
            ca_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            cb_or_centroid_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=5,
        )
        for i in range(n)
    ]
    struct_r3 = CleanedStructure(
        pdb_id="SYN_TE",
        cif_path="syn_te.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=4.5,
        title="Synthetic TE",
        resolution_tier=ResolutionTier.R3,
        b_factor_valid=False,
        b_factor_reason="r3",
        stripped_het_counts={},
        residues=residues,
        ca_coords=pts,
        cb_coords=pts.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 5, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=d,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", pts[i])] for i in range(n)],
    )
    graph = build_structural_graph(struct_r3)
    out1 = SolverOutput.model_validate(solver.solve(struct_r3, graph, [], seed=42))
    assert out1.connectivity_matrix is not None
    assert np.allclose(out1.residue_scores, net_te, atol=1e-12)

    # Genuine SE(3) + permutation invariance check on Tier R3
    x_r3, x_graph, inv_perm = se3_permute(struct_r3, graph, seed=101)
    out2 = SolverOutput.model_validate(solver.solve(x_r3, x_graph, [], seed=42))
    realigned = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
    assert float(np.max(np.abs(realigned - np.asarray(out1.residue_scores)))) <= 1e-6
