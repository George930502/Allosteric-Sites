"""Unit and integration tests for allostery.classical.elastic_networks."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.linalg import eigh

from allostery._shared import (
    REPO_ROOT,
    biophys_python_path,
    degrade_structure_to_r3,
)
from allostery.classical import (
    CLASSICAL_ABLATION_SOLVER_REGISTRY,
    CLASSICAL_SOLVER_REGISTRY,
)
from allostery.classical import elastic_networks as enm_mod
from allostery.classical._physics_math import build_anm_hessian, lowest_nonzero_modes
from allostery.classical.elastic_networks import (
    ENMPRSANMDetrendedSolver,
    ENMPRSANMSolver,
    ENMPRSTrackADetrendedSolver,
    ENMPRSTrackASolver,
    ESSAProDySolver,
    ESSATrackASolver,
    GNMTransferEntropySolver,
    SBSMMASolver,
    _average_degenerate_potentials,
    _build_sbsmma_bound_springs,
    _sbsmma_local_potentials,
    compute_gnm_transfer_entropy,
)
from allostery.interface import AllostericSolver, SolverOutput
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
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


def test_essa_prody_r3_unsupported_raises_runtime_error(
    make_synthetic_protein: Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]],
) -> None:
    struct, _, ortho_keys = make_synthetic_protein(n_res=16)
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=0.5)
    solver = ESSAProDySolver()
    assert solver.metadata.r3_policy == "unsupported"
    assert solver.metadata.hyperparameters.get("r3_compatible") is False
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(r3_struct, r3_graph, ortho_keys)


def test_sbsmma_hinsen_mmtk_constants_and_per_site_oligomer_clamping(
    make_synthetic_protein: Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]],
) -> None:
    struct, graph, ortho_keys = make_synthetic_protein(n_res=24)
    solver = SBSMMASolver()
    assert solver.metadata.hyperparameters["hessian_cutoff_A"] == 25.0
    assert solver.metadata.hyperparameters["local_pot_cutoff_A"] == 11.0
    assert solver.metadata.hyperparameters["short_range_formula"] == "860000*d_nm - 239000"
    assert solver.metadata.hyperparameters["force_field"] == "hinsen_2000_exact_mmtk"
    assert solver.metadata.hyperparameters["per_site_oligomer_clamping"] is True
    assert solver.metadata.hyperparameters["signed_delta_h"] is True
    out = solver.solve(struct, graph, ortho_keys)
    s = np.asarray(out.residue_scores, dtype=np.float64)
    assert abs(float(np.mean(s))) <= 1e-10
    assert np.any(s > 0.0) and np.any(s < 0.0)

    # Verify exact numerical agreement with Hinsen (2000) / MMTK_deformation.c:75
    # k(d < 4 A) = 860000*d_nm - 239000, k(4 <= d <= 25 A) = 128 / d_nm^6
    # on a 2-chain dimer whose two active sites are 15 A apart (< 25 A Hessian cutoff,
    # > 10 A site_cluster_cutoff_A) so cross-site springs are NOT cross-clamped.
    rng = np.random.default_rng(7)
    n_chain = 10
    chain_a = np.column_stack(
        [np.arange(n_chain) * 3.8, np.sin(np.arange(n_chain)) * 2.0, rng.normal(scale=0.5, size=n_chain)]
    )
    # Chain B offset by 15.0 A in y: within 25 A Hessian cutoff, separated by > 10 A site clustering
    chain_b = chain_a + np.array([0.0, 15.0, 0.0])
    pts = np.vstack([chain_a, chain_b])
    n_tot = pts.shape[0]
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"{'A' if i < n_chain else 'B'}:{(i % n_chain) + 1}",
            chain="A" if i < n_chain else "B",
            auth_seq_id=(i % n_chain) + 1,
            ins_code="",
            comp="ALA",
            ca_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            cb_or_centroid_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=5,
        )
        for i in range(n_tot)
    ]
    dimer = CleanedStructure(
        pdb_id="DIM1",
        cif_path="dim1.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic Dimer",
        resolution_tier=ResolutionTier.R3,
        b_factor_valid=False,
        b_factor_reason="r3",
        stripped_het_counts={},
        residues=residues,
        ca_coords=pts,
        cb_coords=pts.copy(),
        rsasa_array=np.full(n_tot, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n_tot, 5, dtype=np.int64),
        z_b_array=np.zeros(n_tot, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", pts[i])] for i in range(n_tot)],
    )
    dimer_graph = build_structural_graph(dimer)
    # Two distinct active sites: A:{1,2} and B:{1,2}, 15 A apart
    dimer_ortho = ["A:1", "A:2", "B:1", "B:2"]
    out_per_site = solver.solve(dimer, dimer_graph, dimer_ortho)
    # Compare against exact analytical Hinsen + per-site (no cross-site) clamping reference
    hess_mask = (dmat > 0.0) & (dmat <= 25.0)
    d_nm = np.where(hess_mask, np.maximum(dmat, 1.0), 1.0) / 10.0
    k0 = np.where(
        hess_mask,
        np.where(d_nm < 0.4, np.maximum(1.0, 860000.0 * d_nm - 239000.0), 128.0 / (d_nm**6)),
        0.0,
    )
    k_per_site = k0.copy()
    for site in ([0, 1], [10, 11]):
        idx_arr = np.asarray(site, dtype=np.int64)
        k_per_site[np.ix_(idx_arr, idx_arr)] += 100.0 * k0[np.ix_(idx_arr, idx_arr)]
    H_f = build_anm_hessian(pts, dmat, k0)
    H_b = build_anm_hessian(pts, dmat, k_per_site)
    _, vf = lowest_nonzero_modes(H_f, 10, 1)
    _, vb = lowest_nonzero_modes(H_b, 10, 1)
    ni, nj = np.where(np.triu((dmat > 0.0) & (dmat <= 11.0), k=1))
    pf = _sbsmma_local_potentials(vf, ni, nj, n_tot)
    pb = _sbsmma_local_potentials(vb, ni, nj, n_tot)
    dg = 0.5 * 0.6 * np.sum(np.log((pb + 1e-12) / (pf + 1e-12)), axis=1)
    dh_ref = dg - float(np.mean(dg))
    assert np.allclose(out_per_site.residue_scores, dh_ref, atol=1e-10)
    # Within-chain-first clustering NEVER cross-clamps distinct chains even at large cutoff
    out_large_cutoff = SBSMMASolver(site_cluster_cutoff_A=30.0).solve(dimer, dimer_graph, dimer_ortho)
    assert np.allclose(out_per_site.residue_scores, out_large_cutoff.residue_scores, atol=1e-10)


def test_sbsmma_symmetric_dimer_distant_anchor_zero_cross_chain_and_no_double_stiffening(
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    """7PND_7POQ_7WK-like symmetric dimer with distant intra-chain anchor.

    Verifies:
    1. Clustering occurs within each chain first (never merging A:1 and B:1 at d=11.6 A
       even when site_cluster_cutoff_A=15.0 A).
    2. Distant intra-chain anchor (d > 25 A to intra-chain pocket A:9..12) never triggers
       a 25 A cross-chain sphere fallback.
    3. Pure-singleton dimer (["A:1", "B:1"] at d=11.6 A) restricts fallback strictly to
       same-chain local neighbors (<= 8 A) with zero cross-chain stiffening.
    4. Idempotent boolean mask guarantees max(k_bound / k0) == 1 + alpha (101.0x, i.e.
       exact +100.0 * k0 increment) and NEVER 201.0x double-stiffening.
    """
    n_chain = 12
    # Extended helix-like chain A where A:1 is at x=0 and A:9..12 are at x=30.4..41.8 A (> 27 A away)
    xs = np.arange(n_chain, dtype=np.float64) * 3.8
    chain_a = np.column_stack([xs, np.sin(np.arange(n_chain) * 0.7) * 1.5, np.cos(np.arange(n_chain) * 0.5) * 1.2])
    # Symmetric chain B offset by 11.6 A along y (mirrors 7PND d(A:108, B:108) = 11.6 A < 25 A)
    chain_b = chain_a + np.array([0.0, 11.6, 0.0])
    pts = np.vstack([chain_a, chain_b])
    n_tot = pts.shape[0]
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    chains = ["A"] * n_chain + ["B"] * n_chain

    hess_mask = (dmat > 0.0) & (dmat <= 25.0)
    d_nm = np.where(hess_mask, np.maximum(dmat, 1.0), 1.0) / 10.0
    k0 = np.where(
        hess_mask,
        np.where(d_nm < 0.4, np.maximum(1.0, 860000.0 * d_nm - 239000.0), 128.0 / (d_nm**6)),
        0.0,
    )
    k0 = 0.5 * (k0 + k0.T)
    np.fill_diagonal(k0, 0.0)

    cross_chain = np.array([[chains[i] != chains[j] for j in range(n_tot)] for i in range(n_tot)], dtype=bool)
    assert float(dmat[0, n_chain]) == pytest.approx(11.6, abs=1e-6)
    assert float(np.min(dmat[0, 8:12])) > 25.0

    # Case 1: 7PND-like orthosteric layout: distant anchor (0 / 12) + 4-residue pocket (8..11 / 20..23)
    ortho_7pnd_like = [0, 8, 9, 10, 11, n_chain, n_chain + 8, n_chain + 9, n_chain + 10, n_chain + 11]
    for cutoff in (10.0, 15.0):
        k_bound, stiffened = _build_sbsmma_bound_springs(
            k0,
            dmat,
            chains,
            ortho_7pnd_like,
            alpha=100.0,
            site_cluster_cutoff_A=cutoff,
            singleton_fallback_cutoff_A=8.0,
        )
        # Zero cross-chain stiffening (never merges A:1 with B:1 or stiffens cross-chain sphere)
        assert int(np.sum(stiffened & cross_chain)) == 0
        # Exact 12 intra-site undirected springs (6 on A:9..12 + 6 on B:9..12), zero 25 A sphere
        assert int(np.sum(np.triu(stiffened, k=1))) == 12
        # Exact paper multiplier (1 + alpha = 101.0, additive delta <= 100.0 * k0; never 201.0)
        pos = k0 > 0.0
        ratios = k_bound[pos] / k0[pos]
        assert float(np.max(ratios)) == pytest.approx(101.0, rel=1e-12)
        assert float(np.max((k_bound[pos] - k0[pos]) / k0[pos])) == pytest.approx(100.0, rel=1e-12)

    # Case 2: Pure-singleton dimer ["A:1", "B:1"] at d=11.6 A -> local same-chain fallback only, no double-stiffening
    k_sing, stiff_sing = _build_sbsmma_bound_springs(
        k0,
        dmat,
        chains,
        [0, n_chain],
        alpha=100.0,
        site_cluster_cutoff_A=10.0,
        singleton_fallback_cutoff_A=8.0,
    )
    assert int(np.sum(stiff_sing & cross_chain)) == 0
    assert not stiff_sing[0, n_chain]
    # Every stiffened spring must be strictly <= 8.0 A (never 25 A sphere)
    stiff_i, stiff_j = np.where(np.triu(stiff_sing, k=1))
    assert stiff_i.size > 0
    assert float(np.max(dmat[stiff_i, stiff_j])) <= 8.0
    pos = k0 > 0.0
    assert float(np.max(k_sing[pos] / k0[pos])) == pytest.approx(101.0, rel=1e-12)

    # End-to-end SBSMMASolver: cutoff=10 A vs 15 A agree exactly and preserve SE(3)+perm invariance
    residues = [
        ResidueInfo(
            key=f"{chains[i]}:{(i % n_chain) + 1}",
            chain=chains[i],
            auth_seq_id=(i % n_chain) + 1,
            ins_code="",
            comp="ALA",
            ca_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            cb_or_centroid_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=5,
        )
        for i in range(n_tot)
    ]
    dimer_7pnd = CleanedStructure(
        pdb_id="DIM7PND",
        cif_path="dim7pnd.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="7PND-like symmetric dimer",
        resolution_tier=ResolutionTier.R3,
        b_factor_valid=False,
        b_factor_reason="r3",
        stripped_het_counts={},
        residues=residues,
        ca_coords=pts,
        cb_coords=pts.copy(),
        rsasa_array=np.full(n_tot, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n_tot, 5, dtype=np.int64),
        z_b_array=np.zeros(n_tot, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", pts[i])] for i in range(n_tot)],
    )
    g_7pnd = build_structural_graph(dimer_7pnd)
    ortho_keys = [residues[i].key for i in ortho_7pnd_like]
    out10 = SBSMMASolver(site_cluster_cutoff_A=10.0).solve(dimer_7pnd, g_7pnd, ortho_keys, seed=42)
    out15 = SBSMMASolver(site_cluster_cutoff_A=15.0).solve(dimer_7pnd, g_7pnd, ortho_keys, seed=42)
    assert np.allclose(out10.residue_scores, out15.residue_scores, atol=1e-12)

    x_struct, x_graph, inv_perm = se3_permute(dimer_7pnd, g_7pnd, seed=314)
    out_x = SBSMMASolver().solve(x_struct, x_graph, ortho_keys, seed=42)
    assert float(np.max(np.abs(np.asarray(out_x.residue_scores)[inv_perm] - np.asarray(out10.residue_scores)))) <= 1e-6


def test_removed_wrapper_defined_solvers_absent_from_classical_registry() -> None:
    assert "encom_nrgten" not in CLASSICAL_SOLVER_REGISTRY
    assert "bio3d_nma_cna" not in CLASSICAL_SOLVER_REGISTRY
    assert "proflex_rigidity" not in CLASSICAL_SOLVER_REGISTRY
    assert "stt_kirchhoff_compliance" not in CLASSICAL_SOLVER_REGISTRY
    assert "qdgp_saarinen" in CLASSICAL_SOLVER_REGISTRY
    assert len(CLASSICAL_SOLVER_REGISTRY) >= 1
    assert len(CLASSICAL_ABLATION_SOLVER_REGISTRY) >= 1
    assert set(CLASSICAL_SOLVER_REGISTRY).isdisjoint(CLASSICAL_ABLATION_SOLVER_REGISTRY)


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
        assert float(np.max(np.abs(s2 - s1))) <= 1e-6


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
    cell_a = [(np.outer(U[:, k], U[:, k]) / l_vals[k]) if l_vals[k] > 0.01 else np.zeros((n, n)) for k in range(n)]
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
                ti_ref[i, j] = max(
                    0.0, 0.5 * math.log(a) - 0.5 * math.log(b + c + dd) - 0.5 * math.log(f) + 0.5 * math.log(g)
                )

            a_ek = sum(cell_a[k][i, i] * math.exp(-l_vals[k] * tau) for k in range(n))
            b_ek = sum(cell_a[k][j, i] * math.exp(-l_vals[k] * tau) for k in range(n))
            a = G0[i, i] ** 2 - a_ek**2
            b = G0[j, j] * (G0[i, i] ** 2)
            c = 2.0 * G0[j, i] * a_ek * b_ek
            dd = -(b_ek**2 + G0[j, i] ** 2) * G0[i, i] - (a_ek**2) * G0[j, j]
            f = G0[i, i]
            g = G0[j, j] * G0[i, i] - G0[j, i] ** 2
            if a > 0 and (b + c + dd) > 0 and f > 0 and g > 0:
                ti_ref[j, i] = max(
                    0.0, 0.5 * math.log(a) - 0.5 * math.log(b + c + dd) - 0.5 * math.log(f) + 0.5 * math.log(g)
                )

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


# ---------------------------------------------------------------------------
# Degenerate Eigenspace, Multiplet Completion, and Cache Invalidation Tests
# ---------------------------------------------------------------------------


def _make_cyclic_homo_oligomer(
    n_fold: int = 3,
    n_per_chain: int = 12,
    *,
    round_decimals: int | None = None,
) -> CleanedStructure:
    """Build an exact ``C_n`` symmetric homo-oligomer with 2D degenerate ``E``-irreps."""
    base_ca: list[np.ndarray] = []
    base_atoms: list[list[tuple[str, str, np.ndarray]]] = []
    for k in range(n_per_chain):
        ang = 0.9 * k
        rad = 8.0 + 1.5 * math.cos(0.5 * k)
        ca = np.array([rad * math.cos(ang) + 6.0, rad * math.sin(ang), 2.5 * k], dtype=np.float64)
        n_xyz = ca + np.array([-1.2, 0.4, -0.6], dtype=np.float64)
        c_xyz = ca + np.array([1.2, -0.3, 0.7], dtype=np.float64)
        o_xyz = c_xyz + np.array([0.0, 1.2, 0.1], dtype=np.float64)
        cb_xyz = ca + np.array([0.5, 0.8, 1.1], dtype=np.float64)
        base_ca.append(ca)
        base_atoms.append(
            [("N", "N", n_xyz), ("CA", "C", ca), ("C", "C", c_xyz), ("O", "O", o_xyz), ("CB", "C", cb_xyz)]
        )

    chain_labels = [chr(ord("A") + ci) for ci in range(n_fold)]
    residues: list[ResidueInfo] = []
    ca_list: list[np.ndarray] = []
    cb_list: list[np.ndarray] = []
    heavy: list[list[tuple[str, str, np.ndarray]]] = []
    for ci, ch in enumerate(chain_labels):
        theta = 2.0 * math.pi * ci / float(n_fold)
        rot = np.array(
            [
                [math.cos(theta), -math.sin(theta), 0.0],
                [math.sin(theta), math.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        for k in range(n_per_chain):
            ca = rot @ base_ca[k]
            atoms = [(an, el, rot @ xyz) for an, el, xyz in base_atoms[k]]
            if round_decimals is not None:
                ca = np.round(ca, round_decimals)
                atoms = [(an, el, np.round(xyz, round_decimals)) for an, el, xyz in atoms]
            cb = atoms[4][2]
            residues.append(
                ResidueInfo(
                    key=f"{ch}:{k + 1}",
                    chain=ch,
                    auth_seq_id=k + 1,
                    ins_code="",
                    comp="ALA",
                    ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                    cb_or_centroid_xyz=(float(cb[0]), float(cb[1]), float(cb[2])),
                    rsasa=0.5,
                    ca_neighbors_10a=6,
                    z_b=0.0,
                )
            )
            ca_list.append(ca)
            cb_list.append(cb)
            heavy.append(atoms)

    ca_arr = np.vstack(ca_list)
    cb_arr = np.vstack(cb_list)
    diff = ca_arr[:, None, :] - ca_arr[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    n = len(residues)
    return CleanedStructure(
        pdb_id=f"SYN_C{n_fold}",
        cif_path=Path(f"syn_c{n_fold}.cif"),
        chains=chain_labels,
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title=f"Synthetic C{n_fold} oligomer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=False,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_arr,
        cb_coords=cb_arr,
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 6, dtype=np.int32),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy,
    )


def _subunit_score_asymmetry(structure: CleanedStructure, scores: np.ndarray) -> float:
    by_ch: dict[str, list[tuple[int, float]]] = {}
    for i, r in enumerate(structure.residues):
        by_ch.setdefault(r.chain, []).append((r.auth_seq_id, float(scores[i])))
    chains = sorted(by_ch)
    arrs = [np.asarray([v for _, v in sorted(by_ch[ch])], dtype=np.float64) for ch in chains]
    return float(max(np.max(np.abs(arrs[0] - other)) for other in arrs[1:]))


def test_sbsmma_degenerate_eigenspace_se3_invariance_and_cn_symmetry(
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    """SBSMMASolver preserves O(d) invariance and C_n symmetry on degenerate irreps."""
    # Exact C3 trimer (symmetric and asymmetric orthosteric seeds) + 3-decimal P4 C4 tetramer
    c3 = _make_cyclic_homo_oligomer(n_fold=3, n_per_chain=12)
    g_c3 = build_structural_graph(c3)
    c3_sym_ortho = ["A:2", "A:3", "B:2", "B:3", "C:2", "C:3"]
    c3_asym_ortho = ["A:2", "A:3"]
    solver = SBSMMASolver()

    base_sym = np.asarray(solver.solve(c3, g_c3, c3_sym_ortho, seed=42).residue_scores, dtype=np.float64)
    assert _subunit_score_asymmetry(c3, base_sym) <= 1e-6
    for rot_seed in (11, 42, 99):
        xc3, xgc3, inv = se3_permute(c3, g_c3, seed=rot_seed)
        rot_sym = np.asarray(solver.solve(xc3, xgc3, c3_sym_ortho, seed=42).residue_scores, dtype=np.float64)[inv]
        assert float(np.max(np.abs(rot_sym - base_sym))) <= 1e-6

    # Asymmetric clamping: H_free has straddling 2D multiplet while H_bound breaks C3 symmetry
    base_asym = np.asarray(solver.solve(c3, g_c3, c3_asym_ortho, seed=42).residue_scores, dtype=np.float64)
    xc3, xgc3, inv = se3_permute(c3, g_c3, seed=77)
    rot_asym = np.asarray(solver.solve(xc3, xgc3, c3_asym_ortho, seed=42).residue_scores, dtype=np.float64)[inv]
    assert float(np.max(np.abs(rot_asym - base_asym))) <= 1e-6

    # Exact %.3f P4 C4 tetramer
    c4 = _make_cyclic_homo_oligomer(n_fold=4, n_per_chain=10, round_decimals=3)
    g_c4 = build_structural_graph(c4)
    c4_ortho = ["A:2", "A:3", "B:2", "B:3", "C:2", "C:3", "D:2", "D:3"]
    base_c4 = np.asarray(solver.solve(c4, g_c4, c4_ortho, seed=42).residue_scores, dtype=np.float64)
    assert _subunit_score_asymmetry(c4, base_c4) <= 1e-6
    xc4, xgc4, inv4 = se3_permute(c4, g_c4, seed=55)
    rot_c4 = np.asarray(solver.solve(xc4, xgc4, c4_ortho, seed=42).residue_scores, dtype=np.float64)[inv4]
    assert float(np.max(np.abs(rot_c4 - base_c4))) <= 1e-6

    # Non-degenerate modes stay bit-for-bit identical under _average_degenerate_potentials
    pot_raw = np.array([[1.0, 2.0, 4.0], [3.0, 6.0, 8.0]], dtype=np.float64)
    assert np.array_equal(
        _average_degenerate_potentials(pot_raw, np.array([1.0, 2.0, 3.0]), degeneracy_tol=1e-4),
        pot_raw,
    )
    avg_deg = _average_degenerate_potentials(pot_raw, np.array([1.0, 2.0, 2.0 + 1e-7]), degeneracy_tol=1e-4)
    assert np.allclose(avg_deg, [[1.0, 3.0, 3.0], [3.0, 7.0, 7.0]], atol=1e-12)


def test_essa_track_a_completes_straddling_degenerate_multiplet(
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    """ESSATrackASolver completes degenerate multiplets straddling n_modes."""
    syn = _make_cyclic_homo_oligomer(n_fold=3, n_per_chain=12)
    g_syn = build_structural_graph(syn)

    # Pure SO(3)+translation with freshly rebuilt GraphBundle (W_diff ~ 1e-14)
    rng = np.random.default_rng(123)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    trans = np.array([13.7, -24.2, 8.9], dtype=np.float64)
    rot_ca = syn.ca_coords @ q.T + trans
    rot_cb = syn.cb_coords @ q.T + trans
    rot_heavy = [[(an, el, xyz @ q.T + trans) for an, el, xyz in atoms] for atoms in syn.heavy_atoms_by_idx]
    diff = rot_ca[:, None, :] - rot_ca[None, :, :]
    syn_rot = CleanedStructure(
        **{
            **syn.__dict__,
            "ca_coords": rot_ca,
            "cb_coords": rot_cb,
            "heavy_atoms_by_idx": rot_heavy,
            "ca_dmat": np.sqrt(np.sum(diff * diff, axis=-1)),
            "residues": [
                r.model_copy(update={"ca_xyz": tuple(rot_ca[i]), "cb_or_centroid_xyz": tuple(rot_cb[i])})
                for i, r in enumerate(syn.residues)
            ],
        }
    )
    g_syn_rot = build_structural_graph(syn_rot)

    solver = ESSATrackASolver(n_modes=10)
    s_orig = np.asarray(solver.solve(syn, g_syn, []).residue_scores, dtype=np.float64)
    s_rot = np.asarray(solver.solve(syn_rot, g_syn_rot, []).residue_scores, dtype=np.float64)
    assert float(np.max(np.abs(s_orig - s_rot))) <= 1e-6
    assert _subunit_score_asymmetry(syn, s_orig) <= 1e-6

    x_syn, x_graph, inv = se3_permute(syn, g_syn, seed=42)
    s_perm = np.asarray(solver.solve(x_syn, x_graph, []).residue_scores, dtype=np.float64)[inv]
    assert float(np.max(np.abs(s_perm - s_orig))) <= 1e-6


def test_essa_prody_cache_invalidates_on_sidechain_repack_and_atom_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_protein: Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]],
) -> None:
    """ESSAProDySolver._cache hashes all heavy-atom coords and metadata, not just CA."""
    st_a, g_a, _ = make_synthetic_protein(n_res=16)
    # Identical pdb_id, resolution_tier, keys, ca_coords, and per-residue atom_counts,
    # but all non-CA heavy atoms are repacked by +6.0 A.
    heavy_b = [
        [
            (an, el, xyz.copy() if an.strip().upper() == "CA" else xyz + np.array([6.0, 0.0, 0.0]))
            for an, el, xyz in atoms
        ]
        for atoms in st_a.heavy_atoms_by_idx
    ]
    st_b = CleanedStructure(**{**st_a.__dict__, "heavy_atoms_by_idx": heavy_b})
    g_b = build_structural_graph(st_b)

    # Identical coordinates and atom counts, but mutated non-CA atom element on residue 0
    heavy_c = [list(atoms) for atoms in st_a.heavy_atoms_by_idx]
    an0, _el0, xyz0 = heavy_c[0][0]
    heavy_c[0][0] = (an0, "S", xyz0.copy())
    st_c = CleanedStructure(**{**st_a.__dict__, "heavy_atoms_by_idx": heavy_c})

    fake_py = tmp_path / "biophys_python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(enm_mod, "biophys_python_path", lambda: fake_py)

    call_count = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal call_count
        call_count += 1
        in_npz = Path(cmd[2])
        out_npy = Path(cmd[5])
        data = np.load(in_npz, allow_pickle=True)
        coords = np.asarray(data["coords"], dtype=np.float64)
        elems = [str(x) for x in data["elements"]]
        resnums = np.asarray(data["resnums"], dtype=np.int64)
        n_res = int(np.max(resnums))
        z = np.zeros(n_res, dtype=np.float64)
        for r_idx in range(1, n_res + 1):
            mask = resnums == r_idx
            elem_bias = sum(0.01 * ord(elems[i][0]) for i in np.where(mask)[0])
            z[r_idx - 1] = float(np.mean(np.linalg.norm(coords[mask], axis=1))) + elem_bias
        np.save(out_npy, z)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    reused = ESSAProDySolver()
    out_a1 = np.asarray(reused.solve(st_a, g_a, []).residue_scores, dtype=np.float64)
    assert call_count == 1
    # Identical structure with different graph object must still hit _cache (N1/N2 reuse)
    out_a2 = np.asarray(reused.solve(st_a, g_b, []).residue_scores, dtype=np.float64)
    assert call_count == 1
    assert np.array_equal(out_a1, out_a2)

    # Repacked sidechains with identical CA & atom_counts MUST miss _cache and match fresh solver
    out_b_reused = np.asarray(reused.solve(st_b, g_b, []).residue_scores, dtype=np.float64)
    assert call_count == 2
    out_b_fresh = np.asarray(ESSAProDySolver().solve(st_b, g_b, []).residue_scores, dtype=np.float64)
    assert call_count == 3
    assert float(np.max(np.abs(out_b_reused - out_a1))) > 0.5
    assert float(np.max(np.abs(out_b_reused - out_b_fresh))) == 0.0

    # Mutated heavy-atom element with identical coordinates MUST miss _cache
    out_c = np.asarray(reused.solve(st_c, g_a, []).residue_scores, dtype=np.float64)
    assert call_count == 4
    assert float(np.max(np.abs(out_c - out_a1))) > 0.0


@pytest.mark.requires_structures
def test_real_c3_oligomers_sbsmma_and_essa_track_a_symmetry_invariance(
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    """Structure-backed SBSMMA (9HS0) and ESSA Track A (3TH7) symmetry verification on C3 assemblies."""
    cif_9hs0 = REPO_ROOT / "data" / "benchmarks" / "structures" / "pdb_00009hs0_asm1.cif"
    cif_3th7 = REPO_ROOT / "data" / "benchmarks" / "structures" / "pdb_00003th7_asm1.cif"
    if not cif_9hs0.exists() or not cif_3th7.exists():
        pytest.skip("aux_rigid_negatives C3 structures (9HS0/3TH7) not fetched")

    st9 = load_and_clean_structure(cif_9hs0)
    g9 = build_structural_graph(st9)
    ortho9 = ["A:12", "A:13", "A-2:12", "A-2:13", "A-3:12", "A-3:13"]
    sbs = SBSMMASolver()
    o0 = np.asarray(sbs.solve(st9, g9, ortho9, seed=42).residue_scores, dtype=np.float64)
    xs9, xg9, inv9 = se3_permute(st9, g9, seed=42)
    o1 = np.asarray(sbs.solve(xs9, xg9, ortho9, seed=42).residue_scores, dtype=np.float64)[inv9]
    assert float(np.max(np.abs(o1 - o0))) <= 1e-6
    assert _subunit_score_asymmetry(st9, o0) <= 1e-6

    st3 = load_and_clean_structure(cif_3th7)
    g3 = build_structural_graph(st3)
    s10 = np.asarray(ESSATrackASolver(n_modes=10).solve(st3, g3, []).residue_scores, dtype=np.float64)
    s11 = np.asarray(ESSATrackASolver(n_modes=11).solve(st3, g3, []).residue_scores, dtype=np.float64)
    assert np.allclose(s10, s11, atol=1e-12)
    assert _subunit_score_asymmetry(st3, s10) <= 1e-4
