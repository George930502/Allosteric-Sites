"""Unit tests for allostery.classical.conformational_modes (BindingLeverageSolver / STRESS)."""

from __future__ import annotations

import numpy as np

from allostery.classical import CLASSICAL_SOLVER_REGISTRY
from allostery.classical.conformational_modes import (
    BindingLeverageSolver,
    compute_binding_leverage_scores,
)
from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, build_structural_graph
from evalpipe.models import ResidueInfo, ResolutionTier


def test_binding_leverage_registry_and_metadata_compliance() -> None:
    assert "binding_leverage_stress" in CLASSICAL_SOLVER_REGISTRY
    assert CLASSICAL_SOLVER_REGISTRY["binding_leverage_stress"] is BindingLeverageSolver
    assert "covib_allatom_zigzag_fpocket" not in CLASSICAL_SOLVER_REGISTRY

    solver = BindingLeverageSolver(n_trials=30, n_steps=40)
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == "binding_leverage_stress"
    assert meta.family == "conformational_modes"
    assert meta.paradigm == "classical_physics"
    assert meta.taxonomy_group == "classical"
    assert meta.track == "B"
    assert meta.uses_orthosteric_seed is False
    assert meta.uses_custom_graph is True
    assert meta.uses_external_ml is False
    assert meta.r3_policy == "native_ca"
    assert meta.uses_se3_canonicalization is True


def test_binding_leverage_stress_invariance_and_r3() -> None:
    solver = BindingLeverageSolver(n_trials=30, n_steps=40)

    # Build compact 28-residue globular synthetic protein
    rng = np.random.default_rng(11)
    n = 28
    theta = np.linspace(0.0, 4.0 * np.pi, n)
    ca = np.column_stack([6.5 * np.cos(theta), 6.5 * np.sin(theta), 1.2 * np.arange(n)])
    ca += rng.normal(scale=0.3, size=ca.shape)
    residues = []
    heavy_r1 = []
    for i in range(n):
        pt = ca[i]
        residues.append(
            ResidueInfo(
                key=f"A:{i + 1}",
                chain="A",
                auth_seq_id=i + 1,
                ins_code="",
                comp="ALA",
                ca_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                cb_or_centroid_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                rsasa=0.5,
                ca_neighbors_10a=6,
            )
        )
        heavy_r1.append([("CA", "C", pt), ("CB", "C", pt + np.array([0.8, 0.5, 0.0]))])
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    struct = CleanedStructure(
        pdb_id="SYN_BL",
        cif_path="syn_bl.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic BL",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="syn",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=ca.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 6, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_r1,
    )
    graph = build_structural_graph(struct)
    out1 = SolverOutput.model_validate(solver.solve(struct, graph, [], seed=42))
    assert len(out1.residue_scores) == n
    assert np.all(np.isfinite(out1.residue_scores))

    # Direct helper check on tiny input (<4 residues -> zeros)
    tiny = compute_binding_leverage_scores(ca[:3], n_trials=10, n_steps=10, seed=42)
    assert tiny.shape == (3,)
    assert np.allclose(tiny, 0.0)

    # SE(3) + permutation invariance across R1 -> R3
    q, _ = np.linalg.qr(np.random.default_rng(99).normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    perm = np.random.default_rng(99).permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)
    ca_x = ca[perm] @ q.T + np.array([12.0, -7.0, 5.0])
    res_x = [
        residues[int(i)].model_copy(
            update={
                "ca_xyz": (float(ca_x[k, 0]), float(ca_x[k, 1]), float(ca_x[k, 2])),
                "cb_or_centroid_xyz": (float(ca_x[k, 0]), float(ca_x[k, 1]), float(ca_x[k, 2])),
            }
        )
        for k, i in enumerate(perm)
    ]
    struct_x = CleanedStructure(
        pdb_id="SYN_BL",
        cif_path="syn_bl.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic BL",
        resolution_tier=ResolutionTier.R3,
        b_factor_valid=False,
        b_factor_reason="r3",
        stripped_het_counts={},
        residues=res_x,
        ca_coords=ca_x,
        cb_coords=ca_x.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 6, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat[np.ix_(perm, perm)],
        key_to_idx={r.key: k for k, r in enumerate(res_x)},
        heavy_atoms_by_idx=[[("CA", "C", ca_x[k])] for k in range(n)],
    )
    out2 = SolverOutput.model_validate(solver.solve(struct_x, graph, [], seed=42))
    drift = float(
        np.max(np.abs(np.asarray(out2.residue_scores)[inv_perm] - np.asarray(out1.residue_scores)))
    )
    assert drift <= 1e-6
