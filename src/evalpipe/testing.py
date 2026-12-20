"""Public structure-free testing helpers for collaborator and template ``AllostericSolver`` suites.

Provides deterministic synthetic protein inputs and reusable assertions for the
``evalpipe`` solver contract, resolution tiers (R1/R2/R3), determinism, and
SE(3) + residue-permutation invariance without importing private harness internals.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from evalpipe._validation import validate_finite_float, validate_strict_int
from evalpipe.contract import AllostericSolver, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.invariance import align_solver_output, make_se3_permuted_bundle
from evalpipe.models import ResidueInfo, ResolutionTier


def build_synthetic_test_structure(
    *,
    n_residues: int = 8,
    resolution_tier: ResolutionTier = ResolutionTier.R1,
    b_factor_valid: bool = True,
    pdb_id: str = "SYNTH_TEST",
    beta: float = 0.5,
) -> tuple[CleanedStructure, GraphBundle, list[str]]:
    """Build a deterministic synthetic ``(CleanedStructure, GraphBundle, orthosteric_keys)`` tuple.

    Constructs a structure-free helical test protein with consistent Cα/Cβ coordinates,
    resolution-tier-appropriate heavy-atom lists (R1 full, R2 up to Cβ, R3 Cα-only),
    calibrated or uncalibrated B-factors, rSASA, ``int32`` 10 Å neighbor counts, and a
    canonical ``GraphBundle`` with negative physical edge energies.
    """
    n_res = validate_strict_int(n_residues, "n_residues", min_value=3)
    beta_f = validate_finite_float(beta, "beta", min_value=0.0, strict_low=True)

    ca_coords = np.zeros((n_res, 3), dtype=np.float64)
    for i in range(n_res):
        ca_coords[i] = [3.8 * i, 1.5 * math.sin(i), 0.5 * math.cos(i)]
    cb_coords = (
        ca_coords.copy()
        if resolution_tier == ResolutionTier.R3
        else ca_coords + np.array([0.0, 1.2, 0.0], dtype=np.float64)
    )

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_dmat = np.linalg.norm(diff, axis=-1)

    rsasa = (
        np.zeros(n_res, dtype=np.float64)
        if resolution_tier == ResolutionTier.R3
        else np.linspace(0.15, 0.65, n_res, dtype=np.float64)
    )
    z_b = np.linspace(-1.0, 1.5, n_res, dtype=np.float64) if b_factor_valid else np.zeros(n_res, dtype=np.float64)
    neighbors = np.sum((ca_dmat > 0.0) & (ca_dmat <= 10.0), axis=1).astype(np.int32)

    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    for i in range(n_res):
        if resolution_tier == ResolutionTier.R1:
            heavy_atoms_by_idx.append(
                [
                    ("CA", "C", ca_coords[i].copy()),
                    ("CB", "C", cb_coords[i].copy()),
                    ("CG", "C", (cb_coords[i] + np.array([0.0, 0.9, 0.0])).copy()),
                ]
            )
        elif resolution_tier == ResolutionTier.R2:
            heavy_atoms_by_idx.append(
                [
                    ("CA", "C", ca_coords[i].copy()),
                    ("CB", "C", cb_coords[i].copy()),
                ]
            )
        else:
            heavy_atoms_by_idx.append([("CA", "C", ca_coords[i].copy())])

    residues: list[ResidueInfo] = []
    key_to_idx: dict[str, int] = {}
    for i in range(n_res):
        key = f"A:{i + 1}"
        key_to_idx[key] = i
        residues.append(
            ResidueInfo(
                key=key,
                chain="A",
                auth_seq_id=i + 1,
                comp="ALA",
                ca_xyz=(float(ca_coords[i, 0]), float(ca_coords[i, 1]), float(ca_coords[i, 2])),
                cb_or_centroid_xyz=(
                    float(cb_coords[i, 0]),
                    float(cb_coords[i, 1]),
                    float(cb_coords[i, 2]),
                ),
                ca_b=20.0 + float(i) if b_factor_valid else None,
                z_b=float(z_b[i]),
                rsasa=float(rsasa[i]),
                ca_neighbors_10a=int(neighbors[i]),
            )
        )

    resolution_A = 1.8 if resolution_tier == ResolutionTier.R1 else None
    structure = CleanedStructure(
        pdb_id=pdb_id,
        cif_path="<in-memory-synthetic>",
        chains=["A"],
        method="X-RAY DIFFRACTION" if resolution_tier == ResolutionTier.R1 else "ELECTRON MICROSCOPY",
        resolution_A=resolution_A,
        title="Synthetic test protein",
        resolution_tier=resolution_tier,
        b_factor_valid=b_factor_valid,
        b_factor_reason="valid_xray" if b_factor_valid else "uncalibrated",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=rsasa,
        ca_neighbors_10a_array=neighbors,
        z_b_array=z_b,
        ca_dmat=ca_dmat,
        key_to_idx=key_to_idx,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )

    backbone_mask = np.zeros((n_res, n_res), dtype=bool)
    noncovalent_mask = np.zeros((n_res, n_res), dtype=bool)
    eps_matrix = np.zeros((n_res, n_res), dtype=np.float64)
    weight_matrix = np.zeros((n_res, n_res), dtype=np.float64)
    for i in range(n_res):
        for j in range(i + 1, n_res):
            if j == i + 1:
                backbone_mask[i, j] = backbone_mask[j, i] = True
                eps_matrix[i, j] = eps_matrix[j, i] = -1.5
                weight_matrix[i, j] = weight_matrix[j, i] = math.exp(-beta_f * (-1.5))
            elif ca_dmat[i, j] <= (10.0 if resolution_tier == ResolutionTier.R3 else 8.0):
                noncovalent_mask[i, j] = noncovalent_mask[j, i] = True
                eps_val = (
                    -0.8
                    if resolution_tier != ResolutionTier.R3
                    else -max(0.05, min(1.0, math.exp(-float(ca_dmat[i, j]) / 3.8)))
                )
                eps_matrix[i, j] = eps_matrix[j, i] = eps_val
                weight_matrix[i, j] = weight_matrix[j, i] = math.exp(-beta_f * eps_val)

    graph = GraphBundle(
        resolution_tier=resolution_tier,
        n_residues=n_res,
        beta=beta_f,
        backbone_mask=backbone_mask,
        noncovalent_mask=noncovalent_mask,
        eps_matrix=eps_matrix,
        weight_matrix=weight_matrix,
        heavy_atom_edge_count=0 if resolution_tier != ResolutionTier.R1 else int(np.sum(noncovalent_mask) // 2),
        edge_class_counts={"backbone": n_res - 1},
    )

    orthosteric_keys = ["A:1", "A:2"]
    return structure, graph, orthosteric_keys


def assert_solver_contract(
    solver: AllostericSolver,
    *,
    tiers: Sequence[tuple[ResolutionTier, bool]] = (
        (ResolutionTier.R1, True),
        (ResolutionTier.R2, False),
        (ResolutionTier.R3, False),
    ),
    check_determinism: bool = True,
    check_empty_orthosteric: bool = True,
    check_connectivity_matrix: bool = False,
    seed: int = 42,
    n_residues: int = 8,
) -> None:
    """Assert ``AllostericSolver`` protocol compliance, tier robustness, determinism, and finite outputs."""
    assert isinstance(solver, AllostericSolver), (
        f"Solver {type(solver).__name__} does not satisfy evalpipe.contract.AllostericSolver."
    )
    SolverMetadata.model_validate(solver.metadata)

    for tier, b_valid in tiers:
        structure, graph, ortho_keys = build_synthetic_test_structure(
            n_residues=n_residues,
            resolution_tier=tier,
            b_factor_valid=b_valid,
        )
        out1 = solver.solve(structure, graph, ortho_keys, seed=seed)
        assert isinstance(out1, SolverOutput), f"solve() must return SolverOutput, got {type(out1).__name__}."
        SolverOutput.model_validate(out1)
        expected_keys = [r.key for r in structure.residues]
        assert out1.target_id == structure.pdb_id
        assert out1.residue_keys == expected_keys
        assert len(out1.residue_scores) == len(expected_keys)
        assert all(math.isfinite(s) for s in out1.residue_scores)
        assert out1.runtime_sec >= 0.0

        if check_connectivity_matrix:
            assert out1.connectivity_matrix is not None, f"Expected connectivity_matrix on tier {tier.value}, got None."
        if out1.connectivity_matrix is not None:
            assert len(out1.connectivity_matrix) == len(expected_keys)
            for row in out1.connectivity_matrix:
                assert len(row) == len(expected_keys)
                assert all(math.isfinite(v) for v in row)

        if check_determinism:
            out2 = solver.solve(structure, graph, ortho_keys, seed=seed)
            assert out1.residue_keys == out2.residue_keys
            assert out1.residue_scores == out2.residue_scores
            assert out1.connectivity_matrix == out2.connectivity_matrix

    if check_empty_orthosteric:
        structure, graph, _ = build_synthetic_test_structure(n_residues=n_residues)
        empty_out = solver.solve(structure, graph, [], seed=seed)
        assert isinstance(empty_out, SolverOutput)
        SolverOutput.model_validate(empty_out)
        assert all(math.isfinite(s) for s in empty_out.residue_scores)


def assert_se3_permutation_invariance(
    solver: AllostericSolver,
    *,
    resolution_tier: ResolutionTier = ResolutionTier.R1,
    b_factor_valid: bool = True,
    seed: int = 42,
    rot_idx: int = 0,
    n_residues: int = 8,
    atol: float = 1e-6,
    require_connectivity_matrix: bool = False,
) -> tuple[float, float | None]:
    """Assert SE(3) + residue-permutation invariance of scores (and ``connectivity_matrix`` if emitted).

    Returns ``(max_abs_score_drift, max_abs_cmat_drift_or_none)``.
    """
    atol_f = validate_finite_float(atol, "atol", min_value=0.0)
    structure, graph, ortho_keys = build_synthetic_test_structure(
        n_residues=n_residues,
        resolution_tier=resolution_tier,
        b_factor_valid=b_factor_valid,
    )
    base_out = solver.solve(structure, graph, ortho_keys, seed=seed)
    base_scores, base_cmat = align_solver_output(structure, base_out)

    new_struct, new_graph, _, inv_perm = make_se3_permuted_bundle(structure, graph, seed=seed, rot_idx=rot_idx)
    xform_out = solver.solve(new_struct, new_graph, ortho_keys, seed=seed)
    xform_scores_aligned, xform_cmat_aligned = align_solver_output(new_struct, xform_out)
    xform_scores = xform_scores_aligned[inv_perm]

    score_drift = float(np.max(np.abs(xform_scores - base_scores)))
    assert math.isfinite(score_drift) and score_drift <= atol_f, (
        f"SE(3)+permutation score drift {score_drift:.3e} > {atol_f:.1e}."
    )

    cmat_drift: float | None = None
    if require_connectivity_matrix:
        assert base_cmat is not None, "Expected non-None connectivity_matrix on base frame."
    if base_cmat is not None:
        assert xform_cmat_aligned is not None, "connectivity_matrix vanished under SE(3)+permutation."
        xform_cmat = xform_cmat_aligned[np.ix_(inv_perm, inv_perm)]
        cmat_drift = float(np.max(np.abs(xform_cmat - base_cmat)))
        assert math.isfinite(cmat_drift) and cmat_drift <= atol_f, (
            f"SE(3)+permutation connectivity_matrix drift {cmat_drift:.3e} > {atol_f:.1e}."
        )
    return score_drift, cmat_drift


__all__ = [
    "align_solver_output",
    "assert_se3_permutation_invariance",
    "assert_solver_contract",
    "build_synthetic_test_structure",
]
