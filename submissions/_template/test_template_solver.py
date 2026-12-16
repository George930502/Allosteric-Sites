"""Structure-free CI unit tests for submissions/_template/solver.py (evalpipe 0.5.1 / Protocol v3.4).

Runs on every PR without requiring fetched local mmCIF files.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResidueInfo, ResolutionTier
from evalpipe.runner import load_solver

_TEMPLATE_SPEC = f"{(Path(__file__).resolve().parent / 'solver.py').as_posix()}:TemplateSolver"


def _make_synthetic_inputs(
    *,
    n_residues: int = 8,
    resolution_tier: ResolutionTier = ResolutionTier.R1,
    b_factor_valid: bool = True,
) -> tuple[CleanedStructure, GraphBundle, list[str]]:
    """Build a minimal deterministic CleanedStructure + GraphBundle for structure-free tests."""
    ca_coords = np.zeros((n_residues, 3), dtype=np.float64)
    for i in range(n_residues):
        ca_coords[i] = [3.8 * i, 1.5 * math.sin(i), 0.5 * math.cos(i)]
    cb_coords = (
        ca_coords.copy()
        if resolution_tier == ResolutionTier.R3
        else ca_coords + np.array([0.0, 1.2, 0.0], dtype=np.float64)
    )

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_dmat = np.linalg.norm(diff, axis=-1)

    rsasa = (
        np.zeros(n_residues, dtype=np.float64)
        if resolution_tier == ResolutionTier.R3
        else np.linspace(0.15, 0.65, n_residues, dtype=np.float64)
    )
    z_b = (
        np.linspace(-1.0, 1.5, n_residues, dtype=np.float64)
        if b_factor_valid
        else np.zeros(n_residues, dtype=np.float64)
    )
    neighbors = np.sum((ca_dmat > 0.0) & (ca_dmat <= 10.0), axis=1).astype(np.int32)

    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    for i in range(n_residues):
        if resolution_tier == ResolutionTier.R1:
            heavy_atoms_by_idx.append(
                [
                    ("CA", "C", ca_coords[i].copy()),
                    ("CB", "C", cb_coords[i].copy()),
                    ("CG", "C", (cb_coords[i] + np.array([0.0, 0.9, 0.0])).copy()),
                ]
            )
        elif resolution_tier == ResolutionTier.R2:
            # Tier R2: resolution_A=None with missing distal sidechains beyond Cbeta.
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
    for i in range(n_residues):
        key = f"A:{i + 1}"
        key_to_idx[key] = i
        residues.append(
            ResidueInfo(
                key=key,
                chain="A",
                auth_seq_id=i + 1,
                comp="ALA",
                ca_xyz=(float(ca_coords[i, 0]), float(ca_coords[i, 1]), float(ca_coords[i, 2])),
                cb_or_centroid_xyz=(float(cb_coords[i, 0]), float(cb_coords[i, 1]), float(cb_coords[i, 2])),
                ca_b=20.0 + float(i) if b_factor_valid else None,
                z_b=float(z_b[i]),
                rsasa=float(rsasa[i]),
                ca_neighbors_10a=int(neighbors[i]),
            )
        )

    resolution_A = 1.8 if resolution_tier == ResolutionTier.R1 else None
    structure = CleanedStructure(
        pdb_id="SYNTH_TEST",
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

    beta = 0.5
    backbone_mask = np.zeros((n_residues, n_residues), dtype=bool)
    noncovalent_mask = np.zeros((n_residues, n_residues), dtype=bool)
    eps_matrix = np.zeros((n_residues, n_residues), dtype=np.float64)
    weight_matrix = np.zeros((n_residues, n_residues), dtype=np.float64)
    for i in range(n_residues):
        for j in range(i + 1, n_residues):
            if j == i + 1:
                backbone_mask[i, j] = backbone_mask[j, i] = True
                eps_matrix[i, j] = eps_matrix[j, i] = -1.5
                weight_matrix[i, j] = weight_matrix[j, i] = math.exp(-beta * (-1.5))
            elif ca_dmat[i, j] <= 8.5:
                noncovalent_mask[i, j] = noncovalent_mask[j, i] = True
                eps_val = -0.8 if resolution_tier != ResolutionTier.R3 else float(ca_dmat[i, j]) / 3.8
                eps_matrix[i, j] = eps_matrix[j, i] = eps_val
                weight_matrix[i, j] = weight_matrix[j, i] = math.exp(-beta * eps_val)

    graph = GraphBundle(
        resolution_tier=resolution_tier,
        n_residues=n_residues,
        beta=beta,
        backbone_mask=backbone_mask,
        noncovalent_mask=noncovalent_mask,
        eps_matrix=eps_matrix,
        weight_matrix=weight_matrix,
        heavy_atom_edge_count=0 if resolution_tier != ResolutionTier.R1 else int(np.sum(noncovalent_mask) // 2),
        edge_class_counts={"backbone": n_residues - 1},
    )

    orthosteric_keys = ["A:1", "A:2"]
    return structure, graph, orthosteric_keys


def test_template_solver_implements_protocol() -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.taxonomy_group == "classical"
    assert solver.metadata.track == "A"
    assert solver.metadata.r3_policy == "native_ca"
    assert solver.metadata.uses_custom_graph is False
    assert solver.metadata.uses_external_ml is False


@pytest.mark.parametrize(
    ("tier", "b_valid"),
    [
        (ResolutionTier.R1, True),
        (ResolutionTier.R2, False),
        (ResolutionTier.R3, False),
    ],
)
def test_template_solver_valid_finite_output_across_tiers(
    tier: ResolutionTier,
    b_valid: bool,
) -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    structure, graph, ortho_keys = _make_synthetic_inputs(
        resolution_tier=tier,
        b_factor_valid=b_valid,
    )

    output = solver.solve(structure, graph, ortho_keys, seed=42)
    assert isinstance(output, SolverOutput)
    assert output.target_id == "SYNTH_TEST"
    assert output.residue_keys == [r.key for r in structure.residues]
    assert len(output.residue_scores) == len(structure.residues)
    assert all(math.isfinite(s) for s in output.residue_scores)
    assert output.runtime_sec >= 0.0

    assert output.connectivity_matrix is not None
    assert len(output.connectivity_matrix) == len(structure.residues)
    for row in output.connectivity_matrix:
        assert len(row) == len(structure.residues)
        assert all(math.isfinite(v) for v in row)


def test_template_solver_is_deterministic() -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    structure, graph, ortho_keys = _make_synthetic_inputs()

    out1 = solver.solve(structure, graph, ortho_keys, seed=42)
    out2 = solver.solve(structure, graph, ortho_keys, seed=42)

    assert out1.residue_keys == out2.residue_keys
    assert out1.residue_scores == out2.residue_scores
    assert out1.connectivity_matrix == out2.connectivity_matrix


def test_template_solver_handles_empty_orthosteric_keys() -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    structure, graph, _ = _make_synthetic_inputs()

    output = solver.solve(structure, graph, [], seed=7)
    assert isinstance(output, SolverOutput)
    assert all(math.isfinite(s) for s in output.residue_scores)


def test_template_solver_se3_and_permutation_invariance() -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    structure, graph, ortho_keys = _make_synthetic_inputs(
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
    )
    base_out = solver.solve(structure, graph, ortho_keys, seed=42)
    base_scores = np.asarray(base_out.residue_scores, dtype=np.float64)

    rng = np.random.default_rng(2026)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    trans = np.array([15.2, -11.8, 7.4], dtype=np.float64)
    n = len(structure.residues)
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)

    def _xform(pt: np.ndarray) -> np.ndarray:
        return pt @ q.T + trans

    new_residues = []
    for old_i in perm:
        r = structure.residues[int(old_i)]
        ca_new = _xform(np.asarray(r.ca_xyz, dtype=np.float64))
        cb_new = _xform(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
        new_residues.append(
            r.model_copy(
                update={
                    "ca_xyz": (float(ca_new[0]), float(ca_new[1]), float(ca_new[2])),
                    "cb_or_centroid_xyz": (float(cb_new[0]), float(cb_new[1]), float(cb_new[2])),
                }
            )
        )
    new_heavy = [
        [(a, el, _xform(xyz)) for a, el, xyz in structure.heavy_atoms_by_idx[int(old_i)]]
        for old_i in perm
    ]
    new_struct = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path="<in-memory-transformed>",
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=new_residues,
        ca_coords=_xform(structure.ca_coords[perm]),
        cb_coords=_xform(structure.cb_coords[perm]),
        rsasa_array=structure.rsasa_array[perm].copy(),
        ca_neighbors_10a_array=structure.ca_neighbors_10a_array[perm].copy(),
        z_b_array=structure.z_b_array[perm].copy(),
        ca_dmat=structure.ca_dmat[np.ix_(perm, perm)].copy(),
        key_to_idx={r.key: idx for idx, r in enumerate(new_residues)},
        heavy_atoms_by_idx=new_heavy,
    )
    new_graph = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=graph.n_residues,
        beta=graph.beta,
        backbone_mask=graph.backbone_mask[np.ix_(perm, perm)].copy(),
        noncovalent_mask=graph.noncovalent_mask[np.ix_(perm, perm)].copy(),
        eps_matrix=graph.eps_matrix[np.ix_(perm, perm)].copy(),
        weight_matrix=graph.weight_matrix[np.ix_(perm, perm)].copy(),
        heavy_atom_edge_count=graph.heavy_atom_edge_count,
        edge_class_counts=dict(graph.edge_class_counts),
    )

    xform_out = solver.solve(new_struct, new_graph, ortho_keys, seed=42)
    xform_scores = np.asarray(xform_out.residue_scores, dtype=np.float64)[inv_perm]
    max_drift = float(np.max(np.abs(xform_scores - base_scores)))
    assert max_drift <= 1e-6, f"SE(3)+permutation drift {max_drift:.3e} > 1e-6"
