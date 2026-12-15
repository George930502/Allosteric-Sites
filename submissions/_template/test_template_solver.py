"""Structure-free CI unit tests for submissions/_template/solver.py (evalpipe 0.5.0 / Protocol v3.4).

Runs on every PR without requiring fetched local mmCIF files.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Allow importing sibling solver.py directly without turning submissions/_template into a package.
_TEMPLATE_DIR = Path(__file__).resolve().parent
if str(_TEMPLATE_DIR) not in sys.path:
    sys.path.insert(0, str(_TEMPLATE_DIR))

from solver import TemplateSolver  # noqa: E402

from evalpipe.contract import AllostericSolver, SolverOutput  # noqa: E402
from evalpipe.hygiene import CleanedStructure, GraphBundle  # noqa: E402
from evalpipe.models import ResidueInfo, ResolutionTier  # noqa: E402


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
    cb_coords = ca_coords + np.array([0.0, 1.2, 0.0], dtype=np.float64)

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_dmat = np.linalg.norm(diff, axis=-1)

    rsasa = np.linspace(0.15, 0.65, n_residues, dtype=np.float64)
    z_b = np.linspace(-1.0, 1.5, n_residues, dtype=np.float64)
    neighbors = np.sum((ca_dmat > 0.0) & (ca_dmat <= 10.0), axis=1).astype(np.int64)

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

    structure = CleanedStructure(
        pdb_id="SYNTH_TEST",
        cif_path="synthetic://test.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION" if resolution_tier != ResolutionTier.R3 else "ALPHAFOLD",
        resolution_A=1.8 if resolution_tier == ResolutionTier.R1 else (3.2 if resolution_tier == ResolutionTier.R2 else None),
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
        heavy_atoms_by_idx=[[] for _ in range(n_residues)],
    )

    backbone_mask = np.zeros((n_residues, n_residues), dtype=bool)
    noncovalent_mask = np.zeros((n_residues, n_residues), dtype=bool)
    weight_matrix = np.zeros((n_residues, n_residues), dtype=np.float64)
    for i in range(n_residues):
        for j in range(i + 1, n_residues):
            if j == i + 1:
                backbone_mask[i, j] = backbone_mask[j, i] = True
                weight_matrix[i, j] = weight_matrix[j, i] = 1.0
            elif ca_dmat[i, j] <= 8.5:
                noncovalent_mask[i, j] = noncovalent_mask[j, i] = True
                weight_matrix[i, j] = weight_matrix[j, i] = 0.5

    graph = GraphBundle(
        resolution_tier=resolution_tier,
        n_residues=n_residues,
        beta=1.0,
        backbone_mask=backbone_mask,
        noncovalent_mask=noncovalent_mask,
        eps_matrix=weight_matrix.copy(),
        weight_matrix=weight_matrix,
        heavy_atom_edge_count=int(np.sum(noncovalent_mask) // 2),
        edge_class_counts={"backbone": n_residues - 1},
    )

    orthosteric_keys = ["A:1", "A:2"]
    return structure, graph, orthosteric_keys


def test_template_solver_implements_protocol() -> None:
    solver = TemplateSolver()
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.taxonomy_group == "classical"
    assert solver.metadata.track == "A"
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
    solver = TemplateSolver()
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
    solver = TemplateSolver()
    structure, graph, ortho_keys = _make_synthetic_inputs()

    out1 = solver.solve(structure, graph, ortho_keys, seed=42)
    out2 = solver.solve(structure, graph, ortho_keys, seed=42)

    assert out1.residue_keys == out2.residue_keys
    assert out1.residue_scores == out2.residue_scores
    assert out1.connectivity_matrix == out2.connectivity_matrix


def test_template_solver_handles_empty_orthosteric_keys() -> None:
    solver = TemplateSolver()
    structure, graph, _ = _make_synthetic_inputs()

    output = solver.solve(structure, graph, [], seed=7)
    assert isinstance(output, SolverOutput)
    assert all(math.isfinite(s) for s in output.residue_scores)
