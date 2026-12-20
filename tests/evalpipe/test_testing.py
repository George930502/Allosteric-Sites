"""Unit tests for public collaborator solver testing helpers in evalpipe.testing."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier
from evalpipe.testing import (
    align_solver_output,
    assert_se3_permutation_invariance,
    assert_solver_contract,
    build_synthetic_test_structure,
)


class _InvariantDemoSolver:
    def __init__(self, *, emit_cmat: bool = True) -> None:
        self._emit_cmat = emit_cmat
        self.metadata = SolverMetadata(
            solver_name="invariant_demo",
            family="test",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
            r3_policy="native_ca",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (orthosteric_keys, seed)
        w = np.asarray(graph.weight_matrix, dtype=np.float64)
        scores = w.sum(axis=1)
        cmat = w.tolist() if self._emit_cmat else None
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=cmat,
            metadata=self.metadata,
            runtime_sec=0.0,
        )


class _BrokenSE3Solver(_InvariantDemoSolver):
    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(c[0]) for c in structure.ca_coords],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=0.0,
        )


def test_build_synthetic_test_structure_tiers_and_validation() -> None:
    st_r1, g_r1, ortho = build_synthetic_test_structure(
        n_residues=10, resolution_tier=ResolutionTier.R1, b_factor_valid=True
    )
    assert len(st_r1.residues) == 10
    assert st_r1.ca_neighbors_10a_array.dtype == np.int32
    assert g_r1.beta == 0.5
    assert ortho == ["A:1", "A:2"]
    assert all(len(atoms) == 3 for atoms in st_r1.heavy_atoms_by_idx)

    st_r2, g_r2, _ = build_synthetic_test_structure(
        n_residues=8, resolution_tier=ResolutionTier.R2, b_factor_valid=False
    )
    assert st_r2.resolution_A is None
    assert g_r2.heavy_atom_edge_count == 0
    assert all(len(atoms) == 2 for atoms in st_r2.heavy_atoms_by_idx)

    st_r3, _, _ = build_synthetic_test_structure(n_residues=8, resolution_tier=ResolutionTier.R3, b_factor_valid=False)
    assert all(len(atoms) == 1 for atoms in st_r3.heavy_atoms_by_idx)

    with pytest.raises(ValueError, match="n_residues"):
        build_synthetic_test_structure(n_residues=2)
    with pytest.raises(ValueError, match="beta"):
        build_synthetic_test_structure(beta=0.0)


def test_assert_solver_contract_and_se3_invariance_pass_and_catch_drift() -> None:
    solver = _InvariantDemoSolver(emit_cmat=True)
    assert_solver_contract(solver, check_connectivity_matrix=True)
    score_drift, cmat_drift = assert_se3_permutation_invariance(solver, require_connectivity_matrix=True)
    assert score_drift <= 1e-6
    assert cmat_drift is not None and cmat_drift <= 1e-6

    st, gr, ortho = build_synthetic_test_structure()
    out = solver.solve(st, gr, ortho, seed=42)
    aligned_scores, aligned_cmat = align_solver_output(st, out)
    assert aligned_scores.shape == (len(st.residues),)
    assert aligned_cmat is not None and aligned_cmat.shape == (len(st.residues), len(st.residues))

    broken = _BrokenSE3Solver()
    with pytest.raises(AssertionError, match="score drift"):
        assert_se3_permutation_invariance(broken)
