"""Unit tests for evalpipe.sanity_solvers determinism, taxonomy metadata, and invariance."""

from __future__ import annotations

from typing import Any

import numpy as np

from evalpipe.contract import AllostericSolver
from evalpipe.hygiene import CleanedStructure
from evalpipe.sanity_solvers import NaiveProximitySolver, RandomNoiseSolver


def test_sanity_solvers_metadata_determinism_and_permutation_invariance(
    make_synthetic_struct_and_graph: Any,
) -> None:
    struct, graph = make_synthetic_struct_and_graph(8)
    rnd = RandomNoiseSolver()
    prox = NaiveProximitySolver()
    assert isinstance(rnd, AllostericSolver)
    assert isinstance(prox, AllostericSolver)
    assert rnd.metadata.taxonomy_group == "sanity_control"
    assert prox.metadata.taxonomy_group == "sanity_control"
    assert rnd.metadata.uses_orthosteric_seed is False
    assert prox.metadata.uses_orthosteric_seed is True

    out1 = rnd.solve(struct, graph, ["A:1"], seed=42)
    out2 = rnd.solve(struct, graph, ["A:1"], seed=42)
    assert out1.residue_scores == out2.residue_scores
    assert out1.connectivity_matrix is None

    # Reverse residue order and confirm canonical-key determinism for RandomNoiseSolver
    rev_residues = list(reversed(struct.residues))
    rev_struct = CleanedStructure(
        pdb_id=struct.pdb_id,
        cif_path=struct.cif_path,
        chains=struct.chains,
        method=struct.method,
        resolution_A=struct.resolution_A,
        title=struct.title,
        resolution_tier=struct.resolution_tier,
        b_factor_valid=struct.b_factor_valid,
        b_factor_reason=struct.b_factor_reason,
        stripped_het_counts={},
        residues=rev_residues,
        ca_coords=struct.ca_coords[::-1].copy(),
        cb_coords=struct.cb_coords[::-1].copy(),
        rsasa_array=struct.rsasa_array[::-1].copy(),
        ca_neighbors_10a_array=struct.ca_neighbors_10a_array[::-1].copy(),
        z_b_array=struct.z_b_array[::-1].copy(),
        ca_dmat=struct.ca_dmat[::-1, ::-1].copy(),
        key_to_idx={r.key: idx for idx, r in enumerate(rev_residues)},
        heavy_atoms_by_idx=list(reversed(struct.heavy_atoms_by_idx)),
    )
    out_rev = rnd.solve(rev_struct, graph, ["A:1"], seed=42)
    assert out_rev.residue_scores == list(reversed(out1.residue_scores))

    prox_out = prox.solve(struct, graph, ["A:1"], seed=42)
    assert prox_out.connectivity_matrix is not None
    c_mat = np.asarray(prox_out.connectivity_matrix, dtype=np.float64)
    assert c_mat.shape == (8, 8)
    assert np.allclose(c_mat, c_mat.T)
    assert np.allclose(np.diag(c_mat), 0.0)
    assert prox_out.residue_scores[0] > prox_out.residue_scores[-1]

    # Empty orthosteric_keys fallback for NaiveProximitySolver scores by negative distance to centroid
    prox_empty = prox.solve(struct, graph, [], seed=42)
    assert np.all(np.isfinite(prox_empty.residue_scores))
    assert all(s <= 0.0 for s in prox_empty.residue_scores)
