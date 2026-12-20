"""Unit tests for evalpipe.sanity_solvers determinism, taxonomy metadata, and invariance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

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


def test_naive_proximity_oligomer_uses_nearest_orthosteric_residue_not_centroid() -> None:
    """P0 regression: symmetric homodimer orthosteric pockets must NOT collapse to central cavity centroid."""
    from evalpipe.hygiene import GraphBundle
    from evalpipe.models import ResidueInfo, ResolutionTier

    # Symmetric homodimer: Chain A near x = -25 A, Chain B near x = +25 A, central cavity residue at x = 0 A
    pts = np.array(
        [
            [-25.0, 0.0, 0.0],  # A:1 orthosteric anchor
            [-21.0, 0.0, 0.0],  # A:2 neighbor of A:1 (4 A away)
            [0.0, 0.0, 0.0],  # A:3 central cavity residue (25 A from BOTH orthosteric anchors!)
            [21.0, 0.0, 0.0],  # B:2 neighbor of B:1 (4 A away)
            [25.0, 0.0, 0.0],  # B:1 orthosteric anchor
        ],
        dtype=np.float64,
    )
    keys = ["A:1", "A:2", "A:3", "B:2", "B:1"]
    chains = ["A", "A", "A", "B", "B"]
    seqs = [1, 2, 3, 2, 1]
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=keys[i],
            chain=chains[i],
            auth_seq_id=seqs[i],
            comp="ALA",
            ca_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            cb_or_centroid_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=1,
        )
        for i in range(len(keys))
    ]
    struct = CleanedStructure(
        pdb_id="DIMER",
        cif_path="<synthetic-dimer>",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Symmetric dimer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=pts,
        cb_coords=pts.copy(),
        rsasa_array=np.full(5, 0.5),
        ca_neighbors_10a_array=np.ones(5, dtype=np.int64),
        z_b_array=np.zeros(5),
        ca_dmat=dmat,
        key_to_idx={k: i for i, k in enumerate(keys)},
        heavy_atoms_by_idx=[[("CA", "C", pts[i])] for i in range(5)],
    )
    graph = GraphBundle(
        resolution_tier=ResolutionTier.R1,
        n_residues=5,
        beta=0.5,
        backbone_mask=np.zeros((5, 5), dtype=bool),
        noncovalent_mask=np.zeros((5, 5), dtype=bool),
        eps_matrix=np.zeros((5, 5), dtype=np.float64),
        weight_matrix=np.zeros((5, 5), dtype=np.float64),
        heavy_atom_edge_count=0,
        edge_class_counts={},
    )

    prox = NaiveProximitySolver()
    # Include duplicate key A:1 to verify deduplication too
    out = prox.solve(struct, graph, ["A:1", "A:1", "B:1"], seed=42)
    scores = dict(zip(out.residue_keys, out.residue_scores, strict=True))
    assert scores["A:1"] == 0.0
    assert scores["B:1"] == 0.0
    assert scores["A:2"] == -4.0
    assert scores["B:2"] == -4.0
    assert scores["A:3"] == -25.0  # Far from both orthosteric anchors, NOT 0.0!
    assert scores["A:2"] > scores["A:3"]
    assert scores["B:2"] > scores["A:3"]


def test_naive_proximity_rejects_nonpositive_or_nonfinite_decay_length() -> None:
    """NaiveProximitySolver must reject decay_length_A <= 0, NaN, Inf, or bool."""
    for bad_decay in (0.0, -5.0, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="decay_length_A"):
            NaiveProximitySolver(decay_length_A=bad_decay)  # type: ignore[arg-type]
