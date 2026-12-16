"""Built-in Track A sanity-control solvers for end-to-end harness smoke tests and demos.

Both solvers implement ``evalpipe.contract.AllostericSolver`` and serve as
zero-parameter scientific controls:
- ``RandomNoiseSolver``: seeded i.i.d. N(0, 1) noise (chance-level baseline).
- ``NaiveProximitySolver``: negative Euclidean distance to orthosteric centroid
  plus a pure distance-decay ``N x N`` matrix ``exp(-d_ij / 10.0)`` (zero diagonal),
  demonstrating anti-proximity & Control 2A rejection.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle


class RandomNoiseSolver:
    """Seeded i.i.d. N(0, 1) noise solver (Track A, canonical-order deterministic)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="random_noise",
            family="sanity_control",
            paradigm="sanity_control",
            taxonomy_group="sanity_control",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
            uses_external_ml=False,
            hyperparameters={"distribution": "standard_normal"},
            version="0.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        """Assign deterministic i.i.d. N(0, 1) scores ordered by canonical residue key."""
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        canon_order = sorted(range(n), key=lambda i: keys[i])

        rng = np.random.default_rng(int(seed))
        canon_draws = rng.normal(0.0, 1.0, size=n)
        scores = np.empty(n, dtype=np.float64)
        for draw_idx, orig_idx in enumerate(canon_order):
            scores[orig_idx] = float(canon_draws[draw_idx])

        elapsed = max(0.0, time.perf_counter() - t0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=elapsed,
        )


class NaiveProximitySolver:
    """Proximity-bias control scoring ``-dist_to_orthosteric_centroid`` + distance-decay ``C``."""

    def __init__(self, decay_length_A: float = 10.0) -> None:
        self.decay_length_A = float(decay_length_A)
        self.metadata = SolverMetadata(
            solver_name="naive_proximity",
            family="sanity_control",
            paradigm="sanity_control",
            taxonomy_group="sanity_control",
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            uses_external_ml=False,
            hyperparameters={"decay_length_A": self.decay_length_A},
            version="0.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        """Score residues by negative distance to orthosteric Cα centroid."""
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        coords = np.asarray(structure.ca_coords, dtype=np.float64)

        ortho_idx = [
            structure.key_to_idx[k] for k in orthosteric_keys if k in structure.key_to_idx
        ]
        if ortho_idx:
            centroid = np.mean(coords[ortho_idx], axis=0)
        else:
            centroid = np.mean(coords, axis=0)

        dists = np.linalg.norm(coords - centroid, axis=1)
        scores = -dists

        dmat = np.asarray(structure.ca_dmat, dtype=np.float64)
        c_mat = np.exp(-dmat / self.decay_length_A)
        np.fill_diagonal(c_mat, 0.0)

        elapsed = max(0.0, time.perf_counter() - t0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=c_mat.tolist(),
            metadata=self.metadata,
            runtime_sec=elapsed,
        )
