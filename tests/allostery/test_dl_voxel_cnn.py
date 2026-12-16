"""Unit tests mirroring ``src/allostery/dl/voxel_cnn.py`` 1-to-1."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from allostery.dl.voxel_cnn import (
    KalasantySolver,
    PUResNetSolver,
    project_voxel_density_to_residues,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


def test_voxel_cnn_metadata_contracts() -> None:
    kal = KalasantySolver()
    pur = PUResNetSolver()
    for solver, expected_name in ((kal, "kalasanty"), (pur, "puresnet_v1")):
        meta = solver.metadata
        assert meta.solver_name == expected_name
        assert meta.paradigm == "ml_dl"
        assert meta.taxonomy_group == "deep_learning"
        assert meta.track == "B"
        assert meta.uses_external_ml is True
        assert meta.uses_orthosteric_seed is False
        assert meta.r3_policy == "unsupported"
        assert meta.uses_se3_canonicalization is True
        assert meta.raw_native_se3_drift is not None and meta.raw_native_se3_drift > 0.0
        assert "checkpoint_sha256" in meta.hyperparameters
        assert isinstance(meta.hyperparameters["checkpoint_sha256"], dict)
        assert len(meta.hyperparameters["checkpoint_sha256"]) >= 1


def test_voxel_density_projection_maps_nearby_pocket_voxels(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R1)
    # Place a single hot voxel near residue index 1
    target_pt = struct.ca_coords[1]
    origin = np.array([-35.0, -35.0, -35.0], dtype=np.float64)
    ijk = np.rint((target_pt - origin) / 2.0).astype(int)

    vol = np.zeros((1, 36, 36, 36, 1), dtype=np.float32)
    vol[0, ijk[0], ijk[1], ijk[2], 0] = 0.875
    scores = project_voxel_density_to_residues(
        vol,
        centroid=np.zeros(3, dtype=np.float64),
        structure=struct,
        radius_angstrom=3.0,
    )
    assert scores.shape == (6,)
    assert scores[1] == pytest.approx(0.875, abs=1e-6)
    assert scores[5] == pytest.approx(0.0, abs=1e-6)


def test_voxel_cnn_rejects_r3_ca_only(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct_r3, graph_r3 = make_synthetic_structure(n_residues=4, tier=ResolutionTier.R3)
    for cls in (KalasantySolver, PUResNetSolver):
        with pytest.raises(RuntimeError, match="Tier R3"):
            cls().solve(struct_r3, graph_r3, [])
