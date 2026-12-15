"""Offline and Day-1 contract tests for 3D-CNN voxel segmentation solvers (Kalasanty, PUResNet v1)."""

from __future__ import annotations

import numpy as np
import pytest

from allostery.dl.voxel_cnn import (
    KalasantySolver,
    PUResNetSolver,
    project_voxel_density_to_residues,
)
from evalpipe.hygiene import CleanedStructure, ResidueInfo
from evalpipe.models import ResolutionTier


def _make_synthetic_structure(r3: bool = False) -> CleanedStructure:
    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64)
    residues = [
        ResidueInfo(
            chain="A",
            auth_seq_id=1,
            ins_code="",
            comp="ALA",
            key="A:1",
            ca_xyz=(0.0, 0.0, 0.0),
            cb_or_centroid_xyz=(0.0, 0.0, 0.0),
        ),
        ResidueInfo(
            chain="A",
            auth_seq_id=2,
            ins_code="",
            comp="SER",
            key="A:2",
            ca_xyz=(3.8, 0.0, 0.0),
            cb_or_centroid_xyz=(4.2, 1.0, 0.0),
        ),
        ResidueInfo(
            chain="A",
            auth_seq_id=3,
            ins_code="",
            comp="GLU",
            key="A:3",
            ca_xyz=(20.0, 0.0, 0.0),
            cb_or_centroid_xyz=(21.0, 1.0, 0.0),
        ),
    ]
    if r3:
        heavy = [[("CA", "C", tuple(ca[i].tolist()))] for i in range(3)]
    else:
        heavy = [
            [("N", "N", (-1.0, 0.0, 0.0)), ("CA", "C", (0.0, 0.0, 0.0)), ("C", "C", (1.0, 0.0, 0.0))],
            [("N", "N", (2.8, 0.0, 0.0)), ("CA", "C", (3.8, 0.0, 0.0)), ("OG", "O", (4.2, 1.0, 0.0))],
            [("N", "N", (19.0, 0.0, 0.0)), ("CA", "C", (20.0, 0.0, 0.0)), ("OE1", "O", (21.0, 1.0, 0.0))],
        ]
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    return CleanedStructure(
        pdb_id="SYN1",
        cif_path="SYN1.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        resolution_tier=ResolutionTier.R3 if r3 else ResolutionTier.R1,
        title="Synthetic",
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=ca.copy(),
        heavy_atoms_by_idx=heavy,
        rsasa_array=np.array([0.5, 0.6, 0.4], dtype=np.float64),
        ca_neighbors_10a_array=np.array([1, 1, 0], dtype=np.float64),
        z_b_array=np.zeros(3, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
    )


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


def test_voxel_density_projection_maps_nearby_pocket_voxels() -> None:
    struct = _make_synthetic_structure(r3=False)
    # Place a single hot voxel near residue A:2 (x=4.0, y=0.0, z=0.0)
    # With centroid=[0,0,0], max_dist=35.0, res=2.0: origin=(-35,-35,-35)
    # Index (19, 17, 17) -> coord = (-35+38, -35+34, -35+34) = (3.0, -1.0, -1.0)
    vol = np.zeros((1, 36, 36, 36, 1), dtype=np.float32)
    vol[0, 19, 17, 17, 0] = 0.875
    scores = project_voxel_density_to_residues(
        vol,
        centroid=np.zeros(3, dtype=np.float64),
        structure=struct,
        radius_angstrom=4.0,
    )
    assert scores.shape == (3,)
    assert scores[1] == pytest.approx(0.875, abs=1e-6)
    assert scores[2] == pytest.approx(0.0, abs=1e-6)


def test_voxel_cnn_rejects_r3_ca_only() -> None:
    struct_r3 = _make_synthetic_structure(r3=True)
    for cls in (KalasantySolver, PUResNetSolver):
        with pytest.raises(RuntimeError, match="Tier R3"):
            cls().solve(struct_r3, None, [])  # type: ignore[arg-type]
