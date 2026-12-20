"""Unit tests mirroring ``src/allostery/dl/voxel_cnn.py`` 1-to-1."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery.dl import voxel_cnn as vc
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
        assert meta.hardware_tier == "classical_cpu_gpu"
        assert meta.track == "B"
        assert meta.uses_external_ml is True
        assert meta.uses_orthosteric_seed is False
        assert meta.r3_policy == "unsupported"
        assert meta.uses_se3_canonicalization is True
        assert meta.raw_native_se3_drift is not None and meta.raw_native_se3_drift > 0.0
        assert "checkpoint_sha256" in meta.hyperparameters
        assert isinstance(meta.hyperparameters["checkpoint_sha256"], dict)
        assert len(meta.hyperparameters["checkpoint_sha256"]) >= 1
        assert "box_truncation_note" in meta.hyperparameters

    assert kal.metadata.training_source == "Crystal_Holo_scPDB2017"
    assert pur.metadata.training_source == "Crystal_Holo_scPDB2017_PUResNet_5020"
    assert "leakage_audit_note" in pur.metadata.hyperparameters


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


def test_voxel_cnn_preserve_order_respects_canonicalize_flag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """canonicalize_se3=False forwards preserve_order=True to the PDB writer."""
    import subprocess

    struct, graph = make_synthetic_structure(n_residues=4, tier=ResolutionTier.R1)
    fake_py = tmp_path / "envs" / "ml_torch" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    ob_dir = tmp_path / "envs" / "ml_torch" / "share" / "openbabel" / "3.1.1"
    ob_dir.mkdir(parents=True)
    fake_tf = tmp_path / "envs" / "ml_tf2" / "bin" / "python"
    fake_tf.parent.mkdir(parents=True)
    fake_tf.write_text("#!/bin/sh\n", encoding="utf-8")
    for rel in (
        "models/kalasanty/model_scpdb2017.hdf",
        "models/puresnet/whole_trained_model1.hdf",
        "repos/PUResNet/data.py",
    ):
        ckpt = tmp_path / rel
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"stub")

    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(tmp_path))

    seen_preserve: list[bool] = []
    seen_babel: list[str | None] = []
    seen_tf_det: list[tuple[str | None, str | None]] = []
    orig_write = vc.write_cleaned_pdb

    def _spy_write(structure: CleanedStructure, pdb_path: Path, **kwargs: Any) -> Any:
        seen_preserve.append(bool(kwargs.get("preserve_order", False)))
        return orig_write(structure, pdb_path, **kwargs)

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env") or {}
        cwd = Path(kwargs["cwd"])
        if Path(cmd[0]) == fake_py:
            seen_babel.append(env.get("BABEL_DATADIR"))
            np.savez(
                cwd / "grid.npz",
                x=np.zeros((1, 36, 36, 36, 18), dtype=np.float32),
                centroid=np.zeros(3, dtype=np.float64),
            )
        else:
            seen_tf_det.append((env.get("TF_DETERMINISTIC_OPS"), env.get("TF_ENABLE_ONEDNN_OPTS")))
            np.save(cwd / "density.npy", np.zeros((1, 36, 36, 36, 1), dtype=np.float32))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(vc, "write_cleaned_pdb", _spy_write)
    monkeypatch.setattr(vc.subprocess, "run", _fake_run)

    for cls in (KalasantySolver, PUResNetSolver):
        cls(canonicalize_se3=False).solve(struct, graph, [])
        cls(canonicalize_se3=True).solve(struct, graph, [])

    assert seen_preserve == [True, False, True, False]
    assert seen_babel == [str(ob_dir)] * 4
    assert seen_tf_det == [("1", "0")] * 4
    assert "enable_op_determinism" in vc._TF2_VOXEL_WORKER_SCRIPT
