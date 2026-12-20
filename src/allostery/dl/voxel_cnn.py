"""3D-CNN Voxel Segmentation Allosteric & Binding-Site Discovery Solvers.

Implements two canonical Pure Deep Learning 3D-CNN voxel-segmentation baselines
under the ``AllostericSolver`` contract:

1. ``KalasantySolver`` (``kalasanty``, Stepniewska-Dziubinska et al., *Sci. Rep.* 2020):
   3D U-Net voxel segmentation CNN (23,546,977 params, ``model_scpdb2017.hdf``)
   operating on ``(36, 36, 36, 18)`` ``tfbio``-featurized grids (``resolution=2.0 A``,
   ``max_dist=35.0 A``).
2. ``PUResNetSolver`` (``puresnet_v1``, Kandel et al., *J. Cheminform.* 2021):
   3D ResNet-U-Net voxel segmentation CNN (13,857,895 params,
   ``whole_trained_model1.hdf``) sharing the exact 18-channel OpenBabel ``pybel``
   featurization and ``(36, 36, 36, 18)`` grid geometry.

Both solvers require all-atom heavy coordinates (``r3_policy="unsupported"``) and
execute OpenBabel featurization in ``.tools/envs/ml_torch`` and TF2/Keras inference
in ``.tools/envs/ml_tf2``, strictly inside ``tempfile.TemporaryDirectory()`` with
``cwd=tmpdir``.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from allostery._ml_runtime import (
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    resolve_openbabel_datadir,
)
from allostery._shared import (
    canonicalize_se3_structure,
    is_ca_only_structure,
    resolve_solver_timeout_sec,
    write_cleaned_pdb,
)
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle

VOXEL_MAX_DIST: float = 35.0
VOXEL_GRID_RESOLUTION: float = 2.0
VOXEL_BOX_SIZE: int = 36
VOXEL_RESIDUE_RADIUS_A: float = 4.0

# Worker 1 (ml_torch with openbabel): exact PUResNet/tfbio 18-channel voxel grid
_FEATURIZE_WORKER_SCRIPT = r"""
import json
import sys
from pathlib import Path
import numpy as np

# Mechanical shim for NumPy >= 1.24 compatibility with legacy tfbio/PUResNet data.py
if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]
if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]

cfg = json.loads((Path.cwd() / "config.json").read_text(encoding="utf-8"))
sys.path.insert(0, cfg["puresnet_repo"])

from openbabel import openbabel, pybel  # noqa: E402
import data as puresnet_data  # noqa: E402

openbabel.obErrorLog.SetOutputLevel(0)
mol = next(pybel.readfile("pdb", cfg["pdb_path"]))
featurizer = puresnet_data.Featurizer(save_molecule_codes=False)
coords, features = featurizer.get_features(mol)
centroid = coords.mean(axis=0).astype(np.float64)
coords_centered = coords - centroid
grid = puresnet_data.make_grid(
    coords_centered,
    features,
    max_dist=float(cfg["max_dist"]),
    grid_resolution=float(cfg["grid_resolution"]),
).astype(np.float32)

np.savez(
    Path.cwd() / "grid.npz",
    grid=grid,
    centroid=centroid,
)
"""

# Worker 2 (ml_tf2): load official Keras HDF5 UNet/PUResNet and run CPU forward pass
_TF2_VOXEL_WORKER_SCRIPT = r"""
import json
import os
from pathlib import Path
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf  # noqa: E402

if hasattr(tf.config.experimental, "enable_op_determinism"):
    tf.config.experimental.enable_op_determinism()

cfg = json.loads((Path.cwd() / "config.json").read_text(encoding="utf-8"))
npz = np.load(Path.cwd() / "grid.npz")
grid = npz["grid"]

model = tf.keras.models.load_model(
    cfg["model_path"],
    custom_objects={"UNet": tf.keras.Model},
    compile=False,
)
density = model.predict(grid, verbose=0).astype(np.float32)
np.save(Path.cwd() / "density.npy", density)
"""


def project_voxel_density_to_residues(
    density: np.ndarray,
    centroid: np.ndarray,
    structure: CleanedStructure,
    *,
    max_dist: float = VOXEL_MAX_DIST,
    grid_resolution: float = VOXEL_GRID_RESOLUTION,
    radius_angstrom: float = VOXEL_RESIDUE_RADIUS_A,
) -> np.ndarray:
    """Project 3D pocket density ``(1, 36, 36, 36, 1)`` onto residues via max voxel within ``radius_angstrom``.

    Voxel ``(i, j, k)`` lies at ``origin + grid_resolution * [i, j, k]`` with
    ``origin = centroid - max_dist``, matching ``Kalasanty/net.py`` and
    ``PUResNet/ResNet.py`` verbatim.
    """
    n_res = len(structure.residues)
    if n_res == 0:
        return np.zeros(0, dtype=np.float64)

    vol = np.asarray(density, dtype=np.float64)
    if vol.ndim == 5:
        vol = vol[0, :, :, :, 0]
    elif vol.ndim == 4:
        vol = vol[:, :, :, 0]
    if vol.ndim != 3:
        raise ValueError(f"Unexpected voxel density shape: {density.shape}")

    origin = np.asarray(centroid, dtype=np.float64).reshape(3) - float(max_dist)
    nx, ny, nz = vol.shape
    xs = origin[0] + np.arange(nx, dtype=np.float64) * float(grid_resolution)
    ys = origin[1] + np.arange(ny, dtype=np.float64) * float(grid_resolution)
    zs = origin[2] + np.arange(nz, dtype=np.float64) * float(grid_resolution)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    voxel_coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    voxel_vals = np.where(np.isfinite(vol.ravel()), vol.ravel(), 0.0)

    # Filter to positive-density voxels for fast KDTree queries
    pos_mask = voxel_vals > 1e-6
    if not np.any(pos_mask):
        return np.zeros(n_res, dtype=np.float64)

    tree = cKDTree(voxel_coords[pos_mask])
    pos_vals = voxel_vals[pos_mask]

    scores = np.zeros(n_res, dtype=np.float64)
    for r_idx, atoms in enumerate(structure.heavy_atoms_by_idx):
        if not atoms:
            coords = np.asarray([structure.ca_coords[r_idx]], dtype=np.float64)
        else:
            coords = np.asarray([xyz for _an, _el, xyz in atoms], dtype=np.float64)
        nbr_lists = tree.query_ball_point(coords, r=float(radius_angstrom))
        best = 0.0
        for nbrs in nbr_lists:
            if nbrs:
                local_max = float(np.max(pos_vals[nbrs]))
                if local_max > best:
                    best = local_max
        scores[r_idx] = best

    return scores


def _run_voxel_cnn_pipeline(
    structure: CleanedStructure,
    *,
    model_path: Path,
    canonicalize_se3: bool,
    timeout_sec: float | None = None,
    label: str,
) -> np.ndarray:
    """Run OpenBabel 18-ch featurization (ml_torch) + TF2 3D-CNN forward pass (ml_tf2)."""
    if not model_path.exists():
        raise FileNotFoundError(f"{label} checkpoint not found: {model_path}")
    puresnet_repo = ml_tool_path("repos/PUResNet")
    if not (puresnet_repo / "data.py").exists():
        raise FileNotFoundError(f"PUResNet featurizer data.py not found under {puresnet_repo}")

    py_torch = ml_env_python("ml_torch")
    py_tf2 = ml_env_python("ml_tf2")
    work_struct = canonicalize_se3_structure(structure) if canonicalize_se3 else structure

    with tempfile.TemporaryDirectory(prefix=f"{label}_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        pdb_path = tmpdir / "input.pdb"
        write_cleaned_pdb(
            work_struct,
            pdb_path,
            preserve_order=not canonicalize_se3,
        )

        (tmpdir / "config.json").write_text(
            json.dumps(
                {
                    "pdb_path": str(pdb_path),
                    "puresnet_repo": str(puresnet_repo),
                    "model_path": str(model_path),
                    "max_dist": VOXEL_MAX_DIST,
                    "grid_resolution": VOXEL_GRID_RESOLUTION,
                }
            ),
            encoding="utf-8",
        )

        # Stage 1: OpenBabel 18-channel featurization in ml_torch
        effective_timeout = resolve_solver_timeout_sec(timeout_sec)
        feat_script = tmpdir / "_featurize.py"
        feat_script.write_text(_FEATURIZE_WORKER_SCRIPT, encoding="utf-8")
        feat_extra: dict[str, str] = {}
        ob_dir = resolve_openbabel_datadir(py_torch.parent.parent)
        if ob_dir is not None:
            feat_extra["BABEL_DATADIR"] = str(ob_dir)
        p1 = subprocess.run(
            [str(py_torch), str(feat_script)],
            cwd=tmpdir_str,
            env=ml_cache_env(feat_extra),
            capture_output=True,
            text=True,
            timeout=effective_timeout,
            start_new_session=True,
            check=False,
        )
        if p1.returncode != 0:
            raise RuntimeError(
                f"{label} featurization failed (rc={p1.returncode}): {(p1.stderr or p1.stdout).strip()[-500:]}"
            )

        # Stage 2: Keras HDF5 3D-CNN inference in ml_tf2
        tf_script = tmpdir / "_infer_tf2.py"
        tf_script.write_text(_TF2_VOXEL_WORKER_SCRIPT, encoding="utf-8")
        p2 = subprocess.run(
            [str(py_tf2), str(tf_script)],
            cwd=tmpdir_str,
            env=ml_cache_env(
                {
                    "TF_CPP_MIN_LOG_LEVEL": "3",
                    "TF_DETERMINISTIC_OPS": "1",
                    "TF_ENABLE_ONEDNN_OPTS": "0",
                }
            ),
            capture_output=True,
            text=True,
            timeout=effective_timeout,
            start_new_session=True,
            check=False,
        )
        if p2.returncode != 0:
            raise RuntimeError(
                f"{label} TF2 inference failed (rc={p2.returncode}): {(p2.stderr or p2.stdout).strip()[-500:]}"
            )

        centroid = np.load(tmpdir / "grid.npz")["centroid"]
        density = np.load(tmpdir / "density.npy")

    scores = project_voxel_density_to_residues(density, centroid, work_struct)
    return np.where(np.isfinite(scores), scores, 0.0)


class KalasantySolver(AllostericSolver):
    """Pure Deep Learning: Kalasanty 3D U-Net voxel segmentation CNN (Stepniewska-Dziubinska et al. 2020)."""

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 0.907011,
    ) -> None:
        self.canonicalize_se3 = bool(canonicalize_se3)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="kalasanty",
            family="voxel_cnn",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_scPDB2017",
            leakage_clean_targets=get_leakage_clean_targets("kalasanty"),
            r3_policy="unsupported",
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=self.canonicalize_se3,
            raw_native_se3_drift=raw_native_se3_drift,
            hyperparameters={
                "architecture": "3D_UNet_23.5M",
                "checkpoint": "model_scpdb2017.hdf",
                "box_size": VOXEL_BOX_SIZE,
                "max_dist_A": VOXEL_MAX_DIST,
                "grid_resolution_A": VOXEL_GRID_RESOLUTION,
                "residue_projection_radius_A": VOXEL_RESIDUE_RADIUS_A,
                "readout_adaptation_note": (
                    "Projects continuous voxel density (>1e-6) within 4.0 A (max) onto residues "
                    "for continuous PR-AUC/AUROC ranking vs upstream binary >0.5 segmentation."
                ),
                "box_truncation_note": (
                    "Published 70x70x70 A centroid-centered grid clips peripheral domains on "
                    "large oligomers (N > 600 aa)."
                ),
                "canonicalize_se3": self.canonicalize_se3,
                "checkpoint_sha256": get_model_checkpoint_sha256("kalasanty"),
                "R3_ca_compatible": False,
            },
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        if len(structure.residues) == 0:
            raise ValueError("KalasantySolver requires a non-empty CleanedStructure.")
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "KalasantySolver requires all-atom heavy coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        model_path = ml_tool_path("models/kalasanty/model_scpdb2017.hdf")
        scores = _run_voxel_cnn_pipeline(
            structure,
            model_path=model_path,
            canonicalize_se3=self.canonicalize_se3,
            timeout_sec=self.timeout_sec,
            label="kalasanty",
        )
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


class PUResNetSolver(AllostericSolver):
    """Pure Deep Learning: PUResNet v1 3D ResNet-U-Net voxel segmentation CNN (Kandel et al. 2021)."""

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 1.0,
    ) -> None:
        self.canonicalize_se3 = bool(canonicalize_se3)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="puresnet_v1",
            family="voxel_cnn",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_scPDB2017_PUResNet_5020",
            leakage_clean_targets=get_leakage_clean_targets("puresnet_v1"),
            r3_policy="unsupported",
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=self.canonicalize_se3,
            raw_native_se3_drift=raw_native_se3_drift,
            hyperparameters={
                "architecture": "3D_ResNet_UNet_13.9M",
                "checkpoint": "whole_trained_model1.hdf",
                "box_size": VOXEL_BOX_SIZE,
                "max_dist_A": VOXEL_MAX_DIST,
                "grid_resolution_A": VOXEL_GRID_RESOLUTION,
                "residue_projection_radius_A": VOXEL_RESIDUE_RADIUS_A,
                "leakage_audit_note": (
                    "Conservatively audited against full scPDB v2017 superset "
                    "(PUResNet 5,020-complex cluster-reduced set is a strict subset)."
                ),
                "readout_adaptation_note": (
                    "Projects continuous voxel density (>1e-6) within 4.0 A (max) onto residues "
                    "for continuous PR-AUC/AUROC ranking vs upstream binary >0.5 segmentation."
                ),
                "box_truncation_note": (
                    "Published 70x70x70 A centroid-centered grid clips peripheral domains on "
                    "large oligomers (N > 600 aa)."
                ),
                "canonicalize_se3": self.canonicalize_se3,
                "checkpoint_sha256": get_model_checkpoint_sha256("puresnet_v1"),
                "R3_ca_compatible": False,
            },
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        if len(structure.residues) == 0:
            raise ValueError("PUResNetSolver requires a non-empty CleanedStructure.")
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "PUResNetSolver requires all-atom heavy coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        model_path = ml_tool_path("models/puresnet/whole_trained_model1.hdf")
        scores = _run_voxel_cnn_pipeline(
            structure,
            model_path=model_path,
            canonicalize_se3=self.canonicalize_se3,
            timeout_sec=self.timeout_sec,
            label="puresnet_v1",
        )
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


__all__ = [
    "VOXEL_BOX_SIZE",
    "VOXEL_GRID_RESOLUTION",
    "VOXEL_MAX_DIST",
    "VOXEL_RESIDUE_RADIUS_A",
    "KalasantySolver",
    "PUResNetSolver",
    "project_voxel_density_to_residues",
]
