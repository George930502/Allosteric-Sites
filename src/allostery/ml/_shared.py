"""Shared ML/DL solver utilities, environment resolution, leakage tables, and SE(3) checks.

Every external binary, conda/venv Python interpreter, and model checkpoint under
``.tools/`` is resolved lazily so this module and all ``allostery.ml.*`` solvers
import cleanly in offline CI with only base dependencies.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery.classical._shared import (
    REPO_ROOT,
    biophys_python_path,
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    degrade_structure_to_r3,
    resolve_orthosteric_indices,
    resolve_tool,
    write_cleaned_pdb,
)
from evalpipe.contract import SolverOutput
from evalpipe.hygiene import CleanedStructure

# Exact zero-leakage target lists on tier1_dev (n=19) audited from
# .local/reviews/ml_dl_leakage_audit.json (both exact PDB and UniProt overlap).
# Hard-coded here so SolverMetadata.leakage_clean_targets works identically
# in offline CI when .local/ is absent.
TIER1_LEAKAGE_CLEAN_TARGETS: dict[str, list[str] | None] = {
    "fpocket_drug_score": None,  # UNDISCLOSED_SPLIT (DCD list archived/unavailable)
    "p2rank": [
        "2R98_3D2P_ARG",
        "6TJJ_5LVX_79B",
        "5C90_5DL1_5C2",
        "9AYI_1GZ3_FUM",
        "1NH7_1NH8_HIS",
        "2FYT_4HSG_KTD",
        "2GQ1_2Q8M_BG6",
        "3C95_3HL8_BBP",
        "4E43_3KF0_4DX",
        "5ET5_3IFC_AMP",
        "4J18_5NZM_9ET",
        "5NN3_5NN4_SC2",
        "5U3A_4GQQ_0XR",
        "1LLQ_1O0S_TTN",
        "3ZZG_3ZZH_ARG",
        "5LDZ_5PZW_94J",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "allopred": [
        "2R98_3D2P_ARG",
        "6TJJ_5LVX_79B",
        "5C90_5DL1_5C2",
        "1NH7_1NH8_HIS",
        "3C95_3HL8_BBP",
        "5ET5_3IFC_AMP",
        "4J18_5NZM_9ET",
        "5NN3_5NN4_SC2",
        "5U3A_4GQQ_0XR",
        "1LLQ_1O0S_TTN",
        "3ZZG_3ZZH_ARG",
        "5LDZ_5PZW_94J",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "pocketminer": [
        "2R98_3D2P_ARG",
        "6TJJ_5LVX_79B",
        "2FBP_1KZ8_PFE",
        "5C90_5DL1_5C2",
        "9AYI_1GZ3_FUM",
        "1NH7_1NH8_HIS",
        "2FYT_4HSG_KTD",
        "2GQ1_2Q8M_BG6",
        "3C95_3HL8_BBP",
        "4E43_3KF0_4DX",
        "5ET5_3IFC_AMP",
        "4J18_5NZM_9ET",
        "5NN3_5NN4_SC2",
        "5U3A_4GQQ_0XR",
        "1LLQ_1O0S_TTN",
        "3ZZG_3ZZH_ARG",
        "5LDZ_5PZW_94J",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "pesto": [
        "2FBP_1KZ8_PFE",
        "2GQ1_2Q8M_BG6",
        "4E43_3KF0_4DX",
        "5ET5_3IFC_AMP",
        "4J18_5NZM_9ET",
        "5NN3_5NN4_SC2",
        "5U3A_4GQQ_0XR",
        "5LDZ_5PZW_94J",
        "5OEZ_5OFU_AMP",
    ],
    "grasp": [
        "5C90_5DL1_5C2",
        "1NH7_1NH8_HIS",
        "2FYT_4HSG_KTD",
        "2GQ1_2Q8M_BG6",
        "3C95_3HL8_BBP",
        "5ET5_3IFC_AMP",
        "5NN3_5NN4_SC2",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "vnegnn": [
        "5C90_5DL1_5C2",
        "1NH7_1NH8_HIS",
        "2FYT_4HSG_KTD",
        "2GQ1_2Q8M_BG6",
        "3C95_3HL8_BBP",
        "5ET5_3IFC_AMP",
        "5NN3_5NN4_SC2",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "bindembed21": [
        "2R98_3D2P_ARG",
        "6TJJ_5LVX_79B",
        "2FBP_1KZ8_PFE",
        "5C90_5DL1_5C2",
        "9AYI_1GZ3_FUM",
        "1NH7_1NH8_HIS",
        "2FYT_4HSG_KTD",
        "2GQ1_2Q8M_BG6",
        "3C95_3HL8_BBP",
        "4E43_3KF0_4DX",
        "5ET5_3IFC_AMP",
        "4J18_5NZM_9ET",
        "5NN3_5NN4_SC2",
        "5U3A_4GQQ_0XR",
        "1LLQ_1O0S_TTN",
        "3ZZG_3ZZH_ARG",
        "5LDZ_5PZW_94J",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "deepallo": [
        "6TJJ_5LVX_79B",
        "5C90_5DL1_5C2",
        "4J18_5NZM_9ET",
        "5NN3_5NN4_SC2",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "cryptobench": [
        "2R98_3D2P_ARG",
        "2FBP_1KZ8_PFE",
        "9AYI_1GZ3_FUM",
        "1NH7_1NH8_HIS",
        "2FYT_4HSG_KTD",
        "2GQ1_2Q8M_BG6",
        "3C95_3HL8_BBP",
        "4E43_3KF0_4DX",
        "5ET5_3IFC_AMP",
        "5NN3_5NN4_SC2",
        "5U3A_4GQQ_0XR",
        "1LLQ_1O0S_TTN",
        "3ZZG_3ZZH_ARG",
        "5LDZ_5PZW_94J",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
    "ifsite": [
        "6TJJ_5LVX_79B",
        "2FBP_1KZ8_PFE",
        "5C90_5DL1_5C2",
        "2GQ1_2Q8M_BG6",
        "4E43_3KF0_4DX",
        "5ET5_3IFC_AMP",
        "5U3A_4GQQ_0XR",
        "5LDZ_5PZW_94J",
        "5OEZ_5OFU_AMP",
        "6CZL_6CZM_HIS",
    ],
}


def get_leakage_clean_targets(solver_name: str) -> list[str] | None:
    """Return a copy of the audited ``tier1_dev`` zero-leakage target list (or ``None``)."""
    targets = TIER1_LEAKAGE_CLEAN_TARGETS.get(solver_name)
    return list(targets) if targets is not None else None


def load_ml_manifest(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``.tools/ml_versions_manifest.json`` with a graceful empty fallback for offline CI."""
    path = (
        Path(manifest_path)
        if manifest_path is not None
        else REPO_ROOT / ".tools" / "ml_versions_manifest.json"
    )
    if not path.exists() or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_model_checkpoint_sha256(model_key: str) -> dict[str, str]:
    """Return recorded checkpoint SHA-256 digests for ``model_key`` from the ML manifest."""
    manifest = load_ml_manifest()
    models = manifest.get("models", {})
    if not isinstance(models, dict):
        return {}
    entry = models.get(model_key, {})
    if not isinstance(entry, dict):
        return {}
    digests = entry.get("checkpoint_sha256", {})
    if not isinstance(digests, dict):
        return {}
    return {str(k): str(v) for k, v in digests.items()}


def ml_env_python(env_name: str) -> Path:
    """Resolve the isolated Python executable ``.tools/envs/<env_name>/bin/python``."""
    return REPO_ROOT / ".tools" / "envs" / env_name / "bin" / "python"


def ml_tool_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to ``.tools/`` (e.g. ``p2rank/p2rank_2.5.1/prank``)."""
    return REPO_ROOT / ".tools" / Path(rel_path)


def ml_cache_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return subprocess environment with shared ML caches and safe single-thread OpenMP settings."""
    env = os.environ.copy()
    env["HF_HOME"] = str(REPO_ROOT / ".tools" / "models" / "hf_cache")
    env["TORCH_HOME"] = str(REPO_ROOT / ".tools" / "models" / "torch_cache")
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)
    return env


def run_in_tempdir(
    cmd: Sequence[str | os.PathLike[str]],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 300.0,
    prefix: str = "ml_run_",
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute ``cmd`` strictly inside a fresh ``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir``."""
    cmd_strs = [str(part) for part in cmd]
    run_env = dict(env) if env is not None else ml_cache_env()
    with tempfile.TemporaryDirectory(prefix=prefix) as tmpdir:
        proc = subprocess.run(
            cmd_strs,
            cwd=tmpdir,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:500]
        raise RuntimeError(
            f"Command {cmd_strs[0]!r} exited with status {proc.returncode}: {detail}"
        )
    return proc


def apply_se3_permutation(
    structure: CleanedStructure,
    *,
    seed: int = 42,
) -> tuple[CleanedStructure, np.ndarray, np.ndarray]:
    """Apply the exact deterministic SO(3) + translation + residue permutation used by ``evalpipe``."""
    n = len(structure.residues)
    rng = np.random.default_rng(seed + 9999)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    rot = q
    trans = np.array([13.7, -24.2, 8.9], dtype=np.float64)

    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)

    def _xform_pt(pt: np.ndarray) -> np.ndarray:
        return pt @ rot.T + trans

    new_residues = []
    for old_i in perm:
        r = structure.residues[int(old_i)]
        ca_new = _xform_pt(np.asarray(r.ca_xyz, dtype=np.float64))
        cb_new = _xform_pt(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
        new_residues.append(
            r.model_copy(
                update={
                    "ca_xyz": (float(ca_new[0]), float(ca_new[1]), float(ca_new[2])),
                    "cb_or_centroid_xyz": (float(cb_new[0]), float(cb_new[1]), float(cb_new[2])),
                }
            )
        )

    new_heavy = [
        [
            (atom_name, elem, _xform_pt(np.asarray(xyz, dtype=np.float64)))
            for atom_name, elem, xyz in structure.heavy_atoms_by_idx[int(old_i)]
        ]
        for old_i in perm
    ]
    new_struct = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path=structure.cif_path,
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=new_residues,
        ca_coords=_xform_pt(np.asarray(structure.ca_coords[perm], dtype=np.float64)),
        cb_coords=_xform_pt(np.asarray(structure.cb_coords[perm], dtype=np.float64)),
        rsasa_array=structure.rsasa_array[perm].copy(),
        ca_neighbors_10a_array=structure.ca_neighbors_10a_array[perm].copy(),
        z_b_array=structure.z_b_array[perm].copy(),
        ca_dmat=structure.ca_dmat[np.ix_(perm, perm)].copy(),
        key_to_idx={r.key: idx for idx, r in enumerate(new_residues)},
        heavy_atoms_by_idx=new_heavy,
    )
    return new_struct, perm, inv_perm


def _extract_aligned_scores(
    structure: CleanedStructure,
    result: SolverOutput | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Normalize a callable's return value (``SolverOutput`` or array) to ``float64`` scores."""
    if isinstance(result, SolverOutput):
        expected_keys = [r.key for r in structure.residues]
        if result.residue_keys == expected_keys:
            return np.asarray(result.residue_scores, dtype=np.float64)
        key_to_idx = {k: i for i, k in enumerate(result.residue_keys)}
        return np.asarray([result.residue_scores[key_to_idx[k]] for k in expected_keys], dtype=np.float64)
    return np.asarray(result, dtype=np.float64).ravel()


def measure_raw_vs_canonical_se3_drift(
    raw_fn: Callable[[CleanedStructure], SolverOutput | Sequence[float] | np.ndarray],
    canonical_fn: Callable[[CleanedStructure], SolverOutput | Sequence[float] | np.ndarray],
    structure: CleanedStructure,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure both raw native and canonicalized SE(3)+permutation max score drift for Day-1 fidelity."""
    xform_struct, _perm, inv_perm = apply_se3_permutation(structure, seed=seed)

    raw_orig = _extract_aligned_scores(structure, raw_fn(structure))
    raw_xform = _extract_aligned_scores(xform_struct, raw_fn(xform_struct))[inv_perm]
    raw_drift = float(np.max(np.abs(raw_xform - raw_orig))) if raw_orig.size > 0 else 0.0

    canon_orig = _extract_aligned_scores(structure, canonical_fn(structure))
    canon_xform = _extract_aligned_scores(xform_struct, canonical_fn(xform_struct))[inv_perm]
    canon_drift = float(np.max(np.abs(canon_xform - canon_orig))) if canon_orig.size > 0 else 0.0

    orig_diff = float(np.max(np.abs(canon_orig - raw_orig))) if raw_orig.size > 0 else 0.0
    return {
        "pdb_id": structure.pdb_id,
        "seed": int(seed),
        "raw_native_se3_drift": raw_drift,
        "canonicalized_se3_drift": canon_drift,
        "raw_passed": bool(math.isfinite(raw_drift) and raw_drift <= 1e-6),
        "canonical_passed": bool(math.isfinite(canon_drift) and canon_drift <= 1e-6),
        "raw_vs_canonical_orig_diff": orig_diff,
    }


__all__ = [
    "REPO_ROOT",
    "TIER1_LEAKAGE_CLEAN_TARGETS",
    "apply_se3_permutation",
    "biophys_python_path",
    "build_pdb_residue_lookup",
    "canonicalize_se3_structure",
    "degrade_structure_to_r3",
    "get_leakage_clean_targets",
    "get_model_checkpoint_sha256",
    "load_ml_manifest",
    "measure_raw_vs_canonical_se3_drift",
    "ml_cache_env",
    "ml_env_python",
    "ml_tool_path",
    "resolve_orthosteric_indices",
    "resolve_tool",
    "run_in_tempdir",
    "write_cleaned_pdb",
]
