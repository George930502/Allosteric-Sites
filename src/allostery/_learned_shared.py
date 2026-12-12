"""Shared learned-solver utilities, environment resolution, leakage tables, and SE(3) checks.

Centralizes environment/subprocess helpers, audited ``tier1_dev`` zero-leakage target
tables, canonical sequence extraction, and SE(3) drift utilities so ``allostery.ml``,
``allostery.dl``, and ``allostery.hybrid`` remain clean sibling domains without
cross-importing one another.

Every external binary, conda/venv Python interpreter, and model checkpoint under
``.tools/`` is resolved lazily so this module and all learned/hybrid solvers import
cleanly in offline CI with only base dependencies.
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
    canonical_permutation,
    canonicalize_se3_structure,
    degrade_structure_to_r3,
    resolve_orthosteric_indices,
    resolve_tool,
    structure_coord_hash,
    write_cleaned_pdb,
)
from evalpipe.contract import SolverOutput
from evalpipe.hygiene import CleanedStructure

# Exact zero-leakage target lists on v1.0 tier1_dev (n=25, SHA 82b02316336d)
# audited for both exact PDB ID (apo/holo) and UniProt accession overlap.
# Hard-coded here so SolverMetadata.leakage_clean_targets works identically
# in offline CI when .local/ and outputs/ are absent.
TIER1_LEAKAGE_CLEAN_TARGETS: dict[str, list[str] | None] = {
    "fpocket": None,  # UNDISCLOSED_SPLIT (Le Guilloux 2009 PLS training set)
    "fpocket_drug_score": None,  # UNDISCLOSED_SPLIT (DCD/NRDD list archived/unavailable)
    "p2rank": [
        "3ZZF_3ZZH_ARG",
        "4AVA_4AVB_CMP",
        "4M2A_5NZM_9ET",
        "6BL1_4UMX_VVS",
        "9FJF_5LVX_79B",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1A8I_2GJ4_2TH",
        "1PVD_2VK8_2OP",
        "1U7C_6B21_C9V",
        "2E88_6FHK_ADP",
        "2FYT_3SMQ_TDU",
        "3VQ6_3VQ8_BCU",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "5J71_2BU5_TF1",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "6P7Z_6YUH_POW",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
        "8OOG_7BHS_TNZ",
    ],
    "allopred": [
        "3ZZF_3ZZH_ARG",
        "4AVA_4AVB_CMP",
        "4M2A_5NZM_9ET",
        "6BL1_4UMX_VVS",
        "9FJF_5LVX_79B",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1PVD_2VK8_2OP",
        "1U7C_6B21_C9V",
        "3VQ6_3VQ8_BCU",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "5J71_2BU5_TF1",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "6P7Z_6YUH_POW",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
        "8OOG_7BHS_TNZ",
        "8Q3F_2BXA_C1F",
    ],
    "pocketminer": [
        "3ZZF_3ZZH_ARG",
        "4AVA_4AVB_CMP",
        "4M2A_5NZM_9ET",
        "6BL1_4UMX_VVS",
        "9FJF_5LVX_79B",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1A8I_2GJ4_2TH",
        "1PVD_2VK8_2OP",
        "1U7C_6B21_C9V",
        "2E88_6FHK_ADP",
        "2FYT_3SMQ_TDU",
        "3VQ6_3VQ8_BCU",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "5J71_2BU5_TF1",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "6P7Z_6YUH_POW",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
        "8OOG_7BHS_TNZ",
        "8Q3F_2BXA_C1F",
    ],
    "pesto": [
        "4M2A_5NZM_9ET",
        "9V20_7DPT_GTP",
        "1PVD_2VK8_2OP",
        "1U7C_6B21_C9V",
        "3ZCD_3ZOU_6H6",
        "5OEY_5OFU_AMP",
        "8JXS_7LJC_G4C",
    ],
    "grasp": [
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "2FYT_3SMQ_TDU",
        "4F91_5URJ_8LS",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
    ],
    "vnegnn": [
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "2FYT_3SMQ_TDU",
        "4F91_5URJ_8LS",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
    ],
    "kalasanty": [
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "2FYT_3SMQ_TDU",
        "4F91_5URJ_8LS",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
    ],
    "puresnet_v1": [
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "2FYT_3SMQ_TDU",
        "4F91_5URJ_8LS",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
    ],
    "unisite_3d": [
        "3ZZF_3ZZH_ARG",
        "9MN8_7A8P_R4Q",
        "1A8I_2GJ4_2TH",
        "3VQ6_3VQ8_BCU",
        "4F91_5URJ_8LS",
        "5OEY_5OFU_AMP",
        "8JXS_7LJC_G4C",
    ],
    "unisite_1d": [
        "3ZZF_3ZZH_ARG",
        "9MN8_7A8P_R4Q",
        "1A8I_2GJ4_2TH",
        "3VQ6_3VQ8_BCU",
        "4F91_5URJ_8LS",
        "5OEY_5OFU_AMP",
        "8JXS_7LJC_G4C",
    ],
    "bindembed21": [
        "3ZZF_3ZZH_ARG",
        "4AVA_4AVB_CMP",
        "4M2A_5NZM_9ET",
        "6BL1_4UMX_VVS",
        "9FJF_5LVX_79B",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1A8I_2GJ4_2TH",
        "1PVD_2VK8_2OP",
        "1U7C_6B21_C9V",
        "2E88_6FHK_ADP",
        "2FYT_3SMQ_TDU",
        "3VQ6_3VQ8_BCU",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "5J71_2BU5_TF1",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "5TDI_5JA7_6HM",
        "5X6P_5Y66_7ZR",
        "6P7Z_6YUH_POW",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
        "8OOG_7BHS_TNZ",
        "8Q3F_2BXA_C1F",
    ],
    "deepallo": [
        "4M2A_5NZM_9ET",
        "6BL1_4UMX_VVS",
        "9FJF_5LVX_79B",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1U7C_6B21_C9V",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "5OEY_5OFU_AMP",
        "5X6P_5Y66_7ZR",
        "6P7Z_6YUH_POW",
        "8JXS_7LJC_G4C",
        "8OOG_7BHS_TNZ",
    ],
    "cryptobench": [
        "3ZZF_3ZZH_ARG",
        "4AVA_4AVB_CMP",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1PVD_2VK8_2OP",
        "1U7C_6B21_C9V",
        "2E88_6FHK_ADP",
        "2FYT_3SMQ_TDU",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "5OEY_5OFU_AMP",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
        "8OOG_7BHS_TNZ",
    ],
    "seq2pocket": [
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "2FYT_3SMQ_TDU",
        "4F91_5URJ_8LS",
        "5OEY_5OFU_AMP",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
    ],
    "seq2pocket_cbs": [
        "3ZZF_3ZZH_ARG",
        "4AVA_4AVB_CMP",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1PVD_2VK8_2OP",
        "1U7C_6B21_C9V",
        "2E88_6FHK_ADP",
        "2FYT_3SMQ_TDU",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "5OEY_5OFU_AMP",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
        "8OOG_7BHS_TNZ",
    ],
    "ifsite": [
        "6BL1_4UMX_VVS",
        "9FJF_5LVX_79B",
        "9MN8_7A8P_R4Q",
        "9V20_7DPT_GTP",
        "1A8I_2GJ4_2TH",
        "3VQ6_3VQ8_BCU",
        "4F91_5URJ_8LS",
        "5NID_3FUD_692",
        "5OEY_5OFU_AMP",
        "7DY4_2D60_L35",
        "8JXS_7LJC_G4C",
        "8Q3F_2BXA_C1F",
    ],
}

# Standard + common modified PDB 3-letter -> 1-letter amino acid map
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    # Modified / ambiguous residues mapped per ProtT5 / DeepAllo / ESM conventions
    "MSE": "M",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "CSO": "C",
    "CME": "C",
    "YCM": "C",
    "KCX": "K",
    "LLP": "K",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
}

_RARE_TO_X: set[str] = {"U", "Z", "O", "B"}


def three_to_one(comp: str, *, replace_rare_with_x: bool = True) -> str:
    """Convert a 3-letter residue code to a single-letter amino acid code."""
    aa = THREE_TO_ONE.get(comp.strip().upper(), "X")
    if replace_rare_with_x and aa in _RARE_TO_X:
        return "X"
    return aa


def extract_canonical_chain_sequences(
    structure: CleanedStructure,
    *,
    replace_rare_with_x: bool = True,
) -> list[dict[str, Any]]:
    """Group residues by chain in canonical ``(chain, auth_seq_id, ins_code, key)`` order.

    Returns a deterministic list of chain records:
    ``[{"chain": str, "sequence": str, "orig_indices": list[int]}]``.
    Sorting by ``(auth_seq_id, ins_code, key)`` makes sequence extraction strictly
    invariant to arbitrary residue-order permutations in ``structure``.
    """
    by_chain: dict[str, list[tuple[int, str, str, int, str]]] = {}
    for idx, res in enumerate(structure.residues):
        by_chain.setdefault(res.chain, []).append(
            (res.auth_seq_id, res.ins_code, res.key, idx, res.comp)
        )

    chains_out: list[dict[str, Any]] = []
    for chain_id in sorted(by_chain):
        ordered = sorted(by_chain[chain_id], key=lambda item: (item[0], item[1], item[2]))
        seq = "".join(
            three_to_one(comp, replace_rare_with_x=replace_rare_with_x)
            for _, _, _, _, comp in ordered
        )
        orig_indices = [idx for _, _, _, idx, _ in ordered]
        chains_out.append(
            {
                "chain": chain_id,
                "sequence": seq,
                "orig_indices": orig_indices,
            }
        )
    return chains_out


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


def run_python_worker(
    python_exe: Path,
    script_source: str,
    payload: dict[str, Any],
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float = 600.0,
    prefix: str = "learned_worker_",
) -> dict[str, Any]:
    """Run an isolated worker script in ``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir``."""
    if not python_exe.exists():
        raise FileNotFoundError(
            f"Isolated ML Python environment not found at {python_exe}. "
            "Provision .tools/envs/ before running real ML inference."
        )
    env = ml_cache_env(extra_env)
    with tempfile.TemporaryDirectory(prefix=prefix) as tmpdir:
        tmp = Path(tmpdir)
        script_path = tmp / "worker.py"
        in_path = tmp / "input.json"
        out_path = tmp / "output.json"
        script_path.write_text(script_source, encoding="utf-8")
        in_path.write_text(json.dumps(payload), encoding="utf-8")

        proc = subprocess.run(
            [str(python_exe), str(script_path), str(in_path), str(out_path)],
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-1000:]
            raise RuntimeError(
                f"Worker {python_exe.parent.parent.name} exited with status {proc.returncode}: {detail}"
            )
        if not out_path.exists():
            raise RuntimeError(f"Worker completed without producing {out_path.name}")
        return json.loads(out_path.read_text(encoding="utf-8"))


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
    "THREE_TO_ONE",
    "TIER1_LEAKAGE_CLEAN_TARGETS",
    "apply_se3_permutation",
    "biophys_python_path",
    "build_pdb_residue_lookup",
    "canonical_permutation",
    "canonicalize_se3_structure",
    "degrade_structure_to_r3",
    "extract_canonical_chain_sequences",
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
    "run_python_worker",
    "structure_coord_hash",
    "three_to_one",
    "write_cleaned_pdb",
]
