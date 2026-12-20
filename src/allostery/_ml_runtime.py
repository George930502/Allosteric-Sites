"""Shared ML/DL runtime helpers, provenance catalog loader, and SE(3) drift checks.

Centralizes isolated environment/subprocess helpers, audited ``tier1_dev`` zero-leakage
target tables and verified checkpoint SHA-256 provenance (loaded from the packaged
``allostery/data/solver_provenance_catalog.json`` catalog), canonical sequence extraction,
and SE(3) drift utilities so ``allostery.ml``, ``allostery.dl``, and ``allostery.hybrid``
remain clean sibling domains without cross-importing one another or ``allostery.classical``.

Every external binary, conda/venv Python interpreter, and model checkpoint under
``.tools/`` is resolved lazily so this module and all learned/hybrid solvers import
cleanly in offline CI with only base dependencies.
"""

from __future__ import annotations

import functools
import importlib.resources
import json
import math
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery._shared import (
    apply_se3_permutation,
    resolve_solver_timeout_sec,
    tools_root,
)
from allostery.interface import SolverOutput
from evalpipe.hygiene import CleanedStructure

# Shared ESM-2 sliding-window embedding helper snippet for UniSite-1D and UniSite-3D workers.
UNISITE_EMBED_SEQ_SNIPPET: str = r"""
def _embed_seq(seq_str):
    max_w = 1022
    L = len(seq_str)
    if L <= max_w:
        _, _, toks = batch_converter([("p", seq_str)])
        with torch.no_grad():
            out = esm_model(toks, repr_layers=[33])
        return out["representations"][33][0, 1:1 + L].cpu()
    acc = torch.zeros((L, 1280), dtype=torch.float32)
    cnt = torch.zeros((L, 1), dtype=torch.float32)
    stride = 512
    starts = list(range(0, max(1, L - max_w + 1), stride))
    if starts[-1] + max_w < L:
        starts.append(L - max_w)
    for st in starts:
        ed = min(L, st + max_w)
        _, _, toks = batch_converter([("p", seq_str[st:ed])])
        with torch.no_grad():
            out = esm_model(toks, repr_layers=[33])
        acc[st:ed] += out["representations"][33][0, 1:1 + (ed - st)].cpu()
        cnt[st:ed] += 1.0
    return acc / cnt.clamp(min=1.0)
"""


@functools.lru_cache(maxsize=1)
def _load_provenance_catalog() -> dict[str, Any]:
    """Load packaged ``allostery/data/solver_provenance_catalog.json`` exactly once."""
    catalog_res = importlib.resources.files("allostery").joinpath("data", "solver_provenance_catalog.json")
    raw = json.loads(catalog_res.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("solver_provenance_catalog.json must be a JSON object")
    return raw


def _build_target_table(section_key: str) -> dict[str, tuple[str, ...]]:
    catalog = _load_provenance_catalog()
    section = catalog.get(section_key, {})
    if not isinstance(section, dict):
        raise ValueError(f"solver_provenance_catalog.json section {section_key!r} must be an object")
    return {str(k): tuple(str(t) for t in v) for k, v in section.items()}


def _build_checkpoint_table() -> dict[str, dict[str, str]]:
    catalog = _load_provenance_catalog()
    section = catalog.get("verified_checkpoint_sha256", {})
    if not isinstance(section, dict):
        raise ValueError("solver_provenance_catalog.json section 'verified_checkpoint_sha256' must be an object")
    return {
        str(solver): {str(fname): str(digest) for fname, digest in digests.items()}
        for solver, digests in section.items()
    }


TIER1_LEAKAGE_CLEAN_TARGETS: dict[str, tuple[str, ...]] = _build_target_table("tier1_leakage_clean_targets")
TIER1_STRICT_L0_CLEAN_TARGETS: dict[str, tuple[str, ...]] = _build_target_table("tier1_strict_l0_clean_targets")
VERIFIED_CHECKPOINT_SHA256: dict[str, dict[str, str]] = _build_checkpoint_table()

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
        by_chain.setdefault(res.chain, []).append((res.auth_seq_id, res.ins_code, res.key, idx, res.comp))

    chains_out: list[dict[str, Any]] = []
    for chain_id in sorted(by_chain):
        ordered = sorted(by_chain[chain_id], key=lambda item: (item[0], item[1], item[2]))
        seq = "".join(three_to_one(comp, replace_rare_with_x=replace_rare_with_x) for _, _, _, _, comp in ordered)
        orig_indices = [idx for _, _, _, idx, _ in ordered]
        chains_out.append(
            {
                "chain": chain_id,
                "sequence": seq,
                "orig_indices": orig_indices,
            }
        )
    return chains_out


def get_tier1_leakage_clean_targets() -> dict[str, tuple[str, ...]]:
    """Return a defensive copy of all audited ``tier1_dev`` L2/L3-clean target tuples."""
    return {solver: tuple(targets) for solver, targets in TIER1_LEAKAGE_CLEAN_TARGETS.items()}


def get_tier1_strict_l0_clean_targets() -> dict[str, tuple[str, ...]]:
    """Return a defensive copy of all audited ``tier1_dev`` Strict-L0 clean target tuples."""
    return {solver: tuple(targets) for solver, targets in TIER1_STRICT_L0_CLEAN_TARGETS.items()}


def get_verified_checkpoint_sha256() -> dict[str, dict[str, str]]:
    """Return a defensive copy of all verified learned-solver checkpoint SHA-256 digests."""
    return {solver: dict(digests) for solver, digests in VERIFIED_CHECKPOINT_SHA256.items()}


def get_leakage_clean_targets(solver_name: str) -> list[str] | None:
    """Return a copy of the audited ``tier1_dev`` L2/L3-clean target list (or ``None``)."""
    targets = TIER1_LEAKAGE_CLEAN_TARGETS.get(solver_name)
    return list(targets) if targets is not None else None


def get_strict_l0_clean_targets(solver_name: str) -> list[str] | None:
    """Return a copy of the audited ``tier1_dev`` Strict-L0 (L1-homolog-clean) target list."""
    targets = TIER1_STRICT_L0_CLEAN_TARGETS.get(solver_name)
    return list(targets) if targets is not None else None


def load_ml_manifest(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``.tools/ml_versions_manifest.json`` with a graceful empty fallback for offline CI."""
    path = Path(manifest_path) if manifest_path is not None else tools_root() / "ml_versions_manifest.json"
    if not path.exists() or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_model_checkpoint_sha256(model_key: str) -> dict[str, str]:
    """Return recorded checkpoint SHA-256 digests for ``model_key`` from manifest or catalog."""
    manifest = load_ml_manifest()
    models = manifest.get("models", {})
    if isinstance(models, dict):
        entry = models.get(model_key)
        if not isinstance(entry, dict):
            entry = models.get(model_key.replace("_", ""), {})
        if isinstance(entry, dict):
            digests = entry.get("checkpoint_sha256", {})
            if isinstance(digests, dict) and digests:
                return {str(k): str(v) for k, v in digests.items()}
    fallback = VERIFIED_CHECKPOINT_SHA256.get(model_key, {})
    return dict(fallback)


def ml_env_python(env_name: str, *, root: Path | None = None) -> Path:
    """Resolve the isolated Python executable ``<root>/envs/<env_name>/bin/python``."""
    base = root if root is not None else tools_root()
    return base / "envs" / env_name / "bin" / "python"


def ml_tool_path(rel_path: str | Path, *, root: Path | None = None) -> Path:
    """Resolve a path relative to ``ALLOSTERY_TOOLS_DIR`` / ``.tools/``."""
    base = root if root is not None else tools_root()
    return base / Path(rel_path)


def resolve_repo_path(repo_name: str, *, root: Path | None = None) -> Path:
    """Resolve a provisioned upstream repository under ``repos/<name>`` or ``tools/<name>``."""
    base = root if root is not None else tools_root()
    repos_cand = base / "repos" / repo_name
    tools_cand = base / "tools" / repo_name
    if repos_cand.exists():
        return repos_cand
    if tools_cand.exists():
        return tools_cand
    return repos_cand


def resolve_openbabel_datadir(env_root: Path) -> Path | None:
    """Return ``<env_root>/share/openbabel/<ver>`` if present (for Linux OpenBabel data lookup)."""
    ob_base = env_root / "share" / "openbabel"
    preferred = ob_base / "3.1.1"
    if preferred.is_dir():
        return preferred
    if ob_base.is_dir():
        subdirs = sorted(p for p in ob_base.iterdir() if p.is_dir())
        if subdirs:
            return subdirs[-1]
    return None


def ml_cache_env(
    extra: Mapping[str, str] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, str]:
    """Return subprocess environment with shared ML caches, offline/loader flags, and OpenMP pins.

    Derives ``HF_HOME`` and ``TORCH_HOME`` cleanly from ``ALLOSTERY_TOOLS_DIR`` /
    ``ALLOSTERY_REMOTE_ROOT`` (or ``<repo>/.tools``) and sets offline and PyTorch/W&B
    hygiene defaults (``TRANSFORMERS_OFFLINE=1``, ``HF_HUB_OFFLINE=1``,
    ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``, ``WANDB_MODE=disabled``).
    """
    t_root = root if root is not None else tools_root()
    env = os.environ.copy()
    env.setdefault("ALLOSTERY_TOOLS_DIR", str(t_root))
    env.setdefault("ALLOSTERY_REMOTE_ROOT", str(t_root))
    env["HF_HOME"] = str(t_root / "models" / "hf_cache")
    env["TORCH_HOME"] = str(t_root / "models" / "torch_cache")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    env.setdefault("WANDB_MODE", "disabled")
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.setdefault("TF_DETERMINISTIC_OPS", "1")
    env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)
    return env


def run_python_worker(
    python_exe: Path,
    script_source: str,
    payload: dict[str, Any],
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float | None = None,
    prefix: str = "learned_worker_",
) -> dict[str, Any]:
    """Run an isolated worker script in ``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir``."""
    if not python_exe.exists():
        raise FileNotFoundError(
            f"Isolated ML Python environment not found at {python_exe}. "
            "Provision .tools/envs/ before running real ML inference."
        )
    env = ml_cache_env(extra_env)
    effective_timeout = resolve_solver_timeout_sec(timeout)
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
            timeout=effective_timeout,
            start_new_session=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-1000:]
            raise RuntimeError(f"Worker {python_exe.parent.parent.name} exited with status {proc.returncode}: {detail}")
        if not out_path.exists():
            raise RuntimeError(f"Worker completed without producing {out_path.name}")
        return json.loads(out_path.read_text(encoding="utf-8"))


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
        return np.asarray(
            [result.residue_scores[key_to_idx[k]] for k in expected_keys],
            dtype=np.float64,
        )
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
    "THREE_TO_ONE",
    "TIER1_LEAKAGE_CLEAN_TARGETS",
    "TIER1_STRICT_L0_CLEAN_TARGETS",
    "UNISITE_EMBED_SEQ_SNIPPET",
    "VERIFIED_CHECKPOINT_SHA256",
    "extract_canonical_chain_sequences",
    "get_leakage_clean_targets",
    "get_model_checkpoint_sha256",
    "get_strict_l0_clean_targets",
    "get_tier1_leakage_clean_targets",
    "get_tier1_strict_l0_clean_targets",
    "get_verified_checkpoint_sha256",
    "load_ml_manifest",
    "measure_raw_vs_canonical_se3_drift",
    "ml_cache_env",
    "ml_env_python",
    "ml_tool_path",
    "resolve_openbabel_datadir",
    "resolve_repo_path",
    "run_python_worker",
    "three_to_one",
]
