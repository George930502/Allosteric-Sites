"""Cross-paradigm structural, runtime, PDB, ProDy, FPocket, and Docker utilities.

Centralizes paradigm-agnostic utilities shared across ``allostery.classical``,
``allostery.ml``, ``allostery.dl``, ``allostery.hybrid``, and ``allostery.quantum``
without creating cross-paradigm coupling.

Every external executable and isolated environment is resolved lazily so this
module imports cleanly in offline CI with only base dependencies.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    downgrade_structure_to_r3_synthetic,
)
from evalpipe.models import ResolutionTier

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_SOLVER_TIMEOUT_SEC: float = 7200.0

PDB_CHAIN_POOL: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"
BACKBONE_ATOM_ORDER: dict[str, int] = {"N": 0, "CA": 1, "C": 2, "O": 3, "OXT": 4}
RNUM_ICODE_RE: re.Pattern[str] = re.compile(r"^(-?\d+)([A-Za-z]?)$")

# Mechanical compatibility shims injected into isolated ProDy 2.4.1 worker scripts.
PRODY_EIGH_SHIM: str = r"""
import scipy.linalg as _sla

_orig_eigh = _sla.eigh


def _compat_eigh(a, *args, turbo=None, eigvals=None, **kwargs):
    del turbo
    if eigvals is not None and "subset_by_index" not in kwargs:
        kwargs["subset_by_index"] = eigvals
    return _orig_eigh(a, *args, **kwargs)


_sla.eigh = _compat_eigh
"""

PRODY_COMPAT_SHIM: str = (
    PRODY_EIGH_SHIM
    + r"""
import prody
import prody.dynamics.gnm as _pgnm

_orig_bk = _pgnm.GNMBase.buildKirchhoff


def _compat_bk(self, coords, cutoff=10.0, gamma=1.0, **kwargs):
    kwargs["kdtree"] = False
    return _orig_bk(self, coords, cutoff=cutoff, gamma=gamma, **kwargs)


_pgnm.GNMBase.buildKirchhoff = _compat_bk
prody.confProDy(verbosity="none")
"""
)


@dataclass(frozen=True)
class RemoteConfig:
    """Resolved optional remote execution configuration from environment variables."""

    host: str | None
    root: Path


def tools_root() -> Path:
    """Return the local external-toolchain root (``ALLOSTERY_TOOLS_DIR`` or ``<repo>/.tools``)."""
    raw = os.environ.get("ALLOSTERY_TOOLS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return REPO_ROOT / ".tools"


def resolve_remote_config() -> RemoteConfig:
    """Resolve optional remote host and external runtime root from environment variables.

    Reads ``ALLOSTERY_REMOTE_HOST`` (default ``None``) and ``ALLOSTERY_REMOTE_ROOT``
    (defaulting to :func:`tools_root`, i.e., ``<repo>/.tools``).
    """
    host = os.environ.get("ALLOSTERY_REMOTE_HOST", "").strip() or None
    raw_root = os.environ.get("ALLOSTERY_REMOTE_ROOT", "").strip()
    root = Path(raw_root).expanduser() if raw_root else tools_root()
    return RemoteConfig(host=host, root=root)


def resolve_solver_timeout_sec(explicit_timeout: float | None = None) -> float:
    """Resolve effective subprocess compute-ceiling timeout in seconds.

    Precedence:
    1. ``explicit_timeout`` when explicitly supplied by the caller (positive finite float).
    2. ``EVALPIPE_SOLVER_TIMEOUT_SEC`` environment variable propagated by ``evalpipe``.
    3. ``DEFAULT_SOLVER_TIMEOUT_SEC`` (``7200.0`` s compute ceiling).
    """
    if explicit_timeout is not None:
        val = float(explicit_timeout)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"explicit_timeout must be a positive finite float, got {explicit_timeout!r}")
        return val
    raw_env = os.environ.get("EVALPIPE_SOLVER_TIMEOUT_SEC")
    if raw_env is not None and raw_env.strip():
        try:
            env_val = float(raw_env.strip())
            if math.isfinite(env_val) and env_val > 0.0:
                return env_val
        except ValueError:
            pass
    return DEFAULT_SOLVER_TIMEOUT_SEC


def biophys_python_path() -> Path:
    """Return the path to the isolated ``.tools/envs/biophys/bin/python`` interpreter."""
    return tools_root() / "envs" / "biophys" / "bin" / "python"


def quantum_python_path() -> Path:
    """Return the path to the isolated ``.tools/envs/quantum/bin/python`` interpreter."""
    return tools_root() / "envs" / "quantum" / "bin" / "python"


def resolve_tool(name: str) -> Path:
    """Resolve an external binary from ``.tools/bin``, ``.tools/envs/biophys/bin``, or PATH."""
    t_root = tools_root()
    candidates = [
        t_root / "bin" / name,
        t_root / "envs" / "biophys" / "bin" / name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    found = shutil.which(name)
    if found is not None:
        return Path(found)
    raise FileNotFoundError(
        f"External tool '{name}' not found in {t_root / 'bin'}, {t_root / 'envs' / 'biophys' / 'bin'}, or system PATH."
    )


def canonical_permutation(keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(order, inv_order)`` sorting ``keys`` lexicographically for permutation invariance."""
    n = len(keys)
    order = np.asarray(sorted(range(n), key=lambda i: keys[i]), dtype=np.int64)
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    return order, inv_order


def canonical_residue_order(structure: CleanedStructure) -> list[int]:
    """Return deterministic residue indices ordered by ``(chain, auth_seq_id, ins_code, key)``."""
    return sorted(
        range(len(structure.residues)),
        key=lambda i: (
            structure.residues[i].chain,
            structure.residues[i].auth_seq_id,
            structure.residues[i].ins_code,
            structure.residues[i].key,
        ),
    )


def resolve_orthosteric_indices(
    structure: CleanedStructure,
    orthosteric_keys: Sequence[str],
) -> list[int]:
    """Resolve unique orthosteric residue indices present in ``structure``, sorted by residue key."""
    seen: set[int] = set()
    matched: list[tuple[str, int]] = []
    for k in orthosteric_keys:
        idx = structure.key_to_idx.get(k)
        if idx is not None and idx not in seen:
            seen.add(idx)
            matched.append((k, idx))
    matched.sort(key=lambda item: item[0])
    return [idx for _, idx in matched]


def is_ca_only_structure(structure: CleanedStructure) -> bool:
    """Return True if ``structure`` is Tier R3 or lacks non-Cα heavy atoms (``max_atoms <= 1``)."""
    if structure.resolution_tier == ResolutionTier.R3:
        return True
    if not structure.residues:
        return False
    max_atoms = max((len(atoms) for atoms in structure.heavy_atoms_by_idx), default=0)
    return max_atoms <= 1


def _format_pdb_atom_name(atom_name: str, element: str) -> str:
    """Format a PDB 4-character atom name field (columns 13-16)."""
    clean = atom_name.strip()[:4]
    if len(clean) == 4 or len(element.strip()) == 2:
        return f"{clean:<4s}"
    return f" {clean:<3s}"


def remap_pdb_chain_ids(
    unique_chains: Sequence[str],
    *,
    preserve_order: bool = False,
) -> dict[str, str]:
    """Deterministically map arbitrary chain IDs to unique single-character PDB chain IDs."""
    ordered_chains = list(dict.fromkeys(unique_chains)) if preserve_order else sorted(set(unique_chains))
    mapping: dict[str, str] = {}
    used: set[str] = set()

    for ch in ordered_chains:
        if len(ch) == 1 and ch in PDB_CHAIN_POOL and ch not in used:
            mapping[ch] = ch
            used.add(ch)

    pool_iter = (c for c in PDB_CHAIN_POOL if c not in used)
    for ch in ordered_chains:
        if ch in mapping:
            continue
        try:
            assigned = next(pool_iter)
        except StopIteration as exc:
            raise ValueError(f"Too many unique chains ({len(ordered_chains)}) for single-char PDB chain IDs.") from exc
        mapping[ch] = assigned
        used.add(assigned)

    return mapping


def write_cleaned_pdb(
    structure: CleanedStructure,
    out_path: str | Path,
    *,
    sequential_resseq: bool = False,
    preserve_order: bool = False,
    ter_on_breaks: bool = True,
    ter_on_chain_switch: bool = True,
    chain_filter: str | None = None,
    force_chain_id: str | None = None,
) -> list[dict[str, Any]]:
    """Serialize a ``CleanedStructure`` to a strictly clean PDB file.

    Guarantees:
    - Serializes ONLY ``structure.heavy_atoms_by_idx`` and ``structure.residues``
      (zero HETATM, water, ligand, or B-factor leakage).
    - Normalizes selenomethionine ``SE -> SD`` (element ``S``) and wraps atom
      serial numbers modulo ``100000``.
    - By default orders residues canonically by ``(chain, auth_seq_id, ins_code, key)``,
      remaps multi-character chain IDs via :data:`PDB_CHAIN_POOL`, preserves
      collision-free ``auth_seq_id``/``ins_code``, and emits ``TER`` records across
      chain boundaries and intra-chain breaks (``seq_gap > 1`` or ``CA-CA > 4.5 A``).
    - With ``sequential_resseq=True``, renumbers each chain sequentially ``1..M``
      with blank insertion codes (required by tools that ignore insertion codes).
    - With ``preserve_order=True``, preserves the exact input ``structure.residues``
      order (used when measuring raw native SE(3)+permutation drift).
    - Returns a bijective mapping list where each entry maps
      ``(pdb_chain, resseq, icode) -> (idx, key)``.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n = len(structure.residues)
    if n == 0:
        path.write_text("END\n", encoding="utf-8")
        return []

    ordered_indices = list(range(n)) if preserve_order else canonical_residue_order(structure)
    if chain_filter is not None:
        ordered_indices = [i for i in ordered_indices if structure.residues[i].chain == chain_filter]
    if not ordered_indices:
        path.write_text("END\n", encoding="utf-8")
        return []

    if force_chain_id is not None:
        forced = str(force_chain_id)[:1] or "A"
        chain_map = {structure.residues[i].chain: forced for i in ordered_indices}
    else:
        chain_map = remap_pdb_chain_ids(
            [structure.residues[i].chain for i in ordered_indices],
            preserve_order=preserve_order,
        )

    lines: list[str] = []
    residue_map: list[dict[str, Any]] = []
    used_res_ids: set[tuple[str, int, str]] = set()
    next_seq: dict[str, int] = {}

    atom_serial = 1
    prev_orig_idx: int | None = None
    prev_pdb_chain: str | None = None
    prev_comp: str = ""
    prev_resseq: int = 0
    prev_icode: str = " "

    for orig_idx in ordered_indices:
        res = structure.residues[orig_idx]
        pdb_chain = chain_map[res.chain]
        comp = res.comp.strip().upper()[:3]

        if prev_orig_idx is not None and prev_pdb_chain is not None:
            prev_res = structure.residues[prev_orig_idx]
            need_ter = False
            if res.chain != prev_res.chain:
                need_ter = ter_on_chain_switch
            elif ter_on_breaks:
                seq_gap = res.auth_seq_id - prev_res.auth_seq_id
                ca_dist = float(structure.ca_dmat[prev_orig_idx, orig_idx])
                if seq_gap > 1 or ca_dist > 4.5:
                    need_ter = True
            if need_ter:
                lines.append(
                    f"TER   {atom_serial % 100000:5d}      {prev_comp:>3s} {prev_pdb_chain:1s}"
                    f"{prev_resseq:4d}{prev_icode:1s}"
                )
                atom_serial += 1

        if sequential_resseq:
            resseq = next_seq.get(pdb_chain, 1)
            next_seq[pdb_chain] = resseq + 1
            icode_clean = ""
            icode_char = " "
        else:
            icode_clean = res.ins_code[:1] if res.ins_code else ""
            icode_char = icode_clean if icode_clean else " "
            cand_seq = res.auth_seq_id
            if -999 <= cand_seq <= 9999 and (pdb_chain, cand_seq, icode_clean) not in used_res_ids:
                resseq = cand_seq
            else:
                seq_cursor = next_seq.get(pdb_chain, 1)
                while (pdb_chain, seq_cursor, "") in used_res_ids:
                    seq_cursor += 1
                resseq = seq_cursor
                icode_clean = ""
                icode_char = " "
                next_seq[pdb_chain] = seq_cursor + 1
            used_res_ids.add((pdb_chain, resseq, icode_clean))

        atoms = list(structure.heavy_atoms_by_idx[orig_idx])
        if not atoms:
            atoms = [("CA", "C", np.asarray(structure.ca_coords[orig_idx], dtype=np.float64))]

        normalized_atoms: list[tuple[str, str, np.ndarray]] = []
        for atom_name, elem, xyz in atoms:
            aname_clean = atom_name.strip().upper()
            el_clean = (elem.strip().upper() or aname_clean[:1])[:2]
            if comp == "MET" and aname_clean == "SE":
                aname_clean = "SD"
                el_clean = "S"
            normalized_atoms.append((aname_clean, el_clean, xyz))

        if not preserve_order:
            normalized_atoms.sort(key=lambda item: (BACKBONE_ATOM_ORDER.get(item[0], 100), item[0]))

        for atom_name, el_clean, xyz in normalized_atoms:
            atom_field = _format_pdb_atom_name(atom_name, el_clean)
            x, y, z = (0.0 if abs(v) < 5e-4 else v for v in (float(xyz[0]), float(xyz[1]), float(xyz[2])))
            lines.append(
                f"ATOM  {atom_serial % 100000:5d} {atom_field} {comp:>3s} {pdb_chain:1s}"
                f"{resseq:4d}{icode_char:1s}   {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                f"          {el_clean:>2s}  "
            )
            atom_serial += 1

        residue_map.append(
            {
                "pdb_chain": pdb_chain,
                "resseq": resseq,
                "icode": icode_clean,
                "idx": orig_idx,
                "key": res.key,
                "comp": comp,
                "orig_chain": res.chain,
                "auth_seq_id": res.auth_seq_id,
            }
        )
        prev_orig_idx = orig_idx
        prev_pdb_chain = pdb_chain
        prev_comp = comp
        prev_resseq = resseq
        prev_icode = icode_char

    if prev_pdb_chain is not None and (ter_on_chain_switch or ter_on_breaks):
        lines.append(
            f"TER   {atom_serial % 100000:5d}      {prev_comp:>3s} {prev_pdb_chain:1s}{prev_resseq:4d}{prev_icode:1s}"
        )
    lines.append("END")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return residue_map


def write_sequential_cleaned_pdb(
    structure: CleanedStructure,
    pdb_path: str | Path,
    *,
    ter_on_breaks: bool = True,
    preserve_order: bool = False,
) -> list[dict[str, Any]]:
    """Serialize ``structure`` to a canonical PDB with collision-free sequential ``1..M`` resseq."""
    return write_cleaned_pdb(
        structure,
        pdb_path,
        sequential_resseq=True,
        preserve_order=preserve_order,
        ter_on_breaks=ter_on_breaks,
    )


def build_pdb_residue_lookup(
    residue_map: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, int, str], int]:
    """Build bijective ``(pdb_chain, resseq, icode) -> orig_idx`` lookup from ``write_cleaned_pdb``."""
    lookup: dict[tuple[str, int, str], int] = {}
    for entry in residue_map:
        lookup[(str(entry["pdb_chain"]), int(entry["resseq"]), str(entry["icode"]))] = int(entry["idx"])
    return lookup


def _canonical_centered_atom_vectors(
    structure: CleanedStructure,
    ordered_indices: Sequence[int],
    centroid: np.ndarray,
) -> list[np.ndarray]:
    """Return centered CB and canonically ordered heavy-atom vectors for SO(3) tie-breaking."""
    vecs: list[np.ndarray] = []
    cb_coords = np.asarray(structure.cb_coords, dtype=np.float64)
    n_cb = int(cb_coords.shape[0]) if cb_coords.ndim == 2 else 0
    for idx in ordered_indices:
        if idx < n_cb:
            vecs.append(cb_coords[idx] - centroid)
    n_heavy = len(structure.heavy_atoms_by_idx)
    for idx in ordered_indices:
        if idx >= n_heavy:
            continue
        atoms = [
            (atom_name.strip().upper(), np.asarray(xyz, dtype=np.float64))
            for atom_name, _elem, xyz in structure.heavy_atoms_by_idx[idx]
        ]
        atoms.sort(key=lambda item: (BACKBONE_ATOM_ORDER.get(item[0], 100), item[0]))
        for _aname, xyz in atoms:
            vecs.append(xyz - centroid)
    return vecs


def _complete_orthonormal_frame(
    e0: np.ndarray,
    candidate_vectors: Sequence[np.ndarray],
) -> np.ndarray:
    """Build a right-handed SO(3) rotation matrix ``[e0, e1, e2]`` from primary axis ``e0``."""
    e1: np.ndarray | None = None
    for vec in candidate_vectors:
        perp = vec - float(np.dot(vec, e0)) * e0
        pn = float(np.linalg.norm(perp))
        if pn > 1e-6:
            e1 = perp / pn
            break
    if e1 is None:
        ref = np.array([0.0, 0.0, 1.0]) if abs(e0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        perp = ref - float(np.dot(ref, e0)) * e0
        e1 = perp / max(float(np.linalg.norm(perp)), 1e-12)
    e2 = np.cross(e0, e1)
    e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
    return np.column_stack([e0, e1, e2])


def canonicalize_se3_structure(structure: CleanedStructure) -> CleanedStructure:
    """Return a rigid-body SE(3)-canonicalized copy of ``structure`` (proper SO(3), det=+1).

    Aligns all coordinates to the principal axes of the Cα coordinates in
    canonical ``(chain, auth_seq_id, ins_code, key)`` residue order with a
    deterministic intrinsic sign convention. Because the transform is a proper
    rigid-body motion (``det(R) = +1``), all bond lengths, angles, chirality,
    contacts, and pocket geometries are physically identical while guaranteeing
    bit-for-bit identical PDB serialization under arbitrary SE(3) transforms and
    residue permutations.
    """
    n = len(structure.residues)
    if n == 0:
        return structure

    ordered_indices = canonical_residue_order(structure)
    ca_canon = np.asarray(structure.ca_coords[ordered_indices], dtype=np.float64)
    centroid = np.mean(ca_canon, axis=0)
    centered = ca_canon - centroid

    rot = np.eye(3, dtype=np.float64)
    if n >= 3:
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        vals = eigvals[order]
        vecs = eigvecs[:, order].copy()

        eig_scale = max(float(vals[0]), 1.0)
        gap01 = float(vals[0] - vals[1]) / eig_scale
        gap12 = float(vals[1] - vals[2]) / eig_scale
        is_degenerate = (gap01 < 1e-2) or (gap12 < 1e-2)

        t_idx = (np.arange(n, dtype=np.float64) + 1.0) / float(n)
        u_vec = t_idx @ centered

        if is_degenerate:
            u1 = u_vec.copy()
            if float(np.linalg.norm(u1)) < 1e-8:
                norms = np.linalg.norm(centered, axis=1)
                nz = np.flatnonzero(norms > 1e-6)
                u1 = centered[int(nz[0])].copy() if nz.size > 0 else np.array([1.0, 0.0, 0.0])
            e0 = u1 / max(float(np.linalg.norm(u1)), 1e-12)

            u2_candidates = [
                (t_idx * t_idx) @ centered,
                np.sin(2.0 * np.pi * t_idx) @ centered,
                np.cos(2.0 * np.pi * t_idx) @ centered,
            ]
            e1: np.ndarray | None = None
            for cand in u2_candidates:
                perp = cand - float(np.dot(cand, e0)) * e0
                pn = float(np.linalg.norm(perp))
                if pn > 1e-6:
                    e1 = perp / pn
                    break
            if e1 is None:
                for i in range(n):
                    perp = centered[i] - float(np.dot(centered[i], e0)) * e0
                    pn = float(np.linalg.norm(perp))
                    if pn > 1e-6:
                        e1 = perp / pn
                        break
            if e1 is None:
                extra_vecs = _canonical_centered_atom_vectors(structure, ordered_indices, centroid)
                rot = _complete_orthonormal_frame(e0, extra_vecs)
            else:
                e2 = np.cross(e0, e1)
                e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
                rot = np.column_stack([e0, e1, e2])
        else:
            for k in (0, 1):
                vk = vecs[:, k]
                proj = float(np.dot(u_vec, vk))
                if abs(proj) < 1e-8:
                    res_projs = centered @ vk
                    nonzero = np.flatnonzero(np.abs(res_projs) > 1e-6)
                    if nonzero.size > 0:
                        proj = float(res_projs[int(nonzero[0])])
                if proj < 0.0:
                    vecs[:, k] = -vk

            v2 = np.cross(vecs[:, 0], vecs[:, 1])
            v2_norm = float(np.linalg.norm(v2))
            if v2_norm > 1e-12:
                vecs[:, 2] = v2 / v2_norm
            elif np.linalg.det(vecs) < 0.0:
                vecs[:, 2] = -vecs[:, 2]
            rot = vecs
    elif n in (1, 2):
        extra_vecs = _canonical_centered_atom_vectors(structure, ordered_indices, centroid)
        e0_small: np.ndarray | None = None
        if n == 2:
            bond = ca_canon[1] - ca_canon[0]
            bond_norm = float(np.linalg.norm(bond))
            if bond_norm > 1e-8:
                e0_small = bond / bond_norm
        if e0_small is None:
            for vec in extra_vecs:
                vn = float(np.linalg.norm(vec))
                if vn > 1e-6:
                    e0_small = vec / vn
                    break
        if e0_small is not None:
            rot = _complete_orthonormal_frame(e0_small, extra_vecs)

    def _xform(pts: np.ndarray) -> np.ndarray:
        return (pts - centroid) @ rot

    new_residues = []
    for res in structure.residues:
        ca_new = _xform(np.asarray(res.ca_xyz, dtype=np.float64))
        cb_new = _xform(np.asarray(res.cb_or_centroid_xyz, dtype=np.float64))
        new_residues.append(
            res.model_copy(
                update={
                    "ca_xyz": (float(ca_new[0]), float(ca_new[1]), float(ca_new[2])),
                    "cb_or_centroid_xyz": (float(cb_new[0]), float(cb_new[1]), float(cb_new[2])),
                }
            )
        )

    new_heavy = [
        [(atom_name, elem, _xform(np.asarray(xyz, dtype=np.float64))) for atom_name, elem, xyz in atoms]
        for atoms in structure.heavy_atoms_by_idx
    ]
    return CleanedStructure(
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
        ca_coords=_xform(np.asarray(structure.ca_coords, dtype=np.float64)),
        cb_coords=_xform(np.asarray(structure.cb_coords, dtype=np.float64)),
        rsasa_array=structure.rsasa_array.copy(),
        ca_neighbors_10a_array=structure.ca_neighbors_10a_array.copy(),
        z_b_array=structure.z_b_array.copy(),
        ca_dmat=structure.ca_dmat.copy(),
        key_to_idx=dict(structure.key_to_idx),
        heavy_atoms_by_idx=new_heavy,
    )


# Golden-ratio conjugate phase offset avoids rounding cliffs on exact 0.001 A
# mmCIF grids, half-grids, and zero planes (Hurwitz worst-case irrational).
_COORD_HASH_SCALE: float = 100.0
_COORD_HASH_PHASE: float = (math.sqrt(5.0) - 1.0) / 2.0


def _quantize_coord_for_hash(value: float) -> int:
    """Quantize a canonical coordinate at 0.01 A resolution without rational-grid cliffs or -0.0."""
    val = 0.0 if abs(value) < 1e-12 else float(value)
    return math.floor(val * _COORD_HASH_SCALE + _COORD_HASH_PHASE)


def structure_coord_hash(structure: CleanedStructure) -> str:
    """Compute a deterministic SE(3)- and permutation-invariant SHA-256 hash of ``structure``."""
    canon = canonicalize_se3_structure(structure)
    ordered = canonical_residue_order(canon)
    h = hashlib.sha256()
    h.update(f"{canon.pdb_id}|{canon.resolution_tier.value}|{len(canon.residues)}\n".encode())
    for idx in ordered:
        r = canon.residues[idx]
        x, y, z = canon.ca_coords[idx]
        qx = _quantize_coord_for_hash(float(x))
        qy = _quantize_coord_for_hash(float(y))
        qz = _quantize_coord_for_hash(float(z))
        h.update(f"{r.key}|{r.comp}|{qx},{qy},{qz}\n".encode())
    return h.hexdigest()[:16]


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
        cif_path="<in-memory-transformed>",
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


def degrade_structure_to_r3(
    structure: CleanedStructure,
    beta: float = 1.0,
) -> tuple[CleanedStructure, GraphBundle]:
    """Synthetic ``R1 -> R3`` degradation stripping heavy atoms and rebuilding the R3 Cα graph."""
    return downgrade_structure_to_r3_synthetic(structure, beta=beta)


# ---------------------------------------------------------------------------
# Consolidated FPocket subprocess & pocket-atom residue parser
# ---------------------------------------------------------------------------


def run_fpocket(
    pdb_path: Path,
    *,
    fpocket_bin: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Path:
    """Run ``fpocket -f <pdb_path>`` inside ``pdb_path.parent`` and return ``<stem>_out``."""
    exe = fpocket_bin if fpocket_bin is not None else resolve_tool("fpocket")
    proc = subprocess.run(
        [str(exe), "-f", str(pdb_path)],
        cwd=str(pdb_path.parent),
        env=dict(env) if env is not None else None,
        capture_output=True,
        text=True,
        timeout=resolve_solver_timeout_sec(timeout_sec),
        start_new_session=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"fpocket exited with status {proc.returncode} on {pdb_path.name}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return pdb_path.parent / f"{pdb_path.stem}_out"


def parse_fpocket_pocket_atom_residues(
    pocket_pdb_text: str,
    residue_lookup: Mapping[tuple[str, int, str], int],
    *,
    default_chain: str = "",
) -> list[int]:
    """Extract sorted unique original residue indices from an ``fpocket`` ``pocketK_atm.pdb``."""
    matched: set[int] = set()
    for line in pocket_pdb_text.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 27:
            continue
        pdb_chain = line[21].strip() or default_chain
        resseq_str = line[22:26].strip()
        icode = line[26].strip()
        try:
            resseq = int(resseq_str)
        except ValueError:
            continue
        idx = residue_lookup.get((pdb_chain, resseq, icode))
        if idx is None and icode:
            idx = residue_lookup.get((pdb_chain, resseq, ""))
        if idx is not None:
            matched.add(idx)
    return sorted(matched)


# ---------------------------------------------------------------------------
# Consolidated Docker container helpers
# ---------------------------------------------------------------------------


def make_docker_container_name(solver_slug: str) -> str:
    """Return a unique Docker container name observable by the evalpipe CPU-progress watchdog."""
    slug = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in solver_slug.lower()).strip("-")
    return f"evalpipe-{slug}-{uuid.uuid4().hex[:12]}"


def cleanup_docker_container(docker_bin: str, container_name: str) -> None:
    """Force-remove a named Docker container on timeout/interrupt/failure (best-effort)."""
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [docker_bin, "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=30.0,
            start_new_session=True,
            check=False,
        )


def run_docker_worker(
    *,
    solver_slug: str,
    docker_image: str,
    work_dir: Path,
    mounts: Sequence[tuple[Path, str, str]],
    container_args: Sequence[str],
    timeout_sec: float | None = None,
    docker_bin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a containerized worker cleanly inside ``work_dir`` with guaranteed cleanup on failure."""
    exe = docker_bin if docker_bin is not None else shutil.which("docker")
    if exe is None:
        raise FileNotFoundError(f"docker executable not found; {solver_slug} requires Docker image '{docker_image}'.")
    uid = os.getuid() if hasattr(os, "getuid") else 0
    gid = os.getgid() if hasattr(os, "getgid") else 0
    container_name = make_docker_container_name(solver_slug)

    cmd: list[str] = [
        exe,
        "run",
        "--rm",
        "--name",
        container_name,
        "--user",
        f"{uid}:{gid}",
        "-e",
        "HOME=/tmp",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-v",
        f"{work_dir}:/work",
    ]
    for host_path, container_path, mode in mounts:
        cmd.extend(["-v", f"{host_path}:{container_path}:{mode}"])
    cmd.extend(["-w", "/work", docker_image, *container_args])

    proc: subprocess.CompletedProcess[str] | None = None
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=resolve_solver_timeout_sec(timeout_sec),
            start_new_session=True,
            check=False,
        )
    finally:
        if proc is None or proc.returncode != 0:
            cleanup_docker_container(exe, container_name)
    return proc


__all__ = [
    "BACKBONE_ATOM_ORDER",
    "DEFAULT_SOLVER_TIMEOUT_SEC",
    "PDB_CHAIN_POOL",
    "PRODY_COMPAT_SHIM",
    "PRODY_EIGH_SHIM",
    "REPO_ROOT",
    "RNUM_ICODE_RE",
    "RemoteConfig",
    "apply_se3_permutation",
    "biophys_python_path",
    "build_pdb_residue_lookup",
    "canonical_permutation",
    "canonical_residue_order",
    "canonicalize_se3_structure",
    "cleanup_docker_container",
    "degrade_structure_to_r3",
    "is_ca_only_structure",
    "make_docker_container_name",
    "parse_fpocket_pocket_atom_residues",
    "quantum_python_path",
    "remap_pdb_chain_ids",
    "resolve_orthosteric_indices",
    "resolve_remote_config",
    "resolve_solver_timeout_sec",
    "resolve_tool",
    "run_docker_worker",
    "run_fpocket",
    "structure_coord_hash",
    "tools_root",
    "write_cleaned_pdb",
    "write_sequential_cleaned_pdb",
]
