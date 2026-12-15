"""Shared classical physics utilities for allosteric baseline solvers.

Provides:
- Deterministic, zero-leakage PDB serialization with chain-break ``TER`` records
  and selenomethionine ``SE -> SD`` normalization (``write_cleaned_pdb``) plus
  bijective residue lookup (``build_pdb_residue_lookup``).
- Deterministic, right-handed SE(3)+permutation canonicalization of
  ``CleanedStructure`` coordinates (``canonicalize_se3_structure``) and
  SE(3)/permutation-invariant SHA-256 coordinate hashing (``structure_coord_hash``).
- Exact symmetric Moore-Penrose graph Laplacian pseudoinverse with canonical
  residue-key permutation invariance (``compute_laplacian_pinv``).
- Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) monotone non-increasing
  distance detrending for per-residue scores and ``N x N`` coupling matrices
  (``isotonic_distance_detrend_scores``, ``isotonic_distance_detrend_matrix``).
- Exact Amor & Barahona (2016) Eq. (13)-(14) conditional quantile regression
  scoring (``conditional_quantile_score``).
- Synthetic ``R1 -> R3`` resolution degradation wrapper (``degrade_structure_to_r3``).
- Lazy external toolchain path discovery (``resolve_tool``, ``biophys_python_path``,
  ``r_bio3d_rscript_path``, ``adfr_tool_path``, ``proflex_home_path``).
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack

from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    downgrade_structure_to_r3_synthetic,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_SOLVER_TIMEOUT_SEC: float = 7200.0

_PDB_CHAIN_POOL: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"
_BACKBONE_ATOM_ORDER: dict[str, int] = {"N": 0, "CA": 1, "C": 2, "O": 3, "OXT": 4}


def resolve_solver_timeout_sec(explicit_timeout: float | None = None) -> float:
    """Resolve effective subprocess compute-ceiling timeout in seconds.

    Precedence:
    1. ``explicit_timeout`` when explicitly supplied by the caller (positive finite float).
    2. ``EVALPIPE_SOLVER_TIMEOUT_SEC`` environment variable propagated by ``evalpipe``.
    3. ``DEFAULT_SOLVER_TIMEOUT_SEC`` (``7200.0`` s compute ceiling; never hardcoded ``900.0``).
    """
    if explicit_timeout is not None:
        val = float(explicit_timeout)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"explicit_timeout must be a positive finite float, got {explicit_timeout!r}"
            )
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
    return REPO_ROOT / ".tools" / "envs" / "biophys" / "bin" / "python"


def r_bio3d_rscript_path() -> Path:
    """Return the path to the isolated ``.tools/envs/r_bio3d/bin/Rscript`` executable."""
    return REPO_ROOT / ".tools" / "envs" / "r_bio3d" / "bin" / "Rscript"


def adfr_tool_path(name: str) -> Path:
    """Resolve an ADFRsuite binary (``prepare_receptor``, ``autosite``, ``reduce``)."""
    cand = REPO_ROOT / ".tools" / "adfr" / "bin" / name
    if cand.exists() and cand.is_file():
        return cand
    return resolve_tool(name)


def proflex_home_path() -> Path:
    """Return the ``PROFLEX_HOME`` directory required by MSU ProFlex."""
    return REPO_ROOT / ".tools" / "repos" / "proflex" / "proflex" / "prog"


def resolve_tool(name: str) -> Path:
    """Resolve an external binary from ``.tools/bin``, ``.tools/envs/biophys/bin``, or PATH."""
    candidates = [
        REPO_ROOT / ".tools" / "bin" / name,
        REPO_ROOT / ".tools" / "envs" / "biophys" / "bin" / name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    found = shutil.which(name)
    if found is not None:
        return Path(found)
    raise FileNotFoundError(
        f"External tool '{name}' not found in {REPO_ROOT / '.tools' / 'bin'}, "
        f"{REPO_ROOT / '.tools' / 'envs' / 'biophys' / 'bin'}, or system PATH."
    )


def canonical_permutation(keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(order, inv_order)`` sorting ``keys`` lexicographically for permutation invariance."""
    n = len(keys)
    order = np.asarray(sorted(range(n), key=lambda i: keys[i]), dtype=np.int64)
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    return order, inv_order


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


def _format_pdb_atom_name(atom_name: str, element: str) -> str:
    """Format a PDB 4-character atom name field (columns 13-16)."""
    clean = atom_name.strip()[:4]
    if len(clean) == 4 or len(element.strip()) == 2:
        return f"{clean:<4s}"
    return f" {clean:<3s}"


def _remap_chain_ids(unique_chains: Sequence[str]) -> dict[str, str]:
    """Deterministically map arbitrary chain IDs to unique single-character PDB chain IDs."""
    sorted_chains = sorted(set(unique_chains))
    mapping: dict[str, str] = {}
    used: set[str] = set()

    # First pass: preserve valid single-character chain IDs
    for ch in sorted_chains:
        if len(ch) == 1 and ch in _PDB_CHAIN_POOL and ch not in used:
            mapping[ch] = ch
            used.add(ch)

    # Second pass: deterministically assign remaining chains from pool
    pool_iter = (c for c in _PDB_CHAIN_POOL if c not in used)
    for ch in sorted_chains:
        if ch in mapping:
            continue
        try:
            assigned = next(pool_iter)
        except StopIteration as exc:
            raise ValueError(
                f"Too many unique chains ({len(sorted_chains)}) for single-char PDB chain IDs."
            ) from exc
        mapping[ch] = assigned
        used.add(assigned)

    return mapping


def write_cleaned_pdb(
    structure: CleanedStructure,
    out_path: str | Path,
) -> list[dict[str, Any]]:
    """Serialize a ``CleanedStructure`` to a strictly clean PDB file with chain-break ``TER`` records.

    Guarantees:
    - Serializes ONLY ``structure.heavy_atoms_by_idx`` and ``structure.residues``
      (zero HETATM, water, ligand, or B-factor leakage).
    - Canonically orders residues by ``(chain, auth_seq_id, ins_code)`` so the PDB
      is invariant to residue-order permutations in ``structure``.
    - Deterministically remaps multi-character chain IDs to single characters.
    - Inserts ``TER`` records across chain boundaries AND intra-chain breaks
      (``seq_gap > 1`` OR ``d(CA_i, CA_{i+1}) > 4.5 A``), required for AmberTools/tleap.
    - Returns a bijective mapping list where each entry maps
      ``(pdb_chain, resseq, icode) -> (idx, key)``.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n = len(structure.residues)
    if n == 0:
        path.write_text("END\n", encoding="utf-8")
        return []

    ordered_indices = sorted(
        range(n),
        key=lambda i: (
            structure.residues[i].chain,
            structure.residues[i].auth_seq_id,
            structure.residues[i].ins_code,
            structure.residues[i].key,
        ),
    )
    chain_map = _remap_chain_ids([structure.residues[i].chain for i in ordered_indices])

    lines: list[str] = []
    residue_map: list[dict[str, Any]] = []
    used_res_ids: set[tuple[str, int, str]] = set()
    next_fallback_seq: dict[str, int] = {}

    atom_serial = 1
    prev_orig_idx: int | None = None
    prev_pdb_chain: str | None = None
    prev_comp: str = ""
    prev_resseq: int = 0
    prev_icode: str = " "

    for orig_idx in ordered_indices:
        res = structure.residues[orig_idx]
        pdb_chain = chain_map[res.chain]
        icode_clean = res.ins_code[:1] if res.ins_code else ""
        icode_char = icode_clean if icode_clean else " "
        comp = res.comp.strip().upper()[:3]

        # Insert TER across chain switches or intra-chain breaks (seq_gap > 1 or CA-CA > 4.5 A)
        if prev_orig_idx is not None and prev_pdb_chain is not None:
            prev_res = structure.residues[prev_orig_idx]
            need_ter = False
            if res.chain != prev_res.chain:
                need_ter = True
            else:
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

        # Determine valid 4-column PDB resseq without collision
        cand_seq = res.auth_seq_id
        if -999 <= cand_seq <= 9999 and (pdb_chain, cand_seq, icode_clean) not in used_res_ids:
            resseq = cand_seq
        else:
            seq_cursor = next_fallback_seq.get(pdb_chain, 1)
            while (pdb_chain, seq_cursor, "") in used_res_ids:
                seq_cursor += 1
            resseq = seq_cursor
            icode_clean = ""
            icode_char = " "
            next_fallback_seq[pdb_chain] = seq_cursor + 1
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

        normalized_atoms.sort(key=lambda item: (_BACKBONE_ATOM_ORDER.get(item[0], 100), item[0]))

        for atom_name, el_clean, xyz in normalized_atoms:
            atom_field = _format_pdb_atom_name(atom_name, el_clean)
            x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
            line = (
                f"ATOM  {atom_serial % 100000:5d} {atom_field} {comp:>3s} {pdb_chain:1s}"
                f"{resseq:4d}{icode_char:1s}   {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                f"          {el_clean:>2s}  "
            )
            lines.append(line)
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

    if prev_pdb_chain is not None:
        lines.append(
            f"TER   {atom_serial % 100000:5d}      {prev_comp:>3s} {prev_pdb_chain:1s}"
            f"{prev_resseq:4d}{prev_icode:1s}"
        )
    lines.append("END")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return residue_map


def build_pdb_residue_lookup(residue_map: list[dict[str, Any]]) -> dict[tuple[str, int, str], int]:
    """Build bijective ``(pdb_chain, resseq, icode) -> orig_idx`` lookup from ``write_cleaned_pdb``."""
    lookup: dict[tuple[str, int, str], int] = {}
    for entry in residue_map:
        lookup[(str(entry["pdb_chain"]), int(entry["resseq"]), str(entry["icode"]))] = int(entry["idx"])
    return lookup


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

    ordered_indices = sorted(
        range(n),
        key=lambda i: (
            structure.residues[i].chain,
            structure.residues[i].auth_seq_id,
            structure.residues[i].ins_code,
            structure.residues[i].key,
        ),
    )
    ca_canon = np.asarray(structure.ca_coords[ordered_indices], dtype=np.float64)
    centroid = np.mean(ca_canon, axis=0)
    centered = ca_canon - centroid

    rot = np.eye(3, dtype=np.float64)
    if n >= 3:
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Order eigenvalues/eigenvectors descending
        order = np.argsort(eigvals)[::-1]
        vals = eigvals[order]
        vecs = eigvecs[:, order].copy()

        # Check for PCA eigenvalue degeneracy (e.g., symmetric C_n / D_n oligomers or spherical folds).
        # Because eigenvalues of centered.T @ centered are exact SO(3) invariants, this branch
        # decision is strictly SO(3)- and permutation-invariant.
        eig_scale = max(float(vals[0]), 1.0)
        gap01 = float(vals[0] - vals[1]) / eig_scale
        gap12 = float(vals[1] - vals[2]) / eig_scale
        is_degenerate = (gap01 < 1e-2) or (gap12 < 1e-2)

        # Deterministic intrinsic residue-weighted moment vectors in canonical residue order
        t_idx = (np.arange(n, dtype=np.float64) + 1.0) / float(n)
        u_vec = t_idx @ centered

        if is_degenerate:
            # Construct a strictly SO(3)-equivariant right-handed frame via Gram-Schmidt on
            # deterministic intrinsic moment vectors (zero PCA eigenspace rotation ambiguity).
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
                ref = np.array([0.0, 0.0, 1.0]) if abs(e0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                perp = ref - float(np.dot(ref, e0)) * e0
                e1 = perp / max(float(np.linalg.norm(perp)), 1e-12)

            e2 = np.cross(e0, e1)
            e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
            rot = np.column_stack([e0, e1, e2])
        else:
            for k in (0, 1):
                vk = vecs[:, k]
                proj = float(np.dot(u_vec, vk))
                if abs(proj) < 1e-8:
                    # Fallback to first residue with non-negligible projection
                    res_projs = centered @ vk
                    nonzero = np.flatnonzero(np.abs(res_projs) > 1e-6)
                    if nonzero.size > 0:
                        proj = float(res_projs[int(nonzero[0])])
                if proj < 0.0:
                    vecs[:, k] = -vk

            # Enforce right-handed proper rotation (det = +1) preserving L-amino acid chirality
            v2 = np.cross(vecs[:, 0], vecs[:, 1])
            v2_norm = float(np.linalg.norm(v2))
            if v2_norm > 1e-12:
                vecs[:, 2] = v2 / v2_norm
            elif np.linalg.det(vecs) < 0.0:
                vecs[:, 2] = -vecs[:, 2]
            rot = vecs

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


def structure_coord_hash(structure: CleanedStructure) -> str:
    """Compute a deterministic SE(3)- and permutation-invariant SHA-256 hash of ``structure``."""
    canon = canonicalize_se3_structure(structure)
    n = len(canon.residues)
    ordered = sorted(
        range(n),
        key=lambda i: (
            canon.residues[i].chain,
            canon.residues[i].auth_seq_id,
            canon.residues[i].ins_code,
            canon.residues[i].key,
        ),
    )
    h = hashlib.sha256()
    h.update(f"{canon.pdb_id}|{canon.resolution_tier.value}|{n}\n".encode())
    for idx in ordered:
        r = canon.residues[idx]
        x, y, z = canon.ca_coords[idx]
        h.update(f"{r.key}|{r.comp}|{x:.2f},{y:.2f},{z:.2f}\n".encode())
    return h.hexdigest()[:16]


def compute_laplacian_pinv(
    W: np.ndarray,
    *,
    keys: Sequence[str] | None = None,
    zero_tol: float = 1e-10,
) -> np.ndarray:
    """Compute the exact symmetric Moore-Penrose pseudoinverse ``L_w^+`` of ``L_w = D - W``.

    Handles disconnected components cleanly by zeroing all eigenvalues ``<= zero_tol``.
    When ``keys`` is supplied, canonicalizes the node ordering by ``keys`` before
    eigendecomposition and unpermutes the result for exact permutation invariance.
    """
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.ndim != 2 or W_arr.shape[0] != W_arr.shape[1]:
        raise ValueError(f"W must be a square 2D array, got shape {W_arr.shape}")
    n = W_arr.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64)

    W_sym = 0.5 * (W_arr + W_arr.T)
    W_sym = np.where(np.isfinite(W_sym), W_sym, 0.0)
    W_sym = np.maximum(W_sym, 0.0)
    np.fill_diagonal(W_sym, 0.0)

    if keys is not None:
        if len(keys) != n:
            raise ValueError(f"keys length ({len(keys)}) must match W size ({n})")
        order, inv_order = canonical_permutation(keys)
        W_work = W_sym[np.ix_(order, order)]
    else:
        order = None
        inv_order = None
        W_work = W_sym

    degrees = np.sum(W_work, axis=1)
    L = np.diag(degrees) - W_work

    eigvals, eigvecs = eigh(L)
    max_eig = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if max_eig <= zero_tol:
        return np.zeros((n, n), dtype=np.float64)

    tol = max(zero_tol, zero_tol * max_eig)
    inv_eigvals = np.where(eigvals > tol, 1.0 / np.where(eigvals > tol, eigvals, 1.0), 0.0)
    L_pinv_work = (eigvecs * inv_eigvals[None, :]) @ eigvecs.T
    L_pinv_work = 0.5 * (L_pinv_work + L_pinv_work.T)

    if inv_order is not None:
        L_pinv = L_pinv_work[np.ix_(inv_order, inv_order)]
        return 0.5 * (L_pinv + L_pinv.T)
    return L_pinv_work


def _pava_nonincreasing(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool Adjacent Violators Algorithm (PAVA) for monotone non-increasing ``y(x)``.

    Exact ties in ``x`` are pooled before running PAVA so the fit is strictly
    invariant to the input ordering of ``(x, y)``.
    Returns ``(x_unique, y_hat_unique)`` sorted by ascending ``x_unique``.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    x_unique, inv = np.unique(x_arr, return_inverse=True)
    m = x_unique.size
    counts = np.bincount(inv, minlength=m).astype(np.float64)
    sums = np.bincount(inv, weights=y_arr, minlength=m).astype(np.float64)

    # Stack of blocks: [sum_y, weight, start_idx, end_idx]
    block_sums: list[float] = []
    block_weights: list[float] = []
    block_starts: list[int] = []
    block_ends: list[int] = []

    for i in range(m):
        block_sums.append(float(sums[i]))
        block_weights.append(float(counts[i]))
        block_starts.append(i)
        block_ends.append(i)
        # Non-increasing: require prev_mean >= curr_mean; merge if prev_mean < curr_mean
        while len(block_sums) >= 2:
            prev_mean = block_sums[-2] / block_weights[-2]
            curr_mean = block_sums[-1] / block_weights[-1]
            if prev_mean < curr_mean:
                block_sums[-2] += block_sums[-1]
                block_weights[-2] += block_weights[-1]
                block_ends[-2] = block_ends[-1]
                block_sums.pop()
                block_weights.pop()
                block_starts.pop()
                block_ends.pop()
            else:
                break

    y_hat_unique = np.empty(m, dtype=np.float64)
    for b_sum, b_w, b_start, b_end in zip(block_sums, block_weights, block_starts, block_ends):
        y_hat_unique[b_start : b_end + 1] = b_sum / b_w
    return x_unique, y_hat_unique


def isotonic_distance_detrend_scores(
    scores: np.ndarray,
    ca_dmat: np.ndarray,
    ortho_idx: Sequence[int],
) -> np.ndarray:
    """Residualize per-residue scores against minimum Cα distance to the orthosteric site via PAVA."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = s.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    valid_ortho = [int(i) for i in ortho_idx if 0 <= int(i) < n]
    if not valid_ortho:
        return s.copy()

    dmat = np.asarray(ca_dmat, dtype=np.float64)
    min_d = np.min(dmat[:, valid_ortho], axis=1)
    d_unique, f_unique = _pava_nonincreasing(min_d, s)
    fitted = np.interp(min_d, d_unique, f_unique)
    residuals = s - fitted
    return np.where(np.isfinite(residuals), residuals, 0.0)


def isotonic_distance_detrend_matrix(
    C: np.ndarray,
    ca_dmat: np.ndarray,
) -> np.ndarray:
    """Residualize a symmetric ``N x N`` coupling matrix against pairwise Cα distance via PAVA."""
    C_arr = np.asarray(C, dtype=np.float64)
    n = C_arr.shape[0]
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)

    C_sym = 0.5 * (C_arr + C_arr.T)
    dmat = np.asarray(ca_dmat, dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    d_pairs = dmat[iu, ju]
    c_pairs = C_sym[iu, ju]

    d_unique, f_unique = _pava_nonincreasing(d_pairs, c_pairs)
    fitted = np.interp(d_pairs, d_unique, f_unique)
    resid = c_pairs - fitted
    resid = np.where(np.isfinite(resid), resid, 0.0)

    C_det = np.zeros((n, n), dtype=np.float64)
    C_det[iu, ju] = resid
    C_det[ju, iu] = resid
    np.fill_diagonal(C_det, 0.0)
    return C_det


def conditional_quantile_score(
    values: np.ndarray,
    distances: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    n_quantiles: int = 99,
) -> np.ndarray:
    """Amor & Barahona (2016) Eq. (13)-(14) conditional quantile regression score ``p_R``.

    Fits linear quantile regressions of ``log(values)`` against ``distances`` via HiGHS LP
    for quantiles ``q in [0.01, 0.99]``, then assigns each positive finite residue ``i``
    its conditional quantile score ``p_i = argmin_q |b_0(q) + b_1(q) d_i - log(values_i)|``
    with continuous linear interpolation between bracketing quantile curves to prevent
    discrete-grid ties while preserving strict permutation invariance.
    """
    vals = np.asarray(values, dtype=np.float64).ravel()
    dists = np.asarray(distances, dtype=np.float64).ravel()
    n = vals.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if dists.size != n:
        raise ValueError(f"values length ({n}) must match distances length ({dists.size})")

    if valid_mask is None:
        v_mask = np.ones(n, dtype=bool)
    else:
        v_mask = np.asarray(valid_mask, dtype=bool).ravel()

    pos_mask = v_mask & (vals > 0.0) & np.isfinite(vals) & np.isfinite(dists)
    if int(np.sum(pos_mask)) < 5:
        return np.zeros(n, dtype=np.float64)

    x_raw = dists[pos_mask]
    y_raw = np.log(vals[pos_mask])
    # Sort canonically by (x, y) for exact permutation invariance of LP solution
    sort_idx = np.lexsort((y_raw, x_raw))
    x = x_raw[sort_idx]
    y = y_raw[sort_idx]
    m = x.size

    x_mean = float(np.mean(x))
    x_std = float(np.std(x))
    if x_std <= 1e-12:
        # Degenerate constant distance: fall back to empirical rank quantile
        p_scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if vals[i] > 0.0 and np.isfinite(vals[i]):
                yi = float(np.log(vals[i]))
                p_scores[i] = float(np.mean(y < yi) + 0.5 * np.mean(y == yi))
        return p_scores

    xs = (x - x_mean) / x_std
    qs = np.linspace(0.01, 0.99, max(int(n_quantiles), 3))
    n_q = qs.size
    b0s = np.empty(n_q, dtype=np.float64)
    b1s = np.empty(n_q, dtype=np.float64)

    # LP: min sum(q * u_i + (1 - q) * v_i) s.t. b0 + b1 * xs_i + u_i - v_i = y_i, u_i, v_i >= 0
    X_col = csc_matrix(np.column_stack([np.ones(m, dtype=np.float64), xs]))
    I_m = eye(m, format="csc", dtype=np.float64)
    A_eq = hstack([X_col, I_m, -I_m], format="csc")
    bounds = [(None, None), (None, None)] + [(0.0, None)] * (2 * m)

    for k, q in enumerate(qs):
        c = np.concatenate([[0.0, 0.0], np.full(m, float(q)), np.full(m, 1.0 - float(q))])
        res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method="highs")
        if res.success:
            b0s[k] = float(res.x[0])
            b1s[k] = float(res.x[1])
        else:
            b0s[k] = float(np.quantile(y, q))
            b1s[k] = 0.0

    p_scores = np.zeros(n, dtype=np.float64)
    xs_all = (dists - x_mean) / x_std
    for i in range(n):
        if vals[i] > 0.0 and np.isfinite(vals[i]) and np.isfinite(dists[i]):
            preds = b0s + b1s * xs_all[i]
            # Enforce monotone non-decreasing quantile envelope at xs_all[i]
            preds_mono = np.maximum.accumulate(preds)
            yi = float(np.log(vals[i]))
            if yi <= preds_mono[0]:
                # Smooth tail below q_min in (0, qs[0]]
                spread = max(float(preds_mono[-1] - preds_mono[0]), 1e-6)
                z_lo = (preds_mono[0] - yi) / spread
                p_scores[i] = float(qs[0] / (1.0 + z_lo))
            elif yi >= preds_mono[-1]:
                # Smooth tail above q_max in [qs[-1], 1.0) preserving exact ranking of extreme outliers
                spread = max(float(preds_mono[-1] - preds_mono[0]), 1e-6)
                z_hi = (yi - preds_mono[-1]) / spread
                p_scores[i] = float(qs[-1] + (1.0 - qs[-1]) * (z_hi / (1.0 + z_hi)))
            else:
                p_scores[i] = float(np.interp(yi, preds_mono, qs))
    return np.where(np.isfinite(p_scores), p_scores, 0.0)


def build_anm_hessian(
    coords: np.ndarray,
    dmat: np.ndarray,
    k_mat: np.ndarray,
) -> np.ndarray:
    """Assemble the exact 3N x 3N anisotropic harmonic Hessian from spring matrix ``k_mat``."""
    n = coords.shape[0]
    H = np.zeros((3 * n, 3 * n), dtype=np.float64)
    iu, ju = np.where(np.triu(k_mat > 0.0, k=1))
    if iu.size == 0:
        return H

    diffs = coords[iu] - coords[ju]
    dists = dmat[iu, ju]
    inv_d2 = 1.0 / np.maximum(dists * dists, 1e-12)
    weights = k_mat[iu, ju] * inv_d2

    blocks = weights[:, None, None] * (diffs[:, :, None] * diffs[:, None, :])
    H_view = H.reshape(n, 3, n, 3)
    H_view[iu, :, ju, :] = -blocks
    H_view[ju, :, iu, :] = -blocks

    diag_blocks = np.zeros((n, 3, 3), dtype=np.float64)
    np.add.at(diag_blocks, iu, blocks)
    np.add.at(diag_blocks, ju, blocks)
    idx = np.arange(n)
    H_view[idx, :, idx, :] = diag_blocks

    H = 0.5 * (H + H.T)
    return H


def lowest_nonzero_modes(
    H: np.ndarray,
    n_modes: int,
    n_components: int,
    zero_tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the lowest ``n_modes`` non-zero eigenmodes ``(eigvals, eigvecs)`` of 3N x 3N ``H``."""
    dim = H.shape[0]
    if dim <= 6:
        return np.zeros(0, dtype=np.float64), np.zeros((dim, 0), dtype=np.float64)

    k_req = min(dim, max(6 * n_components + n_modes + 6, n_modes + 12))
    eigvals, eigvecs = eigh(H, subset_by_index=(0, k_req - 1))
    scale = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0
    tol = max(zero_tol, zero_tol * max(scale, 1.0))
    nz = np.where(eigvals > tol)[0]

    if nz.size < n_modes and k_req < dim:
        eigvals, eigvecs = eigh(H)
        scale = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0
        tol = max(zero_tol, zero_tol * max(scale, 1.0))
        nz = np.where(eigvals > tol)[0]

    sel = nz[: min(n_modes, nz.size)]
    return eigvals[sel], eigvecs[:, sel]


def degrade_structure_to_r3(
    structure: CleanedStructure,
    beta: float = 1.0,
) -> tuple[CleanedStructure, GraphBundle]:
    """Synthetic ``R1 -> R3`` degradation stripping heavy atoms and rebuilding the R3 Cα graph."""
    return downgrade_structure_to_r3_synthetic(structure, beta=beta)


__all__ = [
    "DEFAULT_SOLVER_TIMEOUT_SEC",
    "REPO_ROOT",
    "adfr_tool_path",
    "biophys_python_path",
    "build_anm_hessian",
    "build_pdb_residue_lookup",
    "canonical_permutation",
    "canonicalize_se3_structure",
    "compute_laplacian_pinv",
    "conditional_quantile_score",
    "degrade_structure_to_r3",
    "isotonic_distance_detrend_matrix",
    "isotonic_distance_detrend_scores",
    "lowest_nonzero_modes",
    "proflex_home_path",
    "r_bio3d_rscript_path",
    "resolve_orthosteric_indices",
    "resolve_solver_timeout_sec",
    "resolve_tool",
    "structure_coord_hash",
    "write_cleaned_pdb",
]
