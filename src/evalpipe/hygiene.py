"""Deterministic mmCIF apo data-hygiene, Shrake-Rupley rSASA, SIFTS mapping,
AlphaFold pLDDT loading, and Resolution-Aware Structural Physics Guardrail (R1/R2/R3).
"""

from __future__ import annotations

import math
import re
import shlex
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from evalpipe.models import ResidueInfo, ResolutionTier, format_residue_key
from evalpipe.stats import _as_real_float_array

BACKBONE_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O", "OXT"})

STANDARD_AA: frozenset[str] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)

MODIFIED_AA_MAP: dict[str, str] = {
    "MSE": "MET",
    "SEC": "CYS",
    "PYL": "LYS",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
}

NUCLEIC_ACID_COMPS: frozenset[str] = frozenset(
    {"DA", "DT", "DC", "DG", "A", "U", "C", "G", "ADE", "THY", "CYT", "GUA", "URA", "DI", "I"}
)

AA3_TO_1: dict[str, str] = {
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
    "MSE": "M",
    "SEC": "C",
    "PYL": "K",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
}

# Bondi van der Waals radii (Angstroms)
BONDI_VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "SE": 1.90,
}

# Tien et al. (2013) theoretical MaxASA (A^2)
TIEN_MAX_ASA: dict[str, float] = {
    "ALA": 129.0,
    "ARG": 274.0,
    "ASN": 195.0,
    "ASP": 193.0,
    "CYS": 167.0,
    "GLN": 225.0,
    "GLU": 223.0,
    "GLY": 104.0,
    "HIS": 224.0,
    "ILE": 197.0,
    "LEU": 201.0,
    "LYS": 236.0,
    "MET": 224.0,
    "PHE": 240.0,
    "PRO": 159.0,
    "SER": 155.0,
    "THR": 172.0,
    "TRP": 285.0,
    "TYR": 263.0,
    "VAL": 174.0,
}

# Chemical definitions for Tier R1 atomistic interaction classification
POS_CHARGED_ATOMS: dict[str, frozenset[str]] = {
    "ARG": frozenset({"NH1", "NH2", "NE"}),
    "LYS": frozenset({"NZ"}),
    "HIS": frozenset({"ND1", "NE2"}),
}
NEG_CHARGED_ATOMS: dict[str, frozenset[str]] = {
    "ASP": frozenset({"OD1", "OD2"}),
    "GLU": frozenset({"OE1", "OE2"}),
}
CATION_PI_ATOMS: dict[str, frozenset[str]] = {
    "ARG": frozenset({"NH1", "NH2", "NE", "CZ"}),
    "LYS": frozenset({"NZ"}),
}
AROMATIC_RING_ATOMS: dict[str, frozenset[str]] = {
    "PHE": frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),
    "TYR": frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),
    "TRP": frozenset({"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"}),
    "HIS": frozenset({"CG", "ND1", "CD2", "CE1", "NE2"}),
}
NONPOLAR_CARBONS: dict[str, frozenset[str]] = {
    "ALA": frozenset({"CB"}),
    "VAL": frozenset({"CB", "CG1", "CG2"}),
    "LEU": frozenset({"CB", "CG", "CD1", "CD2"}),
    "ILE": frozenset({"CB", "CG1", "CG2", "CD1"}),
    "MET": frozenset({"CB", "CG", "CE"}),
    "PHE": frozenset({"CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),
    "TRP": frozenset({"CB", "CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"}),
    "PRO": frozenset({"CB", "CG", "CD"}),
    "TYR": frozenset({"CB", "CG", "CD1", "CD2", "CE1", "CE2"}),
    "CYS": frozenset({"CB"}),
    "THR": frozenset({"CG2"}),
    "LYS": frozenset({"CB", "CG", "CD"}),
    "ARG": frozenset({"CB", "CG"}),
    "GLU": frozenset({"CB", "CG"}),
    "GLN": frozenset({"CB", "CG"}),
    "HIS": frozenset({"CB"}),
}

AA_POS_RESIDUES: frozenset[str] = frozenset({"ARG", "LYS", "HIS"})
AA_NEG_RESIDUES: frozenset[str] = frozenset({"ASP", "GLU"})
AA_AROMATIC_RESIDUES: frozenset[str] = frozenset({"PHE", "TYR", "TRP", "HIS"})
AA_HYDROPHOBIC_RESIDUES: frozenset[str] = frozenset({"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO", "CYS"})
AA_POLAR_RESIDUES: frozenset[str] = frozenset({"SER", "THR", "ASN", "GLN", "TYR"})


@dataclass
class CleanedStructure:
    """Deterministic cleaned apo protein structure object shared across all methods."""

    pdb_id: str
    cif_path: str
    chains: list[str]
    method: str
    resolution_A: float | None
    title: str
    resolution_tier: ResolutionTier
    b_factor_valid: bool
    b_factor_reason: str
    stripped_het_counts: dict[str, int]
    residues: list[ResidueInfo]
    ca_coords: np.ndarray
    cb_coords: np.ndarray
    rsasa_array: np.ndarray
    ca_neighbors_10a_array: np.ndarray
    z_b_array: np.ndarray
    ca_dmat: np.ndarray
    key_to_idx: dict[str, int]
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]]


@dataclass
class GraphBundle:
    """Resolution-tier-guarded structural graph matrices."""

    resolution_tier: ResolutionTier
    n_residues: int
    beta: float
    backbone_mask: np.ndarray
    noncovalent_mask: np.ndarray
    eps_matrix: np.ndarray
    weight_matrix: np.ndarray
    heavy_atom_edge_count: int
    edge_class_counts: dict[str, int]

    def with_weights(
        self,
        new_weight_matrix: np.ndarray,
        *,
        preserve_backbone: bool = True,
    ) -> GraphBundle:
        """Return a new immutable ``GraphBundle`` with rebuilt ``eps_matrix`` and ``noncovalent_mask``.

        Guarantees that physical null perturbations (``N1``/``N2``) update ``weight_matrix``,
        ``eps_matrix = -ln(w) / beta``, ``noncovalent_mask``, and edge counts consistently
        so Hamiltonian solvers consuming ``eps_matrix`` or ``noncovalent_mask`` cannot bypass
        rewired null graphs.
        """
        n = int(self.n_residues)
        w = _as_real_float_array(new_weight_matrix, "new_weight_matrix", reject_bool=True)
        if w.shape != (n, n):
            raise ValueError(f"new_weight_matrix shape {w.shape} != {(n, n)}")
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        w = np.maximum(0.5 * w + 0.5 * w.T, 0.0)
        np.fill_diagonal(w, 0.0)

        bb = np.asarray(self.backbone_mask, dtype=bool).copy() if preserve_backbone else np.zeros((n, n), dtype=bool)
        np.fill_diagonal(bb, False)
        active = w > 0.0
        bb = bb & active
        nc = active & (~bb)

        eps = np.zeros((n, n), dtype=np.float64)
        if np.any(active):
            eps[active] = -np.log(np.maximum(w[active], 1e-300)) / float(self.beta)
        eps = 0.5 * eps + 0.5 * eps.T
        np.fill_diagonal(eps, 0.0)

        n_bb = int(np.sum(np.triu(bb, k=1)))
        n_nc = int(np.sum(np.triu(nc, k=1)))
        counts = dict(self.edge_class_counts)
        counts["backbone"] = n_bb
        if self.resolution_tier == ResolutionTier.R3:
            counts["ca_exponential"] = n_nc
        elif self.resolution_tier == ResolutionTier.R2:
            counts["cg_cbeta"] = n_nc
        else:
            counts["total_noncovalent"] = n_nc

        return GraphBundle(
            resolution_tier=self.resolution_tier,
            n_residues=n,
            beta=float(self.beta),
            backbone_mask=bb,
            noncovalent_mask=nc,
            eps_matrix=eps,
            weight_matrix=w,
            heavy_atom_edge_count=(
                0 if self.resolution_tier != ResolutionTier.R1 else min(int(self.heavy_atom_edge_count), n_nc)
            ),
            edge_class_counts=counts,
        )


def _strip_cif_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and ((val[0] == "'" and val[-1] == "'") or (val[0] == '"' and val[-1] == '"')):
        return val[1:-1].strip()
    return val


def _split_cif_line(line: str) -> list[str]:
    if "'" not in line and '"' not in line:
        return line.split()
    try:
        return shlex.split(line)
    except ValueError:
        return line.split()


def _parse_float_or_none(val: str | None) -> float | None:
    if val is None:
        return None
    s = _strip_cif_quotes(val)
    if s in ("", ".", "?"):
        return None
    try:
        out = float(s)
    except ValueError:
        return None
    return out if math.isfinite(out) else None


def _parse_int_or_none(val: str | None) -> int | None:
    if val is None:
        return None
    s = _strip_cif_quotes(val)
    if s in ("", ".", "?"):
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _read_cif_category(lines: list[str], prefix: str) -> list[dict[str, str]]:
    """Parse an mmCIF category (either key-value block or loop_ table), handling multiline ';...;' values."""
    rows: list[dict[str, str]] = []
    single_row: dict[str, str] = {}
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if stripped == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith(prefix):
                tokens: list[str] = []
                while i < n:
                    ln = lines[i]
                    st = ln.strip()
                    if not st or st.startswith("#"):
                        if tokens:
                            break
                        i += 1
                        continue
                    if st == "loop_" or st.startswith(("_", "data_")):
                        break
                    if ln.startswith(";"):
                        buf = [ln[1:]]
                        i += 1
                        while i < n and not lines[i].startswith(";"):
                            buf.append(lines[i])
                            i += 1
                        if i < n and lines[i].startswith(";"):
                            i += 1
                        tokens.append("\n".join(buf).strip())
                    else:
                        tokens.extend(_split_cif_line(st))
                        i += 1
                ncols = len(cols)
                if ncols > 0:
                    for start in range(0, len(tokens) - ncols + 1, ncols):
                        row = {cols[k]: _strip_cif_quotes(tokens[start + k]) for k in range(ncols)}
                        rows.append(row)
                continue
        elif stripped.startswith(prefix):
            parts = _split_cif_line(stripped)
            key = parts[0]
            if len(parts) >= 2:
                single_row[key] = _strip_cif_quotes(" ".join(parts[1:]))
                i += 1
            else:
                i += 1
                if i < n:
                    nxt = lines[i]
                    if nxt.startswith(";"):
                        buf = [nxt[1:]]
                        i += 1
                        while i < n and not lines[i].startswith(";"):
                            buf.append(lines[i])
                            i += 1
                        if i < n and lines[i].startswith(";"):
                            i += 1
                        single_row[key] = "\n".join(buf).strip()
                    elif not nxt.lstrip().startswith(("_", "#", "loop_", "data_")):
                        single_row[key] = _strip_cif_quotes(nxt.strip())
                        i += 1
            continue
        i += 1

    if single_row:
        rows.insert(0, single_row)
    return rows


def _parse_mmcif_header_lines(lines: list[str], fallback_stem: str) -> dict[str, Any]:
    """Parse mmCIF header metadata from pre-read lines."""
    entry_rows = _read_cif_category(lines, "_entry.")
    pdb_id = ""
    if entry_rows and "_entry.id" in entry_rows[0]:
        pdb_id = entry_rows[0]["_entry.id"].upper()
    if not pdb_id:
        for ln in lines[:20]:
            if ln.startswith("data_"):
                pdb_id = ln[5:].strip().upper()
                break
    if not pdb_id:
        pdb_id = fallback_stem.upper()
    if pdb_id.startswith("PDB_0000") and len(pdb_id) == 12:
        pdb_id = pdb_id[8:]

    exptl_rows = _read_cif_category(lines, "_exptl.")
    methods = [
        r["_exptl.method"] for r in exptl_rows if "_exptl.method" in r and r["_exptl.method"] not in ("", ".", "?")
    ]
    method = "; ".join(methods) if methods else "UNKNOWN"

    refine_rows = _read_cif_category(lines, "_refine.")
    refine_res: float | None = None
    for r in refine_rows:
        val = _parse_float_or_none(r.get("_refine.ls_d_res_high"))
        if val is not None and val > 0.0:
            refine_res = val
            break

    em_rows = _read_cif_category(lines, "_em_3d_reconstruction.")
    em_res: float | None = None
    for r in em_rows:
        val = _parse_float_or_none(r.get("_em_3d_reconstruction.resolution"))
        if val is not None and val > 0.0:
            em_res = val
            break

    if "ELECTRON" in method.upper() or "EM" in method.upper().split():
        resolution_A = em_res if em_res is not None else refine_res
    else:
        resolution_A = refine_res if refine_res is not None else em_res

    struct_rows = _read_cif_category(lines, "_struct.")
    title = ""
    for r in struct_rows:
        if "_struct.title" in r and r["_struct.title"] not in ("", ".", "?"):
            title = " ".join(r["_struct.title"].split())
            break

    struct_ref_rows = _read_cif_category(lines, "_struct_ref.")
    struct_ref_seq_rows = _read_cif_category(lines, "_struct_ref_seq.")

    return {
        "pdb_id": pdb_id,
        "method": method,
        "resolution_A": resolution_A,
        "title": title,
        "struct_ref": struct_ref_rows,
        "struct_ref_seq": struct_ref_seq_rows,
    }


def parse_mmcif_header(cif_path: str | Path) -> dict[str, Any]:
    """Deterministically parse mmCIF header metadata: pdb_id, method, resolution_A, title, struct_ref_seq."""
    path = Path(cif_path)
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return _parse_mmcif_header_lines(lines, fallback_stem=path.stem)


def _parse_mmcif_atoms_lines(lines: list[str]) -> list[dict[str, Any]]:
    """Parse mmCIF _atom_site records from pre-read lines (model==1, occupancy+altLoc tie-break, no H/D)."""
    raw_atoms: list[dict[str, Any]] = []
    i = 0
    n = len(lines)

    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_atom_site."):
                col_idx = {c: idx for idx, c in enumerate(cols)}
                need = {
                    "group": col_idx.get("_atom_site.group_PDB"),
                    "element": col_idx.get("_atom_site.type_symbol"),
                    "atom": col_idx.get("_atom_site.label_atom_id", col_idx.get("_atom_site.auth_atom_id")),
                    "comp": col_idx.get("_atom_site.auth_comp_id", col_idx.get("_atom_site.label_comp_id")),
                    "asym": col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id")),
                    "seq": col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id")),
                    "ins": col_idx.get("_atom_site.pdbx_PDB_ins_code"),
                    "alt": col_idx.get("_atom_site.label_alt_id"),
                    "occ": col_idx.get("_atom_site.occupancy"),
                    "model": col_idx.get("_atom_site.pdbx_PDB_model_num"),
                    "x": col_idx.get("_atom_site.Cartn_x"),
                    "y": col_idx.get("_atom_site.Cartn_y"),
                    "z": col_idx.get("_atom_site.Cartn_z"),
                    "b": col_idx.get("_atom_site.B_iso_or_equiv"),
                }
                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln == "loop_" or ln.startswith(("#", "_", "data_")):
                        break
                    parts = _split_cif_line(ln)
                    i += 1
                    if len(parts) < len(cols):
                        continue
                    model = parts[need["model"]] if need["model"] is not None else "1"
                    if model not in ("1", ".", "?"):
                        continue
                    alt = _strip_cif_quotes(parts[need["alt"]]) if need["alt"] is not None else "."
                    if need["x"] is None or need["y"] is None or need["z"] is None or need["seq"] is None:
                        continue
                    try:
                        x = float(parts[need["x"]])
                        y = float(parts[need["y"]])
                        z = float(parts[need["z"]])
                    except (TypeError, ValueError):
                        continue
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        continue
                    seq_int = _parse_int_or_none(parts[need["seq"]])
                    if seq_int is None:
                        continue
                    atom_name = _strip_cif_quotes(parts[need["atom"]]) if need["atom"] is not None else ""
                    elem = (
                        _strip_cif_quotes(parts[need["element"]]).upper()
                        if need["element"] is not None
                        else atom_name[:1].upper()
                    )
                    if elem in ("H", "D"):
                        continue
                    occ = _parse_float_or_none(parts[need["occ"]]) if need["occ"] is not None else 1.0
                    occ_val = 1.0 if occ is None else occ
                    b_val = _parse_float_or_none(parts[need["b"]]) if need["b"] is not None else None
                    if b_val is not None and b_val < 0.0:
                        b_val = None
                    ins_raw = _strip_cif_quotes(parts[need["ins"]]) if need["ins"] is not None else ""
                    ins_code = "" if ins_raw in ("", ".", "?") else ins_raw
                    group_pdb = _strip_cif_quotes(parts[need["group"]]).upper() if need["group"] is not None else "ATOM"
                    comp = _strip_cif_quotes(parts[need["comp"]]).upper() if need["comp"] is not None else ""
                    asym = _strip_cif_quotes(parts[need["asym"]]) if need["asym"] is not None else ""
                    raw_atoms.append(
                        {
                            "group": group_pdb,
                            "atom": atom_name,
                            "element": elem,
                            "comp": comp,
                            "asym": asym,
                            "seq": seq_int,
                            "ins_code": ins_code,
                            "alt": alt,
                            "occupancy": occ_val,
                            "xyz": (x, y, z),
                            "b_factor": b_val,
                        }
                    )
                break
        i += 1

    # Deduplicate same (group, asym, seq, ins_code, atom) by highest occupancy,
    # tie-breaking by '.'/'?' first, then 'A', then alphabetical altLoc.
    deduped: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    for atom in raw_atoms:
        dkey = (atom["group"], atom["asym"], atom["seq"], atom["ins_code"], atom["atom"])
        prev = deduped.get(dkey)
        if prev is None:
            deduped[dkey] = atom
        else:
            prev_rank = (-prev["occupancy"], 0 if prev["alt"] in (".", "?", "") else 1, prev["alt"])
            curr_rank = (-atom["occupancy"], 0 if atom["alt"] in (".", "?", "") else 1, atom["alt"])
            if curr_rank < prev_rank:
                deduped[dkey] = atom

    return list(deduped.values())


def parse_mmcif_atoms(cif_path: str | Path) -> list[dict[str, Any]]:
    """Deterministic mmCIF _atom_site parser: model==1, all altLocs parsed then highest-occupancy tie-break, no H/D."""
    lines = Path(cif_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    return _parse_mmcif_atoms_lines(lines)


def _fibonacci_sphere_points(n_points: int = 300) -> np.ndarray:
    """Deterministic unit-sphere golden spiral points."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_points))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)


def _local_so3_frame(rel_vectors: np.ndarray) -> np.ndarray:
    """Construct a permutation-invariant, SO(3)-equivariant right-handed 3x3 basis for one atom."""
    norms = np.linalg.norm(rel_vectors, axis=1)
    valid = norms > 1e-12
    if not np.any(valid):
        return np.eye(3, dtype=np.float64)
    u = rel_vectors[valid]
    d = norms[valid]
    unit_u = u / d[:, None]

    # Permutation-invariant, SO(3)-equivariant radial-moment direction vectors
    cands = (
        np.sum(unit_u, axis=0),
        np.sum(u, axis=0),
        np.sum(u * d[:, None], axis=0),
        np.sum(unit_u / d[:, None], axis=0),
    )
    e1: np.ndarray | None = None
    for v in cands:
        nv = float(np.linalg.norm(v))
        if nv > 1e-7:
            e1 = v / nv
            break
    if e1 is None:
        cov = u.T @ u
        evals, evecs = np.linalg.eigh(cov)
        if float(evals[-1]) > 1e-12:
            e1 = evecs[:, -1]
        else:
            return np.eye(3, dtype=np.float64)

    e2: np.ndarray | None = None
    for v in cands:
        v_perp = v - float(np.dot(v, e1)) * e1
        nv = float(np.linalg.norm(v_perp))
        if nv > 1e-7:
            e2 = v_perp / nv
            break
    if e2 is None:
        for idx_k in np.argsort(d):
            v_perp = unit_u[idx_k] - float(np.dot(unit_u[idx_k], e1)) * e1
            nv = float(np.linalg.norm(v_perp))
            if nv > 1e-7:
                e2 = v_perp / nv
                break
    if e2 is None:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(ref, e1))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        v_perp = ref - float(np.dot(ref, e1)) * e1
        e2 = v_perp / float(np.linalg.norm(v_perp))

    e3 = np.cross(e1, e2)
    n3 = float(np.linalg.norm(e3))
    if n3 <= 1e-12:
        return np.eye(3, dtype=np.float64)
    e3 = e3 / n3
    return np.column_stack((e1, e2, e3))


def compute_rsasa(
    comps: list[str],
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]],
    n_points: int = 300,
    probe_radius: float = 1.4,
) -> np.ndarray:
    """Vectorized SO(3)-invariant Shrake-Rupley relative SASA (Tien et al. 2013 MaxASA).

    Orients the Fibonacci unit sphere in each atom's local neighbor-derived SO(3)-equivariant
    frame so rigid-body 3D rotations of input structures produce zero quadrature drift.
    """
    n_res = len(comps)
    if n_res == 0:
        return np.zeros(0, dtype=np.float64)

    coords_list: list[np.ndarray] = []
    radii_list: list[float] = []
    res_idx_list: list[int] = []

    for r_idx, atoms in enumerate(heavy_atoms_by_idx):
        for _, elem, xyz in atoms:
            coords_list.append(xyz)
            radii_list.append(BONDI_VDW_RADII.get(elem.upper(), 1.70) + probe_radius)
            res_idx_list.append(r_idx)

    if not coords_list:
        return np.zeros(n_res, dtype=np.float64)

    coords = np.asarray(coords_list, dtype=np.float64)
    radii = np.asarray(radii_list, dtype=np.float64)
    res_idx = np.asarray(res_idx_list, dtype=np.int64)
    sphere_pts = _fibonacci_sphere_points(n_points)

    tree = cKDTree(coords)
    max_r = float(np.max(radii))
    neighbors = tree.query_ball_tree(tree, r=2.0 * max_r)

    atom_asa = np.zeros(coords.shape[0], dtype=np.float64)
    four_pi_over_n = 4.0 * math.pi / float(n_points)

    for i in range(coords.shape[0]):
        ri = radii[i]
        nbr_list = [j for j in neighbors[i] if j != i]
        if not nbr_list:
            atom_asa[i] = 4.0 * math.pi * (ri * ri)
            continue
        nbr_arr = np.asarray(nbr_list, dtype=np.int64)
        diff_centers = coords[nbr_arr] - coords[i]
        center_dist2 = np.sum(diff_centers * diff_centers, axis=1)
        r_sum = ri + radii[nbr_arr]
        close_mask = center_dist2 < (r_sum * r_sum)
        if not np.any(close_mask):
            atom_asa[i] = 4.0 * math.pi * (ri * ri)
            continue
        close_nbrs = nbr_arr[close_mask]
        nbr_coords = coords[close_nbrs]
        nbr_r2 = radii[close_nbrs] ** 2

        local_frame = _local_so3_frame(diff_centers[close_mask])
        test_pts = coords[i] + ri * (sphere_pts @ local_frame.T)  # (n_points, 3)
        deltas = test_pts[:, None, :] - nbr_coords[None, :, :]
        sq_dists = np.sum(deltas * deltas, axis=2)
        n_exposed = int(np.sum(np.all(sq_dists >= nbr_r2[None, :], axis=1)))
        atom_asa[i] = four_pi_over_n * (ri * ri) * n_exposed

    res_asa = np.zeros(n_res, dtype=np.float64)
    np.add.at(res_asa, res_idx, atom_asa)

    rsasa = np.zeros(n_res, dtype=np.float64)
    for idx, comp in enumerate(comps):
        max_asa = TIEN_MAX_ASA.get(comp, 200.0)
        rsasa[idx] = float(np.clip(res_asa[idx] / max_asa, 0.0, 1.0))
    return rsasa


def align_sequences_nw(
    seq_a: str,
    seq_b: str,
    match_score: int = 1,
    mismatch_score: int = -1,
    gap_open: int = -10,
    gap_extend: int = -1,
) -> tuple[list[tuple[int, int]], int]:
    """Exact global Needleman-Wunsch alignment with Gotoh affine gap penalties.

    Vectorized row-wise in NumPy using the cumulative-max identity for horizontal gaps.

    Returns:
        aligned_pairs: list of ``(i, j)`` 0-based index pairs aligned to each other.
        n_exact_matches: number of aligned positions where ``seq_a[i] == seq_b[j]``.
    """
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return [], 0

    neg_inf = -1_000_000_000
    a_arr = np.frombuffer(seq_a.encode("ascii", errors="replace"), dtype=np.uint8)
    b_arr = np.frombuffer(seq_b.encode("ascii", errors="replace"), dtype=np.uint8)

    M = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)
    Ix = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)
    Iy = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)

    j_idx = np.arange(n + 1, dtype=np.int32)
    ge_offset = gap_extend * j_idx

    M[0, 0] = 0
    Iy[0, 1:] = gap_open + gap_extend * j_idx[1:]
    Ix[1:, 0] = gap_open + gap_extend * np.arange(1, m + 1, dtype=np.int32)

    for i in range(1, m + 1):
        Ix[i] = np.maximum(
            np.maximum(M[i - 1], Iy[i - 1]) + gap_open + gap_extend,
            Ix[i - 1] + gap_extend,
        )

        sub = np.where(b_arr == a_arr[i - 1], match_score, mismatch_score).astype(np.int32)
        best_prev = np.maximum(np.maximum(M[i - 1, :-1], Ix[i - 1, :-1]), Iy[i - 1, :-1])
        M[i, 1:] = best_prev + sub

        enter = np.full(n + 1, neg_inf, dtype=np.int32)
        enter[1:] = np.maximum(M[i, :-1], Ix[i, :-1]) + gap_open + gap_extend
        Iy[i] = np.maximum.accumulate(enter - ge_offset) + ge_offset

    i, j = m, n
    end_scores = (int(M[m, n]), int(Ix[m, n]), int(Iy[m, n]))
    state = int(np.argmax(end_scores))

    pairs: list[tuple[int, int]] = []
    n_matches = 0
    while i > 0 or j > 0:
        if state == 0:
            sc = match_score if seq_a[i - 1] == seq_b[j - 1] else mismatch_score
            target = int(M[i, j]) - sc
            pairs.append((i - 1, j - 1))
            if seq_a[i - 1] == seq_b[j - 1]:
                n_matches += 1
            if int(M[i - 1, j - 1]) == target:
                state = 0
            elif int(Ix[i - 1, j - 1]) == target:
                state = 1
            else:
                state = 2
            i -= 1
            j -= 1
        elif state == 1:
            if int(Ix[i, j]) == int(M[i - 1, j]) + gap_open + gap_extend:
                state = 0
            elif int(Ix[i, j]) == int(Iy[i - 1, j]) + gap_open + gap_extend:
                state = 2
            else:
                state = 1
            i -= 1
        else:
            if int(Iy[i, j]) == int(M[i, j - 1]) + gap_open + gap_extend:
                state = 0
            elif int(Iy[i, j]) == int(Ix[i, j - 1]) + gap_open + gap_extend:
                state = 1
            else:
                state = 2
            j -= 1

    pairs.reverse()
    return pairs, n_matches


def _needleman_wunsch_map(obs_seq: str, canon_seq: str) -> dict[int, int]:
    """Global Needleman-Wunsch alignment mapping 0-based obs_seq index -> 1-based canon_seq position."""
    pairs, _ = align_sequences_nw(
        obs_seq,
        canon_seq,
        match_score=2,
        mismatch_score=-1,
        gap_open=0,
        gap_extend=-2,
    )
    return {i: j + 1 for i, j in pairs}


def align_to_canonical_sequence(
    cif_path: str | Path,
    residues: list[ResidueInfo],
    canonical_sequences: dict[str, str] | None = None,
    header: dict[str, Any] | None = None,
) -> dict[str, tuple[str | None, int | None]]:
    """Map canonical residue keys to (uniprot_id, canonical_seq_id) via _struct_ref_seq with NW fallback."""
    hdr = header if header is not None else parse_mmcif_header(cif_path)
    ref_seq_rows: list[dict[str, str]] = hdr.get("struct_ref_seq", [])
    ref_rows: list[dict[str, str]] = hdr.get("struct_ref", [])

    ref_by_id: dict[str, dict[str, str]] = {}
    for r in ref_rows:
        rid = r.get("_struct_ref.id", "")
        if rid:
            ref_by_id[rid] = r

    # Group _struct_ref_seq segments by chain
    segments_by_chain: dict[str, list[dict[str, Any]]] = {}
    for r in ref_seq_rows:
        chain = r.get("_struct_ref_seq.pdbx_strand_id", "")
        if not chain:
            continue
        acc = r.get("_struct_ref_seq.pdbx_db_accession", "")
        ref_id = r.get("_struct_ref_seq.ref_id", "")
        ref_entry = ref_by_id.get(ref_id, {})
        db_name = ref_entry.get("_struct_ref.db_name", "").upper()
        if not acc or acc in (".", "?"):
            acc = ref_entry.get("_struct_ref.pdbx_db_accession", "")
        uniprot_id = (
            acc
            if (acc and acc not in (".", "?") and (db_name in ("", "UNP", "SWS", "TREMBL") or len(acc) >= 6))
            else None
        )
        auth_beg = _parse_int_or_none(r.get("_struct_ref_seq.pdbx_auth_seq_align_beg"))
        auth_end = _parse_int_or_none(r.get("_struct_ref_seq.pdbx_auth_seq_align_end"))
        db_beg = _parse_int_or_none(r.get("_struct_ref_seq.db_align_beg"))
        db_end = _parse_int_or_none(r.get("_struct_ref_seq.db_align_end"))
        ref_seq_str = "".join(ref_entry.get("_struct_ref.pdbx_seq_one_letter_code", "").split())
        segments_by_chain.setdefault(chain, []).append(
            {
                "uniprot_id": uniprot_id,
                "auth_beg": auth_beg,
                "auth_end": auth_end,
                "db_beg": db_beg,
                "db_end": db_end,
                "ref_seq": ref_seq_str,
            }
        )

    result: dict[str, tuple[str | None, int | None]] = {}
    by_chain: dict[str, list[ResidueInfo]] = {}
    for res in residues:
        by_chain.setdefault(res.chain, []).append(res)

    for chain, chain_res in by_chain.items():
        segs = segments_by_chain.get(chain, [])
        mapped_any = False
        for res in chain_res:
            found: tuple[str | None, int | None] | None = None
            for seg in segs:
                ab, ae, db, de = seg["auth_beg"], seg["auth_end"], seg["db_beg"], seg["db_end"]
                if (
                    ab is not None
                    and ae is not None
                    and db is not None
                    and de is not None
                    and ab <= res.auth_seq_id <= ae
                    and (ae - ab) == (de - db)
                ):
                    found = (seg["uniprot_id"], db + (res.auth_seq_id - ab))
                    break
            if found is not None:
                result[res.key] = found
                mapped_any = True

        # Needleman-Wunsch fallback for unmapped residues in this chain
        unmapped = [r for r in chain_res if r.key not in result]
        if unmapped:
            canon_seq: str | None = None
            uniprot_for_chain: str | None = None
            if canonical_sequences and chain in canonical_sequences:
                canon_seq = canonical_sequences[chain]
            elif segs:
                uniprot_for_chain = segs[0].get("uniprot_id")
                if canonical_sequences and uniprot_for_chain and uniprot_for_chain in canonical_sequences:
                    canon_seq = canonical_sequences[uniprot_for_chain]
                elif segs[0].get("ref_seq"):
                    canon_seq = segs[0]["ref_seq"]
                    db_offset = (segs[0]["db_beg"] or 1) - 1
                    obs = "".join(AA3_TO_1.get(r.comp, "X") for r in chain_res)
                    nw_map = _needleman_wunsch_map(obs, canon_seq)
                    for idx, r in enumerate(chain_res):
                        if r.key not in result and idx in nw_map:
                            result[r.key] = (uniprot_for_chain, nw_map[idx] + db_offset)
                    canon_seq = None

            if canon_seq:
                obs = "".join(AA3_TO_1.get(r.comp, "X") for r in chain_res)
                nw_map = _needleman_wunsch_map(obs, canon_seq)
                for idx, r in enumerate(chain_res):
                    if r.key not in result and idx in nw_map:
                        result[r.key] = (uniprot_for_chain, nw_map[idx])
            elif not mapped_any:
                for r in chain_res:
                    result.setdefault(r.key, (segs[0]["uniprot_id"] if segs else None, None))
            else:
                for r in unmapped:
                    result.setdefault(r.key, (segs[0]["uniprot_id"] if segs else None, None))

    return result


def load_alphafold_plddt(
    uniprot_id: str,
    alphafold_dir: str | Path = "data/structures/alphafold",
) -> dict[int, float]:
    """Load per-residue AlphaFold pLDDT scores from ``AF-<uniprot>-F1-model_v*.cif``."""
    af_dir = Path(alphafold_dir)
    candidates = sorted(
        af_dir.glob(f"AF-{uniprot_id}-F1-model_v*.cif"),
        key=lambda p: (
            int(m.group(1)) if (m := re.search(r"model_v(\d+)\.cif$", p.name)) is not None else -1,
            p.name,
        ),
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"AlphaFold model CIF not found matching AF-{uniprot_id}-F1-model_v*.cif in {af_dir}")
    cif_path = candidates[0]
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    plddt: dict[int, float] = {}
    qa_rows = _read_cif_category(lines, "_ma_qa_metric_local.")
    for r in qa_rows:
        seq_id = _parse_int_or_none(r.get("_ma_qa_metric_local.label_seq_id"))
        val = _parse_float_or_none(r.get("_ma_qa_metric_local.metric_value"))
        if seq_id is not None and val is not None:
            plddt[seq_id] = val

    if not plddt:
        atoms = _parse_mmcif_atoms_lines(lines)
        for a in atoms:
            if a["group"] == "ATOM" and a["atom"] == "CA" and a["b_factor"] is not None:
                plddt[a["seq"]] = float(a["b_factor"])

    return dict(sorted(plddt.items()))


def extract_partner_contacts(
    cif_path: str | Path,
    protein_chains: list[str],
    partner_chains: list[str] | None = None,
    ligand_comps: list[str] | None = None,
    cutoff: float = 4.5,
) -> dict[str, Any]:
    """Extract sorted canonical protein residue keys within <= cutoff A heavy-atom distance of partner."""
    atoms = parse_mmcif_atoms(cif_path)
    prot_chain_set = set(protein_chains)
    prot_chain_order = {c: idx for idx, c in enumerate(protein_chains)}
    partner_chain_set = set(partner_chains) if partner_chains is not None else None
    ligand_comp_set = {c.upper() for c in ligand_comps} if ligand_comps is not None else None

    prot_grouped: dict[tuple[str, int, str], list[np.ndarray]] = {}
    prot_has_ca: set[tuple[str, int, str]] = set()
    partner_instances: dict[tuple[str, int, str, str], list[np.ndarray]] = {}

    for a in atoms:
        ch = a["asym"]
        comp = a["comp"]
        rkey = (ch, a["seq"], a["ins_code"])
        xyz = np.asarray(a["xyz"], dtype=np.float64)

        is_prot_aa = (a["group"] == "ATOM" and comp in STANDARD_AA) or (comp in MODIFIED_AA_MAP)
        if ch in prot_chain_set and is_prot_aa:
            prot_grouped.setdefault(rkey, []).append(xyz)
            if a["atom"] == "CA":
                prot_has_ca.add(rkey)
            continue

        # Partner selection
        if comp == "HOH":
            continue
        if partner_chain_set is not None:
            if ch not in partner_chain_set:
                continue
            if ligand_comp_set is not None and comp not in ligand_comp_set:
                continue
            partner_instances.setdefault((ch, a["seq"], a["ins_code"], comp), []).append(xyz)
        elif ligand_comp_set is not None:
            if comp in ligand_comp_set:
                partner_instances.setdefault((ch, a["seq"], a["ins_code"], comp), []).append(xyz)

    prot_residues = {k: np.asarray(v, dtype=np.float64) for k, v in prot_grouped.items() if k in prot_has_ca}
    if not prot_residues or not partner_instances:
        return {
            "residue_keys": [],
            "partner_coords": np.empty((0, 3), dtype=np.float64),
            "partner_centroid": None,
            "n_partner_atoms": 0,
            "min_distances": {},
        }

    # Build combined protein heavy-atom tree to identify partner instances contacting protein_chains
    all_prot_pts = np.vstack(list(prot_residues.values()))
    prot_tree = cKDTree(all_prot_pts)

    selected_partner_pts: list[np.ndarray] = []
    if partner_chain_set is not None:
        for pts in partner_instances.values():
            selected_partner_pts.append(np.asarray(pts, dtype=np.float64))
    else:
        # Select ligand instance(s) within cutoff of protein_chains; if none, pick closest instance
        contacting: list[np.ndarray] = []
        best_dist = float("inf")
        best_pts: np.ndarray | None = None
        for pts in partner_instances.values():
            arr = np.asarray(pts, dtype=np.float64)
            dists, _ = prot_tree.query(arr, k=1)
            dmin = float(np.min(dists))
            if dmin <= cutoff:
                contacting.append(arr)
            if dmin < best_dist:
                best_dist = dmin
                best_pts = arr
        if contacting:
            selected_partner_pts = contacting
        elif best_pts is not None:
            selected_partner_pts = [best_pts]

    partner_coords = np.vstack(selected_partner_pts) if selected_partner_pts else np.empty((0, 3), dtype=np.float64)
    if partner_coords.shape[0] == 0:
        return {
            "residue_keys": [],
            "partner_coords": partner_coords,
            "partner_centroid": None,
            "n_partner_atoms": 0,
            "min_distances": {},
        }

    partner_tree = cKDTree(partner_coords)
    contact_records: list[tuple[tuple[int, str, int, str], str, float]] = []
    for (ch, seq, ins), pts in prot_residues.items():
        dists, _ = partner_tree.query(pts, k=1)
        dmin = float(np.min(dists))
        if dmin <= cutoff:
            key = format_residue_key(ch, seq, ins)
            sort_k = (prot_chain_order.get(ch, 999), ch, seq, ins)
            contact_records.append((sort_k, key, round(dmin, 4)))

    contact_records.sort(key=lambda item: item[0])
    centroid_arr = np.mean(partner_coords, axis=0)
    return {
        "residue_keys": [item[1] for item in contact_records],
        "partner_coords": partner_coords,
        "partner_centroid": (float(centroid_arr[0]), float(centroid_arr[1]), float(centroid_arr[2])),
        "n_partner_atoms": int(partner_coords.shape[0]),
        "min_distances": {item[1]: item[2] for item in contact_records},
    }


def classify_resolution_tier(
    resolution_A: float | None,
    title: str,
    sidechain_heavy_fraction: float,
) -> ResolutionTier:
    """Classify structure into Resolution Tier R1, R2, or R3 (Protocol v3.5).

    Homology models, Cα-only / incomplete side-chain structures (``sc_frac < 0.50``),
    and low-resolution structures (``> 5.0 Å``) are classified as Tier R3.
    When ``resolution_A is None`` (e.g., headerless biological assembly ``_asm1.cif``
    without fallback resolution) yet full side-chain heavy atoms are present
    (``sc_frac >= 0.50``) and the title is not a homology model, classify
    conservatively as Tier R2 rather than dropping to Cα-only Tier R3.
    """
    if "HOMOLOGY" in title.upper() or sidechain_heavy_fraction < 0.5:
        return ResolutionTier.R3
    if resolution_A is None:
        return ResolutionTier.R2
    if resolution_A > 5.0:
        return ResolutionTier.R3
    if resolution_A > 3.5:
        return ResolutionTier.R2
    return ResolutionTier.R1


def evaluate_b_factor_validity(
    resolution_tier: ResolutionTier,
    method: str,
    resolution_A: float | None,
    ca_b_values: list[float | None],
) -> tuple[bool, str, np.ndarray]:
    """Enforce Physical B-Factor Validity Contract. Returns (valid, reason, z_b_array)."""
    n = len(ca_b_values)
    zeros = np.zeros(n, dtype=np.float64)
    if n == 0:
        return False, "No residues", zeros
    if resolution_tier == ResolutionTier.R3:
        return False, "Tier R3 hard ban on PDB B-factors (low-res/homology)", zeros
    if resolution_tier == ResolutionTier.R2:
        return False, "Tier R2 hard ban on PDB B-factors (3.5 < res <= 5.0 A)", zeros
    if "X-RAY" not in method.upper():
        return False, f"Non-X-ray method ({method}): hard ban on B-factors", zeros
    if resolution_A is None or resolution_A > 3.5:
        return False, f"Resolution {resolution_A} > 3.5 A: B-factors disallowed", zeros

    valid_vals = np.asarray([b for b in ca_b_values if b is not None and math.isfinite(b)], dtype=np.float64)
    if valid_vals.size < max(2, int(0.8 * n)):
        return False, "Insufficient finite C-alpha B-factors", zeros

    mean_b = float(np.mean(valid_vals))
    std_b = float(np.std(valid_vals))
    if mean_b < 5.0:
        return False, f"Unphysical B-factor mean ({mean_b:.2f} < 5.0 A^2)", zeros
    if std_b <= 1.0:
        return False, f"Unphysical B-factor std ({std_b:.2f} <= 1.0 A^2)", zeros

    z_b = np.zeros(n, dtype=np.float64)
    for idx, b in enumerate(ca_b_values):
        if b is not None and math.isfinite(b):
            z_b[idx] = (b - mean_b) / std_b
    return True, f"Valid X-ray B-factors (mean={mean_b:.2f}, std={std_b:.2f})", z_b


def load_and_clean_structure_with_atoms(
    cif_path: str | Path,
    chains: list[str] | None = None,
    min_seq: int | None = None,
    max_seq: int | None = None,
    seq_ranges: dict[str, tuple[int, int]] | None = None,
    canonical_sequences: dict[str, str] | None = None,
    *,
    fallback_resolution_A: float | None = None,
    fallback_method: str | None = None,
) -> tuple[CleanedStructure, list[dict[str, Any]]]:
    """Load, strip, annotate, and guard an mmCIF structure in a single file read, returning ``(structure, raw_atoms)``."""
    path = Path(cif_path)
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header = _parse_mmcif_header_lines(lines, fallback_stem=path.stem)
    atoms = _parse_mmcif_atoms_lines(lines)

    chain_set = set(chains) if chains is not None else None
    grouped: dict[tuple[str, int, str], dict[str, Any]] = {}
    stripped_instances: set[tuple[str, int, str, str]] = set()

    for a in atoms:
        ch = a["asym"]
        seq = a["seq"]
        ins = a["ins_code"]
        comp = a["comp"]
        group = a["group"]

        mapped_comp: str | None = None
        if group == "ATOM" and comp in STANDARD_AA:
            mapped_comp = comp
        elif comp in MODIFIED_AA_MAP:
            mapped_comp = MODIFIED_AA_MAP[comp]

        # Check if stripped HETATM / nucleic acid / non-standard residue
        if mapped_comp is None:
            if group == "HETATM" or comp in NUCLEIC_ACID_COMPS:
                stripped_instances.add((ch, seq, ins, comp))
            continue

        if chain_set is not None and ch not in chain_set:
            continue
        if seq_ranges is not None and ch in seq_ranges:
            lo, hi = seq_ranges[ch]
            if seq < lo or seq > hi:
                continue
        if min_seq is not None and seq < min_seq:
            continue
        if max_seq is not None and seq > max_seq:
            continue

        rkey = (ch, seq, ins)
        entry = grouped.get(rkey)
        if entry is None:
            entry = {
                "comp": mapped_comp,
                "ca_xyz": None,
                "ca_b": None,
                "sc_pts": [],
                "heavy_atoms": [],
            }
            grouped[rkey] = entry

        xyz = np.asarray(a["xyz"], dtype=np.float64)
        if comp == "MSE" and a["atom"] == "SE":
            atom_name = "SD"
        elif comp == "SEC" and a["atom"] == "SE":
            atom_name = "SG"
        else:
            atom_name = a["atom"]
        elem = "S" if (comp in ("MSE", "SEC") and a["element"] == "SE") else a["element"]
        entry["heavy_atoms"].append((atom_name, elem, xyz))
        if a["atom"] == "CA":
            entry["ca_xyz"] = xyz
            entry["ca_b"] = a["b_factor"]
        elif a["atom"] not in BACKBONE_ATOMS:
            entry["sc_pts"].append(xyz)
            if atom_name == "CB":
                entry["cb_xyz"] = xyz

    # Filter to residues with CA present
    valid_grouped = {k: v for k, v in grouped.items() if v["ca_xyz"] is not None}

    if chains is not None:
        selected_chains = [c for c in chains if any(k[0] == c for k in valid_grouped)]
    else:
        selected_chains = sorted({k[0] for k in valid_grouped})

    chain_order = {c: idx for idx, c in enumerate(selected_chains)}
    ordered_items = sorted(
        valid_grouped.items(),
        key=lambda kv: (chain_order.get(kv[0][0], 999), kv[0][0], kv[0][1], kv[0][2]),
    )

    # Side-chain heavy-atom completeness check (non-GLY residues)
    non_gly_total = 0
    non_gly_with_sc = 0
    for _, entry in ordered_items:
        if entry["comp"] != "GLY":
            non_gly_total += 1
            if entry["sc_pts"]:
                non_gly_with_sc += 1
    sc_frac = (non_gly_with_sc / non_gly_total) if non_gly_total > 0 else 1.0

    eff_res = header["resolution_A"] if header["resolution_A"] is not None else fallback_resolution_A
    eff_method = header["method"] if header["method"] != "UNKNOWN" else (fallback_method or "UNKNOWN")

    resolution_tier = classify_resolution_tier(eff_res, header["title"], sc_frac)

    ca_b_list = [entry["ca_b"] for _, entry in ordered_items]
    b_valid, b_reason, z_b_array = evaluate_b_factor_validity(
        resolution_tier=resolution_tier,
        method=eff_method,
        resolution_A=eff_res,
        ca_b_values=ca_b_list,
    )

    n_res = len(ordered_items)
    ca_coords = (
        np.asarray([entry["ca_xyz"] for _, entry in ordered_items], dtype=np.float64)
        if n_res > 0
        else np.empty((0, 3), dtype=np.float64)
    )

    cb_list: list[np.ndarray] = []
    for _, entry in ordered_items:
        if resolution_tier == ResolutionTier.R2 and entry.get("cb_xyz") is not None and entry["comp"] != "GLY":
            cb_list.append(entry["cb_xyz"])
        elif entry["sc_pts"]:
            cb_list.append(np.mean(np.asarray(entry["sc_pts"], dtype=np.float64), axis=0))
        else:
            cb_list.append(entry["ca_xyz"])
    cb_coords = np.asarray(cb_list, dtype=np.float64) if n_res > 0 else np.empty((0, 3), dtype=np.float64)

    ca_dmat = (
        np.linalg.norm(ca_coords[:, None, :] - ca_coords[None, :, :], axis=-1)
        if n_res > 0
        else np.zeros((0, 0), dtype=np.float64)
    )
    ca_neighbors_10a_array = (
        np.sum((ca_dmat > 0.0) & (ca_dmat <= 10.0), axis=1).astype(np.int64)
        if n_res > 0
        else np.zeros(0, dtype=np.int64)
    )

    comps = [entry["comp"] for _, entry in ordered_items]
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = [entry["heavy_atoms"] for _, entry in ordered_items]
    # Heavy-atom rSASA is physically undefined on Tier R3 (C-alpha-only / low-res EM);
    # zeroing rsasa_array prevents C-alpha-sphere rSASA hallucination and forces
    # burial-safe C-alpha neighbor masking in projection.
    if resolution_tier == ResolutionTier.R3:
        rsasa_array = np.zeros(n_res, dtype=np.float64)
    else:
        rsasa_array = compute_rsasa(comps, heavy_atoms_by_idx)

    # Build preliminary ResidueInfo list and attach canonical SIFTS/NW mapping
    prelim_residues: list[ResidueInfo] = []
    key_to_idx: dict[str, int] = {}
    for idx, ((ch, seq, ins), entry) in enumerate(ordered_items):
        key = format_residue_key(ch, seq, ins)
        key_to_idx[key] = idx
        ca_pt = ca_coords[idx]
        cb_pt = cb_coords[idx]
        prelim_residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq,
                ins_code=ins,
                comp=entry["comp"],
                ca_xyz=(float(ca_pt[0]), float(ca_pt[1]), float(ca_pt[2])),
                cb_or_centroid_xyz=(float(cb_pt[0]), float(cb_pt[1]), float(cb_pt[2])),
                ca_b=entry["ca_b"],
                z_b=float(z_b_array[idx]),
                rsasa=float(rsasa_array[idx]),
                ca_neighbors_10a=int(ca_neighbors_10a_array[idx]),
            )
        )

    canon_map = align_to_canonical_sequence(
        cif_path=path,
        residues=prelim_residues,
        canonical_sequences=canonical_sequences,
        header=header,
    )
    residues = [
        r.model_copy(
            update={
                "uniprot_id": canon_map.get(r.key, (None, None))[0],
                "canonical_seq_id": canon_map.get(r.key, (None, None))[1],
            }
        )
        for r in prelim_residues
    ]

    het_counter = Counter(comp for _, _, _, comp in stripped_instances)
    stripped_het_counts = dict(sorted(het_counter.items()))

    cleaned = CleanedStructure(
        pdb_id=header["pdb_id"],
        cif_path=str(path),
        chains=selected_chains,
        method=eff_method,
        resolution_A=eff_res,
        title=header["title"],
        resolution_tier=resolution_tier,
        b_factor_valid=b_valid,
        b_factor_reason=b_reason,
        stripped_het_counts=stripped_het_counts,
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=rsasa_array,
        ca_neighbors_10a_array=ca_neighbors_10a_array,
        z_b_array=z_b_array,
        ca_dmat=ca_dmat,
        key_to_idx=key_to_idx,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )
    return cleaned, atoms


def load_and_clean_structure(
    cif_path: str | Path,
    chains: list[str] | None = None,
    min_seq: int | None = None,
    max_seq: int | None = None,
    seq_ranges: dict[str, tuple[int, int]] | None = None,
    canonical_sequences: dict[str, str] | None = None,
    *,
    fallback_resolution_A: float | None = None,
    fallback_method: str | None = None,
) -> CleanedStructure:
    """Load, strip, annotate, and guard an mmCIF structure into a deterministic CleanedStructure."""
    cleaned, _ = load_and_clean_structure_with_atoms(
        cif_path,
        chains=chains,
        min_seq=min_seq,
        max_seq=max_seq,
        seq_ranges=seq_ranges,
        canonical_sequences=canonical_sequences,
        fallback_resolution_A=fallback_resolution_A,
        fallback_method=fallback_method,
    )
    return cleaned


def _build_backbone_mask(
    residues: list[ResidueInfo],
    ca_dmat: np.ndarray | None = None,
    max_ca_dist_A: float = 4.5,
) -> np.ndarray:
    """Boolean (N, N) symmetric covalent backbone adjacency mask with physical Cα-Cα <= 4.5 Å guard."""
    n = len(residues)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n - 1):
        ri = residues[i]
        rj = residues[i + 1]
        if ri.chain == rj.chain and (
            abs(rj.auth_seq_id - ri.auth_seq_id) == 1
            or (rj.auth_seq_id == ri.auth_seq_id and rj.ins_code != ri.ins_code)
        ):
            if ca_dmat is not None:
                ca_dist = float(ca_dmat[i, i + 1])
            else:
                dx = ri.ca_xyz[0] - rj.ca_xyz[0]
                dy = ri.ca_xyz[1] - rj.ca_xyz[1]
                dz = ri.ca_xyz[2] - rj.ca_xyz[2]
                ca_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if ca_dist <= float(max_ca_dist_A):
                mask[i, i + 1] = True
                mask[i + 1, i] = True
    return mask


def _cg_pair_affinity(comp_i: str, comp_j: str) -> float:
    """Softened coarse-grained residue-pair stabilizing energy for Tier R2."""
    if (comp_i in AA_POS_RESIDUES and comp_j in AA_NEG_RESIDUES) or (
        comp_i in AA_NEG_RESIDUES and comp_j in AA_POS_RESIDUES
    ):
        return -2.0
    if comp_i in AA_AROMATIC_RESIDUES and comp_j in AA_AROMATIC_RESIDUES:
        return -1.2
    if (comp_i in AA_AROMATIC_RESIDUES and comp_j in AA_POS_RESIDUES) or (
        comp_j in AA_AROMATIC_RESIDUES and comp_i in AA_POS_RESIDUES
    ):
        return -1.0
    if comp_i in AA_HYDROPHOBIC_RESIDUES and comp_j in AA_HYDROPHOBIC_RESIDUES:
        return -0.9
    if (comp_i in AA_POLAR_RESIDUES or comp_i in AA_POS_RESIDUES or comp_i in AA_NEG_RESIDUES) and (
        comp_j in AA_POLAR_RESIDUES or comp_j in AA_POS_RESIDUES or comp_j in AA_NEG_RESIDUES
    ):
        return -1.1
    return -0.4


def build_structural_graph(
    structure: CleanedStructure,
    beta: float = 0.5,
    ca_cutoff_r1: float = 8.0,
    cb_cutoff_r2: float = 7.5,
    ca_cutoff_r3: float = 10.0,
) -> GraphBundle:
    """Build resolution-tier-guarded structural graph (R1 atomistic, R2 CG-Cbeta, R3 Ca-only)."""
    if isinstance(beta, (bool, np.bool_)) or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be positive and finite (non-bool), got {beta!r}")

    n = len(structure.residues)
    tier = structure.resolution_tier
    backbone_mask = _build_backbone_mask(structure.residues, ca_dmat=structure.ca_dmat)
    noncovalent_mask = np.zeros((n, n), dtype=bool)
    eps_matrix = np.zeros((n, n), dtype=np.float64)
    weight_matrix = np.zeros((n, n), dtype=np.float64)

    if n == 0:
        return GraphBundle(
            resolution_tier=tier,
            n_residues=0,
            beta=beta,
            backbone_mask=backbone_mask,
            noncovalent_mask=noncovalent_mask,
            eps_matrix=eps_matrix,
            weight_matrix=weight_matrix,
            heavy_atom_edge_count=0,
            edge_class_counts={},
        )

    ca_dmat = structure.ca_dmat

    # --- Tier R3: HARD BAN on heavy-atom contacts; Ca distance-exponential graph ---
    # Stabilizing negative energy convention eps < 0 harmonized across R1, R2, and R3 so
    # Hamiltonian solvers consuming eps_matrix never experience a silent sign flip on R3.
    if tier == ResolutionTier.R3:
        d0 = 3.8
        noncovalent_mask = (ca_dmat > 0.0) & (ca_dmat <= ca_cutoff_r3) & (~backbone_mask)
        eps_matrix[noncovalent_mask] = np.clip(-np.exp(-ca_dmat[noncovalent_mask] / d0), -1.0, -0.05)
        eps_matrix[backbone_mask] = -1.5
        np.fill_diagonal(eps_matrix, 0.0)
        active = backbone_mask | noncovalent_mask
        weight_matrix[active] = np.exp(-beta * eps_matrix[active])
        np.fill_diagonal(weight_matrix, 0.0)
        return GraphBundle(
            resolution_tier=tier,
            n_residues=n,
            beta=beta,
            backbone_mask=backbone_mask,
            noncovalent_mask=noncovalent_mask,
            eps_matrix=eps_matrix,
            weight_matrix=weight_matrix,
            heavy_atom_edge_count=0,
            edge_class_counts={
                "backbone": int(np.sum(np.triu(backbone_mask, k=1))),
                "ca_exponential": int(np.sum(np.triu(noncovalent_mask, k=1))),
            },
        )

    # --- Tier R2: Coarse-grained Cbeta/side-chain-centroid chemistry + backbone -1.5 ---
    if tier == ResolutionTier.R2:
        cb_dmat = np.linalg.norm(structure.cb_coords[:, None, :] - structure.cb_coords[None, :, :], axis=-1)
        cand_i, cand_j = np.where(np.triu((cb_dmat > 0.0) & (cb_dmat <= cb_cutoff_r2) & (~backbone_mask), k=1))
        for i_np, j_np in zip(cand_i, cand_j, strict=True):
            i, j = int(i_np), int(j_np)
            base_e = _cg_pair_affinity(structure.residues[i].comp, structure.residues[j].comp)
            decay = math.exp(-0.2 * max(0.0, float(cb_dmat[i, j]) - 4.5))
            e_val = base_e * decay
            eps_matrix[i, j] = e_val
            eps_matrix[j, i] = e_val
            noncovalent_mask[i, j] = True
            noncovalent_mask[j, i] = True

        eps_matrix[backbone_mask] = -1.5
        nonzero = eps_matrix < 0.0
        eps_matrix[nonzero] = np.clip(eps_matrix[nonzero], -8.0, -0.05)
        weight_matrix[nonzero] = np.exp(-beta * eps_matrix[nonzero])
        np.fill_diagonal(weight_matrix, 0.0)
        return GraphBundle(
            resolution_tier=tier,
            n_residues=n,
            beta=beta,
            backbone_mask=backbone_mask,
            noncovalent_mask=noncovalent_mask,
            eps_matrix=eps_matrix,
            weight_matrix=weight_matrix,
            heavy_atom_edge_count=0,
            edge_class_counts={
                "backbone": int(np.sum(np.triu(backbone_mask, k=1))),
                "cg_cbeta": int(np.sum(np.triu(noncovalent_mask, k=1))),
            },
        )

    # --- Tier R1: Full atomistic physicochemical edges ---
    polar_no: list[np.ndarray] = []
    pos_n: list[np.ndarray] = []
    neg_o: list[np.ndarray] = []
    nonpolar_c: list[np.ndarray] = []
    cation_atoms: list[np.ndarray] = []
    ring_centroid: list[np.ndarray | None] = []

    for idx, res in enumerate(structure.residues):
        atoms = structure.heavy_atoms_by_idx[idx]
        comp = res.comp
        p_no = [xyz for _, el, xyz in atoms if el in ("N", "O")]
        p_pos = [xyz for name, _, xyz in atoms if name in POS_CHARGED_ATOMS.get(comp, frozenset())]
        p_neg = [xyz for name, _, xyz in atoms if name in NEG_CHARGED_ATOMS.get(comp, frozenset())]
        p_hyd = [xyz for name, el, xyz in atoms if el == "C" and name in NONPOLAR_CARBONS.get(comp, frozenset())]
        p_cat = [xyz for name, _, xyz in atoms if name in CATION_PI_ATOMS.get(comp, frozenset())]
        ring_names = AROMATIC_RING_ATOMS.get(comp)
        if ring_names:
            r_pts = [xyz for name, _, xyz in atoms if name in ring_names]
            centroid = np.mean(np.asarray(r_pts, dtype=np.float64), axis=0) if len(r_pts) >= 4 else None
        else:
            centroid = None

        polar_no.append(np.asarray(p_no, dtype=np.float64) if p_no else np.empty((0, 3)))
        pos_n.append(np.asarray(p_pos, dtype=np.float64) if p_pos else np.empty((0, 3)))
        neg_o.append(np.asarray(p_neg, dtype=np.float64) if p_neg else np.empty((0, 3)))
        nonpolar_c.append(np.asarray(p_hyd, dtype=np.float64) if p_hyd else np.empty((0, 3)))
        cation_atoms.append(np.asarray(p_cat, dtype=np.float64) if p_cat else np.empty((0, 3)))
        ring_centroid.append(centroid)

    # 1. Baseline Ca connectivity (<= 8.0 A, strictly non-backbone to avoid double-counting)
    geo_i, geo_j = np.where(np.triu((ca_dmat > 0.0) & (ca_dmat <= ca_cutoff_r1) & (~backbone_mask), k=1))
    for i_np, j_np in zip(geo_i, geo_j, strict=True):
        i, j = int(i_np), int(j_np)
        d = float(ca_dmat[i, j])
        e_base = -0.5 * ((3.8 / max(d, 1.0)) ** 2)
        eps_matrix[i, j] += e_base
        eps_matrix[j, i] += e_base

    # 2. Covalent backbone (-1.5, harmonized with Tier R3)
    eps_matrix[backbone_mask] = -1.5

    # 3. Heavy-atom physicochemical interactions
    hbond_edges = 0
    salt_bridge_edges = 0
    hydrophobic_edges = 0
    aromatic_edges = 0
    heavy_atom_edge_count = 0

    cand_i, cand_j = np.where(np.triu((ca_dmat > 0.0) & (ca_dmat <= 20.0) & (~backbone_mask), k=1))
    for i_np, j_np in zip(cand_i, cand_j):
        i, j = int(i_np), int(j_np)

        hb_cnt = 0
        if polar_no[i].shape[0] > 0 and polar_no[j].shape[0] > 0:
            d = np.linalg.norm(polar_no[i][:, None, :] - polar_no[j][None, :, :], axis=-1)
            hb_cnt = int(np.sum(d <= 3.5))

        sb_cnt = 0
        if pos_n[i].shape[0] > 0 and neg_o[j].shape[0] > 0:
            d = np.linalg.norm(pos_n[i][:, None, :] - neg_o[j][None, :, :], axis=-1)
            sb_cnt += int(np.sum(d <= 4.0))
        if neg_o[i].shape[0] > 0 and pos_n[j].shape[0] > 0:
            d = np.linalg.norm(neg_o[i][:, None, :] - pos_n[j][None, :, :], axis=-1)
            sb_cnt += int(np.sum(d <= 4.0))

        hyd_cnt = 0
        if nonpolar_c[i].shape[0] > 0 and nonpolar_c[j].shape[0] > 0:
            d = np.linalg.norm(nonpolar_c[i][:, None, :] - nonpolar_c[j][None, :, :], axis=-1)
            hyd_cnt = int(np.sum(d <= 4.5))

        aro_cnt = 0
        if (
            ring_centroid[i] is not None
            and ring_centroid[j] is not None
            and float(np.linalg.norm(ring_centroid[i] - ring_centroid[j])) <= 5.5
        ):
            aro_cnt += 1
        if ring_centroid[i] is not None and cation_atoms[j].shape[0] > 0:
            d = np.linalg.norm(cation_atoms[j] - ring_centroid[i][None, :], axis=-1)
            if float(np.min(d)) <= 5.5:
                aro_cnt += 1
        if ring_centroid[j] is not None and cation_atoms[i].shape[0] > 0:
            d = np.linalg.norm(cation_atoms[i] - ring_centroid[j][None, :], axis=-1)
            if float(np.min(d)) <= 5.5:
                aro_cnt += 1

        if hb_cnt or sb_cnt or hyd_cnt or aro_cnt:
            heavy_atom_edge_count += 1
            e_chem = 0.0
            if sb_cnt > 0:
                salt_bridge_edges += 1
                e_chem += -2.5
            if hb_cnt > 0:
                hbond_edges += 1
                e_chem += -1.5 * min(hb_cnt, 2)
            if aro_cnt > 0:
                aromatic_edges += 1
                e_chem += -1.2 * min(aro_cnt, 2)
            if hyd_cnt > 0:
                hydrophobic_edges += 1
                e_chem += -0.35 * min(hyd_cnt, 4)
            eps_matrix[i, j] += e_chem
            eps_matrix[j, i] += e_chem

    nonzero = eps_matrix < 0.0
    eps_matrix[nonzero] = np.clip(eps_matrix[nonzero], -8.0, -0.05)
    noncovalent_mask = nonzero & (~backbone_mask)
    weight_matrix[nonzero] = np.exp(-beta * eps_matrix[nonzero])
    np.fill_diagonal(weight_matrix, 0.0)

    return GraphBundle(
        resolution_tier=tier,
        n_residues=n,
        beta=beta,
        backbone_mask=backbone_mask,
        noncovalent_mask=noncovalent_mask,
        eps_matrix=eps_matrix,
        weight_matrix=weight_matrix,
        heavy_atom_edge_count=heavy_atom_edge_count,
        edge_class_counts={
            "backbone": int(np.sum(np.triu(backbone_mask, k=1))),
            "hbond": hbond_edges,
            "salt_bridge": salt_bridge_edges,
            "hydrophobic": hydrophobic_edges,
            "aromatic": aromatic_edges,
            "total_noncovalent": int(np.sum(np.triu(noncovalent_mask, k=1))),
        },
    )


METAL_ION_COMPS: frozenset[str] = frozenset(
    {
        "MG",
        "ZN",
        "CA",
        "MN",
        "FE",
        "FE2",
        "CU",
        "NI",
        "CO",
        "CD",
        "HG",
        "PB",
        "PT",
        "AU",
        "SR",
        "BA",
        "CS",
        "RB",
        "LI",
        "AL",
        "GA",
        "MO",
        "W",
        "V",
    }
)

INORGANIC_ION_COMPS: frozenset[str] = METAL_ION_COMPS | frozenset(
    {
        "NA",
        "K",
        "SO4",
        "PO4",
        "CL",
        "BR",
        "IOD",
        "F",
        "NO3",
        "CO3",
        "SCN",
        "AZI",
        "NH4",
        "SUL",
        "CAC",
        "ARS",
        "BCT",
        "POP",
        "OXY",
        "CO2",
        "VO4",
        "ALF",
        "BEF",
        "AF3",
        "MGF",
    }
)

COFACTOR_COMPS: frozenset[str] = frozenset(
    {
        "ATP",
        "ADP",
        "AMP",
        "ANP",
        "ACP",
        "AGS",
        "APC",
        "AT4",
        "GTP",
        "GDP",
        "GMP",
        "GNP",
        "GCP",
        "GSP",
        "G2P",
        "NAD",
        "NAI",
        "NAP",
        "NDP",
        "NHD",
        "ADJ",
        "CNA",
        "FAD",
        "FMN",
        "FADH",
        "RBF",
        "SAM",
        "SAH",
        "SFG",
        "PLP",
        "PMP",
        "PYR",
        "HEM",
        "HEC",
        "HEA",
        "HEB",
        "HDD",
        "DHE",
        "F43",
        "COA",
        "ACO",
        "SCA",
        "MCO",
        "HMG",
        "CAA",
        "UDP",
        "UTP",
        "UMP",
        "U5P",
        "UPG",
        "UD1",
        "UD2",
        "CTP",
        "CDP",
        "CMP",
        "TTP",
        "TDP",
        "TMP",
        "DTP",
        "DGT",
        "TPP",
        "THM",
        "B12",
        "CNC",
        "PQQ",
        "MGD",
        "MOE",
        "BTN",
        "THF",
        "DHF",
        "FOL",
        "5M4",
        "FFO",
        "GSH",
        "GSS",
        "ASC",
        "UBQ",
        "MQ7",
        "UQ1",
        "UQ2",
    }
)

WATER_COMPS: frozenset[str] = frozenset({"HOH", "DOD", "WAT"})


_TRUNCATION_RANGE_HINT_RE = re.compile(
    r"\b(?:residues?|res\.?|aa|domain|head|motor|kinase|chain\s+[a-z0-9]+)\s*[:=(]?\s*\d{1,5}\s*[-–]\s*\d{2,5}\b",
    re.IGNORECASE,
)


def compute_preprocessing_covariates(
    structure: CleanedStructure,
    cif_path: str | Path,
    allosteric_keys: Sequence[str],
    orthosteric_keys: Sequence[str],
    *,
    entry_notes: str | None = None,
    homolog_cluster: str | None = None,
    raw_atoms: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute structural preprocessing & confounding covariates for a cleaned apo structure (Protocol v3.5).

    Detects assembly truncation, stripped metals/cofactors, apo organic cosolvents vs.
    inorganic ions within 4.5 Å of the allosteric pocket, chain breaks and proximity
    within 8.0 Å of allosteric/orthosteric sites, homolog cluster, and resolution tier.
    """
    path = Path(cif_path)
    stripped_keys = {k.upper() for k in structure.stripped_het_counts}
    stripped_metals = sorted(stripped_keys & METAL_ION_COMPS)
    stripped_cofactors = sorted(stripped_keys & COFACTOR_COMPS)
    stripped_metal_or_cofactor = bool(stripped_metals or stripped_cofactors)

    allo_indices = [structure.key_to_idx[k] for k in allosteric_keys if k in structure.key_to_idx]
    ortho_indices = [structure.key_to_idx[k] for k in orthosteric_keys if k in structure.key_to_idx]

    # Parse raw mmCIF atoms (if available) to check assembly truncation and 4.5 A HETATM proximity.
    assembly_truncated = False
    if entry_notes:
        notes_l = entry_notes.lower()
        if any(tok in notes_l for tok in ("truncat", "domain only", "chain a only", "monomer")) or bool(
            _TRUNCATION_RANGE_HINT_RE.search(notes_l)
        ):
            assembly_truncated = True

    apo_organic_set: set[str] = set()
    apo_inorganic_set: set[str] = set()

    atoms_for_cov = raw_atoms if raw_atoms is not None else (parse_mmcif_atoms(path) if path.exists() else None)
    if atoms_for_cov is not None:
        polymer_chains_in_cif: set[str] = set()
        polymer_res_on_selected: set[tuple[str, int, str]] = set()
        selected_chain_set = set(structure.chains)
        het_atoms: list[tuple[str, np.ndarray]] = []

        for a in atoms_for_cov:
            comp = a["comp"]
            group = a["group"]
            ch = a["asym"]
            is_prot = (group == "ATOM" and comp in STANDARD_AA) or (comp in MODIFIED_AA_MAP)
            if is_prot:
                if a["atom"] == "CA":
                    polymer_chains_in_cif.add(ch)
                    if ch in selected_chain_set:
                        polymer_res_on_selected.add((ch, a["seq"], a["ins_code"]))
            elif group == "HETATM" and comp not in WATER_COMPS and comp not in STANDARD_AA:
                het_atoms.append((comp, np.asarray(a["xyz"], dtype=np.float64)))

        if len(polymer_chains_in_cif) > len(selected_chain_set) or len(polymer_res_on_selected) > len(
            structure.residues
        ):
            assembly_truncated = True

        if allo_indices and het_atoms:
            allo_pts_list: list[np.ndarray] = []
            for idx in allo_indices:
                atoms_i = structure.heavy_atoms_by_idx[idx]
                if atoms_i:
                    allo_pts_list.extend(xyz for _, _, xyz in atoms_i)
                else:
                    allo_pts_list.append(structure.ca_coords[idx])
            allo_pts = np.asarray(allo_pts_list, dtype=np.float64).reshape(-1, 3)
            allo_tree = cKDTree(allo_pts)
            for comp, xyz in het_atoms:
                dist, _ = allo_tree.query(xyz, k=1)
                if float(dist) <= 4.5:
                    if comp in INORGANIC_ION_COMPS:
                        apo_inorganic_set.add(comp)
                    else:
                        apo_organic_set.add(comp)

    # Detect chain breaks (sequence gap > 1 or Ca-Ca > 4.5 A between consecutive residues on same chain).
    n_chain_breaks = 0
    break_flank_indices: set[int] = set()
    n_res = len(structure.residues)
    for i in range(n_res - 1):
        ri = structure.residues[i]
        rj = structure.residues[i + 1]
        if ri.chain == rj.chain:
            seq_gap = rj.auth_seq_id - ri.auth_seq_id
            ca_dist = float(structure.ca_dmat[i, i + 1])
            if seq_gap > 1 or ca_dist > 4.5:
                n_chain_breaks += 1
                break_flank_indices.add(i)
                break_flank_indices.add(i + 1)

    break_arr = sorted(break_flank_indices)
    has_chain_break_within_8A_allo = bool(
        break_arr and allo_indices and float(np.min(structure.ca_dmat[np.ix_(break_arr, allo_indices)])) <= 8.0
    )
    has_chain_break_within_8A_ortho = bool(
        break_arr and ortho_indices and float(np.min(structure.ca_dmat[np.ix_(break_arr, ortho_indices)])) <= 8.0
    )

    resolved_cluster = homolog_cluster
    if resolved_cluster is None:
        for r in structure.residues:
            if r.uniprot_id:
                resolved_cluster = r.uniprot_id
                break

    apo_organic_cosolvents = sorted(apo_organic_set)
    apo_inorganic_ions = sorted(apo_inorganic_set)

    return {
        "assembly_truncated": bool(assembly_truncated),
        "stripped_metals": stripped_metals,
        "stripped_cofactors": stripped_cofactors,
        "stripped_metal_or_cofactor": stripped_metal_or_cofactor,
        "apo_organic_cosolvents_4p5A": apo_organic_cosolvents,
        "apo_inorganic_ions_4p5A": apo_inorganic_ions,
        "has_organic_cosolvent_in_pocket": bool(apo_organic_cosolvents),
        "n_chain_breaks": int(n_chain_breaks),
        "has_chain_break_within_8A_allo": has_chain_break_within_8A_allo,
        "has_chain_break_within_8A_ortho": has_chain_break_within_8A_ortho,
        "homolog_cluster": resolved_cluster,
        "resolution_tier": structure.resolution_tier.value,
    }


def degrade_structure_to_r3(structure: CleanedStructure) -> CleanedStructure:
    """Degrade an R1/R2 ``CleanedStructure`` to a synthetic Cα-only Tier R3 structure (Protocol v3.5).

    Strips all non-Cα heavy atoms, zeroes B-factors (``b_factor_valid=False``),
    zeros ``rsasa_array`` so projection relies purely on burial-safe Cα neighbor
    counts, sets ``resolution_tier=ResolutionTier.R3``, and sets
    ``cif_path="<in-memory-r3>"`` so disk mmCIF coordinates cannot leak.
    """
    n = len(structure.residues)
    ca_coords = structure.ca_coords.copy()
    cb_coords = ca_coords.copy()
    z_b_array = np.zeros(n, dtype=np.float64)
    ca_dmat = structure.ca_dmat.copy()
    ca_neighbors_10a = structure.ca_neighbors_10a_array.copy()
    heavy_atoms_ca_only: list[list[tuple[str, str, np.ndarray]]] = [
        [("CA", "C", ca_coords[i].copy())] for i in range(n)
    ]
    # C-alpha-sphere rSASA overestimates surface exposure on stripped backbones;
    # set rsasa_array=0.0 on Tier R3 so projection relies on burial-safe C-alpha neighbor counts.
    rsasa_array = np.zeros(n, dtype=np.float64)

    r3_residues = [
        r.model_copy(
            update={
                "cb_or_centroid_xyz": r.ca_xyz,
                "ca_b": None,
                "z_b": 0.0,
                "rsasa": float(rsasa_array[i]),
            }
        )
        for i, r in enumerate(structure.residues)
    ]

    return CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path="<in-memory-r3>",
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=ResolutionTier.R3,
        b_factor_valid=False,
        b_factor_reason="Synthetic R1->R3 downgrade: hard ban on PDB B-factors",
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=r3_residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=rsasa_array,
        ca_neighbors_10a_array=ca_neighbors_10a,
        z_b_array=z_b_array,
        ca_dmat=ca_dmat,
        key_to_idx=dict(structure.key_to_idx),
        heavy_atoms_by_idx=heavy_atoms_ca_only,
    )


def downgrade_structure_to_r3_synthetic(
    structure: CleanedStructure,
    *,
    beta: float = 0.5,
) -> tuple[CleanedStructure, GraphBundle]:
    """Downgrade an R1/R2 CleanedStructure to a synthetic Cα-only Tier R3 structure and graph (Protocol v3.5)."""
    r3_struct = degrade_structure_to_r3(structure)
    r3_graph = build_structural_graph(r3_struct, beta=beta)
    return r3_struct, r3_graph


R2_KEPT_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O", "CB"})


def degrade_structure_to_r2(structure: CleanedStructure) -> CleanedStructure:
    """Degrade an R1 ``CleanedStructure`` to a coarse-grained backbone + Cβ Tier R2 structure (Protocol v3.5).

    Strips all side-chain heavy atoms beyond Cβ while retaining backbone atoms
    (``N``, ``CA``, ``C``, ``O``) and ``CB`` (using ``CA`` for ``GLY`` or when
    ``CB`` is absent). Recomputes residue-level rSASA on the retained backbone+Cβ
    atoms, sets ``resolution_tier = ResolutionTier.R2``, zeroes B-factors
    (``b_factor_valid = False``), and sets ``cif_path = "<in-memory-r2>"`` so
    disk mmCIF side-chain coordinates cannot leak.
    """
    n = len(structure.residues)
    ca_coords = structure.ca_coords.copy()
    cb_coords = np.empty_like(ca_coords)
    z_b_array = np.zeros(n, dtype=np.float64)
    ca_dmat = structure.ca_dmat.copy()
    ca_neighbors_10a = structure.ca_neighbors_10a_array.copy()

    heavy_atoms_r2: list[list[tuple[str, str, np.ndarray]]] = []
    comps: list[str] = []
    for i, res in enumerate(structure.residues):
        comps.append(res.comp)
        src_atoms = structure.heavy_atoms_by_idx[i] if i < len(structure.heavy_atoms_by_idx) else []
        kept: list[tuple[str, str, np.ndarray]] = [
            (name, elem, np.asarray(xyz, dtype=np.float64).copy())
            for name, elem, xyz in src_atoms
            if name in R2_KEPT_ATOMS
        ]
        if not kept:
            kept = [("CA", "C", ca_coords[i].copy())]
        heavy_atoms_r2.append(kept)

        cb_xyz: np.ndarray | None = None
        if res.comp != "GLY":
            for name, _elem, xyz in kept:
                if name == "CB":
                    cb_xyz = xyz
                    break
        cb_coords[i] = cb_xyz.copy() if cb_xyz is not None else ca_coords[i].copy()

    rsasa_array = compute_rsasa(comps, heavy_atoms_r2) if n > 0 else np.zeros(0, dtype=np.float64)
    r2_residues = [
        r.model_copy(
            update={
                "cb_or_centroid_xyz": (
                    float(cb_coords[i, 0]),
                    float(cb_coords[i, 1]),
                    float(cb_coords[i, 2]),
                ),
                "ca_b": None,
                "z_b": 0.0,
                "rsasa": float(rsasa_array[i]),
            }
        )
        for i, r in enumerate(structure.residues)
    ]

    return CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path="<in-memory-r2>",
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=ResolutionTier.R2,
        b_factor_valid=False,
        b_factor_reason="Synthetic R1->R2 downgrade: hard ban on PDB B-factors (backbone + Cbeta only)",
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=r2_residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=rsasa_array,
        ca_neighbors_10a_array=ca_neighbors_10a,
        z_b_array=z_b_array,
        ca_dmat=ca_dmat,
        key_to_idx=dict(structure.key_to_idx),
        heavy_atoms_by_idx=heavy_atoms_r2,
    )


def downgrade_structure_to_r2_synthetic(
    structure: CleanedStructure,
    *,
    beta: float = 0.5,
) -> tuple[CleanedStructure, GraphBundle]:
    """Downgrade an R1 ``CleanedStructure`` to a synthetic backbone+Cβ Tier R2 structure and graph (Protocol v3.5)."""
    r2_struct = degrade_structure_to_r2(structure)
    r2_graph = build_structural_graph(r2_struct, beta=beta)
    return r2_struct, r2_graph
