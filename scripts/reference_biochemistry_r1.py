"""Tier R1 reference oracle: biochemical & Kirchhoff spanning-tree thermostatistics.

Strictly static-apo / static-holo analysis with ZERO classical MD inputs:
1. Crystallographic B-factor (temperature factor) analysis and apo-vs-holo shifts.
2. Physicochemical heavy-atom interaction networks (H-bonds, salt bridges, hydrophobic, aromatic).
3. Exact Kirchhoff spanning-tree thermostatistics (Ciftci-Erman framework):
   bare C-alpha geometric Laplacian vs. physicochemical energy-weighted Laplacian across beta sweep.

Scope & Resolution Guardrail Note (Protocol v3.5):
- This script serves as the Tier R1 atomistic reference oracle (machine-precision
  differential baseline for ``src/evalpipe/hygiene.py`` on Tier R1 targets such as 4OBE and 1OPL).
- Its ``5TBY`` section reflects pre-guardrail historical exploratory analysis only; in
  production ``evalpipe`` evaluation, ``5TBY`` (20.0 Å EM homology model) runs strictly under the
  Tier R3 C-alpha-only guardrail with B-factors disabled in ``src/evalpipe/hygiene.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg

from evalpipe import DATASET_VERSION

ROOT = Path(__file__).resolve().parent.parent
STRUCT_DIR = ROOT / "data/structures"
OUTPUT_JSON = STRUCT_DIR / "biochemical_analysis.json"

ALL_PDB_IDS = ["4OBE", "6OIM", "1OPL", "5MO4", "5TBY", "6C1H", "1NKP"]
BETA_SWEEP = [0.2, 0.5, 1.0, 1.5, 2.0]

BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}

# Ground-truth pocket residue definitions from docs/background/benchmark_target_catalog.md (<= 4.5 A heavy-atom cutoff)
KRAS_ORTHOSTERIC = {11, 12, 13, 14, 15, 16, 17, 18, 28, 30, 32, 116, 117, 119, 120, 145, 146, 147}
KRAS_ALLOSTERIC_FULL = {9, 10, 11, 12, 13, 16, 34, 58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103}
KRAS_ALLOSTERIC_DISTAL = {58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103}

ABL1_ORTHOSTERIC = {
    267,
    272,
    275,
    288,
    289,
    290,
    304,
    305,
    308,
    309,
    312,
    317,
    318,
    332,
    334,
    336,
    337,
    340,
    373,
    378,
    380,
    389,
    398,
    399,
    400,
    401,
}
ABL1_ALLOSTERIC_DISTAL = {
    351,
    356,
    359,
    360,
    363,
    448,
    451,
    452,
    453,
    454,
    456,
    481,
    482,
    483,
    484,
    487,
    512,
    521,
    525,
    529,
}

# Chemical definitions for heavy-atom interaction classification
POS_CHARGED_ATOMS: dict[str, set[str]] = {
    "ARG": {"NH1", "NH2", "NE"},
    "LYS": {"NZ"},
    "HIS": {"ND1", "NE2"},
}
NEG_CHARGED_ATOMS: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}
CATION_PI_ATOMS: dict[str, set[str]] = {
    "ARG": {"NH1", "NH2", "NE", "CZ"},
    "LYS": {"NZ"},
}
AROMATIC_RING_ATOMS: dict[str, set[str]] = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
}
NONPOLAR_CARBONS: dict[str, set[str]] = {
    "ALA": {"CB"},
    "VAL": {"CB", "CG1", "CG2"},
    "LEU": {"CB", "CG", "CD1", "CD2"},
    "ILE": {"CB", "CG1", "CG2", "CD1"},
    "MET": {"CB", "CG", "CE"},
    "PHE": {"CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CB", "CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "PRO": {"CB", "CG", "CD"},
    "TYR": {"CB", "CG", "CD1", "CD2", "CE1", "CE2"},
    "CYS": {"CB"},
    "THR": {"CG2"},
    "LYS": {"CB", "CG", "CD"},
    "ARG": {"CB", "CG"},
    "GLU": {"CB", "CG"},
    "GLN": {"CB", "CG"},
    "HIS": {"CB"},
}

AA_CLASSES = ("hydrophobic", "charged", "polar", "aromatic", "gly_pro")
AA_TO_CLASS: dict[str, str] = {
    "ALA": "hydrophobic",
    "VAL": "hydrophobic",
    "ILE": "hydrophobic",
    "LEU": "hydrophobic",
    "MET": "hydrophobic",
    "CYS": "hydrophobic",
    "ARG": "charged",
    "LYS": "charged",
    "HIS": "charged",
    "ASP": "charged",
    "GLU": "charged",
    "SER": "polar",
    "THR": "polar",
    "ASN": "polar",
    "GLN": "polar",
    "PHE": "aromatic",
    "TYR": "aromatic",
    "TRP": "aromatic",
    "GLY": "gly_pro",
    "PRO": "gly_pro",
}


@dataclass(frozen=True)
class ResidueRecord:
    chain: str
    seq: int
    comp: str
    ca_xyz: np.ndarray
    ca_b: float | None
    sidechain_b: float | None
    heavy_atoms: tuple[tuple[str, str, np.ndarray], ...]  # (atom_name, element, xyz)
    ins_code: str = ""


def _tokenize_mmcif_row(line: str) -> list[str]:
    """Tokenize one STAR/mmCIF data row without treating mid-token quotes as delimiters.

    Under STAR/mmCIF syntax, single (``'``) and double (``"``) quotes open a quoted
    string only at a token boundary (start of line or immediately after whitespace)
    and close it only when followed by whitespace or end-of-line. Mid-identifier
    apostrophes such as ``C5'`` or ``O3'`` therefore remain intact even when multiple
    appear on the same row.
    """
    if "'" not in line and '"' not in line:
        return line.split()
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ("'", '"'):
            j = i + 1
            closed = -1
            while j < n:
                if line[j] == ch and (j + 1 == n or line[j + 1].isspace()):
                    closed = j
                    break
                j += 1
            if closed != -1:
                tokens.append(line[i + 1 : closed])
                i = closed + 1
                continue
        start = i
        while i < n and not line[i].isspace():
            i += 1
        tokens.append(line[start:i])
    return tokens


def _normalize_residue_key_set(
    res_set: set[int] | set[tuple[int, str]],
) -> set[tuple[int, str]]:
    """Normalize integer or ``(seq, ins_code)`` residue selectors to canonical ``(seq, ins_code)`` tuples."""
    return {(int(k[0]), str(k[1])) if isinstance(k, tuple) else (int(k), "") for k in res_set}


def _are_covalent_backbone_neighbors(
    r_a: ResidueRecord,
    r_b: ResidueRecord,
    ca_dist: float,
) -> bool:
    """Return True when consecutive same-chain residues are sequentially covalently bonded."""
    if r_a.chain != r_b.chain:
        return False
    if abs(r_b.seq - r_a.seq) == 1 or (r_b.seq == r_a.seq and r_b.ins_code != r_a.ins_code):
        c_xyz = next((xyz for name, _, xyz in r_a.heavy_atoms if name == "C"), None)
        n_xyz = next((xyz for name, _, xyz in r_b.heavy_atoms if name == "N"), None)
        if c_xyz is not None and n_xyz is not None:
            return float(np.linalg.norm(c_xyz - n_xyz)) <= 2.0
        return ca_dist <= 4.5
    return False


def parse_mmcif_atoms(cif_path: Path) -> list[dict[str, Any]]:
    """Deterministic mmCIF _atom_site parser including element symbols and B_iso_or_equiv."""
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    atoms: list[dict[str, Any]] = []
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
                    "atom": col_idx.get("_atom_site.label_atom_id"),
                    "comp": col_idx.get("_atom_site.auth_comp_id", col_idx.get("_atom_site.label_comp_id")),
                    "asym": col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id")),
                    "seq": col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id")),
                    "ins": col_idx.get("_atom_site.pdbx_PDB_ins_code"),
                    "alt": col_idx.get("_atom_site.label_alt_id"),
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
                    parts = _tokenize_mmcif_row(ln)
                    i += 1
                    if len(parts) < len(cols):
                        continue
                    model = parts[need["model"]] if need["model"] is not None else "1"
                    if model not in ("1", ".", "?"):
                        continue
                    alt = parts[need["alt"]] if need["alt"] is not None else "."
                    if alt not in (".", "?", "A"):
                        continue
                    try:
                        x = float(parts[need["x"]])
                        y = float(parts[need["y"]])
                        z = float(parts[need["z"]])
                    except (TypeError, ValueError):
                        continue
                    try:
                        seq_int = int(parts[need["seq"]])
                    except (TypeError, ValueError):
                        continue
                    b_val: float | None = None
                    if need["b"] is not None:
                        b_str = parts[need["b"]]
                        if b_str not in (".", "?"):
                            try:
                                b_val = float(b_str)
                            except ValueError:
                                b_val = None
                    atom_name = parts[need["atom"]]
                    elem = parts[need["element"]].upper() if need["element"] is not None else atom_name[:1].upper()
                    ins_raw = parts[need["ins"]] if need["ins"] is not None else ""
                    ins_code = "" if ins_raw in (".", "?") else ins_raw
                    atoms.append(
                        {
                            "group": parts[need["group"]],
                            "atom": atom_name,
                            "element": elem,
                            "comp": parts[need["comp"]].upper(),
                            "asym": parts[need["asym"]],
                            "seq": seq_int,
                            "ins_code": ins_code,
                            "xyz": (x, y, z),
                            "b_factor": b_val,
                        }
                    )
                break
        i += 1
    return atoms


def extract_residues(
    atoms: list[dict[str, Any]],
    chains: list[str] | None = None,
    max_seq: int | None = None,
) -> list[ResidueRecord]:
    """Extract ordered polymer residues (with C-alpha atoms and heavy atoms) for specified chains."""
    chain_set = set(chains) if chains is not None else None
    grouped: dict[tuple[str, int, str], dict[str, Any]] = {}

    for a in atoms:
        if a["group"] != "ATOM":
            continue
        ch = a["asym"]
        if chain_set is not None and ch not in chain_set:
            continue
        seq = a["seq"]
        if max_seq is not None and seq > max_seq:
            continue
        if a["element"] in ("H", "D"):
            continue
        ins_code = str(a.get("ins_code", ""))
        key = (ch, seq, ins_code)
        if key not in grouped:
            grouped[key] = {
                "comp": a["comp"],
                "ca_xyz": None,
                "ca_b": None,
                "sc_b_vals": [],
                "heavy_atoms": [],
            }
        entry = grouped[key]
        xyz_arr = np.asarray(a["xyz"], dtype=np.float64)
        entry["heavy_atoms"].append((a["atom"], a["element"], xyz_arr))
        if a["atom"] == "CA":
            entry["ca_xyz"] = xyz_arr
            entry["ca_b"] = a["b_factor"]
        elif a["atom"] not in BACKBONE_ATOMS and a["b_factor"] is not None:
            entry["sc_b_vals"].append(a["b_factor"])

    chain_order = {c: idx for idx, c in enumerate(chains)} if chains is not None else {}
    records: list[ResidueRecord] = []
    for (ch, seq, ins_code), entry in sorted(
        grouped.items(), key=lambda kv: (chain_order.get(kv[0][0], 999), kv[0][0], kv[0][1], kv[0][2])
    ):
        if entry["ca_xyz"] is None:
            continue
        sc_vals = entry["sc_b_vals"]
        sc_b = float(np.mean(sc_vals)) if sc_vals else None
        records.append(
            ResidueRecord(
                chain=ch,
                seq=seq,
                comp=entry["comp"],
                ca_xyz=entry["ca_xyz"],
                ca_b=entry["ca_b"],
                sidechain_b=sc_b,
                heavy_atoms=tuple(entry["heavy_atoms"]),
                ins_code=ins_code,
            )
        )
    return records


def zscore_values(values: np.ndarray) -> tuple[np.ndarray, float, float, bool]:
    """Compute z-scores safely; returns zeros (never NaN) when std == 0."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64), 0.0, 0.0, True
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if not math.isfinite(std) or std <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64), mean, 0.0, True
    return (arr - mean) / std, mean, std, False


def _rankdata_average(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign 1-based midranks for ties and return (ranks, tie_counts)."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        if j - i > 1:
            tie_counts.append(j - i)
        i = j
    return ranks, np.asarray(tie_counts, dtype=np.float64)


def mann_whitney_u_and_auroc(
    pos_scores: list[float] | np.ndarray, neg_scores: list[float] | np.ndarray
) -> dict[str, float]:
    """Compute exact AUROC and tie-corrected Mann-Whitney U two-sided & one-sided p-values."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n1 = int(pos.size)
    n2 = int(neg.size)
    if n1 == 0 or n2 == 0:
        return {
            "n_pos": float(n1),
            "n_neg": float(n2),
            "u_stat": 0.0,
            "auroc": 0.5,
            "p_two_sided": 1.0,
            "p_greater": 1.0,
        }

    combined = np.concatenate([pos, neg])
    ranks, ties = _rankdata_average(combined)
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - 0.5 * n1 * (n1 + 1)
    auroc = u1 / (n1 * n2)

    n = n1 + n2
    mu = 0.5 * n1 * n2
    tie_term = float(np.sum(ties**3 - ties)) / (n * (n - 1)) if (ties.size > 0 and n > 1) else 0.0
    var = (n1 * n2 / 12.0) * ((n + 1) - tie_term)
    if var <= 1e-15:
        return {
            "n_pos": float(n1),
            "n_neg": float(n2),
            "u_stat": round(u1, 4),
            "auroc": round(auroc, 6),
            "p_two_sided": 1.0,
            "p_greater": 0.5,
        }
    sigma = math.sqrt(var)
    diff = u1 - mu
    # Continuity-corrected z-score
    z_two = (abs(diff) - 0.5) / sigma if abs(diff) > 0.5 else 0.0
    p_two = min(1.0, max(0.0, math.erfc(z_two / math.sqrt(2.0))))
    z_greater = (diff - 0.5) / sigma
    p_greater = min(1.0, max(0.0, 0.5 * math.erfc(z_greater / math.sqrt(2.0))))
    return {
        "n_pos": float(n1),
        "n_neg": float(n2),
        "u_stat": round(u1, 4),
        "auroc": round(auroc, 6),
        "p_two_sided": float(f"{p_two:.6e}"),
        "p_greater": float(f"{p_greater:.6e}"),
    }


def analyze_b_factors_for_structure(pdb_id: str, atoms: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-chain C-alpha and side-chain B-factor distributions and safe z-scores."""
    chains = sorted({a["asym"] for a in atoms if a["group"] == "ATOM" and a["atom"] == "CA"})
    chain_stats: dict[str, Any] = {}
    per_chain_z: dict[str, dict[tuple[int, str], dict[str, float | None]]] = {}

    for ch in chains:
        res_list = extract_residues(atoms, chains=[ch])
        ca_keys = [(r.seq, r.ins_code) for r in res_list if r.ca_b is not None]
        ca_vals = np.asarray([r.ca_b for r in res_list if r.ca_b is not None], dtype=np.float64)
        ca_z, ca_mean, ca_std, ca_zero_var = zscore_values(ca_vals)

        sc_keys = [(r.seq, r.ins_code) for r in res_list if r.sidechain_b is not None]
        sc_vals = np.asarray([r.sidechain_b for r in res_list if r.sidechain_b is not None], dtype=np.float64)
        sc_z, sc_mean, sc_std, sc_zero_var = zscore_values(sc_vals)

        ca_z_map = {res_key: float(z) for res_key, z in zip(ca_keys, ca_z)}
        sc_z_map = {res_key: float(z) for res_key, z in zip(sc_keys, sc_z)}
        per_chain_z[ch] = {
            (r.seq, r.ins_code): {
                "ca_b": r.ca_b,
                "ca_z": ca_z_map.get((r.seq, r.ins_code)),
                "sidechain_b": r.sidechain_b,
                "sidechain_z": sc_z_map.get((r.seq, r.ins_code)),
            }
            for r in res_list
        }
        chain_stats[ch] = {
            "ca_count": len(ca_keys),
            "ca_b_mean": round(ca_mean, 4),
            "ca_b_std": round(ca_std, 4),
            "ca_b_min": round(float(np.min(ca_vals)), 4) if ca_vals.size else None,
            "ca_b_max": round(float(np.max(ca_vals)), 4) if ca_vals.size else None,
            "ca_zero_variance": ca_zero_var,
            "sidechain_count": len(sc_keys),
            "sidechain_b_mean": round(sc_mean, 4),
            "sidechain_b_std": round(sc_std, 4),
            "sidechain_zero_variance": sc_zero_var,
        }

    return {"pdb_id": pdb_id, "chains": chain_stats, "_per_chain_z": per_chain_z}


def compare_apo_holo_b_factors(
    label: str,
    apo_z_map: dict[int | tuple[int, str], dict[str, float | None]],
    holo_z_map: dict[int | tuple[int, str], dict[str, float | None]],
    orthosteric: set[int] | set[tuple[int, str]],
    allosteric_distal: set[int] | set[tuple[int, str]],
    allosteric_full: set[int] | set[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Compare apo vs. holo B-factors across orthosteric, allosteric, and background regions."""

    def _norm_z_map(
        z_map: dict[int | tuple[int, str], dict[str, float | None]],
    ) -> dict[tuple[int, str], dict[str, float | None]]:
        return {(k if isinstance(k, tuple) else (int(k), "")): v for k, v in z_map.items()}

    apo_norm = _norm_z_map(apo_z_map)
    holo_norm = _norm_z_map(holo_z_map)
    ortho_norm = _normalize_residue_key_set(orthosteric)
    allo_dist_norm = _normalize_residue_key_set(allosteric_distal)
    allo_full_norm = _normalize_residue_key_set(allosteric_full) if allosteric_full is not None else None

    exclude_bg = ortho_norm | (allo_full_norm if allo_full_norm is not None else allo_dist_norm)
    regions: dict[str, set[tuple[int, str]]] = {
        "orthosteric": ortho_norm,
        "allosteric_distal": allo_dist_norm,
    }
    if allo_full_norm is not None:
        regions["allosteric_full"] = allo_full_norm

    def _region_summary(
        z_map: dict[tuple[int, str], dict[str, float | None]],
        key_set: set[tuple[int, str]],
    ) -> dict[str, Any]:
        ca_b = [z_map[s]["ca_b"] for s in key_set if s in z_map and z_map[s]["ca_b"] is not None]
        ca_z = [z_map[s]["ca_z"] for s in key_set if s in z_map and z_map[s]["ca_z"] is not None]
        sc_b = [z_map[s]["sidechain_b"] for s in key_set if s in z_map and z_map[s]["sidechain_b"] is not None]
        sc_z = [z_map[s]["sidechain_z"] for s in key_set if s in z_map and z_map[s]["sidechain_z"] is not None]
        return {
            "n_ca": len(ca_b),
            "ca_b_mean": round(float(np.mean(ca_b)), 4) if ca_b else None,
            "ca_z_mean": round(float(np.mean(ca_z)), 4) if ca_z else None,
            "sidechain_b_mean": round(float(np.mean(sc_b)), 4) if sc_b else None,
            "sidechain_z_mean": round(float(np.mean(sc_z)), 4) if sc_z else None,
        }

    apo_bg = set(apo_norm.keys()) - exclude_bg
    holo_bg = set(holo_norm.keys()) - exclude_bg

    comparison: dict[str, Any] = {"pair": label, "regions": {}}
    for rname, keys in [*regions.items(), ("background", apo_bg)]:
        h_keys = holo_bg if rname == "background" else keys
        apo_s = _region_summary(apo_norm, keys)
        holo_s = _region_summary(holo_norm, h_keys)
        shared = sorted(keys & h_keys & set(apo_norm.keys()) & set(holo_norm.keys()))
        deltas_ca_z = [
            float(holo_norm[s]["ca_z"]) - float(apo_norm[s]["ca_z"])
            for s in shared
            if apo_norm[s]["ca_z"] is not None and holo_norm[s]["ca_z"] is not None
        ]
        deltas_sc_z = [
            float(holo_norm[s]["sidechain_z"]) - float(apo_norm[s]["sidechain_z"])
            for s in shared
            if apo_norm[s]["sidechain_z"] is not None and holo_norm[s]["sidechain_z"] is not None
        ]
        comparison["regions"][rname] = {
            "apo": apo_s,
            "holo": holo_s,
            "shared_residues": len(shared),
            "delta_z_ca_holo_minus_apo": round(float(np.mean(deltas_ca_z)), 4) if deltas_ca_z else None,
            "delta_z_sidechain_holo_minus_apo": round(float(np.mean(deltas_sc_z)), 4) if deltas_sc_z else None,
        }

    # Enrichment of apo/holo allosteric distal z-B-factors vs background
    apo_allo_z = [
        float(apo_norm[s]["ca_z"]) for s in allo_dist_norm if s in apo_norm and apo_norm[s]["ca_z"] is not None
    ]
    apo_bg_z = [float(apo_norm[s]["ca_z"]) for s in apo_bg if s in apo_norm and apo_norm[s]["ca_z"] is not None]
    holo_allo_z = [
        float(holo_norm[s]["ca_z"]) for s in allo_dist_norm if s in holo_norm and holo_norm[s]["ca_z"] is not None
    ]
    holo_bg_z = [float(holo_norm[s]["ca_z"]) for s in holo_bg if s in holo_norm and holo_norm[s]["ca_z"] is not None]

    comparison["allosteric_distal_vs_background_z_ca"] = {
        "apo": mann_whitney_u_and_auroc(apo_allo_z, apo_bg_z),
        "holo": mann_whitney_u_and_auroc(holo_allo_z, holo_bg_z),
    }
    return comparison


def build_interaction_network(residues: list[ResidueRecord]) -> dict[str, Any]:
    """Classify residue-residue heavy-atom interactions into H-bond, salt bridge, hydrophobic, and aromatic."""
    n = len(residues)
    ca_coords = np.asarray([r.ca_xyz for r in residues], dtype=np.float64)
    ca_dmat = np.linalg.norm(ca_coords[:, None, :] - ca_coords[None, :, :], axis=-1) if n > 0 else np.zeros((0, 0))

    # Pre-extract typed atom coordinate arrays per residue for fast pairwise checks
    polar_no: list[np.ndarray] = []
    pos_n: list[np.ndarray] = []
    neg_o: list[np.ndarray] = []
    nonpolar_c: list[np.ndarray] = []
    ring_centroid: list[np.ndarray | None] = []
    cation_atoms: list[np.ndarray] = []

    for r in residues:
        p_no = [xyz for _, el, xyz in r.heavy_atoms if el in ("N", "O")]
        p_pos = [xyz for name, _, xyz in r.heavy_atoms if name in POS_CHARGED_ATOMS.get(r.comp, set())]
        p_neg = [xyz for name, _, xyz in r.heavy_atoms if name in NEG_CHARGED_ATOMS.get(r.comp, set())]
        p_hyd = [xyz for name, el, xyz in r.heavy_atoms if el == "C" and name in NONPOLAR_CARBONS.get(r.comp, set())]
        p_cat = [xyz for name, _, xyz in r.heavy_atoms if name in CATION_PI_ATOMS.get(r.comp, set())]
        ring_names = AROMATIC_RING_ATOMS.get(r.comp)
        if ring_names:
            r_pts = [xyz for name, _, xyz in r.heavy_atoms if name in ring_names]
            centroid = np.mean(np.asarray(r_pts, dtype=np.float64), axis=0) if len(r_pts) >= 4 else None
        else:
            centroid = None

        polar_no.append(np.asarray(p_no, dtype=np.float64) if p_no else np.empty((0, 3)))
        pos_n.append(np.asarray(p_pos, dtype=np.float64) if p_pos else np.empty((0, 3)))
        neg_o.append(np.asarray(p_neg, dtype=np.float64) if p_neg else np.empty((0, 3)))
        nonpolar_c.append(np.asarray(p_hyd, dtype=np.float64) if p_hyd else np.empty((0, 3)))
        cation_atoms.append(np.asarray(p_cat, dtype=np.float64) if p_cat else np.empty((0, 3)))
        ring_centroid.append(centroid)

    # Edge classification dictionaries keyed by (i, j) with i < j
    edges: dict[tuple[int, int], dict[str, int]] = {}
    per_res_counts: list[dict[str, int]] = [
        {"hbond": 0, "salt_bridge": 0, "hydrophobic": 0, "aromatic": 0} for _ in range(n)
    ]

    # Candidate pairs within 20.0 A C-alpha cutoff (safe upper bound for <= 5.5 A heavy-atom contacts, e.g. extended ARG-TRP)
    cand_i, cand_j = np.where(np.triu(ca_dmat <= 20.0, k=1))
    for i_np, j_np in zip(cand_i, cand_j):
        i = int(i_np)
        j = int(j_np)
        ri = residues[i]
        rj = residues[j]
        # Exclude trivial covalently bonded consecutive backbone pairs (matching evalpipe.hygiene)
        if j == i + 1 and _are_covalent_backbone_neighbors(ri, rj, float(ca_dmat[i, j])):
            continue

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
            edges[(i, j)] = {
                "hbond": hb_cnt,
                "salt_bridge": sb_cnt,
                "hydrophobic": hyd_cnt,
                "aromatic": aro_cnt,
            }
            if hb_cnt:
                per_res_counts[i]["hbond"] += 1
                per_res_counts[j]["hbond"] += 1
            if sb_cnt:
                per_res_counts[i]["salt_bridge"] += 1
                per_res_counts[j]["salt_bridge"] += 1
            if hyd_cnt:
                per_res_counts[i]["hydrophobic"] += 1
                per_res_counts[j]["hydrophobic"] += 1
            if aro_cnt:
                per_res_counts[i]["aromatic"] += 1
                per_res_counts[j]["aromatic"] += 1

    # Burial / exposure proxy: C-alpha neighbors within 10 A
    ca_neighbors_10a = [int(np.sum((ca_dmat[idx] > 0.0) & (ca_dmat[idx] <= 10.0))) for idx in range(n)]

    edge_class_totals = {
        "hbond_edges": sum(1 for v in edges.values() if v["hbond"] > 0),
        "salt_bridge_edges": sum(1 for v in edges.values() if v["salt_bridge"] > 0),
        "hydrophobic_edges": sum(1 for v in edges.values() if v["hydrophobic"] > 0),
        "aromatic_edges": sum(1 for v in edges.values() if v["aromatic"] > 0),
        "total_noncovalent_edges": len(edges),
    }

    return {
        "n_residues": n,
        "ca_dmat": ca_dmat,
        "edges": edges,
        "edge_class_totals": edge_class_totals,
        "per_res_counts": per_res_counts,
        "ca_neighbors_10A": ca_neighbors_10a,
    }


def summarize_site_biochemistry(
    residues: list[ResidueRecord],
    net: dict[str, Any],
    orthosteric: set[int] | set[tuple[int, str]] | None = None,
    allosteric_distal: set[int] | set[tuple[int, str]] | None = None,
    allosteric_full: set[int] | set[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Summarize chemical interaction density, burial, and AA class distribution across site regions."""
    per_res = net["per_res_counts"]
    burial = net["ca_neighbors_10A"]
    median_burial = float(np.median(burial)) if burial else 0.0

    def _subset_stats(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {"n_residues": 0}
        aa_counts = Counter(AA_TO_CLASS.get(residues[i].comp, "other") for i in indices)
        n_sub = len(indices)
        return {
            "n_residues": n_sub,
            "mean_hbond_partners": round(float(np.mean([per_res[i]["hbond"] for i in indices])), 3),
            "mean_salt_bridge_partners": round(float(np.mean([per_res[i]["salt_bridge"] for i in indices])), 3),
            "mean_hydrophobic_partners": round(float(np.mean([per_res[i]["hydrophobic"] for i in indices])), 3),
            "mean_aromatic_partners": round(float(np.mean([per_res[i]["aromatic"] for i in indices])), 3),
            "mean_ca_neighbors_10A": round(float(np.mean([burial[i] for i in indices])), 3),
            "aa_class_fractions": {cls: round(aa_counts.get(cls, 0) / n_sub, 4) for cls in AA_CLASSES},
        }

    out: dict[str, Any] = {
        "n_residues": len(residues),
        "edge_class_totals": net["edge_class_totals"],
        "whole_protein": _subset_stats(list(range(len(residues)))),
        "median_ca_neighbors_10A": round(median_burial, 2),
    }

    if orthosteric is not None and allosteric_distal is not None:
        ortho_keys = _normalize_residue_key_set(orthosteric)
        allo_dist_keys = _normalize_residue_key_set(allosteric_distal)
        allo_full_keys = _normalize_residue_key_set(allosteric_full) if allosteric_full is not None else None
        exclude_bg = ortho_keys | (allo_full_keys if allo_full_keys is not None else allo_dist_keys)
        ortho_idx = [i for i, r in enumerate(residues) if (r.seq, r.ins_code) in ortho_keys]
        allo_dist_idx = [i for i, r in enumerate(residues) if (r.seq, r.ins_code) in allo_dist_keys]
        bg_all_idx = [i for i, r in enumerate(residues) if (r.seq, r.ins_code) not in exclude_bg]
        bg_surf_idx = [i for i in bg_all_idx if burial[i] <= median_burial]
        regions: dict[str, Any] = {
            "orthosteric": _subset_stats(ortho_idx),
            "allosteric_distal": _subset_stats(allo_dist_idx),
            "background_all": _subset_stats(bg_all_idx),
            "background_surface": _subset_stats(bg_surf_idx),
        }
        if allo_full_keys is not None:
            allo_full_idx = [i for i, r in enumerate(residues) if (r.seq, r.ins_code) in allo_full_keys]
            regions["allosteric_full"] = _subset_stats(allo_full_idx)
        out["site_comparison"] = regions
    return out


def build_geometric_weights(ca_dmat: np.ndarray, cutoff: float = 8.0) -> np.ndarray:
    """Build bare C-alpha geometric weight matrix w_ij = 1 / d_ij^2 for 0 < d_ij <= cutoff."""
    n = ca_dmat.shape[0]
    w = np.zeros((n, n), dtype=np.float64)
    mask = (ca_dmat > 0.0) & (ca_dmat <= cutoff)
    w[mask] = 1.0 / (ca_dmat[mask] ** 2)
    return w


def build_physicochemical_energies(
    residues: list[ResidueRecord],
    net: dict[str, Any],
    ca_cutoff: float = 8.0,
) -> np.ndarray:
    """Build symmetric stabilizing edge energy matrix eps_ij < 0 (0 on non-edges)."""
    n = len(residues)
    ca_dmat = net["ca_dmat"]
    edges = net["edges"]
    eps = np.zeros((n, n), dtype=np.float64)

    # 1. Baseline C-alpha geometric connectivity
    geo_i, geo_j = np.where(np.triu((ca_dmat > 0.0) & (ca_dmat <= ca_cutoff), k=1))
    for i_np, j_np in zip(geo_i, geo_j):
        i, j = int(i_np), int(j_np)
        d = float(ca_dmat[i, j])
        e_base = -0.5 * ((3.8 / max(d, 1.0)) ** 2)
        eps[i, j] += e_base
        eps[j, i] += e_base

    # 2. Sequential covalent backbone connectivity (|seq_i - seq_j| == 1 or insertion-code neighbor on same chain)
    for i in range(n - 1):
        if _are_covalent_backbone_neighbors(residues[i], residues[i + 1], float(ca_dmat[i, i + 1])):
            eps[i, i + 1] += -3.0
            eps[i + 1, i] += -3.0

    # 3. Specific non-covalent physicochemical interactions
    for (i, j), counts in edges.items():
        e_chem = 0.0
        if counts["salt_bridge"] > 0:
            e_chem += -2.5
        if counts["hbond"] > 0:
            e_chem += -1.5 * min(counts["hbond"], 2)
        if counts["aromatic"] > 0:
            e_chem += -1.2 * min(counts["aromatic"], 2)
        if counts["hydrophobic"] > 0:
            e_chem += -0.35 * min(counts["hydrophobic"], 4)
        eps[i, j] += e_chem
        eps[j, i] += e_chem

    # Clip non-zero stabilizing energies to [-8.0, -0.05] for numerical stability across beta in [0.2, 2.0]
    nonzero = eps < 0.0
    eps[nonzero] = np.clip(eps[nonzero], -8.0, -0.05)
    return eps


def _laplacian_from_weights(w: np.ndarray) -> np.ndarray:
    deg = np.sum(w, axis=1)
    return np.diag(deg) - w


def _scaled_slogdet(mat: np.ndarray) -> tuple[float, float]:
    """Compute (sign, logdet) of an SPD reduced Kirchhoff matrix with diagonal scaling for numerical stability."""
    m = mat.shape[0]
    diag = np.diag(mat)
    scale = float(np.median(diag))
    # Suppress spurious macOS ARM64 Accelerate FPU sticky-flag warnings in LAPACK dgetrf/slogdet;
    # callers explicitly validate sign > 0 and math.isfinite(logdet).
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if not math.isfinite(scale) or scale <= 0.0:
            sign, logdet = np.linalg.slogdet(mat)
            return float(sign), float(logdet)
        sign, logdet = np.linalg.slogdet(mat / scale)
    return float(sign), float(logdet) + m * math.log(scale)


def compute_kirchhoff_state(
    w: np.ndarray,
    beta: float,
    eps: np.ndarray | None = None,
    delta_beta: float = 1e-4,
) -> dict[str, Any]:
    """Compute exact Kirchhoff spanning-tree thermodynamics, L^+, R_ij, and Burton-Pemantle p_e.

    When ``eps`` is provided (``w_e(beta) = exp(-beta * eps_e)``), internal energy ``U`` and
    heat capacity ``Cv`` are evaluated via exact analytical Matrix-Tree / Jacobi derivatives
    on the SPD reduced Laplacian ``L_r = L[1:, 1:]``:
    ``U = -Tr(L_r^{-1} L_r')`` and ``Cv = beta^2 * (Tr(L_r^{-1} L_r'') - Tr((L_r^{-1} L_r')^2))``,
    eliminating finite-difference cancellation amplification across BLAS backends.
    ``delta_beta`` is retained for backward-compatible call signatures.
    """
    _ = delta_beta
    n = w.shape[0]
    if n < 2:
        raise ValueError("Kirchhoff graph requires at least 2 nodes.")
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"Inverse temperature beta must be positive and finite, got {beta}.")

    L = _laplacian_from_weights(w)
    Lr = L[1:, 1:]
    sign, log_z = _scaled_slogdet(Lr)
    if sign <= 0 or not math.isfinite(log_z):
        raise ValueError("Graph is disconnected or singular (reduced Kirchhoff determinant <= 0).")
    log_z_f = log_z
    free_energy = -log_z_f / beta

    if eps is not None:
        # Exact analytical derivatives: w_e(beta) = exp(-beta * eps_e) =>
        #   w'_e = -eps_e * w_e,  w''_e = eps_e^2 * w_e.
        pos_w = w > 0.0
        w1 = np.where(pos_w, -eps * w, 0.0)
        w2 = np.where(pos_w, (eps**2) * w, 0.0)
        L1_r = _laplacian_from_weights(w1)[1:, 1:]
        L2_r = _laplacian_from_weights(w2)[1:, 1:]
        diag_lr = np.diag(Lr)
        scale = float(np.median(diag_lr))
        if not math.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            c_fac, lower = scipy.linalg.cho_factor(Lr / scale, lower=True, check_finite=False)
            x1 = scipy.linalg.cho_solve((c_fac, lower), L1_r / scale, check_finite=False)
            x2 = scipy.linalg.cho_solve((c_fac, lower), L2_r / scale, check_finite=False)
        u_analytical = -float(np.trace(x1))
        cv_analytical = (beta**2) * (float(np.trace(x2)) - float(np.sum(x1 * x1.T)))
        if not (math.isfinite(u_analytical) and math.isfinite(cv_analytical)):
            raise ValueError("Non-finite analytical Kirchhoff derivatives (U or Cv).")
    else:
        # Beta-independent geometric graph
        u_analytical = 0.0
        cv_analytical = 0.0

    # Exact Moore-Penrose pseudoinverse via symmetric eigendecomposition excluding zero mode
    eigvals, eigvecs = np.linalg.eigh(L)
    tol = max(1e-10, 1e-10 * float(eigvals[-1]))
    pos_mask = eigvals > tol
    if int(np.sum(pos_mask)) != n - 1:
        raise ValueError(f"Expected {n - 1} positive eigenvalues for connected graph, got {int(np.sum(pos_mask))}.")
    inv_eigs = 1.0 / eigvals[pos_mask]
    L_pinv = (eigvecs[:, pos_mask] * inv_eigs[None, :]) @ eigvecs[:, pos_mask].T

    diag = np.diag(L_pinv)
    R = diag[:, None] + diag[None, :] - 2.0 * L_pinv
    np.maximum(R, 0.0, out=R)
    np.fill_diagonal(R, 0.0)

    # Burton-Pemantle spanning-tree edge inclusion probabilities p_e = w_e * R_e
    iu, ju = np.where(np.triu(w > 0.0, k=1))
    w_e = w[iu, ju]
    r_e = R[iu, ju]
    p_e = w_e * r_e
    sum_pe = float(np.sum(p_e))
    u_exact = float(np.sum(eps[iu, ju] * p_e)) if eps is not None else 0.0

    # Exact Gibbs-Shannon entropy of P(T) = (1/Z) prod_{e in T} w_e:
    # S = -sum_T P(T) ln P(T) = ln Z - sum_e p_e ln w_e >= 0.
    # For w_e = exp(-beta * eps_e), this equals ln Z + beta * U_exact.
    entropy = log_z_f + beta * u_analytical if eps is not None else log_z_f - float(np.sum(p_e * np.log(w_e)))

    return {
        "beta": beta,
        "n_nodes": n,
        "n_edges": int(iu.size),
        "log_Z": round(log_z_f, 6),
        "F_free_energy": round(free_energy, 6),
        "U_internal_energy": round(u_analytical, 6),
        "U_exact_bp": round(u_exact, 6),
        "S_entropy": round(entropy, 6),
        "Cv_heat_capacity": round(max(0.0, cv_analytical), 6),
        "algebraic_connectivity_lambda2": round(float(eigvals[1]), 6),
        "burton_pemantle_sum_pe": round(sum_pe, 8),
        "burton_pemantle_expected_n_minus_1": n - 1,
        "burton_pemantle_mean_pe": round(float(np.mean(p_e)), 6) if p_e.size else 0.0,
        "burton_pemantle_max_pe": round(float(np.max(p_e)), 6) if p_e.size else 0.0,
        "_R": R,
    }


def evaluate_orthosteric_allosteric_coupling(
    residues: list[ResidueRecord],
    R: np.ndarray,
    orthosteric: set[int] | set[tuple[int, str]],
    allosteric_distal: set[int] | set[tuple[int, str]],
) -> dict[str, Any]:
    """Evaluate orthosteric-to-distal-allosteric coupling enrichment via effective resistance."""
    ortho_keys = _normalize_residue_key_set(orthosteric)
    allo_keys = _normalize_residue_key_set(allosteric_distal)
    ortho_idx = [i for i, r in enumerate(residues) if (r.seq, r.ins_code) in ortho_keys]
    allo_idx = [
        i for i, r in enumerate(residues) if (r.seq, r.ins_code) in allo_keys and (r.seq, r.ins_code) not in ortho_keys
    ]
    bg_idx = [
        i
        for i, r in enumerate(residues)
        if (r.seq, r.ins_code) not in ortho_keys and (r.seq, r.ins_code) not in allo_keys
    ]

    if not ortho_idx or not allo_idx or not bg_idx:
        return {"error": "insufficient orthosteric/allosteric/background residues"}

    sub_R = R[np.ix_(ortho_idx, np.arange(len(residues)))]
    mean_R = np.mean(sub_R, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_mean_R = np.where(mean_R > 1e-15, 1.0 / mean_R, 0.0)
        cond_mat = np.where(sub_R > 1e-15, 1.0 / sub_R, 0.0)
    mean_conductance = np.mean(cond_mat, axis=0)

    inv_res_stats = mann_whitney_u_and_auroc(inv_mean_R[allo_idx], inv_mean_R[bg_idx])
    cond_stats = mann_whitney_u_and_auroc(mean_conductance[allo_idx], mean_conductance[bg_idx])

    return {
        "n_orthosteric": len(ortho_idx),
        "n_allosteric_distal": len(allo_idx),
        "n_background": len(bg_idx),
        "allosteric_mean_R": round(float(np.mean(mean_R[allo_idx])), 6),
        "background_mean_R": round(float(np.mean(mean_R[bg_idx])), 6),
        "inv_mean_resistance_enrichment": inv_res_stats,
        "mean_conductance_enrichment": cond_stats,
    }


def run_kirchhoff_benchmark_for_target(
    pdb_id: str,
    residues: list[ResidueRecord],
    net: dict[str, Any],
    betas: list[float] = BETA_SWEEP,
    orthosteric: set[int] | set[tuple[int, str]] | None = None,
    allosteric_distal: set[int] | set[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Run bare geometric vs. physicochemical Kirchhoff thermostatistics across beta sweep."""
    w_geo = build_geometric_weights(net["ca_dmat"], cutoff=8.0)
    eps_chem = build_physicochemical_energies(residues, net, ca_cutoff=8.0)
    edge_mask = eps_chem < 0.0

    # Compute geometric L+ once (beta-independent R)
    geo_base = compute_kirchhoff_state(w_geo, beta=1.0, eps=None)
    geo_R = geo_base["_R"]
    geo_coupling = (
        evaluate_orthosteric_allosteric_coupling(residues, geo_R, orthosteric, allosteric_distal)
        if orthosteric is not None and allosteric_distal is not None
        else None
    )

    geo_sweep: list[dict[str, Any]] = []
    chem_sweep: list[dict[str, Any]] = []
    for beta in betas:
        g_entry = {k: v for k, v in geo_base.items() if not k.startswith("_")}
        g_entry["beta"] = beta
        g_entry["F_free_energy"] = round(-geo_base["log_Z"] / beta, 6)
        if geo_coupling is not None:
            g_entry["coupling_enrichment"] = geo_coupling
        geo_sweep.append(g_entry)

        w_chem = np.zeros_like(eps_chem)
        w_chem[edge_mask] = np.exp(-beta * eps_chem[edge_mask])
        c_state = compute_kirchhoff_state(w_chem, beta=beta, eps=eps_chem)
        c_R = c_state.pop("_R")
        if orthosteric is not None and allosteric_distal is not None:
            c_state["coupling_enrichment"] = evaluate_orthosteric_allosteric_coupling(
                residues, c_R, orthosteric, allosteric_distal
            )
        chem_sweep.append(c_state)

    return {
        "pdb_id": pdb_id,
        "n_nodes": len(residues),
        "geometric": {"beta_sweep": geo_sweep},
        "physicochemical": {"beta_sweep": chem_sweep},
    }


def run_full_analysis(struct_dir: Path = STRUCT_DIR, output_json: Path | None = OUTPUT_JSON) -> dict[str, Any]:
    """Execute full biochemical and Kirchhoff thermostatistics analysis on the 7 benchmark mmCIF files."""
    parsed_atoms: dict[str, list[dict[str, Any]]] = {}
    for pid in ALL_PDB_IDS:
        matches = sorted(struct_dir.glob(f"*{pid.lower()}*.cif"))
        if not matches:
            raise FileNotFoundError(f"Missing mmCIF file for {pid} in {struct_dir}")
        parsed_atoms[pid] = parse_mmcif_atoms(matches[0])

    # 1. Crystallographic B-Factor Analysis across all 7 structures
    b_factor_by_pdb: dict[str, Any] = {}
    per_chain_z_store: dict[str, dict[str, dict[tuple[int, str], dict[str, float | None]]]] = {}
    for pid in ALL_PDB_IDS:
        b_res = analyze_b_factors_for_structure(pid, parsed_atoms[pid])
        per_chain_z_store[pid] = b_res.pop("_per_chain_z")
        b_factor_by_pdb[pid] = b_res

    b_factor_comparisons = {
        "KRAS_4OBE_B_vs_6OIM_A": compare_apo_holo_b_factors(
            "4OBE(B) -> 6OIM(A)",
            per_chain_z_store["4OBE"]["B"],
            per_chain_z_store["6OIM"]["A"],
            orthosteric=KRAS_ORTHOSTERIC,
            allosteric_distal=KRAS_ALLOSTERIC_DISTAL,
            allosteric_full=KRAS_ALLOSTERIC_FULL,
        ),
        "ABL1_1OPL_A_vs_5MO4_A": compare_apo_holo_b_factors(
            "1OPL(A) -> 5MO4(A)",
            per_chain_z_store["1OPL"]["A"],
            per_chain_z_store["5MO4"]["A"],
            orthosteric=ABL1_ORTHOSTERIC,
            allosteric_distal=ABL1_ALLOSTERIC_DISTAL,
        ),
    }

    # 2. Physicochemical Heavy-Atom Interaction Networks
    network_specs: list[tuple[str, str, list[str], int | None, set[int] | None, set[int] | None, set[int] | None]] = [
        ("4OBE_B_apo", "4OBE", ["B"], None, KRAS_ORTHOSTERIC, KRAS_ALLOSTERIC_DISTAL, KRAS_ALLOSTERIC_FULL),
        ("6OIM_A_holo", "6OIM", ["A"], None, KRAS_ORTHOSTERIC, KRAS_ALLOSTERIC_DISTAL, KRAS_ALLOSTERIC_FULL),
        ("1OPL_A_apo", "1OPL", ["A"], None, ABL1_ORTHOSTERIC, ABL1_ALLOSTERIC_DISTAL, None),
        ("5MO4_A_holo", "5MO4", ["A"], None, ABL1_ORTHOSTERIC, ABL1_ALLOSTERIC_DISTAL, None),
        ("5TBY_A_motor_apo", "5TBY", ["A"], 780, None, None, None),
        ("1NKP_AB_heterodimer_apo", "1NKP", ["A", "B"], None, None, None, None),
    ]

    extracted_units: dict[str, tuple[list[ResidueRecord], dict[str, Any]]] = {}
    interaction_networks: dict[str, Any] = {}
    for label, pid, chains, max_seq, ortho, allo_dist, allo_full in network_specs:
        res_list = extract_residues(parsed_atoms[pid], chains=chains, max_seq=max_seq)
        net = build_interaction_network(res_list)
        extracted_units[label] = (res_list, net)
        interaction_networks[label] = summarize_site_biochemistry(
            res_list, net, orthosteric=ortho, allosteric_distal=allo_dist, allosteric_full=allo_full
        )

    # 3. Exact Kirchhoff Spanning-Tree Thermostatistics on Static Apo Targets
    kirchhoff_targets = [
        ("4OBE_B_apo", "4OBE", KRAS_ORTHOSTERIC, KRAS_ALLOSTERIC_DISTAL),
        ("1OPL_A_apo", "1OPL", ABL1_ORTHOSTERIC, ABL1_ALLOSTERIC_DISTAL),
        ("5TBY_A_motor_apo", "5TBY", None, None),
        ("1NKP_AB_heterodimer_apo", "1NKP", None, None),
    ]
    kirchhoff_benchmarks: dict[str, Any] = {}
    for label, pid, ortho, allo_dist in kirchhoff_targets:
        res_list, net = extracted_units[label]
        kirchhoff_benchmarks[label] = run_kirchhoff_benchmark_for_target(
            pid, res_list, net, betas=BETA_SWEEP, orthosteric=ortho, allosteric_distal=allo_dist
        )

    result = {
        "metadata": {
            "schema_version": "reference_biochemistry_r1_v1",
            "dataset_version": DATASET_VERSION,
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "producer_script": "scripts/reference_biochemistry_r1.py",
            "pdb_ids": ALL_PDB_IDS,
            "beta_sweep": BETA_SWEEP,
            "zero_classical_md": True,
        },
        "b_factor_analysis": {
            "by_pdb": b_factor_by_pdb,
            "apo_vs_holo_comparisons": b_factor_comparisons,
        },
        "physicochemical_networks": interaction_networks,
        "kirchhoff_thermostatistics": kirchhoff_benchmarks,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return result


def _strip_volatile_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``payload`` with volatile ``metadata['generated_utc']`` excluded."""
    stripped = dict(payload)
    meta = stripped.get("metadata")
    if isinstance(meta, dict):
        stripped["metadata"] = {k: v for k, v in meta.items() if k != "generated_utc"}
    return stripped


def _collect_json_diffs(
    expected: Any,
    actual: Any,
    path: str = "$",
    *,
    max_diffs: int = 20,
    float_rel_tol: float = 1e-6,
    float_abs_tol: float = 1e-9,
    diffs: list[str] | None = None,
) -> list[str]:
    """Collect human-readable structural and numeric differences between two JSON payloads."""
    if diffs is None:
        diffs = []
    if len(diffs) >= max_diffs:
        return diffs

    if isinstance(expected, bool) != isinstance(actual, bool):
        diffs.append(
            f"{path}: type mismatch ({type(expected).__name__} {expected!r} vs {type(actual).__name__} {actual!r})"
        )
        return diffs

    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if len(diffs) >= max_diffs:
                break
            if key not in expected:
                diffs.append(f"{path}.{key}: unexpected key in existing JSON ({actual[key]!r})")
            elif key not in actual:
                diffs.append(f"{path}.{key}: missing key in existing JSON (expected {expected[key]!r})")
            else:
                _collect_json_diffs(
                    expected[key],
                    actual[key],
                    f"{path}.{key}",
                    max_diffs=max_diffs,
                    float_rel_tol=float_rel_tol,
                    float_abs_tol=float_abs_tol,
                    diffs=diffs,
                )
        return diffs

    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            diffs.append(f"{path}: length mismatch (computed={len(expected)} vs existing={len(actual)})")
        for idx, (e_item, a_item) in enumerate(zip(expected, actual)):
            if len(diffs) >= max_diffs:
                break
            _collect_json_diffs(
                e_item,
                a_item,
                f"{path}[{idx}]",
                max_diffs=max_diffs,
                float_rel_tol=float_rel_tol,
                float_abs_tol=float_abs_tol,
                diffs=diffs,
            )
        return diffs

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(expected, int) and isinstance(actual, int):
            if expected != actual:
                diffs.append(f"{path}: value mismatch (computed={expected!r} vs existing={actual!r})")
        elif not math.isclose(
            float(expected),
            float(actual),
            rel_tol=float_rel_tol,
            abs_tol=float_abs_tol,
        ):
            diffs.append(f"{path}: value mismatch (computed={expected!r} vs existing={actual!r})")
        return diffs

    if type(expected) is not type(actual) or expected != actual:
        diffs.append(f"{path}: value mismatch (computed={expected!r} vs existing={actual!r})")
    return diffs


def compare_analysis_payloads(
    computed: dict[str, Any],
    existing: dict[str, Any],
    *,
    max_diffs: int = 20,
    float_rel_tol: float = 1e-6,
    float_abs_tol: float = 1e-9,
) -> list[str]:
    """Compare in-memory analysis against an existing JSON payload, ignoring only ``metadata.generated_utc``."""
    computed_canonical = json.loads(json.dumps(computed, allow_nan=False))
    return _collect_json_diffs(
        _strip_volatile_metadata(computed_canonical),
        _strip_volatile_metadata(existing),
        max_diffs=max_diffs,
        float_rel_tol=float_rel_tol,
        float_abs_tol=float_abs_tol,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Tier R1 biochemistry reference profiler."""
    parser = argparse.ArgumentParser(
        description=(
            "Run reference Tier R1 B-factor, physicochemical network, and exact Kirchhoff "
            "spanning-tree analysis on the 7 reference mmCIF structures."
        )
    )
    parser.add_argument(
        "--struct-dir",
        type=Path,
        default=STRUCT_DIR,
        help="Directory containing reference pdb_0000*.cif structures (default: data/structures).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_JSON,
        help="Destination JSON path (default: data/structures/biochemical_analysis.json).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Run analysis in memory without writing; if --output already exists, verify parity "
            "(ignoring volatile metadata.generated_utc) and exit 1 on mismatch."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = None if args.check_only else args.output
    res = run_full_analysis(struct_dir=args.struct_dir, output_json=out_path)
    if out_path is not None:
        print(f"Saved biochemical analysis to {out_path}")
    else:
        json.dumps(res, allow_nan=False)
        if args.output.is_file():
            try:
                existing = json.loads(args.output.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                print(
                    f"Check-only mismatch: failed to parse existing JSON {args.output}: {exc}",
                    file=sys.stderr,
                )
                return 1
            if not isinstance(existing, dict):
                print(
                    f"Check-only mismatch: expected JSON object in {args.output}, got {type(existing).__name__}.",
                    file=sys.stderr,
                )
                return 1
            diffs = compare_analysis_payloads(res, existing)
            if diffs:
                print(
                    f"Check-only mismatch against {args.output} ({len(diffs)} difference(s) shown):",
                    file=sys.stderr,
                )
                for diff in diffs:
                    print(f"  - {diff}", file=sys.stderr)
                return 1
            print(f"Check-only mode: in-memory analysis matches {args.output} (excluding metadata.generated_utc).")
        else:
            print("Check-only mode: skipped writing biochemical analysis JSON.")
    for pair_key, comp in res["b_factor_analysis"]["apo_vs_holo_comparisons"].items():
        allo = comp["regions"]["allosteric_distal"]
        bg = comp["regions"]["background"]
        print(
            f"[B-factor] {pair_key}: allo_distal z(CA) apo={allo['apo']['ca_z_mean']} -> holo={allo['holo']['ca_z_mean']} "
            f"(delta={allo['delta_z_ca_holo_minus_apo']}), bg apo={bg['apo']['ca_z_mean']}"
        )
    for label in ("4OBE_B_apo", "1OPL_A_apo"):
        kb = res["kirchhoff_thermostatistics"][label]
        geo_1 = next(x for x in kb["geometric"]["beta_sweep"] if x["beta"] == 1.0)
        chem_1 = next(x for x in kb["physicochemical"]["beta_sweep"] if x["beta"] == 1.0)
        g_auc = geo_1["coupling_enrichment"]["inv_mean_resistance_enrichment"]["auroc"]
        g_p = geo_1["coupling_enrichment"]["inv_mean_resistance_enrichment"]["p_two_sided"]
        c_auc = chem_1["coupling_enrichment"]["inv_mean_resistance_enrichment"]["auroc"]
        c_p = chem_1["coupling_enrichment"]["inv_mean_resistance_enrichment"]["p_two_sided"]
        print(
            f"[Kirchhoff beta=1.0] {label}: geometric AUROC={g_auc} (p={g_p}) vs "
            f"physicochemical AUROC={c_auc} (p={c_p}) | sum(p_e)={chem_1['burton_pemantle_sum_pe']}/{chem_1['n_nodes'] - 1}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
