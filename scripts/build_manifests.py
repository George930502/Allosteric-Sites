"""Build and SHA-256 lock the v1.0 8-Gate hourglass allostery benchmark manifests.

Implements the reproducible v1.0 curation and locking pipeline producing 4 manifests:
- ``data/benchmarks/tier1_dev.json`` (Development set)
- ``data/benchmarks/tier2_holdout.json`` (Sealed one-shot confirmatory holdout)
- ``data/benchmarks/tier3_challenge.json`` (Challenge targets + dual-reporting controls)
- ``data/benchmarks/aux_rigid_negatives.json`` (Auxiliary rigid monomeric specificity controls)
- ``data/benchmarks/leakage_audit.json`` (Exhaustive pairwise cross-tier leakage audit)
- ``data/benchmarks/manifest_hashes.json`` (Cryptographic SHA-256 lockfile)

8-Gate Hourglass Invariants:
1. Ligand Purity: Hard blocklist excluding solvents, buffers, lipids, detergents, and
   unapproved catalytic cofactors; explicit ``modulator_class`` tagging
   (``synthetic_drug_like`` vs. ``endogenous_metabolite``).
2. Distal 3D Separation: ``|ortho ∩ allo| == 0``, ``min_heavy >= 6.0 A``, ``centroid >= 10.0 A``.
3. True-Apo Cleanliness: Zero non-buffer HETATMs within ``<= 5.0 A`` of the apo allosteric site.
4. Intact Biological Assembly 1: RCSB GraphQL-verified oligomeric state (including
   ``-assembly1.cif`` symmetry-mate reconstructions) capped at ``<= 2,000 aa``.
5. Resolution & Stratum Sanity: X-ray ``<= 3.0 A`` or Cryo-EM ``<= 4.0 A``; Kabsch pocket
   RMSD ``<= 15.0 A`` partitioning ``cryptic`` (``>= 2.0 A``) vs. ``preformed`` (``< 2.0 A``).
6. Superfamily & Homology Uniqueness: Connected-component clustering across CATH, Pfam,
   sequence identity (``>= 0.30``), and length-ratio-guarded TM-score (``>= 0.50``),
   selecting 1 representative per component (``N_eff == N``, 0 Tier 3 leaks).
7. Deterministic Stratified 2-Way Split: Balanced 50/50 allocation between ``tier1_dev``
   and ``tier2_holdout`` stratified by stratum, Cryo-EM, modulator class, oligomer state,
   and size.
8. Secondary-Site Masking & Specificity Controls: LIGYSIS-style multi-holo aggregation of
   ``known_secondary_allosteric_residues`` (distinct from primary ``Jaccard < 0.30`` and
   disjoint from orthosteric) plus superfamily-unique rigid monomeric negative controls
   (``median_global_ca_rmsd_A < 0.50 A``).

Safety Guard:
Locked manifests under ``data/benchmarks/`` are protected by default; pass
``--write-locked`` explicitly (or target an alternate ``--output-dir``) to write outputs.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import networkx as nx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from evalpipe.hygiene import extract_partner_contacts, parse_mmcif_header  # noqa: E402
from evalpipe.manifests import (  # noqa: E402
    AA3_TO_1,
    align_sequences_nw,
    audit_cross_tier_leakage,
    compute_sequence_identity,
    compute_sha256,
    compute_tm_score,
    extract_ca_and_sequence,
)
from evalpipe.models import BenchmarkEntry, TierManifest, format_residue_key  # noqa: E402

BENCH_DIR = REPO_ROOT / "data" / "benchmarks"
STRUCT_DIR = BENCH_DIR / "structures"
TIER3_EXISTING_DIR = REPO_ROOT / "data" / "structures"

TIER3_UNIPROTS: set[str] = {"P01116", "P00519", "P12883", "P01106", "P61244"}

# Gate 1: Hard Ligand Blocklists (zero-bypass)
SOLVENT_AND_BUFFERS: set[str] = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "ACT", "GOL", "EDO", "PEG", "PGE",
    "1PE", "2PE", "P6G", "PG4", "P4G", "MPD", "DMS", "MES", "EPE", "TRS",
    "CIT", "TAR", "SRT", "FMT", "ACY", "BME", "DTT", "DTD", "DTV", "IMD",
    "NO3", "CO3", "SCN", "AZI", "CL", "NA", "K", "MG", "CA", "ZN", "MN",
    "FE", "FE2", "CU", "NI", "CO", "BR", "IOD", "F", "CS", "RB", "SR",
    "BA", "CD", "HG", "PB", "PT", "AU", "NH4", "SUL", "UNX", "UNL", "IPA",
    "EOH", "MOH", "ACE", "NME", "TLA", "MLI", "FLC", "SIN", "SUC", "TRE",
    "BCT", "CAC", "ARS", "HED", "PE4", "PE8", "P33", "7PE", "C8E", "OGA",
    "TAM", "BIS", "HEP", "MOPS", "PG0", "AE3", "BU2", "QXB", "PRO", "NHE",
    "BTB", "B3P", "POP", "ACN", "MTN", "MBR", "EMC", "MLT", "MSE", "SEP", "TPO", "PTR",
    "CSO", "KCX", "LLP", "M3L", "MLY", "OXY", "CO2",
}

CATALYTIC_COFACTORS: set[str] = {
    "ATP", "ADP", "AMP", "ANP", "ACP", "AGS", "APC", "AT4",
    "GTP", "GDP", "GMP", "GNP", "GCP", "GSP", "G2P",
    "NAD", "NAI", "NAP", "NDP", "NHD", "ADJ", "CNA",
    "FAD", "FMN", "FADH", "RBF",
    "SAM", "SAH", "SFG",
    "PLP", "PMP", "PYR",
    "HEM", "HEC", "HEA", "HEB", "HDD", "DHE", "F43",
    "COA", "ACO", "SCA", "MCO", "HMG", "CAA",
    "UDP", "UTP", "UMP", "U5P", "UPG", "UD1", "UD2",
    "CTP", "CDP", "CMP", "TTP", "TDP", "TMP", "DTP", "DGT",
    "TPP", "THM", "B12", "CNC", "PQQ", "MGD", "MOE", "BTN",
    "THF", "DHF", "FOL", "5M4", "FFO",
    "GSH", "GSS", "ASC", "UBQ", "MQ7", "UQ1", "UQ2",
    "VO4", "ALF", "BEF", "AF3", "MGF",
}

LIPIDS_AND_DETERGENTS: set[str] = {
    "OLA", "OLC", "CLR", "MYR", "PLM", "STE", "LMT", "BOG", "DDM", "OG",
    "LDAO", "LDA", "C8E", "HTG", "BNG", "DMU", "UMQ", "PEF", "PC1", "PTY",
    "P1O", "POV", "PLX", "D10", "D12", "HEX", "OCT", "DEC", "UND", "DAO",
    "LAU", "PAM", "ACD", "EPA", "DHA", "LIN", "MPG", "16A", "FES", "CHS",
    "CHD", "DXC", "GCA", "TDC", "CH1", "Y01", "EGC", "RWB",
}

ALLO_HARD_BLOCKLIST: set[str] = SOLVENT_AND_BUFFERS | CATALYTIC_COFACTORS | LIPIDS_AND_DETERGENTS


def rel_str(path: Path, base_dir: Path = REPO_ROOT) -> str:
    """Return POSIX path relative to ``base_dir``."""
    return path.resolve().relative_to(base_dir.resolve()).as_posix()


def download_cif(
    pdb_id: str,
    dest_dir: Path = STRUCT_DIR,
    *,
    is_asm1: bool = False,
    timeout_sec: float = 30.0,
) -> Path | None:
    """Download an mmCIF (or biological assembly 1 mmCIF) from RCSB into ``dest_dir``."""
    pid = pdb_id.upper()
    fname = f"pdb_0000{pid.lower()}_asm1.cif" if is_asm1 else f"pdb_0000{pid.lower()}.cif"
    dest = dest_dir / fname
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://files.rcsb.org/download/{pid}-assembly1.cif.gz"
        if is_asm1
        else f"https://files.rcsb.org/download/{pid}.cif.gz"
    )
    try:
        with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
            r = client.get(url)
            if r.status_code != 200:
                return None
            dest.write_bytes(gzip.decompress(r.content))
        return dest
    except (httpx.HTTPError, OSError, gzip.BadGzipFile):
        return None


def download_many_cifs(
    pdb_ids: list[str],
    dest_dir: Path = STRUCT_DIR,
    *,
    max_workers: int = 12,
) -> dict[str, Path]:
    """Download multiple asymmetric-unit mmCIF files concurrently."""
    unique_ids = sorted({p.upper() for p in pdb_ids})
    results: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(download_cif, pid, dest_dir): pid for pid in unique_ids}
        for fut in as_completed(futs):
            pid = futs[fut]
            path = fut.result()
            if path is not None:
                results[pid] = path
    return results


def ensure_cif_in_structures(
    pdb_id: str,
    *,
    is_asm1: bool = False,
    struct_dir: Path = STRUCT_DIR,
    search_dirs: tuple[Path, ...] = (),
    allow_download: bool = True,
) -> Path:
    """Locate an mmCIF in ``struct_dir`` or ``search_dirs`` (copying it in), or fetch from RCSB."""
    pid = pdb_id.lower()
    fname = f"pdb_0000{pid}_asm1.cif" if is_asm1 else f"pdb_0000{pid}.cif"
    dest = struct_dir / fname
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    struct_dir.mkdir(parents=True, exist_ok=True)
    for src_dir in search_dirs:
        src = src_dir / fname
        if src.exists() and src.stat().st_size > 1000:
            shutil.copy2(src, dest)
            return dest
    if allow_download:
        fetched = download_cif(pdb_id, dest_dir=struct_dir, is_asm1=is_asm1)
        if fetched is not None:
            return fetched
    raise FileNotFoundError(f"Could not locate or download mmCIF {fname}")


def fetch_rcsb_oligomeric_states(pdb_ids: list[str]) -> dict[str, str]:
    """Query live RCSB GraphQL for biological Assembly 1 oligomeric_state of each PDB."""
    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        assemblies {
          rcsb_struct_symmetry { oligomeric_state }
        }
      }
    }
    """
    states: dict[str, str] = {}
    unique_ids = sorted({p.upper() for p in pdb_ids})
    with httpx.Client(timeout=30.0) as client:
        for start in range(0, len(unique_ids), 100):
            batch = unique_ids[start : start + 100]
            res = client.post(
                "https://data.rcsb.org/graphql",
                json={"query": gql, "variables": {"ids": batch}},
            ).json()
            for e in (res.get("data") or {}).get("entries") or []:
                pid = e["rcsb_id"].upper()
                asms = e.get("assemblies") or []
                oligo = "Monomer"
                if asms:
                    syms = asms[0].get("rcsb_struct_symmetry") or []
                    if syms:
                        oligo = syms[0].get("oligomeric_state") or "Monomer"
                states[pid] = oligo
    return states


def parse_heavy_and_hetatm(
    cif_path: Path,
    chains: list[str] | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], list[tuple[str, str, np.ndarray]]]:
    """Parse polymer heavy atoms by residue key and all non-water HETATM heavy atoms."""
    chain_set = set(chains) if chains else None
    res_atoms: dict[str, dict[str, np.ndarray]] = {}
    hetatms: list[tuple[str, str, np.ndarray]] = []

    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_atom_site."):
                idx = {c: k for k, c in enumerate(cols)}
                i_grp = idx.get("_atom_site.group_PDB")
                i_atm = idx.get("_atom_site.label_atom_id", idx.get("_atom_site.auth_atom_id"))
                i_sym = idx.get("_atom_site.type_symbol")
                i_cmp = idx.get("_atom_site.auth_comp_id", idx.get("_atom_site.label_comp_id"))
                i_ch = idx.get("_atom_site.auth_asym_id", idx.get("_atom_site.label_asym_id"))
                i_seq = idx.get("_atom_site.auth_seq_id", idx.get("_atom_site.label_seq_id"))
                i_ins = idx.get("_atom_site.pdbx_PDB_ins_code")
                i_alt = idx.get("_atom_site.label_alt_id")
                i_mod = idx.get("_atom_site.pdbx_PDB_model_num")
                i_x = idx.get("_atom_site.Cartn_x")
                i_y = idx.get("_atom_site.Cartn_y")
                i_z = idx.get("_atom_site.Cartn_z")
                ncols = len(cols)
                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln == "loop_" or ln.startswith(("#", "_", "data_")):
                        break
                    i += 1
                    parts = ln.split()
                    if len(parts) < ncols:
                        continue
                    mod = parts[i_mod] if i_mod is not None else "1"
                    if mod not in ("1", ".", "?"):
                        continue
                    alt = parts[i_alt] if i_alt is not None else "."
                    if alt not in (".", "?", "A"):
                        continue
                    sym = parts[i_sym].upper() if i_sym is not None else ""
                    if sym in ("H", "D"):
                        continue
                    grp = parts[i_grp] if i_grp is not None else "ATOM"
                    comp = parts[i_cmp].strip('"') if i_cmp is not None else ""
                    ch = parts[i_ch].strip('"') if i_ch is not None else ""
                    try:
                        xyz = np.array(
                            [float(parts[i_x]), float(parts[i_y]), float(parts[i_z])],
                            dtype=np.float64,
                        )
                    except (TypeError, ValueError):
                        continue
                    if grp == "HETATM" and comp != "MSE":
                        if comp not in ("HOH", "DOD", "WAT"):
                            hetatms.append((comp, ch, xyz))
                        continue
                    if comp not in AA3_TO_1:
                        continue
                    if chain_set is not None and ch not in chain_set:
                        continue
                    try:
                        seq_int = int(parts[i_seq])
                    except (TypeError, ValueError):
                        continue
                    ins_raw = parts[i_ins] if i_ins is not None else ""
                    key = format_residue_key(ch, seq_int, ins_raw)
                    atom_name = parts[i_atm].strip('"') if i_atm is not None else ""
                    res_atoms.setdefault(key, {}).setdefault(atom_name, xyz)
                break
        i += 1
    return res_atoms, hetatms


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute optimal rigid-body Kabsch RMSD between point sets P and Q."""
    if len(P) < 3 or len(P) != len(Q):
        return 0.0
    P_c = P - P.mean(axis=0)
    Q_c = Q - Q.mean(axis=0)
    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ S @ U.T
    diff = (P_c @ R.T) - Q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _parse_res_key(key: str) -> tuple[str, int, str] | None:
    """Split canonical residue key 'CHAIN:SEQ[INS]' into (chain, seq_int, ins_code)."""
    parts = key.split(":", 1)
    if len(parts) != 2:
        return None
    ch, tail = parts
    i = 1 if tail.startswith("-") else 0
    while i < len(tail) and tail[i].isdigit():
        i += 1
    if i == 0 or (i == 1 and tail.startswith("-")):
        return None
    return ch, int(tail[:i]), tail[i:]


def map_holo_residues_to_apo_optimal(
    apo_cif: Path,
    apo_chains: list[str],
    holo_cif: Path,
    holo_chains: list[str],
    holo_res_keys: list[str],
    apo_atoms: dict[str, dict[str, np.ndarray]],
    holo_atoms: dict[str, dict[str, np.ndarray]],
) -> tuple[list[str], list[tuple[str, str]], float]:
    """Map holo residues to apo via same-protein NW alignment + dominant-offset tie-break."""
    apo_by_ch = {ch: extract_ca_and_sequence(apo_cif, [ch])[1:] for ch in apo_chains}
    holo_by_ch = {ch: extract_ca_and_sequence(holo_cif, [ch])[1:] for ch in holo_chains}

    best: tuple[tuple[int, float], list[str], list[tuple[str, str]], float] | None = None
    n_pair = min(len(apo_chains), len(holo_chains))
    for perm in itertools.permutations(holo_chains, n_pair):
        holo_to_apo: dict[str, str] = {}
        for ach, hch in zip(apo_chains[:n_pair], perm):
            aseq, akeys = apo_by_ch[ach]
            hseq, hkeys = holo_by_ch[hch]
            if not aseq or not hseq:
                continue
            pairs, _ = align_sequences_nw(
                aseq,
                hseq,
                match_score=2,
                mismatch_score=-2,
                gap_open=-4,
                gap_extend=-1,
            )
            apo_key_to_aa = dict(zip(akeys, aseq))
            holo_key_to_aa = dict(zip(hkeys, hseq))
            offset_counts: dict[int, int] = {}
            n_ident = 0
            for i, j in pairs:
                if aseq[i] == hseq[j]:
                    n_ident += 1
                    pa = _parse_res_key(akeys[i])
                    ph = _parse_res_key(hkeys[j])
                    if pa is not None and ph is not None and pa[2] == ph[2]:
                        delta = pa[1] - ph[1]
                        offset_counts[delta] = offset_counts.get(delta, 0) + 1
                holo_to_apo[hkeys[j]] = akeys[i]

            if n_ident > 0 and offset_counts:
                dom_delta, dom_cnt = max(offset_counts.items(), key=lambda kv: kv[1])
                if dom_cnt / float(n_ident) >= 0.80:
                    for hk in hkeys:
                        ph = _parse_res_key(hk)
                        if ph is None:
                            continue
                        cand_ak = format_residue_key(ach, ph[1] + dom_delta, ph[2])
                        if cand_ak in apo_key_to_aa and apo_key_to_aa[cand_ak] == holo_key_to_aa[hk]:
                            holo_to_apo[hk] = cand_ak

        mapped_apo: list[str] = []
        matched_pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for hk in holo_res_keys:
            ak = holo_to_apo.get(hk)
            if ak is not None and ak not in seen:
                seen.add(ak)
                mapped_apo.append(ak)
                matched_pairs.append((ak, hk))
        if len(mapped_apo) < 4:
            continue
        P_list: list[np.ndarray] = []
        Q_list: list[np.ndarray] = []
        for ak, hk in matched_pairs:
            ad = apo_atoms.get(ak, {})
            hd = holo_atoms.get(hk, {})
            for aname in sorted(set(ad.keys()) & set(hd.keys())):
                P_list.append(ad[aname])
                Q_list.append(hd[aname])
        if len(P_list) < 3:
            continue
        rmsd = round(kabsch_rmsd(np.array(P_list), np.array(Q_list)), 3)
        score = (-len(mapped_apo), rmsd)
        if best is None or score < best[0]:
            best = (score, mapped_apo, matched_pairs, rmsd)
    if best is None:
        return [], [], 999.0
    return best[1], best[2], best[3]


def compute_3d_separation(
    res_atoms: dict[str, dict[str, np.ndarray]],
    ortho_keys: list[str],
    allo_keys: list[str],
) -> tuple[float, float]:
    """Compute minimum heavy-atom distance and centroid distance between ortho and allo sites."""
    o_pts = [xyz for k in ortho_keys for xyz in res_atoms.get(k, {}).values()]
    a_pts = [xyz for k in allo_keys for xyz in res_atoms.get(k, {}).values()]
    if not o_pts or not a_pts:
        return 0.0, 0.0
    O = np.array(o_pts, dtype=np.float64)
    A = np.array(a_pts, dtype=np.float64)
    dmat = np.linalg.norm(O[:, None, :] - A[None, :, :], axis=-1)
    min_heavy = float(dmat.min())
    centroid_dist = float(np.linalg.norm(O.mean(axis=0) - A.mean(axis=0)))
    return round(min_heavy, 3), round(centroid_dist, 3)


def check_apo_pocket_cleanliness(
    res_atoms: dict[str, dict[str, np.ndarray]],
    hetatms: list[tuple[str, str, np.ndarray]],
    allo_keys: list[str],
    cutoff: float = 5.0,
) -> list[str]:
    """Return any non-buffer/non-ion HETATM comp_ids within ``<= cutoff`` A of ``allo_keys``."""
    a_pts = [xyz for k in allo_keys for xyz in res_atoms.get(k, {}).values()]
    if not a_pts or not hetatms:
        return []
    A = np.array(a_pts, dtype=np.float64)
    contaminants: set[str] = set()
    for comp, _, xyz in hetatms:
        if comp in SOLVENT_AND_BUFFERS:
            continue
        if float(np.min(np.linalg.norm(A - xyz, axis=-1))) <= cutoff:
            contaminants.add(comp)
    return sorted(contaminants)


def _tm_leaks(c1: np.ndarray, s1: str, c2: np.ndarray, s2: str) -> tuple[bool, str]:
    """Check whether two chains violate ``seq_id >= 0.30`` or length-ratio-guarded ``TM >= 0.50``."""
    sid = compute_sequence_identity(s1, s2)
    if sid >= 0.30:
        return True, f"seq={sid:.3f}"
    len_ratio = min(len(s1), len(s2)) / max(1, max(len(s1), len(s2)))
    tm_min = compute_tm_score(c1, c2, seq_a=s1, seq_b=s2, normalize="min")
    if tm_min < 0.50:
        return False, ""
    if len_ratio >= 0.50:
        return True, f"tm_min={tm_min:.3f},lr={len_ratio:.2f}"
    tm_avg = compute_tm_score(c1, c2, seq_a=s1, seq_b=s2, normalize="avg")
    if tm_avg >= 0.50:
        return True, f"tm_avg={tm_avg:.3f}"
    return False, ""


def _check_reference_worker(
    args: tuple[int, np.ndarray, str, list[tuple[str, np.ndarray, str]]],
) -> tuple[int, str | None]:
    idx, c, s, ref_feats = args
    for tid, tc, ts in ref_feats:
        leaked, reason = _tm_leaks(c, s, tc, ts)
        if leaked:
            return idx, f"{tid}:{reason}"
    return idx, None


def _check_pair_worker(
    args: list[tuple[int, int, np.ndarray, str, np.ndarray, str]],
) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for i, j, ci, si, cj, sj in args:
        leaked, _ = _tm_leaks(ci, si, cj, sj)
        if leaked:
            edges.append((i, j))
    return edges


def verify_rcsb_myosin_candidates() -> dict[str, dict[str, Any]]:
    """Live RCSB REST + GraphQL verification of Cardiac beta-Myosin structures."""
    candidates = ["9I8P", "31GZ", "9GZ2", "4DB1", "5N69", "8QYP"]
    report: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=20.0) as client:
        for pdb in candidates:
            r = client.get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}")
            entry_info: dict[str, Any] = {"http_status": r.status_code}
            if r.status_code == 200:
                d = r.json()
                entry_info["resolution_A"] = (d.get("rcsb_entry_info") or {}).get("resolution_combined", [None])[0]
                entry_info["methods"] = [e.get("method") for e in (d.get("exptl") or [])]
                entry_info["title"] = (d.get("struct") or {}).get("title", "")
                gql = client.post(
                    "https://data.rcsb.org/graphql",
                    json={
                        "query": (
                            '{ entry(entry_id: "'
                            + pdb
                            + '") { polymer_entities { rcsb_polymer_entity_container_identifiers '
                            "{ uniprot_ids auth_asym_ids } "
                            "entity_poly { rcsb_sample_sequence_length } } "
                            "nonpolymer_entities { nonpolymer_comp { chem_comp { id name } } } } }"
                        )
                    },
                ).json()
                ent = (gql.get("data") or {}).get("entry") or {}
                entry_info["uniprot_ids"] = sorted(
                    {
                        u
                        for pe in (ent.get("polymer_entities") or [])
                        for u in ((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
                    }
                )
                entry_info["ligands"] = [
                    ne["nonpolymer_comp"]["chem_comp"]["id"]
                    for ne in (ent.get("nonpolymer_entities") or [])
                    if ne.get("nonpolymer_comp")
                ]
            report[pdb] = entry_info
    return report


def build_tier3_manifest(
    *,
    now_utc: str | None = None,
    struct_dir: Path = STRUCT_DIR,
    tier3_dir: Path = TIER3_EXISTING_DIR,
    skip_rcsb_myosin_check: bool = False,
) -> tuple[TierManifest, dict[str, Any]]:
    """Build v1.0 Tier 3 Challenge Targets + Dual-Reporting Controls (7 entries)."""
    timestamp = now_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    myosin_rcsb = {} if skip_rcsb_myosin_check else verify_rcsb_myosin_candidates()
    download_many_cifs(["9I8P", "9GZ2", "31GZ", "2G1T"], dest_dir=struct_dir, max_workers=4)

    entries: list[BenchmarkEntry] = []

    # 1. KRAS G12C Official: 4OBE (Chain B) -> 6OIM (MOV)
    p_4obe = tier3_dir / "pdb_00004obe.cif"
    p_6oim = tier3_dir / "pdb_00006oim.cif"
    _, _, kras_keys = extract_ca_and_sequence(p_4obe, ["B"])
    kras_gdp = extract_partner_contacts(p_4obe, ["B"], ligand_comps=["GDP"], cutoff=4.5)["residue_keys"]
    kras_mov_holo = extract_partner_contacts(p_6oim, ["A"], ligand_comps=["MOV"], cutoff=4.5)["residue_keys"]
    a_4obe, _ = parse_heavy_and_hetatm(p_4obe, ["B"])
    a_6oim, _ = parse_heavy_and_hetatm(p_6oim, ["A"])
    kras_mov_apo, _, kras_rmsd = map_holo_residues_to_apo_optimal(
        p_4obe, ["B"], p_6oim, ["A"], kras_mov_holo, a_4obe, a_6oim
    )
    distal_nums = {58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103}
    kras_distal = [k for k in kras_mov_apo if int(k.split(":")[1]) in distal_nums]
    h_4obe = parse_mmcif_header(p_4obe)
    h_6oim = parse_mmcif_header(p_6oim)
    entries.append(
        BenchmarkEntry(
            target_id="KRAS_G12C_official",
            tier="tier3_challenge",
            stratum="cryptic",
            archetype="cryptic_rearranged",
            uniprot_id="P01116",
            apo_pdb="4OBE",
            apo_chains=["B"],
            apo_cif_path=rel_str(p_4obe),
            apo_resolution_A=h_4obe["resolution_A"],
            holo_pdb="6OIM",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_6oim),
            holo_resolution_A=h_6oim["resolution_A"],
            allosteric_ligand_comp="MOV",
            orthosteric_residues=kras_gdp,
            allosteric_residues=kras_mov_apo,
            allosteric_residues_distal=kras_distal,
            allosteric_sites=[kras_mov_apo] if kras_mov_apo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P01116",
            pocket_rmsd_A=kras_rmsd,
            n_residues_apo=len(kras_keys),
            is_control=False,
            scope_note=(
                "Official Challenge KRAS G12C pair (WT 4OBE Chain B -> G12C 6OIM MOV); "
                "dual-reports full 21-aa Sotorasib pocket and 14-aa strictly distal Switch-II core."
            ),
            notes=(
                f"GDP orthosteric contacts={len(kras_gdp)}, MOV full={len(kras_mov_apo)}, "
                f"distal Switch-II={len(kras_distal)}, pocket_rmsd={kras_rmsd} A."
            ),
        )
    )

    # 2. BCR-ABL1 Official: 1OPL (Chain A, 451 aa) -> 5MO4 (AY7)
    p_1opl = tier3_dir / "pdb_00001opl.cif"
    p_5mo4 = tier3_dir / "pdb_00005mo4.cif"
    _, _, abl_keys = extract_ca_and_sequence(p_1opl, ["A"])
    abl_p16 = extract_partner_contacts(p_1opl, ["A"], ligand_comps=["P16"], cutoff=4.5)["residue_keys"]
    abl_ay7_holo = extract_partner_contacts(p_5mo4, ["A"], ligand_comps=["AY7"], cutoff=4.5)["residue_keys"]
    a_1opl, _ = parse_heavy_and_hetatm(p_1opl, ["A"])
    a_5mo4, _ = parse_heavy_and_hetatm(p_5mo4, ["A"])
    abl_ay7_apo, _, abl_rmsd = map_holo_residues_to_apo_optimal(
        p_1opl, ["A"], p_5mo4, ["A"], abl_ay7_holo, a_1opl, a_5mo4
    )
    h_1opl = parse_mmcif_header(p_1opl)
    h_5mo4 = parse_mmcif_header(p_5mo4)
    entries.append(
        BenchmarkEntry(
            target_id="BCR_ABL1_official",
            tier="tier3_challenge",
            stratum="preformed",
            archetype="large_multidomain",
            uniprot_id="P00519",
            apo_pdb="1OPL",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_1opl),
            apo_resolution_A=h_1opl["resolution_A"],
            holo_pdb="5MO4",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_5mo4),
            holo_resolution_A=h_5mo4["resolution_A"],
            allosteric_ligand_comp="AY7",
            orthosteric_residues=abl_p16,
            allosteric_residues=abl_ay7_apo,
            allosteric_residues_distal=abl_ay7_apo,
            allosteric_sites=[abl_ay7_apo] if abl_ay7_apo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P00519",
            pocket_rmsd_A=abl_rmsd,
            n_residues_apo=len(abl_keys),
            is_control=False,
            scope_note=(
                "Official Challenge BCR-ABL1 SH3-SH2-Kinase (1OPL Chain A, 451 aa, stripped of MYR/P16) -> 5MO4 AY7. "
                "SIFTS Isoform IB +19 AA offset (T315I = T334I). "
                "holo_memory_caveat: true — 1OPL has MYR bound in C-lobe pocket (16/20 AY7 contacts, "
                "alphaI-helix bent 108.52 deg vs 2G1T 25.62 deg); paired reporting with myristoyl-empty 2G1T is mandatory."
            ),
            notes=(
                "holo_memory_caveat=True (1OPL MYR-bound alphaI-helix bend 108.52 deg vs 2G1T 25.62 deg; "
                f"mandatory paired reporting with 2G1T); P16 ATP-site contacts={len(abl_p16)}, "
                f"AY7 myristoyl-pocket contacts={len(abl_ay7_apo)}, pocket_rmsd={abl_rmsd} A."
            ),
        )
    )

    # 2b. BCR-ABL1 Control (a): Truly myristoyl-empty apo (2G1T Chain D)
    p_2g1t = struct_dir / "pdb_00002g1t.cif"
    _, _, keys_2g1t = extract_ca_and_sequence(p_2g1t, ["D"])
    a_2g1t, het_2g1t = parse_heavy_and_hetatm(p_2g1t, ["D"])
    all_2g1t_ligs = sorted({comp for comp, _, _ in het_2g1t})
    assert "MYR" not in all_2g1t_ligs and "AY7" not in all_2g1t_ligs, f"Unexpected allosteric ligand in 2G1T: {all_2g1t_ligs}"
    ortho_2g1t = extract_partner_contacts(p_2g1t, ["D"], ligand_comps=["112"], cutoff=4.5)["residue_keys"]
    allo_2g1t, _, rmsd_2g1t = map_holo_residues_to_apo_optimal(
        p_2g1t, ["D"], p_5mo4, ["A"], abl_ay7_holo, a_2g1t, a_5mo4
    )
    assert rmsd_2g1t >= 2.0, f"Expected 2G1T cryptic pocket_rmsd >= 2.0 A, got {rmsd_2g1t}"
    h_2g1t = parse_mmcif_header(p_2g1t)
    entries.append(
        BenchmarkEntry(
            target_id="BCR_ABL1_control_empty_apo",
            tier="tier3_challenge",
            stratum="cryptic",
            archetype="compact_globular",
            uniprot_id="P00519",
            apo_pdb="2G1T",
            apo_chains=["D"],
            apo_cif_path=rel_str(p_2g1t),
            apo_resolution_A=h_2g1t["resolution_A"],
            holo_pdb="5MO4",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_5mo4),
            holo_resolution_A=h_5mo4["resolution_A"],
            allosteric_ligand_comp="AY7",
            orthosteric_residues=ortho_2g1t,
            allosteric_residues=allo_2g1t,
            allosteric_residues_distal=allo_2g1t,
            allosteric_sites=[allo_2g1t] if allo_2g1t else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P00519",
            pocket_rmsd_A=rmsd_2g1t,
            n_residues_apo=len(keys_2g1t),
            is_control=True,
            scope_note=(
                "Leakage-free truly myristoyl-empty apo human P00519 ABL1 kinase control "
                "(2G1T Chain D, 1.80 A X-ray, ZERO MYR/AY7 in C-lobe pocket, unbent alphaI-helix 25.62 deg, "
                "cryptic pocket_rmsd=2.593 A). Isoform IB +19 AA SIFTS offset applies."
            ),
            notes=(
                f"Verified 2G1T nonpolymer entities={all_2g1t_ligs} (zero C-lobe allosteric ligand); "
                f"orthosteric 112 contacts={len(ortho_2g1t)}, mapped AY7 pocket={len(allo_2g1t)}, "
                f"pocket_rmsd={rmsd_2g1t} A (cryptic)."
            ),
        )
    )

    # 2c. BCR-ABL1 Control (b): Kinase-domain-only (242-513) scope ablation on 1OPL
    kd_keys = [k for k in abl_keys if 242 <= int(k.split(":")[1]) <= 513]
    kd_ortho = [k for k in abl_p16 if 242 <= int(k.split(":")[1]) <= 513]
    kd_allo = [k for k in abl_ay7_apo if 242 <= int(k.split(":")[1]) <= 513]
    entries.append(
        BenchmarkEntry(
            target_id="BCR_ABL1_control_kinase_only",
            tier="tier3_challenge",
            stratum="preformed",
            archetype="compact_globular",
            uniprot_id="P00519",
            apo_pdb="1OPL",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_1opl),
            apo_resolution_A=h_1opl["resolution_A"],
            holo_pdb="5MO4",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_5mo4),
            holo_resolution_A=h_5mo4["resolution_A"],
            allosteric_ligand_comp="AY7",
            orthosteric_residues=kd_ortho,
            allosteric_residues=kd_allo,
            allosteric_residues_distal=kd_allo,
            allosteric_sites=[kd_allo] if kd_allo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P00519",
            pocket_rmsd_A=abl_rmsd,
            n_residues_apo=len(kd_keys),
            is_control=True,
            scope_note=(
                "Kinase-domain-only (auth_seq_id 242-513) scope ablation on 1OPL Chain A -> 5MO4 AY7; "
                "SIFTS Isoform IB +19 AA offset (T315I = T334I). "
                "holo_memory_caveat: true — inherits 1OPL MYR-bound alphaI-helix holo-memory; pair with 2G1T."
            ),
            notes=(
                f"holo_memory_caveat=True; kinase-domain slice 242-513 contains {len(kd_keys)} residues; "
                f"orthosteric={len(kd_ortho)}, allosteric={len(kd_allo)}."
            ),
        )
    )

    # 3. Cardiac beta-Myosin Official: 5TBY (Chain A motor 1-780, 775 aa, Tier R3 20 A EM) -> 6C1H
    p_5tby = tier3_dir / "pdb_00005tby.cif"
    p_6c1h = tier3_dir / "pdb_00006c1h.cif"
    _, _, keys_5tby_all = extract_ca_and_sequence(p_5tby, ["A"])
    keys_5tby_motor = [k for k in keys_5tby_all if int(k.split(":")[1]) <= 780]
    p_9i8p = struct_dir / "pdb_00009i8p.cif"
    p_9gz2 = struct_dir / "pdb_00009gz2.cif"
    ortho_9i8p = extract_partner_contacts(p_9i8p, ["A"], ligand_comps=["ADP", "VO4"], cutoff=4.5)["residue_keys"]
    xb2_9gz2_holo = extract_partner_contacts(p_9gz2, ["A"], ligand_comps=["XB2"], cutoff=4.5)["residue_keys"]
    a_5tby, _ = parse_heavy_and_hetatm(p_5tby, ["A"])
    a_9i8p, _ = parse_heavy_and_hetatm(p_9i8p, ["A"])
    a_9gz2, _ = parse_heavy_and_hetatm(p_9gz2, ["A"])
    ortho_5tby_mapped, _, _ = map_holo_residues_to_apo_optimal(
        p_5tby, ["A"], p_9i8p, ["A"], ortho_9i8p, a_5tby, a_9i8p
    )
    ortho_5tby = [k for k in ortho_5tby_mapped if int(k.split(":")[1]) <= 780]
    xb2_5tby_mapped, _, _ = map_holo_residues_to_apo_optimal(
        p_5tby, ["A"], p_9gz2, ["A"], xb2_9gz2_holo, a_5tby, a_9gz2
    )
    lit_relay_conv = {
        k
        for k in keys_5tby_motor
        if (480 <= int(k.split(":")[1]) <= 507) or (708 <= int(k.split(":")[1]) <= 725)
    }
    allo_5tby = sorted(set(xb2_5tby_mapped) | lit_relay_conv, key=lambda x: int(x.split(":")[1]))
    allo_5tby = [k for k in allo_5tby if int(k.split(":")[1]) <= 780 and k not in set(ortho_5tby)]
    h_5tby = parse_mmcif_header(p_5tby)
    h_6c1h = parse_mmcif_header(p_6c1h)
    entries.append(
        BenchmarkEntry(
            target_id="MYH7_official_5TBY",
            tier="tier3_challenge",
            stratum="cryptic",
            archetype="large_multidomain",
            uniprot_id="P12883",
            apo_pdb="5TBY",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_5tby),
            apo_resolution_A=h_5tby["resolution_A"],
            holo_pdb="6C1H",
            holo_chains=["P"],
            holo_cif_path=rel_str(p_6c1h),
            holo_resolution_A=h_6c1h["resolution_A"],
            allosteric_ligand_comp=None,
            orthosteric_residues=ortho_5tby,
            allosteric_residues=allo_5tby,
            allosteric_residues_distal=xb2_5tby_mapped,
            allosteric_sites=[allo_5tby] if allo_5tby else None,
            known_secondary_allosteric_residues=[],
            modulator_class=None,
            homolog_cluster="TIER3:P12883",
            pocket_rmsd_A=None,
            n_residues_apo=len(keys_5tby_motor),
            is_control=False,
            scope_note=(
                "Official Challenge Cardiac beta-Myosin motor domain "
                "(5TBY Chain A 1-780, 775 aa, 20.0 A EM Homology, Tier R3 C-alpha-only guardrail) "
                "-> 6C1H + converter/relay/XB2 sites."
            ),
            notes="DCA/DCC N/A on 5TBY->6C1H; paired mandatorily with Tier R1 atomic human P12883 control 9I8P->9GZ2.",
        )
    )

    # 3b. Cardiac beta-Myosin Control: Tier R1 atomic human P12883 (9I8P -> 9GZ2 XB2)
    _, _, keys_9i8p = extract_ca_and_sequence(p_9i8p, ["A"])
    xb2_9i8p_apo, _, rmsd_9i8p = map_holo_residues_to_apo_optimal(
        p_9i8p, ["A"], p_9gz2, ["A"], xb2_9gz2_holo, a_9i8p, a_9gz2
    )
    assert rmsd_9i8p < 2.0, f"Expected 9I8P preformed PPS pocket_rmsd < 2.0 A, got {rmsd_9i8p}"
    h_9i8p = parse_mmcif_header(p_9i8p)
    h_9gz2 = parse_mmcif_header(p_9gz2)
    rcsb_summary = ", ".join(
        f"{pid}:HTTP{info['http_status']}(res={info.get('resolution_A')},U={info.get('uniprot_ids')})"
        for pid, info in myosin_rcsb.items()
    )
    entries.append(
        BenchmarkEntry(
            target_id="MYH7_control_atomic_9I8P",
            tier="tier3_challenge",
            stratum="preformed",
            archetype="large_multidomain",
            uniprot_id="P12883",
            apo_pdb="9I8P",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_9i8p),
            apo_resolution_A=h_9i8p["resolution_A"],
            holo_pdb="9GZ2",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_9gz2),
            holo_resolution_A=h_9gz2["resolution_A"],
            allosteric_ligand_comp="XB2",
            orthosteric_residues=ortho_9i8p,
            allosteric_residues=xb2_9i8p_apo,
            allosteric_residues_distal=xb2_9i8p_apo,
            allosteric_sites=[xb2_9i8p_apo] if xb2_9i8p_apo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P12883",
            pocket_rmsd_A=rmsd_9i8p,
            n_residues_apo=len(keys_9i8p),
            is_control=True,
            scope_note=(
                "Tier R1 atomic human P12883 PPS control (preformed): drug-free pre-powerstroke 9I8P "
                "(2.60 A X-ray, MgADP.VO4) -> Mavacamten (XB2)-bound 9GZ2 (2.90 A Cryo-EM, exact <=4.5 A contacts, "
                "pocket_rmsd=1.812 A)."
            ),
            notes=(
                f"Live RCSB verification: {rcsb_summary}. Exact 9GZ2 XB2 <=4.5 A contacts ({len(xb2_9gz2_holo)}): "
                f"{xb2_9gz2_holo}; mapped to 9I8P ({len(xb2_9i8p_apo)}), pocket_rmsd={rmsd_9i8p} A (preformed PPS)."
            ),
        )
    )

    # 4. c-Myc / Max (Blind): 1NKP (Chains A+B, 171 aa) with locked pre-strip DNA F-J <= 4.5 A seed
    p_1nkp = tier3_dir / "pdb_00001nkp.cif"
    _, _, keys_1nkp = extract_ca_and_sequence(p_1nkp, ["A", "B"])
    dna_seed_1nkp = extract_partner_contacts(
        p_1nkp, ["A", "B"], partner_chains=["F", "G", "H", "J"], cutoff=4.5
    )["residue_keys"]
    h_1nkp = parse_mmcif_header(p_1nkp)
    entries.append(
        BenchmarkEntry(
            target_id="MYC_MAX_blind_1NKP",
            tier="tier3_challenge",
            stratum="blind",
            archetype="obligate_dimer_ppi",
            uniprot_id="P01106/P61244",
            apo_pdb="1NKP",
            apo_chains=["A", "B"],
            apo_cif_path=rel_str(p_1nkp),
            apo_resolution_A=h_1nkp["resolution_A"],
            holo_pdb=None,
            holo_chains=[],
            holo_cif_path=None,
            holo_resolution_A=None,
            allosteric_ligand_comp=None,
            orthosteric_residues=dna_seed_1nkp,
            allosteric_residues=[],
            allosteric_residues_distal=None,
            allosteric_sites=None,
            known_secondary_allosteric_residues=[],
            modulator_class=None,
            homolog_cluster="TIER3:P01106/P61244",
            pocket_rmsd_A=None,
            n_residues_apo=len(keys_1nkp),
            is_control=False,
            scope_note=(
                "Official Challenge Blind c-Myc/Max heterodimer (1NKP Chains A+B, 171 aa, stripped of E-box DNA F-J; "
                "SIFTS A:897-984->P01106, B:202-284->P61244)."
            ),
            notes=f"Locked pre-strip E-box DNA F-J <=4.5 A heavy-atom orthosteric seed ({len(dna_seed_1nkp)} residues).",
        )
    )

    manifest = TierManifest(
        tier="tier3_challenge",
        version="1.0",
        created_utc=timestamp,
        n_entries=len(entries),
        entries=entries,
    )
    return manifest, myosin_rcsb


def compute_secondary_allosteric_residues(
    cand: dict[str, Any],
    apo_path: Path,
    asd_holos_by_uniprot: dict[str, list[tuple[str, str]]],
    *,
    holo_search_dirs: tuple[Path, ...] = (STRUCT_DIR,),
    max_holos_per_target: int = 6,
) -> list[str]:
    """Gate 8: LIGYSIS-style multi-holo aggregation of secondary allosteric residues onto apo."""
    u = cand["uniprot_id"]
    primary_set = set(cand["allosteric_residues"])
    ortho_set = set(cand["orthosteric_residues"])
    other_holos = asd_holos_by_uniprot.get(u, [])
    if len(other_holos) <= 1:
        return []

    apo_chains = list(cand["apo_chains"])
    apo_atoms, _ = parse_heavy_and_hetatm(apo_path, apo_chains)
    sec_res: set[str] = set()
    checked = 0
    for hpdb, hlig in other_holos:
        if hpdb == cand["holo_pdb"] and hlig == cand["allosteric_ligand_comp"]:
            continue
        hpath: Path | None = None
        fname = f"pdb_0000{hpdb.lower()}.cif"
        for d in holo_search_dirs:
            p = d / fname
            if p.exists() and p.stat().st_size > 1000:
                hpath = p
                break
        if hpath is None:
            continue
        checked += 1
        if checked > max_holos_per_target:
            break
        try:
            hatoms, _ = parse_heavy_and_hetatm(hpath, None)
            h_chs = sorted({k.split(":", 1)[0] for k in hatoms})[:2]
            if not h_chs:
                continue
            h_res = extract_partner_contacts(hpath, h_chs, ligand_comps=[hlig], cutoff=4.5)["residue_keys"]
            if len(h_res) < 4:
                continue
            mapped, _, _ = map_holo_residues_to_apo_optimal(
                apo_path, apo_chains[: len(h_chs)], hpath, h_chs, h_res, apo_atoms, hatoms
            )
            mset = set(mapped)
            if not mset or (mset & ortho_set):
                continue
            jacc = len(mset & primary_set) / max(1, len(mset | primary_set))
            if jacc < 0.30:
                sec_res.update(mset - primary_set)
        except Exception:
            continue
    return sorted(sec_res)


def _to_primary_benchmark_entry(it: dict[str, Any], tier_name: str) -> BenchmarkEntry:
    """Convert a verified v1.0 candidate dictionary into a locked ``BenchmarkEntry``."""
    if len(it["apo_chains"]) >= 2:
        arch = "obligate_dimer_ppi"
    elif it["n_residues_apo"] >= 450:
        arch = "large_multidomain"
    elif it["stratum"] == "cryptic":
        arch = "cryptic_rearranged"
    else:
        arch = "compact_globular"
    method_tag = "Cryo-EM" if it.get("is_cryoem") else "X-ray"
    res_tier = "R2" if (it.get("is_cryoem") and (it["apo_resolution_A"] or 0.0) > 3.5) else "R1"
    return BenchmarkEntry(
        target_id=it["target_id"],
        tier=tier_name,  # type: ignore[arg-type]
        stratum=it["stratum"],  # type: ignore[arg-type]
        archetype=arch,  # type: ignore[arg-type]
        uniprot_id=it["uniprot_id"],
        apo_pdb=it["apo_pdb"],
        apo_chains=it["apo_chains"],
        apo_cif_path=it["apo_cif_path"],
        apo_resolution_A=round(float(it["apo_resolution_A"]), 3),
        holo_pdb=it["holo_pdb"],
        holo_chains=it["holo_chains"],
        holo_cif_path=it["holo_cif_path"],
        holo_resolution_A=round(float(it["holo_resolution_A"]), 3) if it.get("holo_resolution_A") else None,
        allosteric_ligand_comp=it["allosteric_ligand_comp"],
        orthosteric_residues=it["orthosteric_residues"],
        allosteric_residues=it["allosteric_residues"],
        allosteric_residues_distal=it["allosteric_residues"],
        allosteric_sites=it["allosteric_sites"],
        known_secondary_allosteric_residues=it["known_secondary_allosteric_residues"],
        modulator_class=it["modulator_class"],  # type: ignore[arg-type]
        homolog_cluster=it["homolog_cluster"],
        pocket_rmsd_A=it["pocket_rmsd_A"],
        n_residues_apo=it["n_residues_apo"],
        is_control=False,
        scope_note=(
            f"v1.0 Tier {res_tier} ({method_tag}) 8-Gate verified allosteric pair "
            f"(ASD2023; {it['target_gene']}: {it['modulator_name']}; "
            f"modulator_class={it['modulator_class']}; RCSB Assembly 1={it['oligomeric_state']})."
        ),
        notes=(
            f"ortho={it['ortho_pdb']}({it['ortho_lig']}, n={len(it['orthosteric_residues'])}); "
            f"allo={it['holo_pdb']}({it['allosteric_ligand_comp']}, n={len(it['allosteric_residues'])}, "
            f"sites={len(it['allosteric_sites'])}); "
            f"sec_allo_n={len(it['known_secondary_allosteric_residues'])}; "
            f"min_heavy={it['min_heavy_A']} A, centroid={it['centroid_dist_A']} A, "
            f"Kabsch_RMSD={it['pocket_rmsd_A']} A; cluster={it['homolog_cluster']}."
        ),
    )


def build_v1_manifests(
    *,
    candidate_pool_path: Path,
    rigid_negatives_paths: list[Path],
    output_dir: Path = BENCH_DIR,
    struct_dir: Path = STRUCT_DIR,
    cif_search_dirs: tuple[Path, ...] = (),
    asd_holo_index_path: Path | None = None,
    max_rigid_negatives: int = 15,
    max_workers: int = 8,
    allow_download: bool = True,
    skip_rcsb_myosin_check: bool = False,
) -> dict[str, TierManifest]:
    """Run the complete v1.0 8-Gate hourglass manifest builder and SHA-256 lock."""
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)
    struct_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Tier 3 Challenge Manifest (7 entries)
    print("=== Step 1: Building v1.0 Tier 3 Challenge Manifest (7 entries) ===")
    tier3_manifest, myosin_rcsb = build_tier3_manifest(
        now_utc=now_utc,
        struct_dir=struct_dir,
        skip_rcsb_myosin_check=skip_rcsb_myosin_check,
    )
    t3_feats: list[tuple[str, np.ndarray, str]] = []
    for e in tier3_manifest.entries:
        c, s, _ = extract_ca_and_sequence(REPO_ROOT / e.apo_cif_path, e.apo_chains)
        t3_feats.append((e.target_id, c, s))

    # Step 2: Load verified pristine candidate pool and filter against Tier 3
    print("\n=== Step 2: Filtering 8-Gate Candidates against Tier 3 & Pairwise Homology ===")
    pool: list[dict[str, Any]] = json.loads(candidate_pool_path.read_text(encoding="utf-8"))

    asd_holos_by_uniprot: dict[str, list[tuple[str, str]]] = {}
    if asd_holo_index_path is not None and asd_holo_index_path.exists():
        raw_index = json.loads(asd_holo_index_path.read_text(encoding="utf-8"))
        for u, pairs in raw_index.items():
            asd_holos_by_uniprot[u] = [(str(p[0]), str(p[1])) for p in pairs]

    prepared: list[dict[str, Any]] = []
    for cand in pool:
        is_asm1 = bool(cand.get("uses_assembly1_cif", False))
        apo_path = ensure_cif_in_structures(
            cand["apo_pdb"],
            is_asm1=is_asm1,
            struct_dir=struct_dir,
            search_dirs=cif_search_dirs,
            allow_download=allow_download,
        )
        holo_path = ensure_cif_in_structures(
            cand["holo_pdb"],
            is_asm1=False,
            struct_dir=struct_dir,
            search_dirs=cif_search_dirs,
            allow_download=allow_download,
        )
        coords, seq, _ = extract_ca_and_sequence(apo_path, list(cand["apo_chains"]))
        coords0, seq0, _ = extract_ca_and_sequence(apo_path, [cand["apo_chains"][0]])
        cand["apo_cif_path"] = rel_str(apo_path)
        cand["holo_cif_path"] = rel_str(holo_path)
        cand["coords_apo"] = coords
        cand["seq_apo"] = seq
        cand["coords_ch0"] = coords0
        cand["seq_ch0"] = seq0
        prepared.append(cand)

    t3_clean: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        tasks_full = [(i, x["coords_apo"], x["seq_apo"], t3_feats) for i, x in enumerate(prepared)]
        tasks_ch0 = [(i, x["coords_ch0"], x["seq_ch0"], t3_feats) for i, x in enumerate(prepared)]
        leaks_full = dict(ex.map(_check_reference_worker, tasks_full))
        leaks_ch0 = dict(ex.map(_check_reference_worker, tasks_ch0))
        for i, x in enumerate(prepared):
            lk = leaks_full[i] or leaks_ch0[i]
            if lk is None:
                t3_clean.append(x)
            else:
                print(f"  Excluded Tier 3 leak: {x['target_id']} ({x['target_gene']}) -> {lk}")
    print(f"Tier-3-clean pristine candidates: {len(t3_clean)} / {len(prepared)}")

    # Step 3: Gate 6 exact pairwise superfamily + seq/TM clustering -> 1 representative per component
    n = len(t3_clean)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        sfi = set(t3_clean[i].get("cath_chain") or []) | set(t3_clean[i].get("pfam_chain") or [])
        if t3_clean[i].get("target_gene", "").upper().startswith("FBP"):
            sfi.add("FAMILY:FBPASE")
        for j in range(i + 1, n):
            sfj = set(t3_clean[j].get("cath_chain") or []) | set(t3_clean[j].get("pfam_chain") or [])
            if t3_clean[j].get("target_gene", "").upper().startswith("FBP"):
                sfj.add("FAMILY:FBPASE")
            if sfi & sfj:
                G.add_edge(i, j)

    pairs0 = [
        (i, j, t3_clean[i]["coords_ch0"], t3_clean[i]["seq_ch0"], t3_clean[j]["coords_ch0"], t3_clean[j]["seq_ch0"])
        for i in range(n)
        for j in range(i + 1, n)
        if not G.has_edge(i, j)
    ]
    batches0 = [pairs0[k : k + 30] for k in range(0, len(pairs0), 30)]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for elist in ex.map(_check_pair_worker, batches0):
            for i, j in elist:
                G.add_edge(i, j)

    selected: list[dict[str, Any]] = []
    for comp in nx.connected_components(G):
        members = [t3_clean[idx] for idx in comp]
        members.sort(
            key=lambda x: (
                0 if x["n_residues_apo"] <= 1500 else 1,
                0 if x.get("is_cryoem") else 1,
                0 if x["stratum"] == "cryptic" else 1,
                0 if x["modulator_class"] == "synthetic_drug_like" else 1,
                x["apo_resolution_A"] or 9.9,
                x["target_id"],
            )
        )
        best = members[0]
        sf_label = (best.get("cath_chain") or best.get("pfam_chain") or [f"UNIPROT:{best['uniprot_id']}"])[0]
        best["homolog_cluster"] = sf_label
        selected.append(best)

    # Gate 8: Secondary allosteric site masking
    print("\n=== Step 3: Computing LIGYSIS-Style Secondary Allosteric Masks (Gate 8) ===")
    holo_dirs = (struct_dir, *cif_search_dirs)
    for x in selected:
        if "known_secondary_allosteric_residues" not in x or asd_holos_by_uniprot:
            x["known_secondary_allosteric_residues"] = compute_secondary_allosteric_residues(
                x, REPO_ROOT / x["apo_cif_path"], asd_holos_by_uniprot, holo_search_dirs=holo_dirs
            )

    # Gate 7: Deterministic 50/50 stratified 2-way split (tier1_dev vs. tier2_holdout)
    selected.sort(
        key=lambda x: (
            x["stratum"],
            0 if x.get("is_cryoem") else 1,
            x["modulator_class"],
            len(x["apo_chains"]) > 1,
            x["n_residues_apo"],
            x["target_id"],
        )
    )
    dev_items = [x for idx, x in enumerate(selected) if idx % 2 == 0]
    hold_items = [x for idx, x in enumerate(selected) if idx % 2 == 1]

    dev_entries = sorted(
        [_to_primary_benchmark_entry(it, "tier1_dev") for it in dev_items],
        key=lambda e: (e.stratum, e.target_id),
    )
    hold_entries = sorted(
        [_to_primary_benchmark_entry(it, "tier2_holdout") for it in hold_items],
        key=lambda e: (e.stratum, e.target_id),
    )
    tier1_manifest = TierManifest(
        tier="tier1_dev", version="1.0", created_utc=now_utc, n_entries=len(dev_entries), entries=dev_entries
    )
    tier2_manifest = TierManifest(
        tier="tier2_holdout", version="1.0", created_utc=now_utc, n_entries=len(hold_entries), entries=hold_entries
    )

    # Step 4: Auxiliary Rigid Non-Allosteric Negatives
    print("\n=== Step 4: Building aux_rigid_negatives.json ===")
    neg_pool: list[dict[str, Any]] = []
    seen_neg_u: set[str] = set()
    for p in rigid_negatives_paths:
        if p.exists():
            for rec in json.loads(p.read_text(encoding="utf-8")):
                if rec["uniprot_id"] not in seen_neg_u:
                    seen_neg_u.add(rec["uniprot_id"])
                    neg_pool.append(rec)
    neg_pool.sort(key=lambda x: (x.get("n_biolip_organic_ligs", 0), x["median_global_ca_rmsd_A"], x["rep_res_A"]))

    primary_sfs = {e.homolog_cluster for e in dev_entries + hold_entries if e.homolog_cluster}
    primary_feats = t3_feats + [(x["target_id"], x["coords_ch0"], x["seq_ch0"]) for x in selected]
    used_neg_sfs: set[str] = set(primary_sfs)

    neg_prepped = []
    for idx, rec in enumerate(neg_pool):
        cif_path = ensure_cif_in_structures(
            rec["rep_pdb"],
            is_asm1=False,
            struct_dir=struct_dir,
            search_dirs=cif_search_dirs,
            allow_download=allow_download,
        )
        c, s, _ = extract_ca_and_sequence(cif_path, [rec["rep_chain"]])
        neg_prepped.append((idx, rec, cif_path, c, s))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        neg_tasks = [(idx, c, s, primary_feats) for idx, _, _, c, s in neg_prepped]
        neg_leaks = dict(ex.map(_check_reference_worker, neg_tasks))

    neg_entries: list[BenchmarkEntry] = []
    kept_neg_feats: list[tuple[str, np.ndarray, str]] = []
    for idx, rec, cif_path, c, s in neg_prepped:
        if len(neg_entries) >= max_rigid_negatives:
            break
        if neg_leaks.get(idx) is not None:
            continue
        sfs = set(rec.get("cath_chain") or []) | set(rec.get("pfam_chain") or [])
        if sfs and (sfs & used_neg_sfs):
            continue
        if any(_tm_leaks(c, s, kc, ks)[0] for _, kc, ks in kept_neg_feats):
            continue
        used_neg_sfs.update(sfs)
        kept_neg_feats.append((f"NEG_{rec['rep_pdb']}", c, s))
        sf_lbl = (rec.get("cath_chain") or rec.get("pfam_chain") or [f"UNIPROT:{rec['uniprot_id']}"])[0]
        neg_entries.append(
            BenchmarkEntry(
                target_id=f"RIGID_{rec['rep_pdb']}_{rec['uniprot_id']}",
                tier="aux_rigid_negatives",
                stratum="rigid_negative",
                archetype="compact_globular",
                uniprot_id=rec["uniprot_id"],
                apo_pdb=rec["rep_pdb"],
                apo_chains=[rec["rep_chain"]],
                apo_cif_path=rel_str(cif_path),
                apo_resolution_A=round(float(rec["rep_res_A"]), 3),
                holo_pdb=None,
                holo_chains=[],
                holo_cif_path=None,
                holo_resolution_A=None,
                allosteric_ligand_comp=None,
                orthosteric_residues=[],
                allosteric_residues=[],
                allosteric_residues_distal=None,
                allosteric_sites=None,
                known_secondary_allosteric_residues=[],
                modulator_class=None,
                homolog_cluster=sf_lbl,
                pocket_rmsd_A=rec["median_global_ca_rmsd_A"],
                n_residues_apo=len(s),
                is_control=True,
                scope_note=(
                    "Auxiliary rigid monomeric non-allosteric specificity control "
                    f"({rec.get('name') or rec.get('title', '')[:60]}; "
                    f"PDBs={rec.get('total_pdbs') or rec.get('total_pdbs_le2A')}, "
                    f"median_global_Ca_RMSD={rec['median_global_ca_rmsd_A']} A < 0.50 A, "
                    f"ASD=0, BioLiP_organic={rec.get('n_biolip_organic_ligs', 0)})."
                ),
                notes=f"Calibration/false-alarm audit ONLY (excluded from primary PR-AUC/AUROC gates); cluster={sf_lbl}.",
            )
        )
    aux_manifest = TierManifest(
        tier="aux_rigid_negatives", version="1.0", created_utc=now_utc, n_entries=len(neg_entries), entries=neg_entries
    )

    manifests = {
        "tier1_dev": tier1_manifest,
        "tier2_holdout": tier2_manifest,
        "tier3_challenge": tier3_manifest,
        "aux_rigid_negatives": aux_manifest,
    }
    manifest_paths: dict[str, Path] = {}
    for tname, m in manifests.items():
        mp = output_dir / f"{tname}.json"
        mp.write_text(m.model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest_paths[tname] = mp

    # Step 5: Exact Cross-Tier Leakage Audit & SHA-256 Lock
    print("\n=== Step 5: Exact Cross-Tier Leakage Audit (0 Violations) & SHA-256 Lock ===")
    audit = audit_cross_tier_leakage(manifests, max_seq_id=0.30, max_tm_score=0.50, base_dir=REPO_ROOT)
    if myosin_rcsb:
        audit["rcsb_tier3_myosin_verification"] = myosin_rcsb
    (output_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    hashes = {rel_str(mp): compute_sha256(mp) for mp in manifest_paths.values()}
    (output_dir / "manifest_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

    print(
        f"Leakage audit: pairs={audit['n_pairs_checked']}, violations={audit['n_violations']}, "
        f"max_seq_id={audit['max_seq_id']}, max_tm_score={audit['max_tm_score']}, passed={audit['passed']}"
    )
    assert audit["n_violations"] == 0, f"Cross-tier leakage detected: {audit['violations'][:5]}"
    print("\n=== v1.0 MANIFESTS BUILT AND SHA-256 LOCKED SUCCESSFULLY! ===")
    for tname, m in manifests.items():
        n_c = sum(1 for e in m.entries if e.stratum == "cryptic")
        n_p = sum(1 for e in m.entries if e.stratum == "preformed")
        n_em = sum(1 for e in m.entries if "Cryo-EM" in (e.scope_note or ""))
        n_syn = sum(1 for e in m.entries if e.modulator_class == "synthetic_drug_like")
        n_met = sum(1 for e in m.entries if e.modulator_class == "endogenous_metabolite")
        print(
            f"  {tname:20s}: n={m.n_entries:2d} "
            f"(cry={n_c:2d}, pre={n_p:2d}, CryoEM={n_em:2d}, synth={n_syn:2d}, metab={n_met:2d})"
        )
    return manifests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the v1.0 8-Gate manifest builder."""
    parser = argparse.ArgumentParser(
        description=(
            "Build, leakage-audit, and SHA-256 lock the v1.0 8-Gate hourglass benchmark manifests "
            "(tier1_dev, tier2_holdout, tier3_challenge, aux_rigid_negatives)."
        )
    )
    parser.add_argument(
        "--candidate-pool",
        type=Path,
        required=True,
        help="Path to the 8-Gate verified ASD2023 candidate pool JSON.",
    )
    parser.add_argument(
        "--rigid-negatives",
        type=Path,
        nargs="*",
        default=[],
        help="One or more verified rigid monomeric negative candidate JSON files.",
    )
    parser.add_argument(
        "--asd-holo-index",
        type=Path,
        default=None,
        help="Optional JSON mapping UniProt ID -> list of [holo_pdb, allo_ligand] pairs for Gate 8 secondary sites.",
    )
    parser.add_argument(
        "--cif-search-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional local mmCIF cache directories to search before downloading from RCSB (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCH_DIR,
        help="Directory to write manifests, leakage_audit.json, and manifest_hashes.json (default: data/benchmarks).",
    )
    parser.add_argument(
        "--struct-dir",
        type=Path,
        default=STRUCT_DIR,
        help="Directory to store/read benchmark mmCIF files (default: data/benchmarks/structures).",
    )
    parser.add_argument(
        "--max-rigid-negatives",
        type=int,
        default=15,
        help="Maximum number of superfamily-unique rigid negatives to retain (default: 15).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker processes for TM-score / sequence-identity clustering (default: 8).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading missing mmCIF files from RCSB.",
    )
    parser.add_argument(
        "--skip-rcsb-myosin-check",
        action="store_true",
        help="Skip live RCSB metadata query for Tier 3 myosin candidates.",
    )
    parser.add_argument(
        "--write-locked",
        action="store_true",
        help="Required safety flag to allow overwriting the locked manifests in data/benchmarks/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    out_dir = args.output_dir.resolve()
    if out_dir == BENCH_DIR.resolve() and not args.write_locked:
        print(
            "Refusing to overwrite SHA-256 locked manifests in data/benchmarks/ without --write-locked "
            "(or pass an alternate --output-dir).",
            file=sys.stderr,
        )
        return 2
    build_v1_manifests(
        candidate_pool_path=args.candidate_pool.resolve(),
        rigid_negatives_paths=[p.resolve() for p in args.rigid_negatives],
        output_dir=out_dir,
        struct_dir=args.struct_dir.resolve(),
        cif_search_dirs=tuple(p.resolve() for p in args.cif_search_dir),
        asd_holo_index_path=args.asd_holo_index.resolve() if args.asd_holo_index else None,
        max_rigid_negatives=args.max_rigid_negatives,
        max_workers=args.workers,
        allow_download=not args.no_download,
        skip_rcsb_myosin_check=args.skip_rcsb_myosin_check,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
