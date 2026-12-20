"""Zero-Leakage Empirical Allostery Atlas on v1.3 tier1_dev.

Strictly operates on ``data/benchmarks/tier1_dev.json`` (preformed + cryptic;
X-ray + Cryo-EM; 100% superfamily-unique intact biological assemblies).
NEVER reads ``tier2_holdout.json`` or ``tier3_challenge.json``.

Computes a 4-way comparative biophysical, chemical, structural, and dynamic atlas:
1. Distal Allosteric Site (``allosteric_residues_distal``)
2. Orthosteric Active Site (``orthosteric_residues``)
3. Control 2A Matched Non-Allosteric Surface Decoys (20 deterministic BFS patches via
   ``evalpipe.controls.negative_control_2a_matched_surface_patches``)
4. Buried Core (rSASA < 0.10) & Non-Site Background

Stratified by Preformed vs. Cryptic, with:
- Amino-acid chemistry & heavy-atom interaction densities (H-bond, salt-bridge,
  hydrophobic, aromatic pi, cation-pi, total non-covalent degree)
- Shrake-Rupley rSASA, burial (ca_neighbors_10a), packing & contact order
- Tier R1 X-ray B-factor z-scores (apo, holo, delta z_B; disabled when b_factor_valid=False)
- Live UniProt, InterPro, AlphaFold DB pLDDT/PAE, RCSB PDB, STRING, and Reactome lookups
- Local contact-energy heterogeneity & static-apo frustration proxy (decoy-contact z-score +
  buried polar/charged fraction)
- Exact Kirchhoff / GNM 1-body compliance L_jj+(beta) & thermal sensitivity dw/d(beta)
- 2-body edge-to-edge transfer-current propensity M = (1/2) W B^T L^+ B, GNM cross-correlation
  to orthosteric site, weighted shortest-path & effective resistance to active site
- Apo -> Holo remodeling (Kabsch C-alpha delta RMSD, delta rSASA, delta z_B, contact gain/loss,
  and bidirectional orthosteric site remodeling, supporting multi-chain & symmetry-mate assemblies)
- Paired Wilcoxon signed-rank tests, Mann-Whitney U tests, and Cliff's delta effect sizes
- Nomination of 2 representative monomeric Tier R1 X-ray 3D exemplars (1 preformed, 1 cryptic)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import networkx as nx
import numpy as np
from scipy import stats

from evalpipe import DATASET_VERSION
from evalpipe.controls import negative_control_2a_matched_surface_patches
from evalpipe.hygiene import (
    AA_AROMATIC_RESIDUES,
    AA_HYDROPHOBIC_RESIDUES,
    AA_NEG_RESIDUES,
    AA_POLAR_RESIDUES,
    AA_POS_RESIDUES,
    AROMATIC_RING_ATOMS,
    CATION_PI_ATOMS,
    NEG_CHARGED_ATOMS,
    NONPOLAR_CARBONS,
    POS_CHARGED_ATOMS,
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.manifests import AA3_TO_1, align_sequences_nw, entry_seq_bounds, kabsch_weighted
from evalpipe.models import BenchmarkEntry
from evalpipe.stats import cliffs_delta

ROOT = Path(__file__).resolve().parent.parent
TIER1_MANIFEST = ROOT / "data/benchmarks/tier1_dev.json"
OUTPUT_JSON = ROOT / "data/structures/tier1_allostery_atlas.json"

HTTP_TIMEOUT = 15.0
USER_AGENT = "AllostericSites-Atlas/1.0 (https://github.com/allosteric-sites)"


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _safe_mean(arr: np.ndarray | list[float]) -> float | None:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size > 0 else None


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    mu = float(np.mean(a))
    sd = float(np.std(a))
    if not math.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(a)
    return (a - mu) / sd


def _round_payload_floats(obj: Any, *, digits: int = 6) -> Any:
    """Recursively round floats to ``digits`` decimals (or significant digits for ``|x| < 1e-4``).

    Preserves ``bool``, ``int``, ``None``, and string values verbatim and rejects
    non-finite floats (``NaN`` / ``Inf``) with ``ValueError`` for strict RFC-8259 JSON.
    """
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered in atlas payload: {val!r}")
        if val == 0.0:
            return 0.0
        if abs(val) < 1e-4:
            return float(f"{val:.{digits}g}")
        rounded = round(val, digits)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, dict):
        return {k: _round_payload_floats(v, digits=digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_payload_floats(v, digits=digits) for v in obj]
    if isinstance(obj, tuple):
        return [_round_payload_floats(v, digits=digits) for v in obj]
    return obj


def _classify_residue_bonds(struct: CleanedStructure, gbundle: GraphBundle) -> dict[str, np.ndarray]:
    """Compute per-residue heavy-atom non-covalent bond counts by chemical type.

    Uses the exact chemical cutoffs from ``evalpipe.hygiene`` so every edge count
    is consistent with the evaluation harness structural physics layer.
    """
    n = len(struct.residues)
    hbond = np.zeros(n, dtype=float)
    salt = np.zeros(n, dtype=float)
    hydrophobic = np.zeros(n, dtype=float)
    aromatic = np.zeros(n, dtype=float)
    cation_pi = np.zeros(n, dtype=float)
    total_nc = np.zeros(n, dtype=float)

    polars: list[np.ndarray] = []
    pos_atoms: list[np.ndarray] = []
    neg_atoms: list[np.ndarray] = []
    hydro_atoms: list[np.ndarray] = []
    arom_atoms: list[np.ndarray] = []
    catpi_atoms: list[np.ndarray] = []

    for i, res in enumerate(struct.residues):
        comp = res.comp
        atoms = struct.heavy_atoms_by_idx[i]
        p_xyz, pos_xyz, neg_xyz, hy_xyz, ar_xyz, cp_xyz = [], [], [], [], [], []
        pos_set = POS_CHARGED_ATOMS.get(comp, frozenset())
        neg_set = NEG_CHARGED_ATOMS.get(comp, frozenset())
        hy_set = NONPOLAR_CARBONS.get(comp, frozenset())
        ar_set = AROMATIC_RING_ATOMS.get(comp, frozenset())
        cp_set = CATION_PI_ATOMS.get(comp, frozenset())
        for aname, elem, xyz in atoms:
            if elem in ("N", "O"):
                p_xyz.append(xyz)
            if aname in pos_set:
                pos_xyz.append(xyz)
            if aname in neg_set:
                neg_xyz.append(xyz)
            if aname in hy_set:
                hy_xyz.append(xyz)
            if aname in ar_set:
                ar_xyz.append(xyz)
            if aname in cp_set:
                cp_xyz.append(xyz)
        polars.append(np.asarray(p_xyz, dtype=float) if p_xyz else np.empty((0, 3)))
        pos_atoms.append(np.asarray(pos_xyz, dtype=float) if pos_xyz else np.empty((0, 3)))
        neg_atoms.append(np.asarray(neg_xyz, dtype=float) if neg_xyz else np.empty((0, 3)))
        hydro_atoms.append(np.asarray(hy_xyz, dtype=float) if hy_xyz else np.empty((0, 3)))
        arom_atoms.append(np.asarray(ar_xyz, dtype=float) if ar_xyz else np.empty((0, 3)))
        catpi_atoms.append(np.asarray(cp_xyz, dtype=float) if cp_xyz else np.empty((0, 3)))

    def _min_dist(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape[0] == 0 or b.shape[0] == 0:
            return float("inf")
        diff = a[:, None, :] - b[None, :, :]
        return float(np.sqrt(np.min(np.einsum("ijk,ijk->ij", diff, diff))))

    iu, iv = np.where(np.triu(gbundle.noncovalent_mask, k=1))
    for i, j in zip(iu, iv):
        total_nc[i] += 1.0
        total_nc[j] += 1.0
        if _min_dist(polars[i], polars[j]) <= 3.5:
            hbond[i] += 1.0
            hbond[j] += 1.0
        if _min_dist(pos_atoms[i], neg_atoms[j]) <= 4.0 or _min_dist(neg_atoms[i], pos_atoms[j]) <= 4.0:
            salt[i] += 1.0
            salt[j] += 1.0
        if _min_dist(hydro_atoms[i], hydro_atoms[j]) <= 4.5:
            hydrophobic[i] += 1.0
            hydrophobic[j] += 1.0
        if _min_dist(arom_atoms[i], arom_atoms[j]) <= 5.5:
            aromatic[i] += 1.0
            aromatic[j] += 1.0
        if _min_dist(catpi_atoms[i], arom_atoms[j]) <= 5.5 or _min_dist(arom_atoms[i], catpi_atoms[j]) <= 5.5:
            cation_pi[i] += 1.0
            cation_pi[j] += 1.0

    return {
        "hbond_deg": hbond,
        "salt_deg": salt,
        "hydrophobic_deg": hydrophobic,
        "aromatic_deg": aromatic,
        "cation_pi_deg": cation_pi,
        "total_nc_deg": total_nc,
    }


def _compute_contact_order_and_frustration(
    struct: CleanedStructure,
    gbundle: GraphBundle,
) -> dict[str, np.ndarray]:
    """Compute per-residue local contact order, contact-energy heterogeneity, and frustration proxy.

    Static-apo frustration proxy (Ferreiro/Wolynes-inspired):
    - ``contact_energy_mean``: mean incident non-covalent eps_ij (more negative = stronger/favorable)
    - ``contact_energy_std``: SD of incident non-covalent eps_ij (chemical heterogeneity)
    - ``frustration_proxy_z``: z-score of residue's mean non-covalent contact energy relative to
      the protein's non-covalent edge energy distribution (higher positive = more frustrated /
      energetically weaker than typical native contacts; strongly negative = minimally frustrated core)
    - ``buried_polar_flag``: 1.0 if residue is polar/charged and buried (rSASA < 0.15), else 0.0
    """
    n = len(struct.residues)
    nc_mask = gbundle.noncovalent_mask
    eps = gbundle.eps_matrix

    iu, iv = np.where(np.triu(nc_mask, k=1))
    all_nc_eps = eps[iu, iv] if iu.size > 0 else np.array([0.0])
    global_eps_mean = float(np.mean(all_nc_eps))
    global_eps_sd = float(np.std(all_nc_eps))
    if global_eps_sd < 1e-9:
        global_eps_sd = 1.0

    mean_seq_sep = np.zeros(n, dtype=float)
    long_range_frac = np.zeros(n, dtype=float)
    eps_mean = np.zeros(n, dtype=float)
    eps_std = np.zeros(n, dtype=float)
    frust_z = np.zeros(n, dtype=float)
    buried_polar = np.zeros(n, dtype=float)

    for i, res in enumerate(struct.residues):
        nbrs = np.where(nc_mask[i])[0]
        if nbrs.size > 0:
            seps = []
            for j in nbrs:
                if struct.residues[j].chain == res.chain:
                    seps.append(abs(struct.residues[j].auth_seq_id - res.auth_seq_id))
                else:
                    seps.append(50)
            seps_arr = np.asarray(seps, dtype=float)
            mean_seq_sep[i] = float(np.mean(seps_arr))
            long_range_frac[i] = float(np.mean(seps_arr >= 12.0))
            e_vals = eps[i, nbrs]
            eps_mean[i] = float(np.mean(e_vals))
            eps_std[i] = float(np.std(e_vals))
            frust_z[i] = (eps_mean[i] - global_eps_mean) / global_eps_sd
        else:
            eps_mean[i] = 0.0
            eps_std[i] = 0.0
            frust_z[i] = (0.0 - global_eps_mean) / global_eps_sd

        is_polar_charged = res.comp in (AA_POLAR_RESIDUES | AA_POS_RESIDUES | AA_NEG_RESIDUES)
        if is_polar_charged and float(struct.rsasa_array[i]) < 0.15:
            buried_polar[i] = 1.0

    return {
        "mean_seq_sep": mean_seq_sep,
        "long_range_frac": long_range_frac,
        "contact_energy_mean": eps_mean,
        "contact_energy_std": eps_std,
        "frustration_proxy_z": frust_z,
        "buried_polar_flag": buried_polar,
    }


def _compute_kirchhoff_and_coupling(
    struct: CleanedStructure,
    gbundle_b05: GraphBundle,
    gbundle_b10: GraphBundle,
    gbundle_b20: GraphBundle,
    ortho_indices: list[int],
) -> dict[str, np.ndarray]:
    """Compute Kirchhoff/GNM 1-body compliance, thermal sensitivity, and 2-body coupling to ortho.

    Exact MD-free statistical-mechanical quantities:
    1. 1-body compliance L_jj+(beta) at beta in {0.5, 1.0, 2.0} and z(L_jj+).
    2. Thermal sensitivity:
       - ``dw_dbeta_norm``: sum_k |eps_jk| w_jk / sum_k w_jk at beta=1.0
       - ``comp_thermal_shift``: (L_jj+(2.0) - L_jj+(0.5)) / max(L_jj+(0.5), 1e-12)
    3. 2-body bond-to-bond transfer-current propensity M = (1/2) W B^T L^+ B (Amor & Barahona 2016)
       seeded at all edges incident to ``ortho_indices``.
    4. 2-body GNM cross-correlation |L_ij+| / sqrt(L_ii+ L_jj+) averaged over orthosteric residues.
    5. Effective resistance R(j, ortho) and weighted shortest-path length to orthosteric site.
    """
    n = len(struct.residues)
    ortho_arr = np.asarray(sorted(set(ortho_indices)), dtype=int)

    def _laplacian_pinv(w_mat: np.ndarray) -> np.ndarray:
        deg = np.sum(w_mat, axis=1)
        lap = np.diag(deg) - w_mat
        evals, evecs = np.linalg.eigh(lap)
        inv_evals = np.where(evals > 1e-9, 1.0 / evals, 0.0)
        return (evecs * inv_evals) @ evecs.T

    lpinv_05 = _laplacian_pinv(gbundle_b05.weight_matrix)
    lpinv_10 = _laplacian_pinv(gbundle_b10.weight_matrix)
    lpinv_20 = _laplacian_pinv(gbundle_b20.weight_matrix)

    comp_05 = np.diag(lpinv_05).copy()
    comp_10 = np.diag(lpinv_10).copy()
    comp_20 = np.diag(lpinv_20).copy()

    w10 = gbundle_b10.weight_matrix
    eps10 = gbundle_b10.eps_matrix
    w_sum = np.maximum(np.sum(w10, axis=1), 1e-12)
    dw_dbeta_abs = np.sum(np.abs(eps10) * w10, axis=1)
    dw_dbeta_norm = dw_dbeta_abs / w_sum
    comp_thermal_shift = (comp_20 - comp_05) / np.maximum(comp_05, 1e-12)

    eu, ev = np.where(np.triu(w10 > 0.0, k=1))
    ew = w10[eu, ev]
    ortho_set = set(ortho_indices)
    src_mask = np.array([(int(u) in ortho_set or int(v) in ortho_set) for u, v in zip(eu, ev)], dtype=bool)
    src_u = eu[src_mask]
    src_v = ev[src_mask]
    src_w = ew[src_mask]

    propensity_res = np.zeros(n, dtype=float)
    if src_u.size > 0 and eu.size > 0:
        v_mat = 0.5 * (lpinv_10[:, src_u] - lpinv_10[:, src_v]) * src_w[None, :]
        edge_prop = ew * np.sum(np.abs(v_mat[eu, :] - v_mat[ev, :]), axis=1)
        np.add.at(propensity_res, eu, 0.5 * edge_prop)
        np.add.at(propensity_res, ev, 0.5 * edge_prop)
        tot_p = float(np.sum(propensity_res))
        if tot_p > 1e-12:
            propensity_res = propensity_res / tot_p

    gnm_corr = np.zeros(n, dtype=float)
    eff_res = np.zeros(n, dtype=float)
    if ortho_arr.size > 0:
        denom = np.sqrt(np.maximum(comp_10[:, None] * comp_10[None, ortho_arr], 1e-15))
        corr_mat = np.abs(lpinv_10[:, ortho_arr]) / denom
        gnm_corr = np.mean(corr_mat, axis=1)
        r_mat = comp_10[:, None] + comp_10[None, ortho_arr] - 2.0 * lpinv_10[:, ortho_arr]
        eff_res = np.mean(r_mat, axis=1)

    g = nx.Graph()
    g.add_nodes_from(range(n))
    for u, v, w_val in zip(eu, ev, ew):
        g.add_edge(int(u), int(v), cost=float(1.0 / max(w_val, 1e-12)))

    sp_dist = np.full(n, np.nan, dtype=float)
    if ortho_arr.size > 0:
        lengths = nx.multi_source_dijkstra_path_length(g, [int(x) for x in ortho_arr], weight="cost")
        for node, dist in lengths.items():
            sp_dist[int(node)] = float(dist)
        finite_sp = sp_dist[np.isfinite(sp_dist)]
        if finite_sp.size > 0:
            sp_dist = np.where(np.isfinite(sp_dist), sp_dist, float(np.max(finite_sp)))
        else:
            sp_dist = np.zeros(n, dtype=float)

    if ortho_arr.size > 0:
        min_ca_ortho = np.min(struct.ca_dmat[:, ortho_arr], axis=1)
    else:
        min_ca_ortho = np.zeros(n, dtype=float)

    return {
        "compliance_b05": comp_05,
        "compliance_b10": comp_10,
        "compliance_b20": comp_20,
        "z_compliance_b10": _zscore(comp_10),
        "dw_dbeta_norm": dw_dbeta_norm,
        "comp_thermal_shift": comp_thermal_shift,
        "bond_propensity": propensity_res,
        "z_bond_propensity": _zscore(propensity_res),
        "gnm_corr_ortho": gnm_corr,
        "eff_res_ortho": eff_res,
        "shortest_path_ortho": sp_dist,
        "min_ca_dist_ortho": min_ca_ortho,
    }


def _align_chain_pair(
    apo_res: list[tuple[int, Any]],
    holo_res: list[tuple[int, Any]],
    apo_coords: np.ndarray,
    holo_coords: np.ndarray,
) -> tuple[float, float, list[int], list[int]] | None:
    """Align one apo chain against one holo chain via NW + dominant auth_seq_id offset tie-break.

    Rejects non-homologous hetero-partner chains (sequence identity < 0.70).
    """
    aseq = "".join(AA3_TO_1.get(r.comp, "X") for _, r in apo_res)
    hseq = "".join(AA3_TO_1.get(r.comp, "X") for _, r in holo_res)
    if len(aseq) < 10 or len(hseq) < 10:
        return None
    pairs, _ = align_sequences_nw(
        aseq,
        hseq,
        match_score=2,
        mismatch_score=-2,
        gap_open=-4,
        gap_extend=-1,
    )
    if len(pairs) < 10:
        return None
    n_ident = sum(1 for i, j in pairs if aseq[i] == hseq[j])
    sid = n_ident / float(max(1, min(len(aseq), len(hseq))))
    if sid < 0.70:
        return None

    offset_counts: dict[int, int] = {}
    for i, j in pairs:
        if aseq[i] == hseq[j] and apo_res[i][1].ins_code == holo_res[j][1].ins_code:
            delta = apo_res[i][1].auth_seq_id - holo_res[j][1].auth_seq_id
            offset_counts[delta] = offset_counts.get(delta, 0) + 1

    pair_map: dict[int, int] = {apo_res[i][0]: holo_res[j][0] for i, j in pairs}
    if n_ident > 0 and offset_counts:
        dom_delta, dom_cnt = max(offset_counts.items(), key=lambda kv: kv[1])
        if dom_cnt / float(n_ident) >= 0.80:
            h_by_key = {(r.auth_seq_id, r.ins_code): (idx, r.comp) for idx, r in holo_res}
            for a_idx, ar in apo_res:
                cand = h_by_key.get((ar.auth_seq_id - dom_delta, ar.ins_code))
                if cand is not None and cand[1] == ar.comp:
                    pair_map[a_idx] = cand[0]

    a_ids = sorted(pair_map.keys())
    h_ids = [pair_map[a] for a in a_ids]
    ap = apo_coords[a_ids]
    hp = holo_coords[h_ids]
    rot, trans = kabsch_weighted(hp, ap)
    ha = hp @ rot.T + trans
    rmsd = float(np.sqrt(np.mean(np.sum((ha - ap) ** 2, axis=1))))
    return sid, rmsd, a_ids, h_ids


def _compute_apo_holo_remodeling(
    apo_struct: CleanedStructure,
    apo_gbundle: GraphBundle,
    holo_cif_path: Path,
    apo_chains: list[str],
    holo_chains: list[str],
    *,
    holo_resolution_A: float | None = None,
) -> dict[str, Any]:
    """Align homologous holo chains onto apo via NW + per-chain Kabsch alignment.

    Handles numbering offsets (e.g., 5J71 -> 2BU5), hetero-oligomeric complexes
    (e.g., 9FJF -> 5LVX, 8JXS -> 7LJC), and symmetry-mate Assembly 1 oligomers
    (e.g., 1A8I, 1U7C, 5J71) without cross-protein mismatches or rigid-body artifacts.
    """
    holo_struct = load_and_clean_structure(
        holo_cif_path,
        chains=holo_chains,
        fallback_resolution_A=holo_resolution_A,
    )
    holo_gbundle = build_structural_graph(holo_struct, beta=1.0)

    apo_by_ch = {c: [(i, r) for i, r in enumerate(apo_struct.residues) if r.chain == c] for c in apo_chains}
    holo_by_ch = {c: [(j, r) for j, r in enumerate(holo_struct.residues) if r.chain == c] for c in holo_chains}

    n_apo = len(apo_struct.residues)
    delta_rmsd = np.full(n_apo, np.nan, dtype=float)
    delta_rsasa = np.full(n_apo, np.nan, dtype=float)
    delta_zb = np.full(n_apo, np.nan, dtype=float)
    contact_gain = np.full(n_apo, np.nan, dtype=float)
    contact_loss = np.full(n_apo, np.nan, dtype=float)
    contact_net = np.full(n_apo, np.nan, dtype=float)
    both_bfac_valid = bool(apo_struct.b_factor_valid and holo_struct.b_factor_valid)

    all_disp: list[float] = []
    total_matched = 0
    for ac in apo_chains:
        ares = apo_by_ch.get(ac, [])
        if len(ares) < 10:
            continue
        base_ac = ac.split("-", 1)[0]
        cands: list[tuple[int, float, float, str, list[int], list[int]]] = []
        for hc in holo_chains:
            hres = holo_by_ch.get(hc, [])
            aligned = _align_chain_pair(ares, hres, apo_struct.ca_coords, holo_struct.ca_coords)
            if aligned is None:
                continue
            sid, rmsd, a_ids, h_ids = aligned
            ch_rank = 0 if hc == ac else (1 if hc == base_ac else 2)
            cands.append((ch_rank, -sid, rmsd, hc, a_ids, h_ids))
        if not cands:
            continue
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        _, _, _, _, matched_apo, matched_holo = cands[0]

        total_matched += len(matched_apo)
        apo_pts = apo_struct.ca_coords[matched_apo]
        holo_pts = holo_struct.ca_coords[matched_holo]
        rot, trans = kabsch_weighted(holo_pts, apo_pts)
        holo_aligned = holo_pts @ rot.T + trans
        disp = np.linalg.norm(holo_aligned - apo_pts, axis=1)
        all_disp.extend(float(x) for x in disp)

        apo_to_holo = dict(zip(matched_apo, matched_holo))
        holo_to_apo = dict(zip(matched_holo, matched_apo))
        for k, (a_idx, h_idx) in enumerate(zip(matched_apo, matched_holo)):
            delta_rmsd[a_idx] = float(disp[k])
            delta_rsasa[a_idx] = float(holo_struct.rsasa_array[h_idx] - apo_struct.rsasa_array[a_idx])
            if both_bfac_valid:
                delta_zb[a_idx] = float(holo_struct.z_b_array[h_idx] - apo_struct.z_b_array[a_idx])

            apo_nbrs = {int(x) for x in np.where(apo_gbundle.noncovalent_mask[a_idx])[0] if int(x) in apo_to_holo}
            holo_nbrs = {
                holo_to_apo[int(y)] for y in np.where(holo_gbundle.noncovalent_mask[h_idx])[0] if int(y) in holo_to_apo
            }
            gained = len(holo_nbrs - apo_nbrs)
            lost = len(apo_nbrs - holo_nbrs)
            contact_gain[a_idx] = float(gained)
            contact_loss[a_idx] = float(lost)
            contact_net[a_idx] = float(gained - lost)

    global_rmsd = float(np.sqrt(np.mean(np.square(all_disp)))) if all_disp else None

    return {
        "n_matched_residues": total_matched,
        "global_ca_rmsd_A": global_rmsd,
        "holo_b_factor_valid": bool(holo_struct.b_factor_valid),
        "delta_rmsd": delta_rmsd,
        "delta_rsasa": delta_rsasa,
        "delta_zb": delta_zb,
        "contact_gain": contact_gain,
        "contact_loss": contact_loss,
        "contact_net": contact_net,
    }


def _parse_alphafold_plddt(cif_text: str) -> dict[int, float]:
    """Parse per-residue CA pLDDT from an AlphaFold DB mmCIF using header column indices."""
    lines = cif_text.splitlines()
    plddt_map: dict[int, float] = {}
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
                i_seq = idx.get("_atom_site.label_seq_id", idx.get("_atom_site.auth_seq_id"))
                i_b = idx.get("_atom_site.B_iso_or_equiv")
                if None in (i_atm, i_seq, i_b):
                    break
                ncols = len(cols)
                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln == "loop_" or ln.startswith(("#", "_", "data_")):
                        break
                    i += 1
                    parts = ln.split()
                    if len(parts) < ncols:
                        continue
                    if i_grp is not None and parts[i_grp] != "ATOM":
                        continue
                    if parts[i_atm] != "CA":
                        continue
                    try:
                        plddt_map[int(parts[i_seq])] = float(parts[i_b])
                    except ValueError:
                        continue
                break
        i += 1
    return plddt_map


def _fetch_live_annotations(uniprot_id: str, apo_pdb: str, client: httpx.Client) -> dict[str, Any]:
    """Fetch live UniProt, InterPro, AlphaFold DB pLDDT/PAE, RCSB PDB, STRING, and Reactome."""
    ann: dict[str, Any] = {
        "uniprot_id": uniprot_id,
        "protein_name": None,
        "organism": None,
        "taxon_id": None,
        "ec_numbers": [],
        "seq_length": None,
        "interpro_domains": [],
        "rcsb_method": None,
        "rcsb_oligomer": None,
        "alphafold_available": False,
        "alphafold_mean_plddt": None,
        "alphafold_plddt_by_seq": {},
        "alphafold_pae_mean": None,
        "string_partner_count": None,
        "reactome_pathway_count": None,
    }

    # 1. UniProt REST
    try:
        r = client.get(f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json", timeout=HTTP_TIMEOUT)
        if r.status_code == 200:
            u = r.json()
            rec_name = u.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value")
            if not rec_name:
                sub = u.get("proteinDescription", {}).get("submissionNames", [])
                if sub:
                    rec_name = sub[0].get("fullName", {}).get("value")
            ann["protein_name"] = rec_name
            ann["organism"] = u.get("organism", {}).get("scientificName")
            ann["taxon_id"] = u.get("organism", {}).get("taxonId")
            ann["seq_length"] = u.get("sequence", {}).get("length")
            ecs = [
                ec.get("value")
                for ec in u.get("proteinDescription", {}).get("recommendedName", {}).get("ecNumbers", [])
                if ec.get("value")
            ]
            ann["ec_numbers"] = ecs
            ipros = []
            reactomes = []
            for xref in u.get("uniProtKBCrossReferences", []):
                db = xref.get("database")
                if db == "InterPro":
                    props = {p["key"]: p["value"] for p in xref.get("properties", []) if "key" in p and "value" in p}
                    ipros.append({"id": xref.get("id"), "name": props.get("EntryName", "")})
                elif db == "Reactome":
                    reactomes.append(xref.get("id"))
            ann["interpro_domains"] = ipros[:12]
            ann["reactome_pathway_count"] = len(set(reactomes))
    except Exception:
        pass

    # 2. RCSB PDB entry metadata (plus polymer entity fallback when UniProt entry is inactive)
    try:
        r = client.get(f"https://data.rcsb.org/rest/v1/core/entry/{apo_pdb.upper()}", timeout=HTTP_TIMEOUT)
        if r.status_code == 200:
            d = r.json()
            exptl = d.get("exptl", [{}])
            ann["rcsb_method"] = exptl[0].get("method") if exptl else None
            info = d.get("rcsb_entry_info", {})
            ann["rcsb_oligomer"] = info.get("assembly_count")
            if not ann["protein_name"]:
                rp = client.get(
                    f"https://data.rcsb.org/rest/v1/core/polymer_entity/{apo_pdb.upper()}/1",
                    timeout=HTTP_TIMEOUT,
                )
                if rp.status_code == 200:
                    pe = rp.json()
                    ann["protein_name"] = pe.get("rcsb_polymer_entity", {}).get("pdbx_description")
                    orgs = pe.get("rcsb_entity_source_organism") or []
                    if orgs and not ann["organism"]:
                        ann["organism"] = orgs[0].get("ncbi_scientific_name")
                        ann["taxon_id"] = orgs[0].get("ncbi_taxonomy_id")
                if not ann["protein_name"]:
                    ann["protein_name"] = (d.get("struct") or {}).get("title")
    except Exception:
        pass

    # 3. AlphaFold DB API (pLDDT + PAE summary)
    try:
        r = client.get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}", timeout=HTTP_TIMEOUT)
        if r.status_code == 200:
            entries = r.json()
            if isinstance(entries, list) and entries:
                af = entries[0]
                ann["alphafold_available"] = True
                cif_url = af.get("cifUrl")
                pae_url = af.get("paeDocUrl")
                if cif_url:
                    rc = client.get(cif_url, timeout=HTTP_TIMEOUT)
                    if rc.status_code == 200:
                        plddt_map = _parse_alphafold_plddt(rc.text)
                        if plddt_map:
                            ann["alphafold_plddt_by_seq"] = plddt_map
                            ann["alphafold_mean_plddt"] = float(np.mean(list(plddt_map.values())))
                if pae_url:
                    rp = client.get(pae_url, timeout=HTTP_TIMEOUT)
                    if rp.status_code == 200:
                        pdata = rp.json()
                        if isinstance(pdata, list) and pdata and "predicted_aligned_error" in pdata[0]:
                            pae_mat = np.asarray(pdata[0]["predicted_aligned_error"], dtype=float)
                            ann["alphafold_pae_mean"] = float(np.mean(pae_mat))
    except Exception:
        pass

    # 4. STRING interaction partner count (high-confidence >= 700)
    try:
        taxon = ann.get("taxon_id")
        if taxon:
            r = client.get(
                "https://string-db.org/api/json/interaction_partners",
                params={"identifiers": uniprot_id, "species": taxon, "required_score": 700, "limit": 50},
                timeout=HTTP_TIMEOUT,
            )
            if r.status_code == 200:
                partners = r.json()
                if isinstance(partners, list):
                    ann["string_partner_count"] = len(partners)
    except Exception:
        pass

    return ann


def _region_metrics(
    indices: list[int],
    struct: CleanedStructure,
    bonds: dict[str, np.ndarray],
    co_frust: dict[str, np.ndarray],
    kirch: dict[str, np.ndarray],
    remod: dict[str, Any],
    plddt_by_seq: dict[int, float],
) -> dict[str, float | int | None]:
    """Aggregate all physicochemical, geometric, dynamic, and remodeling features over a residue set."""
    idx = np.asarray(sorted(set(indices)), dtype=int)
    if idx.size == 0:
        return {"n_residues": 0}

    comps = [struct.residues[i].comp for i in idx]
    n_res = len(comps)
    hydro_frac = sum(c in AA_HYDROPHOBIC_RESIDUES for c in comps) / n_res
    charged_frac = sum(c in (AA_POS_RESIDUES | AA_NEG_RESIDUES) for c in comps) / n_res
    pos_frac = sum(c in AA_POS_RESIDUES for c in comps) / n_res
    neg_frac = sum(c in AA_NEG_RESIDUES for c in comps) / n_res
    polar_frac = sum(c in AA_POLAR_RESIDUES for c in comps) / n_res
    arom_frac = sum(c in AA_AROMATIC_RESIDUES for c in comps) / n_res
    gly_pro_frac = sum(c in ("GLY", "PRO") for c in comps) / n_res
    gly_frac = sum(c == "GLY" for c in comps) / n_res
    pro_frac = sum(c == "PRO" for c in comps) / n_res

    rsasa = struct.rsasa_array[idx]
    plddt_vals = [
        plddt_by_seq[struct.residues[i].auth_seq_id] for i in idx if struct.residues[i].auth_seq_id in plddt_by_seq
    ]

    return {
        "n_residues": int(n_res),
        "hydrophobic_aa_frac": float(hydro_frac),
        "charged_aa_frac": float(charged_frac),
        "pos_aa_frac": float(pos_frac),
        "neg_aa_frac": float(neg_frac),
        "polar_aa_frac": float(polar_frac),
        "aromatic_aa_frac": float(arom_frac),
        "gly_pro_frac": float(gly_pro_frac),
        "gly_frac": float(gly_frac),
        "pro_frac": float(pro_frac),
        "hbond_per_res": float(np.mean(bonds["hbond_deg"][idx])),
        "salt_bridge_per_res": float(np.mean(bonds["salt_deg"][idx])),
        "hydrophobic_contact_per_res": float(np.mean(bonds["hydrophobic_deg"][idx])),
        "aromatic_pi_per_res": float(np.mean(bonds["aromatic_deg"][idx])),
        "cation_pi_per_res": float(np.mean(bonds["cation_pi_deg"][idx])),
        "total_nc_deg_per_res": float(np.mean(bonds["total_nc_deg"][idx])),
        "rsasa_mean": float(np.mean(rsasa)),
        "surface_frac_ge15": float(np.mean(rsasa >= 0.15)),
        "buried_frac_lt10": float(np.mean(rsasa < 0.10)),
        "ca_neighbors_10a": float(np.mean(struct.ca_neighbors_10a_array[idx])),
        "mean_seq_sep": float(np.mean(co_frust["mean_seq_sep"][idx])),
        "long_range_contact_frac": float(np.mean(co_frust["long_range_frac"][idx])),
        "apo_z_b": float(np.mean(struct.z_b_array[idx])) if struct.b_factor_valid else None,
        "alphafold_plddt": _safe_mean(plddt_vals),
        "contact_energy_mean": float(np.mean(co_frust["contact_energy_mean"][idx])),
        "contact_energy_std": float(np.mean(co_frust["contact_energy_std"][idx])),
        "frustration_proxy_z": float(np.mean(co_frust["frustration_proxy_z"][idx])),
        "buried_polar_frac": float(np.mean(co_frust["buried_polar_flag"][idx])),
        "compliance_b10": float(np.mean(kirch["compliance_b10"][idx])),
        "z_compliance_b10": float(np.mean(kirch["z_compliance_b10"][idx])),
        "dw_dbeta_norm": float(np.mean(kirch["dw_dbeta_norm"][idx])),
        "comp_thermal_shift": float(np.mean(kirch["comp_thermal_shift"][idx])),
        "bond_propensity": float(np.mean(kirch["bond_propensity"][idx])),
        "z_bond_propensity": float(np.mean(kirch["z_bond_propensity"][idx])),
        "gnm_corr_ortho": float(np.mean(kirch["gnm_corr_ortho"][idx])),
        "eff_res_ortho": float(np.mean(kirch["eff_res_ortho"][idx])),
        "shortest_path_ortho": float(np.mean(kirch["shortest_path_ortho"][idx])),
        "min_ca_dist_ortho": float(np.mean(kirch["min_ca_dist_ortho"][idx])),
        "delta_rmsd_A": _safe_mean(remod["delta_rmsd"][idx]),
        "delta_rsasa": _safe_mean(remod["delta_rsasa"][idx]),
        "delta_z_b": _safe_mean(remod["delta_zb"][idx]),
        "contact_gain_per_res": _safe_mean(remod["contact_gain"][idx]),
        "contact_loss_per_res": _safe_mean(remod["contact_loss"][idx]),
        "contact_net_per_res": _safe_mean(remod["contact_net"][idx]),
    }


def _paired_comparison(
    rows: list[dict[str, Any]],
    region_a: str,
    region_b: str,
    metrics: list[str],
) -> dict[str, dict[str, float | int | None]]:
    """Compute paired Wilcoxon signed-rank test and Cliff's delta across targets."""
    out: dict[str, dict[str, float | int | None]] = {}
    for m in metrics:
        va, vb = [], []
        for row in rows:
            a = row["regions"].get(region_a, {}).get(m)
            b = row["regions"].get(region_b, {}).get(m)
            if (
                a is not None
                and b is not None
                and not isinstance(a, bool)
                and not isinstance(b, bool)
                and math.isfinite(float(a))
                and math.isfinite(float(b))
            ):
                va.append(float(a))
                vb.append(float(b))
        n_pairs = len(va)
        if n_pairs < 3:
            out[m] = {"n_pairs": n_pairs, "mean_a": _safe_mean(va), "mean_b": _safe_mean(vb)}
            continue
        arr_a = np.asarray(va, dtype=float)
        arr_b = np.asarray(vb, dtype=float)
        diffs = arr_a - arr_b
        if np.all(np.abs(diffs) < 1e-12):
            p_val = 1.0
        else:
            try:
                p_val = float(stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided").pvalue)
            except ValueError:
                p_val = 1.0
        out[m] = {
            "n_pairs": n_pairs,
            "mean_a": float(np.mean(arr_a)),
            "median_a": float(np.median(arr_a)),
            "mean_b": float(np.mean(arr_b)),
            "median_b": float(np.median(arr_b)),
            "mean_diff": float(np.mean(diffs)),
            "median_diff": float(np.median(diffs)),
            "wilcoxon_p": _safe_float(p_val),
            "cliffs_delta": _safe_float(cliffs_delta(arr_a, arr_b)),
        }
    return out


def _finite_region_values(rows: list[dict[str, Any]], region: str, metric: str) -> list[float]:
    """Extract finite numeric metric values for ``region`` across target rows."""
    vals: list[float] = []
    for row in rows:
        raw = row["regions"].get(region, {}).get(metric)
        if raw is None or isinstance(raw, bool):
            continue
        val = float(raw)
        if math.isfinite(val):
            vals.append(val)
    return vals


def _unpaired_strata_comparison(
    cryptic_rows: list[dict[str, Any]],
    preformed_rows: list[dict[str, Any]],
    region: str,
    metrics: list[str],
) -> dict[str, dict[str, float | int | None]]:
    """Compare Cryptic vs Preformed strata on a given region via Mann-Whitney U + Cliff's delta."""
    out: dict[str, dict[str, float | int | None]] = {}
    for m in metrics:
        vc = _finite_region_values(cryptic_rows, region, m)
        vp = _finite_region_values(preformed_rows, region, m)
        if len(vc) < 2 or len(vp) < 2:
            out[m] = {"n_cryptic": len(vc), "n_preformed": len(vp)}
            continue
        arr_c = np.asarray(vc, dtype=float)
        arr_p = np.asarray(vp, dtype=float)
        if np.all(arr_c == arr_c[0]) and np.all(arr_p == arr_c[0]):
            raw_p = 1.0
        else:
            try:
                raw_p = float(stats.mannwhitneyu(arr_c, arr_p, alternative="two-sided").pvalue)
            except ValueError:
                raw_p = float("nan")
        p_val = _safe_float(raw_p)
        cd_val = _safe_float(cliffs_delta(arr_c, arr_p))
        out[m] = {
            "n_cryptic": len(vc),
            "n_preformed": len(vp),
            "cryptic_mean": _safe_float(np.mean(arr_c)),
            "cryptic_median": _safe_float(np.median(arr_c)),
            "preformed_mean": _safe_float(np.mean(arr_p)),
            "preformed_median": _safe_float(np.median(arr_p)),
            "mwu_p": p_val,
            "cliffs_delta": cd_val,
        }
    valid_keys = [k for k, v in out.items() if v.get("mwu_p") is not None and math.isfinite(float(v["mwu_p"]))]
    if valid_keys:
        pvals = [float(out[k]["mwu_p"]) for k in valid_keys]
        qvals = stats.false_discovery_control(pvals, method="bh")
        for k, qv in zip(valid_keys, qvals):
            out[k]["bh_fdr_q"] = _safe_float(float(qv))
    return out


def _load_offline_cache(
    output_json: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float | None]]]:
    """Load cached annotations and per-region AlphaFold pLDDT means from an existing atlas JSON."""
    live_cache: dict[str, dict[str, Any]] = {}
    region_plddt_cache: dict[str, dict[str, float | None]] = {}
    if not output_json.is_file():
        return live_cache, region_plddt_cache
    existing = json.loads(output_json.read_text(encoding="utf-8"))
    for row in existing.get("targets", []):
        uid = row.get("uniprot_id")
        if uid and isinstance(row.get("annotations"), dict):
            live_cache[uid] = dict(row["annotations"])
        tid = row.get("target_id")
        if tid and isinstance(row.get("regions"), dict):
            region_plddt_cache[tid] = {
                rname: _safe_float(rvals.get("alphafold_plddt"))
                for rname, rvals in row["regions"].items()
                if isinstance(rvals, dict) and rvals.get("alphafold_plddt") is not None
            }
    return live_cache, region_plddt_cache


def _resolve_offline_cache_path(
    output_json: Path,
    *,
    fallback_json: Path | None = None,
) -> Path | None:
    """Resolve the offline atlas cache path, falling back to default ``OUTPUT_JSON`` when ``output_json`` is new."""
    if output_json.is_file():
        return output_json
    fb = OUTPUT_JSON if fallback_json is None else fallback_json
    if fb.is_file():
        return fb
    return None


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for the Tier 1 allostery atlas profiler."""
    parser = argparse.ArgumentParser(description="Compute the v1.3 tier1_dev empirical allostery atlas.")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_JSON,
        help="Output JSON path (default: data/structures/tier1_allostery_atlas.json).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Reuse cached external annotations from existing output JSON "
            "(falling back to default data/structures/tier1_allostery_atlas.json if output does not exist) "
            "instead of querying live APIs."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_json: Path = args.output.resolve()
    manifest = json.loads(TIER1_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("tier") != "tier1_dev":
        raise RuntimeError(f"Zero-leakage violation guard: expected tier1_dev, got {manifest.get('tier')}")
    entries = manifest["entries"]
    print(f"Loaded {len(entries)} entries from {TIER1_MANIFEST.name} (v{manifest.get('version')}, strictly tier1_dev).")

    live_cache: dict[str, dict[str, Any]] = {}
    region_plddt_cache: dict[str, dict[str, float | None]] = {}
    if args.offline:
        cache_path = _resolve_offline_cache_path(output_json)
        if cache_path is not None:
            if cache_path.resolve() != output_json:
                print(f"Offline cache fallback: loading cached annotations/pLDDT from {cache_path}.")
            live_cache, region_plddt_cache = _load_offline_cache(cache_path)
        else:
            print(
                f"Warning: --offline requested but neither {output_json} nor {OUTPUT_JSON} exists; "
                "external annotations and AlphaFold pLDDT will be empty.",
                file=sys.stderr,
            )
    if not args.offline:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
            for e in entries:
                uid = e["uniprot_id"]
                if uid not in live_cache:
                    print(f"  [Live API] Fetching UniProt/InterPro/AlphaFold/RCSB/STRING for {uid} ({e['apo_pdb']})...")
                    live_cache[uid] = _fetch_live_annotations(uid, e["apo_pdb"], client)
                    time.sleep(0.1)

    target_records: list[dict[str, Any]] = []
    for idx_e, e in enumerate(entries, 1):
        tid = e["target_id"]
        apo_path = ROOT / e["apo_cif_path"]
        holo_path = ROOT / e["holo_cif_path"]
        apo_chains = e["apo_chains"]
        holo_chains = e["holo_chains"]
        entry_model = BenchmarkEntry.model_validate(e)
        min_seq, max_seq = entry_seq_bounds(entry_model)
        print(f"[{idx_e:2d}/{len(entries)}] Profiling {tid} ({e['stratum']}, {e['archetype']})...")

        apo_struct = load_and_clean_structure(
            apo_path,
            chains=apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=e.get("apo_resolution_A"),
        )
        gb05 = build_structural_graph(apo_struct, beta=0.5)
        gb10 = build_structural_graph(apo_struct, beta=1.0)
        gb20 = build_structural_graph(apo_struct, beta=2.0)

        ortho_idx = [apo_struct.key_to_idx[k] for k in e["orthosteric_residues"] if k in apo_struct.key_to_idx]
        allo_idx = [apo_struct.key_to_idx[k] for k in e["allosteric_residues_distal"] if k in apo_struct.key_to_idx]

        dummy_scores = np.zeros(len(apo_struct.residues), dtype=float)
        res_keys = [r.key for r in apo_struct.residues]
        ctrl2a = negative_control_2a_matched_surface_patches(
            scores=dummy_scores,
            ca_coords=apo_struct.ca_coords,
            burial=apo_struct.ca_neighbors_10a_array,
            ortho_indices=ortho_idx,
            allo_indices=allo_idx,
            ca_dmat=apo_struct.ca_dmat,
            residue_keys=res_keys,
            n_bank=20,
            n_draws=20,
            seed=42,
        )
        bank_patches: list[list[int]] = ctrl2a["bank_patches"]
        decoy_union_idx = sorted({i for patch in bank_patches for i in patch})
        rep_decoy_patch_keys = [res_keys[i] for i in bank_patches[0]] if bank_patches else []

        site_union = set(ortho_idx) | set(allo_idx)
        buried_core_idx = [
            i
            for i in range(len(apo_struct.residues))
            if i not in site_union and float(apo_struct.rsasa_array[i]) < 0.10
        ]
        bg_all_idx = [i for i in range(len(apo_struct.residues)) if i not in site_union]

        bonds = _classify_residue_bonds(apo_struct, gb10)
        co_frust = _compute_contact_order_and_frustration(apo_struct, gb10)
        kirch = _compute_kirchhoff_and_coupling(apo_struct, gb05, gb10, gb20, ortho_idx)
        remod = _compute_apo_holo_remodeling(
            apo_struct,
            gb10,
            holo_path,
            apo_chains,
            holo_chains,
            holo_resolution_A=e.get("holo_resolution_A"),
        )

        ann = live_cache.get(e["uniprot_id"], {})
        plddt_map = ann.get("alphafold_plddt_by_seq", {})

        regions = {
            "allosteric_distal": _region_metrics(allo_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "orthosteric": _region_metrics(ortho_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "control2a_decoys": _region_metrics(decoy_union_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "buried_core": _region_metrics(buried_core_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "background": _region_metrics(bg_all_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
        }
        if args.offline and not plddt_map and tid in region_plddt_cache:
            cached_r = region_plddt_cache[tid]
            for rname, rvals in regions.items():
                if rvals.get("alphafold_plddt") is None and rname in cached_r:
                    rvals["alphafold_plddt"] = cached_r[rname]

        ann_summary = {k: v for k, v in ann.items() if k != "alphafold_plddt_by_seq"}
        is_cryoem = "Cryo-EM" in (e.get("scope_note") or "")
        target_records.append(
            {
                "target_id": tid,
                "stratum": e["stratum"],
                "archetype": e["archetype"],
                "modulator_class": e.get("modulator_class"),
                "homolog_cluster": e.get("homolog_cluster"),
                "is_cryoem": is_cryoem,
                "uniprot_id": e["uniprot_id"],
                "apo_pdb": e["apo_pdb"],
                "apo_chains": apo_chains,
                "apo_cif_path": e["apo_cif_path"],
                "apo_resolution_A": e["apo_resolution_A"],
                "resolution_tier": str(apo_struct.resolution_tier.value),
                "b_factor_valid": bool(apo_struct.b_factor_valid),
                "holo_pdb": e["holo_pdb"],
                "holo_chains": holo_chains,
                "holo_cif_path": e["holo_cif_path"],
                "allosteric_ligand_comp": e["allosteric_ligand_comp"],
                "n_residues_apo": len(apo_struct.residues),
                "manifest_pocket_rmsd_A": e["pocket_rmsd_A"],
                "global_apo_holo_rmsd_A": remod["global_ca_rmsd_A"],
                "n_matched_apo_holo": remod["n_matched_residues"],
                "control2a_meta": {
                    "n_bank_patches": ctrl2a["n_bank_patches"],
                    "tolerance_level_used": ctrl2a["tolerance_level_used"],
                    "target_burial": ctrl2a["target_burial"],
                    "target_dist_to_ortho_A": ctrl2a["target_dist_to_ortho_A"],
                    "representative_decoy_patch_residues": rep_decoy_patch_keys,
                },
                "orthosteric_residues": e["orthosteric_residues"],
                "allosteric_residues_distal": e["allosteric_residues_distal"],
                "annotations": ann_summary,
                "regions": regions,
            }
        )

    all_metrics = [
        "hydrophobic_aa_frac",
        "charged_aa_frac",
        "polar_aa_frac",
        "aromatic_aa_frac",
        "gly_pro_frac",
        "hbond_per_res",
        "salt_bridge_per_res",
        "hydrophobic_contact_per_res",
        "aromatic_pi_per_res",
        "cation_pi_per_res",
        "total_nc_deg_per_res",
        "rsasa_mean",
        "surface_frac_ge15",
        "buried_frac_lt10",
        "ca_neighbors_10a",
        "mean_seq_sep",
        "long_range_contact_frac",
        "apo_z_b",
        "alphafold_plddt",
        "contact_energy_mean",
        "contact_energy_std",
        "frustration_proxy_z",
        "buried_polar_frac",
        "compliance_b10",
        "z_compliance_b10",
        "dw_dbeta_norm",
        "comp_thermal_shift",
        "bond_propensity",
        "z_bond_propensity",
        "gnm_corr_ortho",
        "eff_res_ortho",
        "shortest_path_ortho",
        "min_ca_dist_ortho",
        "delta_rmsd_A",
        "delta_rsasa",
        "delta_z_b",
        "contact_gain_per_res",
        "contact_loss_per_res",
        "contact_net_per_res",
    ]

    preformed_rows = [r for r in target_records if r["stratum"] == "preformed"]
    cryptic_rows = [r for r in target_records if r["stratum"] == "cryptic"]

    comparisons = {
        f"all_n{len(target_records)}": {
            "allo_vs_control2a_decoys": _paired_comparison(
                target_records, "allosteric_distal", "control2a_decoys", all_metrics
            ),
            "allo_vs_orthosteric": _paired_comparison(target_records, "allosteric_distal", "orthosteric", all_metrics),
            "allo_vs_buried_core": _paired_comparison(target_records, "allosteric_distal", "buried_core", all_metrics),
            "allo_vs_background": _paired_comparison(target_records, "allosteric_distal", "background", all_metrics),
            "ortho_vs_background": _paired_comparison(target_records, "orthosteric", "background", all_metrics),
        },
        f"preformed_n{len(preformed_rows)}": {
            "allo_vs_control2a_decoys": _paired_comparison(
                preformed_rows, "allosteric_distal", "control2a_decoys", all_metrics
            ),
            "allo_vs_orthosteric": _paired_comparison(preformed_rows, "allosteric_distal", "orthosteric", all_metrics),
        },
        f"cryptic_n{len(cryptic_rows)}": {
            "allo_vs_control2a_decoys": _paired_comparison(
                cryptic_rows, "allosteric_distal", "control2a_decoys", all_metrics
            ),
            "allo_vs_orthosteric": _paired_comparison(cryptic_rows, "allosteric_distal", "orthosteric", all_metrics),
        },
        "cryptic_vs_preformed_on_allosteric": _unpaired_strata_comparison(
            cryptic_rows, preformed_rows, "allosteric_distal", all_metrics
        ),
        "cryptic_vs_preformed_on_orthosteric": _unpaired_strata_comparison(
            cryptic_rows, preformed_rows, "orthosteric", all_metrics
        ),
    }

    def _pick_exemplar(rows: list[dict[str, Any]], prefer_monomer: bool = True) -> dict[str, Any]:
        cands = [r for r in rows if (len(r["apo_chains"]) == 1 and r["b_factor_valid"] if prefer_monomer else True)]
        if not cands:
            cands = [r for r in rows if (len(r["apo_chains"]) == 1 if prefer_monomer else True)] or rows

        def _tol_rank(tol: str) -> int:
            if tol == "exact":
                return 0
            if tol.startswith("dist_strict"):
                return 1
            if tol.startswith("dist_moderate"):
                return 2
            return 3

        cands.sort(
            key=lambda r: (
                _tol_rank(str(r["control2a_meta"]["tolerance_level_used"])),
                abs(r["n_residues_apo"] - 350),
                r["apo_resolution_A"] or 9.9,
            )
        )
        chosen = cands[0]
        return {
            "target_id": chosen["target_id"],
            "stratum": chosen["stratum"],
            "archetype": chosen["archetype"],
            "modulator_class": chosen["modulator_class"],
            "uniprot_id": chosen["uniprot_id"],
            "protein_name": chosen["annotations"].get("protein_name"),
            "organism": chosen["annotations"].get("organism"),
            "apo_pdb": chosen["apo_pdb"],
            "apo_chains": chosen["apo_chains"],
            "apo_cif_path": chosen["apo_cif_path"],
            "apo_resolution_A": chosen["apo_resolution_A"],
            "holo_pdb": chosen["holo_pdb"],
            "holo_cif_path": chosen["holo_cif_path"],
            "allosteric_ligand_comp": chosen["allosteric_ligand_comp"],
            "n_residues_apo": chosen["n_residues_apo"],
            "manifest_pocket_rmsd_A": chosen["manifest_pocket_rmsd_A"],
            "control2a_tolerance": chosen["control2a_meta"]["tolerance_level_used"],
            "orthosteric_residues": chosen["orthosteric_residues"],
            "allosteric_residues_distal": chosen["allosteric_residues_distal"],
            "control2a_representative_decoy_patch": chosen["control2a_meta"]["representative_decoy_patch_residues"],
            "selection_rationale": (
                f"Monomeric Tier {chosen['resolution_tier']} X-ray exemplar ({chosen['apo_resolution_A']} A, "
                f"N={chosen['n_residues_apo']} aa, Control 2A tolerance={chosen['control2a_meta']['tolerance_level_used']}, "
                f"pocket RMSD={chosen['manifest_pocket_rmsd_A']} A)."
            ),
        }

    exemplars = {
        "preformed_exemplar": _pick_exemplar(preformed_rows, prefer_monomer=True),
        "cryptic_exemplar": _pick_exemplar(cryptic_rows, prefer_monomer=True),
    }

    af_avail = sum(1 for r in target_records if r["annotations"].get("alphafold_available"))
    stratum_counts = Counter(r["stratum"] for r in target_records)
    archetype_counts = Counter(r["archetype"] for r in target_records)
    modulator_counts = Counter(r["modulator_class"] for r in target_records)
    res_tier_counts = Counter(r["resolution_tier"] for r in target_records)
    ctrl2a_tol_counts = Counter(r["control2a_meta"]["tolerance_level_used"] for r in target_records)

    payload = {
        "schema_version": "tier1_allostery_atlas_v1.3",
        "dataset_version": DATASET_VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_leakage_attestation": {
            "manifest_used": "data/benchmarks/tier1_dev.json",
            "manifest_version": str(manifest.get("version", DATASET_VERSION)),
            "n_targets": len(target_records),
            "tier2_holdout_read": False,
            "tier3_challenge_read": False,
        },
        "cohort_summary": {
            "n_total": len(target_records),
            "stratum_counts": dict(stratum_counts),
            "archetype_counts": dict(archetype_counts),
            "modulator_class_counts": dict(modulator_counts),
            "resolution_tier_counts": dict(res_tier_counts),
            "cryoem_count": sum(1 for r in target_records if r["is_cryoem"]),
            "xray_count": sum(1 for r in target_records if not r["is_cryoem"]),
            "alphafold_coverage_count": af_avail,
            "b_factor_valid_count": sum(1 for r in target_records if r["b_factor_valid"]),
            "control2a_tolerance_counts": dict(ctrl2a_tol_counts),
        },
        "nominated_3d_exemplars": exemplars,
        "group_comparisons": comparisons,
        "targets": target_records,
    }

    rounded_payload = _round_payload_floats(payload, digits=6)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(rounded_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nWrote empirical atlas to {output_json} ({len(target_records)} targets, AF coverage={af_avail}/{len(target_records)})."
    )
    print(f"Preformed exemplar: {exemplars['preformed_exemplar']['target_id']}")
    print(f"Cryptic exemplar:   {exemplars['cryptic_exemplar']['target_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
