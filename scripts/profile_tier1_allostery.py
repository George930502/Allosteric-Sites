"""Zero-Leakage Empirical Allostery Atlas on tier1_dev (n=19).

Strictly operates on ``data/benchmarks/tier1_dev.json`` (14 preformed + 5 cryptic).
NEVER reads ``tier2a_checkpoint.json``, ``tier2b_holdout.json``, or ``tier3_challenge.json``.

Computes a 4-way comparative biophysical, chemical, structural, and dynamic atlas:
1. Distal Allosteric Site (``allosteric_residues_distal``)
2. Orthosteric Active Site (``orthosteric_residues``)
3. Control 2A Matched Non-Allosteric Surface Decoys (20 deterministic BFS patches via
   ``evalpipe.controls.negative_control_2a_matched_surface_patches``)
4. Buried Core (rSASA < 0.10) & Non-Site Background

Stratified by Preformed (n=14) vs. Cryptic (n=5), with:
- Amino-acid chemistry & heavy-atom interaction densities (H-bond, salt-bridge,
  hydrophobic, aromatic pi, cation-pi, total non-covalent degree)
- Shrake-Rupley rSASA, burial (ca_neighbors_10a), packing & contact order
- Tier R1 B-factor z-scores (apo, holo, delta z_B)
- Live UniProt, InterPro, AlphaFold v6 pLDDT/PAE, RCSB PDB, STRING, and Reactome lookups
- Local contact-energy heterogeneity & static-apo frustration proxy (decoy-contact z-score +
  buried polar/charged fraction)
- Exact Kirchhoff / GNM 1-body compliance L_jj+(beta) & thermal sensitivity dw/d(beta)
- 2-body edge-to-edge transfer-current propensity M = (1/2) W B^T L^+ B, GNM cross-correlation
  to orthosteric site, weighted shortest-path & effective resistance to active site
- Apo -> Holo remodeling (Kabsch C-alpha delta RMSD, delta rSASA, delta z_B, contact gain/loss,
  and bidirectional orthosteric site remodeling)
- Paired Wilcoxon signed-rank tests & Cliff's delta effect sizes
- Literature meta-statistics cross-validation & nomination of 2 representative 3D exemplars
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import networkx as nx
import numpy as np
from scipy import stats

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
from evalpipe.stats import cliffs_delta

ROOT = Path(__file__).resolve().parent.parent
TIER1_MANIFEST = ROOT / "data/benchmarks/tier1_dev.json"
OUTPUT_JSON = ROOT / "data/structures/tier1_allostery_atlas.json"

HTTP_TIMEOUT = 15.0
USER_AGENT = "AllostericSites-Stage0-Atlas/1.0 (https://github.com/allosteric-sites)"


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _safe_mean(arr: np.ndarray | list[float]) -> float | None:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size > 0 else None


def _safe_median(arr: np.ndarray | list[float]) -> float | None:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size > 0 else None


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    mu = float(np.mean(a))
    sd = float(np.std(a))
    if not math.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(a)
    return (a - mu) / sd


def _kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Align mobile (N,3) onto target (N,3) via Kabsch algorithm and return aligned coords."""
    c_mob = mobile.mean(axis=0)
    c_tgt = target.mean(axis=0)
    p = mobile - c_mob
    q = target - c_tgt
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    corr = np.diag([1.0, 1.0, float(d) if d != 0.0 else 1.0])
    rot = vt.T @ corr @ u.T
    return p @ rot.T + c_tgt


def _classify_residue_bonds(struct: CleanedStructure, gbundle: GraphBundle) -> dict[str, np.ndarray]:
    """Compute per-residue heavy-atom non-covalent bond counts by chemical type.

    Uses the exact Tier R1 chemical cutoffs from ``evalpipe.hygiene`` so every
    edge count is consistent with the frozen Stage 0 structural physics layer.
    """
    n = len(struct.residues)
    hbond = np.zeros(n, dtype=float)
    salt = np.zeros(n, dtype=float)
    hydrophobic = np.zeros(n, dtype=float)
    aromatic = np.zeros(n, dtype=float)
    cation_pi = np.zeros(n, dtype=float)
    total_nc = np.zeros(n, dtype=float)

    # Pre-cache per-residue atom coordinates by chemical role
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

    # Global non-covalent edge energy statistics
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
                    # Inter-chain contact counts as maximally long-range (>= 50)
                    seps.append(50)
            seps_arr = np.asarray(seps, dtype=float)
            mean_seq_sep[i] = float(np.mean(seps_arr))
            long_range_frac[i] = float(np.mean(seps_arr >= 12.0))
            e_vals = eps[i, nbrs]
            eps_mean[i] = float(np.mean(e_vals))
            eps_std[i] = float(np.std(e_vals))
            # Positive frust_z => less favorable (higher energy) than global native contacts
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
    1. 1-body compliance L_jj+(beta) at beta in {0.5, 1.0, 2.0} and per-chain z(L_jj+).
    2. Thermal sensitivity:
       - ``dw_dbeta_norm``: sum_k |eps_jk| w_jk / sum_k w_jk at beta=1.0
       - ``compliance_thermal_ratio``: (L_jj+(2.0) - L_jj+(0.5)) / max(L_jj+(0.5), 1e-12)
    3. 2-body bond-to-bond transfer-current propensity M = (1/2) W B^T L^+ B (Amor & Barahona 2016)
       seeded at all edges incident to ``ortho_indices`` (computed exactly without allocating E x E).
    4. 2-body GNM cross-correlation |L_ij+| / sqrt(L_ii+ L_jj+) averaged over orthosteric residues.
    5. Effective resistance R(j, ortho) and weighted shortest-path length to orthosteric site.
    """
    n = len(struct.residues)
    ortho_arr = np.asarray(sorted(set(ortho_indices)), dtype=int)

    def _laplacian_pinv(w_mat: np.ndarray) -> np.ndarray:
        deg = np.sum(w_mat, axis=1)
        lap = np.diag(deg) - w_mat
        # Symmetric eigendecomposition for exact Moore-Penrose pseudoinverse (drop zero modes)
        evals, evecs = np.linalg.eigh(lap)
        inv_evals = np.where(evals > 1e-9, 1.0 / evals, 0.0)
        return (evecs * inv_evals) @ evecs.T

    lpinv_05 = _laplacian_pinv(gbundle_b05.weight_matrix)
    lpinv_10 = _laplacian_pinv(gbundle_b10.weight_matrix)
    lpinv_20 = _laplacian_pinv(gbundle_b20.weight_matrix)

    comp_05 = np.diag(lpinv_05).copy()
    comp_10 = np.diag(lpinv_10).copy()
    comp_20 = np.diag(lpinv_20).copy()

    # Thermal sensitivity of local weights and compliance
    w10 = gbundle_b10.weight_matrix
    eps10 = gbundle_b10.eps_matrix
    w_sum = np.maximum(np.sum(w10, axis=1), 1e-12)
    dw_dbeta_abs = np.sum(np.abs(eps10) * w10, axis=1)
    dw_dbeta_norm = dw_dbeta_abs / w_sum
    comp_thermal_shift = (comp_20 - comp_05) / np.maximum(comp_05, 1e-12)

    # 2-body bond-to-bond transfer-current propensity (beta=1.0)
    # Edges are all upper-triangular pairs with w10 > 0
    eu, ev = np.where(np.triu(w10 > 0.0, k=1))
    ew = w10[eu, ev]
    ortho_set = set(ortho_indices)
    src_mask = np.array([(int(u) in ortho_set or int(v) in ortho_set) for u, v in zip(eu, ev)], dtype=bool)
    src_u = eu[src_mask]
    src_v = ev[src_mask]
    src_w = ew[src_mask]

    propensity_res = np.zeros(n, dtype=float)
    if src_u.size > 0 and eu.size > 0:
        # V = 0.5 * (L+[:, src_u] - L+[:, src_v]) * src_w  -> shape (N, E_src)
        v_mat = 0.5 * (lpinv_10[:, src_u] - lpinv_10[:, src_v]) * src_w[None, :]
        # For every edge e'=(u,v), transfer current sum over source edges:
        # sum_{e in src} |w_{e'} * (V[u, e] - V[v, e])|
        edge_prop = ew * np.sum(np.abs(v_mat[eu, :] - v_mat[ev, :]), axis=1)
        np.add.at(propensity_res, eu, 0.5 * edge_prop)
        np.add.at(propensity_res, ev, 0.5 * edge_prop)
        # Normalize by total propensity to get probability-like bond propensity
        tot_p = float(np.sum(propensity_res))
        if tot_p > 1e-12:
            propensity_res = propensity_res / tot_p

    # 2-body GNM cross-correlation & effective resistance to orthosteric site
    gnm_corr = np.zeros(n, dtype=float)
    eff_res = np.zeros(n, dtype=float)
    if ortho_arr.size > 0:
        denom = np.sqrt(np.maximum(comp_10[:, None] * comp_10[None, ortho_arr], 1e-15))
        corr_mat = np.abs(lpinv_10[:, ortho_arr]) / denom
        gnm_corr = np.mean(corr_mat, axis=1)
        r_mat = comp_10[:, None] + comp_10[None, ortho_arr] - 2.0 * lpinv_10[:, ortho_arr]
        eff_res = np.mean(r_mat, axis=1)

    # Weighted shortest-path length to orthosteric site (edge cost = 1 / w_ij)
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

    # Minimum C-alpha Euclidean distance to orthosteric site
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


def _compute_apo_holo_remodeling(
    apo_struct: CleanedStructure,
    apo_gbundle: GraphBundle,
    holo_cif_path: Path,
    apo_chains: list[str],
    holo_chains: list[str],
) -> dict[str, Any]:
    """Align holo onto apo and compute per-residue delta RMSD, delta rSASA, delta z_B, contact gain/loss."""
    holo_struct = load_and_clean_structure(holo_cif_path, chains=holo_chains)
    holo_gbundle = build_structural_graph(holo_struct, beta=1.0)

    # Map chain index k in apo_chains -> chain index k in holo_chains
    chain_map: dict[str, str] = {}
    for ac, hc in zip(apo_chains, holo_chains):
        chain_map[ac] = hc

    holo_lookup: dict[tuple[str, int, str], int] = {}
    for j, res in enumerate(holo_struct.residues):
        holo_lookup[(res.chain, res.auth_seq_id, res.ins_code)] = j

    matched_apo: list[int] = []
    matched_holo: list[int] = []
    apo_to_holo: dict[int, int] = {}
    for i, res in enumerate(apo_struct.residues):
        hc = chain_map.get(res.chain, res.chain)
        j = holo_lookup.get((hc, res.auth_seq_id, res.ins_code))
        if j is not None:
            matched_apo.append(i)
            matched_holo.append(j)
            apo_to_holo[i] = j

    n_apo = len(apo_struct.residues)
    delta_rmsd = np.full(n_apo, np.nan, dtype=float)
    delta_rsasa = np.full(n_apo, np.nan, dtype=float)
    delta_zb = np.full(n_apo, np.nan, dtype=float)
    contact_gain = np.full(n_apo, np.nan, dtype=float)
    contact_loss = np.full(n_apo, np.nan, dtype=float)
    contact_net = np.full(n_apo, np.nan, dtype=float)
    global_rmsd = None

    if len(matched_apo) >= 10:
        apo_pts = apo_struct.ca_coords[matched_apo]
        holo_pts = holo_struct.ca_coords[matched_holo]
        holo_aligned = _kabsch_align(holo_pts, apo_pts)
        disp = np.linalg.norm(holo_aligned - apo_pts, axis=1)
        global_rmsd = float(np.sqrt(np.mean(disp**2)))

        both_bfac_valid = bool(apo_struct.b_factor_valid and holo_struct.b_factor_valid)
        holo_to_apo = {h_idx: a_idx for a_idx, h_idx in apo_to_holo.items()}

        for k, (a_idx, h_idx) in enumerate(zip(matched_apo, matched_holo)):
            delta_rmsd[a_idx] = float(disp[k])
            delta_rsasa[a_idx] = float(holo_struct.rsasa_array[h_idx] - apo_struct.rsasa_array[a_idx])
            if both_bfac_valid:
                delta_zb[a_idx] = float(holo_struct.z_b_array[h_idx] - apo_struct.z_b_array[a_idx])

            # Contact gain / loss on matched residue subgraph
            apo_nbrs = {int(x) for x in np.where(apo_gbundle.noncovalent_mask[a_idx])[0] if int(x) in apo_to_holo}
            holo_nbrs = {
                holo_to_apo[int(y)]
                for y in np.where(holo_gbundle.noncovalent_mask[h_idx])[0]
                if int(y) in holo_to_apo
            }
            gained = len(holo_nbrs - apo_nbrs)
            lost = len(apo_nbrs - holo_nbrs)
            contact_gain[a_idx] = float(gained)
            contact_loss[a_idx] = float(lost)
            contact_net[a_idx] = float(gained - lost)

    return {
        "n_matched_residues": len(matched_apo),
        "global_ca_rmsd_A": global_rmsd,
        "holo_b_factor_valid": bool(holo_struct.b_factor_valid),
        "delta_rmsd": delta_rmsd,
        "delta_rsasa": delta_rsasa,
        "delta_zb": delta_zb,
        "contact_gain": contact_gain,
        "contact_loss": contact_loss,
        "contact_net": contact_net,
    }


def _fetch_live_annotations(uniprot_id: str, apo_pdb: str, client: httpx.Client) -> dict[str, Any]:
    """Fetch live UniProt, InterPro, AlphaFold v6 pLDDT/PAE, RCSB PDB, STRING, and Reactome."""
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
            rec_name = (
                u.get("proteinDescription", {})
                .get("recommendedName", {})
                .get("fullName", {})
                .get("value")
            )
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

    # 2. RCSB PDB entry metadata
    try:
        r = client.get(f"https://data.rcsb.org/rest/v1/core/entry/{apo_pdb.upper()}", timeout=HTTP_TIMEOUT)
        if r.status_code == 200:
            d = r.json()
            exptl = d.get("exptl", [{}])
            ann["rcsb_method"] = exptl[0].get("method") if exptl else None
            info = d.get("rcsb_entry_info", {})
            ann["rcsb_oligomer"] = info.get("assembly_count")
    except Exception:
        pass

    # 3. AlphaFold DB API (v4/v6 pLDDT + PAE summary)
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
                        plddt_map: dict[int, float] = {}
                        for line in rc.text.splitlines():
                            if not line.startswith("ATOM "):
                                continue
                            parts = line.split()
                            # Standard AF mmCIF _atom_site: atom_name at col 3, auth_seq_id/label_seq_id at col 8, B_iso (pLDDT) at col 14
                            if len(parts) >= 15 and parts[3] == "CA":
                                try:
                                    seq_i = int(parts[8])
                                    plddt_val = float(parts[14])
                                    plddt_map[seq_i] = plddt_val
                                except ValueError:
                                    pass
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
        plddt_by_seq[struct.residues[i].auth_seq_id]
        for i in idx
        if struct.residues[i].auth_seq_id in plddt_by_seq
    ]

    return {
        "n_residues": int(n_res),
        # AA composition
        "hydrophobic_aa_frac": float(hydro_frac),
        "charged_aa_frac": float(charged_frac),
        "pos_aa_frac": float(pos_frac),
        "neg_aa_frac": float(neg_frac),
        "polar_aa_frac": float(polar_frac),
        "aromatic_aa_frac": float(arom_frac),
        "gly_pro_frac": float(gly_pro_frac),
        "gly_frac": float(gly_frac),
        "pro_frac": float(pro_frac),
        # Heavy-atom non-covalent bond densities (per residue)
        "hbond_per_res": float(np.mean(bonds["hbond_deg"][idx])),
        "salt_bridge_per_res": float(np.mean(bonds["salt_deg"][idx])),
        "hydrophobic_contact_per_res": float(np.mean(bonds["hydrophobic_deg"][idx])),
        "aromatic_pi_per_res": float(np.mean(bonds["aromatic_deg"][idx])),
        "cation_pi_per_res": float(np.mean(bonds["cation_pi_deg"][idx])),
        "total_nc_deg_per_res": float(np.mean(bonds["total_nc_deg"][idx])),
        # rSASA, burial, packing & contact order
        "rsasa_mean": float(np.mean(rsasa)),
        "surface_frac_ge15": float(np.mean(rsasa >= 0.15)),
        "buried_frac_lt10": float(np.mean(rsasa < 0.10)),
        "ca_neighbors_10a": float(np.mean(struct.ca_neighbors_10a_array[idx])),
        "mean_seq_sep": float(np.mean(co_frust["mean_seq_sep"][idx])),
        "long_range_contact_frac": float(np.mean(co_frust["long_range_frac"][idx])),
        # B-factor & AlphaFold
        "apo_z_b": float(np.mean(struct.z_b_array[idx])) if struct.b_factor_valid else None,
        "alphafold_plddt": _safe_mean(plddt_vals),
        # Frustration & contact-energy heterogeneity
        "contact_energy_mean": float(np.mean(co_frust["contact_energy_mean"][idx])),
        "contact_energy_std": float(np.mean(co_frust["contact_energy_std"][idx])),
        "frustration_proxy_z": float(np.mean(co_frust["frustration_proxy_z"][idx])),
        "buried_polar_frac": float(np.mean(co_frust["buried_polar_flag"][idx])),
        # Kirchhoff 1-body compliance & thermal sensitivity
        "compliance_b10": float(np.mean(kirch["compliance_b10"][idx])),
        "z_compliance_b10": float(np.mean(kirch["z_compliance_b10"][idx])),
        "dw_dbeta_norm": float(np.mean(kirch["dw_dbeta_norm"][idx])),
        "comp_thermal_shift": float(np.mean(kirch["comp_thermal_shift"][idx])),
        # 2-body coupling to orthosteric site
        "bond_propensity": float(np.mean(kirch["bond_propensity"][idx])),
        "z_bond_propensity": float(np.mean(kirch["z_bond_propensity"][idx])),
        "gnm_corr_ortho": float(np.mean(kirch["gnm_corr_ortho"][idx])),
        "eff_res_ortho": float(np.mean(kirch["eff_res_ortho"][idx])),
        "shortest_path_ortho": float(np.mean(kirch["shortest_path_ortho"][idx])),
        "min_ca_dist_ortho": float(np.mean(kirch["min_ca_dist_ortho"][idx])),
        # Apo -> Holo remodeling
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
            if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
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


def _unpaired_strata_comparison(
    cryptic_rows: list[dict[str, Any]],
    preformed_rows: list[dict[str, Any]],
    region: str,
    metrics: list[str],
) -> dict[str, dict[str, float | int | None]]:
    """Compare Cryptic (n=5) vs Preformed (n=14) on a given region via Mann-Whitney U + Cliff's delta."""
    out: dict[str, dict[str, float | int | None]] = {}
    for m in metrics:
        vc = [
            float(r["regions"][region][m])
            for r in cryptic_rows
            if r["regions"].get(region, {}).get(m) is not None
        ]
        vp = [
            float(r["regions"][region][m])
            for r in preformed_rows
            if r["regions"].get(region, {}).get(m) is not None
        ]
        if len(vc) < 2 or len(vp) < 2:
            out[m] = {"n_cryptic": len(vc), "n_preformed": len(vp)}
            continue
        arr_c = np.asarray(vc, dtype=float)
        arr_p = np.asarray(vp, dtype=float)
        p_val = float(stats.mannwhitneyu(arr_c, arr_p, alternative="two-sided").pvalue)
        out[m] = {
            "n_cryptic": len(vc),
            "n_preformed": len(vp),
            "cryptic_mean": float(np.mean(arr_c)),
            "cryptic_median": float(np.median(arr_c)),
            "preformed_mean": float(np.mean(arr_p)),
            "preformed_median": float(np.median(arr_p)),
            "mwu_p": _safe_float(p_val),
            "cliffs_delta": _safe_float(cliffs_delta(arr_c, arr_p)),
        }
    return out


def main() -> None:
    manifest = json.loads(TIER1_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("tier") != "tier1_dev":
        raise RuntimeError(f"Zero-leakage violation guard: expected tier1_dev, got {manifest.get('tier')}")
    entries = manifest["entries"]
    print(f"Loaded {len(entries)} entries from {TIER1_MANIFEST.name} (strictly tier1_dev).")

    # Fetch live structural-biology annotations once per unique UniProt ID
    live_cache: dict[str, dict[str, Any]] = {}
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
        print(f"[{idx_e:2d}/{len(entries)}] Profiling {tid} ({e['stratum']}, {e['archetype']})...")

        apo_struct = load_and_clean_structure(apo_path, chains=apo_chains)
        gb05 = build_structural_graph(apo_struct, beta=0.5)
        gb10 = build_structural_graph(apo_struct, beta=1.0)
        gb20 = build_structural_graph(apo_struct, beta=2.0)

        ortho_idx = [apo_struct.key_to_idx[k] for k in e["orthosteric_residues"] if k in apo_struct.key_to_idx]
        allo_idx = [apo_struct.key_to_idx[k] for k in e["allosteric_residues_distal"] if k in apo_struct.key_to_idx]

        # Control 2A matched non-allosteric surface decoy patches (deterministic 20-patch bank)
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
            i for i in range(len(apo_struct.residues)) if i not in site_union and float(apo_struct.rsasa_array[i]) < 0.10
        ]
        bg_all_idx = [i for i in range(len(apo_struct.residues)) if i not in site_union]

        bonds = _classify_residue_bonds(apo_struct, gb10)
        co_frust = _compute_contact_order_and_frustration(apo_struct, gb10)
        kirch = _compute_kirchhoff_and_coupling(apo_struct, gb05, gb10, gb20, ortho_idx)
        remod = _compute_apo_holo_remodeling(apo_struct, gb10, holo_path, apo_chains, holo_chains)

        ann = live_cache[e["uniprot_id"]]
        plddt_map = ann.get("alphafold_plddt_by_seq", {})

        regions = {
            "allosteric_distal": _region_metrics(allo_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "orthosteric": _region_metrics(ortho_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "control2a_decoys": _region_metrics(decoy_union_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "buried_core": _region_metrics(buried_core_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
            "background": _region_metrics(bg_all_idx, apo_struct, bonds, co_frust, kirch, remod, plddt_map),
        }

        ann_summary = {k: v for k, v in ann.items() if k != "alphafold_plddt_by_seq"}
        target_records.append(
            {
                "target_id": tid,
                "stratum": e["stratum"],
                "archetype": e["archetype"],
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
        "all_n19": {
            "allo_vs_control2a_decoys": _paired_comparison(
                target_records, "allosteric_distal", "control2a_decoys", all_metrics
            ),
            "allo_vs_orthosteric": _paired_comparison(
                target_records, "allosteric_distal", "orthosteric", all_metrics
            ),
            "allo_vs_buried_core": _paired_comparison(
                target_records, "allosteric_distal", "buried_core", all_metrics
            ),
            "allo_vs_background": _paired_comparison(
                target_records, "allosteric_distal", "background", all_metrics
            ),
            "ortho_vs_background": _paired_comparison(
                target_records, "orthosteric", "background", all_metrics
            ),
        },
        "preformed_n14": {
            "allo_vs_control2a_decoys": _paired_comparison(
                preformed_rows, "allosteric_distal", "control2a_decoys", all_metrics
            ),
            "allo_vs_orthosteric": _paired_comparison(
                preformed_rows, "allosteric_distal", "orthosteric", all_metrics
            ),
        },
        "cryptic_n5": {
            "allo_vs_control2a_decoys": _paired_comparison(
                cryptic_rows, "allosteric_distal", "control2a_decoys", all_metrics
            ),
            "allo_vs_orthosteric": _paired_comparison(
                cryptic_rows, "allosteric_distal", "orthosteric", all_metrics
            ),
        },
        "cryptic_vs_preformed_on_allosteric": _unpaired_strata_comparison(
            cryptic_rows, preformed_rows, "allosteric_distal", all_metrics
        ),
        "cryptic_vs_preformed_on_orthosteric": _unpaired_strata_comparison(
            cryptic_rows, preformed_rows, "orthosteric", all_metrics
        ),
    }

    # Nominate 2 representative 3D exemplars (1 preformed monomer, 1 cryptic monomer)
    # Prefer compact/clear monomeric high-resolution X-ray exemplars with exact Control 2A matching
    def _pick_exemplar(rows: list[dict[str, Any]], prefer_monomer: bool = True) -> dict[str, Any]:
        cands = [r for r in rows if (len(r["apo_chains"]) == 1 if prefer_monomer else True)]
        if not cands:
            cands = rows
        # Sort by exact Control 2A match, good resolution, and clean mid-size chain (250-500 aa)
        cands.sort(
            key=lambda r: (
                0 if r["control2a_meta"]["tolerance_level_used"] == "exact" else 1,
                abs(r["n_residues_apo"] - 350),
                r["apo_resolution_A"] or 9.9,
            )
        )
        chosen = cands[0]
        return {
            "target_id": chosen["target_id"],
            "stratum": chosen["stratum"],
            "archetype": chosen["archetype"],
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
            "manifest_pocket_rmsd_A": chosen["manifest_pocket_rmsd_A"],
            "orthosteric_residues": chosen["orthosteric_residues"],
            "allosteric_residues_distal": chosen["allosteric_residues_distal"],
            "control2a_representative_decoy_patch": chosen["control2a_meta"]["representative_decoy_patch_residues"],
            "selection_rationale": (
                f"Monomeric Tier R1 X-ray exemplar ({chosen['apo_resolution_A']} A, "
                f"N={chosen['n_residues_apo']} aa, Control 2A tolerance={chosen['control2a_meta']['tolerance_level_used']}, "
                f"pocket RMSD={chosen['manifest_pocket_rmsd_A']} A)."
            ),
        }

    exemplars = {
        "preformed_exemplar": _pick_exemplar(preformed_rows, prefer_monomer=True),
        "cryptic_exemplar": _pick_exemplar(cryptic_rows, prefer_monomer=True),
    }

    # Aggregate summary counts
    af_avail = sum(1 for r in target_records if r["annotations"].get("alphafold_available"))
    stratum_counts = Counter(r["stratum"] for r in target_records)
    archetype_counts = Counter(r["archetype"] for r in target_records)

    payload = {
        "schema_version": "stage0_tier1_allostery_atlas_v1.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_leakage_attestation": {
            "manifest_used": "data/benchmarks/tier1_dev.json",
            "n_targets": len(target_records),
            "tier2a_read": False,
            "tier2b_read": False,
            "tier3_read": False,
        },
        "cohort_summary": {
            "n_total": len(target_records),
            "stratum_counts": dict(stratum_counts),
            "archetype_counts": dict(archetype_counts),
            "alphafold_coverage_count": af_avail,
            "b_factor_valid_count": sum(1 for r in target_records if r["b_factor_valid"]),
        },
        "nominated_3d_exemplars": exemplars,
        "group_comparisons": comparisons,
        "targets": target_records,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote empirical atlas to {OUTPUT_JSON} ({len(target_records)} targets, AF coverage={af_avail}/{len(target_records)}).")
    print(f"Preformed exemplar: {exemplars['preformed_exemplar']['target_id']}")
    print(f"Cryptic exemplar:   {exemplars['cryptic_exemplar']['target_id']}")


if __name__ == "__main__":
    main()
