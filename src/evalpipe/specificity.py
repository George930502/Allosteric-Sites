"""Size-invariant, tie-resilient, non-cheatable specificity calibration on positive and rigid-negative cohorts.

Implements Protocol v3.5 within-protein spatial null-Z calibration (``Z_spatial``),
dipole-immune Studentized Annular Hotspot Contrast (``H_star_max`` / ``Z_annular_star``),
pessimistic crash penalties separated from clean ``ok_no_pocket_detected`` abstentions,
symmetrized homo-oligomer pseudo-seeds, and full offline
``evaluate_specificity_predictions`` parity on ``tier1_dev`` + ``aux_rigid_negatives``.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from evalpipe._validation import (
    DBL_MAX as _DBL_MAX,
)
from evalpipe._validation import (
    as_real_float_array as _as_real_float_array,
)
from evalpipe._validation import (
    is_constant_array,
    validate_target_ids_selection,
)
from evalpipe._validation import (
    loads_json_no_duplicate_keys as _loads_json_no_duplicate_keys,
)
from evalpipe._validation import (
    validate_finite_float as _validate_finite_float,
)
from evalpipe._validation import (
    validate_strict_int as _validate_strict_int,
)
from evalpipe._version import HARNESS_VERSION
from evalpipe.contract import (
    FAILED_STATUSES,
    AllostericSolver,
    BenchmarkTier,
    SolverMetadata,
    SolverOutput,
    SpecificityReport,
    SpecificityTargetRecord,
    TargetFailureStatus,
    validate_external_predictions_provenance,
)
from evalpipe.controls import build_surface_adjacency, grow_bfs_patch_deterministic
from evalpipe.hygiene import CleanedStructure, build_structural_graph, load_and_clean_structure
from evalpipe.invariance import align_solver_output
from evalpipe.manifests import compute_sha256, entry_seq_bounds
from evalpipe.metrics import compute_auroc, evaluate_top5_hits
from evalpipe.models import BenchmarkEntry
from evalpipe.projection import (
    build_surface_and_distal_mask,
    detect_symmetry_chain_groups,
    project_cleaned_structure,
)
from evalpipe.runner import (
    _default_repo_root,
    _enforce_holdout_guard,
    _git_provenance,
    _load_and_verify_tier_manifest,
)
from evalpipe.stats import (
    _pow2_scale,
    _rescale_finite,
    _rescale_finite_array,
    _safe_mean_1d,
    _safe_median_1d,
)
from evalpipe.watchdog import (
    DEFAULT_STALL_TIMEOUT_SEC,
    DEFAULT_TIMEOUT_SEC,
    SolverComputeCeilingError,
    SolverStallError,
    run_solver_with_watchdog,
)

_CLEAN_SPECIFICITY_STATUSES: frozenset[str] = frozenset({"ok", "ok_no_pocket_detected"})


def canonical_pseudo_orthosteric_patch(
    structure: CleanedStructure,
    *,
    patch_size: int = 12,
    contact_cutoff_A: float = 8.0,
) -> list[str]:
    """Build a deterministic canonical contiguous BFS surface patch for pseudo-seed diagnostics.

    Selects eligible surface residues (``rsasa >= 0.05 | ca_neighbors_10a <= p90``),
    orders them canonically by residue key, chooses the canonical median-burial
    surface residue as seed (tie-breaking by canonical residue key), and grows a
    deterministic contiguous BFS patch of size ``min(patch_size, n_surface)``.
    On symmetric homo-oligomers (``detect_symmetry_chain_groups``), replicates the
    canonical patch across symmetry-equivalent chains so oligomeric rigid
    negatives match multi-chain catalytic clefts. Strictly SE(3)- and
    residue-order-permutation-invariant.
    """
    n = len(structure.residues)
    if n == 0:
        return []
    _, surface_mask, _ = build_surface_and_distal_mask(
        structure.ca_coords,
        structure.heavy_atoms_by_idx,
        structure.rsasa_array,
        structure.ca_neighbors_10a_array,
        ortho_indices=(),
    )
    surf_idx = [i for i in range(n) if bool(surface_mask[i])]
    if not surf_idx:
        surf_idx = list(range(n))
    surf_sorted = sorted(surf_idx, key=lambda i: str(structure.residues[i].key))
    surf_arr = np.asarray(surf_sorted, dtype=int)
    surf_burial = np.asarray(structure.ca_neighbors_10a_array[surf_arr], dtype=np.float64)
    med_burial = float(np.median(surf_burial))
    seed_local = min(
        range(surf_arr.size),
        key=lambda u: (abs(float(surf_burial[u]) - med_burial), str(structure.residues[int(surf_arr[u])].key)),
    )
    adj, sub_dmat = build_surface_adjacency(surf_arr, structure.ca_dmat, contact_cutoff_A=contact_cutoff_A)
    local_patch = grow_bfs_patch_deterministic(
        seed_local,
        min(max(1, int(patch_size)), surf_arr.size),
        adj,
        sub_dmat,
    )
    base_global = [int(surf_arr[u]) for u in local_patch]
    patch_keys: set[str] = {structure.residues[i].key for i in base_global}

    # Symmetrize across homo-oligomer equivalent chains.
    if len(structure.chains) > 1:
        chain_groups = detect_symmetry_chain_groups(structure)
        group_to_chains: dict[str, list[str]] = {}
        for ch, grp in chain_groups.items():
            group_to_chains.setdefault(grp, []).append(ch)

        res_by_chain_tok: dict[tuple[str, str], str] = {}
        for r in structure.residues:
            tok = f"{r.auth_seq_id}{r.ins_code}"
            res_by_chain_tok[(str(r.chain), tok)] = r.key

        for idx_r in base_global:
            res = structure.residues[idx_r]
            ch = str(res.chain)
            grp = chain_groups.get(ch, ch)
            tok = f"{res.auth_seq_id}{res.ins_code}"
            for eq_ch in group_to_chains.get(grp, (ch,)):
                mapped = res_by_chain_tok.get((eq_ch, tok))
                if mapped is not None:
                    patch_keys.add(mapped)

    return sorted(patch_keys)


def compute_within_protein_spatial_null_z(
    structure: CleanedStructure,
    aligned_scores: np.ndarray,
    ortho_keys: list[str],
    *,
    exclude_keys: Sequence[str] | set[str] = (),
    seed: int,
    target_id: str,
    n_permutations: int = 50,
) -> tuple[float, float, float, float, int, list[Any]]:
    """Compute observed Top-1 site score and Within-Protein Spatial Null-Z (Protocol v3.5).

    Permutes ``aligned_scores`` across distal (non-orthosteric, non-secondary) residues
    ``R = n_permutations`` times deterministically (seeded by ``(seed, target_id)``),
    projects each permutation through ``project_cleaned_structure`` on the identical
    protein structure, and returns ``(top1_obs, z_spatial, perm_mean, perm_sd, n_surf_eligible, obs_sites)``.
    """
    aligned_arr = _as_real_float_array(aligned_scores, "aligned_scores", reject_bool=True)
    if aligned_arr.ndim != 1 or aligned_arr.size != len(structure.residues):
        raise ValueError(
            f"aligned_scores must be 1D of length {len(structure.residues)}, got shape {aligned_arr.shape}."
        )
    if not bool(np.all(np.isfinite(aligned_arr))):
        raise ValueError("aligned_scores must contain only finite values.")
    n_perm = _validate_strict_int(n_permutations, "n_permutations", min_value=2)

    proj_obs = project_cleaned_structure(
        structure,
        aligned_arr,
        ortho_keys=ortho_keys,
        exclude_keys=exclude_keys,
    )
    top1_obs = float(proj_obs.sites[0].score) if proj_obs.sites else 0.0
    if not math.isfinite(top1_obs):
        top1_obs = 0.0
    n_surf = int(proj_obs.n_surface_eligible)

    dmask = np.asarray(proj_obs.distal_mask, dtype=bool)
    distal_idx = np.asarray(
        sorted(np.flatnonzero(dmask).tolist(), key=lambda i: str(structure.residues[i].key)),
        dtype=np.int64,
    )
    if distal_idx.size < 3 or is_constant_array(aligned_arr[distal_idx], rel_tol=1e-12):
        return top1_obs, 0.0, top1_obs, 0.0, n_surf, proj_obs.sites

    digest = hashlib.sha256(f"{seed}:{target_id}".encode()).digest()
    target_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(target_seed)

    perm_top1 = np.empty(n_perm, dtype=np.float64)
    base_distal = aligned_arr[distal_idx].copy()
    for r in range(n_perm):
        s_perm = aligned_arr.copy()
        s_perm[distal_idx] = rng.permutation(base_distal)
        proj_r = project_cleaned_structure(
            structure,
            s_perm,
            ortho_keys=ortho_keys,
            exclude_keys=exclude_keys,
        )
        s_top1 = float(proj_r.sites[0].score) if proj_r.sites else 0.0
        perm_top1[r] = s_top1 if math.isfinite(s_top1) else 0.0

    perm_abs_max = float(np.max(np.abs(perm_top1))) if perm_top1.size > 0 else 0.0
    base_abs_max = float(np.max(np.abs(base_distal))) if base_distal.size > 0 else 0.0
    score_scale = max(abs(top1_obs), perm_abs_max, base_abs_max)
    if not math.isfinite(score_scale) or score_scale == 0.0:
        return top1_obs, 0.0, 0.0, 0.0, n_surf, proj_obs.sites

    if 1e-100 <= score_scale <= 1e100:
        perm_mean = float(np.mean(perm_top1))
        perm_dev = perm_top1 - perm_mean
        perm_scale = float(np.max(np.abs(perm_dev))) if perm_dev.size > 0 else 0.0
        if n_perm > 1 and perm_scale > 0.0 and math.isfinite(perm_scale):
            perm_sd = float(perm_scale * float(np.std(perm_dev / perm_scale, ddof=1)))
        else:
            perm_sd = 0.0
        diff = top1_obs - perm_mean
        tol_z = 1e-12 * score_scale
        if perm_sd > tol_z:
            z_spatial = float(diff / perm_sd)
        elif abs(diff) > tol_z:
            z_spatial = float(math.copysign(math.sqrt(float(n_perm)), diff))
        else:
            z_spatial = 0.0
    else:
        perm_s = perm_top1 / score_scale
        perm_mean_s = float(np.mean(perm_s))
        perm_mean = perm_mean_s * score_scale
        perm_dev_s = perm_s - perm_mean_s
        perm_dev_scale = float(np.max(np.abs(perm_dev_s))) if perm_dev_s.size > 0 else 0.0
        if n_perm > 1 and perm_dev_scale > 0.0 and math.isfinite(perm_dev_scale):
            perm_sd_s = perm_dev_scale * float(np.std(perm_dev_s / perm_dev_scale, ddof=1))
        else:
            perm_sd_s = 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            raw_perm_sd = perm_sd_s * score_scale
        perm_sd = float(raw_perm_sd) if math.isfinite(raw_perm_sd) else float(np.finfo(np.float64).max)
        diff_s = (top1_obs / score_scale) - perm_mean_s
        if perm_sd_s > 1e-12:
            z_spatial = float(diff_s / perm_sd_s)
        elif abs(diff_s) > 1e-12:
            z_spatial = float(math.copysign(math.sqrt(float(n_perm)), diff_s))
        else:
            z_spatial = 0.0
    if not math.isfinite(z_spatial):
        z_spatial = 0.0
    return top1_obs, z_spatial, perm_mean, perm_sd, n_surf, proj_obs.sites


def compute_studentized_annular_contrast(
    structure: CleanedStructure,
    aligned_scores: np.ndarray,
    ortho_keys: Sequence[str],
    *,
    exclude_keys: Sequence[str] | set[str] = (),
    seed: int = 42,
    target_id: str = "target",
    n_permutations: int = 50,
    r_core_A: float = 10.0,
    r_ann_in_A: float = 12.0,
    r_ann_out_A: float = 24.0,
) -> tuple[float, float, float, int]:
    """Exact Studentized Annular Hotspot Contrast ``H_star_max`` and permutation ``Z_annular_star``.

    On the distal-surface mask ``D = distal_mask & surface_mask`` (``m = |D| >= 10``),
    computes the exact unit-permutation-variance Mexican-hat contrast:
    ``H_i^*(z) = (mean_{B_i}(z) - mean_{A_i}(z)) / sqrt((m / (m - 1)) * (1/|B_i| + 1/|A_i|))``
    where ``B_i = {j in D : d(i, j) <= 10 A}`` and ``A_i = {j in D : 12 A < d(i, j) <= 24 A}``
    (falling back to ``{j in D : d(i, j) > 10 A}`` when ``|A_i| < 3``).
    Immune to both ``K <= 16`` block-tie ``Z_spatial`` collapse AND smooth global PC1/Fiedler dipoles.

    Returns ``(h_star_max, z_annular_star, perm_sd, n_surface_eligible)``.
    """
    aligned_arr = _as_real_float_array(aligned_scores, "aligned_scores", reject_bool=True)
    if aligned_arr.ndim != 1 or aligned_arr.size != len(structure.residues):
        raise ValueError(
            f"aligned_scores must be 1D of length {len(structure.residues)}, got shape {aligned_arr.shape}."
        )
    if not bool(np.all(np.isfinite(aligned_arr))):
        raise ValueError("aligned_scores must contain only finite values.")
    n_permutations = _validate_strict_int(n_permutations, "n_permutations", min_value=2)
    r_core_A = _validate_finite_float(r_core_A, "r_core_A", min_value=0.0)
    r_ann_in_A = _validate_finite_float(r_ann_in_A, "r_ann_in_A", min_value=0.0)
    r_ann_out_A = _validate_finite_float(r_ann_out_A, "r_ann_out_A", min_value=0.0)

    ortho_idx = [structure.key_to_idx[k] for k in ortho_keys if k in structure.key_to_idx]
    excl_idx = [structure.key_to_idx[k] for k in exclude_keys if k in structure.key_to_idx]
    _, _, elig_mask = build_surface_and_distal_mask(
        structure.ca_coords,
        structure.heavy_atoms_by_idx,
        structure.rsasa_array,
        structure.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
        exclude_indices=excl_idx,
    )
    elig = np.asarray(
        sorted(np.flatnonzero(elig_mask).tolist(), key=lambda i: str(structure.residues[i].key)),
        dtype=np.int64,
    )
    m = int(elig.size)
    if m < 10:
        return 0.0, 0.0, 0.0, m

    s_elig = aligned_arr[elig]
    if is_constant_array(s_elig, rel_tol=1e-12):
        return 0.0, 0.0, 0.0, m
    s_mag = float(np.max(np.abs(s_elig)))
    if not math.isfinite(s_mag) or s_mag <= 0.0:
        return 0.0, 0.0, 0.0, m
    s_norm = s_elig if (1e-100 <= s_mag <= 1e100) else (s_elig / s_mag)
    s_shift = s_norm - float(np.mean(s_norm))
    s_scale = float(np.max(np.abs(s_shift)))
    if not math.isfinite(s_scale) or s_scale <= 0.0:
        return 0.0, 0.0, 0.0, m
    s_unit = s_shift / s_scale
    sd_unit = float(np.std(s_unit))
    if not math.isfinite(sd_unit) or sd_unit <= 1e-12:
        return 0.0, 0.0, 0.0, m
    z = s_unit / sd_unit

    dsub = structure.ca_dmat[np.ix_(elig, elig)]
    wc = (dsub <= float(r_core_A)).astype(np.float64)
    dc = np.maximum(wc.sum(axis=1), 1.0)
    vc = wc.sum(axis=1) >= 3.0
    if not np.any(vc):
        vc = np.ones(m, dtype=bool)

    wa = ((dsub > float(r_ann_in_A)) & (dsub <= float(r_ann_out_A))).astype(np.float64)
    da = wa.sum(axis=1)
    empty_ann = da < 3.0
    if np.any(empty_ann):
        wa[empty_ann] = (dsub[empty_ann] > float(r_core_A)).astype(np.float64)
        da = np.maximum(wa.sum(axis=1), 1.0)
    da_safe = np.maximum(da, 1.0)

    se_null = np.sqrt((float(m) / float(m - 1)) * (1.0 / dc + 1.0 / da_safe))
    w_stud = ((wc / dc[:, None]) - (wa / da_safe[:, None])) / se_null[:, None]

    obs = float(np.max((w_stud @ z)[vc]))
    if not math.isfinite(obs):
        obs = 0.0

    n_perm = max(2, int(n_permutations))
    digest = hashlib.sha256(f"annular:{seed}:{target_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    perms = np.empty(n_perm, dtype=np.float64)
    for r in range(n_perm):
        zp = rng.permutation(z)
        val = float(np.max((w_stud @ zp)[vc]))
        perms[r] = val if math.isfinite(val) else 0.0

    p_mu = float(np.mean(perms))
    p_sd = float(np.std(perms, ddof=1)) if n_perm > 1 else 0.0
    diff = obs - p_mu
    if p_sd > 1e-12:
        z_ann = float(diff / p_sd)
    elif abs(diff) > 1e-12:
        z_ann = float(math.copysign(math.sqrt(float(n_perm)), diff))
    else:
        z_ann = 0.0
    if not math.isfinite(z_ann):
        z_ann = 0.0
    return obs, z_ann, p_sd, m


def _strictly_below(val: float, floor_val: float = -10.0) -> float:
    """Return a finite value strictly less than ``val`` and ``<= floor_val`` (immune to float64 ULP absorption)."""
    v = float(val)
    if not math.isfinite(v):
        return float(floor_val)
    margin = max(1.0, 1e-6 * abs(v))
    with np.errstate(over="ignore", invalid="ignore"):
        cand = v - margin
    if not math.isfinite(cand):
        cand = -_DBL_MAX
    elif cand >= v:
        nxt = math.nextafter(v, -math.inf)
        cand = nxt if math.isfinite(nxt) else -_DBL_MAX
    return float(min(cand, float(floor_val)))


def _strictly_above(val: float, ceil_val: float = 10.0) -> float:
    """Return a finite value strictly greater than ``val`` and ``>= ceil_val`` (immune to float64 ULP absorption)."""
    v = float(val)
    if not math.isfinite(v):
        return float(ceil_val)
    margin = max(1.0, 1e-6 * abs(v))
    with np.errstate(over="ignore", invalid="ignore"):
        cand = v + margin
    if not math.isfinite(cand):
        cand = _DBL_MAX
    elif cand <= v:
        nxt = math.nextafter(v, math.inf)
        cand = nxt if math.isfinite(nxt) else _DBL_MAX
    return float(max(cand, float(ceil_val)))


def _fit_centered_ols_1d(x_h: np.ndarray, y_h: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Scale-safe exact centered 1D OLS returning ``(slope, r_squared, residuals_h)``.

    Preserves full precision on large constant-offset linear trends (e.g. ``1e9 + 2*log(n)``),
    returns ``(0.0, 0.0, zeros)`` cleanly on constant series, and never overflows across
    ``1e-200 .. 0.9e308``.
    """
    n_h = y_h.size
    zeros = np.zeros(n_h, dtype=np.float64)
    if n_h < 2 or float(np.ptp(x_h)) <= 1e-12:
        return 0.0, 0.0, zeros

    y_scale = float(np.max(np.abs(y_h)))
    if not math.isfinite(y_scale) or y_scale == 0.0:
        return 0.0, 0.0, zeros

    x_c = x_h - float(np.mean(x_h))
    s_xx = float(np.dot(x_c, x_c))
    if not math.isfinite(s_xx) or s_xx <= 0.0:
        return 0.0, 0.0, zeros

    if 1e-100 <= y_scale <= 1e100:
        y_mean = _safe_mean_1d(y_h)
        y_c = y_h - y_mean
        dev_scale = float(np.max(np.abs(y_c)))
        if not math.isfinite(dev_scale) or dev_scale <= 1e-14 * y_scale:
            return 0.0, 0.0, zeros
        y_cs = y_c / dev_scale
        slope_s = float(np.dot(x_c, y_cs)) / s_xx
        if not math.isfinite(slope_s):
            return 0.0, 0.0, zeros
        slope = _rescale_finite(slope_s, dev_scale)
        resid_cs = y_cs - slope_s * x_c
        rss_cs = float(np.dot(resid_cs, resid_cs))
        tss_cs = float(np.dot(y_cs, y_cs))
        r_raw = (1.0 - rss_cs / tss_cs) if (math.isfinite(rss_cs) and math.isfinite(tss_cs) and tss_cs > 0.0) else 0.0
        r_squared = float(np.clip(r_raw, 0.0, 1.0)) if math.isfinite(r_raw) else 0.0
        resid_h = _rescale_finite_array(resid_cs, dev_scale)
        return slope, r_squared, resid_h

    s2 = _pow2_scale(y_scale)
    y_p = y_h / s2
    y_p_scale = float(np.max(np.abs(y_p)))
    y_pc = y_p - float(np.mean(y_p))
    dev_p_scale = float(np.max(np.abs(y_pc)))
    if not math.isfinite(dev_p_scale) or dev_p_scale <= 1e-14 * y_p_scale:
        return 0.0, 0.0, zeros
    y_cs = y_pc / dev_p_scale
    slope_s = float(np.dot(x_c, y_cs)) / s_xx
    if not math.isfinite(slope_s):
        return 0.0, 0.0, zeros
    slope = _rescale_finite(slope_s * dev_p_scale, s2)
    resid_cs = y_cs - slope_s * x_c
    rss_cs = float(np.dot(resid_cs, resid_cs))
    tss_cs = float(np.dot(y_cs, y_cs))
    r_raw = (1.0 - rss_cs / tss_cs) if (math.isfinite(rss_cs) and math.isfinite(tss_cs) and tss_cs > 0.0) else 0.0
    r_squared = float(np.clip(r_raw, 0.0, 1.0)) if math.isfinite(r_raw) else 0.0
    resid_h = _rescale_finite_array(resid_cs * dev_p_scale, s2)
    return slope, r_squared, resid_h


def _penalized_series_and_size_residuals(
    pos_records: list[SpecificityTargetRecord],
    neg_records: list[SpecificityTargetRecord],
    vals_all: np.ndarray,
    log_nsurf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float | None]:
    """Apply fixed-denominator pessimistic crash penalties and fit size-OLS strictly on healthy records."""
    n_pos = len(pos_records)
    all_recs = pos_records + neg_records
    is_failed = np.asarray([r.status in FAILED_STATUSES for r in all_recs], dtype=bool)
    is_pos = np.asarray([i < n_pos for i in range(len(all_recs))], dtype=bool)

    healthy_pos_vals = vals_all[is_pos & (~is_failed)]
    healthy_neg_vals = vals_all[(~is_pos) & (~is_failed)]

    pos_penalty = _strictly_below(float(np.min(healthy_neg_vals)), -10.0) if healthy_neg_vals.size > 0 else -10.0
    neg_penalty = _strictly_above(float(np.max(healthy_pos_vals)), 10.0) if healthy_pos_vals.size > 0 else 10.0

    eff_vals = vals_all.copy()
    eff_vals[is_pos & is_failed] = pos_penalty
    eff_vals[(~is_pos) & is_failed] = neg_penalty

    # Fit exact centered 1D OLS strictly on non-crashed targets so extreme crash penalties never distort the size slope.
    healthy_mask = ~is_failed
    y_h_all = vals_all[healthy_mask]
    y_scale = float(np.max(np.abs(y_h_all))) if y_h_all.size > 0 else 0.0
    residuals = np.zeros_like(vals_all, dtype=np.float64)
    if int(np.sum(healthy_mask)) >= 2 and float(np.ptp(log_nsurf[healthy_mask])) > 1e-12:
        slope, r_squared, resid_h = _fit_centered_ols_1d(log_nsurf[healthy_mask], y_h_all)
        residuals[healthy_mask] = resid_h
    else:
        slope = 0.0
        r_squared = 0.0
        if np.any(healthy_mask) and math.isfinite(y_scale) and y_scale > 0.0:
            if 1e-100 <= y_scale <= 1e100:
                residuals[healthy_mask] = y_h_all - _safe_mean_1d(y_h_all)
            else:
                s2 = _pow2_scale(y_scale)
                y_p = y_h_all / s2
                residuals[healthy_mask] = _rescale_finite_array(y_p - float(np.mean(y_p)), s2)

    # Apply matching scale-aware pessimistic penalties to residuals of crashed records!
    healthy_pos_res = residuals[is_pos & (~is_failed)]
    healthy_neg_res = residuals[(~is_pos) & (~is_failed)]
    pos_res_pen = _strictly_below(float(np.min(healthy_neg_res)), -10.0) if healthy_neg_res.size > 0 else -10.0
    neg_res_pen = _strictly_above(float(np.max(healthy_pos_res)), 10.0) if healthy_pos_res.size > 0 else 10.0
    eff_residuals = residuals.copy()
    eff_residuals[is_pos & is_failed] = pos_res_pen
    eff_residuals[(~is_pos) & is_failed] = neg_res_pen

    # Negative-cohort-only size slope diagnostic.
    neg_h_mask = (~is_pos) & (~is_failed)
    neg_only_slope: float | None = None
    if int(np.sum(neg_h_mask)) >= 2 and float(np.ptp(log_nsurf[neg_h_mask])) > 1e-12:
        neg_only_slope, _, _ = _fit_centered_ols_1d(log_nsurf[neg_h_mask], vals_all[neg_h_mask])

    return eff_vals, eff_residuals, slope, r_squared, neg_only_slope


def compute_specificity_summary(
    pos_records: list[SpecificityTargetRecord],
    neg_records: list[SpecificityTargetRecord],
) -> tuple[dict[str, Any], list[SpecificityTargetRecord], list[SpecificityTargetRecord]]:
    """Compute fixed-denominator, non-cheatable specificity metrics with annular hotspot co-metrics (Protocol v3.5).

    - Crashes/stalls/timeouts on rigid negatives receive a pessimistic false-alarm penalty
      (eliminating the +0.40 SepAUROC crash-reward exploit).
    - Clean zero/constant abstentions (``status == "ok_no_pocket_detected"``) are NOT
      penalized as crashes and retain ``z_spatial = 0.0``.
    - Co-reports tie-resilient, dipole-immune ``h_star_annular_max`` & ``z_spatial_annular``
      metrics alongside canonical ``z_spatial`` without mutating caller record objects.
    """
    if not pos_records or not neg_records:
        empty_summary: dict[str, Any] = {
            "z_spatial_sep_auroc": None,
            "size_residualized_sep_auroc": None,
            "h_star_annular_sep_auroc": None,
            "h_star_annular_size_residualized_sep_auroc": None,
            "z_spatial_annular_sep_auroc": None,
            "z_spatial_annular_size_residualized_sep_auroc": None,
            "raw_top1_size_residualized_sep_auroc": None,
            "raw_top1_sep_auroc_confounded_diagnostic": None,
            "adaptive_z_threshold": None,
            "adaptive_threshold_source": None,
            "adaptive_far": None,
            "n_false_alarms": None,
            "adaptive_z_resid_threshold": None,
            "adaptive_far_size_residualized": None,
            "n_false_alarms_size_residualized": None,
            "adaptive_annular_threshold": None,
            "adaptive_far_annular": None,
            "n_false_alarms_annular": None,
            "size_ols_slope_log_nsurf": None,
            "size_ols_r_squared": None,
            "z_spatial_size_ols_slope_log_nsurf": None,
            "z_spatial_size_ols_r_squared": None,
            "z_spatial_neg_only_ols_slope_log_nsurf": None,
        }
        return (
            empty_summary,
            [r.model_copy() for r in pos_records],
            [r.model_copy() for r in neg_records],
        )

    n_pos = len(pos_records)
    all_recs = pos_records + neg_records
    labels = np.asarray([1] * n_pos + [0] * len(neg_records), dtype=np.int8)
    z_raw_all = np.asarray([float(r.z_spatial) for r in all_recs], dtype=np.float64)
    h_raw_all = np.asarray([float(r.h_star_annular_max) for r in all_recs], dtype=np.float64)
    za_raw_all = np.asarray([float(r.z_spatial_annular) for r in all_recs], dtype=np.float64)
    top1_raw_all = np.asarray([float(r.top1_score) for r in all_recs], dtype=np.float64)
    log_nsurf = np.log(np.maximum(np.asarray([float(r.n_surface_eligible) for r in all_recs], dtype=np.float64), 2.0))

    z_eff, z_residuals, z_slope, z_r_squared, z_neg_slope = _penalized_series_and_size_residuals(
        pos_records, neg_records, z_raw_all, log_nsurf
    )
    h_eff, h_residuals, _, _, _ = _penalized_series_and_size_residuals(pos_records, neg_records, h_raw_all, log_nsurf)
    za_eff, za_residuals, _, _, _ = _penalized_series_and_size_residuals(
        pos_records, neg_records, za_raw_all, log_nsurf
    )
    top1_eff, top1_residuals, raw_slope, raw_r_squared, _ = _penalized_series_and_size_residuals(
        pos_records, neg_records, top1_raw_all, log_nsurf
    )

    z_sep_auroc = compute_auroc(z_eff, labels)
    z_size_resid_auroc = compute_auroc(z_residuals, labels)
    h_sep_auroc = compute_auroc(h_eff, labels)
    h_size_resid_auroc = compute_auroc(h_residuals, labels)
    za_sep_auroc = compute_auroc(za_eff, labels)
    za_size_resid_auroc = compute_auroc(za_residuals, labels)
    raw_sep_auroc = compute_auroc(top1_eff, labels)
    raw_size_resid_auroc = compute_auroc(top1_residuals, labels)

    updated_all = [
        rec.model_copy(
            update={
                "z_spatial_penalized": float(z_e) if math.isfinite(float(z_e)) else 0.0,
                "z_spatial_size_residualized": float(z_res) if math.isfinite(float(z_res)) else 0.0,
                "h_star_annular_size_residualized": float(h_res) if math.isfinite(float(h_res)) else 0.0,
                "z_spatial_annular_size_residualized": float(za_res) if math.isfinite(float(za_res)) else 0.0,
            }
        )
        for rec, z_e, z_res, h_res, za_res in zip(
            all_recs,
            z_eff.tolist(),
            z_residuals.tolist(),
            h_residuals.tolist(),
            za_residuals.tolist(),
            strict=True,
        )
    ]
    updated_pos = updated_all[:n_pos]
    updated_neg = updated_all[n_pos:]

    # Adaptive FAR calibrated on non-crashed positive hits using penalized values on negatives.
    pos_hit_z = [
        float(r.z_spatial_penalized if r.z_spatial_penalized is not None else r.z_spatial)
        for r in updated_pos
        if r.top5_hit is True and r.status in _CLEAN_SPECIFICITY_STATUSES
    ]
    if pos_hit_z:
        adaptive_thr = _safe_median_1d(pos_hit_z)
        thr_source = "positive_median_top5_hit_z_spatial"
    else:
        adaptive_thr = _safe_median_1d(
            [float(r.z_spatial_penalized if r.z_spatial_penalized is not None else r.z_spatial) for r in updated_pos]
        )
        thr_source = "positive_median_all_z_spatial_fallback"

    n_false_alarms = sum(
        1
        for r in updated_neg
        if float(r.z_spatial_penalized if r.z_spatial_penalized is not None else r.z_spatial) > adaptive_thr
    )
    adaptive_far = float(n_false_alarms) / float(len(updated_neg))

    pos_hit_z_res = [
        float(r.z_spatial_size_residualized or 0.0)
        for r in updated_pos
        if r.top5_hit is True and r.status in _CLEAN_SPECIFICITY_STATUSES
    ]
    if pos_hit_z_res:
        adaptive_z_res_thr = _safe_median_1d(pos_hit_z_res)
    else:
        adaptive_z_res_thr = _safe_median_1d([float(r.z_spatial_size_residualized or 0.0) for r in updated_pos])
    n_false_alarms_z_res = sum(
        1 for r in updated_neg if float(r.z_spatial_size_residualized or 0.0) > adaptive_z_res_thr
    )
    adaptive_far_z_res = float(n_false_alarms_z_res) / float(len(updated_neg))

    # Adaptive FAR on tie-resilient, dipole-immune Studentized Annular Hotspot Contrast H_star_max.
    pos_hit_h = [
        float(h_eff[i])
        for i, r in enumerate(updated_pos)
        if r.top5_hit is True and r.status in _CLEAN_SPECIFICITY_STATUSES
    ]
    adaptive_h_thr = _safe_median_1d(pos_hit_h) if pos_hit_h else _safe_median_1d(h_eff[:n_pos])
    n_false_alarms_annular = sum(1 for i in range(len(updated_neg)) if float(h_eff[n_pos + i]) > adaptive_h_thr)
    adaptive_far_annular = float(n_false_alarms_annular) / float(len(updated_neg))

    summary = {
        "z_spatial_sep_auroc": float(z_sep_auroc),
        "size_residualized_sep_auroc": float(z_size_resid_auroc),
        "h_star_annular_sep_auroc": float(h_sep_auroc),
        "h_star_annular_size_residualized_sep_auroc": float(h_size_resid_auroc),
        "z_spatial_annular_sep_auroc": float(za_sep_auroc),
        "z_spatial_annular_size_residualized_sep_auroc": float(za_size_resid_auroc),
        "raw_top1_size_residualized_sep_auroc": float(raw_size_resid_auroc),
        "raw_top1_sep_auroc_confounded_diagnostic": float(raw_sep_auroc),
        "adaptive_z_threshold": adaptive_thr,
        "adaptive_threshold_source": thr_source,
        "adaptive_far": adaptive_far,
        "n_false_alarms": int(n_false_alarms),
        "adaptive_z_resid_threshold": adaptive_z_res_thr,
        "adaptive_far_size_residualized": adaptive_far_z_res,
        "n_false_alarms_size_residualized": int(n_false_alarms_z_res),
        "adaptive_annular_threshold": adaptive_h_thr,
        "adaptive_far_annular": adaptive_far_annular,
        "n_false_alarms_annular": int(n_false_alarms_annular),
        "size_ols_slope_log_nsurf": raw_slope,
        "size_ols_r_squared": raw_r_squared,
        "z_spatial_size_ols_slope_log_nsurf": z_slope,
        "z_spatial_size_ols_r_squared": z_r_squared,
        "z_spatial_neg_only_ols_slope_log_nsurf": z_neg_slope,
    }
    return summary, updated_pos, updated_neg


def _score_specificity_aligned_vector(
    entry: BenchmarkEntry,
    structure: CleanedStructure,
    aligned_scores: np.ndarray | None,
    *,
    cohort: Literal["positive", "rigid_negative"],
    eval_ortho_keys: list[str],
    secondary_keys: list[str],
    distal_mask_arr: np.ndarray,
    n_surf_default: int,
    elapsed_sec: float,
    error_message: str | None,
    fail_status: TargetFailureStatus,
    seed: int,
    n_spatial_permutations: int,
    ortho_override: list[str] | None,
) -> SpecificityTargetRecord:
    """Shared scoring core for live ``evaluate_specificity`` and offline ``evaluate_specificity_predictions``."""
    allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
    if error_message is not None or aligned_scores is None:
        return SpecificityTargetRecord(
            target_id=entry.target_id,
            cohort=cohort,
            tier=entry.tier,
            n_residues=len(structure.residues),
            n_surface_eligible=n_surf_default,
            status=fail_status,
            error_message=error_message or "Unknown solver failure",
            runtime_sec=elapsed_sec,
            top1_score=0.0,
            z_spatial=0.0,
            h_star_annular_max=0.0,
            z_spatial_annular=0.0,
            perm_mean=0.0,
            perm_sd=0.0,
            n_spatial_permutations=int(n_spatial_permutations),
            top5_hit=False if cohort == "positive" else None,
            pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
        )

    d_scores = aligned_scores[distal_mask_arr]
    if d_scores.size == 0 or not bool(np.all(np.isfinite(d_scores))):
        return SpecificityTargetRecord(
            target_id=entry.target_id,
            cohort=cohort,
            tier=entry.tier,
            n_residues=len(structure.residues),
            n_surface_eligible=n_surf_default,
            status="failed_degenerate",
            error_message="Non-finite or empty distal score vector.",
            runtime_sec=elapsed_sec,
            top1_score=0.0,
            z_spatial=0.0,
            h_star_annular_max=0.0,
            z_spatial_annular=0.0,
            perm_mean=0.0,
            perm_sd=0.0,
            n_spatial_permutations=int(n_spatial_permutations),
            top5_hit=False if cohort == "positive" else None,
            pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
        )

    if is_constant_array(d_scores, rel_tol=1e-12):
        # Clean finite constant/all-zero output (e.g. cavity detector finding zero pockets on
        # a compact rigid negative): classify as ok_no_pocket_detected, NOT a crash!
        return SpecificityTargetRecord(
            target_id=entry.target_id,
            cohort=cohort,
            tier=entry.tier,
            n_residues=len(structure.residues),
            n_surface_eligible=n_surf_default,
            status="ok_no_pocket_detected",
            error_message=None,
            runtime_sec=elapsed_sec,
            top1_score=float(d_scores[0]),
            z_spatial=0.0,
            z_spatial_saturated_ties=False,
            h_star_annular_max=0.0,
            z_spatial_annular=0.0,
            perm_mean=float(d_scores[0]),
            perm_sd=0.0,
            n_spatial_permutations=int(n_spatial_permutations),
            top5_hit=False if cohort == "positive" else None,
            pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
        )

    top1_obs, z_sp, perm_mean, perm_sd, n_surf, obs_sites = compute_within_protein_spatial_null_z(
        structure,
        aligned_scores,
        eval_ortho_keys,
        exclude_keys=secondary_keys,
        seed=seed,
        target_id=entry.target_id,
        n_permutations=n_spatial_permutations,
    )
    h_star_max, z_annular, _, _ = compute_studentized_annular_contrast(
        structure,
        aligned_scores,
        eval_ortho_keys,
        exclude_keys=secondary_keys,
        seed=seed,
        target_id=entry.target_id,
        n_permutations=n_spatial_permutations,
    )
    d_scale = max(abs(float(np.min(d_scores))), abs(float(np.max(d_scores)))) if d_scores.size > 0 else 0.0
    tol_sat = 1e-12 * d_scale if d_scale > 0.0 else 0.0
    if d_scale > 0.0 and not (1e-100 <= d_scale <= 1e100):
        obs_perm_close = abs((top1_obs / d_scale) - (perm_mean / d_scale)) <= 1e-12
    else:
        obs_perm_close = abs(top1_obs - perm_mean) <= tol_sat
    saturated_ties = bool(perm_sd <= tol_sat and not is_constant_array(d_scores, rel_tol=1e-12) and obs_perm_close)

    top5_hit_val: bool | None = None
    if cohort == "positive":
        ca_by_key = {r.key: structure.ca_coords[i] for i, r in enumerate(structure.residues)}
        hits = evaluate_top5_hits(
            obs_sites,
            allo_keys,
            true_sites=entry.allosteric_sites,
            ca_coords_by_key=ca_by_key,
        )
        top5_hit_val = bool(hits["top5_hit"])

    return SpecificityTargetRecord(
        target_id=entry.target_id,
        cohort=cohort,
        tier=entry.tier,
        n_residues=len(structure.residues),
        n_surface_eligible=n_surf,
        status="ok",
        runtime_sec=elapsed_sec,
        top1_score=top1_obs,
        z_spatial=z_sp,
        z_spatial_saturated_ties=saturated_ties,
        h_star_annular_max=h_star_max,
        z_spatial_annular=z_annular,
        perm_mean=perm_mean,
        perm_sd=perm_sd,
        n_spatial_permutations=int(n_spatial_permutations),
        top5_hit=top5_hit_val,
        pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
    )


def evaluate_specificity(
    solver: AllostericSolver,
    *,
    positive_tier: BenchmarkTier = "tier1_dev",
    negative_tier: BenchmarkTier = "aux_rigid_negatives",
    target_ids: Sequence[str] | None = None,
    negative_target_ids: Sequence[str] | None = None,
    beta: float = 0.5,
    seed: int = 42,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_spatial_permutations: int = 50,
    pseudo_patch_size: int = 12,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    solver_spec: str = "",
    solver_sha256: str = "",
    output_path: str | Path | None = None,
) -> SpecificityReport:
    """Evaluate size-invariant, seed-honest specificity on positive + rigid-negative cohorts (Protocol v3.5).

    Optionally restricts the positive cohort via ``target_ids`` and/or the rigid-negative
    cohort via ``negative_target_ids`` (both strictly validated against the locked
    manifests while preserving exact full-tier manifest SHA-256 provenance).
    """
    _enforce_holdout_guard(
        positive_tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )
    _enforce_holdout_guard(
        negative_tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )
    if not isinstance(solver, AllostericSolver):
        raise TypeError("solver must implement evalpipe.contract.AllostericSolver")
    metadata = SolverMetadata.model_validate(solver.metadata)

    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    pos_manifest, pos_sha, _ = _load_and_verify_tier_manifest(root, positive_tier)
    neg_manifest, neg_sha, _ = _load_and_verify_tier_manifest(root, negative_tier)

    all_pos_entries = [
        e
        for e in pos_manifest.entries
        if e.stratum not in ("blind", "rigid_negative") and len(e.allosteric_residues) > 0
    ]
    pos_by_id = {e.target_id: e for e in all_pos_entries}
    selected_pos_ids = validate_target_ids_selection(
        [e.target_id for e in all_pos_entries],
        target_ids,
        label=f"target_ids for positive tier '{positive_tier}'",
    )
    pos_entries = [pos_by_id[tid] for tid in selected_pos_ids]

    neg_by_id = {e.target_id: e for e in neg_manifest.entries}
    selected_neg_ids = validate_target_ids_selection(
        [e.target_id for e in neg_manifest.entries],
        negative_target_ids,
        label=f"negative_target_ids for negative tier '{negative_tier}'",
    )
    neg_entries = [neg_by_id[tid] for tid in selected_neg_ids]
    git_sha, git_dirty = _git_provenance(root)

    def _eval_cohort_entry(
        entry: BenchmarkEntry,
        cohort: Literal["positive", "rigid_negative"],
        ortho_override: list[str] | None = None,
        preloaded_structure: CleanedStructure | None = None,
    ) -> SpecificityTargetRecord:
        if preloaded_structure is not None:
            structure = preloaded_structure
        else:
            cif_path = root / entry.apo_cif_path
            min_seq, max_seq = entry_seq_bounds(entry)
            structure = load_and_clean_structure(
                cif_path,
                chains=entry.apo_chains,
                min_seq=min_seq,
                max_seq=max_seq,
                fallback_resolution_A=entry.apo_resolution_A,
            )
        graph = build_structural_graph(structure, beta=beta)
        eval_ortho_keys = list(ortho_override) if ortho_override is not None else list(entry.orthosteric_residues)
        solver_ortho_keys = list(eval_ortho_keys) if metadata.uses_orthosteric_seed else []
        allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
        secondary_set = (
            (set(entry.known_secondary_allosteric_residues) - set(allo_keys)) if cohort == "positive" else set()
        )
        secondary_keys = sorted(secondary_set)
        secondary_idx = [structure.key_to_idx[k] for k in secondary_keys if k in structure.key_to_idx]
        ortho_idx = [structure.key_to_idx[k] for k in eval_ortho_keys if k in structure.key_to_idx]
        distal_mask_arr, _, eligible_mask_arr = build_surface_and_distal_mask(
            structure.ca_coords,
            structure.heavy_atoms_by_idx,
            structure.rsasa_array,
            structure.ca_neighbors_10a_array,
            ortho_idx,
            exclude_indices=secondary_idx,
        )
        n_surf_default = int(np.sum(eligible_mask_arr))

        err_msg: str | None = None
        fail_status: TargetFailureStatus = "failed_crash"
        aligned_scores: np.ndarray | None = None
        t0 = time.perf_counter()
        try:
            raw_out = run_solver_with_watchdog(
                solver,
                structure,
                graph,
                solver_ortho_keys,
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
            )
            # Harness wall clock is non-overridable.
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            validated = SolverOutput.model_validate(raw_out)
            aligned_scores, _ = align_solver_output(structure, validated)
        except SolverStallError as exc:
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            err_msg = f"Stall ({stall_timeout_sec:.1f}s): {exc}"
            fail_status = "failed_stall"
        except (SolverComputeCeilingError, TimeoutError, subprocess.TimeoutExpired) as exc:
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            err_msg = f"Compute ceiling ({timeout_sec:.1f}s): {exc}"
            fail_status = "failed_compute_ceiling"
        except Exception as exc:
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            err_msg = f"{type(exc).__name__}: {exc}"
            fail_status = "failed_crash"

        return _score_specificity_aligned_vector(
            entry,
            structure,
            aligned_scores,
            cohort=cohort,
            eval_ortho_keys=eval_ortho_keys,
            secondary_keys=secondary_keys,
            distal_mask_arr=distal_mask_arr,
            n_surf_default=n_surf_default,
            elapsed_sec=elapsed_sec,
            error_message=err_msg,
            fail_status=fail_status,
            seed=seed,
            n_spatial_permutations=n_spatial_permutations,
            ortho_override=ortho_override,
        )

    pos_records = [_eval_cohort_entry(e, "positive") for e in pos_entries]
    n_pos_failed = sum(1 for r in pos_records if r.status in FAILED_STATUSES)
    n_pos_no_pocket = sum(1 for r in pos_records if r.status == "ok_no_pocket_detected")
    n_pos_sat = sum(1 for r in pos_records if r.z_spatial_saturated_ties)

    if metadata.uses_orthosteric_seed:
        pseudo_neg_records: list[SpecificityTargetRecord] = []
        for entry in neg_entries:
            cif_path = root / entry.apo_cif_path
            min_seq, max_seq = entry_seq_bounds(entry)
            struct_neg = load_and_clean_structure(
                cif_path,
                chains=entry.apo_chains,
                min_seq=min_seq,
                max_seq=max_seq,
                fallback_resolution_A=entry.apo_resolution_A,
            )
            pseudo_keys = canonical_pseudo_orthosteric_patch(struct_neg, patch_size=pseudo_patch_size)
            pseudo_neg_records.append(
                _eval_cohort_entry(
                    entry,
                    "rigid_negative",
                    ortho_override=pseudo_keys,
                    preloaded_structure=struct_neg,
                )
            )

        pseudo_metrics, _, updated_pseudo_neg = compute_specificity_summary(pos_records, pseudo_neg_records)
        pseudo_diag: dict[str, Any] = {
            "protocol_role": "secondary_pseudo_seed_diagnostic",
            "pseudo_patch_size": int(pseudo_patch_size),
            "n_negative_total": len(updated_pseudo_neg),
            "n_negative_failed": sum(1 for r in updated_pseudo_neg if r.status in FAILED_STATUSES),
            "n_negative_no_pocket": sum(1 for r in updated_pseudo_neg if r.status == "ok_no_pocket_detected"),
            **pseudo_metrics,
            "negative_records": [r.model_dump() for r in updated_pseudo_neg],
        }
        report = SpecificityReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit_sha=git_sha,
            git_dirty=git_dirty,
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            positive_manifest_sha256=pos_sha,
            negative_manifest_sha256=neg_sha,
            beta=float(beta),
            seed=int(seed),
            timeout_sec=float(timeout_sec),
            stall_timeout_sec=float(stall_timeout_sec),
            n_spatial_permutations=int(n_spatial_permutations),
            solver_spec=solver_spec,
            solver_sha256=solver_sha256,
            solver_metadata=metadata,
            status="not_applicable_seed_required",
            reason=(
                "Solver requires orthosteric_keys (uses_orthosteric_seed=True); "
                "aux_rigid_negatives has no orthosteric annotations. See pseudo_seed_diagnostic "
                "for secondary canonical-BFS-patch diagnostic."
            ),
            n_positive_total=len(pos_records),
            n_positive_failed=n_pos_failed,
            n_positive_no_pocket=n_pos_no_pocket,
            n_positive_saturated_ties=n_pos_sat,
            n_negative_total=len(neg_entries),
            n_negative_failed=0,
            n_negative_no_pocket=0,
            n_negative_saturated_ties=0,
            positive_records=pos_records,
            negative_records=[],
            pseudo_seed_diagnostic=pseudo_diag,
        )
    else:
        neg_records = [_eval_cohort_entry(e, "rigid_negative", ortho_override=[]) for e in neg_entries]
        n_neg_failed = sum(1 for r in neg_records if r.status in FAILED_STATUSES)
        n_neg_no_pocket = sum(1 for r in neg_records if r.status == "ok_no_pocket_detected")
        n_neg_sat = sum(1 for r in neg_records if r.z_spatial_saturated_ties)
        metrics, updated_pos, updated_neg = compute_specificity_summary(pos_records, neg_records)
        report = SpecificityReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit_sha=git_sha,
            git_dirty=git_dirty,
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            positive_manifest_sha256=pos_sha,
            negative_manifest_sha256=neg_sha,
            beta=float(beta),
            seed=int(seed),
            timeout_sec=float(timeout_sec),
            stall_timeout_sec=float(stall_timeout_sec),
            n_spatial_permutations=int(n_spatial_permutations),
            solver_spec=solver_spec,
            solver_sha256=solver_sha256,
            solver_metadata=metadata,
            status="ok",
            reason=None,
            n_positive_total=len(updated_pos),
            n_positive_failed=n_pos_failed,
            n_positive_no_pocket=n_pos_no_pocket,
            n_positive_saturated_ties=n_pos_sat,
            n_negative_total=len(updated_neg),
            n_negative_failed=n_neg_failed,
            n_negative_no_pocket=n_neg_no_pocket,
            n_negative_saturated_ties=n_neg_sat,
            positive_records=updated_pos,
            negative_records=updated_neg,
            pseudo_seed_diagnostic=None,
            **metrics,
        )

    if output_path is not None:
        out = Path(output_path)
        if not out.is_absolute():
            out = root / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return report


def evaluate_specificity_predictions(
    pos_predictions_path: str | Path,
    neg_predictions_path: str | Path,
    *,
    positive_tier: BenchmarkTier = "tier1_dev",
    negative_tier: BenchmarkTier = "aux_rigid_negatives",
    beta: float = 0.5,
    seed: int = 42,
    n_spatial_permutations: int = 50,
    pseudo_patch_size: int = 12,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> SpecificityReport:
    """Offline specificity evaluation on external positive + rigid-negative predictions JSONs.

    Provides 100% parity with ``evaluate_specificity`` for external GPU / cloud-QPU /
    non-Python workflows without requiring a live Python solver class.
    """
    _enforce_holdout_guard(
        positive_tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )
    _enforce_holdout_guard(
        negative_tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )
    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()

    def _resolve_pred(p: str | Path) -> Path:
        pp = Path(p)
        if not pp.is_absolute() and not pp.exists():
            pp = root / pp
        if not pp.exists():
            raise FileNotFoundError(f"Predictions file not found: {pp}")
        return pp

    pos_p = _resolve_pred(pos_predictions_path)
    neg_p = _resolve_pred(neg_predictions_path)
    pos_doc = _loads_json_no_duplicate_keys(pos_p.read_text(encoding="utf-8"))
    neg_doc = _loads_json_no_duplicate_keys(neg_p.read_text(encoding="utf-8"))

    for label, doc in (("positive", pos_doc), ("negative", neg_doc)):
        if not isinstance(doc, dict) or "metadata" not in doc or "predictions" not in doc:
            raise ValueError(f"{label} predictions JSON must be an object containing 'metadata' and 'predictions'.")

    pos_meta = SolverMetadata.model_validate(pos_doc["metadata"])
    neg_meta = SolverMetadata.model_validate(neg_doc["metadata"])
    if pos_meta.solver_name != neg_meta.solver_name:
        raise ValueError(
            f"Solver mismatch between positive ('{pos_meta.solver_name}') and negative "
            f"('{neg_meta.solver_name}') predictions files."
        )
    if pos_meta.uses_orthosteric_seed != neg_meta.uses_orthosteric_seed:
        raise ValueError("Seed-regime mismatch between positive and negative predictions metadata.")
    _parity_fields = tuple(sorted(set(SolverMetadata.model_fields) - {"solver_name", "uses_orthosteric_seed"}))
    mismatched_fields = [fname for fname in _parity_fields if getattr(pos_meta, fname) != getattr(neg_meta, fname)]
    if mismatched_fields:
        raise ValueError(
            "Solver metadata mismatch between positive and negative predictions files "
            f"on field(s) {mismatched_fields}: "
            + ", ".join(
                f"{fname} pos={getattr(pos_meta, fname)!r} != neg={getattr(neg_meta, fname)!r}"
                for fname in mismatched_fields[:5]
            )
        )

    pos_manifest, pos_sha, _ = _load_and_verify_tier_manifest(root, positive_tier)
    neg_manifest, neg_sha, _ = _load_and_verify_tier_manifest(root, negative_tier)
    validate_external_predictions_provenance(
        pos_doc,
        pos_meta,
        expected_manifest_sha=pos_sha,
        expected_beta=beta,
        require_invariance=False,
    )
    validate_external_predictions_provenance(
        neg_doc,
        neg_meta,
        expected_manifest_sha=neg_sha,
        expected_beta=beta,
        require_invariance=False,
    )

    for label, doc in (("Positive", pos_doc), ("Negative", neg_doc)):
        if not isinstance(doc["predictions"], list):
            raise ValueError(
                f"{label} predictions JSON field 'predictions' must be a JSON list of per-target prediction objects."
            )

    def _index_unique_predictions(pred_list: list[Any], label: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(pred_list):
            if not isinstance(item, dict):
                raise ValueError(
                    f"{label} predictions JSON 'predictions[{idx}]' must be a JSON object (dict), "
                    f"got {type(item).__name__}."
                )
            raw_tid = item.get("target_id")
            if not isinstance(raw_tid, str) or not raw_tid.strip():
                raise ValueError(
                    f"{label} predictions JSON 'predictions[{idx}].target_id' must be a non-empty string, "
                    f"got {raw_tid!r}."
                )
            tid = raw_tid.strip()
            if tid in indexed:
                raise ValueError(f"{label} predictions JSON contains duplicate target_id '{tid}'.")
            indexed[tid] = item
        return indexed

    pos_preds = _index_unique_predictions(pos_doc["predictions"], "Positive")
    neg_preds = _index_unique_predictions(neg_doc["predictions"], "Negative")
    git_sha, git_dirty = _git_provenance(root)

    def _eval_offline_entry(
        entry: BenchmarkEntry,
        cohort: Literal["positive", "rigid_negative"],
        preds_map: dict[str, dict[str, Any]],
    ) -> SpecificityTargetRecord:
        cif_path = root / entry.apo_cif_path
        min_seq, max_seq = entry_seq_bounds(entry)
        structure = load_and_clean_structure(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        ortho_override: list[str] | None = None
        if cohort == "positive":
            eval_ortho_keys = list(entry.orthosteric_residues)
        elif pos_meta.uses_orthosteric_seed:
            ortho_override = canonical_pseudo_orthosteric_patch(structure, patch_size=pseudo_patch_size)
            eval_ortho_keys = list(ortho_override)
        else:
            eval_ortho_keys = []
        allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
        secondary_set = (
            (set(entry.known_secondary_allosteric_residues) - set(allo_keys)) if cohort == "positive" else set()
        )
        secondary_keys = sorted(secondary_set)
        secondary_idx = [structure.key_to_idx[k] for k in secondary_keys if k in structure.key_to_idx]
        ortho_idx = [structure.key_to_idx[k] for k in eval_ortho_keys if k in structure.key_to_idx]
        distal_mask_arr, _, eligible_mask_arr = build_surface_and_distal_mask(
            structure.ca_coords,
            structure.heavy_atoms_by_idx,
            structure.rsasa_array,
            structure.ca_neighbors_10a_array,
            ortho_idx,
            exclude_indices=secondary_idx,
        )
        n_surf_default = int(np.sum(eligible_mask_arr))

        item = preds_map.get(entry.target_id)
        aligned_scores: np.ndarray | None = None
        err_msg: str | None = None
        item_rt = 0.0
        if item is None:
            err_msg = f"Missing offline prediction for target_id '{entry.target_id}'."
        else:
            try:
                raw_rt = item.get("runtime_sec")
                if raw_rt is None:
                    parsed_rt = 0.0
                else:
                    if isinstance(raw_rt, bool):
                        raise ValueError("runtime_sec must be a finite non-negative float, not bool.")
                    parsed_rt = float(raw_rt)
                    if not math.isfinite(parsed_rt) or parsed_rt < 0.0:
                        raise ValueError(f"runtime_sec must be finite and non-negative, got {raw_rt!r}.")
                out_obj = SolverOutput(
                    target_id=str(item["target_id"]),
                    residue_keys=item["residue_keys"],
                    residue_scores=item["residue_scores"],
                    connectivity_matrix=item.get("connectivity_matrix"),
                    metadata=pos_meta,
                    runtime_sec=parsed_rt,
                )
                aligned_scores, _ = align_solver_output(structure, out_obj)
                item_rt = parsed_rt
            except Exception as exc:
                item_rt = 0.0
                err_msg = f"Invalid prediction payload for '{entry.target_id}': {exc}"

        return _score_specificity_aligned_vector(
            entry,
            structure,
            aligned_scores,
            cohort=cohort,
            eval_ortho_keys=eval_ortho_keys,
            secondary_keys=secondary_keys,
            distal_mask_arr=distal_mask_arr,
            n_surf_default=n_surf_default,
            elapsed_sec=item_rt,
            error_message=err_msg,
            fail_status="failed_crash",
            seed=seed,
            n_spatial_permutations=n_spatial_permutations,
            ortho_override=ortho_override,
        )

    pos_entries = [
        e
        for e in pos_manifest.entries
        if e.stratum not in ("blind", "rigid_negative") and len(e.allosteric_residues) > 0
    ]
    pos_records = [_eval_offline_entry(e, "positive", pos_preds) for e in pos_entries]
    neg_records = [_eval_offline_entry(e, "rigid_negative", neg_preds) for e in neg_manifest.entries]

    n_pos_failed = sum(1 for r in pos_records if r.status in FAILED_STATUSES)
    n_pos_no_pocket = sum(1 for r in pos_records if r.status == "ok_no_pocket_detected")
    n_pos_sat = sum(1 for r in pos_records if r.z_spatial_saturated_ties)
    n_neg_failed = sum(1 for r in neg_records if r.status in FAILED_STATUSES)
    n_neg_no_pocket = sum(1 for r in neg_records if r.status == "ok_no_pocket_detected")
    n_neg_sat = sum(1 for r in neg_records if r.z_spatial_saturated_ties)

    if pos_meta.uses_orthosteric_seed:
        pseudo_metrics, _, updated_neg = compute_specificity_summary(pos_records, neg_records)
        pseudo_diag = {
            "protocol_role": "secondary_pseudo_seed_diagnostic",
            "pseudo_patch_size": int(pseudo_patch_size),
            "n_negative_total": len(updated_neg),
            "n_negative_failed": n_neg_failed,
            "n_negative_no_pocket": n_neg_no_pocket,
            **pseudo_metrics,
            "negative_records": [r.model_dump() for r in updated_neg],
        }
        report = SpecificityReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit_sha=git_sha,
            git_dirty=git_dirty,
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            positive_manifest_sha256=pos_sha,
            negative_manifest_sha256=neg_sha,
            beta=float(beta),
            seed=int(seed),
            n_spatial_permutations=int(n_spatial_permutations),
            solver_spec=f"{pos_p} + {neg_p}",
            solver_sha256=compute_sha256(pos_p),
            solver_metadata=pos_meta,
            status="not_applicable_seed_required",
            reason=(
                "Solver requires orthosteric_keys (uses_orthosteric_seed=True); "
                "offline negative predictions reported under pseudo_seed_diagnostic."
            ),
            n_positive_total=len(pos_records),
            n_positive_failed=n_pos_failed,
            n_positive_no_pocket=n_pos_no_pocket,
            n_positive_saturated_ties=n_pos_sat,
            n_negative_total=len(neg_records),
            n_negative_failed=0,
            positive_records=pos_records,
            negative_records=[],
            pseudo_seed_diagnostic=pseudo_diag,
        )
    else:
        metrics, updated_pos, updated_neg = compute_specificity_summary(pos_records, neg_records)
        report = SpecificityReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit_sha=git_sha,
            git_dirty=git_dirty,
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            positive_manifest_sha256=pos_sha,
            negative_manifest_sha256=neg_sha,
            beta=float(beta),
            seed=int(seed),
            n_spatial_permutations=int(n_spatial_permutations),
            solver_spec=f"{pos_p} + {neg_p}",
            solver_sha256=compute_sha256(pos_p),
            solver_metadata=pos_meta,
            status="ok",
            reason=None,
            n_positive_total=len(updated_pos),
            n_positive_failed=n_pos_failed,
            n_positive_no_pocket=n_pos_no_pocket,
            n_positive_saturated_ties=n_pos_sat,
            n_negative_total=len(updated_neg),
            n_negative_failed=n_neg_failed,
            n_negative_no_pocket=n_neg_no_pocket,
            n_negative_saturated_ties=n_neg_sat,
            positive_records=updated_pos,
            negative_records=updated_neg,
            pseudo_seed_diagnostic=None,
            **metrics,
        )

    if output_path is not None:
        out = Path(output_path)
        if not out.is_absolute():
            out = root / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return report
