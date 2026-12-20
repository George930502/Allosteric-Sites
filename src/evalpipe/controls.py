"""Negative controls (Control 1, Universal Control 2A, Control 2B) and 5-Null-Model Engine (N1-N5).

Implements §6.2 and §6.2B of Evaluation Protocol v3.5:
- Negative Control 1: Random background (Mann-Whitney U + 10,000-draw permutation z-score)
- Universal Negative Control 2A: Geometry-independent matched BFS surface patches
  (20 deterministic non-overlapping patches + 10,000-draw BFS permutation null,
  with explicit logged stepped tolerance relaxation for extreme geometries like 1NKP)
- Supplementary Negative Control 2B: FPocket adapter with graceful fallback (never raises/NaN)
- Null N1: Maslov-Sneppen double-edge rewiring (exact degree sequence + covalent backbone intact)
- Null N2: Distance-shell weight shuffle (1.0 Å Cα shells, fixed adjacency & backbone)
- Null N3: Chemical-label ε_ij permutation (non-covalent edges, fixed adjacency & backbone)
- Null N4: 50 random contiguous surface seed patches disjoint from A ∪ X
- Null N5: Guarnera-Berezovsky (2016) SBSMMA / Kirchhoff virtual clamping via exact Woodbury update
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import warnings
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, stats

from evalpipe._validation import (
    DBL_MAX as _DBL_MAX,
)
from evalpipe._validation import (
    as_real_float_array as _as_real_float_array,
)
from evalpipe._validation import (
    validate_finite_float as _validate_finite_float,
)
from evalpipe._validation import (
    validate_strict_int as _validate_strict_int,
)
from evalpipe.metrics import jaccard_index
from evalpipe.projection import compute_ortho_exclusion_mask
from evalpipe.stats import (
    _pow2_scale,
    _rescale_finite,
    _safe_mean_1d,
    cliffs_delta,
)


def _safe_pvalue(p: float) -> float:
    """Return finite p-value in [0, 1], defaulting to 1.0 if NaN/Inf."""
    val = float(p)
    return 1.0 if not math.isfinite(val) else float(np.clip(val, 0.0, 1.0))


def _safe_stat(val: float) -> float:
    """Return finite float statistic, defaulting to 0.0 if NaN/Inf."""
    f = float(val)
    return 0.0 if not math.isfinite(f) else f


def _safe_null_mean_sd_z(
    obs_val: float,
    null_vals: np.ndarray,
) -> tuple[float, float, float]:
    """Scale-safe ``(mean, sample_sd, z_score)`` preventing underflow collapse and square overflow.

    Preserves exact float64 arithmetic on normal-scale inputs (``1e-100 <= scale <= 1e100``)
    while scale-normalizing extreme inputs (e.g. ``1e-13`` or ``1e200``), testing null
    degeneracy strictly against ``val_scale = max(|null_vals|)`` (never ``abs(obs_val)``),
    and capping extreme z-ratio overflow at ``±DBL_MAX``.
    """
    vals = np.asarray(null_vals, dtype=np.float64).ravel()
    n_vals = vals.size
    if n_vals == 0:
        return 0.0, 0.0, 0.0

    val_scale = float(np.max(np.abs(vals)))
    if not math.isfinite(val_scale) or val_scale == 0.0:
        return 0.0, 0.0, 0.0

    mean_s = 0.0
    sd_s = 0.0
    if 1e-100 <= val_scale <= 1e100:
        null_mean = float(np.mean(vals))
        mean_s = null_mean / val_scale
        if n_vals > 1:
            dev = vals - null_mean
            dev_scale = float(np.max(np.abs(dev)))
            if dev_scale == 0.0:
                null_sd = 0.0
                sd_s = 0.0
            elif 1e-100 <= dev_scale <= 1e100:
                null_sd = float(np.std(vals, ddof=1))
                sd_s = null_sd / val_scale
            else:
                null_sd = float(dev_scale * float(np.std(dev / dev_scale, ddof=1)))
                sd_s = null_sd / val_scale
        else:
            null_sd = 0.0
            sd_s = 0.0
    else:
        vals_s = vals / val_scale
        mean_s = float(np.mean(vals_s))
        null_mean = mean_s * val_scale
        if n_vals > 1:
            dev_s = vals_s - mean_s
            dev_scale = float(np.max(np.abs(dev_s)))
            if dev_scale > 0.0 and math.isfinite(dev_scale):
                sd_s = dev_scale * float(np.std(dev_s / dev_scale, ddof=1))
                with np.errstate(over="ignore", invalid="ignore"):
                    raw_null_sd = sd_s * val_scale
                null_sd = float(raw_null_sd) if math.isfinite(raw_null_sd) else _DBL_MAX
            else:
                null_sd = 0.0
                sd_s = 0.0
        else:
            null_sd = 0.0
            sd_s = 0.0

    obs_f = float(obs_val)
    if not (math.isfinite(obs_f) and math.isfinite(sd_s) and sd_s > 1e-12):
        return float(null_mean), float(null_sd), 0.0

    score_scale = max(abs(obs_f), val_scale)
    if not (score_scale > 0.0 and math.isfinite(score_scale)):
        return float(null_mean), float(null_sd), 0.0

    if 1e-100 <= val_scale <= 1e100 and 1e-100 <= score_scale <= 1e100 and math.isfinite(null_sd) and null_sd > 0.0:
        diff = obs_f - null_mean
        if diff == 0.0:
            z_score = 0.0
        else:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                z_val = float(diff / null_sd)
            z_score = z_val if math.isfinite(z_val) else math.copysign(_DBL_MAX, diff)
    else:
        val_to_score = val_scale / score_scale
        diff_r = (obs_f / score_scale) - (mean_s * val_to_score)
        sd_r = sd_s * val_to_score
        if diff_r == 0.0:
            z_score = 0.0
        elif sd_r > 0.0 and math.isfinite(sd_r):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                z_val = float(diff_r / sd_r)
            z_score = z_val if math.isfinite(z_val) else math.copysign(_DBL_MAX, diff_r)
        else:
            z_score = math.copysign(_DBL_MAX, diff_r)

    return float(null_mean), float(null_sd), float(z_score)


def _canonical_sort_keys(
    n: int,
    coords: np.ndarray,
    residue_keys: Sequence[str] | None = None,
) -> list[Any]:
    """Return per-residue canonical sort keys (residue_keys or rounded coordinate lex order)."""
    if residue_keys is not None:
        if len(residue_keys) != n:
            raise ValueError(f"residue_keys length {len(residue_keys)} != N={n}")
        return [str(k) for k in residue_keys]
    return [
        (
            round(float(coords[i, 0]), 6),
            round(float(coords[i, 1]), 6),
            round(float(coords[i, 2]), 6),
        )
        for i in range(n)
    ]


def _pairwise_dmat(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))


def negative_control_1_random_background(
    scores: Sequence[float] | np.ndarray,
    allo_indices: Sequence[int],
    ortho_indices: Sequence[int],
    exclude_indices: Sequence[int] | None = None,
    n_draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Negative Control 1: Random background comparison (§6.2).

    Compares ``P_allo`` against all non-orthosteric, non-allosteric residues via
    Mann-Whitney U and a 10,000-draw empirical permutation null (``seed=42``).
    """
    if isinstance(n_draws, (bool, np.bool_)) or not isinstance(n_draws, (int, np.integer)) or int(n_draws) <= 0:
        raise ValueError(f"n_draws must be a positive integer, got {n_draws!r}")
    n_draws = int(n_draws)

    arr = _as_real_float_array(scores, "scores", reject_bool=True).ravel()
    n = arr.size
    if n == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("scores must be non-empty and finite")

    allo_set = sorted({int(i) for i in allo_indices if 0 <= int(i) < n})
    ortho_set = {int(i) for i in ortho_indices if 0 <= int(i) < n}
    if exclude_indices is not None:
        ortho_set.update(int(i) for i in exclude_indices if 0 <= int(i) < n)

    if not allo_set:
        raise ValueError("allo_indices must contain at least one valid residue index")

    allo_arr = np.asarray(allo_set, dtype=int)
    bg_arr = np.asarray(
        [i for i in range(n) if i not in ortho_set and i not in set(allo_set)],
        dtype=int,
    )
    if bg_arr.size == 0:
        raise ValueError("No background residues remain after excluding orthosteric and allosteric")

    # Permutation pool: all non-orthosteric residues (allo ∪ bg).
    pool_arr = np.concatenate([allo_arr, bg_arr])
    raw_allo_scores = arr[allo_arr]
    raw_bg_scores = arr[bg_arr]
    raw_pool_scores = arr[pool_arr]
    pool_scale = float(np.max(np.abs(raw_pool_scores))) if raw_pool_scores.size > 0 else 0.0
    use_scale = pool_scale > 0.0 and math.isfinite(pool_scale) and not (1e-100 <= pool_scale <= 1e100)
    if use_scale:
        scale_out = _pow2_scale(pool_scale)
        allo_scores = raw_allo_scores / scale_out
        pool_scores = raw_pool_scores / scale_out
    else:
        scale_out = 1.0
        allo_scores = raw_allo_scores
        pool_scores = raw_pool_scores

    obs_mean_w = float(np.mean(allo_scores))

    # Rank-based statistics never overflow on finite float64 inputs; always compute on
    # raw unscaled scores so extreme dynamic range (e.g. 1e200 vs 1e-130) never underflows ties.
    mwu_gt = stats.mannwhitneyu(raw_allo_scores, raw_bg_scores, alternative="greater")
    mwu_two = stats.mannwhitneyu(raw_allo_scores, raw_bg_scores, alternative="two-sided")
    delta = cliffs_delta(raw_allo_scores, raw_bg_scores)

    m_pool = pool_scores.size
    k = allo_arr.size

    rng = np.random.default_rng(seed)
    null_means = np.empty(n_draws, dtype=float)
    chunk = 2000
    for start in range(0, n_draws, chunk):
        end = min(start + chunk, n_draws)
        b = end - start
        if k >= m_pool:
            null_means[start:end] = float(np.mean(pool_scores))
        else:
            rand_keys = rng.random((b, m_pool))
            chosen = np.argpartition(rand_keys, k, axis=1)[:, :k]
            null_means[start:end] = pool_scores[chosen].mean(axis=1)

    null_mean_w, null_sd_w, z_score = _safe_null_mean_sd_z(
        obs_mean_w,
        null_means,
    )
    p_emp = float((1 + int(np.sum(null_means >= obs_mean_w))) / (n_draws + 1))

    obs_mean = _safe_mean_1d(raw_allo_scores)
    bg_mean = _safe_mean_1d(raw_bg_scores)
    if use_scale:
        null_mean = _rescale_finite(null_mean_w, scale_out)
        null_sd = _rescale_finite(null_sd_w, scale_out)
    else:
        null_mean = null_mean_w
        null_sd = null_sd_w

    return {
        "obs_mean": obs_mean,
        "bg_mean": bg_mean,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "z_score": z_score,
        "p_empirical": p_emp,
        "mwu_statistic": _safe_stat(mwu_gt.statistic),
        "mwu_p_greater": _safe_pvalue(mwu_gt.pvalue),
        "mwu_p_two_sided": _safe_pvalue(mwu_two.pvalue),
        "cliffs_delta": float(delta),
        "n_allo": int(k),
        "n_background": int(bg_arr.size),
        "n_draws": int(n_draws),
        "seed": int(seed),
    }


def build_surface_adjacency(
    eligible_indices: np.ndarray,
    ca_dmat: np.ndarray,
    contact_cutoff_A: float = 8.0,
) -> tuple[list[list[int]], np.ndarray]:
    """Build local adjacency list (r <= contact_cutoff_A) and sub-distance matrix."""
    sub_dmat = ca_dmat[np.ix_(eligible_indices, eligible_indices)]
    m = eligible_indices.size
    adj: list[list[int]] = []
    for u in range(m):
        nbrs = np.where((sub_dmat[u] <= contact_cutoff_A) & (np.arange(m) != u))[0]
        # Order neighbors by rounded distance then canonical local index for permutation invariance.
        nbr_list = sorted(
            (int(idx) for idx in nbrs),
            key=lambda idx: (round(float(sub_dmat[u, idx]), 9), idx),
        )
        adj.append(nbr_list)
    return adj, sub_dmat


def grow_bfs_patch_deterministic(
    seed_local: int,
    patch_size: int,
    adj: list[list[int]],
    sub_dmat: np.ndarray,
) -> list[int]:
    """Grow a compact deterministic BFS patch of size ``patch_size`` from ``seed_local``."""
    m = len(adj)
    target_k = min(patch_size, m)
    visited = {seed_local}
    patch = [seed_local]
    queue: deque[int] = deque([seed_local])

    while len(patch) < target_k:
        if queue:
            u = queue.popleft()
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    patch.append(v)
                    queue.append(v)
                    if len(patch) >= target_k:
                        break
        else:
            # Disconnected component fallback: jump to closest unvisited eligible residue.
            dists = sub_dmat[seed_local]
            unvisited = [idx for idx in range(m) if idx not in visited]
            if not unvisited:
                break
            nxt = min(unvisited, key=lambda idx: (float(dists[idx]), idx))
            visited.add(nxt)
            patch.append(nxt)
            queue.append(nxt)
    return patch


def _grow_bfs_patch_random(
    seed_local: int,
    patch_size: int,
    adj: list[list[int]],
    sub_dmat: np.ndarray,
    rng: np.random.Generator,
) -> list[int]:
    """Grow a randomized-frontier BFS contiguous patch of size ``patch_size``."""
    m = len(adj)
    target_k = min(patch_size, m)
    visited = {seed_local}
    patch = [seed_local]
    frontier: deque[int] = deque([seed_local])

    while len(patch) < target_k:
        if frontier:
            u = frontier.popleft()
            nbrs = adj[u]
            if len(nbrs) > 1:
                perm = rng.permutation(len(nbrs))
                iter_nbrs = [nbrs[int(p)] for p in perm]
            else:
                iter_nbrs = nbrs
            for v in iter_nbrs:
                if v not in visited:
                    visited.add(v)
                    patch.append(v)
                    frontier.append(v)
                    if len(patch) >= target_k:
                        break
        else:
            dists = sub_dmat[seed_local]
            best_idx = -1
            best_d = float("inf")
            for idx in range(m):
                if idx not in visited:
                    d = float(dists[idx])
                    if d < best_d:
                        best_d = d
                        best_idx = idx
            if best_idx < 0:
                break
            visited.add(best_idx)
            patch.append(best_idx)
            frontier.append(best_idx)
    return patch


def negative_control_2a_matched_surface_patches(
    scores: Sequence[float] | np.ndarray,
    ca_coords: np.ndarray,
    burial: Sequence[float] | np.ndarray,
    ortho_indices: Sequence[int],
    allo_indices: Sequence[int],
    surface_mask: Sequence[bool] | np.ndarray | None = None,
    ca_dmat: np.ndarray | None = None,
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] | None = None,
    ortho_partner_coords: np.ndarray | None = None,
    residue_keys: Sequence[str] | None = None,
    allo_sites_indices: Sequence[Sequence[int]] | None = None,
    exclude_indices: Sequence[int] | None = None,
    ortho_buffer_A: float = 0.0,
    allo_buffer_A: float = 8.0,
    contact_cutoff_A: float = 8.0,
    burial_tol_frac: float = 0.15,
    dist_tol_A: float = 2.5,
    n_bank: int = 20,
    max_bank_ji: float = 0.25,
    n_draws: int = 10000,
    n_patch_draws: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Universal Negative Control 2A: Geometry-independent matched surface patches (§6.2, Protocol v3.5).

    Masks orthosteric residues directly (with default ``ortho_buffer_A = 0.0``; an
    optional positive ``ortho_buffer_A`` applies strictly around ``ortho_partner_coords``
    when provided) plus an 8.0 Å Cα buffer around ``P_allo`` for the 20-patch matched
    BFS bank.

    Protocol v3.5 statistical calibration:
    - Primary p-value (``p_primary``): ``p_empirical_contiguous_patch``, the
      single-patch symmetry-preserving contiguous BFS surface-patch permutation null.
    - Residue-level Mann-Whitney U (``mwu_p_greater`` / ``mwu_p_two_sided``) comparing
      ``P_allo`` against the 20-patch bank residue union is reported as an uncalibrated
      diagnostic (``mwu_uncalibrated_diagnostic = True``).
    - 10,000-draw empirical permutation null: pool-inclusive surface score permutation
      across ALL non-orthosteric surface residues (including ``P_allo`` + eligible
      surface pool), preserving exact null exchangeability under i.i.d. noise.
    - Sets ``relaxation_warning = True`` whenever the 20-patch bank relaxes beyond
      ``{"exact", "dist_strict_burial_rel", "dist_strict_overlap_rel"}`` or requires padding.
    """
    n_draws = _validate_strict_int(n_draws, "n_draws", min_value=1)
    if n_patch_draws is not None:
        n_patch_draws = _validate_strict_int(n_patch_draws, "n_patch_draws", min_value=1)
    n_bank = _validate_strict_int(n_bank, "n_bank", min_value=1)
    ortho_buffer_A = _validate_finite_float(ortho_buffer_A, "ortho_buffer_A", min_value=0.0)
    allo_buffer_A = _validate_finite_float(allo_buffer_A, "allo_buffer_A", min_value=0.0)
    contact_cutoff_A = _validate_finite_float(contact_cutoff_A, "contact_cutoff_A", min_value=0.0)
    burial_tol_frac = _validate_finite_float(burial_tol_frac, "burial_tol_frac", min_value=0.0)
    dist_tol_A = _validate_finite_float(dist_tol_A, "dist_tol_A", min_value=0.0)
    max_bank_ji = _validate_finite_float(max_bank_ji, "max_bank_ji", min_value=0.0, max_value=1.0)

    arr_scores = _as_real_float_array(scores, "scores", reject_bool=True).ravel()
    coords = _as_real_float_array(ca_coords, "ca_coords", reject_bool=True)
    arr_burial = _as_real_float_array(burial, "burial", reject_bool=True).ravel()
    n = arr_scores.size
    if coords.shape != (n, 3) or arr_burial.size != n:
        raise ValueError("Shape mismatch among scores, ca_coords, and burial")
    if not (np.all(np.isfinite(arr_scores)) and np.all(np.isfinite(coords)) and np.all(np.isfinite(arr_burial))):
        raise ValueError("scores, ca_coords, and burial must be finite")

    canon_keys = _canonical_sort_keys(n, coords, residue_keys=residue_keys)
    canon_order = sorted(range(n), key=lambda i: canon_keys[i])
    canon_rank = np.empty(n, dtype=np.int64)
    for r, idx in enumerate(canon_order):
        canon_rank[idx] = r

    if ca_dmat is None:
        dmat = _pairwise_dmat(coords)
    else:
        dmat = _as_real_float_array(ca_dmat, "ca_dmat", reject_bool=True)
        if dmat.shape != (n, n):
            raise ValueError(f"ca_dmat shape {dmat.shape} != {(n, n)}")
    if not np.all(np.isfinite(dmat)):
        raise ValueError("ca_dmat must be finite")
    allo_arr = np.asarray(
        sorted({int(i) for i in allo_indices if 0 <= int(i) < n}, key=lambda i: int(canon_rank[i])),
        dtype=int,
    )
    ortho_arr = np.asarray(
        sorted({int(i) for i in ortho_indices if 0 <= int(i) < n}, key=lambda i: int(canon_rank[i])),
        dtype=int,
    )
    if allo_arr.size == 0:
        raise ValueError("allo_indices must be non-empty")

    # Resolve per-site pocket sizes for multi-site targets so Control 2A never fuses
    # symmetric subunit pockets into one giant super-patch, and compute dist_to_ortho
    # via minimum distance to any orthosteric residue rather than collapsing onto the
    # empty oligomer centroid.
    site_sizes: list[int] = []
    if allo_sites_indices:
        for site in allo_sites_indices:
            valid_site = sorted({int(i) for i in site if 0 <= int(i) < n})
            if valid_site:
                site_sizes.append(len(valid_site))
    if not site_sizes:
        site_sizes = [int(allo_arr.size)]

    k_total = int(allo_arr.size)
    k = max(1, round(float(np.mean(site_sizes))))
    target_burial = float(np.mean(arr_burial[allo_arr]))
    if ortho_arr.size > 0:
        dist_to_ortho = np.min(dmat[:, ortho_arr], axis=1)
    else:
        protein_centroid = np.mean(coords, axis=0)
        dist_to_ortho = np.linalg.norm(coords - protein_centroid[None, :], axis=1)
    target_dist = float(np.mean(dist_to_ortho[allo_arr]))

    # Exclusion masks: orthosteric (default ortho_buffer_A=0.0; optional positive buffer
    # strictly around ortho_partner_coords if supplied) and allosteric (+8.0 Å Cα buffer
    # for disjoint bank patches).
    ortho_excl = compute_ortho_exclusion_mask(
        n=n,
        ca_coords=coords,
        ortho_indices=ortho_arr,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
        ortho_partner_coords=ortho_partner_coords,
        ortho_buffer_A=ortho_buffer_A,
    )
    min_dist_allo = np.min(dmat[:, allo_arr], axis=1)
    allo_excl = min_dist_allo <= float(allo_buffer_A)
    allo_excl[allo_arr] = True

    sec_excl = np.zeros(n, dtype=bool)
    if exclude_indices is not None:
        allo_set_idx = set(allo_arr.tolist())
        for idx in exclude_indices:
            ii = int(idx)
            if 0 <= ii < n and ii not in allo_set_idx:
                sec_excl[ii] = True

    if surface_mask is None:
        surf_mask = np.ones(n, dtype=bool)
    else:
        surf_mask = np.asarray(surface_mask, dtype=bool).ravel()

    eligible_mask = surf_mask & (~ortho_excl) & (~allo_excl) & (~sec_excl)
    relaxation_log: list[str] = []

    if int(np.sum(eligible_mask)) < k:
        # Extreme geometry safeguard: drop surface filter first, keep exclusions.
        relaxation_log.append(
            f"eligible_surface={int(np.sum(eligible_mask))} < k={k}; "
            "relaxed surface_mask while keeping ortho/allo/secondary exclusions"
        )
        eligible_mask = (~ortho_excl) & (~allo_excl) & (~sec_excl)
    if int(np.sum(eligible_mask)) < k:
        relaxation_log.append(
            f"eligible_after_buffers={int(np.sum(eligible_mask))} < k={k}; "
            "relaxed buffers to direct exclusion of ortho, allo, and secondary indices only"
        )
        eligible_mask = (~sec_excl).copy()
        eligible_mask[ortho_arr] = False
        eligible_mask[allo_arr] = False

    # Canonical ordering of eligible indices guarantees strict permutation invariance.
    eligible_indices = np.asarray(
        [i for i in canon_order if eligible_mask[i]],
        dtype=int,
    )
    m_elig = eligible_indices.size
    if m_elig == 0:
        raise ValueError("No eligible residues available for Control 2A")

    adj, sub_dmat = build_surface_adjacency(eligible_indices, dmat, contact_cutoff_A)
    elig_burial = arr_burial[eligible_indices]
    elig_dist = dist_to_ortho[eligible_indices]
    effective_k = min(k, m_elig)

    # Generate deterministic + seeded BFS candidate pool for the 20-patch bank.
    rng = np.random.default_rng(seed)
    seen_sets: set[frozenset[int]] = set()
    # Store (canon_rank_set, canon_rank_list, global_idx_list, mean_burial, mean_dist)
    candidates: list[tuple[frozenset[int], list[int], list[int], float, float]] = []

    def _add_candidate(local_patch: list[int]) -> None:
        g_idx = [int(eligible_indices[u]) for u in local_patch]
        c_ranks = sorted(int(canon_rank[i]) for i in g_idx)
        key = frozenset(c_ranks)
        if key in seen_sets:
            return
        seen_sets.add(key)
        p_bur = float(np.mean(elig_burial[local_patch]))
        p_dst = float(np.mean(elig_dist[local_patch]))
        g_sorted = sorted(g_idx, key=lambda i: int(canon_rank[i]))
        candidates.append((key, c_ranks, g_sorted, p_bur, p_dst))

    for u in range(m_elig):
        _add_candidate(grow_bfs_patch_deterministic(u, effective_k, adj, sub_dmat))

    # Add seeded randomized-frontier BFS candidates for richer non-overlapping coverage.
    n_extra = max(400, min(1200, m_elig * 6))
    for _ in range(n_extra):
        u = int(rng.integers(0, m_elig))
        _add_candidate(_grow_bfs_patch_random(u, effective_k, adj, sub_dmat, rng))

    # Stepped tolerance relaxation schedule:
    # Preserve orthosteric-distance matching BEFORE relaxing burial or overlap.
    # Tuple: (level_name, burial_tol_frac, dist_tol_A, max_ji, min_bank_size).
    tol_schedule: list[tuple[str, float, float, float, int]] = [
        ("exact", burial_tol_frac, dist_tol_A, max_bank_ji, n_bank),
        (
            "dist_strict_burial_rel",
            max(burial_tol_frac, 0.40),
            dist_tol_A,
            max(max_bank_ji, 0.35),
            n_bank,
        ),
        (
            "dist_strict_overlap_rel",
            float("inf"),
            max(dist_tol_A, 3.0),
            max(max_bank_ji, 0.50),
            max(8, n_bank // 2),
        ),
        (
            "dist_moderate",
            float("inf"),
            max(dist_tol_A, 5.0),
            max(max_bank_ji, 0.50),
            max(8, n_bank // 2),
        ),
        (
            "relaxed_dist_10A",
            float("inf"),
            10.0,
            max(max_bank_ji, 0.50),
            max(8, n_bank // 2),
        ),
        (
            "unconstrained_ji50",
            float("inf"),
            float("inf"),
            max(max_bank_ji, 0.50),
            max(8, n_bank // 2),
        ),
        (
            "unconstrained_ji85",
            float("inf"),
            float("inf"),
            0.85,
            max(5, n_bank // 4),
        ),
    ]

    burial_denom = max(abs(target_burial), 1.0)
    dist_denom = max(dist_tol_A, 1.0)
    bank_patches: list[list[int]] = []
    bank_sets: list[frozenset[int]] = []
    tolerance_level_used = "exact"
    used_burial_tol = burial_tol_frac
    used_dist_tol = dist_tol_A
    used_max_ji = max_bank_ji
    padded_bank = False

    for level_name, b_tol, d_tol, ji_cap, min_bank_req in tol_schedule:
        matching: list[tuple[float, list[int], list[int], frozenset[int]]] = []
        for c_set, c_ranks, g_list, p_bur, p_dst in candidates:
            b_rel = abs(p_bur - target_burial) / burial_denom
            d_abs = abs(p_dst - target_dist)
            if b_rel <= b_tol and d_abs <= d_tol:
                err = round(3.0 * (d_abs / dist_denom) + b_rel, 12)
                matching.append((err, c_ranks, g_list, c_set))
        matching.sort(key=lambda item: (item[0], item[1]))

        selected_lists: list[list[int]] = []
        selected_sets: list[frozenset[int]] = []
        for _, _c_ranks, g_list, c_set in matching:
            if all(jaccard_index(c_set, prev) <= ji_cap for prev in selected_sets):
                selected_lists.append(g_list)
                selected_sets.append(c_set)
                if len(selected_lists) >= n_bank:
                    break

        if len(selected_lists) >= min_bank_req:
            bank_patches = selected_lists
            bank_sets = selected_sets
            tolerance_level_used = level_name
            used_burial_tol = b_tol
            used_dist_tol = d_tol
            used_max_ji = ji_cap
            break
        else:
            if len(selected_lists) > len(bank_patches):
                bank_patches = selected_lists
                bank_sets = selected_sets
                tolerance_level_used = level_name
                used_burial_tol = b_tol
                used_dist_tol = d_tol
                used_max_ji = ji_cap
            relaxation_log.append(
                f"level={level_name} (burial_tol={b_tol}, dist_tol={d_tol}, max_ji={ji_cap}) "
                f"yielded {len(selected_lists)}/{min_bank_req} patches; stepping to next level"
            )

    # If tiny/extreme structure still has < min_pad unique patches, pad deterministically from best matches.
    min_pad_target = max(5, n_bank // 4)
    if len(bank_patches) < min_pad_target and candidates:
        padded_bank = True
        ranked_all = sorted(
            candidates,
            key=lambda item: (
                round(
                    3.0 * (abs(item[4] - target_dist) / dist_denom) + abs(item[3] - target_burial) / burial_denom,
                    12,
                ),
                item[1],
            ),
        )
        for c_set, _c_ranks, g_list, _, _ in ranked_all:
            if c_set not in bank_sets:
                bank_patches.append(g_list)
                bank_sets.append(c_set)
                if len(bank_patches) >= min_pad_target:
                    break
        relaxation_log.append(f"padded bank to {len(bank_patches)} patches from best-matched BFS candidates")

    relaxation_warning = bool(
        padded_bank or (tolerance_level_used not in {"exact", "dist_strict_burial_rel", "dist_strict_overlap_rel"})
    )

    bank_patch_dists = [float(np.mean(dist_to_ortho[p])) for p in bank_patches]
    bank_mean_dist_A = float(np.mean(bank_patch_dists)) if bank_patch_dists else float(target_dist)
    mean_dist_gap_A = float(target_dist - bank_mean_dist_A)
    distance_matched_valid = bool(abs(mean_dist_gap_A) <= 3.0)

    # Distance-Shell Residue Null (Protocol v3.5): exact zero-distance-bias residue-level Control 2A test.
    # Compares P_allo directly against non-orthosteric eligible surface residues within target_dist +/- 3.0 A
    # (expanding to +/- 5.0 A only if < 20 residues, else all eligible surface).
    shell_3 = eligible_indices[np.abs(elig_dist - target_dist) <= 3.0]
    if shell_3.size >= 20:
        dist_shell_idx = shell_3
        dist_shell_tol_A: float | None = 3.0
    else:
        shell_5 = eligible_indices[np.abs(elig_dist - target_dist) <= 5.0]
        if shell_5.size >= 20:
            dist_shell_idx = shell_5
            dist_shell_tol_A = 5.0
        else:
            dist_shell_idx = eligible_indices
            dist_shell_tol_A = None
    # Build permutation pool and bank union first so score scale normalization covers
    # strictly the used non-orthosteric residues (ignoring excluded orthosteric outliers).
    bank_union_residues = sorted({idx for p in bank_patches for idx in p}, key=lambda i: int(canon_rank[i]))
    perm_pool_mask = ((surf_mask & (~ortho_excl)) | eligible_mask) & (~sec_excl)
    perm_pool_mask[allo_arr] = True
    perm_pool_indices = np.asarray(
        [i for i in canon_order if perm_pool_mask[i]],
        dtype=int,
    )
    used_score_idx = np.unique(
        np.concatenate(
            [
                perm_pool_indices,
                allo_arr,
                dist_shell_idx,
                np.asarray(bank_union_residues, dtype=int),
            ]
        )
    )
    score_scale = float(np.max(np.abs(arr_scores[used_score_idx]))) if used_score_idx.size > 0 else 0.0
    use_scale = score_scale > 0.0 and math.isfinite(score_scale) and not (1e-100 <= score_scale <= 1e100)
    if use_scale:
        scale_out = _pow2_scale(score_scale)
        work_scores = np.zeros_like(arr_scores, dtype=np.float64)
        work_scores[used_score_idx] = arr_scores[used_score_idx] / scale_out
    else:
        scale_out = 1.0
        work_scores = arr_scores

    raw_obs_scores = arr_scores[allo_arr]
    raw_dist_shell_scores = arr_scores[dist_shell_idx]
    dist_shell_mwu = stats.mannwhitneyu(raw_obs_scores, raw_dist_shell_scores, alternative="greater")
    dist_shell_mwu_p_greater = _safe_pvalue(dist_shell_mwu.pvalue)
    dist_shell_n_residues = int(dist_shell_idx.size)

    # Compute residue-level Mann-Whitney U and Cliff's delta on raw unscaled finite scores
    # so cross-scale peaks (e.g. 1e200 vs 1e-130) never collapse sub-peak ranks into 0.0 ties.
    obs_scores = work_scores[allo_arr]
    obs_mean_w = float(np.mean(obs_scores))
    bank_patch_means = np.asarray([_safe_mean_1d(arr_scores[p]) for p in bank_patches], dtype=float)
    raw_bank_res_scores = arr_scores[bank_union_residues]

    mwu_res_gt = stats.mannwhitneyu(raw_obs_scores, raw_bank_res_scores, alternative="greater")
    mwu_res_two = stats.mannwhitneyu(raw_obs_scores, raw_bank_res_scores, alternative="two-sided")
    res_cliffs_delta = float(cliffs_delta(raw_obs_scores, raw_bank_res_scores))

    # 10,000-draw pool-inclusive surface score permutation null (seed=seed+1000).
    # Exchangeable pool = all non-orthosteric, non-secondary surface residues (including P_allo + eligible pool).
    pool_scores = work_scores[perm_pool_indices]
    m_pool = int(pool_scores.size)
    k_perm = min(k_total, m_pool)

    null_rng = np.random.default_rng(seed + 1000)
    null_means = np.empty(n_draws, dtype=float)
    chunk = 2000
    for start in range(0, n_draws, chunk):
        end = min(start + chunk, n_draws)
        b = end - start
        if k_perm >= m_pool:
            null_means[start:end] = float(np.mean(pool_scores))
        else:
            rand_keys = null_rng.random((b, m_pool))
            chosen = np.argpartition(rand_keys, k_perm, axis=1)[:, :k_perm]
            null_means[start:end] = pool_scores[chosen].mean(axis=1)

    null_mean_w, null_sd_w, z_score = _safe_null_mean_sd_z(
        obs_mean_w,
        null_means,
    )
    p_emp = float((1 + int(np.sum(null_means >= obs_mean_w))) / (n_draws + 1))

    # Contiguous surface-patch empirical permutation null (Protocol v3.5):
    # ALWAYS sample 1 contiguous BFS patch of representative single-site size per null draw,
    # even on multi-site symmetric homo-oligomers (K >= 2). For symmetric SE(3)-invariant
    # solvers, the K copies of the true site have correlation rho = 1.0, so obs_mean has the
    # variance of 1 patch — NOT K independent patches (averaging K independent patches shrank
    # patch_null_sd by sqrt(K), inflating patch_z_score up to 2.45x on hexamers).
    n_patch_null_draws = max(1, min(int(n_draws), 2000)) if n_patch_draws is None else max(1, int(n_patch_draws))
    pool_adj, pool_dmat = build_surface_adjacency(perm_pool_indices, dmat, contact_cutoff_A)
    pool_dists = dist_to_ortho[perm_pool_indices]
    single_site_k = min(k, m_pool)
    shell_seed_local = np.flatnonzero(np.abs(pool_dists - target_dist) <= 5.0)
    if shell_seed_local.size < max(20, single_site_k):
        shell_seed_local = np.arange(m_pool, dtype=int)
    patch_rng = np.random.default_rng(seed + 2000)
    patch_null_means = np.empty(n_patch_null_draws, dtype=float)
    if single_site_k >= m_pool:
        patch_null_means[:] = float(np.mean(pool_scores))
    else:
        for draw_idx in range(n_patch_null_draws):
            u_seed = int(shell_seed_local[int(patch_rng.integers(0, shell_seed_local.size))])
            local_patch = _grow_bfs_patch_random(u_seed, single_site_k, pool_adj, pool_dmat, patch_rng)
            patch_null_means[draw_idx] = float(np.mean(pool_scores[local_patch]))

    patch_null_mean_w, patch_null_sd_w, patch_z_score = _safe_null_mean_sd_z(
        obs_mean_w,
        patch_null_means,
    )
    p_emp_contiguous = float((1 + int(np.sum(patch_null_means >= obs_mean_w))) / (n_patch_null_draws + 1))

    obs_mean = _safe_mean_1d(raw_obs_scores)
    if use_scale:
        null_mean = _rescale_finite(null_mean_w, scale_out)
        null_sd = _rescale_finite(null_sd_w, scale_out)
        patch_null_mean = _rescale_finite(patch_null_mean_w, scale_out)
        patch_null_sd = _rescale_finite(patch_null_sd_w, scale_out)
    else:
        null_mean = null_mean_w
        null_sd = null_sd_w
        patch_null_mean = patch_null_mean_w
        patch_null_sd = patch_null_sd_w

    # Verify max pairwise JI in the emitted bank.
    max_observed_ji = 0.0
    for i in range(len(bank_sets)):
        for j in range(i + 1, len(bank_sets)):
            ji = jaccard_index(bank_sets[i], bank_sets[j])
            max_observed_ji = max(max_observed_ji, ji)

    return {
        "obs_mean": obs_mean,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "z_score": z_score,
        "p_empirical": p_emp,
        "patch_null_mean": patch_null_mean,
        "patch_null_sd": patch_null_sd,
        "patch_z_score": patch_z_score,
        "p_empirical_contiguous_patch": p_emp_contiguous,
        "primary_p_method": "contiguous_surface_patch_permutation",
        "p_primary": p_emp_contiguous,
        "mwu_uncalibrated_diagnostic": True,
        "n_patch_null_draws": int(n_patch_null_draws),
        "mwu_primary_method": "residue_level",
        "mwu_p_greater": _safe_pvalue(mwu_res_gt.pvalue),
        "mwu_p_two_sided": _safe_pvalue(mwu_res_two.pvalue),
        "mwu_residue_statistic": _safe_stat(mwu_res_gt.statistic),
        "cliffs_delta": res_cliffs_delta,
        "bank_patches": bank_patches,
        "bank_patch_means": [float(v) for v in bank_patch_means],
        "n_bank_patches": len(bank_patches),
        "max_bank_ji_observed": float(max_observed_ji),
        "n_eligible_residues": int(m_elig),
        "n_perm_pool_residues": int(m_pool),
        "patch_size": int(effective_k),
        "site_sizes": list(site_sizes),
        "n_allosteric_sites": len(site_sizes),
        "patch_null_strategy": "single_patch_symmetry_preserving",
        "n_secondary_excluded": int(np.sum(sec_excl)),
        "target_burial": target_burial,
        "target_dist_to_ortho_A": target_dist,
        "bank_mean_dist_A": bank_mean_dist_A,
        "mean_dist_gap_A": mean_dist_gap_A,
        "distance_matched_valid": distance_matched_valid,
        "dist_shell_mwu_p_greater": dist_shell_mwu_p_greater,
        "dist_shell_n_residues": dist_shell_n_residues,
        "dist_shell_tol_A": dist_shell_tol_A,
        "tolerance_level_used": tolerance_level_used,
        "relaxation_warning": relaxation_warning,
        "used_burial_tol_frac": float(used_burial_tol) if np.isfinite(used_burial_tol) else None,
        "used_dist_tol_A": float(used_dist_tol) if np.isfinite(used_dist_tol) else None,
        "used_max_ji": float(used_max_ji),
        "relaxation_log": relaxation_log,
        "n_draws": int(n_draws),
        "seed": int(seed),
    }


def _parse_fpocket_pocket_pdb(
    pocket_pdb: Path,
    key_to_idx: dict[str, int],
) -> tuple[list[int], np.ndarray | None]:
    """Parse an FPocket ``pocket*_atm.pdb`` file into canonical residue indices and centroid."""
    res_indices: set[int] = set()
    coords: list[list[float]] = []
    with pocket_pdb.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            raw_line = line.rstrip("\r\n")
            if raw_line[:6] not in ("ATOM  ", "HETATM"):
                continue
            if len(raw_line) < 54:
                continue
            chain = raw_line[21].strip()
            resseq_str = raw_line[22:26].strip()
            icode = raw_line[26].strip()
            try:
                x = float(raw_line[30:38])
                y = float(raw_line[38:46])
                z = float(raw_line[46:54])
            except ValueError:
                continue
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            coords.append([x, y, z])
            key = f"{chain}:{resseq_str}{icode}"
            if key in key_to_idx:
                res_indices.add(key_to_idx[key])
    if not coords:
        return sorted(res_indices), None
    arr_coords = np.asarray(coords, dtype=float)
    if not bool(np.all(np.isfinite(arr_coords))):
        return sorted(res_indices), None
    with np.errstate(over="ignore", invalid="ignore"):
        centroid = np.mean(arr_coords, axis=0)
    if not bool(np.all(np.isfinite(centroid))):
        return sorted(res_indices), None
    return sorted(res_indices), centroid


def negative_control_2b_fpocket(
    scores: Sequence[float] | np.ndarray,
    ca_coords: np.ndarray,
    allo_indices: Sequence[int],
    ortho_indices: Sequence[int],
    key_to_idx: dict[str, int],
    pdb_path: str | Path | None = None,
    min_decoys: int = 3,
    min_centroid_sep_A: float = 10.0,
    timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Supplementary Negative Control 2B: FPocket concave decoy adapter (§6.2).

    Checks ``shutil.which("fpocket")``. If FPocket is missing, fails, or yields
    fewer than ``min_decoys`` (3) non-overlapping cavities (JI == 0, centroid > 10 Å),
    cleanly returns ``fpocket_insufficient=True, n_fpocket_decoys=0, p_value=None``
    without raising or emitting ``NaN``.
    """
    min_decoys = _validate_strict_int(min_decoys, "min_decoys", min_value=1)
    min_centroid_sep_A = _validate_finite_float(min_centroid_sep_A, "min_centroid_sep_A", min_value=0.0)
    timeout_sec = _validate_finite_float(timeout_sec, "timeout_sec", min_value=0.0, strict_low=True)
    arr_scores = _as_real_float_array(scores, "scores", reject_bool=True).ravel()
    coords = _as_real_float_array(ca_coords, "ca_coords", reject_bool=True)
    n = arr_scores.size
    if coords.shape != (n, 3):
        raise ValueError(f"Shape mismatch between scores ({arr_scores.shape}) and ca_coords ({coords.shape})")
    if not (np.all(np.isfinite(arr_scores)) and np.all(np.isfinite(coords))):
        raise ValueError("scores and ca_coords must be finite")
    allo_set = {int(i) for i in allo_indices if 0 <= int(i) < n}
    ortho_set = {int(i) for i in ortho_indices if 0 <= int(i) < n}
    if not allo_set:
        raise ValueError("allo_indices must be non-empty")

    fpocket_bin = shutil.which("fpocket")
    if fpocket_bin is None:
        return {
            "protocol_role": "optional_diagnostic",
            "fpocket_available": False,
            "fpocket_insufficient": True,
            "n_fpocket_decoys": 0,
            "p_value": None,
            "mwu_p_two_sided": None,
            "z_score": None,
            "decoy_pockets": [],
            "reason": "fpocket binary not installed; falling back to Universal Control 2A",
        }

    if pdb_path is None or not Path(pdb_path).exists():
        return {
            "protocol_role": "optional_diagnostic",
            "fpocket_available": True,
            "fpocket_insufficient": True,
            "n_fpocket_decoys": 0,
            "p_value": None,
            "mwu_p_two_sided": None,
            "z_score": None,
            "decoy_pockets": [],
            "reason": "pdb_path not provided or does not exist; falling back to Control 2A",
        }

    allo_centroid = np.mean(coords[sorted(allo_set)], axis=0)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(pdb_path)
            local_pdb = Path(tmpdir) / src.name
            shutil.copy2(src, local_pdb)
            proc = subprocess.run(
                [fpocket_bin, "-f", str(local_pdb)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                check=False,
            )
            if proc.returncode != 0:
                return {
                    "protocol_role": "optional_diagnostic",
                    "fpocket_available": True,
                    "fpocket_insufficient": True,
                    "n_fpocket_decoys": 0,
                    "p_value": None,
                    "mwu_p_two_sided": None,
                    "z_score": None,
                    "decoy_pockets": [],
                    "reason": f"fpocket exited with status {proc.returncode}",
                }

            out_dir = Path(tmpdir) / f"{local_pdb.stem}_out" / "pockets"
            if not out_dir.exists():
                return {
                    "protocol_role": "optional_diagnostic",
                    "fpocket_available": True,
                    "fpocket_insufficient": True,
                    "n_fpocket_decoys": 0,
                    "p_value": None,
                    "mwu_p_two_sided": None,
                    "z_score": None,
                    "decoy_pockets": [],
                    "reason": "fpocket produced no pockets directory",
                }

            valid_decoys: list[list[int]] = []
            for p_file in sorted(out_dir.glob("pocket*_atm.pdb")):
                res_idx, centroid = _parse_fpocket_pocket_pdb(p_file, key_to_idx)
                if not res_idx or centroid is None or not bool(np.all(np.isfinite(centroid))):
                    continue
                res_set = set(res_idx)
                if (res_set & allo_set) or (res_set & ortho_set):
                    continue
                sep_dist = float(np.linalg.norm(centroid - allo_centroid))
                if not math.isfinite(sep_dist) or not (sep_dist > float(min_centroid_sep_A)):
                    continue
                valid_decoys.append(res_idx)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {
            "protocol_role": "optional_diagnostic",
            "fpocket_available": True,
            "fpocket_insufficient": True,
            "n_fpocket_decoys": 0,
            "p_value": None,
            "mwu_p_two_sided": None,
            "z_score": None,
            "decoy_pockets": [],
            "reason": f"fpocket execution failed: {exc}",
        }

    if len(valid_decoys) < min_decoys:
        return {
            "protocol_role": "optional_diagnostic",
            "fpocket_available": True,
            "fpocket_insufficient": True,
            "n_fpocket_decoys": len(valid_decoys),
            "p_value": None,
            "mwu_p_two_sided": None,
            "z_score": None,
            "decoy_pockets": valid_decoys,
            "reason": f"only {len(valid_decoys)} valid non-overlapping cavities (< {min_decoys})",
        }

    allo_sorted = sorted(allo_set)
    decoy_union = sorted({idx for p in valid_decoys for idx in p})
    raw_obs_scores = arr_scores[allo_sorted]
    raw_decoy_scores = arr_scores[decoy_union]
    obs_mean = _safe_mean_1d(raw_obs_scores)
    decoy_means = np.asarray([_safe_mean_1d(arr_scores[p]) for p in valid_decoys], dtype=np.float64)
    mwu_gt = stats.mannwhitneyu(raw_obs_scores, raw_decoy_scores, alternative="greater")
    mwu_two = stats.mannwhitneyu(raw_obs_scores, raw_decoy_scores, alternative="two-sided")
    _, _, z_score = _safe_null_mean_sd_z(obs_mean, decoy_means)

    return {
        "protocol_role": "optional_diagnostic",
        "fpocket_available": True,
        "fpocket_insufficient": False,
        "n_fpocket_decoys": len(valid_decoys),
        "p_value": _safe_pvalue(mwu_gt.pvalue),
        "mwu_p_two_sided": _safe_pvalue(mwu_two.pvalue),
        "z_score": z_score,
        "decoy_pockets": valid_decoys,
        "reason": "ok",
    }


def null_n1_maslov_sneppen(
    adj_weights: np.ndarray,
    backbone_mask: np.ndarray,
    n_replicates: int = 100,
    swaps_per_edge: int = 5,
    seed: int = 42,
) -> list[np.ndarray]:
    """Null N1: Maslov-Sneppen double-edge rewiring (§6.2B).

    Preserves the EXACT unweighted degree sequence ``{k_i}`` of every node and
    keeps all covalent backbone edges (``backbone_mask``) completely intact.
    """
    n_replicates = _validate_strict_int(n_replicates, "n_replicates", min_value=1)
    swaps_per_edge = _validate_strict_int(swaps_per_edge, "swaps_per_edge", min_value=0)
    w = _as_real_float_array(adj_weights, "adj_weights", reject_bool=True)
    bb = np.asarray(backbone_mask, dtype=bool)
    n = w.shape[0]
    if w.shape != (n, n) or bb.shape != (n, n):
        raise ValueError("adj_weights and backbone_mask must be square (N, N)")
    if not np.all(np.isfinite(w)):
        raise ValueError("adj_weights must contain only finite values.")

    # Symmetrize upper triangle as canonical undirected graph.
    w_sym = np.triu(w, k=1)
    bb_sym = np.triu(bb, k=1)

    bb_edges_i, bb_edges_j = np.where(bb_sym & (w_sym > 0.0))
    fixed_set: set[tuple[int, int]] = {(int(i), int(j)) for i, j in zip(bb_edges_i, bb_edges_j, strict=True)}

    nb_i, nb_j = np.where((~bb_sym) & (w_sym > 0.0))
    base_edges: list[tuple[int, int, float]] = [
        (int(i), int(j), float(w_sym[i, j])) for i, j in zip(nb_i, nb_j, strict=True)
    ]
    n_nb = len(base_edges)

    # Pre-build backbone-only matrix.
    bb_mat = np.zeros((n, n), dtype=float)
    for i, j in fixed_set:
        val = float(w_sym[i, j])
        bb_mat[i, j] = val
        bb_mat[j, i] = val

    rng = np.random.default_rng(seed)
    replicates: list[np.ndarray] = []

    if n_nb < 2:
        full_base = bb_mat.copy()
        for i, j, val in base_edges:
            full_base[i, j] = val
            full_base[j, i] = val
        return [full_base.copy() for _ in range(n_replicates)]

    target_swaps = max(1, int(swaps_per_edge * n_nb))
    max_attempts = target_swaps * 8

    def _is_reachable(adj_sets: list[set[int]], src: int, dst: int) -> bool:
        if src == dst:
            return True
        visited = {src}
        q: deque[int] = deque([src])
        while q:
            cur = q.popleft()
            for nbr in adj_sets[cur]:
                if nbr == dst:
                    return True
                if nbr not in visited:
                    visited.add(nbr)
                    q.append(nbr)
        return False

    for _ in range(n_replicates):
        edges = list(base_edges)
        present: set[tuple[int, int]] = set(fixed_set)
        adj_sets: list[set[int]] = [set() for _ in range(n)]
        for i, j in fixed_set:
            adj_sets[i].add(j)
            adj_sets[j].add(i)
        for u, v, _ in edges:
            present.add((u, v))
            adj_sets[u].add(v)
            adj_sets[v].add(u)

        swaps_done = 0
        attempts = 0
        while swaps_done < target_swaps and attempts < max_attempts:
            attempts += 1
            idx1 = int(rng.integers(0, n_nb))
            idx2 = int(rng.integers(0, n_nb - 1))
            if idx2 >= idx1:
                idx2 += 1
            u, v, w1 = edges[idx1]
            x, y, w2 = edges[idx2]
            if u == x or u == y or v == x or v == y:
                continue

            if int(rng.integers(0, 2)) == 0:
                a1, b1 = (u, x) if u < x else (x, u)
                a2, b2 = (v, y) if v < y else (y, v)
            else:
                a1, b1 = (u, y) if u < y else (y, u)
                a2, b2 = (v, x) if v < x else (x, v)

            if (a1, b1) in present or (a2, b2) in present:
                continue

            # Tentatively apply swap and verify BFS connectivity to preserve graph connectedness.
            adj_sets[u].remove(v)
            adj_sets[v].remove(u)
            adj_sets[x].remove(y)
            adj_sets[y].remove(x)
            adj_sets[a1].add(b1)
            adj_sets[b1].add(a1)
            adj_sets[a2].add(b2)
            adj_sets[b2].add(a2)

            if not _is_reachable(adj_sets, u, v):
                # Revert swap that would disconnect the graph.
                adj_sets[a1].remove(b1)
                adj_sets[b1].remove(a1)
                adj_sets[a2].remove(b2)
                adj_sets[b2].remove(a2)
                adj_sets[u].add(v)
                adj_sets[v].add(u)
                adj_sets[x].add(y)
                adj_sets[y].add(x)
                continue

            present.remove((u, v))
            present.remove((x, y))
            present.add((a1, b1))
            present.add((a2, b2))
            edges[idx1] = (a1, b1, w1)
            edges[idx2] = (a2, b2, w2)
            swaps_done += 1

        mat = bb_mat.copy()
        for u, v, val in edges:
            mat[u, v] = val
            mat[v, u] = val
        replicates.append(mat)

    return replicates


def null_n2_distance_shell_shuffle(
    weights: np.ndarray,
    ca_dmat: np.ndarray,
    backbone_mask: np.ndarray,
    shell_width: float = 1.0,
    n_replicates: int = 100,
    seed: int = 42,
) -> list[np.ndarray]:
    """Null N2: Distance-shell weight shuffle (§6.2B).

    Keeps 3D contact adjacency and covalent backbone fixed; permutes non-backbone
    edge weights strictly within ``shell_width`` (1.0 Å) Cα-distance shells.
    """
    n_replicates = _validate_strict_int(n_replicates, "n_replicates", min_value=1)
    shell_width = _validate_finite_float(shell_width, "shell_width", min_value=0.0, strict_low=True)
    w = _as_real_float_array(weights, "weights", reject_bool=True)
    dmat = _as_real_float_array(ca_dmat, "ca_dmat", reject_bool=True)
    bb = np.asarray(backbone_mask, dtype=bool)
    n = w.shape[0]
    if w.shape != (n, n) or dmat.shape != (n, n) or bb.shape != (n, n):
        raise ValueError("weights, ca_dmat, and backbone_mask must be square (N, N)")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must contain only finite values.")
    if not np.all(np.isfinite(dmat)):
        raise ValueError("ca_dmat must contain only finite values.")

    w_upper = np.triu(w, k=1)
    bb_upper = np.triu(bb, k=1)
    nb_i, nb_j = np.where((~bb_upper) & (w_upper > 0.0))

    shells: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if nb_i.size > 0:
        d_nb = dmat[nb_i, nb_j]
        with np.errstate(over="ignore", invalid="ignore"):
            ratios = d_nb / float(shell_width)
        if not bool(np.all(np.isfinite(ratios))) or float(np.max(np.abs(ratios))) > float(1 << 53):
            raise ValueError(
                "dmat / shell_width exceeds exact float64 integer resolution (2^53) or overflows; "
                f"use a larger shell_width (got shell_width={shell_width!r})."
            )
        shell_keys = np.floor(ratios)
        _, inv = np.unique(shell_keys, return_inverse=True)
        n_shells = int(inv.max()) + 1
        for g_idx in range(n_shells):
            sel = inv == g_idx
            si = nb_i[sel]
            sj = nb_j[sel]
            shells.append((si, sj, w_upper[si, sj].copy()))

    base = np.zeros((n, n), dtype=float)
    bb_i, bb_j = np.where(bb_upper & (w_upper > 0.0))
    base[bb_i, bb_j] = w_upper[bb_i, bb_j]
    base[bb_j, bb_i] = w_upper[bb_i, bb_j]

    rng = np.random.default_rng(seed)
    replicates: list[np.ndarray] = []

    for _ in range(n_replicates):
        mat = base.copy()
        for si, sj, vals in shells:
            perm = rng.permutation(vals) if vals.size > 1 else vals
            mat[si, sj] = perm
            mat[sj, si] = perm
        replicates.append(mat)

    return replicates


def null_n3_chemical_label_permutation(
    eps_matrix: np.ndarray,
    noncov_mask: np.ndarray,
    backbone_mask: np.ndarray,
    n_replicates: int = 100,
    seed: int = 42,
    *,
    return_metadata: bool = False,
) -> list[np.ndarray] | dict[str, Any]:
    """Null N3: Chemical-label ε_ij permutation across non-covalent edges (§6.2B; optional_diagnostic in Protocol v3.5).

    Keeps the contact graph and covalent backbone fixed while permuting
    non-covalent interaction energies ``ε_ij`` across non-covalent edges.
    """
    n_replicates = _validate_strict_int(n_replicates, "n_replicates", min_value=1)
    eps = _as_real_float_array(eps_matrix, "eps_matrix", reject_bool=True)
    nc = np.asarray(noncov_mask, dtype=bool)
    bb = np.asarray(backbone_mask, dtype=bool)
    n = eps.shape[0]
    if eps.shape != (n, n) or nc.shape != (n, n) or bb.shape != (n, n):
        raise ValueError("eps_matrix, noncov_mask, and backbone_mask must be square (N, N)")
    if not np.all(np.isfinite(eps)):
        raise ValueError("eps_matrix must contain only finite values.")

    upper_nc = np.triu(nc & (~bb), k=1)
    nc_i, nc_j = np.where(upper_nc)
    nc_vals = eps[nc_i, nc_j].copy()

    base = eps.copy()
    # Zero out non-covalent entries in base before writing permuted values.
    base[nc_i, nc_j] = 0.0
    base[nc_j, nc_i] = 0.0

    rng = np.random.default_rng(seed)
    replicates: list[np.ndarray] = []
    for _ in range(n_replicates):
        mat = base.copy()
        if nc_vals.size > 0:
            perm = rng.permutation(nc_vals) if nc_vals.size > 1 else nc_vals
            mat[nc_i, nc_j] = perm
            mat[nc_j, nc_i] = perm
        replicates.append(mat)

    if return_metadata:
        return {
            "protocol_role": "optional_diagnostic",
            "replicates": replicates,
            "n_replicates": len(replicates),
            "seed": int(seed),
        }
    return replicates


def null_n4_random_seed_patches(
    surface_indices: Sequence[int] | np.ndarray,
    ca_coords: np.ndarray,
    burial: Sequence[float] | np.ndarray,
    ortho_indices: Sequence[int],
    allo_indices: Sequence[int],
    n_replicates: int = 50,
    burial_tol_frac: float = 0.15,
    contact_cutoff_A: float = 8.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Null N4: Random-seed contiguous surface patches disjoint from A ∪ X (§6.2B).

    Generates ``n_replicates`` (50) contiguous BFS surface patches disjoint from
    ``ortho_indices ∪ allo_indices``, matched in ``|A|`` and mean burial (±15%),
    with logged stepped tolerance relaxation if geometry is extreme.
    """
    n_replicates = _validate_strict_int(n_replicates, "n_replicates", min_value=1)
    burial_tol_frac = _validate_finite_float(burial_tol_frac, "burial_tol_frac", min_value=0.0)
    contact_cutoff_A = _validate_finite_float(contact_cutoff_A, "contact_cutoff_A", min_value=0.0)
    coords = _as_real_float_array(ca_coords, "ca_coords", reject_bool=True)
    arr_burial = _as_real_float_array(burial, "burial", reject_bool=True).ravel()
    n = coords.shape[0]
    if coords.shape != (n, 3) or arr_burial.size != n:
        raise ValueError("ca_coords and burial shape mismatch")
    if not (np.all(np.isfinite(coords)) and np.all(np.isfinite(arr_burial))):
        raise ValueError("ca_coords and burial must be finite.")

    ortho_set = {int(i) for i in ortho_indices if 0 <= int(i) < n}
    allo_set = {int(i) for i in allo_indices if 0 <= int(i) < n}
    if not ortho_set:
        raise ValueError("ortho_indices must be non-empty")

    forbidden = ortho_set | allo_set
    target_size = len(ortho_set)
    target_burial = float(np.mean(arr_burial[sorted(ortho_set)]))
    burial_denom = max(abs(target_burial), 1.0)

    eligible = np.asarray(
        sorted({int(i) for i in surface_indices if 0 <= int(i) < n and int(i) not in forbidden}),
        dtype=int,
    )
    relaxation_log: list[str] = []
    if eligible.size < target_size:
        relaxation_log.append(
            f"surface_eligible={eligible.size} < |A|={target_size}; expanding to all residues disjoint from A ∪ X"
        )
        eligible = np.asarray([i for i in range(n) if i not in forbidden], dtype=int)

    if eligible.size == 0:
        raise ValueError("No eligible residues disjoint from A ∪ X for Null N4")

    effective_size = min(target_size, eligible.size)
    dmat = _pairwise_dmat(coords)
    adj, sub_dmat = build_surface_adjacency(eligible, dmat, contact_cutoff_A)
    elig_burial = arr_burial[eligible]

    rng = np.random.default_rng(seed)
    patches: list[list[int]] = []
    seen: set[frozenset[int]] = set()
    tol_schedule = [burial_tol_frac, 0.25, 0.40, 0.70, float("inf")]
    tol_used = burial_tol_frac

    for b_tol in tol_schedule:
        tol_used = b_tol
        attempts = 0
        max_attempts = max(400, n_replicates * 25)
        while len(patches) < n_replicates and attempts < max_attempts:
            attempts += 1
            u = int(rng.integers(0, eligible.size))
            lp = _grow_bfs_patch_random(u, effective_size, adj, sub_dmat, rng)
            p_bur = float(np.mean(elig_burial[lp]))
            if abs(p_bur - target_burial) / burial_denom <= b_tol:
                g_patch = sorted(int(eligible[idx]) for idx in lp)
                key = frozenset(g_patch)
                if key not in seen or attempts > max_attempts // 2:
                    seen.add(key)
                    patches.append(g_patch)
        if len(patches) >= n_replicates:
            break
        relaxation_log.append(f"burial_tol={b_tol} produced {len(patches)}/{n_replicates} patches; relaxing")

    return {
        "patches": patches[:n_replicates],
        "n_patches": len(patches[:n_replicates]),
        "target_size": int(effective_size),
        "target_burial": target_burial,
        "tolerance_used": float(tol_used) if np.isfinite(tol_used) else None,
        "relaxation_log": relaxation_log,
        "seed": int(seed),
    }


def _orthosteric_free_energy_shift(
    g0_aa: np.ndarray,
    gp_aa: np.ndarray,
    eps_eig: float = 1e-10,
) -> float:
    """Compute gauge-invariant vibrational free-energy shift ΔF_A = 0.5 * Σ ln(λ0 / λP).

    Projects onto the centered orthosteric subspace ``Q_A = I - 11^T / |A|`` so the
    shift is strictly invariant to global translation modes and vanishes identically
    on uncoupled or dangling tails. For ``|A| <= 1``, ``Q_A = 0`` (zero internal
    degrees of freedom), returning ``0.0`` cleanly for gauge invariance.
    """
    k_a = g0_aa.shape[0]
    if k_a <= 1:
        return 0.0

    # Project onto centered orthosteric subspace (invariant to global translation mode).
    q_a = np.eye(k_a) - np.ones((k_a, k_a)) / float(k_a)
    c0 = q_a @ g0_aa @ q_a
    cp = q_a @ gp_aa @ q_a
    c0 = 0.5 * c0 + 0.5 * c0.T
    cp = 0.5 * cp + 0.5 * cp.T

    evals0 = linalg.eigvalsh(c0)
    evalsp = linalg.eigvalsh(cp)
    max_eig = max(
        float(np.max(evals0)) if evals0.size > 0 else 0.0,
        float(np.max(evalsp)) if evalsp.size > 0 else 0.0,
        0.0,
    )
    eig_tol0 = eps_eig * max_eig if (max_eig > 0.0 and math.isfinite(max_eig)) else eps_eig
    pos0 = evals0[evals0 > eig_tol0]
    posp = evalsp[evalsp > eig_tol0]
    m = min(pos0.size, posp.size)
    if m == 0:
        return 0.0
    # Compare top-m internal variance modes (both sorted ascending).
    ratios = pos0[-m:] / np.maximum(posp[-m:], eig_tol0)
    delta_f = 0.5 * float(np.sum(np.log(np.maximum(ratios, 1.0))))
    return float(max(0.0, delta_f))


def _clamped_ortho_block_woodbury(
    g0: np.ndarray,
    w_sym: np.ndarray,
    patch_indices: Sequence[int],
    ortho_arr: np.ndarray,
    clamp_delta_eps: float,
    harmonic_alpha: float,
    mode: str,
    beta: float = 1.0,
) -> np.ndarray:
    """Exact Woodbury update for ``(L_0 + ΔL_P)^+_{AA}`` under virtual clamping of ``patch``.

    Applies physically consistent exponential Boltzmann stiffening
    ``w_new = w * exp(beta * clamp_delta_eps)`` (increment
    ``Δw = w * (exp(beta * clamp_delta_eps) - 1)``) on incident edges, plus
    intra-patch harmonic clamping ``+ harmonic_alpha`` when ``mode == "elastic"``.
    """
    p_set = {int(i) for i in patch_indices}
    exp_arg = min(float(beta) * float(clamp_delta_eps), 700.0)
    exp_factor = math.exp(exp_arg) - 1.0

    # Collect perturbed undirected edges (i < j) and their positive stiffness increments Δk > 0.
    edges_u: list[int] = []
    edges_v: list[int] = []
    delta_k: list[float] = []

    p_sorted = sorted(p_set)
    for u in p_sorted:
        # Incident existing edges.
        nbrs = np.where(w_sym[u] > 0.0)[0]
        for v_raw in nbrs:
            v = int(v_raw)
            w_uv = float(w_sym[u, v])
            exp_inc = w_uv * exp_factor
            if v in p_set:
                if u < v:
                    inc = float(exp_inc + harmonic_alpha) if mode == "elastic" else float(exp_inc)
                    if inc > 0.0:
                        edges_u.append(u)
                        edges_v.append(v)
                        delta_k.append(inc)
            else:
                if exp_inc > 0.0:
                    a, b = (u, v) if u < v else (v, u)
                    edges_u.append(a)
                    edges_v.append(b)
                    delta_k.append(float(exp_inc))

    if not edges_u:
        return g0[np.ix_(ortho_arr, ortho_arr)].copy()

    u_idx = np.asarray(edges_u, dtype=int)
    v_idx = np.asarray(edges_v, dtype=int)
    dk_arr = np.asarray(delta_k, dtype=float)

    # B_P has shape (N, m_e) with +1 at u and -1 at v.
    # Compute G_0 @ B_P without materializing (N, m_e): (G_0 @ B_P)[:, e] = G_0[:, u] - G_0[:, v].
    g0_a_b = g0[ortho_arr][:, u_idx] - g0[ortho_arr][:, v_idx]  # (|A|, m_e)
    # B_P^T G_0 B_P (m_e, m_e):
    bt_g0_b = g0[np.ix_(u_idx, u_idx)] - g0[np.ix_(u_idx, v_idx)] - g0[np.ix_(v_idx, u_idx)] + g0[np.ix_(v_idx, v_idx)]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_dk = np.where(np.isfinite(dk_arr) & (dk_arr > 0.0), 1.0 / dk_arr, 0.0)
    cap_mat = bt_g0_b + np.diag(inv_dk)
    cap_mat = 0.5 * (cap_mat + cap_mat.T)

    with warnings.catch_warnings():
        warnings.simplefilter("error", linalg.LinAlgWarning)
        try:
            solved = linalg.solve(cap_mat, g0_a_b.T, assume_a="pos")
        except (linalg.LinAlgError, linalg.LinAlgWarning):
            solved = linalg.lstsq(cap_mat, g0_a_b.T)[0]

    gp_aa = g0[np.ix_(ortho_arr, ortho_arr)] - g0_a_b @ solved
    return 0.5 * (gp_aa + gp_aa.T)


def null_n5_virtual_clamping(
    weight_matrix: np.ndarray,
    site_indices: Sequence[int],
    ortho_indices: Sequence[int],
    decoy_patches: Sequence[Sequence[int]],
    clamp_delta_eps: float = 2.0,
    harmonic_alpha: float = 100.0,
    mode: str = "elastic",
    beta: float = 1.0,
) -> dict[str, Any]:
    """Null N5: Guarnera-Berezovsky (2016) SBSMMA / Kirchhoff virtual clamping (§6.2B).

    Virtually stiffens edges incident to ``site_indices`` vs. ``decoy_patches`` using
    physically consistent exponential Boltzmann stiffening
    ``w_new = w * exp(beta * clamp_delta_eps)`` (default ``beta=1.0``) plus optional
    intra-patch harmonic clamping ``+ harmonic_alpha`` (``mode="elastic"``), and
    computes the gauge-invariant orthosteric vibrational free-energy shift ``ΔF_A(P)``
    via reduced-Laplacian spectral ``Δ log det`` projected onto the centered orthosteric
    subspace ``Q_A`` (returning ``0.0`` cleanly when ``|A| <= 1``).
    """
    if mode not in {"elastic", "kirchhoff"}:
        raise ValueError(f"mode must be 'elastic' or 'kirchhoff', got {mode!r}")

    for pname, pval in (
        ("beta", beta),
        ("clamp_delta_eps", clamp_delta_eps),
        ("harmonic_alpha", harmonic_alpha),
    ):
        if isinstance(pval, (bool, np.bool_)):
            raise ValueError(f"{pname} must be a finite non-negative float, not bool.")
        try:
            pf = float(pval)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{pname} must be a finite non-negative float, got {pval!r}") from exc
        if not math.isfinite(pf) or pf < 0.0:
            raise ValueError(f"{pname} must be a finite non-negative float, got {pval!r}")
    beta = float(beta)
    clamp_delta_eps = float(clamp_delta_eps)
    harmonic_alpha = float(harmonic_alpha)

    w = _as_real_float_array(weight_matrix, "weight_matrix", reject_bool=True)
    n = w.shape[0]
    if w.shape != (n, n):
        raise ValueError(f"weight_matrix must be square, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weight_matrix contains non-finite values")

    # Symmetrize overflow-safely FIRST, zero diagonal, and clamp negatives BEFORE
    # computing w_max so unrelated negative entries (e.g. -1e200) cannot poison scaling.
    w_sym = 0.5 * w + 0.5 * w.T
    np.fill_diagonal(w_sym, 0.0)
    w_sym = np.maximum(w_sym, 0.0)

    w_max = float(np.max(w_sym)) if w_sym.size > 0 else 0.0
    if w_max > 0.0 and math.isfinite(w_max):
        w_sym = w_sym / w_max
        with np.errstate(over="ignore", invalid="ignore"):
            scaled_alpha = float(harmonic_alpha) / w_max
        eff_harmonic_alpha = float(scaled_alpha) if math.isfinite(scaled_alpha) else _DBL_MAX
    else:
        eff_harmonic_alpha = float(harmonic_alpha)

    ortho_arr = np.asarray(sorted({int(i) for i in ortho_indices if 0 <= int(i) < n}), dtype=int)
    site_arr = np.asarray(sorted({int(i) for i in site_indices if 0 <= int(i) < n}), dtype=int)
    if ortho_arr.size == 0 or site_arr.size == 0:
        raise ValueError("ortho_indices and site_indices must be non-empty")

    # Base graph Laplacian L_0 = D_0 - W_0 and Moore-Penrose pseudoinverse G_0 = L_0^+.
    deg = np.sum(w_sym, axis=1)
    lap0 = np.diag(deg) - w_sym
    evals, evecs = linalg.eigh(lap0)
    max_eval = float(np.max(evals)) if evals.size > 0 else 0.0
    eig_tol = 1e-10 * max_eval if (max_eval > 0.0 and math.isfinite(max_eval)) else 1e-10
    inv_evals = np.where(evals > eig_tol, 1.0 / np.maximum(evals, eig_tol), 0.0)
    g0 = (evecs * inv_evals[None, :]) @ evecs.T
    g0 = 0.5 * (g0 + g0.T)
    g0_aa = g0[np.ix_(ortho_arr, ortho_arr)]

    gp_site = _clamped_ortho_block_woodbury(
        g0, w_sym, site_arr, ortho_arr, clamp_delta_eps, eff_harmonic_alpha, mode, beta=beta
    )
    obs_delta_f = _orthosteric_free_energy_shift(g0_aa, gp_site)

    decoy_vals = np.empty(len(decoy_patches), dtype=float)
    for idx_d, patch in enumerate(decoy_patches):
        valid_p = [int(i) for i in patch if 0 <= int(i) < n]
        if not valid_p:
            decoy_vals[idx_d] = 0.0
            continue
        gp_dec = _clamped_ortho_block_woodbury(
            g0, w_sym, valid_p, ortho_arr, clamp_delta_eps, eff_harmonic_alpha, mode, beta=beta
        )
        decoy_vals[idx_d] = _orthosteric_free_energy_shift(g0_aa, gp_dec)

    n_decoys = decoy_vals.size
    if n_decoys > 0:
        decoy_mean, decoy_sd, z_score = _safe_null_mean_sd_z(obs_delta_f, decoy_vals)
        p_emp = float((1 + int(np.sum(decoy_vals >= obs_delta_f))) / (n_decoys + 1))
        mwu_gt = stats.mannwhitneyu(np.array([obs_delta_f]), decoy_vals, alternative="greater")
        mwu_two = stats.mannwhitneyu(np.array([obs_delta_f]), decoy_vals, alternative="two-sided")
        mwu_p_gt = _safe_pvalue(mwu_gt.pvalue)
        mwu_p_two = _safe_pvalue(mwu_two.pvalue)
    else:
        decoy_mean = 0.0
        decoy_sd = 0.0
        z_score = 0.0
        p_emp = 1.0
        mwu_p_gt = 1.0
        mwu_p_two = 1.0

    return {
        "protocol_role": "optional_diagnostic",
        "obs_delta_f": float(obs_delta_f),
        "decoy_delta_f": [float(v) for v in decoy_vals],
        "decoy_mean": decoy_mean,
        "decoy_sd": decoy_sd,
        "z_score": z_score,
        "p_empirical": p_emp,
        "mwu_p_greater": mwu_p_gt,
        "mwu_p_two_sided": mwu_p_two,
        "n_decoys": int(n_decoys),
        "clamp_delta_eps": float(clamp_delta_eps),
        "beta": float(beta),
        "harmonic_alpha": float(harmonic_alpha),
        "mode": mode,
    }
