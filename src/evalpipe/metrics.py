"""Unified residue-level and site-level quantitative metrics for evalpipe.

Implements docs/protocol/evaluation_protocol.md §6.1 with guaranteed finite
outputs (zero NaN/Inf) across all edge cases. Connectivity matrix validation
lives in ``evalpipe.connectivity`` and is publicly re-exported here for convenience.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import rankdata, weightedtau

from evalpipe._validation import (
    as_real_float_array as _as_real_float_array,
)
from evalpipe._validation import (
    validate_finite_float as _validate_finite_real,
)
from evalpipe._validation import (
    validate_strict_int as _validate_strict_int,
)
from evalpipe.connectivity import (
    compare_connectivity_matrices,
    compute_distance_residualized_spearman,
    validate_connectivity_matrix,
)


def _to_finite_1d(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = _as_real_float_array(values, "values", reject_bool=True).reshape(-1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _to_binary_1d(labels: Sequence[int | bool] | np.ndarray) -> np.ndarray:
    arr_f = _as_real_float_array(labels, "labels", reject_bool=False).reshape(-1)
    if not bool(np.all(np.isfinite(arr_f))):
        raise ValueError("labels must contain only finite real numeric or boolean values (no NaN/Inf).")
    return (arr_f > 0.0).astype(np.int8)


def compute_pr_auc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> float:
    """Compute exact tie-averaged (expected-tie) Area Under Precision-Recall Curve.

    Computes the closed-form expected Average Precision under uniform random
    tie-breaking within each unique descending score block (Protocol v3.5).
    Matches ``sklearn.metrics.average_precision_score`` identically when scores
    have no ties, has 0.0 permutation drift, and eliminates pessimistic step-function
    bias on heavy zero-tied pocket solvers. Always returns a finite float in ``[0, 1]``.
    """
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    n = s.shape[0]
    if n == 0:
        return 0.0
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    if n_pos == n:
        return 1.0

    # Sort descending by score; group exact ties into unique score blocks.
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    block_ends = np.r_[np.flatnonzero(s_sorted[:-1] != s_sorted[1:]), n - 1]
    block_starts = np.r_[0, block_ends[:-1] + 1]
    cum_pos = np.cumsum(y_sorted, dtype=np.int64)

    ap_sum = 0.0
    prev_tp = 0
    prev_n = 0
    for start, end in zip(block_starts.tolist(), block_ends.tolist(), strict=True):
        n_b = end - start + 1
        tp_end = int(cum_pos[end])
        p_b = tp_end - prev_tp
        if p_b > 0:
            if n_b == 1:
                ap_sum += float(prev_tp + 1) / float(prev_n + 1)
            else:
                j = np.arange(1, n_b + 1, dtype=np.float64)
                expected_tp_at_j = float(prev_tp) + 1.0 + (j - 1.0) * (float(p_b - 1) / float(n_b - 1))
                ap_sum += (float(p_b) / float(n_b)) * float(np.sum(expected_tp_at_j / (float(prev_n) + j)))
        prev_tp = tp_end
        prev_n = end + 1

    ap = ap_sum / float(n_pos)
    return float(np.clip(ap, 0.0, 1.0)) if math.isfinite(ap) else 0.0


def compute_auroc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> float:
    """Compute exact tie-aware AUROC via average ranks (Mann-Whitney U equivalence).

    Returns ``0.5`` when only one class is present or inputs are empty.
    """
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    n_pos = int(y.sum())
    n_neg = int(y.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    ranks = rankdata(s, method="average")
    pos_rank_sum = float(ranks[y == 1].sum())
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0)) if math.isfinite(auc) else 0.5


def compute_mcc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Compute Matthews Correlation Coefficient at ``threshold``. Returns ``0.0`` if degenerate."""
    thr = _validate_finite_real(threshold, "threshold")
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    if s.shape[0] == 0:
        return 0.0
    pred = (s >= thr).astype(np.int8)
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    tn = float(np.sum((pred == 0) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom <= 0.0:
        return 0.0
    val = (tp * tn - fp * fn) / denom
    return float(np.clip(val, -1.0, 1.0)) if math.isfinite(val) else 0.0


def compute_f1(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Compute binary F1 score at ``threshold``. Returns ``0.0`` if no TP/FP/FN."""
    thr = _validate_finite_real(threshold, "threshold")
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    if s.shape[0] == 0:
        return 0.0
    pred = (s >= thr).astype(np.int8)
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    denom = 2.0 * tp + fp + fn
    if denom <= 0.0:
        return 0.0
    val = (2.0 * tp) / denom
    return float(np.clip(val, 0.0, 1.0)) if math.isfinite(val) else 0.0


def compute_enrichment_factor(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
    top_frac: float = 0.05,
) -> float:
    """Compute tie-aware Enrichment Factor at ``top_frac`` (e.g., 0.05 for EF@5%, 0.10 for EF@10%).

    When a score tie straddles the top-``k`` cutoff, uses the exact expected number
    of positives from the tied boundary block so the result is order-invariant.
    """
    frac = _validate_finite_real(top_frac, "top_frac")
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    n = s.shape[0]
    n_pos = int(y.sum())
    if n == 0 or n_pos == 0 or frac <= 0.0:
        return 0.0

    k = max(1, min(n, math.ceil(frac * n)))
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    cutoff_score = s_sorted[k - 1]
    strictly_above = s_sorted > cutoff_score
    at_cutoff = s_sorted == cutoff_score

    n_above = int(strictly_above.sum())
    hits_above = float(y_sorted[strictly_above].sum())
    rem = k - n_above
    n_tied = int(at_cutoff.sum())
    hits_tied = float(y_sorted[at_cutoff].sum())
    expected_hits = hits_above + (rem * (hits_tied / float(n_tied)) if n_tied > 0 else 0.0)

    ef = (expected_hits / float(k)) / (float(n_pos) / float(n))
    return float(ef) if math.isfinite(ef) else 0.0


def jaccard_index(set_a: Iterable[Any], set_b: Iterable[Any]) -> float:
    """Compute exact residue-set Jaccard Index ``|A ∩ B| / |A ∪ B|``."""
    a = set(set_a)
    b = set(set_b)
    union_len = len(a | b)
    if union_len == 0:
        return 0.0
    return float(len(a & b) / union_len)


def _normalize_holo_ligand_instances(
    holo_ligand_atoms: np.ndarray | Sequence[np.ndarray] | Sequence[Sequence[float]] | None,
) -> list[np.ndarray]:
    """Normalize holo ligand coordinates into a list of per-instance ``(M_l, 3)`` arrays.

    Maintains full backward compatibility with single 2D ``(M, 3)`` arrays or
    nested ``[[x, y, z], ...]`` sequences while supporting multi-instance
    ``list[np.ndarray]`` for symmetric homo-oligomers so centroids never collapse
    into empty oligomer space. Rejects non-finite, boolean, and complex coordinates.
    """
    if holo_ligand_atoms is None:
        return []

    def _checked_xyz_2d(raw_item: Any) -> np.ndarray | None:
        arr = _as_real_float_array(raw_item, "holo_ligand_atoms", reject_bool=True)
        if arr.size == 0:
            return None
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("holo_ligand_atoms must contain only finite coordinates.")
        if arr.ndim == 2 and arr.shape[1] != 3:
            raise ValueError(f"holo_ligand_atoms must have shape (M, 3), got {arr.shape}.")
        if arr.size % 3 != 0:
            raise ValueError(f"holo_ligand_atoms coordinates must be divisible by 3, got size {arr.size}.")
        return arr.reshape(-1, 3)

    if isinstance(holo_ligand_atoms, np.ndarray):
        arr_in = _as_real_float_array(holo_ligand_atoms, "holo_ligand_atoms", reject_bool=True)
        if arr_in.size == 0:
            return []
        if not bool(np.all(np.isfinite(arr_in))):
            raise ValueError("holo_ligand_atoms must contain only finite coordinates.")
        if arr_in.ndim == 3 and arr_in.shape[2] == 3:
            return [arr_in[i].reshape(-1, 3) for i in range(arr_in.shape[0]) if arr_in[i].size > 0]
        checked = _checked_xyz_2d(arr_in)
        return [checked] if checked is not None else []

    seq = list(holo_ligand_atoms)
    if not seq:
        return []
    first = seq[0]
    if isinstance(first, np.ndarray) and first.ndim == 2:
        out: list[np.ndarray] = []
        for item in seq:
            checked = _checked_xyz_2d(item)
            if checked is not None:
                out.append(checked)
        return out
    if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], (list, tuple, np.ndarray)):
        out_nested: list[np.ndarray] = []
        for item in seq:
            checked = _checked_xyz_2d(item)
            if checked is not None:
                out_nested.append(checked)
        return out_nested

    checked_single = _checked_xyz_2d(seq)
    return [checked_single] if checked_single is not None else []


def _resolve_valid_true_site_sets(
    true_sites: Sequence[Iterable[str]] | None,
    *,
    min_true_site_size: int = 3,
    ca_coords_by_key: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    fragment_merge_dist_A: float = 8.0,
) -> list[set[str]]:
    """Resolve ground-truth site sets while guarding against sub-3-residue split fragments.

    When ``ca_coords_by_key`` is supplied, any fragment with ``len < min_true_site_size``
    whose minimum Cα-Cα distance to a valid site (``len >= min_true_site_size``) is
    ``<= fragment_merge_dist_A`` (default 8.0 Å) is merged into its nearest valid site.
    Standalone sub-3-residue fragments are never permitted to qualify independently for
    ``max_JI`` matching.
    """
    if not true_sites:
        return []
    raw_sets = [set(s) for s in true_sites if s]
    if not raw_sets:
        return []
    major_sites = [set(s) for s in raw_sets if len(s) >= min_true_site_size]
    if not major_sites:
        return []
    fragments = [s for s in raw_sets if len(s) < min_true_site_size]
    if fragments and ca_coords_by_key:
        major_pts: list[np.ndarray] = []
        for ms in major_sites:
            pts = [np.asarray(ca_coords_by_key[k], dtype=np.float64).reshape(3) for k in ms if k in ca_coords_by_key]
            major_pts.append(np.vstack(pts) if pts else np.empty((0, 3), dtype=np.float64))
        for frag in fragments:
            f_pts_list = [
                np.asarray(ca_coords_by_key[k], dtype=np.float64).reshape(3) for k in frag if k in ca_coords_by_key
            ]
            if not f_pts_list:
                continue
            f_pts = np.vstack(f_pts_list)
            best_idx = -1
            best_dist = float("inf")
            for m_idx, m_pts in enumerate(major_pts):
                if m_pts.shape[0] == 0:
                    continue
                d_mat = np.linalg.norm(f_pts[:, None, :] - m_pts[None, :, :], axis=-1)
                d_min = float(np.min(d_mat))
                if d_min < best_dist:
                    best_dist = d_min
                    best_idx = m_idx
            if best_idx >= 0 and best_dist <= float(fragment_merge_dist_A):
                major_sites[best_idx].update(frag)
                major_pts[best_idx] = (
                    np.vstack([major_pts[best_idx], f_pts]) if major_pts[best_idx].shape[0] > 0 else f_pts
                )
    return major_sites


def evaluate_top5_hits(
    sites: Sequence[Any],
    true_residue_keys: Iterable[str],
    holo_ligand_atoms: np.ndarray | Sequence[np.ndarray] | Sequence[Sequence[float]] | None = None,
    *,
    hit_ji_threshold: float = 0.25,
    true_sites: Sequence[Iterable[str]] | None = None,
    min_true_site_size: int = 3,
    ca_coords_by_key: Mapping[str, Sequence[float] | np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate Top-5 projected sites against canonical ground-truth residues & optional holo ligand.

    Protocol v3.5: Primary hit indicators ``top1_hit``, ``top3_hit``, ``top5_hit``
    require ``JI >= hit_ji_threshold`` (default ``0.25``), while ``top1_any_overlap``,
    ``top3_any_overlap``, ``top5_any_overlap`` (``JI > 0``) are co-reported as explicit
    diagnostics. When ``true_sites`` (per-site residue lists for multi-site targets) is
    supplied, each predicted site is scored against its best-matching valid ground-truth
    site ``max_{S_m, |S_m|>=3} JI(pred, S_m)`` (with spatially adjacent ``<= 8.0 Å``
    cross-chain fragments merged when ``ca_coords_by_key`` is provided). Atomic-holo-only
    metrics ``dca_min`` (<= 4.0 Å) and ``dcc_min`` (<= 10.0 Å) compute exact minimums
    across all per-ligand-instance coordinate arrays and return ``None`` (N/A) whenever
    ``holo_ligand_atoms is None``.
    """
    hit_ji_threshold = _validate_finite_real(hit_ji_threshold, "hit_ji_threshold", min_value=0.0, max_value=1.0)
    min_true_site_size = _validate_strict_int(min_true_site_size, "min_true_site_size", min_value=1)
    true_set = set(true_residue_keys)
    site_sets = _resolve_valid_true_site_sets(
        true_sites,
        min_true_site_size=min_true_site_size,
        ca_coords_by_key=ca_coords_by_key,
    )
    top_sites = list(sites)[:5]

    per_site_ji: list[float] = []
    centroids: list[np.ndarray] = []
    for s in top_sites:
        if isinstance(s, Mapping):
            keys = s["residue_keys"]
            c_xyz = s["centroid_xyz"]
        else:
            keys = s.residue_keys
            c_xyz = s.centroid_xyz
        if site_sets:
            ji_val = max(jaccard_index(keys, ts) for ts in site_sets)
        else:
            ji_val = jaccard_index(keys, true_set)
        per_site_ji.append(ji_val)
        c_arr = _as_real_float_array(c_xyz, "centroid_xyz", reject_bool=True).reshape(-1)
        if c_arr.size != 3:
            raise ValueError(f"centroid_xyz must have 3 coordinates, got shape {c_arr.shape}.")
        if not bool(np.all(np.isfinite(c_arr))):
            raise ValueError("centroid_xyz must contain only finite coordinates.")
        centroids.append(c_arr)

    max_ji_top5 = float(max(per_site_ji)) if per_site_ji else 0.0

    def _hit(k: int, thresh: float, strict: bool) -> bool:
        subset = per_site_ji[:k]
        if strict:
            return any(j > thresh for j in subset)
        return any(j >= thresh for j in subset)

    dca_min: float | None = None
    dcc_min: float | None = None
    dca_hit_4a: bool | None = None
    dcc_hit_10a: bool | None = None

    ligand_instances = _normalize_holo_ligand_instances(holo_ligand_atoms)
    if ligand_instances and centroids:
        dcas = [float(np.linalg.norm(inst - c, axis=1).min()) for inst in ligand_instances for c in centroids]
        dccs = [float(np.linalg.norm(inst.mean(axis=0) - c)) for inst in ligand_instances for c in centroids]
        dca_min = min(dcas)
        dcc_min = min(dccs)
        dca_hit_4a = bool(dca_min <= 4.0)
        dcc_hit_10a = bool(dcc_min <= 10.0)

    return {
        "max_ji_top5": max_ji_top5,
        "hit_ji_threshold": float(hit_ji_threshold),
        "top1_hit": _hit(1, hit_ji_threshold, strict=False),
        "top3_hit": _hit(3, hit_ji_threshold, strict=False),
        "top5_hit": _hit(5, hit_ji_threshold, strict=False),
        "top1_any_overlap": _hit(1, 0.0, strict=True),
        "top3_any_overlap": _hit(3, 0.0, strict=True),
        "top5_any_overlap": _hit(5, 0.0, strict=True),
        "top1_ji_ge_05": _hit(1, 0.5, strict=False),
        "top3_ji_ge_05": _hit(3, 0.5, strict=False),
        "top5_ji_ge_05": _hit(5, 0.5, strict=False),
        "per_site_ji": per_site_ji,
        "dca_min": dca_min,
        "dcc_min": dcc_min,
        "dca_hit_4a": dca_hit_4a,
        "dcc_hit_10a": dcc_hit_10a,
    }


def compute_rbo(
    list_a: Sequence[Any],
    list_b: Sequence[Any],
    p: float = 0.9,
    top_frac: float | None = 0.25,
) -> float:
    """Compute Webber, Moffat & Zobel (2010) extrapolated Rank-Biased Overlap (RBO_EXT).

    Parameters
    ----------
    list_a, list_b:
        Ranked sequences of unique item identifiers (highest-ranked first).
    p:
        Persistence parameter in ``(0, 1)`` (default ``0.9``).
    top_frac:
        Optional fraction of the list length to evaluate (default ``0.25`` = top 25%).
        Pass ``None`` to evaluate across the full overlap depth ``min(len(a), len(b))``.
    """
    p = _validate_finite_real(p, "p", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)
    n_min = min(len(list_a), len(list_b))
    if n_min == 0:
        return 0.0

    if top_frac is not None:
        frac = _validate_finite_real(top_frac, "top_frac")
        if frac <= 0.0:
            return 0.0
        depth = max(1, min(n_min, math.ceil(frac * n_min)))
    else:
        depth = n_min

    seen_a: set[Any] = set()
    seen_b: set[Any] = set()
    overlap = 0
    weighted_sum = 0.0
    p_pow = 1.0
    last_agreement = 0.0

    for d in range(1, depth + 1):
        item_a = list_a[d - 1]
        item_b = list_b[d - 1]
        if item_a == item_b:
            if item_a not in seen_a and item_a not in seen_b:
                overlap += 1
            seen_a.add(item_a)
            seen_b.add(item_b)
        else:
            if item_a not in seen_a:
                seen_a.add(item_a)
                if item_a in seen_b:
                    overlap += 1
            if item_b not in seen_b:
                seen_b.add(item_b)
                if item_b in seen_a:
                    overlap += 1
        agreement = overlap / float(d)
        p_pow *= p
        weighted_sum += p_pow * agreement
        last_agreement = agreement

    rbo_ext = ((1.0 - p) / p) * weighted_sum + p_pow * last_agreement
    return float(np.clip(rbo_ext, 0.0, 1.0)) if math.isfinite(rbo_ext) else 0.0


def compute_weighted_kendall_tau(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> float:
    """Compute hyperbolic-weighted Kendall's tau (top-rank weighted) via ``scipy.stats.weightedtau``."""
    xa = _to_finite_1d(x)
    ya = _to_finite_1d(y)
    if xa.shape[0] != ya.shape[0]:
        raise ValueError(f"x length {xa.shape[0]} != y length {ya.shape[0]}.")
    if xa.shape[0] < 2 or bool(np.all(xa == xa[0])) or bool(np.all(ya == ya[0])):
        return 0.0
    res = weightedtau(xa, ya)
    val = float(res.statistic)
    return float(np.clip(val, -1.0, 1.0)) if math.isfinite(val) else 0.0


__all__ = [
    "compare_connectivity_matrices",
    "compute_auroc",
    "compute_distance_residualized_spearman",
    "compute_enrichment_factor",
    "compute_f1",
    "compute_mcc",
    "compute_pr_auc",
    "compute_rbo",
    "compute_weighted_kendall_tau",
    "evaluate_top5_hits",
    "jaccard_index",
    "validate_connectivity_matrix",
]
