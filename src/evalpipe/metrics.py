"""Unified quantitative metrics and 5-Axis N x N Connectivity Matrix Validation Suite.

Implements docs/protocol/evaluation_protocol.md §6.1 and §6.1B with guaranteed finite
outputs (zero NaN/Inf) across all edge cases.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import hypergeom, mannwhitneyu, rankdata, spearmanr, weightedtau


def _to_finite_1d(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _to_binary_1d(labels: Sequence[int | bool] | np.ndarray) -> np.ndarray:
    arr = np.asarray(labels).reshape(-1)
    return (arr.astype(np.float64) > 0.0).astype(np.int8)


def compute_pr_auc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> float:
    """Compute exact tie-averaged (expected-tie) Area Under Precision-Recall Curve.

    Computes the closed-form expected Average Precision under uniform random
    tie-breaking within each unique descending score block (Protocol v3.4, F-H5).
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

    block_ends = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), n - 1]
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
                expected_tp_at_j = (
                    float(prev_tp) + 1.0 + (j - 1.0) * (float(p_b - 1) / float(n_b - 1))
                )
                ap_sum += (float(p_b) / float(n_b)) * float(
                    np.sum(expected_tp_at_j / (float(prev_n) + j))
                )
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
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    if s.shape[0] == 0:
        return 0.0
    pred = (s >= float(threshold)).astype(np.int8)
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
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    if s.shape[0] == 0:
        return 0.0
    pred = (s >= float(threshold)).astype(np.int8)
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
    s = _to_finite_1d(scores)
    y = _to_binary_1d(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}.")
    n = s.shape[0]
    n_pos = int(y.sum())
    if n == 0 or n_pos == 0 or top_frac <= 0.0:
        return 0.0

    k = max(1, min(n, math.ceil(float(top_frac) * n)))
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
    """Normalize holo ligand coordinates into a list of per-instance ``(M_l, 3)`` arrays (H-18).

    Maintains full backward compatibility with single 2D ``(M, 3)`` arrays or
    nested ``[[x, y, z], ...]`` sequences while supporting multi-instance
    ``list[np.ndarray]`` for symmetric homo-oligomers so centroids never collapse
    into empty oligomer space.
    """
    if holo_ligand_atoms is None:
        return []
    if isinstance(holo_ligand_atoms, np.ndarray):
        if holo_ligand_atoms.size == 0:
            return []
        if holo_ligand_atoms.ndim == 3 and holo_ligand_atoms.shape[2] == 3:
            return [
                np.asarray(holo_ligand_atoms[i], dtype=np.float64).reshape(-1, 3)
                for i in range(holo_ligand_atoms.shape[0])
                if holo_ligand_atoms[i].size > 0
            ]
        return [np.asarray(holo_ligand_atoms, dtype=np.float64).reshape(-1, 3)]

    seq = list(holo_ligand_atoms)
    if not seq:
        return []
    first = seq[0]
    if isinstance(first, np.ndarray) and first.ndim == 2:
        out: list[np.ndarray] = []
        for item in seq:
            arr = np.asarray(item, dtype=np.float64)
            if arr.size > 0:
                out.append(arr.reshape(-1, 3))
        return out
    if (
        isinstance(first, (list, tuple))
        and len(first) > 0
        and isinstance(first[0], (list, tuple, np.ndarray))
    ):
        out_nested: list[np.ndarray] = []
        for item in seq:
            arr = np.asarray(item, dtype=np.float64)
            if arr.size > 0:
                out_nested.append(arr.reshape(-1, 3))
        return out_nested

    arr_single = np.asarray(seq, dtype=np.float64)
    if arr_single.size == 0:
        return []
    return [arr_single.reshape(-1, 3)]


def _resolve_valid_true_site_sets(
    true_sites: Sequence[Iterable[str]] | None,
    *,
    min_true_site_size: int = 3,
    ca_coords_by_key: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    fragment_merge_dist_A: float = 8.0,
) -> list[set[str]]:
    """Resolve ground-truth site sets while guarding against sub-3-residue split fragments (H-09).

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
            pts = [
                np.asarray(ca_coords_by_key[k], dtype=np.float64).reshape(3)
                for k in ms
                if k in ca_coords_by_key
            ]
            major_pts.append(np.vstack(pts) if pts else np.empty((0, 3), dtype=np.float64))
        for frag in fragments:
            f_pts_list = [
                np.asarray(ca_coords_by_key[k], dtype=np.float64).reshape(3)
                for k in frag
                if k in ca_coords_by_key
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
                    np.vstack([major_pts[best_idx], f_pts])
                    if major_pts[best_idx].shape[0] > 0
                    else f_pts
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

    Protocol v3.4 (F-H1, F-RT-10, H-09, H-18): Primary hit indicators ``top1_hit``,
    ``top3_hit``, ``top5_hit`` require ``JI >= hit_ji_threshold`` (default ``0.25``),
    while ``top1_any_overlap``, ``top3_any_overlap``, ``top5_any_overlap`` (``JI > 0``)
    are co-reported as explicit diagnostics. When ``true_sites`` (per-site residue lists
    for multi-site targets) is supplied, each predicted site is scored against its
    best-matching valid ground-truth site ``max_{S_m, |S_m|>=3} JI(pred, S_m)`` (with
    spatially adjacent ``<= 8.0 Å`` cross-chain fragments merged when ``ca_coords_by_key``
    is provided). Atomic-holo-only metrics ``dca_min`` (<= 4.0 Å) and ``dcc_min``
    (<= 10.0 Å) compute exact minimums across all per-ligand-instance coordinate arrays
    and return ``None`` (N/A) whenever ``holo_ligand_atoms is None``.
    """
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
        centroids.append(np.asarray(c_xyz, dtype=np.float64).reshape(3))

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
        dcas = [
            float(np.linalg.norm(inst - c, axis=1).min())
            for inst in ligand_instances
            for c in centroids
        ]
        dccs = [
            float(np.linalg.norm(inst.mean(axis=0) - c))
            for inst in ligand_instances
            for c in centroids
        ]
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
        "top1_ji_gt_0": _hit(1, 0.0, strict=True),
        "top3_ji_gt_0": _hit(3, 0.0, strict=True),
        "top5_ji_gt_0": _hit(5, 0.0, strict=True),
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
    if not (0.0 < p < 1.0):
        raise ValueError(f"RBO persistence p must be in (0, 1), got {p}.")
    n_min = min(len(list_a), len(list_b))
    if n_min == 0:
        return 0.0

    if top_frac is not None:
        if top_frac <= 0.0:
            return 0.0
        depth = max(1, min(n_min, math.ceil(float(top_frac) * n_min)))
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
    if xa.shape[0] < 2 or np.ptp(xa) == 0.0 or np.ptp(ya) == 0.0:
        return 0.0
    res = weightedtau(xa, ya)
    val = float(res.statistic)
    return float(np.clip(val, -1.0, 1.0)) if math.isfinite(val) else 0.0


def _fit_monotone_decay(
    distances: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit monotone non-increasing isotonic regression ``value_hat(d)`` and return ``(d_unique, y_hat_unique)``."""
    order = np.argsort(distances, kind="mergesort")
    d_sorted = distances[order]
    v_sorted = values[order]
    iso = isotonic_regression(v_sorted, increasing=False)
    v_hat = np.asarray(iso.x, dtype=np.float64)

    # Collapse exact duplicate distances by averaging fitted values for clean interpolation.
    d_unique, inv_idx = np.unique(d_sorted, return_inverse=True)
    if d_unique.shape[0] == d_sorted.shape[0]:
        return d_sorted, v_hat
    sums = np.bincount(inv_idx, weights=v_hat)
    counts = np.bincount(inv_idx)
    return d_unique, sums / counts


def compute_distance_residualized_spearman(
    scores: Sequence[float] | np.ndarray,
    reference: Sequence[float] | np.ndarray,
    distances: Sequence[float] | np.ndarray,
) -> float:
    """Compute Spearman correlation between distance-detrended ``scores`` and ``reference``.

    Removes monotone non-increasing distance decay from ``scores`` via isotonic
    regression on ``distances`` before computing Spearman's rho.
    """
    s = _to_finite_1d(scores)
    r = _to_finite_1d(reference)
    d = _to_finite_1d(distances)
    if not (s.shape[0] == r.shape[0] == d.shape[0]):
        raise ValueError("scores, reference, and distances must have identical length.")
    if s.shape[0] < 3 or np.ptp(r) == 0.0:
        return 0.0

    d_unique, s_hat_unique = _fit_monotone_decay(d, s)
    s_hat = np.interp(d, d_unique, s_hat_unique)
    residual = s - s_hat
    if np.ptp(residual) == 0.0:
        return 0.0
    rho = float(spearmanr(residual, r).statistic)
    return float(np.clip(rho, -1.0, 1.0)) if math.isfinite(rho) else 0.0


def _relative_asymmetry(mat: np.ndarray) -> float:
    """Compute raw relative Frobenius asymmetry ``||C - C^T||_F / ||C||_F``."""
    norm_c = float(np.linalg.norm(mat, ord="fro"))
    if norm_c <= 0.0:
        return 0.0
    diff_norm = float(np.linalg.norm(mat - mat.T, ord="fro"))
    val = diff_norm / norm_c
    return float(val) if math.isfinite(val) else 0.0


def _parse_residue_key(key: str) -> tuple[str, int] | None:
    """Parse canonical residue key '<chain>:<seq_id><ins_code>' into (chain, seq_int)."""
    if ":" not in key:
        return None
    chain, rest = key.split(":", 1)
    m = re.match(r"^\s*(-?\d+)", rest)
    if not m:
        return None
    return (chain.strip(), int(m.group(1)))


def _compute_sequence_separation_matrix(
    n: int,
    *,
    residue_keys: Sequence[str] | None = None,
    seq_ids: Sequence[int] | None = None,
    cross_chain_sep: int = 10000,
) -> np.ndarray:
    """Compute true sequence separation |seq_i - seq_j| (cross-chain = cross_chain_sep)."""
    if residue_keys is not None:
        if len(residue_keys) != n:
            raise ValueError(f"residue_keys length {len(residue_keys)} != N={n}.")
        parsed = [_parse_residue_key(str(k)) for k in residue_keys]
        if all(p is not None for p in parsed):
            chains = np.array([p[0] for p in parsed if p is not None], dtype=object)
            seqs = np.array([p[1] for p in parsed if p is not None], dtype=np.int64)
            sep = np.abs(seqs[:, None] - seqs[None, :])
            diff_chain = chains[:, None] != chains[None, :]
            sep = np.where(diff_chain, int(cross_chain_sep), sep)
            np.fill_diagonal(sep, 0)
            return sep
    if seq_ids is not None:
        seq_arr = np.asarray(seq_ids, dtype=np.int64).reshape(-1)
        if seq_arr.size != n:
            raise ValueError(f"seq_ids length {seq_arr.size} != N={n}.")
        return np.abs(seq_arr[:, None] - seq_arr[None, :])
    idx_grid = np.arange(n, dtype=np.int64)
    return np.abs(idx_grid[:, None] - idx_grid[None, :])


def validate_connectivity_matrix(
    C: np.ndarray,
    ca_dmat: np.ndarray,
    ortho_indices: Sequence[int],
    allo_indices: Sequence[int],
    *,
    contact_adj: np.ndarray | None = None,
    backbone_mask: np.ndarray | None = None,
    residue_keys: Sequence[str] | None = None,
    seq_ids: Sequence[int] | None = None,
    relay_hub_indices: Sequence[int] | None = None,
    sym_threshold: float = 1e-6,
    anti_proximity_max_abs_rho: float = 0.85,
    min_dist_detrend_A: float = 8.0,
    min_seq_sep: int = 10,
    min_long_range_A: float = 12.0,
    dist_match_tol_A: float = 2.0,
    contact_cutoff_A: float = 8.0,
    top_k_paths: int = 10,
) -> dict[str, Any]:
    """Run Axes 1–4 of the Mandatory N x N Connectivity Matrix Validation Suite (§6.1B).

    - **Axis 1 (Reciprocity):** Raw ``eta_sym = ||C - C^T||_F / ||C||_F`` logged BEFORE
      symmetrizing ``C_tilde = 0.5 * (C + C^T)``.
    - **Axis 2 (Non-Degeneracy / Anti-Rank-1):** Zero-diagonal singular-value participation
      ratio ``PR_sigma = (sum sigma_k^2)^2 / sum sigma_k^4``, ``n_nonfinite``,
      ``iqr_offdiag``, checking ``PR_sigma >= min(5.0, 0.05 * N)``.
    - **Axis 3 (Distance-Detrended Long-Range Separation):** Monotone non-increasing
      isotonic fit ``C_hat(d)`` on ``d > 8 Å, |i-j| > 10``, residual
      ``C_perp = C_tilde - C_hat(d)``, distance-matched (``|d_ab - d_ax| <= 2 Å``)
      Mann-Whitney U p-value & Cliff's delta on ``(a in A, x in X, d_ax > 12 Å)`` vs
      ``(a in A, b in B)``, plus anti-proximity ``|rho(C_ij, -d_ij)| < 0.85``.
    - **Axis 4 (Experimental Relay-Hub Coherence):** Edge cost
      ``-ln(C_tilde_ij / max(C_tilde) + 1e-12)`` on native contact graph, current-flow
      betweenness ``b_k^(A->X)`` & Yen's top-10 shortest paths excluding ``A U X``;
      intermediate relay-node AUROC & top-15% hypergeometric p-value when experimental
      relay hubs are supplied.
    """
    C_in = np.asarray(C, dtype=np.float64)
    dmat = np.asarray(ca_dmat, dtype=np.float64)
    if C_in.ndim != 2 or C_in.shape[0] != C_in.shape[1]:
        raise ValueError(f"C must be square (N, N), got {C_in.shape}.")
    n = C_in.shape[0]
    if dmat.shape != (n, n):
        raise ValueError(f"ca_dmat shape {dmat.shape} != {(n, n)}.")

    n_nonfinite = int((~np.isfinite(C_in)).sum())
    C_raw = np.nan_to_num(C_in, nan=0.0, posinf=0.0, neginf=0.0)
    dmat_clean = np.nan_to_num(dmat, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Axis 1: Reciprocity & Symmetry (BEFORE symmetrization) ---
    eta_sym = _relative_asymmetry(C_raw)
    C_sym = 0.5 * (C_raw + C_raw.T)
    axis1_passed = (n_nonfinite == 0) and (eta_sym <= sym_threshold)

    # --- Axis 2: Non-Degeneracy / Anti-Rank-1 Guard ---
    C_zero = C_sym.copy()
    np.fill_diagonal(C_zero, 0.0)
    sv = np.linalg.svd(C_zero, compute_uv=False)
    sv2 = sv * sv
    denom_sv4 = float(np.sum(sv2 * sv2))
    pr_sigma = float((float(np.sum(sv2)) ** 2) / denom_sv4) if denom_sv4 > 0.0 else 0.0

    offdiag_mask = ~np.eye(n, dtype=bool)
    offdiag_vals = C_sym[offdiag_mask]
    if offdiag_vals.size > 0:
        q75, q25 = np.percentile(offdiag_vals, [75.0, 25.0])
        iqr_offdiag = float(q75 - q25)
    else:
        iqr_offdiag = 0.0

    pr_threshold = min(5.0, 0.05 * float(n))
    axis2_passed = (n_nonfinite == 0) and (pr_sigma >= pr_threshold) and (iqr_offdiag > 0.0)

    # --- Axis 3: Distance-Detrended Long-Range Separation ---
    seq_sep = _compute_sequence_separation_matrix(
        n,
        residue_keys=residue_keys,
        seq_ids=seq_ids,
        cross_chain_sep=max(10000, int(min_seq_sep) + 1000),
    )
    upper_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    fit_mask = upper_mask & (dmat_clean > min_dist_detrend_A) & (seq_sep > min_seq_sep)

    d_fit = dmat_clean[fit_mask]
    c_fit = C_sym[fit_mask]

    if d_fit.size >= 3:
        d_unique, c_hat_unique = _fit_monotone_decay(d_fit, c_fit)
        C_hat = np.interp(dmat_clean, d_unique, c_hat_unique)
        C_perp = C_sym - C_hat
        if np.ptp(c_fit) > 0.0 and np.ptp(d_fit) > 0.0:
            rho_raw = float(spearmanr(c_fit, -d_fit).statistic)
            rho_neg_dist = rho_raw if math.isfinite(rho_raw) else 0.0
        else:
            rho_neg_dist = 0.0
    else:
        C_perp = C_sym.copy()
        rho_neg_dist = 0.0

    ortho_set = {int(i) for i in ortho_indices if 0 <= int(i) < n}
    allo_set = {int(i) for i in allo_indices if 0 <= int(i) < n}
    bg_nodes = [i for i in range(n) if i not in ortho_set and i not in allo_set]

    pos_residuals: list[float] = []
    matched_bg_pairs: set[tuple[int, int]] = set()
    for a in sorted(ortho_set):
        for x in sorted(allo_set):
            d_ax = float(dmat_clean[a, x])
            if d_ax > min_long_range_A:
                pos_residuals.append(float(C_perp[a, x]))
                for b in bg_nodes:
                    if abs(float(dmat_clean[a, b]) - d_ax) <= dist_match_tol_A:
                        matched_bg_pairs.add((a, b))

    bg_residuals = [float(C_perp[a, b]) for a, b in sorted(matched_bg_pairs)]

    if pos_residuals and bg_residuals:
        pos_arr = np.asarray(pos_residuals, dtype=np.float64)
        bg_arr = np.asarray(bg_residuals, dtype=np.float64)
        mwu = mannwhitneyu(pos_arr, bg_arr, alternative="greater")
        mwu_u = float(mwu.statistic)
        mwu_p = float(mwu.pvalue) if math.isfinite(float(mwu.pvalue)) else 1.0
        cliffs_delta = float((2.0 * mwu_u) / (pos_arr.size * bg_arr.size) - 1.0)
        if not math.isfinite(cliffs_delta):
            cliffs_delta = 0.0
    else:
        mwu_p = 1.0
        cliffs_delta = 0.0

    anti_proximity_passed = abs(rho_neg_dist) < anti_proximity_max_abs_rho
    axis3_passed = anti_proximity_passed and (mwu_p < 0.05) and (cliffs_delta >= 0.25)

    # --- Axis 4: Experimental Relay-Hub Coherence ---
    G = nx.Graph()
    G.add_nodes_from(range(n))

    c_pos = np.maximum(C_sym, 0.0)
    np.fill_diagonal(c_pos, 0.0)
    c_max = float(c_pos.max())
    scale = c_max if c_max > 0.0 else 1.0

    if contact_adj is not None:
        adj_bool = np.asarray(contact_adj, dtype=bool)
        if adj_bool.shape != (n, n):
            raise ValueError(f"contact_adj shape {adj_bool.shape} != {(n, n)}.")
        edge_mask = np.triu(adj_bool, k=1)
    elif backbone_mask is not None:
        bb_bool = np.asarray(backbone_mask, dtype=bool)
        if bb_bool.shape != (n, n):
            raise ValueError(f"backbone_mask shape {bb_bool.shape} != {(n, n)}.")
        edge_mask = upper_mask & ((dmat_clean <= contact_cutoff_A) | bb_bool)
    else:
        edge_mask = upper_mask & ((dmat_clean <= contact_cutoff_A) | (seq_sep == 1))

    rows, cols = np.where(edge_mask)
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        norm_c = float(c_pos[i, j] / scale)
        conductance = norm_c + 1e-12
        # Normalize by (1 + 1e-12) so cost is strictly non-negative (>= 1e-12) for Dijkstra/Yen.
        cost = float(-math.log(conductance / (1.0 + 1e-12))) + 1e-12
        G.add_edge(i, j, conductance=conductance, cost=cost)

    cfb_scores = np.zeros(n, dtype=np.float64)
    if ortho_set and allo_set:
        for comp in nx.connected_components(G):
            src_in_comp = sorted(ortho_set & comp)
            tgt_in_comp = sorted(allo_set & comp)
            if not src_in_comp or not tgt_in_comp or len(comp) < 2:
                continue
            sub_g = G.subgraph(comp)
            sub_cfb = nx.current_flow_betweenness_centrality_subset(
                sub_g,
                sources=src_in_comp,
                targets=tgt_in_comp,
                normalized=True,
                weight="conductance",
            )
            for node, val in sub_cfb.items():
                cfb_scores[int(node)] = float(val) if math.isfinite(float(val)) else 0.0

    # Yen's top-K shortest paths between A and X via virtual super-source/super-target.
    yen_paths: list[list[int]] = []
    path_counts = np.zeros(n, dtype=np.int64)
    if ortho_set and allo_set:
        G_aug = G.copy()
        src_node = "__SRC__"
        tgt_node = "__TGT__"
        G_aug.add_node(src_node)
        G_aug.add_node(tgt_node)
        for a in sorted(ortho_set):
            G_aug.add_edge(src_node, a, cost=1e-9)
        for x in sorted(allo_set):
            G_aug.add_edge(x, tgt_node, cost=1e-9)
        try:
            path_gen = nx.shortest_simple_paths(G_aug, src_node, tgt_node, weight="cost")
            for raw_path in itertools.islice(path_gen, top_k_paths):
                inner = [int(node) for node in raw_path[1:-1]]
                yen_paths.append(inner)
                for node in inner:
                    if node not in ortho_set and node not in allo_set:
                        path_counts[node] += 1
        except nx.NetworkXNoPath:
            pass

    intermediate_nodes = [i for i in range(n) if i not in ortho_set and i not in allo_set]
    relay_auroc: float | None = None
    relay_hypergeom_p: float | None = None
    if relay_hub_indices is not None and len(relay_hub_indices) > 0 and intermediate_nodes:
        hub_set = {int(h) for h in relay_hub_indices if int(h) in set(intermediate_nodes)}
        if hub_set:
            inter_scores = np.array([cfb_scores[i] for i in intermediate_nodes], dtype=np.float64)
            inter_labels = np.array([1 if i in hub_set else 0 for i in intermediate_nodes], dtype=np.int8)
            relay_auroc = compute_auroc(inter_scores, inter_labels)

            k_top = max(1, math.ceil(0.15 * len(intermediate_nodes)))
            # Tie-break deterministically by path_counts then canonical residue key (or node index).
            order = sorted(
                range(len(intermediate_nodes)),
                key=lambda idx: (
                    -inter_scores[idx],
                    -int(path_counts[intermediate_nodes[idx]]),
                    str(residue_keys[intermediate_nodes[idx]])
                    if residue_keys is not None
                    else str(intermediate_nodes[idx]),
                ),
            )
            top_nodes = {intermediate_nodes[idx] for idx in order[:k_top]}
            hits = len(top_nodes & hub_set)
            p_val = float(hypergeom.sf(hits - 1, len(intermediate_nodes), len(hub_set), k_top))
            relay_hypergeom_p = p_val if math.isfinite(p_val) else 1.0
            axis4_passed = (relay_auroc >= 0.65) or (relay_hypergeom_p < 0.05)
        else:
            axis4_passed = False
    else:
        axis4_passed = len(yen_paths) > 0

    return {
        "n_residues": n,
        "n_nonfinite": n_nonfinite,
        "axis1": {
            "eta_sym": float(eta_sym),
            "sym_threshold": float(sym_threshold),
            "passed": bool(axis1_passed),
        },
        "axis2": {
            "pr_sigma": float(pr_sigma),
            "pr_threshold": float(pr_threshold),
            "iqr_offdiag": float(iqr_offdiag),
            "n_nonfinite": n_nonfinite,
            "passed": bool(axis2_passed),
        },
        "axis3": {
            "rho_neg_dist": float(rho_neg_dist),
            "anti_proximity_passed": bool(anti_proximity_passed),
            "mwu_p": float(mwu_p),
            "cliffs_delta": float(cliffs_delta),
            "n_pos_pairs": len(pos_residuals),
            "n_bg_pairs": len(bg_residuals),
            "passed": bool(axis3_passed),
        },
        "axis4": {
            "n_paths_found": len(yen_paths),
            "yen_paths": yen_paths,
            "relay_auroc": relay_auroc,
            "relay_hypergeom_p": relay_hypergeom_p,
            "cfb_scores": [float(x) for x in cfb_scores],
            "passed": bool(axis4_passed),
        },
        "all_axes_passed": bool(axis1_passed and axis2_passed and axis3_passed and axis4_passed),
    }


def compare_connectivity_matrices(
    C_ideal: np.ndarray,
    C_approx: np.ndarray,
    ca_dmat: np.ndarray,
    *,
    min_dist_A: float = 8.0,
) -> dict[str, Any]:
    """Axis 5 (Compression & Noise Fidelity): compare ideal vs. coarse-grained or noisy N x N matrix.

    Evaluates off-diagonal (``d_ij > min_dist_A``) Mantel Spearman rho, relative
    Frobenius error, and symmetry drift.
    """
    ideal_in = np.asarray(C_ideal, dtype=np.float64)
    approx_in = np.asarray(C_approx, dtype=np.float64)
    dmat = np.asarray(ca_dmat, dtype=np.float64)
    if ideal_in.shape != approx_in.shape or ideal_in.ndim != 2 or ideal_in.shape[0] != ideal_in.shape[1]:
        raise ValueError("C_ideal and C_approx must be square matrices of identical shape.")
    n = ideal_in.shape[0]
    if dmat.shape != (n, n):
        raise ValueError(f"ca_dmat shape {dmat.shape} != {(n, n)}.")

    n_nonfinite = int((~np.isfinite(ideal_in)).sum() + (~np.isfinite(approx_in)).sum())
    ideal = np.nan_to_num(ideal_in, nan=0.0, posinf=0.0, neginf=0.0)
    approx = np.nan_to_num(approx_in, nan=0.0, posinf=0.0, neginf=0.0)
    dmat_clean = np.nan_to_num(dmat, nan=0.0, posinf=0.0, neginf=0.0)

    eta_sym_ideal = _relative_asymmetry(ideal)
    eta_sym_approx = _relative_asymmetry(approx)
    symmetry_drift = abs(eta_sym_approx - eta_sym_ideal)

    ideal_sym = 0.5 * (ideal + ideal.T)
    approx_sym = 0.5 * (approx + approx.T)

    upper_dist_mask = np.triu(np.ones((n, n), dtype=bool), k=1) & (dmat_clean > min_dist_A)
    v_ideal = ideal_sym[upper_dist_mask]
    v_approx = approx_sym[upper_dist_mask]

    if v_ideal.size >= 2 and np.ptp(v_ideal) > 0.0 and np.ptp(v_approx) > 0.0:
        rho_raw = float(spearmanr(v_ideal, v_approx).statistic)
        mantel_rho = rho_raw if math.isfinite(rho_raw) else 0.0
    else:
        mantel_rho = 0.0

    denom_full = float(np.linalg.norm(ideal, ord="fro"))
    rel_frob = (
        float(np.linalg.norm(ideal - approx, ord="fro") / denom_full)
        if denom_full > 0.0
        else 0.0
    )

    denom_off = float(np.linalg.norm(v_ideal))
    offdiag_rel_frob = (
        float(np.linalg.norm(v_ideal - v_approx) / denom_off) if denom_off > 0.0 else 0.0
    )

    return {
        "n_nonfinite": n_nonfinite,
        "mantel_spearman_rho": float(mantel_rho),
        "rel_frobenius_error": float(rel_frob),
        "offdiag_rel_frobenius_error": float(offdiag_rel_frob),
        "eta_sym_ideal": float(eta_sym_ideal),
        "eta_sym_approx": float(eta_sym_approx),
        "symmetry_drift": float(symmetry_drift),
        "g4_passed": bool((n_nonfinite == 0) and (mantel_rho >= 0.75)),
        "g5_passed": bool(
            (n_nonfinite == 0)
            and (rel_frob <= 0.15)
            and (mantel_rho >= 0.85)
            and (eta_sym_approx <= 0.05)
        ),
    }
