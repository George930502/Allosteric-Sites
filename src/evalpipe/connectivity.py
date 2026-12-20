"""5-Axis N x N Connectivity Matrix Validation Suite, Kirchhoff Subset CFB, and Axis 5 Fidelity Comparison.

Implements docs/protocol/evaluation_protocol.md §6.1B with guaranteed finite
outputs (zero NaN/Inf) across all edge cases:
- Axis 1: Scale-invariant symmetry & finiteness checks
- Axis 2: Off-diagonal double-centered spectral diversity & rank-1 / additive degeneracy rejection
- Axis 3: Distance-detrended & stratified long-range orthosteric-allosteric separation
- Axis 4: Experimental relay-hub coherence via exact Kirchhoff subset current-flow betweenness
  (log-equilibrated sparse LU + RCM sparse Decimal SPD fallback)
- Axis 5: Ideal-vs-approximate connectivity fidelity comparison (in-memory and ``.npz`` directory CLI core)
"""

from __future__ import annotations

import itertools
import math
import re
from collections import deque
from collections.abc import Sequence
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu
from scipy.stats import hypergeom, norm, rankdata, spearmanr

from evalpipe._validation import (
    as_real_float_array as _as_real_float_array,
)
from evalpipe._validation import (
    contains_bool_recursive as _contains_bool_recursive,
)
from evalpipe._validation import (
    is_real_numeric_dtype,
)
from evalpipe._validation import (
    validate_finite_float as _validate_finite_real,
)
from evalpipe._validation import (
    validate_strict_int as _validate_strict_int,
)
from evalpipe._version import HARNESS_VERSION


def _to_finite_1d(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = _as_real_float_array(values, "values", reject_bool=True).reshape(-1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_binary_auroc(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> float:
    """Compute exact tie-aware binary AUROC via average ranks (Mann-Whitney U equivalence)."""
    s = _to_finite_1d(scores)
    y_f = _as_real_float_array(labels, "labels", reject_bool=False).reshape(-1)
    y = (y_f > 0.0).astype(np.int8)
    n_pos = int(y.sum())
    n_neg = int(y.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    pos_rank_sum = float(ranks[y == 1].sum())
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0)) if math.isfinite(auc) else 0.5


def _pava_nonincreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact weighted non-increasing Pool Adjacent Violators Algorithm (PAVA).

    Preserves exact float64 constants whenever adjacent blocks already satisfy
    non-increasing order or share identical values during merges, eliminating
    machine-epsilon ``~1e-17`` drift on tied-distance curves.
    """
    m = values.shape[0]
    if m <= 1 or bool(np.all(np.diff(values) <= 0.0)):
        return values.copy()
    b_vals: list[float] = []
    b_wts: list[float] = []
    b_lens: list[int] = []
    for val, wt in zip(values.tolist(), weights.tolist(), strict=True):
        v = float(val)
        cur_w = float(wt)
        cur_len = 1
        while b_vals and b_vals[-1] < v:
            pv = b_vals.pop()
            pw = b_wts.pop()
            pl = b_lens.pop()
            nw = pw + cur_w
            v = pv if pv == v else (pv + (v - pv) * (cur_w / nw))
            cur_w = nw
            cur_len += pl
        b_vals.append(v)
        b_wts.append(cur_w)
        b_lens.append(cur_len)
    fit = np.empty(m, dtype=np.float64)
    pos = 0
    for v, length in zip(b_vals, b_lens, strict=True):
        fit[pos : pos + length] = v
        pos += length
    return fit


def _fit_monotone_decay(
    distances: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact weighted monotone non-increasing isotonic regression ``value_hat(d)``.

    Collapses tied ``distances`` into count-weighted group means *before* PAVA
    so the fitted curve is mathematically exact and strictly permutation-invariant
    on tied distances (e.g., symmetric homo-oligomers). Constant-value tied groups
    preserve their exact float64 value with zero summation/division drift.
    """
    if distances.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    # Lex-sort by (distance, value) so floating-point summation within tied distance
    # groups is bit-for-bit invariant under arbitrary input permutations.
    order = np.lexsort((values, distances))
    d_sorted = distances[order]
    v_sorted = values[order]

    v_scale = float(np.max(np.abs(v_sorted))) if v_sorted.size > 0 else 0.0
    use_scale = v_scale > 0.0 and math.isfinite(v_scale) and not (1e-100 <= v_scale <= 1e100)
    if use_scale:
        _, exp = math.frexp(v_scale)
        scale_fac = v_scale if exp < -1022 else math.ldexp(1.0, min(exp, 1023))
        v_work = v_sorted / scale_fac
    else:
        scale_fac = 1.0
        v_work = v_sorted

    d_unique, first_idx, inv_idx, counts_int = np.unique(
        d_sorted,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    if d_unique.shape[0] == d_sorted.shape[0]:
        fit = _pava_nonincreasing(v_work, np.ones(v_work.shape[0], dtype=np.float64))
        return d_unique, (fit * scale_fac if use_scale else fit)

    counts = counts_int.astype(np.float64)
    group_means = np.bincount(inv_idx, weights=v_work) / counts
    v_min = v_work[first_idx]
    v_max = v_work[first_idx + counts_int - 1]
    const_mask = v_min == v_max
    if np.any(const_mask):
        group_means[const_mask] = v_min[const_mask]
    fit = _pava_nonincreasing(group_means, counts)
    return d_unique, (fit * scale_fac if use_scale else fit)


def _fit_nonparam_local_distance_curve(
    distances: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit strictly permutation-, scale-, and tie-boundary-invariant local-distance curve ``f_hat(d)``.

    Sorts ``(distances, values)`` lexicographically so floating-point summation is
    bit-for-bit permutation-invariant, computes unique sorted distances ``d_uniq``,
    and estimates ``f_hat(d_u)`` via exact prefix-sum means over the symmetric
    k-nearest-distance neighborhood of ``2 * k_half + 1`` pairs
    (``k_half = min(25, max(5, m // 200))``) with window endpoints snapped to exact
    unique-distance group boundaries (containing the entire tied ``d_u`` group).
    """
    d_arr = _as_real_float_array(distances, "distances", reject_bool=True).ravel()
    v_arr = _as_real_float_array(values, "values", reject_bool=True).ravel()
    m = int(d_arr.size)
    if m == 0 or v_arr.size != m:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    order = np.lexsort((v_arr, d_arr))
    d_s = d_arr[order]
    v_s = v_arr[order]

    d_uniq, first_idx, counts_int = np.unique(d_s, return_index=True, return_counts=True)
    if bool(np.all(v_s == v_s[0])):
        return d_uniq, np.full(d_uniq.shape, float(v_s[0]), dtype=np.float64)

    v_scale = float(np.max(np.abs(v_s)))
    use_scale = v_scale > 0.0 and math.isfinite(v_scale) and not (1e-100 <= v_scale <= 1e100)
    if use_scale:
        _, exp = math.frexp(v_scale)
        scale_fac = v_scale if exp < -1022 else math.ldexp(1.0, min(exp, 1023))
        v_work = v_s / scale_fac
    else:
        scale_fac = 1.0
        v_work = v_s

    csum = np.empty(m + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(v_work, out=csum[1:])

    k_half = min(25, max(5, m // 200))
    min_pts = min(m, 2 * k_half + 1)

    mid = first_idx + (counts_int // 2)
    lo = np.maximum(0, mid - k_half)
    hi = np.minimum(m, lo + min_pts)
    lo = np.maximum(0, hi - min_pts)
    # Guarantee full containment of each tied unique-distance group before boundary snapping.
    lo = np.minimum(lo, first_idx)
    hi = np.maximum(hi, first_idx + counts_int)

    # Snap window bounds to exact unique-distance group boundaries for strict tie invariance.
    lo = np.searchsorted(d_s, d_s[lo], side="left")
    hi = np.searchsorted(d_s, d_s[hi - 1], side="right")

    win_counts = (hi - lo).astype(np.float64)
    f_hat = (csum[hi] - csum[lo]) / win_counts
    single_group = (lo == first_idx) & (hi == first_idx + counts_int)
    if np.any(single_group):
        v_min = v_work[first_idx]
        v_max = v_work[first_idx + counts_int - 1]
        exact_const = single_group & (v_min == v_max)
        if np.any(exact_const):
            f_hat[exact_const] = v_min[exact_const]

    return d_uniq, (f_hat * scale_fac if use_scale else f_hat)


def _eval_stratified_axis3(
    strata_pairs: Sequence[tuple[int, int, list[tuple[int, int]]]],
    eval_fn: Any,
    *,
    tie_tol: float = 1e-12,
) -> tuple[float, float, float]:
    """Exact per-(a, x) distance-stratified Cliff's delta and Van Elteren one-sided p-value.

    Eliminates unweighted set-union distance-density confounding by comparing each
    long-range ``(a, x)`` pair strictly against its own distance-matched background
    stratum ``B(a, x)`` and combining normalized stratum Mann-Whitney statistics with
    exact tie-corrected null variance.
    """
    delta_ks: list[float] = []
    v_ks: list[float] = []
    for a, x, bg_pair_list in strata_pairs:
        nb = len(bg_pair_list)
        if nb == 0:
            continue
        r_ax = float(eval_fn(a, x))
        bg_vals = np.fromiter(
            (float(eval_fn(ba, bb)) for ba, bb in bg_pair_list),
            dtype=np.float64,
            count=nb,
        )
        diff = r_ax - bg_vals
        is_tie = np.abs(diff) <= tie_tol
        gt = int(np.sum((~is_tie) & (diff > 0.0)))
        lt = int(np.sum((~is_tie) & (diff < 0.0)))
        delta_k = float(gt - lt) / float(nb)
        delta_ks.append(delta_k)

        bg_snapped = np.where(is_tie, r_ax, bg_vals)
        bg_snapped.sort()
        combined = np.empty(nb + 1, dtype=np.float64)
        combined[0] = r_ax
        combined[1:] = bg_snapped
        ranks = rankdata(combined, method="average")
        ranks.sort()
        v_k = float(np.var(ranks)) / float(nb * nb)
        if math.isfinite(v_k) and v_k > 0.0:
            v_ks.append(v_k)

    k_strata = len(delta_ks)
    if k_strata == 0:
        return 0.0, 1.0, 0.0
    sum_var = math.fsum(v_ks)
    if not math.isfinite(sum_var) or sum_var <= 0.0:
        return 0.0, 1.0, 0.0
    sum_delta = math.fsum(delta_ks)
    cd = sum_delta / float(k_strata)
    if not math.isfinite(cd):
        cd = 0.0
    cd = float(np.clip(cd, -1.0, 1.0))
    # Exact identity: sum_k (u_k - 0.5) == 0.5 * sum_k delta_k.
    z_stat = (0.5 * sum_delta) / math.sqrt(sum_var)
    p_val = float(norm.sf(z_stat)) if math.isfinite(z_stat) else 1.0
    if not math.isfinite(p_val):
        p_val = 1.0
    return cd, float(np.clip(p_val, 0.0, 1.0)), float(sum_var)


def _compute_nonparam_distance_r2(distances: np.ndarray, values: np.ndarray) -> float:
    """Compute exact permutation-invariant outlier-robust Rice (1984) nonparametric R^2(values ~ f(d)).

    Groups ``values`` by unique sorted ``distances`` using constant-preserving group means
    and pools within-group sum of squares with tie-weighted adjacent-group Rice first
    differences, taking ``max(r2_raw, r2_rank, r2_winsor)`` over raw centered values,
    tie-averaged ranks (``scipy.stats.rankdata(..., method="average")``), and quantile-winsorized
    values (clipping ``v`` at ``q in (0.01, 0.02)`` when ``50 <= m < 1000`` and
    ``q in (0.001, 0.01, 0.05, 0.10)`` when ``m >= 1000``, before mean subtraction). Any
    piecewise-smooth pure scalar distance function ``C_ij = f(d_ij)`` resolvable at pair-distance
    spacing ``Delta d`` (monotone or non-monotone, at any constant baseline or amplitude scale,
    even combining sparse outlier spikes with flat-tail micro-ripples) yields high ``R^2``.
    Sub-grid Nyquist-aliased oscillations (``omega * Delta d >> 1``) behave as equidistributed
    noise by Weyl's theorem and are independently defeated by the distance-stratified
    nonparametric-residualized Axis 3 enrichment test.
    """
    d_arr = _as_real_float_array(distances, "distances", reject_bool=True).ravel()
    v_arr = _as_real_float_array(values, "values", reject_bool=True).ravel()
    m = int(d_arr.size)
    if m < 3 or v_arr.size != m:
        return 0.0
    order = np.lexsort((v_arr, d_arr))
    d_sorted = d_arr[order]
    v_sorted = v_arr[order]
    if bool(np.all(v_sorted == v_sorted[0])) or bool(np.all(d_sorted == d_sorted[0])):
        return 0.0

    v_mag = float(np.max(np.abs(v_sorted)))
    if not math.isfinite(v_mag) or v_mag <= 0.0:
        return 0.0
    v_s = v_sorted / v_mag
    v_mean = float(np.mean(v_s))
    v_dev = v_s - v_mean
    dev_scale = float(np.max(np.abs(v_dev)))
    if not math.isfinite(dev_scale) or dev_scale <= 1e-14:
        return 0.0
    v_u = v_dev / dev_scale

    d_unique, first_idx, inv_idx, counts_int = np.unique(
        d_sorted,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    g = int(d_unique.shape[0])
    if g < 2:
        return 0.0
    counts = counts_int.astype(np.float64) if g != m else np.empty(0, dtype=np.float64)
    min_m = np.minimum(counts[:-1], counts[1:]) if g != m else np.empty(0, dtype=np.float64)

    def _rice_r2(vals_u: np.ndarray) -> float:
        var_tot = float(np.mean(vals_u * vals_u))
        if not math.isfinite(var_tot) or var_tot <= 0.0:
            return 0.0
        if g == m:
            diffs = np.diff(vals_u)
            var_nonparam = float(0.5 * np.sum(diffs * diffs) / float(m))
        else:
            mu_g = np.bincount(inv_idx, weights=vals_u) / counts
            v_min = vals_u[first_idx]
            v_max = vals_u[first_idx + counts_int - 1]
            const_mask = v_min == v_max
            if np.any(const_mask):
                mu_g[const_mask] = v_min[const_mask]
            within_ss = float(np.sum((vals_u - mu_g[inv_idx]) ** 2))
            mu_diffs = np.diff(mu_g)
            between_ss = float(0.5 * np.sum(min_m * (mu_diffs * mu_diffs)))
            var_nonparam = (within_ss + between_ss) / float(m)
        if not math.isfinite(var_nonparam):
            return 0.0
        r2 = 1.0 - (var_nonparam / var_tot)
        return float(np.clip(r2, 0.0, 1.0)) if math.isfinite(r2) else 0.0

    r2_raw = _rice_r2(v_u)

    # Tie-averaged rank-transformed Rice R^2 is immune to isolated L2 background
    # outlier spikes while remaining permutation-, scale-, and constant-offset-invariant.
    v_ranks = rankdata(v_sorted, method="average")
    r_dev = v_ranks - float(np.mean(v_ranks))
    r_scale = float(np.max(np.abs(r_dev)))
    if math.isfinite(r_scale) and r_scale > 0.0:
        r2_rank = _rice_r2(r_dev / r_scale)
    else:
        r2_rank = 0.0

    # Multi-quantile winsorized L2 Rice R^2 clips isolated outlier
    # spikes and spike combs (up to 10% tail mass) BEFORE mean-subtraction without flat-tail
    # rank stretching, closing simultaneous spike + micro-ripple attacks while preserving
    # genuine sparse allosteric signals.
    r2_winsor = 0.0
    if m >= 50:
        v_work = v_sorted if v_mag <= 1e150 else v_s
        win_qs = (0.001, 0.01, 0.05, 0.10) if m >= 1000 else (0.01, 0.02)
        for q in win_qs:
            lo, hi = np.quantile(v_work, [q, 1.0 - q])
            if not (math.isfinite(float(lo)) and math.isfinite(float(hi)) and hi > lo):
                continue
            v_clip = np.clip(v_work, lo, hi)
            clip_mag = float(np.max(np.abs(v_clip)))
            if not math.isfinite(clip_mag) or clip_mag <= 0.0:
                continue
            v_clip_s = v_clip / clip_mag
            v_clip_dev = v_clip_s - float(np.mean(v_clip_s))
            clip_dev_scale = float(np.max(np.abs(v_clip_dev)))
            if math.isfinite(clip_dev_scale) and clip_dev_scale > 1e-14:
                r2_winsor = max(r2_winsor, _rice_r2(v_clip_dev / clip_dev_scale))

    return float(max(r2_raw, r2_rank, r2_winsor))


def _select_stiff_threshold(
    pos_weights: Sequence[float],
    *,
    min_gap: float = 1e8,
) -> tuple[float, float, float]:
    """Return ``(w_stiff_min, w_weak_max, w_max)`` for recursive stiff-supernode contraction.

    Finds the maximum adjacent conductance gap ``w_sorted[k + 1] / w_sorted[k]`` among
    unique strictly positive finite weights. Only when ``max_gap >= min_gap`` (default
    ``1e8``, genuine multi-scale separation) is a contraction split returned; for smoothly
    graded spectra (``max_gap < min_gap``), returns ``(w_min, 0.0, w_max)`` so callers
    solve directly via symmetric diagonal equilibration with zero contraction.
    """
    w_sorted = sorted({float(w) for w in pos_weights if math.isfinite(w) and w > 0.0})
    if not w_sorted:
        return 0.0, 0.0, 0.0
    w_min = w_sorted[0]
    w_max = w_sorted[-1]
    if len(w_sorted) == 1:
        return w_max, 0.0, w_max
    best_k = -1
    best_log_gap = -math.inf
    for k in range(len(w_sorted) - 1):
        log_gap = math.log(w_sorted[k + 1]) - math.log(w_sorted[k])
        if log_gap >= best_log_gap:
            best_log_gap = log_gap
            best_k = k
    if best_k < 0:
        return w_min, 0.0, w_max
    if not (best_log_gap >= math.log(float(min_gap))):
        return w_min, 0.0, w_max
    return w_sorted[best_k + 1], w_sorted[best_k], w_max


def _solve_component_currents_decimal(
    k_nodes: int,
    u_list: Sequence[int],
    v_list: Sequence[int],
    w_list: Sequence[float],
    g_node: int,
    rhs_red: np.ndarray,
    *,
    ln_span: float,
) -> np.ndarray | None:
    """Solve exact Kirchhoff edge currents via sparse-dict symmetric SPD Decimal elimination.

    Exploits the strictly symmetric positive-definite M-matrix structure of the grounded
    graph Laplacian ``L_red`` (zero row pivoting needed), reorders reduced nodes with
    Reverse Cuthill-McKee to preserve narrow bandwidth, and eliminates strictly in the
    sparse upper triangle in high-precision ``decimal.Decimal`` arithmetic. Eliminates
    float64 catastrophic cancellation on extreme-span smooth multi-scale valleys for
    ``k_nodes`` well beyond ``64``.
    """
    m_red = k_nodes - 1
    n_cols = int(rhs_red.shape[1]) if rhs_red.ndim == 2 else 0
    n_edges = len(w_list)
    if m_red <= 0 or n_cols == 0 or n_edges == 0:
        return np.zeros((n_edges, n_cols), dtype=np.float64)

    red_idx = [i if i < g_node else (i - 1 if i > g_node else -1) for i in range(k_nodes)]

    # Reverse Cuthill-McKee bandwidth-reducing ordering on the reduced sparsity pattern.
    pat_rows: list[int] = list(range(m_red))
    pat_cols: list[int] = list(range(m_red))
    for lu, lv in zip(u_list, v_list, strict=True):
        ru = red_idx[lu]
        rv = red_idx[lv]
        if ru >= 0 and rv >= 0 and ru != rv:
            pat_rows.append(ru)
            pat_cols.append(rv)
            pat_rows.append(rv)
            pat_cols.append(ru)
    pat_mat = csc_matrix(
        (np.ones(len(pat_rows), dtype=np.int8), (pat_rows, pat_cols)),
        shape=(m_red, m_red),
    )
    perm = reverse_cuthill_mckee(pat_mat, symmetric_mode=True)
    ord_of = [0] * m_red
    for new_r, old_r in enumerate(perm.tolist()):
        ord_of[int(old_r)] = new_r

    prec = max(80, math.ceil(max(0.0, ln_span) / math.log(10.0)) + 45)

    with localcontext() as ctx:
        ctx.prec = prec
        zero = Decimal(0)
        one = Decimal(1)
        w_dec = [Decimal.from_float(float(w)) for w in w_list]

        diag: list[Decimal] = [zero] * m_red
        upper: list[dict[int, Decimal]] = [{} for _ in range(m_red)]
        rhs_dec: list[dict[int, Decimal]] = [{} for _ in range(m_red)]

        for lu, lv, wd in zip(u_list, v_list, w_dec, strict=True):
            ru = red_idx[lu]
            rv = red_idx[lv]
            pu = ord_of[ru] if ru >= 0 else -1
            pv = ord_of[rv] if rv >= 0 else -1
            if pu >= 0:
                diag[pu] += wd
            if pv >= 0:
                diag[pv] += wd
            if pu >= 0 and pv >= 0 and pu != pv:
                lo_p, hi_p = (pu, pv) if pu < pv else (pv, pu)
                upper[lo_p][hi_p] = upper[lo_p].get(hi_p, zero) - wd

        for old_r in range(m_red):
            pr = ord_of[old_r]
            row_rhs = rhs_dec[pr]
            for c in range(n_cols):
                rv_f = float(rhs_red[old_r, c])
                if rv_f != 0.0:
                    row_rhs[c] = Decimal.from_float(rv_f)

        # Sparse symmetric SPD LDL^T forward elimination (no pivoting required for M-matrix).
        for k in range(m_red):
            dk = diag[k]
            if dk <= zero:
                return None
            inv_dk = one / dk
            row_k = upper[k]
            u_items: list[tuple[int, Decimal, Decimal]] = []
            if row_k:
                for col in sorted(row_k):
                    val = row_k[col]
                    if val != zero:
                        u_items.append((col, val, val * inv_dk))
                upper[k] = {col: u_val for col, _, u_val in u_items}

            n_u = len(u_items)
            for idx_i in range(n_u):
                col_i, a_ki, u_ki = u_items[idx_i]
                diag[col_i] -= a_ki * u_ki
                up_i = upper[col_i]
                for idx_j in range(idx_i + 1, n_u):
                    col_j, _, u_kj = u_items[idx_j]
                    new_v = up_i.get(col_j, zero) - a_ki * u_kj
                    if new_v != zero:
                        up_i[col_j] = new_v
                    elif col_j in up_i:
                        del up_i[col_j]

            rhs_k = rhs_dec[k]
            if rhs_k:
                if u_items:
                    for col_rhs, b_val in rhs_k.items():
                        if b_val == zero:
                            continue
                        for col_i, _, u_ki in u_items:
                            r_i = rhs_dec[col_i]
                            nv = r_i.get(col_rhs, zero) - u_ki * b_val
                            if nv != zero:
                                r_i[col_rhs] = nv
                            elif col_rhs in r_i:
                                del r_i[col_rhs]
                for col_rhs in list(rhs_k):
                    rhs_k[col_rhs] *= inv_dk

        # Sparse back substitution.
        for r in range(m_red - 1, -1, -1):
            u_r = upper[r]
            if not u_r:
                continue
            rhs_r = rhs_dec[r]
            for c, u_rc in u_r.items():
                rhs_c = rhs_dec[c]
                if rhs_c:
                    for j, xc_j in rhs_c.items():
                        if xc_j != zero:
                            rhs_r[j] = rhs_r.get(j, zero) - u_rc * xc_j

        phi_dec: list[dict[int, Decimal]] = [{} for _ in range(k_nodes)]
        for i in range(k_nodes):
            ri = red_idx[i]
            if ri >= 0:
                phi_dec[i] = rhs_dec[ord_of[ri]]

        cur_out = np.empty((n_edges, n_cols), dtype=np.float64)
        for e_idx, (lu, lv, wd) in enumerate(zip(u_list, v_list, w_dec, strict=True)):
            pu_map = phi_dec[lu]
            pv_map = phi_dec[lv]
            for j in range(n_cols):
                val_f = float(wd * (pu_map.get(j, zero) - pv_map.get(j, zero)))
                cur_out[e_idx, j] = val_f if math.isfinite(val_f) else 0.0
        return cur_out


def _solve_log_equilibrated_currents(
    k_nodes: int,
    u_list: Sequence[int],
    v_list: Sequence[int],
    w_list: Sequence[float],
    g_node: int,
    rhs_red: np.ndarray,
) -> np.ndarray:
    """Solve exact signed Kirchhoff edge currents ``I_uv = w_uv (phi_u - phi_v)`` without global ``/ w_scale`` underflow.

    Builds the symmetrically equilibrated reduced Laplacian ``M = D^{-1/2} L_red D^{-1/2}``
    strictly in log-space (``M_uv = -exp(ln_w_uv - 0.5*(ln_d_u + ln_d_v))``) and recovers
    currents directly from per-column log-shifted ``y_tilde`` without forming raw ``D^{-1/2}``
    or overflowing potentials, staying exact across 360+ orders of magnitude in float64.
    For small (``k_nodes <= 64``) extreme-span or ill-conditioned smooth valleys, automatically
    uses exact ``decimal.Decimal`` Gaussian elimination.
    """
    n_edges = len(w_list)
    n_cols = int(rhs_red.shape[1]) if rhs_red.ndim == 2 else 0
    if k_nodes < 2 or n_edges == 0 or n_cols == 0:
        return np.zeros((n_edges, n_cols), dtype=np.float64)

    w_arr = np.asarray(w_list, dtype=np.float64)
    ln_w = np.log(w_arr)
    ln_w_max = float(np.max(ln_w))
    ln_w_min = float(np.min(ln_w))
    ln_span = ln_w_max - ln_w_min

    # Small extreme-span smooth-valley components (e.g., double-ended valleys with max_gap < 1e8)
    # lose float64 digits inside isolated stiff islands; solve directly in high-precision Decimal.
    if k_nodes <= 64 and ln_span > 25.0:
        dec_cur = _solve_component_currents_decimal(k_nodes, u_list, v_list, w_list, g_node, rhs_red, ln_span=ln_span)
        if dec_cur is not None:
            return dec_cur

    red_idx = [i if i < g_node else (i - 1 if i > g_node else -1) for i in range(k_nodes)]
    non_ground = [i for i in range(k_nodes) if i != g_node]
    non_ground_arr = np.asarray(non_ground, dtype=np.int64)
    u_arr = np.asarray(u_list, dtype=np.int64)
    v_arr = np.asarray(v_list, dtype=np.int64)

    # Exact overflow/underflow-proof log-degree per node: ln_d[u] = logsumexp_{v~u}(ln_w_uv).
    max_ln = np.full(k_nodes, -math.inf, dtype=np.float64)
    np.maximum.at(max_ln, u_arr, ln_w)
    np.maximum.at(max_ln, v_arr, ln_w)
    sum_exp = np.zeros(k_nodes, dtype=np.float64)
    np.add.at(sum_exp, u_arr, np.exp(ln_w - max_ln[u_arr]))
    np.add.at(sum_exp, v_arr, np.exp(ln_w - max_ln[v_arr]))
    ln_d = max_ln + np.log(sum_exp)

    red_idx_arr = np.asarray(red_idx, dtype=np.int64)
    ru_arr = red_idx_arr[u_arr]
    rv_arr = red_idx_arr[v_arr]
    off_mask = (ru_arr >= 0) & (rv_arr >= 0)
    ru_off = ru_arr[off_mask]
    rv_off = rv_arr[off_mask]
    m_off = -np.exp(ln_w[off_mask] - 0.5 * (ln_d[u_arr[off_mask]] + ln_d[v_arr[off_mask]]))

    m_red = k_nodes - 1
    diag_idx = np.arange(m_red, dtype=np.int64)
    rows_m = np.concatenate((ru_off, rv_off, diag_idx))
    cols_m = np.concatenate((rv_off, ru_off, diag_idx))
    vals_m = np.concatenate((m_off, m_off, np.ones(m_red, dtype=np.float64)))
    mat_eq = csc_matrix((vals_m, (rows_m, cols_m)), shape=(m_red, m_red), dtype=np.float64)

    lu_fac = None
    mat_dense: np.ndarray | None = None
    try:
        lu_fac = splu(mat_eq)
    except RuntimeError:
        mat_dense = mat_eq.toarray()

    def _solve_m(b_mat: np.ndarray) -> np.ndarray:
        if lu_fac is not None:
            return np.asarray(lu_fac.solve(b_mat), dtype=np.float64)
        assert mat_dense is not None
        return np.asarray(np.linalg.lstsq(mat_dense, b_mat, rcond=None)[0], dtype=np.float64)

    u_is_g = u_arr == g_node
    v_is_g = v_arr == g_node
    base_a = ln_w - 0.5 * ln_d[u_arr]
    base_b = ln_w - 0.5 * ln_d[v_arr]

    def _currents_from_y(y_red_col: np.ndarray, shift: float) -> np.ndarray:
        y_full = np.zeros(k_nodes, dtype=np.float64)
        y_full[non_ground_arr] = y_red_col
        a_e = base_a + shift
        b_e = base_b + shift
        a_eff = np.where(u_is_g, b_e, a_e)
        b_eff = np.where(v_is_g, a_e, b_e)
        m_e = np.maximum(a_eff, b_eff)
        yu = y_full[u_arr]
        yv = y_full[v_arr]
        diff = np.where(u_is_g, 0.0, np.exp(a_e - m_e) * yu) - np.where(v_is_g, 0.0, np.exp(b_e - m_e) * yv)
        if bool(np.all(np.abs(m_e) <= 300.0)):
            return np.where(diff == 0.0, 0.0, np.exp(m_e) * diff)
        q_exp = np.exp(0.25 * m_e)
        return np.where(diff == 0.0, 0.0, (((diff * q_exp) * q_exp) * q_exp) * q_exp)

    ln_d_red = ln_d[non_ground_arr]
    direct_cols: list[int] = []
    direct_shifts: list[float] = []
    split_cols: list[int] = []

    for c in range(n_cols):
        col_r = rhs_red[:, c]
        nz = np.flatnonzero(col_r != 0.0)
        if nz.size == 0:
            continue
        if nz.size > 1:
            half_ln_d_nz = 0.5 * ln_d_red[nz]
            if float(np.max(half_ln_d_nz) - np.min(half_ln_d_nz)) > 100.0:
                split_cols.append(c)
                continue
        log_mag = np.log(np.abs(col_r[nz])) - 0.5 * ln_d_red[nz]
        direct_cols.append(c)
        direct_shifts.append(float(np.max(log_mag)))

    cur_out = np.zeros((n_edges, n_cols), dtype=np.float64)

    if direct_cols:
        b_direct = np.zeros((m_red, len(direct_cols)), dtype=np.float64)
        for j, (c, sc) in enumerate(zip(direct_cols, direct_shifts, strict=True)):
            col_r = rhs_red[:, c]
            nz = np.flatnonzero(col_r != 0.0)
            b_direct[nz, j] = np.sign(col_r[nz]) * np.exp(np.log(np.abs(col_r[nz])) - 0.5 * ln_d_red[nz] - sc)
        y_direct = _solve_m(b_direct)
        for j, (c, sc) in enumerate(zip(direct_cols, direct_shifts, strict=True)):
            cur_out[:, c] = _currents_from_y(y_direct[:, j], sc)

    if split_cols:
        uniq_rows = sorted({int(r) for c in split_cols for r in np.flatnonzero(rhs_red[:, c] != 0.0).tolist()})
        b_unit = np.zeros((m_red, len(uniq_rows)), dtype=np.float64)
        for j, r in enumerate(uniq_rows):
            b_unit[r, j] = 1.0
        y_unit = _solve_m(b_unit)
        row_cur: dict[int, np.ndarray] = {}
        for j, r in enumerate(uniq_rows):
            row_cur[r] = _currents_from_y(y_unit[:, j], -0.5 * float(ln_d_red[r]))
        for c in split_cols:
            col_r = rhs_red[:, c]
            acc = np.zeros(n_edges, dtype=np.float64)
            for r in np.flatnonzero(col_r != 0.0).tolist():
                acc += float(col_r[r]) * row_cur[int(r)]
            cur_out[:, c] = acc

    # A-posteriori KCL accuracy check (cheap NumPy residual): escalate to sparse RCM
    # Decimal SPD solver whenever float64 loses precision due to hidden smooth-valley
    # ill-conditioning (k_nodes <= 512, or <= 1024 on sparse graphs with n_edges <= 15*k_nodes).
    if n_cols > 0 and (k_nodes <= 512 or (k_nodes <= 1024 and n_edges <= 15 * k_nodes)):
        max_rhs = float(np.max(np.abs(rhs_red)))
        if math.isfinite(max_rhs) and max_rhs > 0.0:
            net_out = np.zeros((k_nodes, n_cols), dtype=np.float64)
            np.add.at(net_out, u_arr, cur_out)
            np.add.at(net_out, v_arr, -cur_out)
            kcl_err = float(np.max(np.abs(net_out[non_ground_arr, :] - rhs_red)))
            if not math.isfinite(kcl_err) or kcl_err > 1e-7 * max_rhs:
                dec_cur = _solve_component_currents_decimal(
                    k_nodes, u_list, v_list, w_list, g_node, rhs_red, ln_span=ln_span
                )
                if dec_cur is not None:
                    return dec_cur

    return cur_out


def _solve_direct_component_currents(
    n_nodes: int,
    edges_u: list[int],
    edges_v: list[int],
    edges_w: list[float],
    edge_indices: list[int],
    rhs_matrix: np.ndarray,
    out: np.ndarray,
) -> None:
    """Solve Kirchhoff currents directly via log-space equilibrated sparse LU per connected component."""
    g_loc = nx.Graph()
    g_loc.add_nodes_from(range(n_nodes))
    for lu, lv, w in zip(edges_u, edges_v, edges_w, strict=True):
        if lu != lv and math.isfinite(w) and w > 0.0:
            g_loc.add_edge(lu, lv)
    for comp in nx.connected_components(g_loc):
        c_nodes = sorted(int(u) for u in comp)
        k_c = len(c_nodes)
        if k_c < 2:
            continue
        c_local = {u: i for i, u in enumerate(c_nodes)}
        c_edge_indices: list[int] = []
        c_u: list[int] = []
        c_v: list[int] = []
        c_w: list[float] = []
        for e_idx, lu, lv, w in zip(edge_indices, edges_u, edges_v, edges_w, strict=True):
            if lu != lv and lu in c_local and lv in c_local and math.isfinite(w) and w > 0.0:
                c_edge_indices.append(e_idx)
                c_u.append(c_local[lu])
                c_v.append(c_local[lv])
                c_w.append(w)
        if not c_w:
            continue
        sub_rhs = rhs_matrix[c_nodes, :]
        active_cols = np.flatnonzero(np.max(np.abs(sub_rhs), axis=0) > 0.0)
        if active_cols.size == 0:
            continue
        w_scale_c = max(c_w)
        if not math.isfinite(w_scale_c) or w_scale_c <= 0.0:
            continue
        # Ground a canonical node incident to the maximum-conductance edge so stiff
        # components stay at O(1) potential and avoid floating-point offset cancellation.
        g_node = 0
        for lu, lv, w in zip(c_u, c_v, c_w, strict=True):
            if w == w_scale_c:
                g_node = min(lu, lv)
                break
        non_ground = [i for i in range(k_c) if i != g_node]
        rhs_active = sub_rhs[non_ground, :][:, active_cols]
        cur_c = _solve_log_equilibrated_currents(k_c, c_u, c_v, c_w, g_node, rhs_active)
        out[np.ix_(c_edge_indices, active_cols)] = cur_c


def _solve_signed_edge_currents(
    n_nodes: int,
    edges_u: list[int],
    edges_v: list[int],
    edges_w: list[float],
    rhs_matrix: np.ndarray,
    *,
    _depth: int = 0,
) -> np.ndarray:
    """Solve exact signed edge currents (u -> v) for balanced node-injection columns.

    Uses exact global-scale recursive stiff-supernode contraction whenever
    ``min(w) <= 1e-12 * max(w)``: contracts ONLY globally stiff connected components into
    supernodes, recursively solves the quotient graph over ALL remaining inter-supernode
    edges at the quotient's own conductance scale, and injects exact boundary currents
    into each stiff component to solve internal currents without KCL/KVL violation.
    """
    n_edges = len(edges_w)
    n_scen = int(rhs_matrix.shape[1]) if rhs_matrix.ndim == 2 else 0
    out = np.zeros((n_edges, n_scen), dtype=np.float64)
    if n_nodes < 2 or n_edges == 0 or n_scen == 0:
        return out

    pos_indices = [
        i for i in range(n_edges) if edges_u[i] != edges_v[i] and math.isfinite(edges_w[i]) and edges_w[i] > 0.0
    ]
    if not pos_indices:
        return out

    pos_w = [edges_w[i] for i in pos_indices]
    w_max = max(pos_w)
    w_min = min(pos_w)

    if (math.log(w_max) - math.log(w_min)) < 12.0 * math.log(10.0) or _depth >= 64:
        _solve_direct_component_currents(
            n_nodes,
            [edges_u[i] for i in pos_indices],
            [edges_v[i] for i in pos_indices],
            pos_w,
            pos_indices,
            rhs_matrix,
            out,
        )
        return out

    w_stiff_min, w_weak_max, _ = _select_stiff_threshold(pos_w)
    if w_weak_max <= 0.0:
        _solve_direct_component_currents(
            n_nodes,
            [edges_u[i] for i in pos_indices],
            [edges_v[i] for i in pos_indices],
            pos_w,
            pos_indices,
            rhs_matrix,
            out,
        )
        return out
    stiff_mask = np.zeros(n_edges, dtype=bool)
    for i in pos_indices:
        if edges_w[i] >= w_stiff_min:
            stiff_mask[i] = True

    strong_g = nx.Graph()
    strong_g.add_nodes_from(range(n_nodes))
    stiff_indices = [int(idx) for idx in np.flatnonzero(stiff_mask)]
    for i_e in stiff_indices:
        strong_g.add_edge(edges_u[i_e], edges_v[i_e])

    comp_nodes: list[list[int]] = []
    comp_of = np.full(n_nodes, -1, dtype=np.int64)
    for cid, scomp in enumerate(nx.connected_components(strong_g)):
        sc_sorted = sorted(int(u) for u in scomp)
        comp_nodes.append(sc_sorted)
        for u in sc_sorted:
            comp_of[u] = cid
    n_comps = len(comp_nodes)

    if n_comps == 1:
        # Stiff edges already span all nodes: drop weak edges iff separated by >= 1e12
        # (recursing in case inner stiff tiers also carry a >= 1e8 scale gap), otherwise
        # solve directly on all edges via symmetric diagonal equilibration.
        if (math.log(w_stiff_min) - math.log(w_weak_max)) >= 12.0 * math.log(10.0) and len(stiff_indices) < len(
            pos_indices
        ):
            sub_cur = _solve_signed_edge_currents(
                n_nodes,
                [edges_u[i] for i in stiff_indices],
                [edges_v[i] for i in stiff_indices],
                [edges_w[i] for i in stiff_indices],
                rhs_matrix,
                _depth=_depth + 1,
            )
            out[stiff_indices, :] = sub_cur
            return out
        _solve_direct_component_currents(
            n_nodes,
            [edges_u[i] for i in pos_indices],
            [edges_v[i] for i in pos_indices],
            pos_w,
            pos_indices,
            rhs_matrix,
            out,
        )
        return out

    weak_groups: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    w_inter_max = 0.0
    for e_idx in pos_indices:
        if stiff_mask[e_idx]:
            continue
        w = edges_w[e_idx]
        ca = int(comp_of[edges_u[e_idx]])
        cb = int(comp_of[edges_v[e_idx]])
        if ca == cb:
            continue
        if ca < cb:
            pkey = (ca, cb)
            sign_orient = 1
        else:
            pkey = (cb, ca)
            sign_orient = -1
        weak_groups.setdefault(pkey, []).append((e_idx, sign_orient, w))
        if w > w_inter_max:
            w_inter_max = w

    if weak_groups and w_inter_max > 0.0:
        q_u: list[int] = []
        q_v: list[int] = []
        q_w: list[float] = []
        q_keys = sorted(weak_groups.keys())
        for ca, cb in q_keys:
            grp = weak_groups[(ca, cb)]
            agg_w = sum(w for _, _, w in grp)
            if not math.isfinite(agg_w):
                pair_max = max(w for _, _, w in grp)
                agg_w = min(float(np.finfo(np.float64).max), pair_max)
            q_u.append(ca)
            q_v.append(cb)
            q_w.append(float(agg_w))

        q_rhs = np.zeros((n_comps, n_scen), dtype=np.float64)
        for cid, sc_nodes in enumerate(comp_nodes):
            q_rhs[cid, :] = np.sum(rhs_matrix[sc_nodes, :], axis=0)
        q_active = np.flatnonzero(np.max(np.abs(q_rhs), axis=0) > 0.0)
        if q_active.size > 0 and q_w:
            q_cur = _solve_signed_edge_currents(
                n_comps,
                q_u,
                q_v,
                q_w,
                q_rhs[:, q_active],
                _depth=_depth + 1,
            )
            for qe_idx, pkey in enumerate(q_keys):
                grp = weak_groups[pkey]
                pair_w_max = max(w for _, _, w in grp)
                rel_ws = [w / pair_w_max for _, _, w in grp]
                rel_sum = sum(rel_ws)
                if rel_sum <= 0.0:
                    continue
                for (orig_e, sign_orient, _), rw in zip(grp, rel_ws, strict=True):
                    frac = rw / rel_sum
                    out[orig_e, q_active] = (float(sign_orient) * frac) * q_cur[qe_idx, :]

    comp_rhs = rhs_matrix.copy()
    for grp in weak_groups.values():
        for orig_e, _, _ in grp:
            cur_e = out[orig_e, :]
            if np.any(cur_e != 0.0):
                comp_rhs[edges_u[orig_e], :] -= cur_e
                comp_rhs[edges_v[orig_e], :] += cur_e

    for cid, sc_nodes in enumerate(comp_nodes):
        k_sc = len(sc_nodes)
        if k_sc < 2:
            continue
        sc_rhs = comp_rhs[sc_nodes, :]
        sc_active = np.flatnonzero(np.max(np.abs(sc_rhs), axis=0) > 0.0)
        if sc_active.size == 0:
            continue
        sc_local = {u: i for i, u in enumerate(sc_nodes)}
        sc_edge_indices: list[int] = []
        sc_u: list[int] = []
        sc_v: list[int] = []
        sc_w: list[float] = []
        for i_e in stiff_indices:
            lu = edges_u[i_e]
            lv = edges_v[i_e]
            if comp_of[lu] == cid and comp_of[lv] == cid:
                sc_edge_indices.append(i_e)
                sc_u.append(sc_local[lu])
                sc_v.append(sc_local[lv])
                sc_w.append(edges_w[i_e])
        if not sc_w:
            continue
        sc_cur = _solve_signed_edge_currents(
            k_sc,
            sc_u,
            sc_v,
            sc_w,
            sc_rhs[:, sc_active],
            _depth=_depth + 1,
        )
        out[np.ix_(sc_edge_indices, sc_active)] = sc_cur

    return out


def _compute_subset_current_flow_betweenness(
    sub_g: nx.Graph,
    sources: Sequence[int],
    targets: Sequence[int],
    *,
    residue_keys: Sequence[str] | None = None,
) -> dict[int, float]:
    """Compute exact non-negative subset current-flow betweenness on a connected component.

    Solves the reduced weighted graph Laplacian via sparse LU for all unique
    nodes in ``sources | targets`` and averages per-node through-current over all
    ordered ``(s, t)`` pairs with ``s != t``. Guarantees strictly non-negative
    scores (``>= 0.0``; ``[0.0, 1.0]`` on intermediate nodes and ``0.0`` on
    dead-end pendants), avoiding NetworkX's unconditional ``+ 1 / (2 - N)``
    all-pairs shift that makes connected nodes negative.
    """
    nodes = sorted(
        (int(u) for u in sub_g.nodes()),
        key=(lambda u: str(residue_keys[u])) if residue_keys is not None else (lambda u: u),
    )
    m = len(nodes)
    if m < 3:
        return {u: 0.0 for u in nodes}

    idx_map = {u: i for i, u in enumerate(nodes)}
    src_idx = [idx_map[int(s)] for s in sources if int(s) in idx_map]
    tgt_idx = [idx_map[int(t)] for t in targets if int(t) in idx_map]
    pairs = [(s, t) for s in src_idx for t in tgt_idx if s != t]
    if not pairs:
        return {u: 0.0 for u in nodes}

    # Filter strictly positive finite-conductance edges BEFORE decomposing connected
    # components so disconnected / zero-conductance cuts never trigger inconsistent lstsq.
    pos_g = nx.Graph()
    pos_g.add_nodes_from(range(m))
    for u, v, data in sub_g.edges(data=True):
        iu = idx_map[int(u)]
        iv = idx_map[int(v)]
        if iu == iv:
            continue
        w = float(data.get("conductance", 1.0))
        if not math.isfinite(w) or w <= 0.0:
            continue
        pos_g.add_edge(iu, iv, conductance=w)

    if pos_g.number_of_edges() == 0:
        return {u: 0.0 for u in nodes}

    comp_nodes_list: list[list[int]] = []
    comp_id = np.full(m, -1, dtype=np.int64)
    for cid, comp in enumerate(nx.connected_components(pos_g)):
        c_sorted = sorted(int(i) for i in comp)
        comp_nodes_list.append(c_sorted)
        for node_i in c_sorted:
            comp_id[node_i] = cid

    pairs_by_comp: dict[int, dict[tuple[int, int], int]] = {}
    for s, t in pairs:
        cs = int(comp_id[s])
        if cs >= 0 and cs == int(comp_id[t]):
            key = (s, t) if s < t else (t, s)
            comp_dict = pairs_by_comp.setdefault(cs, {})
            comp_dict[key] = comp_dict.get(key, 0) + 1

    if not pairs_by_comp:
        return {u: 0.0 for u in nodes}

    pending: list[tuple[nx.Graph, list[int], dict[tuple[int, int], int]]] = [
        (pos_g.subgraph(comp_nodes_list[cid]), comp_nodes_list[cid], c_pair_mults)
        for cid, c_pair_mults in pairs_by_comp.items()
    ]
    cfb = np.zeros(m, dtype=np.float64)
    while pending:
        comp_g, c_nodes, c_pair_mults = pending.pop()
        k_c = len(c_nodes)
        if k_c < 2 or not c_pair_mults or comp_g.number_of_edges() == 0:
            continue

        # Exact biconnected-component (block-cut tree) decomposition:
        # - Off-path blocks and dead-end pendants are never solved (exact 0.0 current by KCL).
        # - Bridge blocks (|B| == 2) contribute exact 0.5 to each endpoint analytically.
        # - Multi-edge blocks (|B| >= 3) are scale-normalized in their own w_scale and factored once.
        local_map = {node_i: li for li, node_i in enumerate(c_nodes)}
        blocks: list[list[int]] = [sorted(int(u) for u in bcomp) for bcomp in nx.biconnected_components(comp_g)]
        n_blocks = len(blocks)
        if n_blocks == 0:
            continue

        n_tree = k_c + n_blocks
        tree_adj: list[list[int]] = [[] for _ in range(n_tree)]
        for b_idx, b_nodes in enumerate(blocks):
            b_tree_id = k_c + b_idx
            for g_u in b_nodes:
                lu = local_map[g_u]
                tree_adj[lu].append(b_tree_id)
                tree_adj[b_tree_id].append(lu)

        parent = [-1] * n_tree
        depth = [-1] * n_tree
        depth[0] = 0
        bfs_q: deque[int] = deque([0])
        while bfs_q:
            cur = bfs_q.popleft()
            next_d = depth[cur] + 1
            for nxt in tree_adj[cur]:
                if depth[nxt] == -1:
                    depth[nxt] = next_d
                    parent[nxt] = cur
                    bfs_q.append(nxt)

        block_pair_mults: dict[int, dict[tuple[int, int], int]] = {}
        for (gs, gt), mult in c_pair_mults.items():
            ls = local_map[gs]
            lt = local_map[gt]
            if ls == lt or depth[ls] < 0 or depth[lt] < 0:
                continue
            path_s: list[int] = []
            path_t: list[int] = []
            u_cur, v_cur = ls, lt
            while depth[u_cur] > depth[v_cur]:
                path_s.append(u_cur)
                u_cur = parent[u_cur]
            while depth[v_cur] > depth[u_cur]:
                path_t.append(v_cur)
                v_cur = parent[v_cur]
            while u_cur != v_cur:
                path_s.append(u_cur)
                path_t.append(v_cur)
                u_cur = parent[u_cur]
                v_cur = parent[v_cur]
            full_path = path_s + [u_cur] + list(reversed(path_t))
            for step in range(1, len(full_path), 2):
                b_idx = full_path[step] - k_c
                ga = c_nodes[full_path[step - 1]]
                gb = c_nodes[full_path[step + 1]]
                if len(blocks[b_idx]) == 2:
                    cfb[ga] += 0.5 * float(mult)
                    cfb[gb] += 0.5 * float(mult)
                else:
                    bkey = (ga, gb) if ga < gb else (gb, ga)
                    bdict = block_pair_mults.setdefault(b_idx, {})
                    bdict[bkey] = bdict.get(bkey, 0) + mult

        for b_idx, b_pair_mults in block_pair_mults.items():
            b_nodes = blocks[b_idx]
            k_b = len(b_nodes)
            b_sub_g = comp_g.subgraph(b_nodes)
            b_local = {node_i: li for li, node_i in enumerate(b_nodes)}

            raw_edges: list[tuple[int, int, float]] = []
            for u_g, v_g, data in b_sub_g.edges(data=True):
                lu = b_local[int(u_g)]
                lv = b_local[int(v_g)]
                if lu == lv:
                    continue
                w = float(data["conductance"])
                if not math.isfinite(w) or w <= 0.0:
                    continue
                if lu > lv:
                    lu, lv = lv, lu
                raw_edges.append((lu, lv, w))

            if not raw_edges:
                continue
            raw_edges.sort(key=lambda e: (e[0], e[1]))
            raw_u = [e[0] for e in raw_edges]
            raw_v = [e[1] for e in raw_edges]
            raw_w = [e[2] for e in raw_edges]

            w_scale = max(raw_w)
            w_min = min(raw_w)
            if not math.isfinite(w_scale) or w_scale <= 0.0:
                continue

            # Exact global-scale recursive stiff-supernode contraction:
            # - Contract ONLY when min(w) <= 1e-12 * max(w) AND a genuine >= 1e8 adjacent
            #   conductance gap exists (w_weak_max > 0).
            # - Smoothly graded multi-scale blocks (max_gap < 1e8) skip contraction completely
            #   and solve directly via symmetric diagonal equilibration (D^{-1/2} L_red D^{-1/2}).
            solve_u = raw_u
            solve_v = raw_v
            solve_w = raw_w
            if (math.log(w_scale) - math.log(w_min)) >= 12.0 * math.log(10.0):
                w_stiff_min, w_weak_max, _ = _select_stiff_threshold(raw_w)
                if w_weak_max > 0.0:
                    stiff_mask = [w >= w_stiff_min for w in raw_w]
                    stiff_g = nx.Graph()
                    stiff_g.add_nodes_from(range(k_b))
                    for lu, lv, is_stiff in zip(raw_u, raw_v, stiff_mask, strict=True):
                        if is_stiff:
                            stiff_g.add_edge(lu, lv)
                    stiff_comps = [sorted(int(i) for i in comp) for comp in nx.connected_components(stiff_g)]
                    if len(stiff_comps) == 1:
                        if (math.log(w_stiff_min) - math.log(w_weak_max)) >= 12.0 * math.log(10.0) and sum(
                            stiff_mask
                        ) < len(raw_w):
                            stiff_sub = nx.Graph()
                            stiff_sub.add_nodes_from(b_nodes)
                            for lu, lv, w, keep in zip(raw_u, raw_v, raw_w, stiff_mask, strict=True):
                                if keep:
                                    stiff_sub.add_edge(b_nodes[lu], b_nodes[lv], conductance=w)
                            pending.append((stiff_sub, b_nodes, b_pair_mults))
                            continue
                    else:
                        comp_of = np.full(k_b, -1, dtype=np.int64)
                        for cid, sc_local_nodes in enumerate(stiff_comps):
                            for li in sc_local_nodes:
                                comp_of[li] = cid
                        same_comp_pairs: dict[int, dict[tuple[int, int], int]] = {}
                        cross_comp_pairs: dict[tuple[int, int], int] = {}
                        can_isolate_same = (math.log(w_stiff_min) - math.log(w_weak_max)) >= 10.0 * math.log(10.0)
                        for (ga, gb), mult in b_pair_mults.items():
                            ca = int(comp_of[b_local[ga]])
                            cb = int(comp_of[b_local[gb]])
                            if can_isolate_same and ca == cb:
                                sdict = same_comp_pairs.setdefault(ca, {})
                                sdict[(ga, gb)] = sdict.get((ga, gb), 0) + mult
                            else:
                                cross_comp_pairs[(ga, gb)] = cross_comp_pairs.get((ga, gb), 0) + mult
                        for cid, sc_pair_mults in same_comp_pairs.items():
                            sc_local_nodes = stiff_comps[cid]
                            if len(sc_local_nodes) == 2:
                                for (ga, gb), mult in sc_pair_mults.items():
                                    cfb[ga] += 0.5 * float(mult)
                                    cfb[gb] += 0.5 * float(mult)
                            elif len(sc_local_nodes) >= 3:
                                sc_global_nodes = [b_nodes[li] for li in sc_local_nodes]
                                stiff_sub = nx.Graph()
                                stiff_sub.add_nodes_from(sc_global_nodes)
                                for lu, lv, w, is_stiff in zip(raw_u, raw_v, raw_w, stiff_mask, strict=True):
                                    if is_stiff and int(comp_of[lu]) == cid and int(comp_of[lv]) == cid:
                                        stiff_sub.add_edge(b_nodes[lu], b_nodes[lv], conductance=w)
                                pending.append((stiff_sub, sc_global_nodes, sc_pair_mults))
                        if cross_comp_pairs:
                            cross_local_items = [
                                (b_local[ga], b_local[gb], mult) for (ga, gb), mult in cross_comp_pairs.items()
                            ]
                            uniq_cross = sorted(
                                {la for la, _, _ in cross_local_items} | {lb for _, lb, _ in cross_local_items}
                            )
                            root_t = uniq_cross[0]
                            other_t = uniq_cross[1:]
                            cur_by_node: dict[int, np.ndarray] = {root_t: np.zeros(len(raw_w), dtype=np.float64)}
                            if other_t:
                                rhs_cross = np.zeros((k_b, len(other_t)), dtype=np.float64)
                                for col_i, k_t in enumerate(other_t):
                                    rhs_cross[k_t, col_i] = 1.0
                                    rhs_cross[root_t, col_i] = -1.0
                                cur_basis = _solve_signed_edge_currents(k_b, raw_u, raw_v, raw_w, rhs_cross)
                                for col_i, k_t in enumerate(other_t):
                                    cur_by_node[k_t] = cur_basis[:, col_i]
                            u_arr_c = np.asarray(raw_u, dtype=np.int64)
                            v_arr_c = np.asarray(raw_v, dtype=np.int64)
                            b_cfb_cross = np.zeros(k_b, dtype=np.float64)
                            for la, lb, mult in cross_local_items:
                                edge_cur = cur_by_node[la] - cur_by_node[lb]
                                half_cur = 0.5 * np.abs(edge_cur)
                                pair_flow = np.zeros(k_b, dtype=np.float64)
                                np.add.at(pair_flow, u_arr_c, half_cur)
                                np.add.at(pair_flow, v_arr_c, half_cur)
                                pair_flow = np.clip(
                                    np.nan_to_num(pair_flow, nan=0.0, posinf=1.0, neginf=0.0),
                                    0.0,
                                    1.0,
                                )
                                pair_flow[la] = min(float(pair_flow[la]), 0.5)
                                pair_flow[lb] = min(float(pair_flow[lb]), 0.5)
                                b_cfb_cross += float(mult) * pair_flow
                            for li, node_i in enumerate(b_nodes):
                                cfb[node_i] += float(b_cfb_cross[li])
                        continue

            solve_w_scale = max(solve_w)
            g_node = 0
            for lu, lv, w in zip(solve_u, solve_v, solve_w, strict=True):
                if w == solve_w_scale:
                    g_node = min(lu, lv)
                    break
            red_idx = [i if i < g_node else (i - 1 if i > g_node else -1) for i in range(k_b)]
            local_pair_items = [(b_local[ga], b_local[gb], mult) for (ga, gb), mult in b_pair_mults.items()]
            uniq_ends = sorted({la for la, _, _ in local_pair_items} | {lb for _, lb, _ in local_pair_items})
            nonzero_ends = [k for k in uniq_ends if k != g_node]
            cur_by_node_direct: dict[int, np.ndarray] = {g_node: np.zeros(len(solve_w), dtype=np.float64)}

            if nonzero_ends:
                rhs = np.zeros((k_b - 1, len(nonzero_ends)), dtype=np.float64)
                for col_i, k in enumerate(nonzero_ends):
                    rhs[red_idx[k], col_i] = 1.0
                cur_basis_direct = _solve_log_equilibrated_currents(k_b, solve_u, solve_v, solve_w, g_node, rhs)
                for col_i, k in enumerate(nonzero_ends):
                    cur_by_node_direct[k] = cur_basis_direct[:, col_i]

            u_arr = np.asarray(solve_u, dtype=np.int64)
            v_arr = np.asarray(solve_v, dtype=np.int64)
            b_cfb = np.zeros(k_b, dtype=np.float64)
            for la, lb, mult in local_pair_items:
                edge_cur = cur_by_node_direct[la] - cur_by_node_direct[lb]
                half_cur = 0.5 * np.abs(edge_cur)
                pair_flow = np.zeros(k_b, dtype=np.float64)
                np.add.at(pair_flow, u_arr, half_cur)
                np.add.at(pair_flow, v_arr, half_cur)
                pair_flow = np.clip(
                    np.nan_to_num(pair_flow, nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                )
                pair_flow[la] = min(float(pair_flow[la]), 0.5)
                pair_flow[lb] = min(float(pair_flow[lb]), 0.5)
                b_cfb += float(mult) * pair_flow
            for li, node_i in enumerate(b_nodes):
                cfb[node_i] += float(b_cfb[li])

    cfb /= float(len(pairs))
    return {nodes[i]: (float(max(0.0, cfb[i])) if math.isfinite(float(cfb[i])) else 0.0) for i in range(m)}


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
    if s.shape[0] < 3 or bool(np.all(r == r[0])):
        return 0.0

    v_scale = float(np.max(np.abs(s))) if s.size > 0 else 0.0
    if not math.isfinite(v_scale) or v_scale == 0.0:
        return 0.0
    s_work = s if (1e-100 <= v_scale <= 1e100) else (s / v_scale)

    s_scale = float(np.max(np.abs(s_work))) if s_work.size > 0 else 0.0
    if not math.isfinite(s_scale) or s_scale == 0.0:
        return 0.0
    d_unique, s_hat_unique = _fit_monotone_decay(d, s_work)
    s_hat = np.interp(d, d_unique, s_hat_unique)
    residual = s_work - s_hat
    tol = 1e-12 * s_scale
    residual[np.abs(residual) <= tol] = 0.0
    if float(np.max(residual) - np.min(residual)) <= tol:
        return 0.0
    rho = float(spearmanr(residual, r).statistic)
    return float(np.clip(rho, -1.0, 1.0)) if math.isfinite(rho) else 0.0


def _relative_asymmetry(mat: np.ndarray) -> float:
    """Compute scale-safe off-diagonal relative Frobenius asymmetry ``||C_off - C_off^T||_F / ||C_off||_F``."""
    if mat.size == 0:
        return 0.0
    m = mat.copy()
    np.fill_diagonal(m, 0.0)
    scale = float(np.max(np.abs(m)))
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    m_scaled = m / scale
    norm_c = float(np.linalg.norm(m_scaled, ord="fro"))
    if norm_c <= 0.0:
        return 0.0
    diff_norm = float(np.linalg.norm(m_scaled - m_scaled.T, ord="fro"))
    val = diff_norm / norm_c
    return float(val) if math.isfinite(val) else 0.0


def _safe_rel_frobenius_error(ref: np.ndarray, cand: np.ndarray) -> float:
    """Compute ``||ref - cand|| / ||ref||`` without float64 squaring overflow or underflow."""
    if ref.size == 0:
        return 0.0
    s_ref = float(np.max(np.abs(ref)))
    s_cand = float(np.max(np.abs(cand)))
    if not (math.isfinite(s_ref) and math.isfinite(s_cand)):
        return 1.0
    if s_ref <= 0.0:
        return 0.0 if s_cand <= 0.0 else 1.0
    ord_arg = "fro" if ref.ndim == 2 else None
    n_ref_unit = float(np.linalg.norm(ref / s_ref, ord=ord_arg))
    if n_ref_unit <= 0.0:
        return 0.0 if s_cand <= 0.0 else 1.0
    s_max = max(s_ref, s_cand)
    diff_unit = float(np.linalg.norm((ref / s_max) - (cand / s_max), ord=ord_arg))
    val = (s_max / s_ref) * (diff_unit / n_ref_unit)
    if not math.isfinite(val):
        return float(np.finfo(np.float64).max)
    return float(val)


def _parse_residue_key(key: str) -> tuple[str, int] | None:
    """Parse canonical residue key '<chain>:<seq_id><ins_code>' into (chain, seq_int)."""
    if ":" not in key:
        return None
    chain, rest = key.split(":", 1)
    m = re.match(r"^\s*(-?\d+)", rest)
    if not m:
        return None
    return (chain.strip(), int(m.group(1)))


def _validate_seq_ids_array(seq_ids: Sequence[int], n: int) -> np.ndarray:
    """Strictly validate ``seq_ids`` as a length-``n`` sequence of non-bool integers."""
    if _contains_bool_recursive(seq_ids):
        raise ValueError("seq_ids must contain integer sequence IDs (not bool).")
    raw = np.asarray(seq_ids)
    if np.iscomplexobj(raw) or raw.dtype == np.bool_:
        raise ValueError("seq_ids must contain integer sequence IDs (not bool/complex).")
    flat = raw.reshape(-1)
    if flat.size != n:
        raise ValueError(f"seq_ids length {flat.size} != N={n}.")
    if raw.dtype == object or not np.issubdtype(raw.dtype, np.integer):
        parsed: list[int] = []
        for item in flat.tolist():
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"seq_ids must contain strict integers, got {type(item).__name__} ({item!r}).")
            parsed.append(int(item))
        return np.asarray(parsed, dtype=np.int64)
    return flat.astype(np.int64)


def _compute_sequence_separation_matrix(
    n: int,
    *,
    residue_keys: Sequence[str] | None = None,
    seq_ids: Sequence[int] | None = None,
    cross_chain_sep: int = 10000,
) -> np.ndarray:
    """Compute true sequence separation |seq_i - seq_j| (cross-chain = cross_chain_sep)."""
    seq_arr_validated: np.ndarray | None = _validate_seq_ids_array(seq_ids, n) if seq_ids is not None else None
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
    if seq_arr_validated is not None:
        return np.abs(seq_arr_validated[:, None] - seq_arr_validated[None, :])
    idx_grid = np.arange(n, dtype=np.int64)
    return np.abs(idx_grid[:, None] - idx_grid[None, :])


def _fit_offdiag_additive_vec(mat: np.ndarray) -> np.ndarray:
    """Solve least-squares off-diagonal additive fit ``u_i + u_j ≈ mat_ij`` (``i != j``)."""
    m = mat.shape[0]
    z = mat.copy()
    np.fill_diagonal(z, 0.0)
    row_sum = np.sum(z, axis=1)
    grand_sum = float(np.sum(row_sum))
    return (row_sum - grand_sum / (2.0 * float(m - 1))) / float(m - 2)


def _project_offdiag_double_center(mat: np.ndarray) -> np.ndarray:
    """Orthogonally project symmetric zero-diagonal matrix onto zero row/column sums."""
    u_hat = _fit_offdiag_additive_vec(mat)
    c_cent = mat - u_hat[:, None] - u_hat[None, :]
    np.fill_diagonal(c_cent, 0.0)
    return c_cent


def _offdiag_additive_rank1_residual(c_cent_s: np.ndarray) -> float:
    """Closed-form O(N^2) residual against degenerate ``a_i + a_j ± u_i u_j`` and star limits.

    Given an already off-diagonal double-centered symmetric zero-diagonal matrix ``c_cent_s``
    (``N >= 5``), returns ``min ||X - alpha * P_0(u u^T)||_F`` (with ``||X||_F = 1``) over
    exact algebraic recovery of ``u`` and single-hub star limits. Any pure rank-1 outer
    product ``±u u^T`` (positive or signed, with or without zeroed diagonal), constant-offset
    rank-1 ``c + ±u u^T``, additive+rank-1 ``a_i + a_j ± u_i u_j``, or 1-hub star limit has
    residual ``<= 1e-6``, whereas genuine rank-``>= 2`` matrices (including positive lifted
    ``K >= 4`` block matrices with arbitrary constant Perron-Frobenius background) stay
    orders of magnitude above ``1e-6``.
    """
    n = c_cent_s.shape[0]
    norm_x = float(np.linalg.norm(c_cent_s, ord="fro"))
    if n < 5:
        return 1.0 if norm_x > 0.0 else 0.0
    if not math.isfinite(norm_x) or norm_x <= 0.0:
        return 0.0
    x_mat = c_cent_s / norm_x

    def _eval_u(u_vec: np.ndarray) -> float:
        u = np.asarray(u_vec, dtype=np.float64)
        if not np.all(np.isfinite(u)):
            return 1.0
        u_max = float(np.max(np.abs(u)))
        if not math.isfinite(u_max) or u_max <= 0.0:
            return 1.0
        u = u / u_max
        u = u - float(np.mean(u))
        un = float(np.linalg.norm(u))
        if not math.isfinite(un) or un <= 0.0:
            return 1.0
        u = u / un
        b_proj = _project_offdiag_double_center(np.outer(u, u))
        nb = float(np.linalg.norm(b_proj, ord="fro"))
        if not math.isfinite(nb) or nb <= 1e-15:
            return 1.0
        alpha = float(np.sum(x_mat * b_proj)) / (nb * nb)
        res = float(np.linalg.norm(x_mat - alpha * b_proj, ord="fro"))
        return res if math.isfinite(res) else 1.0

    best_res = 1.0

    # 1. Single-hub star limit: removing the dominant hub leaves a pure-additive (N-1)x(N-1) block.
    row_norms = np.linalg.norm(x_mat, axis=1)
    top_hubs = np.argsort(-row_norms)[: min(3, n)]
    for p_hub in top_hubs.tolist():
        idx = np.array([i for i in range(n) if i != p_hub], dtype=np.int64)
        sub_cent = _project_offdiag_double_center(x_mat[np.ix_(idx, idx)])
        sub_res = float(np.linalg.norm(sub_cent, ord="fro"))
        if math.isfinite(sub_res):
            best_res = min(best_res, sub_res)

    # 2. Exact closed-form recovery of u via column differences X_{kq} - X_{kp} = db + s(u_q - u_p) u_k.
    p = int(top_hubs[0])
    diff_mat = x_mat - x_mat[:, p : p + 1]
    diff_mat[p, :] = 0.0
    np.fill_diagonal(diff_mat, 0.0)
    col_mean = np.sum(diff_mat, axis=0) / float(n - 2)
    diff_cent = diff_mat - col_mean[None, :]
    diff_cent[p, :] = 0.0
    np.fill_diagonal(diff_cent, 0.0)
    var_scaled = np.sum(diff_cent * diff_cent, axis=0)
    var_scaled[p] = -1.0
    q = int(np.argmax(var_scaled))
    best_dn = math.sqrt(max(0.0, float(var_scaled[q])))

    if best_dn <= 1e-12:
        e_p = np.zeros(n, dtype=np.float64)
        e_p[p] = 1.0
        e_q = np.zeros(n, dtype=np.float64)
        e_q[q] = 1.0
        for cand_u in (e_p, e_p + e_q, e_p - e_q):
            best_res = min(best_res, _eval_u(cand_u))
        return best_res

    mask = np.ones(n, dtype=bool)
    mask[p] = False
    mask[q] = False
    other = np.flatnonzero(mask)
    w_raw = x_mat[other, q] - x_mat[other, p]
    delta_b = float(np.mean(w_raw))
    u_other = w_raw - delta_b
    scale_u = float(np.linalg.norm(u_other))
    if not math.isfinite(scale_u) or scale_u <= 1e-15:
        return best_res
    u_o = u_other / scale_u

    b0 = _fit_offdiag_additive_vec(x_mat[np.ix_(other, other)])
    b1 = _fit_offdiag_additive_vec(np.outer(u_o, u_o))
    y = x_mat[other, p] - b0

    g0 = float(np.mean(b1))
    g1 = float(np.dot(u_o, b1))
    b1_perp = b1 - g0 - g1 * u_o
    b1_perp_norm = float(np.linalg.norm(b1_perp))
    y_mean = float(np.mean(y))
    y_u = float(np.dot(u_o, y))

    s_candidates: list[float] = []
    if b1_perp_norm > 1e-10 * max(1.0, float(np.linalg.norm(b1))):
        s_lin = -float(np.dot(b1_perp, y)) / (b1_perp_norm * b1_perp_norm)
        if abs(s_lin) > 1e-15 and math.isfinite(s_lin):
            s_candidates.append(s_lin)

    # Numerically stable Citardauq quadratic formula from X[p, q] (avoids cancellation).
    qa = 2.0 * g0 + g1 * g1
    qb = 2.0 * y_mean + delta_b - float(x_mat[p, q]) + g1 * (2.0 * y_u + scale_u)
    qc = y_u * (y_u + scale_u)
    if abs(qa) > 1e-30:
        disc = qb * qb - 4.0 * qa * qc
        if disc >= -1e-12 * max(1.0, qb * qb, abs(4.0 * qa * qc)):
            sq = math.sqrt(max(0.0, disc))
            q_st = -0.5 * (qb + math.copysign(sq, qb if qb != 0.0 else 1.0))
            if abs(q_st) > 1e-30:
                for root in (q_st / qa, qc / q_st):
                    if abs(root) > 1e-15 and math.isfinite(root):
                        s_candidates.append(root)
    if abs(qb) > 1e-30:
        r_lin = -qc / qb
        if abs(r_lin) > 1e-15 and math.isfinite(r_lin):
            s_candidates.append(r_lin)

    for s_val in s_candidates:
        alpha = y_u + s_val * g1
        u_vec = np.zeros(n, dtype=np.float64)
        u_vec[other] = u_o
        u_vec[p] = alpha / s_val
        u_vec[q] = (alpha + scale_u) / s_val
        best_res = min(best_res, _eval_u(u_vec))

    return best_res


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
    exclude_indices: Sequence[int] = (),
    relay_hub_indices: Sequence[int] | None = None,
    coarsening_k_blocks: int | None = None,
    evaluate_axes_3_4: bool = True,
    compute_cfb: bool | None = None,
    sym_threshold: float = 1e-6,
    anti_proximity_max_abs_rho: float = 0.85,
    min_dist_detrend_A: float = 8.0,
    min_seq_sep: int = 10,
    min_long_range_A: float = 12.0,
    dist_match_tol_A: float = 2.0,
    contact_cutoff_A: float = 8.0,
    top_k_paths: int = 10,
) -> dict[str, Any]:
    """Run Axes 1–4 of the Mandatory N x N Connectivity Matrix Validation Suite (Protocol v3.5 §6.1B).

    - **Axis 1 (Reciprocity):** Raw ``eta_sym = ||C - C^T||_F / ||C||_F`` logged BEFORE
      symmetrizing ``C_tilde = 0.5 * (C + C^T)`` (threshold ``1e-6`` deterministic, ``0.05``
      noisy/QPU).
    - **Axis 2 (Non-Degeneracy / Anti-Rank-1):** Zero-diagonal singular-value participation
      ratio ``PR_sigma`` AND double-centered ``PR_sigma_centered`` (removing Perron-Frobenius
      constant offset for positive Galerkin/CTQW matrices while rejecting rank-1/constant
      degeneracies), ``n_nonfinite``, and ``iqr_offdiag``.
    - **Axis 3 (Distance-Detrended Long-Range Separation):** Monotone non-increasing
      isotonic fit ``C_hat(d)`` on ``d > 8 Å, |i-j| > 10``, residual ``C_perp = C_tilde - C_hat(d)``,
      distance-matched (``|d_ab - d_ax| <= 2 Å``) MWU p-value & Cliff's delta excluding
      ``exclude_indices`` (``secondary_mask``) with intra-subunit homo-oligomer pairing guard,
      plus anti-proximity ``|rho(C_ij, -d_ij)| < 0.85``.
    - **Axis 4 (Experimental Relay-Hub Coherence):** Skips ``O(N^3)`` CFB and returns
      ``passed=None`` (never rubber-stamping ``C=0`` as ``True``) when ``relay_hub_indices``
      are absent; fails zero matrices explicitly when hubs are supplied.
    - When ``evaluate_axes_3_4=False`` (``--mode fast`` or blind targets), runs only the
      ``< 5 ms`` Axes 1–2 unit invariants cleanly.
    """
    sym_threshold = _validate_finite_real(sym_threshold, "sym_threshold", min_value=0.0)
    anti_proximity_max_abs_rho = _validate_finite_real(
        anti_proximity_max_abs_rho,
        "anti_proximity_max_abs_rho",
        min_value=0.0,
        max_value=1.0,
        strict_low=True,
    )
    min_dist_detrend_A = _validate_finite_real(min_dist_detrend_A, "min_dist_detrend_A", min_value=0.0)
    min_seq_sep = _validate_strict_int(min_seq_sep, "min_seq_sep", min_value=0)
    min_long_range_A = _validate_finite_real(min_long_range_A, "min_long_range_A", min_value=0.0)
    dist_match_tol_A = _validate_finite_real(dist_match_tol_A, "dist_match_tol_A", min_value=0.0)
    contact_cutoff_A = _validate_finite_real(contact_cutoff_A, "contact_cutoff_A", min_value=0.0)
    top_k_paths = _validate_strict_int(top_k_paths, "top_k_paths", min_value=1)
    if coarsening_k_blocks is not None:
        coarsening_k_blocks = _validate_strict_int(coarsening_k_blocks, "coarsening_k_blocks", min_value=1)

    C_in = _as_real_float_array(C, "C", reject_bool=True)
    dmat = _as_real_float_array(ca_dmat, "ca_dmat", reject_bool=True)
    if C_in.ndim != 2 or C_in.shape[0] != C_in.shape[1]:
        raise ValueError(f"C must be square (N, N), got {C_in.shape}.")
    n = C_in.shape[0]
    if dmat.shape != (n, n):
        raise ValueError(f"ca_dmat shape {dmat.shape} != {(n, n)}.")
    if seq_ids is not None:
        _validate_seq_ids_array(seq_ids, n)

    n_nonfinite = int((~np.isfinite(C_in)).sum())
    C_raw = np.nan_to_num(C_in, nan=0.0, posinf=0.0, neginf=0.0)
    dmat_clean = np.nan_to_num(dmat, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Axis 1: Reciprocity & Symmetry (BEFORE symmetrization) ---
    eta_sym = _relative_asymmetry(C_raw)
    axis1_passed = (n_nonfinite == 0) and (eta_sym <= sym_threshold)

    # Unified 1e-15 diag/offdiag boundary matching Stage-2 hardware invariance:
    # if max(|C_offdiag|) <= 1e-15 * max(|diag(C)|), off-diagonal entries are float64
    # machine-rounding noise relative to the diagonal and MUST be treated as zero off-diag
    # across Axes 2, 3, and 4 so no diagonal-masking bypass gap exists.
    diag_max = float(np.max(np.abs(np.diag(C_raw)))) if n > 0 else 0.0
    C_off_raw = C_raw.copy()
    np.fill_diagonal(C_off_raw, 0.0)
    c_off_raw_scale = float(np.max(np.abs(C_off_raw))) if C_off_raw.size > 0 else 0.0
    near_zero_off_vs_diag = bool(
        diag_max > 0.0
        and math.isfinite(diag_max)
        and math.isfinite(c_off_raw_scale)
        and c_off_raw_scale <= 1e-15 * diag_max
    )
    if c_off_raw_scale > 0.0 and math.isfinite(c_off_raw_scale) and not near_zero_off_vs_diag:
        c_off_scaled = C_off_raw / c_off_raw_scale
        C_off_sym_s = 0.5 * (c_off_scaled + c_off_scaled.T)
        c_mag = np.abs(C_off_sym_s)
        c_max_s = float(c_mag.max()) if c_mag.size > 0 else 0.0
    else:
        C_off_sym_s = np.zeros_like(C_raw)
        c_mag = np.zeros_like(C_raw)
        c_max_s = 0.0
    # Scale-invariant zero-offdiag guard: works down to 1e-308 without a 1e-300 cliff.
    is_zero_offdiag = bool(near_zero_off_vs_diag or (c_max_s <= 1e-15))
    if is_zero_offdiag:
        C_off_sym_s = np.zeros_like(C_raw)
        c_mag = np.zeros_like(C_raw)
        c_max_s = 0.0

    # --- Axis 2: Non-Degeneracy / Anti-Rank-1 Guard (scale-normalized raw + double-centered PR_sigma) ---
    if not is_zero_offdiag and c_max_s > 0.0 and math.isfinite(c_max_s):
        C_zero_s = C_off_sym_s / c_max_s
        sv = np.linalg.svd(C_zero_s, compute_uv=False)
        sv_max = float(sv[0]) if sv.size > 0 else 0.0
        if sv_max > 0.0 and math.isfinite(sv_max):
            sv_norm = sv / sv_max
            sv2 = sv_norm * sv_norm
            denom_sv4 = float(np.sum(sv2 * sv2))
            pr_sigma = float((float(np.sum(sv2)) ** 2) / denom_sv4) if denom_sv4 > 0.0 else 0.0
        else:
            pr_sigma = 0.0
    else:
        C_zero_s = np.zeros_like(C_raw)
        pr_sigma = 0.0

    # Exact off-diagonal double-centering projection onto symmetric zero-diagonal matrices
    # with zero row/column sums: removes constant Perron-Frobenius background on CTQW/Galerkin
    # matrices AND annihilates pure 1D additive rank-2 matrices (C_ij = u_i + u_j).
    C_cent_s: np.ndarray | None = None
    if n >= 3 and not is_zero_offdiag and c_max_s > 0.0 and math.isfinite(c_max_s):
        C_cent_s = _project_offdiag_double_center(C_zero_s)
        norm_c_zero = float(np.linalg.norm(C_zero_s, ord="fro"))
        norm_c_cent = float(np.linalg.norm(C_cent_s, ord="fro"))
        if norm_c_zero > 0.0 and norm_c_cent > 1e-10 * norm_c_zero:
            sv_c = np.linalg.svd(C_cent_s, compute_uv=False)
            sv_c_max = float(sv_c[0]) if sv_c.size > 0 else 0.0
            if sv_c_max > 0.0 and math.isfinite(sv_c_max):
                sv_c_norm = sv_c / sv_c_max
                sv_c2 = sv_c_norm * sv_c_norm
                denom_c4 = float(np.sum(sv_c2 * sv_c2))
                pr_sigma_centered = float((float(np.sum(sv_c2)) ** 2) / denom_c4) if denom_c4 > 0.0 else 0.0
            else:
                pr_sigma_centered = 0.0
        else:
            pr_sigma_centered = 0.0
    else:
        pr_sigma_centered = 0.0

    offdiag_mask = ~np.eye(n, dtype=bool)
    offdiag_vals_s = C_off_sym_s[offdiag_mask]
    if not is_zero_offdiag and offdiag_vals_s.size > 0 and c_off_raw_scale > 0.0 and math.isfinite(c_off_raw_scale):
        q75_s, q25_s = np.percentile(offdiag_vals_s, [75.0, 25.0])
        iqr_s = float(q75_s - q25_s)
        iqr_raw = iqr_s * c_off_raw_scale
        if not math.isfinite(iqr_raw):
            iqr_offdiag = float(np.finfo(np.float64).max) if iqr_s > 0.0 else 0.0
        else:
            iqr_offdiag = iqr_raw
    else:
        iqr_offdiag = 0.0

    # Enforce coarsening-aware double-centered PR threshold (>= 2.0) PLUS an explicit
    # off-diagonal rank-1 / additive+rank-1 degeneracy check so pure rank-1 outer products
    # (±u u^T, positive or signed, with or without zeroed diagonal, for ANY N and K) and
    # additive+rank-1 / star matrices ALWAYS fail while genuine high-rank positive CTQW /
    # lifted K >= 4 block matrices with large constant baselines pass cleanly.
    pr_threshold = min(5.0, max(2.0, 0.05 * float(n))) if n >= 4 else 2.0
    if coarsening_k_blocks is not None and int(coarsening_k_blocks) >= 2:
        pr_threshold_centered = min(5.0, max(2.0, 0.5 * float(coarsening_k_blocks)), pr_threshold)
    else:
        pr_threshold_centered = pr_threshold

    rank1_degenerate = False
    if n <= 4:
        # For N <= 4, C(N, 2) <= 6 <= 2N - 1 so every off-diagonal symmetric
        # matrix admits an exact a_i + a_j +/- u_i u_j representation and has exact
        # pr_sigma_centered == 2.0 (N = 4) or 0.0 (N <= 3); non-degenerate connectivity
        # beyond additive+rank-1 is mathematically identifiable only for N >= 5.
        rank1_degenerate = pr_sigma_centered <= 2.0 + 1e-9
    elif C_cent_s is not None and pr_sigma_centered >= pr_threshold_centered:
        rank1_residual = _offdiag_additive_rank1_residual(C_cent_s)
        rank1_degenerate = rank1_residual <= 1e-6

    axis2_passed = (
        (n_nonfinite == 0)
        and (not is_zero_offdiag)
        and (iqr_offdiag > 0.0)
        and (pr_sigma_centered > 1e-9)
        and (pr_sigma_centered >= pr_threshold_centered)
        and (not rank1_degenerate)
    )

    axis1_dict = {
        "eta_sym": float(eta_sym),
        "sym_threshold": float(sym_threshold),
        "passed": bool(axis1_passed),
    }
    axis2_dict = {
        "pr_sigma": float(pr_sigma),
        "pr_sigma_centered": float(pr_sigma_centered),
        "pr_threshold": float(pr_threshold),
        "pr_threshold_centered": float(pr_threshold_centered),
        "iqr_offdiag": float(iqr_offdiag),
        "rank1_degenerate": bool(rank1_degenerate),
        "n_nonfinite": n_nonfinite,
        "passed": bool(axis2_passed),
    }

    if not evaluate_axes_3_4:
        return {
            "n_residues": n,
            "n_nonfinite": n_nonfinite,
            "zero_offdiag": bool(is_zero_offdiag),
            "axes_evaluated": ["axis1", "axis2"],
            "axis1": axis1_dict,
            "axis2": axis2_dict,
            "axis3": None,
            "axis4": None,
            "all_axes_passed": bool(axis1_passed and axis2_passed),
        }

    # --- Axis 3: Distance-Detrended Long-Range Separation ---
    seq_sep = _compute_sequence_separation_matrix(
        n,
        residue_keys=residue_keys,
        seq_ids=seq_ids,
        cross_chain_sep=max(10000, int(min_seq_sep) + 1000),
    )
    upper_mask = np.triu(np.ones((n, n), dtype=bool), k=1)

    ortho_set = {int(i) for i in (ortho_indices or ()) if 0 <= int(i) < n}
    allo_set = {int(i) for i in (allo_indices or ()) if 0 <= int(i) < n}
    excl_set = {int(i) for i in (exclude_indices or ()) if 0 <= int(i) < n}
    bg_nodes = [i for i in range(n) if i not in ortho_set and i not in allo_set and i not in excl_set]

    # Intra-subunit oligomer pairing guard: avoid spurious cross-subunit pairing
    # AND cross-subunit distance-curve distortion on symmetric homo-oligomers when both ortho
    # and allo span >= 2 shared chains.
    chain_by_idx: list[str] | None = None
    restrict_same_chain = False
    if residue_keys is not None and len(residue_keys) == n:
        chain_by_idx = [str(k).split(":", 1)[0] if ":" in str(k) else "" for k in residue_keys]
        ortho_chains = {chain_by_idx[i] for i in ortho_set}
        allo_chains = {chain_by_idx[i] for i in allo_set}
        shared_chains = ortho_chains & allo_chains
        if len(ortho_chains) >= 2 and len(allo_chains) >= 2 and len(shared_chains) >= 2:
            has_same_chain_lr = any(
                chain_by_idx[a] == chain_by_idx[x] and float(dmat_clean[a, x]) > min_long_range_A
                for a in ortho_set
                for x in allo_set
            )
            restrict_same_chain = has_same_chain_lr

    fit_mask = upper_mask & (dmat_clean > min_dist_detrend_A) & (seq_sep > min_seq_sep)
    if restrict_same_chain and chain_by_idx is not None:
        ch_arr = np.asarray(chain_by_idx, dtype=object)
        same_chain_fit_mask = fit_mask & (ch_arr[:, None] == ch_arr[None, :])
        if int(np.sum(same_chain_fit_mask)) >= 3:
            fit_mask = same_chain_fit_mask

    # Scale-normalize Axis 3 strictly by fit_mask magnitude (independent of excluded diagonal
    # and short-range d <= min_dist_detrend_A entries) so large diagonal/short-range blocks
    # never wipe out true long-range residuals at the 1e-12 numerical floor, while honoring
    # the unified 1e-15 diag/offdiag zero_offdiag boundary.
    d_fit = dmat_clean[fit_mask]
    c_fit_raw_max = 0.0
    c_fit_sym_max = 0.0
    if d_fit.size > 0 and not is_zero_offdiag:
        c_fit_u = C_raw[fit_mask]
        c_fit_l = C_raw.T[fit_mask]
        c_fit_raw_max = float(
            max(
                float(np.max(np.abs(c_fit_u))),
                float(np.max(np.abs(c_fit_l))),
            )
        )
        if c_fit_raw_max > 0.0 and math.isfinite(c_fit_raw_max):
            c_fit_prelim = 0.5 * (c_fit_u / c_fit_raw_max) + 0.5 * (c_fit_l / c_fit_raw_max)
            c_fit_sym_max = float(np.max(np.abs(c_fit_prelim)))
            if c_fit_sym_max > 0.0 and math.isfinite(c_fit_sym_max):
                c_fit = c_fit_prelim / c_fit_sym_max
            else:
                c_fit = np.zeros_like(c_fit_prelim)
                c_fit_sym_max = 0.0
        else:
            c_fit = np.zeros(d_fit.shape, dtype=np.float64)
            c_fit_raw_max = 0.0
    else:
        c_fit = np.zeros(d_fit.shape, dtype=np.float64) if d_fit.size > 0 else np.empty(0, dtype=np.float64)

    has_fit_curve = False
    d_unique = np.empty(0, dtype=np.float64)
    c_hat_unique = np.empty(0, dtype=np.float64)
    d_unique_np = np.empty(0, dtype=np.float64)
    f_hat_unique_np = np.empty(0, dtype=np.float64)
    if d_fit.size >= 3 and not is_zero_offdiag:
        d_unique, c_hat_unique = _fit_monotone_decay(d_fit, c_fit)
        d_unique_np, f_hat_unique_np = _fit_nonparam_local_distance_curve(d_fit, c_fit)
        has_fit_curve = True
        if (not bool(np.all(c_fit == c_fit[0]))) and (not bool(np.all(d_fit == d_fit[0]))):
            rho_raw = float(spearmanr(c_fit, -d_fit).statistic)
            rho_neg_dist = rho_raw if math.isfinite(rho_raw) else 0.0
        else:
            rho_neg_dist = 0.0
        r2_dist_nonparam = _compute_nonparam_distance_r2(d_fit, c_fit)
    else:
        rho_neg_dist = 0.0
        r2_dist_nonparam = 0.0

    def _eval_c_val_a3(i: int, j: int) -> float:
        if is_zero_offdiag:
            return 0.0
        if c_fit_raw_max > 0.0 and c_fit_sym_max > 0.0:
            raw_i = float(C_raw[i, j])
            raw_j = float(C_raw[j, i])
            c_val = (0.5 * (raw_i / c_fit_raw_max) + 0.5 * (raw_j / c_fit_raw_max)) / c_fit_sym_max
            if not math.isfinite(c_val):
                c_val = math.copysign(1e300, raw_i + raw_j)
            return float(c_val)
        return float(C_off_sym_s[i, j])

    def _eval_c_perp_a3(i: int, j: int) -> float:
        c_val = _eval_c_val_a3(i, j)
        if has_fit_curve:
            c_hat_val = float(np.interp(float(dmat_clean[i, j]), d_unique, c_hat_unique))
            resid = c_val - c_hat_val
            if c_fit_sym_max > 0.0 and abs(resid) <= 1e-12:
                return 0.0
            return float(resid)
        return float(c_val)

    def _eval_c_perp_np(i: int, j: int) -> float:
        c_val = _eval_c_val_a3(i, j)
        if has_fit_curve and d_unique_np.size > 0:
            f_hat_val = float(np.interp(float(dmat_clean[i, j]), d_unique_np, f_hat_unique_np))
            resid = c_val - f_hat_val
            if c_fit_sym_max > 0.0 and abs(resid) <= 1e-12:
                return 0.0
            return float(resid)
        return float(c_val)

    strata_pairs: list[tuple[int, int, list[tuple[int, int]]]] = []
    unique_matched_bg_pairs: set[tuple[int, int]] = set()
    ortho_sorted = sorted(ortho_set)
    allo_sorted = sorted(allo_set)
    n_pos_pairs = 0
    for a in ortho_sorted:
        for x in allo_sorted:
            if restrict_same_chain and chain_by_idx is not None and chain_by_idx[a] != chain_by_idx[x]:
                continue
            d_ax = float(dmat_clean[a, x])
            if d_ax > min_long_range_A:
                n_pos_pairs += 1
                bg_for_ax: list[tuple[int, int]] = []
                for b in bg_nodes:
                    if restrict_same_chain and chain_by_idx is not None and chain_by_idx[a] != chain_by_idx[b]:
                        continue
                    if abs(float(dmat_clean[a, b]) - d_ax) <= dist_match_tol_A:
                        bg_for_ax.append((a, b))
                        unique_matched_bg_pairs.add((a, b))
                if not bg_for_ax:
                    # Extreme geometry fallback (e.g., 1D rod where (a, x) has no same-a
                    # background residue within dist_match_tol_A): borrow strictly
                    # distance-matched (a', b) pairs from other orthosteric residues in
                    # the same subunit so distance-density matching still holds exactly.
                    for a_alt in ortho_sorted:
                        if a_alt == a:
                            continue
                        if restrict_same_chain and chain_by_idx is not None and chain_by_idx[a_alt] != chain_by_idx[a]:
                            continue
                        for b in bg_nodes:
                            if (
                                restrict_same_chain
                                and chain_by_idx is not None
                                and chain_by_idx[a_alt] != chain_by_idx[b]
                            ):
                                continue
                            if abs(float(dmat_clean[a_alt, b]) - d_ax) <= dist_match_tol_A:
                                bg_for_ax.append((a_alt, b))
                if bg_for_ax:
                    strata_pairs.append((a, x, bg_for_ax))

    n_bg_pairs = len(unique_matched_bg_pairs)
    if strata_pairs:
        pava_cache: dict[tuple[int, int], float] = {}
        np_cache: dict[tuple[int, int], float] = {}

        def _cached_pava(i: int, j: int) -> float:
            key = (i, j)
            val = pava_cache.get(key)
            if val is None:
                val = _eval_c_perp_a3(i, j)
                pava_cache[key] = val
            return val

        def _cached_np(i: int, j: int) -> float:
            key = (i, j)
            val = np_cache.get(key)
            if val is None:
                val = _eval_c_perp_np(i, j)
                np_cache[key] = val
            return val

        cd_pava, p_pava, u_var_pava = _eval_stratified_axis3(strata_pairs, _cached_pava)
        if u_var_pava <= 0.0 and cd_pava == 0.0:
            cliffs_delta = 0.0
            mwu_p = 1.0
        else:
            cd_np, p_np, _ = _eval_stratified_axis3(strata_pairs, _cached_np)
            cliffs_delta = min(cd_pava, cd_np)
            mwu_p = max(p_pava, p_np)
    else:
        mwu_p = 1.0
        cliffs_delta = 0.0

    anti_proximity_passed = (
        abs(rho_neg_dist) < anti_proximity_max_abs_rho and r2_dist_nonparam < anti_proximity_max_abs_rho
    )
    axis3_passed = anti_proximity_passed and (mwu_p < 0.05) and (cliffs_delta >= 0.25)

    # --- Axis 4: Experimental Relay-Hub Coherence ---
    has_relay_hubs = relay_hub_indices is not None and len(relay_hub_indices) > 0
    should_run_cfb = bool(compute_cfb) if compute_cfb is not None else has_relay_hubs

    cfb_scores = np.zeros(n, dtype=np.float64)
    yen_paths: list[list[int]] = []
    relay_auroc: float | None = None
    relay_hypergeom_p: float | None = None
    axis4_passed: bool | None = None
    axis4_status = "not_evaluated_no_relay_annotations"

    if has_relay_hubs and is_zero_offdiag:
        # All-zero matrix MUST fail Axis 4 explicitly (never rubber-stamped True!).
        axis4_status = "failed_zero_matrix"
        axis4_passed = False
        relay_auroc = 0.5
        relay_hypergeom_p = 1.0
    elif should_run_cfb and not is_zero_offdiag:
        G = nx.Graph()
        G.add_nodes_from(range(n))
        scale = c_max_s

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
            norm_c = float(c_mag[i, j] / scale)
            conductance = norm_c + 1e-12
            cost = float(-math.log(conductance / (1.0 + 1e-12))) + 1e-12
            G.add_edge(i, j, conductance=conductance, cost=cost)

        if ortho_set and allo_set:
            for comp in nx.connected_components(G):
                src_in_comp = sorted(ortho_set & comp)
                tgt_in_comp = sorted(allo_set & comp)
                if not src_in_comp or not tgt_in_comp or len(comp) < 3:
                    continue
                sub_g = G.subgraph(comp)
                sub_cfb = _compute_subset_current_flow_betweenness(
                    sub_g,
                    src_in_comp,
                    tgt_in_comp,
                    residue_keys=residue_keys,
                )
                for node, val in sub_cfb.items():
                    cfb_scores[int(node)] = float(val) if math.isfinite(float(val)) else 0.0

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

        intermediate_nodes = [i for i in range(n) if i not in ortho_set and i not in allo_set and i not in excl_set]
        if has_relay_hubs:
            inter_set = set(intermediate_nodes)
            hub_set = {int(h) for h in (relay_hub_indices or ()) if int(h) in inter_set}
            if intermediate_nodes and hub_set:
                inter_scores = np.array([cfb_scores[i] for i in intermediate_nodes], dtype=np.float64)
                inter_labels = np.array([1 if i in hub_set else 0 for i in intermediate_nodes], dtype=np.int8)
                relay_auroc = _compute_binary_auroc(inter_scores, inter_labels)

                k_top = max(1, math.ceil(0.15 * len(intermediate_nodes)))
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
                axis4_status = "evaluated"
            else:
                axis4_passed = False
                axis4_status = "failed_no_intermediate_hubs"

    axes_eval = ["axis1", "axis2", "axis3"]
    if axis4_passed is not None:
        axes_eval.append("axis4")

    return {
        "n_residues": n,
        "n_nonfinite": n_nonfinite,
        "zero_offdiag": bool(is_zero_offdiag),
        "axes_evaluated": axes_eval,
        "axis1": axis1_dict,
        "axis2": axis2_dict,
        "axis3": {
            "rho_neg_dist": float(rho_neg_dist),
            "r2_dist_nonparam": float(r2_dist_nonparam),
            "anti_proximity_passed": bool(anti_proximity_passed),
            "mwu_p": float(mwu_p),
            "cliffs_delta": float(cliffs_delta),
            "n_pos_pairs": n_pos_pairs,
            "n_bg_pairs": n_bg_pairs,
            "n_secondary_excluded": len(excl_set),
            "intra_subunit_restricted": bool(restrict_same_chain),
            "passed": bool(axis3_passed),
        },
        "axis4": {
            "status": axis4_status,
            "n_paths_found": len(yen_paths),
            "yen_paths": yen_paths,
            "relay_auroc": relay_auroc,
            "relay_hypergeom_p": relay_hypergeom_p,
            "cfb_scores": [float(x) for x in cfb_scores] if should_run_cfb else [],
            "passed": axis4_passed,
        },
        "all_axes_passed": bool(
            axis1_passed and axis2_passed and axis3_passed and (True if axis4_passed is None else axis4_passed)
        ),
    }


def compare_connectivity_matrices(
    C_ideal: np.ndarray,
    C_approx: np.ndarray,
    ca_dmat: np.ndarray,
    *,
    min_dist_A: float = 8.0,
) -> dict[str, Any]:
    """Axis 5 (Compression & Noise Fidelity): compare ideal vs. coarse-grained or noisy N x N matrix.

    Evaluates off-diagonal (``d_ij > min_dist_A``) Mantel Spearman rho, raw and scale-invariant
    unit-Frobenius-normalized relative Frobenius errors, and symmetry drift.
    """
    min_dist_A = _validate_finite_real(min_dist_A, "min_dist_A", min_value=0.0)
    if ca_dmat is None:
        raise ValueError("ca_dmat must be a 2D (N, N) distance matrix, got None.")
    ideal_in = _as_real_float_array(C_ideal, "C_ideal", reject_bool=True)
    approx_in = _as_real_float_array(C_approx, "C_approx", reject_bool=True)
    dmat = _as_real_float_array(ca_dmat, "ca_dmat", reject_bool=True)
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

    # Extract and scale strictly over evaluated long-range off-diagonal entries
    # (diagonal and d <= min_dist_A excluded FIRST) so large diagonal or short-range blocks
    # never underflow or zero out offdiag_rel_frobenius_error_norm.
    upper_dist_mask = np.triu(np.ones((n, n), dtype=bool), k=1) & (dmat_clean > min_dist_A)

    def _extract_eval_offdiag(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not np.any(upper_dist_mask):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty
        u_vals = mat[upper_dist_mask]
        l_vals = mat.T[upper_dist_mask]
        raw_max = float(max(float(np.max(np.abs(u_vals))), float(np.max(np.abs(l_vals)))))
        if not math.isfinite(raw_max) or raw_max <= 0.0:
            zeros = np.zeros(u_vals.shape, dtype=np.float64)
            return zeros, zeros
        sym_u = 0.5 * (u_vals / raw_max) + 0.5 * (l_vals / raw_max)
        sym_u_max = float(np.max(np.abs(sym_u)))
        if not math.isfinite(sym_u_max) or sym_u_max <= 1e-15:
            zeros = np.zeros(u_vals.shape, dtype=np.float64)
            return zeros, zeros
        return sym_u / sym_u_max, sym_u * raw_max

    v_ideal_s, v_ideal = _extract_eval_offdiag(ideal)
    v_approx_s, v_approx = _extract_eval_offdiag(approx)

    if (
        v_ideal_s.size >= 2
        and (not bool(np.all(v_ideal_s == v_ideal_s[0])))
        and (not bool(np.all(v_approx_s == v_approx_s[0])))
    ):
        rho_raw = float(spearmanr(v_ideal_s, v_approx_s).statistic)
        mantel_rho = rho_raw if math.isfinite(rho_raw) else 0.0
    else:
        mantel_rho = 0.0

    rel_frob = _safe_rel_frobenius_error(ideal, approx)
    offdiag_rel_frob = _safe_rel_frobenius_error(v_ideal, v_approx)

    def _scaled_unit_offdiag(vec: np.ndarray) -> tuple[bool, np.ndarray | None]:
        if vec.size == 0:
            return True, None
        s_vec = float(np.max(np.abs(vec)))
        if not math.isfinite(s_vec) or s_vec <= 0.0:
            return True, None
        vec_s = vec / s_vec
        n_vec_u = float(np.linalg.norm(vec_s))
        if not math.isfinite(n_vec_u) or n_vec_u <= 0.0:
            return True, None
        return False, vec_s / n_vec_u

    ideal_off_zero, v_ideal_unit = _scaled_unit_offdiag(v_ideal_s)
    approx_off_zero, v_approx_unit = _scaled_unit_offdiag(v_approx_s)
    if not ideal_off_zero and not approx_off_zero and v_ideal_unit is not None and v_approx_unit is not None:
        offdiag_rel_frob_norm = float(np.linalg.norm(v_ideal_unit - v_approx_unit))
    elif ideal_off_zero and approx_off_zero:
        offdiag_rel_frob_norm = 0.0
    else:
        offdiag_rel_frob_norm = 1.0

    coarsening_ok = bool((n_nonfinite == 0) and (mantel_rho >= 0.75))
    noise_ok = bool(
        (n_nonfinite == 0) and (offdiag_rel_frob_norm <= 0.15) and (mantel_rho >= 0.85) and (eta_sym_approx <= 0.05)
    )

    return {
        "n_nonfinite": n_nonfinite,
        "mantel_spearman_rho": float(mantel_rho),
        "rel_frobenius_error": float(rel_frob),
        "offdiag_rel_frobenius_error": float(offdiag_rel_frob),
        "offdiag_rel_frobenius_error_norm": float(offdiag_rel_frob_norm),
        "eta_sym_ideal": float(eta_sym_ideal),
        "eta_sym_approx": float(eta_sym_approx),
        "symmetry_drift": float(symmetry_drift),
        "coarsening_fidelity_passed": coarsening_ok,
        "noise_fidelity_passed": noise_ok,
        "g4_passed": coarsening_ok,
        "g5_passed": noise_ok,
    }


def compare_connectivity_directories(
    ideal_dir: str | Path,
    approx_dir: str | Path,
) -> dict[str, Any]:
    """Run Axis 5 connectivity fidelity comparison across paired ``.npz`` matrix directories.

    Validates numeric dtypes, shapes, optional ``residue_keys`` alignment, and ``ca_dmat``
    consistency (``<= 1e-3 A``) for every matched target ``.npz`` file before computing
    ``compare_connectivity_matrices``. Raises ``FileNotFoundError`` if a directory is missing
    or ``ValueError`` on any malformed or mismatched ``.npz`` payload.
    """
    d_ideal = Path(ideal_dir)
    d_approx = Path(approx_dir)
    if not d_ideal.is_dir():
        raise FileNotFoundError(f"Ideal connectivity directory not found: {d_ideal}")
    if not d_approx.is_dir():
        raise FileNotFoundError(f"Approx connectivity directory not found: {d_approx}")

    ideal_files = {p.stem: p for p in sorted(d_ideal.glob("*.npz"))}
    approx_files = {p.stem: p for p in sorted(d_approx.glob("*.npz"))}
    common_ids = sorted(set(ideal_files.keys()) & set(approx_files.keys()))
    if not common_ids:
        raise ValueError("No matching .npz target files found between --ideal-dir and --approx-dir.")

    per_target: list[dict[str, Any]] = []
    for tid in common_ids:
        try:
            with (
                np.load(ideal_files[tid], allow_pickle=False) as z_i,
                np.load(approx_files[tid], allow_pickle=False) as z_a,
            ):
                if "cmat" not in z_i or "cmat" not in z_a:
                    raise ValueError(f"Missing required 'cmat' array in .npz for target '{tid}'.")
                raw_ci = np.asarray(z_i["cmat"])
                raw_ca = np.asarray(z_a["cmat"])
                if not is_real_numeric_dtype(raw_ci.dtype):
                    raise ValueError(
                        f"Ideal 'cmat' must have a real numeric dtype (not boolean/complex; got {raw_ci.dtype}) for target '{tid}'."
                    )
                if not is_real_numeric_dtype(raw_ca.dtype):
                    raise ValueError(
                        f"Approx 'cmat' must have a real numeric dtype (not boolean/complex; got {raw_ca.dtype}) for target '{tid}'."
                    )
                c_i = np.asarray(raw_ci, dtype=np.float64)
                c_a = np.asarray(raw_ca, dtype=np.float64)
                if c_i.ndim != 2 or c_i.shape[0] != c_i.shape[1]:
                    raise ValueError(f"Ideal 'cmat' must be square 2D for target '{tid}', got {c_i.shape}.")
                if c_a.ndim != 2 or c_a.shape[0] != c_a.shape[1]:
                    raise ValueError(f"Approx 'cmat' must be square 2D for target '{tid}', got {c_a.shape}.")

                keys_i: list[str] | None = None
                if "residue_keys" in z_i:
                    rk_i_arr = np.asarray(z_i["residue_keys"])
                    if rk_i_arr.ndim != 1:
                        raise ValueError(
                            f"Ideal 'residue_keys' must be 1D for target '{tid}', got shape {rk_i_arr.shape}."
                        )
                    keys_i = [str(k) for k in rk_i_arr.tolist()]
                keys_a: list[str] | None = None
                if "residue_keys" in z_a:
                    rk_a_arr = np.asarray(z_a["residue_keys"])
                    if rk_a_arr.ndim != 1:
                        raise ValueError(
                            f"Approx 'residue_keys' must be 1D for target '{tid}', got shape {rk_a_arr.shape}."
                        )
                    keys_a = [str(k) for k in rk_a_arr.tolist()]

                if keys_i is not None:
                    if len(keys_i) != len(set(keys_i)):
                        raise ValueError(f"Duplicate residue_keys in ideal .npz for target '{tid}'.")
                    if len(keys_i) != c_i.shape[0]:
                        raise ValueError(
                            f"Ideal residue_keys length ({len(keys_i)}) != cmat shape {c_i.shape} for target '{tid}'."
                        )
                if keys_a is not None:
                    if len(keys_a) != len(set(keys_a)):
                        raise ValueError(f"Duplicate residue_keys in approx .npz for target '{tid}'.")
                    if len(keys_a) != c_a.shape[0]:
                        raise ValueError(
                            f"Approx residue_keys length ({len(keys_a)}) != cmat shape {c_a.shape} for target '{tid}'."
                        )
                if (keys_i is None) != (keys_a is None):
                    raise ValueError(
                        f"Asymmetric 'residue_keys' presence between ideal and approx .npz "
                        f"for target '{tid}' (ideal has keys={keys_i is not None}, "
                        f"approx has keys={keys_a is not None})."
                    )

                perm_a: list[int] | None = None
                if keys_i is not None and keys_a is not None:
                    if set(keys_i) != set(keys_a):
                        raise ValueError(f"Residue key mismatch between ideal and approx .npz for target '{tid}'.")
                    if keys_i != keys_a:
                        idx_a = {k: i for i, k in enumerate(keys_a)}
                        perm_a = [idx_a[k] for k in keys_i]
                        c_a = c_a[np.ix_(perm_a, perm_a)]

                has_dmat_i = "ca_dmat" in z_i
                has_dmat_a = "ca_dmat" in z_a
                if not has_dmat_i and not has_dmat_a:
                    raise ValueError(f"Missing required 'ca_dmat' array in ideal/approx .npz for target '{tid}'.")

                ca_dmat_i: np.ndarray | None = None
                if has_dmat_i:
                    raw_dmat_i = np.asarray(z_i["ca_dmat"])
                    if not is_real_numeric_dtype(raw_dmat_i.dtype):
                        raise ValueError(
                            f"Ideal 'ca_dmat' must have a real numeric dtype (not boolean/complex; got {raw_dmat_i.dtype}) for target '{tid}'."
                        )
                    ca_dmat_i = np.asarray(raw_dmat_i, dtype=np.float64)
                    if ca_dmat_i.shape != c_i.shape:
                        raise ValueError(
                            f"Ideal ca_dmat shape {ca_dmat_i.shape} != cmat shape {c_i.shape} for target '{tid}'."
                        )
                    if not bool(np.all(np.isfinite(ca_dmat_i))):
                        raise ValueError(f"Ideal 'ca_dmat' contains non-finite values for target '{tid}'.")
                    if bool(np.any(ca_dmat_i < 0.0)):
                        raise ValueError(f"Ideal 'ca_dmat' contains negative distance entries for target '{tid}'.")

                ca_dmat_a: np.ndarray | None = None
                if has_dmat_a:
                    raw_dmat_a = np.asarray(z_a["ca_dmat"])
                    if not is_real_numeric_dtype(raw_dmat_a.dtype):
                        raise ValueError(
                            f"Approx 'ca_dmat' must have a real numeric dtype (not boolean/complex; got {raw_dmat_a.dtype}) for target '{tid}'."
                        )
                    ca_dmat_a = np.asarray(raw_dmat_a, dtype=np.float64)
                    if ca_dmat_a.shape != c_a.shape:
                        raise ValueError(
                            f"Approx ca_dmat shape {ca_dmat_a.shape} != cmat shape {c_a.shape} for target '{tid}'."
                        )
                    if not bool(np.all(np.isfinite(ca_dmat_a))):
                        raise ValueError(f"Approx 'ca_dmat' contains non-finite values for target '{tid}'.")
                    if bool(np.any(ca_dmat_a < 0.0)):
                        raise ValueError(f"Approx 'ca_dmat' contains negative distance entries for target '{tid}'.")
                    if perm_a is not None:
                        ca_dmat_a = ca_dmat_a[np.ix_(perm_a, perm_a)]

                if ca_dmat_i is not None and ca_dmat_a is not None:
                    if ca_dmat_i.shape != ca_dmat_a.shape:
                        raise ValueError(
                            f"Mismatched ca_dmat shapes between ideal ({ca_dmat_i.shape}) and "
                            f"approx ({ca_dmat_a.shape}) for target '{tid}'."
                        )
                    with np.errstate(over="ignore", invalid="ignore"):
                        max_dmat_diff = float(np.max(np.abs(ca_dmat_i - ca_dmat_a))) if ca_dmat_i.size > 0 else 0.0
                    if not np.isfinite(max_dmat_diff) or max_dmat_diff > 1e-3:
                        raise ValueError(
                            f"Mismatched 'ca_dmat' between ideal and approx .npz for target "
                            f"'{tid}' (max abs diff={max_dmat_diff:.3e} Å > 1e-3 Å)."
                        )
                ca_dmat = ca_dmat_i if ca_dmat_i is not None else ca_dmat_a
                assert ca_dmat is not None
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed loading connectivity .npz for target '{tid}': {exc}") from exc

        try:
            res = compare_connectivity_matrices(c_i, c_a, ca_dmat=ca_dmat)
        except ValueError as exc:
            raise ValueError(f"Connectivity comparison failed for target '{tid}': {exc}") from exc
        per_target.append({"target_id": tid, **res})

    norm_frobs = [float(r["offdiag_rel_frobenius_error_norm"]) for r in per_target]
    mantels = [float(r["mantel_spearman_rho"]) for r in per_target]
    coarse_rate = float(np.mean([1.0 if r["coarsening_fidelity_passed"] else 0.0 for r in per_target]))
    noise_rate = float(np.mean([1.0 if r["noise_fidelity_passed"] else 0.0 for r in per_target]))

    return {
        "harness_version": HARNESS_VERSION,
        "ideal_dir": str(d_ideal),
        "approx_dir": str(d_approx),
        "n_targets": len(per_target),
        "median_offdiag_rel_frobenius_error_norm": float(np.median(norm_frobs)),
        "median_mantel_spearman": float(np.median(mantels)),
        "coarsening_fidelity_pass_rate": coarse_rate,
        "noise_fidelity_pass_rate": noise_rate,
        "per_target": per_target,
    }


__all__ = [
    "compare_connectivity_directories",
    "compare_connectivity_matrices",
    "compute_distance_residualized_spearman",
    "validate_connectivity_matrix",
]
