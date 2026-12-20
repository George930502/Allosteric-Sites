"""Classical physics mathematical utilities for allosteric baseline solvers.

Provides classical-physics linear-algebra, spectral, detrending, and toolchain helpers:
- Symmetric weight cleaning and orthosteric seed aggregation
  (``clean_symmetric_weights``, ``aggregate_seed_scores``).
- Exact symmetric Moore-Penrose graph Laplacian pseudoinverse with canonical
  residue-key permutation invariance (``compute_laplacian_pinv``).
- Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) monotone non-increasing
  distance detrending for per-residue scores and ``N x N`` coupling matrices
  (``isotonic_distance_detrend_scores``, ``isotonic_distance_detrend_matrix``).
- Exact Amor & Barahona (2016) Eq. (13)-(14) conditional quantile regression
  scoring (``conditional_quantile_score``).
- Anisotropic harmonic Hessian assembly, degenerate-multiplet grouping, and
  lowest-mode extraction (``build_anm_hessian``, ``group_degenerate_modes``,
  ``complete_degenerate_cutoff``, ``lowest_nonzero_modes``).
- Classical external toolchain paths (``adfr_tool_path``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack

from allostery._shared import (
    canonical_permutation,
    resolve_tool,
    tools_root,
)


def adfr_tool_path(name: str) -> Path:
    """Resolve an ADFRsuite binary (``prepare_receptor``, ``autosite``, ``reduce``)."""
    cand = tools_root() / "adfr" / "bin" / name
    if cand.exists() and cand.is_file():
        return cand
    return resolve_tool(name)


def clean_symmetric_weights(W: np.ndarray) -> np.ndarray:
    """Return non-negative, finite, zero-diagonal symmetric weight matrix."""
    W_arr = np.asarray(W, dtype=np.float64)
    W_sym = 0.5 * (W_arr + W_arr.T)
    W_sym = np.where(np.isfinite(W_sym), W_sym, 0.0)
    W_sym = np.maximum(W_sym, 0.0)
    np.fill_diagonal(W_sym, 0.0)
    return W_sym


def aggregate_seed_scores(
    pair_matrix: np.ndarray,
    ortho_idx: Sequence[int],
    *,
    source_is_row: bool = True,
) -> np.ndarray:
    """Aggregate pairwise coupling from orthosteric seed residues, excluding self-pairs."""
    pair = np.asarray(pair_matrix, dtype=np.float64)
    if pair.ndim != 2 or pair.shape[0] != pair.shape[1]:
        raise ValueError(f"pair_matrix must be a square 2D array, got shape {pair.shape}")
    n = pair.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    unique_ortho: list[int] = []
    ortho_set: set[int] = set()
    for raw_idx in ortho_idx:
        idx = int(raw_idx)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"ortho_idx entry {raw_idx} out of bounds for size {n}")
        if idx not in ortho_set:
            ortho_set.add(idx)
            unique_ortho.append(idx)

    if not unique_ortho:
        if n == 1:
            return np.zeros(1, dtype=np.float64)
        off_diag = pair.copy()
        np.fill_diagonal(off_diag, 0.0)
        return np.sum(off_diag, axis=0 if source_is_row else 1) / float(n - 1)

    ortho_arr = np.asarray(unique_ortho, dtype=np.int64)
    m = len(unique_ortho)
    sub = (pair[ortho_arr, :] if source_is_row else pair[:, ortho_arr].T).copy()
    sub[np.arange(m), ortho_arr] = 0.0

    col_sum = np.sum(sub, axis=0)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i in ortho_set:
            scores[i] = col_sum[i] / float(m - 1) if m > 1 else 0.0
        else:
            scores[i] = col_sum[i] / float(m)

    if m == 1 and n > 1:
        o = unique_ortho[0]
        other_max = float(np.max(np.delete(scores, o)))
        scores[o] = other_max
    return scores


def compute_laplacian_pinv(
    W: np.ndarray,
    *,
    keys: Sequence[str] | None = None,
    zero_tol: float = 1e-10,
) -> np.ndarray:
    """Compute the exact symmetric Moore-Penrose pseudoinverse ``L_w^+`` of ``L_w = D - W``.

    Handles disconnected components cleanly by zeroing all eigenvalues ``<= zero_tol``.
    When ``keys`` is supplied, canonicalizes the node ordering by ``keys`` before
    eigendecomposition and unpermutes the result for exact permutation invariance.
    """
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.ndim != 2 or W_arr.shape[0] != W_arr.shape[1]:
        raise ValueError(f"W must be a square 2D array, got shape {W_arr.shape}")
    n = W_arr.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64)

    W_sym = clean_symmetric_weights(W_arr)

    if keys is not None:
        if len(keys) != n:
            raise ValueError(f"keys length ({len(keys)}) must match W size ({n})")
        order, inv_order = canonical_permutation(keys)
        W_work = W_sym[np.ix_(order, order)]
    else:
        inv_order = None
        W_work = W_sym

    degrees = np.sum(W_work, axis=1)
    L = np.diag(degrees) - W_work

    eigvals, eigvecs = eigh(L)
    max_eig = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if max_eig <= zero_tol:
        return np.zeros((n, n), dtype=np.float64)

    tol = max(zero_tol, zero_tol * max_eig)
    inv_eigvals = np.where(eigvals > tol, 1.0 / np.where(eigvals > tol, eigvals, 1.0), 0.0)
    L_pinv_work = (eigvecs * inv_eigvals[None, :]) @ eigvecs.T
    L_pinv_work = 0.5 * (L_pinv_work + L_pinv_work.T)

    if inv_order is not None:
        L_pinv = L_pinv_work[np.ix_(inv_order, inv_order)]
        return 0.5 * (L_pinv + L_pinv.T)
    return L_pinv_work


def _pava_nonincreasing(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool Adjacent Violators Algorithm (PAVA) for monotone non-increasing ``y(x)``.

    Exact ties in ``x`` are pooled before running PAVA so the fit is strictly
    invariant to the input ordering of ``(x, y)``.
    Returns ``(x_unique, y_hat_unique)`` sorted by ascending ``x_unique``.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    x_unique, inv = np.unique(x_arr, return_inverse=True)
    m = x_unique.size
    counts = np.bincount(inv, minlength=m).astype(np.float64)
    sums = np.bincount(inv, weights=y_arr, minlength=m).astype(np.float64)

    block_sums: list[float] = []
    block_weights: list[float] = []
    block_starts: list[int] = []
    block_ends: list[int] = []

    for i in range(m):
        block_sums.append(float(sums[i]))
        block_weights.append(float(counts[i]))
        block_starts.append(i)
        block_ends.append(i)
        while len(block_sums) >= 2:
            prev_mean = block_sums[-2] / block_weights[-2]
            curr_mean = block_sums[-1] / block_weights[-1]
            if prev_mean < curr_mean:
                block_sums[-2] += block_sums[-1]
                block_weights[-2] += block_weights[-1]
                block_ends[-2] = block_ends[-1]
                block_sums.pop()
                block_weights.pop()
                block_starts.pop()
                block_ends.pop()
            else:
                break

    y_hat_unique = np.empty(m, dtype=np.float64)
    for b_sum, b_w, b_start, b_end in zip(block_sums, block_weights, block_starts, block_ends):
        y_hat_unique[b_start : b_end + 1] = b_sum / b_w
    return x_unique, y_hat_unique


def isotonic_distance_detrend_scores(
    scores: np.ndarray,
    ca_dmat: np.ndarray,
    ortho_idx: Sequence[int],
) -> np.ndarray:
    """Residualize per-residue scores against minimum Cα distance to the orthosteric site via PAVA."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = s.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    valid_ortho = [int(i) for i in ortho_idx if 0 <= int(i) < n]
    if not valid_ortho:
        return s.copy()

    dmat = np.asarray(ca_dmat, dtype=np.float64)
    min_d = np.min(dmat[:, valid_ortho], axis=1)
    d_unique, f_unique = _pava_nonincreasing(min_d, s)
    fitted = np.interp(min_d, d_unique, f_unique)
    residuals = s - fitted
    return np.where(np.isfinite(residuals), residuals, 0.0)


def isotonic_distance_detrend_matrix(
    C: np.ndarray,
    ca_dmat: np.ndarray,
) -> np.ndarray:
    """Residualize a symmetric ``N x N`` coupling matrix against pairwise Cα distance via PAVA."""
    C_arr = np.asarray(C, dtype=np.float64)
    n = C_arr.shape[0]
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)

    C_sym = 0.5 * (C_arr + C_arr.T)
    dmat = np.asarray(ca_dmat, dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    d_pairs = dmat[iu, ju]
    c_pairs = C_sym[iu, ju]

    d_unique, f_unique = _pava_nonincreasing(d_pairs, c_pairs)
    fitted = np.interp(d_pairs, d_unique, f_unique)
    resid = c_pairs - fitted
    resid = np.where(np.isfinite(resid), resid, 0.0)

    C_det = np.zeros((n, n), dtype=np.float64)
    C_det[iu, ju] = resid
    C_det[ju, iu] = resid
    np.fill_diagonal(C_det, 0.0)
    return C_det


def conditional_quantile_score(
    values: np.ndarray,
    distances: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    n_quantiles: int = 99,
) -> np.ndarray:
    """Amor & Barahona (2016) Eq. (13)-(14) conditional quantile regression score ``p_R``.

    Fits linear quantile regressions of ``log(values)`` against ``distances`` via HiGHS LP
    for quantiles ``q in [0.01, 0.99]``, then assigns each positive finite residue ``i``
    its conditional quantile score ``p_i = argmin_q |b_0(q) + b_1(q) d_i - log(values_i)|``
    with continuous linear interpolation between bracketing quantile curves to prevent
    discrete-grid ties while preserving strict permutation invariance.
    """
    vals = np.asarray(values, dtype=np.float64).ravel()
    dists = np.asarray(distances, dtype=np.float64).ravel()
    n = vals.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if dists.size != n:
        raise ValueError(f"values length ({n}) must match distances length ({dists.size})")

    if valid_mask is None:
        v_mask = np.ones(n, dtype=bool)
    else:
        v_mask = np.asarray(valid_mask, dtype=bool).ravel()

    pos_mask = v_mask & (vals > 0.0) & np.isfinite(vals) & np.isfinite(dists)
    if int(np.sum(pos_mask)) < 5:
        return np.zeros(n, dtype=np.float64)

    x_raw = dists[pos_mask]
    y_raw = np.log(vals[pos_mask])
    sort_idx = np.lexsort((y_raw, x_raw))
    x = x_raw[sort_idx]
    y = y_raw[sort_idx]
    m = x.size

    x_mean = float(np.mean(x))
    x_std = float(np.std(x))
    if x_std <= 1e-12:
        p_scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if vals[i] > 0.0 and np.isfinite(vals[i]):
                yi = float(np.log(vals[i]))
                p_scores[i] = float(np.mean(y < yi) + 0.5 * np.mean(y == yi))
        return p_scores

    xs = (x - x_mean) / x_std
    qs = np.linspace(0.01, 0.99, max(int(n_quantiles), 3))
    n_q = qs.size
    b0s = np.empty(n_q, dtype=np.float64)
    b1s = np.empty(n_q, dtype=np.float64)

    X_col = csc_matrix(np.column_stack([np.ones(m, dtype=np.float64), xs]))
    I_m = eye(m, format="csc", dtype=np.float64)
    A_eq = hstack([X_col, I_m, -I_m], format="csc")
    bounds = [(None, None), (None, None)] + [(0.0, None)] * (2 * m)

    for k, q in enumerate(qs):
        c = np.concatenate([[0.0, 0.0], np.full(m, float(q)), np.full(m, 1.0 - float(q))])
        res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method="highs")
        if res.success:
            b0s[k] = float(res.x[0])
            b1s[k] = float(res.x[1])
        else:
            b0s[k] = float(np.quantile(y, q))
            b1s[k] = 0.0

    p_scores = np.zeros(n, dtype=np.float64)
    xs_all = (dists - x_mean) / x_std
    for i in range(n):
        if vals[i] > 0.0 and np.isfinite(vals[i]) and np.isfinite(dists[i]):
            preds = b0s + b1s * xs_all[i]
            preds_mono = np.maximum.accumulate(preds)
            yi = float(np.log(vals[i]))
            if yi <= preds_mono[0]:
                spread = max(float(preds_mono[-1] - preds_mono[0]), 1e-6)
                z_lo = (preds_mono[0] - yi) / spread
                p_scores[i] = float(qs[0] / (1.0 + z_lo))
            elif yi >= preds_mono[-1]:
                spread = max(float(preds_mono[-1] - preds_mono[0]), 1e-6)
                z_hi = (yi - preds_mono[-1]) / spread
                p_scores[i] = float(qs[-1] + (1.0 - qs[-1]) * (z_hi / (1.0 + z_hi)))
            else:
                p_scores[i] = float(np.interp(yi, preds_mono, qs))
    return np.where(np.isfinite(p_scores), p_scores, 0.0)


def build_anm_hessian(
    coords: np.ndarray,
    dmat: np.ndarray,
    k_mat: np.ndarray,
) -> np.ndarray:
    """Assemble the exact 3N x 3N anisotropic harmonic Hessian from spring matrix ``k_mat``."""
    n = coords.shape[0]
    H = np.zeros((3 * n, 3 * n), dtype=np.float64)
    iu, ju = np.where(np.triu(k_mat > 0.0, k=1))
    if iu.size == 0:
        return H

    diffs = coords[iu] - coords[ju]
    dists = dmat[iu, ju]
    inv_d2 = 1.0 / np.maximum(dists * dists, 1e-12)
    weights = k_mat[iu, ju] * inv_d2

    blocks = weights[:, None, None] * (diffs[:, :, None] * diffs[:, None, :])
    H_view = H.reshape(n, 3, n, 3)
    H_view[iu, :, ju, :] = -blocks
    H_view[ju, :, iu, :] = -blocks

    diag_blocks = np.zeros((n, 3, 3), dtype=np.float64)
    np.add.at(diag_blocks, iu, blocks)
    np.add.at(diag_blocks, ju, blocks)
    idx = np.arange(n)
    H_view[idx, :, idx, :] = diag_blocks

    return 0.5 * (H + H.T)


def _relative_eigval_gap(lam_lo: float, lam_hi: float) -> float:
    """Scale-free relative gap ``|lam_hi - lam_lo| / max(|lam_lo|, |lam_hi|, 1e-12)``."""
    return abs(lam_hi - lam_lo) / max(abs(lam_lo), abs(lam_hi), 1e-12)


def group_degenerate_modes(
    eigvals: np.ndarray,
    *,
    degeneracy_tol: float = 1e-5,
) -> list[tuple[int, int]]:
    """Partition ascending eigenvalues into contiguous ``[start, end)`` degenerate multiplets.

    Two consecutive modes belong to the same multiplet when their scale-free relative
    gap satisfies ``|lam[i] - lam[i - 1]| / max(|lam[i - 1]|, |lam[i]|, 1e-12) <= degeneracy_tol``.
    """
    vals = np.asarray(eigvals, dtype=np.float64).ravel()
    m = int(vals.size)
    if m == 0:
        return []
    tol = max(0.0, float(degeneracy_tol))
    multiplets: list[tuple[int, int]] = []
    start = 0
    for idx in range(1, m):
        if _relative_eigval_gap(float(vals[idx - 1]), float(vals[idx])) > tol:
            multiplets.append((start, idx))
            start = idx
    multiplets.append((start, m))
    return multiplets


def complete_degenerate_cutoff(
    eigvals: np.ndarray,
    n_modes: int,
    *,
    degeneracy_tol: float = 1e-5,
) -> int:
    """Return cutoff index ``k_end >= min(n_modes, len(eigvals))`` completing any straddling multiplet.

    Never truncates inside a degenerate eigenspace (consecutive relative eigenvalue gap
    ``<= degeneracy_tol``), preserving exact ``O(d)`` subspace invariance on ``C_n``/``D_n``
    symmetric homo-oligomers.
    """
    vals = np.asarray(eigvals, dtype=np.float64).ravel()
    m = int(vals.size)
    target = int(n_modes)
    if m == 0 or target <= 0:
        return 0
    k_end = min(target, m)
    tol = max(0.0, float(degeneracy_tol))
    while k_end < m and _relative_eigval_gap(float(vals[k_end - 1]), float(vals[k_end])) <= tol:
        k_end += 1
    return k_end


def lowest_nonzero_modes(
    H: np.ndarray,
    n_modes: int,
    n_components: int,
    zero_tol: float = 1e-8,
    *,
    complete_degenerate: bool = True,
    degeneracy_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the lowest ``n_modes`` non-zero eigenmodes ``(eigvals, eigvecs)`` of 3N x 3N ``H``.

    Uses a path-independent, SE(3)- and permutation-invariant spectral noise floor
    ``max(zero_tol, 1e-12 * ||H||_F)`` so partial and full ``eigh`` decompositions
    reject float64 rigid-body zero-mode rounding noise without discontinuously dropping
    genuine slow elastic modes on stiff Hessians.
    When ``complete_degenerate=True``, extends the selection past ``n_modes`` to
    complete any degenerate multiplet straddling the cutoff (relative gap ``<= degeneracy_tol``).
    """
    H_arr = np.asarray(H, dtype=np.float64)
    dim = H_arr.shape[0]
    if dim <= 6 or n_modes <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros((dim, 0), dtype=np.float64)

    h_scale = float(np.linalg.norm(H_arr))
    tol = max(float(zero_tol), 1e-12 * (h_scale if np.isfinite(h_scale) else 0.0))

    k_req = min(dim, max(6 * n_components + n_modes + 8, n_modes + 16))
    eigvals, eigvecs = eigh(H_arr, subset_by_index=(0, k_req - 1))
    nz = np.where(eigvals > tol)[0]

    k_end = (
        complete_degenerate_cutoff(eigvals[nz], n_modes, degeneracy_tol=degeneracy_tol)
        if complete_degenerate
        else min(n_modes, nz.size)
    )
    needs_full = nz.size < n_modes or (complete_degenerate and nz.size >= n_modes and k_end == nz.size)
    if needs_full and k_req < dim:
        eigvals, eigvecs = eigh(H_arr)
        nz = np.where(eigvals > tol)[0]
        k_end = (
            complete_degenerate_cutoff(eigvals[nz], n_modes, degeneracy_tol=degeneracy_tol)
            if complete_degenerate
            else min(n_modes, nz.size)
        )

    sel = nz[:k_end]
    return eigvals[sel], eigvecs[:, sel]


__all__ = [
    "adfr_tool_path",
    "aggregate_seed_scores",
    "build_anm_hessian",
    "clean_symmetric_weights",
    "complete_degenerate_cutoff",
    "compute_laplacian_pinv",
    "conditional_quantile_score",
    "group_degenerate_modes",
    "isotonic_distance_detrend_matrix",
    "isotonic_distance_detrend_scores",
    "lowest_nonzero_modes",
]
