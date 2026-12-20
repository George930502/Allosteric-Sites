"""Statistical inference, BCa bootstrap, TOST/ROPE, and single-protein UQ for evalpipe.

Implements §6.3 and §6.5 of the Scientific-Neutral Evaluation Protocol
(docs/protocol/evaluation_protocol.md):
- Paired Wilcoxon signed-rank test with signed rank-biserial correlation r_rb
- Exact step-down Holm-Bonferroni FWER adjustment
- Exact BCa bootstrap confidence intervals (zero-variance safe, 0 NaN/Inf)
- Cliff's delta and Wilson score confidence intervals
- TOST / ROPE equivalence testing (90% BCa CI + 95% one-sided LCL)
- Exact O'Brien-Fleming group sequential boundaries
- 8 Å spatial-block BCa bootstrap for single-protein Tier 3 UQ
- Deterministic Gaussian Cα coordinate-jitter ensemble for 20 Å EM UQ
- Strict AND superiority gate with blocking IPW balanced-stratum anti-cancellation guard
- Nonparametric prevalence-neutrality check (Spearman rank correlations + median-split BCa)
- Prevalence-neutral superiority co-gate combining PR-AUC, AUROC non-regression, and prevalence neutrality
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import optimize, stats

from evalpipe._validation import (
    DBL_MAX as _DBL_MAX,
)
from evalpipe._validation import (
    as_real_float_array as _as_real_float_array,
)
from evalpipe._validation import (
    is_constant_array as _is_constant_array,
)
from evalpipe._validation import (
    validate_finite_float as _validate_finite_float,
)
from evalpipe._validation import (
    validate_strict_int as _validate_strict_int,
)


def _pow2_scale(scale: float) -> float:
    """Return an exact power-of-2 scale factor preserving all 53 float64 mantissa bits for normal scales."""
    _, exp = math.frexp(float(scale))
    if exp < -1022:
        return float(scale)
    return math.ldexp(1.0, min(exp, 1023))


def _rescale_finite(scaled_val: float, scale: float) -> float:
    """Multiply ``scaled_val * scale`` safely, capping overflow at ``±DBL_MAX``."""
    sv = float(scaled_val)
    sc = float(scale)
    if not (math.isfinite(sv) and math.isfinite(sc)):
        return 0.0
    if sv == 0.0 or sc == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        prod = sv * sc
    if math.isfinite(prod):
        return float(prod)
    sign = 1.0 if ((sv > 0.0) == (sc > 0.0)) else -1.0
    return math.copysign(_DBL_MAX, sign)


def _rescale_finite_array(scaled_arr: np.ndarray, scale: float) -> np.ndarray:
    """Multiply ``scaled_arr * scale`` element-wise, capping overflow at ``±DBL_MAX``."""
    arr = np.asarray(scaled_arr, dtype=np.float64)
    sc = float(scale)
    if not math.isfinite(sc) or sc == 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    if sc == 1.0:
        return arr
    with np.errstate(over="ignore", invalid="ignore"):
        prod = arr * sc
    if np.all(np.isfinite(prod)):
        return prod
    return np.nan_to_num(prod, nan=0.0, posinf=_DBL_MAX, neginf=-_DBL_MAX)


def _safe_mean_1d(values: Sequence[float] | np.ndarray) -> float:
    """Scale-safe 1D float64 mean preserving exact 0.0 ULP arithmetic on ``[1e-100, 1e100]``."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    if 1e-100 <= scale <= 1e100:
        return float(np.mean(arr))
    s2 = _pow2_scale(scale)
    return _rescale_finite(float(np.mean(arr / s2)), s2)


def _safe_median_1d(values: Sequence[float] | np.ndarray) -> float:
    """Scale-safe 1D float64 median preserving exact 0.0 ULP arithmetic on ``[1e-100, 1e100]``."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    if 1e-100 <= scale <= 1e100:
        return float(np.median(arr))
    s2 = _pow2_scale(scale)
    return _rescale_finite(float(np.median(arr / s2)), s2)


def _safe_quantile_1d(values: np.ndarray, q: float) -> float:
    """Scale-safe 1D float64 quantile preserving exact 0.0 ULP arithmetic on ``[1e-100, 1e100]``."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    if 1e-100 <= scale <= 1e100:
        return float(np.quantile(arr, q))
    s2 = _pow2_scale(scale)
    return _rescale_finite(float(np.quantile(arr / s2, q)), s2)


def _safe_paired_diff(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(diffs_work, scale)`` representing ``x - y`` without float64 overflow.

    Preserves exact ``(x - y, 1.0)`` arithmetic on ``1e-100 <= max(|x|, |y|) <= 1e100``.
    """
    sx = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    sy = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    scale = max(sx, sy)
    if not math.isfinite(scale) or scale == 0.0:
        return np.zeros_like(x, dtype=np.float64), 1.0
    if 1e-100 <= scale <= 1e100:
        return x - y, 1.0
    s2 = _pow2_scale(scale)
    return (x / s2) - (y / s2), s2


def _as_1d_float(values: Sequence[float] | np.ndarray, name: str = "values") -> np.ndarray:
    arr = _as_real_float_array(values, name, reject_bool=True).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def paired_wilcoxon_signed_rank(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test with signed rank-biserial correlation.

    Computes differences ``d = x - y`` and returns two-sided and one-sided
    p-values alongside the signed rank-biserial correlation
    ``r_rb = (W+ - W-) / (W+ + W-)`` in ``[-1, +1]``.
    """
    arr_x = _as_1d_float(x, "x")
    arr_y = _as_1d_float(y, "y")
    if arr_x.size != arr_y.size:
        raise ValueError(f"x and y must have equal length ({arr_x.size} != {arr_y.size})")

    diffs, diff_scale = _safe_paired_diff(arr_x, arr_y)
    n = int(diffs.size)
    nz = diffs[diffs != 0.0]
    n_nz = int(nz.size)

    if n_nz == 0:
        return {
            "n": n,
            "n_nonzero": 0,
            "statistic": 0.0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "p_two_sided": 1.0,
            "p_greater": 1.0,
            "p_one_sided_greater": 1.0,
            "p_less": 1.0,
            "r_rb": 0.0,
            "median_diff": 0.0,
            "mean_diff": 0.0,
        }

    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    total_rank = w_plus + w_minus
    r_rb = float(np.clip((w_plus - w_minus) / total_rank, -1.0, 1.0)) if total_rank > 0.0 else 0.0

    # Use exact method when small and no ties, auto otherwise (scipy>=1.14).
    res_two = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
    res_gt = stats.wilcoxon(diffs, alternative="greater", zero_method="wilcox")
    res_lt = stats.wilcoxon(diffs, alternative="less", zero_method="wilcox")
    med_diff_w = float(np.median(diffs))
    mean_diff_w = float(np.mean(diffs))
    p_greater = float(np.clip(res_gt.pvalue, 0.0, 1.0))
    # Superiority Holm uses one-sided p_greater clamped to 1.0 whenever mean_diff <= 0
    # or r_rb <= 0 (preserves superiority on sparse-tie winners where >=50% diffs == 0
    # while blocking inferior solvers from consuming top step-down Holm multipliers).
    p_one_sided_greater = 1.0 if (mean_diff_w <= 0.0 or r_rb <= 0.0) else p_greater
    if diff_scale == 1.0:
        med_diff = med_diff_w
        mean_diff = mean_diff_w
    else:
        med_diff = _rescale_finite(med_diff_w, diff_scale)
        mean_diff = _rescale_finite(mean_diff_w, diff_scale)

    return {
        "n": n,
        "n_nonzero": n_nz,
        "statistic": float(res_two.statistic),
        "w_plus": w_plus,
        "w_minus": w_minus,
        "p_two_sided": float(np.clip(res_two.pvalue, 0.0, 1.0)),
        "p_greater": p_greater,
        "p_one_sided_greater": p_one_sided_greater,
        "p_less": float(np.clip(res_lt.pvalue, 0.0, 1.0)),
        "r_rb": r_rb,
        "median_diff": med_diff,
        "mean_diff": mean_diff,
    }


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exact step-down Holm-Bonferroni FWER p-value adjustment."""
    p = _as_real_float_array(p_values, "p_values", reject_bool=True).ravel()
    m = p.size
    if m == 0:
        return np.array([], dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("p_values must be finite")
    if bool(np.any((p < 0.0) | (p > 1.0))):
        raise ValueError("p_values must be finite probabilities in [0.0, 1.0].")

    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    multipliers = np.arange(m, 0, -1, dtype=float)
    raw_adj = sorted_p * multipliers
    step_down = np.minimum(1.0, np.maximum.accumulate(raw_adj))

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = step_down
    return adjusted


def _safe_std(values: np.ndarray, *, ddof: int = 1) -> float:
    """Compute sample standard deviation without float64 squaring or mean overflow/underflow."""
    finite = values[np.isfinite(values)]
    if finite.size <= ddof:
        return 0.0
    v_scale = float(np.max(np.abs(finite)))
    if not math.isfinite(v_scale) or v_scale <= 0.0:
        return 0.0
    if 1e-100 <= v_scale <= 1e100:
        mean_val = float(np.mean(finite))
        dev = finite - mean_val
        scale = float(np.max(np.abs(dev)))
        if not math.isfinite(scale) or scale <= 0.0:
            return 0.0
        sd = float(scale * float(np.std(dev / scale, ddof=ddof)))
        return sd if math.isfinite(sd) else 0.0
    s2 = _pow2_scale(v_scale)
    vals_s = finite / s2
    mean_s = float(np.mean(vals_s))
    dev_s = vals_s - mean_s
    dev_scale = float(np.max(np.abs(dev_s)))
    if not math.isfinite(dev_scale) or dev_scale <= 0.0:
        return 0.0
    sd_s = dev_scale * float(np.std(dev_s / dev_scale, ddof=ddof))
    return _rescale_finite(sd_s, s2)


def _bca_from_boot_and_jack(
    point: float,
    boot_stats: np.ndarray,
    jack_stats: np.ndarray,
    alpha: float,
) -> tuple[float, float, float, float]:
    """Compute BCa (ci_low, ci_high, z0, a) from bootstrap and jackknife arrays."""
    finite_boot = boot_stats[np.isfinite(boot_stats)]
    if finite_boot.size < 2 or _is_constant_array(finite_boot):
        return point, point, 0.0, 0.0

    n_boot = finite_boot.size
    prop_less = float(np.mean(finite_boot < point))
    # Clamp strictly inside (0, 1) to guarantee finite z0.
    eps = 0.5 / (n_boot + 1.0)
    prop_less_clamped = float(np.clip(prop_less, eps, 1.0 - eps))
    z0 = float(stats.norm.ppf(prop_less_clamped))

    finite_jack = jack_stats[np.isfinite(jack_stats)]
    if finite_jack.size >= 2:
        jack_scale = float(np.max(np.abs(finite_jack)))
        if jack_scale > 0.0 and math.isfinite(jack_scale):
            if 1e-100 <= jack_scale <= 1e100:
                theta_dot = float(np.mean(finite_jack))
                diff = theta_dot - finite_jack
            else:
                jack_s = finite_jack / jack_scale
                theta_dot_s = float(np.mean(jack_s))
                diff = theta_dot_s - jack_s
            diff_scale = float(np.max(np.abs(diff)))
            if diff_scale > 0.0 and math.isfinite(diff_scale):
                diff_s = diff / diff_scale
                sum_sq = float(np.sum(diff_s**2))
                denom = 6.0 * (sum_sq**1.5)
                a_raw = float(np.sum(diff_s**3) / denom) if denom > 1e-15 else 0.0
                a = a_raw if math.isfinite(a_raw) else 0.0
            else:
                a = 0.0
        else:
            a = 0.0
    else:
        a = 0.0

    z_low = float(stats.norm.ppf(alpha / 2.0))
    z_high = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def _adj_quantile(z_alpha: float, fallback: float) -> float:
        denom_z = 1.0 - a * (z0 + z_alpha)
        if not math.isfinite(denom_z) or abs(denom_z) < 1e-12:
            return fallback
        q = float(stats.norm.cdf(z0 + (z0 + z_alpha) / denom_z))
        if not math.isfinite(q):
            return fallback
        return float(np.clip(q, 0.0, 1.0))

    q_low = _adj_quantile(z_low, alpha / 2.0)
    q_high = _adj_quantile(z_high, 1.0 - alpha / 2.0)
    if q_low > q_high:
        q_low, q_high = q_high, q_low

    ci_low = _safe_quantile_1d(finite_boot, q_low)
    ci_high = _safe_quantile_1d(finite_boot, q_high)
    if ci_low > ci_high:
        ci_low, ci_high = ci_high, ci_low
    return ci_low, ci_high, z0, a


def bca_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 4000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Exact Bias-Corrected and Accelerated (BCa) bootstrap confidence interval.

    Deterministic via ``seed``, safe on zero-variance or single-element arrays,
    and guaranteed to emit zero ``NaN`` or ``Inf`` values.

    Notes
    -----
    For small sample sizes (``n ≈ 12–20``) on strongly right-skewed distributions
    (e.g., Lognormal or Beta(0.5, 5)), 95% BCa CIs can mildly undercover by
    ~3–5 percentage points in the upper tail. Report paired Wilcoxon /
    rank-biserial statistics alongside BCa CIs for skewed metrics.
    """
    arr = _as_1d_float(values, "values")
    alpha = _validate_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)
    n_resamples = _validate_strict_int(n_resamples, "n_resamples", min_value=2)

    n = arr.size
    arr_scale = float(np.max(np.abs(arr)))
    use_homogeneous_scale = (
        arr_scale > 0.0
        and math.isfinite(arr_scale)
        and not (1e-100 <= arr_scale <= 1e100)
        and (stat_fn is np.mean or stat_fn is np.median)
    )
    scale_out = _pow2_scale(arr_scale) if use_homogeneous_scale else 1.0
    work_arr = (arr / scale_out) if use_homogeneous_scale else arr

    with np.errstate(over="ignore", invalid="ignore"):
        point_w = float(stat_fn(work_arr))
    if not math.isfinite(point_w):
        point_w = 0.0

    if n <= 1 or _is_constant_array(work_arr):
        point = _rescale_finite(point_w, scale_out) if use_homogeneous_scale else point_w
        return {
            "point": point,
            "ci_low": point,
            "ci_high": point,
            "se": 0.0,
            "z0": 0.0,
            "a": 0.0,
            "alpha": float(alpha),
            "n_resamples": int(n_resamples),
        }

    rng = np.random.default_rng(seed)

    if stat_fn is np.mean:
        boot_stats = np.empty(n_resamples, dtype=float)
        chunk = 1000
        for start in range(0, n_resamples, chunk):
            end = min(start + chunk, n_resamples)
            idx = rng.integers(0, n, size=(end - start, n))
            boot_stats[start:end] = work_arr[idx].mean(axis=1)
        jack_stats = (float(np.sum(work_arr)) - work_arr) / float(n - 1)
    else:
        boot_stats = np.empty(n_resamples, dtype=float)
        for b in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            boot_stats[b] = float(stat_fn(work_arr[idx]))
        jack_stats = np.empty(n, dtype=float)
        for i in range(n):
            jack_stats[i] = float(stat_fn(np.delete(work_arr, i)))

    ci_low_w, ci_high_w, z0, a = _bca_from_boot_and_jack(point_w, boot_stats, jack_stats, alpha)
    se_w = _safe_std(boot_stats, ddof=1)

    if use_homogeneous_scale:
        point = _rescale_finite(point_w, scale_out)
        ci_low = _rescale_finite(ci_low_w, scale_out)
        ci_high = _rescale_finite(ci_high_w, scale_out)
        se = _rescale_finite(se_w, scale_out)
    else:
        point = point_w
        ci_low = ci_low_w
        ci_high = ci_high_w
        se = se_w

    return {
        "point": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se": se,
        "z0": z0,
        "a": a,
        "alpha": float(alpha),
        "n_resamples": int(n_resamples),
    }


def cliffs_delta(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> float:
    """Non-parametric Cliff's delta effect size in ``[-1, +1]``.

    Computed in O((n_x + n_y) log(n_x + n_y)) via rank sum, exact with ties.
    Non-finite values (``NaN``/``Inf``) are filtered out cleanly before ranking.
    """
    arr_x = _as_real_float_array(x, "x", reject_bool=True).ravel()
    arr_y = _as_real_float_array(y, "y", reject_bool=True).ravel()
    arr_x = arr_x[np.isfinite(arr_x)]
    arr_y = arr_y[np.isfinite(arr_y)]
    nx, ny = arr_x.size, arr_y.size
    if nx == 0 or ny == 0:
        return 0.0
    combined = np.concatenate([arr_x, arr_y])
    ranks = stats.rankdata(combined)
    u_x = float(np.sum(ranks[:nx])) - nx * (nx + 1) / 2.0
    delta = (2.0 * u_x) / float(nx * ny) - 1.0
    return float(np.clip(delta, -1.0, 1.0)) if math.isfinite(delta) else 0.0


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> dict[str, float]:
    """Wilson score confidence interval for a binomial proportion k / n."""
    k = _validate_strict_int(k, "k", min_value=0)
    n = _validate_strict_int(n, "n", min_value=0)
    if k > n:
        raise ValueError(f"Invalid counts k={k}, n={n}")
    alpha = _validate_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)
    if n == 0:
        return {
            "proportion": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "k": 0,
            "n": 0,
            "alpha": float(alpha),
        }

    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p_hat = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p_hat + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * float(n))) / float(n))) / denom
    return {
        "proportion": p_hat,
        "ci_low": 0.0 if k == 0 else float(max(0.0, center - half)),
        "ci_high": 1.0 if k == n else float(min(1.0, center + half)),
        "k": int(k),
        "n": int(n),
        "alpha": float(alpha),
    }


def tost_rope_equivalence(
    diff_auroc: Sequence[float] | np.ndarray,
    diff_prauc: Sequence[float] | np.ndarray,
    rope_auroc: float = 0.04,
    rope_prauc: float = 0.03,
    n_resamples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Formal TOST / ROPE equivalence test per Evaluation Protocol §6.3.

    Checks:
    - 90% BCa CI of ``diff_auroc`` is strictly inside ``[-rope_auroc, +rope_auroc]``
    - 90% BCa CI of ``diff_prauc`` is strictly inside ``[-rope_prauc, +rope_prauc]``
    - One-sided 95% BCa LCL of ``diff_prauc`` (identical to 90% CI lower bound) >= ``-rope_prauc``
    """
    for r_name, r_val in (("rope_auroc", rope_auroc), ("rope_prauc", rope_prauc)):
        if isinstance(r_val, (bool, np.bool_)) or not isinstance(r_val, (int, float, np.integer, np.floating)):
            raise ValueError(f"{r_name} must be a finite non-negative number, got {r_val!r}.")
        rf = float(r_val)
        if not math.isfinite(rf) or rf < 0.0:
            raise ValueError(f"{r_name} must be finite and >= 0, got {r_val!r}.")
    rope_auroc = float(rope_auroc)
    rope_prauc = float(rope_prauc)

    auroc_ci90 = bca_bootstrap_ci(diff_auroc, stat_fn=np.mean, n_resamples=n_resamples, alpha=0.10, seed=seed)
    prauc_ci90 = bca_bootstrap_ci(diff_prauc, stat_fn=np.mean, n_resamples=n_resamples, alpha=0.10, seed=seed + 1)

    auroc_equiv = (auroc_ci90["ci_low"] >= -rope_auroc) and (auroc_ci90["ci_high"] <= rope_auroc)
    prauc_equiv = (prauc_ci90["ci_low"] >= -rope_prauc) and (prauc_ci90["ci_high"] <= rope_prauc)
    prauc_lcl_95 = float(prauc_ci90["ci_low"])
    prauc_noninferior = prauc_lcl_95 >= -rope_prauc
    both_equiv = bool(auroc_equiv and prauc_equiv)

    return {
        "equivalent": both_equiv,
        "auroc_equivalent": bool(auroc_equiv),
        "prauc_equivalent": bool(prauc_equiv),
        "prauc_noninferior_95": bool(prauc_noninferior),
        "prauc_lcl_95": prauc_lcl_95,
        "rope_auroc": float(rope_auroc),
        "rope_prauc": float(rope_prauc),
        "auroc_ci90": auroc_ci90,
        "prauc_ci90": prauc_ci90,
    }


def bayesian_signed_rank_rope(
    diffs: Sequence[float] | np.ndarray,
    *,
    rope: tuple[float, float] = (-0.03, 0.03),
    prior_strength: float = 0.5,
    n_mc_samples: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    """Benavoli et al. (2017) Bayesian signed-rank test with Dirichlet-process prior.

    Draws Dirichlet weights ``w ~ Dir([prior_strength, 1, ..., 1])`` over the pseudopoint
    ``z_0 = 0.0`` and observed paired differences ``diffs = candidate - baseline``, and
    integrates exact pairwise-average probabilities:
    ``P(candidate > baseline)``, ``P(ROPE)``, and ``P(baseline > candidate)`` summing to 1.0.
    """
    arr = _as_1d_float(diffs, "diffs")
    if not isinstance(rope, (tuple, list)) or len(rope) != 2:
        raise ValueError(f"Invalid ROPE {rope!r}: must be a pair of finite real numbers.")
    rope_lo = _validate_finite_float(rope[0], "ROPE[0]")
    rope_hi = _validate_finite_float(rope[1], "ROPE[1]")
    if rope_lo > rope_hi:
        raise ValueError(f"Invalid ROPE ({rope_lo}, {rope_hi}): bounds must be finite with lower <= upper.")
    prior_val = _validate_finite_float(prior_strength, "prior_strength", min_value=0.0, strict_low=True)
    n_mc_samples = _validate_strict_int(n_mc_samples, "n_mc_samples", min_value=1)

    n = int(arr.size)
    z = np.concatenate(([0.0], arr))  # shape (n + 1,)
    half_z = 0.5 * z
    pair_means = half_z[:, None] + half_z[None, :]
    mask_right = (pair_means > rope_hi).astype(np.float64)
    mask_left = (pair_means < rope_lo).astype(np.float64)
    mask_rope = ((pair_means >= rope_lo) & (pair_means <= rope_hi)).astype(np.float64)

    alpha_vec = np.ones(n + 1, dtype=np.float64)
    alpha_vec[0] = prior_val

    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(alpha_vec, size=int(n_mc_samples))  # (S, n + 1)

    p_right_draws = np.einsum("si,ij,sj->s", weights, mask_right, weights)
    p_rope_draws = np.einsum("si,ij,sj->s", weights, mask_rope, weights)
    p_left_draws = np.einsum("si,ij,sj->s", weights, mask_left, weights)

    # Posterior simplex expectation (matches Benavoli 2017 posterior probability of each region)
    # Classify each Dirichlet draw by its argmax region AND report expected probability mass
    stacked = np.column_stack((p_left_draws, p_rope_draws, p_right_draws))
    winners = np.argmax(stacked, axis=1)
    p_left = float(np.mean(winners == 0))
    p_rope = float(np.mean(winners == 1))
    p_right = float(np.mean(winners == 2))
    total = p_left + p_rope + p_right
    if total > 0.0:
        p_left /= total
        p_rope /= total
        p_right /= total

    return {
        "p_candidate_greater": float(p_right),
        "p_rope": float(p_rope),
        "p_baseline_greater": float(p_left),
        "mean_mass_candidate_greater": float(np.mean(p_right_draws)),
        "mean_mass_rope": float(np.mean(p_rope_draws)),
        "mean_mass_baseline_greater": float(np.mean(p_left_draws)),
        "rope_low": rope_lo,
        "rope_high": rope_hi,
        "prior_strength": prior_val,
        "n": float(n),
    }


def bootstrap_rank1_stability(
    score_matrix: Sequence[Sequence[float]] | np.ndarray,
    solver_names: Sequence[str] | None = None,
    *,
    n_resamples: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    """Wiesenfarth et al. (2021) ``challengeR`` task-level bootstrap ``P(rank=1)`` stability.

    Parameters
    ----------
    score_matrix:
        2D array of shape ``(n_solvers, n_targets)`` containing paired target scores.
    solver_names:
        Optional solver names of length ``n_solvers``.
    """
    mat = _as_real_float_array(score_matrix, "score_matrix", reject_bool=True)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"score_matrix must be non-empty 2D (n_solvers, n_targets), got {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("score_matrix contains non-finite values.")
    n_solvers, n_targets = mat.shape
    names = [str(s) for s in solver_names] if solver_names is not None else [f"solver_{i}" for i in range(n_solvers)]
    if len(names) != n_solvers:
        raise ValueError(f"solver_names length ({len(names)}) != n_solvers ({n_solvers}).")
    if len(set(names)) != len(names):
        dups = sorted({nm for nm in names if names.count(nm) > 1})
        raise ValueError(f"solver_names must be unique (duplicate names detected: {dups}).")
    n_resamples = _validate_strict_int(n_resamples, "n_resamples", min_value=1)

    mat_scale = float(np.max(np.abs(mat)))
    if not math.isfinite(mat_scale) or mat_scale == 0.0:
        equal_p = 1.0 / float(n_solvers)
        return {names[i]: float(equal_p) for i in range(n_solvers)}

    if 1e-100 <= mat_scale <= 1e100:
        work_mat = mat
        tie_tol = 1e-12 * mat_scale
    else:
        work_mat = mat / mat_scale
        tie_tol = 1e-12

    rng = np.random.default_rng(seed)
    counts = np.zeros(n_solvers, dtype=np.float64)
    chunk = 1000
    for start in range(0, int(n_resamples), chunk):
        b = min(chunk, int(n_resamples) - start)
        idx = rng.integers(0, n_targets, size=(b, n_targets))
        # (n_solvers, b, n_targets) -> mean over targets -> (n_solvers, b)
        boot_means = work_mat[:, idx].mean(axis=2)
        max_vals = boot_means.max(axis=0, keepdims=True)
        is_top = np.abs(boot_means - max_vals) <= tie_tol
        tie_counts = np.maximum(is_top.sum(axis=0, keepdims=True), 1)
        counts += (is_top / tie_counts).sum(axis=1)

    probs = counts / float(n_resamples)
    return {names[i]: float(probs[i]) for i in range(n_solvers)}


def _of_type1_error(c_of: float, k_max: int, n_quad: int = 80) -> float:
    """Exact two-sided Type I error for O'Brien-Fleming boundary constant ``c_of``.

    Uses recursive Gauss-Legendre quadrature over the Brownian-motion increments
    ``B(t_k)`` at equally spaced information fractions ``t_k = k / k_max``.
    """
    if k_max == 1:
        return float(2.0 * stats.norm.sf(c_of))

    # For equally spaced looks t_k = k / k_max, the standardized statistic is
    # Z_k = B(t_k) / sqrt(t_k). The O'Brien-Fleming boundary |Z_k| <= c_of / sqrt(t_k)
    # is equivalent to |B(t_k)| <= c_of for all k = 1, ..., k_max!
    # The increment variance per look is dt = 1 / k_max, std = sqrt(dt).
    dt = 1.0 / float(k_max)
    sigma = math.sqrt(dt)

    # Gauss-Legendre nodes & weights on [-c_of, +c_of].
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    grid = c_of * xi  # shape (n_quad,)
    weights = c_of * wi  # shape (n_quad,)

    # Stage 1 density f_1(x) = N(x; 0, sigma^2) on [-c_of, c_of].
    density = stats.norm.pdf(grid, loc=0.0, scale=sigma)

    # Transition kernel K(x_new, x_old) = N(x_new - x_old; 0, sigma^2).
    diff = grid[:, None] - grid[None, :]
    kernel = stats.norm.pdf(diff, loc=0.0, scale=sigma)

    for _ in range(1, k_max):
        density = kernel @ (weights * density)

    survival_prob = float(np.sum(weights * density))
    return float(np.clip(1.0 - survival_prob, 0.0, 1.0))


def obrien_fleming_boundaries(k_max: int = 2, alpha: float = 0.05) -> dict[str, Any]:
    """Exact two-sided O'Brien-Fleming group sequential boundaries.

    For ``k_max=2, alpha=0.05``, yields exact nominal boundaries
    ``p1 ≈ 0.005166``, ``p2 ≈ 0.047993`` (``z1 ≈ 2.7965``, ``z2 ≈ 1.9774``).
    """
    k_max = _validate_strict_int(k_max, "k_max", min_value=1)
    alpha = _validate_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)

    if k_max == 1:
        c_of = float(stats.norm.ppf(1.0 - alpha / 2.0))
    else:
        lo = float(stats.norm.ppf(1.0 - alpha / 2.0))
        hi = float(stats.norm.ppf(1.0 - alpha / (2.0 * k_max))) + 1.0
        c_of = float(
            optimize.brentq(
                lambda c: _of_type1_error(c, k_max) - alpha,
                lo,
                hi,
                xtol=1e-10,
                rtol=1e-10,
            )
        )

    info_fractions = [float(k) / float(k_max) for k in range(1, k_max + 1)]
    z_bounds = [float(c_of / math.sqrt(t)) for t in info_fractions]
    p_bounds = [float(2.0 * stats.norm.sf(z)) for z in z_bounds]

    return {
        "k_max": int(k_max),
        "alpha": float(alpha),
        "c_of": c_of,
        "info_fractions": info_fractions,
        "z_boundaries": z_bounds,
        "p_boundaries": p_bounds,
    }


def _build_spatial_blocks(
    ca_coords: np.ndarray,
    block_radius: float,
    residue_keys: Sequence[str] | None = None,
) -> list[np.ndarray]:
    """Deterministically partition residues into disjoint spatial blocks of radius <= block_radius.

    Uses canonical residue-key ordering (or rounded coordinate lex ordering when
    ``residue_keys`` is omitted) so the partition is strictly invariant to input
    residue-order permutations.
    """
    n = ca_coords.shape[0]
    if residue_keys is not None:
        if len(residue_keys) != n:
            raise ValueError(f"residue_keys length {len(residue_keys)} != N={n}")
        canon_order = sorted(range(n), key=lambda i: str(residue_keys[i]))
    else:
        canon_order = sorted(
            range(n),
            key=lambda i: (
                round(float(ca_coords[i, 0]), 6),
                round(float(ca_coords[i, 1]), 6),
                round(float(ca_coords[i, 2]), 6),
            ),
        )
    canon_rank = np.empty(n, dtype=np.int64)
    for r, idx in enumerate(canon_order):
        canon_rank[idx] = r

    assigned = np.zeros(n, dtype=bool)
    blocks: list[np.ndarray] = []
    r_val = float(block_radius)
    coord_scale = float(np.max(np.abs(ca_coords))) if ca_coords.size > 0 else 0.0
    use_scale = coord_scale > 0.0 and math.isfinite(coord_scale) and not (1e-100 <= coord_scale <= 1e100)
    coords_work = (ca_coords / coord_scale) if use_scale else ca_coords
    with np.errstate(over="ignore"):
        r_work = (r_val / coord_scale) if use_scale else r_val

    for i in canon_order:
        if assigned[i]:
            continue
        diff = coords_work - coords_work[i]
        dists = np.linalg.norm(diff, axis=1)
        members = np.where((~assigned) & (dists <= r_work))[0]
        # Order members canonically so downstream metric_fn sees permutation-invariant order.
        members = members[np.argsort(canon_rank[members], kind="mergesort")]
        assigned[members] = True
        blocks.append(members)
    return blocks


def spatial_block_bootstrap_ci(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    ca_coords: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    block_radius: float = 8.0,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    residue_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Spatial-block BCa bootstrap CI for single-protein Tier 3 UQ (§6.5).

    Partitions residues into disjoint spatial blocks of radius ``block_radius``
    (default ``8.0 Å``; consider ``12.0–16.0 Å`` when residue scores exhibit
    ``~8 Å`` spatial smoothing correlation lengths), resamples blocks with
    replacement, and computes a BCa confidence interval with leave-one-block-out
    jackknife acceleration.
    """
    alpha = _validate_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)
    block_radius = _validate_finite_float(block_radius, "block_radius", min_value=0.0, strict_low=True)
    n_resamples = _validate_strict_int(n_resamples, "n_resamples", min_value=2)

    arr_scores = _as_1d_float(scores, "scores")
    raw_labels = np.asarray(labels)
    if np.iscomplexobj(raw_labels):
        raise ValueError("labels must contain real finite exact integer values (not complex).")
    if np.issubdtype(raw_labels.dtype, np.integer) or np.issubdtype(raw_labels.dtype, np.bool_):
        arr_labels = raw_labels.astype(int).ravel()
    elif np.issubdtype(raw_labels.dtype, np.floating):
        flat_f = raw_labels.astype(np.float64).ravel()
        if not np.all(np.isfinite(flat_f)):
            raise ValueError("labels must contain only finite exact integer values (no NaN/Inf).")
        if not np.all(np.floor(flat_f) == flat_f) or bool(np.any(np.abs(flat_f) > float(1 << 53))):
            raise ValueError("labels must contain exact finite integer values.")
        arr_labels = flat_f.astype(int)
    elif raw_labels.dtype == object:
        parsed_labels: list[int] = []
        for item in raw_labels.flat:
            if isinstance(item, (bool, np.bool_, int, np.integer)):
                parsed_labels.append(int(item))
            elif isinstance(item, (float, np.floating)):
                fv = float(item)
                if not math.isfinite(fv) or math.floor(fv) != fv or abs(fv) > float(1 << 53):
                    raise ValueError("labels must contain exact finite integer values.")
                parsed_labels.append(int(fv))
            else:
                raise ValueError(f"labels must contain exact finite integer values, not {type(item).__name__}.")
        arr_labels = np.asarray(parsed_labels, dtype=int)
    else:
        raise ValueError(f"labels must contain exact finite integer values, not dtype {raw_labels.dtype}.")
    coords = _as_real_float_array(ca_coords, "ca_coords", reject_bool=True)

    n = arr_scores.size
    if arr_labels.size != n or coords.shape != (n, 3):
        raise ValueError(
            f"Shape mismatch: scores={arr_scores.shape}, labels={arr_labels.shape}, ca_coords={coords.shape}"
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("ca_coords must contain only finite values (no NaN/Inf).")

    point = float(metric_fn(arr_scores, arr_labels))
    if not np.isfinite(point):
        point = 0.0

    blocks = _build_spatial_blocks(coords, block_radius, residue_keys=residue_keys)
    n_blocks = len(blocks)
    if n_blocks <= 1:
        return {
            "point": point,
            "ci_low": point,
            "ci_high": point,
            "se": 0.0,
            "n_blocks": n_blocks,
            "n_valid_resamples": 0,
            "block_radius_A": float(block_radius),
            "alpha": float(alpha),
        }

    def _eval_subset(idx: np.ndarray) -> float | None:
        y_sub = arr_labels[idx]
        if np.unique(y_sub).size < 2:
            return None
        try:
            val = float(metric_fn(arr_scores[idx], y_sub))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            return None
        return val if np.isfinite(val) else None

    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_resamples):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[b] for b in chosen])
        val = _eval_subset(idx)
        if val is not None:
            boot_vals.append(val)

    jack_vals: list[float] = []
    for b_omit in range(n_blocks):
        idx = np.concatenate([blocks[b] for b in range(n_blocks) if b != b_omit])
        val = _eval_subset(idx)
        if val is not None:
            jack_vals.append(val)

    boot_arr = np.asarray(boot_vals, dtype=float)
    jack_arr = np.asarray(jack_vals, dtype=float)

    if boot_arr.size < 2:
        ci_low, ci_high, z0, a = point, point, 0.0, 0.0
        se = 0.0
    else:
        ci_low, ci_high, z0, a = _bca_from_boot_and_jack(point, boot_arr, jack_arr, alpha)
        se = _safe_std(boot_arr, ddof=1)

    return {
        "point": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se": se,
        "z0": z0,
        "a": a,
        "n_blocks": n_blocks,
        "n_valid_resamples": int(boot_arr.size),
        "block_radius_A": float(block_radius),
        "alpha": float(alpha),
    }


def coordinate_jitter_ensemble(
    ca_coords: np.ndarray,
    sigma_A: float = 1.0,
    n_draws: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic Gaussian Cα coordinate-jitter ensemble for low-res EM UQ (§6.5)."""
    coords = _as_real_float_array(ca_coords, "ca_coords", reject_bool=True)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"ca_coords must have shape (N, 3), got {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("ca_coords contains non-finite values.")
    sigma_val = _validate_finite_float(sigma_A, "sigma_A", min_value=0.0)
    n_draws = _validate_strict_int(n_draws, "n_draws", min_value=1)

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma_val, size=(int(n_draws), coords.shape[0], 3))
    return coords[None, :, :] + noise


def _stratified_ipw_bca_ci(
    stratum_diffs: list[np.ndarray],
    n_resamples: int = 4000,
    alpha: float = 0.05,
    seed: int = 243,
) -> dict[str, float]:
    """Compute BCa CI for the equal-weight (IPW) mean across strata."""
    valid_arrays = [
        _as_real_float_array(d, "stratum_diffs", reject_bool=True).ravel() for d in stratum_diffs if len(d) > 0
    ]
    k_strata = len(valid_arrays)
    if k_strata == 0:
        return {
            "point": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "se": 0.0,
            "z0": 0.0,
            "a": 0.0,
            "alpha": float(alpha),
            "n_resamples": int(n_resamples),
        }

    arr_scale = max(float(np.max(np.abs(a))) for a in valid_arrays)
    if not math.isfinite(arr_scale) or arr_scale == 0.0:
        return {
            "point": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "se": 0.0,
            "z0": 0.0,
            "a": 0.0,
            "alpha": float(alpha),
            "n_resamples": int(n_resamples),
        }

    use_scale = not (1e-100 <= arr_scale <= 1e100)
    scale_out = _pow2_scale(arr_scale) if use_scale else 1.0
    work_arrays = [a / scale_out for a in valid_arrays] if use_scale else valid_arrays

    stratum_means = [float(np.mean(arr)) for arr in work_arrays]
    point_w = float(np.mean(stratum_means))

    if all(arr.size <= 1 or _is_constant_array(arr) for arr in work_arrays):
        point = _rescale_finite(point_w, scale_out) if use_scale else point_w
        return {
            "point": point,
            "ci_low": point,
            "ci_high": point,
            "se": 0.0,
            "z0": 0.0,
            "a": 0.0,
            "alpha": float(alpha),
            "n_resamples": int(n_resamples),
        }

    rng = np.random.default_rng(seed)
    boot_stats = np.zeros(n_resamples, dtype=float)
    chunk = 1000
    for arr in work_arrays:
        ns = arr.size
        if ns == 1:
            boot_stats += float(arr[0])
        else:
            for start in range(0, n_resamples, chunk):
                end = min(start + chunk, n_resamples)
                idx = rng.integers(0, ns, size=(end - start, ns))
                boot_stats[start:end] += arr[idx].mean(axis=1)
    boot_stats /= float(k_strata)

    jack_list: list[float] = []
    sum_means = float(sum(stratum_means))
    for s_idx, arr in enumerate(work_arrays):
        ns = arr.size
        if ns < 2:
            continue
        other_sum = sum_means - stratum_means[s_idx]
        loo_means = (float(np.sum(arr)) - arr) / float(ns - 1)
        jack_list.extend(((other_sum + loo_means) / float(k_strata)).tolist())
    jack_stats = np.asarray(jack_list, dtype=float)

    ci_low_w, ci_high_w, z0, a = _bca_from_boot_and_jack(point_w, boot_stats, jack_stats, alpha)
    se_w = _safe_std(boot_stats, ddof=1)
    if use_scale:
        point = _rescale_finite(point_w, scale_out)
        ci_low = _rescale_finite(ci_low_w, scale_out)
        ci_high = _rescale_finite(ci_high_w, scale_out)
        se = _rescale_finite(se_w, scale_out)
    else:
        point = point_w
        ci_low = ci_low_w
        ci_high = ci_high_w
        se = se_w
    return {
        "point": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se": se,
        "z0": z0,
        "a": a,
        "alpha": float(alpha),
        "n_resamples": int(n_resamples),
    }


def _bca_bootstrap_ci_from_scaled_diffs(
    diffs_work: np.ndarray,
    diff_scale: float,
    *,
    n_resamples: int,
    alpha: float,
    seed: int,
) -> dict[str, float]:
    """Run ``bca_bootstrap_ci`` on scaled paired differences and rescale display fields safely."""
    bca = bca_bootstrap_ci(diffs_work, stat_fn=np.mean, n_resamples=n_resamples, alpha=alpha, seed=seed)
    if diff_scale == 1.0:
        return bca
    return {
        **bca,
        "point": _rescale_finite(bca["point"], diff_scale),
        "ci_low": _rescale_finite(bca["ci_low"], diff_scale),
        "ci_high": _rescale_finite(bca["ci_high"], diff_scale),
        "se": _rescale_finite(bca["se"], diff_scale),
    }


def evaluate_strict_and_gate(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    strata: Sequence[str] | None = None,
    p_holm: float | None = None,
    all_family_p_values: Sequence[float] | None = None,
    family_index: int = 0,
    min_practical_delta: float = 0.03,
    min_r_rb: float = 0.45,
    alpha: float = 0.05,
    n_resamples: int = 4000,
    seed: int = 42,
    max_stratum_regression: float = 0.03,
    enforce_stratum_guard: bool = True,
) -> dict[str, Any]:
    """Evaluate the Strict AND superiority gate with blocking IPW stratum guard (§6.3, Protocol v3.5).

    A superiority claim passes ONLY IF ALL core conditions hold simultaneously:
    1. ``p_holm < alpha``
    2. ``mean(scores_a - scores_b) >= min_practical_delta``
    3. Signed rank-biserial correlation ``r_rb >= min_r_rb``
    4. 95% BCa bootstrap CI lower bound ``> 0.0``

    When ``strata`` is supplied and ``enforce_stratum_guard=True`` (default), three
    stratum-balance conditions are ALSO blocking:
    5. ``pass_no_stratum_cancellation`` (no opposite-sign preformed vs. cryptic cancellation)
    6. ``pass_ipw_positive`` (50/50 IPW balanced-stratum mean ``> 0.0``)
    7. ``pass_stratum_non_regression`` (``min_stratum_mean >= -max_stratum_regression``)
    """
    alpha = _validate_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)
    n_resamples = _validate_strict_int(n_resamples, "n_resamples", min_value=2)
    family_index = _validate_strict_int(family_index, "family_index", min_value=0)
    min_practical_delta = _validate_finite_float(min_practical_delta, "min_practical_delta")
    min_r_rb = _validate_finite_float(min_r_rb, "min_r_rb", min_value=-1.0, max_value=1.0)
    max_stratum_regression = _validate_finite_float(max_stratum_regression, "max_stratum_regression", min_value=0.0)

    arr_a = _as_1d_float(scores_a, "scores_a")
    arr_b = _as_1d_float(scores_b, "scores_b")
    if arr_a.size != arr_b.size:
        raise ValueError(f"scores_a and scores_b must have equal length ({arr_a.size} != {arr_b.size})")

    diffs_work, diff_scale = _safe_paired_diff(arr_a, arr_b)
    wilcox = paired_wilcoxon_signed_rank(arr_a, arr_b)
    bca = _bca_bootstrap_ci_from_scaled_diffs(diffs_work, diff_scale, n_resamples=n_resamples, alpha=alpha, seed=seed)

    if p_holm is None:
        if all_family_p_values is not None:
            adj = holm_bonferroni(all_family_p_values)
            if family_index >= len(adj):
                raise ValueError(
                    f"family_index ({family_index}) out of range for all_family_p_values of length {len(adj)}."
                )
            resolved_p_holm = float(adj[family_index])
        else:
            resolved_p_holm = float(wilcox["p_one_sided_greater"])
    else:
        resolved_p_holm = _validate_finite_float(p_holm, "p_holm", min_value=0.0, max_value=1.0)

    pass_p_holm = bool(resolved_p_holm < alpha)
    pass_practical_delta = bool(bca["point"] >= min_practical_delta)
    pass_r_rb = bool(wilcox["r_rb"] >= min_r_rb)
    pass_bca_lcl = bool(bca["ci_low"] > 0.0)
    passed = bool(pass_p_holm and pass_practical_delta and pass_r_rb and pass_bca_lcl)

    stratum_summaries: dict[str, dict[str, Any]] = {}
    opposite_sign_cancellation = False
    ipw_mean_diff: float | None = None
    ipw_bca_ci: dict[str, float] | None = None
    min_stratum_mean: float | None = None
    pass_no_stratum_cancellation = True
    pass_ipw_positive = True
    pass_stratum_non_regression = True

    if strata is not None:
        strata_arr = np.asarray(list(strata), dtype=object)
        if strata_arr.size != arr_a.size:
            raise ValueError(f"strata length ({strata_arr.size}) != scores length ({arr_a.size})")
        unique_strata = sorted({str(s) for s in strata_arr})
        stratum_diff_map: dict[str, np.ndarray] = {}
        for idx_s, name in enumerate(unique_strata):
            mask = np.array([str(s) == name for s in strata_arr], dtype=bool)
            sub_a = arr_a[mask]
            sub_b = arr_b[mask]
            sub_d_work, sub_d_scale = _safe_paired_diff(sub_a, sub_b)
            stratum_diff_map[name] = _rescale_finite_array(sub_d_work, sub_d_scale)
            sub_w = paired_wilcoxon_signed_rank(sub_a, sub_b)
            sub_bca = _bca_bootstrap_ci_from_scaled_diffs(
                sub_d_work,
                sub_d_scale,
                n_resamples=n_resamples,
                alpha=alpha,
                seed=seed + 101 + idx_s,
            )
            stratum_summaries[name] = {
                "n": int(sub_a.size),
                "mean_diff": float(sub_bca["point"]),
                "median_diff": float(sub_w["median_diff"]),
                "r_rb": float(sub_w["r_rb"]),
                "p_two_sided": float(sub_w["p_two_sided"]),
                "bca_ci_low": float(sub_bca["ci_low"]),
                "bca_ci_high": float(sub_bca["ci_high"]),
            }

        reg_tol = float(max_stratum_regression)
        if "preformed" in stratum_summaries and "cryptic" in stratum_summaries:
            m_pre = stratum_summaries["preformed"]["mean_diff"]
            m_cry = stratum_summaries["cryptic"]["mean_diff"]
            opposite_sign_cancellation = bool((m_pre > 0.0 and m_cry < -reg_tol) or (m_cry > 0.0 and m_pre < -reg_tol))
            ipw_keys = ["preformed", "cryptic"]
        else:
            all_means = [stratum_summaries[k]["mean_diff"] for k in unique_strata]
            opposite_sign_cancellation = bool(
                len(all_means) >= 2 and any(m > 0.0 for m in all_means) and any(m < -reg_tol for m in all_means)
            )
            ipw_keys = unique_strata

        ipw_mean_diff = _safe_mean_1d([stratum_summaries[k]["mean_diff"] for k in ipw_keys])
        ipw_bca_ci = _stratified_ipw_bca_ci(
            [stratum_diff_map[k] for k in ipw_keys],
            n_resamples=n_resamples,
            alpha=alpha,
            seed=seed + 201,
        )
        min_stratum_mean = float(min(stratum_summaries[k]["mean_diff"] for k in unique_strata))
        pass_no_stratum_cancellation = bool(not opposite_sign_cancellation)
        pass_ipw_positive = bool(ipw_mean_diff > 0.0)
        pass_stratum_non_regression = bool(min_stratum_mean >= -float(max_stratum_regression))

        if enforce_stratum_guard:
            passed = bool(passed and pass_no_stratum_cancellation and pass_ipw_positive and pass_stratum_non_regression)

    return {
        "passed": passed,
        "criteria": {
            "pass_p_holm": pass_p_holm,
            "pass_practical_delta": pass_practical_delta,
            "pass_r_rb": pass_r_rb,
            "pass_bca_lcl": pass_bca_lcl,
            "pass_no_stratum_cancellation": pass_no_stratum_cancellation,
            "pass_ipw_positive": pass_ipw_positive,
            "pass_stratum_non_regression": pass_stratum_non_regression,
        },
        "thresholds": {
            "alpha": float(alpha),
            "min_practical_delta": float(min_practical_delta),
            "min_r_rb": float(min_r_rb),
            "max_stratum_regression": float(max_stratum_regression),
            "enforce_stratum_guard": bool(enforce_stratum_guard),
        },
        "p_holm": resolved_p_holm,
        "mean_diff": float(bca["point"]),
        "median_diff": float(wilcox["median_diff"]),
        "r_rb": float(wilcox["r_rb"]),
        "wilcoxon": wilcox,
        "bca_ci": bca,
        "strata": stratum_summaries,
        "opposite_sign_cancellation": opposite_sign_cancellation,
        "ipw_mean_diff": ipw_mean_diff,
        "ipw_bca_ci": ipw_bca_ci,
        "min_stratum_mean": min_stratum_mean,
    }


def prevalence_neutrality_nonparametric_check(
    diffs: Sequence[float] | np.ndarray,
    pi_values: Sequence[float] | np.ndarray,
    n_dist_values: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    max_stratum_regression: float = 0.03,
    n_resamples: int = 4000,
    seed: int = 42,
    precomputed_bca: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Nonparametric prevalence-neutrality check immune to skewness & R^2 shrinkage paradoxes (Protocol v3.5).

    Replaces the deprecated parametric centered-OLS check (which suffered a reverse-incentive
    paradox where *less* prevalence confounding produced higher residual variance and failed
    Student-t CIs on skewed positive deltas).

    Computes:
    1. Exact Spearman rank correlations ``rho(diff_i, log(pi_p))`` and
       ``rho(diff_i, log(N_dist))`` with two-sided p-values.
    2. Median-split prevalence-stratified mean deltas (``low_prevalence_mean_diff`` for the
       harder ``pi <= median(pi)`` half and ``high_prevalence_mean_diff`` for ``pi > median(pi)``).
    3. Full-diff BCa bootstrap CI (``n_resamples=4000``).

    Passes iff ``n >= 4``, ``mean(diffs) > 0``, ``bca_ci_low > 0.0``, AND non-regression on the
    harder low-prevalence half (``low_prevalence_mean_diff >= -max_stratum_regression``).
    """
    y = _as_1d_float(diffs, "diffs")
    pi = _as_1d_float(pi_values, "pi_values")
    n_dist = _as_1d_float(n_dist_values, "n_dist_values")
    if not (y.size == pi.size == n_dist.size):
        raise ValueError(f"Length mismatch: diffs={y.size}, pi_values={pi.size}, n_dist_values={n_dist.size}")
    alpha = _validate_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)
    max_stratum_regression = _validate_finite_float(max_stratum_regression, "max_stratum_regression", min_value=0.0)
    n_resamples = _validate_strict_int(n_resamples, "n_resamples", min_value=2)
    if np.any(pi <= 0.0) or np.any(n_dist <= 0.0):
        raise ValueError("pi_values and n_dist_values must be strictly positive")

    n = int(y.size)
    log_pi = np.log(pi)
    log_n = np.log(n_dist)

    def _safe_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        if a.size < 3 or _is_constant_array(a, rel_tol=1e-15) or _is_constant_array(b, rel_tol=1e-15):
            return 0.0, 1.0
        res = stats.spearmanr(a, b)
        rho = float(res.statistic)
        pval = float(res.pvalue)
        return (
            float(np.clip(rho, -1.0, 1.0)) if math.isfinite(rho) else 0.0,
            float(np.clip(pval, 0.0, 1.0)) if math.isfinite(pval) else 1.0,
        )

    rho_log_pi, p_log_pi = _safe_spearman(y, log_pi)
    rho_log_n, p_log_n = _safe_spearman(y, log_n)

    median_pi = _safe_median_1d(pi)
    low_mask = pi <= median_pi
    high_mask = pi > median_pi
    if not np.any(high_mask):
        low_mean = _safe_mean_1d(y)
        high_mean = low_mean
        n_low = n
        n_high = 0
    else:
        low_mean = _safe_mean_1d(y[low_mask])
        high_mean = _safe_mean_1d(y[high_mask])
        n_low = int(np.sum(low_mask))
        n_high = int(np.sum(high_mask))

    bca = (
        dict(precomputed_bca)
        if precomputed_bca is not None
        else bca_bootstrap_ci(y, stat_fn=np.mean, n_resamples=n_resamples, alpha=alpha, seed=seed)
    )
    pass_bca_lcl_positive = bool(bca["point"] > 0.0 and bca["ci_low"] > 0.0)
    pass_low_prev_non_regression = bool(low_mean >= -float(max_stratum_regression))
    low_n_warning = bool(n < 10)
    prevalence_bias_warning = bool(rho_log_pi > 0.5 and p_log_pi < 0.05)
    prevalence_neutral_pass = bool(n >= 4 and pass_bca_lcl_positive and pass_low_prev_non_regression)

    return {
        "method": "nonparametric_spearman_and_median_split",
        "n": n,
        "alpha": float(alpha),
        "max_stratum_regression": float(max_stratum_regression),
        "mean_diff": float(bca["point"]),
        "bca_ci_low": float(bca["ci_low"]),
        "bca_ci_high": float(bca["ci_high"]),
        "bca_ci": bca,
        "spearman_rho_log_pi": rho_log_pi,
        "spearman_p_log_pi": p_log_pi,
        "spearman_rho_log_n_dist": rho_log_n,
        "spearman_p_log_n_dist": p_log_n,
        "median_pi": median_pi,
        "n_low_prevalence": n_low,
        "n_high_prevalence": n_high,
        "low_prevalence_mean_diff": low_mean,
        "high_prevalence_mean_diff": high_mean,
        "pass_bca_lcl_positive": pass_bca_lcl_positive,
        "pass_low_prevalence_non_regression": pass_low_prev_non_regression,
        "low_n_warning": low_n_warning,
        "prevalence_bias_warning": prevalence_bias_warning,
        "prevalence_neutral_pass": prevalence_neutral_pass,
    }


def evaluate_neutral_superiority_gate(
    pr_auc_a: Sequence[float] | np.ndarray,
    pr_auc_b: Sequence[float] | np.ndarray,
    auroc_a: Sequence[float] | np.ndarray,
    auroc_b: Sequence[float] | np.ndarray,
    pi_values: Sequence[float] | np.ndarray,
    n_dist_values: Sequence[float] | np.ndarray,
    strata: Sequence[str] | None = None,
    min_pr_auc_delta: float = 0.03,
    min_auroc_delta: float = 0.0,
    max_auroc_ci_regression: float = 0.02,
    min_r_rb: float = 0.45,
    alpha: float = 0.05,
    p_holm_pr_auc: float | None = None,
    p_holm_auroc: float | None = None,
    max_stratum_regression: float = 0.03,
    enforce_stratum_guard: bool = True,
    n_resamples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Prevalence-neutral superiority gate combining PR-AUC, directional AUROC co-gate, and nonparametric prevalence check (Protocol v3.5).

    Passes ONLY IF ALL THREE hold simultaneously:
    1. ``evaluate_strict_and_gate`` on ``PR-AUC`` passes (one-sided superiority Holm,
       ``mean_diff >= min_pr_auc_delta``, ``r_rb >= min_r_rb``, 95% BCa LCL ``> 0``,
       plus blocking stratum guard).
    2. Directional ``AUROC`` non-regression co-gate passes (``mean_diff >= min_auroc_delta``
       default ``0.0``, lower 95% BCa CI ``>= -max_auroc_ci_regression`` default ``-0.02``,
       and when ``enforce_stratum_guard=True``: 50/50 IPW ``mean_diff >= min_auroc_delta``
       default ``0.0`` and no opposite-sign stratum cancellation — NOT a second Holm superiority gate).
    3. ``prevalence_neutrality_nonparametric_check`` on ``PR-AUC`` diffs passes
       (full BCa LCL ``> 0`` and low-prevalence half non-regression ``>= -max_stratum_regression``).
    """
    alpha = _validate_finite_float(alpha, "alpha", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True)
    min_pr_auc_delta = _validate_finite_float(min_pr_auc_delta, "min_pr_auc_delta")
    min_auroc_delta = _validate_finite_float(min_auroc_delta, "min_auroc_delta")
    max_auroc_ci_regression = _validate_finite_float(max_auroc_ci_regression, "max_auroc_ci_regression", min_value=0.0)
    min_r_rb = _validate_finite_float(min_r_rb, "min_r_rb", min_value=-1.0, max_value=1.0)
    max_stratum_regression = _validate_finite_float(max_stratum_regression, "max_stratum_regression", min_value=0.0)
    n_resamples = _validate_strict_int(n_resamples, "n_resamples", min_value=2)
    if p_holm_pr_auc is not None:
        p_holm_pr_auc = _validate_finite_float(p_holm_pr_auc, "p_holm_pr_auc", min_value=0.0, max_value=1.0)
    if p_holm_auroc is not None:
        p_holm_auroc = _validate_finite_float(p_holm_auroc, "p_holm_auroc", min_value=0.0, max_value=1.0)

    pr_a = _as_1d_float(pr_auc_a, "pr_auc_a")
    pr_b = _as_1d_float(pr_auc_b, "pr_auc_b")
    au_a = _as_1d_float(auroc_a, "auroc_a")
    au_b = _as_1d_float(auroc_b, "auroc_b")
    if not (pr_a.size == pr_b.size == au_a.size == au_b.size):
        raise ValueError("pr_auc_a, pr_auc_b, auroc_a, and auroc_b must have equal length")

    pr_auc_gate = evaluate_strict_and_gate(
        pr_a,
        pr_b,
        strata=strata,
        p_holm=p_holm_pr_auc,
        min_practical_delta=min_pr_auc_delta,
        min_r_rb=min_r_rb,
        alpha=alpha,
        n_resamples=n_resamples,
        seed=seed,
        max_stratum_regression=max_stratum_regression,
        enforce_stratum_guard=enforce_stratum_guard,
    )

    au_diffs_work, au_diff_scale = _safe_paired_diff(au_a, au_b)
    au_wilcox = paired_wilcoxon_signed_rank(au_a, au_b)
    au_bca = _bca_bootstrap_ci_from_scaled_diffs(
        au_diffs_work, au_diff_scale, n_resamples=n_resamples, alpha=alpha, seed=seed + 500
    )
    au_stratum_summaries: dict[str, dict[str, Any]] = {}
    au_opposite_sign_cancellation = False
    au_ipw_mean_diff: float | None = None
    au_min_stratum_mean: float | None = None
    auroc_pass_ipw_non_regression = True
    if strata is not None:
        strata_arr = np.asarray(list(strata), dtype=object)
        if strata_arr.size != au_a.size:
            raise ValueError(f"strata length ({strata_arr.size}) != scores length ({au_a.size})")
        unique_strata = sorted({str(s) for s in strata_arr})
        for name in unique_strata:
            mask = np.array([str(s) == name for s in strata_arr], dtype=bool)
            sub_a = au_a[mask]
            sub_b = au_b[mask]
            sub_w = paired_wilcoxon_signed_rank(sub_a, sub_b)
            au_stratum_summaries[name] = {
                "n": int(sub_a.size),
                "mean_diff": float(sub_w["mean_diff"]),
                "median_diff": float(sub_w["median_diff"]),
                "r_rb": float(sub_w["r_rb"]),
                "p_two_sided": float(sub_w["p_two_sided"]),
            }
        reg_tol = float(max_stratum_regression)
        if "preformed" in au_stratum_summaries and "cryptic" in au_stratum_summaries:
            m_pre = au_stratum_summaries["preformed"]["mean_diff"]
            m_cry = au_stratum_summaries["cryptic"]["mean_diff"]
            au_opposite_sign_cancellation = bool(
                (m_pre > 0.0 and m_cry < -reg_tol) or (m_cry > 0.0 and m_pre < -reg_tol)
            )
            au_ipw_keys = ["preformed", "cryptic"]
        else:
            all_means = [au_stratum_summaries[k]["mean_diff"] for k in unique_strata]
            au_opposite_sign_cancellation = bool(
                len(all_means) >= 2 and any(m > 0.0 for m in all_means) and any(m < -reg_tol for m in all_means)
            )
            au_ipw_keys = unique_strata
        au_ipw_mean_diff = _safe_mean_1d([au_stratum_summaries[k]["mean_diff"] for k in au_ipw_keys])
        au_min_stratum_mean = float(min(au_stratum_summaries[k]["mean_diff"] for k in unique_strata))
        auroc_pass_ipw_non_regression = bool(au_ipw_mean_diff >= float(min_auroc_delta))

    auroc_pass_directional = bool(au_bca["point"] >= float(min_auroc_delta))
    auroc_pass_bca_non_regression = bool(au_bca["ci_low"] >= -float(max_auroc_ci_regression))
    auroc_pass_no_cancel = bool(not au_opposite_sign_cancellation)
    if enforce_stratum_guard:
        auroc_passed = bool(
            auroc_pass_directional
            and auroc_pass_bca_non_regression
            and auroc_pass_no_cancel
            and auroc_pass_ipw_non_regression
        )
    else:
        auroc_passed = bool(auroc_pass_directional and auroc_pass_bca_non_regression)
    auroc_gate = {
        "passed": auroc_passed,
        "co_gate_mode": "directional_non_regression",
        "max_auroc_ci_regression": float(max_auroc_ci_regression),
        "criteria": {
            "pass_directional_delta": auroc_pass_directional,
            "pass_bca_non_regression": auroc_pass_bca_non_regression,
            "pass_no_stratum_cancellation": auroc_pass_no_cancel,
            "pass_ipw_non_regression": auroc_pass_ipw_non_regression,
        },
        "thresholds": {
            "alpha": float(alpha),
            "min_auroc_delta": float(min_auroc_delta),
            "max_auroc_ci_regression": float(max_auroc_ci_regression),
            "max_stratum_regression": float(max_stratum_regression),
            "enforce_stratum_guard": bool(enforce_stratum_guard),
        },
        "p_holm": float(p_holm_auroc) if p_holm_auroc is not None else float(au_wilcox["p_one_sided_greater"]),
        "mean_diff": float(au_bca["point"]),
        "median_diff": float(au_wilcox["median_diff"]),
        "r_rb": float(au_wilcox["r_rb"]),
        "wilcoxon": au_wilcox,
        "bca_ci": au_bca,
        "strata": au_stratum_summaries,
        "opposite_sign_cancellation": au_opposite_sign_cancellation,
        "ipw_mean_diff": au_ipw_mean_diff,
        "min_stratum_mean": au_min_stratum_mean,
    }

    pr_diffs_work, pr_diff_scale = _safe_paired_diff(pr_a, pr_b)
    prevalence_check = prevalence_neutrality_nonparametric_check(
        _rescale_finite_array(pr_diffs_work, pr_diff_scale),
        pi_values=pi_values,
        n_dist_values=n_dist_values,
        alpha=alpha,
        max_stratum_regression=max_stratum_regression,
        n_resamples=n_resamples,
        seed=seed,
        precomputed_bca=pr_auc_gate["bca_ci"],
    )

    passed = bool(pr_auc_gate["passed"] and auroc_gate["passed"] and prevalence_check["prevalence_neutral_pass"])
    return {
        "passed": passed,
        "criteria": {
            "pass_pr_auc_gate": bool(pr_auc_gate["passed"]),
            "pass_auroc_co_gate": bool(auroc_gate["passed"]),
            "pass_prevalence_neutrality": bool(prevalence_check["prevalence_neutral_pass"]),
        },
        "pr_auc_gate": pr_auc_gate,
        "auroc_gate": auroc_gate,
        "prevalence_neutrality": prevalence_check,
    }
