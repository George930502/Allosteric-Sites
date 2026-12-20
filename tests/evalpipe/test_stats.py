"""Unit and integration tests for evalpipe.stats paired statistics, gates, and uncertainty quantification."""

from __future__ import annotations

import inspect
import json
import math
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from evalpipe.compare import _apply_holm_with_family_size, compare_runs
from evalpipe.hygiene import load_and_clean_structure
from evalpipe.metrics import compute_auroc
from evalpipe.stats import (
    _safe_std,
    _stratified_ipw_bca_ci,
    bayesian_signed_rank_rope,
    bca_bootstrap_ci,
    bootstrap_rank1_stability,
    cliffs_delta,
    coordinate_jitter_ensemble,
    evaluate_neutral_superiority_gate,
    evaluate_strict_and_gate,
    holm_bonferroni,
    obrien_fleming_boundaries,
    paired_wilcoxon_signed_rank,
    prevalence_neutrality_nonparametric_check,
    spatial_block_bootstrap_ci,
    tost_rope_equivalence,
    wilson_ci,
)


def test_paired_wilcoxon_signed_rank_signs_and_ties() -> None:
    x = np.array([0.60, 0.72, 0.55, 0.81, 0.68, 0.75, 0.63, 0.70, 0.66, 0.78])
    y = x - 0.12
    res_pos = paired_wilcoxon_signed_rank(x, y)
    assert res_pos["r_rb"] == pytest.approx(1.0)
    assert res_pos["p_two_sided"] < 0.01
    assert res_pos["p_greater"] < 0.005
    assert res_pos["p_less"] > 0.99

    res_neg = paired_wilcoxon_signed_rank(y, x)
    assert res_neg["r_rb"] == pytest.approx(-1.0)
    assert res_neg["p_less"] < 0.005

    res_zero = paired_wilcoxon_signed_rank(x, x)
    assert res_zero["r_rb"] == 0.0
    assert res_zero["p_two_sided"] == 1.0
    assert res_zero["n_nonzero"] == 0


def test_holm_bonferroni_exact_stepdown() -> None:
    raw = [0.01, 0.04, 0.03, 0.005]
    adj = holm_bonferroni(raw)
    np.testing.assert_allclose(adj, np.array([0.03, 0.06, 0.06, 0.02]), atol=1e-12)
    assert holm_bonferroni([]).size == 0


def test_bca_bootstrap_ci_determinism_and_zero_variance() -> None:
    rng = np.random.default_rng(123)
    vals = rng.normal(loc=0.10, scale=0.05, size=30)

    r1 = bca_bootstrap_ci(vals, stat_fn=np.mean, n_resamples=4000, alpha=0.05, seed=42)
    r2 = bca_bootstrap_ci(vals, stat_fn=np.mean, n_resamples=4000, alpha=0.05, seed=42)
    assert r1 == r2
    assert r1["ci_low"] < r1["point"] < r1["ci_high"]
    assert all(np.isfinite(v) for v in r1.values())

    const_res = bca_bootstrap_ci(np.full(15, 0.25), n_resamples=1000, seed=42)
    assert const_res["point"] == 0.25
    assert const_res["ci_low"] == 0.25
    assert const_res["ci_high"] == 0.25
    assert const_res["se"] == 0.0
    assert all(np.isfinite(v) for v in const_res.values())

    med_res = bca_bootstrap_ci(vals, stat_fn=np.median, n_resamples=1000, seed=42)
    assert med_res["ci_low"] <= med_res["point"] <= med_res["ci_high"]
    assert all(np.isfinite(v) for v in med_res.values())


def test_cliffs_delta_and_wilson_ci() -> None:
    x = np.array([1.0, 2.0, 3.0, 3.0, 5.0])
    y = np.array([2.0, 3.0, 4.0, 0.5])
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    assert cliffs_delta(x, y) == pytest.approx((gt - lt) / (len(x) * len(y)), abs=1e-12)
    assert cliffs_delta([10, 11], [1, 2]) == pytest.approx(1.0)
    assert cliffs_delta([1, 2], [10, 11]) == pytest.approx(-1.0)

    w = wilson_ci(18, 24, alpha=0.05)
    assert w["proportion"] == pytest.approx(0.75)
    assert 0.5 < w["ci_low"] < 0.75 < w["ci_high"] < 0.95
    assert wilson_ci(0, 10)["ci_low"] == 0.0
    assert wilson_ci(10, 10)["ci_high"] == 1.0
    assert wilson_ci(0, 0)["proportion"] == 0.0


def test_tost_rope_equivalence() -> None:
    rng = np.random.default_rng(7)
    small_auroc = rng.normal(0.002, 0.01, size=24)
    small_prauc = rng.normal(0.001, 0.008, size=24)
    res_eq = tost_rope_equivalence(small_auroc, small_prauc, n_resamples=2000, seed=42)
    assert res_eq["equivalent"] is True
    assert res_eq["auroc_equivalent"] is True
    assert res_eq["prauc_equivalent"] is True
    assert res_eq["prauc_noninferior_95"] is True

    large_prauc = np.full(24, -0.08) + rng.normal(0.0, 0.01, size=24)
    res_neq = tost_rope_equivalence(small_auroc, large_prauc, n_resamples=2000, seed=42)
    assert res_neq["equivalent"] is False
    assert res_neq["prauc_equivalent"] is False
    assert res_neq["prauc_noninferior_95"] is False


def test_obrien_fleming_boundaries_exact_type1_and_docstring() -> None:
    res = obrien_fleming_boundaries(k_max=2, alpha=0.05)
    p1, p2 = res["p_boundaries"]
    z1, z2 = res["z_boundaries"]
    assert p1 == pytest.approx(0.005166, abs=1e-4)
    assert p2 == pytest.approx(0.047993, abs=1e-4)
    assert z1 == pytest.approx(z2 * np.sqrt(2.0), rel=1e-6)

    cov = np.array([[1.0, np.sqrt(0.5)], [np.sqrt(0.5), 1.0]])
    mvn = stats.multivariate_normal(mean=[0.0, 0.0], cov=cov)
    prob_accept = mvn.cdf([z1, z2], lower_limit=[-z1, -z2])
    assert (1.0 - prob_accept) == pytest.approx(0.05, abs=1e-5)

    res3 = obrien_fleming_boundaries(k_max=3, alpha=0.05)
    assert res3["p_boundaries"][0] < res3["p_boundaries"][1] < res3["p_boundaries"][2]

    doc = obrien_fleming_boundaries.__doc__ or ""
    assert "0.005166" in doc
    assert "0.047993" in doc
    assert "0.00545" not in doc
    assert "0.04941" not in doc


def test_spatial_block_bootstrap_and_coordinate_jitter() -> None:
    rng = np.random.default_rng(42)
    t = np.linspace(0, 10 * np.pi, 60)
    coords = np.column_stack([8.0 * np.cos(t), 8.0 * np.sin(t), 1.5 * t])
    labels = np.zeros(60, dtype=int)
    labels[20:30] = 1
    scores = rng.uniform(0.0, 0.6, size=60)
    scores[20:30] += 0.35

    def _simple_auroc(s: np.ndarray, y: np.ndarray) -> float:
        pos = s[y == 1]
        neg = s[y == 0]
        return float(stats.mannwhitneyu(pos, neg).statistic / (pos.size * neg.size))

    uq1 = spatial_block_bootstrap_ci(
        scores, labels, coords, metric_fn=_simple_auroc, block_radius=8.0, n_resamples=500, seed=42
    )
    uq2 = spatial_block_bootstrap_ci(
        scores, labels, coords, metric_fn=_simple_auroc, block_radius=8.0, n_resamples=500, seed=42
    )
    assert uq1 == uq2
    assert uq1["n_blocks"] >= 4
    assert uq1["ci_low"] <= uq1["point"] <= uq1["ci_high"]
    assert all(np.isfinite(v) for v in uq1.values())

    jit1 = coordinate_jitter_ensemble(coords, sigma_A=1.0, n_draws=10, seed=42)
    jit2 = coordinate_jitter_ensemble(coords, sigma_A=1.0, n_draws=10, seed=42)
    assert jit1.shape == (10, 60, 3)
    np.testing.assert_array_equal(jit1, jit2)
    assert 0.85 < float(np.std(jit1 - coords[None, :, :])) < 1.15


@pytest.mark.requires_structures
def test_spatial_block_bootstrap_permutation_invariance(repo_paths: dict[str, Path]) -> None:
    s4 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    allo = [
        s4.key_to_idx[f"B:{i}"]
        for i in [58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103]
        if f"B:{i}" in s4.key_to_idx
    ]
    rng = np.random.default_rng(123)
    scores = rng.normal(0.0, 1.0, size=n)
    scores[allo] += 1.5
    labels = np.zeros(n, dtype=int)
    labels[allo] = 1

    def _auroc(s: np.ndarray, y: np.ndarray) -> float:
        pos = s[y == 1]
        neg = s[y == 0]
        return float(stats.mannwhitneyu(pos, neg).statistic / (pos.size * neg.size))

    base_sbb = spatial_block_bootstrap_ci(
        scores, labels, s4.ca_coords, metric_fn=_auroc, block_radius=8.0, n_resamples=300, seed=42
    )
    for seed in (7, 19, 31):
        perm = np.random.default_rng(seed).permutation(n)
        perm_sbb = spatial_block_bootstrap_ci(
            scores[perm],
            labels[perm],
            s4.ca_coords[perm],
            metric_fn=_auroc,
            block_radius=8.0,
            n_resamples=300,
            seed=42,
        )
        assert perm_sbb["n_blocks"] == base_sbb["n_blocks"]
        assert perm_sbb["point"] == pytest.approx(base_sbb["point"], abs=1e-12)
        assert perm_sbb["ci_low"] == pytest.approx(base_sbb["ci_low"], abs=1e-12)
        assert perm_sbb["ci_high"] == pytest.approx(base_sbb["ci_high"], abs=1e-12)


def test_evaluate_strict_and_gate_opposite_sign_strata_and_canonical_keys() -> None:
    rng = np.random.default_rng(11)
    b = rng.uniform(0.30, 0.50, size=24)
    a = b + rng.uniform(0.06, 0.12, size=24)
    strata = ["preformed"] * 12 + ["cryptic"] * 12
    res_pass = evaluate_strict_and_gate(a, b, strata=strata, n_resamples=2000, seed=42)
    assert res_pass["passed"] is True
    assert res_pass["opposite_sign_cancellation"] is False
    assert set(res_pass["strata"].keys()) == {"preformed", "cryptic"}
    # Duplicate top-level mirrors removed; canonical locations are criteria & thresholds
    assert "pass_no_stratum_cancellation" not in res_pass
    assert "pass_ipw_positive" not in res_pass
    assert "pass_stratum_non_regression" not in res_pass
    assert "enforce_stratum_guard" not in res_pass
    assert res_pass["thresholds"]["enforce_stratum_guard"] is True

    a_tiny = b + 0.015
    res_tiny = evaluate_strict_and_gate(a_tiny, b, strata=strata, n_resamples=1000, seed=42)
    assert res_tiny["criteria"]["pass_p_holm"] is True
    assert res_tiny["criteria"]["pass_practical_delta"] is False
    assert res_tiny["passed"] is False

    a_cancel = b.copy()
    a_cancel[:12] += 0.10
    a_cancel[12:] -= 0.10
    res_cancel = evaluate_strict_and_gate(a_cancel, b, strata=strata, n_resamples=1000, seed=42)
    assert res_cancel["passed"] is False
    assert res_cancel["opposite_sign_cancellation"] is True
    assert res_cancel["strata"]["preformed"]["mean_diff"] > 0.05
    assert res_cancel["strata"]["cryptic"]["mean_diff"] < -0.05


def test_blocking_stratum_guard_ipw_and_tolerance_aware_cancellation() -> None:
    strata = ["preformed"] * 14 + ["cryptic"] * 6
    b = np.full(20, 0.30, dtype=float)
    a_cancel = b.copy()
    a_cancel[:14] += 0.12
    a_cancel[14:] -= 0.04

    res_blocked = evaluate_strict_and_gate(a_cancel, b, strata=strata, n_resamples=1000, seed=42)
    assert res_blocked["criteria"]["pass_practical_delta"] is True
    assert res_blocked["opposite_sign_cancellation"] is True
    assert res_blocked["criteria"]["pass_no_stratum_cancellation"] is False
    assert res_blocked["criteria"]["pass_stratum_non_regression"] is False
    assert res_blocked["ipw_mean_diff"] == pytest.approx(0.5 * (0.12 - 0.04), abs=1e-12)
    assert res_blocked["ipw_bca_ci"] is not None
    assert res_blocked["passed"] is False

    res_unblocked = evaluate_strict_and_gate(
        a_cancel, b, strata=strata, n_resamples=1000, seed=42, enforce_stratum_guard=False
    )
    assert res_unblocked["criteria"]["pass_p_holm"] is True
    assert res_unblocked["criteria"]["pass_r_rb"] is True
    assert res_unblocked["criteria"]["pass_bca_lcl"] is True
    assert res_unblocked["passed"] is True

    # Mild negative fluctuation (-0.0005) within max_stratum_regression=-0.03 tolerance passes
    strata_25 = ["preformed"] * 18 + ["cryptic"] * 7
    b25 = np.full(25, 0.25, dtype=float)
    a25 = b25.copy()
    a25[:18] += 0.20
    a25[18:] -= 0.0005
    res_tol = evaluate_strict_and_gate(a25, b25, strata=strata_25, p_holm=0.001, n_resamples=1000, seed=42)
    assert res_tol["opposite_sign_cancellation"] is False
    assert res_tol["criteria"]["pass_no_stratum_cancellation"] is True
    assert res_tol["criteria"]["pass_stratum_non_regression"] is True
    assert res_tol["criteria"]["pass_ipw_positive"] is True
    assert res_tol["passed"] is True

    a25_bad = b25.copy()
    a25_bad[:18] += 0.20
    a25_bad[18:] -= 0.04
    res_bad = evaluate_strict_and_gate(a25_bad, b25, strata=strata_25, p_holm=0.001, n_resamples=1000, seed=42)
    assert res_bad["opposite_sign_cancellation"] is True
    assert res_bad["criteria"]["pass_no_stratum_cancellation"] is False
    assert res_bad["criteria"]["pass_stratum_non_regression"] is False
    assert res_bad["passed"] is False


def test_nonparametric_prevalence_check_and_neutral_superiority_gate() -> None:
    """Nonparametric prevalence neutrality + directional AUROC co-gate + unified 4000 resamples."""
    assert inspect.signature(bca_bootstrap_ci).parameters["n_resamples"].default == 4000
    assert inspect.signature(evaluate_neutral_superiority_gate).parameters["n_resamples"].default == 4000
    assert inspect.signature(compare_runs).parameters["n_resamples"].default == 4000

    # One-sided Holm prevents inferior candidates from stealing multipliers from a positive candidate
    base = np.full(20, 0.20, dtype=np.float64)
    inferior_cands = [base - 0.15 for _ in range(9)]
    pos_cand = base.copy()
    pos_cand[:14] += 0.04
    pos_cand[14:] -= 0.015

    w_pos = paired_wilcoxon_signed_rank(pos_cand, base)
    assert w_pos["mean_diff"] > 0.0 and w_pos["median_diff"] > 0.0
    assert 0.0 < w_pos["p_one_sided_greater"] < 0.05

    p_one_sided_all = []
    for inf in inferior_cands:
        w_inf = paired_wilcoxon_signed_rank(inf, base)
        assert w_inf["p_two_sided"] < 0.001
        assert w_inf["p_one_sided_greater"] == 1.0
        p_one_sided_all.append(w_inf["p_one_sided_greater"])
    p_one_sided_all.append(w_pos["p_one_sided_greater"])

    adj = _apply_holm_with_family_size(p_one_sided_all)
    assert adj[-1] == pytest.approx(min(1.0, w_pos["p_one_sided_greater"] * 10.0), abs=1e-12)

    # Right-skewed unconfounded positive diffs pass nonparametric prevalence check
    n = 25
    pi_vals = np.linspace(0.01, 0.12, n)
    n_dist_vals = np.linspace(150.0, 900.0, n)
    skewed_diffs = np.array([0.003] * 18 + [0.01, 0.015, 0.02, 0.03, 0.12, 0.28, 0.55], dtype=np.float64)
    perm_idx = np.array([0, 24, 1, 2, 23, 3, 4, 22, 5, 6, 7, 8, 21, 9, 10, 11, 20, 12, 13, 19, 14, 15, 18, 16, 17])
    nonparam = prevalence_neutrality_nonparametric_check(
        skewed_diffs[perm_idx], pi_vals, n_dist_vals, n_resamples=2000, seed=42
    )
    assert nonparam["prevalence_neutral_pass"] is True
    assert nonparam["low_prevalence_mean_diff"] > 0.0
    assert -1.0 <= nonparam["spearman_rho_log_pi"] <= 1.0
    assert 0.0 <= nonparam["spearman_p_log_pi"] <= 1.0
    assert -1.0 <= nonparam["spearman_rho_log_n_dist"] <= 1.0
    assert 0.0 <= nonparam["spearman_p_log_n_dist"] <= 1.0

    # Genuine prevalence gaming fails
    gamed_diffs = np.where(pi_vals <= np.median(pi_vals), -0.05, 0.30)
    nonparam_gamed = prevalence_neutrality_nonparametric_check(
        gamed_diffs, pi_vals, n_dist_vals, n_resamples=1000, seed=42
    )
    assert nonparam_gamed["low_prevalence_mean_diff"] == pytest.approx(-0.05)
    assert nonparam_gamed["pass_low_prevalence_non_regression"] is False
    assert nonparam_gamed["prevalence_neutral_pass"] is False

    # Degenerate / tiny n emits finite values without crashing
    tiny = prevalence_neutrality_nonparametric_check(
        np.array([0.05, 0.06]), np.array([0.04, 0.08]), np.array([150.0, 300.0]), n_resamples=500, seed=42
    )
    assert all(math.isfinite(float(v)) for v in tiny.values() if isinstance(v, (int, float)))

    # Combined neutral superiority gate
    rng = np.random.default_rng(123)
    strata = ["preformed"] * 15 + ["cryptic"] * 10
    pr_b = rng.uniform(0.20, 0.35, size=n)
    pr_a = pr_b + rng.uniform(0.06, 0.12, size=n)
    au_b = rng.uniform(0.60, 0.72, size=n)
    au_a = au_b + rng.uniform(0.05, 0.09, size=n)

    ng_pass = evaluate_neutral_superiority_gate(
        pr_a, pr_b, au_a, au_b, pi_vals, n_dist_vals, strata=strata, n_resamples=1000, seed=42
    )
    assert ng_pass["passed"] is True
    assert all(ng_pass["criteria"].values())
    assert "prevalence_ols" not in ng_pass
    assert "pass_prevalence_ols" not in ng_pass["criteria"]

    ng_dir_pass = evaluate_neutral_superiority_gate(
        pr_a, pr_b, au_b + 0.002, au_b, pi_vals, n_dist_vals, strata=strata, n_resamples=1000, seed=42
    )
    assert ng_dir_pass["passed"] is True
    assert ng_dir_pass["criteria"]["pass_auroc_co_gate"] is True

    ng_fail_auroc = evaluate_neutral_superiority_gate(
        pr_a, pr_b, au_b - 0.03, au_b, pi_vals, n_dist_vals, strata=strata, n_resamples=1000, seed=42
    )
    assert ng_fail_auroc["passed"] is False
    assert ng_fail_auroc["criteria"]["pass_pr_auc_gate"] is True
    assert ng_fail_auroc["criteria"]["pass_auroc_co_gate"] is False


def test_wilcoxon_directional_tie_fix_bayesian_rope_rank1_and_auroc_ipw_guard() -> None:
    """Zero-tie directional Wilcoxon, Benavoli Bayesian ROPE, bootstrap P(rank=1), AUROC IPW guard, and BCa reuse."""
    # 12/25 strict wins + 13/25 exact zero ties -> median_diff == 0.0, yet r_rb == +1.0!
    base = np.full(25, 0.20, dtype=np.float64)
    cand = base.copy()
    cand[:12] += 0.10
    w = paired_wilcoxon_signed_rank(cand, base)
    assert w["median_diff"] == pytest.approx(0.0)
    assert w["r_rb"] == pytest.approx(1.0)
    assert w["p_one_sided_greater"] < 0.001  # Must NOT be clamped to 1.0!

    # Benavoli Bayesian signed-rank ROPE sums to 1.0 and detects strong superiority vs ROPE
    b_sup = bayesian_signed_rank_rope(
        np.full(20, 0.12), rope=(-0.03, 0.03), prior_strength=0.5, n_mc_samples=2000, seed=42
    )
    assert b_sup["p_candidate_greater"] + b_sup["p_rope"] + b_sup["p_baseline_greater"] == pytest.approx(1.0)
    assert b_sup["p_candidate_greater"] > 0.95

    b_eq = bayesian_signed_rank_rope(np.zeros(20), rope=(-0.03, 0.03), prior_strength=0.5, n_mc_samples=2000, seed=42)
    assert b_eq["p_rope"] > 0.95

    # Bootstrap P(rank=1) sums to 1.0 and identifies clear winner
    score_mat = np.vstack([np.full(20, 0.20), np.full(20, 0.35), np.full(20, 0.22)])
    r1 = bootstrap_rank1_stability(score_mat, solver_names=["s_base", "s_win", "s_mid"], n_resamples=1000, seed=42)
    assert sum(r1.values()) == pytest.approx(1.0)
    assert r1["s_win"] == pytest.approx(1.0)

    # AUROC 50/50 IPW guard catches preformed=+0.020 / cryptic=-0.029 (overall mean > 0, IPW = -0.0045 < 0)
    strata = ["preformed"] * 16 + ["cryptic"] * 9
    pr_b = np.full(25, 0.20)
    pr_c = np.full(25, 0.35)
    au_b = np.full(25, 0.65)
    au_c = au_b.copy()
    au_c[:16] += 0.020  # preformed +0.020
    au_c[16:] -= 0.029  # cryptic -0.029 (just inside -0.03 cancellation tol, yet 50/50 IPW = -0.0045 < 0!)
    pi_vals = np.linspace(0.02, 0.10, 25)
    n_dist = np.linspace(150.0, 600.0, 25)

    ng_guard = evaluate_neutral_superiority_gate(
        pr_c, pr_b, au_c, au_b, pi_vals, n_dist, strata=strata, n_resamples=1000, seed=42, enforce_stratum_guard=True
    )
    assert ng_guard["auroc_gate"]["criteria"]["pass_ipw_non_regression"] is False
    assert ng_guard["criteria"]["pass_auroc_co_gate"] is False
    assert ng_guard["passed"] is False

    # Respects enforce_stratum_guard=False
    ng_unguarded = evaluate_neutral_superiority_gate(
        pr_c, pr_b, au_c, au_b, pi_vals, n_dist, strata=strata, n_resamples=1000, seed=42, enforce_stratum_guard=False
    )
    assert ng_unguarded["criteria"]["pass_auroc_co_gate"] is True

    # prevalence_neutrality reuses exact pr_auc_gate["bca_ci"] (zero seed+700 discrepancy)
    assert ng_guard["prevalence_neutrality"]["bca_ci"] == ng_guard["pr_auc_gate"]["bca_ci"]

    # AUROC 50/50 IPW guard enforces >= min_auroc_delta (0.0) consistently with Protocol v3.5 §6.3
    strata27 = ["preformed"] * 17 + ["cryptic"] * 10
    pr_b27 = np.full(27, 0.20)
    pr_c27 = np.full(27, 0.35)
    au_b27 = np.full(27, 0.65)
    au_c27 = au_b27.copy()
    au_c27[:17] += 0.015
    au_c27[17:] -= 0.025  # overall mean > 0, IPW = -0.005 < 0.0 -> must fail pass_ipw_non_regression
    ng_27 = evaluate_neutral_superiority_gate(
        pr_c27,
        pr_b27,
        au_c27,
        au_b27,
        np.linspace(0.02, 0.10, 27),
        np.linspace(150.0, 600.0, 27),
        strata=strata27,
        n_resamples=500,
        seed=42,
    )
    assert ng_27["auroc_gate"]["ipw_mean_diff"] == pytest.approx(-0.005, abs=1e-12)
    assert ng_27["auroc_gate"]["criteria"]["pass_ipw_non_regression"] is False
    assert ng_27["auroc_gate"]["passed"] is False


def test_bca_extreme_scale_no_overflow_and_cliffs_delta_nan_guard() -> None:
    """bca_bootstrap_ci handles 1e200 without overflow; cliffs_delta filters NaN cleanly."""
    res_big = bca_bootstrap_ci([1e200, 2e200, 3e200, 4e200, 5e200], n_resamples=200, seed=42)
    assert all(math.isfinite(float(v)) for v in res_big.values())
    assert res_big["ci_low"] <= res_big["point"] <= res_big["ci_high"]

    cd_nan = cliffs_delta([1.0, float("nan")], [2.0, 3.0])
    assert math.isfinite(cd_nan)
    assert cd_nan == pytest.approx(-1.0, abs=1e-12)
    assert cliffs_delta([float("nan")], [2.0, 3.0]) == 0.0


def test_stats_finite_bounds_bayesian_rope_and_coordinate_jitter() -> None:
    """bayesian_signed_rank_rope and coordinate_jitter_ensemble reject NaN/Inf/bool bounds."""
    for bad_rope in (
        (float("nan"), 0.03),
        (-0.03, float("nan")),
        (float("-inf"), 0.03),
        (-0.03, float("inf")),
        (True, 1.0),
        (np.bool_(False), 1.0),
    ):
        with pytest.raises(ValueError, match="ROPE"):
            bayesian_signed_rank_rope([0.1, 0.2], rope=bad_rope, n_mc_samples=20)  # type: ignore[arg-type]

    for bad_prior in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, np.bool_(True)):
        with pytest.raises(ValueError, match="prior_strength"):
            bayesian_signed_rank_rope([0.1, 0.2], prior_strength=bad_prior, n_mc_samples=20)  # type: ignore[arg-type]

    for bad_mc in (0, -5, True, np.bool_(True), 10.5):
        with pytest.raises(ValueError, match="n_mc_samples"):
            bayesian_signed_rank_rope([0.1, 0.2], n_mc_samples=bad_mc)  # type: ignore[arg-type]

    coords = np.zeros((3, 3), dtype=np.float64)
    for bad_sigma in (float("nan"), float("inf"), float("-inf"), -0.1, True, np.bool_(True)):
        with pytest.raises(ValueError, match="sigma_A"):
            coordinate_jitter_ensemble(coords, sigma_A=bad_sigma, n_draws=2)  # type: ignore[arg-type]

    for bad_draws in (0, -1, True, np.bool_(True), 2.5):
        with pytest.raises(ValueError, match="n_draws"):
            coordinate_jitter_ensemble(coords, sigma_A=0.5, n_draws=bad_draws)  # type: ignore[arg-type]


def test_stats_nonfinite_coords_and_bayesian_rope_pair_means_overflow() -> None:
    """coordinate_jitter_ensemble rejects NaN/Inf coords; bayesian_signed_rank_rope avoids pair overflow."""
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_coords = np.array([[0.0, 0.0, bad_val], [1.0, 2.0, 3.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="non-finite"):
            coordinate_jitter_ensemble(bad_coords, sigma_A=0.5, n_draws=2)

    bsr = bayesian_signed_rank_rope([0.9e308, 0.9e308], rope=(-1e308, 1e308), n_mc_samples=200, seed=42)
    assert bsr["p_candidate_greater"] == pytest.approx(0.0, abs=1e-12)
    assert bsr["p_baseline_greater"] == pytest.approx(0.0, abs=1e-12)
    assert bsr["p_rope"] == pytest.approx(1.0, abs=1e-12)


def test_stats_scale_safe_09e308_and_tiny_1e13_rank1_wilcoxon_bca() -> None:
    """Zero inf/nan at 0.9e308 across stats.py and scale-relative tie tolerance at 1e-13."""
    base = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float64)
    big = base * 1e308

    # 1. _safe_std at 0.9e308 and +/-1.5e308
    sd_ref = _safe_std(base)
    sd_big = _safe_std(big)
    assert math.isfinite(sd_big) and sd_big == pytest.approx(sd_ref * 1e308, rel=1e-12)
    sd_extreme = _safe_std(np.array([-1.5e308, 1.5e308]))
    assert math.isfinite(sd_extreme) and sd_extreme > 0.0

    # 2. bca_bootstrap_ci at 2**1022 (exact 0-ULP mantissa preservation), 0.9e308, and +/-0.9e308
    bca_ref = bca_bootstrap_ci(base, n_resamples=200, seed=42)
    pow2 = float(2**1022)
    bca_pow2 = bca_bootstrap_ci(base * pow2, n_resamples=200, seed=42)
    json.dumps(bca_pow2, allow_nan=False)
    assert bca_pow2["point"] == pytest.approx(bca_ref["point"] * pow2, rel=1e-15)
    assert bca_pow2["ci_low"] == pytest.approx(bca_ref["ci_low"] * pow2, rel=1e-15)
    assert bca_pow2["ci_high"] == pytest.approx(bca_ref["ci_high"] * pow2, rel=1e-15)
    assert bca_pow2["se"] == pytest.approx(bca_ref["se"] * pow2, rel=1e-15)
    assert bca_pow2["z0"] == pytest.approx(bca_ref["z0"], abs=1e-15)
    assert bca_pow2["a"] == pytest.approx(bca_ref["a"], abs=1e-15)

    bca_big = bca_bootstrap_ci(big, n_resamples=200, seed=42)
    json.dumps(bca_big, allow_nan=False)
    assert bca_big["point"] == pytest.approx(bca_ref["point"] * 1e308, rel=1e-12)
    assert bca_big["se"] == pytest.approx(bca_ref["se"] * 1e308, rel=1e-12)
    assert 4e307 <= bca_big["ci_low"] <= bca_big["point"] <= bca_big["ci_high"] <= 9e307

    cont_base = np.array([0.91, 0.78, 0.73, 0.59, 0.47, 0.38], dtype=np.float64)
    bca_cont_ref = bca_bootstrap_ci(cont_base, n_resamples=200, seed=42)
    bca_cont_big = bca_bootstrap_ci(cont_base * 1e308, n_resamples=200, seed=42)
    json.dumps(bca_cont_big, allow_nan=False)
    assert bca_cont_big["ci_low"] == pytest.approx(bca_cont_ref["ci_low"] * 1e308, rel=1e-12)
    assert bca_cont_big["ci_high"] == pytest.approx(bca_cont_ref["ci_high"] * 1e308, rel=1e-12)

    bca_signed = bca_bootstrap_ci(
        np.array([-0.9e308, 0.9e308, -0.8e308, 0.8e308, -0.7e308, 0.7e308]),
        n_resamples=200,
        seed=42,
    )
    json.dumps(bca_signed, allow_nan=False)

    # 3. paired_wilcoxon_signed_rank at 0.9e308, +-0.9e308, and 2e-13 vs 1e-13
    w_big = paired_wilcoxon_signed_rank(big, np.zeros_like(big))
    json.dumps(w_big, allow_nan=False)
    assert w_big["mean_diff"] == pytest.approx(6.5e307, rel=1e-12)
    assert w_big["r_rb"] == pytest.approx(1.0, abs=1e-12)

    w_opp = paired_wilcoxon_signed_rank(np.full(6, 0.9e308), np.full(6, -0.9e308))
    json.dumps(w_opp, allow_nan=False)
    assert math.isfinite(w_opp["mean_diff"]) and w_opp["mean_diff"] > 0.0
    assert math.isfinite(w_opp["median_diff"]) and w_opp["median_diff"] > 0.0
    assert w_opp["r_rb"] == pytest.approx(1.0, abs=1e-12)
    assert w_opp["p_one_sided_greater"] < 0.05

    w_tiny = paired_wilcoxon_signed_rank(np.full(6, 2e-13), np.full(6, 1e-13))
    assert w_tiny["r_rb"] == pytest.approx(1.0, abs=1e-12)
    assert w_tiny["p_one_sided_greater"] == pytest.approx(w_opp["p_one_sided_greater"], abs=1e-12)

    # 4. bootstrap_rank1_stability at 0.9e308 and 2e-13 vs 1e-13
    r1_big = bootstrap_rank1_stability(
        np.vstack([np.full(6, 0.9e308), np.full(6, 0.5e308)]), ["win", "lose"], n_resamples=200, seed=42
    )
    assert r1_big == {"win": pytest.approx(1.0), "lose": pytest.approx(0.0)}

    r1_tiny = bootstrap_rank1_stability(
        np.vstack([np.full(6, 2e-13), np.full(6, 1e-13)]), ["win", "lose"], n_resamples=200, seed=42
    )
    assert r1_tiny == {"win": pytest.approx(1.0), "lose": pytest.approx(0.0)}

    r1_tiny_tie = bootstrap_rank1_stability(
        np.vstack([np.full(6, 2e-13), np.full(6, 2e-13)]), ["a", "b"], n_resamples=200, seed=42
    )
    assert r1_tiny_tie == {"a": pytest.approx(0.5), "b": pytest.approx(0.5)}

    # 5. tost_rope_equivalence, _stratified_ipw_bca_ci, prevalence_neutrality at 0.9e308
    tost_big = tost_rope_equivalence(big, big, n_resamples=200, seed=42)
    json.dumps(tost_big, allow_nan=False)
    ipw_big = _stratified_ipw_bca_ci([big[:3], big[3:]], n_resamples=200, seed=42)
    json.dumps(ipw_big, allow_nan=False)
    assert ipw_big["point"] == pytest.approx(6.5e307, rel=1e-12)
    pn_big = prevalence_neutrality_nonparametric_check(
        big, [0.05, 0.08, 0.1, 0.12, 0.15, 0.2], [100, 120, 140, 160, 180, 200], n_resamples=200, seed=42
    )
    json.dumps(pn_big, allow_nan=False)
    assert pn_big["mean_diff"] == pytest.approx(6.5e307, rel=1e-12)
    assert pn_big["low_prevalence_mean_diff"] == pytest.approx(8.0e307, rel=1e-12)
    assert pn_big["spearman_rho_log_pi"] == pytest.approx(-1.0, abs=1e-12)


def test_stats_validation_rope_pholm_and_duplicate_solver_names() -> None:
    """Reject NaN/Inf/negative ROPE, non-finite p_holm, and duplicate solver_names."""
    for bad_rope in (float("nan"), float("inf"), float("-inf"), -0.05, True):
        with pytest.raises(ValueError, match="rope_auroc"):
            tost_rope_equivalence(
                [0.01, 0.02, 0.01],
                [0.01, 0.02, 0.01],
                rope_auroc=bad_rope,
                n_resamples=50,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="rope_prauc"):
            tost_rope_equivalence(
                [0.01, 0.02, 0.01],
                [0.01, 0.02, 0.01],
                rope_prauc=bad_rope,
                n_resamples=50,  # type: ignore[arg-type]
            )

    for bad_ph in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="p_holm"):
            evaluate_strict_and_gate(
                [0.5, 0.6, 0.7, 0.8],
                [0.1, 0.2, 0.3, 0.4],
                p_holm=bad_ph,  # type: ignore[arg-type]
                n_resamples=50,
            )

    with pytest.raises(ValueError, match="unique"):
        bootstrap_rank1_stability(np.array([[1.0, 2.0], [2.0, 1.0]]), solver_names=["dup", "dup"], n_resamples=50)


def test_stats_gate_spatial_block_and_bool_n_resamples_validation() -> None:
    """Validate neutral gate, strict AND gate, spatial block bootstrap, and reject bool n_resamples."""
    pr_a = [0.60 + 0.005 * i for i in range(16)] + [0.55 + 0.005 * i for i in range(4)]
    pr_b = [0.30 + 0.005 * i for i in range(16)] + [0.40 + 0.005 * i for i in range(4)]
    au_a = [0.90 + 0.001 * i for i in range(16)] + [0.52 + 0.001 * i for i in range(4)]
    au_b = [0.70 + 0.001 * i for i in range(16)] + [0.60 + 0.001 * i for i in range(4)]
    strata = ["preformed"] * 16 + ["cryptic"] * 4
    pi_v = [0.05] * 10 + [0.10] * 10
    nd_v = [200] * 20

    # evaluate_neutral_superiority_gate rejects NaN/Inf/neg/bool regression tolerances, out-of-range p_holm, invalid alpha
    for bad_reg in (float("nan"), float("inf"), -0.01, True, np.bool_(False)):
        with pytest.raises(ValueError, match="max_stratum_regression"):
            evaluate_neutral_superiority_gate(
                pr_a,
                pr_b,
                au_a,
                au_b,
                pi_v,
                nd_v,
                strata=strata,
                max_stratum_regression=bad_reg,
                n_resamples=100,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_auroc_ci_regression"):
            evaluate_neutral_superiority_gate(
                pr_a,
                pr_b,
                au_a,
                au_b,
                pi_v,
                nd_v,
                strata=strata,
                max_auroc_ci_regression=bad_reg,
                n_resamples=100,  # type: ignore[arg-type]
            )
    for bad_p in (float("nan"), float("inf"), -0.5, 1.5, True):
        with pytest.raises(ValueError, match="p_holm_pr_auc"):
            evaluate_neutral_superiority_gate(
                pr_a,
                pr_b,
                au_a,
                au_b,
                pi_v,
                nd_v,
                strata=strata,
                p_holm_pr_auc=bad_p,
                n_resamples=100,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="p_holm_auroc"):
            evaluate_neutral_superiority_gate(
                pr_a,
                pr_b,
                au_a,
                au_b,
                pi_v,
                nd_v,
                strata=strata,
                p_holm_auroc=bad_p,
                n_resamples=100,  # type: ignore[arg-type]
            )
    for bad_alpha in (0.0, 1.0, -0.05, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="alpha"):
            evaluate_neutral_superiority_gate(
                pr_a,
                pr_b,
                au_a,
                au_b,
                pi_v,
                nd_v,
                strata=strata,
                alpha=bad_alpha,
                n_resamples=100,  # type: ignore[arg-type]
            )

    # evaluate_strict_and_gate rejects out-of-range p_holm and invalid alpha
    for bad_ph in (-0.5, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="p_holm"):
            evaluate_strict_and_gate(
                [0.5, 0.6, 0.7, 0.8],
                [0.1, 0.2, 0.3, 0.4],
                p_holm=bad_ph,
                n_resamples=100,  # type: ignore[arg-type]
            )
    for bad_alpha in (0.0, 1.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="alpha"):
            evaluate_strict_and_gate(
                [0.5, 0.6, 0.7, 0.8],
                [0.1, 0.2, 0.3, 0.4],
                alpha=bad_alpha,
                n_resamples=100,  # type: ignore[arg-type]
            )

    # spatial_block_bootstrap_ci validates alpha, block_radius, n_resamples, and finite ca_coords
    coords_ok = np.column_stack([np.arange(12, dtype=float) * 6.0, np.zeros(12), np.zeros(12)])
    sc_ok = np.linspace(0.1, 1.0, 12)
    lbl_ok = np.array([1 if i % 3 == 0 else 0 for i in range(12)])

    def _diff(s: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(s[y == 1]) - np.mean(s[y == 0]))

    for bad_alpha in (0.0, 1.0, 1.5, -0.1, float("nan"), True):
        with pytest.raises(ValueError, match="alpha"):
            spatial_block_bootstrap_ci(
                sc_ok,
                lbl_ok,
                coords_ok,
                _diff,
                alpha=bad_alpha,
                n_resamples=50,  # type: ignore[arg-type]
            )
    for bad_rad in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="block_radius"):
            spatial_block_bootstrap_ci(
                sc_ok,
                lbl_ok,
                coords_ok,
                _diff,
                block_radius=bad_rad,
                n_resamples=50,  # type: ignore[arg-type]
            )
    coords_nan = coords_ok.copy()
    coords_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        spatial_block_bootstrap_ci(sc_ok, lbl_ok, coords_nan, _diff, n_resamples=50)

    # Reject bool / np.bool_ for n_resamples across bootstrap helpers
    for bad_n in (True, False, np.bool_(True), 1.5):
        with pytest.raises(ValueError, match="n_resamples"):
            bootstrap_rank1_stability(np.array([[1.0, 2.0], [2.0, 1.0]]), n_resamples=bad_n)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n_resamples"):
            bca_bootstrap_ci([0.1, 0.2, 0.3, 0.4], n_resamples=bad_n)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n_resamples"):
            spatial_block_bootstrap_ci(
                sc_ok,
                lbl_ok,
                coords_ok,
                _diff,
                n_resamples=bad_n,  # type: ignore[arg-type]
            )


def test_stats_spatial_block_extreme_radius_and_bool_rejection() -> None:
    """Overflow-free spatial_block_bootstrap_ci at block_radius/coords=1e200 and bool rejection in wilson/O'Brien-Fleming."""
    coords = np.column_stack([np.arange(12, dtype=float) * 6.0, np.zeros(12), np.zeros(12)])
    sc = np.linspace(0.1, 1.0, 12)
    lbl = np.array([1, 0, 0] * 4)

    def _diff(s: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(s[y == 1]) - np.mean(s[y == 0]))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_huge_r = spatial_block_bootstrap_ci(sc, lbl, coords, _diff, block_radius=1e200, n_resamples=20, seed=42)
        res_huge_c = spatial_block_bootstrap_ci(
            sc, lbl, coords * 1e200, _diff, block_radius=8.0, n_resamples=20, seed=42
        )
    assert res_huge_r["n_blocks"] == 1
    assert math.isfinite(res_huge_r["point"])
    assert res_huge_c["n_blocks"] == 12
    assert math.isfinite(res_huge_c["point"])

    for bad_b in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="k"):
            wilson_ci(bad_b, 5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="n"):
            wilson_ci(1, bad_b)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alpha"):
            wilson_ci(1, 5, alpha=bad_b)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="k_max"):
            obrien_fleming_boundaries(bad_b)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alpha"):
            obrien_fleming_boundaries(2, alpha=bad_b)  # type: ignore[arg-type]


def test_stats_spatial_block_labels_and_strict_and_family_index() -> None:
    """spatial_block_bootstrap_ci rejects NaN/Inf/fractional labels; evaluate_strict_and_gate validates family_index."""
    coords = np.array([[i * 3.8, 0.0, 0.0] for i in range(20)], dtype=np.float64)
    sc = np.linspace(0.0, 1.0, 20)

    for bad_labels in (
        np.array([1.0, float("nan")] + [0.0] * 18),
        np.array([1.0, float("inf")] + [0.0] * 18),
        np.array([1.0, 0.5] + [0.0] * 18),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="labels"):
                spatial_block_bootstrap_ci(
                    sc,
                    bad_labels,  # type: ignore[arg-type]
                    coords,
                    metric_fn=lambda s, y: float(np.mean(y == 1)),
                    n_resamples=20,
                    seed=42,
                )
        assert not caught

    # Exact float-typed integers still work cleanly
    res_float_int = spatial_block_bootstrap_ci(
        sc,
        np.array([1.0, 0.0] * 10),  # type: ignore[arg-type]
        coords,
        metric_fn=lambda s, y: float(np.mean(s[y == 1]) - np.mean(s[y == 0])),
        n_resamples=20,
        seed=42,
    )
    assert math.isfinite(res_float_int["point"])

    # evaluate_strict_and_gate rejects negative, bool, non-int, and out-of-range family_index
    a_arr = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    b_arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    for bad_idx in (-1, -2, True, False, np.bool_(True), 1.5, 2, 10):
        with pytest.raises(ValueError, match="family_index"):
            evaluate_strict_and_gate(
                a_arr,
                b_arr,
                all_family_p_values=[0.5, 0.001],
                family_index=bad_idx,  # type: ignore[arg-type]
                n_resamples=20,
                seed=42,
            )


def test_stats_reject_complex_dtypes_and_holm_bounds() -> None:
    """Reject complex/string dtypes across stats APIs and validate holm_bonferroni bounds and bool rejection."""
    coords = np.column_stack([np.arange(20) * 5.0, np.zeros(20), np.zeros(20)])
    sc = np.linspace(0.0, 1.0, 20)
    complex_labels = np.array([0 + 5j] * 10 + [1 + 7j] * 10)
    str_labels = ["0.0"] * 10 + ["1.0"] * 10

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad_lbl in (complex_labels, str_labels):
            with pytest.raises(ValueError, match="labels"):
                spatial_block_bootstrap_ci(
                    sc,
                    bad_lbl,  # type: ignore[arg-type]
                    coords,
                    lambda s, y: float(np.mean(s[y == 1])),
                    n_resamples=20,
                )
        with pytest.raises(ValueError, match="complex"):
            spatial_block_bootstrap_ci(
                sc.astype(np.complex128) + 1j,  # type: ignore[arg-type]
                [0] * 10 + [1] * 10,
                coords,
                lambda s, y: float(np.mean(s[y == 1])),
                n_resamples=20,
            )
        with pytest.raises(ValueError, match="complex"):
            paired_wilcoxon_signed_rank(sc.astype(np.complex128) + 1j, sc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complex"):
            bca_bootstrap_ci(sc.astype(np.complex128) + 1j, n_resamples=20)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complex"):
            cliffs_delta(sc.astype(np.complex128) + 1j, sc)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complex"):
            bootstrap_rank1_stability(
                np.vstack([sc, sc]).astype(np.complex128) + 1j,
                ["A", "B"],
                n_resamples=20,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="complex"):
            coordinate_jitter_ensemble(coords.astype(np.complex128) + 1j, n_draws=2)  # type: ignore[arg-type]

        # holm_bonferroni rejects bool, complex, <0, >1, and NaN/Inf
        for bad_p in (
            [True, 0.05],
            np.array([True, False]),
            [-0.1, 0.05],
            [1.5, 0.05],
            [0.05, float("nan")],
            [0.05 + 1j, 0.1],
        ):
            with pytest.raises(ValueError):
                holm_bonferroni(bad_p)  # type: ignore[arg-type]
    assert not caught


def test_holm_bonferroni_rejects_bool_in_arbitrary_iterables() -> None:
    """holm_bonferroni recursively rejects bools inside deque and generator iterables."""
    with pytest.raises(ValueError, match="bool"):
        holm_bonferroni(deque([True, 0.05]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        holm_bonferroni(x for x in [False, 0.05])  # type: ignore[arg-type]
    adj = holm_bonferroni(deque([0.01, 0.05]))  # type: ignore[arg-type]
    np.testing.assert_allclose(adj, [0.02, 0.05])


def test_stats_reject_bool_metric_arrays() -> None:
    """stats.py APIs reject bool arrays for continuous metric inputs while binary labels allow bool."""
    b_vec = np.array([True, False, True, False], dtype=bool)
    r_vec = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    coords4 = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="bool"):
        paired_wilcoxon_signed_rank(b_vec, r_vec)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        bca_bootstrap_ci(b_vec, n_resamples=20)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        cliffs_delta(b_vec, r_vec)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        bayesian_signed_rank_rope(b_vec, n_mc_samples=20)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        bootstrap_rank1_stability(np.vstack([b_vec, b_vec]), n_resamples=20)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        spatial_block_bootstrap_ci(b_vec, [0, 0, 1, 1], coords4, compute_auroc, n_resamples=10)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        evaluate_strict_and_gate(b_vec, r_vec, n_resamples=20)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        prevalence_neutrality_nonparametric_check(
            b_vec,
            [0.1, 0.2, 0.3, 0.4],
            [100, 100, 100, 100],
            n_resamples=20,  # type: ignore[arg-type]
        )

    # Binary labels legitimately accept bool in spatial_block_bootstrap_ci.
    res_ok = spatial_block_bootstrap_ci(
        r_vec, np.array([False, False, True, True]), coords4, compute_auroc, n_resamples=10
    )
    assert res_ok["point"] == pytest.approx(1.0)


def test_stats_complex_scalar_args_raise_value_error() -> None:
    """bayesian_signed_rank_rope and coordinate_jitter_ensemble raise ValueError on complex scalars."""
    diffs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    coords = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]], dtype=np.float64)

    with pytest.raises(ValueError):
        bayesian_signed_rank_rope(diffs, rope=(-0.03 + 1j, 0.03))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bayesian_signed_rank_rope(diffs, rope=(-0.03, 0.03 + 2j))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bayesian_signed_rank_rope(diffs, prior_strength=0.5 + 1j)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        coordinate_jitter_ensemble(coords, sigma_A=1.0 + 1j)  # type: ignore[arg-type]
