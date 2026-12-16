"""Unit and integration tests for evalpipe.stats paired statistics, gates, and uncertainty quantification."""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from evalpipe.compare import _apply_holm_with_family_size, compare_runs
from evalpipe.hygiene import load_and_clean_structure
from evalpipe.stats import (
    bca_bootstrap_ci,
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
