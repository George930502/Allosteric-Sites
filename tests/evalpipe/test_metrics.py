"""Tests for evalpipe.metrics: residue-level, Top-5 pocket, and rank correlation metrics."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from evalpipe.metrics import (
    compute_auroc,
    compute_enrichment_factor,
    compute_f1,
    compute_mcc,
    compute_pr_auc,
    compute_rbo,
    compute_weighted_kendall_tau,
    evaluate_top5_hits,
    jaccard_index,
)
from evalpipe.models import ProjectedSite


def test_residue_metrics_exact_and_finite_edge_cases() -> None:
    scores = np.array([0.9, 0.8, 0.4, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0, 0])

    assert compute_pr_auc(scores, labels) == pytest.approx(1.0)
    assert compute_auroc(scores, labels) == pytest.approx(1.0)
    assert compute_mcc(scores, labels, threshold=0.5) == pytest.approx(1.0)
    assert compute_f1(scores, labels, threshold=0.5) == pytest.approx(1.0)
    assert compute_enrichment_factor(scores, labels, top_frac=0.20) == pytest.approx(2.5)
    assert compute_enrichment_factor(scores, labels, top_frac=0.05) == pytest.approx(2.5)
    assert compute_enrichment_factor(scores, labels, top_frac=0.10) == pytest.approx(2.5)

    for bad_s, bad_y in [
        ([np.nan, np.inf, -np.inf], [0, 1, 0]),
        ([0.5, 0.5, 0.5], [0, 0, 0]),
        ([0.5, 0.5, 0.5], [1, 1, 1]),
        ([], []),
    ]:
        for val in (
            compute_pr_auc(bad_s, bad_y),
            compute_auroc(bad_s, bad_y),
            compute_mcc(bad_s, bad_y),
            compute_f1(bad_s, bad_y),
            compute_enrichment_factor(bad_s, bad_y, 0.05),
        ):
            assert math.isfinite(val)


def test_exact_tie_averaged_pr_auc() -> None:
    """compute_pr_auc implements exact expected-tie AP with 0.0 permutation drift."""
    assert compute_pr_auc([0.0, 0.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(49.0 / 72.0, abs=1e-12)
    assert compute_pr_auc([0.9, 0.8, 0.7, 0.6, 0.5], [1, 0, 1, 0, 0]) == pytest.approx(
        (1.0 + 2.0 / 3.0) / 2.0, abs=1e-12
    )

    rng = np.random.default_rng(42)
    n = 200
    labels = np.zeros(n, dtype=int)
    labels[:10] = 1
    scores = np.zeros(n, dtype=float)
    scores[:4] = [0.9, 0.7, 0.5, 0.3]
    scores[10:20] = np.linspace(0.85, 0.1, 10)

    exact_ap = compute_pr_auc(scores, labels)
    for _ in range(20):
        p = rng.permutation(n)
        assert compute_pr_auc(scores[p], labels[p]) == exact_ap

    mc_vals = []
    for _ in range(2000):
        jitter = scores + rng.uniform(-1e-9, 1e-9, size=n)
        order = np.argsort(-jitter)
        y_ord = labels[order]
        pos_ranks = np.flatnonzero(y_ord == 1) + 1
        mc_vals.append(float(np.mean(np.arange(1, len(pos_ranks) + 1) / pos_ranks)))
    assert exact_ap == pytest.approx(float(np.mean(mc_vals)), abs=0.003)


def test_evaluate_top5_hits_canonical_keys_and_na_holo_guard() -> None:
    sites = [
        ProjectedSite(
            rank=1,
            score=0.9,
            centroid_xyz=(10.0, 0.0, 0.0),
            residue_keys=["A:1", "A:2", "A:3"],
            n_residues=3,
            max_diameter_A=6.0,
        ),
        ProjectedSite(
            rank=2,
            score=0.7,
            centroid_xyz=(25.0, 0.0, 0.0),
            residue_keys=["A:10", "A:11", "A:12"],
            n_residues=3,
            max_diameter_A=7.0,
        ),
    ]
    true_keys = ["A:1", "A:2", "A:3", "A:4"]
    assert jaccard_index(sites[0].residue_keys, true_keys) == pytest.approx(0.75)

    res_no_holo = evaluate_top5_hits(sites, true_keys, holo_ligand_atoms=None)
    assert res_no_holo["max_ji_top5"] == pytest.approx(0.75)
    assert res_no_holo["top1_any_overlap"] is True
    assert res_no_holo["top1_ji_ge_05"] is True
    assert "top1_ji_gt_0" not in res_no_holo
    assert "top3_ji_gt_0" not in res_no_holo
    assert "top5_ji_gt_0" not in res_no_holo
    assert res_no_holo["dca_min"] is None
    assert res_no_holo["dcc_min"] is None
    assert res_no_holo["dca_hit_4a"] is None
    assert res_no_holo["dcc_hit_10a"] is None

    lig_atoms = np.array([[12.0, 0.0, 0.0], [14.0, 0.0, 0.0]])
    res_holo = evaluate_top5_hits(sites, true_keys, holo_ligand_atoms=lig_atoms)
    assert res_holo["dca_min"] == pytest.approx(2.0)
    assert res_holo["dcc_min"] == pytest.approx(3.0)
    assert res_holo["dca_hit_4a"] is True
    assert res_holo["dcc_hit_10a"] is True


def test_evaluate_top5_hits_ji_threshold_any_overlap_and_multisite() -> None:
    """Primary Top-1/3/5 hit requires JI >= 0.25 while co-reporting JI > 0 any_overlap and multi-site max JI."""
    true_keys = [f"A:{i}" for i in range(1, 11)]
    site_low = ProjectedSite(
        rank=1,
        score=0.9,
        centroid_xyz=(0.0, 0.0, 0.0),
        residue_keys=["A:1"] + [f"B:{i}" for i in range(1, 9)],
        n_residues=9,
        max_diameter_A=10.0,
    )
    site_exact = ProjectedSite(
        rank=2,
        score=0.8,
        centroid_xyz=(15.0, 0.0, 0.0),
        residue_keys=["A:1", "A:2", "A:3", "B:10", "B:11"],
        n_residues=5,
        max_diameter_A=8.0,
    )

    res_low = evaluate_top5_hits([site_low], true_keys)
    assert res_low["hit_ji_threshold"] == pytest.approx(0.25)
    assert res_low["top1_hit"] is False
    assert res_low["top5_hit"] is False
    assert res_low["top1_any_overlap"] is True
    assert res_low["top5_any_overlap"] is True

    res_both = evaluate_top5_hits([site_low, site_exact], true_keys)
    assert res_both["top1_hit"] is False
    assert res_both["top1_any_overlap"] is True
    assert res_both["top3_hit"] is True
    assert res_both["top5_hit"] is True
    assert res_both["max_ji_top5"] == pytest.approx(0.25)

    assert evaluate_top5_hits([site_low], true_keys, hit_ji_threshold=0.05)["top1_hit"] is True

    site1 = {"residue_keys": [f"A:{i}" for i in range(1, 16)], "centroid_xyz": (0.0, 0.0, 0.0)}
    site2 = {"residue_keys": [f"B:{i}" for i in range(1, 16)], "centroid_xyz": (30.0, 0.0, 0.0)}
    hits_multi = evaluate_top5_hits(
        [site1, site2],
        site1["residue_keys"] + site2["residue_keys"],
        true_sites=[site1["residue_keys"], site2["residue_keys"]],
    )
    assert hits_multi["max_ji_top5"] == pytest.approx(1.0)
    assert hits_multi["top1_hit"] is True


def test_sub3_split_fragment_cannot_earn_top1_hit() -> None:
    """1-2 residue split fragments cannot independently earn top1_hit=True."""
    site_b_13 = [f"B:{i}" for i in range(1, 14)]
    true_sites_split = [["A:278"], site_b_13]
    true_union = ["A:278", *site_b_13]

    pred_exploit = ProjectedSite(
        rank=1,
        score=0.9,
        centroid_xyz=(0.0, 0.0, 0.0),
        residue_keys=["A:278", "A:279", "A:280"],
        n_residues=3,
        max_diameter_A=6.0,
    )
    res_no_coords = evaluate_top5_hits([pred_exploit], true_union, true_sites=true_sites_split)
    assert res_no_coords["top1_hit"] is False
    assert res_no_coords["max_ji_top5"] == pytest.approx(0.0)

    ca_map = {"A:278": np.array([0.0, 0.0, 0.0])}
    for idx, k in enumerate(site_b_13):
        ca_map[k] = np.array([5.0 + 0.5 * idx, 0.0, 0.0])
    res_merged = evaluate_top5_hits([pred_exploit], true_union, true_sites=true_sites_split, ca_coords_by_key=ca_map)
    assert res_merged["top1_hit"] is False
    assert res_merged["max_ji_top5"] == pytest.approx(1.0 / 16.0)

    pred_oracle = ProjectedSite(
        rank=1,
        score=1.0,
        centroid_xyz=(5.0, 0.0, 0.0),
        residue_keys=true_union,
        n_residues=14,
        max_diameter_A=12.0,
    )
    res_oracle = evaluate_top5_hits([pred_oracle], true_union, true_sites=true_sites_split, ca_coords_by_key=ca_map)
    assert res_oracle["max_ji_top5"] == pytest.approx(1.0)
    assert res_oracle["top1_hit"] is True


def test_multi_ligand_per_instance_dcc_no_oligomer_center_collapse() -> None:
    """Per-ligand-instance list prevents oligomer-center centroid collapse on symmetric dimers."""
    lig_a = np.array([[-26.0, 0.0, 0.0], [-24.0, 0.0, 0.0]], dtype=np.float64)
    lig_b = np.array([[24.0, 0.0, 0.0], [26.0, 0.0, 0.0]], dtype=np.float64)
    oracle_site_a = ProjectedSite(
        rank=1,
        score=1.0,
        centroid_xyz=(-25.0, 1.5, 0.0),
        residue_keys=["A:1", "A:2", "A:3"],
        n_residues=3,
        max_diameter_A=6.0,
    )
    res_multi = evaluate_top5_hits(
        [oracle_site_a],
        ["A:1", "A:2", "A:3"],
        holo_ligand_atoms=[lig_a, lig_b],
    )
    assert res_multi["dcc_min"] == pytest.approx(1.5, abs=1e-9)
    assert res_multi["dcc_hit_10a"] is True
    assert res_multi["dca_min"] == pytest.approx(math.hypot(1.0, 1.5), abs=1e-9)
    assert res_multi["dca_hit_4a"] is True

    res_single = evaluate_top5_hits([oracle_site_a], ["A:1", "A:2", "A:3"], holo_ligand_atoms=lig_a)
    assert res_single["dcc_min"] == pytest.approx(1.5, abs=1e-9)
    assert res_single["dcc_hit_10a"] is True


def test_tail_and_rank_metrics() -> None:
    a = [f"R{i}" for i in range(20)]
    b = list(a)
    assert compute_rbo(a, b, p=0.9, top_frac=0.25) == pytest.approx(1.0)
    assert compute_rbo(a, [f"X{i}" for i in range(20)], p=0.9, top_frac=0.25) == pytest.approx(0.0)

    x = np.linspace(0.0, 1.0, 30)
    assert compute_weighted_kendall_tau(x, x) == pytest.approx(1.0)
    assert compute_weighted_kendall_tau(x, -x) == pytest.approx(-1.0)


def test_residue_and_rank_metrics_extreme_scale_zero_overflow_warnings() -> None:
    """Extreme finite ±0.9e308 inputs emit zero RuntimeWarnings in PR-AUC, AUROC, and weighted Kendall tau."""
    scores_alt = np.array([0.9e308, -0.9e308, 0.8e308, -0.8e308, 0.7e308, -0.7e308], dtype=np.float64)
    ref_alt = np.array([0.9e308, -0.9e308, 0.8e308, -0.8e308, 0.7e308, -0.7e308], dtype=np.float64)
    labels_alt = np.array([1, 0, 1, 0, 1, 0], dtype=int)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pr = compute_pr_auc(scores_alt, labels_alt)
        au = compute_auroc(scores_alt, labels_alt)
        kt = compute_weighted_kendall_tau(scores_alt, ref_alt)
    assert pr == pytest.approx(1.0)
    assert au == pytest.approx(1.0)
    assert kt == pytest.approx(1.0)


def test_residue_and_rank_metrics_reject_bool_complex_and_invalid_thresholds() -> None:
    """Scalar residue and rank metrics reject bool/complex score inputs and invalid scalar thresholds with zero warnings."""
    b_vec = np.array([True, False, True, False], dtype=bool)
    b_list = [True, False, True, False]
    r_vec = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    y_bin = np.array([0, 0, 1, 1], dtype=np.int8)
    y_bool = np.array([False, False, True, True], dtype=bool)
    c_scores = np.array([10 + 1j, 9 + 2j, 8, 7, 6, 5], dtype=np.complex128)
    y_six = np.array([1, 1, 0, 0, 0, 0], dtype=np.int8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Complex continuous arrays rejected cleanly with zero ComplexWarning
        with pytest.raises(ValueError, match="complex"):
            compute_auroc(c_scores, y_six)
        with pytest.raises(ValueError, match="complex"):
            compute_pr_auc(c_scores, y_six)
        with pytest.raises(ValueError, match="complex"):
            compute_enrichment_factor(c_scores, y_six, 0.2)
        with pytest.raises(ValueError, match="complex"):
            compute_mcc(c_scores, y_six)
        with pytest.raises(ValueError, match="complex"):
            compute_f1(c_scores, y_six)
        with pytest.raises(ValueError, match="complex"):
            compute_weighted_kendall_tau(c_scores, np.arange(6, dtype=float))

        # Bool continuous arrays rejected (both ndarray and list), while binary labels accept bool
        for bad_s in (b_vec, b_list):
            with pytest.raises(ValueError, match="bool"):
                compute_pr_auc(bad_s, y_bin)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="bool"):
                compute_auroc(bad_s, y_bin)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="bool"):
                compute_mcc(bad_s, y_bin)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="bool"):
                compute_f1(bad_s, y_bin)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="bool"):
                compute_enrichment_factor(bad_s, y_bin)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="bool"):
                compute_weighted_kendall_tau(bad_s, r_vec)  # type: ignore[arg-type]

        assert compute_pr_auc(r_vec, y_bool) == pytest.approx(1.0)
        assert compute_auroc(r_vec, y_bool) == pytest.approx(1.0)

        # Scalar threshold validation
        for bad_thr in (True, False, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                compute_mcc(r_vec, y_bin, threshold=bad_thr)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                compute_f1(r_vec, y_bin, threshold=bad_thr)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                compute_enrichment_factor(r_vec, y_bin, top_frac=bad_thr)  # type: ignore[arg-type]
    assert not caught


def test_evaluate_top5_hits_and_binary_label_input_validation() -> None:
    """evaluate_top5_hits rejects malformed centroids/ligands and binary metrics reject non-finite/complex labels."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # NaN/Inf/bool/complex centroids and holo ligand atoms raise ValueError
        for bad_sites, bad_lig in (
            (
                [
                    {"residue_keys": ["A:1"], "centroid_xyz": (float("nan"), 0.0, 0.0)},
                    {"residue_keys": ["A:2"], "centroid_xyz": (1.0, 2.0, 3.0)},
                ],
                np.array([[1.0, 2.0, 3.0]]),
            ),
            ([{"residue_keys": ["A:1"], "centroid_xyz": (float("inf"), 0.0, 0.0)}], np.array([[1.0, 2.0, 3.0]])),
            ([{"residue_keys": ["A:1"], "centroid_xyz": (True, 0.0, 0.0)}], np.array([[1.0, 2.0, 3.0]])),
            ([{"residue_keys": ["A:1"], "centroid_xyz": (1.0, 2.0, 3.0)}], np.array([[1.0 + 5j, 2.0, 3.0]])),
            ([{"residue_keys": ["A:1"], "centroid_xyz": (1.0, 2.0, 3.0)}], np.array([[True, False, True]])),
            ([{"residue_keys": ["A:1"], "centroid_xyz": (1.0, 2.0, 3.0)}], np.array([[float("nan"), 2.0, 3.0]])),
        ):
            with pytest.raises(ValueError):
                evaluate_top5_hits(bad_sites, ["A:2"], holo_ligand_atoms=bad_lig)  # type: ignore[arg-type]

        # Non-finite and complex binary labels raise ValueError across all binary metrics
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        for bad_labels in (
            np.array([float("nan"), 0.0, 1.0, 1.0]),
            np.array([0.0, 0.0, 1.0, float("inf")]),
            np.array([0.0, 0.0, 1.0 + 1j, 1.0]),
        ):
            for metric_fn in (compute_pr_auc, compute_auroc, compute_mcc, compute_f1, compute_enrichment_factor):
                with pytest.raises(ValueError):
                    metric_fn(scores, bad_labels)  # type: ignore[arg-type]
    assert not caught
