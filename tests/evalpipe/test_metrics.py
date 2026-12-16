"""Tests for evalpipe.metrics: residue/pocket/rank metrics and 5-axis connectivity validation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from evalpipe.hygiene import load_and_clean_structure
from evalpipe.metrics import (
    compare_connectivity_matrices,
    compute_auroc,
    compute_distance_residualized_spearman,
    compute_enrichment_factor,
    compute_f1,
    compute_mcc,
    compute_pr_auc,
    compute_rbo,
    compute_weighted_kendall_tau,
    evaluate_top5_hits,
    jaccard_index,
    validate_connectivity_matrix,
)
from evalpipe.models import ProjectedSite


def _make_synthetic_protein_geometry(n: int = 80, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic 3D folded 4-strand bundle of length N."""
    rng = np.random.default_rng(seed)
    coords = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        strand = i // 20
        pos = i % 20
        x = pos * 3.8 if strand % 2 == 0 else (19 - pos) * 3.8
        y = (strand % 2) * 6.0
        z = (strand // 2) * 6.0
        coords[i] = [x, y, z] + rng.normal(0.0, 0.2, size=3)
    return coords, cdist(coords, coords)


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
    res_merged = evaluate_top5_hits(
        [pred_exploit], true_union, true_sites=true_sites_split, ca_coords_by_key=ca_map
    )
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
    res_oracle = evaluate_top5_hits(
        [pred_oracle], true_union, true_sites=true_sites_split, ca_coords_by_key=ca_map
    )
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

    d = np.linspace(5.0, 35.0, 40)
    pure_decay = np.exp(-d / 8.0)
    signal = np.zeros(40)
    signal[30:] = 1.0
    assert abs(compute_distance_residualized_spearman(pure_decay, signal, d)) < 1e-6
    assert compute_distance_residualized_spearman(pure_decay + 0.5 * signal, signal, d) > 0.5


def test_5axis_valid_physical_matrix_passes_all_axes() -> None:
    n = 80
    _coords, dmat = _make_synthetic_protein_geometry(n=n, seed=42)
    ortho = [0, 1, 2, 3]
    allo = [16, 17, 18, 19]
    relay_hubs = [6, 7, 8, 9, 10, 11]

    rng = np.random.default_rng(123)
    mat_a = rng.normal(0.0, 0.15, size=(n, 20))
    c_mat = np.abs(mat_a @ mat_a.T)
    for a in ortho:
        for x in allo:
            c_mat[a, x] = c_mat[x, a] = 2.5
    for k in range(19):
        c_mat[k, k + 1] = c_mat[k + 1, k] = 3.0

    report = validate_connectivity_matrix(
        c_mat, dmat, ortho_indices=ortho, allo_indices=allo, relay_hub_indices=relay_hubs
    )
    assert report["n_nonfinite"] == 0
    assert report["axis1"]["passed"] is True
    assert report["axis1"]["eta_sym"] <= 1e-12
    assert report["axis2"]["passed"] is True
    assert report["axis2"]["pr_sigma"] >= min(5.0, 0.05 * n)
    assert report["axis3"]["passed"] is True
    assert report["axis3"]["anti_proximity_passed"] is True
    assert report["axis3"]["mwu_p"] < 0.05
    assert report["axis3"]["cliffs_delta"] >= 0.25
    assert report["axis4"]["passed"] is True
    assert report["axis4"]["n_paths_found"] >= 1
    assert report["axis4"]["relay_auroc"] is not None
    assert report["axis4"]["relay_auroc"] >= 0.65
    assert report["all_axes_passed"] is True


def test_5axis_catches_asymmetry_rank1_and_euclidean_decay() -> None:
    n = 60
    _coords, dmat = _make_synthetic_protein_geometry(n=n, seed=7)
    ortho = [0, 1, 2]
    allo = [17, 18, 19]

    s = np.linspace(0.5, 2.0, n)
    rep_rank1 = validate_connectivity_matrix(np.outer(s, s), dmat, ortho, allo)
    assert rep_rank1["axis1"]["passed"] is True
    assert rep_rank1["axis2"]["passed"] is False
    assert rep_rank1["axis2"]["pr_sigma"] < min(5.0, 0.05 * n)

    rep_euclid = validate_connectivity_matrix(np.exp(-dmat / 5.0), dmat, ortho, allo)
    assert rep_euclid["axis3"]["anti_proximity_passed"] is False
    assert abs(rep_euclid["axis3"]["rho_neg_dist"]) >= 0.85
    assert rep_euclid["axis3"]["passed"] is False

    rng = np.random.default_rng(9)
    rep_asym = validate_connectivity_matrix(rng.uniform(0.0, 1.0, size=(n, n)), dmat, ortho, allo)
    assert rep_asym["axis1"]["eta_sym"] > 0.1
    assert rep_asym["axis1"]["passed"] is False


def test_axis5_compare_connectivity_matrices() -> None:
    n = 50
    _coords, dmat = _make_synthetic_protein_geometry(n=n, seed=11)
    rng = np.random.default_rng(12)
    mat_b = rng.normal(0.0, 1.0, size=(n, 15))
    c_ideal = 0.5 * (mat_b @ mat_b.T + (mat_b @ mat_b.T).T)

    noise_small = rng.normal(0.0, 0.02 * float(np.std(c_ideal)), size=(n, n))
    c_mild = c_ideal + 0.5 * (noise_small + noise_small.T)
    cmp_mild = compare_connectivity_matrices(c_ideal, c_mild, dmat)
    assert cmp_mild["n_nonfinite"] == 0
    assert cmp_mild["mantel_spearman_rho"] >= 0.95
    assert cmp_mild["rel_frobenius_error"] <= 0.15
    assert cmp_mild["g4_passed"] is True
    assert cmp_mild["g5_passed"] is True

    cmp_bad = compare_connectivity_matrices(c_ideal, rng.normal(0.0, 5.0, size=(n, n)), dmat)
    assert cmp_bad["g4_passed"] is False
    assert cmp_bad["g5_passed"] is False
    assert cmp_bad["symmetry_drift"] > 0.5


@pytest.mark.requires_structures
def test_connectivity_validation_permutation_invariance(
    repo_paths: dict[str, Path],
    ref_site_keys: dict[str, list[str]],
) -> None:
    """validate_connectivity_matrix is strictly invariant to residue-order permutations."""
    s4 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    keys = [r.key for r in s4.residues]
    ortho_idx = [s4.key_to_idx[k] for k in ref_site_keys["obe_ortho"] if k in s4.key_to_idx]
    allo_idx = [s4.key_to_idx[k] for k in ref_site_keys["obe_switch2"] if k in s4.key_to_idx]

    rng = np.random.default_rng(77)
    mat_b = rng.normal(0.0, 0.2, size=(n, 16))
    c_mat = np.abs(mat_b @ mat_b.T)
    for a in ortho_idx:
        for x in allo_idx:
            c_mat[a, x] = c_mat[x, a] = 2.0
    base_val = validate_connectivity_matrix(c_mat, s4.ca_dmat, ortho_idx, allo_idx, residue_keys=keys)

    for seed in (101, 202, 303):
        perm = np.random.default_rng(seed).permutation(n)
        inv_perm = np.empty(n, dtype=int)
        inv_perm[perm] = np.arange(n)

        perm_val = validate_connectivity_matrix(
            c_mat[np.ix_(perm, perm)],
            s4.ca_dmat[np.ix_(perm, perm)],
            [int(inv_perm[i]) for i in ortho_idx],
            [int(inv_perm[i]) for i in allo_idx],
            residue_keys=[keys[i] for i in perm],
        )
        assert perm_val["axis1"]["eta_sym"] == pytest.approx(base_val["axis1"]["eta_sym"], abs=1e-12)
        assert perm_val["axis2"]["pr_sigma"] == pytest.approx(base_val["axis2"]["pr_sigma"], abs=1e-12)
        assert perm_val["axis3"]["rho_neg_dist"] == pytest.approx(base_val["axis3"]["rho_neg_dist"], abs=1e-12)
        assert perm_val["axis3"]["cliffs_delta"] == pytest.approx(base_val["axis3"]["cliffs_delta"], abs=1e-12)
        assert perm_val["axis3"]["mwu_p"] == pytest.approx(base_val["axis3"]["mwu_p"], abs=1e-12)
        perm_cfb_mapped = np.array(perm_val["axis4"]["cfb_scores"])[inv_perm]
        np.testing.assert_allclose(perm_cfb_mapped, base_val["axis4"]["cfb_scores"], atol=1e-12)
