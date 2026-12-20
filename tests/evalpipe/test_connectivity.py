"""Tests for evalpipe.connectivity: 5-axis matrix validation, Kirchhoff CFB, Rice R^2, and .npz directory comparison."""

from __future__ import annotations

import itertools
import math
import warnings
from fractions import Fraction
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from scipy.spatial.distance import cdist

import evalpipe.stats as ep_stats
from evalpipe.connectivity import (
    _compute_nonparam_distance_r2,
    _compute_subset_current_flow_betweenness,
    _fit_monotone_decay,
    _pava_nonincreasing,
    _select_stiff_threshold,
    compare_connectivity_directories,
    compare_connectivity_matrices,
    compute_distance_residualized_spearman,
    validate_connectivity_matrix,
)
from evalpipe.hygiene import load_and_clean_structure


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


def test_distance_residualized_spearman_removes_pure_decay_and_recovers_signal() -> None:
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
    relay_hubs = [i for i in range(n) if i not in ortho_idx and i not in allo_idx][:8]
    base_val = validate_connectivity_matrix(
        c_mat,
        s4.ca_dmat,
        ortho_idx,
        allo_idx,
        relay_hub_indices=relay_hubs,
        residue_keys=keys,
    )

    for seed in (101, 202, 303):
        perm = np.random.default_rng(seed).permutation(n)
        inv_perm = np.empty(n, dtype=int)
        inv_perm[perm] = np.arange(n)

        perm_val = validate_connectivity_matrix(
            c_mat[np.ix_(perm, perm)],
            s4.ca_dmat[np.ix_(perm, perm)],
            [int(inv_perm[i]) for i in ortho_idx],
            [int(inv_perm[i]) for i in allo_idx],
            relay_hub_indices=[int(inv_perm[i]) for i in relay_hubs],
            residue_keys=[keys[i] for i in perm],
        )
        assert perm_val["axis1"]["eta_sym"] == pytest.approx(base_val["axis1"]["eta_sym"], abs=1e-12)
        assert perm_val["axis2"]["pr_sigma"] == pytest.approx(base_val["axis2"]["pr_sigma"], abs=1e-12)
        assert perm_val["axis2"]["pr_sigma_centered"] == pytest.approx(
            base_val["axis2"]["pr_sigma_centered"], abs=1e-12
        )
        assert perm_val["axis3"]["rho_neg_dist"] == pytest.approx(base_val["axis3"]["rho_neg_dist"], abs=1e-12)
        assert perm_val["axis3"]["cliffs_delta"] == pytest.approx(base_val["axis3"]["cliffs_delta"], abs=1e-12)
        assert perm_val["axis3"]["mwu_p"] == pytest.approx(base_val["axis3"]["mwu_p"], abs=1e-12)
        perm_cfb_mapped = np.array(perm_val["axis4"]["cfb_scores"])[inv_perm]
        np.testing.assert_allclose(perm_cfb_mapped, base_val["axis4"]["cfb_scores"], atol=1e-12)


def test_connectivity_axis2_centered_coarse_axis4_no_zero_rubberstamp_and_axis5_scale_invariance() -> None:
    """Zero matrices are never rubber-stamped on Axis 4, coarse lifted blocks pass Axis 2, fast mode skips Axes 3-4, and Axis 5 is scale-invariant."""
    n = 96
    _coords, dmat = _make_synthetic_protein_geometry(n=n, seed=19)
    ortho = [0, 1, 2, 3]
    allo = [16, 17, 18, 19]
    sec = [40, 41, 42, 43]

    # Zero matrix must never be rubber-stamped passed=True on Axis 4
    c_zero = np.zeros((n, n), dtype=np.float64)
    rep_zero_nohub = validate_connectivity_matrix(c_zero, dmat, ortho, allo, relay_hub_indices=None)
    assert rep_zero_nohub["axis4"]["passed"] is None
    assert rep_zero_nohub["axis4"]["cfb_scores"] == []

    rep_zero_hub = validate_connectivity_matrix(c_zero, dmat, ortho, allo, relay_hub_indices=[8, 9, 10])
    assert rep_zero_hub["axis4"]["passed"] is False
    assert rep_zero_hub["axis4"]["status"] == "failed_zero_matrix"

    # Positive lifted K=12 coarse matrix (large positive baseline + K=12 off-diag structure)
    # passes Axis 2 via double-centered pr_sigma_centered while a genuine rank-1 matrix still fails.
    k_blocks = 12
    rng = np.random.default_rng(77)
    g_k = rng.normal(0.0, 0.3, size=(k_blocks, k_blocks))
    c_k = 5.0 + 0.5 * (g_k + g_k.T) + np.eye(k_blocks) * 2.0  # Strongly positive -> raw PR dominated by top mode
    block_assign = np.arange(n) % k_blocks
    c_lifted = c_k[np.ix_(block_assign, block_assign)]
    np.fill_diagonal(c_lifted, 0.0)
    rep_coarse = validate_connectivity_matrix(
        c_lifted,
        dmat,
        ortho,
        allo,
        coarsening_k_blocks=k_blocks,
        evaluate_axes_3_4=False,
    )
    assert rep_coarse["axes_evaluated"] == ["axis1", "axis2"]
    assert rep_coarse["axis3"] is None
    assert rep_coarse["axis4"] is None
    assert rep_coarse["axis2"]["pr_sigma_centered"] >= rep_coarse["axis2"]["pr_threshold_centered"]
    assert rep_coarse["axis2"]["passed"] is True

    # Genuine rank-1 matrix must still fail Axis 2 even with double centering
    v = np.linspace(0.5, 2.0, n)
    rep_r1 = validate_connectivity_matrix(
        np.outer(v, v), dmat, ortho, allo, coarsening_k_blocks=k_blocks, evaluate_axes_3_4=False
    )
    assert rep_r1["axis2"]["passed"] is False

    # Axis 3 exclude_indices excludes secondary sites and keeps homo-oligomer control pairs intra-subunit
    keys_dimer = [f"A:{i + 1}" for i in range(n // 2)] + [f"B:{i + 1}" for i in range(n // 2)]
    mat_b = rng.normal(0.0, 0.2, size=(n, 16))
    c_pos = np.abs(mat_b @ mat_b.T)
    for a in ortho:
        for x in allo:
            c_pos[a, x] = c_pos[x, a] = 2.0
    rep_excl = validate_connectivity_matrix(
        c_pos,
        dmat,
        ortho,
        allo,
        residue_keys=keys_dimer,
        exclude_indices=sec,
        evaluate_axes_3_4=True,
    )
    assert rep_excl["axes_evaluated"] == ["axis1", "axis2", "axis3"]
    assert rep_excl["axis3"]["n_secondary_excluded"] == len(sec)
    assert rep_excl["axis4"]["passed"] is None

    # exclude_indices=None (targets without secondary sites) must not raise TypeError
    rep_no_excl = validate_connectivity_matrix(
        c_pos,
        dmat,
        ortho,
        allo,
        residue_keys=keys_dimer,
        exclude_indices=None,
        evaluate_axes_3_4=True,
    )
    assert rep_no_excl["axis3"]["n_secondary_excluded"] == 0

    # Scale-invariant Axis 5 fidelity: global 0.5x rescaling passes noise_fidelity_passed
    c_ideal = 0.5 * (mat_b @ mat_b.T + (mat_b @ mat_b.T).T)
    np.fill_diagonal(c_ideal, 0.0)
    cmp_scaled = compare_connectivity_matrices(c_ideal, 0.5 * c_ideal, ca_dmat=dmat)
    assert cmp_scaled["offdiag_rel_frobenius_error_norm"] == pytest.approx(0.0, abs=1e-12)
    assert cmp_scaled["coarsening_fidelity_passed"] is True
    assert cmp_scaled["noise_fidelity_passed"] is True
    assert cmp_scaled["g4_passed"] is True
    assert cmp_scaled["g5_passed"] is True


def test_connectivity_axis2_additive_axis3_homodimer_axis4_2node_and_scale_invariance() -> None:
    """Verify intra-subunit homodimer control parity, additive rank-2 Axis 2 rejection, 2-node component CFB, and tiny-scale invariance."""
    # Zero-signal symmetric homodimer matches monomer ground truth (no inter-chain background leak)
    pts_a = []
    for i in range(4):
        pts_a.append([float(i) * 0.2, 0.0, 0.0])
    for i in range(4):
        pts_a.append([20.0 + float(i) * 0.2, 0.0, 0.0])
    for i in range(6):
        ang = 0.6 + (2.0 * math.pi - 1.2) * (i / 5.0)
        pts_a.append([20.0 * math.cos(ang), 20.0 * math.sin(ang), 0.0])
    for i in range(16):
        ang = 2.0 * math.pi * (i / 16.0)
        pts_a.append([12.0 * math.cos(ang), 12.0 * math.sin(ang), 0.0])
    pts_a_arr = np.asarray(pts_a, dtype=np.float64)
    pts_b_arr = pts_a_arr + np.array([0.0, 0.0, 16.0])
    coords_dimer = np.vstack([pts_a_arr, pts_b_arr])
    m_sub = pts_a_arr.shape[0]
    n_dimer = coords_dimer.shape[0]
    dmat_dimer = np.linalg.norm(coords_dimer[:, None, :] - coords_dimer[None, :, :], axis=-1)
    keys_dimer = [f"A:{i + 1}" for i in range(m_sub)] + [f"B:{i + 1}" for i in range(m_sub)]

    c_dimer = np.zeros((n_dimer, n_dimer), dtype=np.float64)
    for i in range(m_sub):
        for j in range(i + 1, m_sub):
            val = 1.0 + 0.02 * math.cos(0.7 * i + 1.3 * j)
            c_dimer[i, j] = c_dimer[j, i] = val
            c_dimer[m_sub + i, m_sub + j] = c_dimer[m_sub + j, m_sub + i] = val
    for a in range(4):
        for j in range(4, m_sub):
            c_dimer[a, j] = c_dimer[j, a] = 1.0
            c_dimer[m_sub + a, m_sub + j] = c_dimer[m_sub + j, m_sub + a] = 1.0

    rep_mono = validate_connectivity_matrix(
        c_dimer[:m_sub, :m_sub],
        dmat_dimer[:m_sub, :m_sub],
        ortho_indices=[0, 1, 2, 3],
        allo_indices=[4, 5, 6, 7],
        residue_keys=keys_dimer[:m_sub],
    )
    rep_dimer = validate_connectivity_matrix(
        c_dimer,
        dmat_dimer,
        ortho_indices=[0, 1, 2, 3, m_sub, m_sub + 1, m_sub + 2, m_sub + 3],
        allo_indices=[4, 5, 6, 7, m_sub + 4, m_sub + 5, m_sub + 6, m_sub + 7],
        residue_keys=keys_dimer,
    )
    assert rep_mono["axis3"]["passed"] is False
    assert rep_dimer["axis3"]["intra_subunit_restricted"] is True
    assert rep_dimer["axis3"]["passed"] is False
    assert rep_dimer["axis3"]["cliffs_delta"] == pytest.approx(0.0, abs=1e-12)
    assert rep_dimer["axis3"]["n_bg_pairs"] == 2 * rep_mono["axis3"]["n_bg_pairs"]

    # Pure 1D additive rank-2 matrices C_ij = u_i + u_j must fail Axis 2 across all k_blocks
    n_a2 = 100
    _, dmat_a2 = _make_synthetic_protein_geometry(n=n_a2, seed=5)
    rng = np.random.default_rng(7)
    for u_vec in (
        np.linspace(0.5, 2.0, n_a2),
        np.array([(-1.0) ** i * (1.0 + 0.01 * i) for i in range(n_a2)]),
        rng.normal(0.0, 1.0, size=n_a2),
        rng.standard_cauchy(size=n_a2).clip(-100, 100),
    ):
        c_add = u_vec[:, None] + u_vec[None, :]
        for k_blk in (None, 12, 4):
            rep_add = validate_connectivity_matrix(
                c_add, dmat_a2, [0, 1], [50, 51], coarsening_k_blocks=k_blk, evaluate_axes_3_4=False
            )
            assert rep_add["axis2"]["pr_sigma_centered"] == 0.0
            assert rep_add["axis2"]["passed"] is False

    # Detached 2-node connected component containing ortho+allo must not raise ZeroDivisionError
    coords50 = np.zeros((50, 3), dtype=np.float64)
    for i in range(48):
        coords50[i] = [float(i) * 3.8, 0.0, 0.0]
    coords50[48] = [500.0, 0.0, 0.0]
    coords50[49] = [503.8, 0.0, 0.0]
    d50 = np.linalg.norm(coords50[:, None, :] - coords50[None, :, :], axis=-1)
    c50 = rng.uniform(0.1, 1.0, size=(50, 50))
    c50 = 0.5 * (c50 + c50.T)
    np.fill_diagonal(c50, 0.0)
    keys50 = [f"A:{i + 1}" for i in range(48)] + ["B:1", "B:2"]
    rep_2comp = validate_connectivity_matrix(
        c50, d50, ortho_indices=[0, 1, 48], allo_indices=[20, 21, 49], residue_keys=keys50, relay_hub_indices=[10, 11]
    )
    assert rep_2comp["axis4"]["status"] == "evaluated"

    # Scale invariance in Axis 4 (1e-13) and Axis 5 (1e-15)
    rep_base_a4 = validate_connectivity_matrix(
        c50, d50, ortho_indices=[0, 1], allo_indices=[20, 21], relay_hub_indices=[10, 11]
    )
    rep_tiny_a4 = validate_connectivity_matrix(
        c50 * 1e-13, d50, ortho_indices=[0, 1], allo_indices=[20, 21], relay_hub_indices=[10, 11]
    )
    assert rep_tiny_a4["axis4"]["status"] == rep_base_a4["axis4"]["status"] == "evaluated"
    assert rep_tiny_a4["axis4"]["relay_auroc"] == pytest.approx(rep_base_a4["axis4"]["relay_auroc"], abs=1e-12)

    cmp_neg_tiny = compare_connectivity_matrices(1e-15 * c50, -1e-15 * c50, d50)
    assert cmp_neg_tiny["offdiag_rel_frobenius_error_norm"] == pytest.approx(2.0, abs=1e-12)
    assert cmp_neg_tiny["g5_passed"] is False

    cmp_pos_tiny = compare_connectivity_matrices(c50, 1e-15 * c50, d50)
    assert cmp_pos_tiny["offdiag_rel_frobenius_error_norm"] == pytest.approx(0.0, abs=1e-12)
    assert cmp_pos_tiny["g5_passed"] is True

    with pytest.raises(ValueError, match="ca_dmat"):
        compare_connectivity_matrices(c50, c50, ca_dmat=None)  # type: ignore[arg-type]


def test_isotonic_weighted_ties_extreme_scales_and_axis2_small_n_guards() -> None:
    """Weighted tie-collapsed PAVA is permutation-invariant, extreme scales stay finite, and small-N rank-1/additive matrices fail Axis 2."""
    # Exact weighted PAVA on tied distances is permutation-invariant
    d_ex = np.array([10.0, 10.0, 12.0])
    _, yh1 = _fit_monotone_decay(d_ex, np.array([1.0, 5.0, 4.0]))
    _, yh2 = _fit_monotone_decay(d_ex, np.array([5.0, 1.0, 4.0]))
    np.testing.assert_allclose(yh1, [10.0 / 3.0, 10.0 / 3.0], atol=1e-12)
    np.testing.assert_allclose(yh2, yh1, atol=1e-15)

    d_tied = np.array([10.0, 10.0, 12.0, 14.0, 16.0])
    s_tied = np.array([1.0, 5.0, 4.0, 2.0, 0.5])
    ref_tied = np.array([0.0, 1.0, 0.5, 0.2, 0.1])
    swap_pair = np.array([1, 0, 2, 3, 4])
    rho1 = compute_distance_residualized_spearman(s_tied, ref_tied, d_tied)
    rho2 = compute_distance_residualized_spearman(s_tied[swap_pair], ref_tied[swap_pair], d_tied[swap_pair])
    assert rho1 == pytest.approx(rho2, abs=1e-12)

    # Symmetric 50-aa helix homodimer Chain A<->B swap has 0.0 Axis 3 drift
    ca_a = np.array(
        [[3.5 * math.cos(i * 1.15), 3.5 * math.sin(i * 1.15), 1.5 * i] for i in range(25)],
        dtype=np.float64,
    )
    ca_ab = np.vstack([ca_a, ca_a + np.array([0.0, 80.0, 0.0])])
    d_ab = cdist(ca_ab, ca_ab)
    keys_ab = [f"A:{i + 1}" for i in range(25)] + [f"B:{i + 1}" for i in range(25)]
    c_ab = np.zeros((50, 50), dtype=np.float64)
    for i in range(25):
        for j in range(i + 11, 25):
            sep = j - i
            if sep == 11:
                c_ab[i, j] = c_ab[j, i] = 0.0
                c_ab[25 + i, 25 + j] = c_ab[25 + j, 25 + i] = 6.0
            elif sep == 12:
                c_ab[i, j] = c_ab[j, i] = 3.2
                c_ab[25 + i, 25 + j] = c_ab[25 + j, 25 + i] = 3.2
            else:
                val = max(0.1, 2.5 - 0.15 * (sep - 13))
                c_ab[i, j] = c_ab[j, i] = val
                c_ab[25 + i, 25 + j] = c_ab[25 + j, 25 + i] = val
    for a, x in [(0, 12), (1, 13), (2, 14), (25, 37), (26, 38), (27, 39)]:
        c_ab[a, x] = c_ab[x, a] = 3.5
    ortho_ab = [0, 1, 2, 25, 26, 27]
    allo_ab = [12, 13, 14, 37, 38, 39]
    rep_ab = validate_connectivity_matrix(c_ab, d_ab, ortho_ab, allo_ab, residue_keys=keys_ab)
    swap_ab = np.r_[np.arange(25, 50), np.arange(0, 25)]
    inv_ab = np.argsort(swap_ab)
    rep_ba = validate_connectivity_matrix(
        c_ab[np.ix_(swap_ab, swap_ab)],
        d_ab[np.ix_(swap_ab, swap_ab)],
        [int(inv_ab[i]) for i in ortho_ab],
        [int(inv_ab[i]) for i in allo_ab],
        residue_keys=[keys_ab[i] for i in swap_ab],
    )
    assert rep_ab["axis3"]["mwu_p"] == pytest.approx(rep_ba["axis3"]["mwu_p"], abs=1e-12)
    assert rep_ab["axis3"]["cliffs_delta"] == pytest.approx(rep_ba["axis3"]["cliffs_delta"], abs=1e-12)
    assert rep_ab["axis3"]["passed"] == rep_ba["axis3"]["passed"]

    # Extreme finite scales (1e+100, 1e-100, 1e+160, 1e-160) never overflow/underflow
    rng = np.random.default_rng(77)
    n_m = 60
    d_m = np.abs(np.arange(n_m)[:, None] - np.arange(n_m)[None, :]) * 3.8
    c_good = rng.normal(0.0, 1.0, size=(n_m, n_m))
    c_good = 0.5 * (c_good + c_good.T)
    np.fill_diagonal(c_good, 0.0)
    rep_base = validate_connectivity_matrix(c_good, d_m, [0, 1], [50, 51], evaluate_axes_3_4=False)
    for scale in (1e-100, 1e100):
        rep_s = validate_connectivity_matrix(c_good * scale, d_m, [0, 1], [50, 51], evaluate_axes_3_4=False)
        assert rep_s["axis2"]["passed"] is True
        assert rep_s["axis2"]["pr_sigma"] == pytest.approx(rep_base["axis2"]["pr_sigma"], rel=1e-10)
        assert rep_s["axis2"]["pr_sigma_centered"] == pytest.approx(rep_base["axis2"]["pr_sigma_centered"], rel=1e-10)
    for scale5 in (1e-160, 1e160):
        cmp_ext = compare_connectivity_matrices(c_good, c_good * scale5, d_m)
        for key in (
            "mantel_spearman_rho",
            "rel_frobenius_error",
            "offdiag_rel_frobenius_error",
            "offdiag_rel_frobenius_error_norm",
            "eta_sym_approx",
        ):
            assert math.isfinite(float(cmp_ext[key])), f"{key} non-finite at scale {scale5}"
        assert cmp_ext["offdiag_rel_frobenius_error_norm"] == pytest.approx(0.0, abs=1e-12)
        assert cmp_ext["g5_passed"] is True

    # Pure 1D additive u_i + u_j and rank-1 u_i * u_j must fail Axis 2 even for N <= 40 / N <= 20
    for n_small in (15, 20, 30, 40, 100):
        d_s = np.abs(np.arange(n_small)[:, None] - np.arange(n_small)[None, :]) * 3.8
        u_lin = np.linspace(-1.0, 1.0, n_small)
        c_add = u_lin[:, None] + u_lin[None, :]
        np.fill_diagonal(c_add, 0.0)
        r_add = validate_connectivity_matrix(c_add, d_s, [0, 1], [n_small - 2, n_small - 1], evaluate_axes_3_4=False)
        assert r_add["axis2"]["passed"] is False
        assert r_add["axis2"]["pr_sigma_centered"] == 0.0

        u_pos = np.linspace(1.0, 5.0, n_small)
        c_r1 = np.outer(u_pos, u_pos)
        np.fill_diagonal(c_r1, 0.0)
        r_r1 = validate_connectivity_matrix(c_r1, d_s, [0, 1], [n_small - 2, n_small - 1], evaluate_axes_3_4=False)
        assert r_r1["axis2"]["passed"] is False

        u_spike = np.zeros(n_small, dtype=np.float64)
        u_spike[:2] = [100.0, 1.0]
        c_sp = np.outer(u_spike, u_spike)
        np.fill_diagonal(c_sp, 0.0)
        r_sp = validate_connectivity_matrix(c_sp, d_s, [0, 1], [n_small - 2, n_small - 1], evaluate_axes_3_4=False)
        assert r_sp["axis2"]["passed"] is False


def test_axis4_nonnegative_cfb_huge_scale_and_empty_intermediate_hubs() -> None:
    """Axis 4 CFB stays nonnegative on disconnected/pendant graphs, survives 0.9e308 scales, fails empty intermediate hubs, and matches protocol docs."""
    # Disconnected non-hub component must not outrank connected relay hubs,
    # and all CFB scores (including pendant dead-end nodes and 3-node bridges) are strictly >= 0.0.
    n = 30
    ca = np.zeros((n, 3), dtype=np.float64)
    for i in range(20):
        ca[i] = [3.2 * math.cos(1.1 * i), 3.2 * math.sin(1.1 * i), 0.9 * i]
    for i in range(20, 30):
        j = i - 20
        ca[i] = [100.0 + 3.2 * math.cos(1.1 * j), 3.2 * math.sin(1.1 * j), 0.9 * j]
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    adj = (dmat > 0.0) & (dmat <= 8.0)
    c_mat = np.full((n, n), 0.01, dtype=np.float64)
    np.fill_diagonal(c_mat, 0.0)
    for h in (9, 10):
        for j in range(20):
            if adj[h, j]:
                c_mat[h, j] = c_mat[j, h] = 10.0

    r_1c = validate_connectivity_matrix(
        c_mat[:20, :20],
        dmat[:20, :20],
        [0, 1],
        [18, 19],
        contact_adj=adj[:20, :20],
        relay_hub_indices=[9, 10],
        evaluate_axes_3_4=True,
    )
    r_2c = validate_connectivity_matrix(
        c_mat,
        dmat,
        [0, 1],
        [18, 19],
        contact_adj=adj,
        relay_hub_indices=[9, 10],
        evaluate_axes_3_4=True,
    )
    assert r_1c["axis4"]["relay_auroc"] == pytest.approx(1.0)
    assert r_1c["axis4"]["passed"] is True
    assert r_2c["axis4"]["relay_auroc"] == pytest.approx(1.0)
    assert r_2c["axis4"]["passed"] is True
    assert all(val >= 0.0 for val in r_2c["axis4"]["cfb_scores"])
    assert r_2c["axis4"]["cfb_scores"][9] > 0.0
    assert r_2c["axis4"]["cfb_scores"][10] > 0.0
    assert r_2c["axis4"]["cfb_scores"][25] == 0.0

    # Dead-end pendant node attached to a connected component also stays >= 0.0 (exact 0.0)
    adj_pend = np.zeros((4, 4), dtype=bool)
    adj_pend[0, 1] = adj_pend[1, 0] = True
    adj_pend[1, 2] = adj_pend[2, 1] = True
    adj_pend[1, 3] = adj_pend[3, 1] = True  # node 3 is a dead-end pendant
    c_pend = adj_pend.astype(np.float64)
    d_pend = np.full((4, 4), 10.0, dtype=np.float64)
    np.fill_diagonal(d_pend, 0.0)
    r_pend = validate_connectivity_matrix(
        c_pend,
        d_pend,
        [0],
        [2],
        contact_adj=adj_pend,
        relay_hub_indices=[1],
        evaluate_axes_3_4=True,
    )
    assert r_pend["axis4"]["cfb_scores"][1] == pytest.approx(1.0, abs=1e-12)
    assert r_pend["axis4"]["cfb_scores"][3] == pytest.approx(0.0, abs=1e-12)
    assert r_pend["axis4"]["relay_auroc"] == pytest.approx(1.0)
    assert r_pend["axis4"]["passed"] is True

    # Finite 0.9e308 symmetric matrix never overflows 0.5*(C + C.T) in Axes 1-5
    c_huge = (c_mat[:20, :20] / float(np.max(np.abs(c_mat[:20, :20])))) * 0.9e308
    assert np.all(np.isfinite(c_huge))
    r_huge = validate_connectivity_matrix(
        c_huge,
        dmat[:20, :20],
        [0, 1],
        [18, 19],
        contact_adj=adj[:20, :20],
        relay_hub_indices=[9, 10],
        evaluate_axes_3_4=True,
    )
    assert r_huge["n_nonfinite"] == 0
    assert r_huge["axis1"]["passed"] is True
    assert math.isfinite(r_huge["axis2"]["iqr_offdiag"])
    assert r_huge["axis4"]["relay_auroc"] == pytest.approx(1.0)
    assert r_huge["axis4"]["passed"] is True

    rng_lr = np.random.default_rng(17)
    c_lr_base = rng_lr.normal(0.0, 1.0, size=(20, 20))
    c_lr_base = 0.5 * (c_lr_base + c_lr_base.T)
    np.fill_diagonal(c_lr_base, 0.0)
    c_lr_huge = (c_lr_base / float(np.max(np.abs(c_lr_base)))) * 0.9e308
    cmp_huge = compare_connectivity_matrices(c_lr_huge, c_lr_huge, dmat[:20, :20])
    assert cmp_huge["n_nonfinite"] == 0
    assert cmp_huge["mantel_spearman_rho"] == pytest.approx(1.0, abs=1e-12)
    assert cmp_huge["offdiag_rel_frobenius_error_norm"] == pytest.approx(0.0, abs=1e-12)
    assert cmp_huge["g4_passed"] is True
    assert cmp_huge["g5_passed"] is True

    # Non-zero matrix with relay_hub_indices supplied and empty intermediate_nodes fails Axis 4
    r_empty_inter = validate_connectivity_matrix(
        c_mat[:4, :4],
        dmat[:4, :4],
        [0, 1],
        [2, 3],
        relay_hub_indices=[1],
        evaluate_axes_3_4=True,
    )
    assert r_empty_inter["axis4"]["passed"] is False
    assert r_empty_inter["axis4"]["status"] == "failed_no_intermediate_hubs"
    assert r_empty_inter["all_axes_passed"] is False

    # Evaluation protocol v3.5 matches code (no dead prevalence_covariate_ols_check, IQR under Axis 2)
    proto_path = Path(__file__).resolve().parents[2] / "docs" / "protocol" / "evaluation_protocol.md"
    proto_text = proto_path.read_text(encoding="utf-8")
    assert "prevalence_covariate_ols_check" not in proto_text
    assert not hasattr(ep_stats, "prevalence_covariate_ols_check")
    assert "prevalence_bias_warning" in proto_text
    assert "size_residualized_sep_auroc" in proto_text
    axis1_line = next(line for line in proto_text.splitlines() if "Axis 1" in line and line.lstrip().startswith("- "))
    axis2_line = next(line for line in proto_text.splitlines() if "Axis 2" in line and line.lstrip().startswith("- "))
    assert r"\text{IQR}(C_{\text{off-diag}}) > 0" not in axis1_line
    assert r"\text{IQR}(C_{\text{off-diag}}) > 0" in axis2_line


def test_axis2_anti_rank1_bypass_and_disconnected_cfb_bridge() -> None:
    """Rank-1 outer products and 1-hub stars fail Axis 2 across all N/K; zero-conductance bridges isolate CFB components."""
    # Pure rank-1 outer products (±u u^T, positive & signed, with/without zeroed diag),
    # constant/additive + rank-1, and 1-hub star matrices must fail Axis 2 across all N and K.
    u_pos20 = np.full(20, 1.0, dtype=np.float64)
    u_pos20[0] = 1000.0
    u_pos20[1:4] = 10.0
    rng = np.random.default_rng(77)
    a20 = rng.normal(0.0, 25.0, size=20)
    rank1_cases = [
        ("N=5 pos", np.outer([1000.0, 2.0, 2.0, 1.0, 1.0], [1000.0, 2.0, 2.0, 1.0, 1.0]), None),
        ("N=5 neg", -np.outer([1000.0, 2.0, 2.0, 1.0, 1.0], [1000.0, 2.0, 2.0, 1.0, 1.0]), None),
        ("N=5 signed", np.outer([-100.0, 100.0, 100.0, 1e-3, 2e-3], [-100.0, 100.0, 100.0, 1e-3, 2e-3]), None),
        ("N=20 pos", np.outer(u_pos20, u_pos20), None),
        ("N=20 pos + const", 5000.0 + np.outer(u_pos20, u_pos20), None),
        ("N=20 pos + additive", a20[:, None] + a20[None, :] + np.outer(u_pos20, u_pos20), None),
        (
            "N=40 signed",
            np.outer(
                np.r_[[-100.0, 100.0, 100.0], np.linspace(1e-3, 2e-3, 37)],
                np.r_[[-100.0, 100.0, 100.0], np.linspace(1e-3, 2e-3, 37)],
            ),
            None,
        ),
        (
            "N=100 K=4 signed",
            np.outer(
                np.r_[[-100.0, 100.0, 100.0], np.linspace(1e-3, 2e-3, 97)],
                np.r_[[-100.0, 100.0, 100.0], np.linspace(1e-3, 2e-3, 97)],
            ),
            4,
        ),
    ]
    star_10 = np.zeros((10, 10), dtype=np.float64)
    star_10[0, 1:] = star_10[1:, 0] = [10.0, 10.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    rank1_cases.append(("N=10 star limit", star_10, None))

    for label, c_bad, k_b in rank1_cases:
        n_c = c_bad.shape[0]
        d_c = np.full((n_c, n_c), 15.0, dtype=np.float64)
        np.fill_diagonal(d_c, 0.0)
        for zero_diag in (False, True):
            c_test = c_bad.copy()
            if zero_diag:
                np.fill_diagonal(c_test, 0.0)
            rep = validate_connectivity_matrix(c_test, d_c, [0], [1], coarsening_k_blocks=k_b, evaluate_axes_3_4=False)
            assert rep["axis2"]["passed"] is False, f"{label} (zero_diag={zero_diag}) bypassed Axis 2"
            assert rep["axis2"]["rank1_degenerate"] is True

    # Legitimate positive K=4 and K=12 lifted block matrices with huge constant baselines still pass Axis 2
    for k_blk in (4, 12):
        g_k = rng.normal(0.0, 0.3, size=(k_blk, k_blk))
        c_k = 1e6 + 0.5 * (g_k + g_k.T) + np.eye(k_blk) * 2.0
        ba = np.arange(96) % k_blk
        c_lift = c_k[np.ix_(ba, ba)]
        d96 = np.full((96, 96), 15.0, dtype=np.float64)
        np.fill_diagonal(d96, 0.0)
        rep_ok = validate_connectivity_matrix(c_lift, d96, [0], [1], coarsening_k_blocks=k_blk, evaluate_axes_3_4=False)
        assert rep_ok["axis2"]["passed"] is True
        assert rep_ok["axis2"]["rank1_degenerate"] is False

    # Protocol doc sync check for rank1_degenerate guard
    proto_path = Path(__file__).resolve().parents[2] / "docs" / "protocol" / "evaluation_protocol.md"
    axis2_line = next(
        line
        for line in proto_path.read_text(encoding="utf-8").splitlines()
        if "Axis 2" in line and line.lstrip().startswith("- ")
    )
    assert "rank1_degenerate" in axis2_line

    # Zero-conductance bridge & disconnected components yield exact 0.0 cross-component CFB
    g_zero_bridge = nx.Graph()
    for u, v, w in [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 0.0), (3, 4, 1.0), (4, 5, 1.0)]:
        g_zero_bridge.add_edge(u, v, conductance=w)
    cfb_cut = _compute_subset_current_flow_betweenness(g_zero_bridge, [0], [5])
    assert cfb_cut == {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}

    # Two independent components with both within-component and cross-component pairs:
    # cross pairs (0,5) & (3,2) contribute 0.0 while within-component pairs (0,2) & (3,5) stay exact.
    cfb_both = _compute_subset_current_flow_betweenness(g_zero_bridge, [0, 3], [2, 5])
    assert cfb_both[1] == pytest.approx(0.25, abs=1e-12)
    assert cfb_both[4] == pytest.approx(0.25, abs=1e-12)
    for end_node in (0, 2, 3, 5):
        assert cfb_both[end_node] == pytest.approx(0.125, abs=1e-12)


def test_cfb_extreme_conductance_bridge_preserves_zero_pendants() -> None:
    """Extreme 1e200/1e-200 and 1e20/1.0 bridges preserve exact Kirchhoff flow with 0.0 dead-end pendants."""
    # 1. Dead-end pendants 0 and 4 must stay exact 0.0 while bridge (2,3) carries exact analytic unit flow
    for w_hi, w_lo in ((1e200, 1e-200), (1e20, 1.0)):
        g_bridge = nx.Graph()
        g_bridge.add_edge(0, 1, conductance=w_hi)  # dead-end pendant 0
        g_bridge.add_edge(1, 2, conductance=w_hi)
        g_bridge.add_edge(2, 3, conductance=w_lo)  # extreme bridge
        g_bridge.add_edge(3, 4, conductance=w_hi)  # dead-end pendant 4
        cfb = _compute_subset_current_flow_betweenness(g_bridge, [1], [3])
        assert cfb == {0: 0.0, 1: 0.5, 2: 1.0, 3: 0.5, 4: 0.0}

    # 2. Mixed within-side, cross-bridge, and independent 1e-200 component pairs; dead-end pendant 5 stays 0.0
    g_mixed = nx.Graph()
    g_mixed.add_edge(0, 1, conductance=1e200)
    g_mixed.add_edge(1, 2, conductance=1e200)
    g_mixed.add_edge(2, 3, conductance=1e-200)  # extreme bridge
    g_mixed.add_edge(3, 4, conductance=1e200)
    g_mixed.add_edge(0, 5, conductance=1e200)  # dead-end pendant off node 0
    # Separate disconnected component whose own scale is 1e-200
    g_mixed.add_edge(6, 7, conductance=1e-200)
    g_mixed.add_edge(7, 8, conductance=1e-200)
    cfb_m = _compute_subset_current_flow_betweenness(g_mixed, [0, 6], [2, 4, 8])
    assert cfb_m[5] == pytest.approx(0.0, abs=1e-12)
    # 6 ordered pairs: (0,2) flows 1.0 through 1; (0,4) flows 1.0 through 1,2,3; (6,8) flows 1.0 through 7
    assert cfb_m[1] == pytest.approx(2.0 / 6.0, abs=1e-12)
    assert cfb_m[2] == pytest.approx(1.5 / 6.0, abs=1e-12)
    assert cfb_m[3] == pytest.approx(1.0 / 6.0, abs=1e-12)
    assert cfb_m[4] == pytest.approx(0.5 / 6.0, abs=1e-12)
    assert cfb_m[7] == pytest.approx(1.0 / 6.0, abs=1e-12)


def test_cfb_biconnected_decomposition_and_residualized_spearman_extreme_scale() -> None:
    """Block-cut tree CFB matches exact Kirchhoff flow across extreme weak/stiff junctions and residualized Spearman avoids DBL_MAX overflow."""
    # Exact match on well-conditioned mixed cycle + bridge graph
    g_wc = nx.Graph()
    for u, v in [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)]:
        g_wc.add_edge(u, v, conductance=1.0)
    cfb_wc = _compute_subset_current_flow_betweenness(g_wc, [0], [4])
    assert cfb_wc[0] == pytest.approx(0.5, abs=1e-12)
    assert cfb_wc[1] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert cfb_wc[2] == pytest.approx(1.0, abs=1e-12)
    assert cfb_wc[3] == pytest.approx(1.0, abs=1e-12)
    assert cfb_wc[5] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert cfb_wc[4] == pytest.approx(0.5, abs=1e-12)

    # Dead-end pendant clique has exact 0.0 current and cfb <= 1.0 across all bridge conductances
    for bw in (1.0, 1e-6, 1e-12, 1e-14, 2e-15, 1e-16, 1e-20, 1e-200):
        g_pend = nx.Graph()
        g_pend.add_edge(0, 1, conductance=1.0)
        g_pend.add_edge(1, 2, conductance=bw)
        g_pend.add_edge(2, 3, conductance=1.0)
        g_pend.add_edge(3, 4, conductance=1.0)
        g_pend.add_edge(3, 5, conductance=1.0)
        for u in range(4, 9):
            for v in range(u + 1, 9):
                g_pend.add_edge(u, v, conductance=1.0)
        cfb = _compute_subset_current_flow_betweenness(g_pend, [0], [3])
        assert cfb[1] == pytest.approx(1.0, abs=1e-12)
        assert cfb[2] == pytest.approx(1.0, abs=1e-12)
        assert all(0.0 <= val <= 1.0 + 1e-12 for val in cfb.values())
        assert max(cfb[u] for u in range(4, 9)) == 0.0

    # Weak 1e-16/1e-17 subgraph linked to 1.0 component (both single-link and 2-connected double-link)
    g_weak = nx.Graph()
    g_weak.add_edge(0, 1, conductance=1.0)
    g_weak.add_edge(1, 2, conductance=1e-16)
    g_weak.add_edge(2, 3, conductance=1e-16)
    g_weak.add_edge(3, 4, conductance=1e-17)
    cfb_weak = _compute_subset_current_flow_betweenness(g_weak, [2], [4])
    assert cfb_weak[3] == pytest.approx(1.0, abs=1e-12)
    assert cfb_weak[0] == 0.0 and cfb_weak[1] == 0.0

    g_weak_2conn = nx.Graph()
    g_weak_2conn.add_edge(0, 1, conductance=1.0)
    g_weak_2conn.add_edge(1, 5, conductance=1.0)
    g_weak_2conn.add_edge(5, 0, conductance=1.0)
    g_weak_2conn.add_edge(1, 2, conductance=1e-16)
    g_weak_2conn.add_edge(5, 4, conductance=1e-16)
    g_weak_2conn.add_edge(2, 3, conductance=1e-16)
    g_weak_2conn.add_edge(3, 4, conductance=1e-17)
    cfb_w2 = _compute_subset_current_flow_betweenness(g_weak_2conn, [2], [4])
    # Exact Kirchhoff solution: upper stiff-relay path 2-1-(0,5)-4 has R = 2e16 + 2/3,
    # lower path 2-3-4 has R = 1.1e17 = 11e16 -> 11/13 via stiff triangle and 2/13 via node 3.
    assert cfb_w2[3] == pytest.approx(2.0 / 13.0, abs=1e-12)
    assert cfb_w2[1] == pytest.approx(11.0 / 13.0, abs=1e-12)
    assert cfb_w2[5] == pytest.approx(11.0 / 13.0, abs=1e-12)
    assert cfb_w2[0] == pytest.approx(11.0 / 39.0, abs=1e-12)
    assert cfb_w2[2] == pytest.approx(0.5, abs=1e-12)
    assert cfb_w2[4] == pytest.approx(0.5, abs=1e-12)

    # compute_distance_residualized_spearman avoids -inf ties near DBL_MAX
    d_15 = np.array([1.0] * 10 + [2.0, 3.0], dtype=np.float64)
    s_15 = np.array([1.5e308] * 8 + [-0.9e308, -1.5e308, -0.5e308, -0.6e308], dtype=np.float64)
    ref_15 = np.array([0.0] * 8 + [10.0, 1.0, 5.0, 6.0], dtype=np.float64)
    rho_unit = compute_distance_residualized_spearman(s_15 / 1e308, ref_15, d_15)
    rho_15 = compute_distance_residualized_spearman(s_15, ref_15, d_15)
    assert rho_15 == pytest.approx(rho_unit, abs=1e-12)

    d_09 = np.array([1.0] * 5002 + [2.0, 3.0], dtype=np.float64)
    s_09 = np.array([0.9e308] * 5000 + [-0.8995e308, -0.9e308, -0.5e308, -0.6e308], dtype=np.float64)
    ref_09 = np.arange(5004, dtype=np.float64)
    assert compute_distance_residualized_spearman(s_09, ref_09, d_09) == pytest.approx(
        compute_distance_residualized_spearman(s_09 / 1e308, ref_09, d_09), abs=1e-12
    )


def test_distance_residualized_spearman_extreme_scale_zero_overflow_warnings() -> None:
    """Extreme finite ±0.9e308 inputs emit zero RuntimeWarnings in distance-residualized Spearman."""
    scores_alt = np.array([0.9e308, -0.9e308, 0.8e308, -0.8e308, 0.7e308, -0.7e308], dtype=np.float64)
    ref_alt = np.array([0.9e308, -0.9e308, 0.8e308, -0.8e308, 0.7e308, -0.7e308], dtype=np.float64)
    dists_ok = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sp = compute_distance_residualized_spearman(scores_alt, ref_alt, dists_ok)
    assert math.isfinite(sp) and sp > 0.5


def test_isotonic_exact_ties_residualized_spearman_and_axis3() -> None:
    """Exact tied-group isotonic regression eliminates ~1e-17 rounding drift in Spearman and Axis 3."""
    # 1. Constant tied-distance groups preserve exact float64 constants (0.0 residual)
    d_ieee = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0], dtype=np.float64)
    s_ieee = np.array([0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05], dtype=np.float64)
    d_u, s_u = _fit_monotone_decay(d_ieee, s_ieee)
    resid = s_ieee - np.interp(d_ieee, d_u, s_u)
    assert np.all(resid == 0.0)
    assert compute_distance_residualized_spearman(s_ieee, -d_ieee, d_ieee) == 0.0
    assert compute_distance_residualized_spearman(s_ieee, np.arange(s_ieee.size, dtype=float), d_ieee) == 0.0

    # Equal-value PAV merges preserve exact constants (e.g. [0.05, 0.05, 0.05] w=[3, 5, 7])
    assert np.all(_pava_nonincreasing(np.array([0.05, 0.05, 0.05]), np.array([3.0, 5.0, 7.0])) == 0.05)
    assert np.all(_pava_nonincreasing(np.array([0.5, 0.2, 0.8]), np.array([3.0, 5.0, 5.0])) == 0.5)

    # Pure tied exponential decay & 1e12-offset pure decay return exact 0.0 residualized Spearman
    d_tied = np.repeat(np.arange(1.0, 21.0), 3)
    s_decay = np.exp(-d_tied / 10.0)
    assert compute_distance_residualized_spearman(s_decay, d_tied, d_tied) == 0.0
    assert compute_distance_residualized_spearman(1e12 + s_decay, d_tied, d_tied) == 0.0

    # 2. Axis 3: Pure distance-only C_ij = f(d_ij) must fail Axis 3 with cliffs_delta == 0.0
    rng = np.random.default_rng(123)
    n = 40
    ortho, allo, bg_near = [0, 1, 2, 3], [20, 21, 22, 23], [30, 31, 32, 33]
    dmat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dmat[i, j] = dmat[j, i] = float(rng.uniform(16.5, 35.0))
    for a in ortho:
        for x in allo:
            dmat[a, x] = dmat[x, a] = 14.0
        for b in bg_near:
            dmat[a, b] = dmat[b, a] = 15.0
    dmat[10, 25] = dmat[25, 10] = 10.0
    c_dist_only = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dij = dmat[i, j]
            if dij == 10.0:
                val = 1.0
            elif dij == 14.0:
                val = 0.251
            elif dij == 15.0:
                val = 0.05
            else:
                val = 0.02 + 0.015 * math.sin(3.0 * dij)
            c_dist_only[i, j] = c_dist_only[j, i] = val
    rep = validate_connectivity_matrix(
        c_dist_only, dmat, ortho_indices=ortho, allo_indices=allo, evaluate_axes_3_4=True
    )
    assert abs(rep["axis3"]["rho_neg_dist"]) < 0.85
    assert rep["axis3"]["r2_dist_nonparam"] >= 0.85
    assert rep["axis3"]["anti_proximity_passed"] is False
    assert rep["axis3"]["cliffs_delta"] == 0.0
    assert rep["axis3"]["mwu_p"] == 1.0
    assert rep["axis3"]["passed"] is False
    assert rep["all_axes_passed"] is False

    # Pure tied monotone step decay also yields cliffs_delta == 0.0 and mwu_p == 1.0
    n2 = 30
    dmat2 = np.full((n2, n2), 20.0, dtype=np.float64)
    np.fill_diagonal(dmat2, 0.0)
    for a in range(3):
        for x in range(27, 30):
            dmat2[a, x] = dmat2[x, a] = 14.0
        for b in range(11, 17):
            dmat2[a, b] = dmat2[b, a] = 15.0
    c_step = np.where(dmat2 <= 14.0, 0.3, np.where(dmat2 == 15.0, 0.2, 0.1))
    np.fill_diagonal(c_step, 0.0)
    rep2 = validate_connectivity_matrix(c_step, dmat2, [0, 1, 2], [27, 28, 29], evaluate_axes_3_4=True)
    assert rep2["axis3"]["cliffs_delta"] == 0.0
    assert rep2["axis3"]["mwu_p"] == 1.0
    assert rep2["axis3"]["passed"] is False


def test_axis3_scale_invariance_nonparam_r2_and_cfb_weak_cut_kcl() -> None:
    """Axis 3/4 resist diagonal and short-range scale bloat, Rice R^2 rejects non-monotone shells, and weak 2-edge cuts satisfy KCL."""
    # 1. Large diagonal (1e14) or short-range (d <= 8 A = 1e14) preserves exact Axis 3 & Axis 4
    n3 = 60
    coords3 = np.array([[i * 2.0, (i % 5) * 3.0, ((i // 5) % 3) * 3.0] for i in range(n3)], dtype=float)
    dmat3 = np.linalg.norm(coords3[:, None, :] - coords3[None, :, :], axis=-1)
    rng3 = np.random.default_rng(9)
    a3 = rng3.normal(0.0, 0.2, size=(n3, 15))
    c_base = np.abs(a3 @ a3.T)
    for a in range(4):
        for x in range(40, 44):
            c_base[a, x] = c_base[x, a] = 5.0
    np.fill_diagonal(c_base, 0.0)
    r_clean = validate_connectivity_matrix(c_base, dmat3, [0, 1, 2, 3], [40, 41, 42, 43], evaluate_axes_3_4=True)
    assert r_clean["axis3"]["passed"] is True
    assert r_clean["axis3"]["cliffs_delta"] == pytest.approx(1.0, abs=1e-12)
    assert r_clean["axis3"]["r2_dist_nonparam"] < 0.85

    c_big_diag = c_base.copy()
    np.fill_diagonal(c_big_diag, 1e14)
    r_diag = validate_connectivity_matrix(
        c_big_diag, dmat3, [0, 1, 2, 3], [40, 41, 42, 43], relay_hub_indices=[20, 21, 22], evaluate_axes_3_4=True
    )
    assert r_diag["axis3"]["passed"] is True
    assert r_diag["axis3"]["mwu_p"] == pytest.approx(r_clean["axis3"]["mwu_p"], abs=1e-12)
    assert r_diag["axis3"]["cliffs_delta"] == pytest.approx(1.0, abs=1e-12)
    assert r_diag["axis4"]["status"] == "evaluated"

    c_big_sr = c_base.copy()
    c_big_sr[(dmat3 > 0.0) & (dmat3 <= 8.0)] = 1e14
    r_sr = validate_connectivity_matrix(c_big_sr, dmat3, [0, 1, 2, 3], [40, 41, 42, 43], evaluate_axes_3_4=True)
    assert r_sr["axis3"]["passed"] is True
    assert r_sr["axis3"]["mwu_p"] == pytest.approx(r_clean["axis3"]["mwu_p"], abs=1e-12)
    assert r_sr["axis3"]["cliffs_delta"] == pytest.approx(1.0, abs=1e-12)

    # 2. Non-monotone pure distance-only Gaussian shell fails Axis 3 via Rice nonparametric R^2
    rng_sh = np.random.default_rng(42)
    n_sh = 60
    coords_sh = rng_sh.uniform(-20.0, 20.0, size=(n_sh, 3))
    coords_sh[:5] = rng_sh.normal([0.0, 0.0, 0.0], 0.4, size=(5, 3))
    coords_sh[5:10] = rng_sh.normal([20.0, 0.0, 0.0], 0.4, size=(5, 3))
    dmat_sh = np.linalg.norm(coords_sh[:, None, :] - coords_sh[None, :, :], axis=-1)
    c_shell = np.exp(-(((dmat_sh - 20.0) / 1.0) ** 2))
    np.fill_diagonal(c_shell, 0.0)
    r_shell = validate_connectivity_matrix(c_shell, dmat_sh, list(range(5)), list(range(5, 10)), evaluate_axes_3_4=True)
    assert r_shell["axis3"]["r2_dist_nonparam"] >= 0.85
    assert r_shell["axis3"]["anti_proximity_passed"] is False
    assert r_shell["axis3"]["passed"] is False
    assert r_shell["all_axes_passed"] is False

    # Permutation invariance of r2_dist_nonparam
    perm = np.random.default_rng(77).permutation(n3)
    inv_perm = np.argsort(perm)
    r_perm = validate_connectivity_matrix(
        c_base[np.ix_(perm, perm)],
        dmat3[np.ix_(perm, perm)],
        [int(inv_perm[i]) for i in [0, 1, 2, 3]],
        [int(inv_perm[i]) for i in [40, 41, 42, 43]],
        seq_ids=[int(i) for i in perm],
        evaluate_axes_3_4=True,
    )
    assert r_perm["axis3"]["r2_dist_nonparam"] == pytest.approx(r_clean["axis3"]["r2_dist_nonparam"], abs=1e-12)

    # 3. Kirchhoff CFB exact quotient supernode contraction on weak 2-edge cut inside 4-cycle + bridge
    g_wc = nx.Graph()
    g_wc.add_edge(0, 1, conductance=1.0)
    g_wc.add_edge(2, 3, conductance=1.0)
    g_wc.add_edge(1, 2, conductance=1e-16)
    g_wc.add_edge(0, 3, conductance=1e-16)
    g_wc.add_edge(2, 4, conductance=1.0)
    cfb_wc = _compute_subset_current_flow_betweenness(g_wc, [0], [4])
    expected_wc = {0: 0.5, 1: 0.5, 2: 1.0, 3: 0.5, 4: 0.5}
    for node, exp_val in expected_wc.items():
        assert cfb_wc[node] == pytest.approx(exp_val, abs=1e-12)

    # Asymmetric weak cut (3:1 conductance ratio at 1e-18 scale) preserves exact Kirchhoff current split
    g_asym = nx.Graph()
    g_asym.add_edge(0, 1, conductance=1.0)
    g_asym.add_edge(2, 3, conductance=1.0)
    g_asym.add_edge(1, 2, conductance=3e-18)
    g_asym.add_edge(0, 3, conductance=1e-18)
    g_asym.add_edge(2, 4, conductance=1.0)
    cfb_asym = _compute_subset_current_flow_betweenness(g_asym, [0], [4])
    assert cfb_asym[0] == pytest.approx(0.5, abs=1e-12)
    assert cfb_asym[1] == pytest.approx(0.75, abs=1e-12)
    assert cfb_asym[2] == pytest.approx(1.0, abs=1e-12)
    assert cfb_asym[3] == pytest.approx(0.25, abs=1e-12)
    assert cfb_asym[4] == pytest.approx(0.5, abs=1e-12)


def test_kirchhoff_stiff_supernode_contraction_exact_parity() -> None:
    """Recursive stiff-supernode contraction matches exact rational Kirchhoff CFB to < 1e-12."""
    # 1. 4-cycle with weak direct edge & 100x stronger stiff-relay path: s=2, t=3 -> exact 50/51 on nodes 0, 1
    g_relay = nx.Graph()
    g_relay.add_edge(0, 1, conductance=1.0)
    g_relay.add_edge(1, 2, conductance=1e-16)
    g_relay.add_edge(3, 0, conductance=1e-16)
    g_relay.add_edge(2, 3, conductance=1e-18)
    cfb_r = _compute_subset_current_flow_betweenness(g_relay, [2], [3])
    assert cfb_r[0] == pytest.approx(50.0 / 51.0, abs=1e-12)
    assert cfb_r[1] == pytest.approx(50.0 / 51.0, abs=1e-12)
    assert cfb_r[2] == pytest.approx(0.5, abs=1e-12)
    assert cfb_r[3] == pytest.approx(0.5, abs=1e-12)

    # 2. 4-cycle (1.0, 1e-18 * 3), s=0, t=2 -> exact 2/3 on node 1, 1/3 on node 3
    g_c4 = nx.Graph()
    g_c4.add_edge(0, 1, conductance=1.0)
    g_c4.add_edge(1, 2, conductance=1e-18)
    g_c4.add_edge(2, 3, conductance=1e-18)
    g_c4.add_edge(3, 0, conductance=1e-18)
    cfb_c4 = _compute_subset_current_flow_betweenness(g_c4, [0], [2])
    assert cfb_c4[0] == pytest.approx(0.5, abs=1e-12)
    assert cfb_c4[1] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert cfb_c4[2] == pytest.approx(0.5, abs=1e-12)
    assert cfb_c4[3] == pytest.approx(1.0 / 3.0, abs=1e-12)

    # 3. 12-cycle (1.0, 1e-18 * 11), s=0, t=2 -> exact 10/11 on node 1, 1/11 on nodes 3..11
    g_c12 = nx.Graph()
    g_c12.add_edge(0, 1, conductance=1.0)
    for i in range(1, 12):
        g_c12.add_edge(i, (i + 1) % 12, conductance=1e-18)
    cfb_c12 = _compute_subset_current_flow_betweenness(g_c12, [0], [2])
    assert cfb_c12[1] == pytest.approx(10.0 / 11.0, abs=1e-12)
    for node in range(3, 12):
        assert cfb_c12[node] == pytest.approx(1.0 / 11.0, abs=1e-12)

    # 4. Multi-scale 5-node graph (1.0, 1e-18, 1e-22, 1e-18, 1e-18, 1e-20), s=0, t=3
    g_ms = nx.Graph()
    g_ms.add_edge(0, 1, conductance=1.0)
    g_ms.add_edge(1, 2, conductance=1e-18)
    g_ms.add_edge(2, 3, conductance=1e-22)
    g_ms.add_edge(3, 4, conductance=1e-18)
    g_ms.add_edge(4, 0, conductance=1e-18)
    g_ms.add_edge(2, 4, conductance=1e-20)
    cfb_ms = _compute_subset_current_flow_betweenness(g_ms, [0], [3])
    assert cfb_ms[1] == pytest.approx(0.009998020194020987, abs=1e-12)
    assert cfb_ms[2] == pytest.approx(0.009998020194020987, abs=1e-12)
    assert cfb_ms[4] == pytest.approx(0.9998020194020986, abs=1e-12)

    # 5. Same-stiff-component pair inside a multi-component block solves strictly inside C
    g_same = nx.Graph()
    g_same.add_edge(0, 1, conductance=1.0)
    g_same.add_edge(1, 5, conductance=1.0)
    g_same.add_edge(5, 0, conductance=1.0)
    g_same.add_edge(1, 2, conductance=1e-16)
    g_same.add_edge(5, 4, conductance=1e-16)
    g_same.add_edge(2, 3, conductance=1e-16)
    g_same.add_edge(3, 4, conductance=1e-17)
    cfb_same = _compute_subset_current_flow_betweenness(g_same, [0], [1])
    assert cfb_same[5] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert cfb_same[2] == 0.0 and cfb_same[3] == 0.0 and cfb_same[4] == 0.0


def test_rice_scaling_axis5_diag_unified_boundary_n4_and_complex_rejection() -> None:
    """Centered Rice R^2, unified 1e-15 off-diagonal boundary, Axis 5 diagonal invariance, n=4 rank-1 rejection, 1e-305 Axis 4, and complex/bool guards."""
    # 1. Pure distance function 1.0 + 3e-12 * shell(d) + 5e-13 * sin(5d) caught by centered Rice R^2
    rng = np.random.default_rng(7)
    n = 120
    coords = np.zeros((n, 3), dtype=np.float64)
    for i in range(6):
        coords[i] = rng.normal(0.0, 0.8, 3)
    for i in range(6, 12):
        coords[i] = np.array([20.0, 0.0, 0.0]) + rng.normal(0.0, 0.3, 3)
    for i in range(12, n):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        coords[i] = rng.uniform(5.0, 35.0) * v
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 0.0)
    c_pure_dist = np.where(
        dmat <= 8.0,
        10.0 * np.sin(dmat),
        1.0 + 3e-12 * np.exp(-(((dmat - 20.0) / 0.25) ** 2)) + 5e-13 * np.sin(5.0 * dmat),
    )
    np.fill_diagonal(c_pure_dist, 0.0)
    res_pure = validate_connectivity_matrix(c_pure_dist, dmat, list(range(6)), list(range(6, 12)))
    assert res_pure["axis3"]["r2_dist_nonparam"] >= 0.85
    assert res_pure["axis3"]["anti_proximity_passed"] is False
    assert res_pure["axis3"]["passed"] is False
    assert res_pure["all_axes_passed"] is False

    d_line = np.linspace(10.0, 30.0, 200)
    assert _compute_nonparam_distance_r2(d_line, 1e-13 * np.exp(-(((d_line - 20.0) / 2.0) ** 2))) > 0.99
    assert _compute_nonparam_distance_r2(d_line, np.ones_like(d_line)) == 0.0

    # 2. Unified 1e-15 diag/offdiag zero_offdiag classification
    n30 = 30
    rng2 = np.random.default_rng(123)
    c30 = rng2.uniform(0.0, 30.0, size=(n30, 3))
    dm30 = np.linalg.norm(c30[:, None, :] - c30[None, :, :], axis=-1)
    base_c = rng2.uniform(0.1, 1.0, size=(n30, n30))
    base_c = 0.5 * (base_c + base_c.T)
    np.fill_diagonal(base_c, 0.0)

    c_d20_off4 = base_c * 1e4 + np.diag(np.full(n30, 1e20))  # ratio = 1e-16 <= 1e-15 -> zero_offdiag
    r_zero_off = validate_connectivity_matrix(c_d20_off4, dm30, [0, 1, 2], [3, 4, 5], relay_hub_indices=[6, 7, 8])
    assert r_zero_off["zero_offdiag"] is True
    assert r_zero_off["axis2"]["passed"] is False
    assert r_zero_off["axis3"]["passed"] is False
    assert r_zero_off["axis4"]["status"] == "failed_zero_matrix"

    c_d14_off5 = base_c * 5.0 + np.diag(np.full(n30, 1e14))  # ratio = 5e-14 > 1e-15 -> signal preserved
    r_sig = validate_connectivity_matrix(c_d14_off5, dm30, [0, 1, 2], [3, 4, 5], relay_hub_indices=[6, 7, 8])
    assert r_sig["zero_offdiag"] is False
    assert r_sig["axis4"]["status"] == "evaluated"

    # 3. Axis 5 compare_connectivity_matrices ignores diagonal & d <= 8 A scale bloat
    approx_corrupt = base_c**6
    a5_clean = compare_connectivity_matrices(base_c, approx_corrupt, dm30)
    base_d14 = base_c.copy()
    approx_d14 = approx_corrupt.copy()
    np.fill_diagonal(base_d14, 1e14)
    np.fill_diagonal(approx_d14, 1e14)
    a5_d14 = compare_connectivity_matrices(base_d14, approx_d14, dm30)
    assert a5_d14["offdiag_rel_frobenius_error_norm"] == pytest.approx(
        a5_clean["offdiag_rel_frobenius_error_norm"], abs=1e-12
    )
    assert a5_d14["offdiag_rel_frobenius_error_norm"] > 0.70
    assert a5_d14["g5_passed"] is False

    # 4. n=4 additive+rank-1 never bypasses Axis 2 (0/50)
    d4 = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]) * 3.8
    rng4 = np.random.default_rng(5)
    for _ in range(50):
        u = rng4.normal(size=4)
        a = rng4.normal(size=4) * rng4.uniform(0.0, 10.0)
        c4 = a[:, None] + a[None, :] + np.outer(u, u)
        np.fill_diagonal(c4, 0.0)
        r4 = validate_connectivity_matrix(c4, d4, [0], [3], evaluate_axes_3_4=False)
        assert r4["axis2"]["passed"] is False
        assert r4["axis2"]["rank1_degenerate"] is True

    # 5. Axis 4 evaluates valid 1e-305 matrices without a 1e-300 cliff
    r_305 = validate_connectivity_matrix(base_c * 1e-305, dm30, [0, 1, 2], [3, 4, 5], relay_hub_indices=[6, 7, 8])
    assert r_305["zero_offdiag"] is False
    assert r_305["axis4"]["status"] == "evaluated"

    # 6. Reject complex & bool inputs across connectivity APIs with zero warnings
    c_scores = np.array([10 + 1j, 9 + 2j, 8, 7, 6, 5], dtype=np.complex128)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="complex"):
            compute_distance_residualized_spearman(c_scores, np.arange(6, dtype=float), np.arange(6, dtype=float))
        with pytest.raises(ValueError, match="complex"):
            validate_connectivity_matrix(base_c.astype(np.complex128) + 1j, dm30, [0], [5], evaluate_axes_3_4=False)
        with pytest.raises(ValueError, match="complex"):
            compare_connectivity_matrices(base_c, base_c.astype(np.complex128) + 999j, dm30)
        with pytest.raises(ValueError, match="bool"):
            compare_connectivity_matrices(base_c, np.eye(n30, dtype=bool), dm30)
    assert not caught


def test_kirchhoff_smooth_ladder_equilibration_and_multiscale_parity() -> None:
    """Smoothly graded ladders solve via symmetric diagonal equilibration (zero O(1) contraction) while preserving multi-scale parity."""
    # 1. Smooth 167-node ladder (1.0 -> 0.55 -> 0.8^k -> 1e-12): _select_stiff_threshold must not split
    ladder_w: list[float] = []
    w_cur = 0.55
    while w_cur > 1.25e-12:
        ladder_w.append(w_cur)
        w_cur *= 0.80
    ladder_w.append(1e-12)
    ladder_norm_c = [max(0.0, w - 1e-12) for w in ladder_w]
    stiff_min, weak_max, w_max = _select_stiff_threshold([1.0 + 1e-12] + [c + 1e-12 for c in ladder_norm_c])
    assert weak_max == 0.0
    assert stiff_min == pytest.approx(1e-12, rel=1e-9)
    assert w_max == pytest.approx(1.0 + 1e-12, rel=1e-12)

    # Genuine >= 1e8 gap still returns exact maximum-gap contraction split
    g_stiff, g_weak, g_max = _select_stiff_threshold([1.0, 0.5, 1e-13, 1e-24])
    assert g_stiff == pytest.approx(0.5)
    assert g_weak == pytest.approx(1e-13)
    assert g_max == pytest.approx(1.0)

    # 167-node biconnected contact graph: 40 non-hubs on Path A (C=1.0) vs 5 parallel hubs (C=0.55-1e-12) + smooth ladder
    n_path_a = 40
    n_hubs = 5
    l_lad = len(ladder_norm_c) - 1
    n_flip = 2 + n_path_a + n_hubs + (l_lad - 1)
    assert n_flip == 167
    adj_f = np.zeros((n_flip, n_flip), dtype=bool)
    c_f = np.zeros((n_flip, n_flip), dtype=np.float64)
    pa_nodes = [0] + list(range(2, 2 + n_path_a)) + [1]
    for u, v in itertools.pairwise(pa_nodes):
        adj_f[u, v] = adj_f[v, u] = True
        c_f[u, v] = c_f[v, u] = 1.0
    hub_nodes = list(range(2 + n_path_a, 2 + n_path_a + n_hubs))
    for h in hub_nodes:
        adj_f[0, h] = adj_f[h, 0] = True
        adj_f[h, 1] = adj_f[1, h] = True
        c_f[0, h] = c_f[h, 0] = ladder_norm_c[0]
        c_f[h, 1] = c_f[1, h] = ladder_norm_c[0]
    prev = 1
    lad_start = 2 + n_path_a + n_hubs
    for idx_l in range(1, len(ladder_norm_c)):
        nxt = (lad_start + idx_l - 1) if idx_l < len(ladder_norm_c) - 1 else 0
        adj_f[prev, nxt] = adj_f[nxt, prev] = True
        c_f[prev, nxt] = c_f[nxt, prev] = ladder_norm_c[idx_l]
        prev = nxt
    coords_f = np.column_stack(
        [
            np.cos(np.linspace(0, 2 * np.pi, n_flip, endpoint=False)) * 30.0,
            np.sin(np.linspace(0, 2 * np.pi, n_flip, endpoint=False)) * 30.0,
            np.zeros(n_flip),
        ]
    )
    dmat_f = np.linalg.norm(coords_f[:, None, :] - coords_f[None, :, :], axis=-1)
    res_f = validate_connectivity_matrix(
        c_f, dmat_f, [0], [1], contact_adj=adj_f, relay_hub_indices=hub_nodes, evaluate_axes_3_4=True, compute_cfb=True
    )
    assert res_f["axis4"]["relay_auroc"] == pytest.approx(1.0, abs=1e-12)
    assert res_f["axis4"]["passed"] is True
    for h in hub_nodes:
        assert res_f["axis4"]["cfb_scores"][h] == pytest.approx(0.275 / (1.375 + 1.0 / 41.0), abs=1e-6)
    assert res_f["axis4"]["cfb_scores"][2] == pytest.approx((1.0 / 41.0) / (1.375 + 1.0 / 41.0), abs=1e-6)

    # 2. Minimal triangle + geometric ladder (0.5^1..0.5^45): exact CFB[1] = 0.5
    g_tri = nx.Graph()
    g_tri.add_edge(0, 1, conductance=1.0)
    g_tri.add_edge(1, 2, conductance=1.0)
    g_tri.add_edge(0, 2, conductance=0.5)
    prev = 0
    for step in range(1, 46):
        nxt = 2 + step
        g_tri.add_edge(prev, nxt, conductance=float(0.5**step))
        prev = nxt
    g_tri.add_edge(prev, 2, conductance=float(0.5**45))
    cfb_tri = _compute_subset_current_flow_betweenness(g_tri, [0], [2])
    assert cfb_tri[1] == pytest.approx(0.5, abs=1e-12)

    # 3. True 3-tier 12-node cycle (1.0, 1e-13, 1e-26) stays exact to < 1e-12
    g_3t = nx.Graph()
    for c_idx in range(3):
        base = 4 * c_idx
        for k in range(4):
            g_3t.add_edge(base + k, base + (k + 1) % 4, conductance=1.0)
    g_3t.add_edge(1, 4, conductance=1e-13)
    g_3t.add_edge(5, 8, conductance=1e-13)
    g_3t.add_edge(9, 0, conductance=1e-13)
    g_3t.add_edge(2, 10, conductance=1e-26)
    cfb_3t = _compute_subset_current_flow_betweenness(g_3t, [0], [6])
    assert cfb_3t[0] == pytest.approx(0.5, abs=1e-12)
    assert cfb_3t[6] == pytest.approx(0.5, abs=1e-12)
    assert cfb_3t[1] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert cfb_3t[9] == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_diagonal_padding_reciprocity_and_axis3_outlier_robust_rice_r2() -> None:
    """Off-diagonal reciprocity catches diagonal-padded asymmetry and rank-based Rice R^2 defeats outlier-perturbed shells."""
    # 1. Upper-triangular matrix padded with diag=1e8 yields eta_sym=sqrt(2) and fails Axes 1 & 5
    rng_b = np.random.default_rng(11)
    nb = 40
    coords_b = np.array(
        [[3.8 * i * 0.4, 8.0 * np.cos(i * 0.4), 8.0 * np.sin(i * 0.4)] for i in range(nb)],
        dtype=np.float64,
    )
    dmat_b = np.linalg.norm(coords_b[:, None, :] - coords_b[None, :, :], axis=-1)
    c_sym = rng_b.normal(0.0, 0.2, size=(nb, nb))
    c_sym = 0.5 * (c_sym + c_sym.T)
    np.fill_diagonal(c_sym, 0.0)
    for a in range(4):
        for x in range(35, 39):
            c_sym[a, x] = c_sym[x, a] = 5.0
    c_asym_padded = np.triu(2.0 * c_sym, k=1) + np.diag(np.full(nb, 1e8))
    res_asym = validate_connectivity_matrix(
        c_asym_padded, dmat_b, list(range(4)), list(range(35, 39)), evaluate_axes_3_4=True
    )
    assert res_asym["axis1"]["eta_sym"] == pytest.approx(math.sqrt(2.0), rel=1e-6)
    assert res_asym["axis1"]["passed"] is False
    assert res_asym["all_axes_passed"] is False

    res_a5 = compare_connectivity_matrices(c_sym + np.diag(np.full(nb, 1e8)), c_asym_padded, dmat_b)
    assert res_a5["eta_sym_approx"] == pytest.approx(math.sqrt(2.0), rel=1e-6)
    assert res_a5["g5_passed"] is False

    # 2. Pure non-monotone distance shell + 1 or 10 background outliers fails Axis 3
    rng2 = np.random.default_rng(101)
    n2 = 80
    coords2 = rng2.uniform(-16.0, 16.0, size=(n2, 3))
    for idx, i in enumerate(range(5)):
        coords2[i] = [-11.0, 0.25 * idx, 0.0]
    for idx, i in enumerate(range(5, 10)):
        coords2[i] = [11.0, 0.25 * idx, 0.0]
    for idx, i in enumerate(range(10, 40)):
        r = 20.4 if idx % 2 == 0 else 23.6
        ang = 2.0 * math.pi * idx / 30.0
        coords2[i] = [-11.0 + r * math.cos(ang), r * math.sin(ang), 0.2 * (idx % 3)]
    dmat2 = np.linalg.norm(coords2[:, None, :] - coords2[None, :, :], axis=-1)
    np.fill_diagonal(dmat2, 0.0)
    c_pure = np.exp(-(((dmat2 - 22.0) / 0.35) ** 2)) + 0.15 * np.cos(0.7 * dmat2) ** 2
    np.fill_diagonal(c_pure, 0.0)

    bg_pairs = [(i, j) for i in range(40, n2) for j in range(i + 11, n2) if dmat2[i, j] > 10.0]
    for n_out, mag in ((1, 4.0), (1, 10.0), (10, 4.0)):
        c_pert = c_pure.copy()
        for bi, bj in bg_pairs[:n_out]:
            c_pert[bi, bj] = c_pert[bj, bi] = mag
        r_pert = validate_connectivity_matrix(c_pert, dmat2, list(range(5)), list(range(5, 10)), evaluate_axes_3_4=True)
        assert r_pert["axis3"]["r2_dist_nonparam"] >= 0.95
        assert r_pert["axis3"]["anti_proximity_passed"] is False
        assert r_pert["axis3"]["passed"] is False
        assert r_pert["all_axes_passed"] is False

    # Genuine sparse allosteric signal on far-end exp(-d/10) background still passes Axis 3
    c_far_exp = np.exp(-dmat_b / 10.0)
    for a in range(4):
        for x in range(35, 39):
            c_far_exp[a, x] = c_far_exp[x, a] = 5.0
    np.fill_diagonal(c_far_exp, 0.0)
    r_far = validate_connectivity_matrix(c_far_exp, dmat_b, list(range(4)), list(range(35, 39)), evaluate_axes_3_4=True)
    assert r_far["axis3"]["passed"] is True

    # Constant + 1e-15 noise still yields r2_dist_nonparam == 0.0 (no rank amplification of noise)
    d_line = np.linspace(10.0, 30.0, 200)
    assert _compute_nonparam_distance_r2(d_line, 1.0 + 1e-15 * rng2.normal(size=200)) == 0.0


def test_axis3_winsorized_rice_r2_closes_spike_and_ripple_bypass() -> None:
    """Winsorized Rice R^2 defeats pure f(d_ij) combining sparse outlier spikes with flat-tail micro-ripples."""
    rng = np.random.default_rng(123)
    n = 150
    coords = rng.normal(0.0, 12.0, size=(n, 3))
    ortho = [0, 1, 2, 3, 4]
    for i in ortho:
        coords[i] = np.array([-10.0, 0.0, 0.0]) + rng.normal(0.0, 0.4, size=3)
    allo = [140, 141, 142, 143, 144, 145]
    for i in allo:
        coords[i] = np.array([10.0, 0.0, 0.0]) + rng.normal(0.0, 0.4, size=3)

    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    d0 = float(np.mean(dmat[np.ix_(ortho, allo)]))
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    bg_i, bg_j = np.where(upper & (dmat > 9.0) & (dmat < 15.0))
    used = set(ortho) | set(allo)
    spike_dists: list[float] = []
    for i, j in zip(bg_i.tolist(), bg_j.tolist(), strict=True):
        if i not in used and j not in used and abs(i - j) > 10:
            used.add(i)
            used.add(j)
            spike_dists.append(float(dmat[i, j]))
            if len(spike_dists) >= 12:
                break

    for amp in (0.0, 1e-14, 1e-12, 1e-11, 1e-5):
        c_mat = np.exp(-0.5 * ((dmat - d0) / 0.7) ** 2) + amp * np.sin(1e5 * dmat)
        for ds in spike_dists:
            c_mat = c_mat + 25.0 * np.exp(-0.5 * ((dmat - ds) / 1e-4) ** 2)
        np.fill_diagonal(c_mat, 0.0)
        res = validate_connectivity_matrix(c_mat, dmat, ortho, allo, evaluate_axes_3_4=True)
        assert res["axis3"]["r2_dist_nonparam"] >= 0.95, f"amp={amp}"
        assert res["axis3"]["anti_proximity_passed"] is False, f"amp={amp}"
        assert res["axis3"]["passed"] is False, f"amp={amp}"
        assert res["all_axes_passed"] is False, f"amp={amp}"

    # Extreme 1e100 spike amplitude + micro-ripple still clipped cleanly before mean subtraction
    d_fit = dmat[upper & (dmat > 8.0)]
    v_extreme = np.exp(-0.5 * ((d_fit - d0) / 0.7) ** 2) + 1e-5 * np.sin(1e5 * d_fit)
    for ds in spike_dists:
        v_extreme = v_extreme + 1e100 * np.exp(-0.5 * ((d_fit - ds) / 1e-4) ** 2)
    r2_ext = _compute_nonparam_distance_r2(d_fit, v_extreme)
    assert r2_ext >= 0.95
    perm = rng.permutation(d_fit.size)
    assert _compute_nonparam_distance_r2(d_fit[perm], v_extreme[perm]) == pytest.approx(r2_ext, abs=1e-12)


def test_kirchhoff_cfb_extreme_ladder_and_double_ended_smooth_valley() -> None:
    """Log-space equilibrated CFB survives 360-OOM ladders and Decimal fallback solves smooth multi-scale valleys."""

    def _exact_rational_cfb(
        edges: list[tuple[int, int, Fraction]],
        n_nodes: int,
        sources: list[int],
        targets: list[int],
    ) -> dict[int, float]:
        pairs = [(s, t) for s in sources for t in targets if s != t]
        lap = [[Fraction(0) for _ in range(n_nodes)] for _ in range(n_nodes)]
        for u, v, w in edges:
            lap[u][u] += w
            lap[v][v] += w
            lap[u][v] -= w
            lap[v][u] -= w
        m = n_nodes - 1
        cfb = [Fraction(0) for _ in range(n_nodes)]
        for s, t in pairs:
            rhs = [Fraction(0) for _ in range(n_nodes)]
            rhs[s] = Fraction(1)
            rhs[t] = Fraction(-1)
            aug = [row[1:] + [rhs[i + 1]] for i, row in enumerate(lap[1:])]
            for col in range(m):
                piv = next(r for r in range(col, m) if aug[r][col] != 0)
                aug[col], aug[piv] = aug[piv], aug[col]
                pv = aug[col][col]
                for c in range(col, m + 1):
                    aug[col][c] /= pv
                for r in range(m):
                    if r != col and aug[r][col] != 0:
                        fac = aug[r][col]
                        for c in range(col, m + 1):
                            aug[r][c] -= fac * aug[col][c]
            phi = [Fraction(0)] + [aug[r][m] for r in range(m)]
            for u, v, w in edges:
                cur = abs(w * (phi[u] - phi[v]))
                cfb[u] += cur / 2
                cfb[v] += cur / 2
        return {i: float(cfb[i] / len(pairs)) for i in range(n_nodes)}

    # 1. 167-node smooth ladder spanning [1e180 .. 1e-180] (360 OOM, max_gap < 1e8 -> no contraction)
    g_lad = nx.Graph()
    n_rungs = 83
    for i in range(n_rungs):
        w = 10.0 ** (180.0 - 360.0 * i / (n_rungs - 1))
        g_lad.add_edge(2 * i, 2 * i + 1, conductance=w)
        if i + 1 < n_rungs:
            g_lad.add_edge(2 * i, 2 * (i + 1), conductance=w)
            g_lad.add_edge(2 * i + 1, 2 * (i + 1) + 1, conductance=w)
    g_lad.add_edge(2 * (n_rungs - 1), 166, conductance=1e-180)
    g_lad.add_edge(2 * (n_rungs - 1) + 1, 166, conductance=1e-180)
    res_lad = _compute_subset_current_flow_betweenness(g_lad, [0], [166])
    assert res_lad[0] == pytest.approx(0.5, abs=1e-6)
    assert res_lad[166] == pytest.approx(0.5, abs=1e-6)
    assert res_lad[80] + res_lad[81] == pytest.approx(1.0, abs=1e-4)
    assert res_lad[160] + res_lad[161] == pytest.approx(1.0, abs=1e-4)

    # 2. Stiff-contracted supernode + smooth [1e170 .. 1e-170] ladder (direct component currents path)
    g_stiff_lad = nx.Graph()
    for i in range(n_rungs):
        w = 10.0 ** (170.0 - 340.0 * i / (n_rungs - 1))
        g_stiff_lad.add_edge(2 * i, 2 * i + 1, conductance=w)
        if i + 1 < n_rungs:
            g_stiff_lad.add_edge(2 * i, 2 * (i + 1), conductance=w)
            g_stiff_lad.add_edge(2 * i + 1, 2 * (i + 1) + 1, conductance=w)
    g_stiff_lad.add_edge(166, 167, conductance=1e180)
    g_stiff_lad.add_edge(166, 0, conductance=1e170)
    g_stiff_lad.add_edge(167, 1, conductance=1e170)
    res_sl = _compute_subset_current_flow_betweenness(g_stiff_lad, [166], [2 * (n_rungs - 1)])
    assert res_sl[166] == pytest.approx(0.5, abs=1e-6)
    assert res_sl[2 * (n_rungs - 1)] == pytest.approx(0.5, abs=1e-6)
    assert res_sl[80] + res_sl[81] == pytest.approx(1.0, abs=1e-4)

    # 3. 24-node double-ended smooth valley (max_gap=1e4 < 1e8, span=1e20) vs exact rational Fraction
    g_val = nx.Graph()
    edges_q: list[tuple[int, int, Fraction]] = []
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 0), (10, 11), (11, 12), (12, 13), (13, 10)]:
        g_val.add_edge(u, v, conductance=1.0)
        edges_q.append((u, v, Fraction(1)))
    ramp_exps = [4, 8, 12, 16, 20, 16, 12, 8, 4]
    for path in ([1, 4, 5, 6, 7, 8, 9, 14, 15, 10], [3, 16, 17, 18, 19, 20, 21, 22, 23, 12]):
        for i, exp in enumerate(ramp_exps):
            g_val.add_edge(path[i], path[i + 1], conductance=10.0 ** (-exp))
            edges_q.append((path[i], path[i + 1], Fraction(1, 10**exp)))
    for srcs, tgts in (([10], [12]), ([0], [11])):
        exact = _exact_rational_cfb(edges_q, 24, srcs, tgts)
        got = _compute_subset_current_flow_betweenness(g_val, srcs, tgts)
        max_err = max(abs(got[k] - exact[k]) for k in range(24))
        assert max_err < 1e-12

    # 4. 10-cycle shadowed smooth ramp + 1e-43 edge
    g_cyc = nx.Graph()
    cyc_w = [1.0, 1.0, 1e-6, 1e-12, 1e-18, 1e-12, 1e-6, 1.0, 1.0, 1e-43]
    cyc_q: list[tuple[int, int, Fraction]] = []
    for i, w in enumerate(cyc_w):
        j = (i + 1) % len(cyc_w)
        g_cyc.add_edge(i, j, conductance=w)
        cyc_q.append((i, j, Fraction(w)))
    ex_c4 = _exact_rational_cfb(cyc_q, 10, [7], [9])
    gt_c4 = _compute_subset_current_flow_betweenness(g_cyc, [7], [9])
    assert max(abs(gt_c4[k] - ex_c4[k]) for k in range(10)) < 1e-12


def test_connectivity_apis_reject_bool_arrays_and_invalid_parameters() -> None:
    """Connectivity APIs reject bool score vectors, invalid min_dist_A, bad coarsening_k_blocks, and bool seq_ids."""
    b_vec = np.array([True, False, True, False], dtype=bool)
    b_list = [True, False, True, False]
    r_vec = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    d_vec = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    c4 = np.ones((4, 4), dtype=np.float64) - np.eye(4)
    dmat4 = np.abs(np.arange(4, dtype=float)[:, None] - np.arange(4, dtype=float)[None, :]) * 5.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad_s in (b_vec, b_list):
            with pytest.raises(ValueError, match="bool"):
                compute_distance_residualized_spearman(bad_s, r_vec, d_vec)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="bool"):
                _compute_nonparam_distance_r2(d_vec, bad_s)  # type: ignore[arg-type]

        for bad_md in (True, float("nan"), float("inf"), -5.0):
            with pytest.raises(ValueError):
                compare_connectivity_matrices(c4, c4, dmat4, min_dist_A=bad_md)  # type: ignore[arg-type]

        for bad_k in (True, False, -5, 0, 2.5, float("inf")):
            with pytest.raises(ValueError):
                validate_connectivity_matrix(
                    c4,
                    dmat4,
                    [0],
                    [3],
                    coarsening_k_blocks=bad_k,
                    evaluate_axes_3_4=False,  # type: ignore[arg-type]
                )
        with pytest.raises(ValueError, match="seq_ids"):
            validate_connectivity_matrix(
                c4,
                dmat4,
                [0],
                [3],
                seq_ids=[True, False, True, False],
                evaluate_axes_3_4=False,  # type: ignore[list-item]
            )
    assert not caught


def test_axis3_stratified_nonparam_defeats_pure_distance_attacks_and_preserves_signal() -> None:
    """Stratified nonparametric Axis 3 defeats pure scalar f(d) attacks while preserving genuine signals and invariances."""
    rng = np.random.default_rng(13)
    n = 150
    coords = rng.uniform(-10.0, 10.0, size=(n, 3))
    for i in range(6):
        coords[i] = [-9.65 + 0.08 * (i % 3), 0.15 * (i // 3), 0.0]
    for i in range(6, 12):
        coords[i] = [9.65 + 0.08 * ((i - 6) % 3), 0.15 * ((i - 6) // 3), 0.0]
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 0.0)
    oi, ai = list(range(6)), list(range(6, 12))
    keys = [f"A:{i + 1}" for i in range(n)]

    # 1. Super-compact protein pure scalar distance attacks (boxcar, sharp Gaussian, spike comb + ripple) all fail Axis 3
    for c_attack in (
        np.where((dmat >= 19.0) & (dmat <= 19.6), 1.0, 0.0) + 0.45 * np.sin(1e4 * dmat),
        np.exp(-(((dmat - 19.3) / 0.3) ** 2)) + 0.45 * np.sin(1e4 * dmat),
        np.where((dmat >= 19.0) & (dmat <= 19.6), 1.0, 0.0)
        + np.where((dmat > 10.0) & (dmat < 15.0) & (np.cos(1e4 * dmat) > 0.5), 100.0, 0.0)
        + 1e-6 * np.sin(1e5 * dmat),
        np.exp(-dmat / 20.0) + 0.3 * np.sin(1e4 * dmat),
    ):
        c_mat = c_attack.copy()
        np.fill_diagonal(c_mat, 0.0)
        res = validate_connectivity_matrix(c_mat, dmat, oi, ai, residue_keys=keys, compute_cfb=False)
        assert res["axis3"]["passed"] is False
        assert res["all_axes_passed"] is False

    # 2. Multi-quantile winsorized Rice R^2 catches >1% spike comb on piecewise-smooth f(d)
    d_grid = np.linspace(10.0, 60.0, 4000)
    v_comb = np.exp(-d_grid / 20.0) + np.where(
        (d_grid > 10.0) & (d_grid < 13.0) & (np.cos(1e4 * d_grid) > 0.5), 100.0, 0.0
    )
    assert _compute_nonparam_distance_r2(d_grid, v_comb) >= 0.95

    # 3. Genuine directional allosteric channel passes cleanly with permutation, scale, and offset invariance
    low_rank = rng.normal(0.0, 0.1, size=(n, 20))
    c_gen = np.abs(low_rank @ low_rank.T)
    for a in oi:
        for x in ai:
            c_gen[a, x] = c_gen[x, a] = 5.0
    np.fill_diagonal(c_gen, 0.0)
    r_orig = validate_connectivity_matrix(c_gen, dmat, oi, ai, residue_keys=keys, compute_cfb=False)
    assert r_orig["axis3"]["passed"] is True
    assert r_orig["axis3"]["cliffs_delta"] == pytest.approx(1.0, abs=1e-12)
    assert r_orig["axis3"]["mwu_p"] < 1e-20

    perm = rng.permutation(n)
    inv_p = np.argsort(perm)
    r_perm = validate_connectivity_matrix(
        c_gen[np.ix_(perm, perm)],
        dmat[np.ix_(perm, perm)],
        [int(inv_p[i]) for i in oi],
        [int(inv_p[i]) for i in ai],
        residue_keys=[keys[i] for i in perm],
        compute_cfb=False,
    )
    assert r_perm["axis3"]["cliffs_delta"] == pytest.approx(r_orig["axis3"]["cliffs_delta"], abs=1e-15)
    assert r_perm["axis3"]["mwu_p"] == pytest.approx(r_orig["axis3"]["mwu_p"], abs=1e-15)

    r_scaled = validate_connectivity_matrix(1e9 * c_gen, dmat, oi, ai, residue_keys=keys, compute_cfb=False)
    assert r_scaled["axis3"]["cliffs_delta"] == pytest.approx(r_orig["axis3"]["cliffs_delta"], abs=1e-15)
    assert r_scaled["axis3"]["mwu_p"] == pytest.approx(r_orig["axis3"]["mwu_p"], abs=1e-15)

    r_offset = validate_connectivity_matrix(c_gen + 100.0, dmat, oi, ai, residue_keys=keys, compute_cfb=False)
    assert r_offset["axis3"]["cliffs_delta"] == pytest.approx(r_orig["axis3"]["cliffs_delta"], abs=1e-12)
    assert r_offset["axis3"]["mwu_p"] == pytest.approx(r_orig["axis3"]["mwu_p"], abs=1e-12)


def test_cfb_sparse_decimal_spd_smooth_valleys_k_gt_64() -> None:
    """Sparse RCM symmetric SPD Decimal fallback keeps k_nodes > 64 smooth valleys exact (< 1e-12)."""

    def _exact_cfb_fraction(edges: list[tuple[int, int, float]], s: int, t: int, n_nodes: int) -> np.ndarray:
        red = [i if i < t else (i - 1 if i > t else -1) for i in range(n_nodes)]
        m = n_nodes - 1
        aug = [[Fraction(0) for _ in range(m + 1)] for _ in range(m)]
        for u, v, w in edges:
            wf = Fraction(w)
            ru, rv = red[u], red[v]
            if ru >= 0:
                aug[ru][ru] += wf
            if rv >= 0:
                aug[rv][rv] += wf
            if ru >= 0 and rv >= 0:
                aug[ru][rv] -= wf
                aug[rv][ru] -= wf
        aug[red[s]][m] = Fraction(1)
        for col in range(m):
            piv = col
            while aug[piv][col] == 0:
                piv += 1
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
            inv_p = Fraction(1) / aug[col][col]
            nz = [c for c in range(col + 1, m + 1) if aug[col][c] != 0]
            for c in nz:
                aug[col][c] *= inv_p
            aug[col][col] = Fraction(1)
            for r in range(col + 1, m):
                fac = aug[r][col]
                if fac != 0:
                    aug[r][col] = Fraction(0)
                    for c in nz:
                        aug[r][c] -= fac * aug[col][c]
        for r in range(m - 1, -1, -1):
            for c in range(r + 1, m):
                fac = aug[r][c]
                if fac != 0:
                    aug[r][m] -= fac * aug[c][m]
        phi = [Fraction(0)] * n_nodes
        for i in range(n_nodes):
            if red[i] >= 0:
                phi[i] = aug[red[i]][m]
        cfb = [Fraction(0)] * n_nodes
        for u, v, w in edges:
            cur = abs(Fraction(w) * (phi[u] - phi[v]))
            cfb[u] += cur / 2
            cfb[v] += cur / 2
        return np.array([float(x) for x in cfb], dtype=np.float64)

    # 1. 2-rail symmetric smooth double-ended valley (n=70, k_nodes=70 > 64)
    n_2r = 70
    n_rungs = n_2r // 2
    half = (n_rungs - 1) / 2.0
    for w_valley in (1e-14, 1e-16, 1e-20):
        g_2r = nx.Graph()
        edges_2r: list[tuple[int, int, float]] = []
        for k in range(n_rungs):
            t_frac = abs(k - half) / half
            w_rung = w_valley ** (1.0 - t_frac)
            g_2r.add_edge(2 * k, 2 * k + 1, conductance=w_rung)
            edges_2r.append((2 * k, 2 * k + 1, w_rung))
            if k + 1 < n_rungs:
                tm = abs((k + 0.5) - half) / half
                w_rail = w_valley ** (1.0 - tm)
                g_2r.add_edge(2 * k, 2 * (k + 1), conductance=w_rail)
                g_2r.add_edge(2 * k + 1, 2 * (k + 1) + 1, conductance=w_rail)
                edges_2r.append((2 * k, 2 * (k + 1), w_rail))
                edges_2r.append((2 * k + 1, 2 * (k + 1) + 1, w_rail))
        for s_node, t_node in ((0, 68), (66, 68)):
            got = _compute_subset_current_flow_betweenness(g_2r, [s_node], [t_node])
            got_arr = np.array([got[i] for i in range(n_2r)], dtype=np.float64)
            ref_arr = _exact_cfb_fraction(edges_2r, s_node, t_node, n_2r)
            assert float(np.max(np.abs(got_arr - ref_arr))) < 1e-12

    # 2. Single-chain biconnected smooth double-ended valley (n=66, w in [1..1e-80..1])
    n_sc = 66
    g_sc = nx.Graph()
    edges_sc: list[tuple[int, int, float]] = []
    half_sc = (n_sc - 1) / 2.0
    for k in range(n_sc - 1):
        tm = abs((k + 0.5) - half_sc) / half_sc
        w = 10.0 ** (-80.0 * (1.0 - tm))
        g_sc.add_edge(k, k + 1, conductance=w)
        edges_sc.append((k, k + 1, w))
    g_sc.add_edge(0, n_sc - 1, conductance=1e-80)
    edges_sc.append((0, n_sc - 1, 1e-80))
    got_sc = _compute_subset_current_flow_betweenness(g_sc, [0], [65])
    got_sc_arr = np.array([got_sc[i] for i in range(n_sc)], dtype=np.float64)
    ref_sc_arr = _exact_cfb_fraction(edges_sc, 0, 65, n_sc)
    assert float(np.max(np.abs(got_sc_arr - ref_sc_arr))) < 1e-12


def test_compare_connectivity_directories_missing_dmat_key_mismatch_and_permuted_fallback(
    tmp_path: Path,
) -> None:
    """compare_connectivity_directories validates directories, ca_dmat presence, key sets, and permuted fallback."""
    n = 16
    rng = np.random.default_rng(3)
    cmat = rng.uniform(0.1, 1.0, size=(n, n))
    cmat = 0.5 * (cmat + cmat.T)
    np.fill_diagonal(cmat, 0.0)
    coords = np.column_stack([np.arange(n) * 3.8, np.zeros(n), np.zeros(n)])
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    keys = np.array([f"A:{i + 1}" for i in range(n)])

    # Missing directory -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        compare_connectivity_directories(tmp_path / "does_not_exist", tmp_path)

    # Empty directories with no matching .npz -> ValueError
    empty_i = tmp_path / "empty_i"
    empty_a = tmp_path / "empty_a"
    empty_i.mkdir()
    empty_a.mkdir()
    with pytest.raises(ValueError, match=r"No matching \.npz"):
        compare_connectivity_directories(empty_i, empty_a)

    # 1. Missing ca_dmat in BOTH dirs -> ValueError
    d1 = tmp_path / "ideal_nodmat"
    d2 = tmp_path / "approx_nodmat"
    d1.mkdir()
    d2.mkdir()
    np.savez(d1 / "T1.npz", cmat=cmat, residue_keys=keys)
    np.savez(d2 / "T1.npz", cmat=cmat, residue_keys=keys)
    with pytest.raises(ValueError, match="ca_dmat"):
        compare_connectivity_directories(d1, d2)

    # 2. Key set mismatch -> ValueError
    d3 = tmp_path / "ideal_badkeys"
    d4 = tmp_path / "approx_badkeys"
    d3.mkdir()
    d4.mkdir()
    np.savez(d3 / "T1.npz", cmat=cmat, residue_keys=keys, ca_dmat=dmat)
    np.savez(d4 / "T1.npz", cmat=cmat, residue_keys=np.array([f"B:{i + 1}" for i in range(n)]), ca_dmat=dmat)
    with pytest.raises(ValueError, match="Residue key mismatch"):
        compare_connectivity_directories(d3, d4)

    # 3. Fallback to ca_dmat in approx_dir (even with permuted keys) succeeds cleanly
    perm = rng.permutation(n)
    d5 = tmp_path / "ideal_fallback"
    d6 = tmp_path / "approx_fallback"
    d5.mkdir()
    d6.mkdir()
    np.savez(d5 / "T1.npz", cmat=cmat, residue_keys=keys)
    np.savez(d6 / "T1.npz", cmat=cmat[np.ix_(perm, perm)], residue_keys=keys[perm], ca_dmat=dmat[np.ix_(perm, perm)])
    data = compare_connectivity_directories(d5, d6)
    assert data["n_targets"] == 1
    assert data["noise_fidelity_pass_rate"] == pytest.approx(1.0)
    assert data["coarsening_fidelity_pass_rate"] == pytest.approx(1.0)


def test_compare_connectivity_directories_rejects_duplicate_keys_and_shape_mismatch(
    tmp_path: Path,
) -> None:
    """compare_connectivity_directories fails closed on duplicate residue_keys and permuted shape mismatches."""
    c4 = np.array(
        [[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 4.0, 5.0], [2.0, 4.0, 0.0, 6.0], [3.0, 5.0, 6.0, 0.0]],
        dtype=np.float64,
    )
    d4 = np.full((4, 4), 15.0, dtype=np.float64)
    np.fill_diagonal(d4, 0.0)

    # Identical duplicate residue_keys in both ideal & approx must raise ValueError
    d_i1 = tmp_path / "ideal_dup"
    d_a1 = tmp_path / "approx_dup"
    d_i1.mkdir()
    d_a1.mkdir()
    dup_keys = np.array(["A:1", "A:1", "A:3", "A:4"])
    np.savez(d_i1 / "T1.npz", cmat=c4, residue_keys=dup_keys, ca_dmat=d4)
    np.savez(d_a1 / "T1.npz", cmat=c4, residue_keys=dup_keys, ca_dmat=d4)
    with pytest.raises(ValueError, match="Duplicate residue_keys"):
        compare_connectivity_directories(d_i1, d_a1)

    # Permuted keys with mismatched cmat shape (2, 2) raises ValueError (no IndexError)
    d_i2 = tmp_path / "ideal_sm"
    d_a2 = tmp_path / "approx_sm"
    d_i2.mkdir()
    d_a2.mkdir()
    np.savez(d_i2 / "T1.npz", cmat=c4, residue_keys=np.array(["A:1", "A:2", "A:3", "A:4"]), ca_dmat=d4)
    np.savez(d_a2 / "T1.npz", cmat=np.zeros((2, 2)), residue_keys=np.array(["A:3", "A:1", "A:4", "A:2"]), ca_dmat=d4)
    with pytest.raises(ValueError, match="cmat shape"):
        compare_connectivity_directories(d_i2, d_a2)


def test_compare_connectivity_directories_rejects_non_1d_residue_keys(tmp_path: Path) -> None:
    """compare_connectivity_directories rejects 0D scalar and 2D residue_keys arrays."""
    # 1. 0D scalar string in ideal .npz
    d_i0 = tmp_path / "ideal_0d"
    d_a0 = tmp_path / "approx_0d"
    d_i0.mkdir()
    d_a0.mkdir()
    np.savez(d_i0 / "T.npz", cmat=np.zeros((3, 3)), ca_dmat=np.ones((3, 3)) * 10.0, residue_keys=np.array("A:1"))
    np.savez(
        d_a0 / "T.npz",
        cmat=np.zeros((3, 3)),
        ca_dmat=np.ones((3, 3)) * 10.0,
        residue_keys=np.array(["A", ":", "1"]),
    )
    with pytest.raises(ValueError, match="must be 1D"):
        compare_connectivity_directories(d_i0, d_a0)

    # 2. 2D residue_keys array
    d_i2 = tmp_path / "ideal_2d"
    d_a2 = tmp_path / "approx_2d"
    d_i2.mkdir()
    d_a2.mkdir()
    rk_2d = np.array([["A:1", "A:2"], ["A:3", "A:4"]])
    np.savez(d_i2 / "T.npz", cmat=np.zeros((2, 2)), ca_dmat=np.ones((2, 2)) * 10.0, residue_keys=rk_2d)
    np.savez(d_a2 / "T.npz", cmat=np.zeros((2, 2)), ca_dmat=np.ones((2, 2)) * 10.0, residue_keys=rk_2d)
    with pytest.raises(ValueError, match="must be 1D"):
        compare_connectivity_directories(d_i2, d_a2)

    # 3. 0D scalar string in approx .npz only
    d_i3 = tmp_path / "ideal_1d_ok"
    d_a3 = tmp_path / "approx_0d_bad"
    d_i3.mkdir()
    d_a3.mkdir()
    np.savez(
        d_i3 / "T.npz",
        cmat=np.zeros((3, 3)),
        ca_dmat=np.ones((3, 3)) * 10.0,
        residue_keys=np.array(["A", ":", "1"]),
    )
    np.savez(d_a3 / "T.npz", cmat=np.zeros((3, 3)), ca_dmat=np.ones((3, 3)) * 10.0, residue_keys=np.array("A:1"))
    with pytest.raises(ValueError, match="must be 1D"):
        compare_connectivity_directories(d_i3, d_a3)


def test_compare_connectivity_directories_rejects_asymmetric_keys_and_bool_arrays(
    tmp_path: Path,
) -> None:
    """compare_connectivity_directories fails closed on one-sided residue_keys and boolean cmat/ca_dmat arrays."""
    n = 8
    rng = np.random.default_rng(11)
    cmat = rng.uniform(0.1, 1.0, size=(n, n))
    cmat = 0.5 * (cmat + cmat.T)
    np.fill_diagonal(cmat, 0.0)
    coords = np.column_stack([np.arange(n) * 3.8, np.zeros(n), np.zeros(n)])
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    keys = np.array([f"A:{i + 1}" for i in range(n)])
    perm = rng.permutation(n)

    # 1. One-sided residue_keys (ideal lacks keys, approx has permuted keys)
    d_i1 = tmp_path / "asym_i1"
    d_a1 = tmp_path / "asym_a1"
    d_i1.mkdir()
    d_a1.mkdir()
    np.savez(d_i1 / "T1.npz", cmat=cmat, ca_dmat=dmat)
    np.savez(d_a1 / "T1.npz", cmat=cmat[np.ix_(perm, perm)], residue_keys=keys[perm], ca_dmat=dmat[np.ix_(perm, perm)])
    with pytest.raises(ValueError, match="residue_keys"):
        compare_connectivity_directories(d_i1, d_a1)

    # 2. One-sided residue_keys (ideal has keys, approx lacks keys)
    d_i2 = tmp_path / "asym_i2"
    d_a2 = tmp_path / "asym_a2"
    d_i2.mkdir()
    d_a2.mkdir()
    np.savez(d_i2 / "T1.npz", cmat=cmat, residue_keys=keys, ca_dmat=dmat)
    np.savez(d_a2 / "T1.npz", cmat=cmat, ca_dmat=dmat)
    with pytest.raises(ValueError, match="residue_keys"):
        compare_connectivity_directories(d_i2, d_a2)

    # 3. Boolean cmat
    d_ib = tmp_path / "bool_cmat_i"
    d_ab = tmp_path / "bool_cmat_a"
    d_ib.mkdir()
    d_ab.mkdir()
    bool_mat = np.eye(n, dtype=bool)
    np.savez(d_ib / "T1.npz", cmat=bool_mat, residue_keys=keys, ca_dmat=dmat)
    np.savez(d_ab / "T1.npz", cmat=bool_mat, residue_keys=keys, ca_dmat=dmat)
    with pytest.raises(ValueError, match="boolean"):
        compare_connectivity_directories(d_ib, d_ab)

    # 4. Boolean ca_dmat
    d_id = tmp_path / "bool_dmat_i"
    d_ad = tmp_path / "bool_dmat_a"
    d_id.mkdir()
    d_ad.mkdir()
    np.savez(d_id / "T1.npz", cmat=cmat, residue_keys=keys, ca_dmat=~bool_mat)
    np.savez(d_ad / "T1.npz", cmat=cmat, residue_keys=keys, ca_dmat=~bool_mat)
    with pytest.raises(ValueError, match="boolean"):
        compare_connectivity_directories(d_id, d_ad)


def test_compare_connectivity_directories_rejects_complex_dtypes(tmp_path: Path) -> None:
    """compare_connectivity_directories fails closed on complex64/complex128 cmat and ca_dmat without ComplexWarning."""
    n = 8
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, size=(n, n))
    c_real = 0.5 * (a + a.T)
    np.fill_diagonal(c_real, 0.0)
    dmat = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]).astype(np.float64) * 3.8
    keys = np.array([f"A:{i + 1}" for i in range(n)])

    for dtype in (np.complex64, np.complex128):
        d_i = tmp_path / f"ideal_{dtype.__name__}"
        d_a = tmp_path / f"approx_{dtype.__name__}"
        d_i.mkdir()
        d_a.mkdir()
        np.savez(d_i / "T1.npz", cmat=c_real, ca_dmat=dmat, residue_keys=keys)
        np.savez(
            d_a / "T1.npz",
            cmat=(c_real + 999j * np.ones((n, n))).astype(dtype),
            ca_dmat=dmat,
            residue_keys=keys,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="complex"):
                compare_connectivity_directories(d_i, d_a)
        assert not caught

    # Complex ca_dmat also rejected cleanly
    d_id = tmp_path / "ideal_cdmat"
    d_ad = tmp_path / "approx_cdmat"
    d_id.mkdir()
    d_ad.mkdir()
    np.savez(d_id / "T1.npz", cmat=c_real, ca_dmat=(dmat + 1j).astype(np.complex128), residue_keys=keys)
    np.savez(d_ad / "T1.npz", cmat=c_real, ca_dmat=dmat, residue_keys=keys)
    with pytest.raises(ValueError, match="complex"):
        compare_connectivity_directories(d_id, d_ad)


def test_compare_connectivity_directories_validates_approx_ca_dmat_unconditionally(
    tmp_path: Path,
) -> None:
    """compare_connectivity_directories validates approx ca_dmat even when ideal ca_dmat is already present."""
    c_ok = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.8], [0.2, 0.8, 0.0]], dtype=np.float64)
    dmat = np.array([[0.0, 15.0, 20.0], [15.0, 0.0, 12.0], [20.0, 12.0, 0.0]], dtype=np.float64)
    bad_approx_dmats = [
        ("complex128", (dmat + 1j).astype(np.complex128)),
        ("bool", np.ones((3, 3), dtype=bool)),
        ("wrong_shape", np.zeros((2, 2), dtype=np.float64)),
        ("nan", np.array([[0.0, np.nan, 20.0], [15.0, 0.0, 12.0], [20.0, 12.0, 0.0]])),
    ]
    for label, bad_dm in bad_approx_dmats:
        d_i = tmp_path / f"approx_dmat_i_{label}"
        d_a = tmp_path / f"approx_dmat_a_{label}"
        d_i.mkdir()
        d_a.mkdir()
        np.savez(d_i / "T1.npz", cmat=c_ok, ca_dmat=dmat)
        np.savez(d_a / "T1.npz", cmat=c_ok, ca_dmat=bad_dm)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError):
                compare_connectivity_directories(d_i, d_a)
        assert not caught


def test_compare_connectivity_directories_rejects_mismatched_ca_dmat(tmp_path: Path) -> None:
    """compare_connectivity_directories asserts ideal & approx ca_dmat agree within 1e-3 Å after key alignment."""
    c_ok = np.array(
        [[0.0, 1.0, 0.5, 0.2], [1.0, 0.0, 0.3, 0.4], [0.5, 0.3, 0.0, 0.6], [0.2, 0.4, 0.6, 0.0]],
        dtype=np.float64,
    )
    dm_ok = np.array(
        [[0.0, 12.0, 15.0, 18.0], [12.0, 0.0, 14.0, 16.0], [15.0, 14.0, 0.0, 13.0], [18.0, 16.0, 13.0, 0.0]],
        dtype=np.float64,
    )
    keys = np.array(["A:1", "A:2", "A:3", "A:4"])
    perm = np.array([2, 0, 3, 1])

    # 1. Mismatched ca_dmat (> 1e-3 A) fails closed
    d_i = tmp_path / "dmat_mm_i"
    d_a = tmp_path / "dmat_mm_a"
    d_i.mkdir()
    d_a.mkdir()
    np.savez(d_i / "T1.npz", cmat=c_ok, ca_dmat=dm_ok, residue_keys=keys)
    np.savez(
        d_a / "T1.npz",
        cmat=c_ok[np.ix_(perm, perm)],
        ca_dmat=(dm_ok * 0.1)[np.ix_(perm, perm)],
        residue_keys=keys[perm],
    )
    with pytest.raises(ValueError, match="Mismatched 'ca_dmat'"):
        compare_connectivity_directories(d_i, d_a)

    # 2. Permuted ca_dmat agreeing within 1e-3 A succeeds cleanly
    dm_close = dm_ok.copy()
    dm_close[0, 1] = dm_close[1, 0] = dm_ok[0, 1] + 5e-4
    np.savez(
        d_a / "T1.npz",
        cmat=c_ok[np.ix_(perm, perm)],
        ca_dmat=dm_close[np.ix_(perm, perm)],
        residue_keys=keys[perm],
    )
    summary = compare_connectivity_directories(d_i, d_a)
    assert summary["n_targets"] == 1
    assert summary["noise_fidelity_pass_rate"] == pytest.approx(1.0)


def test_compare_connectivity_directories_rejects_negative_dmat_and_suppresses_overflow_warning(
    tmp_path: Path,
) -> None:
    """compare_connectivity_directories rejects negative ca_dmat entries and suppresses 1e308 overflow RuntimeWarnings."""
    c_ok = np.array(
        [[0.0, 1.0, 0.5, 0.2], [1.0, 0.0, 0.3, 0.4], [0.5, 0.3, 0.0, 0.6], [0.2, 0.4, 0.6, 0.0]],
        dtype=np.float64,
    )
    keys = np.array(["A:1", "A:2", "A:3", "A:4"])

    # 1. Negative ca_dmat entries fail closed
    d_i_neg = tmp_path / "dmat_neg_i"
    d_a_neg = tmp_path / "dmat_neg_a"
    d_i_neg.mkdir()
    d_a_neg.mkdir()
    dm_neg = np.array(
        [[0.0, -5.0, 15.0, 18.0], [-5.0, 0.0, 14.0, 16.0], [15.0, 14.0, 0.0, 13.0], [18.0, 16.0, 13.0, 0.0]],
        dtype=np.float64,
    )
    np.savez(d_i_neg / "T1.npz", cmat=c_ok, ca_dmat=dm_neg, residue_keys=keys)
    np.savez(d_a_neg / "T1.npz", cmat=c_ok, ca_dmat=dm_neg, residue_keys=keys)
    with pytest.raises(ValueError, match="negative distance"):
        compare_connectivity_directories(d_i_neg, d_a_neg)

    # 2. Extreme 1e308 vs 10.0 ca_dmat diff emits 0 RuntimeWarnings and fails closed
    d_i_ovf = tmp_path / "dmat_ovf_i"
    d_a_ovf = tmp_path / "dmat_ovf_a"
    d_i_ovf.mkdir()
    d_a_ovf.mkdir()
    dm_hi = np.full((4, 4), 1e308, dtype=np.float64)
    np.fill_diagonal(dm_hi, 0.0)
    dm_lo = np.full((4, 4), 10.0, dtype=np.float64)
    np.fill_diagonal(dm_lo, 0.0)
    np.savez(d_i_ovf / "T1.npz", cmat=c_ok, ca_dmat=dm_hi, residue_keys=keys)
    np.savez(d_a_ovf / "T1.npz", cmat=c_ok, ca_dmat=dm_lo, residue_keys=keys)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Mismatched 'ca_dmat'"):
            compare_connectivity_directories(d_i_ovf, d_a_ovf)
    assert not caught
