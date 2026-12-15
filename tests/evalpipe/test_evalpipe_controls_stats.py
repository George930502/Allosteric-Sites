"""Unit and real-structure integration tests for evalpipe.controls and evalpipe.stats."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg, stats

from evalpipe.controls import (
    negative_control_1_random_background,
    negative_control_2a_matched_surface_patches,
    negative_control_2b_fpocket,
    null_n1_maslov_sneppen,
    null_n2_distance_shell_shuffle,
    null_n3_chemical_label_permutation,
    null_n4_random_seed_patches,
    null_n5_virtual_clamping,
)
from evalpipe.hygiene import (
    build_structural_graph,
    extract_partner_contacts,
    load_and_clean_structure,
)
from evalpipe.stats import (
    bca_bootstrap_ci,
    cliffs_delta,
    coordinate_jitter_ensemble,
    evaluate_neutral_superiority_gate,
    evaluate_strict_and_gate,
    holm_bonferroni,
    obrien_fleming_boundaries,
    paired_wilcoxon_signed_rank,
    prevalence_covariate_ols_check,
    spatial_block_bootstrap_ci,
    tost_rope_equivalence,
    wilson_ci,
)

STRUCT_DIR = Path(__file__).resolve().parents[2] / "data" / "structures"


# ---------------------------------------------------------------------------
# evalpipe.stats tests
# ---------------------------------------------------------------------------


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
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max=0.06)
    adj = holm_bonferroni(raw)
    expected = np.array([0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(adj, expected, atol=1e-12)
    assert holm_bonferroni([]).size == 0


def test_bca_bootstrap_ci_determinism_and_zero_variance() -> None:
    rng = np.random.default_rng(123)
    vals = rng.normal(loc=0.10, scale=0.05, size=30)

    r1 = bca_bootstrap_ci(vals, stat_fn=np.mean, n_resamples=4000, alpha=0.05, seed=42)
    r2 = bca_bootstrap_ci(vals, stat_fn=np.mean, n_resamples=4000, alpha=0.05, seed=42)
    assert r1 == r2
    assert r1["ci_low"] < r1["point"] < r1["ci_high"]
    assert all(np.isfinite(v) for v in r1.values())

    # Zero-variance safety (0 NaN/Inf)
    const_res = bca_bootstrap_ci(np.full(15, 0.25), n_resamples=1000, seed=42)
    assert const_res["point"] == 0.25
    assert const_res["ci_low"] == 0.25
    assert const_res["ci_high"] == 0.25
    assert const_res["se"] == 0.0
    assert all(np.isfinite(v) for v in const_res.values())

    # Custom stat_fn (median)
    med_res = bca_bootstrap_ci(vals, stat_fn=np.median, n_resamples=1000, seed=42)
    assert med_res["ci_low"] <= med_res["point"] <= med_res["ci_high"]
    assert all(np.isfinite(v) for v in med_res.values())


def test_cliffs_delta_and_wilson_ci() -> None:
    x = np.array([1.0, 2.0, 3.0, 3.0, 5.0])
    y = np.array([2.0, 3.0, 4.0, 0.5])
    # Brute-force exact reference
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    expected = (gt - lt) / (len(x) * len(y))
    assert cliffs_delta(x, y) == pytest.approx(expected, abs=1e-12)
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


def test_obrien_fleming_boundaries_exact_type1() -> None:
    res = obrien_fleming_boundaries(k_max=2, alpha=0.05)
    p1, p2 = res["p_boundaries"]
    z1, z2 = res["z_boundaries"]
    assert p1 == pytest.approx(0.005166, abs=1e-4)
    assert p2 == pytest.approx(0.047993, abs=1e-4)
    assert z1 == pytest.approx(z2 * np.sqrt(2.0), rel=1e-6)

    # Verify exact bivariate normal Type I error == 0.05
    cov = np.array([[1.0, np.sqrt(0.5)], [np.sqrt(0.5), 1.0]])
    mvn = stats.multivariate_normal(mean=[0.0, 0.0], cov=cov)
    prob_accept = mvn.cdf([z1, z2], lower_limit=[-z1, -z2])
    assert (1.0 - prob_accept) == pytest.approx(0.05, abs=1e-5)

    res3 = obrien_fleming_boundaries(k_max=3, alpha=0.05)
    assert res3["p_boundaries"][0] < res3["p_boundaries"][1] < res3["p_boundaries"][2]


def test_spatial_block_bootstrap_and_coordinate_jitter() -> None:
    rng = np.random.default_rng(42)
    # 60 residues along a 3D helix-like curve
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
    diffs = jit1 - coords[None, :, :]
    assert 0.85 < float(np.std(diffs)) < 1.15


def test_evaluate_strict_and_gate_and_opposite_sign_strata() -> None:
    rng = np.random.default_rng(11)
    # Case 1: Clear superiority across both strata -> PASS
    b = rng.uniform(0.30, 0.50, size=24)
    a = b + rng.uniform(0.06, 0.12, size=24)
    strata = ["preformed"] * 12 + ["cryptic"] * 12
    res_pass = evaluate_strict_and_gate(a, b, strata=strata, n_resamples=2000, seed=42)
    assert res_pass["passed"] is True
    assert res_pass["opposite_sign_cancellation"] is False
    assert set(res_pass["strata"].keys()) == {"preformed", "cryptic"}

    # Case 2: Small delta (< 0.03) -> FAIL even if p_holm < 0.05 and r_rb == 1.0
    a_tiny = b + 0.015
    res_tiny = evaluate_strict_and_gate(a_tiny, b, strata=strata, n_resamples=1000, seed=42)
    assert res_tiny["criteria"]["pass_p_holm"] is True
    assert res_tiny["criteria"]["pass_practical_delta"] is False
    assert res_tiny["passed"] is False

    # Case 3: Opposite-sign strata (+0.10 on preformed, -0.10 on cryptic) -> flagged & FAIL
    a_cancel = b.copy()
    a_cancel[:12] += 0.10
    a_cancel[12:] -= 0.10
    res_cancel = evaluate_strict_and_gate(a_cancel, b, strata=strata, n_resamples=1000, seed=42)
    assert res_cancel["passed"] is False
    assert res_cancel["opposite_sign_cancellation"] is True
    assert res_cancel["strata"]["preformed"]["mean_diff"] > 0.05
    assert res_cancel["strata"]["cryptic"]["mean_diff"] < -0.05


# ---------------------------------------------------------------------------
# evalpipe.controls unit & null-model tests
# ---------------------------------------------------------------------------


def test_negative_control_1_random_background() -> None:
    rng = np.random.default_rng(42)
    scores = rng.normal(0.0, 1.0, size=150)
    ortho = list(range(15))
    allo = list(range(60, 74))
    scores[allo] += 2.5

    r1 = negative_control_1_random_background(scores, allo, ortho, n_draws=10000, seed=42)
    r2 = negative_control_1_random_background(scores, allo, ortho, n_draws=10000, seed=42)
    assert r1 == r2
    assert r1["z_score"] > 3.0
    assert r1["p_empirical"] < 0.005
    assert r1["mwu_p_greater"] < 0.001
    assert all(np.isfinite(v) for v in r1.values())


def test_negative_control_2b_fpocket_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    scores = np.linspace(0.0, 1.0, 50)
    coords = np.zeros((50, 3), dtype=float)
    res = negative_control_2b_fpocket(
        scores=scores,
        ca_coords=coords,
        allo_indices=[10, 11, 12],
        ortho_indices=[0, 1, 2],
        key_to_idx={f"A:{i}": i for i in range(50)},
        pdb_path=None,
    )
    assert res["fpocket_available"] is False
    assert res["fpocket_insufficient"] is True
    assert res["n_fpocket_decoys"] == 0
    assert res["p_value"] is None


def test_null_n1_maslov_sneppen_exact_degree_and_backbone() -> None:
    rng = np.random.default_rng(42)
    n = 40
    backbone = np.zeros((n, n), dtype=bool)
    w = np.zeros((n, n), dtype=float)
    for i in range(n - 1):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        w[i, i + 1] = w[i + 1, i] = 10.0

    # Add 120 random non-backbone weighted edges
    pairs = [(i, j) for i in range(n) for j in range(i + 2, n)]
    chosen = rng.choice(len(pairs), size=120, replace=False)
    for idx in chosen:
        i, j = pairs[int(idx)]
        val = float(rng.uniform(0.5, 4.0))
        w[i, j] = w[j, i] = val

    orig_deg = np.sum(w > 0.0, axis=1)
    orig_weights = np.sort(w[np.triu_indices(n, k=1)])

    reps1 = null_n1_maslov_sneppen(w, backbone, n_replicates=10, swaps_per_edge=5, seed=42)
    reps2 = null_n1_maslov_sneppen(w, backbone, n_replicates=10, swaps_per_edge=5, seed=42)
    assert len(reps1) == 10
    np.testing.assert_array_equal(reps1[0], reps2[0])

    n_changed = 0
    for mat in reps1:
        np.testing.assert_array_equal(mat, mat.T)
        assert np.all(np.diag(mat) == 0.0)
        # Exact degree preservation
        np.testing.assert_array_equal(np.sum(mat > 0.0, axis=1), orig_deg)
        # Exact covalent backbone preservation
        np.testing.assert_array_equal(mat[backbone], w[backbone])
        # Exact weight multiset preservation
        np.testing.assert_allclose(np.sort(mat[np.triu_indices(n, k=1)]), orig_weights)
        if not np.allclose(mat, w):
            n_changed += 1
    assert n_changed == 10


def test_null_n2_distance_shell_shuffle_multiset_preservation() -> None:
    rng = np.random.default_rng(7)
    n = 35
    coords = rng.uniform(0.0, 20.0, size=(n, 3))
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    backbone = np.zeros((n, n), dtype=bool)
    w = np.zeros((n, n), dtype=float)
    for i in range(n - 1):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        w[i, i + 1] = w[i + 1, i] = 8.0
    for i in range(n):
        for j in range(i + 2, n):
            if dmat[i, j] <= 9.0:
                val = float(rng.uniform(0.5, 5.0))
                w[i, j] = w[j, i] = val

    reps = null_n2_distance_shell_shuffle(
        w, dmat, backbone, shell_width=1.0, n_replicates=10, seed=42
    )
    assert len(reps) == 10

    upper_nb = np.triu((~backbone) & (w > 0.0), k=1)
    nb_i, nb_j = np.where(upper_nb)
    sids = np.floor(dmat[nb_i, nb_j] / 1.0).astype(int)

    for mat in reps:
        np.testing.assert_array_equal(mat, mat.T)
        np.testing.assert_array_equal(mat > 0.0, w > 0.0)
        np.testing.assert_array_equal(mat[backbone], w[backbone])
        for sid in np.unique(sids):
            sel = sids == sid
            np.testing.assert_allclose(
                np.sort(mat[nb_i[sel], nb_j[sel]]),
                np.sort(w[nb_i[sel], nb_j[sel]]),
            )


def test_null_n3_chemical_label_permutation_multiset_preservation() -> None:
    rng = np.random.default_rng(9)
    n = 30
    backbone = np.zeros((n, n), dtype=bool)
    noncov = np.zeros((n, n), dtype=bool)
    eps = np.zeros((n, n), dtype=float)
    for i in range(n - 1):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        eps[i, i + 1] = eps[i + 1, i] = 5.0
    for i in range(n):
        for j in range(i + 2, n):
            if rng.random() < 0.25:
                noncov[i, j] = noncov[j, i] = True
                val = float(rng.choice([1.0, 2.0, 3.0, 4.0]))
                eps[i, j] = eps[j, i] = val

    reps = null_n3_chemical_label_permutation(eps, noncov, backbone, n_replicates=10, seed=42)
    assert len(reps) == 10
    upper_nc = np.triu(noncov & (~backbone), k=1)
    orig_nc_vals = np.sort(eps[upper_nc])

    for mat in reps:
        np.testing.assert_array_equal(mat, mat.T)
        np.testing.assert_array_equal(mat[backbone], eps[backbone])
        np.testing.assert_array_equal(mat > 0.0, eps > 0.0)
        np.testing.assert_allclose(np.sort(mat[upper_nc]), orig_nc_vals)


def test_null_n5_virtual_clamping_causal_two_module_graph_and_woodbury_exactness() -> None:
    """Verify causal 2-module graph: strongly coupled site beats weakly coupled decoys,
    and Woodbury update matches brute-force eigendecomposition to < 1e-10."""
    # Construct 30-node 2-module graph:
    # Module 1 (nodes 0..14): orthosteric A = [0..3], allosteric X = [10..13], strong intra-module w=3.0
    # Module 2 (nodes 15..29): decoy module, weak bridge (w=0.05) to Module 1
    n = 30
    w = np.zeros((n, n), dtype=float)
    # Strong ring + local connections inside Module 1
    for i in range(15):
        for j in range(i + 1, 15):
            if abs(i - j) <= 3:
                w[i, j] = w[j, i] = 3.0
    # Direct relay channel between A (0..3) and X (10..13)
    for a in range(4):
        w[a, 10 + a] = w[10 + a, a] = 2.5
    # Module 2 internal connections
    for i in range(15, 30):
        for j in range(i + 1, 30):
            if abs(i - j) <= 3:
                w[i, j] = w[j, i] = 3.0
    # Two weak inter-module bridges (so Module 2 has non-zero Kirchhoff loop coupling)
    w[14, 15] = w[15, 14] = 0.10
    w[13, 29] = w[29, 13] = 0.05

    ortho = [0, 1, 2, 3]
    site_x = [10, 11, 12, 13]
    decoys = [[16 + k, 17 + k, 18 + k, 19 + k] for k in range(10)]

    res = null_n5_virtual_clamping(
        w,
        site_indices=site_x,
        ortho_indices=ortho,
        decoy_patches=decoys,
        clamp_delta_eps=2.0,
        harmonic_alpha=100.0,
        mode="elastic",
    )
    assert res["obs_delta_f"] > float(np.max(res["decoy_delta_f"])) * 5.0
    assert res["p_empirical"] == pytest.approx(1.0 / 11.0)
    assert res["z_score"] > 3.0
    assert np.isfinite(res["obs_delta_f"])
    assert np.all(np.isfinite(res["decoy_delta_f"]))

    # Verify Woodbury exactness against brute-force Laplacian pseudoinverse for site_x
    # (exponential Boltzmann stiffening: w_new = w * exp(beta * clamp_delta_eps), default beta=1.0).
    w_clamped = w.copy()
    s_set = set(site_x)
    exp_mult = math.exp(1.0 * 2.0)
    for u in site_x:
        for v in range(n):
            if w[u, v] > 0.0:
                if v in s_set:
                    if u < v:
                        w_clamped[u, v] = w_clamped[v, u] = w[u, v] * exp_mult + 100.0
                else:
                    w_clamped[u, v] = w_clamped[v, u] = w[u, v] * exp_mult

    def _pinv_lap(mat: np.ndarray) -> np.ndarray:
        lap = np.diag(np.sum(mat, axis=1)) - mat
        ev, ec = linalg.eigh(lap)
        inv = np.where(ev > 1e-10, 1.0 / np.maximum(ev, 1e-10), 0.0)
        return (ec * inv[None, :]) @ ec.T

    g0_aa = _pinv_lap(w)[np.ix_(ortho, ortho)]
    gp_aa = _pinv_lap(w_clamped)[np.ix_(ortho, ortho)]
    q_a = np.eye(len(ortho)) - np.ones((len(ortho), len(ortho))) / len(ortho)
    e0 = linalg.eigvalsh(0.5 * (q_a @ g0_aa @ q_a + (q_a @ g0_aa @ q_a).T))
    ep = linalg.eigvalsh(0.5 * (q_a @ gp_aa @ q_a + (q_a @ gp_aa @ q_a).T))
    pos0 = e0[e0 > 1e-10]
    posp = ep[ep > 1e-10]
    brute_df = 0.5 * float(np.sum(np.log(pos0 / posp)))
    assert res["obs_delta_f"] == pytest.approx(brute_df, abs=1e-10)


# ---------------------------------------------------------------------------
# Real Tier-3 structure integration tests (4OBE, 1OPL, 5TBY, 1NKP)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_real_structures_control_2a_and_nulls() -> None:
    """Integration test on real 4OBE, 1OPL, 5TBY, and coiled-coil 1NKP."""
    # 1) 4OBE (KRAS G12C, Chain B): distal Switch-II core vs GDP orthosteric site
    s_4obe = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    gdp_contacts = extract_partner_contacts(
        STRUCT_DIR / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"]
    )
    ortho_4obe = [
        s_4obe.key_to_idx[k] for k in gdp_contacts["residue_keys"] if k in s_4obe.key_to_idx
    ]
    distal_sw2_seq = [58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103]
    allo_4obe = [s_4obe.key_to_idx[f"B:{i}"] for i in distal_sw2_seq if f"B:{i}" in s_4obe.key_to_idx]

    rng = np.random.default_rng(42)
    scores_4obe = rng.normal(0.0, 1.0, size=len(s_4obe.residues))
    scores_4obe[allo_4obe] += 3.0
    surf_4obe = (s_4obe.rsasa_array >= 0.05) | (
        s_4obe.ca_neighbors_10a_array <= np.percentile(s_4obe.ca_neighbors_10a_array, 90.0)
    )

    c2a_4obe = negative_control_2a_matched_surface_patches(
        scores=scores_4obe,
        ca_coords=s_4obe.ca_coords,
        burial=s_4obe.ca_neighbors_10a_array,
        ortho_indices=ortho_4obe,
        allo_indices=allo_4obe,
        surface_mask=surf_4obe,
        ca_dmat=s_4obe.ca_dmat,
        heavy_atoms_by_idx=s_4obe.heavy_atoms_by_idx,
        n_draws=10000,
        seed=42,
    )
    assert c2a_4obe["n_bank_patches"] >= 8
    assert c2a_4obe["z_score"] > 3.0
    assert c2a_4obe["p_empirical"] < 0.01
    assert np.isfinite(c2a_4obe["z_score"])
    assert np.isfinite(c2a_4obe["mwu_p_greater"])
    assert np.isfinite(c2a_4obe["dist_shell_mwu_p_greater"])
    assert c2a_4obe["dist_shell_n_residues"] > 0
    assert np.isfinite(c2a_4obe["mean_dist_gap_A"])
    # Bank patches strictly disjoint from allo and ortho
    forbidden_4obe = set(ortho_4obe) | set(allo_4obe)
    for p in c2a_4obe["bank_patches"]:
        assert len(p) == len(allo_4obe)
        assert not (set(p) & forbidden_4obe)

    # Test N1, N2, N3, N4 on real 4OBE graph
    gb_4obe = build_structural_graph(s_4obe, beta=0.5)
    n1_reps = null_n1_maslov_sneppen(
        gb_4obe.weight_matrix, gb_4obe.backbone_mask, n_replicates=3, swaps_per_edge=2, seed=42
    )
    orig_deg = np.sum(gb_4obe.weight_matrix > 0.0, axis=1)
    np.testing.assert_array_equal(np.sum(n1_reps[0] > 0.0, axis=1), orig_deg)

    n4_4obe = null_n4_random_seed_patches(
        surface_indices=np.where(surf_4obe)[0],
        ca_coords=s_4obe.ca_coords,
        burial=s_4obe.ca_neighbors_10a_array,
        ortho_indices=ortho_4obe,
        allo_indices=allo_4obe,
        n_replicates=50,
        seed=42,
    )
    assert n4_4obe["n_patches"] == 50
    for p in n4_4obe["patches"]:
        assert not (set(p) & forbidden_4obe)

    # 2) 1OPL (BCR-ABL1, Chain A)
    s_1opl = load_and_clean_structure(STRUCT_DIR / "pdb_00001opl.cif", chains=["A"])
    p16_contacts = extract_partner_contacts(
        STRUCT_DIR / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["P16"]
    )
    myr_contacts = extract_partner_contacts(
        STRUCT_DIR / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["MYR"]
    )
    ortho_1opl = [
        s_1opl.key_to_idx[k] for k in p16_contacts["residue_keys"] if k in s_1opl.key_to_idx
    ]
    allo_1opl = [
        s_1opl.key_to_idx[k] for k in myr_contacts["residue_keys"] if k in s_1opl.key_to_idx
    ]
    scores_1opl = rng.normal(0.0, 1.0, size=len(s_1opl.residues))
    scores_1opl[allo_1opl] += 2.5
    surf_1opl = (s_1opl.rsasa_array >= 0.05) | (
        s_1opl.ca_neighbors_10a_array <= np.percentile(s_1opl.ca_neighbors_10a_array, 90.0)
    )
    c2a_1opl = negative_control_2a_matched_surface_patches(
        scores=scores_1opl,
        ca_coords=s_1opl.ca_coords,
        burial=s_1opl.ca_neighbors_10a_array,
        ortho_indices=ortho_1opl,
        allo_indices=allo_1opl,
        surface_mask=surf_1opl,
        ca_dmat=s_1opl.ca_dmat,
        heavy_atoms_by_idx=s_1opl.heavy_atoms_by_idx,
        n_draws=2000,
        seed=42,
    )
    assert c2a_1opl["n_bank_patches"] >= 8
    assert c2a_1opl["z_score"] > 2.5
    assert np.isfinite(c2a_1opl["p_empirical"])
    assert np.isfinite(c2a_1opl["dist_shell_mwu_p_greater"])

    # 3) 5TBY (20 Å EM Cardiac β-Myosin, Chain A 1-780)
    s_5tby = load_and_clean_structure(
        STRUCT_DIR / "pdb_00005tby.cif", chains=["A"], min_seq=1, max_seq=780
    )
    # ATP P-loop / Switch-1/2 proxy vs converter/relay proxy
    ortho_5tby = [s_5tby.key_to_idx[f"A:{i}"] for i in range(178, 190) if f"A:{i}" in s_5tby.key_to_idx]
    allo_5tby = [s_5tby.key_to_idx[f"A:{i}"] for i in range(700, 714) if f"A:{i}" in s_5tby.key_to_idx]
    scores_5tby = rng.normal(0.0, 1.0, size=len(s_5tby.residues))
    scores_5tby[allo_5tby] += 2.5
    surf_5tby = (s_5tby.rsasa_array >= 0.05) | (
        s_5tby.ca_neighbors_10a_array <= np.percentile(s_5tby.ca_neighbors_10a_array, 90.0)
    )
    c2a_5tby = negative_control_2a_matched_surface_patches(
        scores=scores_5tby,
        ca_coords=s_5tby.ca_coords,
        burial=s_5tby.ca_neighbors_10a_array,
        ortho_indices=ortho_5tby,
        allo_indices=allo_5tby,
        surface_mask=surf_5tby,
        ca_dmat=s_5tby.ca_dmat,
        n_draws=2000,
        seed=42,
    )
    assert c2a_5tby["n_bank_patches"] >= 8
    assert c2a_5tby["z_score"] > 2.5
    assert np.isfinite(c2a_5tby["p_empirical"])

    # 4) 1NKP (elongated coiled-coil c-Myc/Max A+B with pre-strip DNA F-J seed)
    s_1nkp = load_and_clean_structure(STRUCT_DIR / "pdb_00001nkp.cif", chains=["A", "B"])
    dna_contacts = extract_partner_contacts(
        STRUCT_DIR / "pdb_00001nkp.cif",
        protein_chains=["A", "B"],
        partner_chains=["F", "G", "H", "I", "J"],
    )
    ortho_1nkp = [
        s_1nkp.key_to_idx[k] for k in dna_contacts["residue_keys"] if k in s_1nkp.key_to_idx
    ]
    # Distal leucine-zipper candidate patch on Chain A (away from DNA)
    allo_1nkp = [
        s_1nkp.key_to_idx[f"A:{i}"] for i in range(965, 975) if f"A:{i}" in s_1nkp.key_to_idx
    ]
    scores_1nkp = rng.normal(0.0, 1.0, size=len(s_1nkp.residues))
    scores_1nkp[allo_1nkp] += 2.5
    surf_1nkp = (s_1nkp.rsasa_array >= 0.05) | (
        s_1nkp.ca_neighbors_10a_array <= np.percentile(s_1nkp.ca_neighbors_10a_array, 90.0)
    )
    c2a_1nkp = negative_control_2a_matched_surface_patches(
        scores=scores_1nkp,
        ca_coords=s_1nkp.ca_coords,
        burial=s_1nkp.ca_neighbors_10a_array,
        ortho_indices=ortho_1nkp,
        allo_indices=allo_1nkp,
        surface_mask=surf_1nkp,
        ca_dmat=s_1nkp.ca_dmat,
        heavy_atoms_by_idx=s_1nkp.heavy_atoms_by_idx,
        n_draws=2000,
        seed=42,
    )
    # Never crashes or emits NaN on extreme coiled-coil geometry!
    assert c2a_1nkp["n_bank_patches"] >= 5
    assert np.isfinite(c2a_1nkp["z_score"])
    assert np.isfinite(c2a_1nkp["p_empirical"])
    assert np.isfinite(c2a_1nkp["mwu_p_greater"])
    assert np.isfinite(c2a_1nkp["dist_shell_mwu_p_greater"])


# ---------------------------------------------------------------------------
# Permanent Regression Locks (F-04, F-06, F-11, F-12, F-14, F-16, F-18)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_regression_f04_control2a_pure_noise_fpr_4obe_and_1opl() -> None:
    """F-04 regression lock (Decision D1=A): 200-trial pure i.i.d. N(0,1) noise FPR <= 0.07
    on BOTH 4OBE and 1OPL, with residue-level MWU promoted as primary."""
    # 1) 4OBE
    s4 = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    gdp = extract_partner_contacts(
        STRUCT_DIR / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"]
    )
    ortho4 = [s4.key_to_idx[k] for k in gdp["residue_keys"] if k in s4.key_to_idx]
    sw2_seq = [58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103]
    allo4 = [s4.key_to_idx[f"B:{i}"] for i in sw2_seq if f"B:{i}" in s4.key_to_idx]
    surf4 = (s4.rsasa_array >= 0.05) | (
        s4.ca_neighbors_10a_array <= np.percentile(s4.ca_neighbors_10a_array, 90.0)
    )

    fpr4_emp = 0
    fpr4_mwu = 0
    last_r4 = {}
    for t in range(200):
        noise = np.random.default_rng(1000 + t).normal(0.0, 1.0, size=len(s4.residues))
        last_r4 = negative_control_2a_matched_surface_patches(
            noise,
            s4.ca_coords,
            s4.ca_neighbors_10a_array,
            ortho4,
            allo4,
            surface_mask=surf4,
            ca_dmat=s4.ca_dmat,
            heavy_atoms_by_idx=s4.heavy_atoms_by_idx,
            n_draws=2000,
            seed=42,
        )
        if last_r4["p_empirical"] < 0.05:
            fpr4_emp += 1
        if last_r4["mwu_p_greater"] < 0.05:
            fpr4_mwu += 1

    assert fpr4_emp / 200.0 <= 0.07, f"4OBE C2A p_empirical FPR {fpr4_emp / 200.0:.3f} > 0.07"
    assert fpr4_mwu / 200.0 <= 0.07, f"4OBE C2A mwu_p_greater FPR {fpr4_mwu / 200.0:.3f} > 0.07"
    assert last_r4["mwu_primary_method"] == "residue_level"
    assert last_r4["mwu_patch_deprecated"] is True
    assert isinstance(last_r4["relaxation_warning"], bool)
    assert last_r4["relaxation_warning"] is (
        last_r4["tolerance_level_used"]
        not in {"exact", "dist_strict_burial_rel", "dist_strict_overlap_rel"}
    )

    # 2) 1OPL
    s1 = load_and_clean_structure(STRUCT_DIR / "pdb_00001opl.cif", chains=["A"])
    p16 = extract_partner_contacts(
        STRUCT_DIR / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["P16"]
    )
    myr = extract_partner_contacts(
        STRUCT_DIR / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["MYR"]
    )
    ortho1 = [s1.key_to_idx[k] for k in p16["residue_keys"] if k in s1.key_to_idx]
    allo1 = [s1.key_to_idx[k] for k in myr["residue_keys"] if k in s1.key_to_idx]
    surf1 = (s1.rsasa_array >= 0.05) | (
        s1.ca_neighbors_10a_array <= np.percentile(s1.ca_neighbors_10a_array, 90.0)
    )

    fpr1_emp = 0
    last_r1 = {}
    for t in range(200):
        noise = np.random.default_rng(2000 + t).normal(0.0, 1.0, size=len(s1.residues))
        last_r1 = negative_control_2a_matched_surface_patches(
            noise,
            s1.ca_coords,
            s1.ca_neighbors_10a_array,
            ortho1,
            allo1,
            surface_mask=surf1,
            ca_dmat=s1.ca_dmat,
            heavy_atoms_by_idx=s1.heavy_atoms_by_idx,
            n_draws=2000,
            seed=42,
        )
        if last_r1["p_empirical"] < 0.05:
            fpr1_emp += 1

    assert fpr1_emp / 200.0 <= 0.07, f"1OPL C2A p_empirical FPR {fpr1_emp / 200.0:.3f} > 0.07"
    assert isinstance(last_r1["relaxation_warning"], bool)
    assert last_r1["relaxation_warning"] is (
        last_r1["tolerance_level_used"]
        not in {"exact", "dist_strict_burial_rel", "dist_strict_overlap_rel"}
    )


@pytest.mark.requires_structures
def test_regression_f06_constant_and_zero_scores_emit_zero_nan() -> None:
    """F-06 regression lock: all-zero and constant score vectors emit 0 NaN in controls.py."""
    s4 = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    gdp = extract_partner_contacts(
        STRUCT_DIR / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"]
    )
    ortho = [s4.key_to_idx[k] for k in gdp["residue_keys"] if k in s4.key_to_idx]
    allo = [
        s4.key_to_idx[f"B:{i}"]
        for i in [58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103]
        if f"B:{i}" in s4.key_to_idx
    ]
    surf = (s4.rsasa_array >= 0.05) | (
        s4.ca_neighbors_10a_array <= np.percentile(s4.ca_neighbors_10a_array, 90.0)
    )

    for scores in (np.zeros(n, dtype=float), np.full(n, 7.5, dtype=float)):
        c1 = negative_control_1_random_background(scores, allo, ortho, n_draws=500, seed=42)
        for k_field in ("mwu_p_greater", "mwu_p_two_sided", "p_empirical", "z_score"):
            assert math.isfinite(c1[k_field]), f"C1 {k_field} is non-finite: {c1[k_field]}"

        c2a = negative_control_2a_matched_surface_patches(
            scores,
            s4.ca_coords,
            s4.ca_neighbors_10a_array,
            ortho,
            allo,
            surface_mask=surf,
            ca_dmat=s4.ca_dmat,
            heavy_atoms_by_idx=s4.heavy_atoms_by_idx,
            n_draws=500,
            seed=42,
        )
        for k_field in (
            "mwu_p_greater",
            "mwu_p_two_sided",
            "mwu_patch_p_greater",
            "mwu_patch_p_two_sided",
            "p_empirical",
            "z_score",
        ):
            assert math.isfinite(c2a[k_field]), f"C2A {k_field} is non-finite: {c2a[k_field]}"


def test_regression_f11_maslov_sneppen_barbell_connectivity() -> None:
    """F-11 regression lock: 2-chain barbell graph remains strictly connected across all N1 replicates."""
    # Two chains of 10 nodes each (backbone 0..9 and 10..19) connected by 2 non-backbone bridges
    # plus intra-chain non-backbone edges. Without BFS guard, rewiring bridges disconnects the graph.
    n = 20
    backbone = np.zeros((n, n), dtype=bool)
    w = np.zeros((n, n), dtype=float)
    for i in range(9):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        w[i, i + 1] = w[i + 1, i] = 10.0
    for i in range(10, 19):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        w[i, i + 1] = w[i + 1, i] = 10.0
    # Intra-chain non-backbone edges
    for i in range(7):
        w[i, i + 3] = w[i + 3, i] = 2.0
    for i in range(10, 17):
        w[i, i + 3] = w[i + 3, i] = 2.0
    # Two non-backbone inter-chain bridges
    w[4, 14] = w[14, 4] = 1.5
    w[5, 15] = w[15, 5] = 1.5

    orig_deg = np.sum(w > 0.0, axis=1)
    reps = null_n1_maslov_sneppen(w, backbone, n_replicates=20, swaps_per_edge=5, seed=42)
    assert len(reps) == 20

    for rep in reps:
        np.testing.assert_array_equal(np.sum(rep > 0.0, axis=1), orig_deg)
        np.testing.assert_array_equal(rep[backbone], w[backbone])
        # BFS connectivity check: all 20 nodes must be reachable from node 0
        visited = {0}
        queue = [0]
        while queue:
            u = queue.pop(0)
            for v in np.where(rep[u] > 0.0)[0]:
                vi = int(v)
                if vi not in visited:
                    visited.add(vi)
                    queue.append(vi)
        assert len(visited) == n, f"N1 replicate disconnected: reached {len(visited)}/{n} nodes"


def test_regression_f12_null_n5_singleton_gauge_invariance_and_exponential_stiffness() -> None:
    """F-12 regression lock: |A| == 1 is strictly gauge-invariant (returns 0.0 on dangling tails)
    and exponential stiffness w * exp(beta * clamp_delta_eps) is exact."""
    # 10-node graph: core ring 0..5 + dangling tail 6..9 attached only at node 5
    n = 10
    w = np.zeros((n, n), dtype=float)
    for i in range(6):
        j = (i + 1) % 6
        w[i, j] = w[j, i] = 2.0
    w[5, 6] = w[6, 5] = 1.0
    for i in range(6, 9):
        w[i, i + 1] = w[i + 1, i] = 1.0

    # |A| == 1 clamping dangling tail [7, 8, 9] -> MUST return 0.0
    res_single = null_n5_virtual_clamping(
        w, site_indices=[7, 8, 9], ortho_indices=[0], decoy_patches=[[2, 3]], beta=1.0
    )
    assert res_single["obs_delta_f"] == 0.0
    assert float(res_single["decoy_delta_f"][0]) == 0.0
    assert math.isfinite(res_single["mwu_p_greater"])
    assert math.isfinite(res_single["mwu_p_two_sided"])

    # |A| == 2 clamping dangling tail [7, 8, 9] -> MUST also return 0.0 (cut-vertex invariance)
    res_pair = null_n5_virtual_clamping(
        w, site_indices=[7, 8, 9], ortho_indices=[0, 1], decoy_patches=[[2, 3]], beta=0.5
    )
    assert res_pair["obs_delta_f"] == pytest.approx(0.0, abs=1e-12)
    assert float(res_pair["decoy_delta_f"][0]) > 0.0
    assert res_pair["beta"] == 0.5


@pytest.mark.requires_structures
def test_regression_f14_controls_and_stats_permutation_invariance() -> None:
    """F-14 regression lock: Control 2A and spatial_block_bootstrap_ci are invariant to
    residue-order permutations."""
    s4 = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    keys = [r.key for r in s4.residues]
    gdp = extract_partner_contacts(
        STRUCT_DIR / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"]
    )
    ortho = [s4.key_to_idx[k] for k in gdp["residue_keys"] if k in s4.key_to_idx]
    allo = [
        s4.key_to_idx[f"B:{i}"]
        for i in [58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103]
        if f"B:{i}" in s4.key_to_idx
    ]
    surf = (s4.rsasa_array >= 0.05) | (
        s4.ca_neighbors_10a_array <= np.percentile(s4.ca_neighbors_10a_array, 90.0)
    )

    rng = np.random.default_rng(123)
    scores = rng.normal(0.0, 1.0, size=n)
    scores[allo] += 1.5
    labels = np.zeros(n, dtype=int)
    labels[allo] = 1

    base_c2a = negative_control_2a_matched_surface_patches(
        scores,
        s4.ca_coords,
        s4.ca_neighbors_10a_array,
        ortho,
        allo,
        surface_mask=surf,
        ca_dmat=s4.ca_dmat,
        heavy_atoms_by_idx=s4.heavy_atoms_by_idx,
        residue_keys=keys,
        n_draws=1000,
        seed=42,
    )
    base_bank_keys = [sorted(keys[i] for i in p) for p in base_c2a["bank_patches"]]

    def _auroc(s: np.ndarray, y: np.ndarray) -> float:
        pos = s[y == 1]
        neg = s[y == 0]
        return float(stats.mannwhitneyu(pos, neg).statistic / (pos.size * neg.size))

    base_sbb = spatial_block_bootstrap_ci(
        scores, labels, s4.ca_coords, metric_fn=_auroc, block_radius=8.0, n_resamples=300, seed=42
    )

    for seed in (7, 19, 31):
        perm = np.random.default_rng(seed).permutation(n)
        inv_perm = np.empty(n, dtype=int)
        inv_perm[perm] = np.arange(n)

        p_keys = [keys[i] for i in perm]
        p_ortho = [int(inv_perm[i]) for i in ortho]
        p_allo = [int(inv_perm[i]) for i in allo]
        p_heavy = [s4.heavy_atoms_by_idx[i] for i in perm]

        perm_c2a = negative_control_2a_matched_surface_patches(
            scores[perm],
            s4.ca_coords[perm],
            s4.ca_neighbors_10a_array[perm],
            p_ortho,
            p_allo,
            surface_mask=surf[perm],
            ca_dmat=s4.ca_dmat[np.ix_(perm, perm)],
            heavy_atoms_by_idx=p_heavy,
            residue_keys=p_keys,
            n_draws=1000,
            seed=42,
        )
        perm_bank_keys = [sorted(p_keys[i] for i in p) for p in perm_c2a["bank_patches"]]
        assert perm_bank_keys == base_bank_keys
        assert perm_c2a["z_score"] == pytest.approx(base_c2a["z_score"], abs=1e-12)
        assert perm_c2a["p_empirical"] == pytest.approx(base_c2a["p_empirical"], abs=1e-12)
        assert perm_c2a["mwu_p_greater"] == pytest.approx(base_c2a["mwu_p_greater"], abs=1e-12)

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


def test_regression_f16_obrien_fleming_docstring_accuracy() -> None:
    """F-16 regression lock: obrien_fleming_boundaries docstring cites exact 0.005166 / 0.047993."""
    doc = obrien_fleming_boundaries.__doc__ or ""
    assert "0.005166" in doc
    assert "0.047993" in doc
    assert "0.00545" not in doc
    assert "0.04941" not in doc


# ---------------------------------------------------------------------------
# Protocol v3.4 Scientific-Neutral Evaluation Harness & Control 2A Unit Tests
# ---------------------------------------------------------------------------


def test_blocking_stratum_guard_and_ipw() -> None:
    """Protocol v3.4: blocking stratum guard rejects opposite-sign cancellation even with strong pooled delta."""
    strata = ["preformed"] * 14 + ["cryptic"] * 6
    b = np.full(20, 0.30, dtype=float)
    # Pooled mean diff = (14 * 0.12 - 6 * 0.04) / 20 = +0.072 >= 0.03, r_rb > 0.45
    a_cancel = b.copy()
    a_cancel[:14] += 0.12
    a_cancel[14:] -= 0.04

    res_blocked = evaluate_strict_and_gate(
        a_cancel, b, strata=strata, n_resamples=1000, seed=42
    )
    assert res_blocked["criteria"]["pass_practical_delta"] is True
    assert res_blocked["opposite_sign_cancellation"] is True
    assert res_blocked["pass_no_stratum_cancellation"] is False
    assert res_blocked["pass_stratum_non_regression"] is False
    assert res_blocked["ipw_mean_diff"] == pytest.approx(0.5 * (0.12 - 0.04), abs=1e-12)
    assert res_blocked["ipw_bca_ci"] is not None
    assert res_blocked["passed"] is False

    # Opt-out enforce_stratum_guard=False restores non-blocking behavior
    res_unblocked = evaluate_strict_and_gate(
        a_cancel,
        b,
        strata=strata,
        n_resamples=1000,
        seed=42,
        enforce_stratum_guard=False,
    )
    assert res_unblocked["criteria"]["pass_p_holm"] is True
    assert res_unblocked["criteria"]["pass_r_rb"] is True
    assert res_unblocked["criteria"]["pass_bca_lcl"] is True
    assert res_unblocked["passed"] is True

    # Both strata positive -> PASS
    a_both = b + 0.08
    res_pass = evaluate_strict_and_gate(a_both, b, strata=strata, n_resamples=1000, seed=42)
    assert res_pass["passed"] is True
    assert res_pass["pass_no_stratum_cancellation"] is True
    assert res_pass["pass_ipw_positive"] is True
    assert res_pass["pass_stratum_non_regression"] is True
    assert res_pass["ipw_mean_diff"] == pytest.approx(0.08, abs=1e-12)


def test_prevalence_covariate_ols_and_neutral_superiority_gate() -> None:
    """Protocol v3.4: OLS covariate check & neutral superiority gate handle signal, null, and collinear edge cases."""
    rng = np.random.default_rng(123)
    n = 20
    pi_vals = rng.uniform(0.02, 0.15, size=n)
    n_dist_vals = rng.uniform(100.0, 600.0, size=n)
    strata = ["preformed"] * 12 + ["cryptic"] * 8

    # True positive offset independent of prevalence
    diffs_pos = 0.08 + 0.01 * (np.log(pi_vals) - np.mean(np.log(pi_vals))) + rng.normal(0.0, 0.015, size=n)
    ols_pos = prevalence_covariate_ols_check(diffs_pos, pi_vals, n_dist_vals)
    assert ols_pos["prevalence_neutral_pass"] is True
    assert ols_pos["intercept"] > 0.05
    assert ols_pos["intercept_ci_low"] > 0.0
    assert all(math.isfinite(float(v)) for v in ols_pos.values() if isinstance(v, (int, float)))

    # Pure noise around zero -> FAIL
    diffs_zero = rng.normal(0.0, 0.02, size=n)
    ols_zero = prevalence_covariate_ols_check(diffs_zero, pi_vals, n_dist_vals)
    assert ols_zero["prevalence_neutral_pass"] is False

    # Collinear / constant covariates & tiny n -> zero NaN/Inf
    ols_const = prevalence_covariate_ols_check(
        np.full(10, 0.05), np.full(10, 0.05), np.full(10, 200.0)
    )
    assert ols_const["prevalence_neutral_pass"] is True
    assert all(math.isfinite(float(v)) for v in ols_const.values() if isinstance(v, (int, float)))

    ols_tiny = prevalence_covariate_ols_check(
        np.array([0.05, 0.06]), np.array([0.04, 0.08]), np.array([150.0, 300.0])
    )
    assert ols_tiny["prevalence_neutral_pass"] is False
    assert all(math.isfinite(float(v)) for v in ols_tiny.values() if isinstance(v, (int, float)))

    # Combined neutral superiority gate
    pr_b = rng.uniform(0.20, 0.35, size=n)
    pr_a = pr_b + rng.uniform(0.06, 0.12, size=n)
    au_b = rng.uniform(0.60, 0.72, size=n)
    au_a = au_b + rng.uniform(0.05, 0.09, size=n)

    ng_pass = evaluate_neutral_superiority_gate(
        pr_a, pr_b, au_a, au_b, pi_vals, n_dist_vals, strata=strata, n_resamples=1000, seed=42
    )
    assert ng_pass["passed"] is True
    assert all(ng_pass["criteria"].values())

    # Protocol v3.4 directional AUROC co-gate: non-negative small delta (+0.002) PASSES,
    # whereas genuine AUROC regression (-0.03) FAILS!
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


def test_control2a_distance_matching_shell_null_and_role_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protocol v3.4: Control 2A distance-matching fields, Distance-Shell Residue Null, and optional_diagnostic tags."""
    # Build synthetic spherical shell of 160 residues around ortho at origin (radius ~22 A)
    rng = np.random.default_rng(42)
    idx = np.arange(160, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / 160.0)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    shell_coords = 22.0 * np.column_stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    )
    ortho_coords = rng.normal(0.0, 1.5, size=(10, 3))
    coords = np.vstack([ortho_coords, shell_coords])
    n = coords.shape[0]
    burial = np.full(n, 12.0, dtype=float)
    scores = rng.normal(0.0, 1.0, size=n)
    allo = list(range(10, 20))
    ortho = list(range(10))
    scores[allo] += 3.5

    c2a = negative_control_2a_matched_surface_patches(
        scores=scores,
        ca_coords=coords,
        burial=burial,
        ortho_indices=ortho,
        allo_indices=allo,
        n_draws=500,
        seed=42,
    )
    assert c2a["distance_matched_valid"] is True
    assert abs(c2a["mean_dist_gap_A"]) <= 3.0
    assert c2a["target_dist_A"] == pytest.approx(c2a["target_dist_to_ortho_A"], abs=1e-12)
    assert c2a["dist_shell_n_residues"] >= 20
    assert c2a["dist_shell_tol_A"] == 3.0
    assert c2a["dist_shell_mwu_p_greater"] < 0.01

    # Role tags on demoted optional diagnostics
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    c2b = negative_control_2b_fpocket(scores, coords, allo, ortho, {}, pdb_path=None)
    assert c2b["protocol_role"] == "optional_diagnostic"

    n3_meta = null_n3_chemical_label_permutation(
        np.zeros((4, 4)),
        np.zeros((4, 4), dtype=bool),
        np.zeros((4, 4), dtype=bool),
        n_replicates=2,
        seed=42,
        return_metadata=True,
    )
    assert isinstance(n3_meta, dict)
    assert n3_meta["protocol_role"] == "optional_diagnostic"
    assert len(n3_meta["replicates"]) == 2
    assert null_n3_chemical_label_permutation.protocol_role == "optional_diagnostic"  # type: ignore[attr-defined]

    w_small = np.array(
        [[0.0, 1.0, 0.5, 0.0], [1.0, 0.0, 1.0, 0.5], [0.5, 1.0, 0.0, 1.0], [0.0, 0.5, 1.0, 0.0]],
        dtype=float,
    )
    n5 = null_n5_virtual_clamping(w_small, [2, 3], [0, 1], [[2]], mode="kirchhoff")
    assert n5["protocol_role"] == "optional_diagnostic"

def _make_sphere_points(n: int, radius: float = 20.0) -> np.ndarray:
    """Deterministic Fibonacci sphere points in 3D."""
    idx = np.arange(n, dtype=np.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / max(1, n - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * idx
    x = np.cos(theta) * r
    z = np.sin(theta) * r
    return np.column_stack([x, y, z]) * radius



def test_fh4_contiguous_patch_null_calibration_and_invariance() -> None:
    """F-H4: Control 2A emits permutation-invariant contiguous-patch null with calibrated FPR."""
    n = 160
    coords = _make_sphere_points(n, radius=22.0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    burial = ((dmat > 0.0) & (dmat <= 10.0)).sum(axis=1).astype(float)
    keys = [f"A:{i + 1}" for i in range(n)]
    ortho = [0, 1, 2, 3, 4]
    allo = list(np.argsort(dmat[80])[:10])  # contiguous 10-residue surface patch

    # Permutation invariance check
    rng = np.random.default_rng(7)
    scores = np.zeros(n, dtype=float)
    pocket_center = int(rng.integers(20, 140))
    scores[np.argsort(dmat[pocket_center])[:15]] = rng.uniform(1.0, 3.0, size=15)

    res1 = negative_control_2a_matched_surface_patches(
        scores, coords, burial, ortho, allo, ca_dmat=dmat, residue_keys=keys, n_draws=200, seed=42
    )
    assert "p_empirical_contiguous_patch" in res1
    assert "patch_z_score" in res1
    assert res1["n_patch_null_draws"] == 200
    assert 0.0 < res1["p_empirical_contiguous_patch"] <= 1.0

    perm = rng.permutation(n)
    inv = np.argsort(perm)
    res2 = negative_control_2a_matched_surface_patches(
        scores[perm],
        coords[perm],
        burial[perm],
        [int(inv[i]) for i in ortho],
        [int(inv[i]) for i in allo],
        ca_dmat=dmat[np.ix_(perm, perm)],
        residue_keys=[keys[int(i)] for i in perm],
        n_draws=200,
        seed=42,
    )
    assert res1["p_empirical_contiguous_patch"] == pytest.approx(
        res2["p_empirical_contiguous_patch"], abs=1e-12
    )
    assert res1["patch_z_score"] == pytest.approx(res2["patch_z_score"], abs=1e-12)

    # Calibration check under spatially localized 80%-zero random pockets:
    # Contiguous-patch null should maintain nominal ~5% FPR (<< residue-level over-rejection).
    n_trials = 60
    rejects_patch = 0
    for t in range(n_trials):
        trng = np.random.default_rng(1000 + t)
        sc = np.zeros(n, dtype=float)
        # Drop 3 random localized surface pockets (~20% of surface non-zero, 80% zeros)
        for _ in range(3):
            c = int(trng.integers(0, n))
            sc[np.argsort(dmat[c])[:10]] = trng.uniform(0.5, 2.0, size=10)
        out = negative_control_2a_matched_surface_patches(
            sc, coords, burial, ortho, allo, ca_dmat=dmat, residue_keys=keys, n_draws=200, seed=42 + t
        )
        if out["p_empirical_contiguous_patch"] < 0.05:
            rejects_patch += 1
    fpr_patch = rejects_patch / n_trials
    assert fpr_patch <= 0.12, f"Contiguous-patch null FPR too high: {fpr_patch:.3f}"


# ---------------------------------------------------------------------------
# Protocol v3.4 Regression Tests (H-03, H-16, H-19, H-20)
# ---------------------------------------------------------------------------


def test_h19_tolerance_aware_opposite_sign_cancellation_and_h16_low_df_ols() -> None:
    """H-19 & H-16: max_stratum_regression=-0.03 is reachable; OLS warns for n<15 and skips for n<10."""
    # H-19: pre=+0.20 (n=18), cry=-0.0005 (n=7) -> within -0.03 tolerance -> MUST PASS!
    strata = ["preformed"] * 18 + ["cryptic"] * 7
    b = np.full(25, 0.25, dtype=float)
    a = b.copy()
    a[:18] += 0.20
    a[18:] -= 0.0005

    res = evaluate_strict_and_gate(a, b, strata=strata, p_holm=0.001, n_resamples=1000, seed=42)
    assert res["opposite_sign_cancellation"] is False
    assert res["pass_no_stratum_cancellation"] is True
    assert res["pass_stratum_non_regression"] is True
    assert res["pass_ipw_positive"] is True
    assert res["passed"] is True

    # Genuine regression (-0.04 < -0.03) still fails both cancellation and non-regression
    a_bad = b.copy()
    a_bad[:18] += 0.20
    a_bad[18:] -= 0.04
    res_bad = evaluate_strict_and_gate(a_bad, b, strata=strata, p_holm=0.001, n_resamples=1000, seed=42)
    assert res_bad["opposite_sign_cancellation"] is True
    assert res_bad["pass_no_stratum_cancellation"] is False
    assert res_bad["pass_stratum_non_regression"] is False
    assert res_bad["passed"] is False

    # H-16: OLS warns when n < 15 and skips OLS when n < 10 (e.g., n=7 Zero-Leakage subset)
    rng = np.random.default_rng(7)
    ols_7 = prevalence_covariate_ols_check(
        np.full(7, 0.12), rng.uniform(0.03, 0.12, size=7), rng.uniform(100.0, 500.0, size=7)
    )
    assert ols_7["low_df_ols_warning"] is True
    assert ols_7["ols_skipped"] is True
    assert ols_7["prevalence_neutral_pass"] is False

    ols_12 = prevalence_covariate_ols_check(
        0.10 + rng.normal(0.0, 0.005, size=12),
        rng.uniform(0.03, 0.12, size=12),
        rng.uniform(100.0, 500.0, size=12),
    )
    assert ols_12["low_df_ols_warning"] is True
    assert ols_12["ols_skipped"] is False
    assert ols_12["prevalence_neutral_pass"] is True

    ols_20 = prevalence_covariate_ols_check(
        0.10 + rng.normal(0.0, 0.005, size=20),
        rng.uniform(0.03, 0.12, size=20),
        rng.uniform(100.0, 500.0, size=20),
    )
    assert ols_20["low_df_ols_warning"] is False
    assert ols_20["ols_skipped"] is False


def test_h20_control2a_min_ortho_distance_and_multisite_bfs_patches() -> None:
    """H-20: Control 2A uses min-distance to orthosteric residues (no oligomer-centroid collapse) and per-site BFS patches."""
    import inspect

    # H-03: verify fpocket control default timeout is 300s (raised from 60s)
    assert inspect.signature(negative_control_2b_fpocket).parameters["timeout_sec"].default == 300.0

    # Symmetric homodimer: subunit A centered at x=-20, subunit B centered at x=+20.
    # Ortho sites at (-20, 0, 0) and (+20, 0, 0) -> pooled centroid collapses to (0, 0, 0)!
    # Allo sites at (-38, 0, 0) (18 A from ortho A, 38 A from pooled centroid!) and (+38, 0, 0).
    rng = np.random.default_rng(42)
    coords_list: list[np.ndarray] = []
    # 5 ortho A + 5 ortho B
    for i in range(5):
        coords_list.append(np.array([-20.0 + 0.5 * i, 0.0, 0.0]))
    for i in range(5):
        coords_list.append(np.array([20.0 + 0.5 * i, 0.0, 0.0]))
    # 6 allo A + 6 allo B (2 distinct sites of size 6)
    for i in range(6):
        coords_list.append(np.array([-38.0 + 0.5 * i, 0.0, 0.0]))
    for i in range(6):
        coords_list.append(np.array([38.0 + 0.5 * i, 0.0, 0.0]))
    # 80 surface background residues around both subunits at ~18 A from their local ortho site
    for side in (-1.0, 1.0):
        angles = np.linspace(0.2, 2.0 * math.pi - 0.2, 40)
        for th in angles:
            coords_list.append(
                np.array([side * 20.0 + 18.0 * math.cos(th), 18.0 * math.sin(th), rng.normal(0.0, 0.5)])
            )
    coords = np.vstack(coords_list)
    n = coords.shape[0]
    ortho = list(range(10))
    allo_site_a = list(range(10, 16))
    allo_site_b = list(range(16, 22))
    allo = allo_site_a + allo_site_b
    burial = np.full(n, 10.0, dtype=float)
    scores = rng.normal(0.0, 1.0, size=n)
    scores[allo] += 3.0

    c2a = negative_control_2a_matched_surface_patches(
        scores=scores,
        ca_coords=coords,
        burial=burial,
        ortho_indices=ortho,
        allo_indices=allo,
        allo_sites_indices=[allo_site_a, allo_site_b],
        n_draws=200,
        seed=42,
    )
    # True nearest-ortho distance is ~16-18 A (NOT ~37 A from collapsed oligomer center!)
    assert 14.0 <= c2a["target_dist_to_ortho_A"] <= 20.0
    # Per-site BFS patch size is 6 (NOT fused 12!)
    assert c2a["patch_size"] == 6
    assert c2a["site_sizes"] == [6, 6]
    assert c2a["patch_null_strategy"] == "single_patch_symmetry_preserving"
    assert c2a["p_empirical_contiguous_patch"] < 0.05


def test_v050_one_sided_superiority_holm_and_nonparametric_prevalence_check() -> None:
    """Protocol v3.4 (Blind Spot #1, Double-Holm fix, reverse-incentive OLS fix, unified 4000 resamples)."""
    import inspect

    from evalpipe.compare import _apply_holm_with_family_size, compare_runs
    from evalpipe.stats import (
        bca_bootstrap_ci,
        prevalence_neutrality_nonparametric_check,
    )

    # Unified n_resamples=4000 across stats.py and compare.py
    assert inspect.signature(bca_bootstrap_ci).parameters["n_resamples"].default == 4000
    assert inspect.signature(evaluate_neutral_superiority_gate).parameters["n_resamples"].default == 4000
    assert inspect.signature(compare_runs).parameters["n_resamples"].default == 4000

    # Blind Spot #1: 9 severely inferior solvers (delta < 0, p_two_sided ~ 1e-4) MUST NOT
    # consume top step-down Holm multipliers and reduce penalty on 1 positive candidate!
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
        assert w_inf["p_one_sided_greater"] == 1.0  # clamped!
        p_one_sided_all.append(w_inf["p_one_sided_greater"])
    p_one_sided_all.append(w_pos["p_one_sided_greater"])

    adj = _apply_holm_with_family_size(p_one_sided_all)
    # Positive candidate MUST receive full 10x multiplier, NOT 1x!
    assert adj[-1] == pytest.approx(min(1.0, w_pos["p_one_sided_greater"] * 10.0), abs=1e-12)

    # Reverse-incentive centered-OLS fix: right-skewed, unconfounded positive diffs (R^2 ~ 0.01)
    # fail parametric centered-OLS Student-t CI, yet cleanly PASS nonparametric prevalence check!
    n = 25
    pi_vals = np.linspace(0.01, 0.12, n)
    n_dist_vals = np.linspace(150.0, 900.0, n)
    skewed_diffs = np.array(
        [0.003] * 18 + [0.01, 0.015, 0.02, 0.03, 0.12, 0.28, 0.55],
        dtype=np.float64,
    )
    # Interleave so high values aren't monotonic with pi (low R^2)
    perm_idx = np.array([0, 24, 1, 2, 23, 3, 4, 22, 5, 6, 7, 8, 21, 9, 10, 11, 20, 12, 13, 19, 14, 15, 18, 16, 17])
    skewed_diffs = skewed_diffs[perm_idx]
    ols_old = prevalence_covariate_ols_check(skewed_diffs, pi_vals, n_dist_vals)
    nonparam = prevalence_neutrality_nonparametric_check(
        skewed_diffs, pi_vals, n_dist_vals, n_resamples=2000, seed=42
    )
    assert ols_old["prevalence_neutral_pass"] is False  # parametric Student-t fails skewed unconfounded!
    assert nonparam["prevalence_neutral_pass"] is True  # nonparametric BCa + low-prev split passes!
    assert nonparam["low_prevalence_mean_diff"] > 0.0
    assert -1.0 <= nonparam["spearman_rho_log_pi"] <= 1.0
    assert 0.0 <= nonparam["spearman_p_log_pi"] <= 1.0
    assert -1.0 <= nonparam["spearman_rho_log_n_dist"] <= 1.0
    assert 0.0 <= nonparam["spearman_p_log_n_dist"] <= 1.0

    # Genuine prevalence gaming (wins on easy high-pi half, regresses -0.05 on hard low-pi half) -> FAILS!
    gamed_diffs = np.where(pi_vals <= np.median(pi_vals), -0.05, 0.30)
    nonparam_gamed = prevalence_neutrality_nonparametric_check(
        gamed_diffs, pi_vals, n_dist_vals, n_resamples=1000, seed=42
    )
    assert nonparam_gamed["low_prevalence_mean_diff"] == pytest.approx(-0.05)
    assert nonparam_gamed["pass_low_prevalence_non_regression"] is False
    assert nonparam_gamed["prevalence_neutral_pass"] is False


def test_v050_control2a_symmetry_preserving_1patch_variance_and_secondary_exclusion() -> None:
    """Protocol v3.4 (Blind Spot #4 + secondary_mask): 1-patch Control 2A prevents sqrt(K) SD collapse."""
    rng = np.random.default_rng(7)
    # Build 4 identical subunits (K=4 symmetric homotetramer) with spatially smooth scores
    coords_list: list[np.ndarray] = []
    scores_list: list[float] = []
    ortho_idx: list[int] = []
    allo_sites: list[list[int]] = []
    sec_idx: list[int] = []
    # Base subunit has 40 residues: 4 ortho, 5 allo, 5 secondary, 26 background
    base_pts = np.zeros((40, 3), dtype=np.float64)
    for i in range(4):
        base_pts[i] = np.array([0.0 + i * 1.0, 0.0, 0.0])
    for i in range(5):
        base_pts[4 + i] = np.array([18.0 + i * 1.0, 0.0, 0.0])
    for i in range(5):
        base_pts[9 + i] = np.array([0.0, 18.0 + i * 1.0, 0.0])
    angles = np.linspace(0.3, 2.0 * math.pi - 0.3, 26)
    for j, th in enumerate(angles):
        base_pts[14 + j] = np.array([18.0 * math.cos(th), 18.0 * math.sin(th), rng.normal(0, 0.4)])
    base_scores = rng.normal(0.0, 1.0, size=40)
    base_scores[9:14] = 50.0  # huge decoy score strictly on known secondary site

    offsets = [
        np.array([-60.0, -60.0, 0.0]),
        np.array([60.0, -60.0, 0.0]),
        np.array([-60.0, 60.0, 0.0]),
        np.array([60.0, 60.0, 0.0]),
    ]
    for off in offsets:
        start = len(scores_list)
        coords_list.append(base_pts + off[None, :])
        scores_list.extend(base_scores.tolist())
        ortho_idx.extend(range(start, start + 4))
        allo_sites.append(list(range(start + 4, start + 9)))
        sec_idx.extend(range(start + 9, start + 14))

    coords = np.vstack(coords_list)
    scores = np.asarray(scores_list, dtype=np.float64)
    burial = np.full(coords.shape[0], 10.0, dtype=np.float64)
    allo_all = [i for s in allo_sites for i in s]

    c2a_k4 = negative_control_2a_matched_surface_patches(
        scores=scores,
        ca_coords=coords,
        burial=burial,
        ortho_indices=ortho_idx,
        allo_indices=allo_all,
        allo_sites_indices=allo_sites,
        exclude_indices=sec_idx,
        n_draws=400,
        n_patch_draws=400,
        seed=42,
    )
    c2a_k1 = negative_control_2a_matched_surface_patches(
        scores=scores,
        ca_coords=coords,
        burial=burial,
        ortho_indices=ortho_idx,
        allo_indices=allo_sites[0],
        allo_sites_indices=[allo_sites[0]],
        exclude_indices=sec_idx,
        n_draws=400,
        n_patch_draws=400,
        seed=42,
    )
    # 1-patch symmetry-preserving null: K=4 patch_null_sd must match K=1 (NOT shrink by 2x = sqrt(4)!)
    ratio = c2a_k4["patch_null_sd"] / max(c2a_k1["patch_null_sd"], 1e-12)
    assert 0.80 <= ratio <= 1.25
    assert c2a_k4["patch_null_strategy"] == "single_patch_symmetry_preserving"
    assert c2a_k4["n_allosteric_sites"] == 4
    assert c2a_k4["n_secondary_excluded"] == len(sec_idx)
    # Secondary site (score=50.0) must NEVER leak into the 20-patch bank or permutation null!
    bank_union = {i for p in c2a_k4["bank_patches"] for i in p}
    assert bank_union.isdisjoint(set(sec_idx))
    assert c2a_k4["patch_null_mean"] < 5.0

