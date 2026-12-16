"""Unit and real-structure integration tests for evalpipe.controls and null models N1-N5."""

from __future__ import annotations

import inspect
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import linalg

from evalpipe.controls import (
    build_surface_adjacency,
    grow_bfs_patch_deterministic,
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


def test_public_surface_adjacency_and_bfs_patch_helpers() -> None:
    coords = np.array([[i * 4.0, 0.0, 0.0] for i in range(6)], dtype=np.float64)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    adj, sub_dmat = build_surface_adjacency(np.arange(6), dmat, contact_cutoff_A=8.0)
    assert len(adj) == 6
    assert sub_dmat.shape == (6, 6)
    patch = grow_bfs_patch_deterministic(0, 4, adj, sub_dmat)
    assert patch == [0, 1, 2, 3]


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
    assert inspect.signature(negative_control_2b_fpocket).parameters["timeout_sec"].default == 300.0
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
    assert res["protocol_role"] == "optional_diagnostic"


def test_null_n1_maslov_sneppen_exact_degree_and_backbone() -> None:
    rng = np.random.default_rng(42)
    n = 40
    backbone = np.zeros((n, n), dtype=bool)
    w = np.zeros((n, n), dtype=float)
    for i in range(n - 1):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        w[i, i + 1] = w[i + 1, i] = 10.0

    pairs = [(i, j) for i in range(n) for j in range(i + 2, n)]
    for idx in rng.choice(len(pairs), size=120, replace=False):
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
        np.testing.assert_array_equal(np.sum(mat > 0.0, axis=1), orig_deg)
        np.testing.assert_array_equal(mat[backbone], w[backbone])
        np.testing.assert_allclose(np.sort(mat[np.triu_indices(n, k=1)]), orig_weights)
        if not np.allclose(mat, w):
            n_changed += 1
    assert n_changed == 10


def test_maslov_sneppen_barbell_connectivity() -> None:
    """2-chain barbell graph remains strictly connected across all N1 replicates."""
    n = 20
    backbone = np.zeros((n, n), dtype=bool)
    w = np.zeros((n, n), dtype=float)
    for i in range(9):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        w[i, i + 1] = w[i + 1, i] = 10.0
    for i in range(10, 19):
        backbone[i, i + 1] = backbone[i + 1, i] = True
        w[i, i + 1] = w[i + 1, i] = 10.0
    for i in range(7):
        w[i, i + 3] = w[i + 3, i] = 2.0
    for i in range(10, 17):
        w[i, i + 3] = w[i + 3, i] = 2.0
    w[4, 14] = w[14, 4] = 1.5
    w[5, 15] = w[15, 5] = 1.5

    orig_deg = np.sum(w > 0.0, axis=1)
    reps = null_n1_maslov_sneppen(w, backbone, n_replicates=20, swaps_per_edge=5, seed=42)
    assert len(reps) == 20

    for rep in reps:
        np.testing.assert_array_equal(np.sum(rep > 0.0, axis=1), orig_deg)
        np.testing.assert_array_equal(rep[backbone], w[backbone])
        visited = {0}
        queue = [0]
        while queue:
            u = queue.pop(0)
            for v in np.where(rep[u] > 0.0)[0]:
                vi = int(v)
                if vi not in visited:
                    visited.add(vi)
                    queue.append(vi)
        assert len(visited) == n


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

    reps = null_n2_distance_shell_shuffle(w, dmat, backbone, shell_width=1.0, n_replicates=10, seed=42)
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
            np.testing.assert_allclose(np.sort(mat[nb_i[sel], nb_j[sel]]), np.sort(w[nb_i[sel], nb_j[sel]]))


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

    meta = null_n3_chemical_label_permutation(
        eps, noncov, backbone, n_replicates=2, seed=42, return_metadata=True
    )
    assert isinstance(meta, dict)
    assert meta["protocol_role"] == "optional_diagnostic"
    assert len(meta["replicates"]) == 2


def test_null_n5_virtual_clamping_causal_two_module_graph_and_woodbury_exactness() -> None:
    """Strongly coupled site beats weakly coupled decoys and Woodbury matches brute-force to < 1e-10."""
    n = 30
    w = np.zeros((n, n), dtype=float)
    for i in range(15):
        for j in range(i + 1, 15):
            if abs(i - j) <= 3:
                w[i, j] = w[j, i] = 3.0
    for a in range(4):
        w[a, 10 + a] = w[10 + a, a] = 2.5
    for i in range(15, 30):
        for j in range(i + 1, 30):
            if abs(i - j) <= 3:
                w[i, j] = w[j, i] = 3.0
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
    assert isinstance(res["decoy_delta_f"], list)
    assert all(math.isfinite(v) for v in res["decoy_delta_f"])
    assert res["protocol_role"] == "optional_diagnostic"
    # Verify full JSON serializability (no numpy arrays leaked)
    json.dumps(res)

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
    brute_df = 0.5 * float(np.sum(np.log(e0[e0 > 1e-10] / ep[ep > 1e-10])))
    assert res["obs_delta_f"] == pytest.approx(brute_df, abs=1e-10)


def test_null_n5_singleton_gauge_invariance_and_exponential_stiffness() -> None:
    """Singleton |A|==1 is gauge-invariant (0.0 on dangling tails) and beta-scaled stiffness is exact."""
    n = 10
    w = np.zeros((n, n), dtype=float)
    for i in range(6):
        j = (i + 1) % 6
        w[i, j] = w[j, i] = 2.0
    w[5, 6] = w[6, 5] = 1.0
    for i in range(6, 9):
        w[i, i + 1] = w[i + 1, i] = 1.0

    res_single = null_n5_virtual_clamping(
        w, site_indices=[7, 8, 9], ortho_indices=[0], decoy_patches=[[2, 3]], beta=1.0
    )
    assert res_single["obs_delta_f"] == 0.0
    assert float(res_single["decoy_delta_f"][0]) == 0.0
    assert math.isfinite(res_single["mwu_p_greater"])
    assert math.isfinite(res_single["mwu_p_two_sided"])

    res_pair = null_n5_virtual_clamping(
        w, site_indices=[7, 8, 9], ortho_indices=[0, 1], decoy_patches=[[2, 3]], beta=0.5
    )
    assert res_pair["obs_delta_f"] == pytest.approx(0.0, abs=1e-12)
    assert float(res_pair["decoy_delta_f"][0]) > 0.0
    assert res_pair["beta"] == 0.5


def test_control2a_distance_matching_shell_null_and_canonical_keys() -> None:
    """Control 2A emits distance-matched shell null and clean canonical keys (no deprecated duplicates)."""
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
    assert "target_dist_to_ortho_A" in c2a
    assert "target_dist_A" not in c2a
    assert "mwu_patch_p_greater" not in c2a
    assert "mwu_patch_p_two_sided" not in c2a
    assert c2a["mwu_uncalibrated_diagnostic"] is True
    assert c2a["p_primary"] == pytest.approx(c2a["p_empirical_contiguous_patch"], abs=1e-12)
    assert c2a["dist_shell_n_residues"] >= 20
    assert c2a["dist_shell_tol_A"] == 3.0
    assert c2a["dist_shell_mwu_p_greater"] < 0.01


def test_contiguous_patch_null_calibration_and_invariance(make_sphere_points: Any) -> None:
    """Control 2A emits permutation-invariant contiguous-patch null with calibrated FPR."""
    n = 160
    coords = make_sphere_points(n, radius=22.0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    burial = ((dmat > 0.0) & (dmat <= 10.0)).sum(axis=1).astype(float)
    keys = [f"A:{i + 1}" for i in range(n)]
    ortho = [0, 1, 2, 3, 4]
    allo = list(np.argsort(dmat[80])[:10])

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
    assert res1["p_empirical_contiguous_patch"] == pytest.approx(res2["p_empirical_contiguous_patch"], abs=1e-12)
    assert res1["patch_z_score"] == pytest.approx(res2["patch_z_score"], abs=1e-12)

    n_trials = 60
    rejects_patch = 0
    for t in range(n_trials):
        trng = np.random.default_rng(1000 + t)
        sc = np.zeros(n, dtype=float)
        for _ in range(3):
            c = int(trng.integers(0, n))
            sc[np.argsort(dmat[c])[:10]] = trng.uniform(0.5, 2.0, size=10)
        out = negative_control_2a_matched_surface_patches(
            sc, coords, burial, ortho, allo, ca_dmat=dmat, residue_keys=keys, n_draws=200, seed=42 + t
        )
        if out["p_empirical_contiguous_patch"] < 0.05:
            rejects_patch += 1
    assert rejects_patch / n_trials <= 0.12


def test_control2a_min_ortho_distance_and_multisite_bfs_patches() -> None:
    """Control 2A uses min-distance to orthosteric residues and per-site BFS patches on homodimers."""
    rng = np.random.default_rng(42)
    coords_list: list[np.ndarray] = []
    for i in range(5):
        coords_list.append(np.array([-20.0 + 0.5 * i, 0.0, 0.0]))
    for i in range(5):
        coords_list.append(np.array([20.0 + 0.5 * i, 0.0, 0.0]))
    for i in range(6):
        coords_list.append(np.array([-38.0 + 0.5 * i, 0.0, 0.0]))
    for i in range(6):
        coords_list.append(np.array([38.0 + 0.5 * i, 0.0, 0.0]))
    for side in (-1.0, 1.0):
        for th in np.linspace(0.2, 2.0 * math.pi - 0.2, 40):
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
    assert 14.0 <= c2a["target_dist_to_ortho_A"] <= 20.0
    assert c2a["patch_size"] == 6
    assert c2a["site_sizes"] == [6, 6]
    assert c2a["patch_null_strategy"] == "single_patch_symmetry_preserving"
    assert c2a["p_empirical_contiguous_patch"] < 0.05


def test_control2a_symmetry_preserving_1patch_variance_and_secondary_exclusion() -> None:
    """1-patch symmetry-preserving Control 2A avoids sqrt(K) SD collapse and excludes secondary sites."""
    rng = np.random.default_rng(7)
    coords_list: list[np.ndarray] = []
    scores_list: list[float] = []
    ortho_idx: list[int] = []
    allo_sites: list[list[int]] = []
    sec_idx: list[int] = []
    base_pts = np.zeros((40, 3), dtype=np.float64)
    for i in range(4):
        base_pts[i] = np.array([float(i), 0.0, 0.0])
    for i in range(5):
        base_pts[4 + i] = np.array([18.0 + float(i), 0.0, 0.0])
    for i in range(5):
        base_pts[9 + i] = np.array([0.0, 18.0 + float(i), 0.0])
    for j, th in enumerate(np.linspace(0.3, 2.0 * math.pi - 0.3, 26)):
        base_pts[14 + j] = np.array([18.0 * math.cos(th), 18.0 * math.sin(th), rng.normal(0, 0.4)])
    base_scores = rng.normal(0.0, 1.0, size=40)
    base_scores[9:14] = 50.0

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
    ratio = c2a_k4["patch_null_sd"] / max(c2a_k1["patch_null_sd"], 1e-12)
    assert 0.80 <= ratio <= 1.25
    assert c2a_k4["patch_null_strategy"] == "single_patch_symmetry_preserving"
    assert c2a_k4["n_allosteric_sites"] == 4
    assert c2a_k4["n_secondary_excluded"] == len(sec_idx)
    bank_union = {i for p in c2a_k4["bank_patches"] for i in p}
    assert bank_union.isdisjoint(set(sec_idx))
    assert c2a_k4["patch_null_mean"] < 5.0


@pytest.mark.requires_structures
def test_real_structures_control_2a_and_nulls(repo_paths: dict[str, Path]) -> None:
    """Integration test on real 4OBE, 1OPL, 5TBY, and coiled-coil 1NKP."""
    struct_dir = repo_paths["struct_dir"]
    s_4obe = load_and_clean_structure(struct_dir / "pdb_00004obe.cif", chains=["B"])
    gdp_contacts = extract_partner_contacts(
        struct_dir / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"]
    )
    ortho_4obe = [s_4obe.key_to_idx[k] for k in gdp_contacts["residue_keys"] if k in s_4obe.key_to_idx]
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
    assert np.isfinite(c2a_4obe["mwu_p_greater"])
    assert np.isfinite(c2a_4obe["dist_shell_mwu_p_greater"])
    assert c2a_4obe["dist_shell_n_residues"] > 0
    forbidden_4obe = set(ortho_4obe) | set(allo_4obe)
    for p in c2a_4obe["bank_patches"]:
        assert len(p) == len(allo_4obe)
        assert not (set(p) & forbidden_4obe)

    gb_4obe = build_structural_graph(s_4obe, beta=0.5)
    n1_reps = null_n1_maslov_sneppen(
        gb_4obe.weight_matrix, gb_4obe.backbone_mask, n_replicates=3, swaps_per_edge=2, seed=42
    )
    np.testing.assert_array_equal(np.sum(n1_reps[0] > 0.0, axis=1), np.sum(gb_4obe.weight_matrix > 0.0, axis=1))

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

    s_1opl = load_and_clean_structure(struct_dir / "pdb_00001opl.cif", chains=["A"])
    p16_contacts = extract_partner_contacts(struct_dir / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["P16"])
    myr_contacts = extract_partner_contacts(struct_dir / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["MYR"])
    ortho_1opl = [s_1opl.key_to_idx[k] for k in p16_contacts["residue_keys"] if k in s_1opl.key_to_idx]
    allo_1opl = [s_1opl.key_to_idx[k] for k in myr_contacts["residue_keys"] if k in s_1opl.key_to_idx]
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
    assert np.isfinite(c2a_1opl["dist_shell_mwu_p_greater"])

    s_5tby = load_and_clean_structure(struct_dir / "pdb_00005tby.cif", chains=["A"], min_seq=1, max_seq=780)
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

    s_1nkp = load_and_clean_structure(struct_dir / "pdb_00001nkp.cif", chains=["A", "B"])
    dna_contacts = extract_partner_contacts(
        struct_dir / "pdb_00001nkp.cif",
        protein_chains=["A", "B"],
        partner_chains=["F", "G", "H", "I", "J"],
    )
    ortho_1nkp = [s_1nkp.key_to_idx[k] for k in dna_contacts["residue_keys"] if k in s_1nkp.key_to_idx]
    allo_1nkp = [s_1nkp.key_to_idx[f"A:{i}"] for i in range(965, 975) if f"A:{i}" in s_1nkp.key_to_idx]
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
    assert c2a_1nkp["n_bank_patches"] >= 5
    assert np.isfinite(c2a_1nkp["z_score"])
    assert np.isfinite(c2a_1nkp["p_empirical"])
    assert np.isfinite(c2a_1nkp["mwu_p_greater"])
    assert np.isfinite(c2a_1nkp["dist_shell_mwu_p_greater"])


@pytest.mark.requires_structures
def test_control2a_pure_noise_fpr_4obe_and_1opl(repo_paths: dict[str, Path]) -> None:
    """200-trial pure i.i.d. N(0,1) noise FPR <= 0.07 on BOTH 4OBE and 1OPL."""
    struct_dir = repo_paths["struct_dir"]
    s4 = load_and_clean_structure(struct_dir / "pdb_00004obe.cif", chains=["B"])
    gdp = extract_partner_contacts(struct_dir / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"])
    ortho4 = [s4.key_to_idx[k] for k in gdp["residue_keys"] if k in s4.key_to_idx]
    allo4 = [
        s4.key_to_idx[f"B:{i}"]
        for i in [58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103]
        if f"B:{i}" in s4.key_to_idx
    ]
    surf4 = (s4.rsasa_array >= 0.05) | (
        s4.ca_neighbors_10a_array <= np.percentile(s4.ca_neighbors_10a_array, 90.0)
    )

    fpr4_emp = 0
    fpr4_mwu = 0
    last_r4: dict[str, Any] = {}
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

    assert fpr4_emp / 200.0 <= 0.07
    assert fpr4_mwu / 200.0 <= 0.07
    assert last_r4["mwu_uncalibrated_diagnostic"] is True
    assert isinstance(last_r4["relaxation_warning"], bool)
    assert last_r4["relaxation_warning"] is (
        last_r4["tolerance_level_used"]
        not in {"exact", "dist_strict_burial_rel", "dist_strict_overlap_rel"}
    )

    s1 = load_and_clean_structure(struct_dir / "pdb_00001opl.cif", chains=["A"])
    p16 = extract_partner_contacts(struct_dir / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["P16"])
    myr = extract_partner_contacts(struct_dir / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["MYR"])
    ortho1 = [s1.key_to_idx[k] for k in p16["residue_keys"] if k in s1.key_to_idx]
    allo1 = [s1.key_to_idx[k] for k in myr["residue_keys"] if k in s1.key_to_idx]
    surf1 = (s1.rsasa_array >= 0.05) | (
        s1.ca_neighbors_10a_array <= np.percentile(s1.ca_neighbors_10a_array, 90.0)
    )

    fpr1_emp = 0
    last_r1: dict[str, Any] = {}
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

    assert fpr1_emp / 200.0 <= 0.07
    assert isinstance(last_r1["relaxation_warning"], bool)


@pytest.mark.requires_structures
def test_constant_and_zero_scores_emit_zero_nan(repo_paths: dict[str, Path]) -> None:
    """All-zero and constant score vectors emit 0 NaN in Control 1 and Control 2A."""
    struct_dir = repo_paths["struct_dir"]
    s4 = load_and_clean_structure(struct_dir / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    gdp = extract_partner_contacts(struct_dir / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"])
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
            assert math.isfinite(c1[k_field])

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
        for k_field in ("mwu_p_greater", "mwu_p_two_sided", "p_empirical", "p_primary", "z_score"):
            assert math.isfinite(c2a[k_field])


@pytest.mark.requires_structures
def test_control2a_permutation_invariance(repo_paths: dict[str, Path]) -> None:
    """Control 2A is strictly invariant to residue-order permutations."""
    struct_dir = repo_paths["struct_dir"]
    s4 = load_and_clean_structure(struct_dir / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    keys = [r.key for r in s4.residues]
    gdp = extract_partner_contacts(struct_dir / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"])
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

    for seed in (7, 19, 31):
        perm = np.random.default_rng(seed).permutation(n)
        inv_perm = np.empty(n, dtype=int)
        inv_perm[perm] = np.arange(n)

        perm_c2a = negative_control_2a_matched_surface_patches(
            scores[perm],
            s4.ca_coords[perm],
            s4.ca_neighbors_10a_array[perm],
            [int(inv_perm[i]) for i in ortho],
            [int(inv_perm[i]) for i in allo],
            surface_mask=surf[perm],
            ca_dmat=s4.ca_dmat[np.ix_(perm, perm)],
            heavy_atoms_by_idx=[s4.heavy_atoms_by_idx[i] for i in perm],
            residue_keys=[keys[i] for i in perm],
            n_draws=1000,
            seed=42,
        )
        perm_bank_keys = [sorted(keys[perm[i]] for i in p) for p in perm_c2a["bank_patches"]]
        assert perm_bank_keys == base_bank_keys
        assert perm_c2a["z_score"] == pytest.approx(base_c2a["z_score"], abs=1e-12)
        assert perm_c2a["p_empirical"] == pytest.approx(base_c2a["p_empirical"], abs=1e-12)
        assert perm_c2a["mwu_p_greater"] == pytest.approx(base_c2a["mwu_p_greater"], abs=1e-12)
