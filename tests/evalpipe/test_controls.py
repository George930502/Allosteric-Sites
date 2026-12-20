"""Unit and real-structure integration tests for evalpipe.controls and null models N1-N5."""

from __future__ import annotations

import inspect
import json
import math
import shutil
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy import linalg
from scipy import stats as sp_stats

from evalpipe.controls import (
    _parse_fpocket_pocket_pdb,
    _safe_null_mean_sd_z,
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
from evalpipe.stats import cliffs_delta


def _make_fake_fpocket_runner(
    out_stem: str,
    *,
    coords: np.ndarray | None = None,
    pocket_groups: tuple[list[int], ...] | list[list[int]] = (),
    raw_pocket_texts: dict[str, str] | None = None,
) -> Any:
    """Build a mock subprocess.run handler emitting synthetic fpocket pocket PDB files."""

    def _fake_fpocket(_cmd: list[str], cwd: str, **_kwargs: Any) -> SimpleNamespace:
        pdir = Path(cwd) / f"{out_stem}_out" / "pockets"
        pdir.mkdir(parents=True, exist_ok=True)
        if raw_pocket_texts is not None:
            for fname, text in raw_pocket_texts.items():
                (pdir / fname).write_text(text, encoding="utf-8")
        else:
            assert coords is not None
            for p_i, idxs in enumerate(pocket_groups, start=1):
                lines = [
                    f"ATOM  {a_i:5d}  CA  ALA A{r_idx + 1:4d}    "
                    f"{coords[r_idx, 0]:8.3f}{coords[r_idx, 1]:8.3f}{coords[r_idx, 2]:8.3f}  1.00 20.00           C\n"
                    for a_i, r_idx in enumerate(idxs, start=1)
                ]
                (pdir / f"pocket{p_i}_atm.pdb").write_text("".join(lines), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return _fake_fpocket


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

    meta = null_n3_chemical_label_permutation(eps, noncov, backbone, n_replicates=2, seed=42, return_metadata=True)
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
    shell_coords = 22.0 * np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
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
            coords_list.append(np.array([side * 20.0 + 18.0 * math.cos(th), 18.0 * math.sin(th), rng.normal(0.0, 0.5)]))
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
    """100-trial pure i.i.d. N(0,1) noise FPR <= 0.07 on BOTH 4OBE and 1OPL."""
    struct_dir = repo_paths["struct_dir"]
    s4 = load_and_clean_structure(struct_dir / "pdb_00004obe.cif", chains=["B"])
    gdp = extract_partner_contacts(struct_dir / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"])
    ortho4 = [s4.key_to_idx[k] for k in gdp["residue_keys"] if k in s4.key_to_idx]
    allo4 = [
        s4.key_to_idx[f"B:{i}"]
        for i in [58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103]
        if f"B:{i}" in s4.key_to_idx
    ]
    surf4 = (s4.rsasa_array >= 0.05) | (s4.ca_neighbors_10a_array <= np.percentile(s4.ca_neighbors_10a_array, 90.0))

    n_trials = 100
    fpr4_emp = 0
    fpr4_mwu = 0
    last_r4: dict[str, Any] = {}
    for t in range(n_trials):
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
            n_draws=500,
            seed=42,
        )
        if last_r4["p_empirical"] < 0.05:
            fpr4_emp += 1
        if last_r4["mwu_p_greater"] < 0.05:
            fpr4_mwu += 1

    assert fpr4_emp / float(n_trials) <= 0.07
    assert fpr4_mwu / float(n_trials) <= 0.07
    assert last_r4["mwu_uncalibrated_diagnostic"] is True
    assert isinstance(last_r4["relaxation_warning"], bool)
    assert last_r4["relaxation_warning"] is (
        last_r4["tolerance_level_used"] not in {"exact", "dist_strict_burial_rel", "dist_strict_overlap_rel"}
    )

    s1 = load_and_clean_structure(struct_dir / "pdb_00001opl.cif", chains=["A"])
    p16 = extract_partner_contacts(struct_dir / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["P16"])
    myr = extract_partner_contacts(struct_dir / "pdb_00001opl.cif", protein_chains=["A"], ligand_comps=["MYR"])
    ortho1 = [s1.key_to_idx[k] for k in p16["residue_keys"] if k in s1.key_to_idx]
    allo1 = [s1.key_to_idx[k] for k in myr["residue_keys"] if k in s1.key_to_idx]
    surf1 = (s1.rsasa_array >= 0.05) | (s1.ca_neighbors_10a_array <= np.percentile(s1.ca_neighbors_10a_array, 90.0))

    fpr1_emp = 0
    last_r1: dict[str, Any] = {}
    for t in range(n_trials):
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
            n_draws=500,
            seed=42,
        )
        if last_r1["p_empirical"] < 0.05:
            fpr1_emp += 1

    assert fpr1_emp / float(n_trials) <= 0.07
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
    surf = (s4.rsasa_array >= 0.05) | (s4.ca_neighbors_10a_array <= np.percentile(s4.ca_neighbors_10a_array, 90.0))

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
    surf = (s4.rsasa_array >= 0.05) | (s4.ca_neighbors_10a_array <= np.percentile(s4.ca_neighbors_10a_array, 90.0))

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


def test_controls_reject_nonpositive_n_draws() -> None:
    """negative_control_1 and negative_control_2a reject n_draws <= 0 or bool."""
    for bad_draws in (0, -5, False):
        with pytest.raises(ValueError, match="n_draws"):
            negative_control_1_random_background(
                [0.1, 0.2, 0.3, 0.9, 0.8],
                [3, 4],
                [0],
                n_draws=bad_draws,  # type: ignore[arg-type]
            )
    coords = np.column_stack([np.arange(10) * 3.8, np.zeros(10), np.zeros(10)])
    with pytest.raises(ValueError, match="n_draws"):
        negative_control_2a_matched_surface_patches(
            np.linspace(0.0, 1.0, 10),
            coords,
            np.full(10, 2.0),
            [0],
            [8, 9],
            n_draws=0,
        )


def test_controls_scale_invariance_1e13_1e200_and_np_bool_n_draws() -> None:
    """1e-13 & 1e200 z_score/patch_z_score scale invariance and np.bool_ n_draws rejection."""
    rng = np.random.default_rng(7)
    n = 30
    ca = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        ca[i] = [3.2 * math.cos(1.1 * i), 3.2 * math.sin(1.1 * i), 0.9 * i]
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    neigh = ((dmat > 0.0) & (dmat <= 10.0)).sum(axis=1)
    rk = [f"A:{i + 1}" for i in range(n)]
    scores = rng.normal(0.0, 1.0, size=n)
    scores[14:18] += 5.0

    # Control 1 & 2A preserve exact z-scores across 1e-13, O(1), and 1e200 (zero inf, zero collapse)
    c1_base = negative_control_1_random_background(scores, [14, 15, 16, 17], [0, 1], n_draws=300, seed=42)
    c1_tiny = negative_control_1_random_background(scores * 1e-13, [14, 15, 16, 17], [0, 1], n_draws=300, seed=42)
    c1_huge = negative_control_1_random_background(scores * 1e200, [14, 15, 16, 17], [0, 1], n_draws=300, seed=42)
    assert c1_base["z_score"] > 3.0
    assert c1_tiny["z_score"] == pytest.approx(c1_base["z_score"], rel=1e-12)
    assert c1_huge["z_score"] == pytest.approx(c1_base["z_score"], rel=1e-12)
    assert math.isfinite(c1_huge["null_sd"])
    json.dumps(c1_huge, allow_nan=False)

    c2_base = negative_control_2a_matched_surface_patches(
        scores, ca, neigh, [0, 1], [14, 15, 16, 17], residue_keys=rk, n_draws=200, seed=42
    )
    c2_tiny = negative_control_2a_matched_surface_patches(
        scores * 1e-13, ca, neigh, [0, 1], [14, 15, 16, 17], residue_keys=rk, n_draws=200, seed=42
    )
    c2_huge = negative_control_2a_matched_surface_patches(
        scores * 1e200, ca, neigh, [0, 1], [14, 15, 16, 17], residue_keys=rk, n_draws=200, seed=42
    )
    assert c2_base["patch_z_score"] > 1.5
    assert c2_tiny["z_score"] == pytest.approx(c2_base["z_score"], rel=1e-12)
    assert c2_tiny["patch_z_score"] == pytest.approx(c2_base["patch_z_score"], rel=1e-12)
    assert c2_huge["z_score"] == pytest.approx(c2_base["z_score"], rel=1e-12)
    assert c2_huge["patch_z_score"] == pytest.approx(c2_base["patch_z_score"], rel=1e-12)
    assert math.isfinite(c2_huge["null_sd"]) and math.isfinite(c2_huge["patch_null_sd"])

    # Constant scores remain z_score == 0.0 across scales (scale-relative tolerance rejects float noise)
    for scale in (1e-13, 1.0, 1e6, 1e200):
        c1_const = negative_control_1_random_background(
            np.full(n, 3.0 * scale), [14, 15, 16, 17], [0, 1], n_draws=100, seed=42
        )
        assert c1_const["z_score"] == 0.0

    # np.bool_(True) / np.bool_(False) / non-integer floats rejected for n_draws
    for bad_draws in (np.bool_(True), np.bool_(False), 10.5):
        with pytest.raises(ValueError, match="n_draws"):
            negative_control_1_random_background(
                scores,
                [14, 15, 16, 17],
                [0, 1],
                n_draws=bad_draws,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="n_draws"):
            negative_control_2a_matched_surface_patches(
                scores,
                ca,
                neigh,
                [0, 1],
                [14, 15, 16, 17],
                residue_keys=rk,
                n_draws=bad_draws,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="n_patch_draws"):
        negative_control_2a_matched_surface_patches(
            scores,
            ca,
            neigh,
            [0, 1],
            [14, 15, 16, 17],
            residue_keys=rk,
            n_draws=20,
            n_patch_draws=np.bool_(True),  # type: ignore[arg-type]
        )


def test_safe_null_mean_sd_z_extreme_15e308_finite_and_scale_invariant() -> None:
    """_safe_null_mean_sd_z never returns null_sd=inf and preserves exact z_score at +/-1.5e308."""
    m0, sd0, z0 = _safe_null_mean_sd_z(0.0, np.array([-1.5e308, 1.5e308]))
    assert math.isfinite(m0) and math.isfinite(sd0) and math.isfinite(z0)
    assert m0 == 0.0 and z0 == 0.0
    json.dumps({"m": m0, "sd": sd0, "z": z0}, allow_nan=False)

    _, sd1, z1 = _safe_null_mean_sd_z(1.5e308, np.array([-1.5e308, 1.5e308]))
    _, _, z_unit = _safe_null_mean_sd_z(1.5, np.array([-1.5, 1.5]))
    assert math.isfinite(sd1)
    assert z1 == pytest.approx(z_unit, rel=1e-12)


def test_controls_scale_safe_09e308_c1_c2a_c2b_and_null_n5(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Controls 1, 2A, 2B and Null N5 stay strictly finite & scale-invariant at 0.9e308."""
    rng = np.random.default_rng(1)
    n = 40
    t = np.linspace(0.0, 6.0 * math.pi, n)
    r_rad = 10.0 + 4.0 * np.sin(t * 0.5)
    ca = np.column_stack([r_rad * np.cos(t), r_rad * np.sin(t), np.linspace(0.0, 28.0, n)])
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    neigh = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int64)

    base = rng.uniform(0.1, 0.4, size=n)
    base[20:26] = 0.95
    big = base * 0.9e308
    signed_big = (base - 0.5) * 0.9e308

    # 1. Control 1 at 0.9e308 (positive & mixed signed)
    c1_ref = negative_control_1_random_background(base, list(range(20, 26)), [0, 1], n_draws=200, seed=42)
    for arr_test in (big, signed_big):
        c1_big = negative_control_1_random_background(arr_test, list(range(20, 26)), [0, 1], n_draws=200, seed=42)
        json.dumps(c1_big, allow_nan=False)
        assert c1_big["z_score"] == pytest.approx(c1_ref["z_score"], abs=1e-9)
        assert c1_big["p_empirical"] == pytest.approx(c1_ref["p_empirical"], abs=1e-12)
        assert math.isfinite(c1_big["obs_mean"]) and math.isfinite(c1_big["bg_mean"])

    # 2. Control 2A at 0.9e308 (plus excluded orthosteric outlier safeguard)
    c2_ref = negative_control_2a_matched_surface_patches(
        base, ca, neigh, [0, 1], list(range(20, 26)), n_draws=200, n_patch_draws=100, seed=42
    )
    c2_big = negative_control_2a_matched_surface_patches(
        big, ca, neigh, [0, 1], list(range(20, 26)), n_draws=200, n_patch_draws=100, seed=42
    )
    json.dumps(c2_big, allow_nan=False)
    assert c2_big["z_score"] == pytest.approx(c2_ref["z_score"], abs=1e-9)
    assert c2_big["patch_z_score"] == pytest.approx(c2_ref["patch_z_score"], abs=1e-9)
    assert c2_big["p_primary"] == pytest.approx(c2_ref["p_primary"], abs=1e-12)
    assert all(math.isfinite(v) for v in c2_big["bank_patch_means"])

    # 3. Control 2B (mocked fpocket emitting 3 valid decoy pockets) at 0.9e308
    dummy_pdb = tmp_path / "dummy.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")
    key_to_idx = {f"A:{i + 1}": i for i in range(n)}
    decoy_groups = [[4, 5, 6], [9, 10, 11], [32, 33, 34]]

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/fpocket")
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_fpocket_runner("dummy", coords=ca, pocket_groups=decoy_groups),
    )
    c2b_ref = negative_control_2b_fpocket(
        base, ca, list(range(20, 26)), [0, 1], key_to_idx, pdb_path=dummy_pdb, min_centroid_sep_A=5.0
    )
    c2b_big = negative_control_2b_fpocket(
        big, ca, list(range(20, 26)), [0, 1], key_to_idx, pdb_path=dummy_pdb, min_centroid_sep_A=5.0
    )
    assert c2b_ref["fpocket_insufficient"] is False and c2b_big["fpocket_insufficient"] is False
    json.dumps(c2b_big, allow_nan=False)
    assert c2b_big["z_score"] == pytest.approx(c2b_ref["z_score"], abs=1e-9)

    # 4. Null N5 virtual clamping at 0.9e308 (both Kirchhoff and elastic modes)
    w = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        w[i, (i + 1) % 8] = w[(i + 1) % 8, i] = 1.0
        w[i, (i + 2) % 8] = w[(i + 2) % 8, i] = 0.5
    n5_ref = null_n5_virtual_clamping(w, [4, 5, 6], [0, 1, 2], [[2, 3], [6, 7]], mode="kirchhoff")
    n5_big_k = null_n5_virtual_clamping(w * 0.9e308, [4, 5, 6], [0, 1, 2], [[2, 3], [6, 7]], mode="kirchhoff")
    n5_big_e = null_n5_virtual_clamping(w * 0.9e308, [4, 5, 6], [0, 1, 2], [[2, 3], [6, 7]], mode="elastic")
    json.dumps(n5_big_k, allow_nan=False)
    json.dumps(n5_big_e, allow_nan=False)
    assert n5_ref["obs_delta_f"] > 0.0
    assert n5_big_k["obs_delta_f"] == pytest.approx(n5_ref["obs_delta_f"], abs=1e-10)
    assert math.isfinite(n5_big_e["obs_delta_f"]) and n5_big_e["obs_delta_f"] > 0.0


def test_null_n5_full_scale_parity_neg_outlier_and_control2b_ortho_outlier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Null N5 full-scale parity + negative-entry isolation and Control 2B excluded-ortho outlier isolation."""
    # Null N5 Kirchhoff exact parity across 1e-200..0.9e308, elastic zero-collapse eliminated, negative entry ignored
    n_g = 12
    w_base = np.zeros((n_g, n_g), dtype=np.float64)
    for i in range(n_g - 1):
        w_base[i, i + 1] = w_base[i + 1, i] = 1.0
    for i in range(n_g - 2):
        w_base[i, i + 2] = w_base[i + 2, i] = 0.5
    w_base[0, 5] = w_base[5, 0] = 0.8
    w_base[2, 9] = w_base[9, 2] = 0.7

    decoys = [[3, 4, 5], [4, 5, 6], [9, 10, 11]]
    ref_k = null_n5_virtual_clamping(w_base, [7, 8, 9], [0, 1, 2], decoys, mode="kirchhoff")
    assert ref_k["obs_delta_f"] > 0.05
    for scale in (1e-200, 1e-13, 1e-8, 1.0, 1e8, 1e12, 1e200, 0.9e308):
        rk = null_n5_virtual_clamping(w_base * scale, [7, 8, 9], [0, 1, 2], decoys, mode="kirchhoff")
        json.dumps(rk, allow_nan=False)
        assert rk["obs_delta_f"] == pytest.approx(ref_k["obs_delta_f"], rel=1e-9, abs=1e-12)
        assert rk["z_score"] == pytest.approx(ref_k["z_score"], rel=1e-9, abs=1e-12)
        assert rk["decoy_delta_f"] == pytest.approx(ref_k["decoy_delta_f"], rel=1e-9, abs=1e-12)

        re_ = null_n5_virtual_clamping(w_base * scale, [7, 8, 9], [0, 1, 2], decoys, mode="elastic")
        json.dumps(re_, allow_nan=False)
        assert re_["obs_delta_f"] > 0.05
        assert math.isfinite(re_["z_score"])

    # Unrelated negative off-diagonal -1e200 MUST NOT poison w_max scaling
    w_neg = w_base.copy()
    w_neg[0, 11] = w_neg[11, 0] = -1e200
    r_neg = null_n5_virtual_clamping(w_neg, [7, 8, 9], [0, 1, 2], decoys, mode="kirchhoff")
    assert r_neg["obs_delta_f"] == pytest.approx(ref_k["obs_delta_f"], rel=1e-12)
    assert r_neg["z_score"] == pytest.approx(ref_k["z_score"], rel=1e-12)

    # Excluded orthosteric residue score 1e15 MUST NOT collapse Control 2B z_score
    rng = np.random.default_rng(7)
    n = 40
    coords = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        theta, phi = 0.7 * i, 0.3 * i
        rad = 12.0 + 4.0 * math.sin(i * 0.5)
        coords[i] = [
            rad * math.cos(theta) * math.sin(phi),
            rad * math.sin(theta) * math.sin(phi),
            rad * math.cos(phi),
        ]
    coords += rng.normal(0.0, 0.3, size=(n, 3))
    key_to_idx = {f"A:{i + 1}": i for i in range(n)}
    dummy_pdb = tmp_path / "prot2b.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/fpocket")
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_fpocket_runner(
            "prot2b",
            coords=coords,
            pocket_groups=[[10, 11, 12], [15, 16, 17], [20, 21, 22]],
        ),
    )
    sc_clean = np.linspace(0.1, 0.9, n)
    sc_clean[30:35] = 5.0
    sc_outlier = sc_clean.copy()
    sc_outlier[0] = 1e15

    r_clean = negative_control_2b_fpocket(
        sc_clean, coords, [30, 31, 32, 33, 34], [0, 1, 2], key_to_idx, pdb_path=dummy_pdb, min_centroid_sep_A=1.0
    )
    r_outlier = negative_control_2b_fpocket(
        sc_outlier, coords, [30, 31, 32, 33, 34], [0, 1, 2], key_to_idx, pdb_path=dummy_pdb, min_centroid_sep_A=1.0
    )
    assert r_clean["z_score"] > 10.0
    assert r_outlier["z_score"] == pytest.approx(r_clean["z_score"], rel=1e-12)


def test_safe_null_z_high_contrast_and_n5_zero_linalg_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-contrast z_score preservation with overflow cap and zero LinAlgWarnings in Null N5."""
    # Direct _safe_null_mean_sd_z preserves large z_score when |obs| / null_sd >= 1e12
    m_1, sd_1, z_1 = _safe_null_mean_sd_z(1.0, np.array([1e-13, 2e-13, 3e-13, 4e-13]))
    expected_z = (1.0 - 2.5e-13) / float(np.std([1e-13, 2e-13, 3e-13, 4e-13], ddof=1))
    assert math.isfinite(m_1) and math.isfinite(sd_1)
    assert z_1 == pytest.approx(expected_z, rel=1e-12)
    assert z_1 > 7.7e12

    # Degenerate constant null still collapses cleanly to 0.0
    _, _, z_const = _safe_null_mean_sd_z(1.0, np.array([5.0, 5.0, 5.0]))
    assert z_const == 0.0

    # Extreme-ratio overflow caps finitely at ±DBL_MAX (never inf/nan)
    _, _, z_pos_cap = _safe_null_mean_sd_z(1e200, np.array([1e-200, 2e-200, 3e-200, 4e-200]))
    _, _, z_neg_cap = _safe_null_mean_sd_z(-1e200, np.array([1e-200, 2e-200, 3e-200, 4e-200]))
    assert math.isfinite(z_pos_cap) and z_pos_cap == float(np.finfo(np.float64).max)
    assert math.isfinite(z_neg_cap) and z_neg_cap == -float(np.finfo(np.float64).max)

    # negative_control_2b_fpocket preserves sharp Boltzmann contrast (allo=1.0, decoys=1e-13..4e-13)
    n_res = 40
    coords = np.zeros((n_res, 3), dtype=np.float64)
    coords[0], coords[1], coords[2] = [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]
    angles = np.linspace(0.0, 2.0 * math.pi, n_res - 3, endpoint=False)
    for k, ang in enumerate(angles):
        coords[3 + k] = [20.0 * math.cos(ang), 20.0 * math.sin(ang), 0.5 * (k % 3)]
    key_to_idx = {f"A:{i + 1}": i for i in range(n_res)}
    decoy_groups = ([10, 11, 12], [16, 17, 18], [22, 23, 24], [28, 29, 30])
    scores_sharp = np.zeros(n_res, dtype=np.float64)
    scores_sharp[[3, 4, 5]] = 1.0
    for idx_i, grp in enumerate(decoy_groups, start=1):
        scores_sharp[grp] = float(idx_i) * 1e-13

    dummy_pdb = tmp_path / "sharp_2b.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/fpocket")
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_fpocket_runner("sharp_2b", coords=coords, pocket_groups=decoy_groups),
    )
    res_2b = negative_control_2b_fpocket(
        scores_sharp, coords, [3, 4, 5], [0, 1, 2], key_to_idx, pdb_path=dummy_pdb, min_decoys=3
    )
    assert res_2b["z_score"] == pytest.approx(expected_z, rel=1e-10)
    assert res_2b["p_value"] < 0.01
    json.dumps(res_2b, allow_nan=False)

    # null_n5_virtual_clamping preserves high-contrast z_score (~3.08e12)
    w_hc = np.zeros((12, 12), dtype=np.float64)
    for u, v, wt in [(0, 1, 1.0), (0, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)]:
        w_hc[u, v] = w_hc[v, u] = wt
    for a, b, wt in [(4, 5, 1e-13), (6, 7, 2e-13), (8, 9, 3e-13), (10, 11, 4e-13)]:
        w_hc[0, a] = w_hc[a, 0] = wt
        w_hc[1, b] = w_hc[b, 1] = wt
        w_hc[a, b] = w_hc[b, a] = 1.0
    res_n5 = null_n5_virtual_clamping(w_hc, [2, 3], [0, 1], [[4, 5], [6, 7], [8, 9], [10, 11]], mode="kirchhoff")
    true_z = (res_n5["obs_delta_f"] - res_n5["decoy_mean"]) / res_n5["decoy_sd"]
    assert res_n5["z_score"] == pytest.approx(true_z, rel=1e-12)
    assert res_n5["z_score"] > 3.0e12
    json.dumps(res_n5, allow_nan=False)

    # Warning hygiene: cycle-rich K8 clique in tiny-scale elastic mode emits 0 LinAlgWarnings & exact <1e-10 parity
    rng = np.random.default_rng(999)
    n_k = 40
    w_clq = np.zeros((n_k, n_k), dtype=np.float64)
    for i in range(n_k):
        w_clq[i, (i + 1) % n_k] = w_clq[(i + 1) % n_k, i] = float(rng.uniform(0.5, 2.0))
    for u in range(15, 23):
        for v in range(u + 1, 23):
            w_clq[u, v] = w_clq[v, u] = float(rng.uniform(0.5, 2.0))
    w_clq /= float(np.max(w_clq))
    with warnings.catch_warnings():
        warnings.simplefilter("error", linalg.LinAlgWarning)
        ref_e = null_n5_virtual_clamping(
            w_clq * 1e-8, list(range(15, 23)), list(range(5)), [list(range(25, 33))], mode="elastic"
        )
        tiny_e = null_n5_virtual_clamping(
            w_clq * 1e-308, list(range(15, 23)), list(range(5)), [list(range(25, 33))], mode="elastic"
        )
    assert abs(tiny_e["obs_delta_f"] - ref_e["obs_delta_f"]) < 1e-9


def test_controls_cross_scale_rank_and_c2b_zscore_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C1, C2A, and C2B compute rank stats on raw finite scores and keep independent-scale C2B z_score."""
    n_res = 40
    coords = np.zeros((n_res, 3), dtype=np.float64)
    coords[0], coords[1], coords[2] = [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]
    angles = np.linspace(0.0, 2.0 * math.pi, n_res - 3, endpoint=False)
    for k, ang in enumerate(angles):
        coords[3 + k] = [20.0 * math.cos(ang), 20.0 * math.sin(ang), 0.5 * (k % 3)]
    key_to_idx = {f"A:{i + 1}": i for i in range(n_res)}
    decoy_groups = ([10, 11, 12], [16, 17, 18], [22, 23, 24], [28, 29, 30])
    decoy_union = sorted(i for grp in decoy_groups for i in grp)

    dummy_pdb = tmp_path / "rank_2b.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/fpocket")
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_fpocket_runner("rank_2b", coords=coords, pocket_groups=decoy_groups),
    )

    # 1. C2B extreme cross-scale Boltzmann contrast (allo=1e200 vs decoys=1e-130..4e-130) -> +DBL_MAX (NOT 0.0)
    scores_2b = np.zeros(n_res, dtype=np.float64)
    scores_2b[[3, 4, 5]] = 1e200
    for idx_i, grp in enumerate(decoy_groups, start=1):
        scores_2b[grp] = float(idx_i) * 1e-130
    r2b_hi = negative_control_2b_fpocket(
        scores_2b, coords, [3, 4, 5], [0, 1, 2], key_to_idx, pdb_path=dummy_pdb, min_decoys=3
    )
    assert r2b_hi["z_score"] == float(np.finfo(np.float64).max)
    json.dumps(r2b_hi, allow_nan=False)

    # 2. Cross-scale rank preservation across C1, C2A, and C2B (1 allo at 1e200, 4 allo at 1e-130 < bg 2e-130..5e-130)
    scores_rank = np.full(n_res, 2e-130, dtype=np.float64)
    scores_rank[[3, 4, 5, 6, 7]] = 1e-130
    scores_rank[3] = 1e200
    for idx_i, grp in enumerate(decoy_groups, start=1):
        scores_rank[grp] = (idx_i + 1) * 1e-130

    raw_allo = scores_rank[[3, 4, 5, 6, 7]]
    raw_bg = scores_rank[[i for i in range(n_res) if i not in set(range(8))]]
    r_c1 = negative_control_1_random_background(scores_rank, [3, 4, 5, 6, 7], [0, 1, 2], n_draws=200)
    assert r_c1["cliffs_delta"] == pytest.approx(cliffs_delta(raw_allo, raw_bg), abs=1e-12)
    assert r_c1["mwu_p_greater"] == pytest.approx(
        float(sp_stats.mannwhitneyu(raw_allo, raw_bg, alternative="greater").pvalue), abs=1e-12
    )
    assert r_c1["bg_mean"] > 0.0

    r_c2b = negative_control_2b_fpocket(
        scores_rank, coords, [3, 4, 5, 6, 7], [0, 1, 2], key_to_idx, pdb_path=dummy_pdb, min_decoys=3
    )
    assert r_c2b["p_value"] == pytest.approx(
        float(sp_stats.mannwhitneyu(raw_allo, scores_rank[decoy_union], alternative="greater").pvalue),
        abs=1e-12,
    )

    r_c2a = negative_control_2a_matched_surface_patches(
        scores_rank, coords, np.ones(n_res), [0, 1, 2], [3, 4, 5, 6, 7], n_draws=200
    )
    bank_u = sorted({i for patch in r_c2a["bank_patches"] for i in patch})
    assert r_c2a["mwu_p_greater"] == pytest.approx(
        float(sp_stats.mannwhitneyu(raw_allo, scores_rank[bank_u], alternative="greater").pvalue),
        abs=1e-12,
    )
    assert r_c2a["cliffs_delta"] == pytest.approx(cliffs_delta(raw_allo, scores_rank[bank_u]), abs=1e-12)
    assert all(m > 0.0 for m in r_c2a["bank_patch_means"])


def test_c2b_input_validation_and_n5_clamping_overflow_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2B validates non-empty allo_indices & finite scores; N5 validates params & caps exp overflow."""
    ca = np.array([[i * 4.0, 0.0, 0.0] for i in range(30)], dtype=np.float64)
    key_to_idx = {f"A:{i + 1}": i for i in range(30)}
    pdb_p = tmp_path / "fake.pdb"
    pdb_p.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/fpocket")

    scores_ok = np.linspace(1.0, 2.0, 30)
    scores_nan = scores_ok.copy()
    scores_nan[27] = float("nan")
    scores_inf = scores_ok.copy()
    scores_inf[5] = float("inf")

    with pytest.raises(ValueError, match="allo_indices"):
        negative_control_2b_fpocket(scores_ok, ca, [], [0, 1], key_to_idx, pdb_p)
    with pytest.raises(ValueError, match="finite"):
        negative_control_2b_fpocket(scores_nan, ca, [27, 28], [0, 1], key_to_idx, pdb_p)
    with pytest.raises(ValueError, match="finite"):
        negative_control_2b_fpocket(scores_inf, ca, [27, 28], [0, 1], key_to_idx, pdb_p)

    # Null N5: large clamp_delta_eps=1000.0 succeeds cleanly without OverflowError
    w_n5 = np.array([[0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0]], dtype=np.float64)
    res_big = null_n5_virtual_clamping(w_n5, [0], [2, 3], [[1]], clamp_delta_eps=1000.0)
    assert math.isfinite(res_big["obs_delta_f"])
    assert res_big["obs_delta_f"] >= 0.0
    json.dumps(res_big, allow_nan=False)

    # Null N5: negative, non-finite, and bool beta / clamp_delta_eps / harmonic_alpha raise ValueError
    for pname in ("beta", "clamp_delta_eps", "harmonic_alpha"):
        for bad_val in (-1.0, float("nan"), float("inf"), True, False):
            with pytest.raises(ValueError, match=pname):
                null_n5_virtual_clamping(w_n5, [0], [2, 3], [[1]], **{pname: bad_val})  # type: ignore[arg-type]


def test_fpocket_short_atom_and_nan_coords_fail_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FPocket pocket PDB parser guards short ATOM lines and NaN/Inf coords without crashing or bypassing separation."""
    # 1. Direct parser check on short lines and NaN/Inf coordinate lines
    p_short = tmp_path / "pocket_short.pdb"
    p_short.write_text("ATOM\nATOM short\n", encoding="utf-8")
    assert _parse_fpocket_pocket_pdb(p_short, {"A:1": 0}) == ([], None)

    p_nan = tmp_path / "pocket_nan.pdb"
    p_nan.write_text(
        "ATOM      1  CA  ALA A   1         nan   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  CA  ALA A   2         inf   0.000   0.000  1.00 20.00           C\n",
        encoding="utf-8",
    )
    assert _parse_fpocket_pocket_pdb(p_nan, {"A:1": 0, "A:2": 1}) == ([], None)

    # 2. End-to-end negative_control_2b_fpocket returns fpocket_insufficient=True (no IndexError / NaN decoy)
    fake_pdb = tmp_path / "prot.pdb"
    fake_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/fpocket")
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_fpocket_runner(
            "prot",
            raw_pocket_texts={
                "pocket1_atm.pdb": "ATOM short\n",
                "pocket2_atm.pdb": "ATOM      2  CA  ALA A   2         nan   0.000   0.000  1.00 20.00           C\n",
            },
        ),
    )
    res = negative_control_2b_fpocket(
        [1.0, 2.0],
        np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
        [0],
        [],
        {"A:1": 0, "A:2": 1},
        pdb_path=fake_pdb,
    )
    assert res["fpocket_insufficient"] is True
    assert res["n_fpocket_decoys"] == 0
    assert res["p_value"] is None


def test_controls_complex_bool_finite_coords_and_fpocket_prefix(tmp_path: Path) -> None:
    """Reject complex/bool inputs, enforce finite ca_coords/ca_dmat, and require exact 6-char ATOM/HETATM prefixes."""
    s_c = np.array([1.0 + 2j, 2.0 + 3j, 3.0 + 4j, 4.0 + 5j])
    s_b = np.array([True, False, True, False])
    coords4 = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    dmat4 = np.linalg.norm(coords4[:, None, :] - coords4[None, :, :], axis=-1)
    bb4 = np.zeros((4, 4), dtype=bool)
    w_c = np.ones((4, 4), dtype=np.complex128) + 1j
    w_b = np.ones((4, 4), dtype=bool)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad_s in (s_c, s_b):
            with pytest.raises(ValueError):
                negative_control_1_random_background(bad_s, [0], [1], n_draws=10)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                negative_control_2a_matched_surface_patches(bad_s, coords4, [1.0] * 4, [0], [3], n_draws=10)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                negative_control_2b_fpocket(bad_s, coords4, [0], [1], {"A:1": 0})  # type: ignore[arg-type]
        for bad_w in (w_c, w_b):
            with pytest.raises(ValueError):
                null_n1_maslov_sneppen(bad_w, bb4, n_replicates=1)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                null_n2_distance_shell_shuffle(bad_w, dmat4, bb4, n_replicates=1)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                null_n5_virtual_clamping(bad_w, [0, 1], [2, 3], [[0, 1]])  # type: ignore[arg-type]

        # Non-finite ca_coords or ca_dmat raises ValueError instead of returning NaN fields
        coords_nan = np.zeros((10, 3), dtype=np.float64)
        coords_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            negative_control_2a_matched_surface_patches(
                np.linspace(0.0, 1.0, 10), coords_nan, np.linspace(0.1, 0.9, 10), [0, 1, 2], [8, 9], n_draws=10
            )
        dmat_inf = np.zeros((10, 10), dtype=np.float64)
        dmat_inf[0, 1] = np.inf
        with pytest.raises(ValueError, match="finite"):
            negative_control_2a_matched_surface_patches(
                np.linspace(0.0, 1.0, 10),
                np.column_stack([np.arange(10, dtype=float) * 3.8, np.zeros(10), np.zeros(10)]),
                np.linspace(0.1, 0.9, 10),
                [0, 1, 2],
                [8, 9],
                ca_dmat=dmat_inf,
                n_draws=10,
            )

        # Exact 6-char "ATOM  "/"HETATM" prefix rejects ATOMXX/ATOMS and emits zero overflow warnings
        p_bad_prefix = tmp_path / "bad_prefix.pdb"
        p_bad_prefix.write_text(
            "ATOMXX   1  CA  ALA A   1       1.000   2.000   3.000  1.00 10.00           C  \n"
            "ATOMS    2  CA  ALA A   2       4.000   5.000   6.000  1.00 10.00           C  \n",
            encoding="utf-8",
        )
        assert _parse_fpocket_pocket_pdb(p_bad_prefix, {"A:1": 0, "A:2": 1}) == ([], None)

        p_ok_het = tmp_path / "ok_het.pdb"
        p_ok_het.write_text(
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 10.00           C  \n"
            "HETATM    2  C1  LIG A   2       3.000   4.000   5.000  1.00 10.00           C  \n",
            encoding="utf-8",
        )
        idxs, cent = _parse_fpocket_pocket_pdb(p_ok_het, {"A:1": 0, "A:2": 1})
        assert idxs == [0, 1]
        assert cent is not None
        np.testing.assert_allclose(cent, [2.0, 3.0, 4.0])

        p_ovf = tmp_path / "ovf.pdb"
        p_ovf.write_text(
            "ATOM      1  CA  ALA A   1     1.0e308 1.0e308 1.0e308  1.00 10.00           C  \n"
            "ATOM      2  CA  ALA A   2     1.0e308 1.0e308 1.0e308  1.00 10.00           C  \n",
            encoding="utf-8",
        )
        assert _parse_fpocket_pocket_pdb(p_ovf, {"A:1": 0, "A:2": 1}) == ([0, 1], None)
    assert not caught


def test_controls_reject_complex_bool_and_nonfinite_inputs() -> None:
    """controls.py rejects complex, bool, NaN/Inf arrays and invalid scalar tolerances with zero warnings."""
    rng = np.random.default_rng(1)
    n = 20
    coords = rng.uniform(0.0, 40.0, size=(n, 3))
    scores = rng.uniform(0.0, 1.0, size=n)
    burial = rng.uniform(5.0, 15.0, size=n)
    w4 = np.array(
        [[0.0, 1.0, 0.5, 0.2], [1.0, 0.0, 0.3, 0.4], [0.5, 0.3, 0.0, 1.0], [0.2, 0.4, 1.0, 0.0]],
        dtype=np.float64,
    )
    bb4 = np.array(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=bool,
    )
    coords4 = coords[:4]
    dmat4 = np.linalg.norm(coords4[:, None, :] - coords4[None, :, :], axis=-1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # negative_control_2a_matched_surface_patches scalar & partner_coords guards
        for bad_kw in (
            {"ortho_partner_coords": np.array([[np.nan, 0.0, 0.0]]), "ortho_buffer_A": 0.0},
            {"ortho_partner_coords": np.array([[np.nan, 0.0, 0.0]]), "ortho_buffer_A": 4.0},
            {"ortho_partner_coords": np.array([[1.0 + 1j, 0.0, 0.0]]), "ortho_buffer_A": 4.0},
            {"ortho_partner_coords": coords[:2], "ortho_buffer_A": float("nan")},
            {"allo_buffer_A": float("nan")},
            {"contact_cutoff_A": float("nan")},
            {"dist_tol_A": float("nan")},
            {"burial_tol_frac": float("nan")},
            {"max_bank_ji": float("nan")},
            {"n_bank": 0},
            {"n_bank": True},
        ):
            with pytest.raises(ValueError):
                negative_control_2a_matched_surface_patches(
                    scores,
                    coords,
                    burial,
                    [0, 1, 2],
                    [17, 18, 19],
                    n_draws=20,
                    **bad_kw,  # type: ignore[arg-type]
                )

        # null_n1_maslov_sneppen finiteness & scalar guards
        for bad_w in (np.where(w4 == 0.5, np.inf, w4), np.where(w4 == 0.5, np.nan, w4)):
            with pytest.raises(ValueError, match="finite"):
                null_n1_maslov_sneppen(bad_w, bb4, n_replicates=2)
        with pytest.raises(ValueError):
            null_n1_maslov_sneppen(w4, bb4, n_replicates=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            null_n1_maslov_sneppen(w4, bb4, n_replicates=2, swaps_per_edge=float("nan"))  # type: ignore[arg-type]

        # null_n2_distance_shell_shuffle finiteness & shell_width guards
        for bad_sw in (float("nan"), float("inf"), True, 0.0, -1.0):
            with pytest.raises(ValueError):
                null_n2_distance_shell_shuffle(w4, dmat4, bb4, shell_width=bad_sw, n_replicates=2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite"):
            null_n2_distance_shell_shuffle(w4, np.where(dmat4 > 5.0, np.nan, dmat4), bb4, n_replicates=2)

        # null_n3_chemical_label_permutation complex/bool/nonfinite guards
        for bad_eps in (w4.astype(np.complex128) + 1j, np.ones((4, 4), dtype=bool), np.where(w4 > 0.5, np.nan, w4)):
            with pytest.raises(ValueError):
                null_n3_chemical_label_permutation(bad_eps, ~bb4, bb4, n_replicates=2)  # type: ignore[arg-type]

        # null_n4_random_seed_patches complex/bool/nonfinite guards
        with pytest.raises(ValueError, match="complex"):
            null_n4_random_seed_patches(
                [0, 1, 2, 3], coords4.astype(np.complex128) + 1j, [1, 2, 2, 1], [0], [3], n_replicates=2
            )
        with pytest.raises(ValueError, match="bool"):
            null_n4_random_seed_patches(
                [0, 1, 2, 3], np.ones((4, 3), dtype=bool), [1, 2, 2, 1], [0], [3], n_replicates=2
            )
        with pytest.raises(ValueError, match="bool"):
            null_n4_random_seed_patches(
                [0, 1, 2, 3], coords4, np.array([True, False, True, False]), [0], [3], n_replicates=2
            )  # type: ignore[arg-type]
        bad_c = coords4.copy()
        bad_c[1, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            null_n4_random_seed_patches([0, 1, 2, 3], bad_c, [1, 2, 2, 1], [0], [3], n_replicates=2)

    assert not caught


def test_null_n2_shell_overflow_and_fpocket_scalar_validation() -> None:
    """null_n2 fails closed on >2^53 shell ratios without RuntimeWarning; Control 2B validates scalars."""
    w = np.ones((6, 6), dtype=np.float64) - np.eye(6)
    bb = np.zeros((6, 6), dtype=bool)
    coords = np.array([[float(i * 9.5), 0.0, 0.0] for i in range(6)], dtype=np.float64)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for tiny_sw in (1e-20, 1e-300):
            with pytest.raises(ValueError, match="shell_width"):
                null_n2_distance_shell_shuffle(w, dmat, bb, shell_width=tiny_sw, n_replicates=2, seed=42)

        # Valid small shell_width within exact float64 integer resolution succeeds with 0 warnings
        reps = null_n2_distance_shell_shuffle(w, dmat, bb, shell_width=1e-6, n_replicates=2, seed=42)
        assert len(reps) == 2

        # negative_control_2b_fpocket rejects bool/non-finite/out-of-range scalar kwargs
        for bad_kw in (
            {"min_decoys": True},
            {"min_decoys": 0},
            {"min_decoys": -2},
            {"min_centroid_sep_A": float("nan")},
            {"min_centroid_sep_A": -1.0},
            {"min_centroid_sep_A": False},
            {"timeout_sec": 0.0},
            {"timeout_sec": -10.0},
            {"timeout_sec": float("inf")},
            {"timeout_sec": True},
        ):
            with pytest.raises(ValueError):
                negative_control_2b_fpocket(
                    np.ones(6),
                    coords,
                    [0],
                    [5],
                    {"A:1": 0},
                    **bad_kw,  # type: ignore[arg-type]
                )
    assert not caught
