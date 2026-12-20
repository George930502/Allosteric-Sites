"""Unit tests mirroring ``src/allostery/classical/_physics_math.py`` 1-to-1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from allostery.classical import _physics_math as classical_physics_math
from allostery.classical._physics_math import (
    adfr_tool_path,
    aggregate_seed_scores,
    build_anm_hessian,
    clean_symmetric_weights,
    complete_degenerate_cutoff,
    compute_laplacian_pinv,
    conditional_quantile_score,
    group_degenerate_modes,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
    lowest_nonzero_modes,
)


def test_physics_math_has_no_retired_or_dead_shared_reexports() -> None:
    assert all(not name.startswith("r_bio3d") for name in dir(classical_physics_math))
    assert all(not name.startswith("r_bio3d") for name in classical_physics_math.__all__)
    assert not hasattr(classical_physics_math, "proflex_home_path")
    assert "proflex_home_path" not in classical_physics_math.__all__
    for dead_reexport in (
        "DEFAULT_SOLVER_TIMEOUT_SEC",
        "REPO_ROOT",
        "biophys_python_path",
        "build_pdb_residue_lookup",
        "canonical_permutation",
        "canonicalize_se3_structure",
        "degrade_structure_to_r3",
        "resolve_orthosteric_indices",
        "resolve_solver_timeout_sec",
        "resolve_tool",
        "structure_coord_hash",
        "write_cleaned_pdb",
    ):
        assert dead_reexport not in classical_physics_math.__all__


def test_clean_symmetric_weights_and_seed_aggregation() -> None:
    raw = np.array(
        [
            [5.0, 1.0, -2.0],
            [3.0, float("nan"), 4.0],
            [0.0, 2.0, 9.0],
        ],
        dtype=np.float64,
    )
    W = clean_symmetric_weights(raw)
    assert np.allclose(W, W.T)
    assert np.allclose(np.diag(W), 0.0)
    assert np.all(W >= 0.0)
    assert W[0, 1] == pytest.approx(2.0)
    assert W[1, 2] == pytest.approx(3.0)

    pair = np.array(
        [
            [0.0, 0.2, 0.8],
            [0.2, 0.0, 0.4],
            [0.8, 0.4, 0.0],
        ],
        dtype=np.float64,
    )
    scores_multi = aggregate_seed_scores(pair, [0, 1], source_is_row=True)
    assert scores_multi[2] == pytest.approx(0.6)
    scores_single = aggregate_seed_scores(pair, [0], source_is_row=True)
    assert scores_single[0] == pytest.approx(0.8)


def test_laplacian_pinv_permutation_invariance() -> None:
    W = np.array(
        [
            [0.0, 1.0, 0.2, 0.0],
            [1.0, 0.0, 0.8, 0.1],
            [0.2, 0.8, 0.0, 1.2],
            [0.0, 0.1, 1.2, 0.0],
        ],
        dtype=np.float64,
    )
    keys = ["A:1", "A:2", "A:3", "A:4"]
    G1 = compute_laplacian_pinv(W, keys=keys)
    perm = [2, 0, 3, 1]
    inv = np.argsort(perm)
    G2 = compute_laplacian_pinv(W[np.ix_(perm, perm)], keys=[keys[i] for i in perm])
    np.testing.assert_allclose(G2[np.ix_(inv, inv)], G1, atol=1e-12)


def test_isotonic_detrending_and_conditional_quantile_score() -> None:
    dmat = np.abs(np.arange(10, dtype=np.float64)[:, None] - np.arange(10, dtype=np.float64)[None, :]) * 3.8
    raw = np.exp(-dmat[:, 0] / 12.0)
    raw[7] += 0.5
    det = isotonic_distance_detrend_scores(raw, dmat, [0])
    assert det.shape == (10,)
    assert int(np.argmax(det)) == 7

    C = np.exp(-dmat / 10.0)
    np.fill_diagonal(C, 0.0)
    C_det = isotonic_distance_detrend_matrix(C, dmat)
    assert np.allclose(C_det, C_det.T, atol=1e-12)
    assert np.allclose(np.diag(C_det), 0.0, atol=1e-12)

    q_scores = conditional_quantile_score(raw + 1e-3, dmat[:, 0])
    assert q_scores.shape == (10,)
    assert np.all(np.isfinite(q_scores))
    assert float(q_scores[7]) > float(np.median(q_scores))


def test_anm_hessian_and_lowest_nonzero_modes() -> None:
    rng = np.random.default_rng(11)
    coords = rng.normal(scale=4.0, size=(12, 3))
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    k_mat = ((dmat > 0.0) & (dmat <= 15.0)).astype(np.float64)
    H = build_anm_hessian(coords, dmat, k_mat)
    assert H.shape == (36, 36)
    assert np.allclose(H, H.T, atol=1e-12)

    evals, evecs = lowest_nonzero_modes(H, n_modes=5, n_components=1)
    assert evals.shape == (5,)
    assert evecs.shape == (36, 5)
    assert np.all(evals > 0.0)


def test_degenerate_multiplet_grouping_and_cutoff_completion() -> None:
    assert group_degenerate_modes(np.array([], dtype=np.float64)) == []
    assert complete_degenerate_cutoff(np.array([], dtype=np.float64), 5) == 0

    # 2D multiplet at (0, 1), singlet at (2,), 3D multiplet straddling n_modes=5 at (3, 4, 5)
    eigs = np.array([1.0, 1.0 + 1e-7, 2.0, 3.0, 3.0 + 2e-6, 3.0 + 4e-6, 4.5], dtype=np.float64)
    assert group_degenerate_modes(eigs, degeneracy_tol=1e-5) == [(0, 2), (2, 3), (3, 6), (6, 7)]
    assert complete_degenerate_cutoff(eigs, 5, degeneracy_tol=1e-5) == 6
    assert complete_degenerate_cutoff(eigs, 3, degeneracy_tol=1e-5) == 3
    assert complete_degenerate_cutoff(eigs, 1, degeneracy_tol=1e-5) == 2

    # Diagonal matrix with 6 zero modes + 2D degenerate pair straddling n_modes=1
    diag_vals = np.array([0.0] * 6 + [1.5, 1.5 + 1e-8, 3.2, 4.8], dtype=np.float64)
    H_deg = np.diag(diag_vals)
    ev_comp, vec_comp = lowest_nonzero_modes(H_deg, n_modes=1, n_components=1, degeneracy_tol=1e-5)
    assert ev_comp.shape == (2,)
    assert vec_comp.shape == (10, 2)
    ev_trunc, _ = lowest_nonzero_modes(H_deg, n_modes=1, n_components=1, complete_degenerate=False)
    assert ev_trunc.shape == (1,)


def test_classical_toolchain_path_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(tmp_path))
    adfr_dir = tmp_path / "adfr" / "bin"
    adfr_dir.mkdir(parents=True)
    fake_bin = adfr_dir / "autosite"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert adfr_tool_path("autosite") == fake_bin


def test_aggregate_seed_scores_excludes_self_pairs_and_deduplicates_seeds() -> None:
    """Unseeded and duplicated seeds never leak diagonal self-pairs."""
    diag_only = np.diag([10.0, 1.0, 0.0])
    for source_is_row in (True, False):
        np.testing.assert_allclose(
            aggregate_seed_scores(diag_only, [], source_is_row=source_is_row),
            [0.0, 0.0, 0.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            aggregate_seed_scores(np.eye(3, dtype=np.float64), [0, 0], source_is_row=source_is_row),
            [0.0, 0.0, 0.0],
            atol=1e-12,
        )

    asym = np.array(
        [
            [10.0, 0.2, 0.8],
            [0.5, 20.0, 0.3],
            [0.1, 0.9, 30.0],
        ],
        dtype=np.float64,
    )
    for source_is_row in (True, False):
        # Empty ortho_idx must equal seeding all residues (excluding self-pairs)
        s_empty = aggregate_seed_scores(asym, [], source_is_row=source_is_row)
        s_all = aggregate_seed_scores(asym, [0, 1, 2], source_is_row=source_is_row)
        np.testing.assert_allclose(s_empty, s_all, atol=1e-12)

        # Duplicate seeds (single, multi, negative alias) must match unique seeds exactly
        np.testing.assert_allclose(
            aggregate_seed_scores(asym, [0, 0], source_is_row=source_is_row),
            aggregate_seed_scores(asym, [0], source_is_row=source_is_row),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            aggregate_seed_scores(asym, [1, 0, 1, 0], source_is_row=source_is_row),
            aggregate_seed_scores(asym, [1, 0], source_is_row=source_is_row),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            aggregate_seed_scores(asym, [2, -1], source_is_row=source_is_row),
            aggregate_seed_scores(asym, [2], source_is_row=source_is_row),
            atol=1e-12,
        )

    # Huge / infinite diagonal must not cause catastrophic cancellation or NaN
    inf_diag = np.array([[np.inf, 0.4, 0.6], [0.4, np.inf, 0.2], [0.6, 0.2, np.inf]])
    np.testing.assert_allclose(aggregate_seed_scores(inf_diag, []), [0.5, 0.3, 0.4], atol=1e-12)
    np.testing.assert_allclose(aggregate_seed_scores(inf_diag, [0, 1]), [0.4, 0.4, 0.4], atol=1e-12)

    # 1x1 singleton returns [0.0] whether seeded or unseeded
    np.testing.assert_allclose(aggregate_seed_scores(np.array([[42.0]]), []), [0.0], atol=1e-12)
    np.testing.assert_allclose(aggregate_seed_scores(np.array([[42.0]]), [0]), [0.0], atol=1e-12)

    with pytest.raises(ValueError, match="square 2D"):
        aggregate_seed_scores(np.zeros((2, 3)), [])
    with pytest.raises(IndexError, match="out of bounds"):
        aggregate_seed_scores(asym, [3])


def test_lowest_nonzero_modes_stiff_hessian_subset_full_continuity() -> None:
    """Partial and full eigh keep genuine slow modes on stiff Hessians."""
    # Case 1: N=8 two-domain hinge under Hinsen short-range clamping (dim=24 <= k_req=26)
    c1 = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [3.8, 3.8, 0.0], [0.0, 3.8, 3.8]])
    coords8 = np.vstack([c1, c1 + np.array([20.0, 0.0, 0.0])])
    d8 = np.linalg.norm(coords8[:, None, :] - coords8[None, :, :], axis=-1)
    hm8 = (d8 > 0.0) & (d8 <= 25.0)
    d8_nm = np.where(hm8, np.maximum(d8, 1.0), 1.0) / 10.0
    k_free = np.where(
        hm8,
        np.where(d8_nm < 0.4, np.maximum(1.0, 860000.0 * d8_nm - 239000.0), 128.0 / (d8_nm**6)),
        0.0,
    )
    k_free = 0.5 * (k_free + k_free.T)
    np.fill_diagonal(k_free, 0.0)
    k_bound = k_free.copy()
    site_mask = np.zeros(8, dtype=bool)
    site_mask[:4] = True
    k_bound[np.ix_(site_mask, site_mask)] *= 100.0

    ev_f, _ = lowest_nonzero_modes(build_anm_hessian(coords8, d8, k_free), n_modes=10, n_components=1)
    ev_b, _ = lowest_nonzero_modes(build_anm_hessian(coords8, d8, k_bound), n_modes=10, n_components=1)
    assert ev_f.size == 10 and ev_b.size == 10
    assert abs(float(ev_b[0]) - float(ev_f[0])) < 1e-3

    # Case 2: dim=90 > k_req=26 straddling multiplet triggering needs_full=True at 2.8e7 stiffness
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.normal(size=(90, 90)))
    spec = np.array([0.0] * 6 + [0.10] + [1.0] * 3 + [5.0] * 25 + [2.8e7] * 55, dtype=np.float64)
    H_raw = (Q * spec[None, :]) @ Q.T
    H_stiff = 0.5 * (H_raw + H_raw.T)

    ev_sub, _ = lowest_nonzero_modes(H_stiff, n_modes=1, n_components=1, complete_degenerate=True)
    ev_deg, _ = lowest_nonzero_modes(H_stiff, n_modes=10, n_components=1, complete_degenerate=True)
    ev_all, _ = lowest_nonzero_modes(H_stiff, n_modes=84, n_components=1, complete_degenerate=False)

    assert ev_sub.size == 1 and ev_sub[0] == pytest.approx(0.10, abs=1e-6)
    assert ev_deg.size == 29 and ev_deg[0] == pytest.approx(0.10, abs=1e-6)
    assert ev_all.size == 84 and ev_all[0] == pytest.approx(0.10, abs=1e-6)
    np.testing.assert_allclose(ev_all[: ev_deg.size], ev_deg, atol=1e-6)
