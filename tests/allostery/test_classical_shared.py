"""Unit tests mirroring ``src/allostery/classical/_shared.py`` 1-to-1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from allostery.classical import _shared as classical_shared
from allostery.classical._shared import (
    adfr_tool_path,
    aggregate_seed_scores,
    build_anm_hessian,
    clean_symmetric_weights,
    compute_laplacian_pinv,
    conditional_quantile_score,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
    lowest_nonzero_modes,
    proflex_home_path,
)


def test_retired_r_bio3d_helper_removed() -> None:
    assert all(not name.startswith("r_bio3d") for name in dir(classical_shared))
    assert all(not name.startswith("r_bio3d") for name in classical_shared.__all__)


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


def test_classical_toolchain_path_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(tmp_path))
    adfr_dir = tmp_path / "adfr" / "bin"
    adfr_dir.mkdir(parents=True)
    fake_bin = adfr_dir / "autosite"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert adfr_tool_path("autosite") == fake_bin
    assert proflex_home_path() == tmp_path / "repos" / "proflex" / "proflex" / "prog"
