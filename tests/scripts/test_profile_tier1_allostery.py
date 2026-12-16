"""Unit tests for scripts/profile_tier1_allostery.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import profile_tier1_allostery as pta


def test_helper_numerics_and_no_dead_safe_median() -> None:
    assert not hasattr(pta, "_safe_median")
    assert pta._safe_float(None) is None
    assert pta._safe_float(float("nan")) is None
    assert pta._safe_float(1.5) == pytest.approx(1.5)

    assert pta._safe_mean([1.0, float("nan"), 3.0]) == pytest.approx(2.0)
    assert pta._safe_mean([float("nan")]) is None

    z_const = pta._zscore(np.array([5.0, 5.0, 5.0]))
    assert np.all(z_const == 0.0)
    z_std = pta._zscore(np.array([1.0, 2.0, 3.0]))
    assert float(np.mean(z_std)) == pytest.approx(0.0, abs=1e-12)


def test_kabsch_align_exact_rigid_recovery() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [3.8, 3.8, 0.0], [0.0, 3.8, 2.5]],
        dtype=np.float64,
    )
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mobile = pts @ rot.T + np.array([12.0, -4.5, 3.2])
    aligned = pta._kabsch_align(mobile, pts)
    assert np.allclose(aligned, pts, atol=1e-10)


def test_cli_parser_help_and_defaults() -> None:
    parser = pta.build_parser()
    args = parser.parse_args([])
    assert args.output == pta.OUTPUT_JSON
    assert args.offline is False


def test_committed_atlas_schema_v12_and_all_r1() -> None:
    atlas_path = ROOT / "data" / "structures" / "tier1_allostery_atlas.json"
    assert atlas_path.is_file()
    data = json.loads(atlas_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "tier1_allostery_atlas_v1.2"
    cs = data["cohort_summary"]
    assert cs["n_total"] == 25
    assert cs["resolution_tier_counts"] == {"R1": 25}
    assert cs["xray_count"] == 22
    assert cs["cryoem_count"] == 3
    assert cs["b_factor_valid_count"] == 22
