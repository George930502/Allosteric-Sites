"""Unit tests for scripts/run_benchmarks.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_benchmarks as rb


def test_parse_token_list_comma_and_space_separated() -> None:
    assert rb.parse_token_list(None) is None
    assert rb.parse_token_list(["pykvfinder,apop", "p2rank"]) == ["pykvfinder", "apop", "p2rank"]
    assert rb.parse_token_list(["a, b , a", "c"]) == ["a", "b", "c"]


def test_resolve_stages_validation_and_expansion() -> None:
    assert rb.resolve_stages(["all"]) == ["full", "specificity", "ablations", "compare", "distill"]
    assert rb.resolve_stages(["full,specificity", "compare"]) == ["full", "specificity", "compare"]
    with pytest.raises(ValueError, match="Unknown stage"):
        rb.resolve_stages(["bogus_stage"])


def test_resolve_solvers_and_paradigms_registry_backed() -> None:
    solvers, paradigms = rb.resolve_solvers_and_paradigms("all", ["pykvfinder,apop", "p2rank"])
    assert solvers == ["pykvfinder", "apop", "p2rank"]
    assert paradigms == ["classical", "hybrid", "traditional_ml"]

    all_solvers, all_paradigms = rb.resolve_solvers_and_paradigms("all", None)
    assert len(all_solvers) == 50
    assert all_paradigms == ["classical", "traditional_ml", "deep_learning", "hybrid"]
    assert rb.global_holm_family_size() == 48

    q_solvers, q_paradigms = rb.resolve_solvers_and_paradigms("quantum", None)
    assert q_solvers == []
    assert q_paradigms == ["quantum"]

    with pytest.raises(ValueError, match="Unknown solver"):
        rb.resolve_solvers_and_paradigms("all", ["not_a_real_solver"])


def test_uniform_output_paths_and_metadata_stamps(tmp_path: Path) -> None:
    assert rb.run_report_path(tmp_path, "pykvfinder") == (
        tmp_path / "classical" / "runs" / "pykvfinder_tier1_full.json"
    )
    assert rb.run_report_path(tmp_path, "random_noise") == (
        tmp_path / "classical" / "runs" / "random_noise_tier1_full.json"
    )
    assert rb.specificity_report_path(tmp_path, "apop") == (
        tmp_path / "hybrid" / "specificity" / "apop_specificity.json"
    )
    assert rb.ablation_report_path(tmp_path, "deep_learning", "r1_to_r3") == (
        tmp_path / "deep_learning" / "ablations" / "deep_learning_r1_to_r3_ablation.json"
    )

    stamp = rb._base_stamp(manifest_sha256="abc123")
    assert stamp["protocol_version"] == "3.4"
    assert stamp["harness_version"] == rb.HARNESS_VERSION
    assert stamp["dataset_version"] == "1.2"


def test_detect_classical_leader_top_level_and_nested(tmp_path: Path) -> None:
    out_dir = tmp_path / "runs"
    res_dir = tmp_path / "results"
    (out_dir / "classical" / "runs").mkdir(parents=True)
    res_dir.mkdir(parents=True)

    # Create dummy report files so existence checks pass
    (out_dir / "classical" / "runs" / "pykvfinder_tier1_full.json").write_text("{}", encoding="utf-8")
    (out_dir / "classical" / "runs" / "fpocket_volume_tier1_full.json").write_text("{}", encoding="utf-8")

    # Top-level mean_pr_auc format (H-03 regression test)
    (res_dir / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "fpocket_volume": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.14},
                    "pykvfinder": {"track": "B", "taxonomy_group": "classical", "mean_pr_auc": 0.18},
                    "essa_track_a": {"track": "A", "taxonomy_group": "classical", "mean_pr_auc": 0.99},
                }
            }
        ),
        encoding="utf-8",
    )
    assert rb.detect_classical_leader(out_dir, res_dir) == "pykvfinder"


def test_invariance_max_drift_and_specificity_normalization(tmp_path: Path) -> None:
    assert rb._extract_invariance_max_drift({"max_abs_score_drift": 1.25e-11, "passed": True}) == pytest.approx(
        1.25e-11
    )
    assert rb._extract_invariance_max_drift({"max_drift": 0.5}) is None

    normalized = rb._normalize_specificity_row(
        {
            "solver_name": "pykvfinder",
            "taxonomy_group": "classical_physics",
            "adaptive_false_alarm_rate": 0.1429,
            "per_target": [{"should": "be_dropped"}],
        }
    )
    assert normalized["adaptive_far"] == pytest.approx(0.1429)
    assert "adaptive_false_alarm_rate" not in normalized
    assert "per_target" not in normalized
    assert normalized["taxonomy_group"] == "classical"

    # Enforce 256,000 byte cap
    oversized = {"blob": "x" * (rb.MAX_EXPERIMENT_JSON_BYTES + 100)}
    with pytest.raises(ValueError, match="exceeds"):
        rb._write_compact_json(tmp_path / "too_big.json", oversized)


def test_cli_help_exits_zero() -> None:
    parser = rb.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
