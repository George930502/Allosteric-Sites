"""Unit tests for evalpipe.contract solver schemas, taxonomy validators, and backwards compatibility."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from evalpipe import HARNESS_VERSION
from evalpipe.compare import render_comparison_markdown
from evalpipe.contract import (
    CRASH_FAILURE_STATUSES,
    FAILED_STATUSES,
    TIMEOUT_FAILURE_STATUSES,
    ComparisonReport,
    EvalTaskInput,
    EvaluationRunReport,
    SolverMetadata,
    SolverOutput,
    SpecificityReport,
)
from evalpipe.models import ResolutionTier


def test_solver_metadata_track_a_parity_guard() -> None:
    meta_a = SolverMetadata(
        solver_name="valid_a",
        family="enm",
        paradigm="sanity_control",
        track="A",
        uses_orthosteric_seed=False,
    )
    assert meta_a.uses_custom_graph is False
    assert meta_a.uses_external_ml is False
    assert meta_a.taxonomy_group == "sanity_control"

    with pytest.raises(ValidationError, match="uses_custom_graph"):
        SolverMetadata(
            solver_name="invalid_a_graph",
            family="enm",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
        )

    with pytest.raises(ValidationError, match="uses_external_ml"):
        SolverMetadata(
            solver_name="invalid_a_ml",
            family="gnn",
            paradigm="hybrid_prior",
            hybrid_subtype="H-CM",
            track="A",
            uses_orthosteric_seed=False,
            uses_external_ml=True,
        )

    meta_b = SolverMetadata(
        solver_name="valid_b",
        family="gnn",
        paradigm="hybrid_prior",
        hybrid_subtype="H-CD",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=True,
    )
    assert meta_b.track == "B"
    assert meta_b.taxonomy_group == "hybrid"
    assert meta_b.hybrid_subtype == "H-CD"


def test_hybrid_paradigm_without_explicit_taxonomy_group_requires_subtype() -> None:
    """paradigm='hybrid_prior' cannot bypass hybrid_subtype enforcement by omitting taxonomy_group."""
    with pytest.raises(ValidationError, match="hybrid_subtype"):
        SolverMetadata(
            solver_name="bypass_attempt",
            family="gnn",
            paradigm="hybrid_prior",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
        )

    with pytest.raises(ValidationError, match="hybrid_subtype"):
        SolverMetadata(
            solver_name="explicit_hybrid_no_subtype",
            family="hyb",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            track="B",
            uses_orthosteric_seed=False,
        )

    with pytest.raises(ValidationError, match="hybrid_subtype"):
        SolverMetadata(
            solver_name="classical_with_subtype",
            family="cls",
            paradigm="classical_physics",
            taxonomy_group="classical",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
        )


def test_quantum_hybrid_subtypes_liveness_mode_and_hardware_provenance() -> None:
    """HybridSubtype supports quantum hybrids (H-CQ, H-MQ, H-DQ) and liveness_mode opt-in."""
    for subtype in ("H-CC", "H-CM", "H-CD", "H-MD", "H-CQ", "H-MQ", "H-DQ"):
        meta = SolverMetadata(
            solver_name=f"solver_{subtype.lower().replace('-', '_')}",
            family="hybrid_qpu",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype=subtype,  # type: ignore[arg-type]
            track="C" if subtype.endswith("Q") else "B",
            uses_orthosteric_seed=False,
            liveness_mode="wall_clock" if subtype.endswith("Q") else "cpu_progress",
            hardware_provenance={"backend": "ibm_brisbane", "shots": 4096} if subtype.endswith("Q") else None,
        )
        assert meta.hybrid_subtype == subtype
        if subtype.endswith("Q"):
            assert meta.liveness_mode == "wall_clock"
            assert meta.hardware_provenance == {"backend": "ibm_brisbane", "shots": 4096}
        else:
            assert meta.liveness_mode == "cpu_progress"
            assert meta.hardware_provenance is None

    # Retired taxonomy_group value rejected
    with pytest.raises(ValidationError):
        SolverMetadata.model_validate(
            {
                "solver_name": "retired_group",
                "family": "hyb",
                "paradigm": "hybrid_prior",
                "taxonomy_group": "cross_paradigm",
                "track": "B",
                "uses_orthosteric_seed": False,
                "uses_external_ml": True,
            }
        )


def test_ml_dl_solver_metadata_and_track_a_guard() -> None:
    meta_ml = SolverMetadata(
        solver_name="passer_ranker",
        family="ml_pocket_ranker",
        paradigm="ml_dl",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=True,
        training_source="ASD_v4.10 (1,949 entries)",
        leakage_clean_targets=["T00", "T01", "T02"],
    )
    assert meta_ml.paradigm == "ml_dl"
    assert meta_ml.training_source == "ASD_v4.10 (1,949 entries)"
    assert meta_ml.leakage_clean_targets == ["T00", "T01", "T02"]

    meta_phys = SolverMetadata(
        solver_name="fpocket_cav",
        family="cavity_geometry",
        paradigm="classical_physics",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
    )
    assert meta_phys.training_source is None
    assert meta_phys.leakage_clean_targets is None

    with pytest.raises(ValidationError, match="uses_external_ml"):
        SolverMetadata(
            solver_name="illegal_track_a_ml",
            family="ml_pocket_ranker",
            paradigm="ml_dl",
            track="A",
            uses_orthosteric_seed=False,
            uses_external_ml=True,
            training_source="ASD",
        )


def test_eval_task_input_frozen_and_solver_output_validation() -> None:
    task = EvalTaskInput(
        target_id="T1",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        n_residues=100,
        orthosteric_keys=["A:1", "A:2"],
    )
    with pytest.raises(ValidationError):
        task.seed = 99  # type: ignore[misc]

    meta = SolverMetadata(
        solver_name="out_check",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )
    with pytest.raises(ValidationError, match="must match"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.5],
            metadata=meta,
        )

    with pytest.raises(ValidationError, match="finite"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.5, float("nan")],
            metadata=meta,
        )

    with pytest.raises(ValidationError, match="connectivity_matrix"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.5, 0.2],
            connectivity_matrix=np.zeros((3, 3)).tolist(),
            metadata=meta,
        )


def test_harness_version_and_report_defaults() -> None:
    assert EvalTaskInput.model_fields["beta"].default == 0.5
    assert EvaluationRunReport.model_fields["beta"].default == 0.5
    assert EvaluationRunReport.model_fields["harness_version"].default == HARNESS_VERSION
    assert EvaluationRunReport.model_fields["timeout_sec"].default == 7200.0
    assert EvaluationRunReport.model_fields["stall_timeout_sec"].default == 300.0
    assert ComparisonReport.model_fields["harness_version"].default == HARNESS_VERSION
    assert SpecificityReport.model_fields["harness_version"].default == HARNESS_VERSION
    assert TIMEOUT_FAILURE_STATUSES <= FAILED_STATUSES
    assert CRASH_FAILURE_STATUSES <= FAILED_STATUSES


def test_backwards_compatible_legacy_report_deserialization() -> None:
    legacy_run_payload: dict[str, Any] = {
        "harness_version": "0.2.0",
        "timestamp_utc": "2026-12-06T00:00:00Z",
        "git_commit_sha": "deadbeef",
        "git_dirty": False,
        "tier": "tier1_dev",
        "eval_mode": "full",
        "beta": 0.5,
        "seed": 42,
        "manifest_sha256": "abc123",
        "solver_metadata": {
            "solver_name": "legacy_fpocket",
            "family": "cavity_geometry",
            "paradigm": "classical_physics",
            "track": "B",
            "uses_orthosteric_seed": False,
            "uses_custom_graph": True,
            "uses_external_ml": False,
        },
        "n_targets_total": 1,
        "n_evaluated": 1,
        "n_blind": 0,
        "n_failed": 0,
        "aggregate_summary": {"overall": {"n": 1, "mean_pr_auc": 0.25}},
        "records": [
            {
                "target_id": "T00",
                "tier": "tier1_dev",
                "stratum": "preformed",
                "archetype": "compact_globular",
                "apo_pdb": "1A00",
                "resolution_tier": "R1",
                "b_factor_valid": True,
                "n_residues": 200,
                "status": "ok",
                "pr_auc": 0.25,
                "auroc": 0.72,
                "max_ji_top5": 0.40,
            }
        ],
    }
    parsed_run = EvaluationRunReport.model_validate_json(json.dumps(legacy_run_payload))
    assert parsed_run.harness_version == "0.2.0"
    assert parsed_run.solver_metadata.training_source is None
    assert parsed_run.solver_metadata.leakage_clean_targets is None

    legacy_cmp_payload: dict[str, Any] = {
        "harness_version": "0.2.0",
        "timestamp_utc": "2026-12-06T00:00:00Z",
        "tier": "tier1_dev",
        "eval_mode": "full",
        "manifest_sha256": "abc123",
        "baseline_path": "base.json",
        "candidate_paths": ["cand.json"],
        "leaderboard": [
            {
                "role": "baseline",
                "solver_name": "legacy_fpocket",
                "family": "cavity_geometry",
                "paradigm": "classical_physics",
                "track": "B",
                "mean_pr_auc": 0.25,
                "mean_auroc": 0.72,
                "mean_max_ji_top5": 0.40,
                "delta_pr_auc": 0.0,
                "delta_auroc": 0.0,
                "delta_max_ji_top5": 0.0,
                "n_failed": 0,
                "parity_status": "same_track_B",
                "verdict": "BASELINE",
            }
        ],
        "comparisons": [],
    }
    parsed_cmp = ComparisonReport.model_validate_json(json.dumps(legacy_cmp_payload))
    assert parsed_cmp.harness_version == "0.2.0"
    assert parsed_cmp.target_subset_applied is None
    assert "B (Physics)" in render_comparison_markdown(parsed_cmp)
