"""Unit tests for evalpipe.contract solver schemas, taxonomy validators, and v4.0.0 distillation."""

from __future__ import annotations

import json
import warnings
from collections import deque
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

import evalpipe.contract as contract_mod
from evalpipe import DATASET_VERSION, DISTILLED_SCHEMA_VERSION, HARNESS_VERSION, PROTOCOL_VERSION
from evalpipe.compare import render_comparison_markdown
from evalpipe.contract import (
    CRASH_FAILURE_STATUSES,
    FAILED_STATUSES,
    TIMEOUT_FAILURE_STATUSES,
    ComparisonReport,
    DistilledChampionPair,
    DistilledComparisonEntry,
    DistilledComparisonReport,
    DistilledControl2ASummary,
    DistilledCrossParadigmChampions,
    DistilledLeakageComparisonReport,
    DistilledMetricBlock,
    DistilledParadigmComparisonsReport,
    DistilledSolverSummary,
    DistilledSpecificityPanelReport,
    DistilledSpecificitySolverRow,
    DistilledZeroLeakageRow,
    EvalTaskInput,
    EvaluationRunReport,
    PairwiseComparisonResult,
    PreMeasurementArtifact,
    SolverMetadata,
    SolverOutput,
    SpecificityReport,
    SpecificityTargetRecord,
    TargetEvalRecord,
    _distill_metric_block,
    _extract_shots_from_provenance,
    distill_comparison_report,
    distill_control2a_records,
    distill_solver_summary,
    validate_external_predictions_provenance,
)
from evalpipe.models import ResolutionTier, TierManifest


def _minimal_classical_meta(name: str = "valid_solver", track: str = "A") -> SolverMetadata:
    return SolverMetadata(
        solver_name=name,
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track=track,  # type: ignore[arg-type]
        uses_orthosteric_seed=False,
    )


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
            training_source="ASD_v4.10",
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
        training_source="PDBbind_v2020",
    )
    assert meta_b.track == "B"
    assert meta_b.taxonomy_group == "hybrid"
    assert meta_b.hybrid_subtype == "H-CD"
    assert meta_b.training_source == "PDBbind_v2020"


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
    """MECE 5-Paradigm contract: all 12 HybridSubtypes, orthogonal quantum axes, gate ceilings, and anti-spoofing."""
    all_12_subtypes = (
        "H-CC",
        "H-CM",
        "H-CD",
        "H-MD",
        "H-CQ",
        "H-MQ",
        "H-DQ",
        "H-CMD",
        "H-CMQ",
        "H-CDQ",
        "H-MDQ",
        "H-CMDQ",
    )
    nisq_prov = {
        "backend_name": "ibm_brisbane",
        "shots_per_circuit": 4096,
        "n_qubits": 12,
        "n_1q_gates": 120,
        "n_2q_gates": 96,
        "depth_2q": 32,
        "gate_basis": "ecr_rz_sx",
        "platform": "superconducting",
        "f_est": 0.65,
    }
    for subtype in all_12_subtypes:
        has_q = "Q" in subtype
        has_ml = ("M" in subtype) or ("D" in subtype)
        meta = SolverMetadata(
            solver_name=f"solver_{subtype.lower().replace('-', '_')}",
            family="hybrid_test",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype=subtype,  # type: ignore[arg-type]
            track="C" if has_q else "B",
            uses_orthosteric_seed=False,
            uses_external_ml=has_ml,
            training_source="ASD_v4.10" if has_ml else None,
            liveness_mode="wall_clock" if has_q else "cpu_progress",
            quantum_execution_mode="noisy_simulator" if has_q else None,
            hardware_tier="5A_NISQ" if has_q else "classical_cpu_gpu",
            hardware_provenance=dict(nisq_prov) if has_q else None,
        )
        assert meta.hybrid_subtype == subtype
        assert meta.uses_external_ml is has_ml
        if has_q:
            assert meta.hardware_tier == "5A_NISQ"
            assert meta.quantum_execution_mode == "noisy_simulator"
        else:
            assert meta.hardware_tier == "classical_cpu_gpu"
            assert meta.quantum_execution_mode is None

    # All 8 QuantumExecutionMode values and MECE HardwareTiers
    valid_q_combos = [
        ("statevector", "5A_NISQ", nisq_prov),
        ("density_matrix", "5A_Mid_NISQ", {**nisq_prov, "n_2q_gates": 800, "depth_2q": 180}),
        (
            "tensor_network_qsim",
            "5B_Early_FTQC",
            {
                **nisq_prov,
                "n_2q_gates": 4500,
                "depth_2q": 600,
                "data_loading_2q_gates": 1500,
                "evolution_2q_gates": 3000,
            },
        ),
        (
            "subspace_reference_sim",
            "5B_Early_FTQC",
            {
                **nisq_prov,
                "n_2q_gates": 0,
                "depth_2q": 0,
                "data_loading_2q_gates": 0,
                "evolution_2q_gates": 0,
            },
        ),
        ("noisy_simulator", "5A_NISQ", nisq_prov),
        ("qpu_hardware", "analog_qpu", {"backend_name": "quera_aquila", "shots_per_circuit": 2000}),
        ("annealer", "annealer_qpu", {"backend_name": "dwave_advantage", "num_reads": 2000}),
        ("optical_cim_semiclassical", "annealer_qpu", {"backend_name": "ntt_cim", "shots": 2000}),
    ]
    for q_mode, hw_tier, prov in valid_q_combos:
        m = SolverMetadata(
            solver_name=f"q_{q_mode}",
            family="quantum_test",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode=q_mode,  # type: ignore[arg-type]
            hardware_tier=hw_tier,  # type: ignore[arg-type]
            hardware_provenance=prov,
        )
        assert m.quantum_execution_mode == q_mode
        assert m.hardware_tier == hw_tier

    # Opaque >2q unitary ban
    with pytest.raises(ValidationError, match="Opaque >2-qubit"):
        SolverMetadata(
            solver_name="opaque_cheat",
            family="quantum_test",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode="statevector",
            hardware_tier="5A_NISQ",
            hardware_provenance={**nisq_prov, "opaque_multi_qubit_unitary": True},
        )

    # MECE 5A_NISQ vs 5A_Mid_NISQ boundary enforcement
    with pytest.raises(ValidationError, match="5A_NISQ"):
        SolverMetadata(
            solver_name="over_5a",
            family="quantum_test",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode="statevector",
            hardware_tier="5A_NISQ",
            hardware_provenance={**nisq_prov, "n_2q_gates": 600},
        )
    with pytest.raises(ValidationError, match="MECE partition"):
        SolverMetadata(
            solver_name="under_mid",
            family="quantum_test",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode="statevector",
            hardware_tier="5A_Mid_NISQ",
            hardware_provenance=nisq_prov,
        )

    # Anti-spoofing guard: classical or deterministic statevector CANNOT request hardware_two_stage
    with pytest.raises(ValidationError, match="hardware_two_stage"):
        SolverMetadata(
            solver_name="spoof_classical",
            family="enm",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=False,
            invariance_mode="hardware_two_stage",
        )
    with pytest.raises(ValidationError, match="hardware_two_stage"):
        SolverMetadata(
            solver_name="spoof_sv",
            family="q",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode="statevector",
            hardware_tier="5A_NISQ",
            hardware_provenance=nisq_prov,
            invariance_mode="hardware_two_stage",
        )

    # Missing training_source rejected when uses_external_ml=True
    with pytest.raises(ValidationError, match="training_source"):
        SolverMetadata(
            solver_name="missing_src",
            family="gnn",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
        )

    # Retired 0.5.1 quantum labels are strictly rejected, and legacy migration shims are removed
    assert not hasattr(SolverMetadata, "from_legacy_051")
    assert not hasattr(contract_mod, "DETERMINISTIC_QUANTUM_MODES")
    with pytest.raises(ValidationError):
        SolverMetadata.model_validate(
            {
                "solver_name": "legacy_qpu",
                "family": "nisq",
                "paradigm": "hardware_nisq",
                "taxonomy_group": "hardware_nisq",
                "track": "C",
                "uses_orthosteric_seed": False,
            }
        )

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
                "training_source": "ASD",
            }
        )


def test_premeasurement_artifact_and_distillation_schema_validation() -> None:
    """Validate PreMeasurementArtifact invariants and Pydantic distillation helpers."""
    art = PreMeasurementArtifact(
        artifact_kind="hamiltonian_matrix",
        unit_keys=["B0", "B1"],
        quadratic_matrix=[[0.0, -0.5], [-0.5, 0.0]],
    )
    assert art.artifact_kind == "hamiltonian_matrix"
    with pytest.raises(ValidationError, match="non-finite"):
        PreMeasurementArtifact(
            artifact_kind="qubo_ising_model",
            unit_keys=["B0", "B1"],
            linear_terms=[1.0, float("nan")],
        )

    meta = SolverMetadata(
        solver_name="distill_gnn",
        family="gnn",
        paradigm="ml_dl",
        taxonomy_group="deep_learning",
        track="B",
        uses_orthosteric_seed=False,
        uses_custom_graph=True,
        uses_external_ml=True,
        uses_se3_canonicalization=True,
        raw_native_se3_drift=0.042,
        training_source="ASD_v4.10",
    )
    recs = [
        TargetEvalRecord(
            target_id="T0",
            tier="tier1_dev",
            stratum="preformed",
            archetype="compact_globular",
            apo_pdb="1AAA",
            resolution_tier="R1",
            b_factor_valid=True,
            n_residues=100,
            status="ok",
            runtime_sec=1.25,
            pr_auc=0.40,
            auroc=0.80,
            max_ji_top5=0.50,
            control2a={
                "p_primary": 0.01,
                "p_empirical": 0.20,
                "patch_z_score": 2.8,
                "z_score": 1.1,
                "patch_null_strategy": "single_patch_symmetry_preserving",
            },
        ),
        TargetEvalRecord(
            target_id="T1",
            tier="tier1_dev",
            stratum="cryptic",
            archetype="cryptic_rearranged",
            apo_pdb="1BBB",
            resolution_tier="R1",
            b_factor_valid=True,
            n_residues=120,
            status="ok",
            runtime_sec=1.75,
            pr_auc=0.20,
            auroc=0.70,
            max_ji_top5=0.30,
            control2a={
                "p_primary": 0.12,
                "p_empirical": 0.02,
                "patch_z_score": 0.9,
                "z_score": 2.4,
            },
        ),
    ]
    c2a_dist = distill_control2a_records(recs)
    assert c2a_dist.n_evaluated == 2
    assert c2a_dist.n_p_lt_005 == 1  # Strictly patch-level p_primary < 0.05!
    assert c2a_dist.n_p_residue_lt_005 == 1
    assert c2a_dist.mean_patch_z_score == pytest.approx(1.85)
    assert c2a_dist.mean_residue_z_score == pytest.approx(1.75)

    run_rep = EvaluationRunReport(
        timestamp_utc="2026-12-17T00:00:00Z",
        git_commit_sha="abc123",
        tier="tier1_dev",
        eval_mode="full",
        manifest_sha256="deadbeef",
        solver_metadata=meta,
        n_targets_total=2,
        n_evaluated=2,
        invariance_check={
            "passed": True,
            "invariance_mode": "strict_deterministic",
            "max_abs_score_drift": 1e-9,
            "max_abs_cmat_drift": 2e-9,
        },
        aggregate_summary={
            "overall": {
                "n": 2,
                "n_ok": 2,
                "completion_rate": 1.0,
                "mean_pr_auc": 0.30,
                "mean_auroc": 0.75,
            },
            "preformed": {"n": 1, "n_ok": 1, "completion_rate": 1.0, "mean_pr_auc": 0.40},
            "cryptic": {"n": 1, "n_ok": 1, "completion_rate": 1.0, "mean_pr_auc": 0.20},
        },
        records=recs,
    )
    d_solver = distill_solver_summary(run_rep)
    assert isinstance(d_solver, DistilledSolverSummary)
    assert d_solver.uses_se3_canonicalization is True
    assert d_solver.raw_native_se3_drift == pytest.approx(0.042)
    assert d_solver.invariance_max_cmat_drift == pytest.approx(2e-9)
    assert d_solver.control2a.n_p_lt_005 == 1

    cmp_rep = ComparisonReport(
        timestamp_utc="2026-12-17T00:00:00Z",
        tier="tier1_dev",
        eval_mode="full",
        manifest_sha256="deadbeef",
        baseline_solver="fpocket_volume",
        baseline_path="base.json",
        candidate_paths=["cand.json"],
        rank1_stability={"fpocket_volume": 0.2, "distill_gnn": 0.8},
        comparisons=[
            PairwiseComparisonResult(
                baseline_name="fpocket_volume",
                candidate_name="distill_gnn",
                baseline_track="B",
                candidate_track="B",
                parity_status="ml_vs_physics_warning",
                parity_comparable=True,
                n_paired_targets=10,
                n_family_tests=1,
                global_holm_family_size=55,
                global_p_holm_pr_auc=0.107,
                global_p_holm_auroc=0.22,
                holm_mathematically_infeasible=False,
                global_holm_mathematically_infeasible=True,
                mean_pr_auc_baseline=0.20,
                mean_pr_auc_candidate=0.35,
                delta_pr_auc=0.15,
                mean_auroc_baseline=0.65,
                mean_auroc_candidate=0.78,
                delta_auroc=0.13,
                mean_max_ji_top5_baseline=0.25,
                mean_max_ji_top5_candidate=0.45,
                delta_max_ji_top5=0.20,
                neutral_superiority_gate={"pr_auc_gate": {"passed": True, "p_holm": 0.002}},
                verdict="SUPERIOR",
            )
        ],
    )
    d_cmp = distill_comparison_report(cmp_rep)
    assert isinstance(d_cmp, DistilledComparisonReport)
    assert d_cmp.baseline_solver == "fpocket_volume"
    assert d_cmp.comparisons[0].pr_auc_gate["p_holm_global"] == pytest.approx(0.107)
    assert d_cmp.comparisons[0].global_holm_mathematically_infeasible is True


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

    meta = _minimal_classical_meta("out_check")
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


def test_strict_mece_quantum_backdoor_removal_and_distillation_regressions() -> None:
    """Enforce strict MECE quantum provenance rules, non-empty distillation baselines, and Holm family sizes."""
    # Legacy compat bypass flag must be rejected on new solvers
    with pytest.raises(ValidationError, match="legacy_051_compat"):
        SolverMetadata(
            solver_name="cheater_qpu",
            family="qpu",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode="annealer",
            hardware_tier="5A_NISQ",
            hardware_provenance={"legacy_051_compat": True},
        )

    # Zero-ML groups forbid uses_external_ml=True; split-brain taxonomy and malformed provenance rejected
    for bad_kwargs in (
        {
            "solver_name": "ml_classical",
            "family": "enm",
            "paradigm": "classical_physics",
            "taxonomy_group": "classical",
            "track": "B",
            "uses_orthosteric_seed": False,
            "uses_external_ml": True,
            "training_source": "ASD",
        },
        {
            "solver_name": "ml_hcc",
            "family": "hyb",
            "paradigm": "hybrid_prior",
            "taxonomy_group": "hybrid",
            "hybrid_subtype": "H-CC",
            "track": "B",
            "uses_orthosteric_seed": False,
            "uses_external_ml": True,
            "training_source": "ASD",
        },
        {
            "solver_name": "split_brain",
            "family": "enm",
            "paradigm": "quantum",
            "taxonomy_group": "classical",
            "track": "A",
            "uses_orthosteric_seed": False,
        },
        {
            "solver_name": "nan_neg_gates",
            "family": "qpu",
            "paradigm": "quantum",
            "taxonomy_group": "quantum",
            "track": "C",
            "uses_orthosteric_seed": False,
            "quantum_execution_mode": "statevector",
            "hardware_tier": "5A_NISQ",
            "hardware_provenance": {
                "n_qubits": -5,
                "n_1q_gates": -100,
                "n_2q_gates": -999,
                "depth_2q": -10,
                "gate_basis": "cx",
                "f_est": float("nan"),
            },
        },
        {
            "solver_name": "nan_fest_only",
            "family": "qpu",
            "paradigm": "quantum",
            "taxonomy_group": "quantum",
            "track": "C",
            "uses_orthosteric_seed": False,
            "quantum_execution_mode": "statevector",
            "hardware_tier": "5A_NISQ",
            "hardware_provenance": {
                "n_qubits": 6,
                "n_1q_gates": 20,
                "n_2q_gates": 12,
                "depth_2q": 6,
                "gate_basis": "cx",
                "f_est": float("nan"),
            },
        },
        {
            "solver_name": "sv_analog_bypass",
            "family": "qpu",
            "paradigm": "quantum",
            "taxonomy_group": "quantum",
            "track": "C",
            "uses_orthosteric_seed": False,
            "quantum_execution_mode": "statevector",
            "hardware_tier": "analog_qpu",
            "hardware_provenance": {},
        },
        {
            "solver_name": "bad_ftqc",
            "family": "qpu",
            "paradigm": "quantum",
            "taxonomy_group": "quantum",
            "track": "C",
            "uses_orthosteric_seed": False,
            "quantum_execution_mode": "statevector",
            "hardware_tier": "5B_Early_FTQC",
            "hardware_provenance": {
                "n_qubits": 10,
                "n_1q_gates": 100,
                "n_2q_gates": 5000,
                "depth_2q": 500,
                "gate_basis": "cx",
                "data_loading_2q_gates": -1,
                "evolution_2q_gates": "bogus",
            },
        },
    ):
        with pytest.raises(ValidationError):
            SolverMetadata(**bad_kwargs)

    # SolverOutput rejects duplicate residue_keys; TargetEvalRecord rejects non-finite runtime_sec
    valid_meta = _minimal_classical_meta("ok")
    with pytest.raises(ValidationError, match="unique keys"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:1"],
            residue_scores=[0.1, 0.2],
            metadata=valid_meta,
        )
    with pytest.raises(ValidationError, match="runtime_sec"):
        TargetEvalRecord(
            target_id="T1",
            tier="tier1_dev",
            stratum="preformed",
            archetype="compact_globular",
            apo_pdb="1AAA",
            resolution_tier="R1",
            b_factor_valid=True,
            n_residues=20,
            status="ok",
            runtime_sec=float("inf"),
        )

    # DistilledComparisonReport rejects empty/whitespace baseline_solver
    with pytest.raises(ValidationError, match="baseline_solver"):
        DistilledComparisonReport(baseline_solver="", n_family_tests=0)
    with pytest.raises(ValidationError, match="baseline_solver"):
        DistilledComparisonReport(baseline_solver="   ", n_family_tests=1)

    # distill_comparison_report preserves actual Holm family size (NOT len(comparisons))
    def _mk_comp(name: str, *, comparable: bool, n_fam: int) -> PairwiseComparisonResult:
        return PairwiseComparisonResult(
            baseline_name="base_a",
            candidate_name=name,
            baseline_track="A",
            candidate_track="A" if comparable else "B",
            parity_status="same_track_A" if comparable else "cross_track_warning",
            parity_comparable=comparable,
            n_paired_targets=12,
            n_family_tests=n_fam,
            mean_pr_auc_baseline=0.15,
            mean_pr_auc_candidate=0.30,
            delta_pr_auc=0.15,
            mean_auroc_baseline=0.65,
            mean_auroc_candidate=0.72,
            delta_auroc=0.07,
            mean_max_ji_top5_baseline=0.20,
            mean_max_ji_top5_candidate=0.35,
            delta_max_ji_top5=0.15,
            neutral_superiority_gate={"pr_auc_gate": {"passed": True, "p_holm": 0.01}},
            verdict="SUPERIOR" if comparable else "CROSS_TRACK_UNCOMPARABLE",
        )

    cmp_rep = ComparisonReport(
        timestamp_utc="2026-12-19T00:00:00Z",
        tier="tier1_dev",
        eval_mode="fast",
        manifest_sha256="abc",
        baseline_solver="base_a",
        baseline_path="base.json",
        candidate_paths=["c1.json", "c2.json"],
        comparisons=[
            _mk_comp("c1", comparable=True, n_fam=10),
            _mk_comp("c2", comparable=False, n_fam=10),
        ],
    )
    distilled = distill_comparison_report(cmp_rep)
    assert distilled.n_family_tests == 10

    cmp_rep_auto = cmp_rep.model_copy(
        update={
            "comparisons": [
                _mk_comp("c1", comparable=True, n_fam=1),
                _mk_comp("c2", comparable=False, n_fam=1),
            ]
        }
    )
    assert distill_comparison_report(cmp_rep_auto).n_family_tests == 1


def test_circuit_provenance_drift_and_distill_baseline_validation() -> None:
    """Validate compiled_circuit_spec mapping/ops, quantum tier provenance, raw SE(3) drift, and baseline fallback."""
    with pytest.raises(ValidationError, match="unique"):
        PreMeasurementArtifact(
            artifact_kind="compiled_circuit_spec",
            unit_keys=["A:1", "A:2"],
            logical_to_unit_map=["A:1", "A:1"],
            canonical_gate_ops=[{"gate": "rz", "qubits": [0], "params": [0.5]}],
        )
    with pytest.raises(ValidationError, match="members of unit_keys"):
        PreMeasurementArtifact(
            artifact_kind="compiled_circuit_spec",
            unit_keys=["A:1", "A:2"],
            logical_to_unit_map=["fake_0", "fake_1"],
            canonical_gate_ops=[{"gate": "rz", "qubits": [0], "params": [0.5]}],
        )
    for bad_q in (None, 0, "ab", [True], [-1], [99], [0, 0]):
        with pytest.raises(ValidationError):
            PreMeasurementArtifact(
                artifact_kind="compiled_circuit_spec",
                unit_keys=["A:1", "A:2"],
                canonical_gate_ops=[{"gate": "cx", "qubits": bad_q}],
            )
    for bad_p in (None, 0.5, "1.0", [True], ["nan"], [float("inf")]):
        with pytest.raises(ValidationError):
            PreMeasurementArtifact(
                artifact_kind="compiled_circuit_spec",
                unit_keys=["A:1", "A:2"],
                canonical_gate_ops=[{"gate": "rz", "qubits": [0], "params": bad_p}],
            )

    base_prov = {
        "n_qubits": 4,
        "n_1q_gates": 10,
        "n_2q_gates": 20,
        "depth_2q": 10,
        "gate_basis": ["rz", "sx", "x", "cx"],
        "platform": "superconducting",
        "backend_name": "sim_backend",
        "shots_per_circuit": 2048,
    }
    # opaque_multi_qubit_unitary rejects bool-like/truthy/non-False values
    for bad_opaque in (True, 1, np.bool_(True), "true"):
        with pytest.raises(ValidationError, match=r"opaque|Opaque"):
            SolverMetadata(
                solver_name="q_opaque",
                family="quantum",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                quantum_execution_mode="statevector",
                hardware_tier="5A_NISQ",
                hardware_provenance={**base_prov, "opaque_multi_qubit_unitary": bad_opaque},
            )
    # hardware_two_stage rejects whitespace / non-string backend_name
    for bad_be in ("   ", 123, ["sim"]):
        with pytest.raises(ValidationError, match="backend_name"):
            SolverMetadata(
                solver_name="q_bad_be",
                family="quantum",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                invariance_mode="hardware_two_stage",
                quantum_execution_mode="noisy_simulator",
                hardware_tier="5A_NISQ",
                hardware_provenance={**base_prov, "backend_name": bad_be},
            )
    # optical_cim_semiclassical rejected on gate-based tiers
    for gate_tier, prov_t in (
        ("5A_NISQ", base_prov),
        ("5A_Mid_NISQ", {**base_prov, "n_2q_gates": 500, "depth_2q": 150}),
        (
            "5B_Early_FTQC",
            {
                **base_prov,
                "n_2q_gates": 3000,
                "data_loading_2q_gates": 1000,
                "evolution_2q_gates": 2000,
            },
        ),
    ):
        with pytest.raises(ValidationError, match="annealer_qpu"):
            SolverMetadata(
                solver_name="q_cim_bad_tier",
                family="quantum",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                quantum_execution_mode="optical_cim_semiclassical",
                hardware_tier=gate_tier,
                hardware_provenance=prov_t,
            )

    # raw_native_se3_drift rejects NaN, Inf, negative, and bool
    for bad_drift in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(ValidationError, match="raw_native_se3_drift"):
            SolverMetadata(
                solver_name="drift_bad",
                family="f",
                paradigm="classical_physics",
                taxonomy_group="classical",
                track="A",
                uses_orthosteric_seed=False,
                uses_se3_canonicalization=True,
                raw_native_se3_drift=bad_drift,  # type: ignore[arg-type]
            )

    # distill_comparison_report strips whitespace baseline_solver and falls back to leaderboard
    rep_ws = ComparisonReport(
        timestamp_utc="2026-12-19T00:00:00Z",
        tier="tier1_dev",
        eval_mode="fast",
        manifest_sha256="abc",
        baseline_solver="   ",
        baseline_path="base.json",
        candidate_paths=[],
        leaderboard=[{"solver_name": "real_base"}],
        comparisons=[],
    )
    assert distill_comparison_report(rep_ws).baseline_solver == "real_base"


def test_provenance_rejects_nonfinite_shots_np_bool_and_noninteger_float32() -> None:
    """Reject non-finite shots via ValidationError, np.bool_ on numeric fields, and non-integer float32."""
    for bad_shots in (
        float("inf"),
        float("-inf"),
        float("nan"),
        np.float32(np.inf),
        np.bool_(True),
        np.float32(1000.5),
    ):
        assert _extract_shots_from_provenance({"shots_per_circuit": bad_shots}) == 0
        with pytest.raises(ValidationError):
            SolverMetadata(
                solver_name="q_bad_shots",
                family="q",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                quantum_execution_mode="annealer",
                hardware_tier="annealer_qpu",
                invariance_mode="hardware_two_stage",
                hardware_provenance={"backend_name": "dw", "num_reads": bad_shots},
            )

    # Valid exact integer float32 still parses cleanly
    assert _extract_shots_from_provenance({"shots_per_circuit": np.float32(2000.0)}) == 2000

    # np.bool_ rejected on f_est and integer gate provenance fields
    with pytest.raises(ValidationError, match="f_est"):
        SolverMetadata(
            solver_name="q_npb_fest",
            family="q",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode="statevector",
            hardware_tier="5A_NISQ",
            hardware_provenance={
                "n_qubits": 4,
                "n_1q_gates": 10,
                "n_2q_gates": 5,
                "depth_2q": 3,
                "gate_basis": "cx",
                "f_est": np.bool_(True),
            },
        )

    for bad_q_int in (np.bool_(True), np.float32(4.5), float("inf")):
        with pytest.raises(ValidationError, match="n_qubits"):
            SolverMetadata(
                solver_name="q_bad_nq",
                family="q",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                quantum_execution_mode="statevector",
                hardware_tier="5A_NISQ",
                hardware_provenance={
                    "n_qubits": bad_q_int,
                    "n_1q_gates": 10,
                    "n_2q_gates": 5,
                    "depth_2q": 3,
                    "gate_basis": "cx",
                },
            )


def test_strict_block_assignments_scores_runtime_and_gate_ops_validation() -> None:
    """Validate strict int64 block_assignments, non-empty gate_ops, and non-bool scores/runtime."""
    meta = _minimal_classical_meta("strict_blocks")

    for bad_blocks in (
        [True, False, True],
        [np.bool_(True), 0, 1],
        np.array([True, False, True], dtype=bool),
        [0.0, 1.0, 2.0],
        ["0", "1", "2"],
        [2**63, 0, 1],
        [-(2**63) - 1, 0, 1],
    ):
        with pytest.raises(ValidationError):
            SolverOutput(
                target_id="T1",
                residue_keys=["A:1", "A:2", "A:3"],
                residue_scores=[0.1, 0.2, 0.3],
                block_assignments=bad_blocks,  # type: ignore[arg-type]
                metadata=meta,
            )

    with pytest.raises(ValidationError):
        SolverOutput.model_validate_json(
            json.dumps(
                {
                    "target_id": "T1",
                    "residue_keys": ["A:1", "A:2"],
                    "residue_scores": [0.1, 0.2],
                    "block_assignments": [True, False],
                    "metadata": meta.model_dump(),
                }
            )
        )

    # Valid int64 boundary & numpy int64 array still accepted
    ok_out = SolverOutput(
        target_id="T1",
        residue_keys=["A:1", "A:2", "A:3"],
        residue_scores=[0.1, 0.2, 0.3],
        block_assignments=np.array([-(1 << 63), 0, (1 << 63) - 1], dtype=np.int64),  # type: ignore[arg-type]
        metadata=meta,
    )
    assert ok_out.block_assignments == [-(1 << 63), 0, (1 << 63) - 1]

    # PreMeasurementArtifact.canonical_gate_ops rejects empty/non-str gate and empty qubits
    for bad_op in (
        {"gate": "", "qubits": [0]},
        {"gate": "   ", "qubits": [0]},
        {"gate": None, "qubits": [0]},
        {"gate": 123, "qubits": [0]},
        {"gate": "H", "qubits": []},
    ):
        with pytest.raises(ValidationError):
            PreMeasurementArtifact(
                artifact_kind="compiled_circuit_spec",
                unit_keys=["A:1", "A:2"],
                canonical_gate_ops=[bad_op],
            )

    # SolverOutput rejects bool/np.bool_ in residue_scores and runtime_sec
    for bad_scores in ([True, False], [0.1, np.bool_(False)], np.array([True, False], dtype=bool)):
        with pytest.raises(ValidationError, match="residue_scores"):
            SolverOutput(
                target_id="T1",
                residue_keys=["A:1", "A:2"],
                residue_scores=bad_scores,  # type: ignore[arg-type]
                metadata=meta,
            )
    for bad_rt in (True, False, np.bool_(True)):
        with pytest.raises(ValidationError, match="runtime_sec"):
            SolverOutput(
                target_id="T1",
                residue_keys=["A:1", "A:2"],
                residue_scores=[0.1, 0.2],
                metadata=meta,
                runtime_sec=bad_rt,  # type: ignore[arg-type]
            )


def test_contract_models_reject_bool_numerics_and_nonfinite_beta() -> None:
    """Reject bool/np.bool_ on numeric tensors/metadata fields and non-finite beta in run reports."""
    meta = _minimal_classical_meta("bool_check")

    for bad_cmat in (
        [[False, True], [True, False]],
        [[0.0, np.bool_(True)], [np.bool_(True), 0.0]],
        np.array([[False, True], [True, False]], dtype=bool),
    ):
        with pytest.raises(ValidationError, match="connectivity_matrix"):
            SolverOutput(
                target_id="T1",
                residue_keys=["A:1", "A:2"],
                residue_scores=[0.1, 0.2],
                connectivity_matrix=bad_cmat,  # type: ignore[arg-type]
                metadata=meta,
            )

    with pytest.raises(ValidationError, match="linear_terms"):
        PreMeasurementArtifact(
            artifact_kind="qubo_ising_model",
            unit_keys=["A:1", "A:2"],
            linear_terms=[True, False],  # type: ignore[list-item]
        )
    with pytest.raises(ValidationError, match="quadratic_matrix"):
        PreMeasurementArtifact(
            artifact_kind="hamiltonian_matrix",
            unit_keys=["A:1", "A:2"],
            quadratic_matrix=[[False, True], [True, False]],  # type: ignore[list-item]
        )
    with pytest.raises(ValidationError, match="jump_diagonal"):
        PreMeasurementArtifact(
            artifact_kind="hamiltonian_matrix",
            unit_keys=["A:1", "A:2"],
            quadratic_matrix=[[0.0, 1.0], [1.0, 0.0]],
            jump_diagonal=[True, 0.5],  # type: ignore[list-item]
        )
    with pytest.raises(ValidationError, match="ideal_scores"):
        PreMeasurementArtifact(
            artifact_kind="ideal_expectation",
            unit_keys=["A:1", "A:2"],
            ideal_scores=np.array([True, False], dtype=bool),  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="ideal_connectivity_matrix"):
        PreMeasurementArtifact(
            artifact_kind="ideal_expectation",
            unit_keys=["A:1", "A:2"],
            ideal_scores=[0.1, 0.2],
            ideal_connectivity_matrix=[[False, True], [True, False]],  # type: ignore[list-item]
        )

    with pytest.raises(ValidationError, match="coarsening_k_blocks"):
        SolverMetadata(
            solver_name="kbool_check",
            family="test",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=False,
            coarsening_k_blocks=True,  # type: ignore[arg-type]
        )

    for bad_beta in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValidationError, match="beta"):
            EvaluationRunReport(
                timestamp_utc="2026-12-20T00:00:00Z",
                git_commit_sha="deadbeef",
                tier="tier1_dev",
                eval_mode="fast",
                beta=bad_beta,  # type: ignore[arg-type]
                seed=42,
                manifest_sha256="abc",
                solver_metadata=meta,
                n_targets_total=0,
                n_evaluated=0,
                records=[],
            )


def test_report_models_enforce_finiteness_nonbool_iterables_and_overflow_safety() -> None:
    """Enforce finiteness, non-bool iterables (deque/generator), and big-int overflow conversion."""
    meta = _minimal_classical_meta("finiteness_check")

    base_rec = dict(
        target_id="T1",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        apo_pdb="1AAA",
        resolution_tier="R1",
        b_factor_valid=True,
        n_residues=20,
        status="ok",
    )
    for field_name, bad_val in (
        ("runtime_sec", True),
        ("runtime_sec", np.bool_(False)),
        ("max_ji_top5", float("nan")),
        ("pr_auc", float("inf")),
        ("auroc", float("-inf")),
        ("pi_p", float("nan")),
        ("ef_5pct", True),
        ("dca_min", float("nan")),
    ):
        with pytest.raises(ValidationError):
            TargetEvalRecord(**base_rec, **{field_name: bad_val})  # type: ignore[arg-type]

    base_spec_rec = dict(
        target_id="T1",
        cohort="positive",
        tier="tier1_dev",
        n_residues=20,
        n_surface_eligible=15,
        status="ok",
    )
    for field_name, bad_val in (
        ("runtime_sec", True),
        ("z_spatial", float("nan")),
        ("top1_score", float("inf")),
        ("perm_sd", True),
    ):
        with pytest.raises(ValidationError):
            SpecificityTargetRecord(**base_spec_rec, **{field_name: bad_val})  # type: ignore[arg-type]

    base_run = dict(
        timestamp_utc="2026-12-20T00:00:00Z",
        git_commit_sha="0" * 40,
        tier="tier1_dev",
        eval_mode="fast",
        beta=0.5,
        seed=42,
        manifest_sha256="abc",
        solver_metadata=meta,
        n_targets_total=0,
        n_evaluated=0,
        records=[],
    )
    for bad_kw in (
        {"timeout_sec": "nan"},
        {"stall_timeout_sec": "inf"},
        {"timeout_sec": -5.0},
        {"stall_timeout_sec": 0.0},
        {"seed": True},
        {"seed": np.bool_(False)},
    ):
        with pytest.raises(ValidationError):
            EvaluationRunReport(**{**base_run, **bad_kw})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        SpecificityReport(
            timestamp_utc="2026-12-20T00:00:00Z",
            git_commit_sha="0" * 40,
            positive_manifest_sha256="a",
            negative_manifest_sha256="b",
            seed=True,  # type: ignore[arg-type]
            solver_metadata=meta,
            status="ok",
        )

    base_cmp = dict(
        baseline_name="b",
        candidate_name="c",
        baseline_track="A",
        candidate_track="A",
        parity_status="same_track_A",
        parity_comparable=True,
        n_paired_targets=5,
        mean_pr_auc_baseline=0.2,
        mean_pr_auc_candidate=0.4,
        delta_pr_auc=0.2,
        mean_auroc_baseline=0.6,
        mean_auroc_candidate=0.7,
        delta_auroc=0.1,
        mean_max_ji_top5_baseline=0.2,
        mean_max_ji_top5_candidate=0.4,
        delta_max_ji_top5=0.2,
        neutral_superiority_gate={},
        verdict="SUPERIOR",
    )
    with pytest.raises(ValidationError):
        PairwiseComparisonResult(**{**base_cmp, "mean_max_ji_top5_candidate": float("nan")})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PairwiseComparisonResult(**{**base_cmp, "bayesian_signed_rank": {"p_rope": float("nan")}})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ComparisonReport(
            timestamp_utc="2026-12-20T00:00:00Z",
            tier="tier1_dev",
            eval_mode="fast",
            manifest_sha256="abc",
            baseline_solver="b",
            baseline_path="b.json",
            candidate_paths=["c.json"],
            rank1_stability={"b": float("nan")},
        )
    with pytest.raises(ValidationError):
        DistilledComparisonEntry(
            baseline_name="b",
            candidate_name="c",
            parity_status="same_track_A",
            parity_comparable=True,
            n_paired_targets=5,
            n_family_tests=1,
            mean_pr_auc_baseline=0.2,
            mean_pr_auc_candidate=0.4,
            delta_pr_auc=0.2,
            mean_auroc_baseline=0.6,
            mean_auroc_candidate=0.7,
            delta_auroc=0.1,
            mean_max_ji_top5_baseline=0.2,
            mean_max_ji_top5_candidate=float("nan"),
            delta_max_ji_top5=0.2,
            verdict="SUPERIOR",
            pr_auc_gate={},
            auroc_gate={},
        )
    with pytest.raises(ValidationError):
        DistilledComparisonReport(
            baseline_solver="b",
            n_family_tests=1,
            rank1_stability={"b": True},  # type: ignore[dict-item]
        )

    # Iterable bool traversal (deque & generator) + PreMeasurementArtifact 10**400 OverflowError -> ValidationError
    for bad_iter in (deque([True, False]), (x for x in (True, False))):
        with pytest.raises(ValidationError, match="residue_scores"):
            SolverOutput(
                target_id="T1",
                residue_keys=["A:1", "A:2"],
                residue_scores=bad_iter,  # type: ignore[arg-type]
                metadata=meta,
            )
    with pytest.raises(ValidationError, match="linear_terms"):
        PreMeasurementArtifact(
            artifact_kind="qubo_ising_model",
            unit_keys=["A:1", "A:2"],
            linear_terms=deque([True, False]),  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="gate parameter"):
        PreMeasurementArtifact(
            artifact_kind="compiled_circuit_spec",
            unit_keys=["A:1"],
            canonical_gate_ops=[{"gate": "rz", "qubits": [0], "params": [10**400]}],
        )


def test_distillation_finiteness_validators_and_ion_platform_word_boundary() -> None:
    """Validate finiteness/non-bool guards on distilled models and word-boundary ion platform matching."""
    with pytest.raises(ValidationError):
        DistilledMetricBlock(completion_rate=float("nan"))
    with pytest.raises(ValidationError):
        DistilledMetricBlock(mean_pr_auc=float("inf"))
    with pytest.raises(ValidationError):
        DistilledMetricBlock(median_runtime_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DistilledControl2ASummary(mean_patch_z_score=float("nan"))
    with pytest.raises(ValidationError):
        DistilledControl2ASummary(median_p_primary=True)  # type: ignore[arg-type]

    blk_ok = _distill_metric_block(
        {
            "completion_rate": float("nan"),
            "median_runtime_sec": float("inf"),
            "mean_runtime_sec": float("-inf"),
            "mean_pr_auc": float("nan"),
        }
    )
    assert blk_ok.completion_rate == 0.0
    assert blk_ok.median_runtime_sec == 0.0
    assert blk_ok.mean_runtime_sec == 0.0
    assert blk_ok.mean_pr_auc is None

    for bad_kw in (
        {"runtime_total_s": float("nan")},
        {"mean_pr_auc": float("inf")},
        {"raw_native_se3_drift": True},
        {"invariance_max_drift": float("nan")},
        {"invariance_max_cmat_drift": float("-inf")},
    ):
        with pytest.raises(ValidationError):
            DistilledSolverSummary(
                solver_name="s",
                taxonomy_group="classical",
                track="A",
                family="f",
                uses_external_ml=False,
                uses_custom_graph=False,
                consumes_canonical_graph=True,
                uses_orthosteric_seed=False,
                r3_policy="native_ca",
                n_evaluated=1,
                n_failed=0,
                overall=blk_ok,
                preformed=blk_ok,
                cryptic=blk_ok,
                control2a=DistilledControl2ASummary(),
                **bad_kw,  # type: ignore[arg-type]
            )

    # Word-boundary ion regex avoids misclassifying non-ion platforms containing 'ion' substring
    for non_ion_platform in (
        "superconducting_simulation",
        "superconducting_emulation",
        "neutral_atom_calibration",
        "photonic_fusion",
    ):
        meta_ok = SolverMetadata(
            solver_name="q_non_ion",
            family="qaoa",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            quantum_execution_mode="noisy_simulator",
            hardware_tier="5A_NISQ",
            hardware_provenance={
                "backend_name": "sim_backend",
                "platform": non_ion_platform,
                "shots_per_circuit": 4096,
                "n_qubits": 10,
                "n_1q_gates": 200,
                "n_2q_gates": 250,
                "depth_2q": 80,
                "gate_basis": "ecr_rz_sx",
            },
        )
        assert meta_ok.hardware_tier == "5A_NISQ"

    for ion_platform in ("trapped_ion", "ion_trap", "ionq_aria", "quantinuum_h1", "ion"):
        with pytest.raises(ValidationError, match="5A_NISQ"):
            SolverMetadata(
                solver_name="q_ion",
                family="qaoa",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                quantum_execution_mode="noisy_simulator",
                hardware_tier="5A_NISQ",
                hardware_provenance={
                    "backend_name": "ion_backend",
                    "platform": ion_platform,
                    "shots_per_circuit": 4096,
                    "n_qubits": 10,
                    "n_1q_gates": 200,
                    "n_2q_gates": 250,
                    "depth_2q": 80,
                    "gate_basis": "ms_rz",
                },
            )


def test_contract_models_reject_duplicate_json_keys_and_bool_integers() -> None:
    """Enforce duplicate JSON key rejection (including UTF-8 BOM), non-bool ints, and bool-safe Control 2A."""
    meta_ok = _minimal_classical_meta("s")

    for cls, payload in (
        (
            ComparisonReport,
            {
                "timestamp_utc": "2026-01-01T00:00:00Z",
                "tier": "tier1_dev",
                "eval_mode": "fast",
                "manifest_sha256": "abc",
                "baseline_path": "a.json",
                "candidate_paths": ["b.json"],
            },
        ),
        (
            SpecificityReport,
            {
                "timestamp_utc": "2026-01-01T00:00:00Z",
                "git_commit_sha": "abc",
                "positive_manifest_sha256": "p",
                "negative_manifest_sha256": "n",
                "solver_metadata": meta_ok.model_dump(),
                "status": "ok",
            },
        ),
        (DistilledComparisonReport, {"baseline_solver": "base", "n_family_tests": 1}),
        (
            TierManifest,
            {"tier": "tier1_dev", "created_utc": "2026-01-01T00:00:00Z", "n_entries": 0, "entries": []},
        ),
    ):
        raw_j = json.dumps(payload)
        first_k = next(iter(payload.keys()))
        dup_j = raw_j[:-1] + f', "{first_k}": {json.dumps(payload[first_k])}}}'
        with pytest.raises(ValueError, match="Duplicate JSON object key"):
            cls.model_validate_json(dup_j)
        with pytest.raises(ValueError, match="Duplicate JSON object key"):
            cls.model_validate_json("\ufeff" + dup_j)
        with pytest.raises(ValueError, match="Duplicate JSON object key"):
            cls.model_validate_json(b"\xef\xbb\xbf" + dup_j.encode("utf-8"))

    # Strict non-bool validation on integer fields across contract models
    with pytest.raises(ValidationError):
        TargetEvalRecord(
            target_id="T1",
            tier="tier1_dev",
            stratum="preformed",
            archetype="compact_globular",
            apo_pdb="1ABC",
            resolution_tier="R1",
            b_factor_valid=True,
            n_residues=True,  # type: ignore[arg-type]
            status="ok",
        )
    with pytest.raises(ValidationError):
        EvaluationRunReport(
            timestamp_utc="2026-01-01T00:00:00Z",
            git_commit_sha="x",
            tier="tier1_dev",
            eval_mode="fast",
            manifest_sha256="x",
            solver_metadata=meta_ok,
            n_targets_total=True,  # type: ignore[arg-type]
            n_evaluated=1,
        )
    with pytest.raises(ValidationError):
        SpecificityTargetRecord(
            target_id="T1",
            cohort="positive",
            tier="tier1_dev",
            n_residues=True,  # type: ignore[arg-type]
            n_surface_eligible=5,
            status="ok",
        )
    with pytest.raises(ValidationError):
        SpecificityReport(
            timestamp_utc="2026-01-01T00:00:00Z",
            git_commit_sha="x",
            positive_manifest_sha256="p",
            negative_manifest_sha256="n",
            solver_metadata=meta_ok,
            status="ok",
            n_positive_total=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        DistilledControl2ASummary(n_evaluated=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DistilledMetricBlock(n=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DistilledComparisonReport(baseline_solver="b", n_family_tests=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        EvalTaskInput(
            target_id="T1",
            tier="tier1_dev",
            stratum="preformed",
            archetype="compact_globular",
            resolution_tier="R1",
            b_factor_valid=True,
            n_residues=True,  # type: ignore[arg-type]
            orthosteric_keys=[],
        )
    with pytest.raises(ValidationError):
        PairwiseComparisonResult(
            baseline_name="a",
            candidate_name="b",
            baseline_track="A",
            candidate_track="A",
            parity_status="same_track_A",
            parity_comparable=True,
            n_paired_targets=True,  # type: ignore[arg-type]
            mean_pr_auc_baseline=0.1,
            mean_pr_auc_candidate=0.2,
            delta_pr_auc=0.1,
            mean_auroc_baseline=0.5,
            mean_auroc_candidate=0.6,
            delta_auroc=0.1,
            mean_max_ji_top5_baseline=0.1,
            mean_max_ji_top5_candidate=0.2,
            delta_max_ji_top5=0.1,
            neutral_superiority_gate={},
            verdict="NOT_SUPERIOR",
        )
    with pytest.raises(ValidationError):
        DistilledComparisonEntry(
            baseline_name="a",
            candidate_name="b",
            parity_status="same_track_A",
            parity_comparable=True,
            n_paired_targets=True,  # type: ignore[arg-type]
            n_family_tests=1,
            mean_pr_auc_baseline=0.1,
            mean_pr_auc_candidate=0.2,
            delta_pr_auc=0.1,
            mean_auroc_baseline=0.5,
            mean_auroc_candidate=0.6,
            delta_auroc=0.1,
            mean_max_ji_top5_baseline=0.1,
            mean_max_ji_top5_candidate=0.2,
            delta_max_ji_top5=0.1,
            verdict="NOT_SUPERIOR",
            pr_auc_gate={},
            auroc_gate={},
        )
    blk_ok = DistilledMetricBlock(n=1, n_ok=1, n_failed=0)
    with pytest.raises(ValidationError):
        DistilledSolverSummary(
            solver_name="s",
            taxonomy_group="classical",
            track="A",
            family="f",
            uses_external_ml=False,
            uses_custom_graph=False,
            consumes_canonical_graph=True,
            uses_orthosteric_seed=False,
            r3_policy="native_ca",
            n_evaluated=True,  # type: ignore[arg-type]
            n_failed=0,
            overall=blk_ok,
            preformed=blk_ok,
            cryptic=blk_ok,
            control2a=DistilledControl2ASummary(),
        )

    # distill_control2a_records ignores bool values in control2a dicts
    rec_bool = TargetEvalRecord(
        target_id="T1",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        apo_pdb="1ABC",
        resolution_tier="R1",
        b_factor_valid=True,
        n_residues=10,
        status="ok",
        control2a={"p_primary": True, "patch_z_score": True, "z_score": False, "p_empirical": False},
    )
    summary_c2a = distill_control2a_records([rec_bool])
    assert summary_c2a.n_evaluated == 0
    assert summary_c2a.n_p_lt_005 == 0
    assert summary_c2a.n_p_residue_lt_005 == 0
    assert summary_c2a.mean_patch_z_score is None
    assert summary_c2a.median_patch_z_score is None
    assert summary_c2a.mean_residue_z_score is None
    assert summary_c2a.median_p_primary is None


def test_solver_output_and_artifact_reject_complex_and_enforce_record_bounds() -> None:
    """Reject complex-valued arrays/scalars without ComplexWarning and bound primary TargetEvalRecord metrics."""
    meta = _minimal_classical_meta("complex_guard", track="B")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValidationError, match="complex"):
            SolverOutput(
                target_id="t1",
                residue_keys=["A:1", "A:2"],
                residue_scores=np.array([1.0 + 99j, 2.0 - 88j]),  # type: ignore[arg-type]
                metadata=meta,
            )
        with pytest.raises(ValidationError, match="complex"):
            SolverOutput(
                target_id="t1",
                residue_keys=["A:1", "A:2"],
                residue_scores=[1.0, 2.0],
                connectivity_matrix=np.array([[0 + 5j, 1 + 7j], [1 - 7j, 0 + 5j]]),  # type: ignore[arg-type]
                metadata=meta,
            )
        with pytest.raises(ValidationError, match="complex"):
            SolverOutput(
                target_id="t1",
                residue_keys=["A:1", "A:2"],
                residue_scores=[1.0, 2.0],
                runtime_sec=1.0 + 2j,  # type: ignore[arg-type]
                metadata=meta,
            )
        with pytest.raises(ValidationError, match="complex"):
            PreMeasurementArtifact(
                artifact_kind="hamiltonian_matrix",
                unit_keys=["A:1", "A:2"],
                linear_terms=np.array([1.0 + 5j, 2.0 + 6j]),  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError, match="complex"):
            PreMeasurementArtifact(
                artifact_kind="hamiltonian_matrix",
                unit_keys=["A:1", "A:2"],
                quadratic_matrix=np.array([[0 + 1j, 1 + 9j], [1 - 9j, 0 + 1j]]),  # type: ignore[arg-type]
            )
    assert not caught

    base_rec: dict[str, Any] = {
        "target_id": "T1",
        "tier": "tier1_dev",
        "stratum": "preformed",
        "archetype": "compact_globular",
        "apo_pdb": "1ABC",
        "resolution_tier": "R1",
        "b_factor_valid": True,
        "n_residues": 10,
        "status": "ok",
    }
    for bad_kw in (
        {"pr_auc": 5.0},
        {"pr_auc": -0.1},
        {"auroc": -2.0},
        {"auroc": 1.1},
        {"max_ji_top5": 1.5},
        {"max_ji_top5": -0.01},
        {"pi_p": 1.2},
        {"pi_p": -0.1},
    ):
        with pytest.raises(ValidationError, match=r"\[0\.0, 1\.0\]"):
            TargetEvalRecord(**{**base_rec, **bad_kw})
    ok_rec = TargetEvalRecord(**{**base_rec, "pr_auc": 0.0, "auroc": 1.0, "max_ji_top5": 0.5, "pi_p": 0.1})
    assert ok_rec.auroc == 1.0


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"oracle_ceiling_max_ji": 1.5},
        {"oracle_ceiling_max_ji": -0.1},
        {"symmetry_collapsed_max_ji_top5": 2.0},
        {"native_pocket_max_ji_top5": -0.5},
        {"coarse_oracle_ceiling_pr_auc": 1.5},
        {"block_rank_recall_at_5": 1.5},
        {"ef_5pct": -1.0},
        {"ef_10pct": -2.0},
        {"dca_min": -1.0},
        {"dcc_min": -1.0},
        {"n_residues": -5},
        {"n_distal_eligible": -5},
        {"n_allosteric_distal": -5},
        {"n_residues": 10, "n_distal_eligible": 15},
        {"n_residues": 10, "n_distal_eligible": 6, "n_allosteric_distal": 8},
    ],
)
def test_target_eval_record_domain_and_cross_field_bounds(bad_kw: dict[str, Any]) -> None:
    """TargetEvalRecord enforces domain bounds and n_allosteric_distal <= n_distal_eligible <= n_residues."""
    base_rec: dict[str, Any] = {
        "target_id": "T1",
        "tier": "tier1_dev",
        "stratum": "preformed",
        "archetype": "compact_globular",
        "apo_pdb": "1ABC",
        "resolution_tier": "R1",
        "b_factor_valid": True,
        "n_residues": 0,
        "status": "ok",
    }
    assert TargetEvalRecord(**base_rec).n_residues == 0
    with pytest.raises(ValidationError):
        TargetEvalRecord(**{**base_rec, **bad_kw})


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"beta": 0.0},
        {"beta": -0.5},
        {"n_targets_total": -1},
        {"n_evaluated": -1},
        {"n_blind": -1},
        {"n_failed": -1},
    ],
)
def test_evaluation_run_report_domain_bounds(bad_kw: dict[str, Any]) -> None:
    """EvaluationRunReport enforces positive beta and non-negative target counts."""
    base_run: dict[str, Any] = {
        "timestamp_utc": "2026-12-20T00:00:00Z",
        "git_commit_sha": "0" * 40,
        "tier": "tier1_dev",
        "eval_mode": "fast",
        "beta": 0.5,
        "seed": 42,
        "manifest_sha256": "abc",
        "solver_metadata": _minimal_classical_meta("bounds_run"),
        "n_targets_total": 0,
        "n_evaluated": 0,
    }
    with pytest.raises(ValidationError):
        EvaluationRunReport(**{**base_run, **bad_kw})


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"n_residues": -1},
        {"n_surface_eligible": -1},
        {"n_spatial_permutations": -1},
        {"perm_sd": -0.1},
    ],
)
def test_specificity_target_record_domain_bounds(bad_kw: dict[str, Any]) -> None:
    """SpecificityTargetRecord enforces non-negative counts and permutation SD."""
    base_str: dict[str, Any] = {
        "target_id": "T1",
        "cohort": "positive",
        "tier": "tier1_dev",
        "n_residues": 20,
        "n_surface_eligible": 15,
        "status": "ok",
    }
    with pytest.raises(ValidationError):
        SpecificityTargetRecord(**{**base_str, **bad_kw})


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"beta": 0.0},
        {"beta": -0.5},
        {"n_spatial_permutations": -1},
        {"n_positive_total": -1},
        {"n_negative_total": -1},
        {"n_false_alarms": -1},
        {"z_spatial_sep_auroc": 1.5},
        {"size_residualized_sep_auroc": -0.2},
        {"h_star_annular_sep_auroc": 1.1},
        {"adaptive_far": 1.5},
        {"adaptive_far_annular": -0.1},
        {"size_ols_r_squared": 1.5},
        {"z_spatial_size_ols_r_squared": -0.5},
    ],
)
def test_specificity_report_domain_bounds(bad_kw: dict[str, Any]) -> None:
    """SpecificityReport enforces positive beta, non-negative counts, and [0, 1] AUROC/FAR/R^2 bounds."""
    base_sr: dict[str, Any] = {
        "timestamp_utc": "2026-12-20T00:00:00Z",
        "git_commit_sha": "0" * 40,
        "positive_manifest_sha256": "a",
        "negative_manifest_sha256": "b",
        "solver_metadata": _minimal_classical_meta("bounds_spec"),
        "status": "ok",
    }
    with pytest.raises(ValidationError):
        SpecificityReport(**{**base_sr, **bad_kw})


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"n_residues": -1},
        {"beta": 0.0},
        {"beta": -1.0},
    ],
)
def test_eval_task_input_domain_bounds(bad_kw: dict[str, Any]) -> None:
    """EvalTaskInput enforces non-negative n_residues and positive beta."""
    base_task: dict[str, Any] = {
        "target_id": "T1",
        "tier": "tier1_dev",
        "stratum": "preformed",
        "archetype": "compact_globular",
        "resolution_tier": ResolutionTier.R1,
        "b_factor_valid": True,
        "n_residues": 10,
        "orthosteric_keys": ["A:1"],
        "beta": 0.5,
    }
    with pytest.raises(ValidationError):
        EvalTaskInput(**{**base_task, **bad_kw})


def test_pairwise_comparison_and_control2a_cross_field_bounds() -> None:
    """Enforce non-negativity and cross-field bounds on Control 2A, metric blocks, and pairwise results."""
    for bad_c2a in (
        {"n_evaluated": -5},
        {"n_p_lt_005": -1},
        {"n_p_residue_lt_005": -1},
        {"n_evaluated": 3, "n_p_lt_005": 4},
        {"median_p_primary": -0.01},
        {"median_p_primary": 1.5},
    ):
        with pytest.raises(ValidationError):
            DistilledControl2ASummary(**bad_c2a)  # type: ignore[arg-type]

    for bad_blk in (
        {"n": -1},
        {"n": 2, "n_ok": 2, "n_failed": 1},
        {"completion_rate": 1.2},
        {"mean_auroc": -0.1},
        {"mean_ef_5pct": -0.5},
        {"median_runtime_sec": -0.1},
    ):
        with pytest.raises(ValidationError):
            DistilledMetricBlock(**bad_blk)  # type: ignore[arg-type]

    base_pair: dict[str, Any] = {
        "baseline_name": "b",
        "candidate_name": "c",
        "baseline_track": "A",
        "candidate_track": "A",
        "parity_status": "same_track_A",
        "parity_comparable": True,
        "n_paired_targets": 10,
        "n_family_tests": 2,
        "mean_pr_auc_baseline": 0.2,
        "mean_pr_auc_candidate": 0.4,
        "delta_pr_auc": 0.2,
        "mean_auroc_baseline": 0.6,
        "mean_auroc_candidate": 0.7,
        "delta_auroc": 0.1,
        "mean_max_ji_top5_baseline": 0.2,
        "mean_max_ji_top5_candidate": 0.4,
        "delta_max_ji_top5": 0.2,
        "neutral_superiority_gate": {},
        "verdict": "SUPERIOR",
    }
    for bad_pair in (
        {"n_paired_targets": -1},
        {"n_family_tests": -1},
        {"global_holm_family_size": 0},
        {"mean_pr_auc_candidate": 1.2},
        {"mean_auroc_baseline": -0.1},
        {"delta_pr_auc": 1.5},
        {"delta_auroc": -1.5},
        {"global_p_holm_pr_auc": 1.1},
    ):
        with pytest.raises(ValidationError):
            PairwiseComparisonResult(**{**base_pair, **bad_pair})


def test_distilled_schema_v4_panel_models_and_compact_serialization() -> None:
    """Verify schema v4.0.0 panel-separated distillation models, compact None-omission, and bounds."""
    assert DISTILLED_SCHEMA_VERSION == "4.0.0"

    blk = DistilledMetricBlock(n=5, n_ok=5, n_failed=0, completion_rate=1.0, mean_pr_auc=0.35)
    summary = DistilledSolverSummary(
        solver_name="classical_enm",
        taxonomy_group="classical",
        track="A",
        family="elastic_network",
        uses_external_ml=False,
        uses_custom_graph=False,
        consumes_canonical_graph=True,
        uses_orthosteric_seed=False,
        r3_policy="native_ca",
        n_evaluated=5,
        n_failed=0,
        overall=blk,
        preformed=blk,
        cryptic=blk,
        control2a=DistilledControl2ASummary(n_evaluated=5, n_p_lt_005=2, median_p_primary=0.04),
    )
    compact = summary.to_compact_dict()
    assert "hybrid_subtype" not in compact
    assert "zero_leakage_summary" not in compact
    assert "training_source" not in compact
    assert compact["solver_name"] == "classical_enm"

    entry = DistilledComparisonEntry(
        baseline_name="fpocket_volume",
        candidate_name="classical_enm",
        parity_status="same_track_A",
        parity_comparable=True,
        n_paired_targets=25,
        n_family_tests=4,
        global_holm_family_size=40,
        mean_pr_auc_baseline=0.20,
        mean_pr_auc_candidate=0.35,
        delta_pr_auc=0.15,
        mean_auroc_baseline=0.65,
        mean_auroc_candidate=0.78,
        delta_auroc=0.13,
        mean_max_ji_top5_baseline=0.25,
        mean_max_ji_top5_candidate=0.42,
        delta_max_ji_top5=0.17,
        verdict="SUPERIOR",
        pr_auc_gate={"passed": True, "p_holm": 0.01},
        auroc_gate={"passed": True, "p_holm": 0.02},
    )
    family_cmp = DistilledComparisonReport(
        baseline_solver="fpocket_volume",
        n_family_tests=4,
        comparisons=[entry],
    )

    # Pure zero-ML paradigm report omits zero_leakage_comparisons_ref when serialized compactly
    paradigm_rep = DistilledParadigmComparisonsReport(
        manifest_sha256="deadbeef",
        taxonomy_group="classical",
        n_targets=25,
        global_holm_family_size=40,
        classical_leader="classical_enm",
        families={"vs_fpocket_volume": family_cmp},
    )
    assert paradigm_rep.schema_version == "4.0.0"
    assert paradigm_rep.harness_version == HARNESS_VERSION
    assert paradigm_rep.protocol_version == PROTOCOL_VERSION
    assert paradigm_rep.dataset_version == DATASET_VERSION
    paradigm_compact = paradigm_rep.to_compact_dict()
    assert "zero_leakage_comparisons_ref" not in paradigm_compact
    assert "families" in paradigm_compact

    # Zero-leakage comparison report for ML-bearing paradigms
    zl_row = DistilledZeroLeakageRow(
        solver_name="gnn_solver",
        uses_external_ml=True,
        n_clean=18,
        vs_fpocket_volume=entry,
    )
    leakage_rep = DistilledLeakageComparisonReport(
        manifest_sha256="deadbeef",
        taxonomy_group="deep_learning",
        n_targets=25,
        global_holm_family_size=40,
        classical_leader="classical_enm",
        zero_leakage_l2_l3=[zl_row],
        zero_leakage_strict_l0=[zl_row],
    )
    assert leakage_rep.to_compact_dict()["schema_version"] == "4.0.0"
    with pytest.raises(ValidationError):
        DistilledZeroLeakageRow(solver_name="   ", uses_external_ml=True, n_clean=5)
    with pytest.raises(ValidationError):
        DistilledZeroLeakageRow(solver_name="gnn", uses_external_ml=True, n_clean=-1)

    # Dedicated specificity panel report (separated from tier1_ablations)
    spec_row = DistilledSpecificitySolverRow(
        solver_name="classical_enm",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
        status="ok",
        n_positive_total=25,
        n_negative_total=14,
        z_spatial_sep_auroc=0.72,
        adaptive_far=0.14,
        wall_sec=1.5,
    )
    spec_panel = DistilledSpecificityPanelReport(
        manifest_sha256="neg_sha",
        positive_manifest_sha256="pos_sha",
        taxonomy_group="classical",
        n_positive_targets=25,
        n_negative_targets=14,
        n_spatial_permutations=50,
        n_solvers=1,
        solvers=[spec_row],
    )
    assert spec_panel.dataset_tier == "aux_rigid_negatives"
    assert spec_panel.to_compact_dict()["n_solvers"] == 1
    with pytest.raises(ValidationError, match="n_solvers"):
        DistilledSpecificityPanelReport(
            manifest_sha256="neg_sha",
            positive_manifest_sha256="pos_sha",
            taxonomy_group="classical",
            n_positive_targets=25,
            n_negative_targets=14,
            n_solvers=2,
            solvers=[spec_row],
        )
    with pytest.raises(ValidationError, match="n_spatial_permutations"):
        DistilledSpecificityPanelReport(
            manifest_sha256="neg_sha",
            positive_manifest_sha256="pos_sha",
            taxonomy_group="classical",
            n_positive_targets=25,
            n_negative_targets=14,
            n_spatial_permutations=1,
            n_solvers=1,
            solvers=[spec_row],
        )
    with pytest.raises(ValidationError, match="z_spatial_sep_auroc"):
        DistilledSpecificitySolverRow(
            solver_name="bad_auroc",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=False,
            status="ok",
            z_spatial_sep_auroc=1.25,
        )

    # Cross-paradigm champions report with explicit n_targets
    champ_pair = DistilledChampionPair(
        pair_id="classical_vs_deep_learning",
        baseline_paradigm="classical",
        baseline_solver="classical_enm",
        candidate_paradigm="deep_learning",
        candidate_solver="gnn_solver",
        comparison=entry,
    )
    champions_rep = DistilledCrossParadigmChampions(
        manifest_sha256="deadbeef",
        n_targets=25,
        champions={"classical": "classical_enm", "deep_learning": "gnn_solver"},
        family_size_m=1,
        global_holm_family_size=40,
        pairs=[champ_pair],
    )
    assert champions_rep.to_compact_dict()["n_targets"] == 25
    with pytest.raises(ValidationError, match="n_targets"):
        DistilledCrossParadigmChampions(
            manifest_sha256="deadbeef",
            n_targets=0,
            champions={"classical": "classical_enm"},
            family_size_m=0,
        )
    with pytest.raises(ValidationError, match="distinct"):
        DistilledChampionPair(
            pair_id="self_cmp",
            baseline_paradigm="classical",
            baseline_solver="a",
            candidate_paradigm="classical",
            candidate_solver="b",
            comparison=entry,
        )
    with pytest.raises(ValidationError, match="manifest_sha256"):
        DistilledParadigmComparisonsReport(
            manifest_sha256="   ",
            taxonomy_group="classical",
            n_targets=25,
        )


def test_validate_external_predictions_provenance_returns_none_and_enforces_rules() -> None:
    """validate_external_predictions_provenance returns None on valid docs and fails closed on mismatches."""
    meta = _minimal_classical_meta("ext_solver")
    valid_doc: dict[str, Any] = {
        "seed_regime": "unseeded",
        "used_orthosteric_keys": False,
        "manifest_sha256": "abc123",
        "beta": 0.5,
        "invariance_predictions": {"T1": {}},
    }
    res = validate_external_predictions_provenance(
        valid_doc,
        meta,
        expected_manifest_sha="abc123",
        expected_beta=0.5,
        require_invariance=True,
    )
    assert res is None

    with pytest.raises(ValueError, match="seed_regime"):
        validate_external_predictions_provenance({}, meta)
    with pytest.raises(ValueError, match="Seed-regime inconsistency"):
        validate_external_predictions_provenance({"seed_regime": "seeded"}, meta)
    with pytest.raises(ValueError, match="manifest_sha256"):
        validate_external_predictions_provenance(
            {"seed_regime": "unseeded", "manifest_sha256": "wrong"},
            meta,
            expected_manifest_sha="abc123",
        )
    with pytest.raises(ValueError, match="beta"):
        validate_external_predictions_provenance(
            {"seed_regime": "unseeded", "beta": True},
            meta,
            expected_beta=0.5,
        )
    with pytest.raises(ValueError, match="Honor-system"):
        validate_external_predictions_provenance(
            {"seed_regime": "unseeded"},
            meta,
            require_invariance=True,
        )
