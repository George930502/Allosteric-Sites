"""Canonical solver, task, evaluation run, and comparison contracts for evalpipe.

This module is the single source of truth for the solver interface and run schemas.
``src/allostery/interface.py`` re-exports the solver contract from here so that
``allostery`` and ``submissions`` depend one-way on ``evalpipe.contract``, while
``evalpipe`` NEVER statically imports ``allostery`` or ``submissions``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalpipe import HARNESS_VERSION
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import (
    BenchmarkArchetype,
    BenchmarkStratum,
    BenchmarkTier,
    ProjectedSite,
    ResolutionTier,
)

TaxonomyGroup = Literal[
    "classical",
    "traditional_ml",
    "deep_learning",
    "hybrid",
    "quantum_propagator",
    "coarse_grained",
    "hardware_nisq",
    "sanity_control",
]

HybridSubtype = Literal[
    "H-CC",
    "H-CM",
    "H-CD",
    "H-MD",
    "H-CQ",
    "H-MQ",
    "H-DQ",
]

R3Policy = Literal[
    "native_ca",
    "sequence_only",
    "reconstructed_geometry",
    "unsupported",
]

LivenessMode = Literal[
    "cpu_progress",
    "wall_clock",
]

TargetFailureStatus = Literal[
    "failed_stall",
    "failed_compute_ceiling",
    "failed_crash",
    "failed_degenerate",
    "failed",
    "timeout",
    "failed_timeout",
    "failed_error",
]

FAILED_STATUSES: frozenset[str] = frozenset(
    {
        "failed_stall",
        "failed_compute_ceiling",
        "failed_crash",
        "failed_degenerate",
        "failed",
        "timeout",
        "failed_timeout",
        "failed_error",
    }
)

TIMEOUT_FAILURE_STATUSES: frozenset[str] = frozenset(
    {
        "failed_stall",
        "failed_compute_ceiling",
        "timeout",
        "failed_timeout",
    }
)

CRASH_FAILURE_STATUSES: frozenset[str] = frozenset(
    {
        "failed_crash",
        "failed",
        "failed_error",
    }
)

_PARADIGM_TO_DEFAULT_TAXONOMY: dict[str, str] = {
    "classical_physics": "classical",
    "ml_dl": "deep_learning",
    "quantum_propagator": "quantum_propagator",
    "coarse_grained": "coarse_grained",
    "hardware_nisq": "hardware_nisq",
    "hybrid_prior": "hybrid",
    "sanity_control": "sanity_control",
}


class SolverMetadata(BaseModel):
    """Immutable provenance and paradigm declaration for an allosteric solver."""

    solver_name: str
    family: str
    paradigm: Literal[
        "classical_physics",
        "ml_dl",
        "quantum_propagator",
        "coarse_grained",
        "hardware_nisq",
        "hybrid_prior",
        "sanity_control",
    ]
    taxonomy_group: TaxonomyGroup
    hybrid_subtype: HybridSubtype | None = None
    track: Literal["A", "B", "C"]
    uses_orthosteric_seed: bool
    uses_custom_graph: bool = False
    uses_external_ml: bool = False
    r3_policy: R3Policy = "native_ca"
    liveness_mode: LivenessMode = "cpu_progress"
    uses_se3_canonicalization: bool = False
    raw_native_se3_drift: float | None = None
    training_source: str | None = None
    leakage_clean_targets: list[str] | None = None
    hardware_provenance: dict[str, Any] | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    version: str = "0.1.0"

    @model_validator(mode="before")
    @classmethod
    def _infer_taxonomy_group_default(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if updated.get("taxonomy_group") is None:
                paradigm = updated.get("paradigm")
                if isinstance(paradigm, str) and paradigm in _PARADIGM_TO_DEFAULT_TAXONOMY:
                    updated["taxonomy_group"] = _PARADIGM_TO_DEFAULT_TAXONOMY[paradigm]
            return updated
        return data

    @model_validator(mode="after")
    def _enforce_track_a_parity(self) -> SolverMetadata:
        if self.taxonomy_group == "hybrid" and self.hybrid_subtype is None:
            raise ValueError(
                "SolverMetadata with taxonomy_group='hybrid' must specify "
                "hybrid_subtype ('H-CC', 'H-CM', 'H-CD', 'H-MD', 'H-CQ', 'H-MQ', or 'H-DQ')."
            )
        if self.taxonomy_group != "hybrid" and self.hybrid_subtype is not None:
            raise ValueError(
                "hybrid_subtype may only be set when taxonomy_group == 'hybrid'."
            )
        if self.track == "A":
            if self.uses_custom_graph:
                raise ValueError(
                    "Track A (Fixed-Graph Parity) forbids uses_custom_graph=True; "
                    "declare track='B' to use a custom structural representation."
                )
            if self.uses_external_ml:
                raise ValueError(
                    "Track A (Fixed-Graph Parity) forbids uses_external_ml=True; "
                    "declare track='B' or track='C' when using external ML/foundation priors."
                )
        return self


class SolverOutput(BaseModel):
    """Validated per-residue scores and optional N x N connectivity matrix from a solver."""

    target_id: str
    residue_keys: list[str]
    residue_scores: list[float]
    connectivity_matrix: list[list[float]] | None = None
    metadata: SolverMetadata
    runtime_sec: float = 0.0

    @model_validator(mode="after")
    def _validate_shapes_and_finiteness(self) -> SolverOutput:
        n = len(self.residue_keys)
        if n == 0:
            raise ValueError("residue_keys must be non-empty")
        if len(self.residue_scores) != n:
            raise ValueError(
                f"residue_scores length ({len(self.residue_scores)}) must match residue_keys length ({n})"
            )
        if not all(math.isfinite(score) for score in self.residue_scores):
            raise ValueError("residue_scores must contain only finite values (no NaN/Inf)")
        if not math.isfinite(self.runtime_sec) or self.runtime_sec < 0.0:
            raise ValueError("runtime_sec must be finite and non-negative")

        if self.connectivity_matrix is not None:
            if len(self.connectivity_matrix) != n:
                raise ValueError(
                    f"connectivity_matrix row count ({len(self.connectivity_matrix)}) must match N={n}"
                )
            for row_idx, row in enumerate(self.connectivity_matrix):
                if len(row) != n:
                    raise ValueError(
                        f"connectivity_matrix row {row_idx} length ({len(row)}) must match N={n}"
                    )
                if not all(math.isfinite(val) for val in row):
                    raise ValueError(
                        f"connectivity_matrix row {row_idx} contains non-finite values (NaN/Inf)"
                    )
        return self


class EvalTaskInput(BaseModel):
    """Read-only, ground-truth-free task descriptor for a benchmark target."""

    model_config = ConfigDict(frozen=True)

    target_id: str
    tier: BenchmarkTier
    stratum: BenchmarkStratum
    archetype: BenchmarkArchetype
    resolution_tier: ResolutionTier
    b_factor_valid: bool
    n_residues: int
    orthosteric_keys: list[str]
    beta: float = 0.5
    seed: int = 42


@runtime_checkable
class AllostericSolver(Protocol):
    """Protocol implemented by every allosteric site discovery solver."""

    metadata: SolverMetadata

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        """Compute per-residue allosteric scores and optional N x N coupling matrix."""
        ...


class TargetEvalRecord(BaseModel):
    """Per-target evaluation record under fixed-denominator accounting."""

    target_id: str
    tier: str
    stratum: BenchmarkStratum
    archetype: str
    apo_pdb: str
    resolution_tier: str
    b_factor_valid: bool
    n_residues: int
    status: Literal["ok", "blind_predicted"] | TargetFailureStatus
    error_message: str | None = None
    runtime_sec: float = 0.0
    pr_auc: float | None = None
    auroc: float | None = None
    ef_5pct: float | None = None
    ef_10pct: float | None = None
    max_ji_top5: float | None = None
    top1_hit: bool | None = None
    top3_hit: bool | None = None
    top5_hit: bool | None = None
    top1_any_overlap: bool | None = None
    top3_any_overlap: bool | None = None
    top5_any_overlap: bool | None = None
    oracle_ceiling_max_ji: float | None = None
    symmetry_collapsed_max_ji_top5: float | None = None
    symmetry_collapsed_top5_hit: bool | None = None
    native_pocket_max_ji_top5: float | None = None
    native_pocket_top5_hit: bool | None = None
    dca_min: float | None = None
    dcc_min: float | None = None
    dca_hit_4a: bool | None = None
    dcc_hit_10a: bool | None = None
    pi_p: float | None = None
    n_distal_eligible: int = 0
    n_allosteric_distal: int = 0
    top5_sites: list[ProjectedSite] = Field(default_factory=list)
    control1: dict[str, Any] | None = None
    control2a: dict[str, Any] | None = None
    nulls: dict[str, Any] = Field(default_factory=dict)
    connectivity_validation: dict[str, Any] | None = None
    covariates: dict[str, Any] = Field(default_factory=dict)


class EvaluationRunReport(BaseModel):
    """Complete provenance-locked evaluation report for a single solver on a tier."""

    harness_version: str = HARNESS_VERSION
    timestamp_utc: str
    git_commit_sha: str
    git_dirty: bool = False
    tier: BenchmarkTier
    eval_mode: Literal["fast", "full"]
    beta: float = 0.5
    seed: int = 42
    timeout_sec: float = 7200.0
    stall_timeout_sec: float = 300.0
    manifest_sha256: str
    manifest_hashes: dict[str, str] = Field(default_factory=dict)
    solver_spec: str = ""
    solver_sha256: str = ""
    solver_metadata: SolverMetadata
    n_targets_total: int
    n_evaluated: int
    n_blind: int = 0
    n_failed: int = 0
    invariance_check: dict[str, Any] | None = None
    aggregate_summary: dict[str, Any] = Field(default_factory=dict)
    covariate_breakdowns: dict[str, Any] = Field(default_factory=dict)
    records: list[TargetEvalRecord] = Field(default_factory=list)


class PairwiseComparisonResult(BaseModel):
    """Paired statistical comparison of one candidate solver against a baseline."""

    baseline_name: str
    candidate_name: str
    baseline_track: str
    candidate_track: str
    baseline_uses_orthosteric_seed: bool = False
    candidate_uses_orthosteric_seed: bool = False
    baseline_taxonomy_group: str = ""
    candidate_taxonomy_group: str = ""
    baseline_hybrid_subtype: HybridSubtype | None = None
    candidate_hybrid_subtype: HybridSubtype | None = None
    parity_status: Literal[
        "same_track_A",
        "same_track_B",
        "same_track_C",
        "cross_track_warning",
        "seed_mismatch_warning",
        "ml_vs_physics_warning",
    ]
    seed_parity: Literal["same_seed_regime", "seeded_vs_unseeded_warning"] = "same_seed_regime"
    ml_parity: Literal["same_ml_regime", "ml_vs_physics_cross_paradigm"] = "same_ml_regime"
    parity_comparable: bool
    n_paired_targets: int
    n_family_tests: int = 1
    global_holm_family_size: int | None = None
    global_p_holm_pr_auc: float | None = None
    global_p_holm_auroc: float | None = None
    global_cc_p_holm_pr_auc: float | None = None
    global_cc_p_holm_auroc: float | None = None
    underpowered_subset_warning: bool = False
    mean_pr_auc_baseline: float
    mean_pr_auc_candidate: float
    delta_pr_auc: float
    mean_auroc_baseline: float
    mean_auroc_candidate: float
    delta_auroc: float
    mean_max_ji_top5_baseline: float
    mean_max_ji_top5_candidate: float
    delta_max_ji_top5: float
    neutral_superiority_gate: dict[str, Any]
    verdict: Literal[
        "SUPERIOR",
        "NOT_SUPERIOR",
        "CROSS_TRACK_UNCOMPARABLE",
        "SEED_REGIME_UNCOMPARABLE",
    ]
    stratum_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    covariate_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cluster_collapsed_summary: dict[str, Any] = Field(default_factory=dict)


class ComparisonReport(BaseModel):
    """Multi-solver paired leaderboard and neutral superiority comparison report."""

    harness_version: str = HARNESS_VERSION
    timestamp_utc: str
    tier: str
    eval_mode: str
    manifest_sha256: str
    baseline_path: str
    candidate_paths: list[str]
    taxonomy_group_filter: str | None = None
    target_subset_applied: dict[str, Any] | None = None
    leaderboard: list[dict[str, Any]] = Field(default_factory=list)
    comparisons: list[PairwiseComparisonResult] = Field(default_factory=list)


class SpecificityTargetRecord(BaseModel):
    """Per-target specificity evaluation record for positive or rigid-negative structures."""

    target_id: str
    cohort: Literal["positive", "rigid_negative"]
    tier: str
    n_residues: int
    n_surface_eligible: int
    status: Literal["ok"] | TargetFailureStatus
    error_message: str | None = None
    runtime_sec: float = 0.0
    top1_score: float = 0.0
    z_spatial: float = 0.0
    z_spatial_size_residualized: float | None = None
    perm_mean: float = 0.0
    perm_sd: float = 0.0
    n_spatial_permutations: int = 50
    top5_hit: bool | None = None
    pseudo_orthosteric_keys: list[str] = Field(default_factory=list)


class SpecificityReport(BaseModel):
    """Size-invariant, seed-honest specificity report on positive + rigid-negative cohorts."""

    harness_version: str = HARNESS_VERSION
    timestamp_utc: str
    git_commit_sha: str
    git_dirty: bool = False
    positive_tier: BenchmarkTier = "tier1_dev"
    negative_tier: BenchmarkTier = "aux_rigid_negatives"
    positive_manifest_sha256: str
    negative_manifest_sha256: str
    beta: float = 0.5
    seed: int = 42
    timeout_sec: float = 7200.0
    stall_timeout_sec: float = 300.0
    n_spatial_permutations: int = 50
    solver_spec: str = ""
    solver_sha256: str = ""
    solver_metadata: SolverMetadata
    status: Literal["ok", "not_applicable_seed_required"]
    reason: str | None = None
    n_positive_total: int = 0
    n_positive_failed: int = 0
    n_negative_total: int = 0
    n_negative_failed: int = 0
    z_spatial_sep_auroc: float | None = None
    size_residualized_sep_auroc: float | None = None
    raw_top1_size_residualized_sep_auroc: float | None = None
    raw_top1_sep_auroc_confounded_diagnostic: float | None = None
    adaptive_z_threshold: float | None = None
    adaptive_threshold_source: str | None = None
    adaptive_far: float | None = None
    n_false_alarms: int | None = None
    adaptive_z_resid_threshold: float | None = None
    adaptive_far_size_residualized: float | None = None
    n_false_alarms_size_residualized: int | None = None
    size_ols_slope_log_nsurf: float | None = None
    size_ols_r_squared: float | None = None
    z_spatial_size_ols_slope_log_nsurf: float | None = None
    z_spatial_size_ols_r_squared: float | None = None
    positive_records: list[SpecificityTargetRecord] = Field(default_factory=list)
    negative_records: list[SpecificityTargetRecord] = Field(default_factory=list)
    pseudo_seed_diagnostic: dict[str, Any] | None = None
