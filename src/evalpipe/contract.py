"""Canonical solver, task, evaluation run, comparison, and distillation contracts for evalpipe.

This module is the single source of truth for the ``evalpipe 0.6.0`` (Protocol v3.5)
5-Paradigm MECE solver interface, two-stage quantum invariance artifacts, run schemas,
and Pydantic-validated compact distillation models. ``src/allostery/interface.py``
re-exports the solver contract from here so that ``allostery`` and ``submissions``
depend one-way on ``evalpipe.contract``, while ``evalpipe`` NEVER statically imports
``allostery`` or ``submissions``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import ConfigDict, Field, field_validator, model_validator

from evalpipe._validation import (
    finite_nonbool_float as _finite_nonbool_float,
)
from evalpipe._validation import (
    nonbool_int as _nonbool_int,
)
from evalpipe._validation import (
    reject_bool_dict_floats as _reject_bool_dict_floats,
)
from evalpipe._validation import (
    reject_bool_float_before as _reject_bool_float_before,
)
from evalpipe._validation import (
    reject_bool_int_before as _reject_bool_int_before,
)
from evalpipe._validation import (
    reject_nested_bools as _reject_nested_bools,
)
from evalpipe._validation import (
    round_finite as _round_finite,
)
from evalpipe._validation import (
    round_opt as _round_opt,
)
from evalpipe._validation import (
    validate_finite_dict_floats as _validate_finite_dict_floats,
)
from evalpipe._validation import (
    validate_finite_float_after as _validate_finite_float_after,
)
from evalpipe._validation import (
    validate_strict_int_sequence,
)
from evalpipe._version import (
    DATASET_VERSION,
    DISTILLED_SCHEMA_VERSION,
    HARNESS_VERSION,
    PROTOCOL_VERSION,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import (
    BenchmarkArchetype,
    BenchmarkStratum,
    BenchmarkTier,
    ProjectedSite,
    ResolutionTier,
    _StrictJsonModel,
)

TaxonomyGroup = Literal[
    "classical",
    "traditional_ml",
    "deep_learning",
    "quantum",
    "hybrid",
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
    "H-CMD",
    "H-CMQ",
    "H-CDQ",
    "H-MDQ",
    "H-CMDQ",
]

QuantumExecutionMode = Literal[
    "statevector",
    "density_matrix",
    "tensor_network_qsim",
    "subspace_reference_sim",
    "noisy_simulator",
    "qpu_hardware",
    "annealer",
    "optical_cim_semiclassical",
]

CoarseningRegime = Literal[
    "none",
    "schur_kron",
    "galerkin_isometry",
    "domain_blocks",
    "kmeans_control",
    "radial_shell_control",
    "random_partition_control",
    "custom_coarse",
]

HardwareTier = Literal[
    "classical_cpu_gpu",
    "5A_NISQ",
    "5A_Mid_NISQ",
    "5B_Early_FTQC",
    "analog_qpu",
    "annealer_qpu",
]

InvarianceMode = Literal[
    "strict_deterministic",
    "hardware_two_stage",
]

R3Policy = Literal[
    "native_ca",
    "sequence_only",
    "reconstructed_geometry",
    "unsupported",
]

LivenessMode = Literal[
    "cpu_progress",
    "gpu_simulator",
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

STOCHASTIC_QUANTUM_MODES: frozenset[str] = frozenset(
    {
        "noisy_simulator",
        "qpu_hardware",
        "annealer",
        "optical_cim_semiclassical",
    }
)

GATE_BASED_HARDWARE_TIERS: frozenset[str] = frozenset(
    {
        "5A_NISQ",
        "5A_Mid_NISQ",
        "5B_Early_FTQC",
    }
)

_PARADIGM_TO_DEFAULT_TAXONOMY: dict[str, str] = {
    "classical_physics": "classical",
    "ml_dl": "deep_learning",
    "quantum": "quantum",
    "hybrid_prior": "hybrid",
    "sanity_control": "sanity_control",
}

_PARADIGM_ALLOWED_TAXONOMY: dict[str, frozenset[str]] = {
    "classical_physics": frozenset({"classical"}),
    "ml_dl": frozenset({"traditional_ml", "deep_learning"}),
    "quantum": frozenset({"quantum"}),
    "hybrid_prior": frozenset({"hybrid"}),
    "sanity_control": frozenset({"sanity_control"}),
}


def _extract_shots_from_provenance(prov: dict[str, Any] | None) -> int:
    """Return shot/read count from hardware_provenance if present and a valid finite integer, else 0."""
    if not isinstance(prov, dict):
        return 0
    for key in ("shots_per_circuit", "num_reads", "shots"):
        raw = prov.get(key)
        if raw is None:
            continue
        if isinstance(raw, (bool, np.bool_)):
            return 0
        if isinstance(raw, (int, np.integer)):
            return int(raw)
        if isinstance(raw, (float, np.floating)):
            fval = float(raw)
            if not math.isfinite(fval) or not fval.is_integer():
                return 0
            return int(fval)
        try:
            fval = float(raw)
        except (TypeError, ValueError, OverflowError):
            return 0
        if not math.isfinite(fval) or not fval.is_integer():
            return 0
        return int(fval)
    return 0


def _parse_provenance_int(
    prov: dict[str, Any],
    key: str,
    *,
    tier: str,
    min_value: int = 0,
) -> int:
    """Strictly parse a non-boolean integer hardware provenance field >= ``min_value``."""
    raw = prov.get(key)
    if raw is None or isinstance(raw, (bool, np.bool_)):
        raise ValueError(
            f"hardware_tier='{tier}' requires integer hardware_provenance['{key}'] >= {min_value} (got {raw!r})."
        )
    if isinstance(raw, (float, np.floating)):
        fval = float(raw)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(
                f"hardware_tier='{tier}' requires integer hardware_provenance['{key}'] >= {min_value} (got {raw!r})."
            )
        val = int(fval)
    elif isinstance(raw, (int, np.integer)):
        val = int(raw)
    else:
        raise ValueError(
            f"hardware_tier='{tier}' requires integer hardware_provenance['{key}'] >= {min_value} (got {raw!r})."
        )
    if val < min_value:
        raise ValueError(f"hardware_tier='{tier}' requires hardware_provenance['{key}'] >= {min_value} (got {val}).")
    return val


def _parse_provenance_fidelity(prov: dict[str, Any], key: str, *, tier: str) -> float:
    """Strictly parse a finite probability/fidelity scalar in ``[0.0, 1.0]``."""
    raw = prov.get(key)
    if raw is None or isinstance(raw, (bool, np.bool_)):
        raise ValueError(
            f"hardware_tier='{tier}' requires finite hardware_provenance['{key}'] in [0.0, 1.0] (got {raw!r})."
        )
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"hardware_tier='{tier}' requires finite hardware_provenance['{key}'] in [0.0, 1.0] (got {raw!r})."
        ) from exc
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(
            f"hardware_tier='{tier}' requires finite hardware_provenance['{key}'] in [0.0, 1.0] (got {raw!r})."
        )
    return val


class PreMeasurementArtifact(_StrictJsonModel):
    """Deterministic pre-measurement quantum operator/QUBO/circuit artifact for Stage-1 invariance.

    Verified to ``<= 1e-6`` under canonical ``unit_keys`` alignment across SE(3)+permuted
    frames before finite-shot hardware readout (classically tractable at any qubit count).
    """

    artifact_kind: Literal[
        "hamiltonian_matrix",
        "qubo_ising_model",
        "compiled_circuit_spec",
        "ideal_expectation",
    ]
    unit_keys: list[str]
    linear_terms: list[float] | None = None
    quadratic_matrix: list[list[float]] | None = None
    jump_diagonal: list[float] | None = None
    canonical_gate_ops: list[dict[str, Any]] | None = None
    logical_to_unit_map: list[str] | None = None
    ideal_scores: list[float] | None = None
    ideal_connectivity_matrix: list[list[float]] | None = None

    @field_validator(
        "linear_terms",
        "quadratic_matrix",
        "jump_diagonal",
        "ideal_scores",
        "ideal_connectivity_matrix",
        mode="before",
    )
    @classmethod
    def _reject_bool_numeric_fields(cls, v: Any, info: Any) -> Any:
        return _reject_nested_bools(v, f"PreMeasurementArtifact.{info.field_name}")

    @model_validator(mode="after")
    def _validate_artifact(self) -> PreMeasurementArtifact:
        m = len(self.unit_keys)
        if m == 0:
            raise ValueError("PreMeasurementArtifact.unit_keys must be non-empty.")
        if len(set(self.unit_keys)) != m:
            raise ValueError("PreMeasurementArtifact.unit_keys must contain unique keys.")

        for name in ("linear_terms", "jump_diagonal", "ideal_scores"):
            vec = getattr(self, name)
            if vec is not None:
                if len(vec) != m:
                    raise ValueError(f"{name} length ({len(vec)}) must match unit_keys length ({m}).")
                if not all(math.isfinite(float(v)) for v in vec):
                    raise ValueError(f"{name} contains non-finite values.")

        for name in ("quadratic_matrix", "ideal_connectivity_matrix"):
            mat = getattr(self, name)
            if mat is not None:
                if len(mat) != m:
                    raise ValueError(f"{name} row count ({len(mat)}) must match unit_keys length ({m}).")
                for r_idx, row in enumerate(mat):
                    if len(row) != m:
                        raise ValueError(f"{name} row {r_idx} length ({len(row)}) != {m}.")
                    if not all(math.isfinite(float(v)) for v in row):
                        raise ValueError(f"{name} row {r_idx} contains non-finite values.")

        if self.logical_to_unit_map is not None:
            if len(set(self.logical_to_unit_map)) != len(self.logical_to_unit_map):
                raise ValueError("PreMeasurementArtifact.logical_to_unit_map must contain unique unit keys.")
            unit_key_set = set(self.unit_keys)
            unknown_units = [k for k in self.logical_to_unit_map if k not in unit_key_set]
            if unknown_units:
                raise ValueError(
                    "PreMeasurementArtifact.logical_to_unit_map entries must be members of "
                    f"unit_keys (unknown: {unknown_units[:5]})."
                )

        if self.canonical_gate_ops is not None:
            q_map = self.logical_to_unit_map if self.logical_to_unit_map is not None else self.unit_keys
            n_q = len(q_map)
            for op_idx, op in enumerate(self.canonical_gate_ops):
                if not isinstance(op, dict) or "gate" not in op or "qubits" not in op:
                    raise ValueError("Each entry in canonical_gate_ops must be a dict with 'gate' and 'qubits'.")
                raw_gate = op["gate"]
                if not isinstance(raw_gate, str) or not raw_gate.strip():
                    raise ValueError(
                        f"canonical_gate_ops[{op_idx}]['gate'] must be a non-empty string (got {raw_gate!r})."
                    )
                raw_qubits = op["qubits"]
                if not isinstance(raw_qubits, (list, tuple)) or len(raw_qubits) == 0:
                    raise ValueError(
                        f"canonical_gate_ops[{op_idx}]['qubits'] must be a non-empty list or tuple "
                        f"of integer qubit indices (got {raw_qubits!r})."
                    )
                parsed_qubits: list[int] = []
                for q in raw_qubits:
                    if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)):
                        raise ValueError(
                            f"canonical_gate_ops[{op_idx}] contains invalid non-integer qubit index {q!r}."
                        )
                    qi = int(q)
                    if qi < 0 or qi >= n_q:
                        raise ValueError(
                            f"canonical_gate_ops[{op_idx}] out-of-bounds qubit index {qi} (valid range 0..{n_q - 1})."
                        )
                    parsed_qubits.append(qi)
                if len(set(parsed_qubits)) != len(parsed_qubits):
                    raise ValueError(f"canonical_gate_ops[{op_idx}] contains duplicate qubit indices: {parsed_qubits}.")
                if "params" in op:
                    raw_params = op["params"]
                    if not isinstance(raw_params, (list, tuple)):
                        raise ValueError(
                            f"canonical_gate_ops[{op_idx}]['params'] must be a list or tuple of "
                            f"finite numbers (got {type(raw_params).__name__})."
                        )
                    for p in raw_params:
                        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, float, np.integer, np.floating)):
                            raise ValueError(f"canonical_gate_ops[{op_idx}] contains non-numeric gate parameter {p!r}.")
                        try:
                            pf = float(p)
                        except OverflowError as exc:
                            raise ValueError(
                                f"canonical_gate_ops[{op_idx}] contains out-of-range gate parameter {p!r}."
                            ) from exc
                        if not math.isfinite(pf):
                            raise ValueError(f"canonical_gate_ops[{op_idx}] contains non-finite gate parameter {p!r}.")

        if self.artifact_kind == "compiled_circuit_spec":
            if not self.canonical_gate_ops:
                raise ValueError("compiled_circuit_spec requires non-empty canonical_gate_ops.")
        elif self.artifact_kind == "hamiltonian_matrix":
            if self.quadratic_matrix is None:
                raise ValueError("hamiltonian_matrix artifact requires quadratic_matrix.")
        elif self.artifact_kind == "qubo_ising_model":
            if self.linear_terms is None and self.quadratic_matrix is None:
                raise ValueError("qubo_ising_model artifact requires linear_terms and/or quadratic_matrix.")
        elif self.artifact_kind == "ideal_expectation":
            if self.ideal_scores is None:
                raise ValueError("ideal_expectation artifact requires ideal_scores.")
        return self


@runtime_checkable
class QuantumPreMeasurementAuditable(Protocol):
    """Optional contract hook required by solvers declaring ``invariance_mode='hardware_two_stage'``."""

    def build_premeasurement_artifact(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> PreMeasurementArtifact:
        """Build deterministic pre-measurement Hamiltonian, QUBO, or compiled circuit artifact."""
        ...


class SolverMetadata(_StrictJsonModel):
    """Immutable provenance and MECE 5-Paradigm declaration for an allosteric solver."""

    solver_name: str
    family: str
    paradigm: Literal[
        "classical_physics",
        "ml_dl",
        "quantum",
        "hybrid_prior",
        "sanity_control",
    ]
    taxonomy_group: TaxonomyGroup
    hybrid_subtype: HybridSubtype | None = None
    track: Literal["A", "B", "C"]
    uses_orthosteric_seed: bool
    uses_custom_graph: bool = False
    consumes_canonical_graph: bool | None = None
    uses_external_ml: bool = False
    r3_policy: R3Policy = "native_ca"
    liveness_mode: LivenessMode = "cpu_progress"
    invariance_mode: InvarianceMode = "strict_deterministic"
    quantum_execution_mode: QuantumExecutionMode | None = None
    coarsening_regime: CoarseningRegime = "none"
    coarsening_k_blocks: int | None = None
    hardware_tier: HardwareTier = "classical_cpu_gpu"
    uses_se3_canonicalization: bool = False
    raw_native_se3_drift: float | None = None
    training_source: str | None = None
    leakage_clean_targets: list[str] | None = None
    hardware_provenance: dict[str, Any] | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    version: str = "0.1.0"

    @field_validator("coarsening_k_blocks", mode="before")
    @classmethod
    def _reject_bool_coarsening_k_blocks(cls, value: Any) -> Any:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("coarsening_k_blocks must be an integer, not bool.")
        return value

    @field_validator("raw_native_se3_drift", mode="before")
    @classmethod
    def _reject_bool_raw_native_se3_drift(cls, value: Any) -> Any:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("raw_native_se3_drift must be a finite non-negative float, not bool.")
        return value

    @model_validator(mode="before")
    @classmethod
    def _infer_default_taxonomy_group(cls, data: Any) -> Any:
        """Infer default ``taxonomy_group`` from ``paradigm`` when omitted."""
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        if updated.get("taxonomy_group") is None:
            paradigm = updated.get("paradigm")
            if isinstance(paradigm, str) and paradigm in _PARADIGM_TO_DEFAULT_TAXONOMY:
                updated["taxonomy_group"] = _PARADIGM_TO_DEFAULT_TAXONOMY[paradigm]
        return updated

    @model_validator(mode="after")
    def _enforce_mece_and_parity_invariants(self) -> SolverMetadata:
        # Default consumes_canonical_graph cleanly when omitted.
        if self.consumes_canonical_graph is None:
            self.consumes_canonical_graph = not self.uses_custom_graph

        # 0. Strict paradigm <-> taxonomy_group MECE coupling.
        allowed_tgs = _PARADIGM_ALLOWED_TAXONOMY.get(self.paradigm, frozenset())
        if self.taxonomy_group not in allowed_tgs:
            raise ValueError(
                f"Contradictory paradigm='{self.paradigm}' and taxonomy_group='{self.taxonomy_group}'. "
                f"Allowed taxonomy_group values for paradigm='{self.paradigm}': {sorted(allowed_tgs)}."
            )

        # 1. Hybrid subtype bi-implication.
        if self.taxonomy_group == "hybrid" and self.hybrid_subtype is None:
            raise ValueError(
                "SolverMetadata with taxonomy_group='hybrid' must specify a 12-value "
                "hybrid_subtype ('H-CC', 'H-CM', 'H-CD', 'H-MD', 'H-CQ', 'H-MQ', 'H-DQ', "
                "'H-CMD', 'H-CMQ', 'H-CDQ', 'H-MDQ', or 'H-CMDQ')."
            )
        if self.taxonomy_group != "hybrid" and self.hybrid_subtype is not None:
            raise ValueError("hybrid_subtype may only be set when taxonomy_group == 'hybrid'.")

        # 2. Quantum execution mode, hardware tier, and provenance coupling.
        has_quantum = (self.taxonomy_group == "quantum") or ("Q" in (self.hybrid_subtype or ""))
        if has_quantum:
            if self.quantum_execution_mode is None:
                raise ValueError("Quantum and H-*Q hybrid solvers must declare an explicit quantum_execution_mode.")
            if self.hardware_tier == "classical_cpu_gpu":
                raise ValueError(
                    "Quantum and H-*Q hybrid solvers cannot use hardware_tier='classical_cpu_gpu'; "
                    "declare '5A_NISQ', '5A_Mid_NISQ', '5B_Early_FTQC', 'analog_qpu', or 'annealer_qpu'."
                )
            if self.hardware_provenance is None:
                raise ValueError("Quantum and H-*Q hybrid solvers must provide hardware_provenance.")
            self._validate_quantum_hardware_provenance()
        else:
            if self.quantum_execution_mode is not None:
                raise ValueError("Non-quantum solvers must leave quantum_execution_mode=None.")
            if self.hardware_tier != "classical_cpu_gpu":
                raise ValueError("Non-quantum solvers must declare hardware_tier='classical_cpu_gpu'.")

        # 3. Learned / ML provenance coupling (bidirectional MECE enforcement).
        requires_ml = self.taxonomy_group in ("traditional_ml", "deep_learning") or (
            self.hybrid_subtype is not None and ("M" in self.hybrid_subtype or "D" in self.hybrid_subtype)
        )
        forbids_ml = self.taxonomy_group in ("classical", "sanity_control") or (
            self.taxonomy_group == "hybrid" and not requires_ml
        )
        if requires_ml and not self.uses_external_ml:
            raise ValueError(
                f"Solver with taxonomy_group='{self.taxonomy_group}' "
                f"(hybrid_subtype={self.hybrid_subtype!r}) must declare uses_external_ml=True."
            )
        if forbids_ml and self.uses_external_ml:
            raise ValueError(
                f"Solver with taxonomy_group='{self.taxonomy_group}' "
                f"(hybrid_subtype={self.hybrid_subtype!r}) forbids uses_external_ml=True; "
                "classify external-ML solvers as 'traditional_ml', 'deep_learning', or an M/D hybrid subtype."
            )
        if self.uses_external_ml and not (self.training_source and self.training_source.strip()):
            raise ValueError(
                "Solvers with uses_external_ml=True must declare a non-empty training_source "
                "for mandatory ML/DL/QML leakage auditing."
            )

        # 4. Track A fixed-graph parity guard.
        if self.track == "A":
            if self.uses_custom_graph or not self.consumes_canonical_graph:
                raise ValueError(
                    "Track A (Fixed-Graph Parity) forbids uses_custom_graph=True and requires "
                    "consumes_canonical_graph=True; declare track='B' or track='C' otherwise."
                )
            if self.uses_external_ml:
                raise ValueError(
                    "Track A (Fixed-Graph Parity) forbids uses_external_ml=True; "
                    "declare track='B' or track='C' when using external ML/foundation priors."
                )

        # 5. Coarsening regime coupling.
        if self.coarsening_regime != "none":
            if self.coarsening_k_blocks is None or self.coarsening_k_blocks < 2:
                raise ValueError("coarsening_regime != 'none' requires coarsening_k_blocks >= 2.")
        elif self.coarsening_k_blocks is not None:
            raise ValueError("coarsening_k_blocks must be None when coarsening_regime == 'none'.")

        # 6. Anti-spoofing guard for two-stage hardware invariance.
        if self.invariance_mode == "hardware_two_stage":
            if self.quantum_execution_mode not in STOCHASTIC_QUANTUM_MODES:
                raise ValueError(
                    "invariance_mode='hardware_two_stage' is restricted strictly to stochastic "
                    "quantum modes ('noisy_simulator', 'qpu_hardware', 'annealer', 'optical_cim_semiclassical'); "
                    "all classical, ML/DL, and deterministic quantum simulators MUST use 'strict_deterministic'."
                )
            prov = self.hardware_provenance or {}
            raw_be = prov.get("backend_name") if prov.get("backend_name") is not None else prov.get("backend")
            backend_ok = isinstance(raw_be, str) and bool(raw_be.strip())
            shots = _extract_shots_from_provenance(prov)
            if not backend_ok or shots < 1000:
                raise ValueError(
                    "invariance_mode='hardware_two_stage' requires hardware_provenance with "
                    "non-empty string backend_name (or backend) and shots_per_circuit/num_reads >= 1000."
                )

        if self.raw_native_se3_drift is not None:
            if not math.isfinite(self.raw_native_se3_drift) or self.raw_native_se3_drift < 0.0:
                raise ValueError(f"raw_native_se3_drift must be finite and >= 0.0 (got {self.raw_native_se3_drift!r}).")

        return self

    def _validate_quantum_hardware_provenance(self) -> None:
        prov = self.hardware_provenance or {}
        if "opaque_multi_qubit_unitary" in prov:
            raw_opaque = prov.get("opaque_multi_qubit_unitary")
            if isinstance(raw_opaque, (bool, np.bool_)):
                if bool(raw_opaque):
                    raise ValueError(
                        "Opaque >2-qubit UnitaryGate/QubitUnitary wrappers are prohibited (Protocol v3.5); "
                        "compile circuits to elementary 1q/2q gates or classify as 'classical'."
                    )
            elif raw_opaque is not None:
                raise ValueError(
                    f"hardware_provenance['opaque_multi_qubit_unitary'] must be False or omitted "
                    f"(got {raw_opaque!r}); opaque >2-qubit unitaries are prohibited (Protocol v3.5)."
                )
        if "legacy_051_compat" in prov:
            raise ValueError(
                "'legacy_051_compat' is not permitted in hardware_provenance; "
                "supply explicit quantum tier and gate/shot provenance (Protocol v3.5)."
            )

        if (
            self.quantum_execution_mode in ("annealer", "optical_cim_semiclassical")
            and self.hardware_tier != "annealer_qpu"
        ):
            raise ValueError(
                f"quantum_execution_mode='{self.quantum_execution_mode}' requires "
                f"hardware_tier='annealer_qpu' (got '{self.hardware_tier}')."
            )
        if self.hardware_tier == "annealer_qpu":
            if self.quantum_execution_mode not in ("annealer", "optical_cim_semiclassical"):
                raise ValueError(
                    "hardware_tier='annealer_qpu' requires quantum_execution_mode in "
                    "('annealer', 'optical_cim_semiclassical')."
                )
            backend = prov.get("backend_name") if prov.get("backend_name") is not None else prov.get("backend")
            shots = _extract_shots_from_provenance(prov)
            if not (isinstance(backend, str) and backend.strip()) or shots < 1:
                raise ValueError(
                    "hardware_tier='annealer_qpu' requires non-empty 'backend_name' (or 'backend') "
                    "and positive 'num_reads'/'shots'/'shots_per_circuit' in hardware_provenance."
                )
        elif self.hardware_tier == "analog_qpu":
            if self.quantum_execution_mode not in ("qpu_hardware", "noisy_simulator"):
                raise ValueError(
                    "hardware_tier='analog_qpu' requires quantum_execution_mode in "
                    "('qpu_hardware', 'noisy_simulator'); digital simulators must declare a gate-based tier."
                )
            backend = prov.get("backend_name") if prov.get("backend_name") is not None else prov.get("backend")
            shots = _extract_shots_from_provenance(prov)
            if not (isinstance(backend, str) and backend.strip()) or shots < 1:
                raise ValueError(
                    "hardware_tier='analog_qpu' requires non-empty 'backend_name' (or 'backend') "
                    "and positive 'shots_per_circuit'/'shots'/'num_reads' in hardware_provenance."
                )
        elif self.hardware_tier in GATE_BASED_HARDWARE_TIERS:
            required = ("n_qubits", "n_1q_gates", "n_2q_gates", "depth_2q", "gate_basis")
            missing = [k for k in required if k not in prov]
            if missing:
                raise ValueError(
                    f"Gate-based hardware_tier='{self.hardware_tier}' requires hardware_provenance "
                    f"keys {required}; missing {missing}."
                )
            _parse_provenance_int(prov, "n_qubits", tier=self.hardware_tier, min_value=1)
            _parse_provenance_int(prov, "n_1q_gates", tier=self.hardware_tier, min_value=0)
            n_2q = _parse_provenance_int(prov, "n_2q_gates", tier=self.hardware_tier, min_value=0)
            d_2q = _parse_provenance_int(prov, "depth_2q", tier=self.hardware_tier, min_value=0)
            raw_basis = prov.get("gate_basis")
            if isinstance(raw_basis, str):
                basis_ok = bool(raw_basis.strip())
            elif isinstance(raw_basis, (list, tuple)):
                basis_ok = len(raw_basis) > 0 and all(isinstance(tok, str) and bool(tok.strip()) for tok in raw_basis)
            else:
                basis_ok = False
            if not basis_ok:
                raise ValueError(
                    f"hardware_tier='{self.hardware_tier}' requires non-empty 'gate_basis' in hardware_provenance."
                )

            platform = str(prov.get("platform", "superconducting")).lower()
            is_trapped_ion = bool(
                re.search(
                    r"(?:^|[^a-z])(trapped[_ -]?ion|ion[_ -]?trap|ionq|quantinuum|ion)(?:$|[^a-z])",
                    platform,
                )
            )
            max_n2q_5a = 150 if is_trapped_ion else 400
            max_d2q_5a = 60 if is_trapped_ion else 120
            f_est_val: float | None = (
                _parse_provenance_fidelity(prov, "f_est", tier=self.hardware_tier)
                if prov.get("f_est") is not None
                else None
            )

            if self.hardware_tier == "5A_NISQ":
                if n_2q > max_n2q_5a or d_2q > max_d2q_5a:
                    raise ValueError(
                        f"hardware_tier='5A_NISQ' ceiling exceeded (n_2q={n_2q} > {max_n2q_5a} or "
                        f"depth_2q={d_2q} > {max_d2q_5a}); declare '5A_Mid_NISQ' or '5B_Early_FTQC'."
                    )
                if f_est_val is not None and f_est_val < 0.25:
                    raise ValueError(f"hardware_tier='5A_NISQ' requires f_est >= 0.25 (got {f_est_val:.4f}).")
            elif self.hardware_tier == "5A_Mid_NISQ":
                if n_2q > 2000:
                    raise ValueError(
                        f"hardware_tier='5A_Mid_NISQ' requires n_2q_gates <= 2000 (got {n_2q}); "
                        "declare '5B_Early_FTQC'."
                    )
                within_5a = n_2q <= max_n2q_5a and d_2q <= max_d2q_5a and (f_est_val is None or f_est_val >= 0.25)
                if within_5a:
                    raise ValueError(
                        "Circuits satisfying all 5A_NISQ ceilings must declare hardware_tier='5A_NISQ' "
                        "(MECE partition)."
                    )
            elif self.hardware_tier == "5B_Early_FTQC":
                if "data_loading_2q_gates" not in prov or "evolution_2q_gates" not in prov:
                    raise ValueError(
                        "hardware_tier='5B_Early_FTQC' must separately report "
                        "'data_loading_2q_gates' and 'evolution_2q_gates' in hardware_provenance."
                    )
                _parse_provenance_int(prov, "data_loading_2q_gates", tier=self.hardware_tier, min_value=0)
                _parse_provenance_int(prov, "evolution_2q_gates", tier=self.hardware_tier, min_value=0)
                if n_2q <= 2000 and self.quantum_execution_mode != "subspace_reference_sim":
                    raise ValueError(
                        f"hardware_tier='5B_Early_FTQC' requires n_2q_gates > 2000 (got {n_2q}); "
                        "use '5A_NISQ' or '5A_Mid_NISQ' for <= 2000 2q gates."
                    )


class SolverOutput(_StrictJsonModel):
    """Validated per-residue scores, optional N x N matrix, block partition, and compute breakdown."""

    target_id: str
    residue_keys: list[str]
    residue_scores: list[float]
    connectivity_matrix: list[list[float]] | None = None
    block_assignments: list[int] | None = None
    compute_breakdown: dict[str, Any] | None = None
    metadata: SolverMetadata
    runtime_sec: float = 0.0

    @field_validator("residue_scores", mode="before")
    @classmethod
    def _reject_bool_residue_scores(cls, v: Any) -> Any:
        return _reject_nested_bools(v, "residue_scores")

    @field_validator("connectivity_matrix", mode="before")
    @classmethod
    def _reject_bool_connectivity_matrix(cls, v: Any) -> Any:
        return _reject_nested_bools(v, "connectivity_matrix")

    @field_validator("runtime_sec", mode="before")
    @classmethod
    def _reject_bool_runtime_sec(cls, v: Any) -> Any:
        if isinstance(v, (bool, np.bool_)):
            raise ValueError("runtime_sec must be a finite non-negative float, not bool.")
        if isinstance(v, (complex, np.complexfloating)):
            raise ValueError("runtime_sec must be a finite non-negative float, not complex.")
        return v

    @field_validator("block_assignments", mode="before")
    @classmethod
    def _validate_block_assignments_strict(cls, v: Any) -> Any:
        if v is None:
            return None
        return validate_strict_int_sequence(v, "block_assignments", int64_bounds=True)

    @model_validator(mode="after")
    def _validate_shapes_and_finiteness(self) -> SolverOutput:
        n = len(self.residue_keys)
        if n == 0:
            raise ValueError("residue_keys must be non-empty")
        if len(set(self.residue_keys)) != n:
            raise ValueError("residue_keys must contain unique keys (duplicates detected)")
        if len(self.residue_scores) != n:
            raise ValueError(f"residue_scores length ({len(self.residue_scores)}) must match residue_keys length ({n})")
        if not all(math.isfinite(score) for score in self.residue_scores):
            raise ValueError("residue_scores must contain only finite values (no NaN/Inf)")
        if not math.isfinite(self.runtime_sec) or self.runtime_sec < 0.0:
            raise ValueError("runtime_sec must be finite and non-negative")

        if self.block_assignments is not None and len(self.block_assignments) != n:
            raise ValueError(
                f"block_assignments length ({len(self.block_assignments)}) must match residue_keys length ({n})"
            )

        if self.connectivity_matrix is not None:
            if len(self.connectivity_matrix) != n:
                raise ValueError(f"connectivity_matrix row count ({len(self.connectivity_matrix)}) must match N={n}")
            for row_idx, row in enumerate(self.connectivity_matrix):
                if len(row) != n:
                    raise ValueError(f"connectivity_matrix row {row_idx} length ({len(row)}) must match N={n}")
                if not all(math.isfinite(val) for val in row):
                    raise ValueError(f"connectivity_matrix row {row_idx} contains non-finite values (NaN/Inf)")
        return self


class EvalTaskInput(_StrictJsonModel):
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

    @field_validator("n_residues", "seed", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"EvalTaskInput.{info.field_name}")

    @field_validator("beta", mode="before")
    @classmethod
    def _reject_bool_beta(cls, v: Any) -> Any:
        return _reject_bool_float_before(v, "EvalTaskInput.beta")

    @field_validator("beta", mode="after")
    @classmethod
    def _validate_finite_beta(cls, v: float) -> float:
        res = _validate_finite_float_after(v, "EvalTaskInput.beta")
        return float(res) if res is not None else v

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> EvalTaskInput:
        if self.n_residues < 0:
            raise ValueError(f"EvalTaskInput.n_residues must be >= 0, got {self.n_residues!r}.")
        if not math.isfinite(float(self.beta)) or float(self.beta) <= 0.0:
            raise ValueError(f"EvalTaskInput.beta must be finite and > 0, got {self.beta!r}.")
        return self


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


class TargetEvalRecord(_StrictJsonModel):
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
    compute_breakdown: dict[str, Any] | None = None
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
    coarse_oracle_ceiling_pr_auc: float | None = None
    block_rank_recall_at_5: float | None = None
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

    @field_validator("n_residues", "n_distal_eligible", "n_allosteric_distal", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"TargetEvalRecord.{info.field_name}")

    @field_validator(
        "runtime_sec",
        "pr_auc",
        "auroc",
        "ef_5pct",
        "ef_10pct",
        "max_ji_top5",
        "oracle_ceiling_max_ji",
        "symmetry_collapsed_max_ji_top5",
        "native_pocket_max_ji_top5",
        "coarse_oracle_ceiling_pr_auc",
        "block_rank_recall_at_5",
        "dca_min",
        "dcc_min",
        "pi_p",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"TargetEvalRecord.{info.field_name}")

    @field_validator(
        "runtime_sec",
        "pr_auc",
        "auroc",
        "ef_5pct",
        "ef_10pct",
        "max_ji_top5",
        "oracle_ceiling_max_ji",
        "symmetry_collapsed_max_ji_top5",
        "native_pocket_max_ji_top5",
        "coarse_oracle_ceiling_pr_auc",
        "block_rank_recall_at_5",
        "dca_min",
        "dcc_min",
        "pi_p",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"TargetEvalRecord.{info.field_name}")

    @model_validator(mode="after")
    def _validate_runtime_sec(self) -> TargetEvalRecord:
        if not math.isfinite(self.runtime_sec) or self.runtime_sec < 0.0:
            raise ValueError(
                f"TargetEvalRecord.runtime_sec must be finite and non-negative (got {self.runtime_sec!r})."
            )
        for fname in (
            "pr_auc",
            "auroc",
            "max_ji_top5",
            "pi_p",
            "oracle_ceiling_max_ji",
            "symmetry_collapsed_max_ji_top5",
            "native_pocket_max_ji_top5",
            "coarse_oracle_ceiling_pr_auc",
            "block_rank_recall_at_5",
        ):
            val = getattr(self, fname)
            if val is not None and (val < 0.0 or val > 1.0):
                raise ValueError(f"TargetEvalRecord.{fname} must be in [0.0, 1.0] (got {val!r}).")
        for fname in ("ef_5pct", "ef_10pct", "dca_min", "dcc_min"):
            val = getattr(self, fname)
            if val is not None and val < 0.0:
                raise ValueError(f"TargetEvalRecord.{fname} must be >= 0.0 (got {val!r}).")
        for fname in ("n_residues", "n_distal_eligible", "n_allosteric_distal"):
            val_i = int(getattr(self, fname))
            if val_i < 0:
                raise ValueError(f"TargetEvalRecord.{fname} must be >= 0 (got {val_i!r}).")
        if self.n_distal_eligible > self.n_residues:
            raise ValueError(
                f"TargetEvalRecord.n_distal_eligible ({self.n_distal_eligible}) must be <= "
                f"n_residues ({self.n_residues})."
            )
        if self.n_allosteric_distal > self.n_distal_eligible:
            raise ValueError(
                f"TargetEvalRecord.n_allosteric_distal ({self.n_allosteric_distal}) must be <= "
                f"n_distal_eligible ({self.n_distal_eligible})."
            )
        return self


class EvaluationRunReport(_StrictJsonModel):
    """Complete provenance-locked evaluation report for a single solver on a tier."""

    harness_version: str = HARNESS_VERSION
    timestamp_utc: str
    git_commit_sha: str
    git_dirty: bool = False
    tier: BenchmarkTier
    eval_mode: Literal["fast", "full"]
    nulls_mode: Literal["not_run", "live_full", "simulator_matched", "offline_omitted"] = "not_run"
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

    @field_validator(
        "seed",
        "n_targets_total",
        "n_evaluated",
        "n_blind",
        "n_failed",
        mode="before",
    )
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"EvaluationRunReport.{info.field_name}")

    @field_validator("beta", "timeout_sec", "stall_timeout_sec", mode="before")
    @classmethod
    def _reject_bool_or_nonfinite_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"EvaluationRunReport.{info.field_name}")

    @model_validator(mode="after")
    def _validate_finite_beta(self) -> EvaluationRunReport:
        if not math.isfinite(float(self.beta)) or float(self.beta) <= 0.0:
            raise ValueError(f"EvaluationRunReport.beta must be finite and > 0, got {self.beta!r}.")
        if not math.isfinite(float(self.timeout_sec)) or float(self.timeout_sec) <= 0.0:
            raise ValueError(f"EvaluationRunReport.timeout_sec must be finite and > 0, got {self.timeout_sec!r}.")
        if not math.isfinite(float(self.stall_timeout_sec)) or float(self.stall_timeout_sec) <= 0.0:
            raise ValueError(
                f"EvaluationRunReport.stall_timeout_sec must be finite and > 0, got {self.stall_timeout_sec!r}."
            )
        for fname in ("n_targets_total", "n_evaluated", "n_blind", "n_failed"):
            val = int(getattr(self, fname))
            if val < 0:
                raise ValueError(f"EvaluationRunReport.{fname} must be >= 0, got {val!r}.")
        return self


class PairwiseComparisonResult(_StrictJsonModel):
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
        "track_C_vs_A_coarsened_canonical",
        "track_C_vs_B_hardware_constrained",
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
    holm_mathematically_infeasible: bool = False
    global_holm_mathematically_infeasible: bool = False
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
    tost_rope_equivalence: dict[str, Any] | None = None
    bayesian_signed_rank: dict[str, float] | None = None
    verdict: Literal[
        "SUPERIOR",
        "NOT_SUPERIOR",
        "CROSS_TRACK_UNCOMPARABLE",
        "SEED_REGIME_UNCOMPARABLE",
    ]
    stratum_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    covariate_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cluster_collapsed_summary: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "n_paired_targets",
        "n_family_tests",
        "global_holm_family_size",
        mode="before",
    )
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"PairwiseComparisonResult.{info.field_name}")

    @field_validator(
        "global_p_holm_pr_auc",
        "global_p_holm_auroc",
        "global_cc_p_holm_pr_auc",
        "global_cc_p_holm_auroc",
        "mean_pr_auc_baseline",
        "mean_pr_auc_candidate",
        "delta_pr_auc",
        "mean_auroc_baseline",
        "mean_auroc_candidate",
        "delta_auroc",
        "mean_max_ji_top5_baseline",
        "mean_max_ji_top5_candidate",
        "delta_max_ji_top5",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"PairwiseComparisonResult.{info.field_name}")

    @field_validator(
        "global_p_holm_pr_auc",
        "global_p_holm_auroc",
        "global_cc_p_holm_pr_auc",
        "global_cc_p_holm_auroc",
        "mean_pr_auc_baseline",
        "mean_pr_auc_candidate",
        "delta_pr_auc",
        "mean_auroc_baseline",
        "mean_auroc_candidate",
        "delta_auroc",
        "mean_max_ji_top5_baseline",
        "mean_max_ji_top5_candidate",
        "delta_max_ji_top5",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"PairwiseComparisonResult.{info.field_name}")

    @field_validator("bayesian_signed_rank", mode="before")
    @classmethod
    def _reject_bool_bsr(cls, v: Any) -> Any:
        return _reject_bool_dict_floats(v, "PairwiseComparisonResult.bayesian_signed_rank")

    @field_validator("bayesian_signed_rank", mode="after")
    @classmethod
    def _validate_finite_bsr(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_finite_dict_floats(v, "PairwiseComparisonResult.bayesian_signed_rank")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> PairwiseComparisonResult:
        if self.n_paired_targets < 0:
            raise ValueError(f"PairwiseComparisonResult.n_paired_targets must be >= 0, got {self.n_paired_targets!r}.")
        if self.n_family_tests < 0:
            raise ValueError(f"PairwiseComparisonResult.n_family_tests must be >= 0, got {self.n_family_tests!r}.")
        if self.global_holm_family_size is not None and self.global_holm_family_size < 1:
            raise ValueError(
                f"PairwiseComparisonResult.global_holm_family_size must be >= 1, got {self.global_holm_family_size!r}."
            )
        for fname in (
            "global_p_holm_pr_auc",
            "global_p_holm_auroc",
            "global_cc_p_holm_pr_auc",
            "global_cc_p_holm_auroc",
            "mean_pr_auc_baseline",
            "mean_pr_auc_candidate",
            "mean_auroc_baseline",
            "mean_auroc_candidate",
            "mean_max_ji_top5_baseline",
            "mean_max_ji_top5_candidate",
        ):
            val = getattr(self, fname)
            if val is not None and (float(val) < 0.0 or float(val) > 1.0):
                raise ValueError(f"PairwiseComparisonResult.{fname} must be in [0.0, 1.0], got {val!r}.")
        for fname in ("delta_pr_auc", "delta_auroc", "delta_max_ji_top5"):
            val = float(getattr(self, fname))
            if val < -1.0 or val > 1.0:
                raise ValueError(f"PairwiseComparisonResult.{fname} must be in [-1.0, 1.0], got {val!r}.")
        return self


class ComparisonReport(_StrictJsonModel):
    """Multi-solver paired leaderboard and neutral superiority comparison report."""

    harness_version: str = HARNESS_VERSION
    timestamp_utc: str
    tier: str
    eval_mode: str
    manifest_sha256: str
    baseline_solver: str = ""
    baseline_path: str
    candidate_paths: list[str]
    taxonomy_group_filter: str | None = None
    target_subset_applied: dict[str, Any] | None = None
    unverified_invariance_warning: bool = False
    offline_nulls_asymmetry_warning: bool = False
    rank1_stability: dict[str, float] | None = None
    leaderboard: list[dict[str, Any]] = Field(default_factory=list)
    comparisons: list[PairwiseComparisonResult] = Field(default_factory=list)

    @field_validator("rank1_stability", mode="before")
    @classmethod
    def _reject_bool_rank1_stability(cls, v: Any) -> Any:
        return _reject_bool_dict_floats(v, "ComparisonReport.rank1_stability")

    @field_validator("rank1_stability", mode="after")
    @classmethod
    def _validate_finite_rank1_stability(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_finite_dict_floats(v, "ComparisonReport.rank1_stability")


class SpecificityTargetRecord(_StrictJsonModel):
    """Per-target specificity evaluation record for positive or rigid-negative structures."""

    target_id: str
    cohort: Literal["positive", "rigid_negative"]
    tier: str
    n_residues: int
    n_surface_eligible: int
    status: Literal["ok", "ok_no_pocket_detected"] | TargetFailureStatus
    error_message: str | None = None
    runtime_sec: float = 0.0
    top1_score: float = 0.0
    z_spatial: float = 0.0
    z_spatial_penalized: float | None = None
    z_spatial_size_residualized: float | None = None
    z_spatial_saturated_ties: bool = False
    h_star_annular_max: float = 0.0
    h_star_annular_size_residualized: float | None = None
    z_spatial_annular: float = 0.0
    z_spatial_annular_size_residualized: float | None = None
    perm_mean: float = 0.0
    perm_sd: float = 0.0
    n_spatial_permutations: int = 50
    top5_hit: bool | None = None
    pseudo_orthosteric_keys: list[str] = Field(default_factory=list)

    @field_validator("n_residues", "n_surface_eligible", "n_spatial_permutations", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"SpecificityTargetRecord.{info.field_name}")

    @field_validator(
        "runtime_sec",
        "top1_score",
        "z_spatial",
        "z_spatial_penalized",
        "z_spatial_size_residualized",
        "h_star_annular_max",
        "h_star_annular_size_residualized",
        "z_spatial_annular",
        "z_spatial_annular_size_residualized",
        "perm_mean",
        "perm_sd",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"SpecificityTargetRecord.{info.field_name}")

    @field_validator(
        "runtime_sec",
        "top1_score",
        "z_spatial",
        "z_spatial_penalized",
        "z_spatial_size_residualized",
        "h_star_annular_max",
        "h_star_annular_size_residualized",
        "z_spatial_annular",
        "z_spatial_annular_size_residualized",
        "perm_mean",
        "perm_sd",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"SpecificityTargetRecord.{info.field_name}")

    @model_validator(mode="after")
    def _validate_runtime_sec(self) -> SpecificityTargetRecord:
        if not math.isfinite(self.runtime_sec) or self.runtime_sec < 0.0:
            raise ValueError(
                f"SpecificityTargetRecord.runtime_sec must be finite and non-negative (got {self.runtime_sec!r})."
            )
        for fname in ("n_residues", "n_surface_eligible", "n_spatial_permutations"):
            val = int(getattr(self, fname))
            if val < 0:
                raise ValueError(f"SpecificityTargetRecord.{fname} must be >= 0, got {val!r}.")
        if float(self.perm_sd) < 0.0:
            raise ValueError(f"SpecificityTargetRecord.perm_sd must be >= 0.0, got {self.perm_sd!r}.")
        return self


class SpecificityReport(_StrictJsonModel):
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
    n_positive_no_pocket: int = 0
    n_positive_saturated_ties: int = 0
    n_negative_total: int = 0
    n_negative_failed: int = 0
    n_negative_no_pocket: int = 0
    n_negative_saturated_ties: int = 0
    z_spatial_sep_auroc: float | None = None
    size_residualized_sep_auroc: float | None = None
    h_star_annular_sep_auroc: float | None = None
    h_star_annular_size_residualized_sep_auroc: float | None = None
    z_spatial_annular_sep_auroc: float | None = None
    z_spatial_annular_size_residualized_sep_auroc: float | None = None
    raw_top1_size_residualized_sep_auroc: float | None = None
    raw_top1_sep_auroc_confounded_diagnostic: float | None = None
    adaptive_z_threshold: float | None = None
    adaptive_threshold_source: str | None = None
    adaptive_far: float | None = None
    n_false_alarms: int | None = None
    adaptive_z_resid_threshold: float | None = None
    adaptive_far_size_residualized: float | None = None
    n_false_alarms_size_residualized: int | None = None
    adaptive_annular_threshold: float | None = None
    adaptive_far_annular: float | None = None
    n_false_alarms_annular: int | None = None
    size_ols_slope_log_nsurf: float | None = None
    size_ols_r_squared: float | None = None
    z_spatial_size_ols_slope_log_nsurf: float | None = None
    z_spatial_size_ols_r_squared: float | None = None
    z_spatial_neg_only_ols_slope_log_nsurf: float | None = None
    positive_records: list[SpecificityTargetRecord] = Field(default_factory=list)
    negative_records: list[SpecificityTargetRecord] = Field(default_factory=list)
    pseudo_seed_diagnostic: dict[str, Any] | None = None

    @field_validator(
        "seed",
        "n_spatial_permutations",
        "n_positive_total",
        "n_positive_failed",
        "n_positive_no_pocket",
        "n_positive_saturated_ties",
        "n_negative_total",
        "n_negative_failed",
        "n_negative_no_pocket",
        "n_negative_saturated_ties",
        "n_false_alarms",
        "n_false_alarms_size_residualized",
        "n_false_alarms_annular",
        mode="before",
    )
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"SpecificityReport.{info.field_name}")

    @field_validator(
        "beta",
        "timeout_sec",
        "stall_timeout_sec",
        "z_spatial_sep_auroc",
        "size_residualized_sep_auroc",
        "h_star_annular_sep_auroc",
        "h_star_annular_size_residualized_sep_auroc",
        "z_spatial_annular_sep_auroc",
        "z_spatial_annular_size_residualized_sep_auroc",
        "raw_top1_size_residualized_sep_auroc",
        "raw_top1_sep_auroc_confounded_diagnostic",
        "adaptive_z_threshold",
        "adaptive_far",
        "adaptive_z_resid_threshold",
        "adaptive_far_size_residualized",
        "adaptive_annular_threshold",
        "adaptive_far_annular",
        "size_ols_slope_log_nsurf",
        "size_ols_r_squared",
        "z_spatial_size_ols_slope_log_nsurf",
        "z_spatial_size_ols_r_squared",
        "z_spatial_neg_only_ols_slope_log_nsurf",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"SpecificityReport.{info.field_name}")

    @field_validator(
        "beta",
        "timeout_sec",
        "stall_timeout_sec",
        "z_spatial_sep_auroc",
        "size_residualized_sep_auroc",
        "h_star_annular_sep_auroc",
        "h_star_annular_size_residualized_sep_auroc",
        "z_spatial_annular_sep_auroc",
        "z_spatial_annular_size_residualized_sep_auroc",
        "raw_top1_size_residualized_sep_auroc",
        "raw_top1_sep_auroc_confounded_diagnostic",
        "adaptive_z_threshold",
        "adaptive_far",
        "adaptive_z_resid_threshold",
        "adaptive_far_size_residualized",
        "adaptive_annular_threshold",
        "adaptive_far_annular",
        "size_ols_slope_log_nsurf",
        "size_ols_r_squared",
        "z_spatial_size_ols_slope_log_nsurf",
        "z_spatial_size_ols_r_squared",
        "z_spatial_neg_only_ols_slope_log_nsurf",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"SpecificityReport.{info.field_name}")

    @model_validator(mode="after")
    def _validate_positive_timeouts(self) -> SpecificityReport:
        if not math.isfinite(float(self.beta)) or float(self.beta) <= 0.0:
            raise ValueError(f"SpecificityReport.beta must be finite and > 0, got {self.beta!r}.")
        if not math.isfinite(float(self.timeout_sec)) or float(self.timeout_sec) <= 0.0:
            raise ValueError(f"SpecificityReport.timeout_sec must be finite and > 0, got {self.timeout_sec!r}.")
        if not math.isfinite(float(self.stall_timeout_sec)) or float(self.stall_timeout_sec) <= 0.0:
            raise ValueError(
                f"SpecificityReport.stall_timeout_sec must be finite and > 0, got {self.stall_timeout_sec!r}."
            )
        for fname in (
            "n_spatial_permutations",
            "n_positive_total",
            "n_positive_failed",
            "n_positive_no_pocket",
            "n_positive_saturated_ties",
            "n_negative_total",
            "n_negative_failed",
            "n_negative_no_pocket",
            "n_negative_saturated_ties",
            "n_false_alarms",
            "n_false_alarms_size_residualized",
            "n_false_alarms_annular",
        ):
            val = getattr(self, fname)
            if val is not None and int(val) < 0:
                raise ValueError(f"SpecificityReport.{fname} must be >= 0, got {val!r}.")
        for fname in (
            "z_spatial_sep_auroc",
            "size_residualized_sep_auroc",
            "h_star_annular_sep_auroc",
            "h_star_annular_size_residualized_sep_auroc",
            "z_spatial_annular_sep_auroc",
            "z_spatial_annular_size_residualized_sep_auroc",
            "raw_top1_size_residualized_sep_auroc",
            "raw_top1_sep_auroc_confounded_diagnostic",
            "adaptive_far",
            "adaptive_far_size_residualized",
            "adaptive_far_annular",
            "size_ols_r_squared",
            "z_spatial_size_ols_r_squared",
        ):
            val_f = getattr(self, fname)
            if val_f is not None and (float(val_f) < 0.0 or float(val_f) > 1.0):
                raise ValueError(f"SpecificityReport.{fname} must be in [0.0, 1.0], got {val_f!r}.")
        return self


# ---------------------------------------------------------------------------
# Offline External Predictions Provenance Validation
# ---------------------------------------------------------------------------


def validate_external_predictions_provenance(
    raw_doc: dict[str, Any],
    metadata: SolverMetadata,
    *,
    expected_manifest_sha: str | None = None,
    expected_beta: float | None = None,
    require_invariance: bool = False,
) -> None:
    """Validate mandatory seed_regime, manifest_sha256, beta, and reject honor-system invariance."""
    raw_regime = raw_doc.get("seed_regime")
    if raw_regime is None or not str(raw_regime).strip():
        raise ValueError(
            "Predictions JSON must explicitly declare 'seed_regime' ('seeded' or 'unseeded') "
            "matching metadata.uses_orthosteric_seed (Protocol v3.5)."
        )
    regime_str = str(raw_regime).strip().lower()
    if regime_str not in ("seeded", "unseeded"):
        raise ValueError(f"Invalid seed_regime '{raw_regime}' in predictions JSON (expected 'seeded' or 'unseeded').")
    if regime_str == "seeded" and not metadata.uses_orthosteric_seed:
        raise ValueError(
            "Seed-regime inconsistency: solver declares uses_orthosteric_seed=False "
            "but predictions file declares seed_regime='seeded'."
        )
    if regime_str == "unseeded" and metadata.uses_orthosteric_seed:
        raise ValueError(
            "Seed-regime inconsistency: solver declares uses_orthosteric_seed=True "
            "but predictions file declares seed_regime='unseeded'."
        )

    for bool_key in ("used_orthosteric_keys", "include_orthosteric_keys"):
        if bool_key in raw_doc and raw_doc[bool_key] is not None:
            raw_flag = raw_doc[bool_key]
            if not isinstance(raw_flag, bool):
                raise ValueError(
                    f"Invalid '{bool_key}' in predictions JSON: expected boolean (true/false), "
                    f"got {type(raw_flag).__name__} ({raw_flag!r})."
                )
            if raw_flag != bool(metadata.uses_orthosteric_seed):
                raise ValueError(
                    f"Seed-regime inconsistency: solver declares uses_orthosteric_seed={metadata.uses_orthosteric_seed} "
                    f"but predictions file declares {bool_key}={raw_flag}."
                )

    raw_sha = raw_doc.get("manifest_sha256")
    if raw_sha is not None and expected_manifest_sha is not None:
        if str(raw_sha).strip() != str(expected_manifest_sha).strip():
            raise ValueError(
                f"Provenance mismatch: predictions manifest_sha256='{raw_sha}' != "
                f"expected tier manifest_sha256='{expected_manifest_sha}'."
            )

    raw_beta = raw_doc.get("beta")
    if raw_beta is not None and expected_beta is not None:
        if isinstance(raw_beta, bool):
            raise ValueError(f"Provenance mismatch: predictions beta={raw_beta!r} must be a finite number, not bool.")
        try:
            beta_val = float(raw_beta)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Provenance mismatch: predictions beta={raw_beta!r} is not a valid number.") from exc
        if not math.isfinite(beta_val) or abs(beta_val - float(expected_beta)) > 1e-9:
            raise ValueError(f"Provenance mismatch: predictions beta={raw_beta} != expected beta={expected_beta}.")

    # Never accept self-attested honor-system 'invariance_check' without verifiable probes.
    has_probe_preds = raw_doc.get("invariance_predictions") is not None
    if require_invariance and not has_probe_preds:
        raise ValueError(
            "Honor-system 'invariance_check' is no longer accepted when require_invariance=True "
            "(Protocol v3.5). Export SE(3)+permuted probes via 'evalpipe export-inputs --with-invariance-probes' "
            "and supply 'invariance_predictions' for independent harness verification."
        )


# ---------------------------------------------------------------------------
# Pydantic Schema-Validated Compact Distillation Models (Schema v4.0.0)
# ---------------------------------------------------------------------------


class _DistilledDocumentHeader(_StrictJsonModel):
    """Shared provenance header for schema v4.0.0 panel-separated distilled result ledgers."""

    schema_version: str = DISTILLED_SCHEMA_VERSION
    harness_version: str = HARNESS_VERSION
    protocol_version: str = PROTOCOL_VERSION
    dataset_version: str = DATASET_VERSION
    dataset_tier: BenchmarkTier = "tier1_dev"
    manifest_sha256: str
    git_commit_sha: str = "unknown"
    timestamp_utc: str = ""
    eval_mode: Literal["fast", "full"] = "full"
    seed: int = 42
    beta: float = 0.5

    @field_validator("seed", mode="before")
    @classmethod
    def _reject_bool_seed(cls, v: Any) -> Any:
        return _reject_bool_int_before(v, f"{cls.__name__}.seed")

    @field_validator("beta", mode="before")
    @classmethod
    def _reject_bool_beta(cls, v: Any) -> Any:
        return _reject_bool_float_before(v, f"{cls.__name__}.beta")

    @field_validator("beta", mode="after")
    @classmethod
    def _validate_finite_beta(cls, v: float) -> float:
        res = _validate_finite_float_after(v, f"{cls.__name__}.beta")
        return float(res) if res is not None else v

    @model_validator(mode="after")
    def _validate_header_bounds(self) -> _DistilledDocumentHeader:
        if not self.manifest_sha256 or not self.manifest_sha256.strip():
            raise ValueError(f"{type(self).__name__}.manifest_sha256 must be non-empty.")
        if float(self.beta) <= 0.0:
            raise ValueError(f"{type(self).__name__}.beta must be > 0.0, got {self.beta!r}.")
        return self

    def to_compact_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict omitting permanently-``None`` optional keys."""
        return self.model_dump(mode="json", exclude_none=True)


class DistilledControl2ASummary(_StrictJsonModel):
    """Schema-validated summary of Universal Control 2A separating patch-level vs residue-level stats."""

    n_evaluated: int = 0
    n_p_lt_005: int = 0
    n_p_residue_lt_005: int = 0
    mean_patch_z_score: float | None = None
    median_patch_z_score: float | None = None
    mean_residue_z_score: float | None = None
    median_p_primary: float | None = None
    patch_null_strategy: str = "single_patch_symmetry_preserving"

    @field_validator("n_evaluated", "n_p_lt_005", "n_p_residue_lt_005", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledControl2ASummary.{info.field_name}")

    @field_validator(
        "mean_patch_z_score",
        "median_patch_z_score",
        "mean_residue_z_score",
        "median_p_primary",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"DistilledControl2ASummary.{info.field_name}")

    @field_validator(
        "mean_patch_z_score",
        "median_patch_z_score",
        "mean_residue_z_score",
        "median_p_primary",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"DistilledControl2ASummary.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledControl2ASummary:
        for fname in ("n_evaluated", "n_p_lt_005", "n_p_residue_lt_005"):
            val = int(getattr(self, fname))
            if val < 0:
                raise ValueError(f"DistilledControl2ASummary.{fname} must be >= 0, got {val!r}.")
        if self.n_p_lt_005 > self.n_evaluated:
            raise ValueError(
                f"DistilledControl2ASummary.n_p_lt_005 ({self.n_p_lt_005}) must be <= n_evaluated ({self.n_evaluated})."
            )
        if self.median_p_primary is not None and (
            float(self.median_p_primary) < 0.0 or float(self.median_p_primary) > 1.0
        ):
            raise ValueError(
                f"DistilledControl2ASummary.median_p_primary must be in [0.0, 1.0], got {self.median_p_primary!r}."
            )
        return self


class DistilledMetricBlock(_StrictJsonModel):
    """Compact metric block distilled directly from ``EvaluationRunReport.aggregate_summary``."""

    n: int = 0
    n_ok: int = 0
    n_failed: int = 0
    completion_rate: float = 0.0
    mean_pr_auc: float | None = None
    median_pr_auc: float | None = None
    mean_auroc: float | None = None
    mean_ef_5pct: float | None = None
    mean_ef_10pct: float | None = None
    mean_max_ji_top5: float | None = None
    top1_hit_rate: float | None = None
    top3_hit_rate: float | None = None
    top5_hit_rate: float | None = None
    top5_any_overlap_rate: float | None = None
    mean_oracle_ceiling_max_ji: float | None = None
    mean_symmetry_collapsed_max_ji_top5: float | None = None
    symmetry_collapsed_top5_hit_rate: float | None = None
    mean_native_pocket_max_ji_top5: float | None = None
    native_pocket_top5_hit_rate: float | None = None
    dca_hit_4a_rate: float | None = None
    dcc_hit_10a_rate: float | None = None
    median_runtime_sec: float = 0.0
    mean_runtime_sec: float = 0.0

    @field_validator("n", "n_ok", "n_failed", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledMetricBlock.{info.field_name}")

    @field_validator(
        "completion_rate",
        "mean_pr_auc",
        "median_pr_auc",
        "mean_auroc",
        "mean_ef_5pct",
        "mean_ef_10pct",
        "mean_max_ji_top5",
        "top1_hit_rate",
        "top3_hit_rate",
        "top5_hit_rate",
        "top5_any_overlap_rate",
        "mean_oracle_ceiling_max_ji",
        "mean_symmetry_collapsed_max_ji_top5",
        "symmetry_collapsed_top5_hit_rate",
        "mean_native_pocket_max_ji_top5",
        "native_pocket_top5_hit_rate",
        "dca_hit_4a_rate",
        "dcc_hit_10a_rate",
        "median_runtime_sec",
        "mean_runtime_sec",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"DistilledMetricBlock.{info.field_name}")

    @field_validator(
        "completion_rate",
        "mean_pr_auc",
        "median_pr_auc",
        "mean_auroc",
        "mean_ef_5pct",
        "mean_ef_10pct",
        "mean_max_ji_top5",
        "top1_hit_rate",
        "top3_hit_rate",
        "top5_hit_rate",
        "top5_any_overlap_rate",
        "mean_oracle_ceiling_max_ji",
        "mean_symmetry_collapsed_max_ji_top5",
        "symmetry_collapsed_top5_hit_rate",
        "mean_native_pocket_max_ji_top5",
        "native_pocket_top5_hit_rate",
        "dca_hit_4a_rate",
        "dcc_hit_10a_rate",
        "median_runtime_sec",
        "mean_runtime_sec",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"DistilledMetricBlock.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledMetricBlock:
        for fname in ("n", "n_ok", "n_failed"):
            val = int(getattr(self, fname))
            if val < 0:
                raise ValueError(f"DistilledMetricBlock.{fname} must be >= 0, got {val!r}.")
        if self.n_ok + self.n_failed > self.n:
            raise ValueError(
                f"DistilledMetricBlock.n_ok ({self.n_ok}) + n_failed ({self.n_failed}) must be <= n ({self.n})."
            )
        for fname in (
            "completion_rate",
            "mean_pr_auc",
            "median_pr_auc",
            "mean_auroc",
            "mean_max_ji_top5",
            "top1_hit_rate",
            "top3_hit_rate",
            "top5_hit_rate",
            "top5_any_overlap_rate",
            "mean_oracle_ceiling_max_ji",
            "mean_symmetry_collapsed_max_ji_top5",
            "symmetry_collapsed_top5_hit_rate",
            "mean_native_pocket_max_ji_top5",
            "native_pocket_top5_hit_rate",
            "dca_hit_4a_rate",
            "dcc_hit_10a_rate",
        ):
            val_f = getattr(self, fname)
            if val_f is not None and (float(val_f) < 0.0 or float(val_f) > 1.0):
                raise ValueError(f"DistilledMetricBlock.{fname} must be in [0.0, 1.0], got {val_f!r}.")
        for fname in ("mean_ef_5pct", "mean_ef_10pct", "median_runtime_sec", "mean_runtime_sec"):
            val_f = getattr(self, fname)
            if val_f is not None and float(val_f) < 0.0:
                raise ValueError(f"DistilledMetricBlock.{fname} must be >= 0.0, got {val_f!r}.")
        return self


class DistilledSolverSummary(_StrictJsonModel):
    """Schema-validated compact per-solver summary for ``experiments/results/*_tier1_summary.json``."""

    solver_name: str
    taxonomy_group: TaxonomyGroup
    hybrid_subtype: HybridSubtype | None = None
    track: Literal["A", "B", "C"]
    family: str
    uses_external_ml: bool
    uses_custom_graph: bool
    consumes_canonical_graph: bool
    uses_orthosteric_seed: bool
    r3_policy: R3Policy
    quantum_execution_mode: QuantumExecutionMode | None = None
    coarsening_regime: CoarseningRegime = "none"
    coarsening_k_blocks: int | None = None
    hardware_tier: HardwareTier = "classical_cpu_gpu"
    uses_se3_canonicalization: bool = False
    raw_native_se3_drift: float | None = None
    training_source: str | None = None
    n_evaluated: int
    n_failed: int
    invariance_passed: bool | None = None
    invariance_mode: str | None = None
    invariance_max_drift: float | None = None
    invariance_max_cmat_drift: float | None = None
    runtime_total_s: float = 0.0
    mean_pr_auc: float | None = None
    overall: DistilledMetricBlock
    preformed: DistilledMetricBlock
    cryptic: DistilledMetricBlock
    control2a: DistilledControl2ASummary
    zero_leakage_summary: dict[str, Any] | None = None
    r1_to_r2_summary: dict[str, Any] | None = None
    r1_to_r3_summary: dict[str, Any] | None = None
    specificity_summary: dict[str, Any] | None = None

    @field_validator("coarsening_k_blocks", "n_evaluated", "n_failed", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledSolverSummary.{info.field_name}")

    @field_validator(
        "raw_native_se3_drift",
        "invariance_max_drift",
        "invariance_max_cmat_drift",
        "runtime_total_s",
        "mean_pr_auc",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"DistilledSolverSummary.{info.field_name}")

    @field_validator(
        "raw_native_se3_drift",
        "invariance_max_drift",
        "invariance_max_cmat_drift",
        "runtime_total_s",
        "mean_pr_auc",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"DistilledSolverSummary.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledSolverSummary:
        if self.n_evaluated < 0:
            raise ValueError(f"DistilledSolverSummary.n_evaluated must be >= 0, got {self.n_evaluated!r}.")
        if self.n_failed < 0:
            raise ValueError(f"DistilledSolverSummary.n_failed must be >= 0, got {self.n_failed!r}.")
        if self.coarsening_k_blocks is not None and self.coarsening_k_blocks < 2:
            raise ValueError(
                f"DistilledSolverSummary.coarsening_k_blocks must be >= 2, got {self.coarsening_k_blocks!r}."
            )
        for fname in (
            "raw_native_se3_drift",
            "invariance_max_drift",
            "invariance_max_cmat_drift",
            "runtime_total_s",
        ):
            val_f = getattr(self, fname)
            if val_f is not None and float(val_f) < 0.0:
                raise ValueError(f"DistilledSolverSummary.{fname} must be >= 0.0, got {val_f!r}.")
        if self.mean_pr_auc is not None and (float(self.mean_pr_auc) < 0.0 or float(self.mean_pr_auc) > 1.0):
            raise ValueError(f"DistilledSolverSummary.mean_pr_auc must be in [0.0, 1.0], got {self.mean_pr_auc!r}.")
        return self

    def to_compact_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict omitting ``None`` keys (e.g. on auxiliary panels)."""
        return self.model_dump(mode="json", exclude_none=True)


class DistilledComparisonEntry(_StrictJsonModel):
    """Schema-validated compact pairwise comparison preserving ``p_holm_global``, TOST, and ROPE."""

    baseline_name: str
    candidate_name: str
    parity_status: str
    parity_comparable: bool
    n_paired_targets: int
    n_family_tests: int
    global_holm_family_size: int | None = None
    holm_mathematically_infeasible: bool = False
    global_holm_mathematically_infeasible: bool = False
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
    verdict: str
    pr_auc_gate: dict[str, Any]
    auroc_gate: dict[str, Any]
    prevalence_neutral_pass: bool | None = None
    tost_rope_equivalence: dict[str, Any] | None = None
    bayesian_signed_rank: dict[str, float] | None = None

    @field_validator(
        "n_paired_targets",
        "n_family_tests",
        "global_holm_family_size",
        mode="before",
    )
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledComparisonEntry.{info.field_name}")

    @field_validator(
        "mean_pr_auc_baseline",
        "mean_pr_auc_candidate",
        "delta_pr_auc",
        "mean_auroc_baseline",
        "mean_auroc_candidate",
        "delta_auroc",
        "mean_max_ji_top5_baseline",
        "mean_max_ji_top5_candidate",
        "delta_max_ji_top5",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"DistilledComparisonEntry.{info.field_name}")

    @field_validator(
        "mean_pr_auc_baseline",
        "mean_pr_auc_candidate",
        "delta_pr_auc",
        "mean_auroc_baseline",
        "mean_auroc_candidate",
        "delta_auroc",
        "mean_max_ji_top5_baseline",
        "mean_max_ji_top5_candidate",
        "delta_max_ji_top5",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"DistilledComparisonEntry.{info.field_name}")

    @field_validator("bayesian_signed_rank", mode="before")
    @classmethod
    def _reject_bool_bsr(cls, v: Any) -> Any:
        return _reject_bool_dict_floats(v, "DistilledComparisonEntry.bayesian_signed_rank")

    @field_validator("bayesian_signed_rank", mode="after")
    @classmethod
    def _validate_finite_bsr(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_finite_dict_floats(v, "DistilledComparisonEntry.bayesian_signed_rank")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledComparisonEntry:
        if self.n_paired_targets < 0:
            raise ValueError(f"DistilledComparisonEntry.n_paired_targets must be >= 0, got {self.n_paired_targets!r}.")
        if self.n_family_tests < 0:
            raise ValueError(f"DistilledComparisonEntry.n_family_tests must be >= 0, got {self.n_family_tests!r}.")
        if self.global_holm_family_size is not None and self.global_holm_family_size < 1:
            raise ValueError(
                f"DistilledComparisonEntry.global_holm_family_size must be >= 1, got {self.global_holm_family_size!r}."
            )
        for fname in (
            "mean_pr_auc_baseline",
            "mean_pr_auc_candidate",
            "mean_auroc_baseline",
            "mean_auroc_candidate",
            "mean_max_ji_top5_baseline",
            "mean_max_ji_top5_candidate",
        ):
            val_f = float(getattr(self, fname))
            if val_f < 0.0 or val_f > 1.0:
                raise ValueError(f"DistilledComparisonEntry.{fname} must be in [0.0, 1.0], got {val_f!r}.")
        for fname in ("delta_pr_auc", "delta_auroc", "delta_max_ji_top5"):
            val_f = float(getattr(self, fname))
            if val_f < -1.0 or val_f > 1.0:
                raise ValueError(f"DistilledComparisonEntry.{fname} must be in [-1.0, 1.0], got {val_f!r}.")
        return self


class DistilledComparisonReport(_StrictJsonModel):
    """Schema-validated compact comparison report with non-empty ``baseline_solver``."""

    baseline_solver: str
    n_family_tests: int
    unverified_invariance_warning: bool = False
    offline_nulls_asymmetry_warning: bool = False
    rank1_stability: dict[str, float] | None = None
    comparisons: list[DistilledComparisonEntry] = Field(default_factory=list)

    @field_validator("n_family_tests", mode="before")
    @classmethod
    def _reject_bool_n_family_tests(cls, v: Any) -> Any:
        return _reject_bool_int_before(v, "DistilledComparisonReport.n_family_tests")

    @field_validator("rank1_stability", mode="before")
    @classmethod
    def _reject_bool_rank1_stability(cls, v: Any) -> Any:
        return _reject_bool_dict_floats(v, "DistilledComparisonReport.rank1_stability")

    @field_validator("rank1_stability", mode="after")
    @classmethod
    def _validate_finite_rank1_stability(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_finite_dict_floats(v, "DistilledComparisonReport.rank1_stability")

    @model_validator(mode="after")
    def _validate_baseline_and_family_size(self) -> DistilledComparisonReport:
        if not self.baseline_solver or not self.baseline_solver.strip():
            raise ValueError("DistilledComparisonReport.baseline_solver must be non-empty.")
        if self.n_family_tests < 0:
            raise ValueError(
                f"DistilledComparisonReport.n_family_tests must be non-negative (got {self.n_family_tests})."
            )
        return self


class DistilledZeroLeakageRow(_StrictJsonModel):
    """Per-solver zero-leakage pairwise comparison row (L2/L3 or Strict-L0)."""

    solver_name: str
    uses_external_ml: bool
    n_clean: int
    vs_fpocket_volume: DistilledComparisonEntry | None = None
    vs_classical_leader: DistilledComparisonEntry | None = None
    vs_p2rank: DistilledComparisonEntry | None = None

    @field_validator("n_clean", mode="before")
    @classmethod
    def _reject_bool_n_clean(cls, v: Any) -> Any:
        return _reject_bool_int_before(v, "DistilledZeroLeakageRow.n_clean")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledZeroLeakageRow:
        if not self.solver_name.strip():
            raise ValueError("DistilledZeroLeakageRow.solver_name must be non-empty.")
        if self.n_clean < 0:
            raise ValueError(f"DistilledZeroLeakageRow.n_clean must be >= 0, got {self.n_clean!r}.")
        return self


class DistilledParadigmComparisonsReport(_DistilledDocumentHeader):
    """Uniform v4.0.0 comparison ledger across all 5 paradigms under ``*_tier1_comparisons.json``.

    Uses a uniform top-level ``families`` mapping across all 5 paradigms. Pure zero-ML
    paradigms (``classical``, ``quantum``) omit ``zero_leakage_comparisons_ref`` cleanly
    via ``to_compact_dict()``, while ML-bearing paradigms (``traditional_ml``,
    ``deep_learning``, ``hybrid``) link their sibling ``*_tier1_leakage_comparisons.json``.
    """

    taxonomy_group: TaxonomyGroup
    n_targets: int
    global_holm_family_size: int | None = None
    classical_leader: str | None = None
    families: dict[str, DistilledComparisonReport] = Field(default_factory=dict)
    detrending_ablation_pairs: list[DistilledComparisonEntry] | None = None
    zero_leakage_comparisons_ref: str | None = None

    @field_validator("n_targets", "global_holm_family_size", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledParadigmComparisonsReport.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledParadigmComparisonsReport:
        if self.n_targets < 0:
            raise ValueError(f"DistilledParadigmComparisonsReport.n_targets must be >= 0, got {self.n_targets!r}.")
        if self.global_holm_family_size is not None and self.global_holm_family_size < 1:
            raise ValueError(
                "DistilledParadigmComparisonsReport.global_holm_family_size must be >= 1, "
                f"got {self.global_holm_family_size!r}."
            )
        return self


class DistilledLeakageComparisonReport(_DistilledDocumentHeader):
    """Uniform v4.0.0 zero-leakage comparison ledger (``*_tier1_leakage_comparisons.json``)."""

    taxonomy_group: TaxonomyGroup
    n_targets: int
    global_holm_family_size: int | None = None
    classical_leader: str | None = None
    zero_leakage_l2_l3: list[DistilledZeroLeakageRow] = Field(default_factory=list)
    zero_leakage_strict_l0: list[DistilledZeroLeakageRow] = Field(default_factory=list)

    @field_validator("n_targets", "global_holm_family_size", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledLeakageComparisonReport.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledLeakageComparisonReport:
        if self.n_targets < 0:
            raise ValueError(f"DistilledLeakageComparisonReport.n_targets must be >= 0, got {self.n_targets!r}.")
        if self.global_holm_family_size is not None and self.global_holm_family_size < 1:
            raise ValueError(
                "DistilledLeakageComparisonReport.global_holm_family_size must be >= 1, "
                f"got {self.global_holm_family_size!r}."
            )
        return self


class DistilledSpecificitySolverRow(_StrictJsonModel):
    """Per-solver summary row for the dedicated ``*_aux_rigid_specificity.json`` panel."""

    solver_name: str
    taxonomy_group: TaxonomyGroup
    hybrid_subtype: HybridSubtype | None = None
    track: Literal["A", "B", "C"]
    uses_orthosteric_seed: bool
    status: Literal["ok", "not_applicable_seed_required"]
    reason: str | None = None
    n_positive_total: int = 0
    n_positive_failed: int = 0
    n_positive_no_pocket: int = 0
    n_positive_saturated_ties: int = 0
    n_negative_total: int = 0
    n_negative_failed: int = 0
    n_negative_no_pocket: int = 0
    n_negative_saturated_ties: int = 0
    n_spatial_permutations: int = 50
    z_spatial_sep_auroc: float | None = None
    size_residualized_sep_auroc: float | None = None
    h_star_annular_sep_auroc: float | None = None
    h_star_annular_size_residualized_sep_auroc: float | None = None
    z_spatial_annular_sep_auroc: float | None = None
    z_spatial_annular_size_residualized_sep_auroc: float | None = None
    raw_top1_size_residualized_sep_auroc: float | None = None
    raw_top1_sep_auroc_confounded_diagnostic: float | None = None
    adaptive_z_threshold: float | None = None
    adaptive_threshold_source: str | None = None
    adaptive_far: float | None = None
    n_false_alarms: int | None = None
    adaptive_z_resid_threshold: float | None = None
    adaptive_far_size_residualized: float | None = None
    n_false_alarms_size_residualized: int | None = None
    adaptive_annular_threshold: float | None = None
    adaptive_far_annular: float | None = None
    n_false_alarms_annular: int | None = None
    size_ols_slope_log_nsurf: float | None = None
    size_ols_r_squared: float | None = None
    z_spatial_size_ols_slope_log_nsurf: float | None = None
    z_spatial_size_ols_r_squared: float | None = None
    z_spatial_neg_only_ols_slope_log_nsurf: float | None = None
    pseudo_seed_diagnostic: dict[str, Any] | None = None
    wall_sec: float | None = None

    @field_validator(
        "n_positive_total",
        "n_positive_failed",
        "n_positive_no_pocket",
        "n_positive_saturated_ties",
        "n_negative_total",
        "n_negative_failed",
        "n_negative_no_pocket",
        "n_negative_saturated_ties",
        "n_spatial_permutations",
        "n_false_alarms",
        "n_false_alarms_size_residualized",
        "n_false_alarms_annular",
        mode="before",
    )
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledSpecificitySolverRow.{info.field_name}")

    @field_validator(
        "z_spatial_sep_auroc",
        "size_residualized_sep_auroc",
        "h_star_annular_sep_auroc",
        "h_star_annular_size_residualized_sep_auroc",
        "z_spatial_annular_sep_auroc",
        "z_spatial_annular_size_residualized_sep_auroc",
        "raw_top1_size_residualized_sep_auroc",
        "raw_top1_sep_auroc_confounded_diagnostic",
        "adaptive_z_threshold",
        "adaptive_far",
        "adaptive_z_resid_threshold",
        "adaptive_far_size_residualized",
        "adaptive_annular_threshold",
        "adaptive_far_annular",
        "size_ols_slope_log_nsurf",
        "size_ols_r_squared",
        "z_spatial_size_ols_slope_log_nsurf",
        "z_spatial_size_ols_r_squared",
        "z_spatial_neg_only_ols_slope_log_nsurf",
        "wall_sec",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"DistilledSpecificitySolverRow.{info.field_name}")

    @field_validator(
        "z_spatial_sep_auroc",
        "size_residualized_sep_auroc",
        "h_star_annular_sep_auroc",
        "h_star_annular_size_residualized_sep_auroc",
        "z_spatial_annular_sep_auroc",
        "z_spatial_annular_size_residualized_sep_auroc",
        "raw_top1_size_residualized_sep_auroc",
        "raw_top1_sep_auroc_confounded_diagnostic",
        "adaptive_z_threshold",
        "adaptive_far",
        "adaptive_z_resid_threshold",
        "adaptive_far_size_residualized",
        "adaptive_annular_threshold",
        "adaptive_far_annular",
        "size_ols_slope_log_nsurf",
        "size_ols_r_squared",
        "z_spatial_size_ols_slope_log_nsurf",
        "z_spatial_size_ols_r_squared",
        "z_spatial_neg_only_ols_slope_log_nsurf",
        "wall_sec",
        mode="after",
    )
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"DistilledSpecificitySolverRow.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledSpecificitySolverRow:
        if not self.solver_name.strip():
            raise ValueError("DistilledSpecificitySolverRow.solver_name must be non-empty.")
        for fname in (
            "n_positive_total",
            "n_positive_failed",
            "n_positive_no_pocket",
            "n_positive_saturated_ties",
            "n_negative_total",
            "n_negative_failed",
            "n_negative_no_pocket",
            "n_negative_saturated_ties",
            "n_spatial_permutations",
            "n_false_alarms",
            "n_false_alarms_size_residualized",
            "n_false_alarms_annular",
        ):
            val = getattr(self, fname)
            if val is not None and int(val) < 0:
                raise ValueError(f"DistilledSpecificitySolverRow.{fname} must be >= 0, got {val!r}.")
        for fname in (
            "z_spatial_sep_auroc",
            "size_residualized_sep_auroc",
            "h_star_annular_sep_auroc",
            "h_star_annular_size_residualized_sep_auroc",
            "z_spatial_annular_sep_auroc",
            "z_spatial_annular_size_residualized_sep_auroc",
            "raw_top1_size_residualized_sep_auroc",
            "raw_top1_sep_auroc_confounded_diagnostic",
            "adaptive_far",
            "adaptive_far_size_residualized",
            "adaptive_far_annular",
            "size_ols_r_squared",
            "z_spatial_size_ols_r_squared",
        ):
            val_f = getattr(self, fname)
            if val_f is not None and (float(val_f) < 0.0 or float(val_f) > 1.0):
                raise ValueError(f"DistilledSpecificitySolverRow.{fname} must be in [0.0, 1.0], got {val_f!r}.")
        if self.wall_sec is not None and float(self.wall_sec) < 0.0:
            raise ValueError(f"DistilledSpecificitySolverRow.wall_sec must be >= 0.0, got {self.wall_sec!r}.")
        return self


class DistilledSpecificityPanelReport(_DistilledDocumentHeader):
    """Dedicated v4.0.0 panel ledger for ``*_aux_rigid_specificity.json`` calibration."""

    dataset_tier: BenchmarkTier = "aux_rigid_negatives"
    positive_tier: BenchmarkTier = "tier1_dev"
    positive_manifest_sha256: str
    taxonomy_group: TaxonomyGroup
    n_positive_targets: int
    n_negative_targets: int
    n_spatial_permutations: int = 50
    n_solvers: int
    solvers: list[DistilledSpecificitySolverRow] = Field(default_factory=list)
    ablation_solvers: list[DistilledSpecificitySolverRow] | None = None

    @field_validator(
        "n_positive_targets",
        "n_negative_targets",
        "n_spatial_permutations",
        "n_solvers",
        mode="before",
    )
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledSpecificityPanelReport.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledSpecificityPanelReport:
        if not self.positive_manifest_sha256 or not self.positive_manifest_sha256.strip():
            raise ValueError("DistilledSpecificityPanelReport.positive_manifest_sha256 must be non-empty.")
        for fname in ("n_positive_targets", "n_negative_targets", "n_solvers"):
            val = int(getattr(self, fname))
            if val < 0:
                raise ValueError(f"DistilledSpecificityPanelReport.{fname} must be >= 0, got {val!r}.")
        if self.n_spatial_permutations < 2:
            raise ValueError(
                "DistilledSpecificityPanelReport.n_spatial_permutations must be >= 2, "
                f"got {self.n_spatial_permutations!r}."
            )
        if self.n_solvers != len(self.solvers):
            raise ValueError(
                f"DistilledSpecificityPanelReport.n_solvers ({self.n_solvers}) must match "
                f"len(solvers) ({len(self.solvers)})."
            )
        return self


class DistilledChampionPair(_StrictJsonModel):
    """Single cross-paradigm head-to-head champion comparison row."""

    pair_id: str
    baseline_paradigm: str
    baseline_solver: str
    candidate_paradigm: str
    candidate_solver: str
    comparison: DistilledComparisonEntry

    @model_validator(mode="after")
    def _validate_non_empty_names(self) -> DistilledChampionPair:
        for fname in (
            "pair_id",
            "baseline_paradigm",
            "baseline_solver",
            "candidate_paradigm",
            "candidate_solver",
        ):
            if not str(getattr(self, fname)).strip():
                raise ValueError(f"DistilledChampionPair.{fname} must be non-empty.")
        if self.baseline_paradigm == self.candidate_paradigm:
            raise ValueError("DistilledChampionPair requires distinct baseline_paradigm and candidate_paradigm.")
        return self


class DistilledCrossParadigmChampions(_DistilledDocumentHeader):
    """Schema v4.0.0 cross-paradigm champions ledger with explicit ``n_targets``."""

    n_targets: int
    champions: dict[str, str]
    track_c_champions: dict[str, str] | None = None
    family_size_m: int
    global_holm_family_size: int | None = None
    pairs: list[DistilledChampionPair] = Field(default_factory=list)

    @field_validator("n_targets", "family_size_m", "global_holm_family_size", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"DistilledCrossParadigmChampions.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> DistilledCrossParadigmChampions:
        if self.n_targets < 1:
            raise ValueError(f"DistilledCrossParadigmChampions.n_targets must be >= 1, got {self.n_targets!r}.")
        if not self.champions:
            raise ValueError("DistilledCrossParadigmChampions.champions must be non-empty.")
        if self.family_size_m < 0:
            raise ValueError(f"DistilledCrossParadigmChampions.family_size_m must be >= 0, got {self.family_size_m!r}.")
        if self.global_holm_family_size is not None and self.global_holm_family_size < 1:
            raise ValueError(
                "DistilledCrossParadigmChampions.global_holm_family_size must be >= 1, "
                f"got {self.global_holm_family_size!r}."
            )
        return self


def distill_control2a_records(records: Sequence[TargetEvalRecord]) -> DistilledControl2ASummary:
    """Distill Control 2A statistics strictly separating patch-level primary p/z from residue-level z."""
    p_primary_vals: list[float] = []
    p_res_vals: list[float] = []
    patch_z_vals: list[float] = []
    res_z_vals: list[float] = []
    strategy = "single_patch_symmetry_preserving"

    for rec in records:
        if rec.status != "ok" or not isinstance(rec.control2a, dict):
            continue
        c2a = rec.control2a
        if isinstance(c2a.get("patch_null_strategy"), str):
            strategy = str(c2a["patch_null_strategy"])
        p_prim_raw = c2a.get("p_primary")
        if p_prim_raw is None:
            p_prim_raw = c2a.get("p_empirical_contiguous_patch")
        p_prim_val = _finite_nonbool_float(p_prim_raw)
        if p_prim_val is not None:
            p_primary_vals.append(p_prim_val)
        p_res_val = _finite_nonbool_float(c2a.get("p_empirical"))
        if p_res_val is not None:
            p_res_vals.append(p_res_val)
        pz_val = _finite_nonbool_float(c2a.get("patch_z_score"))
        if pz_val is not None:
            patch_z_vals.append(pz_val)
        rz_val = _finite_nonbool_float(c2a.get("z_score"))
        if rz_val is not None:
            res_z_vals.append(rz_val)

    return DistilledControl2ASummary(
        n_evaluated=len(p_primary_vals),
        n_p_lt_005=sum(1 for p in p_primary_vals if p < 0.05),
        n_p_residue_lt_005=sum(1 for p in p_res_vals if p < 0.05),
        mean_patch_z_score=_round_opt(np.mean(patch_z_vals)) if patch_z_vals else None,
        median_patch_z_score=_round_opt(np.median(patch_z_vals)) if patch_z_vals else None,
        mean_residue_z_score=_round_opt(np.mean(res_z_vals)) if res_z_vals else None,
        median_p_primary=_round_opt(np.median(p_primary_vals)) if p_primary_vals else None,
        patch_null_strategy=strategy,
    )


def _distill_metric_block(raw: dict[str, Any] | None) -> DistilledMetricBlock:
    d = raw if isinstance(raw, dict) else {}
    return DistilledMetricBlock(
        n=_nonbool_int(d.get("n"), 0),
        n_ok=_nonbool_int(d.get("n_ok"), 0),
        n_failed=_nonbool_int(d.get("n_failed"), 0),
        completion_rate=_round_finite(d.get("completion_rate"), 6, 0.0),
        mean_pr_auc=_round_opt(d.get("mean_pr_auc")),
        median_pr_auc=_round_opt(d.get("median_pr_auc")),
        mean_auroc=_round_opt(d.get("mean_auroc")),
        mean_ef_5pct=_round_opt(d.get("mean_ef_5pct")),
        mean_ef_10pct=_round_opt(d.get("mean_ef_10pct")),
        mean_max_ji_top5=_round_opt(d.get("mean_max_ji_top5")),
        top1_hit_rate=_round_opt(d.get("top1_hit_rate")),
        top3_hit_rate=_round_opt(d.get("top3_hit_rate")),
        top5_hit_rate=_round_opt(d.get("top5_hit_rate")),
        top5_any_overlap_rate=_round_opt(d.get("top5_any_overlap_rate")),
        mean_oracle_ceiling_max_ji=_round_opt(d.get("mean_oracle_ceiling_max_ji")),
        mean_symmetry_collapsed_max_ji_top5=_round_opt(d.get("mean_symmetry_collapsed_max_ji_top5")),
        symmetry_collapsed_top5_hit_rate=_round_opt(d.get("symmetry_collapsed_top5_hit_rate")),
        mean_native_pocket_max_ji_top5=_round_opt(d.get("mean_native_pocket_max_ji_top5")),
        native_pocket_top5_hit_rate=_round_opt(d.get("native_pocket_top5_hit_rate")),
        dca_hit_4a_rate=_round_opt(d.get("dca_hit_4a_rate")),
        dcc_hit_10a_rate=_round_opt(d.get("dcc_hit_10a_rate")),
        median_runtime_sec=_round_finite(d.get("median_runtime_sec"), 4, 0.0),
        mean_runtime_sec=_round_finite(d.get("mean_runtime_sec"), 4, 0.0),
    )


def distill_solver_summary(
    report: EvaluationRunReport,
    *,
    zero_leakage_summary: dict[str, Any] | None = None,
    r1_to_r2_summary: dict[str, Any] | None = None,
    r1_to_r3_summary: dict[str, Any] | None = None,
    specificity_summary: dict[str, Any] | None = None,
) -> DistilledSolverSummary:
    """Convert an ``EvaluationRunReport`` into a schema-validated ``DistilledSolverSummary``."""
    meta = report.solver_metadata
    inv = report.invariance_check or {}
    overall_blk = _distill_metric_block(report.aggregate_summary.get("overall"))
    total_rt = _round_finite(sum(float(r.runtime_sec) for r in report.records), 4, 0.0)
    return DistilledSolverSummary(
        solver_name=meta.solver_name,
        taxonomy_group=meta.taxonomy_group,
        hybrid_subtype=meta.hybrid_subtype,
        track=meta.track,
        family=meta.family,
        uses_external_ml=meta.uses_external_ml,
        uses_custom_graph=meta.uses_custom_graph,
        consumes_canonical_graph=bool(meta.consumes_canonical_graph),
        uses_orthosteric_seed=meta.uses_orthosteric_seed,
        r3_policy=meta.r3_policy,
        quantum_execution_mode=meta.quantum_execution_mode,
        coarsening_regime=meta.coarsening_regime,
        coarsening_k_blocks=meta.coarsening_k_blocks,
        hardware_tier=meta.hardware_tier,
        uses_se3_canonicalization=meta.uses_se3_canonicalization,
        raw_native_se3_drift=_round_opt(meta.raw_native_se3_drift, digits=8),
        training_source=meta.training_source,
        n_evaluated=report.n_evaluated,
        n_failed=report.n_failed,
        invariance_passed=inv.get("passed") if inv else None,
        invariance_mode=inv.get("invariance_mode") if inv else None,
        invariance_max_drift=_round_opt(inv.get("max_abs_score_drift"), digits=10),
        invariance_max_cmat_drift=_round_opt(inv.get("max_abs_cmat_drift"), digits=10),
        runtime_total_s=total_rt,
        mean_pr_auc=overall_blk.mean_pr_auc,
        overall=overall_blk,
        preformed=_distill_metric_block(report.aggregate_summary.get("preformed")),
        cryptic=_distill_metric_block(report.aggregate_summary.get("cryptic")),
        control2a=distill_control2a_records(report.records),
        zero_leakage_summary=zero_leakage_summary,
        r1_to_r2_summary=r1_to_r2_summary,
        r1_to_r3_summary=r1_to_r3_summary,
        specificity_summary=specificity_summary,
    )


def distill_comparison_entry(comp: PairwiseComparisonResult) -> DistilledComparisonEntry:
    """Convert a ``PairwiseComparisonResult`` into a schema-validated ``DistilledComparisonEntry``."""
    nsg = comp.neutral_superiority_gate or {}
    pr_g = nsg.get("pr_auc_gate") or {}
    au_g = nsg.get("auroc_gate") or {}
    prev = nsg.get("prevalence_neutrality") or nsg.get("prevalence_ols") or {}
    return DistilledComparisonEntry(
        baseline_name=comp.baseline_name,
        candidate_name=comp.candidate_name,
        parity_status=comp.parity_status,
        parity_comparable=comp.parity_comparable,
        n_paired_targets=comp.n_paired_targets,
        n_family_tests=comp.n_family_tests,
        global_holm_family_size=comp.global_holm_family_size,
        holm_mathematically_infeasible=comp.holm_mathematically_infeasible,
        global_holm_mathematically_infeasible=comp.global_holm_mathematically_infeasible,
        underpowered_subset_warning=comp.underpowered_subset_warning,
        mean_pr_auc_baseline=round(float(comp.mean_pr_auc_baseline), 6),
        mean_pr_auc_candidate=round(float(comp.mean_pr_auc_candidate), 6),
        delta_pr_auc=round(float(comp.delta_pr_auc), 6),
        mean_auroc_baseline=round(float(comp.mean_auroc_baseline), 6),
        mean_auroc_candidate=round(float(comp.mean_auroc_candidate), 6),
        delta_auroc=round(float(comp.delta_auroc), 6),
        mean_max_ji_top5_baseline=round(float(comp.mean_max_ji_top5_baseline), 6),
        mean_max_ji_top5_candidate=round(float(comp.mean_max_ji_top5_candidate), 6),
        delta_max_ji_top5=round(float(comp.delta_max_ji_top5), 6),
        verdict=comp.verdict,
        pr_auc_gate={
            "passed": pr_g.get("passed"),
            "p_holm": _round_opt(pr_g.get("p_holm")),
            "p_holm_global": _round_opt(comp.global_p_holm_pr_auc),
            "p_one_sided_greater": _round_opt((pr_g.get("wilcoxon") or {}).get("p_one_sided_greater")),
            "p_two_sided": _round_opt((pr_g.get("wilcoxon") or {}).get("p_two_sided")),
            "r_rb": _round_opt(pr_g.get("r_rb")),
            "bca_ci": [
                _round_opt((pr_g.get("bca_ci") or {}).get("ci_low")),
                _round_opt((pr_g.get("bca_ci") or {}).get("ci_high")),
            ],
            "ipw_mean_diff": _round_opt(pr_g.get("ipw_mean_diff")),
        },
        auroc_gate={
            "passed": au_g.get("passed"),
            "p_holm": _round_opt(au_g.get("p_holm")),
            "p_holm_global": _round_opt(comp.global_p_holm_auroc),
            "p_one_sided_greater": _round_opt((au_g.get("wilcoxon") or {}).get("p_one_sided_greater")),
            "p_two_sided": _round_opt((au_g.get("wilcoxon") or {}).get("p_two_sided")),
            "r_rb": _round_opt(au_g.get("r_rb")),
            "bca_ci": [
                _round_opt((au_g.get("bca_ci") or {}).get("ci_low")),
                _round_opt((au_g.get("bca_ci") or {}).get("ci_high")),
            ],
            "ipw_mean_diff": _round_opt(au_g.get("ipw_mean_diff")),
        },
        prevalence_neutral_pass=prev.get("prevalence_neutral_pass"),
        tost_rope_equivalence=comp.tost_rope_equivalence,
        bayesian_signed_rank=comp.bayesian_signed_rank,
    )


def distill_comparison_report(report: ComparisonReport) -> DistilledComparisonReport:
    """Convert a ``ComparisonReport`` into a schema-validated ``DistilledComparisonReport``."""
    base_solver = (report.baseline_solver or "").strip()
    if not base_solver and report.comparisons:
        base_solver = (report.comparisons[0].baseline_name or "").strip()
    if not base_solver and report.leaderboard:
        base_solver = str(report.leaderboard[0].get("solver_name", "")).strip()
    comparable_family_sizes = [int(c.n_family_tests) for c in report.comparisons if c.parity_comparable]
    if comparable_family_sizes:
        n_family_tests = max(comparable_family_sizes)
    elif report.comparisons:
        n_family_tests = max(int(c.n_family_tests) for c in report.comparisons)
    else:
        n_family_tests = 0
    return DistilledComparisonReport(
        baseline_solver=base_solver,
        n_family_tests=n_family_tests,
        unverified_invariance_warning=report.unverified_invariance_warning,
        offline_nulls_asymmetry_warning=report.offline_nulls_asymmetry_warning,
        rank1_stability=report.rank1_stability,
        comparisons=[distill_comparison_entry(c) for c in report.comparisons],
    )
