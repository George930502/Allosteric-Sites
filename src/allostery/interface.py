"""Canonical solver interface re-export for allosteric site discovery algorithms.

Every solver across ``allostery`` (all 5 MECE paradigms: ``classical``,
``traditional_ml``, ``deep_learning``, ``quantum``, and ``hybrid`` plus
``sanity_control``) MUST implement ``AllostericSolver`` and return a validated
``SolverOutput`` so it can be evaluated blindly through ``evalpipe 0.6.0``
(Protocol v3.5).

Canonical definitions live in ``evalpipe.contract`` to preserve strict one-way
import isolation (``allostery -> evalpipe``).
"""

from __future__ import annotations

from evalpipe.contract import (
    AllostericSolver,
    CoarseningRegime,
    EvalTaskInput,
    HardwareTier,
    HybridSubtype,
    InvarianceMode,
    LivenessMode,
    PreMeasurementArtifact,
    QuantumExecutionMode,
    QuantumPreMeasurementAuditable,
    R3Policy,
    SolverMetadata,
    SolverOutput,
    TaxonomyGroup,
)

__all__ = [
    "AllostericSolver",
    "CoarseningRegime",
    "EvalTaskInput",
    "HardwareTier",
    "HybridSubtype",
    "InvarianceMode",
    "LivenessMode",
    "PreMeasurementArtifact",
    "QuantumExecutionMode",
    "QuantumPreMeasurementAuditable",
    "R3Policy",
    "SolverMetadata",
    "SolverOutput",
    "TaxonomyGroup",
]
