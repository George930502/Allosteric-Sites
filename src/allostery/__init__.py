"""Allosteric site discovery solver package organized across all 5 MECE paradigms.

Active baseline domains (``v0.8.0`` / ``evalpipe 0.6.0`` / Protocol ``v3.5`` / ``v1.3``):
- ``allostery.classical``: Pure Classical Physics baselines across 4 semantic modules
  (with PAVA-detrended ablation companions quarantined in ``ablation_registry``).
- ``allostery.ml``: Pure Traditional ML baselines in ``pocket_descriptors``.
- ``allostery.dl``: Pure Deep Learning baselines across ``geometric_gnn``,
  ``foundation_models``, and ``voxel_cnn``.
- ``allostery.hybrid``: Formal Hybrid paradigm across ``classical_hybrid`` and
  ``learned_hybrid``.
- ``allostery.quantum``: Pure Quantum paradigm solvers.
- ``allostery.registry``: Single-source lazy 5-Paradigm registry, ``ablation_registry``,
  and public provenance catalog accessors.
"""

from __future__ import annotations

from typing import Any

from allostery.interface import (
    AllostericSolver,
    EvalTaskInput,
    PreMeasurementArtifact,
    QuantumPreMeasurementAuditable,
    SolverMetadata,
    SolverOutput,
)
from allostery.registry import (
    ABLATION_COMPANION_PAIRS,
    ablation_registry,
    get_solver,
    get_solver_class_by_classname,
    get_solver_registry,
    get_solver_spec,
    get_solvers,
    get_tier1_leakage_clean_targets,
    get_tier1_strict_l0_clean_targets,
    get_verified_checkpoint_sha256,
    is_ablation_solver,
    list_solvers,
    register_solver,
    resolve_solver,
    total_active_solvers,
)

__version__: str = "0.8.0"

__all__ = [
    "ABLATION_COMPANION_PAIRS",
    "AllostericSolver",
    "EvalTaskInput",
    "PreMeasurementArtifact",
    "QuantumPreMeasurementAuditable",
    "SolverMetadata",
    "SolverOutput",
    "__version__",
    "ablation_registry",
    "get_solver",
    "get_solver_class_by_classname",
    "get_solver_registry",
    "get_solver_spec",
    "get_solvers",
    "get_tier1_leakage_clean_targets",
    "get_tier1_strict_l0_clean_targets",
    "get_verified_checkpoint_sha256",
    "is_ablation_solver",
    "list_solvers",
    "register_solver",
    "resolve_solver",
    "total_active_solvers",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve any registered solver class without triggering eager domain imports."""
    try:
        return get_solver_class_by_classname(name)
    except KeyError as exc:
        raise AttributeError(f"module 'allostery' has no attribute {name!r}") from exc
