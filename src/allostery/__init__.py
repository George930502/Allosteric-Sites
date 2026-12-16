"""Allosteric site discovery solver package organized by biophysical and learned paradigms.

Active published-formula baseline domains (50 total incl. 2 evalpipe sanity controls):
- ``allostery.classical``: Pure Classical Physics baselines (25 active solvers across 4 modules).
- ``allostery.ml``: Pure Traditional ML baselines (3 active solvers in ``pocket_descriptors``).
- ``allostery.dl``: Pure Deep Learning baselines (13 active solvers across 3 modules).
- ``allostery.hybrid``: Formal Hybrid paradigm (7 active solvers across ``H-CC``/``H-CM``/``H-CD``/``H-MD``).
- ``allostery.registry``: Unified lazy registry covering all 50 active baselines plus a
  Stage-2 registration slot for ``quantum_propagator`` solvers.
"""

from __future__ import annotations

from typing import Any

from allostery.interface import (
    AllostericSolver,
    EvalTaskInput,
    SolverMetadata,
    SolverOutput,
)
from allostery.registry import (
    EXPECTED_ACTIVE_COUNT,
    get_solver,
    get_solver_class,
    get_solver_class_by_classname,
    get_solvers,
    list_solver_names,
    register_solver,
    total_active_solvers,
)

__all__ = [
    "EXPECTED_ACTIVE_COUNT",
    "AllostericSolver",
    "EvalTaskInput",
    "SolverMetadata",
    "SolverOutput",
    "get_solver",
    "get_solver_class",
    "get_solvers",
    "list_solver_names",
    "register_solver",
    "total_active_solvers",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve any registered solver class without triggering eager domain imports."""
    try:
        return get_solver_class_by_classname(name)
    except KeyError as exc:
        raise AttributeError(f"module 'allostery' has no attribute {name!r}") from exc
