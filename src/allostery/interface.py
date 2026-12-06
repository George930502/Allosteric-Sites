"""Stage 0+ canonical solver interface re-export for allosteric site discovery algorithms.

Every Stage 1+ solver (classical physics, quantum propagator, coarse-grained,
hardware NISQ, or hybrid prior) MUST implement ``AllostericSolver`` and return
a validated ``SolverOutput`` so it can be evaluated blindly through ``evalpipe``.

Canonical definitions live in ``evalpipe.contract`` to preserve strict one-way
import isolation (``allostery -> evalpipe``).
"""

from __future__ import annotations

from evalpipe.contract import (
    AllostericSolver,
    EvalTaskInput,
    SolverMetadata,
    SolverOutput,
)

__all__ = [
    "AllostericSolver",
    "EvalTaskInput",
    "SolverMetadata",
    "SolverOutput",
]
