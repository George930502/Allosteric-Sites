"""Canonical solver interface re-export for allosteric site discovery algorithms.

Every solver across ``allostery`` (classical physics, traditional ML, deep learning,
cross-paradigm/hybrid, quantum propagator, coarse-grained, or hardware NISQ) MUST
implement ``AllostericSolver`` and return a validated ``SolverOutput`` so it can be
evaluated blindly through ``evalpipe``.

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
