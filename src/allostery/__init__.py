"""Allosteric site discovery solver package organized by biophysical and learned paradigms.

Active baseline domains:
- ``allostery.classical``: Pure Classical Physics baselines (28 solvers across 5 modules).
- ``allostery.ml``: Pure Traditional ML baselines (3 solvers in ``pocket_descriptors``).
- ``allostery.dl``: Pure Deep Learning baselines (12 solvers across 3 modules).
- ``allostery.hybrid``: Quarantined Cross-Paradigm Reference & future hybrid solvers.

Stage 2+ research domains:
- ``allostery.quantum``, ``allostery.coarsening``, ``allostery.hardware``, ``allostery.interpret``.
"""

from __future__ import annotations

from allostery.interface import (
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
