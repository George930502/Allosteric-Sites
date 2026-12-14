"""Allosteric site discovery solver package organized by biophysical and learned paradigms.

Active baseline domains (4-paradigm Policy D2 taxonomy):
- ``allostery.classical``: Pure Classical Physics baselines (26 active solvers across 4 modules).
- ``allostery.ml``: Pure Traditional ML baselines (3 active solvers in ``pocket_descriptors``).
- ``allostery.dl``: Pure Deep Learning baselines (13 active solvers across 3 modules, incl. ``AF2BindSolver``).
- ``allostery.hybrid``: Formal Hybrid paradigm (8 active solvers across ``H-CC``/``H-CM``/``H-CD``/``H-MD``,
  incl. ``ESSAFPocketSolver``, ``APOPSolver``, ``Bio3DNMACNASolver``, ``AlloPredSolver``,
  ``DeepPocketSolver``, ``MEFAlloSiteSolver``, ``DeepAlloSolver``, ``IFSiteSolver``).
"""

from __future__ import annotations

from allostery.dl import AF2BindSolver
from allostery.hybrid import (
    APOPSolver,
    DeepPocketSolver,
    ESSAFPocketSolver,
    MEFAlloSiteSolver,
)
from allostery.interface import (
    AllostericSolver,
    EvalTaskInput,
    SolverMetadata,
    SolverOutput,
)

__all__ = [
    "AF2BindSolver",
    "APOPSolver",
    "AllostericSolver",
    "DeepPocketSolver",
    "ESSAFPocketSolver",
    "EvalTaskInput",
    "MEFAlloSiteSolver",
    "SolverMetadata",
    "SolverOutput",
]
