"""Allosteric site discovery solver package organized by biophysical and learned paradigms.

Active published-formula baseline domains (50 total incl. 2 evalpipe sanity controls):
- ``allostery.classical``: Pure Classical Physics baselines (25 active solvers across 4 modules).
- ``allostery.ml``: Pure Traditional ML baselines (3 active solvers in ``pocket_descriptors``).
- ``allostery.dl``: Pure Deep Learning baselines (13 active solvers across 3 modules, incl. ``AF2BindSolver``).
- ``allostery.hybrid``: Formal Hybrid paradigm (7 active solvers across ``H-CC``/``H-CM``/``H-CD``/``H-MD``,
  incl. ``ESSAFPocketSolver``, ``APOPSolver``, ``AlloPredSolver``,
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
