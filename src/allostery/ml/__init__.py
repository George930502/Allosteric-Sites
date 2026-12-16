"""Pure Traditional Machine Learning allosteric & binding-site solvers.

Exports 3 pure Traditional ML baselines trained on handcrafted geometric and
physicochemical descriptors in ``pocket_descriptors``:
- ``FPocketPocketScoreSolver`` (``fpocket``): supervised PLS regression pocket score.
- ``FPocketDrugScoreSolver`` (``fpocket_drug_score``): logistic/GLM druggability score.
- ``P2RankSolver`` (``p2rank``): Random Forest SAS-point ligandability predictor.
"""

from __future__ import annotations

from allostery.interface import AllostericSolver
from allostery.ml.pocket_descriptors import (
    FPocketDrugScoreSolver,
    FPocketPocketScoreSolver,
    P2RankSolver,
)

TRADITIONAL_ML_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = {
    "fpocket": FPocketPocketScoreSolver,
    "fpocket_drug_score": FPocketDrugScoreSolver,
    "p2rank": P2RankSolver,
}

TRADITIONAL_ML_SOLVERS: tuple[str, ...] = (
    "fpocket",
    "fpocket_drug_score",
    "p2rank",
)

__all__ = [
    "TRADITIONAL_ML_SOLVERS",
    "TRADITIONAL_ML_SOLVER_REGISTRY",
    "FPocketDrugScoreSolver",
    "FPocketPocketScoreSolver",
    "P2RankSolver",
]
