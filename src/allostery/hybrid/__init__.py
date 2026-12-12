"""Cross-Paradigm Reference & Future Hybrid Physics-Learned Solvers.

Exports 4 quarantined cross-paradigm reference solvers in ``cross_paradigm``
(3 active reference baselines + 1 deprecated post-mortem baseline) that combine
classical physics or pocket geometry with supervised ML or DL encoders:
- ``AlloPredSolver`` (``allopred``): FPocket + ProDy ANM perturbation + SVM-light.
- ``DeepAlloSolver`` (``deepallo``): FPocket descriptors + ProtBert-BFD + AutoGluon.
- ``IFSiteSolver`` (``ifsite``): ESM-IF1 structural embeddings + 40-model LightGBM ensemble.
- ``COVIBPaperFaithfulSolver`` (``covib_allatom_zigzag_fpocket``): Quarantined post-mortem
  OpenMM Lanczos/ZIG-ZAG + FPocket PLS Pocket Score pipeline.
"""

from __future__ import annotations

from allostery.hybrid.cross_paradigm import (
    AlloPredSolver,
    COVIBOpenSolver,
    COVIBPaperFaithfulSolver,
    DeepAlloSolver,
    IFSiteSolver,
)
from evalpipe.contract import AllostericSolver

CROSS_PARADIGM_ACTIVE_SOLVERS: tuple[str, ...] = (
    "allopred",
    "deepallo",
    "ifsite",
)

CROSS_PARADIGM_POSTMORTEM_SOLVERS: tuple[str, ...] = (
    "covib_allatom_zigzag_fpocket",
)

ALL_HYBRID_SOLVERS: tuple[str, ...] = (
    *CROSS_PARADIGM_ACTIVE_SOLVERS,
    *CROSS_PARADIGM_POSTMORTEM_SOLVERS,
)

HYBRID_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = {
    "allopred": AlloPredSolver,
    "deepallo": DeepAlloSolver,
    "ifsite": IFSiteSolver,
    "covib_allatom_zigzag_fpocket": COVIBPaperFaithfulSolver,
}

__all__ = [
    "ALL_HYBRID_SOLVERS",
    "CROSS_PARADIGM_ACTIVE_SOLVERS",
    "CROSS_PARADIGM_POSTMORTEM_SOLVERS",
    "HYBRID_SOLVER_REGISTRY",
    "AlloPredSolver",
    "COVIBOpenSolver",
    "COVIBPaperFaithfulSolver",
    "DeepAlloSolver",
    "IFSiteSolver",
]
