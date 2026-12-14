"""Hybrid Allosteric & Binding-Site Solvers (Formal 4th Paradigm under Policy D2).

Exports 8 active verified Hybrid solvers across all four D2 subtypes (``H-CC``,
``H-CM``, ``H-CD``, ``H-MD``):

- ``H-CC`` (Classical + Classical, zero ML):
  - ``ESSAFPocketSolver`` (``essa_fpocket``): ProDy 2.4.1 ``ESSA.scanPockets`` + ``rankPockets``.
  - ``APOPSolver`` (``apop``): Official ``Ambuj-UF/APOP`` verbatim wrapper (``M1-D3``).
  - ``Bio3DNMACNASolver`` (``bio3d_nma_cna``): Bio3D C-alpha NMA/DCCM + Girvan-Newman CNA (``M1-D5``).
- ``H-CM`` (Classical + Traditional ML):
  - ``AlloPredSolver`` (``allopred``): FPocket + ProDy ANM perturbation + SVM-light.
- ``H-CD`` (Classical + Deep Learning):
  - ``DeepPocketSolver`` (``deeppocket``): FPocket + 3D CNN ranker + 3D U-Net segmenter.
- ``H-MD`` (Traditional ML + Deep Learning, incl. 3-way Classical + ML + DL):
  - ``MEFAlloSiteSolver`` (``mef_allosite``): FPocket + sequence descriptors + 12 AutoGluon 0.6.2 models.
  - ``DeepAlloSolver`` (``deepallo``): FPocket + MTL-ProtBERT-BFD + AutoGluon 1.1.1.
  - ``IFSiteSolver`` (``ifsite``): ESM-IF1 + 40-model LightGBM ensemble.
"""

from __future__ import annotations

from allostery.classical.elastic_networks import Bio3DNMACNASolver
from allostery.hybrid.classical_hybrid import (
    APOPSolver,
    ESSAFPocketSolver,
)
from allostery.hybrid.learned_hybrid import (
    AlloPredSolver,
    DeepAlloSolver,
    DeepPocketSolver,
    IFSiteSolver,
    MEFAlloSiteSolver,
)
from evalpipe.contract import AllostericSolver

HYBRID_HCC_SOLVERS: tuple[str, ...] = (
    "essa_fpocket",
    "apop",
    "bio3d_nma_cna",
)

HYBRID_HCM_SOLVERS: tuple[str, ...] = ("allopred",)

HYBRID_HCD_SOLVERS: tuple[str, ...] = ("deeppocket",)

HYBRID_HMD_SOLVERS: tuple[str, ...] = (
    "mef_allosite",
    "deepallo",
    "ifsite",
)

HYBRID_ACTIVE_SOLVERS: tuple[str, ...] = (
    *HYBRID_HCC_SOLVERS,
    *HYBRID_HCM_SOLVERS,
    *HYBRID_HCD_SOLVERS,
    *HYBRID_HMD_SOLVERS,
)

ALL_HYBRID_SOLVERS: tuple[str, ...] = HYBRID_ACTIVE_SOLVERS

HYBRID_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = {
    "essa_fpocket": ESSAFPocketSolver,
    "apop": APOPSolver,
    "bio3d_nma_cna": Bio3DNMACNASolver,
    "allopred": AlloPredSolver,
    "deeppocket": DeepPocketSolver,
    "mef_allosite": MEFAlloSiteSolver,
    "deepallo": DeepAlloSolver,
    "ifsite": IFSiteSolver,
}

__all__ = [
    "ALL_HYBRID_SOLVERS",
    "HYBRID_ACTIVE_SOLVERS",
    "HYBRID_HCC_SOLVERS",
    "HYBRID_HCD_SOLVERS",
    "HYBRID_HCM_SOLVERS",
    "HYBRID_HMD_SOLVERS",
    "HYBRID_SOLVER_REGISTRY",
    "APOPSolver",
    "AlloPredSolver",
    "Bio3DNMACNASolver",
    "DeepAlloSolver",
    "DeepPocketSolver",
    "ESSAFPocketSolver",
    "IFSiteSolver",
    "MEFAlloSiteSolver",
]
