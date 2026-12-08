"""Machine-learning and deep-learning allosteric site baseline solvers (Track B-ML).

Exports all 11 ML/DL baseline solvers (8 core + 3 secondary) organized into
3 semantic modules:
- ``pocket_ml``: FPocket Druggability Score, P2Rank, and AlloPred.
- ``geometric_dl``: PocketMiner (GVP-GNN), PeSTo, GrASP, and VN-EGNN.
- ``plm_foundation``: BindEmbed21, DeepAllo, CryptoBench, and IFSite.
"""

from __future__ import annotations

from allostery.ml.geometric_dl import (
    GrASPSolver,
    PeSToSolver,
    PocketMinerSolver,
    VNEGNNSolver,
)
from allostery.ml.plm_foundation import (
    BindEmbed21Solver,
    CryptoBenchSolver,
    DeepAlloSolver,
    IFSiteSolver,
)
from allostery.ml.pocket_ml import (
    AlloPredSolver,
    FPocketDrugScoreSolver,
    P2RankSolver,
)
from evalpipe.contract import AllostericSolver

ML_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = {
    # Pocket ML (M1)
    "fpocket_drug_score": FPocketDrugScoreSolver,
    "p2rank": P2RankSolver,
    "allopred": AlloPredSolver,
    # Geometric DL (M2)
    "pocketminer": PocketMinerSolver,
    "pesto": PeSToSolver,
    "grasp": GrASPSolver,
    "vn_egnn": VNEGNNSolver,
    # pLM & Foundation Models (M3 / M4)
    "bindembed21": BindEmbed21Solver,
    "deepallo": DeepAlloSolver,
    "cryptobench": CryptoBenchSolver,
    "ifsite": IFSiteSolver,
}

ML_CORE_SOLVERS: tuple[str, ...] = (
    "fpocket_drug_score",
    "p2rank",
    "pocketminer",
    "pesto",
    "grasp",
    "vn_egnn",
    "bindembed21",
    "cryptobench",
)

ML_SECONDARY_SOLVERS: tuple[str, ...] = (
    "allopred",
    "deepallo",
    "ifsite",
)

__all__ = [
    "ML_CORE_SOLVERS",
    "ML_SECONDARY_SOLVERS",
    "ML_SOLVER_REGISTRY",
    "AlloPredSolver",
    "BindEmbed21Solver",
    "CryptoBenchSolver",
    "DeepAlloSolver",
    "FPocketDrugScoreSolver",
    "GrASPSolver",
    "IFSiteSolver",
    "P2RankSolver",
    "PeSToSolver",
    "PocketMinerSolver",
    "VNEGNNSolver",
]
