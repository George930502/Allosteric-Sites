"""Pure Deep Learning allosteric & binding-site solvers.

Exports 13 pure Deep Learning baselines organized into 3 semantic architecture modules:
- ``geometric_gnn``: PocketMiner (GVP-GNN), PeSTo (Geometric Transformer), GrASP (GATv2),
  VN-EGNN (Virtual-Node Equivariant GNN), and UniSite-3D (Set-Prediction GNN).
- ``plm_foundation``: BindEmbed21 (ProtT5-XL CNN), CryptoBench (ESM2-3B), UniSite-1D
  (ESM2-650M DETR), Seq2Pocket (GBS), Seq2Pocket-CBS (ESM2-650M + 15 A CA smoother),
  and AF2BIND (zero-MSA AF2 20-bait pair representation + 10-fold hk.Linear(1) probe).
- ``voxel_cnn``: Kalasanty (3D U-Net) and PUResNet v1 (3D ResNet-U-Net).
"""

from __future__ import annotations

from allostery.dl.geometric_gnn import (
    GrASPSolver,
    PeSToSolver,
    PocketMinerSolver,
    UniSite3DSolver,
    VNEGNNSolver,
)
from allostery.dl.plm_foundation import (
    AF2BindSolver,
    BindEmbed21Solver,
    CryptoBenchSolver,
    Seq2PocketCBSSolver,
    Seq2PocketSolver,
    UniSite1DSolver,
)
from allostery.dl.voxel_cnn import (
    KalasantySolver,
    PUResNetSolver,
)
from allostery.interface import AllostericSolver

DEEP_LEARNING_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = {
    "pocketminer": PocketMinerSolver,
    "pesto": PeSToSolver,
    "grasp": GrASPSolver,
    "vn_egnn": VNEGNNSolver,
    "unisite_3d": UniSite3DSolver,
    "bindembed21": BindEmbed21Solver,
    "cryptobench": CryptoBenchSolver,
    "unisite_1d": UniSite1DSolver,
    "seq2pocket": Seq2PocketSolver,
    "seq2pocket_cbs": Seq2PocketCBSSolver,
    "af2bind": AF2BindSolver,
    "kalasanty": KalasantySolver,
    "puresnet_v1": PUResNetSolver,
}

DEEP_LEARNING_SOLVERS: tuple[str, ...] = (
    "pocketminer",
    "pesto",
    "grasp",
    "vn_egnn",
    "unisite_3d",
    "bindembed21",
    "cryptobench",
    "unisite_1d",
    "seq2pocket",
    "seq2pocket_cbs",
    "af2bind",
    "kalasanty",
    "puresnet_v1",
)

__all__ = [
    "DEEP_LEARNING_SOLVERS",
    "DEEP_LEARNING_SOLVER_REGISTRY",
    "AF2BindSolver",
    "BindEmbed21Solver",
    "CryptoBenchSolver",
    "GrASPSolver",
    "KalasantySolver",
    "PUResNetSolver",
    "PeSToSolver",
    "PocketMinerSolver",
    "Seq2PocketCBSSolver",
    "Seq2PocketSolver",
    "UniSite1DSolver",
    "UniSite3DSolver",
    "VNEGNNSolver",
]
