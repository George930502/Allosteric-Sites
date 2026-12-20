"""Pure Deep Learning allosteric & binding-site solvers.

Derived dynamically from the single-source ``allostery.registry`` across 3 semantic
architecture modules:
- ``geometric_gnn``: 3D geometric / equivariant GNNs and set-prediction detectors.
- ``foundation_models``: Protein language models (pLMs) and structure foundation models.
- ``voxel_cnn``: 3D-CNN voxel segmentation baselines.
"""

from __future__ import annotations

from typing import Any

from allostery.interface import AllostericSolver
from allostery.registry import (
    get_solver_class_by_classname,
    get_solvers,
    list_solvers,
)

DL_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = get_solvers("deep_learning")
DEEP_LEARNING_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = DL_SOLVER_REGISTRY
DEEP_LEARNING_SOLVERS: tuple[str, ...] = list_solvers("deep_learning")

_SOLVER_CLASSES: dict[str, type[AllostericSolver]] = {cls.__name__: cls for cls in DL_SOLVER_REGISTRY.values()}
globals().update(_SOLVER_CLASSES)

__all__ = sorted(
    [
        "DEEP_LEARNING_SOLVERS",
        "DEEP_LEARNING_SOLVER_REGISTRY",
        "DL_SOLVER_REGISTRY",
        *_SOLVER_CLASSES,
    ]
)


def __getattr__(name: str) -> Any:
    """Resolve dynamically registered deep learning solver classes by class name."""
    try:
        cls = get_solver_class_by_classname(name)
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    if cls in get_solvers("deep_learning").values():
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
