"""Pure Traditional Machine Learning allosteric & binding-site solvers.

Derived dynamically from the single-source ``allostery.registry`` for all
``traditional_ml`` baselines (``pocket_descriptors``).
"""

from __future__ import annotations

from typing import Any

from allostery.interface import AllostericSolver
from allostery.registry import (
    get_solver_class_by_classname,
    get_solvers,
    list_solvers,
)

ML_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = get_solvers("traditional_ml")
TRADITIONAL_ML_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = ML_SOLVER_REGISTRY
TRADITIONAL_ML_SOLVERS: tuple[str, ...] = list_solvers("traditional_ml")

_SOLVER_CLASSES: dict[str, type[AllostericSolver]] = {cls.__name__: cls for cls in ML_SOLVER_REGISTRY.values()}
globals().update(_SOLVER_CLASSES)

__all__ = sorted(
    [
        "ML_SOLVER_REGISTRY",
        "TRADITIONAL_ML_SOLVERS",
        "TRADITIONAL_ML_SOLVER_REGISTRY",
        *_SOLVER_CLASSES,
    ]
)


def __getattr__(name: str) -> Any:
    """Resolve dynamically registered traditional ML solver classes by class name."""
    try:
        cls = get_solver_class_by_classname(name)
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    if cls in get_solvers("traditional_ml").values():
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
