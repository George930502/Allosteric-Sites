"""Pure Quantum allosteric site discovery solvers derived from ``allostery.registry``."""

from __future__ import annotations

from typing import Any

from allostery.interface import AllostericSolver
from allostery.registry import (
    get_solver_class_by_classname,
    get_solvers,
    list_solvers,
)

QUANTUM_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = get_solvers("quantum")
QUANTUM_SOLVERS: tuple[str, ...] = list_solvers("quantum")

_SOLVER_CLASSES: dict[str, type[AllostericSolver]] = {cls.__name__: cls for cls in QUANTUM_SOLVER_REGISTRY.values()}
globals().update(_SOLVER_CLASSES)

__all__ = sorted(
    [
        "QUANTUM_SOLVERS",
        "QUANTUM_SOLVER_REGISTRY",
        *_SOLVER_CLASSES,
    ]
)


def __getattr__(name: str) -> Any:
    """Resolve dynamically registered quantum solver classes by class name."""
    try:
        cls = get_solver_class_by_classname(name)
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    if cls in get_solvers("quantum").values():
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
