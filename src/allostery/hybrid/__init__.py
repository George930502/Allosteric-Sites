"""Hybrid Allosteric & Binding-Site Solvers.

Derived dynamically from the single-source ``allostery.registry`` across all formal
5-Paradigm hybrid subtypes (``H-CC``, ``H-CM``, ``H-CD``, ``H-MD``, ``H-CMD``, and
future quantum hybrids ``H-*Q``).
"""

from __future__ import annotations

from typing import Any

from allostery.interface import AllostericSolver
from allostery.registry import (
    get_solver_class_by_classname,
    get_solvers,
    list_solvers,
)

HYBRID_HCC_SOLVERS: tuple[str, ...] = list_solvers("hybrid", hybrid_subtype="H-CC")
HYBRID_HCM_SOLVERS: tuple[str, ...] = list_solvers("hybrid", hybrid_subtype="H-CM")
HYBRID_HCD_SOLVERS: tuple[str, ...] = list_solvers("hybrid", hybrid_subtype="H-CD")
HYBRID_HMD_SOLVERS: tuple[str, ...] = list_solvers("hybrid", hybrid_subtype="H-MD")
HYBRID_HCMD_SOLVERS: tuple[str, ...] = list_solvers("hybrid", hybrid_subtype="H-CMD")
HYBRID_ACTIVE_SOLVERS: tuple[str, ...] = list_solvers("hybrid")
HYBRID_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = get_solvers("hybrid")

_SOLVER_CLASSES: dict[str, type[AllostericSolver]] = {cls.__name__: cls for cls in HYBRID_SOLVER_REGISTRY.values()}
globals().update(_SOLVER_CLASSES)

__all__ = sorted(
    [
        "HYBRID_ACTIVE_SOLVERS",
        "HYBRID_HCC_SOLVERS",
        "HYBRID_HCD_SOLVERS",
        "HYBRID_HCMD_SOLVERS",
        "HYBRID_HCM_SOLVERS",
        "HYBRID_HMD_SOLVERS",
        "HYBRID_SOLVER_REGISTRY",
        *_SOLVER_CLASSES,
    ]
)


def __getattr__(name: str) -> Any:
    """Resolve dynamically registered hybrid solver classes by class name."""
    try:
        cls = get_solver_class_by_classname(name)
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    if cls in get_solvers("hybrid").values():
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
