"""Pure Classical Physics allosteric solvers derived from ``allostery.registry``.

Organizes pure-classical baselines across 4 semantic physics modules:
- ``graph_diffusion``: Kirchhoff, Markov, Bond-to-Bond, weighted RIN betweenness, and
  Saarinen et al. (2024) classical quantum-inspired seeded CTQW (``qdgp_saarinen``).
- ``elastic_networks``: GNM/ANM PRS, ESSA, SBSMMA, and Analytical GNM Transfer Entropy
  (Info-GNM-RST).
- ``percolation_rigidity``: Ohm percolation and AWSEM Frustratometer.
- ``cavity_geometry``: FPocket Volume (pure zero-ML Voronoi convex hull), GHECOM, pyKVFinder,
  and AutoSite cavity/affinity-grid solvers.
"""

from __future__ import annotations

from typing import Any

from allostery.interface import AllostericSolver
from allostery.registry import (
    ABLATION_COMPANION_PAIRS,
    get_solver_class_by_classname,
    get_solvers,
    list_solvers,
)

CLASSICAL_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = get_solvers("classical")
CLASSICAL_ABLATION_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = {
    name: cls
    for name, cls in get_solvers("classical", include_ablations=True).items()
    if name not in CLASSICAL_SOLVER_REGISTRY
}
CLASSICAL_TRACK_A_SOLVERS: tuple[str, ...] = list_solvers("classical", track="A")
CLASSICAL_TRACK_B_SOLVERS: tuple[str, ...] = list_solvers("classical", track="B")
CLASSICAL_STANDARD_SOLVERS: tuple[str, ...] = list_solvers("classical")
CLASSICAL_DETRENDED_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (base, det)
    for base, det in ABLATION_COMPANION_PAIRS
    if base in CLASSICAL_SOLVER_REGISTRY or det in CLASSICAL_ABLATION_SOLVER_REGISTRY
)

_SOLVER_CLASSES: dict[str, type[AllostericSolver]] = {
    cls.__name__: cls for cls in (*CLASSICAL_SOLVER_REGISTRY.values(), *CLASSICAL_ABLATION_SOLVER_REGISTRY.values())
}
globals().update(_SOLVER_CLASSES)

__all__ = sorted(
    [
        "CLASSICAL_ABLATION_SOLVER_REGISTRY",
        "CLASSICAL_DETRENDED_PAIRS",
        "CLASSICAL_SOLVER_REGISTRY",
        "CLASSICAL_STANDARD_SOLVERS",
        "CLASSICAL_TRACK_A_SOLVERS",
        "CLASSICAL_TRACK_B_SOLVERS",
        *_SOLVER_CLASSES,
    ]
)


def __getattr__(name: str) -> Any:
    """Resolve dynamically registered classical solver classes by class name."""
    try:
        cls = get_solver_class_by_classname(name)
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    if cls in get_solvers("classical", include_ablations=True).values():
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
