"""Structure-free CI unit tests for submissions/_template/solver.py (evalpipe 0.6.0 / Protocol v3.5).

Runs on every PR without requiring fetched local mmCIF files.
"""

from __future__ import annotations

from pathlib import Path

from evalpipe.contract import AllostericSolver
from evalpipe.runner import load_solver
from evalpipe.testing import (
    assert_se3_permutation_invariance,
    assert_solver_contract,
)

_TEMPLATE_SPEC = f"{(Path(__file__).resolve().parent / 'solver.py').as_posix()}:TemplateSolver"


def test_template_solver_implements_protocol() -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.taxonomy_group == "classical"
    assert solver.metadata.track == "A"
    assert solver.metadata.r3_policy == "native_ca"
    assert solver.metadata.uses_custom_graph is False
    assert solver.metadata.uses_external_ml is False


def test_template_solver_contract_tiers_and_determinism() -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
    )


def test_template_solver_se3_and_permutation_invariance() -> None:
    solver, _ = load_solver(_TEMPLATE_SPEC)
    score_drift, cmat_drift = assert_se3_permutation_invariance(
        solver,
        require_connectivity_matrix=True,
    )
    assert score_drift <= 1e-6
    assert cmat_drift is not None and cmat_drift <= 1e-6
