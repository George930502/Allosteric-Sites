"""Unit tests mirroring ``src/allostery/registry.py`` 1-to-1."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

import allostery
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from allostery.registry import (
    EXPECTED_ACTIVE_COUNT,
    get_solver,
    get_solver_class,
    get_solvers,
    list_solver_names,
    register_solver,
    total_active_solvers,
    unregister_solver,
)


def test_registry_active_counts_and_paradigm_filters() -> None:
    assert EXPECTED_ACTIVE_COUNT == 50
    assert total_active_solvers() == 50
    assert total_active_solvers(include_sanity=False) == 48

    assert len(list_solver_names("classical")) == 25
    assert len(list_solver_names("classical", track="A")) == 11
    assert len(list_solver_names("classical", track="B")) == 14
    assert len(list_solver_names("sanity_control")) == 2
    assert len(list_solver_names("traditional_ml")) == 3
    assert len(list_solver_names("deep_learning")) == 13
    assert len(list_solver_names("hybrid")) == 7
    assert len(list_solver_names("hybrid", hybrid_subtype="H-CC")) == 2
    assert len(list_solver_names("hybrid", hybrid_subtype="H-CM")) == 1
    assert len(list_solver_names("hybrid", hybrid_subtype="H-CD")) == 1
    assert len(list_solver_names("hybrid", hybrid_subtype="H-MD")) == 3
    assert len(list_solver_names("quantum")) == 0
    assert len(list_solver_names("quantum_propagator")) == 0

    # Aliases resolve identically
    assert list_solver_names("ml") == list_solver_names("traditional_ml")
    assert list_solver_names("dl") == list_solver_names("deep_learning")
    assert list_solver_names("classical_physics") == list_solver_names("classical")
    assert list_solver_names("hybrid_prior") == list_solver_names("hybrid")

    with pytest.raises(ValueError, match="Unknown paradigm"):
        list_solver_names("nonexistent_paradigm")
    with pytest.raises(KeyError, match="Unknown solver"):
        get_solver_class("nonexistent_solver")


def test_every_registered_solver_instantiates_and_matches_contract() -> None:
    solvers_map = get_solvers()
    assert len(solvers_map) == EXPECTED_ACTIVE_COUNT
    for name, cls in solvers_map.items():
        inst = get_solver(name)
        assert isinstance(inst, cls)
        assert isinstance(inst, AllostericSolver)
        assert inst.metadata.solver_name == name


def test_stage2_quantum_registration_slot() -> None:
    class _DummyQuantumSolver:
        def __init__(self) -> None:
            self.metadata = SolverMetadata(
                solver_name="dummy_ctqw",
                family="ctqw",
                paradigm="quantum_propagator",
                taxonomy_group="quantum_propagator",
                track="B",
                uses_orthosteric_seed=True,
                uses_custom_graph=False,
                uses_external_ml=False,
            )

        def solve(
            self,
            structure: Any,
            graph: Any,
            orthosteric_keys: Sequence[str],
            *,
            seed: int = 42,
        ) -> SolverOutput:
            del structure, graph, orthosteric_keys, seed
            return SolverOutput(
                target_id="Q1",
                residue_keys=["A:1"],
                residue_scores=[0.5],
                metadata=self.metadata,
            )

    try:
        register_solver("dummy_ctqw", _DummyQuantumSolver, taxonomy_group="quantum")
        assert list_solver_names("quantum") == ("dummy_ctqw",)
        assert get_solver_class("dummy_ctqw") is _DummyQuantumSolver
        with pytest.raises(ValueError, match="already registered"):
            register_solver("dummy_ctqw", _DummyQuantumSolver, taxonomy_group="quantum")
    finally:
        unregister_solver("dummy_ctqw")

    assert list_solver_names("quantum") == ()


def test_top_level_lazy_getattr_exports() -> None:
    assert allostery.AF2BindSolver is get_solver_class("af2bind")
    assert allostery.APOPSolver is get_solver_class("apop")
    assert allostery.FPocketVolumeSolver is get_solver_class("fpocket_volume")
    with pytest.raises(AttributeError):
        _ = allostery.DoesNotExistSolver  # type: ignore[attr-defined]
