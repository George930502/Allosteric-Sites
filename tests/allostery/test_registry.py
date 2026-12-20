"""Unit tests mirroring ``src/allostery/registry.py`` 1-to-1."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pytest

import allostery
from allostery.classical import CLASSICAL_SOLVER_REGISTRY
from allostery.dl import DL_SOLVER_REGISTRY
from allostery.hybrid import HYBRID_SOLVER_REGISTRY
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from allostery.ml import ML_SOLVER_REGISTRY
from allostery.quantum import QUANTUM_SOLVER_REGISTRY
from allostery.registry import (
    ABLATION_COMPANION_PAIRS,
    CANONICAL_TAXONOMY_GROUPS,
    ablation_registry,
    get_solver,
    get_solver_registry,
    get_solvers,
    get_tier1_leakage_clean_targets,
    get_tier1_strict_l0_clean_targets,
    get_verified_checkpoint_sha256,
    is_ablation_solver,
    list_solvers,
    register_solver,
    resolve_solver,
    total_active_solvers,
    unregister_solver,
)


def test_version_and_single_source_5_paradigm_invariants() -> None:
    assert allostery.__version__ == "0.8.0"
    assert CANONICAL_TAXONOMY_GROUPS == (
        "classical",
        "sanity_control",
        "traditional_ml",
        "deep_learning",
        "hybrid",
        "quantum",
    )

    active_specs = get_solver_registry()
    full_specs = get_solver_registry(include_ablations=True)
    n_active = len(active_specs)
    n_sanity = len(list_solvers("sanity_control"))
    n_ablations = len(ablation_registry)

    assert n_active > 0
    assert n_sanity >= 1
    assert n_ablations == len(ABLATION_COMPANION_PAIRS)
    assert total_active_solvers() == n_active
    assert total_active_solvers(include_sanity=False) == n_active - n_sanity
    assert total_active_solvers(include_ablations=True) == n_active + n_ablations
    assert total_active_solvers(include_sanity=False, include_ablations=True) == (n_active - n_sanity + n_ablations)
    assert len(full_specs) == n_active + n_ablations
    assert set(active_specs).isdisjoint(ablation_registry)

    # Every canonical taxonomy group has >= 1 active solver and partitions active registry cleanly
    grouped_names: list[str] = []
    for group in CANONICAL_TAXONOMY_GROUPS:
        names = list_solvers(group)
        assert len(names) >= 1, f"Taxonomy group {group!r} has no active solvers"
        assert len(names) == len(set(names)), f"Duplicate solver names in group {group!r}"
        grouped_names.extend(names)
    assert len(grouped_names) == len(set(grouped_names)) == n_active

    # Track filters partition classical solvers cleanly
    classical_names = list_solvers("classical")
    classical_a = list_solvers("classical", track="A")
    classical_b = list_solvers("classical", track="B")
    assert len(classical_a) >= 1 and len(classical_b) >= 1
    assert set(classical_a).isdisjoint(classical_b)
    assert set(classical_a) | set(classical_b) == set(classical_names)
    assert "qdgp_saarinen" in classical_a

    # Subpackage registries derive directly from registry.py as single source of truth
    assert get_solvers("classical") == CLASSICAL_SOLVER_REGISTRY
    assert get_solvers("traditional_ml") == ML_SOLVER_REGISTRY
    assert get_solvers("deep_learning") == DL_SOLVER_REGISTRY
    assert get_solvers("hybrid") == HYBRID_SOLVER_REGISTRY
    assert get_solvers("quantum") == QUANTUM_SOLVER_REGISTRY

    # Known anchor solvers present in their paradigm/subtype slots
    assert {"mef_allosite", "deepallo"} <= set(list_solvers("hybrid", hybrid_subtype="H-CMD"))
    assert "ifsite" in list_solvers("hybrid", hybrid_subtype="H-MD")
    assert "ctqw_rin_mohtashim" in list_solvers("quantum")

    # Retired solvers absent from both active and ablation registries
    all_names = set(list_solvers(include_ablations=True))
    assert "proflex_rigidity" not in all_names
    assert "stt_kirchhoff_compliance" not in all_names

    # Paradigm aliases resolve identically to canonical group names
    assert list_solvers("ml") == list_solvers("traditional_ml")
    assert list_solvers("dl") == list_solvers("deep_learning")
    assert list_solvers("classical_physics") == list_solvers("classical")
    assert list_solvers("hybrid_prior") == list_solvers("hybrid")
    assert list_solvers("quantum_propagator") == list_solvers("quantum")
    assert list_solvers("sanity") == list_solvers("sanity_control")

    with pytest.raises(ValueError, match="Unknown paradigm"):
        list_solvers("nonexistent_paradigm")
    with pytest.raises(KeyError, match="Unknown solver"):
        resolve_solver("nonexistent_solver")


def test_public_provenance_accessors_cover_all_learned_solvers() -> None:
    l23 = get_tier1_leakage_clean_targets()
    l0 = get_tier1_strict_l0_clean_targets()
    ckpts = get_verified_checkpoint_sha256()

    learned_names = {name for name, cls in get_solvers(include_sanity=False).items() if cls().metadata.uses_external_ml}
    assert set(l23) == learned_names
    assert set(l0) == learned_names
    assert set(ckpts) == learned_names
    for name in learned_names:
        assert isinstance(l23[name], tuple) and len(l23[name]) >= 1
        assert isinstance(l0[name], tuple) and len(l0[name]) >= 1
        assert set(l0[name]) <= set(l23[name])
        assert isinstance(ckpts[name], dict) and len(ckpts[name]) >= 1


def test_ablation_quarantine_and_explicit_resolution() -> None:
    active_names = set(list_solvers())
    ablation_names = set(ablation_registry)
    assert active_names.isdisjoint(ablation_names)
    assert ablation_names == {det for _, det in ABLATION_COMPANION_PAIRS}

    for base_name, det_name in ABLATION_COMPANION_PAIRS:
        assert base_name in active_names
        assert det_name in ablation_registry
        assert is_ablation_solver(det_name) is True
        assert is_ablation_solver(base_name) is False
        # Cleanly callable via resolve_solver by default
        cls = resolve_solver(det_name)
        assert isinstance(cls(), AllostericSolver)
        # Strictly excluded when include_ablations=False
        with pytest.raises(KeyError, match="Unknown solver"):
            resolve_solver(det_name, include_ablations=False)


def test_every_registered_active_and_ablation_solver_matches_contract() -> None:
    active_map = get_solvers()
    full_map = get_solvers(include_ablations=True)
    assert len(active_map) == total_active_solvers()
    assert len(full_map) == total_active_solvers(include_ablations=True)

    for name, cls in full_map.items():
        inst = get_solver(name)
        assert isinstance(inst, cls)
        assert isinstance(inst, AllostericSolver)
        assert inst.metadata.solver_name == name
        spec = get_solver_registry(include_ablations=True)[name]
        assert inst.metadata.taxonomy_group == spec.taxonomy_group
        assert inst.metadata.track == spec.track
        assert inst.metadata.hybrid_subtype == spec.hybrid_subtype


def test_dynamic_quantum_and_ablation_registration_slots() -> None:
    class _DummyQuantumSolver:
        def __init__(self) -> None:
            self.metadata = SolverMetadata(
                solver_name="dummy_ctqw_test",
                family="ctqw",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                uses_custom_graph=False,
                uses_external_ml=False,
                quantum_execution_mode="statevector",
                coarsening_regime="schur_kron",
                coarsening_k_blocks=16,
                hardware_tier="5A_NISQ",
                hardware_provenance={
                    "n_qubits": 4,
                    "n_1q_gates": 64,
                    "n_2q_gates": 96,
                    "depth_2q": 32,
                    "gate_basis": "rz_sx_cx",
                    "f_est": 0.85,
                },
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
        register_solver("dummy_ctqw_test", _DummyQuantumSolver, taxonomy_group="quantum", track="C")
        assert "dummy_ctqw_test" in list_solvers("quantum")
        assert resolve_solver("dummy_ctqw_test") is _DummyQuantumSolver
        with pytest.raises(ValueError, match="already registered"):
            register_solver("dummy_ctqw_test", _DummyQuantumSolver, taxonomy_group="quantum")
    finally:
        unregister_solver("dummy_ctqw_test")

    assert "dummy_ctqw_test" not in list_solvers("quantum")


def test_top_level_lazy_getattr_exports() -> None:
    assert allostery.AF2BindSolver is resolve_solver("af2bind")
    assert allostery.APOPSolver is resolve_solver("apop")
    assert allostery.FPocketVolumeSolver is resolve_solver("fpocket_volume")
    assert allostery.QDGPSaarinenSolver is resolve_solver("qdgp_saarinen")
    assert allostery.CTQWRINMohtashimSolver is resolve_solver("ctqw_rin_mohtashim")
    assert allostery.STTKirchhoffDetrendedSolver is resolve_solver("stt_kirchhoff_detrended")
    with pytest.raises(AttributeError):
        _ = allostery.DoesNotExistSolver  # type: ignore[attr-defined]


def test_all_canonicalized_solvers_report_measured_positive_raw_se3_drift() -> None:
    """Every solver with uses_se3_canonicalization=True records a positive measured drift."""
    solvers = get_solvers(include_ablations=True)
    canonicalized = [
        (name, cls().metadata) for name, cls in solvers.items() if cls().metadata.uses_se3_canonicalization
    ]
    assert len(canonicalized) >= 1
    for name, meta in canonicalized:
        assert meta.raw_native_se3_drift is not None, f"{name} missing raw_native_se3_drift"
        assert math.isfinite(meta.raw_native_se3_drift), f"{name} non-finite raw_native_se3_drift"
        assert meta.raw_native_se3_drift > 0.0, (
            f"{name} uses_se3_canonicalization=True must not hardcode 0.0 raw_native_se3_drift"
        )
