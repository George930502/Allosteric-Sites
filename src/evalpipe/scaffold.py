"""Canonical starter solver & unit-test scaffolding aligned 1-to-1 with ``submissions/_template/``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, get_args

from evalpipe.contract import HybridSubtype, R3Policy, TaxonomyGroup

_VALID_PARADIGMS: frozenset[str] = frozenset(
    {
        "classical_physics",
        "ml_dl",
        "quantum",
        "hybrid_prior",
        "sanity_control",
    }
)
_VALID_TAXONOMY_GROUPS: frozenset[str] = frozenset(get_args(TaxonomyGroup))
_VALID_HYBRID_SUBTYPES: frozenset[str] = frozenset(get_args(HybridSubtype))
_VALID_R3_POLICIES: frozenset[str] = frozenset(get_args(R3Policy))

_PARADIGM_DEFAULT_TAXONOMY: dict[str, TaxonomyGroup] = {
    "classical_physics": "classical",
    "ml_dl": "deep_learning",
    "quantum": "quantum",
    "hybrid_prior": "hybrid",
    "sanity_control": "sanity_control",
}

_PARADIGM_ALLOWED_TAXONOMY: dict[str, frozenset[str]] = {
    "classical_physics": frozenset({"classical"}),
    "ml_dl": frozenset({"traditional_ml", "deep_learning"}),
    "quantum": frozenset({"quantum"}),
    "hybrid_prior": frozenset({"hybrid"}),
    "sanity_control": frozenset({"sanity_control"}),
}

_TAXONOMY_DEFAULT_PARADIGM: dict[str, str] = {
    "classical": "classical_physics",
    "traditional_ml": "ml_dl",
    "deep_learning": "ml_dl",
    "quantum": "quantum",
    "hybrid": "hybrid_prior",
    "sanity_control": "sanity_control",
}


def render_solver_source(
    *,
    name: str,
    class_name: str,
    track: Literal["A", "B", "C"],
    paradigm: str,
    taxonomy_group: TaxonomyGroup,
    hybrid_subtype: HybridSubtype | None,
    uses_orthosteric_seed: bool,
    uses_custom_graph: bool,
    uses_external_ml: bool,
    r3_policy: R3Policy,
) -> str:
    """Render a ruff-clean starter solver module aligned with ``submissions/_template/solver.py``."""
    hybrid_line = f'            hybrid_subtype="{hybrid_subtype}",\n' if hybrid_subtype is not None else ""
    has_quantum = (taxonomy_group == "quantum") or (hybrid_subtype is not None and "Q" in hybrid_subtype)
    quantum_lines = (
        '            quantum_execution_mode="statevector",\n'
        '            hardware_tier="5A_NISQ",\n'
        "            # TODO: replace placeholder zero counts with real compiled circuit gate accounting\n"
        "            # and update hardware_tier / quantum_execution_mode before benchmarking.\n"
        "            hardware_provenance={\n"
        '                "platform": "superconducting",\n'
        '                "n_qubits": 1,\n'
        '                "n_1q_gates": 0,\n'
        '                "n_2q_gates": 0,\n'
        '                "depth_2q": 0,\n'
        '                "data_loading_2q_gates": 0,\n'
        '                "evolution_2q_gates": 0,\n'
        '                "gate_basis": ["rz", "sx", "x", "cx"],\n'
        '                "opaque_multi_qubit_unitary": False,\n'
        '                "notes": "TODO: replace placeholder zero counts with real compiled circuit gate accounting",\n'
        "            },\n"
        if has_quantum
        else ""
    )
    ml_provenance_lines = (
        '            training_source="TODO: declare exact training dataset & version",\n'
        "            leakage_clean_targets=None,\n"
        if uses_external_ml
        else ""
    )
    seed_block = (
        """        # Build unit-sum orthosteric seed vector (gracefully handles missing/empty keys).
        seed_vec = np.zeros(n, dtype=np.float64)
        for key in orthosteric_keys:
            idx = structure.key_to_idx.get(key)
            if idx is not None and 0 <= idx < n:
                seed_vec[idx] = 1.0
        if seed_vec.sum() > 0.0:
            seed_vec /= seed_vec.sum()
        else:
            # Fallback if no orthosteric anchor keys match: uniform prior.
            seed_vec.fill(1.0 / max(n, 1))

        # Two-step damped diffusion over the normalized structural graph.
        step1 = norm_adj @ seed_vec
        step2 = norm_adj @ step1
        scores = (1.0 - damping) * step1 + damping * step2"""
        if uses_orthosteric_seed
        else """        # Unseeded blind scoring: ignore orthosteric_keys and score from structural graph alone.
        _ = orthosteric_keys
        unit_vec = np.full(n, 1.0 / max(n, 1), dtype=np.float64)
        step1 = norm_adj @ unit_vec
        step2 = norm_adj @ step1
        scores = (1.0 - damping) * step1 + damping * step2"""
    )

    return f'''"""Starter Track {track} allosteric solver scaffolded by ``evalpipe init-solver``."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


class {class_name}:
    """Starter Track {track} solver for ``{name}`` implementing ``AllostericSolver``.

    Computes a deterministic, resolution-aware, SE(3)- and permutation-invariant
    graph propagation score over the canonical ``GraphBundle.weight_matrix``.
    Replace the scoring logic in ``solve()`` with your own method.
    """

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="{name}",
            family="custom",
            paradigm="{paradigm}",
            taxonomy_group="{taxonomy_group}",
{hybrid_line}            track="{track}",
            uses_orthosteric_seed={uses_orthosteric_seed},
            uses_custom_graph={uses_custom_graph},
            consumes_canonical_graph={not uses_custom_graph},
            uses_external_ml={uses_external_ml},
            r3_policy="{r3_policy}",
{quantum_lines}{ml_provenance_lines}            hyperparameters={{
                "damping": 0.5,
                "b_factor_weight": 0.1,
            }},
            version="0.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        """Compute finite, deterministic per-residue allosteric scores."""
        t0 = time.perf_counter()
        _ = seed  # Deterministic solver; use np.random.default_rng(seed) if stochastic.

        residue_keys = [res.key for res in structure.residues]
        n = len(residue_keys)

        # Symmetrized non-negative graph weights with zero self-loops.
        weights = np.asarray(graph.weight_matrix, dtype=np.float64)
        weights = np.where(np.isfinite(weights), np.maximum(weights, 0.0), 0.0)
        weights = 0.5 * (weights + weights.T)
        np.fill_diagonal(weights, 0.0)

        # Respect Resolution-Aware Physics Guardrails (R1 / R2 / R3):
        # R1: <= 3.5 A full heavy-atom graph; R2: 3.5-5.0 A or headerless with sidechains;
        # R3: > 5.0 A, homology, or C-alpha-only structures (heavy_atom_edge_count == 0).
        damping = float(self.metadata.hyperparameters["damping"])
        if structure.resolution_tier == ResolutionTier.R3:
            damping *= 0.8

        degree = weights.sum(axis=1)
        inv_sqrt_deg = np.where(degree > 0.0, 1.0 / np.sqrt(np.maximum(degree, 1e-12)), 0.0)
        norm_adj = (inv_sqrt_deg[:, None] * weights) * inv_sqrt_deg[None, :]

{seed_block}

        # Guarded B-factor usage: incorporate z_b_array ONLY when b_factor_valid is True.
        if structure.b_factor_valid and structure.resolution_tier != ResolutionTier.R3:
            z_b = np.asarray(structure.z_b_array, dtype=np.float64)
            z_b = np.where(np.isfinite(z_b), np.clip(z_b, -5.0, 5.0), 0.0)
            b_weight = float(self.metadata.hyperparameters["b_factor_weight"])
            scores = scores + b_weight * np.tanh(z_b)

        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        connectivity = np.nan_to_num(norm_adj, nan=0.0, posinf=0.0, neginf=0.0)

        runtime_sec = max(0.0, time.perf_counter() - t0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=residue_keys,
            residue_scores=[float(x) for x in scores.tolist()],
            connectivity_matrix=[[float(v) for v in row] for row in connectivity.tolist()],
            metadata=self.metadata,
            runtime_sec=runtime_sec,
        )
'''


def render_test_source(
    *,
    name: str,
    class_name: str,
    track: Literal["A", "B", "C"],
    taxonomy_group: TaxonomyGroup,
) -> str:
    """Render a ruff-clean structure-free contract & SE(3)+permutation invariance unit test."""
    return f'''"""Structure-free CI unit tests for ``{name}`` (contract, R1/R2/R3 tiers, SE(3)+permutation invariance)."""

from __future__ import annotations

from pathlib import Path

from evalpipe.contract import AllostericSolver
from evalpipe.runner import load_solver
from evalpipe.testing import (
    assert_se3_permutation_invariance,
    assert_solver_contract,
)

_SOLVER_SPEC = f"{{(Path(__file__).resolve().parent / 'solver.py').as_posix()}}:{class_name}"


def test_solver_contract_and_metadata() -> None:
    solver, _ = load_solver(_SOLVER_SPEC)
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.track == "{track}"
    assert solver.metadata.taxonomy_group == "{taxonomy_group}"


def test_solver_valid_finite_output_across_tiers() -> None:
    solver, _ = load_solver(_SOLVER_SPEC)
    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
    )


def test_solver_se3_and_permutation_invariance() -> None:
    solver, _ = load_solver(_SOLVER_SPEC)
    score_drift, cmat_drift = assert_se3_permutation_invariance(
        solver,
        require_connectivity_matrix=True,
    )
    assert score_drift <= 1e-6
    assert cmat_drift is not None and cmat_drift <= 1e-6
'''


def scaffold_solver(
    name: str,
    *,
    track: Literal["A", "B", "C"] = "A",
    paradigm: str | None = None,
    taxonomy_group: TaxonomyGroup | None = None,
    hybrid_subtype: HybridSubtype | None = None,
    uses_orthosteric_seed: bool = True,
    uses_custom_graph: bool | None = None,
    r3_policy: R3Policy = "native_ca",
    output_dir: str | Path = Path("submissions"),
    base_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Generate a ruff-clean starter solver and unit test under ``<output_dir>/<name>/``."""
    if not isinstance(name, str) or not re.match(r"\A[a-zA-Z][a-zA-Z0-9_-]*\Z", name):
        raise ValueError(f"Invalid solver name '{name}'. Use letters, digits, '_' or '-', starting with a letter.")
    if track not in ("A", "B", "C"):
        raise ValueError(f"Invalid track '{track}'. Expected 'A', 'B', or 'C'.")
    if taxonomy_group is not None and taxonomy_group not in _VALID_TAXONOMY_GROUPS:
        raise ValueError(f"Invalid taxonomy_group '{taxonomy_group}'. Valid: {sorted(_VALID_TAXONOMY_GROUPS)}.")
    if paradigm is None:
        resolved_paradigm = (
            _TAXONOMY_DEFAULT_PARADIGM[taxonomy_group] if taxonomy_group is not None else "classical_physics"
        )
    else:
        resolved_paradigm = paradigm
    if resolved_paradigm not in _VALID_PARADIGMS:
        raise ValueError(f"Invalid paradigm '{resolved_paradigm}'. Valid: {sorted(_VALID_PARADIGMS)}.")
    resolved_tg: TaxonomyGroup = (
        taxonomy_group if taxonomy_group is not None else _PARADIGM_DEFAULT_TAXONOMY[resolved_paradigm]
    )
    allowed_tgs = _PARADIGM_ALLOWED_TAXONOMY[resolved_paradigm]
    if resolved_tg not in allowed_tgs:
        raise ValueError(
            f"Contradictory paradigm='{resolved_paradigm}' and taxonomy_group='{resolved_tg}'. "
            f"Allowed taxonomy_group values for paradigm='{resolved_paradigm}': {sorted(allowed_tgs)}."
        )
    if resolved_tg == "hybrid":
        resolved_subtype: HybridSubtype | None = hybrid_subtype or "H-CC"
        if resolved_subtype not in _VALID_HYBRID_SUBTYPES:
            raise ValueError(f"Invalid hybrid_subtype '{resolved_subtype}'. Valid: {sorted(_VALID_HYBRID_SUBTYPES)}.")
    else:
        if hybrid_subtype is not None:
            raise ValueError("hybrid_subtype may only be set when taxonomy_group == 'hybrid'.")
        resolved_subtype = None
    if r3_policy not in _VALID_R3_POLICIES:
        raise ValueError(f"Invalid r3_policy '{r3_policy}'. Valid: {sorted(_VALID_R3_POLICIES)}.")

    resolved_custom_graph = (track == "B") if uses_custom_graph is None else bool(uses_custom_graph)
    if track == "A" and resolved_custom_graph:
        raise ValueError("Track A forbids uses_custom_graph=True; choose --track B or --track C instead.")
    uses_external_ml = resolved_tg in ("traditional_ml", "deep_learning") or (
        resolved_subtype is not None and ("M" in resolved_subtype or "D" in resolved_subtype)
    )
    if track == "A" and uses_external_ml:
        raise ValueError(
            "Track A forbids uses_external_ml=True; choose --track B or --track C for ML/DL/learned-hybrid solvers."
        )

    parts = [p for p in re.split(r"[_-]+", name) if p]
    class_name = "".join(p[:1].upper() + p[1:] for p in parts) + "Solver"

    out_root = Path(output_dir)
    if not out_root.is_absolute() and base_dir is not None:
        out_root = Path(base_dir).resolve() / out_root
    target_dir = out_root / name
    target_dir.mkdir(parents=True, exist_ok=True)
    solver_path = target_dir / "solver.py"
    test_path = target_dir / "test_solver.py"

    solver_code = render_solver_source(
        name=name,
        class_name=class_name,
        track=track,
        paradigm=resolved_paradigm,
        taxonomy_group=resolved_tg,
        hybrid_subtype=resolved_subtype,
        uses_orthosteric_seed=uses_orthosteric_seed,
        uses_custom_graph=resolved_custom_graph,
        uses_external_ml=uses_external_ml,
        r3_policy=r3_policy,
    )
    test_code = render_test_source(
        name=name,
        class_name=class_name,
        track=track,
        taxonomy_group=resolved_tg,
    )

    solver_path.write_text(solver_code, encoding="utf-8")
    test_path.write_text(test_code, encoding="utf-8")
    return solver_path, test_path
