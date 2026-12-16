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
        "quantum_propagator",
        "coarse_grained",
        "hardware_nisq",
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
    "quantum_propagator": "quantum_propagator",
    "coarse_grained": "coarse_grained",
    "hardware_nisq": "hardware_nisq",
    "hybrid_prior": "hybrid",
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
    hybrid_line = (
        f'            hybrid_subtype="{hybrid_subtype}",\n'
        if hybrid_subtype is not None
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
            uses_external_ml={uses_external_ml},
            r3_policy="{r3_policy}",
{ml_provenance_lines}            hyperparameters={{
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

import math
from pathlib import Path

import numpy as np
import pytest

from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResidueInfo, ResolutionTier
from evalpipe.runner import load_solver

_SOLVER_SPEC = f"{{(Path(__file__).resolve().parent / 'solver.py').as_posix()}}:{class_name}"


def _make_synthetic_inputs(
    *,
    n_residues: int = 8,
    resolution_tier: ResolutionTier = ResolutionTier.R1,
    b_factor_valid: bool = True,
) -> tuple[CleanedStructure, GraphBundle, list[str]]:
    """Build a minimal deterministic CleanedStructure + GraphBundle for structure-free tests."""
    ca_coords = np.zeros((n_residues, 3), dtype=np.float64)
    for i in range(n_residues):
        ca_coords[i] = [3.8 * i, 1.5 * math.sin(i), 0.5 * math.cos(i)]
    cb_coords = (
        ca_coords.copy()
        if resolution_tier == ResolutionTier.R3
        else ca_coords + np.array([0.0, 1.2, 0.0], dtype=np.float64)
    )

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_dmat = np.linalg.norm(diff, axis=-1)

    rsasa = (
        np.zeros(n_residues, dtype=np.float64)
        if resolution_tier == ResolutionTier.R3
        else np.linspace(0.15, 0.65, n_residues, dtype=np.float64)
    )
    z_b = (
        np.linspace(-1.0, 1.5, n_residues, dtype=np.float64)
        if b_factor_valid
        else np.zeros(n_residues, dtype=np.float64)
    )
    neighbors = np.sum((ca_dmat > 0.0) & (ca_dmat <= 10.0), axis=1).astype(np.int32)

    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    for i in range(n_residues):
        if resolution_tier == ResolutionTier.R1:
            heavy_atoms_by_idx.append(
                [
                    ("CA", "C", ca_coords[i].copy()),
                    ("CB", "C", cb_coords[i].copy()),
                    ("CG", "C", (cb_coords[i] + np.array([0.0, 0.9, 0.0])).copy()),
                ]
            )
        elif resolution_tier == ResolutionTier.R2:
            # Tier R2: missing distal sidechains beyond Cbeta (resolution_A=None / coarse-grained).
            heavy_atoms_by_idx.append(
                [
                    ("CA", "C", ca_coords[i].copy()),
                    ("CB", "C", cb_coords[i].copy()),
                ]
            )
        else:
            heavy_atoms_by_idx.append([("CA", "C", ca_coords[i].copy())])

    residues: list[ResidueInfo] = []
    key_to_idx: dict[str, int] = {{}}
    for i in range(n_residues):
        key = f"A:{{i + 1}}"
        key_to_idx[key] = i
        residues.append(
            ResidueInfo(
                key=key,
                chain="A",
                auth_seq_id=i + 1,
                comp="ALA",
                ca_xyz=(float(ca_coords[i, 0]), float(ca_coords[i, 1]), float(ca_coords[i, 2])),
                cb_or_centroid_xyz=(float(cb_coords[i, 0]), float(cb_coords[i, 1]), float(cb_coords[i, 2])),
                ca_b=20.0 + float(i) if b_factor_valid else None,
                z_b=float(z_b[i]),
                rsasa=float(rsasa[i]),
                ca_neighbors_10a=int(neighbors[i]),
            )
        )

    resolution_A = 1.8 if resolution_tier == ResolutionTier.R1 else None
    structure = CleanedStructure(
        pdb_id="SYNTH_TEST",
        cif_path="<in-memory-synthetic>",
        chains=["A"],
        method="X-RAY DIFFRACTION" if resolution_tier == ResolutionTier.R1 else "ELECTRON MICROSCOPY",
        resolution_A=resolution_A,
        title="Synthetic test protein",
        resolution_tier=resolution_tier,
        b_factor_valid=b_factor_valid,
        b_factor_reason="valid_xray" if b_factor_valid else "uncalibrated",
        stripped_het_counts={{}},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=rsasa,
        ca_neighbors_10a_array=neighbors,
        z_b_array=z_b,
        ca_dmat=ca_dmat,
        key_to_idx=key_to_idx,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )

    beta = 0.5
    backbone_mask = np.zeros((n_residues, n_residues), dtype=bool)
    noncovalent_mask = np.zeros((n_residues, n_residues), dtype=bool)
    eps_matrix = np.zeros((n_residues, n_residues), dtype=np.float64)
    weight_matrix = np.zeros((n_residues, n_residues), dtype=np.float64)
    for i in range(n_residues):
        for j in range(i + 1, n_residues):
            if j == i + 1:
                backbone_mask[i, j] = backbone_mask[j, i] = True
                eps_matrix[i, j] = eps_matrix[j, i] = -1.5
                weight_matrix[i, j] = weight_matrix[j, i] = math.exp(-beta * (-1.5))
            elif ca_dmat[i, j] <= 8.5:
                noncovalent_mask[i, j] = noncovalent_mask[j, i] = True
                eps_val = -0.8 if resolution_tier != ResolutionTier.R3 else float(ca_dmat[i, j]) / 3.8
                eps_matrix[i, j] = eps_matrix[j, i] = eps_val
                weight_matrix[i, j] = weight_matrix[j, i] = math.exp(-beta * eps_val)

    graph = GraphBundle(
        resolution_tier=resolution_tier,
        n_residues=n_residues,
        beta=beta,
        backbone_mask=backbone_mask,
        noncovalent_mask=noncovalent_mask,
        eps_matrix=eps_matrix,
        weight_matrix=weight_matrix,
        heavy_atom_edge_count=0 if resolution_tier != ResolutionTier.R1 else int(np.sum(noncovalent_mask) // 2),
        edge_class_counts={{"backbone": n_residues - 1}},
    )

    orthosteric_keys = ["A:1", "A:2"]
    return structure, graph, orthosteric_keys


def test_solver_contract_and_metadata() -> None:
    solver, _ = load_solver(_SOLVER_SPEC)
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.track == "{track}"
    assert solver.metadata.taxonomy_group == "{taxonomy_group}"


@pytest.mark.parametrize(
    ("tier", "b_valid"),
    [
        (ResolutionTier.R1, True),
        (ResolutionTier.R2, False),
        (ResolutionTier.R3, False),
    ],
)
def test_solver_valid_finite_output_across_tiers(
    tier: ResolutionTier,
    b_valid: bool,
) -> None:
    solver, _ = load_solver(_SOLVER_SPEC)
    structure, graph, ortho_keys = _make_synthetic_inputs(
        resolution_tier=tier,
        b_factor_valid=b_valid,
    )
    out1 = solver.solve(structure, graph, ortho_keys, seed=42)
    out2 = solver.solve(structure, graph, ortho_keys, seed=42)

    assert isinstance(out1, SolverOutput)
    assert out1.residue_keys == [r.key for r in structure.residues]
    assert all(math.isfinite(s) for s in out1.residue_scores)
    assert out1.residue_scores == out2.residue_scores


def test_solver_se3_and_permutation_invariance() -> None:
    solver, _ = load_solver(_SOLVER_SPEC)
    structure, graph, ortho_keys = _make_synthetic_inputs(resolution_tier=ResolutionTier.R1, b_factor_valid=True)
    base_out = solver.solve(structure, graph, ortho_keys, seed=42)
    base_scores = np.asarray(base_out.residue_scores, dtype=np.float64)

    rng = np.random.default_rng(12345)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    trans = np.array([17.3, -9.4, 22.1], dtype=np.float64)
    n = len(structure.residues)
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)

    def _xform(pt: np.ndarray) -> np.ndarray:
        return pt @ q.T + trans

    new_residues = []
    for old_i in perm:
        r = structure.residues[int(old_i)]
        ca_new = _xform(np.asarray(r.ca_xyz, dtype=np.float64))
        cb_new = _xform(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
        new_residues.append(
            r.model_copy(
                update={{
                    "ca_xyz": (float(ca_new[0]), float(ca_new[1]), float(ca_new[2])),
                    "cb_or_centroid_xyz": (float(cb_new[0]), float(cb_new[1]), float(cb_new[2])),
                }}
            )
        )
    new_heavy = [
        [(a, el, _xform(xyz)) for a, el, xyz in structure.heavy_atoms_by_idx[int(old_i)]]
        for old_i in perm
    ]
    new_struct = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path="<in-memory-transformed>",
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=new_residues,
        ca_coords=_xform(structure.ca_coords[perm]),
        cb_coords=_xform(structure.cb_coords[perm]),
        rsasa_array=structure.rsasa_array[perm].copy(),
        ca_neighbors_10a_array=structure.ca_neighbors_10a_array[perm].copy(),
        z_b_array=structure.z_b_array[perm].copy(),
        ca_dmat=structure.ca_dmat[np.ix_(perm, perm)].copy(),
        key_to_idx={{r.key: idx for idx, r in enumerate(new_residues)}},
        heavy_atoms_by_idx=new_heavy,
    )
    new_graph = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=graph.n_residues,
        beta=graph.beta,
        backbone_mask=graph.backbone_mask[np.ix_(perm, perm)].copy(),
        noncovalent_mask=graph.noncovalent_mask[np.ix_(perm, perm)].copy(),
        eps_matrix=graph.eps_matrix[np.ix_(perm, perm)].copy(),
        weight_matrix=graph.weight_matrix[np.ix_(perm, perm)].copy(),
        heavy_atom_edge_count=graph.heavy_atom_edge_count,
        edge_class_counts=dict(graph.edge_class_counts),
    )

    xform_out = solver.solve(new_struct, new_graph, ortho_keys, seed=42)
    xform_scores = np.asarray(xform_out.residue_scores, dtype=np.float64)[inv_perm]
    max_drift = float(np.max(np.abs(xform_scores - base_scores)))
    assert max_drift <= 1e-6, f"SE(3)+permutation drift {{max_drift:.3e}} > 1e-6"
'''


def scaffold_solver(
    name: str,
    *,
    track: Literal["A", "B", "C"] = "A",
    paradigm: str = "classical_physics",
    taxonomy_group: TaxonomyGroup | None = None,
    hybrid_subtype: HybridSubtype | None = None,
    uses_orthosteric_seed: bool = True,
    r3_policy: R3Policy = "native_ca",
    output_dir: str | Path = Path("submissions"),
    base_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Generate a ruff-clean starter solver and unit test under ``<output_dir>/<name>/``."""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9_-]*$", name):
        raise ValueError(
            f"Invalid solver name '{name}'. Use letters, digits, '_' or '-', starting with a letter."
        )
    if track not in ("A", "B", "C"):
        raise ValueError(f"Invalid track '{track}'. Expected 'A', 'B', or 'C'.")
    if paradigm not in _VALID_PARADIGMS:
        raise ValueError(f"Invalid paradigm '{paradigm}'. Valid: {sorted(_VALID_PARADIGMS)}.")
    resolved_tg: TaxonomyGroup = (
        taxonomy_group if taxonomy_group is not None else _PARADIGM_DEFAULT_TAXONOMY[paradigm]
    )
    if resolved_tg not in _VALID_TAXONOMY_GROUPS:
        raise ValueError(
            f"Invalid taxonomy_group '{resolved_tg}'. Valid: {sorted(_VALID_TAXONOMY_GROUPS)}."
        )
    if resolved_tg == "hybrid":
        resolved_subtype: HybridSubtype | None = hybrid_subtype or "H-CC"
        if resolved_subtype not in _VALID_HYBRID_SUBTYPES:
            raise ValueError(
                f"Invalid hybrid_subtype '{resolved_subtype}'. Valid: {sorted(_VALID_HYBRID_SUBTYPES)}."
            )
    else:
        if hybrid_subtype is not None:
            raise ValueError("hybrid_subtype may only be set when taxonomy_group == 'hybrid'.")
        resolved_subtype = None
    if r3_policy not in _VALID_R3_POLICIES:
        raise ValueError(f"Invalid r3_policy '{r3_policy}'. Valid: {sorted(_VALID_R3_POLICIES)}.")

    uses_custom_graph = track in ("B", "C")
    uses_external_ml = resolved_tg in ("traditional_ml", "deep_learning") or (
        resolved_subtype in ("H-CM", "H-CD", "H-MD", "H-MQ", "H-DQ")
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
        paradigm=paradigm,
        taxonomy_group=resolved_tg,
        hybrid_subtype=resolved_subtype,
        uses_orthosteric_seed=uses_orthosteric_seed,
        uses_custom_graph=uses_custom_graph,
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
