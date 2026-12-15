"""Reference Template Solver for the Allosteric-Sites Plug-In Sandbox (evalpipe 0.5.0 / Protocol v3.4).

Copy this template (or run ``uv run evalpipe init-solver <name> --track A|B``)
into ``submissions/<your_method>/solver.py`` and implement ``solve()``.

Dual-Track Contract Reminder:
  - Track A (Strict Representation Parity):
      Uses ONLY the canonical ``GraphBundle`` passed into ``solve()``.
      Must declare ``track="A"``, ``uses_custom_graph=False``,
      and ``uses_external_ml=False``.
  - Track B (Custom Representation / ML / Hybrid):
      May build custom graphs, 3D descriptors, normal modes, quantum
      Hamiltonians, or ML features from ``CleanedStructure``.
      Must declare ``track="B"`` and set ``uses_custom_graph=True``
      and/or ``uses_external_ml=True`` accordingly.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from evalpipe.contract import AllostericSolver, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


class TemplateSolver:
    """Minimal, ruff-clean reference solver implementing ``AllostericSolver``.

    Computes a deterministic, resolution-aware graph propagation score over the
    canonical ``GraphBundle.weight_matrix`` (Track A). Replace the scoring logic
    in ``solve()`` with your own method.
    """

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="template_solver",
            family="template_reference",
            # Valid paradigms: "classical_physics", "ml_dl", "quantum_propagator",
            # "coarse_grained", "hardware_nisq", "hybrid_prior", "sanity_control".
            # Valid Policy D2 taxonomy_group values: "classical", "traditional_ml",
            # "deep_learning", "hybrid" (requires hybrid_subtype="H-CC"|"H-CM"|"H-CD"|"H-MD"),
            # "quantum_propagator", "coarse_grained", "hardware_nisq", "sanity_control".
            # For ML/DL/hybrid solvers (track="B", uses_external_ml=True), also populate
            # training_source="..." and leakage_clean_targets=[...].
            paradigm="classical_physics",
            taxonomy_group="classical",
            # Track A locks the canonical GraphBundle (uses_custom_graph=False, uses_external_ml=False).
            # For Track B, change track="B" and set uses_custom_graph=True and/or uses_external_ml=True.
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            uses_external_ml=False,
            hyperparameters={
                "damping": 0.5,
                "b_factor_weight": 0.1,
            },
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
        """Compute finite, deterministic per-residue allosteric scores.

        Args:
            structure: Deterministic cleaned apo protein structure (ground-truth-free).
            graph: Canonical resolution-guarded structural graph bundle.
            orthosteric_keys: Locked orthosteric anchor residue keys (e.g. ``["A:12", "A:13"]``).
            seed: Random seed for reproducibility (use ``np.random.default_rng(seed)`` if stochastic).

        Returns:
            Validated ``SolverOutput`` aligned 1-to-1 with ``structure.residues``.
        """
        t0 = time.perf_counter()
        _ = seed  # Deterministic solver; pass to np.random.default_rng(seed) if stochastic.

        residue_keys = [res.key for res in structure.residues]
        n = len(residue_keys)

        # ------------------------------------------------------------------
        # 1. Track A vs. Track B Representation Boundary
        # ------------------------------------------------------------------
        # Track A: Use ONLY the canonical graph.weight_matrix provided by evalpipe.
        weights = np.asarray(graph.weight_matrix, dtype=np.float64)
        weights = np.where(np.isfinite(weights), np.maximum(weights, 0.0), 0.0)
        # Ensure strict symmetry and zero self-loops for clean propagation.
        weights = 0.5 * (weights + weights.T)
        np.fill_diagonal(weights, 0.0)

        # Track B (example hook — ONLY if track="B" and uses_custom_graph=True):
        #   You may construct custom features from structure.ca_coords, structure.cb_coords,
        #   structure.rsasa_array, structure.ca_dmat, or structure.heavy_atoms_by_idx.

        # ------------------------------------------------------------------
        # 2. Respect Resolution-Aware Physics Guardrails (R1 / R2 / R3)
        # ------------------------------------------------------------------
        # R1: High-resolution experimental (<= 3.5 A) — atomistic heavy-atom interaction graph.
        # R2: Moderate-resolution experimental (3.5-5.0 A) — coarse-grained C-beta / C-alpha graph.
        # R3: Low-resolution (> 5.0 A), NMR, or AlphaFold / predicted structure — C-alpha only
        #     (for AlphaFold, the B-factor column stores pLDDT rather than thermal B-factors).
        damping = float(self.metadata.hyperparameters["damping"])
        if structure.resolution_tier == ResolutionTier.R3:
            # Example: be conservative on predicted structures where sidechain packing is less certain.
            damping *= 0.8

        # ------------------------------------------------------------------
        # 3. Normalized Graph Propagation from Orthosteric Anchor Residues
        # ------------------------------------------------------------------
        degree = weights.sum(axis=1)
        inv_sqrt_deg = np.where(degree > 0.0, 1.0 / np.sqrt(np.maximum(degree, 1e-12)), 0.0)
        norm_adj = (inv_sqrt_deg[:, None] * weights) * inv_sqrt_deg[None, :]

        # Build unit-sum orthosteric seed vector (gracefully handles missing/empty keys).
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
        scores = (1.0 - damping) * step1 + damping * step2

        # ------------------------------------------------------------------
        # 4. Guarded B-Factor Usage (MUST check structure.b_factor_valid!)
        # ------------------------------------------------------------------
        # Only incorporate z_b_array when b_factor_valid is True (e.g., valid X-ray
        # experimental B-factors; False for cryo-EM, NMR, or AlphaFold pLDDT).
        if structure.b_factor_valid and structure.resolution_tier != ResolutionTier.R3:
            z_b = np.asarray(structure.z_b_array, dtype=np.float64)
            z_b = np.where(np.isfinite(z_b), np.clip(z_b, -5.0, 5.0), 0.0)
            b_weight = float(self.metadata.hyperparameters["b_factor_weight"])
            scores = scores + b_weight * np.tanh(z_b)

        # Guarantee finite float outputs (zero NaN / Inf).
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


def _protocol_check() -> bool:
    """Self-check confirming ``TemplateSolver`` satisfies ``AllostericSolver``."""
    return isinstance(TemplateSolver(), AllostericSolver)
