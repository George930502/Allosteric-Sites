"""Reference Template Solver for the Allosteric-Sites Plug-In Sandbox (evalpipe 0.6.0 / Protocol v3.5).

Copy this template (or run ``uv run evalpipe init-solver <name> --track A|B|C``)
into ``submissions/<your_method>/solver.py`` and implement ``solve()``.

Multi-Track & 5-Paradigm Contract Reminder:
  - Track A (Strict Representation Parity):
      Uses ONLY the canonical ``GraphBundle`` passed into ``solve()``.
      Must declare ``track="A"``, ``uses_custom_graph=False``,
      ``consumes_canonical_graph=True``, and ``uses_external_ml=False``.
  - Track B (Custom Representation / ML / DL / Quantum):
      May build custom graphs, 3D descriptors, normal modes, quantum
      Hamiltonians, or ML/DL features from ``CleanedStructure``.
      Must declare ``track="B"`` and set ``uses_custom_graph=True``
      and/or ``uses_external_ml=True`` (plus non-empty ``training_source``) accordingly.
  - Track C (Coarse-Graining / Finite-Shot / Hardware-Realism):
      Evaluates coarsened graphs (``coarsening_regime``, ``coarsening_k_blocks``),
      finite-shot noise, or hardware-constrained execution (``quantum_execution_mode``,
      ``hardware_tier``, ``hardware_provenance``). Comparable against Track A when
      ``uses_custom_graph=False``, ``uses_external_ml=False``, and
      ``consumes_canonical_graph=True``.
  - MECE 5-Paradigm ``taxonomy_group``:
      ``"classical"``, ``"traditional_ml"``, ``"deep_learning"``, ``"quantum"``,
      ``"hybrid"`` (requires 12-value ``hybrid_subtype``: ``"H-CC"``, ``"H-CM"``,
      ``"H-CD"``, ``"H-MD"``, ``"H-CQ"``, ``"H-MQ"``, ``"H-DQ"``, ``"H-CMD"``,
      ``"H-CMQ"``, ``"H-CDQ"``, ``"H-MDQ"``, ``"H-CMDQ"``), or ``"sanity_control"``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


class TemplateSolver:
    """Minimal, ruff-clean reference solver implementing ``AllostericSolver``.

    Computes a deterministic, resolution-aware, SE(3)- and permutation-invariant
    graph propagation score over the canonical ``GraphBundle.weight_matrix`` (Track A).
    Replace the scoring logic in ``solve()`` with your own method.
    """

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="template_solver",
            family="template_reference",
            # Valid paradigms: "classical_physics", "ml_dl", "quantum",
            # "hybrid_prior", "sanity_control".
            # Valid MECE taxonomy_group values: "classical", "traditional_ml",
            # "deep_learning", "quantum", "hybrid" (requires 12-value hybrid_subtype),
            # "sanity_control".
            # For ML/DL/learned-hybrid solvers (uses_external_ml=True), MUST populate
            # non-empty training_source="..." and leakage_clean_targets=[...].
            # For quantum / H-*Q solvers, MUST populate quantum_execution_mode,
            # hardware_tier, and hardware_provenance.
            paradigm="classical_physics",
            taxonomy_group="classical",
            # Track A locks the canonical GraphBundle (uses_custom_graph=False, uses_external_ml=False).
            # For Track B/C, change track accordingly and declare custom graph / external ML flags.
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            consumes_canonical_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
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
        # 1. Track A vs. Track B/C Representation Boundary
        # ------------------------------------------------------------------
        # Track A: Use ONLY the canonical graph.weight_matrix provided by evalpipe.
        weights = np.asarray(graph.weight_matrix, dtype=np.float64)
        weights = np.where(np.isfinite(weights), np.maximum(weights, 0.0), 0.0)
        weights = 0.5 * (weights + weights.T)
        np.fill_diagonal(weights, 0.0)

        # Track B/C (example hook — ONLY if uses_custom_graph=True):
        #   You may construct custom features from structure.ca_coords, structure.cb_coords,
        #   structure.rsasa_array, structure.ca_dmat, or structure.heavy_atoms_by_idx.

        # ------------------------------------------------------------------
        # 2. Respect Resolution-Aware Physics Guardrails (R1 / R2 / R3)
        # ------------------------------------------------------------------
        # R1: High-resolution experimental (<= 3.5 A) with side-chain heavy atoms.
        # R2: Moderate-resolution (3.5-5.0 A) or headerless structures with side chains
        #     (sc_frac >= 0.50; coarse-grained Cbeta graph, B-factors banned).
        # R3: Low-resolution (> 5.0 A), homology models, or C-alpha-only structures
        #     (sc_frac < 0.50; C-alpha distance-exponential graph, rsasa=0, B-factors banned).
        damping = float(self.metadata.hyperparameters["damping"])
        if structure.resolution_tier == ResolutionTier.R3:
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
            seed_vec.fill(1.0 / max(n, 1))

        # Two-step damped diffusion over the normalized structural graph.
        step1 = norm_adj @ seed_vec
        step2 = norm_adj @ step1
        scores = (1.0 - damping) * step1 + damping * step2

        # ------------------------------------------------------------------
        # 4. Guarded B-Factor Usage (MUST check structure.b_factor_valid!)
        # ------------------------------------------------------------------
        # Only incorporate z_b_array when b_factor_valid is True (valid X-ray <= 3.5 A;
        # False for cryo-EM, NMR, R2/R3, or AlphaFold pLDDT).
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
