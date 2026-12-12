"""Classical Conformational Modes & Surface-Probe Leverage Solvers.

Implements ``BindingLeverageSolver`` (``binding_leverage_stress``;
Mitternacht & Berezovsky 2011; Clarke & Gerstein 2016 STRESS), which docks a
flexible 4-bead Lennard-Jones probe on the Cα surface via deterministic
Metropolis Monte Carlo and ranks candidate binding pockets by their squared
distance deformation across the lowest collective 3D ANM normal modes.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from allostery.classical._shared import (
    build_anm_hessian,
    canonical_permutation,
    canonicalize_se3_structure,
    lowest_nonzero_modes,
)
from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle


def _compute_anm_modes_canonical(
    coords_c: np.ndarray,
    dmat_c: np.ndarray,
    *,
    cutoff_A: float = 15.0,
    n_modes: int = 10,
) -> np.ndarray:
    """Compute the lowest ``n_modes`` non-trivial 3D ANM eigenvectors shaped ``(M, N, 3)``."""
    n = coords_c.shape[0]
    if n < 4:
        return np.zeros((0, n, 3), dtype=np.float64)
    k_mat = np.where((dmat_c > 0.0) & (dmat_c <= cutoff_A), 1.0, 0.0)
    k_mat = 0.5 * (k_mat + k_mat.T)
    np.fill_diagonal(k_mat, 0.0)
    n_comp, _ = connected_components(csr_matrix(k_mat > 0.0), directed=False)
    H = build_anm_hessian(coords_c, dmat_c, k_mat)
    evals, evecs = lowest_nonzero_modes(H, n_modes, int(n_comp))
    m = evecs.shape[1]
    if m == 0:
        return np.zeros((0, n, 3), dtype=np.float64)
    # Fix deterministic sign per mode for exact canonical reproducibility
    modes = np.empty((m, n, 3), dtype=np.float64)
    for k in range(m):
        col = evecs[:, k].copy()
        nz = np.flatnonzero(np.abs(col) > 1e-8)
        if nz.size > 0 and col[int(nz[0])] < 0.0:
            col = -col
        # Scale by 1/sqrt(lambda_k) normalized to unit RMS displacement (Mitternacht 2011 / STRESS)
        amp = 1.0 / math.sqrt(max(float(evals[k]), 1e-6))
        v3 = (col * amp).reshape(n, 3)
        rms = float(np.sqrt(np.mean(np.sum(v3 * v3, axis=1))))
        if rms > 1e-12:
            v3 = v3 / rms
        modes[k] = v3
    return modes


def _binding_leverage_mc_docking(
    ca_coords: np.ndarray,
    *,
    n_beads: int = 4,
    n_trials: int = 200,
    n_steps: int = 200,
    sigma_A: float = 4.5,
    bond_len_A: float = 3.8,
    step_size_A: float = 1.5,
    kT: float = 0.5,
    contact_cutoff_A: float = 6.5,
    min_site_residues: int = 4,
    merge_jaccard: float = 0.7,
    seed: int = 42,
) -> list[list[int]]:
    """Deterministic Metropolis MC docking of a flexible 4-bead ligand probe on the Cα surface.

    Implements the Mitternacht & Berezovsky (2011) / Clarke & Gerstein (2016) STRESS
    surface-probe pocket discovery step with a Lennard-Jones 6-12 potential
    ``U(r) = 4 * ((sigma/r)^12 - (sigma/r)^6)`` against protein Cα atoms.
    """
    n = ca_coords.shape[0]
    if n < min_site_residues:
        return []

    rng = np.random.default_rng(seed)
    centroid = np.mean(ca_coords, axis=0)
    radii = np.linalg.norm(ca_coords - centroid, axis=1)
    max_r = float(np.max(radii)) + 6.0
    sigma2 = sigma_A * sigma_A
    cutoff_lj2 = (2.5 * sigma_A) ** 2

    def _lj_energy(probe_pts: np.ndarray) -> float:
        diff = probe_pts[:, None, :] - ca_coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        min_d2 = float(np.min(d2))
        if min_d2 < 4.0:  # hard steric clash < 2.0 A
            return 1e6
        mask = d2 < cutoff_lj2
        if not np.any(mask):
            return 0.0
        inv_r2 = sigma2 / d2[mask]
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        return float(4.0 * np.sum(inv_r6 * (inv_r6 - 1.0)))

    # Initialize probes near outward-facing surface Cα atoms for efficient cavity sampling
    surf_order = np.argsort(radii)[::-1]
    n_surf_pool = max(min(n, 40), n // 2)
    surf_pool = surf_order[:n_surf_pool]

    raw_sites: list[tuple[float, set[int]]] = []
    for _ in range(n_trials):
        anchor_idx = int(surf_pool[int(rng.integers(0, n_surf_pool))])
        anchor = ca_coords[anchor_idx]
        out_dir = anchor - centroid
        out_norm = float(np.linalg.norm(out_dir))
        if out_norm > 1e-8:
            out_dir = out_dir / out_norm
        else:
            out_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        p0 = anchor + (sigma_A + 1.5) * out_dir + rng.normal(scale=1.0, size=3)
        probe = np.empty((n_beads, 3), dtype=np.float64)
        probe[0] = p0
        for b in range(1, n_beads):
            d_vec = rng.normal(size=3)
            d_vec /= max(float(np.linalg.norm(d_vec)), 1e-12)
            probe[b] = probe[b - 1] + bond_len_A * d_vec

        e_cur = _lj_energy(probe)
        best_e = e_cur
        best_probe = probe.copy()

        for _step in range(n_steps):
            cand = probe.copy()
            if rng.random() < 0.6:
                cand += rng.uniform(-step_size_A, step_size_A, size=3)
            else:
                b_idx = int(rng.integers(0, n_beads))
                ref_idx = b_idx - 1 if b_idx > 0 else 1
                v = cand[b_idx] - cand[ref_idx] + rng.normal(scale=0.8, size=3)
                v_norm = float(np.linalg.norm(v))
                if v_norm > 1e-8:
                    cand[b_idx] = cand[ref_idx] + bond_len_A * (v / v_norm)

            if float(np.linalg.norm(np.mean(cand, axis=0) - centroid)) > max_r:
                continue

            e_new = _lj_energy(cand)
            de = e_new - e_cur
            if de <= 0.0 or (de < 20.0 * kT and rng.random() < math.exp(-de / kT)):
                probe = cand
                e_cur = e_new
                if e_cur < best_e:
                    best_e = e_cur
                    best_probe = probe.copy()

        if best_e < -0.5:
            diff = best_probe[:, None, :] - ca_coords[None, :, :]
            min_d = np.min(np.sqrt(np.sum(diff * diff, axis=-1)), axis=0)
            lining = {int(i) for i in np.flatnonzero(min_d <= contact_cutoff_A)}
            if len(lining) >= min_site_residues:
                raw_sites.append((best_e, lining))

    # Merge overlapping sites (greedy by most favorable energy, Jaccard >= merge_jaccard)
    raw_sites.sort(key=lambda item: item[0])
    merged: list[set[int]] = []
    for _e, res_set in raw_sites:
        did_merge = False
        for existing in merged:
            inter = len(existing & res_set)
            union = len(existing | res_set)
            if union > 0 and (inter / float(union)) >= merge_jaccard:
                existing |= res_set
                did_merge = True
                break
        if not did_merge:
            merged.append(set(res_set))
    return [sorted(s) for s in merged]


def compute_binding_leverage_scores(
    ca_coords: np.ndarray,
    *,
    anm_cutoff_A: float = 15.0,
    n_modes: int = 10,
    n_trials: int = 200,
    n_steps: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Compute Mitternacht & Berezovsky (2011) / STRESS per-residue binding leverage scores."""
    n = ca_coords.shape[0]
    if n < 4:
        return np.zeros(n, dtype=np.float64)

    diff0 = ca_coords[:, None, :] - ca_coords[None, :, :]
    dmat0 = np.sqrt(np.maximum(np.sum(diff0 * diff0, axis=-1), 0.0))
    modes = _compute_anm_modes_canonical(
        ca_coords, dmat0, cutoff_A=anm_cutoff_A, n_modes=n_modes
    )
    if modes.shape[0] == 0:
        return np.zeros(n, dtype=np.float64)

    sites = _binding_leverage_mc_docking(
        ca_coords, n_trials=n_trials, n_steps=n_steps, seed=seed
    )
    if not sites:
        return np.zeros(n, dtype=np.float64)

    deformed_coords = ca_coords[None, :, :] + modes

    scores = np.zeros(n, dtype=np.float64)
    for site_res in sites:
        idx = np.asarray(site_res, dtype=np.int64)
        k = idx.size
        if k < 2:
            continue
        iu, ju = np.triu_indices(k, k=1)
        ri = idx[iu]
        rj = idx[ju]
        r0 = dmat0[ri, rj]
        # Exact STRESS bindingSiteMeasures.c:143-155: L_A = sum_m sum_{i<j in A} (r_ij^(m) - r_ij^(0))^2
        d_def = deformed_coords[:, ri, :] - deformed_coords[:, rj, :]
        r_m = np.sqrt(np.maximum(np.sum(d_def * d_def, axis=-1), 0.0))
        dr = r_m - r0[None, :]
        leverage = float(np.sum(dr * dr))
        if math.isfinite(leverage) and leverage > 0.0:
            for r_idx in site_res:
                if leverage > scores[r_idx]:
                    scores[r_idx] = leverage

    return np.where(np.isfinite(scores), scores, 0.0)


class BindingLeverageSolver:
    """Mitternacht & Berezovsky (2011) / Clarke & Gerstein (2016) STRESS Binding Leverage (Track B, R3 Native)."""

    def __init__(
        self,
        *,
        anm_cutoff_A: float = 15.0,
        n_modes: int = 10,
        n_trials: int = 200,
        n_steps: int = 200,
    ) -> None:
        self.anm_cutoff_A = float(anm_cutoff_A)
        self.n_modes = int(n_modes)
        self.n_trials = int(n_trials)
        self.n_steps = int(n_steps)
        self.metadata = SolverMetadata(
            solver_name="binding_leverage_stress",
            family="conformational_modes",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=True,
            hyperparameters={
                "method": "Mitternacht_2011_Clarke_2016_STRESS",
                "anm_cutoff_A": self.anm_cutoff_A,
                "n_modes": self.n_modes,
                "mc_n_beads": 4,
                "mc_n_trials": self.n_trials,
                "mc_n_steps": self.n_steps,
                "uses_force_field": False,
                "emits_connectivity_matrix": False,
                "r3_native": True,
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
        del graph, orthosteric_keys
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n < 4:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[0.0] * n,
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        canon = canonicalize_se3_structure(structure)
        order, inv_order = canonical_permutation(keys)
        ca_c = np.asarray(canon.ca_coords, dtype=np.float64)[order]
        scores_c = compute_binding_leverage_scores(
            ca_c,
            anm_cutoff_A=self.anm_cutoff_A,
            n_modes=self.n_modes,
            n_trials=self.n_trials,
            n_steps=self.n_steps,
            seed=seed,
        )
        scores = scores_c[inv_order]
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


__all__ = [
    "BindingLeverageSolver",
    "compute_binding_leverage_scores",
]
