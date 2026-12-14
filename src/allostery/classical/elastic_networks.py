"""Classical Elastic Network Model (ENM) & Normal Mode Analysis (NMA) Baselines.

Implements Track A (Fixed-Graph Parity on canonical ``GraphBundle``) and Track B-Physics
(ProDy ANM/ESSA, closed-form SBSMMA, EnCoM/NRGTEN, Bio3D NMA-CNA, and Analytical GNM
Transfer Entropy) solvers conforming strictly to ``evalpipe.contract.AllostericSolver``:

Track A:
- ``ENMPRSTrackASolver`` / ``ENMPRSTrackADetrendedSolver`` (isotropic GNM PRS)
- ``ESSATrackASolver`` (Kaynak et al. 2020 unconditioned local crowding z-score)

Track B-Physics:
- ``ENMPRSANMSolver`` / ``ENMPRSANMDetrendedSolver`` (ProDy 3D ANM, r_c=15 A, R3 Native)
- ``ESSAProDySolver`` (``prody.ESSA``, r_c=10 A, m=10, explicit R3 fallback to ``ESSATrackASolver``)
- ``SBSMMASolver`` (Guarnera & Berezovsky 2016 harmonic Cα clamping, 25 A Hinsen 2000 Hessian,
  11 A local potential, signed ``+delta_h``, R3 Native)
- ``EnCoMSolver`` (Frappier & Najmanovich 2014 NRGTEN atom-type contact ENM)
- ``Bio3DNMACNASolver`` (Skjaerven 2014 / Grant 2006 Bio3D Cα NMA-DCCM-CNA)
- ``GNMTransferEntropySolver`` (Hacisuleyman & Erman 2017 / Fasshauer 2026 Analytical GNM Transfer Entropy)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from allostery.classical._shared import (
    biophys_python_path,
    build_anm_hessian,
    build_pdb_residue_lookup,
    canonical_permutation,
    canonicalize_se3_structure,
    compute_laplacian_pinv,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
    lowest_nonzero_modes,
    r_bio3d_rscript_path,
    resolve_orthosteric_indices,
    write_cleaned_pdb,
)
from allostery.classical.graph_diffusion import (
    _aggregate_seed_scores,
    _clean_symmetric_weights,
)
from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

# ---------------------------------------------------------------------------
# 1. Track A: Isotropic GNM Perturbation Response Scanning (PRS)
# ---------------------------------------------------------------------------


def _compute_enm_prs_track_a(
    structure: CleanedStructure,
    graph: GraphBundle,
    orthosteric_keys: Sequence[str],
    *,
    detrend: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    keys = [r.key for r in structure.residues]
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    W_sym = _clean_symmetric_weights(graph.weight_matrix)
    G = compute_laplacian_pinv(W_sym, keys=keys)

    # Isotropic GNM perturbation response: P_ij = (G_ij)^2
    P = G * G
    P = 0.5 * (P + P.T)

    # Row-normalized PRS matrix (General et al. 2014 / ProDy convention)
    diag_P = np.diag(P)
    P_norm = np.where(
        diag_P[:, None] > 1e-12,
        P / np.where(diag_P[:, None] > 1e-12, diag_P[:, None], 1.0),
        0.0,
    )

    C = P.copy()
    np.fill_diagonal(C, 0.0)

    ortho_idx = resolve_orthosteric_indices(structure, orthosteric_keys)
    # Effector direction prs_mat[j, ortho] = P[j, ortho] / P[j, j]: residues j modulating orthosteric site
    scores = _aggregate_seed_scores(P_norm, ortho_idx, source_is_row=False)

    if detrend:
        scores = isotonic_distance_detrend_scores(scores, structure.ca_dmat, ortho_idx)
        C = isotonic_distance_detrend_matrix(C, structure.ca_dmat)

    return scores, C


class ENMPRSTrackASolver:
    """Isotropic GNM Perturbation Response Scanning on canonical ``GraphBundle`` (Track A)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="enm_prs_track_a",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "row_normalized": True,
                "direction": "effectors_j_to_ortho",
                "detrended": False,
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        scores, C = _compute_enm_prs_track_a(
            structure, graph, orthosteric_keys, detrend=False
        )
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


class ENMPRSTrackADetrendedSolver:
    """Distance-detrended PAVA companion to ``ENMPRSTrackASolver`` (Track A)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="enm_prs_track_a_detrended",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "row_normalized": True,
                "direction": "effectors_j_to_ortho",
                "detrended": True,
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        scores, C = _compute_enm_prs_track_a(
            structure, graph, orthosteric_keys, detrend=True
        )
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 2. Track A: ESSA Unconditioned Local Crowding Z-Score (Kaynak et al. 2020)
# ---------------------------------------------------------------------------


class ESSATrackASolver:
    """Kaynak et al. (2020) first-order Rayleigh-Schrodinger strain surrogate on canonical graph (Track A)."""

    def __init__(self, n_modes: int = 10, zero_tol: float = 1e-8) -> None:
        self.n_modes = int(n_modes)
        self.zero_tol = float(zero_tol)
        self.metadata = SolverMetadata(
            solver_name="essa_track_a",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=False,
            uses_custom_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "n_modes": self.n_modes,
                "surrogate": "first_order_rayleigh_schrodinger_strain",
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n <= 1:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[0.0] * n,
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        order, inv_order = canonical_permutation(keys)
        W_sym = _clean_symmetric_weights(graph.weight_matrix)
        W_c = W_sym[np.ix_(order, order)]
        deg = np.sum(W_c, axis=1)
        L_c = np.diag(deg) - W_c

        eigvals, eigvecs = eigh(L_c)
        max_eig = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
        tol = max(self.zero_tol, self.zero_tol * max_eig)
        nz_idx = np.where(eigvals > tol)[0]

        if nz_idx.size == 0:
            scores = np.zeros(n, dtype=np.float64)
        else:
            sel = nz_idx[: min(self.n_modes, nz_idx.size)]
            # First-order relative frequency shift under local edge stiffening at residue i:
            # Delta lambda_k(i) / lambda_k = sum_j W_ij (u_{k,i} - u_{k,j})^2 / lambda_k
            # Vectorized identity: sum_j W_ij (u_i - u_j)^2 = d_i u_i^2 - 2 u_i (W u)_i + (W u^2)_i
            U = eigvecs[:, sel]  # (N, m)
            lams = eigvals[sel]  # (m,)
            U2 = U * U
            strain = deg[:, None] * U2 - 2.0 * U * (W_c @ U) + (W_c @ U2)
            rel_shift = np.maximum(0.0, strain) / lams[None, :]
            raw_c = np.mean(rel_shift, axis=1)
            std_val = float(np.std(raw_c))
            if std_val > 1e-12:
                z_c = (raw_c - float(np.mean(raw_c))) / std_val
            else:
                z_c = np.zeros(n, dtype=np.float64)
            scores = z_c[inv_order]

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 3. Track B-Physics: Official ProDy 3D ANM PRS (R3 Native)
# ---------------------------------------------------------------------------

_PRODY_ANM_PRS_SCRIPT = r"""
import sys
import numpy as np
import scipy.linalg as _sla

_orig_eigh = _sla.eigh
def _compat_eigh(a, *args, turbo=None, eigvals=None, **kwargs):
    if eigvals is not None and "subset_by_index" not in kwargs:
        kwargs["subset_by_index"] = eigvals
    return _orig_eigh(a, *args, **kwargs)
_sla.eigh = _compat_eigh

import prody
import prody.dynamics.gnm as _pgnm

_orig_bk = _pgnm.GNMBase.buildKirchhoff
def _compat_bk(self, coords, cutoff=10.0, gamma=1.0, **kwargs):
    kwargs["kdtree"] = False
    return _orig_bk(self, coords, cutoff=cutoff, gamma=gamma, **kwargs)
_pgnm.GNMBase.buildKirchhoff = _compat_bk

prody.confProDy(verbosity="none")

coords_npy = sys.argv[1]
cutoff = float(sys.argv[2])
out_npz = sys.argv[3]

coords = np.load(coords_npy)
n = coords.shape[0]
anm = prody.ANM("target")
anm.buildHessian(coords, cutoff=cutoff)
anm.calcModes(n_modes="all")

prs_mat, effectiveness, sensitivity = prody.calcPerturbResponse(anm)
prs_mat = np.asarray(prs_mat, dtype=np.float64)

# Compute exact symmetric unnormalized 3x3-block Frobenius squared response P_ij = ||G_ij||_F^2
cov = np.asarray(anm.getCovariance(), dtype=np.float64)
cov_blocks = cov.reshape(n, 3, n, 3)
P_sym = np.einsum("iajb,iajb->ij", cov_blocks, cov_blocks)
P_sym = 0.5 * (P_sym + P_sym.T)
np.fill_diagonal(P_sym, 0.0)

np.savez(out_npz, prs_mat=prs_mat, P_sym=P_sym)
"""


def _compute_enm_prs_anm(
    structure: CleanedStructure,
    orthosteric_keys: Sequence[str],
    *,
    cutoff: float = 15.0,
    timeout_sec: float = 900.0,
    detrend: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    keys = [r.key for r in structure.residues]
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    py_exe = biophys_python_path()
    if not py_exe.exists():
        raise FileNotFoundError(
            f"Biophys Python environment not found at {py_exe}. "
            "Install ProDy in .tools/envs/biophys before running ENMPRSANMSolver."
        )

    order, inv_order = canonical_permutation(keys)
    coords_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]

    with tempfile.TemporaryDirectory(prefix="prody_anm_") as tmpdir:
        tmp = Path(tmpdir)
        coords_npy = tmp / "coords.npy"
        out_npz = tmp / "prs_out.npz"
        worker_py = tmp / "run_anm_prs.py"

        np.save(coords_npy, coords_c)
        worker_py.write_text(_PRODY_ANM_PRS_SCRIPT, encoding="utf-8")

        proc = subprocess.run(
            [str(py_exe), str(worker_py), str(coords_npy), str(cutoff), str(out_npz)],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not out_npz.exists():
            raise RuntimeError(
                f"ProDy ANM PRS subprocess failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )

        data = np.load(out_npz)
        prs_c = np.asarray(data["prs_mat"], dtype=np.float64)
        P_sym_c = np.asarray(data["P_sym"], dtype=np.float64)

    prs_mat = prs_c[np.ix_(inv_order, inv_order)]
    C = P_sym_c[np.ix_(inv_order, inv_order)]
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 0.0)

    ortho_idx = resolve_orthosteric_indices(structure, orthosteric_keys)
    # Effector direction prs_mat[j, ortho] = P[j, ortho] / P[j, j]: residues j modulating orthosteric site
    scores = _aggregate_seed_scores(prs_mat, ortho_idx, source_is_row=False)

    if detrend:
        scores = isotonic_distance_detrend_scores(scores, structure.ca_dmat, ortho_idx)
        C = isotonic_distance_detrend_matrix(C, structure.ca_dmat)

    return scores, C


class ENMPRSANMSolver:
    """Official ``ProDy`` 3D ANM (r_c=15 A) Perturbation Response Scanning solver (Track B, R3 Native)."""

    def __init__(self, cutoff: float = 15.0, timeout_sec: float = 900.0) -> None:
        self.cutoff = float(cutoff)
        self.timeout_sec = float(timeout_sec)
        self.metadata = SolverMetadata(
            solver_name="enm_prs_anm",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "backend": "prody.ANM",
                "cutoff_A": self.cutoff,
                "direction": "effectors_j_to_ortho",
                "r3_native": True,
                "detrended": False,
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del graph, seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        scores, C = _compute_enm_prs_anm(
            structure,
            orthosteric_keys,
            cutoff=self.cutoff,
            timeout_sec=self.timeout_sec,
            detrend=False,
        )
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


class ENMPRSANMDetrendedSolver:
    """Distance-detrended PAVA companion to ``ENMPRSANMSolver`` (Track B, R3 Native)."""

    def __init__(self, cutoff: float = 15.0, timeout_sec: float = 900.0) -> None:
        self.cutoff = float(cutoff)
        self.timeout_sec = float(timeout_sec)
        self.metadata = SolverMetadata(
            solver_name="enm_prs_anm_detrended",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "backend": "prody.ANM",
                "cutoff_A": self.cutoff,
                "direction": "effectors_j_to_ortho",
                "r3_native": True,
                "detrended": True,
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del graph, seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        scores, C = _compute_enm_prs_anm(
            structure,
            orthosteric_keys,
            cutoff=self.cutoff,
            timeout_sec=self.timeout_sec,
            detrend=True,
        )
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 4. Track B-Physics: Official ProDy ESSA (r_c=10 A, m=10, R3 Fallback)
# ---------------------------------------------------------------------------

_PRODY_ESSA_SCRIPT = r"""
import sys
import numpy as np
import scipy.linalg as _sla

_orig_eigh = _sla.eigh
def _compat_eigh(a, *args, turbo=None, eigvals=None, **kwargs):
    if eigvals is not None and "subset_by_index" not in kwargs:
        kwargs["subset_by_index"] = eigvals
    return _orig_eigh(a, *args, **kwargs)
_sla.eigh = _compat_eigh

import prody
import prody.dynamics.gnm as _pgnm

_orig_bk = _pgnm.GNMBase.buildKirchhoff
def _compat_bk(self, coords, cutoff=10.0, gamma=1.0, **kwargs):
    kwargs["kdtree"] = False
    return _orig_bk(self, coords, cutoff=cutoff, gamma=gamma, **kwargs)
_pgnm.GNMBase.buildKirchhoff = _compat_bk

prody.confProDy(verbosity="none")

in_npz = sys.argv[1]
cutoff = float(sys.argv[2])
n_modes = int(sys.argv[3])
out_npy = sys.argv[4]

data = np.load(in_npz, allow_pickle=True)
coords = np.asarray(data["coords"], dtype=np.float64)
names = [str(x) for x in data["names"]]
elements = [str(x) for x in data["elements"]]
resnames = [str(x) for x in data["resnames"]]
resnums = np.asarray(data["resnums"], dtype=np.int64)
chids = [str(x) for x in data["chids"]]
n_atoms = coords.shape[0]

ag = prody.AtomGroup("target")
ag.setCoords(coords)
ag.setNames(names)
ag.setResnames(resnames)
ag.setResnums(resnums)
ag.setChids(chids)
ag.setElements(elements)
ag.setFlags("hetatm", np.zeros(n_atoms, dtype=bool))

essa = prody.ESSA()
essa.setSystem(ag, lowmem=False)
essa.scanResidues(n_modes=n_modes, enm="gnm", cutoff=cutoff)
zscores = np.asarray(essa.getESSAZscores(), dtype=np.float64).ravel()
zscores = np.where(np.isfinite(zscores), zscores, 0.0)
np.save(out_npy, zscores)
"""


class ESSAProDySolver:
    """Official ``prody.ESSA`` (r_c=10 A, m=10) unconditioned solver (Track B, R3 fallback to Track A)."""

    def __init__(
        self,
        cutoff: float = 10.0,
        n_modes: int = 10,
        timeout_sec: float = 900.0,
    ) -> None:
        self.cutoff = float(cutoff)
        self.n_modes = int(n_modes)
        self.timeout_sec = float(timeout_sec)
        self._cache: dict[tuple[object, ...], list[float]] = {}
        self.metadata = SolverMetadata(
            solver_name="essa_prody",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "backend": "prody.ESSA",
                "cutoff_A": self.cutoff,
                "n_modes": self.n_modes,
                "r3_native": False,
                "r3_fallback": "essa_track_a",
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n <= 1:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[0.0] * n,
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        # Tier R3 (Cα-only) or structures without side-chain heavy atoms cannot run ProDy ESSA
        # Schur-complement crowding (sliceAtoms raises ValueError) -> explicit fallback to ESSATrackASolver
        has_non_ca_heavy = any(
            any(str(aname).strip().upper() != "CA" for aname, _el, _xyz in atoms)
            for atoms in structure.heavy_atoms_by_idx
        )
        if structure.resolution_tier == ResolutionTier.R3 or not has_non_ca_heavy:
            fallback_out = ESSATrackASolver(n_modes=self.n_modes).solve(
                structure, graph, orthosteric_keys, seed=seed
            )
            r3_meta = self.metadata.model_copy(
                update={
                    "hyperparameters": {
                        **self.metadata.hyperparameters,
                        "r3_fallback_triggered": True,
                    }
                }
            )
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=fallback_out.residue_keys,
                residue_scores=fallback_out.residue_scores,
                connectivity_matrix=None,
                metadata=r3_meta,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        # In-memory cache keyed on exact structure identity (coordinates, keys, tier, heavy-atom counts)
        # so identical-structure N1/N2 graph-rewiring null replicates reuse exact deterministic z-scores
        # while SE(3) transforms, permutations, and R1->R3 degradations always recompute fresh.
        ca_hash = hashlib.sha256(
            np.ascontiguousarray(structure.ca_coords, dtype=np.float64).tobytes()
        ).hexdigest()
        atom_counts = tuple(len(atoms) for atoms in structure.heavy_atoms_by_idx)
        cache_key = (
            structure.pdb_id,
            structure.resolution_tier.value,
            self.cutoff,
            self.n_modes,
            tuple(keys),
            ca_hash,
            atom_counts,
        )
        cached_scores = self._cache.get(cache_key)
        if cached_scores is not None:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=list(cached_scores),
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        py_exe = biophys_python_path()
        if not py_exe.exists():
            raise FileNotFoundError(
                f"Biophys Python environment not found at {py_exe}. "
                "Install ProDy in .tools/envs/biophys before running ESSAProDySolver."
            )

        order, inv_order = canonical_permutation(keys)
        atom_coords: list[np.ndarray] = []
        atom_names: list[str] = []
        atom_elems: list[str] = []
        atom_resnames: list[str] = []
        atom_resnums: list[int] = []
        atom_chids: list[str] = []

        for canon_pos, orig_idx_np in enumerate(order):
            orig_idx = int(orig_idx_np)
            res = structure.residues[orig_idx]
            atoms = list(structure.heavy_atoms_by_idx[orig_idx])
            if not atoms:
                atoms = [("CA", "C", np.asarray(structure.ca_coords[orig_idx], dtype=np.float64))]
            atoms.sort(key=lambda item: item[0])
            for aname, elem, xyz in atoms:
                atom_coords.append(np.asarray(xyz, dtype=np.float64))
                atom_names.append(str(aname))
                atom_elems.append(str(elem or aname[:1]).upper())
                atom_resnames.append(res.comp)
                atom_resnums.append(canon_pos + 1)
                atom_chids.append("A")

        with tempfile.TemporaryDirectory(prefix="prody_essa_") as tmpdir:
            tmp = Path(tmpdir)
            in_npz = tmp / "essa_system.npz"
            out_npy = tmp / "essa_zscores.npy"
            worker_py = tmp / "run_essa.py"

            np.savez(
                in_npz,
                coords=np.asarray(atom_coords, dtype=np.float64),
                names=np.asarray(atom_names, dtype=object),
                elements=np.asarray(atom_elems, dtype=object),
                resnames=np.asarray(atom_resnames, dtype=object),
                resnums=np.asarray(atom_resnums, dtype=np.int64),
                chids=np.asarray(atom_chids, dtype=object),
            )
            worker_py.write_text(_PRODY_ESSA_SCRIPT, encoding="utf-8")

            proc = subprocess.run(
                [
                    str(py_exe),
                    str(worker_py),
                    str(in_npz),
                    str(self.cutoff),
                    str(self.n_modes),
                    str(out_npy),
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            if proc.returncode != 0 or not out_npy.exists():
                raise RuntimeError(
                    f"ProDy ESSA subprocess failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )

            z_c = np.asarray(np.load(out_npy), dtype=np.float64).ravel()
            if z_c.size != n:
                raise RuntimeError(
                    f"ProDy ESSA returned {z_c.size} scores for {n} residues."
                )

        scores_list = [float(x) for x in z_c[inv_order]]
        self._cache[cache_key] = scores_list
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=list(scores_list),
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 5. Track B-Physics: SBSMMA Closed-Form Harmonic Cα Clamping (R3 Native)
# ---------------------------------------------------------------------------


def _build_sbsmma_hessian(
    coords: np.ndarray,
    dmat: np.ndarray,
    k_mat: np.ndarray,
) -> np.ndarray:
    """Assemble the exact 3N x 3N anisotropic harmonic Hessian from spring matrix ``k_mat``."""
    return build_anm_hessian(coords, dmat, k_mat)


def _lowest_nonzero_modes(
    H: np.ndarray,
    n_modes: int,
    n_components: int,
    zero_tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the lowest ``n_modes`` non-zero eigenmodes ``(eigvals, eigvecs)`` of 3N x 3N ``H``."""
    return lowest_nonzero_modes(H, n_modes, n_components, zero_tol=zero_tol)


def _sbsmma_local_potentials(
    eigvecs: np.ndarray,
    nbr_i: np.ndarray,
    nbr_j: np.ndarray,
    n: int,
) -> np.ndarray:
    """Compute per-residue local mode potential ``eps_{m, i}`` for Guarnera & Berezovsky (2016) Eq. (11)."""
    m = eigvecs.shape[1]
    pot = np.zeros((n, m), dtype=np.float64)
    if m == 0 or nbr_i.size == 0:
        return pot

    # Reshape eigenvectors to (N, 3, m)
    E = eigvecs.reshape(n, 3, m)
    # Pairwise displacement norm squared in each orthonormal mode: ||e_{m, i} - e_{m, j}||^2 (Eq. 11)
    delta = E[nbr_i] - E[nbr_j]  # (E_pairs, 3, m)
    sq_norm = np.sum(delta * delta, axis=1)  # (E_pairs, m)

    np.add.at(pot, nbr_i, sq_norm)
    np.add.at(pot, nbr_j, sq_norm)
    return pot


class SBSMMASolver:
    """Guarnera & Berezovsky (2016) closed-form SBSMMA harmonic Cα clamping solver (Track B, R3 Native).

    Matches Guarnera & Berezovsky (2016) Eq. (7), (9), (11), (16) and official ``AlloLab.ipynb``:
    - 25.0 A global Hessian cutoff with Hinsen (2000) force constants
      (``430000 * d_nm - 119500`` for ``d < 4 A``, ``128 / d_nm^6`` for ``4 <= d <= 25 A``).
    - 11.0 A local neighborhood cutoff for per-residue allosteric potential ``eps_{m, i}``.
    - Signed allosteric modulation ``delta_h_i = delta_g_i - <delta_g>`` where positive
      ``delta_h_i > 0`` measures configurational work exerted on distal allosteric sites.
    """

    def __init__(
        self,
        d0_A: float = 4.0,
        hessian_cutoff_A: float = 25.0,
        local_pot_cutoff_A: float = 11.0,
        alpha: float = 100.0,
        n_modes: int = 10,
        kT: float = 0.6,
    ) -> None:
        self.d0_A = float(d0_A)
        self.hessian_cutoff_A = float(hessian_cutoff_A)
        self.local_pot_cutoff_A = float(local_pot_cutoff_A)
        self.alpha = float(alpha)
        self.n_modes = int(n_modes)
        self.kT = float(kT)
        self.metadata = SolverMetadata(
            solver_name="sbsmma",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "d0_A": self.d0_A,
                "hessian_cutoff_A": self.hessian_cutoff_A,
                "local_pot_cutoff_A": self.local_pot_cutoff_A,
                "force_field": "hinsen_2000",
                "alpha": self.alpha,
                "n_modes": self.n_modes,
                "kT": self.kT,
                "signed_delta_h": True,
                "r3_native": True,
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del graph, seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n <= 3:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[0.0] * n,
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        order, inv_order = canonical_permutation(keys)
        coords_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]
        dmat_c = np.asarray(structure.ca_dmat, dtype=np.float64)[np.ix_(order, order)]

        # Hinsen (2000) / AlloLab.ipynb global Cα Hessian force constants (d <= 25.0 A)
        hess_mask = (dmat_c > 0.0) & (dmat_c <= self.hessian_cutoff_A)
        safe_d = np.where(hess_mask, np.maximum(dmat_c, 1.0), 1.0)
        d_nm = safe_d / 10.0
        d0_nm = self.d0_A / 10.0
        k0 = np.where(
            hess_mask,
            np.where(
                d_nm < d0_nm,
                np.maximum(1.0, 430000.0 * d_nm - 119500.0),
                128.0 / (d_nm**6),
            ),
            0.0,
        )
        k0 = 0.5 * (k0 + k0.T)
        np.fill_diagonal(k0, 0.0)

        n_comp, _ = connected_components(csr_matrix(k0 > 0.0), directed=False)

        # Clamped (orthosteric ligand-bound) spring matrix: add alpha * k0 on orthosteric pairs
        ortho_orig = resolve_orthosteric_indices(structure, orthosteric_keys)
        ortho_c = sorted(int(inv_order[i]) for i in ortho_orig)
        k_bound = k0.copy()
        if ortho_c:
            ortho_arr = np.asarray(ortho_c, dtype=np.int64)
            sub_k = k0[np.ix_(ortho_arr, ortho_arr)]
            if np.any(sub_k > 0.0):
                # Clamp intra-site orthosteric springs (AlloLab HarmRestraintSite)
                k_bound[np.ix_(ortho_arr, ortho_arr)] += self.alpha * sub_k
            else:
                # Fallback for single-residue or sparse orthosteric seed: stiffen incident springs
                for o in ortho_c:
                    k_bound[o, :] += self.alpha * k0[o, :]
                    k_bound[:, o] += self.alpha * k0[:, o]
            np.fill_diagonal(k_bound, 0.0)

        H_free = _build_sbsmma_hessian(coords_c, dmat_c, k0)
        H_bound = _build_sbsmma_hessian(coords_c, dmat_c, k_bound)

        ev_f, vec_f = _lowest_nonzero_modes(H_free, self.n_modes, int(n_comp))
        ev_b, vec_b = _lowest_nonzero_modes(H_bound, self.n_modes, int(n_comp))
        m_common = min(ev_f.size, ev_b.size)

        if m_common == 0:
            scores = np.zeros(n, dtype=np.float64)
        else:
            # Local neighborhood cutoff d_c = 11.0 A (Eq. 9) for allosteric potential eps_{m, i}
            local_mask = (dmat_c > 0.0) & (dmat_c <= self.local_pot_cutoff_A)
            nbr_i, nbr_j = np.where(np.triu(local_mask, k=1))
            pot_f = _sbsmma_local_potentials(vec_f[:, :m_common], nbr_i, nbr_j, n)
            pot_b = _sbsmma_local_potentials(vec_b[:, :m_common], nbr_i, nbr_j, n)

            eps = 1e-12
            # Guarnera & Berezovsky (2016) Eq. (16): delta_g_i = 0.5 * kT * sum_m log(pot_bound / pot_free)
            delta_g = 0.5 * self.kT * np.sum(np.log((pot_b + eps) / (pot_f + eps)), axis=1)
            # Signed allosteric modulation Delta h_i = Delta g_i - <Delta g> (positive = work on distal site)
            delta_h = delta_g - float(np.mean(delta_g))
            scores_c = np.where(np.isfinite(delta_h), delta_h, 0.0)
            scores = scores_c[inv_order]

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )

_RNUM_ICODE_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")

def parse_nrgten_output_json(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
    ortho_idx: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map NRGTEN EnCoM/ANM JSON output bijectively to ``(scores, coupling_matrix)``."""
    lookup = build_pdb_residue_lookup(residue_map)
    labels: list[str] = list(payload.get("mass_labels", []))
    bfactors_raw = np.asarray(payload.get("bfactors", []), dtype=np.float64)
    corr_raw = np.asarray(payload.get("corr_matrix", []), dtype=np.float64)

    # Map each NRGTEN mass label (e.g. "HIS.CA|26|A|1" or "HIS.CA|26A|A|1") -> orig_idx
    mass_to_orig: list[int | None] = []
    for lbl in labels:
        parts = str(lbl).split("|")
        if len(parts) < 3:
            mass_to_orig.append(None)
            continue
        res_part = parts[1].strip()
        chain = parts[2].strip()
        m = _RNUM_ICODE_RE.match(res_part)
        if m is None:
            mass_to_orig.append(None)
            continue
        resseq = int(m.group(1))
        icode = m.group(2)
        orig_idx = lookup.get((chain, resseq, icode))
        if orig_idx is None:
            orig_idx = lookup.get((chain, resseq, ""))
        mass_to_orig.append(orig_idx)

    # Map bfactors and correlation matrix onto canonical [0..n_residues-1]
    bf_mapped = np.zeros(n_residues, dtype=np.float64)
    bf_counts = np.zeros(n_residues, dtype=np.float64)
    for k, orig_idx in enumerate(mass_to_orig):
        if orig_idx is not None and k < bfactors_raw.size and math.isfinite(float(bfactors_raw[k])):
            bf_mapped[orig_idx] += float(bfactors_raw[k])
            bf_counts[orig_idx] += 1.0
    nz = bf_counts > 0.0
    bf_mapped[nz] /= bf_counts[nz]

    corr_mapped = np.zeros((n_residues, n_residues), dtype=np.float64)
    if corr_raw.ndim == 2 and corr_raw.shape[0] == len(mass_to_orig) and corr_raw.shape[1] == len(mass_to_orig):
        valid_pairs = [(k, idx) for k, idx in enumerate(mass_to_orig) if idx is not None]
        if valid_pairs:
            k_arr = np.asarray([k for k, _ in valid_pairs], dtype=np.int64)
            o_arr = np.asarray([idx for _, idx in valid_pairs], dtype=np.int64)
            sub = np.abs(corr_raw[np.ix_(k_arr, k_arr)])
            sub = np.where(np.isfinite(sub), sub, 0.0)
            # Average if multiple masses ever map to same residue (standard CA-only is 1-to-1)
            counts_mat = np.zeros((n_residues, n_residues), dtype=np.float64)
            np.add.at(corr_mapped, (o_arr[:, None], o_arr[None, :]), sub)
            np.add.at(counts_mat, (o_arr[:, None], o_arr[None, :]), 1.0)
            nz_mat = counts_mat > 0.0
            corr_mapped[nz_mat] /= counts_mat[nz_mat]
            corr_mapped = 0.5 * (corr_mapped + corr_mapped.T)

    valid_ortho = [int(i) for i in ortho_idx if 0 <= int(i) < n_residues]
    if valid_ortho and float(np.max(corr_mapped)) > 0.0:
        scores = np.mean(corr_mapped[:, valid_ortho], axis=1)
    else:
        scores = bf_mapped

    scores = np.where(np.isfinite(scores), scores, 0.0)
    corr_mapped = np.where(np.isfinite(corr_mapped), corr_mapped, 0.0)
    return scores, corr_mapped



def parse_bio3d_output_json(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
    ortho_idx: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map Bio3D NMA-DCCM-CNA JSON output bijectively to ``(scores, abs_dccm)``."""
    lookup = build_pdb_residue_lookup(residue_map)
    ca_records: list[dict[str, Any]] = list(payload.get("ca_residues", []))
    cij_raw = np.asarray(payload.get("cij", []), dtype=np.float64)
    cna_comm_raw = np.asarray(payload.get("cna_comm", []), dtype=np.float64)
    cna_centrality_raw = np.asarray(payload.get("cna_centrality", []), dtype=np.float64)

    ca_to_orig: list[int | None] = []
    for rec in ca_records:
        chain = str(rec.get("chain", "")).strip()
        try:
            resseq = int(rec.get("resno", 0))
        except (TypeError, ValueError):
            ca_to_orig.append(None)
            continue
        icode = str(rec.get("insert", "") or "").strip()
        orig_idx = lookup.get((chain, resseq, icode))
        if orig_idx is None:
            orig_idx = lookup.get((chain, resseq, ""))
        ca_to_orig.append(orig_idx)

    m = len(ca_to_orig)
    abs_dccm = np.zeros((n_residues, n_residues), dtype=np.float64)
    valid_pairs = [(k, idx) for k, idx in enumerate(ca_to_orig) if idx is not None]
    if valid_pairs and cij_raw.ndim == 2 and cij_raw.shape == (m, m):
        k_arr = np.asarray([k for k, _ in valid_pairs], dtype=np.int64)
        o_arr = np.asarray([idx for _, idx in valid_pairs], dtype=np.int64)
        sub = np.abs(cij_raw[np.ix_(k_arr, k_arr)])
        sub = np.where(np.isfinite(sub), sub, 0.0)
        abs_dccm[np.ix_(o_arr, o_arr)] = sub
        abs_dccm = 0.5 * (abs_dccm + abs_dccm.T)

    scores = np.zeros(n_residues, dtype=np.float64)
    valid_ortho = [int(i) for i in ortho_idx if 0 <= int(i) < n_residues]
    if valid_ortho and cna_comm_raw.size == m:
        for k, orig_idx in valid_pairs:
            val = float(cna_comm_raw[k])
            if math.isfinite(val):
                scores[orig_idx] = val
    elif valid_ortho and float(np.max(abs_dccm)) > 0.0:
        scores = np.mean(abs_dccm[:, valid_ortho], axis=1)
    elif cna_centrality_raw.size == m:
        for k, orig_idx in valid_pairs:
            val = float(cna_centrality_raw[k])
            if math.isfinite(val):
                scores[orig_idx] = val

    scores = np.where(np.isfinite(scores), scores, 0.0)
    abs_dccm = np.where(np.isfinite(abs_dccm), abs_dccm, 0.0)
    return scores, abs_dccm



# ---------------------------------------------------------------------------
# Solver 1: EnCoMSolver (nrgten, MIT)
# ---------------------------------------------------------------------------

_NRGTEN_RUNNER_SCRIPT = """
import json
import sys
import numpy as np

pdb_path = sys.argv[1]
out_json = sys.argv[2]
use_anm_fallback = sys.argv[3] == "1"

if use_anm_fallback:
    from nrgten.anm import ANM
    model = ANM(pdb_path, cut=15.0)
else:
    from nrgten.encom import ENCoM
    model = ENCoM(pdb_path)

bfactors = np.asarray(model.compute_bfactors(), dtype=np.float64)
labels = list(model.get_mass_labels())
eigvals = np.asarray(model.eigvals, dtype=np.float64)
eigvecs = np.asarray(model.eigvecs, dtype=np.float64)
n = len(labels)

# Exact EnCoM/ANM Cartesian covariance trace G_ij = sum_{m>=6} (u_mi . u_mj) / lambda_m
G = np.zeros((n, n), dtype=np.float64)
for m in range(6, len(eigvals)):
    lam = float(eigvals[m])
    if lam <= 1e-8 or not np.isfinite(lam):
        continue
    vec = eigvecs[m].reshape(n, 3)
    G += (vec @ vec.T) / lam

diag = np.diag(G)
denom = np.sqrt(np.outer(np.maximum(diag, 0.0), np.maximum(diag, 0.0)))
corr = np.where(denom > 1e-12, G / np.where(denom > 1e-12, denom, 1.0), 0.0)
corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
s_vib = float(model.compute_vib_entropy(beta=1.0))

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(
        {
            "mass_labels": labels,
            "bfactors": bfactors.tolist(),
            "corr_matrix": corr.tolist(),
            "s_vib": s_vib,
            "used_anm_fallback": use_anm_fallback,
        },
        fh,
    )
"""


class EnCoMSolver:
    """EnCoM / NRGTEN atom-type contact ENM (Frappier & Najmanovich 2014)."""

    def __init__(
        self,
        *,
        biophys_python: Path | None = None,
        timeout_sec: float = 900.0,
    ) -> None:
        self._biophys_python = biophys_python
        self._timeout_sec = float(timeout_sec)
        self.metadata = SolverMetadata(
            solver_name="encom_nrgten",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "nrgten (ENCoM 1.2.9)",
                "potential": "V1+V2+V3+V4 (pyvcon atom-type Voronoi contact surface area)",
                "scoring": "mean_abs_encom_normal_mode_cross_correlation_to_orthosteric_site",
                "r3_fallback": "nrgten.anm.ANM(cut=15.0)",
                "uses_force_field": False,
                "emits_connectivity_matrix": True,
                "r3_compatible": True,
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del graph, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        py_exe = self._biophys_python if self._biophys_python is not None else biophys_python_path()
        if not py_exe.exists():
            raise FileNotFoundError(f"Biophys Python interpreter not found at {py_exe}")

        use_anm_fallback = structure.resolution_tier == ResolutionTier.R3
        ortho_idx = resolve_orthosteric_indices(structure, orthosteric_keys)
        canon = canonicalize_se3_structure(structure)

        with tempfile.TemporaryDirectory(prefix="encom_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            out_json = tmp / "encom_out.json"
            residue_map = write_cleaned_pdb(canon, pdb_path)

            proc = subprocess.run(
                [str(py_exe), "-c", _NRGTEN_RUNNER_SCRIPT, str(pdb_path), str(out_json), "1" if use_anm_fallback else "0"],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"nrgten ENCoM failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[:400]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores, corr_mat = parse_nrgten_output_json(payload, residue_map, n, ortho_idx)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=corr_mat.tolist(),
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )



# ---------------------------------------------------------------------------
# Solver 5: Bio3DNMACNASolver (bio3d R package, GPL-2.0+)
# ---------------------------------------------------------------------------

_BIO3D_RUNNER_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
pdb_path <- args[1]
out_json <- args[2]
ortho_csv <- args[3]

suppressPackageStartupMessages({
  library(bio3d)
  library(igraph)
})

pdb <- read.pdb(pdb_path)
modes <- nma(pdb, ff = "calpha")
cij <- dccm(modes)
ca_df <- pdb$atom[pdb$calpha, c("chain", "resno", "insert"), drop = FALSE]
n <- nrow(ca_df)

# Build Girvan-Newman CNA network with graceful cutoff fallback for sparse correlation matrices
net <- NULL
for (cut_val in c(0.4, 0.25, 0.1, 0.0)) {
  cand <- tryCatch(cna(cij, cutoff.cij = cut_val, cluster.method = "btwn"), error = function(e) NULL)
  if (!is.null(cand) && !is.null(cand$network) && igraph::ecount(cand$network) > 0) {
    net <- cand
    break
  }
}

# Parse 1-based orthosteric indices (if supplied)
ortho_idx <- integer(0)
if (nzchar(ortho_csv)) {
  ortho_idx <- as.integer(strsplit(ortho_csv, ",")[[1]])
  ortho_idx <- ortho_idx[!is.na(ortho_idx) & ortho_idx >= 1 & ortho_idx <= n]
}

abs_cij <- abs(cij)
abs_cij[!is.finite(abs_cij)] <- 0.0

cna_comm <- numeric(n)
cna_cent <- numeric(n)

if (!is.null(net) && !is.null(net$network) && igraph::vcount(net$network) == n) {
  g <- net$network
  w <- igraph::E(g)$weight
  if (is.null(w) || length(w) == 0) {
    w <- rep(1.0, igraph::ecount(g))
  }
  w <- pmax(as.numeric(w), 1e-6)
  btw <- tryCatch(igraph::betweenness(g, weights = w, normalized = TRUE), error = function(e) rep(0.0, n))
  strg <- tryCatch(igraph::strength(g, weights = exp(-w)), error = function(e) rep(0.0, n))
  btw[!is.finite(btw)] <- 0.0
  strg[!is.finite(strg)] <- 0.0
  cna_cent <- btw + strg

  if (length(ortho_idx) > 0) {
    dmat <- igraph::distances(g, v = igraph::V(g), to = ortho_idx, weights = w)
    path_corr <- exp(-dmat)
    path_corr[!is.finite(path_corr)] <- 0.0
    direct_corr <- abs_cij[, ortho_idx, drop = FALSE]
    combined <- pmax(path_corr, direct_corr)
    cna_comm <- rowMeans(combined)
  } else {
    cna_comm <- cna_cent
  }
} else {
  if (length(ortho_idx) > 0) {
    cna_comm <- rowMeans(abs_cij[, ortho_idx, drop = FALSE])
  } else {
    cna_comm <- rowMeans(abs_cij)
  }
  cna_cent <- rowMeans(abs_cij)
}

# Write compact JSON without requiring jsonlite
escape_str <- function(s) {
  s <- ifelse(is.na(s), "", as.character(s))
  gsub('"', '\\"', s, fixed = TRUE)
}

ca_items <- vapply(seq_len(n), function(i) {
  sprintf('{"chain":"%s","resno":%d,"insert":"%s"}',
          escape_str(ca_df$chain[i]),
          as.integer(ca_df$resno[i]),
          escape_str(ca_df$insert[i]))
}, character(1))

mat_rows <- vapply(seq_len(n), function(i) {
  paste0("[", paste(sprintf("%.6g", cij[i, ]), collapse = ","), "]")
}, character(1))

json_text <- paste0(
  '{"ca_residues":[', paste(ca_items, collapse = ","), '],',
  '"cna_comm":[', paste(sprintf("%.8g", cna_comm), collapse = ","), '],',
  '"cna_centrality":[', paste(sprintf("%.8g", cna_cent), collapse = ","), '],',
  '"cij":[', paste(mat_rows, collapse = ","), ']}'
)
writeLines(json_text, con = out_json)
"""


class Bio3DNMACNASolver:
    """Bio3D static C-alpha NMA -> DCCM -> Girvan-Newman CNA (Skjaerven 2014 / Grant 2006).

    Classified under Policy D2 (M1-D5) as Hybrid ``H-CC`` (Classical + Classical):
    composes 3D C-alpha Normal Mode Analysis dynamic cross-correlations (``dccm``) with
    Girvan-Newman community network partitioning and shortest-path coupling (``cna``).
    """

    def __init__(
        self,
        *,
        rscript_bin: Path | None = None,
        timeout_sec: float = 900.0,
    ) -> None:
        self._rscript_bin = rscript_bin
        self._timeout_sec = float(timeout_sec)
        self.metadata = SolverMetadata(
            solver_name="bio3d_nma_cna",
            family="elastic_network",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "Bio3D 2.4.5 + igraph (R 4.5.3)",
                "nma_ff": "calpha",
                "cna_cutoff_cij": 0.4,
                "cna_cluster_method": "btwn (Girvan-Newman)",
                "scoring": "mean_over_orthosteric_of_max_cna_shortest_path_exp_neg_d_and_abs_dccm",
                "uses_force_field": False,
                "emits_connectivity_matrix": True,
                "r3_compatible": True,
                "r3_native": True,
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del graph, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        r_exe = self._rscript_bin if self._rscript_bin is not None else r_bio3d_rscript_path()
        if not r_exe.exists():
            raise FileNotFoundError(f"Bio3D Rscript interpreter not found at {r_exe}")

        ortho_idx = resolve_orthosteric_indices(structure, orthosteric_keys)
        ortho_set = set(ortho_idx)
        canon = canonicalize_se3_structure(structure)

        with tempfile.TemporaryDirectory(prefix="bio3d_cna_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            r_script_path = tmp / "run_bio3d_cna.R"
            out_json = tmp / "bio3d_out.json"
            residue_map = write_cleaned_pdb(canon, pdb_path)
            r_script_path.write_text(_BIO3D_RUNNER_SCRIPT, encoding="utf-8")

            # Convert orthosteric indices into 1-based indices in the canonical PDB order
            ortho_pdb_1based = [
                str(pos + 1)
                for pos, entry in enumerate(residue_map)
                if int(entry["idx"]) in ortho_set
            ]
            ortho_csv = ",".join(ortho_pdb_1based)

            proc = subprocess.run(
                [str(r_exe), str(r_script_path), str(pdb_path), str(out_json), ortho_csv],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"Bio3D NMA-CNA failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[:400]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores, abs_dccm = parse_bio3d_output_json(payload, residue_map, n, ortho_idx)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=abs_dccm.tolist(),
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )



# ---------------------------------------------------------------------------
# GNMTransferEntropySolver (Hacisuleyman & Erman 2017 / Fasshauer 2026)
# ---------------------------------------------------------------------------

_BACKBONE_ATOMS_GNM_TE: frozenset[str] = frozenset({"N", "CA", "C", "O", "OXT"})


def extract_sidechain_centroids_gnm_te(structure: CleanedStructure) -> np.ndarray:
    """Extract side-chain centroids per Zenodo 22079486 ``GNM_path_TE_CMI_MI_sidechain.m`` lines 64-100.

    - Mean of non-backbone heavy atoms when present.
    - Else real ``CB`` when present.
    - Else idealized virtual ``CB`` from ``N-CA-C`` (Tien et al. formula in MATLAB L92-93).
    - Else ``CA`` coordinate (native Tier R3 Cα-only fallback, MATLAB L96).
    """
    n = len(structure.residues)
    centroids = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        atoms = structure.heavy_atoms_by_idx[i]
        side_pts: list[np.ndarray] = []
        atom_map: dict[str, np.ndarray] = {}
        for aname, _elem, xyz in atoms:
            name_u = aname.strip().upper()
            pt = np.asarray(xyz, dtype=np.float64)
            if name_u not in atom_map:
                atom_map[name_u] = pt
            is_h = bool(name_u) and (
                name_u[0] == "H" or (len(name_u) >= 2 and name_u[0].isdigit() and name_u[1] == "H")
            )
            if name_u not in _BACKBONE_ATOMS_GNM_TE and not is_h:
                side_pts.append(pt)
        if side_pts:
            centroids[i] = np.mean(np.vstack(side_pts), axis=0)
        elif "CB" in atom_map:
            centroids[i] = atom_map["CB"]
        elif "N" in atom_map and "CA" in atom_map and "C" in atom_map:
            b = atom_map["CA"] - atom_map["N"]
            c = atom_map["C"] - atom_map["CA"]
            v = np.cross(b, c)
            centroids[i] = -0.58273431 * v + 0.56802827 * b - 0.54067466 * c + atom_map["CA"]
        else:
            centroids[i] = np.asarray(structure.ca_coords[i], dtype=np.float64)
    return centroids


def compute_gnm_transfer_entropy(
    coords_sc: np.ndarray,
    *,
    cutoff_A: float | None = None,
    mode_eig_cutoff: float = 0.01,
    n_tau_grid: int = 2000,
    tau_max: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact vectorized Python 3 port of Zenodo 22079486 ``GNM_path_TE_CMI_MI_sidechain.m``.

    Computes the Kirchhoff matrix ``K`` from ``coords_sc``, pseudoinverse ``G_0 = K^+``,
    median 1/e autocorrelation relaxation time ``tau``, exact directional time-lagged
    Gaussian transfer entropy matrix ``TrMut[i, j] = T_{i -> j}(tau)`` (asymmetric!),
    and per-residue net information provider score ``NetTE[i] = sum_j (T_{i->j} - T_{j->i})``.

    Returns ``(net_te, tr_mut, tau)``.
    """
    pts = np.asarray(coords_sc, dtype=np.float64)
    n = pts.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64), 0.0

    # Size-dependent side-chain cutoff (MATLAB L33-39)
    if cutoff_A is None:
        if n < 250:
            sc_cutoff = 7.5
        elif n < 400:
            sc_cutoff = 9.5
        else:
            sc_cutoff = 11.5
    else:
        sc_cutoff = float(cutoff_A)

    diff = pts[:, None, :] - pts[None, :, :]
    dmat = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
    adj = (dmat <= sc_cutoff).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    K = np.diag(np.sum(adj, axis=1)) - adj

    eigvals, eigvecs = eigh(K)
    nz = eigvals > 1e-8
    if not np.any(nz):
        return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64), 0.0

    lam = eigvals[nz]  # (m,)
    U = eigvecs[:, nz]  # (n, m)
    G0 = (U * (1.0 / lam)[None, :]) @ U.T
    G0 = 0.5 * (G0 + G0.T)

    # 1/e autocorrelation relaxation time per residue (MATLAB L137-166)
    w2 = U * U  # (n, m)
    t_grid = np.linspace(0.0, float(tau_max), int(n_tau_grid), dtype=np.float64)
    den = w2 @ (1.0 / lam)  # (n,)
    exp_mat = np.exp(-np.outer(lam, t_grid)) / lam[:, None]  # (m, T)
    safe_den = np.where(den > 1e-15, den, 1.0)
    C_auto = (w2 @ exp_mat) / safe_den[:, None]  # (n, T)

    thr = 1.0 / math.e
    tau_e = np.full(n, float(tau_max), dtype=np.float64)
    for r in range(n):
        if den[r] <= 1e-15:
            tau_e[r] = 0.0
            continue
        cross = np.flatnonzero(C_auto[r] <= thr)
        if cross.size == 0:
            tau_e[r] = float(t_grid[-1])
        else:
            k_idx = int(cross[0])
            if k_idx == 0:
                tau_e[r] = float(t_grid[0])
            else:
                c1 = float(C_auto[r, k_idx - 1])
                c2 = float(C_auto[r, k_idx])
                if abs(c2 - c1) > 1e-15:
                    tau_e[r] = float(
                        t_grid[k_idx - 1]
                        + (thr - c1) * (t_grid[k_idx] - t_grid[k_idx - 1]) / (c2 - c1)
                    )
                else:
                    tau_e[r] = float(t_grid[k_idx])
    tau = float(np.median(tau_e))

    # Time-lagged covariance G_tau = sum_{l_k > 0.01} (u_k u_k^T / l_k) * exp(-l_k * tau) (MATLAB L129,175-178)
    sel_te = eigvals > float(mode_eig_cutoff)
    if not np.any(sel_te):
        sel_te = nz
    lam_te = eigvals[sel_te]
    U_te = eigvecs[:, sel_te]
    G_tau = (U_te * (np.exp(-lam_te * tau) / lam_te)[None, :]) @ U_te.T
    G_tau = 0.5 * (G_tau + G_tau.T)

    # Vectorized exact MATLAB L179-197 directional Transfer Entropy T_{i -> j}(tau):
    # a = G0[j,j]^2 - G_tau[j,j]^2
    # b = G0[i,i] * G0[j,j]^2
    # c = 2 * G0[i,j] * G_tau[j,j] * G_tau[i,j]
    # d = -(G_tau[i,j]^2 + G0[i,j]^2) * G0[j,j] - G_tau[j,j]^2 * G0[i,i]
    # f = G0[j,j]
    # g = G0[i,i] * G0[j,j] - G0[i,j]^2
    # T[i, j] = 0.5 * (log(a) - log(b + c + d) - log(f) + log(g))
    g0_diag = np.diag(G0)
    gt_diag = np.diag(G_tau)
    g0_i = g0_diag[:, None]
    g0_j = g0_diag[None, :]
    gt_j = gt_diag[None, :]
    g0_ij = G0
    gt_ij = G_tau

    a = np.broadcast_to(g0_j * g0_j - gt_j * gt_j, (n, n))
    b = g0_i * g0_j * g0_j
    c = 2.0 * g0_ij * gt_j * gt_ij
    d = -(gt_ij * gt_ij + g0_ij * g0_ij) * g0_j - (gt_j * gt_j) * g0_i
    bcd = b + c + d
    f = np.broadcast_to(g0_j, (n, n))
    g = g0_i * g0_j - g0_ij * g0_ij

    valid = (a > 1e-30) & (bcd > 1e-30) & (f > 1e-30) & (g > 1e-30)
    tr_mut = np.zeros((n, n), dtype=np.float64)
    if np.any(valid):
        tr_mut[valid] = 0.5 * (
            np.log(a[valid]) - np.log(bcd[valid]) - np.log(f[valid]) + np.log(g[valid])
        )
    np.fill_diagonal(tr_mut, 0.0)
    tr_mut = np.where(np.isfinite(tr_mut) & (tr_mut > 0.0), tr_mut, 0.0)

    # Net directional information provider score (MATLAB L253): NetTE_i = sum_j (T_{i->j} - T_{j->i})
    net_te = np.sum(tr_mut - tr_mut.T, axis=1)
    net_te = np.where(np.isfinite(net_te), net_te, 0.0)
    return net_te, tr_mut, tau


class GNMTransferEntropySolver:
    """Hacisuleyman & Erman (2017) / Fasshauer (2026) Analytical GNM Transfer Entropy (Track B, R3 Native).

    Exact Python 3 port of Zenodo 22079486 ``GNM_path_TE_CMI_MI_sidechain.m`` single-apo-state
    execution. Computes directional time-lagged transfer entropy ``T_{i -> j}(tau)`` and scores
    each residue by its net outgoing information flow ``NetTE_i = sum_j (T_{i->j} - T_{j->i})``.
    """

    def __init__(
        self,
        *,
        cutoff_A: float | None = None,
        mode_eig_cutoff: float = 0.01,
    ) -> None:
        self.cutoff_A = float(cutoff_A) if cutoff_A is not None else None
        self.mode_eig_cutoff = float(mode_eig_cutoff)
        self.metadata = SolverMetadata(
            solver_name="gnm_transfer_entropy",
            family="elastic_network",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "method": "Hacisuleyman_Erman_2017_Fasshauer_2026_InfoGNM_RST",
                "zenodo_source": "10.5281/zenodo.22079486:GNM_path_TE_CMI_MI_sidechain.m",
                "cutoff_A": self.cutoff_A if self.cutoff_A is not None else "size_dependent_7.5_9.5_11.5",
                "mode_eig_cutoff": self.mode_eig_cutoff,
                "score": "net_outgoing_transfer_entropy_NetTE",
                "asymmetric_te": True,
                "uses_force_field": False,
                "emits_connectivity_matrix": True,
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n <= 1:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[0.0] * n,
                connectivity_matrix=np.zeros((n, n), dtype=np.float64).tolist(),
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        order, inv_order = canonical_permutation(keys)
        if structure.resolution_tier == ResolutionTier.R3:
            coords_sc = np.asarray(structure.ca_coords, dtype=np.float64)[order]
        else:
            coords_sc = extract_sidechain_centroids_gnm_te(structure)[order]

        net_te_c, tr_mut_c, _tau = compute_gnm_transfer_entropy(
            coords_sc,
            cutoff_A=self.cutoff_A,
            mode_eig_cutoff=self.mode_eig_cutoff,
        )
        scores = net_te_c[inv_order]
        sym_te_c = 0.5 * (tr_mut_c + tr_mut_c.T)
        np.fill_diagonal(sym_te_c, 0.0)
        conn = sym_te_c[np.ix_(inv_order, inv_order)]

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=conn.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


__all__ = [
    "Bio3DNMACNASolver",
    "ENMPRSANMDetrendedSolver",
    "ENMPRSANMSolver",
    "ENMPRSTrackADetrendedSolver",
    "ENMPRSTrackASolver",
    "ESSAProDySolver",
    "ESSATrackASolver",
    "EnCoMSolver",
    "GNMTransferEntropySolver",
    "SBSMMASolver",
    "compute_gnm_transfer_entropy",
    "extract_sidechain_centroids_gnm_te",
    "parse_bio3d_output_json",
    "parse_nrgten_output_json",
]
