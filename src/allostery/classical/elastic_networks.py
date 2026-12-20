"""Classical Elastic Network Model (ENM) & Normal Mode Analysis (NMA) Baselines.

Implements Track A (Fixed-Graph Parity on canonical ``GraphBundle``) and Track B-Physics
(ProDy ANM/ESSA, closed-form SBSMMA, and Analytical GNM Transfer Entropy) solvers
conforming strictly to ``evalpipe.contract.AllostericSolver``:

Track A:
- ``ENMPRSTrackASolver`` / ``ENMPRSTrackADetrendedSolver`` (isotropic GNM PRS)
- ``ESSATrackASolver`` (Kaynak et al. 2020 unconditioned local crowding z-score)

Track B-Physics:
- ``ENMPRSANMSolver`` / ``ENMPRSANMDetrendedSolver`` (ProDy 3D ANM, r_c=15 A, R3 Native)
- ``ESSAProDySolver`` (``prody.ESSA``, r_c=10 A, m=10, Tier R1/R2 heavy-atom only, ``r3_policy="unsupported"``)
- ``SBSMMASolver`` (Guarnera & Berezovsky 2016 harmonic Cα clamping, 25 A Hinsen 2000 Hessian,
  11 A local potential, per-site oligomer clamping, signed ``+delta_h``, R3 Native)
- ``GNMTransferEntropySolver`` (Hacisuleyman & Erman 2017 / Fasshauer 2026 Analytical GNM Transfer Entropy)
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from allostery._shared import (
    PRODY_COMPAT_SHIM,
    biophys_python_path,
    canonical_permutation,
    is_ca_only_structure,
    resolve_orthosteric_indices,
    resolve_solver_timeout_sec,
)
from allostery.classical._physics_math import (
    aggregate_seed_scores,
    build_anm_hessian,
    clean_symmetric_weights,
    complete_degenerate_cutoff,
    compute_laplacian_pinv,
    group_degenerate_modes,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
    lowest_nonzero_modes,
)
from allostery.interface import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle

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

    W_sym = clean_symmetric_weights(graph.weight_matrix)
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
    scores = aggregate_seed_scores(P_norm, ortho_idx, source_is_row=False)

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
        scores, C = _compute_enm_prs_track_a(structure, graph, orthosteric_keys, detrend=False)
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
        scores, C = _compute_enm_prs_track_a(structure, graph, orthosteric_keys, detrend=True)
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

    def __init__(
        self,
        n_modes: int = 10,
        zero_tol: float = 1e-8,
        degeneracy_tol: float = 1e-5,
    ) -> None:
        self.n_modes = int(n_modes)
        self.zero_tol = float(zero_tol)
        self.degeneracy_tol = float(degeneracy_tol)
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
                "degeneracy_tol": self.degeneracy_tol,
                "complete_degenerate_multiplets": True,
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
        W_sym = clean_symmetric_weights(graph.weight_matrix)
        W_c = W_sym[np.ix_(order, order)]
        deg = np.sum(W_c, axis=1)
        L_c = np.diag(deg) - W_c

        eigvals, eigvecs = eigh(L_c)
        max_eig = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
        tol = max(self.zero_tol, self.zero_tol * max_eig)
        nz_idx = np.where(eigvals > tol)[0]

        if nz_idx.size == 0 or self.n_modes <= 0:
            scores = np.zeros(n, dtype=np.float64)
        else:
            k_end = complete_degenerate_cutoff(
                eigvals[nz_idx],
                self.n_modes,
                degeneracy_tol=self.degeneracy_tol,
            )
            sel = nz_idx[:k_end]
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

_PRODY_ANM_PRS_SCRIPT = (
    "import sys\nimport numpy as np\n"
    + PRODY_COMPAT_SHIM
    + r"""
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
)


def _compute_enm_prs_anm(
    structure: CleanedStructure,
    orthosteric_keys: Sequence[str],
    *,
    cutoff: float = 15.0,
    timeout_sec: float | None = None,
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
            timeout=resolve_solver_timeout_sec(timeout_sec),
            start_new_session=True,
            check=False,
        )
        if proc.returncode != 0 or not out_npz.exists():
            raise RuntimeError(
                f"ProDy ANM PRS subprocess failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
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
    scores = aggregate_seed_scores(prs_mat, ortho_idx, source_is_row=False)

    if detrend:
        scores = isotonic_distance_detrend_scores(scores, structure.ca_dmat, ortho_idx)
        C = isotonic_distance_detrend_matrix(C, structure.ca_dmat)

    return scores, C


class ENMPRSANMSolver:
    """Official ``ProDy`` 3D ANM (r_c=15 A) Perturbation Response Scanning solver (Track B, R3 Native)."""

    def __init__(self, cutoff: float = 15.0, timeout_sec: float | None = None) -> None:
        self.cutoff = float(cutoff)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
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

    def __init__(self, cutoff: float = 15.0, timeout_sec: float | None = None) -> None:
        self.cutoff = float(cutoff)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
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
# 4. Track B-Physics: Official ProDy ESSA (r_c=10 A, m=10, Tier R1/R2 only)
# ---------------------------------------------------------------------------

_PRODY_ESSA_SCRIPT = (
    "import sys\nimport numpy as np\n"
    + PRODY_COMPAT_SHIM
    + r"""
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
)


def _heavy_atoms_structure_hash(structure: CleanedStructure) -> str:
    """Compute a deterministic SHA-256 digest over all residues and heavy-atom metadata/coordinates."""
    hasher = hashlib.sha256()
    coord_chunks: list[np.ndarray] = []
    for idx, (res, atoms) in enumerate(zip(structure.residues, structure.heavy_atoms_by_idx, strict=True)):
        hasher.update(f"{idx}|{res.key}|{res.comp}|{len(atoms)};".encode())
        for aname, elem, xyz in atoms:
            aname_str = str(aname)
            elem_str = str(elem or aname_str[:1]).upper()
            hasher.update(f"{aname_str}:{elem_str},".encode())
            coord_chunks.append(np.asarray(xyz, dtype=np.float64).reshape(3))
    if coord_chunks:
        coords_arr = np.ascontiguousarray(np.vstack(coord_chunks), dtype=np.float64)
        hasher.update(coords_arr.tobytes())
    return hasher.hexdigest()


class ESSAProDySolver:
    """Official ``prody.ESSA`` (r_c=10 A, m=10) unconditioned solver (Track B, Tier R1/R2 only)."""

    def __init__(
        self,
        cutoff: float = 10.0,
        n_modes: int = 10,
        timeout_sec: float | None = None,
    ) -> None:
        self.cutoff = float(cutoff)
        self.n_modes = int(n_modes)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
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
            r3_policy="unsupported",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "backend": "prody.ESSA",
                "cutoff_A": self.cutoff,
                "n_modes": self.n_modes,
                "r3_compatible": False,
            },
            version="0.3.0",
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
        # Tier R3 (Cα-only) or structures without side-chain heavy atoms cannot run ProDy ESSA
        # Schur-complement crowding (sliceAtoms requires non-CA heavy atoms).
        has_non_ca_heavy = any(
            any(str(aname).strip().upper() != "CA" for aname, _el, _xyz in atoms)
            for atoms in structure.heavy_atoms_by_idx
        )
        if is_ca_only_structure(structure) or not has_non_ca_heavy:
            raise RuntimeError(
                "ESSAProDySolver requires heavy-atom side-chain coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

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

        # In-memory cache keyed on exact all-heavy-atom structure identity (Cα coords,
        # full heavy-atom names/elements/coordinates, keys, tier, heavy-atom counts) so
        # identical-structure N1/N2 graph-rewiring null replicates reuse exact deterministic
        # z-scores while SE(3) transforms, permutations, sidechain repacks, and R1->R3
        # degradations always recompute fresh.
        ca_hash = hashlib.sha256(np.ascontiguousarray(structure.ca_coords, dtype=np.float64).tobytes()).hexdigest()
        heavy_hash = _heavy_atoms_structure_hash(structure)
        atom_counts = tuple(len(atoms) for atoms in structure.heavy_atoms_by_idx)
        cache_key = (
            structure.pdb_id,
            structure.resolution_tier.value,
            self.cutoff,
            self.n_modes,
            tuple(keys),
            ca_hash,
            heavy_hash,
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
                timeout=resolve_solver_timeout_sec(self.timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0 or not out_npy.exists():
                raise RuntimeError(
                    f"ProDy ESSA subprocess failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                )

            z_c = np.asarray(np.load(out_npy), dtype=np.float64).ravel()
            if z_c.size != n:
                raise RuntimeError(f"ProDy ESSA returned {z_c.size} scores for {n} residues.")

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


def _build_sbsmma_bound_springs(
    k0: np.ndarray,
    dmat_c: np.ndarray,
    chains_c: Sequence[str],
    ortho_c: Sequence[int],
    *,
    alpha: float,
    site_cluster_cutoff_A: float,
    singleton_fallback_cutoff_A: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build idempotently clamped SBSMMA spring matrix ``(k_bound, stiffened_mask)`` (Eq. 8).

    Partitions orthosteric residues within each chain first before single-linkage site
    clustering (``<= site_cluster_cutoff_A``) so separate subunit pockets are never
    cross-clamped across chains. Accumulates stiffened edges in a boolean mask
    ``stiffened[i, j] = True`` and applies ``k_bound = k0 + np.where(stiffened, alpha * k0, 0.0)``
    so no spring can ever be double-stiffened beyond ``(1 + alpha) * k0``. If a chain has
    no intra-site orthosteric pairs with ``k0 > 0`` (e.g., a singleton orthosteric residue),
    falls back strictly to same-chain local neighbors within ``<= singleton_fallback_cutoff_A``
    (never a global 25 A sphere and never crossing chains).
    """
    n = k0.shape[0]
    stiffened = np.zeros((n, n), dtype=bool)
    if not ortho_c:
        return k0.copy(), stiffened

    chain_arr = np.asarray(chains_c, dtype=object)
    ortho_by_chain: dict[str, list[int]] = {}
    for idx in sorted(set(int(i) for i in ortho_c)):
        ortho_by_chain.setdefault(str(chain_arr[idx]), []).append(idx)

    multi_chain = len(ortho_by_chain) > 1
    local_cutoff = max(0.0, float(singleton_fallback_cutoff_A))

    for ch in sorted(ortho_by_chain):
        ch_ortho = np.asarray(ortho_by_chain[ch], dtype=np.int64)
        if not multi_chain or ch_ortho.size <= 1:
            site_groups = [ch_ortho]
        else:
            sub_d = dmat_c[np.ix_(ch_ortho, ch_ortho)]
            n_sites, site_labels = connected_components(
                csr_matrix((sub_d > 0.0) & (sub_d <= float(site_cluster_cutoff_A))),
                directed=False,
            )
            site_groups = [ch_ortho[site_labels == s_id] for s_id in range(int(n_sites))]

        chain_stiffened_any = False
        for site_arr in site_groups:
            if site_arr.size < 2:
                continue
            sub_pos = k0[np.ix_(site_arr, site_arr)] > 0.0
            if np.any(sub_pos):
                stiffened[np.ix_(site_arr, site_arr)] |= sub_pos
                chain_stiffened_any = True

        if not chain_stiffened_any:
            # Fallback ONLY when a chain has zero intra-site orthosteric springs
            # (e.g., a 1-residue orthosteric seed on that chain): stiffen strictly
            # same-chain local neighbors (<= local_cutoff), never crossing chains or
            # stiffening a global 25 A sphere.
            same_chain_mask = chain_arr == ch
            for o in ch_ortho:
                o_int = int(o)
                local_nbrs = (
                    same_chain_mask & (k0[o_int] > 0.0) & (dmat_c[o_int] > 0.0) & (dmat_c[o_int] <= local_cutoff)
                )
                if not np.any(local_nbrs):
                    cand = np.where(same_chain_mask & (k0[o_int] > 0.0))[0]
                    if cand.size > 0:
                        nearest = min(
                            (int(j) for j in cand),
                            key=lambda j: (round(float(dmat_c[o_int, j]), 6), j),
                        )
                        local_nbrs[nearest] = True
                stiffened[o_int, local_nbrs] = True
                stiffened[local_nbrs, o_int] = True

    stiffened |= stiffened.T
    np.fill_diagonal(stiffened, False)
    k_bound = k0 + np.where(stiffened, float(alpha) * k0, 0.0)
    k_bound = 0.5 * (k_bound + k_bound.T)
    np.fill_diagonal(k_bound, 0.0)
    return k_bound, stiffened


def _average_degenerate_potentials(
    pot: np.ndarray,
    eigvals: np.ndarray,
    *,
    degeneracy_tol: float,
) -> np.ndarray:
    """Average local mode potentials uniformly across each degenerate eigenspace.

    By orthogonal-subspace trace invariance (Schur's lemma), replacing basis-dependent
    mode potentials ``{eps_{m, i}}_{m in E_g}`` with their subspace mean
    ``mean_{m in E_g}(eps_{m, i})`` makes ``sum_m log(eps_{m, i} + eps)`` strictly
    ``O(d_g)``-invariant under arbitrary eigenbasis rotations of ``C_n``/``D_n`` irreps
    while remaining bit-for-bit identical on non-degenerate modes (``d_g = 1``).
    """
    out = pot.copy()
    for start, end in group_degenerate_modes(eigvals, degeneracy_tol=degeneracy_tol):
        if end - start > 1:
            out[:, start:end] = np.mean(out[:, start:end], axis=1, keepdims=True)
    return out


class SBSMMASolver:
    """Guarnera & Berezovsky (2016) closed-form SBSMMA harmonic Cα clamping solver (Track B, R3 Native).

    Matches Guarnera & Berezovsky (2016) Eq. (7)-(9), (11), (16) and Hinsen (2000) /
    ``MMTK_deformation.c:75``:
    - 25.0 A global Hessian cutoff with Hinsen (2000) force constants
      (``860000 * d_nm - 239000`` for ``d < 4 A``, ``128 / d_nm^6`` for ``4 <= d <= 25 A``).
    - Per-site orthosteric clamping (Eq. 8): multi-chain oligomers are partitioned within
      each chain first and then into individual spatial binding sites via single-linkage
      clustering (``<= 10.0 A``), with idempotent boolean-mask stiffening so separate
      subunit active sites are never cross-clamped and no spring is ever double-stiffened.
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
        site_cluster_cutoff_A: float = 10.0,
        degeneracy_tol: float = 1e-4,
    ) -> None:
        self.d0_A = float(d0_A)
        self.hessian_cutoff_A = float(hessian_cutoff_A)
        self.local_pot_cutoff_A = float(local_pot_cutoff_A)
        self.alpha = float(alpha)
        self.n_modes = int(n_modes)
        self.kT = float(kT)
        self.site_cluster_cutoff_A = float(site_cluster_cutoff_A)
        self.degeneracy_tol = float(degeneracy_tol)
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
                "site_cluster_cutoff_A": self.site_cluster_cutoff_A,
                "force_field": "hinsen_2000_exact_mmtk",
                "short_range_formula": "860000*d_nm - 239000",
                "alpha": self.alpha,
                "n_modes": self.n_modes,
                "kT": self.kT,
                "degeneracy_tol": self.degeneracy_tol,
                "degenerate_multiplet_averaging": True,
                "per_site_oligomer_clamping": True,
                "singleton_fallback_cutoff_A": 8.0,
                "idempotent_stiffening_mask": True,
                "signed_delta_h": True,
                "r3_native": True,
            },
            version="0.3.0",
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

        # Hinsen (2000) / MMTK_deformation.c:75 global Cα Hessian force constants (d <= 25.0 A)
        hess_mask = (dmat_c > 0.0) & (dmat_c <= self.hessian_cutoff_A)
        safe_d = np.where(hess_mask, np.maximum(dmat_c, 1.0), 1.0)
        d_nm = safe_d / 10.0
        d0_nm = self.d0_A / 10.0
        k0 = np.where(
            hess_mask,
            np.where(
                d_nm < d0_nm,
                np.maximum(1.0, 860000.0 * d_nm - 239000.0),
                128.0 / (d_nm**6),
            ),
            0.0,
        )
        k0 = 0.5 * (k0 + k0.T)
        np.fill_diagonal(k0, 0.0)

        n_comp, _ = connected_components(csr_matrix(k0 > 0.0), directed=False)

        # Clamped (orthosteric ligand-bound) spring matrix: add alpha * k0 per individual site (Eq. 8).
        # Partition within each chain first and apply stiffening idempotently via a boolean mask
        # so distinct subunit sites are never cross-clamped and no spring is ever double-stiffened.
        ortho_orig = resolve_orthosteric_indices(structure, orthosteric_keys)
        ortho_c = sorted(int(inv_order[i]) for i in ortho_orig)
        chains_c = [structure.residues[int(idx)].chain for idx in order]
        singleton_cutoff = min(
            8.0,
            self.site_cluster_cutoff_A,
            self.local_pot_cutoff_A,
            self.hessian_cutoff_A,
        )
        k_bound, _ = _build_sbsmma_bound_springs(
            k0,
            dmat_c,
            chains_c,
            ortho_c,
            alpha=self.alpha,
            site_cluster_cutoff_A=self.site_cluster_cutoff_A,
            singleton_fallback_cutoff_A=singleton_cutoff,
        )

        H_free = build_anm_hessian(coords_c, dmat_c, k0)
        H_bound = build_anm_hessian(coords_c, dmat_c, k_bound)

        ev_f, vec_f = lowest_nonzero_modes(
            H_free,
            self.n_modes,
            int(n_comp),
            complete_degenerate=True,
            degeneracy_tol=self.degeneracy_tol,
        )
        ev_b, vec_b = lowest_nonzero_modes(
            H_bound,
            self.n_modes,
            int(n_comp),
            complete_degenerate=True,
            degeneracy_tol=self.degeneracy_tol,
        )
        m_common = min(ev_f.size, ev_b.size)

        if m_common == 0:
            scores = np.zeros(n, dtype=np.float64)
        else:
            # Local neighborhood cutoff d_c = 11.0 A (Eq. 9) for allosteric potential eps_{m, i}.
            # Average potentials over complete degenerate multiplets BEFORE slicing to m_common
            # and summing log(...) so both symmetric and asymmetric clamping remain O(d)-invariant.
            local_mask = (dmat_c > 0.0) & (dmat_c <= self.local_pot_cutoff_A)
            nbr_i, nbr_j = np.where(np.triu(local_mask, k=1))
            pot_f = _average_degenerate_potentials(
                _sbsmma_local_potentials(vec_f, nbr_i, nbr_j, n),
                ev_f,
                degeneracy_tol=self.degeneracy_tol,
            )[:, :m_common]
            pot_b = _average_degenerate_potentials(
                _sbsmma_local_potentials(vec_b, nbr_i, nbr_j, n),
                ev_b,
                degeneracy_tol=self.degeneracy_tol,
            )[:, :m_common]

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
                    tau_e[r] = float(t_grid[k_idx - 1] + (thr - c1) * (t_grid[k_idx] - t_grid[k_idx - 1]) / (c2 - c1))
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
        tr_mut[valid] = 0.5 * (np.log(a[valid]) - np.log(bcd[valid]) - np.log(f[valid]) + np.log(g[valid]))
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
        if is_ca_only_structure(structure):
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
    "ENMPRSANMDetrendedSolver",
    "ENMPRSANMSolver",
    "ENMPRSTrackADetrendedSolver",
    "ENMPRSTrackASolver",
    "ESSAProDySolver",
    "ESSATrackASolver",
    "GNMTransferEntropySolver",
    "SBSMMASolver",
    "compute_gnm_transfer_entropy",
    "extract_sidechain_centroids_gnm_te",
]
