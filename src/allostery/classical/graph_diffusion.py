"""Classical Kirchhoff, Markov, Bond-to-Bond, and RIN Graph-Theoretic Baselines.

Implements Track A (Fixed-Graph Parity on canonical ``GraphBundle``) and Track B-Physics
(atomistic ``bagpype``) solvers conforming strictly to ``evalpipe.contract.AllostericSolver``:

Track A:
- ``STTKirchhoffSolver`` / ``STTKirchhoffDetrendedSolver`` (Ciftci & Erman 2026)
- ``GNMMarkovSolver`` / ``GNMMarkovDetrendedSolver`` (Chennubhotla & Bahar 2007)
- ``BondToBondTrackASolver`` / ``BondToBondTrackADetrendedSolver`` (Amor & Barahona 2016)
- ``RINBetweennessSolver`` (weighted Brandes RIN betweenness; Amitai et al. 2004 / Sethi et al. 2009 / Rivalta et al. 2012)
- ``QDGPSaarinenSolver`` (Saarinen et al. 2024, Bioinformatics, MIT ``markgolds/qdgp``; classical quantum-inspired seeded CTQW via ``expm_multiply``)

Track B-Physics:
- ``BondToBondBagPypeSolver`` (official ``bagpype`` atomistic Laplacian + weak-bond
  conditional quantile score via isolated ``biophys`` subprocess, SE(3)-canonicalized,
  Tier R1/R2 heavy-atom only, ``r3_policy="unsupported"``)
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import expm_multiply

from allostery._shared import (
    biophys_python_path,
    canonical_permutation,
    canonicalize_se3_structure,
    is_ca_only_structure,
    resolve_orthosteric_indices,
    resolve_solver_timeout_sec,
    write_cleaned_pdb,
)
from allostery.classical._physics_math import (
    aggregate_seed_scores,
    clean_symmetric_weights,
    compute_laplacian_pinv,
    conditional_quantile_score,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
)
from allostery.interface import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle


def _component_labels(W_sym: np.ndarray) -> np.ndarray:
    """Return integer connected-component labels for undirected adjacency ``W_sym > 0``."""
    n = W_sym.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    _, labels = connected_components(csr_matrix(W_sym > 0.0), directed=False)
    return np.asarray(labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. STT Kirchhoff Effective Conductance (Ciftci & Erman 2026)
# ---------------------------------------------------------------------------


def _compute_stt_kirchhoff(
    structure: CleanedStructure,
    graph: GraphBundle,
    orthosteric_keys: Sequence[str],
    *,
    eps: float = 1e-6,
    detrend: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    keys = [r.key for r in structure.residues]
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    W_sym = clean_symmetric_weights(graph.weight_matrix)
    L_pinv = compute_laplacian_pinv(W_sym, keys=keys)
    labels = _component_labels(W_sym)

    diag = np.diag(L_pinv)
    R = np.maximum(0.0, diag[:, None] + diag[None, :] - 2.0 * L_pinv)
    same_comp = labels[:, None] == labels[None, :]

    denom_r = R + eps
    valid_r = same_comp & (denom_r > 0.0)
    C = np.where(valid_r, 1.0 / np.where(valid_r, denom_r, 1.0), 0.0)
    np.fill_diagonal(C, 0.0)
    C = 0.5 * (C + C.T)

    ortho_idx = resolve_orthosteric_indices(structure, orthosteric_keys)
    scores = aggregate_seed_scores(C, ortho_idx, source_is_row=True)

    if detrend:
        scores = isotonic_distance_detrend_scores(scores, structure.ca_dmat, ortho_idx)
        C = isotonic_distance_detrend_matrix(C, structure.ca_dmat)

    return scores, C


class STTKirchhoffSolver:
    """Ciftci & Erman (2026) exact Kirchhoff effective conductance solver (Track A)."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.metadata = SolverMetadata(
            solver_name="stt_kirchhoff",
            family="kirchhoff_graph",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={"eps": self.eps, "detrended": False},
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
        scores, C = _compute_stt_kirchhoff(structure, graph, orthosteric_keys, eps=self.eps, detrend=False)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


class STTKirchhoffDetrendedSolver:
    """Distance-detrended PAVA companion to ``STTKirchhoffSolver`` (Track A)."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.metadata = SolverMetadata(
            solver_name="stt_kirchhoff_detrended",
            family="kirchhoff_graph",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={"eps": self.eps, "detrended": True},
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
        scores, C = _compute_stt_kirchhoff(structure, graph, orthosteric_keys, eps=self.eps, detrend=True)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 2. GNM Markov Hitting & Commute Times (Chennubhotla & Bahar 2007)
# ---------------------------------------------------------------------------


def _compute_gnm_markov(
    structure: CleanedStructure,
    graph: GraphBundle,
    orthosteric_keys: Sequence[str],
    *,
    eps: float = 1e-6,
    detrend: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    keys = [r.key for r in structure.residues]
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    W_sym = clean_symmetric_weights(graph.weight_matrix)
    L_pinv = compute_laplacian_pinv(W_sym, keys=keys)
    labels = _component_labels(W_sym)

    degrees = np.sum(W_sym, axis=1)
    # Volume per connected component: vol_c = sum_{u in c} d_u
    n_comp = int(np.max(labels)) + 1 if n > 0 else 0
    comp_vols = np.bincount(labels, weights=degrees, minlength=n_comp).astype(np.float64)
    node_vol = comp_vols[labels]

    # Exact hitting time H(i, j) = vol_c * (L^+_jj - L^+_ij) + (v_i - v_j), v = L^+ d
    v = L_pinv @ degrees
    diag = np.diag(L_pinv)
    same_comp = labels[:, None] == labels[None, :]

    H = node_vol[:, None] * (diag[None, :] - L_pinv) + (v[:, None] - v[None, :])
    H = np.where(same_comp, np.maximum(0.0, H), np.inf)
    np.fill_diagonal(H, 0.0)

    # Exact commute time C_comm(i, j) = H(i, j) + H(j, i) = vol_c * R_ij
    R = np.maximum(0.0, diag[:, None] + diag[None, :] - 2.0 * L_pinv)
    comm = np.where(same_comp, node_vol[:, None] * R, np.inf)

    denom_c = comm + eps
    valid_c = same_comp & np.isfinite(denom_c) & (denom_c > 0.0)
    C = np.where(valid_c, 1.0 / np.where(valid_c, denom_c, 1.0), 0.0)
    np.fill_diagonal(C, 0.0)
    C = 0.5 * (C + C.T)

    # Signal arrival from orthosteric seed o -> i: higher score = faster arrival (smaller H(o, i))
    denom_h = H + eps
    valid_h = same_comp & np.isfinite(denom_h) & (denom_h > 0.0)
    inv_H = np.where(valid_h, 1.0 / np.where(valid_h, denom_h, 1.0), 0.0)
    np.fill_diagonal(inv_H, 0.0)

    ortho_idx = resolve_orthosteric_indices(structure, orthosteric_keys)
    scores = aggregate_seed_scores(inv_H, ortho_idx, source_is_row=True)

    if detrend:
        scores = isotonic_distance_detrend_scores(scores, structure.ca_dmat, ortho_idx)
        C = isotonic_distance_detrend_matrix(C, structure.ca_dmat)

    return scores, C


class GNMMarkovSolver:
    """Chennubhotla & Bahar (2007) exact Markov hitting/commute-time solver (Track A)."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.metadata = SolverMetadata(
            solver_name="gnm_markov",
            family="kirchhoff_graph",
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
                "eps": self.eps,
                "detrended": False,
                "score": "inv_hitting_time_ortho_to_i_track_a",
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
        scores, C = _compute_gnm_markov(structure, graph, orthosteric_keys, eps=self.eps, detrend=False)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


class GNMMarkovDetrendedSolver:
    """Distance-detrended PAVA companion to ``GNMMarkovSolver`` (Track A)."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.metadata = SolverMetadata(
            solver_name="gnm_markov_detrended",
            family="kirchhoff_graph",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={"eps": self.eps, "detrended": True},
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
        scores, C = _compute_gnm_markov(structure, graph, orthosteric_keys, eps=self.eps, detrend=True)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 3. Bond-to-Bond Propensity (Amor & Barahona 2016) — Track A & Track B
# ---------------------------------------------------------------------------


def _compute_bond_to_bond_track_a(
    structure: CleanedStructure,
    graph: GraphBundle,
    orthosteric_keys: Sequence[str],
    *,
    use_qr: bool = True,
    detrend: bool = False,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Amor & Barahona (2016) ``M = 0.5 * W B^T L_w^+ B`` on canonical ``GraphBundle``.

    Follows Amor & Barahona (2016) Eq. (6)-(9) & (13)-(14):
    - Computes ``L_w^+`` on the full weighted graph (backbone + non-covalent).
    - Scores weak (non-covalent) bonds when present (falling back to all edges if none exist),
      normalizes ``Pi_e / sum(Pi_e)``, and sums per residue without ``/deg`` dilution (Eq. 9).
    - Applies conditional quantile regression ``p_R`` (Eq. 13-14) by default when ``use_qr=True``.
    """
    keys = [r.key for r in structure.residues]
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    order, inv_order = canonical_permutation(keys)
    W_sym = clean_symmetric_weights(graph.weight_matrix)
    W_c = W_sym[np.ix_(order, order)]
    noncov_c = np.asarray(graph.noncovalent_mask, dtype=bool)[np.ix_(order, order)]

    u_all, v_all = np.where(np.triu(W_c > 0.0, k=1))
    n_edges = int(u_all.size)
    if n_edges == 0:
        return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)

    w_all = W_c[u_all, v_all]
    weak_mask = noncov_c[u_all, v_all]
    has_weak = bool(np.any(weak_mask))
    L_pinv_c = compute_laplacian_pinv(W_c)

    # Unweighted node degrees for connectivity matrix normalization
    deg = np.bincount(u_all, minlength=n).astype(np.float64) + np.bincount(v_all, minlength=n).astype(np.float64)

    # Unsigned node-edge incidence matrix |B| of shape (N, E)
    edge_ids = np.arange(n_edges, dtype=np.int64)
    row_idx = np.concatenate([u_all, v_all])
    col_idx = np.concatenate([edge_ids, edge_ids])
    abs_B = csr_matrix(
        (np.ones(2 * n_edges, dtype=np.float64), (row_idx, col_idx)),
        shape=(n, n_edges),
    )

    # Identify orthosteric source edges (incident to >= 1 orthosteric residue)
    ortho_orig = resolve_orthosteric_indices(structure, orthosteric_keys)
    ortho_canon_set = {int(inv_order[i]) for i in ortho_orig}
    if ortho_canon_set:
        src_mask = np.asarray(
            [(int(u) in ortho_canon_set or int(v) in ortho_canon_set) for u, v in zip(u_all, v_all)],
            dtype=bool,
        )
        src_edges = np.where(src_mask)[0]
    else:
        src_mask = np.zeros(n_edges, dtype=bool)
        src_edges = np.empty(0, dtype=np.int64)

    has_explicit_src = src_edges.size > 0
    if not has_explicit_src:
        src_edges = edge_ids

    # Exact edge propensity from orthosteric edges: Pi_e = sum_{b in S} |M_{e, b}|
    # M_{e, b} = 0.5 * w_e * (B^T L_w^+ B)_{e, b}
    u_s = u_all[src_edges]
    v_s = v_all[src_edges]
    Y_s = L_pinv_c[:, u_s] - L_pinv_c[:, v_s]  # (N, |S|)
    diff_s = Y_s[u_all, :] - Y_s[v_all, :]  # (E, |S|)
    pi_edge = 0.5 * w_all * np.sum(np.abs(diff_s), axis=1)

    # Amor & Barahona (2016) Eq. (7)-(9): exclude source edges (eliminating M_{s,s} self-propensity
    # leak onto 1-hop non-orthosteric neighbors), score weak bonds when present, normalize, and sum per residue.
    non_src_mask = (~src_mask) if has_explicit_src else np.ones(n_edges, dtype=bool)
    score_mask = (weak_mask & non_src_mask) if has_weak else non_src_mask
    if not np.any(score_mask):
        score_mask = non_src_mask
    pi_score_edge = np.where(score_mask, pi_edge, 0.0)
    pi_sum = float(np.sum(pi_score_edge))
    if pi_sum > 1e-12:
        pi_score_edge = pi_score_edge / pi_sum
    res_pi_c = np.asarray(abs_B @ pi_score_edge, dtype=np.float64)

    # Symmetric residue-residue transfer matrix via chunked edge blocks
    C_c = np.zeros((n, n), dtype=np.float64)
    for start in range(0, n_edges, chunk_size):
        end = min(start + chunk_size, n_edges)
        u_ch = u_all[start:end]
        v_ch = v_all[start:end]
        w_ch = w_all[start:end]
        Y_ch = L_pinv_c[:, u_ch] - L_pinv_c[:, v_ch]  # (N, B_c)
        diff_ch = Y_ch[u_all, :] - Y_ch[v_all, :]  # (E, B_c)
        # Symmetrized bond-to-bond magnitude: 0.5 * (|M_{e, e'}| + |M_{e', e}|)
        sym_M = 0.25 * (w_all[:, None] + w_ch[None, :]) * np.abs(diff_ch)  # (E, B_c)
        res_by_chunk = abs_B @ sym_M  # (N, B_c)
        abs_B_ch = abs_B[:, start:end]
        C_c += res_by_chunk @ abs_B_ch.T

    denom = deg[:, None] * deg[None, :]
    C_c = np.where(denom > 0.0, C_c / np.where(denom > 0.0, denom, 1.0), 0.0)
    C_c = 0.5 * (C_c + C_c.T)
    np.fill_diagonal(C_c, 0.0)

    # Unpermute back to structure order
    raw_pi = res_pi_c[inv_order]
    C = C_c[np.ix_(inv_order, inv_order)]
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 0.0)

    if detrend:
        scores = isotonic_distance_detrend_scores(raw_pi, structure.ca_dmat, ortho_orig)
        C = isotonic_distance_detrend_matrix(C, structure.ca_dmat)
    elif use_qr and ortho_orig:
        min_d = np.min(structure.ca_dmat[:, ortho_orig], axis=1)
        non_ortho = np.ones(n, dtype=bool)
        non_ortho[ortho_orig] = False
        scores = conditional_quantile_score(raw_pi, min_d, valid_mask=non_ortho)
    else:
        scores = raw_pi

    return scores, C


class BondToBondTrackASolver:
    """Amor & Barahona (2016) bond-to-bond conditional quantile score ``p_R`` on canonical graph (Track A)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="bond_to_bond_track_a",
            family="kirchhoff_graph",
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
                "degree_normalized": False,
                "weak_bonds_only": True,
                "conditional_quantile": True,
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
        scores, C = _compute_bond_to_bond_track_a(structure, graph, orthosteric_keys, use_qr=True, detrend=False)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


class BondToBondTrackADetrendedSolver:
    """Distance-detrended PAVA companion to ``BondToBondTrackASolver`` (Track A)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="bond_to_bond_track_a_detrended",
            family="kirchhoff_graph",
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
                "degree_normalized": False,
                "weak_bonds_only": True,
                "conditional_quantile": False,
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
        scores, C = _compute_bond_to_bond_track_a(structure, graph, orthosteric_keys, use_qr=False, detrend=True)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 4. RIN Weighted Shortest-Path Betweenness (Amitai 2004 / Sethi 2009 / Rivalta 2012) — Track A
# ---------------------------------------------------------------------------


class RINBetweennessSolver:
    """Unconditioned Brandes weighted shortest-path betweenness centrality on RINs (Track A).

    Computes normalized Brandes betweenness centrality with edge lengths ``1 / w_ij`` on
    the canonical ``GraphBundle`` (Amitai et al. 2004; Sethi et al. 2009; Rivalta et al.
    2012). Note: distinct from del Sol et al. (2006), which defined residue centrality as
    characteristic path-length change ``Delta L_k`` upon node removal on an unweighted
    5.0 A all-atom contact network.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.metadata = SolverMetadata(
            solver_name="rin_betweenness",
            family="kirchhoff_graph",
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
                "edge_length": "1/w_ij",
                "eps": self.eps,
                "variant": "track_a_weighted_brandes_betweenness",
                "citation_note": "Weighted RIN Brandes betweenness (Amitai 2004 / Sethi 2009 / Rivalta 2012), distinct from del Sol 2006 unweighted Delta L_k",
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
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n == 0:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=[],
                residue_scores=[],
                connectivity_matrix=[],
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        order, inv_order = canonical_permutation(keys)
        W_sym = clean_symmetric_weights(graph.weight_matrix)
        W_c = W_sym[np.ix_(order, order)]

        G = nx.Graph()
        G.add_nodes_from(range(n))
        u_all, v_all = np.where(np.triu(W_c > 0.0, k=1))
        for u, v in zip(u_all, v_all):
            w = float(W_c[int(u), int(v)])
            if w > 0.0:
                G.add_edge(int(u), int(v), length=1.0 / w)

        bc = nx.betweenness_centrality(G, weight="length", normalized=True)
        scores_c = np.asarray([float(bc.get(i, 0.0)) for i in range(n)], dtype=np.float64)

        # Inverse shortest-path distance matrix
        C_c = np.zeros((n, n), dtype=np.float64)
        for src, dists in nx.all_pairs_dijkstra_path_length(G, weight="length"):
            for dst, d_val in dists.items():
                if src != dst and np.isfinite(d_val):
                    C_c[src, dst] = 1.0 / (float(d_val) + self.eps)
        C_c = 0.5 * (C_c + C_c.T)
        np.fill_diagonal(C_c, 0.0)

        scores = scores_c[inv_order]
        C = C_c[np.ix_(inv_order, inv_order)]
        C = 0.5 * (C + C.T)
        np.fill_diagonal(C, 0.0)

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 5. Track A: Saarinen et al. (2024) Quantum-Inspired Seeded CTQW (markgolds/qdgp)
# ---------------------------------------------------------------------------


class QDGPSaarinenSolver:
    """Saarinen et al. (2024, Bioinformatics) quantum-inspired seeded CTQW baseline (Track A).

    Faithful port of MIT-licensed ``markgolds/qdgp`` (``qdgp/models.py:qa_score``) onto
    the canonical ``GraphBundle``:
    - Hamiltonian ``A_S = A + alpha * diag(v_S)`` (Eq. 2; default ``alpha = 5.0``,
      ``t = 0.45``), built on a fresh sparse matrix without mutating ``A`` in place.
    - Scores ``L_t(v) = sum_{s in S} |<v| exp(-i t A_S) |s>|^2`` via
      ``scipy.sparse.linalg.expm_multiply`` (Eq. 3).
    - Emits exact symmetric transition-probability matrix ``P_uv(t) = |<v| exp(-i t A_S) |u>|^2``
      (zero diagonal) with ``<= 1e-6`` SE(3)+permutation invariance on both ``scores`` and ``C``.
    - Classified strictly as ``classical`` (quantum-inspired CPU propagator per Saarinen 2024 §1).
    """

    def __init__(self, *, t: float = 0.45, alpha: float = 5.0) -> None:
        self.t = float(t)
        self.alpha = float(alpha)
        self.metadata = SolverMetadata(
            solver_name="qdgp_saarinen",
            family="quantum_inspired_walk",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="A",
            uses_orthosteric_seed=True,
            uses_custom_graph=False,
            consumes_canonical_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "t": self.t,
                "alpha": self.alpha,
                "is_quantum_inspired": True,
                "hamiltonian": "A_plus_alpha_diag_vS",
                "propagator": "scipy.sparse.linalg.expm_multiply",
                "reference": "Saarinen_et_al_2024_Bioinformatics_40_btae513",
                "upstream_repo": "markgolds/qdgp (MIT)",
                "emits_connectivity_matrix": True,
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
        del seed
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n == 0:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=[],
                residue_scores=[],
                connectivity_matrix=[],
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        order, inv_order = canonical_permutation(keys)
        W_sym = clean_symmetric_weights(graph.weight_matrix)
        A_c = W_sym[np.ix_(order, order)]

        ortho_orig = resolve_orthosteric_indices(structure, orthosteric_keys)
        ortho_c = sorted(int(inv_order[i]) for i in ortho_orig)

        # Fresh diagonal seed bias — NEVER mutate input A_c or graph.weight_matrix in place
        seed_diag = np.zeros(n, dtype=np.float64)
        if ortho_c:
            seed_diag[ortho_c] = self.alpha

        H_sparse = csr_matrix(A_c, dtype=np.float64) + diags(
            seed_diag, offsets=0, shape=(n, n), format="csr", dtype=np.float64
        )

        # Exact symmetric transition-probability matrix P_uv(t) = |<v| exp(-i t A_S) |u>|^2
        H_dense = A_c.copy()
        H_dense[np.arange(n), np.arange(n)] += seed_diag
        H_dense = 0.5 * (H_dense + H_dense.T)
        eigvals, eigvecs = eigh(H_dense)
        phases = np.exp(-1j * self.t * eigvals)
        U_t = (eigvecs * phases[None, :]) @ eigvecs.T
        C_c = np.abs(U_t) ** 2
        C_c = 0.5 * (C_c + C_c.T)
        np.fill_diagonal(C_c, 0.0)

        if ortho_c:
            # Official Saarinen et al. (2024) markgolds/qdgp expm_multiply seeded propagator
            Z = np.zeros((n, len(ortho_c)), dtype=np.float64)
            Z[ortho_c, np.arange(len(ortho_c))] = 1.0
            psi_t = expm_multiply(-1j * self.t * H_sparse, Z)
            scores_c = np.sum(np.abs(psi_t) ** 2, axis=1)
        else:
            scores_c = np.sum(C_c, axis=1) / float(max(n - 1, 1))

        scores_c = np.where(np.isfinite(scores_c), scores_c, 0.0)
        C_c = np.where(np.isfinite(C_c), C_c, 0.0)

        scores = scores_c[inv_order]
        C = C_c[np.ix_(inv_order, inv_order)]
        C = 0.5 * (C + C.T)
        np.fill_diagonal(C, 0.0)

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 6. Track B-Physics: Official BagPype Atomistic Bond-to-Bond Propensity
# ---------------------------------------------------------------------------

_BAGPYPE_WORKER_SCRIPT = r"""
import json
import re
import sys

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized

_RNUM_ICODE_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")

if not hasattr(np, "asscalar"):
    np.asscalar = lambda a: np.asarray(a).item()

_orig_adj_mat = nx.adjacency_matrix
def _compat_adj_mat(*args, **kwargs):
    return csr_matrix(_orig_adj_mat(*args, **kwargs))
nx.adjacency_matrix = _compat_adj_mat

pdb_path = sys.argv[1]
ortho_json = sys.argv[2]
out_json = sys.argv[3]

with open(ortho_json, "r", encoding="utf-8") as fh:
    ortho_specs = json.load(fh)
ortho_set = {(d["pdb_chain"], int(d["resseq"]), d["icode"]) for d in ortho_specs}

import bagpype

prot = bagpype.molecules.Protein()
parser = bagpype.parsing.PDBParser(pdb_path, download=False)
parser.parse(prot, strip="default", add_H=None)
ggenerator = bagpype.construction.Graph_constructor()
ggenerator.construct_graph(prot)

G = prot.graph
atoms_df = prot.atoms

# Map atom graph node -> (chain, resseq, icode).
# BagPype concatenates insertion codes onto atom.res_num (e.g. '100A') with no ins_code attr.
node_to_res = {}
for idx, atom in enumerate(atoms_df):
    ch = str(getattr(atom, "chain", "")).strip()
    raw_rnum = str(getattr(atom, "res_num", getattr(atom, "resseq", "0"))).strip()
    m = _RNUM_ICODE_RE.match(raw_rnum)
    if m is not None:
        rseq = int(m.group(1))
        rnum_icode = m.group(2)
    else:
        digits = re.sub(r"[^0-9-]", "", raw_rnum)
        rseq = int(digits) if digits else 0
        rnum_icode = ""
    raw_ic = getattr(atom, "ins_code", getattr(atom, "icode", ""))
    icode = "" if raw_ic is None else str(raw_ic).strip()
    if icode in (".", "?", "nan", "None"):
        icode = ""
    if not icode and rnum_icode:
        icode = rnum_icode
    aid = int(getattr(atom, "id", idx))
    node_to_res[aid] = (ch, rseq, icode)
    if idx not in node_to_res:
        node_to_res[idx] = (ch, rseq, icode)

nodes = sorted(G.nodes())
n_idx = {u: i for i, u in enumerate(nodes)}
N = len(nodes)

if N == 0:
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"residue_pi": {}, "n_atom_edges": 0, "n_weak_edges": 0}, fh)
    sys.exit(0)

edges_u, edges_v, edges_w, edges_weak = [], [], [], []
for u, v, data in G.edges(data=True):
    w = float(data.get("weight", 0.0))
    if not np.isfinite(w) or w <= 0.0:
        continue
    iu = n_idx[u]
    iv = n_idx[v]
    if iu == iv:
        continue
    edges_u.append(iu)
    edges_v.append(iv)
    edges_w.append(w)
    btypes = data.get("bond_type", [])
    if isinstance(btypes, str):
        btypes = [btypes]
    is_cov = any(
        "COVALENT" in str(bt).upper() or "DISULFIDE" in str(bt).upper()
        for bt in btypes
    )
    edges_weak.append(not is_cov)

u_arr = np.asarray(edges_u, dtype=np.int64)
v_arr = np.asarray(edges_v, dtype=np.int64)
w_arr = np.asarray(edges_w, dtype=np.float64)
weak_arr = np.asarray(edges_weak, dtype=bool)
n_edges = int(u_arr.size)

if n_edges == 0:
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"residue_pi": {}, "n_atom_edges": 0, "n_weak_edges": 0}, fh)
    sys.exit(0)

# Build full sparse atomistic Laplacian L (covalent + weak bonds) BEFORE residue aggregation
rows = np.concatenate([u_arr, v_arr, u_arr, v_arr])
cols = np.concatenate([v_arr, u_arr, u_arr, v_arr])
vals = np.concatenate([-w_arr, -w_arr, w_arr, w_arr])
L = csr_matrix((vals, (rows, cols)), shape=(N, N))

_n_comp, labels = connected_components(L != 0, directed=False)

# Source edges: weak edges incident to orthosteric residues (Amor & Barahona 2016)
src_weak_mask = np.zeros(n_edges, dtype=bool)
src_any_mask = np.zeros(n_edges, dtype=bool)
for e_i in range(n_edges):
    ru = node_to_res.get(nodes[int(u_arr[e_i])])
    rv = node_to_res.get(nodes[int(v_arr[e_i])])
    if ru in ortho_set or rv in ortho_set:
        src_any_mask[e_i] = True
        if weak_arr[e_i]:
            src_weak_mask[e_i] = True

src_edges = np.where(src_weak_mask)[0]
has_explicit_src = True
if src_edges.size == 0:
    src_edges = np.where(src_any_mask)[0]
if src_edges.size == 0:
    has_explicit_src = False
    weak_idx = np.where(weak_arr)[0]
    src_edges = weak_idx[:50] if weak_idx.size > 0 else np.arange(min(n_edges, 50))
src_edge_mask = np.zeros(n_edges, dtype=bool)
if has_explicit_src:
    src_edge_mask[src_edges] = True

# Group source edges by connected component and solve exact grounded Laplacian per component
comp_to_src = {}
for e_s in src_edges:
    c_id = int(labels[int(u_arr[e_s])])
    comp_to_src.setdefault(c_id, []).append(int(e_s))

pi_edge = np.zeros(n_edges, dtype=np.float64)
full_x = np.zeros(N, dtype=np.float64)

for c_id, c_src_edges in sorted(comp_to_src.items()):
    comp_nodes = np.where(labels == c_id)[0]
    if comp_nodes.size < 2:
        continue
    # Ground first node in canonical sorted order (x_u - x_v is gauge-invariant!)
    keep_idx = comp_nodes[1:]
    L_red = L[keep_idx][:, keep_idx].tocsc()
    solve_L = factorized(L_red)
    idx_map_red = {int(orig): k for k, orig in enumerate(keep_idx)}
    comp_edge_mask = (labels[u_arr] == c_id) & (labels[v_arr] == c_id)
    comp_edges = np.where(comp_edge_mask)[0]
    u_c = u_arr[comp_edges]
    v_c = v_arr[comp_edges]
    w_c = w_arr[comp_edges]

    for e_s in c_src_edges:
        rhs = np.zeros(keep_idx.size, dtype=np.float64)
        us = int(u_arr[e_s])
        vs = int(v_arr[e_s])
        if us in idx_map_red:
            rhs[idx_map_red[us]] += 1.0
        if vs in idx_map_red:
            rhs[idx_map_red[vs]] -= 1.0
        x_red = solve_L(rhs)
        full_x[comp_nodes] = 0.0
        full_x[keep_idx] = x_red
        diff = full_x[u_c] - full_x[v_c]
        pi_edge[comp_edges] += 0.5 * w_c * np.abs(diff)

# Amor & Barahona (2016) Eq. (7)-(9): exclude source edges (eliminating M_{s,s} self-propensity
# leak onto 1-hop non-orthosteric neighbors), report weak bonds only, normalize, sum per residue (no /deg)
use_weak = bool(np.any(weak_arr))
non_src_mask = (~src_edge_mask) if has_explicit_src else np.ones(n_edges, dtype=bool)
score_mask = (weak_arr & non_src_mask) if use_weak else non_src_mask
if not np.any(score_mask):
    score_mask = non_src_mask
pi_weak = np.where(score_mask, pi_edge, 0.0)
pi_total = float(np.sum(pi_weak))
if pi_total > 1e-12:
    pi_weak = pi_weak / pi_total

res_pi = {}
for e_i in range(n_edges):
    if not score_mask[e_i]:
        continue
    val = float(pi_weak[e_i])
    if val <= 0.0:
        continue
    ru = node_to_res.get(nodes[int(u_arr[e_i])])
    rv = node_to_res.get(nodes[int(v_arr[e_i])])
    if ru is not None:
        k = f"{ru[0]}|{ru[1]}|{ru[2]}"
        res_pi[k] = res_pi.get(k, 0.0) + val
    if rv is not None and rv != ru:
        k = f"{rv[0]}|{rv[1]}|{rv[2]}"
        res_pi[k] = res_pi.get(k, 0.0) + val

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(
        {
            "residue_pi": res_pi,
            "n_atom_edges": n_edges,
            "n_weak_edges": int(np.sum(weak_arr)),
            "n_src_edges": int(src_edges.size),
        },
        fh,
    )
"""


class BondToBondBagPypeSolver:
    """Official ``bagpype`` atomistic bond-to-bond propensity solver (Track B-Physics).

    Canonicalizes coordinates via ``canonicalize_se3_structure`` for exact 0.0 SE(3) drift,
    invokes ``.tools/envs/biophys/bin/python`` lazily via subprocess (``cwd=tmpdir``) on a clean
    PDB written by ``write_cleaned_pdb``, solves ``L_w^+`` directly on the full atomistic bond
    graph before residue aggregation, excludes source edges before normalizing and summing
    weak-bond propensities per residue (Amor & Barahona 2016 Eq. 7-9), and applies conditional
    quantile regression ``p_R`` (Eq. 13-14). Tier R3 Cα-only structures are unsupported.
    """

    def __init__(
        self,
        timeout_sec: float | None = None,
        *,
        canonicalize_se3: bool = True,
    ) -> None:
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self._canonicalize = bool(canonicalize_se3)
        self.metadata = SolverMetadata(
            solver_name="bond_to_bond_bagpype",
            family="kirchhoff_graph",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=0.69,
            hyperparameters={
                "backend": "bagpype",
                "atomistic_laplacian": True,
                "weak_bonds_only": True,
                "exclude_source_edges": True,
                "degree_normalized": False,
                "conditional_quantile": True,
                "se3_canonicalized": self._canonicalize,
                "raw_native_se3_drift": {"1BTL": 0.69},
                "r3_compatible": False,
                "timeout_sec": resolve_solver_timeout_sec(self.timeout_sec),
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
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "BondToBondBagPypeSolver requires heavy-atom coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        keys = [r.key for r in structure.residues]
        n = len(keys)
        if n == 0:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=[],
                residue_scores=[],
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        py_exe = biophys_python_path()
        if not py_exe.exists():
            raise FileNotFoundError(
                f"Biophys Python environment not found at {py_exe}. "
                "Install the biophys environment before running BondToBondBagPypeSolver."
            )

        work_structure = canonicalize_se3_structure(structure) if self._canonicalize else structure
        ortho_key_set = set(orthosteric_keys)
        with tempfile.TemporaryDirectory(prefix="bagpype_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "clean.pdb"
            ortho_json = tmp / "ortho.json"
            out_json = tmp / "out.json"
            worker_py = tmp / "run_bagpype.py"

            res_map = write_cleaned_pdb(
                work_structure,
                pdb_path,
                preserve_order=not self._canonicalize,
            )
            ortho_specs = [
                {
                    "pdb_chain": entry["pdb_chain"],
                    "resseq": entry["resseq"],
                    "icode": entry["icode"],
                }
                for entry in res_map
                if entry["key"] in ortho_key_set
            ]
            ortho_json.write_text(json.dumps(ortho_specs), encoding="utf-8")
            worker_py.write_text(_BAGPYPE_WORKER_SCRIPT, encoding="utf-8")

            proc = subprocess.run(
                [str(py_exe), str(worker_py), str(pdb_path), str(ortho_json), str(out_json)],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self.timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"BagPype subprocess failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                )

            payload = json.loads(out_json.read_text(encoding="utf-8"))

        res_pi_map: dict[str, float] = payload.get("residue_pi", {})
        raw_pi = np.zeros(n, dtype=np.float64)
        for entry in res_map:
            lookup = f"{entry['pdb_chain']}|{entry['resseq']}|{entry['icode']}"
            if lookup in res_pi_map:
                raw_pi[int(entry["idx"])] = float(res_pi_map[lookup])

        ortho_orig = resolve_orthosteric_indices(structure, orthosteric_keys)
        if ortho_orig:
            min_d = np.min(structure.ca_dmat[:, ortho_orig], axis=1)
            non_ortho = np.ones(n, dtype=bool)
            non_ortho[ortho_orig] = False
            scores = conditional_quantile_score(raw_pi, min_d, valid_mask=non_ortho)
        else:
            scores = raw_pi

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


__all__ = [
    "BondToBondBagPypeSolver",
    "BondToBondTrackADetrendedSolver",
    "BondToBondTrackASolver",
    "GNMMarkovDetrendedSolver",
    "GNMMarkovSolver",
    "QDGPSaarinenSolver",
    "RINBetweennessSolver",
    "STTKirchhoffDetrendedSolver",
    "STTKirchhoffSolver",
]
