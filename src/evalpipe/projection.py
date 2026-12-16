"""Size-Invariant Standardized Projection Layer (docs/protocol/evaluation_protocol.md §5).

Projects residue-, edge-, or pocket-level raw scores through an identical,
percolation-proof, burial-safe pipeline into non-overlapping Top-5 distal
allosteric site predictions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata

from evalpipe.metrics import evaluate_top5_hits, jaccard_index
from evalpipe.models import ProjectedSite, ProjectionResult

if TYPE_CHECKING:
    from evalpipe.hygiene import CleanedStructure


def _sanitize_finite(arr: np.ndarray) -> np.ndarray:
    """Replace any NaN/Inf values with 0.0 and return float64 copy."""
    return np.nan_to_num(
        np.asarray(arr, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def _score_prioritized_cohesive_clusters(
    cand_dmat: np.ndarray,
    cand_scores: np.ndarray,
    sigma_surf: float,
    max_diameter_A: float,
    *,
    cand_keys: Sequence[str] | None = None,
    cand_tie_ranks: Sequence[int] | None = None,
    ca_coords: np.ndarray | None = None,
    top_m_score_mean: int = 5,
    score_cohesion_sigma: float = 1.4,
) -> list[list[int]]:
    """Run Score-Prioritized Cohesive Core Clustering with hard diameter cap ``<= max_diameter_A``.

    Candidates are processed in deterministic descending score order (breaking ties by
    chain-interleaved ``cand_tie_ranks`` when supplied, else canonical residue
    key or Cα coordinates). Each candidate ``u`` is assigned to the qualifying existing
    cluster ``C`` satisfying BOTH:
      (a) hard diameter cap: ``max_{v in C} d(u, v) <= max_diameter_A + 1e-12``, and
      (b) score-cohesion guard: ``score(u) >= cluster_top5_mean(C) - score_cohesion_sigma * sigma_surf - 1e-12``.
    Among qualifying clusters, ``u`` prefers the primary (largest) cohesive cluster,
    breaking ties by minimum ``mean_{v in C} d(u, v)`` (within ``1e-12``) and then by
    cluster seed tie-rank / canonical key. If no cluster qualifies, ``u`` opens a new
    cluster ``[u]``.

    This eliminates unweighted background-noise bridging and fringe-satellite splitting
    while guaranteeing ``max_diameter_A`` strictly on every emitted cluster and
    preserving exact SE(3) and residue-order permutation invariance.
    """
    m = cand_dmat.shape[0]
    if m == 0:
        return []
    if m == 1:
        return [[0]]

    use_tie_ranks = cand_tie_ranks is not None
    tie_rank_ints: list[int] = [int(r) for r in cand_tie_ranks] if cand_tie_ranks is not None else []
    if use_tie_ranks:
        key_strs: list[str] = [str(k) for k in cand_keys] if cand_keys is not None else [str(i) for i in range(m)]
        order = sorted(range(m), key=lambda i: (-float(cand_scores[i]), tie_rank_ints[i]))
    elif cand_keys is not None:
        key_strs = [str(k) for k in cand_keys]
        order = sorted(range(m), key=lambda i: (-float(cand_scores[i]), key_strs[i]))
    elif ca_coords is not None:
        ca = np.asarray(ca_coords, dtype=np.float64).reshape(m, 3)
        key_strs = [f"{ca[i, 0]:.12g},{ca[i, 1]:.12g},{ca[i, 2]:.12g}" for i in range(m)]
        order = sorted(
            range(m),
            key=lambda i: (-float(cand_scores[i]), (float(ca[i, 0]), float(ca[i, 1]), float(ca[i, 2]))),
        )
    else:
        key_strs = [str(i) for i in range(m)]
        order = sorted(range(m), key=lambda i: (-float(cand_scores[i]), i))

    cohesion_margin = float(score_cohesion_sigma) * max(0.0, float(sigma_surf))
    top_m = max(1, int(top_m_score_mean))

    clusters: list[list[int]] = []
    cluster_seed_keys: list[str] = []
    cluster_seed_ranks: list[int] = []
    cluster_top_sums: list[float] = []
    cluster_top_counts: list[int] = []

    for u in order:
        s_u = float(cand_scores[u])
        best_cid: int | None = None
        best_size = -1
        best_mean_d = math.inf
        best_seed_key = ""
        best_seed_rank = math.inf

        for cid, members in enumerate(clusters):
            top_mean = cluster_top_sums[cid] / float(cluster_top_counts[cid])
            if s_u < top_mean - cohesion_margin - 1e-12:
                continue

            dists_to_c = cand_dmat[u, members]
            if float(dists_to_c.max()) > max_diameter_A + 1e-12:
                continue

            c_size = len(members)
            mean_d = float(dists_to_c.mean())
            seed_key = cluster_seed_keys[cid]
            seed_rank = cluster_seed_ranks[cid]
            tie_better = (
                seed_rank < best_seed_rank
                if use_tie_ranks
                else seed_key < best_seed_key
            )
            is_better = (
                best_cid is None
                or c_size > best_size
                or (
                    c_size == best_size
                    and (
                        mean_d < best_mean_d - 1e-12
                        or (abs(mean_d - best_mean_d) <= 1e-12 and tie_better)
                    )
                )
            )

            if is_better:
                best_cid = cid
                best_size = c_size
                best_mean_d = mean_d
                best_seed_key = seed_key
                best_seed_rank = seed_rank

        if best_cid is not None:
            clusters[best_cid].append(u)
            if cluster_top_counts[best_cid] < top_m:
                cluster_top_sums[best_cid] += s_u
                cluster_top_counts[best_cid] += 1
        else:
            clusters.append([u])
            cluster_seed_keys.append(key_strs[u])
            cluster_seed_ranks.append(tie_rank_ints[u] if use_tie_ranks else len(clusters) - 1)
            cluster_top_sums.append(s_u)
            cluster_top_counts.append(1)

    return clusters


def project_raw_scores_to_residues(
    raw: Any,
    mode: Literal["residue", "edge", "pocket"] = "residue",
    *,
    n_residues: int | None = None,
    normalize: Literal["minmax", "rank"] | None = None,
    edge_agg: Literal["degree_mean", "max"] = "degree_mean",
    adjacency: np.ndarray | None = None,
) -> np.ndarray:
    """Step P1: Project raw residue, edge/bond, or pocket scores onto per-residue scores.

    Parameters
    ----------
    raw:
        - ``mode="residue"``: 1D array-like of shape ``(N,)`` or ``dict[int, float]``
          (requires ``n_residues`` when passing a dict).
        - ``mode="edge"``: 2D array-like of shape ``(N, N)`` representing edge/bond
          scores ``M_e``, or a sequence of ``(i, j, score)`` tuples (requires ``n_residues``).
        - ``mode="pocket"``: sequence of ``(member_indices, score)`` tuples or dicts
          with keys ``"indices"``/``"residue_indices"`` and ``"score"`` (requires ``n_residues``).
    mode:
        One of ``"residue"``, ``"edge"``, or ``"pocket"``.
    n_residues:
        Number of residues ``N`` (required for dict residue input, edge-list input,
        and pocket mode).
    normalize:
        Optional per-protein normalization: ``"minmax"``, ``"rank"``, or ``None``.
    edge_agg:
        Edge aggregation rule for ``mode="edge"``:
        - ``"degree_mean"`` (default): :math:`s_i = \\frac{1}{\\deg(i)} \\sum_{e \\ni i} M_e`
          with ``0.0`` for zero-degree residues.
        - ``"max"``: max incident edge score (ablation), ``0.0`` for zero-degree residues.
    adjacency:
        Optional ``(N, N)`` boolean/numeric adjacency matrix defining incident edges
        for ``mode="edge"``. When omitted, non-zero off-diagonal entries of ``raw``
        define incident edges.

    Returns
    -------
    np.ndarray
        Finite 1D ``float64`` array of shape ``(N,)``.
    """
    if mode == "residue":
        if isinstance(raw, Mapping):
            if n_residues is None:
                raise ValueError("n_residues is required when raw is a mapping in residue mode.")
            scores = np.zeros(n_residues, dtype=np.float64)
            for idx, val in raw.items():
                i = int(idx)
                if 0 <= i < n_residues:
                    scores[i] = float(val)
        else:
            scores = np.asarray(raw, dtype=np.float64).reshape(-1)
            if n_residues is not None and scores.shape[0] != n_residues:
                raise ValueError(
                    f"Residue score length {scores.shape[0]} != n_residues {n_residues}."
                )
        scores = _sanitize_finite(scores)

    elif mode == "edge":
        arr = np.asarray(raw, dtype=object)
        if arr.ndim == 2 and (arr.shape[0] == arr.shape[1] and (n_residues is None or arr.shape[0] == n_residues)):
            mat = _sanitize_finite(np.asarray(raw, dtype=np.float64))
            n = mat.shape[0]
            np.fill_diagonal(mat, 0.0)
            if adjacency is not None:
                adj = np.asarray(adjacency, dtype=bool)
                if adj.shape != (n, n):
                    raise ValueError(f"adjacency shape {adj.shape} != {(n, n)}.")
                adj = adj.copy()
                np.fill_diagonal(adj, False)
            else:
                adj = mat != 0.0
                np.fill_diagonal(adj, False)
        else:
            if n_residues is None:
                raise ValueError("n_residues is required for edge-list input in edge mode.")
            n = int(n_residues)
            mat = np.zeros((n, n), dtype=np.float64)
            adj = np.zeros((n, n), dtype=bool)
            for item in raw:
                i_raw, j_raw, val = item
                i, j = int(i_raw), int(j_raw)
                if i == j or not (0 <= i < n and 0 <= j < n):
                    continue
                v = float(val) if math.isfinite(float(val)) else 0.0
                mat[i, j] = v
                mat[j, i] = v
                adj[i, j] = True
                adj[j, i] = True
            if adjacency is not None:
                adj = np.asarray(adjacency, dtype=bool).copy()
                np.fill_diagonal(adj, False)

        scores = np.zeros(n, dtype=np.float64)
        degrees = adj.sum(axis=1)
        if edge_agg == "degree_mean":
            incident_sum = np.where(adj, mat, 0.0).sum(axis=1)
            nz = degrees > 0
            scores[nz] = incident_sum[nz] / degrees[nz]
        elif edge_agg == "max":
            for i in range(n):
                if degrees[i] > 0:
                    scores[i] = float(mat[i, adj[i]].max())
        else:
            raise ValueError(f"Unsupported edge_agg: {edge_agg!r}")

    elif mode == "pocket":
        if n_residues is None:
            raise ValueError("n_residues is required for mode='pocket'.")
        n = int(n_residues)
        scores = np.zeros(n, dtype=np.float64)
        assigned = np.zeros(n, dtype=bool)
        for pocket in raw:
            if isinstance(pocket, Mapping):
                indices = pocket.get("indices", pocket.get("residue_indices", ()))
                p_score = float(pocket.get("score", 0.0))
            else:
                indices, p_score_raw = pocket
                p_score = float(p_score_raw)
            if not math.isfinite(p_score):
                p_score = 0.0
            for idx in indices:
                i = int(idx)
                if 0 <= i < n:
                    if not assigned[i]:
                        scores[i] = p_score
                        assigned[i] = True
                    else:
                        scores[i] = max(scores[i], p_score)
    else:
        raise ValueError(f"Unsupported projection mode: {mode!r}")

    scores = _sanitize_finite(scores)

    if normalize is None:
        return scores
    if scores.size == 0:
        return scores
    if normalize == "minmax":
        s_min = float(scores.min())
        s_max = float(scores.max())
        if s_max > s_min:
            return (scores - s_min) / (s_max - s_min)
        return np.zeros_like(scores)
    if normalize == "rank":
        if scores.size == 1:
            return np.zeros_like(scores)
        ranks = rankdata(scores, method="average")
        return (ranks - 1.0) / float(scores.size - 1)
    raise ValueError(f"Unsupported normalize mode: {normalize!r}")


def compute_ortho_exclusion_mask(
    n: int,
    ca_coords: np.ndarray,
    ortho_indices: Sequence[int] | set[int],
    heavy_atoms_by_idx: Sequence[Sequence[tuple[str, str, np.ndarray]]] | None = None,
    ortho_partner_coords: np.ndarray | None = None,
    ortho_buffer_A: float = 0.0,
) -> np.ndarray:
    """Boolean mask of orthosteric residues plus optional ``ortho_buffer_A`` around partner atoms.

    Masks ``ortho_indices`` directly. Default ``ortho_buffer_A = 0.0`` (orthosteric
    residues are already curated at 4.5 Å heavy-atom contact). Applies ``ortho_buffer_A``
    strictly around ``ortho_partner_coords`` (ligand/DNA heavy atoms) only when both
    ``ortho_partner_coords`` and ``ortho_buffer_A > 0`` are supplied.
    """
    ca = np.asarray(ca_coords, dtype=np.float64).reshape(-1, 3)
    mask = np.zeros(n, dtype=bool)
    for idx in ortho_indices:
        ii = int(idx)
        if 0 <= ii < n:
            mask[ii] = True

    if ortho_partner_coords is None or ortho_buffer_A <= 0.0:
        return mask

    partner_arr = np.asarray(ortho_partner_coords, dtype=np.float64)
    if partner_arr.size == 0:
        return mask

    tree = cKDTree(partner_arr.reshape(-1, 3))
    for i in range(n):
        if mask[i]:
            continue
        if heavy_atoms_by_idx is not None and i < len(heavy_atoms_by_idx) and heavy_atoms_by_idx[i]:
            res_atoms = np.vstack(
                [np.asarray(a[2], dtype=np.float64).reshape(1, 3) for a in heavy_atoms_by_idx[i]]
            )
        else:
            res_atoms = ca[i : i + 1]
        dists, _ = tree.query(res_atoms, k=1)
        if float(np.min(dists)) <= float(ortho_buffer_A):
            mask[i] = True
    return mask


def build_surface_and_distal_mask(
    ca_coords: np.ndarray,
    heavy_atoms_by_idx: Sequence[Sequence[tuple[str, str, np.ndarray]]] | None,
    rsasa: np.ndarray,
    ca_neighbors_10a: np.ndarray,
    ortho_indices: Sequence[int] | set[int],
    ortho_partner_coords: np.ndarray | None = None,
    ortho_buffer_A: float = 0.0,
    rsasa_min: float = 0.05,
    burial_pct: float = 90.0,
    exclude_indices: Sequence[int] | set[int] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step P2: Build orthosteric-excluded distal mask and burial-safe surface mask (Protocol v3.4).

    Masks out all ``ortho_indices`` directly (and any optional ``exclude_indices``,
    such as ``known_secondary_allosteric_residues``). Because manifest
    ``orthosteric_residues`` are already curated via 4.5 Å ligand heavy-atom contact
    with >= 6.0 Å orthosteric-allosteric separation, the explicit runtime default is
    ``ortho_buffer_A = 0.0`` (zero extra double-buffering). When a caller explicitly
    supplies both ``ortho_partner_coords`` and ``ortho_buffer_A > 0``, any residue
    with a heavy atom within ``ortho_buffer_A`` of ``ortho_partner_coords`` is also
    masked. Applies the burial-safe surface filter:
    ``(rsasa >= rsasa_min) | (ca_neighbors_10a <= np.percentile(ca_neighbors_10a, burial_pct))``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(distal_mask, surface_mask, eligible_mask)`` as boolean arrays of shape ``(N,)``.
    """
    ca = np.asarray(ca_coords, dtype=np.float64).reshape(-1, 3)
    n = ca.shape[0]
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty.copy(), empty.copy()

    rsasa_arr = _sanitize_finite(np.asarray(rsasa, dtype=np.float64)).reshape(n)
    neigh_arr = _sanitize_finite(np.asarray(ca_neighbors_10a, dtype=np.float64)).reshape(n)

    is_ortho_or_buffer = compute_ortho_exclusion_mask(
        n=n,
        ca_coords=ca,
        ortho_indices=ortho_indices,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
        ortho_partner_coords=ortho_partner_coords,
        ortho_buffer_A=ortho_buffer_A,
    )

    is_excluded = np.zeros(n, dtype=bool)
    for idx in exclude_indices:
        ii = int(idx)
        if 0 <= ii < n:
            is_excluded[ii] = True

    distal_mask = (~is_ortho_or_buffer) & (~is_excluded)
    burial_thresh = float(np.percentile(neigh_arr, burial_pct))
    surface_mask = (rsasa_arr >= rsasa_min) | (neigh_arr <= burial_thresh)
    eligible_mask = distal_mask & surface_mask
    return distal_mask, surface_mask, eligible_mask


def compute_k_cand(n_surf: int) -> int:
    """Step P3a: Adaptive surface-area-scaled candidate pool size (Protocol v3.4).

    For ``n_surf < 15``, returns ``n_surf``. Otherwise:
    :math:`k_{\\text{cand}}(N_{\\text{surf}}) = \\min(N_{\\text{surf}}, \\min(\\max(15, \\lfloor 0.40 N_{\\text{surf}} \\rfloor), \\max(60, \\lceil 1.3 \\cdot N_{\\text{surf}}^{2/3} \\rceil)))`.
    Ensures compact proteins (e.g., ``N_surf = 150–200``) retain >= 60 candidate slots
    (5 x 12-residue pockets) without truncating Pocket #5, while converging identically
    to ``ceil(1.3 * N_surf^{2/3})`` on medium and large proteins (``N_surf >= 315``).
    """
    if n_surf <= 0:
        return 0
    if n_surf < 15:
        return int(n_surf)
    raw_k = math.ceil(1.3 * (float(n_surf) ** (2.0 / 3.0)))
    cap_k = max(15, math.floor(0.40 * n_surf))
    return min(int(n_surf), min(cap_k, max(60, raw_k)))


def detect_elongated_coiled_coil(
    ca_coords: np.ndarray,
    *,
    aspect_ratio_threshold: float = 3.0,
    max_n: int = 250,
) -> bool:
    """Auto-detect elongated coiled-coil structures (e.g., 1NKP) via principal-axis aspect ratio.

    Returns True when ``N <= max_n`` and the ratio of the first to second principal
    axis standard deviation (singular values of centered Cα coordinates) exceeds
    ``aspect_ratio_threshold`` (default 3.0).
    """
    ca = np.asarray(ca_coords, dtype=np.float64).reshape(-1, 3)
    n = ca.shape[0]
    if n < 3 or n > max_n:
        return False
    centered = ca - ca.mean(axis=0, keepdims=True)
    singular_vals = np.linalg.svd(centered, compute_uv=False)
    if singular_vals.size < 2 or singular_vals[1] <= 1e-12:
        return singular_vals[0] > 1e-12
    aspect_ratio = float(singular_vals[0] / singular_vals[1])
    return aspect_ratio > aspect_ratio_threshold


def compute_geodesic_distance_matrix(
    ca_coords: np.ndarray,
    *,
    contact_cutoff_A: float = 8.0,
) -> np.ndarray:
    """Compute Cα contact-graph geodesic shortest-path distance matrix.

    Edges connect residue pairs with Euclidean Cα distance ``<= contact_cutoff_A``,
    weighted by Euclidean Cα distance. Disconnected pairs fall back to Euclidean
    Cα distance so every entry is finite.
    """
    ca = np.asarray(ca_coords, dtype=np.float64).reshape(-1, 3)
    n = ca.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    euclid = cdist(ca, ca)
    mask = (euclid > 0.0) & (euclid <= contact_cutoff_A)
    rows, cols = np.where(mask)
    weights = euclid[rows, cols]
    graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
    geo = shortest_path(graph, directed=False, unweighted=False)
    disconnected = ~np.isfinite(geo)
    geo[disconnected] = euclid[disconnected]
    geo = 0.5 * (geo + geo.T)
    np.fill_diagonal(geo, 0.0)
    return geo


def project_to_top5_sites(
    scores: np.ndarray | Sequence[float],
    ca_coords: np.ndarray,
    residue_keys: Sequence[str],
    *,
    heavy_atoms_by_idx: Sequence[Sequence[tuple[str, str, np.ndarray]]] | None = None,
    rsasa: np.ndarray | None = None,
    ca_neighbors_10a: np.ndarray | None = None,
    ortho_indices: Sequence[int] | set[int] = (),
    ortho_partner_coords: np.ndarray | None = None,
    ortho_buffer_A: float = 0.0,
    exclude_indices: Sequence[int] | set[int] = (),
    rsasa_min: float = 0.05,
    burial_pct: float = 90.0,
    use_geodesic: bool | None = None,
    geodesic_cutoff_A: float = 8.0,
    max_diameter_A: float = 24.0,
    min_cluster_size: int = 3,
    min_centroid_sep_A: float = 8.0,
    top_k_sites: int = 5,
    top_m_score_mean: int = 5,
) -> ProjectionResult:
    """Steps P2 + P3: Size-Invariant Percolation-Proof Projection to Top-5 Sites (Protocol v3.4).

    Canonical universal projection settings:
    - Explicit runtime ``ortho_buffer_A = 0.0`` (orthosteric residues are curated at 4.5 Å
      heavy-atom contact with >= 6.0 Å orthosteric-allosteric separation).
    - Candidate pool ``k_cand = min(n_above_floor, floor(0.40 * N_surf), max(60, ceil(1.3 * N_surf^(2/3))))``.
    - Hazen midpoint probit normal-scores ``Phi^{-1}((r - 0.5) / N_surf)`` uniformly over all
      ``N_surf`` eligible residues (monotone-transform invariant, unit-scale ``sigma_surf = 1.0``).
    - Score-Prioritized Cohesive Core Clustering with ``score_cohesion_sigma = 1.4`` and
      hard cluster diameter cap ``max_diameter_A = 24.0 Å``.

    Parameters
    ----------
    scores:
        Continuous per-residue scores of length ``N``.
    ca_coords:
        ``(N, 3)`` Cα coordinates in Ångströms.
    residue_keys:
        Canonical residue keys ``"<auth_asym_id>:<auth_seq_id><ins_code>"`` of length ``N``.
    heavy_atoms_by_idx:
        Per-residue list of ``(atom_name, element, xyz)`` tuples when optional
        ``ortho_buffer_A > 0`` heavy-atom ligand buffering is explicitly requested.
    rsasa:
        Per-residue relative SASA ``(N,)``. Defaults to ``1.0`` if ``None``.
    ca_neighbors_10a:
        Per-residue 10 Å Cα neighbor counts ``(N,)``. Computed from ``ca_coords`` if ``None``.
    ortho_indices:
        Indices of orthosteric residues to mask directly.
    ortho_partner_coords:
        Optional ``(M, 3)`` heavy-atom coordinates of orthosteric ligand/DNA partner
        (``ortho_buffer_A`` applies strictly around these partner atoms when ``> 0.0``).
    ortho_buffer_A:
        Additional heavy-atom buffer around ``ortho_partner_coords`` (default ``0.0 Å``).
    exclude_indices:
        Optional indices to exclude from distal evaluation & clustering (e.g., known
        secondary allosteric residues).
    use_geodesic:
        Force contact-graph geodesic clustering (``True``), Euclidean (``False``),
        or auto-detect elongated coiled-coils (``None``, default).
    max_diameter_A:
        Hard cluster diameter cap in Ångströms (default ``24.0 Å``).
    min_cluster_size:
        Minimum residues required per emitted site (default ``3``).
    min_centroid_sep_A:
        Minimum Euclidean centroid separation between emitted sites (default ``8.0 Å``).
    top_k_sites:
        Maximum number of non-overlapping sites to emit (default ``5``).
    top_m_score_mean:
        Number of highest-scoring member residues averaged for size-normalized
        cluster ranking (default ``5``).
    """
    ca = np.asarray(ca_coords, dtype=np.float64).reshape(-1, 3)
    n = len(residue_keys)
    if ca.shape[0] != n:
        raise ValueError(f"ca_coords length {ca.shape[0]} != residue_keys length {n}.")

    score_arr = _sanitize_finite(np.asarray(scores, dtype=np.float64).reshape(n))

    if rsasa is None:
        rsasa_arr = np.ones(n, dtype=np.float64)
    else:
        rsasa_arr = _sanitize_finite(np.asarray(rsasa, dtype=np.float64).reshape(n))

    if ca_neighbors_10a is None:
        if n > 0:
            dmat_full = cdist(ca, ca)
            neigh_arr = ((dmat_full > 0.0) & (dmat_full <= 10.0)).sum(axis=1).astype(np.float64)
        else:
            neigh_arr = np.zeros(0, dtype=np.float64)
    else:
        neigh_arr = _sanitize_finite(np.asarray(ca_neighbors_10a, dtype=np.float64).reshape(n))

    distal_mask, surface_mask, eligible_mask = build_surface_and_distal_mask(
        ca_coords=ca,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
        rsasa=rsasa_arr,
        ca_neighbors_10a=neigh_arr,
        ortho_indices=ortho_indices,
        ortho_partner_coords=ortho_partner_coords,
        ortho_buffer_A=ortho_buffer_A,
        rsasa_min=rsasa_min,
        burial_pct=burial_pct,
        exclude_indices=exclude_indices,
    )

    n_ortho_masked = int((~distal_mask).sum())
    eligible_idx = np.flatnonzero(eligible_mask)
    n_surf = int(eligible_idx.size)
    elig_scores = score_arr[eligible_idx] if n_surf > 0 else np.zeros(0, dtype=np.float64)

    # Uniform floor exclusion without a 50% sparsity cliff: never admit constant-floor
    # background residues into k_cand, while computing Hazen midpoint probit uniformly
    # over all n_surf eligible residues below so 49% vs 51% floor background creates
    # zero discontinuity.
    s_min_elig = float(np.min(elig_scores)) if n_surf > 0 else 0.0
    above_floor_mask = elig_scores > s_min_elig + 1e-12 if n_surf > 0 else np.zeros(0, dtype=bool)
    n_above_floor = int(np.sum(above_floor_mask))
    base_k_cand = compute_k_cand(n_surf)
    k_cand = min(base_k_cand, n_above_floor)

    used_geodesic = (
        bool(use_geodesic)
        if use_geodesic is not None
        else detect_elongated_coiled_coil(ca)
    )

    sites: list[ProjectedSite] = []
    if k_cand >= min_cluster_size:
        # Chain-interleaved canonical tie-breaking eliminates Chain-A lexicographical
        # dominance on symmetric homodimers while preserving strict permutation invariance.
        # Within each exact score tie, residues are ordered round-robin across chains by
        # (rank_within_chain, chain, key).
        elig_canon = sorted(
            (int(i) for i in eligible_idx),
            key=lambda i: (-float(score_arr[i]), str(residue_keys[i])),
        )
        elig_sorted: list[int] = []
        pos_cursor = 0
        while pos_cursor < len(elig_canon):
            tie_score = float(score_arr[elig_canon[pos_cursor]])
            end_cursor = pos_cursor + 1
            while (
                end_cursor < len(elig_canon)
                and abs(float(score_arr[elig_canon[end_cursor]]) - tie_score) <= 1e-12
            ):
                end_cursor += 1
            block = elig_canon[pos_cursor:end_cursor]
            if len(block) > 1:
                by_chain: dict[str, list[int]] = {}
                for idx_r in block:
                    rk = str(residue_keys[idx_r])
                    ch = rk.split(":", 1)[0] if ":" in rk else ""
                    by_chain.setdefault(ch, []).append(idx_r)
                if len(by_chain) > 1:
                    chain_names = sorted(by_chain.keys())
                    max_len = max(len(by_chain[c]) for c in chain_names)
                    interleaved: list[int] = []
                    for r_pos in range(max_len):
                        for ch in chain_names:
                            if r_pos < len(by_chain[ch]):
                                interleaved.append(by_chain[ch][r_pos])
                    block = interleaved
            elig_sorted.extend(block)
            pos_cursor = end_cursor

        # Tightened boundary tie-block expansion capped at base_k_cand + n_chains prevents
        # candidate pool inflation on discrete pocket-constant solvers while avoiding
        # mid-tie chain splits on symmetric oligomers.
        n_chains = max(
            1,
            len(
                {
                    str(residue_keys[int(i)]).split(":", 1)[0]
                    if ":" in str(residue_keys[int(i)])
                    else ""
                    for i in eligible_idx
                }
            ),
        )
        eff_k = k_cand
        max_tie_k = min(n_above_floor, base_k_cand + n_chains)
        if eff_k < max_tie_k:
            boundary_score = float(score_arr[elig_sorted[eff_k - 1]])
            while (
                eff_k < max_tie_k
                and abs(float(score_arr[elig_sorted[eff_k]]) - boundary_score) <= 1e-12
            ):
                eff_k += 1
        k_cand = eff_k
        cand_idx = np.asarray(elig_sorted[:k_cand], dtype=np.int64)
        elig_rank_map = {g_idx: rank_pos for rank_pos, g_idx in enumerate(elig_sorted)}
        cand_tie_ranks = [elig_rank_map[int(i)] for i in cand_idx]

        if used_geodesic:
            full_geo = compute_geodesic_distance_matrix(ca, contact_cutoff_A=geodesic_cutoff_A)
            cand_dmat = full_geo[np.ix_(cand_idx, cand_idx)]
        else:
            cand_dmat = cdist(ca[cand_idx], ca[cand_idx])

        cand_dmat = 0.5 * (cand_dmat + cand_dmat.T)
        np.fill_diagonal(cand_dmat, 0.0)

        # Hazen midpoint probit normal-scores Phi^{-1}((rank - 0.5) / N_surf) computed
        # uniformly over all n_surf eligible residues guarantee exact invariance to
        # strictly monotone score transforms without a 50% sparsity cliff, while locking
        # score_cohesion_sigma = 1.4.
        z_full = np.full(n, -10.0, dtype=np.float64)
        scale_global_idx = eligible_idx
        scale_scores = score_arr[scale_global_idx]
        if scale_scores.size > 0:
            if float(np.ptp(scale_scores)) <= 1e-12:
                z_scale = np.zeros(scale_scores.size, dtype=np.float64)
                sigma_surf = 0.0
            else:
                ranks = rankdata(scale_scores, method="average")
                u_prob = np.clip(
                    (ranks - 0.5) / float(scale_scores.size),
                    1e-6,
                    1.0 - 1e-6,
                )
                z_scale = np.asarray(norm.ppf(u_prob), dtype=np.float64)
                # Standard normal probit scale is analytically unit variance (1.0),
                # eliminating the 50% MAD collapse cliff when floor ties cross 50%.
                sigma_surf = 1.0
            z_full[scale_global_idx] = z_scale
        else:
            sigma_surf = 0.0

        cand_z_scores = z_full[cand_idx]
        cand_keys = [str(residue_keys[i]) for i in cand_idx]

        cluster_groups = _score_prioritized_cohesive_clusters(
            cand_dmat,
            cand_z_scores,
            sigma_surf=sigma_surf,
            max_diameter_A=max_diameter_A,
            cand_keys=cand_keys,
            cand_tie_ranks=cand_tie_ranks,
            ca_coords=ca[cand_idx],
            top_m_score_mean=top_m_score_mean,
            score_cohesion_sigma=1.4,
        )

        raw_clusters: list[tuple[float, float, int, int, np.ndarray, float, list[int]]] = []
        for local_list in cluster_groups:
            local_members = np.asarray(local_list, dtype=np.int64)
            if local_members.size < min_cluster_size:
                continue
            global_members = [int(cand_idx[m]) for m in local_members]
            sorted_members = sorted(
                global_members,
                key=lambda m: (-float(z_full[m]), elig_rank_map[m]),
            )

            top_z = [float(z_full[m]) for m in sorted_members[:top_m_score_mean]]
            rank_score = float(np.mean(top_z))
            top_scores = [float(score_arr[m]) for m in sorted_members[:top_m_score_mean]]
            cluster_score = float(np.mean(top_scores))
            centroid = ca[sorted_members].mean(axis=0)
            sub_dmat = cand_dmat[np.ix_(local_members, local_members)]
            max_diam = float(sub_dmat.max()) if sub_dmat.size > 0 else 0.0
            raw_clusters.append(
                (
                    rank_score,
                    cluster_score,
                    len(sorted_members),
                    elig_rank_map[sorted_members[0]],
                    centroid,
                    max_diam,
                    sorted_members,
                )
            )

        # Deterministic monotone-invariant ranking preserving chain-interleaved tie order.
        raw_clusters.sort(key=lambda item: (-item[0], -item[2], item[3]))

        selected_centroids: list[np.ndarray] = []
        for _rank_score, cluster_score, n_mem, _lead_rank, centroid, max_diam, sorted_members in raw_clusters:
            if len(sites) >= top_k_sites:
                break
            if any(
                float(np.linalg.norm(centroid - prev)) < min_centroid_sep_A
                for prev in selected_centroids
            ):
                continue
            selected_centroids.append(centroid)
            sites.append(
                ProjectedSite(
                    rank=len(sites) + 1,
                    score=cluster_score,
                    centroid_xyz=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                    residue_keys=[str(residue_keys[m]) for m in sorted_members],
                    n_residues=n_mem,
                    max_diameter_A=max_diam,
                )
            )

    return ProjectionResult(
        n_total=n,
        n_orthosteric_masked=n_ortho_masked,
        n_surface_eligible=n_surf,
        k_cand=k_cand,
        used_geodesic=used_geodesic,
        per_residue_scores=[float(x) for x in score_arr],
        surface_mask=[bool(x) for x in surface_mask],
        distal_mask=[bool(x) for x in distal_mask],
        sites=sites,
    )


def project_cleaned_structure(
    structure: CleanedStructure,
    scores: np.ndarray | Sequence[float],
    ortho_keys: Sequence[str] | set[str] = (),
    *,
    ortho_partner_coords: np.ndarray | None = None,
    exclude_keys: Sequence[str] | set[str] = (),
    **kwargs: Any,
) -> ProjectionResult:
    """Convenience wrapper accepting a ``CleanedStructure`` and canonical orthosteric/excluded keys."""
    ortho_indices = [
        structure.key_to_idx[k] for k in ortho_keys if k in structure.key_to_idx
    ]
    exclude_indices = [
        structure.key_to_idx[k] for k in exclude_keys if k in structure.key_to_idx
    ]
    residue_keys = [r.key for r in structure.residues]
    return project_to_top5_sites(
        scores=scores,
        ca_coords=structure.ca_coords,
        residue_keys=residue_keys,
        heavy_atoms_by_idx=structure.heavy_atoms_by_idx,
        rsasa=structure.rsasa_array,
        ca_neighbors_10a=structure.ca_neighbors_10a_array,
        ortho_indices=ortho_indices,
        ortho_partner_coords=ortho_partner_coords,
        exclude_indices=exclude_indices,
        **kwargs,
    )


def detect_symmetry_chain_groups(structure: CleanedStructure) -> dict[str, str]:
    """Map each chain ID in ``structure`` to its canonical homo-oligomer symmetry group representative."""
    by_chain: dict[str, dict[str, str]] = {}
    for r in structure.residues:
        tok = f"{r.auth_seq_id}{r.ins_code}"
        by_chain.setdefault(str(r.chain), {})[tok] = str(r.comp)

    chains = sorted(by_chain.keys())
    if len(chains) <= 1:
        return {c: c for c in chains}

    parent = {c: c for c in chains}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i, c1 in enumerate(chains):
        m1 = by_chain[c1]
        base1 = c1.split("-", 1)[0]
        for c2 in chains[i + 1 :]:
            m2 = by_chain[c2]
            base2 = c2.split("-", 1)[0]
            common = set(m1.keys()) & set(m2.keys())
            min_len = min(len(m1), len(m2))
            max_len = max(len(m1), len(m2))
            if max_len == 0 or not common:
                continue
            if base1 == base2 and len(common) >= 0.80 * min_len:
                _union(c1, c2)
                continue
            if min_len / float(max_len) >= 0.90 and len(common) >= 0.85 * max_len:
                matches = sum(1 for k in common if m1[k] == m2[k])
                if matches / float(len(common)) >= 0.90:
                    _union(c1, c2)

    return {c: _find(c) for c in chains}


def _site_symmetry_signature(
    residue_keys: Sequence[str],
    chain_groups: Mapping[str, str],
) -> frozenset[tuple[str, str]]:
    """Collapse a site's residue keys to canonical ``(symmetry_group, resseq_token)`` pairs."""
    sig: set[tuple[str, str]] = set()
    for rk in residue_keys:
        s = str(rk)
        if ":" in s:
            ch, tok = s.split(":", 1)
            sig.add((chain_groups.get(ch, ch), tok))
        else:
            sig.add(("", s))
    return frozenset(sig)


def project_symmetry_collapsed_top5_sites(
    structure: CleanedStructure,
    scores: np.ndarray | Sequence[float],
    ortho_keys: Sequence[str] | set[str] = (),
    *,
    exclude_keys: Sequence[str] | set[str] = (),
    ortho_partner_coords: np.ndarray | None = None,
    symmetry_overlap_ji: float = 0.50,
    top_k_sites: int = 5,
    **kwargs: Any,
) -> list[ProjectedSite]:
    """Emit Top-5 distinct projected pockets after collapsing homo-oligomer symmetry duplicates (Protocol v3.4).

    Prevents exact SE(3)-invariant symmetric solvers from exhausting Top-5 slots with
    identical copies of Pocket #1 across equivalent chains of a homo-oligomer.
    """
    n_chains = max(1, len(getattr(structure, "chains", [])) or 1)
    expanded_k = max(int(top_k_sites) * n_chains * 2, 30)
    proj_full = project_cleaned_structure(
        structure,
        scores,
        ortho_keys=ortho_keys,
        exclude_keys=exclude_keys,
        ortho_partner_coords=ortho_partner_coords,
        top_k_sites=expanded_k,
        **kwargs,
    )
    chain_groups = detect_symmetry_chain_groups(structure)
    selected: list[ProjectedSite] = []
    selected_sigs: list[frozenset[tuple[str, str]]] = []
    for site in proj_full.sites:
        if len(selected) >= int(top_k_sites):
            break
        sig = _site_symmetry_signature(site.residue_keys, chain_groups)
        if any(jaccard_index(sig, prev) >= float(symmetry_overlap_ji) for prev in selected_sigs):
            continue
        selected_sigs.append(sig)
        selected.append(site.model_copy(update={"rank": len(selected) + 1}))
    return selected


def extract_native_discrete_pocket_sites(
    structure: CleanedStructure,
    scores: np.ndarray | Sequence[float],
    ortho_keys: Sequence[str] | set[str] = (),
    *,
    exclude_keys: Sequence[str] | set[str] = (),
    ortho_partner_coords: np.ndarray | None = None,
    ortho_buffer_A: float = 0.0,
    max_distinct_levels: int = 50,
    min_pocket_size: int = 3,
    component_cutoff_A: float = 15.0,
    top_k_sites: int = 5,
) -> list[ProjectedSite] | None:
    """Extract Top-5 native discrete pocket level sets for sparse pocket-output solvers (Protocol v3.4).

    Returns ``None`` for continuous dense solvers (``> max_distinct_levels`` distinct
    above-floor score tiers, default ``50``) or degenerate all-floor score vectors.
    For discrete-pocket solvers (``1 <= n_levels <= max_distinct_levels``), evaluates
    each exact score tier directly without ``k_cand`` truncation, cross-level fusion,
    or the ``24.0 Å`` diameter cap (splitting only spatially disjoint ``> 15.0 Å``
    connected components within a shared score tier).
    """
    n = len(structure.residues)
    if n == 0:
        return None
    score_arr = _sanitize_finite(np.asarray(scores, dtype=np.float64).reshape(n))
    ortho_indices = [structure.key_to_idx[k] for k in ortho_keys if k in structure.key_to_idx]
    exclude_indices = [structure.key_to_idx[k] for k in exclude_keys if k in structure.key_to_idx]

    distal_mask, _, _ = build_surface_and_distal_mask(
        ca_coords=structure.ca_coords,
        heavy_atoms_by_idx=structure.heavy_atoms_by_idx,
        rsasa=structure.rsasa_array,
        ca_neighbors_10a=structure.ca_neighbors_10a_array,
        ortho_indices=ortho_indices,
        ortho_partner_coords=ortho_partner_coords,
        ortho_buffer_A=ortho_buffer_A,
        exclude_indices=exclude_indices,
    )
    distal_idx = np.flatnonzero(distal_mask)
    if distal_idx.size == 0:
        return None
    distal_scores = score_arr[distal_idx]
    s_min = float(np.min(distal_scores))
    above_idx = distal_idx[distal_scores > s_min + 1e-12]
    if above_idx.size == 0:
        return None

    # Group above-floor distal residues into distinct score levels (1e-9 clustering tol).
    order = sorted(
        (int(i) for i in above_idx),
        key=lambda i: (-float(score_arr[i]), str(structure.residues[i].key)),
    )
    levels: list[tuple[float, list[int]]] = []
    for idx_r in order:
        val = float(score_arr[idx_r])
        if not levels or abs(val - levels[-1][0]) > 1e-9 * max(1.0, abs(levels[-1][0])):
            levels.append((val, [idx_r]))
            if len(levels) > int(max_distinct_levels):
                return None
        else:
            levels[-1][1].append(idx_r)

    ca = np.asarray(structure.ca_coords, dtype=np.float64)
    dmat = np.asarray(structure.ca_dmat, dtype=np.float64)
    raw_pockets: list[tuple[float, int, str, list[int]]] = []
    for level_score, member_indices in levels:
        if len(member_indices) < int(min_pocket_size):
            continue
        sub_idx = np.asarray(member_indices, dtype=np.int64)
        sub_d = dmat[np.ix_(sub_idx, sub_idx)]
        adj = (sub_d > 0.0) & (sub_d <= float(component_cutoff_A))
        n_comp, labels = connected_components(csr_matrix(adj), directed=False)
        for comp_id in range(n_comp):
            comp_local = np.flatnonzero(labels == comp_id)
            if comp_local.size < int(min_pocket_size):
                continue
            comp_global = sorted(
                (int(sub_idx[u]) for u in comp_local),
                key=lambda i: str(structure.residues[i].key),
            )
            lead_key = str(structure.residues[comp_global[0]].key)
            raw_pockets.append((float(level_score), len(comp_global), lead_key, comp_global))

    raw_pockets.sort(key=lambda item: (-item[0], -item[1], item[2]))
    sites: list[ProjectedSite] = []
    for level_score, n_mem, _lead_key, comp_global in raw_pockets[: int(top_k_sites)]:
        centroid = ca[comp_global].mean(axis=0)
        sub_d = dmat[np.ix_(comp_global, comp_global)]
        max_diam = float(sub_d.max()) if sub_d.size > 0 else 0.0
        sites.append(
            ProjectedSite(
                rank=len(sites) + 1,
                score=level_score,
                centroid_xyz=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                residue_keys=[str(structure.residues[i].key) for i in comp_global],
                n_residues=n_mem,
                max_diameter_A=max_diam,
            )
        )
    return sites


def compute_oracle_ceiling_max_ji(
    structure: CleanedStructure,
    allo_keys: Sequence[str] | set[str],
    ortho_keys: Sequence[str] | set[str] = (),
    *,
    exclude_keys: Sequence[str] | set[str] = (),
    true_sites: Sequence[Sequence[str]] | None = None,
    **kwargs: Any,
) -> float:
    """Compute the exact max-JI@Top-5 ceiling of a 100%-accurate Oracle under canonical ``projection.py``."""
    n = len(structure.residues)
    if n == 0:
        return 0.0
    allo_set = set(allo_keys)
    oracle_scores = np.asarray(
        [1.0 if r.key in allo_set else 0.0 for r in structure.residues],
        dtype=np.float64,
    )
    proj = project_cleaned_structure(
        structure,
        oracle_scores,
        ortho_keys=ortho_keys,
        exclude_keys=exclude_keys,
        **kwargs,
    )
    ca_by_key = {r.key: structure.ca_coords[i] for i, r in enumerate(structure.residues)}
    hits = evaluate_top5_hits(
        proj.sites,
        allo_keys,
        true_sites=true_sites,
        ca_coords_by_key=ca_by_key,
    )
    return float(hits["max_ji_top5"])
