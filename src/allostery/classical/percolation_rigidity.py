"""Classical Percolation, Local Frustration, and Rigidity Solvers.

Every external binary and isolated biophysical Python interpreter is invoked
lazily via ``subprocess`` so this module imports cleanly in CI with only base
dependencies (NumPy, SciPy, Pydantic, ``evalpipe``).

Implements:
1. ``OhmSolver`` (``ohm``) + ``OhmDetrendedSolver`` (``ohm_detrended``)
   [Wang et al. 2020, Nat. Commun.].
2. ``FrustratometerSolver`` (``frustratometer_awsem``)
   [Ferreiro 2007 / Parra 2016 / ParraLab 2026 AWSEM].
3. ``ProFlexRigiditySolver`` (``proflex_rigidity``)
   [Jacobs et al. 2001, FIRST/ProFlex 3D pebble-game rigidity percolation].
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict, deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery.classical._shared import (
    adfr_tool_path,
    biophys_python_path,
    build_pdb_residue_lookup,
    canonical_permutation,
    canonicalize_se3_structure,
    isotonic_distance_detrend_matrix,
    isotonic_distance_detrend_scores,
    proflex_home_path,
    resolve_orthosteric_indices,
    resolve_solver_timeout_sec,
    resolve_tool,
    write_cleaned_pdb,
)
from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

_RNUM_ICODE_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")


# ---------------------------------------------------------------------------
# 1. Ohm (Wang et al. 2020) — Official C++20 binary on R1/R2, Cα MC on R3
# ---------------------------------------------------------------------------


def _parse_ohm_index_file(
    ind_path: Path,
    residue_map: list[dict[str, Any]],
) -> dict[int, int]:
    """Map Ohm 1-based residue indices in ``.ind`` bijectively to original ``structure.residues`` indices.

    Each line of Ohm's ``.ind`` file has the form:
        ``<1-based-idx> <chain_num>/<chain_id> <resnum>/<resname>``
    Because ``write_cleaned_pdb`` writes residues in exact canonical order, Ohm's
    1-based residue index ``k`` corresponds directly to ``residue_map[k - 1]``
    when the count matches, with ``(chain_id, resnum)`` cross-checked.
    """
    lines = [ln.strip() for ln in ind_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    lookup = build_pdb_residue_lookup(residue_map)
    ohm_to_orig: dict[int, int] = {}

    if len(lines) == len(residue_map):
        for ohm_1idx, entry in enumerate(residue_map, start=1):
            ohm_to_orig[ohm_1idx] = int(entry["idx"])
        return ohm_to_orig

    for ln in lines:
        parts = ln.split()
        if len(parts) < 3:
            continue
        try:
            ohm_1idx = int(parts[0])
        except ValueError:
            continue
        chain_part = parts[1].split("/", 1)
        res_part = parts[2].split("/", 1)
        if len(chain_part) != 2 or len(res_part) != 2:
            continue
        pdb_chain = chain_part[1].strip()
        m = _RNUM_ICODE_RE.match(res_part[0].strip())
        if m is None:
            continue
        resseq = int(m.group(1))
        icode = m.group(2)
        orig_idx = lookup.get((pdb_chain, resseq, icode))
        if orig_idx is None:
            orig_idx = lookup.get((pdb_chain, resseq, ""))
        if orig_idx is not None:
            ohm_to_orig[ohm_1idx] = orig_idx
    return ohm_to_orig


def _parse_ohm_vector(vec_path: Path) -> np.ndarray:
    """Parse Ohm's 1D node output file (space/newline separated floats)."""
    tokens = vec_path.read_text(encoding="utf-8", errors="ignore").split()
    return np.asarray([float(t) for t in tokens], dtype=np.float64)


def _parse_ohm_matrix(mat_path: Path, n_expected: int) -> np.ndarray:
    """Parse Ohm's 2D correlation/bond matrix file (with or without ``n n`` header)."""
    lines = [ln.strip() for ln in mat_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return np.zeros((n_expected, n_expected), dtype=np.float64)
    first_parts = lines[0].split()
    start_row = 1 if len(first_parts) == 2 and int(float(first_parts[0])) == n_expected else 0
    rows: list[list[float]] = []
    for ln in lines[start_row:]:
        vals = [float(x) for x in ln.split()]
        if vals:
            rows.append(vals)
    if not rows:
        return np.zeros((n_expected, n_expected), dtype=np.float64)
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape != (n_expected, n_expected):
        flat = arr.ravel()
        out = np.zeros((n_expected, n_expected), dtype=np.float64)
        k = min(flat.size, n_expected * n_expected)
        out.ravel()[:k] = flat[:k]
        return out
    return arr


def _run_ohm_r3_ca_percolation(
    structure: CleanedStructure,
    graph: GraphBundle,
    ortho_indices: list[int],
    *,
    alpha: float = 4.5,
    prob_cutoff: float = 0.05,
    rounds: int = 10000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit Cα contact-probability non-revisiting Monte Carlo percolation for Tier R3.

    Canonicalizes node ordering by ``residue.key`` before running ``rounds``
    deterministic non-revisiting perturbation-propagation trials on non-backbone
    edges of ``graph.weight_matrix``.
    """
    n = len(structure.residues)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    keys = [r.key for r in structure.residues]
    order, inv_order = canonical_permutation(keys)

    W = np.asarray(graph.weight_matrix, dtype=np.float64)
    bb = np.asarray(graph.backbone_mask, dtype=bool)
    W_nb = np.where(~bb, np.maximum(W, 0.0), 0.0)
    np.fill_diagonal(W_nb, 0.0)
    W_canon = W_nb[np.ix_(order, order)]

    pos_vals = W_canon[W_canon > 0.0]
    if pos_vals.size == 0 or not ortho_indices:
        return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)

    max_w = float(np.max(pos_vals))
    alpha_eff = alpha / 10.0 + 0.05
    prob_mat = 1.0 - np.exp(-alpha_eff * (W_canon / max(max_w, 1e-12)))
    prob_mat = np.where(prob_mat > prob_cutoff, prob_mat, 0.0)
    prob_mat = 0.5 * (prob_mat + prob_mat.T)
    np.fill_diagonal(prob_mat, 0.0)

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        nbrs = np.flatnonzero(prob_mat[i] > 0.0)
        for j in nbrs:
            adj[i].append((int(j), float(prob_mat[i, j])))

    canon_ortho = sorted(int(inv_order[idx]) for idx in ortho_indices)
    rng = np.random.default_rng(seed)

    visit_counts = np.zeros(n, dtype=np.float64)
    co_visit = np.zeros((n, n), dtype=np.float64)

    for _ in range(rounds):
        visited = np.zeros(n, dtype=bool)
        q: deque[int] = deque()
        for src in canon_ortho:
            if not visited[src]:
                visited[src] = True
                q.append(src)
        while q:
            u = q.popleft()
            for v, prob in adj[u]:
                if not visited[v] and rng.random() < prob:
                    visited[v] = True
                    q.append(v)
        vis_idx = np.flatnonzero(visited)
        visit_counts[vis_idx] += 1.0
        if vis_idx.size > 1:
            co_visit[np.ix_(vis_idx, vis_idx)] += 1.0

    probs = visit_counts / float(rounds)
    # Ohm shortest-path distance normalization in -log(P) space
    lim = 1e-5
    dist = np.full(n, np.inf, dtype=np.float64)
    for src in canon_ortho:
        dist[src] = 0.0
    # Dijkstra from multi-source orthosteric set
    import heapq

    heap: list[tuple[float, int]] = [(0.0, src) for src in canon_ortho]
    heapq.heapify(heap)
    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist[u]:
            continue
        for v, prob in adj[u]:
            w_edge = -math.log(max(prob, lim))
            nd = d_u + w_edge
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))

    exp_dist = np.where(np.isfinite(dist), np.maximum(np.exp(-dist), lim), lim)
    aci_canon = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p_raw = float(probs[i])
        d_raw = float(exp_dist[i])
        # Unreached nodes have p_raw < lim and d_raw <= lim; assign 0.0 instead of log(lim)/log(lim)=1.0
        if p_raw < lim and d_raw <= lim * 1.01:
            aci_canon[i] = 0.0
            continue
        p_i = max(p_raw, lim)
        if p_i >= 1.0 - 1e-12:
            aci_canon[i] = 0.0
        else:
            aci_canon[i] = math.log(d_raw) / math.log(p_i)

    # Symmetric pairwise percolation correlation matrix (Jaccard / co-activation)
    denom = visit_counts[:, None] + visit_counts[None, :] - co_visit
    corr_canon = np.where(denom > 0.0, co_visit / np.maximum(denom, 1.0), 0.0)
    corr_canon = 0.5 * (corr_canon + corr_canon.T)
    np.fill_diagonal(corr_canon, 0.0)

    aci = aci_canon[inv_order]
    corr = corr_canon[np.ix_(inv_order, inv_order)]
    return aci, corr


class OhmSolver:
    """Ohm atom-contact percolation (Wang et al. 2020, Nat. Commun.)."""

    def __init__(
        self,
        *,
        distance_cutoff: float = 3.4,
        alpha: float = 4.5,
        probability_cutoff: float = 0.05,
        rounds: int = 10000,
        corr_rounds: int = 200,
        ohm_contacts_bin: Path | None = None,
        ohm_diffuse_bin: Path | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._distance_cutoff = float(distance_cutoff)
        self._alpha = float(alpha)
        self._probability_cutoff = float(probability_cutoff)
        self._rounds = int(rounds)
        self._corr_rounds = int(corr_rounds)
        self._ohm_contacts_bin = ohm_contacts_bin
        self._ohm_diffuse_bin = ohm_diffuse_bin
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="ohm",
            family="percolation_modes",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "ohm",
                "r0_cutoff_A": self._distance_cutoff,
                "alpha": self._alpha,
                "alpha_eff": round(self._alpha / 10.0 + 0.05, 6),
                "probability_cutoff": self._probability_cutoff,
                "rounds": self._rounds,
                "corr_rounds": self._corr_rounds,
                "backbone_handling": "ohm-contacts native (backbone-backbone excluded, adjacent sidechains preserved)",
                "unreached_node_handling": "zeroed_via_mdist_floor",
                "uses_force_field": False,
                "emits_connectivity_matrix": True,
                "r3_fallback": "ca_contact_probability_mc_percolation",
            },
            version="0.2.0",
        )

    def _solve_arrays(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(structure.residues)
        ortho_indices = resolve_orthosteric_indices(structure, orthosteric_keys)
        if not ortho_indices:
            return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)

        if structure.resolution_tier == ResolutionTier.R3:
            return _run_ohm_r3_ca_percolation(
                structure,
                graph,
                ortho_indices,
                alpha=self._alpha,
                prob_cutoff=self._probability_cutoff,
                rounds=self._rounds,
                seed=seed,
            )

        contacts_exe = (
            self._ohm_contacts_bin if self._ohm_contacts_bin is not None else resolve_tool("ohm-contacts")
        )
        diffuse_exe = self._ohm_diffuse_bin if self._ohm_diffuse_bin is not None else resolve_tool("ohm")

        canon = canonicalize_se3_structure(structure)
        with tempfile.TemporaryDirectory(prefix="ohm_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "apo.pdb"
            ind_path = tmp / "apo.ind"
            mat_path = tmp / "apo.mat"
            nodes_path = tmp / "apo.nodes"
            bonds_path = tmp / "apo.bonds"
            mdist_path = tmp / "apo.mdist"
            corr_path = tmp / "apo.corr"

            residue_map = write_cleaned_pdb(canon, pdb_path)

            effective_timeout = resolve_solver_timeout_sec(self._timeout_sec)
            proc_c = subprocess.run(
                [
                    str(contacts_exe),
                    pdb_path.name,
                    "-oi",
                    ind_path.name,
                    "-oc",
                    mat_path.name,
                    "-c",
                    f"{self._distance_cutoff:.4g}",
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
                check=False,
            )
            if proc_c.returncode != 0 or not mat_path.exists():
                raise RuntimeError(
                    f"ohm-contacts failed (exit {proc_c.returncode}): "
                    f"{(proc_c.stderr or proc_c.stdout).strip()[:400]}"
                )

            ohm_to_orig = _parse_ohm_index_file(ind_path, residue_map)
            orig_to_ohm = {orig_i: ohm_1idx for ohm_1idx, orig_i in ohm_to_orig.items()}

            active_ohm_ids = sorted(orig_to_ohm[idx] for idx in ortho_indices if idx in orig_to_ohm)
            if not active_ohm_ids:
                return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)
            active_str = "+".join(str(k) for k in active_ohm_ids)

            proc_aci = subprocess.run(
                [
                    str(diffuse_exe),
                    "aci",
                    mat_path.name,
                    active_str,
                    nodes_path.name,
                    bonds_path.name,
                    "-n",
                    str(self._rounds),
                    "-c",
                    f"{self._probability_cutoff:.4g}",
                    "-a",
                    f"{self._alpha:.4g}",
                    "-seed",
                    str(seed),
                    "-mdist",
                    mdist_path.name,
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
                check=False,
            )
            if proc_aci.returncode != 0 or not nodes_path.exists():
                raise RuntimeError(
                    f"ohm diffuse aci failed (exit {proc_aci.returncode}): "
                    f"{(proc_aci.stderr or proc_aci.stdout).strip()[:400]}"
                )

            raw_nodes = _parse_ohm_vector(nodes_path)
            raw_mdist = _parse_ohm_vector(mdist_path) if mdist_path.exists() else None
            scores = np.zeros(n, dtype=np.float64)
            for ohm_1idx, orig_idx in ohm_to_orig.items():
                k0 = ohm_1idx - 1
                if 0 <= k0 < raw_nodes.size:
                    val = float(raw_nodes[k0])
                    # diffuse.cpp:977 outputs log(1e-5)/log(1e-5)=1.0 for unreached nodes; zero those out
                    if (
                        raw_mdist is not None
                        and k0 < raw_mdist.size
                        and abs(val - 1.0) < 1e-6
                        and float(raw_mdist[k0]) <= 1.01e-5
                    ):
                        val = 0.0
                    scores[orig_idx] = val if math.isfinite(val) else 0.0

            # All-pairs allosteric correlation matrix
            proc_all = subprocess.run(
                [
                    str(diffuse_exe),
                    "all",
                    mat_path.name,
                    corr_path.name,
                    "-n",
                    str(self._corr_rounds),
                    "-c",
                    f"{self._probability_cutoff:.4g}",
                    "-a",
                    f"{self._alpha:.4g}",
                    "-seed",
                    str(seed),
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
                check=False,
            )
            corr = np.zeros((n, n), dtype=np.float64)
            if proc_all.returncode == 0 and corr_path.exists():
                n_ohm = len(ohm_to_orig)
                raw_corr = _parse_ohm_matrix(corr_path, n_ohm)
                raw_corr = np.where(np.isfinite(raw_corr), raw_corr, 0.0)
                for i_ohm, orig_i in ohm_to_orig.items():
                    if not (0 <= i_ohm - 1 < raw_corr.shape[0]):
                        continue
                    for j_ohm, orig_j in ohm_to_orig.items():
                        if 0 <= j_ohm - 1 < raw_corr.shape[1]:
                            corr[orig_i, orig_j] = float(raw_corr[i_ohm - 1, j_ohm - 1])
                corr = 0.5 * (corr + corr.T)
                np.fill_diagonal(corr, 0.0)

        return scores, corr

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        t0 = time.perf_counter()
        scores, corr = self._solve_arrays(structure, graph, orthosteric_keys, seed=seed)
        scores = np.where(np.isfinite(scores), scores, 0.0)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=corr.tolist(),
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


class OhmDetrendedSolver:
    """Distance-detrended companion to ``OhmSolver`` (PAVA isotonic residualization)."""

    def __init__(self, **ohm_kwargs: Any) -> None:
        self._base = OhmSolver(**ohm_kwargs)
        self.metadata = SolverMetadata(
            solver_name="ohm_detrended",
            family="percolation_modes",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="native_ca",
            uses_se3_canonicalization=True,
            hyperparameters={
                **self._base.metadata.hyperparameters,
                "distance_detrending": "pava_monotone_nonincreasing",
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
        t0 = time.perf_counter()
        scores, corr = self._base._solve_arrays(structure, graph, orthosteric_keys, seed=seed)
        ortho_indices = resolve_orthosteric_indices(structure, orthosteric_keys)
        det_scores = isotonic_distance_detrend_scores(scores, structure.ca_dmat, ortho_indices)
        det_corr = isotonic_distance_detrend_matrix(corr, structure.ca_dmat)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in det_scores],
            connectivity_matrix=det_corr.tolist(),
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )



# ---------------------------------------------------------------------------
# 3. Frustratometer AWSEM (Ferreiro 2007 / Parra 2016 / ParraLab 2026)
# ---------------------------------------------------------------------------

_FRUSTRATOMETER_WORKER_SCRIPT = r'''
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

pdb_in = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
seed = int(sys.argv[3])
ndecoys = int(sys.argv[4])

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

from pytorch_frustratometer.algorithm.configurational import _get_ConfigurationalFrustratometer
from pytorch_frustratometer.coefficients import Coefficients
from pytorch_frustratometer.data.dataset import FrustratometerDataset, collate_frustratometer

cfg = Coefficients.from_dict(
    {
        "mode": "configurational",
        "tert_frust_ndecoys": ndecoys,
    }
)
dataset = FrustratometerDataset(str(pdb_in), cfg, dtype=torch.float32)
ConfigurationalFrustratometer = _get_ConfigurationalFrustratometer()
model = ConfigurationalFrustratometer(cfg, output_dir=str(out_dir), dtype=torch.float32)
model.eval()

batch = collate_frustratometer([dataset[0]])
with torch.no_grad():
    model.predict_step(batch, 0)
'''


_FRUSTRATOMETER_PDB_CHAIN_IDS: str = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
)


def parse_frustratometer_5adens_file(
    dens_path: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
    *,
    metric: str = "n_highly_frustrated",
) -> np.ndarray:
    """Parse official Ferreiro/Parra ``*_configurational_5adens`` 5 Å sphere density table.

    Columns:
        ``Res ChainRes Total nHighlyFrst nNeutrallyFrst nMinimallyFrst``
        ``relHighlyFrustrated relNeutralFrustrated relMinimallyFrustrated``

    Supports ``metric="n_highly_frustrated"`` (``nHighlyFrst``, col 3) and
    ``metric="rel_highly_frustrated"`` (``relHighlyFrustrated``, col 6).
    Handles PDB insertion codes via exact ``(chain, resseq, icode)`` lookup
    with ordered PDB-sequence fallback when ``pytorch-frustratometer`` omits
    insertion codes in integer residue numbers.

    Upstream ``pytorch_frustratometer/base.py:199-210`` omits ``chain_id_map`` in
    ``write_5adens(...)`` while ``structure/protein.py:171-173`` assigns integer
    ``chain_index`` from lexicographically sorted ``np.unique(chain_str)``; hence
    ``io.py:1739`` emits ``PDB_CHAIN_IDS[k]`` for the ``k``-th sorted unique PDB
    chain. This parser inverts that exact bijection when sequential placeholder
    chain labels are emitted, while remaining compatible if authentic PDB chain
    labels are present.
    """
    scores = np.zeros(n_residues, dtype=np.float64)
    if not dens_path.exists():
        return scores

    col_idx = 3 if metric == "n_highly_frustrated" else 6
    lookup = build_pdb_residue_lookup(residue_map)
    by_chain_resseq: dict[tuple[str, int], deque[int]] = defaultdict(deque)
    for entry in residue_map:
        by_chain_resseq[(str(entry["pdb_chain"]), int(entry["resseq"]))].append(int(entry["idx"]))

    sorted_pdb_chains = sorted({str(entry["pdb_chain"]) for entry in residue_map})
    pdb_chain_set = set(sorted_pdb_chains)
    emitted_to_pdb_chain: dict[str, str] = {
        _FRUSTRATOMETER_PDB_CHAIN_IDS[k]: pdb_ch
        for k, pdb_ch in enumerate(sorted_pdb_chains)
        if k < len(_FRUSTRATOMETER_PDB_CHAIN_IDS)
    }
    expected_placeholder_chains = set(emitted_to_pdb_chain.keys())

    parsed_rows: list[tuple[int, str, str, float]] = []
    observed_chains: set[str] = set()
    for line in dens_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Res"):
            continue
        parts = stripped.split()
        if len(parts) <= col_idx:
            continue
        m = _RNUM_ICODE_RE.match(parts[0])
        if m is None:
            continue
        resseq = int(m.group(1))
        icode = m.group(2)
        chain = parts[1].strip()
        try:
            val = float(parts[col_idx])
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        observed_chains.add(chain)
        parsed_rows.append((resseq, icode, chain, val))

    # Invert upstream write_5adens placeholder chain IDs (PDB_CHAIN_IDS[k] -> sorted_pdb_chains[k])
    # unless the file already carries authentic non-placeholder PDB chain IDs.
    use_chain_remap = not (
        observed_chains <= pdb_chain_set and not (observed_chains <= expected_placeholder_chains)
    )

    for resseq, icode, raw_chain, val in parsed_rows:
        chain = emitted_to_pdb_chain.get(raw_chain, raw_chain) if use_chain_remap else raw_chain
        orig_idx: int | None = None
        if icode:
            orig_idx = lookup.get((chain, resseq, icode))
        if orig_idx is None:
            q = by_chain_resseq.get((chain, resseq))
            if q:
                orig_idx = q.popleft()
            else:
                orig_idx = lookup.get((chain, resseq, ""))
        if orig_idx is not None:
            scores[orig_idx] = max(0.0, val)

    return scores


def parse_frustratometer_configurational_file(
    conf_path: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``*_configurational`` AWSEM contact frustration table.

    Returns:
        ``(scores, matrix)`` aligned to ``structure.residues``:
        - ``scores[i]`` = negative mean configurational frustration index across
          contacts incident on residue ``i`` (diagnostic / legacy fallback).
        - ``matrix[i, j]`` = symmetric pairwise frustration magnitude
          ``max(0.0, -FrstIndex(i, j))``.
    """
    sum_neg = np.zeros(n_residues, dtype=np.float64)
    counts = np.zeros(n_residues, dtype=np.float64)
    mat = np.zeros((n_residues, n_residues), dtype=np.float64)

    if not conf_path.exists():
        return np.zeros(n_residues, dtype=np.float64), mat

    lookup = build_pdb_residue_lookup(residue_map)
    fallback_first: dict[tuple[str, int], int] = {}
    for entry in residue_map:
        key_cr = (str(entry["pdb_chain"]), int(entry["resseq"]))
        if key_cr not in fallback_first:
            fallback_first[key_cr] = int(entry["idx"])

    for line in conf_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Res1"):
            continue
        parts = stripped.split()
        if len(parts) < 12:
            continue
        m1 = _RNUM_ICODE_RE.match(parts[0])
        m2 = _RNUM_ICODE_RE.match(parts[1])
        if m1 is None or m2 is None:
            continue
        try:
            r1, ic1 = int(m1.group(1)), m1.group(2)
            r2, ic2 = int(m2.group(1)), m2.group(2)
            frst_idx = float(parts[11])
        except ValueError:
            continue
        if not math.isfinite(frst_idx):
            continue
        c1 = parts[2].strip()
        c2 = parts[3].strip()
        i = lookup.get((c1, r1, ic1))
        if i is None:
            i = fallback_first.get((c1, r1))
        j = lookup.get((c2, r2, ic2))
        if j is None:
            j = fallback_first.get((c2, r2))
        if i is None or j is None or i == j:
            continue

        neg_f = -frst_idx
        sum_neg[i] += neg_f
        counts[i] += 1.0
        sum_neg[j] += neg_f
        counts[j] += 1.0

        pos_frust = max(0.0, neg_f)
        if pos_frust > mat[i, j]:
            mat[i, j] = pos_frust
            mat[j, i] = pos_frust

    scores = np.where(counts > 0.0, sum_neg / np.maximum(counts, 1.0), 0.0)
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    return scores, mat


class FrustratometerSolver:
    """AWSEM local configurational frustration 5 Å density (Ferreiro 2007 / Parra 2016)."""

    def __init__(
        self,
        *,
        ndecoys: int = 100000,
        density_metric: str = "n_highly_frustrated",
        python_bin: Path | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        if density_metric not in ("n_highly_frustrated", "rel_highly_frustrated"):
            raise ValueError(f"Unsupported density_metric: {density_metric!r}")
        self._ndecoys = int(ndecoys)
        self._density_metric = density_metric
        self._python_bin = python_bin
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="frustratometer_awsem",
            family="percolation_modes",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "pytorch-frustratometer",
                "force_field": "AWSEM",
                "uses_force_field": True,
                "mode": "configurational",
                "scoring": f"configurational_5adens_{self._density_metric}",
                "sphere_radius_A": 5.0,
                "highly_frustrated_threshold": -1.0,
                "ndecoys": self._ndecoys,
                "cutoff_A": 9.5,
                "min_seq_sep": 3,
                "emits_connectivity_matrix": True,
                "r3_compatible": False,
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
        del graph, orthosteric_keys
        t0 = time.perf_counter()
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "FrustratometerSolver requires heavy-atom coordinates for AWSEM configurational "
                "frustration (Tier R1/R2); Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        canon = canonicalize_se3_structure(structure)
        py_exe = self._python_bin if self._python_bin is not None else biophys_python_path()

        with tempfile.TemporaryDirectory(prefix="frust_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "apo.pdb"
            out_dir = tmp / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            residue_map = write_cleaned_pdb(canon, pdb_path)

            proc = subprocess.run(
                [
                    str(py_exe),
                    "-c",
                    _FRUSTRATOMETER_WORKER_SCRIPT,
                    str(pdb_path),
                    str(out_dir),
                    str(seed),
                    str(self._ndecoys),
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"pytorch-frustratometer failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[:500]}"
                )

            dens_files = sorted(out_dir.rglob("*_configurational_5adens"))
            conf_files = sorted(out_dir.rglob("*_configurational"))
            if not dens_files:
                raise RuntimeError(
                    f"pytorch-frustratometer produced no *_configurational_5adens file in {out_dir}"
                )
            scores = parse_frustratometer_5adens_file(
                dens_files[0], residue_map, n, metric=self._density_metric
            )
            if conf_files:
                _, mat = parse_frustratometer_configurational_file(conf_files[0], residue_map, n)
            else:
                mat = np.zeros((n, n), dtype=np.float64)

        scores = np.where(np.isfinite(scores), scores, 0.0)
        mat = np.where(np.isfinite(mat), mat, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=mat.tolist(),
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )



def parse_proflex_flex_pdb(
    flex_pdb_path: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Parse ProFlex ``*_flex_xxxx.pdb`` B-factor column into Jacobs et al. (2001) Flexibility Index.

    ProFlex encodes each atom's flexibility index ``f_i in [-1.0, +1.0]`` into the
    PDB B-factor column as ``b = (f_i + 1.0) * 49.5`` (0.0 = maximally rigid,
    49.5 = isostatic hinge, 99.0 = maximally flexible). This parser inverts the
    exact linear encoding ``f_i = b / 49.5 - 1.0`` and averages over each residue's
    heavy atoms.
    """
    sums = np.zeros(n_residues, dtype=np.float64)
    counts = np.zeros(n_residues, dtype=np.float64)
    if not flex_pdb_path.exists():
        return sums

    lookup = build_pdb_residue_lookup(residue_map)
    for line in flex_pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM  ") or len(line) < 66:
            continue
        atom_name = line[12:16].strip()
        if not atom_name or atom_name[0] == "H" or (len(atom_name) >= 2 and atom_name[0].isdigit() and atom_name[1] == "H"):
            continue
        chain = line[21].strip()
        resseq_str = line[22:26].strip()
        icode = line[26].strip()
        try:
            resseq = int(resseq_str)
            bfact = float(line[60:66])
        except ValueError:
            continue
        if not math.isfinite(bfact):
            continue
        orig_idx = lookup.get((chain, resseq, icode))
        if orig_idx is None:
            orig_idx = lookup.get((chain, resseq, ""))
        if orig_idx is not None:
            flex_idx = (bfact / 49.5) - 1.0
            sums[orig_idx] += flex_idx
            counts[orig_idx] += 1.0

    scores = np.zeros(n_residues, dtype=np.float64)
    nz = counts > 0.0
    scores[nz] = sums[nz] / counts[nz]
    return np.where(np.isfinite(scores), scores, 0.0)



# ---------------------------------------------------------------------------
# Solver 4: ProFlexRigiditySolver (FIRST / ProFlex, GPL-2.0)
# ---------------------------------------------------------------------------


class ProFlexRigiditySolver:
    """FIRST / ProFlex 3D pebble-game rigidity percolation (Jacobs et al. 2001)."""

    def __init__(
        self,
        *,
        proflex_bin: Path | None = None,
        reduce_bin: Path | None = None,
        proflex_home: Path | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._proflex_bin = proflex_bin
        self._reduce_bin = reduce_bin
        self._proflex_home = proflex_home
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="proflex_rigidity",
            family="rigidity_percolation",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "MSU ProFlex 5.2 (FIRST pebble game)",
                "protonation": "reduce -NOFLIP -Quiet",
                "mode": "-nonf -h (non-interactive H-bond + hydrophobic tether constraint network)",
                "score": "mean_heavy_atom_jacobs2001_flexibility_index_in_[-1,+1]",
                "uses_force_field": False,
                "emits_connectivity_matrix": False,
                "r3_compatible": False,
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "ProFlexRigiditySolver requires all-atom hydrogen-bond geometry (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        pf_exe = self._proflex_bin if self._proflex_bin is not None else resolve_tool("proflex")
        red_exe = self._reduce_bin if self._reduce_bin is not None else adfr_tool_path("reduce")
        pf_home = self._proflex_home if self._proflex_home is not None else proflex_home_path()

        canon = canonicalize_se3_structure(structure)
        stem = structure.pdb_id.lower() or "apo"
        with tempfile.TemporaryDirectory(prefix="proflex_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / f"{stem}.pdb"
            h_pdb_path = tmp / f"{stem}_H.pdb"
            residue_map = write_cleaned_pdb(canon, pdb_path)

            # Protonate via reduce (-NOFLIP preserves exact heavy-atom SE(3) coords)
            effective_timeout = resolve_solver_timeout_sec(self._timeout_sec)
            p_red = subprocess.run(
                [str(red_exe), "-NOFLIP", "-Quiet", pdb_path.name],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
                check=False,
            )
            if not p_red.stdout or "ATOM  " not in p_red.stdout:
                raise RuntimeError(
                    f"reduce protonation produced no ATOM records (exit {p_red.returncode}) on {structure.pdb_id}: "
                    f"{p_red.stderr.strip()[:400]}"
                )
            h_pdb_path.write_text(p_red.stdout, encoding="utf-8")

            env = dict(os.environ)
            env["PROFLEX_HOME"] = str(pf_home)
            p_pf = subprocess.run(
                [str(pf_exe), "-nonf", "-h", h_pdb_path.name],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
                check=False,
            )
            flex_files = sorted(tmp.glob("*_flex_*.pdb"))
            if not flex_files:
                raise RuntimeError(
                    f"ProFlex produced no *_flex_*.pdb output (exit {p_pf.returncode}) on {structure.pdb_id}: "
                    f"{(p_pf.stderr or p_pf.stdout).strip()[:400]}"
                )
            scores = parse_proflex_flex_pdb(flex_files[0], residue_map, n)

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


__all__ = [
    "FrustratometerSolver",
    "OhmDetrendedSolver",
    "OhmSolver",
    "ProFlexRigiditySolver",
    "parse_frustratometer_5adens_file",
    "parse_frustratometer_configurational_file",
    "parse_proflex_flex_pdb",
]
