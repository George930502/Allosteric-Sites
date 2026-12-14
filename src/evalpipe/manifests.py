"""Benchmark manifest I/O, SHA-256 verification, sequence identity, TM-score, and leakage auditing."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path
from typing import Any, Literal

import numpy as np

from evalpipe.models import TierManifest, format_residue_key

AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "C",
    "PYL": "K",
}


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a manifest or structure path against base_dir, CWD, or repository root."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    if base_dir is not None:
        cand = base_dir / p
        if cand.exists():
            return cand
    if p.exists():
        return p
    repo_root = Path(__file__).resolve().parent.parent.parent
    cand = repo_root / p
    if cand.exists():
        return cand
    return p


def verify_manifest_hashes(
    hashes_path: str | Path,
    base_dir: str | Path | None = None,
) -> dict[str, bool]:
    """Verify SHA-256 digests recorded in manifest_hashes.json.

    Supports either a flat mapping ``{relative_path: sha256_hex}`` or a nested
    ``{"files": {relative_path: sha256_hex}}`` JSON object.
    """
    hp = Path(hashes_path)
    raw = json.loads(hp.read_text(encoding="utf-8"))
    mapping: dict[str, str] = raw["files"] if isinstance(raw, dict) and "files" in raw else raw
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent.parent

    results: dict[str, bool] = {}
    for rel_path, expected_hash in mapping.items():
        target = _resolve_path(rel_path, base_dir=root)
        if not target.exists():
            # Also try relative to hashes_path's parent directory
            alt = hp.parent / rel_path
            if alt.exists():
                target = alt
        if not target.exists():
            results[rel_path] = False
        else:
            results[rel_path] = compute_sha256(target) == expected_hash
    return results


def load_manifest(path: str | Path) -> TierManifest:
    """Load and validate a locked TierManifest JSON file."""
    p = _resolve_path(path)
    return TierManifest.model_validate_json(p.read_text(encoding="utf-8"))


def align_sequences_nw(
    seq_a: str,
    seq_b: str,
    match_score: int = 1,
    mismatch_score: int = -1,
    gap_open: int = -10,
    gap_extend: int = -1,
) -> tuple[list[tuple[int, int]], int]:
    """Exact global Needleman-Wunsch alignment with Gotoh affine gap penalties.

    Vectorized row-wise in NumPy using the cumulative-max identity for horizontal gaps.

    Returns:
        aligned_pairs: list of ``(i, j)`` 0-based index pairs aligned to each other.
        n_exact_matches: number of aligned positions where ``seq_a[i] == seq_b[j]``.
    """
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return [], 0

    neg_inf = -1_000_000_000
    a_arr = np.frombuffer(seq_a.encode("ascii"), dtype=np.uint8)
    b_arr = np.frombuffer(seq_b.encode("ascii"), dtype=np.uint8)

    M = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)
    Ix = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)  # gap in seq_b (vertical)
    Iy = np.full((m + 1, n + 1), neg_inf, dtype=np.int32)  # gap in seq_a (horizontal)

    j_idx = np.arange(n + 1, dtype=np.int32)
    ge_offset = gap_extend * j_idx

    M[0, 0] = 0
    Iy[0, 1:] = gap_open + gap_extend * j_idx[1:]
    Ix[1:, 0] = gap_open + gap_extend * np.arange(1, m + 1, dtype=np.int32)

    for i in range(1, m + 1):
        # Vertical gap (seq_a[i-1] aligned to '-'):
        # Ix[i, j] = max(M[i-1, j] + go + ge, Iy[i-1, j] + go + ge, Ix[i-1, j] + ge)
        Ix[i] = np.maximum(
            np.maximum(M[i - 1], Iy[i - 1]) + gap_open + gap_extend,
            Ix[i - 1] + gap_extend,
        )

        # Match / mismatch (seq_a[i-1] aligned to seq_b[j-1])
        sub = np.where(b_arr == a_arr[i - 1], match_score, mismatch_score).astype(np.int32)
        best_prev = np.maximum(np.maximum(M[i - 1, :-1], Ix[i - 1, :-1]), Iy[i - 1, :-1])
        M[i, 1:] = best_prev + sub

        # Horizontal gap ('-' aligned to seq_b[j-1]):
        # Iy[i, j] = max(M[i, j-1] + go + ge, Ix[i, j-1] + go + ge, Iy[i, j-1] + ge)
        enter = np.full(n + 1, neg_inf, dtype=np.int32)
        enter[1:] = np.maximum(M[i, :-1], Ix[i, :-1]) + gap_open + gap_extend
        Iy[i] = np.maximum.accumulate(enter - ge_offset) + ge_offset

    # Traceback from best terminal state at (m, n)
    i, j = m, n
    end_scores = (int(M[m, n]), int(Ix[m, n]), int(Iy[m, n]))
    state = int(np.argmax(end_scores))  # 0=M, 1=Ix, 2=Iy

    pairs: list[tuple[int, int]] = []
    n_matches = 0
    while i > 0 or j > 0:
        if state == 0:
            sc = match_score if seq_a[i - 1] == seq_b[j - 1] else mismatch_score
            target = int(M[i, j]) - sc
            pairs.append((i - 1, j - 1))
            if seq_a[i - 1] == seq_b[j - 1]:
                n_matches += 1
            if int(M[i - 1, j - 1]) == target:
                state = 0
            elif int(Ix[i - 1, j - 1]) == target:
                state = 1
            else:
                state = 2
            i -= 1
            j -= 1
        elif state == 1:
            if int(Ix[i, j]) == int(M[i - 1, j]) + gap_open + gap_extend:
                state = 0
            elif int(Ix[i, j]) == int(Iy[i - 1, j]) + gap_open + gap_extend:
                state = 2
            else:
                state = 1
            i -= 1
        else:
            if int(Iy[i, j]) == int(M[i, j - 1]) + gap_open + gap_extend:
                state = 0
            elif int(Iy[i, j]) == int(Ix[i, j - 1]) + gap_open + gap_extend:
                state = 1
            else:
                state = 2
            j -= 1

    pairs.reverse()
    return pairs, n_matches


def compute_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Exact global Needleman-Wunsch sequence identity: ``n_exact_matches / min(len_a, len_b)``."""
    seq_a_clean = seq_a.strip().upper()
    seq_b_clean = seq_b.strip().upper()
    min_len = min(len(seq_a_clean), len(seq_b_clean))
    if min_len == 0:
        return 0.0
    if seq_a_clean == seq_b_clean:
        return 1.0
    _, n_matches = align_sequences_nw(seq_a_clean, seq_b_clean)
    return float(n_matches) / float(min_len)


def _kabsch_weighted(
    P: np.ndarray,
    Q: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal rigid-body rotation R and translation t mapping P -> Q."""
    if weights is None:
        w = np.ones(len(P), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    w_norm = w / w_sum

    c_p = (w_norm[:, None] * P).sum(axis=0)
    c_q = (w_norm[:, None] * Q).sum(axis=0)
    P_c = P - c_p
    Q_c = Q - c_q

    H = (P_c * w_norm[:, None]).T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ S @ U.T
    t = c_q - R @ c_p
    return R, t


def _order_preserving_tm_dp(score_mat: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """Exact order-preserving alignment maximizing sum of TM pair scores (gap = 0)."""
    transposed = score_mat.shape[0] > score_mat.shape[1]
    smat = score_mat.T if transposed else score_mat
    m, n = smat.shape
    dp = np.zeros((m + 1, n + 1), dtype=np.float64)
    for i in range(1, m + 1):
        prev = dp[i - 1]
        cand = np.maximum(prev[:-1] + smat[i - 1], prev[1:])
        dp[i, 1:] = np.maximum.accumulate(cand)

    best_score = float(dp[m, n])
    # Traceback
    i, j = m, n
    pairs: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        if abs(dp[i, j] - (dp[i - 1, j - 1] + smat[i - 1, j - 1])) <= 1e-9:
            pairs.append((j - 1, i - 1) if transposed else (i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i - 1, j] >= dp[i, j - 1]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return best_score, pairs


def _order_preserving_tm_dp_score_only(score_mat: np.ndarray) -> float:
    """Fast 1D order-preserving monotone DP score (no traceback), looping over min(m, n)."""
    smat = score_mat.T if score_mat.shape[0] > score_mat.shape[1] else score_mat
    m, n = smat.shape
    dp = np.zeros(n + 1, dtype=np.float64)
    for i in range(m):
        cand = np.maximum(dp[:-1] + smat[i], dp[1:])
        dp[1:] = np.maximum.accumulate(cand)
    return float(dp[n])


def compute_tm_score(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    seq_a: str | None = None,
    seq_b: str | None = None,
    *,
    normalize: Literal["min", "avg", "max"] = "min",
) -> float:
    """Vectorized C-alpha TM-score normalized by ``L_min``, ``L_avg``, or ``L_max``.

    Uses sequence-aligned (if provided) + gapless shifts + multi-length (12, 24, 48 aa)
    dense fragment Kabsch SVD initializations screened by normalized
    order-preserving monotone DP, followed by 12 TM-weighted Kabsch refinement iterations.
    """
    if normalize not in ("min", "avg", "max"):
        raise ValueError(f"Invalid normalize='{normalize}'. Expected 'min', 'avg', or 'max'.")
    A = np.asarray(coords_a, dtype=np.float64)
    B = np.asarray(coords_b, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != 3 or B.shape[1] != 3:
        raise ValueError("coords_a and coords_b must have shape (L, 3)")
    L_a, L_b = len(A), len(B)
    L_min = min(L_a, L_b)
    if L_min == 0:
        return 0.0

    if normalize == "min":
        L_norm = float(L_min)
    elif normalize == "avg":
        L_norm = 0.5 * float(L_a + L_b)
    else:
        L_norm = float(max(L_a, L_b))

    d0 = max(0.5, 1.24 * ((L_norm - 15.0) ** (1.0 / 3.0)) - 1.8) if L_norm > 15.0 else 0.5
    d0_sq = d0 * d0
    d0_search = max(d0, 4.5)
    d0_search_sq = d0_search * d0_search

    # Collect candidate initial rigid-body transforms (R, t)
    init_transforms: list[tuple[np.ndarray, np.ndarray]] = []

    # 1. Sequence-aligned initialization
    if seq_a is not None and seq_b is not None and len(seq_a) == L_a and len(seq_b) == L_b:
        pairs, _ = align_sequences_nw(seq_a.strip().upper(), seq_b.strip().upper())
        if len(pairs) >= 3:
            idx_a = np.array([p[0] for p in pairs], dtype=np.int64)
            idx_b = np.array([p[1] for p in pairs], dtype=np.int64)
            init_transforms.append(_kabsch_weighted(A[idx_a], B[idx_b]))

    # 2. Gapless shift initializations (finer step = max(1, |L_a - L_b| // 16))
    if L_min >= 3:
        if L_a <= L_b:
            step = max(1, (L_b - L_a) // 16) if L_b > L_a else 1
            for offset in range(0, L_b - L_a + 1, step):
                init_transforms.append(_kabsch_weighted(A, B[offset : offset + L_a]))
        else:
            step = max(1, (L_a - L_b) // 16) if L_a > L_b else 1
            for offset in range(0, L_a - L_b + 1, step):
                init_transforms.append(_kabsch_weighted(A[offset : offset + L_b], B))

    # 3. Multi-length (12, 24, 48 aa) dense fragment Kabsch SVD initializations
    #    using SE(3)-invariant 6-point internal-distance signatures (all C(4,2) pairs).
    frag_lengths: tuple[int, ...] = (12, 24, 48) if L_min >= 12 else ((L_min,) if L_min >= 4 else ())
    for frag_len in frag_lengths:
        if L_min < frag_len:
            continue
        step = max(8, L_min // 20)
        starts_a = np.arange(0, L_a - frag_len + 1, step, dtype=np.int64)
        starts_b = np.arange(0, L_b - frag_len + 1, step, dtype=np.int64)
        if starts_a.size == 0 or starts_b.size == 0:
            continue
        q1 = max(1, frag_len // 3)
        q2 = max(q1 + 1, (2 * frag_len) // 3)
        end = frag_len - 1
        sig_a = np.stack(
            [
                np.linalg.norm(A[starts_a] - A[starts_a + end], axis=1),
                np.linalg.norm(A[starts_a] - A[starts_a + q1], axis=1),
                np.linalg.norm(A[starts_a] - A[starts_a + q2], axis=1),
                np.linalg.norm(A[starts_a + q1] - A[starts_a + q2], axis=1),
                np.linalg.norm(A[starts_a + q1] - A[starts_a + end], axis=1),
                np.linalg.norm(A[starts_a + q2] - A[starts_a + end], axis=1),
            ],
            axis=1,
        )
        sig_b = np.stack(
            [
                np.linalg.norm(B[starts_b] - B[starts_b + end], axis=1),
                np.linalg.norm(B[starts_b] - B[starts_b + q1], axis=1),
                np.linalg.norm(B[starts_b] - B[starts_b + q2], axis=1),
                np.linalg.norm(B[starts_b + q1] - B[starts_b + q2], axis=1),
                np.linalg.norm(B[starts_b + q1] - B[starts_b + end], axis=1),
                np.linalg.norm(B[starts_b + q2] - B[starts_b + end], axis=1),
            ],
            axis=1,
        )
        sig_diff = np.linalg.norm(sig_a[:, None, :] - sig_b[None, :, :], axis=-1)
        k_top = min(60, sig_diff.size)
        flat_idx = np.argsort(sig_diff.ravel(), kind="stable")[:k_top]
        n_sb = int(starts_b.size)
        for fi in flat_idx:
            ia_idx, ib_idx = divmod(int(fi), n_sb)
            sa = int(starts_a[ia_idx])
            sb = int(starts_b[ib_idx])
            init_transforms.append(_kabsch_weighted(A[sa : sa + frag_len], B[sb : sb + frag_len]))

    if not init_transforms:
        init_transforms.append((np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)))

    # Screen all initial transforms using normalized strided order-preserving monotone DP
    stride = max(1, L_min // 80)
    A_sub = A[::stride]
    B_sub = B[::stride]
    if normalize == "min":
        L_sub_norm = float(min(len(A_sub), len(B_sub)))
    elif normalize == "avg":
        L_sub_norm = 0.5 * float(len(A_sub) + len(B_sub))
    else:
        L_sub_norm = float(max(len(A_sub), len(B_sub)))
    B_sub_sq = np.sum(B_sub * B_sub, axis=1)[None, :]
    scored_seeds: list[tuple[float, np.ndarray, np.ndarray]] = []
    for R, t in init_transforms:
        A_rot = A_sub @ R.T + t
        A_sq = np.sum(A_rot * A_rot, axis=1)[:, None]
        d2 = np.maximum(0.0, A_sq + B_sub_sq - 2.0 * (A_rot @ B_sub.T))
        smat_sub = 1.0 / (1.0 + d2 / d0_search_sq)
        proxy = _order_preserving_tm_dp_score_only(smat_sub) / L_sub_norm
        scored_seeds.append((proxy, R, t))

    scored_seeds.sort(key=lambda x: x[0], reverse=True)
    top_seeds = scored_seeds[:12]

    B_sq = np.sum(B * B, axis=1)[None, :]
    best_tm = 0.0
    for _, R_init, t_init in top_seeds:
        R, t = R_init, t_init
        prev_tm = -1.0
        for it in range(12):
            A_rot = A @ R.T + t
            A_sq = np.sum(A_rot * A_rot, axis=1)[:, None]
            d2 = np.maximum(0.0, A_sq + B_sq - 2.0 * (A_rot @ B.T))
            score_mat = 1.0 / (1.0 + d2 / d0_sq)
            total_s, pairs = _order_preserving_tm_dp(score_mat)
            tm = total_s / L_norm
            best_tm = max(best_tm, tm)
            if it == 0 and d0_search_sq > d0_sq:
                search_mat = 1.0 / (1.0 + d2 / d0_search_sq)
                _, search_pairs = _order_preserving_tm_dp(search_mat)
                if len(search_pairs) >= 3:
                    idx_a = np.array([p[0] for p in search_pairs], dtype=np.int64)
                    idx_b = np.array([p[1] for p in search_pairs], dtype=np.int64)
                    w = search_mat[idx_a, idx_b] ** 2
                    R, t = _kabsch_weighted(A[idx_a], B[idx_b], weights=w)
                    prev_tm = tm
                    continue
            if tm - prev_tm < 1e-4 or len(pairs) < 3:
                break
            prev_tm = tm
            idx_a = np.array([p[0] for p in pairs], dtype=np.int64)
            idx_b = np.array([p[1] for p in pairs], dtype=np.int64)
            w = score_mat[idx_a, idx_b] ** 2
            R, t = _kabsch_weighted(A[idx_a], B[idx_b], weights=w)

    return float(min(1.0, max(0.0, best_tm)))


def extract_ca_and_sequence(
    cif_path: str | Path,
    chains: list[str] | None = None,
) -> tuple[np.ndarray, str, list[str]]:
    """Extract C-alpha coordinates, 1-letter sequence, and canonical keys from mmCIF.

    Deterministic hygiene harmonized with ``hygiene.parse_mmcif_atoms``: keeps
    ``model == 1``, parses ALL ``altLoc`` conformers and selects highest occupancy
    with ``'.'``/``'?'`` > ``'A'`` > alphabetical tie-breaking, polymer ``ATOM``
    (or ``MSE``) C-alpha records, ordered by chain list (if provided) and file order.
    """
    p = _resolve_path(cif_path)
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    chain_filter = set(chains) if chains else None

    # Track best CA per (chain, auth_seq_id, ins_code) by (-occ, alt_priority, alt)
    seen: dict[tuple[str, int, str], tuple[tuple[float, int, str], str, tuple[float, float, float]]] = {}
    order: list[tuple[str, int, str]] = []

    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_atom_site."):
                col_idx = {c: idx for idx, c in enumerate(cols)}
                i_group = col_idx.get("_atom_site.group_PDB")
                i_atom = col_idx.get("_atom_site.label_atom_id", col_idx.get("_atom_site.auth_atom_id"))
                i_comp = col_idx.get("_atom_site.auth_comp_id", col_idx.get("_atom_site.label_comp_id"))
                i_asym = col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id"))
                i_seq = col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id"))
                i_ins = col_idx.get("_atom_site.pdbx_PDB_ins_code")
                i_alt = col_idx.get("_atom_site.label_alt_id")
                i_occ = col_idx.get("_atom_site.occupancy")
                i_model = col_idx.get("_atom_site.pdbx_PDB_model_num")
                i_x = col_idx.get("_atom_site.Cartn_x")
                i_y = col_idx.get("_atom_site.Cartn_y")
                i_z = col_idx.get("_atom_site.Cartn_z")
                n_cols = len(cols)

                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln == "loop_" or ln.startswith(("#", "_", "data_")):
                        break
                    i += 1
                    if "'" not in ln and '"' not in ln:
                        parts = ln.split()
                    else:
                        try:
                            parts = shlex.split(ln)
                        except ValueError:
                            parts = ln.split()
                    if len(parts) < n_cols:
                        continue
                    model = parts[i_model] if i_model is not None else "1"
                    if model not in ("1", ".", "?"):
                        continue
                    atom_name = parts[i_atom].strip('"') if i_atom is not None else ""
                    if atom_name != "CA":
                        continue
                    comp = parts[i_comp].strip('"') if i_comp is not None else ""
                    group = parts[i_group] if i_group is not None else "ATOM"
                    if group != "ATOM" and comp != "MSE":
                        continue
                    if comp not in AA3_TO_1:
                        continue
                    chain = parts[i_asym].strip('"') if i_asym is not None else ""
                    if chain_filter is not None and chain not in chain_filter:
                        continue
                    alt = parts[i_alt].strip('"').strip("'") if i_alt is not None else "."
                    try:
                        seq_int = int(parts[i_seq])
                        x = float(parts[i_x])
                        y = float(parts[i_y])
                        z = float(parts[i_z])
                    except (TypeError, ValueError):
                        continue
                    occ = 1.0
                    if i_occ is not None:
                        try:
                            occ = float(parts[i_occ])
                        except ValueError:
                            occ = 1.0
                    ins_raw = parts[i_ins] if i_ins is not None else ""
                    ins = "" if ins_raw in ("", ".", "?") else ins_raw.strip()
                    key = (chain, seq_int, ins)
                    rank = (-occ, 0 if alt in (".", "?", "") else 1, alt)
                    if key not in seen:
                        seen[key] = (rank, AA3_TO_1[comp], (x, y, z))
                        order.append(key)
                    elif rank < seen[key][0]:
                        seen[key] = (rank, AA3_TO_1[comp], (x, y, z))
                break
        i += 1

    if chains:
        chain_rank = {c: idx for idx, c in enumerate(chains)}
        order.sort(key=lambda k: (chain_rank.get(k[0], 999), k[1], k[2]))

    coords = np.array([seen[k][2] for k in order], dtype=np.float64) if order else np.zeros((0, 3), dtype=np.float64)
    seq = "".join(seen[k][1] for k in order)
    keys = [format_residue_key(k[0], k[1], k[2]) for k in order]
    return coords, seq, keys


def audit_cross_tier_leakage(
    manifests_by_tier: dict[str, TierManifest],
    max_seq_id: float = 0.30,
    max_tm_score: float = 0.50,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute ALL cross-tier pairwise (seq_id, tm_score) across locked benchmark tiers.

    Flags any cross-tier pair with ``seq_id >= max_seq_id`` OR ``tm_score >= max_tm_score``.
    """
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent.parent
    tier_names = sorted(manifests_by_tier.keys())

    # Pre-extract C-alpha coordinates and sequences once per entry
    extracted: dict[tuple[str, str], tuple[np.ndarray, str]] = {}
    for tier_name in tier_names:
        manifest = manifests_by_tier[tier_name]
        for entry in manifest.entries:
            coords, seq, _ = extract_ca_and_sequence(
                _resolve_path(entry.apo_cif_path, base_dir=root),
                chains=entry.apo_chains,
            )
            extracted[(tier_name, entry.target_id)] = (coords, seq)

    n_pairs = 0
    violations: list[dict[str, Any]] = []
    max_sid = 0.0
    max_tm = 0.0
    max_sid_pair: dict[str, Any] | None = None
    max_tm_pair: dict[str, Any] | None = None

    for idx_a in range(len(tier_names)):
        t_a = tier_names[idx_a]
        entries_a = manifests_by_tier[t_a].entries
        for idx_b in range(idx_a + 1, len(tier_names)):
            t_b = tier_names[idx_b]
            entries_b = manifests_by_tier[t_b].entries
            for ea in entries_a:
                coords_a, seq_a = extracted[(t_a, ea.target_id)]
                for eb in entries_b:
                    coords_b, seq_b = extracted[(t_b, eb.target_id)]
                    n_pairs += 1
                    sid = compute_sequence_identity(seq_a, seq_b)
                    tm_min = compute_tm_score(
                        coords_a, coords_b, seq_a=seq_a, seq_b=seq_b, normalize="min"
                    )
                    tm_avg = compute_tm_score(
                        coords_a, coords_b, seq_a=seq_a, seq_b=seq_b, normalize="avg"
                    )
                    l_a, l_b = len(coords_a), len(coords_b)
                    len_ratio = float(min(l_a, l_b)) / float(max(1, max(l_a, l_b)))
                    tm_violation = (tm_avg >= max_tm_score) or (
                        tm_min >= max_tm_score and len_ratio >= 0.50
                    )
                    tm_eff = tm_min if len_ratio >= 0.50 else tm_avg

                    if sid > max_sid:
                        max_sid = sid
                        max_sid_pair = {
                            "tier_a": t_a,
                            "target_a": ea.target_id,
                            "tier_b": t_b,
                            "target_b": eb.target_id,
                            "seq_id": round(sid, 4),
                            "tm_score": round(tm_eff, 4),
                            "tm_min": round(tm_min, 4),
                            "tm_avg": round(tm_avg, 4),
                            "len_ratio": round(len_ratio, 4),
                        }
                    if tm_eff > max_tm:
                        max_tm = tm_eff
                        max_tm_pair = {
                            "tier_a": t_a,
                            "target_a": ea.target_id,
                            "tier_b": t_b,
                            "target_b": eb.target_id,
                            "seq_id": round(sid, 4),
                            "tm_score": round(tm_eff, 4),
                            "tm_min": round(tm_min, 4),
                            "tm_avg": round(tm_avg, 4),
                            "len_ratio": round(len_ratio, 4),
                        }

                    if sid >= max_seq_id or tm_violation:
                        violations.append(
                            {
                                "tier_a": t_a,
                                "target_a": ea.target_id,
                                "tier_b": t_b,
                                "target_b": eb.target_id,
                                "seq_id": round(sid, 4),
                                "tm_score": round(tm_eff, 4),
                                "tm_min": round(tm_min, 4),
                                "tm_avg": round(tm_avg, 4),
                                "len_ratio": round(len_ratio, 4),
                                "reason": (
                                    "both"
                                    if (sid >= max_seq_id and tm_violation)
                                    else ("seq_id" if sid >= max_seq_id else "tm_score")
                                ),
                            }
                        )

    return {
        "max_seq_id_threshold": max_seq_id,
        "max_tm_score_threshold": max_tm_score,
        "n_pairs_checked": n_pairs,
        "n_violations": len(violations),
        "passed": len(violations) == 0,
        "max_seq_id": round(max_sid, 4),
        "max_tm_score": round(max_tm, 4),
        "max_seq_id_pair": max_sid_pair,
        "max_tm_score_pair": max_tm_pair,
        "per_tier_counts": {t: len(manifests_by_tier[t].entries) for t in tier_names},
        "violations": violations,
    }
