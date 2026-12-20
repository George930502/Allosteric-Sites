"""Pure Quantum Continuous-Time Quantum Walk (CTQW) Solvers on Protein RINs.

Implements the Tier-1 Pure Quantum baseline:
- ``CTQWRINMohtashimSolver`` (``ctqw_rin_mohtashim``, Mohtashim, Sajjan & Kais 2026,
  *J. Am. Chem. Soc.*, DOI ``10.1021/jacs.6c08053``, ``arXiv:2604.17486``, MIT
  ``IshmamShah/CTQW_RIN``).

Key mathematical & Layer A engineering fixes over upstream notebooks:
1. Full ``(chain_id, auth_seq_id, ins_code, key)`` canonical residue indexing across all
   chains (fixing upstream bare-``resseq`` multi-chain collisions and missing inter-chain
   contacts on homo-oligomers).
2. Exact Mohtashim et al. (2026) Eq. (17) degenerate-eigenspace pinching
   ``P_bar(i) = sum_alpha |<i| Pi_alpha |psi_0>|^2`` and Eq. (30) time-averaged quantum
   transition matrix ``T^(Q)_{ij} = sum_alpha |<i| Pi_alpha |j>|^2``, guaranteeing strict
   eigenspace-basis independence and ``<= 1e-6`` SE(3)+permutation invariance even on
   symmetric oligomers with exact spectral degeneracies.
3. Transparent elementary 1q/2q gate compilation (Shukla-Vedula binary-prefix uniform state
   preparation + Pauli-string 2nd-order Suzuki-Trotter / sparse 2-level Givens resource
   accounting in ``{rz, sx, x, cx}``), replacing upstream's unscalable dense
   ``qml.QubitUnitary`` ``O(4^q)`` CNOT trap.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.linalg import eigh

from allostery._shared import canonical_residue_order
from allostery.interface import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle

_ELEMENTARY_GATE_BASIS: tuple[str, ...] = ("rz", "sx", "x", "cx")


def build_mohtashim_rin_adjacency(
    ca_dmat: np.ndarray,
    *,
    cutoff_A: float = 8.0,
) -> np.ndarray:
    """Build Mohtashim et al. (2026) Eq. (1) inverse-square weighted Cα RIN adjacency ``A``.

    Connects every distinct residue pair ``(i, j)`` across all chains satisfying
    ``0 < d_ij < cutoff_A`` with edge weight ``w_ij = 1 / d_ij^2`` (units ``A^-2``).
    """
    dmat = np.asarray(ca_dmat, dtype=np.float64)
    if dmat.ndim != 2 or dmat.shape[0] != dmat.shape[1]:
        raise ValueError(f"ca_dmat must be a square 2D array, got shape {dmat.shape}.")
    n = dmat.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    mask = np.isfinite(dmat) & (dmat > 0.0) & (dmat < float(cutoff_A))
    np.fill_diagonal(mask, False)
    safe_d = np.where(mask, dmat, 1.0)
    adj = np.where(mask, 1.0 / (safe_d * safe_d), 0.0)
    adj = 0.5 * (adj + adj.T)
    np.fill_diagonal(adj, 0.0)
    return adj


def group_degenerate_eigenspaces(
    eigvals: np.ndarray,
    *,
    degeneracy_tol: float = 1e-9,
) -> list[tuple[int, int]]:
    """Partition ascending eigenvalues into contiguous ``[start, end)`` degenerate eigenspaces."""
    m = int(eigvals.size)
    if m == 0:
        return []
    scale = max(1.0, float(np.max(np.abs(eigvals))))
    tol = float(degeneracy_tol) * scale

    clusters: list[tuple[int, int]] = []
    start = 0
    for idx in range(1, m):
        if float(eigvals[idx] - eigvals[idx - 1]) > tol:
            clusters.append((start, idx))
            start = idx
    clusters.append((start, m))
    return clusters


def compute_ctqw_eq17_pinching(
    A: np.ndarray,
    *,
    degeneracy_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Compute exact Mohtashim et al. (2026) Eq. (17) centrality and Eq. (30) transition matrix.

    Uses exact orthogonal eigenspace projectors ``Pi_alpha = V_alpha V_alpha^T`` so both
    the infinite-time Cesaro occupation probability
        ``P_bar(i) = sum_alpha |<i| Pi_alpha |psi_0>|^2``   (Eq. 17)
    and the infinite-time averaged transition matrix
        ``T^(Q)_{ij} = sum_alpha |<i| Pi_alpha |j>|^2``      (Eq. 30)
    are strictly invariant to arbitrary orthogonal rotations inside degenerate eigenspaces.

    Returns ``(scores, transition_matrix, spectral_stats)`` where ``scores`` sums to 1
    and ``transition_matrix`` is symmetric with zero diagonal.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(f"A must be a square 2D array, got shape {A_arr.shape}.")
    n = A_arr.shape[0]
    if n == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            {"n_distinct_eigenspaces": 0, "n_degenerate_eigenspaces": 0, "max_degeneracy": 0},
        )
    if n == 1:
        return (
            np.ones(1, dtype=np.float64),
            np.zeros((1, 1), dtype=np.float64),
            {"n_distinct_eigenspaces": 1, "n_degenerate_eigenspaces": 0, "max_degeneracy": 1},
        )

    A_sym = 0.5 * (A_arr + A_arr.T)
    eigvals, eigvecs = eigh(A_sym)
    clusters = group_degenerate_eigenspaces(eigvals, degeneracy_tol=degeneracy_tol)

    psi0 = np.full(n, 1.0 / math.sqrt(float(n)), dtype=np.float64)
    scores = np.zeros(n, dtype=np.float64)
    nondeg_cols: list[int] = []
    deg_clusters: list[tuple[int, int]] = []
    max_deg = 1

    for start, end in clusters:
        mult = end - start
        if mult == 1:
            v = eigvecs[:, start]
            c = float(np.dot(v, psi0))
            scores += (c * c) * (v * v)
            nondeg_cols.append(start)
        else:
            V_sub = eigvecs[:, start:end]
            proj = V_sub @ (V_sub.T @ psi0)
            scores += proj * proj
            deg_clusters.append((start, end))
            if mult > max_deg:
                max_deg = mult

    # Eq. (30): T^(Q)_{ij} = sum_alpha (Pi_alpha)_{ij}^2
    T_q = np.zeros((n, n), dtype=np.float64)
    if nondeg_cols:
        V_nd2 = eigvecs[:, nondeg_cols] ** 2
        T_q += V_nd2 @ V_nd2.T
    for start, end in deg_clusters:
        V_sub = eigvecs[:, start:end]
        Pi_sub = V_sub @ V_sub.T
        T_q += Pi_sub * Pi_sub

    scores = np.where(np.isfinite(scores), np.maximum(scores, 0.0), 0.0)
    total = float(np.sum(scores))
    if total > 1e-15:
        scores = scores / total
    else:
        scores = np.full(n, 1.0 / float(n), dtype=np.float64)

    T_q = np.where(np.isfinite(T_q), np.maximum(T_q, 0.0), 0.0)
    T_q = 0.5 * (T_q + T_q.T)
    np.fill_diagonal(T_q, 0.0)

    stats = {
        "n_distinct_eigenspaces": len(clusters),
        "n_degenerate_eigenspaces": len(deg_clusters),
        "max_degeneracy": max_deg,
    }
    return scores, T_q, stats


# ---------------------------------------------------------------------------
# Elementary-Gate Circuit Compiler & Resource Estimator (No Opaque Unitaries!)
# ---------------------------------------------------------------------------


def _emit_native_h(ops: list[dict[str, Any]], qubit: int) -> None:
    """Emit Hadamard ``H`` in native ``{rz, sx}``: ``RZ(pi/2) SX RZ(pi/2) = e^{-i pi/4} H``."""
    ops.append({"gate": "rz", "qubits": [qubit], "params": [0.5 * math.pi]})
    ops.append({"gate": "sx", "qubits": [qubit], "params": []})
    ops.append({"gate": "rz", "qubits": [qubit], "params": [0.5 * math.pi]})


def _emit_native_ry(ops: list[dict[str, Any]], qubit: int, theta: float) -> None:
    """Emit ``RY(theta)`` in native ``{rz, sx}``: ``RZ(pi) SX RZ(theta + pi) SX = -i RY(theta)``."""
    if abs(theta) <= 1e-15:
        return
    ops.append({"gate": "sx", "qubits": [qubit], "params": []})
    ops.append({"gate": "rz", "qubits": [qubit], "params": [float(theta) + math.pi]})
    ops.append({"gate": "sx", "qubits": [qubit], "params": []})
    ops.append({"gate": "rz", "qubits": [qubit], "params": [math.pi]})


def _emit_native_s(ops: list[dict[str, Any]], qubit: int) -> None:
    """Emit ``S`` in native ``{rz}``: ``RZ(pi/2) = e^{-i pi/4} S``."""
    ops.append({"gate": "rz", "qubits": [qubit], "params": [0.5 * math.pi]})


def _emit_native_sdg(ops: list[dict[str, Any]], qubit: int) -> None:
    """Emit ``Sdg`` in native ``{rz}``: ``RZ(-pi/2) = e^{i pi/4} Sdg``."""
    ops.append({"gate": "rz", "qubits": [qubit], "params": [-0.5 * math.pi]})


def _emit_controlled_ry(
    ops: list[dict[str, Any]],
    ctrl: int,
    target: int,
    theta: float,
    *,
    ctrl_val: int = 1,
) -> None:
    """Decompose single-controlled ``RY(theta)`` into strictly native ``{rz, sx, x, cx}``."""
    if abs(theta) <= 1e-15:
        return
    if ctrl_val == 0:
        ops.append({"gate": "x", "qubits": [ctrl], "params": []})
    _emit_native_ry(ops, target, 0.5 * theta)
    ops.append({"gate": "cx", "qubits": [ctrl, target], "params": []})
    _emit_native_ry(ops, target, -0.5 * theta)
    ops.append({"gate": "cx", "qubits": [ctrl, target], "params": []})
    if ctrl_val == 0:
        ops.append({"gate": "x", "qubits": [ctrl], "params": []})


def _emit_controlled_h(
    ops: list[dict[str, Any]],
    ctrl: int,
    target: int,
    *,
    ctrl_val: int = 0,
) -> None:
    """Decompose single-controlled Hadamard into native ``{rz, sx, x, cx}`` (1 CX).

    Uses ``R_Y(pi/4) Z R_Y(-pi/4) = H`` and ``CZ = (I x H) CX (I x H)``.
    """
    if ctrl_val == 0:
        ops.append({"gate": "x", "qubits": [ctrl], "params": []})
    _emit_native_ry(ops, target, -0.25 * math.pi)
    _emit_native_h(ops, target)
    ops.append({"gate": "cx", "qubits": [ctrl, target], "params": []})
    _emit_native_h(ops, target)
    _emit_native_ry(ops, target, 0.25 * math.pi)
    if ctrl_val == 0:
        ops.append({"gate": "x", "qubits": [ctrl], "params": []})


def compile_uniform_prefix_state_prep(n: int, n_qubits: int) -> list[dict[str, Any]]:
    """Compile exact ``|0...0> -> (1/sqrt(n)) sum_{j=0}^{n-1} |j>`` (up to global phase) in ``{rz, sx, x, cx}``.

    Uses binary-cube prefix decomposition (Shukla & Vedula 2024, *Quantum Inf. Process.* 23:38)
    in Qiskit little-endian bit order (qubit 0 = LSB), requiring strictly ``<= 3*q`` CX gates
    and zero ancillas for any ``1 <= n <= 2^q``.
    """
    if n < 1 or n > (1 << n_qubits):
        raise ValueError(f"n={n} out of range [1, {1 << n_qubits}] for n_qubits={n_qubits}.")

    ops: list[dict[str, Any]] = []
    if n == 1:
        return ops
    if n == (1 << n_qubits):
        for q_i in range(n_qubits):
            _emit_native_h(ops, q_i)
        return ops

    set_bits = [k for k in range(n_qubits) if (n >> k) & 1]
    m = len(set_bits)
    if m == 1:
        for q_i in range(set_bits[0]):
            _emit_native_h(ops, q_i)
        return ops

    # Suffix counts M_j = sum_{s=0}^j 2^{i_s}
    suffix_counts: list[int] = []
    running = 0
    for b in set_bits:
        running += 1 << b
        suffix_counts.append(running)

    # Top-down amplitude splits along set bits (only single-control CRY needed!)
    msb = set_bits[m - 1]
    theta_top = 2.0 * math.acos(math.sqrt(float(1 << msb) / float(suffix_counts[m - 1])))
    _emit_native_ry(ops, msb, theta_top)

    for j in range(m - 2, 0, -1):
        b_curr = set_bits[j]
        b_prev = set_bits[j + 1]
        theta_j = 2.0 * math.acos(math.sqrt(float(1 << b_curr) / float(suffix_counts[j])))
        _emit_controlled_ry(ops, ctrl=b_prev, target=b_curr, theta=theta_j, ctrl_val=1)

    # Bottom-up Hadamards filling each binary cube (0-controlled CH on single split qubit!)
    for q_i in range(set_bits[0]):
        _emit_native_h(ops, q_i)
    for j in range(1, m):
        b_lo = set_bits[j - 1]
        b_hi = set_bits[j]
        for q_i in range(b_lo, b_hi):
            _emit_controlled_h(ops, ctrl=b_hi, target=q_i, ctrl_val=0)

    return ops


def decompose_pauli_basis(H: np.ndarray, *, tol: float = 1e-13) -> list[tuple[str, float]]:
    """Expand a Hermitian ``2^q x 2^q`` matrix into canonical Pauli strings ``[(label, coeff)]``.

    Uses little-endian qubit indexing where ``label[q_idx]`` is the Pauli operator
    (``'I'``, ``'X'``, ``'Y'``, ``'Z'``) acting on qubit ``q_idx`` (qubit 0 = LSB).
    Intended for small circuit-equivalence verification instances (``q <= 5``).
    """
    H_arr = np.asarray(H, dtype=np.complex128)
    if H_arr.ndim != 2 or H_arr.shape[0] != H_arr.shape[1]:
        raise ValueError(f"H must be a square 2D array, got shape {H_arr.shape}.")
    dim = H_arr.shape[0]
    if dim == 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Matrix dimension must be a power of 2, got {dim}.")
    n_qubits = round(math.log2(dim))
    if n_qubits > 5:
        raise ValueError(f"Dense Pauli expansion is restricted to q <= 5 (dim <= 32), got q={n_qubits}.")
    if n_qubits == 0:
        coeff_real = float(H_arr[0, 0].real)
        return [("", coeff_real)] if abs(coeff_real) > tol else []

    pauli_1q: dict[str, np.ndarray] = {
        "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }

    # Enumerate 4^q Pauli strings in canonical order; little-endian kron(P_{q-1}, ..., P_0)
    terms: list[tuple[str, float]] = []
    alphabet = ("I", "X", "Y", "Z")
    n_total = 4**n_qubits
    inv_dim = 1.0 / float(dim)

    for code in range(n_total):
        chars: list[str] = []
        tmp = code
        for _ in range(n_qubits):
            chars.append(alphabet[tmp & 3])
            tmp >>= 2
        label = "".join(chars)
        # Real symmetric H has zero trace against odd-Y Pauli strings -> skip immediately
        if label.count("Y") % 2 == 1 and np.allclose(H_arr.imag, 0.0, atol=1e-14):
            continue
        mat = pauli_1q[chars[-1]]
        for q_i in range(n_qubits - 2, -1, -1):
            mat = np.kron(mat, pauli_1q[chars[q_i]])
        coeff = complex(np.sum(mat.conj() * H_arr) * inv_dim)
        if abs(coeff.real) > tol:
            terms.append((label, float(coeff.real)))
    return terms


def _emit_pauli_rotation(
    ops: list[dict[str, Any]],
    pauli_label: str,
    angle: float,
) -> None:
    """Emit native ``{rz, sx, x, cx}`` gates for ``exp(-i * angle * P)``."""
    active = [(q_i, ch) for q_i, ch in enumerate(pauli_label) if ch != "I"]
    if not active or abs(angle) <= 1e-15:
        return

    # Basis change to Z on all active qubits
    for q_i, ch in active:
        if ch == "X":
            _emit_native_h(ops, q_i)
        elif ch == "Y":
            _emit_native_sdg(ops, q_i)
            _emit_native_h(ops, q_i)

    # Parity CNOT ladder onto last active qubit
    for idx in range(len(active) - 1):
        ops.append({"gate": "cx", "qubits": [active[idx][0], active[idx + 1][0]], "params": []})

    # RZ(2 * angle) implements exp(-i * angle * Z)
    ops.append({"gate": "rz", "qubits": [active[-1][0]], "params": [2.0 * angle]})

    # Uncompute CNOT ladder
    for idx in range(len(active) - 2, -1, -1):
        ops.append({"gate": "cx", "qubits": [active[idx][0], active[idx + 1][0]], "params": []})

    # Undo basis change
    for q_i, ch in active:
        if ch == "X":
            _emit_native_h(ops, q_i)
        elif ch == "Y":
            _emit_native_h(ops, q_i)
            _emit_native_s(ops, q_i)


def build_ctqw_elementary_circuit_ops(
    A: np.ndarray,
    t: float,
    *,
    trotter_steps: int = 8,
    include_state_prep: bool = True,
) -> tuple[int, list[dict[str, Any]]]:
    """Compile ``e^{-i A_p t} |psi_0>`` into strictly elementary 1q+CX gates (``n <= 16``).

    Uses exact Shukla-Vedula binary-prefix state preparation followed by 2nd-order
    Suzuki-Trotter (``S_2``) Pauli-string evolution with zero opaque multi-qubit gates.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(f"A must be a square 2D array, got shape {A_arr.shape}.")
    n = A_arr.shape[0]
    if n < 1 or n > 16:
        raise ValueError(f"Elementary circuit synthesis supports 1 <= n <= 16, got n={n}.")
    n_qubits = max(1, math.ceil(math.log2(max(n, 2))))
    dim = 1 << n_qubits

    A_pad = np.zeros((dim, dim), dtype=np.float64)
    A_pad[:n, :n] = 0.5 * (A_arr + A_arr.T)
    pauli_terms = [(lbl, coeff) for lbl, coeff in decompose_pauli_basis(A_pad) if any(ch != "I" for ch in lbl)]

    ops: list[dict[str, Any]] = []
    if include_state_prep:
        ops.extend(compile_uniform_prefix_state_prep(n, n_qubits))

    steps = max(1, int(trotter_steps))
    half_dt = 0.5 * float(t) / float(steps)
    if abs(half_dt) > 1e-15 and pauli_terms:
        rev_terms = list(reversed(pauli_terms))
        for _ in range(steps):
            for lbl, coeff in pauli_terms:
                _emit_pauli_rotation(ops, lbl, half_dt * coeff)
            for lbl, coeff in rev_terms:
                _emit_pauli_rotation(ops, lbl, half_dt * coeff)

    return n_qubits, ops


def simulate_elementary_circuit_statevector(
    n_qubits: int,
    ops: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Simulate a sequence of elementary 1q/CX gate ops in little-endian basis (exact complex128)."""
    dim = 1 << n_qubits
    psi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0 + 0.0j
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def _apply_1q(state: np.ndarray, q: int, mat: np.ndarray) -> None:
        step = 1 << (q + 1)
        half = 1 << q
        a00, a01, a10, a11 = mat[0, 0], mat[0, 1], mat[1, 0], mat[1, 1]
        for base in range(0, dim, step):
            idx0 = slice(base, base + half)
            idx1 = slice(base + half, base + step)
            v0 = state[idx0].copy()
            v1 = state[idx1].copy()
            state[idx0] = a00 * v0 + a01 * v1
            state[idx1] = a10 * v0 + a11 * v1

    h_mat = np.array([[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=np.complex128)
    x_mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sx_mat = 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)
    s_mat = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
    sdg_mat = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)

    for op in ops:
        g = str(op["gate"]).lower()
        qs = [int(q) for q in op["qubits"]]
        params = [float(p) for p in op.get("params", [])]
        if g == "h":
            _apply_1q(psi, qs[0], h_mat)
        elif g == "x":
            _apply_1q(psi, qs[0], x_mat)
        elif g == "sx":
            _apply_1q(psi, qs[0], sx_mat)
        elif g == "s":
            _apply_1q(psi, qs[0], s_mat)
        elif g == "sdg":
            _apply_1q(psi, qs[0], sdg_mat)
        elif g == "ry":
            c = math.cos(0.5 * params[0])
            s = math.sin(0.5 * params[0])
            _apply_1q(psi, qs[0], np.array([[c, -s], [s, c]], dtype=np.complex128))
        elif g == "rz":
            p_neg = complex(math.cos(-0.5 * params[0]), math.sin(-0.5 * params[0]))
            p_pos = complex(math.cos(0.5 * params[0]), math.sin(0.5 * params[0]))
            _apply_1q(psi, qs[0], np.array([[p_neg, 0.0], [0.0, p_pos]], dtype=np.complex128))
        elif g == "cx":
            ctrl, tgt = qs[0], qs[1]
            c_bit = 1 << ctrl
            t_bit = 1 << tgt
            for idx in range(dim):
                if (idx & c_bit) and not (idx & t_bit):
                    partner = idx | t_bit
                    psi[idx], psi[partner] = psi[partner], psi[idx]
        else:
            raise ValueError(f"Unsupported elementary gate {g!r}.")

    return psi


def compile_ctqw_qiskit_circuit(
    A: np.ndarray,
    t: float,
    *,
    trotter_steps: int = 8,
    include_state_prep: bool = True,
) -> Any:
    """Build a Qiskit ``QuantumCircuit`` using ONLY elementary 1q/CX gates (lazy ``qiskit`` import)."""
    from qiskit import QuantumCircuit

    n_qubits, ops = build_ctqw_elementary_circuit_ops(
        A,
        t,
        trotter_steps=trotter_steps,
        include_state_prep=include_state_prep,
    )
    qc = QuantumCircuit(n_qubits)
    for op in ops:
        g = str(op["gate"]).lower()
        qs = [int(q) for q in op["qubits"]]
        params = [float(p) for p in op.get("params", [])]
        if g == "h":
            qc.h(qs[0])
        elif g == "x":
            qc.x(qs[0])
        elif g == "sx":
            qc.sx(qs[0])
        elif g == "s":
            qc.s(qs[0])
        elif g == "sdg":
            qc.sdg(qs[0])
        elif g == "ry":
            qc.ry(params[0], qs[0])
        elif g == "rz":
            qc.rz(params[0], qs[0])
        elif g == "cx":
            qc.cx(qs[0], qs[1])
        else:
            raise ValueError(f"Unsupported elementary gate {g!r}.")
    return qc


def estimate_ctqw_elementary_resources(
    n_residues: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    *,
    trotter_steps: int = 10,
) -> dict[str, Any]:
    """Compute transparent elementary-gate ``{rz, sx, x, cx}`` resource counts for sparse CTQW.

    Replaces upstream dense ``qml.QubitUnitary`` (``O(4^q)`` CNOTs) with explicit accounting:
    - Uniform prefix state prep: exact Shukla-Vedula (2024) CX & 1q count (``<= 3*q`` CX).
    - Sparse QROM edge-weight loading floor: ``2 * E * q`` 2q gates (Liu et al. 2024/2025).
    - Sparse 2-level Givens-edge Trotter evolution: per edge ``(u, v)`` of Hamming distance
      ``h = popcount(u ^ v)``, ``2 * (h - 1)`` basis-alignment CX + multi-controlled ``RX``
      clean-ancilla decomposition ``c_mcx(q - 1)`` CX gates across ``trotter_steps`` layers.
    """
    n = max(1, int(n_residues))
    q = max(1, math.ceil(math.log2(max(n, 2))))
    hilbert_dim = 1 << q
    n_edges = int(edge_u.size)

    prep_ops = compile_uniform_prefix_state_prep(n, q)
    prep_2q = sum(1 for op in prep_ops if op["gate"] == "cx")
    prep_1q = len(prep_ops) - prep_2q

    # QROM sparse edge-loading lower bound (Q-OP-3: Omega(E) non-periodic protein contacts)
    qrom_2q = 2 * n_edges * q
    qrom_1q = 4 * n_edges * q
    data_loading_2q = prep_2q + qrom_2q

    # Multi-controlled RX(2*theta) CX cost with O(q) ancilla-assisted linear synthesis (Maslov 2016)
    ctrl_count = max(0, q - 1)
    if ctrl_count == 0:
        mcx_per_edge = 0
        m1q_per_edge = 3
    elif ctrl_count == 1:
        mcx_per_edge = 2
        m1q_per_edge = 6
    else:
        mcx_per_edge = 8 * ctrl_count - 6
        m1q_per_edge = 12 * ctrl_count

    if n_edges > 0:
        xor_vals = np.bitwise_xor(edge_u.astype(np.int64), edge_v.astype(np.int64))
        hamming = np.asarray([int(v).bit_count() for v in xor_vals], dtype=np.int64)
        align_cx_total = int(np.sum(2 * np.maximum(hamming - 1, 0)))
    else:
        align_cx_total = 0

    steps = max(1, int(trotter_steps))
    evol_2q_per_step = align_cx_total + n_edges * mcx_per_edge
    evol_1q_per_step = n_edges * m1q_per_edge
    evolution_2q = steps * evol_2q_per_step
    evolution_1q = steps * evol_1q_per_step

    total_2q = data_loading_2q + evolution_2q
    total_1q = prep_1q + qrom_1q + evolution_1q
    # Conservative 2q depth on a single q-qubit log-encoded register (serial edge layers)
    depth_2q = prep_2q + (qrom_2q // max(1, q // 2)) + evolution_2q

    return {
        "n_residues": n,
        "subspace_dim": n,
        "hilbert_dim": hilbert_dim,
        "n_qubits": q,
        "n_edges": n_edges,
        "trotter_steps": steps,
        "state_prep_1q_gates": int(prep_1q),
        "state_prep_2q_gates": int(prep_2q),
        "data_loading_2q_gates": int(data_loading_2q),
        "evolution_2q_gates": int(evolution_2q),
        "n_1q_gates": int(total_1q),
        "n_2q_gates": int(total_2q),
        "depth_2q": int(depth_2q),
        "gate_basis": list(_ELEMENTARY_GATE_BASIS),
        "opaque_multi_qubit_unitary": False,
        "compilation_method": "sparse_2level_givens_trotter_plus_prefix_state_prep",
    }


def _build_representative_hardware_provenance(trotter_steps: int = 10) -> dict[str, Any]:
    """Build static ``5B_Early_FTQC`` hardware provenance for representative median protein (N=700)."""
    rep_n = 700
    # Deterministic sparse chain+tertiary contact pattern (~4*N undirected edges, avg deg ~8)
    u_list: list[int] = []
    v_list: list[int] = []
    for offset in (1, 2, 3, 4):
        idx = np.arange(0, rep_n - offset, dtype=np.int64)
        u_list.append(idx)
        v_list.append(idx + offset)
    res = estimate_ctqw_elementary_resources(
        rep_n,
        np.concatenate(u_list),
        np.concatenate(v_list),
        trotter_steps=trotter_steps,
    )
    return {
        "platform": "superconducting",
        "n_qubits": res["n_qubits"],
        "n_1q_gates": res["n_1q_gates"],
        "n_2q_gates": res["n_2q_gates"],
        "depth_2q": res["depth_2q"],
        "data_loading_2q_gates": res["data_loading_2q_gates"],
        "evolution_2q_gates": res["evolution_2q_gates"],
        "gate_basis": res["gate_basis"],
        "opaque_multi_qubit_unitary": False,
        "compilation_method": res["compilation_method"],
        "reference_execution_model": "exact_eq17_degenerate_eigenspace_pinching",
        "representative_n_residues": rep_n,
        "per_target_breakdown_in_output": True,
    }


class CTQWRINMohtashimSolver:
    """Mohtashim, Sajjan & Kais (2026, *JACS*) Pure Quantum CTQW RIN Centrality (Track B).

    Constructs the inverse-square weighted Cα residue interaction network
    (``w_ij = 1 / d_ij^2`` for ``0 < d_ij < 8.0 A``, Eq. 1) across all chains using full
    canonical ``(chain_id, auth_seq_id, ins_code, key)`` indexing, and evaluates exact
    Eq. (17) degenerate-subspace pinching centrality and Eq. (30) time-averaged quantum
    transition probabilities ``T^(Q)_{ij}`` in the single-walker physical subspace
    (``quantum_execution_mode="subspace_reference_sim"``), alongside per-target elementary
    ``{rz, sx, x, cx}`` resource compilation in ``SolverOutput.compute_breakdown``.
    """

    def __init__(
        self,
        *,
        cutoff_A: float = 8.0,
        degeneracy_tol: float = 1e-9,
        trotter_steps: int = 10,
    ) -> None:
        self.cutoff_A = float(cutoff_A)
        self.degeneracy_tol = float(degeneracy_tol)
        self.trotter_steps = int(trotter_steps)
        self.metadata = SolverMetadata(
            solver_name="ctqw_rin_mohtashim",
            family="quantum_walks",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5B_Early_FTQC",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance=_build_representative_hardware_provenance(trotter_steps=self.trotter_steps),
            hyperparameters={
                "cutoff_A": self.cutoff_A,
                "edge_weight": "1/d_ca^2",
                "hamiltonian": "weighted_adjacency_A",
                "initial_state": "uniform_physical_superposition",
                "pinching_formula": "exact_eq17_degenerate_eigenspace_projector",
                "degeneracy_tol": self.degeneracy_tol,
                "trotter_steps": self.trotter_steps,
                "reference": "Mohtashim_Sajjan_Kais_2026_JACS_10.1021/jacs.6c08053",
                "upstream_repo": "IshmamShah/CTQW_RIN (MIT)",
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
        if n == 0:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=[],
                residue_scores=[],
                connectivity_matrix=[],
                compute_breakdown={},
                metadata=self.metadata,
                runtime_sec=max(0.0, time.perf_counter() - t0),
            )

        # Canonical biological residue ordering by (chain, auth_seq_id, ins_code, key)
        # prevents bare-resseq multi-chain collisions, guarantees exact permutation invariance,
        # and preserves backbone sequence locality to avoid artificial Hamming-distance CX inflation.
        order = np.asarray(canonical_residue_order(structure), dtype=np.int64)
        inv_order = np.empty(n, dtype=np.int64)
        inv_order[order] = np.arange(n, dtype=np.int64)
        dmat_c = np.asarray(structure.ca_dmat, dtype=np.float64)[np.ix_(order, order)]
        A_c = build_mohtashim_rin_adjacency(dmat_c, cutoff_A=self.cutoff_A)

        edge_u, edge_v = np.where(np.triu(A_c > 0.0, k=1))
        scores_c, T_q_c, spectral_stats = compute_ctqw_eq17_pinching(
            A_c,
            degeneracy_tol=self.degeneracy_tol,
        )

        resources = estimate_ctqw_elementary_resources(
            n,
            edge_u,
            edge_v,
            trotter_steps=self.trotter_steps,
        )

        scores = scores_c[inv_order]
        C = T_q_c[np.ix_(inv_order, inv_order)]
        C = 0.5 * (C + C.T)
        np.fill_diagonal(C, 0.0)

        elapsed = max(0.0, time.perf_counter() - t0)
        breakdown: dict[str, Any] = {
            **resources,
            **spectral_stats,
            "quantum_execution_mode": "subspace_reference_sim",
            "hardware_tier": "5B_Early_FTQC",
            "subspace_eval_runtime_sec": round(elapsed, 6),
        }

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=C.tolist(),
            compute_breakdown=breakdown,
            metadata=self.metadata,
            runtime_sec=elapsed,
        )


__all__ = [
    "CTQWRINMohtashimSolver",
    "build_ctqw_elementary_circuit_ops",
    "build_mohtashim_rin_adjacency",
    "compile_ctqw_qiskit_circuit",
    "compile_uniform_prefix_state_prep",
    "compute_ctqw_eq17_pinching",
    "decompose_pauli_basis",
    "estimate_ctqw_elementary_resources",
    "group_degenerate_eigenspaces",
    "simulate_elementary_circuit_statevector",
]
