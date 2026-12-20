"""SE(3), residue-permutation, and two-stage quantum hardware invariance verification for evalpipe.

Implements Protocol v3.5 invariance verification across:
- Strict deterministic SE(3) + residue-order permutation invariance (``<= 1e-6`` on
  both per-residue scores and optional ``N x N`` ``connectivity_matrix``)
- Stage-1 deterministic ``PreMeasurementArtifact`` invariance (Hamiltonian, QUBO/Ising,
  compiled circuit gate sequences, or ideal expectations)
- Stage-2 stochastic quantum hardware/noisy-simulator invariance (Satterthwaite global
  RMS F-ratio, Empirical-Bayes moderated t-tests, NSR, rank drop, and matrix fidelity)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import spearmanr
from scipy.stats import t as t_dist

from evalpipe._validation import (
    as_real_float_array as _as_real_float_array,
)
from evalpipe._validation import (
    is_constant_array as _is_constant_array,
)
from evalpipe._validation import (
    validate_finite_float as _validate_finite_float,
)
from evalpipe._validation import (
    validate_strict_int_sequence,
)
from evalpipe.contract import (
    STOCHASTIC_QUANTUM_MODES,
    AllostericSolver,
    PreMeasurementArtifact,
    QuantumPreMeasurementAuditable,
    SolverMetadata,
    SolverOutput,
    _extract_shots_from_provenance,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import BenchmarkEntry
from evalpipe.stats import _rescale_finite
from evalpipe.watchdog import (
    DEFAULT_STALL_TIMEOUT_SEC,
    DEFAULT_TIMEOUT_SEC,
    run_solver_with_watchdog,
)

_CMAT_UNSET: Any = object()


def align_solver_output(
    structure: CleanedStructure,
    output: SolverOutput,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Verify exact residue-key bijection and align scores (and optional matrix) to structure order."""
    expected_keys = [r.key for r in structure.residues]
    n = len(expected_keys)
    if len(output.residue_keys) != n:
        raise ValueError(f"Solver returned {len(output.residue_keys)} residue_keys, expected {n}.")
    if output.residue_keys == expected_keys:
        scores = np.asarray(output.residue_scores, dtype=np.float64)
        c_mat = (
            np.asarray(output.connectivity_matrix, dtype=np.float64) if output.connectivity_matrix is not None else None
        )
        return scores, c_mat

    out_key_to_idx: dict[str, int] = {}
    for idx, k in enumerate(output.residue_keys):
        if k in out_key_to_idx:
            raise ValueError(f"Solver returned duplicate residue_key '{k}'.")
        out_key_to_idx[k] = idx

    missing = [k for k in expected_keys if k not in out_key_to_idx]
    if missing:
        raise ValueError(f"Solver residue_keys missing {len(missing)} expected keys (e.g. {missing[:3]}).")

    perm = [out_key_to_idx[k] for k in expected_keys]
    scores = np.asarray([output.residue_scores[i] for i in perm], dtype=np.float64)
    c_mat = None
    if output.connectivity_matrix is not None:
        raw_c = np.asarray(output.connectivity_matrix, dtype=np.float64)
        c_mat = raw_c[np.ix_(perm, perm)]
    return scores, c_mat


def align_block_assignments(
    structure: CleanedStructure,
    output: SolverOutput,
) -> np.ndarray | None:
    """Align optional ``SolverOutput.block_assignments`` to canonical ``structure.residues`` order."""
    if output.block_assignments is None:
        return None
    expected_keys = [r.key for r in structure.residues]
    raw_blocks = output.block_assignments
    if len(raw_blocks) != len(output.residue_keys):
        raise ValueError(
            f"block_assignments length ({len(raw_blocks)}) != residue_keys length ({len(output.residue_keys)})."
        )
    if output.residue_keys == expected_keys:
        aligned_vals = raw_blocks
    else:
        out_key_to_idx: dict[str, int] = {}
        for idx, k in enumerate(output.residue_keys):
            if k in out_key_to_idx:
                raise ValueError(f"Solver returned duplicate residue_key '{k}'.")
            out_key_to_idx[k] = idx
        missing = [k for k in expected_keys if k not in out_key_to_idx]
        if missing:
            raise ValueError(f"Solver residue_keys missing {len(missing)} expected keys (e.g. {missing[:3]}).")
        aligned_vals = [raw_blocks[out_key_to_idx[k]] for k in expected_keys]

    checked = validate_strict_int_sequence(aligned_vals, "block_assignments", int64_bounds=True)
    return np.asarray(checked, dtype=np.int64)


def make_se3_permuted_bundle(
    structure: CleanedStructure,
    graph: GraphBundle,
    *,
    seed: int,
    rot_idx: int,
) -> tuple[CleanedStructure, GraphBundle, np.ndarray, np.ndarray]:
    """Generate a deterministic SE(3)-rotated, translated, and residue-permuted copy of inputs.

    Shared identically by live ``evaluate_solver`` and offline ``export_tier_inputs`` /
    ``evaluate_predictions_file`` probe verification.
    """
    n = len(structure.residues)
    rng = np.random.default_rng(int(seed) + 9999 + int(rot_idx) * 101)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    rot = q
    trans = np.array([13.7 + rot_idx * 5.1, -24.2 - rot_idx * 3.3, 8.9 + rot_idx * 2.7], dtype=np.float64)

    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)

    def _xform_pt(pt: np.ndarray) -> np.ndarray:
        return pt @ rot.T + trans

    new_residues = []
    for old_i in perm:
        r = structure.residues[int(old_i)]
        ca_new = _xform_pt(np.asarray(r.ca_xyz, dtype=np.float64))
        cb_new = _xform_pt(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
        new_residues.append(
            r.model_copy(
                update={
                    "ca_xyz": (float(ca_new[0]), float(ca_new[1]), float(ca_new[2])),
                    "cb_or_centroid_xyz": (float(cb_new[0]), float(cb_new[1]), float(cb_new[2])),
                }
            )
        )

    new_heavy = [
        [(atom_name, elem, _xform_pt(xyz)) for atom_name, elem, xyz in structure.heavy_atoms_by_idx[int(old_i)]]
        for old_i in perm
    ]
    new_struct = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path="<in-memory-transformed>",
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=new_residues,
        ca_coords=_xform_pt(structure.ca_coords[perm]),
        cb_coords=_xform_pt(structure.cb_coords[perm]),
        rsasa_array=structure.rsasa_array[perm].copy(),
        ca_neighbors_10a_array=structure.ca_neighbors_10a_array[perm].copy(),
        z_b_array=structure.z_b_array[perm].copy(),
        ca_dmat=structure.ca_dmat[np.ix_(perm, perm)].copy(),
        key_to_idx={r.key: idx for idx, r in enumerate(new_residues)},
        heavy_atoms_by_idx=new_heavy,
    )
    new_graph = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=graph.n_residues,
        beta=graph.beta,
        backbone_mask=graph.backbone_mask[np.ix_(perm, perm)].copy(),
        noncovalent_mask=graph.noncovalent_mask[np.ix_(perm, perm)].copy(),
        eps_matrix=graph.eps_matrix[np.ix_(perm, perm)].copy(),
        weight_matrix=graph.weight_matrix[np.ix_(perm, perm)].copy(),
        heavy_atom_edge_count=graph.heavy_atom_edge_count,
        edge_class_counts=dict(graph.edge_class_counts),
    )
    return new_struct, new_graph, perm, inv_perm


def verify_premeasurement_artifact_invariance(
    orig_artifact: PreMeasurementArtifact,
    xform_artifact: PreMeasurementArtifact,
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify Stage-1 deterministic pre-measurement artifact invariance to ``<= tol``."""
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"tol must be a finite real number >= 0.0, not {type(tol).__name__} ({tol!r}).")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"tol must be finite and >= 0.0, got {tol!r}.")
    try:
        orig = PreMeasurementArtifact.model_validate(orig_artifact)
        xform = PreMeasurementArtifact.model_validate(xform_artifact)
    except Exception as exc:
        kind = getattr(orig_artifact, "artifact_kind", None)
        return {
            "passed": False,
            "artifact_kind": kind,
            "max_abs_artifact_drift": None,
            "error": f"Invalid PreMeasurementArtifact: {exc}",
        }

    if orig.artifact_kind != xform.artifact_kind:
        return {
            "passed": False,
            "artifact_kind": orig.artifact_kind,
            "max_abs_artifact_drift": None,
            "error": f"artifact_kind mismatch: {orig.artifact_kind!r} != {xform.artifact_kind!r}",
        }
    if set(orig.unit_keys) != set(xform.unit_keys):
        return {
            "passed": False,
            "artifact_kind": orig.artifact_kind,
            "max_abs_artifact_drift": None,
            "error": "PreMeasurementArtifact.unit_keys set mismatch across SE(3)+permuted frames.",
        }

    xf_idx = {k: i for i, k in enumerate(xform.unit_keys)}
    order = [xf_idx[k] for k in orig.unit_keys]
    max_drift = 0.0

    for vec_name in ("linear_terms", "jump_diagonal", "ideal_scores"):
        v_o = getattr(orig, vec_name)
        v_x = getattr(xform, vec_name)
        if (v_o is None) != (v_x is None):
            return {
                "passed": False,
                "artifact_kind": orig.artifact_kind,
                "max_abs_artifact_drift": None,
                "error": f"Presence mismatch for artifact field '{vec_name}'.",
            }
        if v_o is not None and v_x is not None:
            arr_o = np.asarray(v_o, dtype=np.float64)
            arr_x = np.asarray([v_x[i] for i in order], dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                d_val = float(np.max(np.abs(arr_x - arr_o))) if arr_o.size > 0 else 0.0
            max_drift = float("inf") if not math.isfinite(d_val) else max(max_drift, d_val)

    for mat_name in ("quadratic_matrix", "ideal_connectivity_matrix"):
        m_o = getattr(orig, mat_name)
        m_x = getattr(xform, mat_name)
        if (m_o is None) != (m_x is None):
            return {
                "passed": False,
                "artifact_kind": orig.artifact_kind,
                "max_abs_artifact_drift": None,
                "error": f"Presence mismatch for artifact field '{mat_name}'.",
            }
        if m_o is not None and m_x is not None:
            arr_o = np.asarray(m_o, dtype=np.float64)
            arr_x = np.asarray(m_x, dtype=np.float64)[np.ix_(order, order)]
            with np.errstate(over="ignore", invalid="ignore"):
                d_val = float(np.max(np.abs(arr_x - arr_o))) if arr_o.size > 0 else 0.0
            max_drift = float("inf") if not math.isfinite(d_val) else max(max_drift, d_val)

    if (orig.canonical_gate_ops is None) != (xform.canonical_gate_ops is None):
        return {
            "passed": False,
            "artifact_kind": orig.artifact_kind,
            "max_abs_artifact_drift": None,
            "error": "Presence mismatch for canonical_gate_ops.",
        }
    if orig.canonical_gate_ops is not None and xform.canonical_gate_ops is not None:
        if len(orig.canonical_gate_ops) != len(xform.canonical_gate_ops):
            return {
                "passed": False,
                "artifact_kind": orig.artifact_kind,
                "max_abs_artifact_drift": None,
                "error": (
                    f"canonical_gate_ops length mismatch: {len(orig.canonical_gate_ops)} "
                    f"!= {len(xform.canonical_gate_ops)}."
                ),
            }
        if (orig.logical_to_unit_map is None) != (xform.logical_to_unit_map is None):
            return {
                "passed": False,
                "artifact_kind": orig.artifact_kind,
                "max_abs_artifact_drift": None,
                "error": "Presence mismatch for logical_to_unit_map across SE(3)+permuted frames.",
            }
        orig_q_map = orig.logical_to_unit_map if orig.logical_to_unit_map is not None else orig.unit_keys
        xform_q_map = xform.logical_to_unit_map if xform.logical_to_unit_map is not None else xform.unit_keys
        if (
            len(set(orig_q_map)) != len(orig_q_map)
            or len(set(xform_q_map)) != len(xform_q_map)
            or not set(orig_q_map).issubset(set(orig.unit_keys))
            or not set(xform_q_map).issubset(set(xform.unit_keys))
            or set(orig_q_map) != set(xform_q_map)
        ):
            return {
                "passed": False,
                "artifact_kind": orig.artifact_kind,
                "max_abs_artifact_drift": None,
                "error": (
                    "Invalid or mismatched logical_to_unit_map across SE(3)+permuted frames "
                    "(must be unique members of unit_keys with identical key sets)."
                ),
            }

        def _map_qubits(
            raw_qubits: Any,
            q_map: Sequence[str],
            *,
            op_idx: int,
            frame_label: str,
        ) -> tuple[list[str] | None, str | None]:
            if not isinstance(raw_qubits, (list, tuple)):
                return None, (f"Gate op #{op_idx} invalid non-sequence qubits {raw_qubits!r} in {frame_label} frame.")
            mapped: list[str] = []
            seen_qi: set[int] = set()
            for q in raw_qubits:
                if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)):
                    return None, (f"Gate op #{op_idx} invalid non-integer qubit index {q!r} in {frame_label} frame.")
                qi = int(q)
                if qi < 0 or qi >= len(q_map):
                    return None, (
                        f"Gate op #{op_idx} out-of-bounds qubit index {qi} in {frame_label} frame "
                        f"(valid range 0..{len(q_map) - 1})."
                    )
                if qi in seen_qi:
                    return None, (f"Gate op #{op_idx} duplicate qubit index {qi} in {frame_label} frame.")
                seen_qi.add(qi)
                mapped.append(str(q_map[qi]))
            return mapped, None

        for op_i, (op_o, op_x) in enumerate(zip(orig.canonical_gate_ops, xform.canonical_gate_ops, strict=True)):
            if str(op_o.get("gate")) != str(op_x.get("gate")):
                return {
                    "passed": False,
                    "artifact_kind": orig.artifact_kind,
                    "max_abs_artifact_drift": None,
                    "error": f"Gate op #{op_i} name mismatch: {op_o.get('gate')!r} != {op_x.get('gate')!r}.",
                }
            q_o = op_o.get("qubits")
            q_x = op_x.get("qubits")
            mapped_o, err_o = _map_qubits(q_o, orig_q_map, op_idx=op_i, frame_label="original")
            if err_o is not None or mapped_o is None:
                return {
                    "passed": False,
                    "artifact_kind": orig.artifact_kind,
                    "max_abs_artifact_drift": None,
                    "error": err_o,
                }
            mapped_x, err_x = _map_qubits(q_x, xform_q_map, op_idx=op_i, frame_label="transformed")
            if err_x is not None or mapped_x is None:
                return {
                    "passed": False,
                    "artifact_kind": orig.artifact_kind,
                    "max_abs_artifact_drift": None,
                    "error": err_x,
                }
            if mapped_o != mapped_x:
                return {
                    "passed": False,
                    "artifact_kind": orig.artifact_kind,
                    "max_abs_artifact_drift": None,
                    "error": f"Gate op #{op_i} qubit target mismatch: {mapped_o} != {mapped_x}.",
                }
            raw_p_o = op_o.get("params", []) if "params" in op_o else []
            raw_p_x = op_x.get("params", []) if "params" in op_x else []
            if not isinstance(raw_p_o, (list, tuple)) or not isinstance(raw_p_x, (list, tuple)):
                return {
                    "passed": False,
                    "artifact_kind": orig.artifact_kind,
                    "max_abs_artifact_drift": None,
                    "error": f"Gate op #{op_i} params must be a list/tuple of finite numbers.",
                }
            if len(raw_p_o) != len(raw_p_x):
                return {
                    "passed": False,
                    "artifact_kind": orig.artifact_kind,
                    "max_abs_artifact_drift": None,
                    "error": f"Gate op #{op_i} parameter arity mismatch.",
                }
            for a_raw, b_raw in zip(raw_p_o, raw_p_x, strict=True):
                if (
                    isinstance(a_raw, (bool, np.bool_))
                    or isinstance(b_raw, (bool, np.bool_))
                    or not isinstance(a_raw, (int, float, np.integer, np.floating))
                    or not isinstance(b_raw, (int, float, np.integer, np.floating))
                ):
                    return {
                        "passed": False,
                        "artifact_kind": orig.artifact_kind,
                        "max_abs_artifact_drift": None,
                        "error": f"Gate op #{op_i} contains non-numeric parameter.",
                    }
                a_p, b_p = float(a_raw), float(b_raw)
                if not (math.isfinite(a_p) and math.isfinite(b_p)):
                    return {
                        "passed": False,
                        "artifact_kind": orig.artifact_kind,
                        "max_abs_artifact_drift": None,
                        "error": f"Gate op #{op_i} contains non-finite parameter.",
                    }
                p_diff = abs(b_p - a_p)
                max_drift = float("inf") if not math.isfinite(p_diff) else max(max_drift, p_diff)

    passed = bool(math.isfinite(max_drift) and max_drift <= tol_val)
    drift_out = float(max_drift) if math.isfinite(max_drift) else None
    err_out: str | None
    if passed:
        err_out = None
    elif not math.isfinite(max_drift):
        err_out = f"Non-finite pre-measurement artifact drift (> {tol_val:.1e})"
    else:
        err_out = f"Pre-measurement artifact drift {max_drift:.3e} > {tol_val:.1e}"
    return {
        "passed": passed,
        "artifact_kind": orig.artifact_kind,
        "max_abs_artifact_drift": drift_out,
        "error": err_out,
    }


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return 1.0
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    a_min, a_max = float(np.min(a_arr)), float(np.max(a_arr))
    b_min, b_max = float(np.min(b_arr)), float(np.max(b_arr))
    a_mag = max(abs(a_min), abs(a_max))
    b_mag = max(abs(b_min), abs(b_max))
    scale = max(a_mag, b_mag)
    if scale > 0.0 and not (1e-100 <= scale <= 1e100):
        a_cmp = a_arr / scale
        b_cmp = b_arr / scale
        atol = 1e-12
    else:
        a_cmp = a_arr
        b_cmp = b_arr
        atol = 1e-12 * scale if scale > 0.0 else 1e-12
    with np.errstate(over="ignore", invalid="ignore"):
        if np.allclose(a_cmp, b_cmp, atol=atol, rtol=0.0):
            return 1.0
    if _is_constant_array(a_arr, rel_tol=1e-12) or _is_constant_array(b_arr, rel_tol=1e-12):
        return 0.0
    val = float(spearmanr(a_arr, b_arr).statistic)
    return 0.0 if not math.isfinite(val) else val


def verify_stage2_hardware_invariance(
    orig_repeats: Sequence[np.ndarray],
    xform_runs: Sequence[np.ndarray],
    *,
    shots: int,
    block_ids: np.ndarray | None = None,
    orig_cmats: Sequence[np.ndarray] | None = None,
    xform_cmats: Sequence[np.ndarray] | None = None,
    d0: float = 4.0,
    alpha_f: float = 0.002,
    alpha_t: float = 0.002,
    max_nsr: float = 0.25,
    max_rank_drop: float = 0.05,
    max_rel_frob_rep: float = 0.15,
) -> dict[str, Any]:
    """Scale-general, block-deduplicated Stage-2 stochastic quantum invariance gate.

    Combines Satterthwaite global RMS F-ratio, Smyth (2004) Empirical-Bayes moderated
    max-t outlier gate, noise-to-signal ceiling (``NSR_rep <= 0.25``), Spearman rank
    stability, intra-block exactness (``<= 1e-6``), and off-diagonal Frobenius/Mantel
    repeatability for optional ``connectivity_matrix`` outputs.
    """
    # Validate Stage-2 scalar hyperparameters upfront (strict finite real non-bool).
    d0_val = _validate_finite_float(d0, "d0", min_value=0.0, strict_low=True)
    alpha_f_val = _validate_finite_float(
        alpha_f, "alpha_f", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True
    )
    alpha_t_val = _validate_finite_float(
        alpha_t, "alpha_t", min_value=0.0, max_value=1.0, strict_low=True, strict_high=True
    )
    max_nsr_val = _validate_finite_float(max_nsr, "max_nsr", min_value=0.0, strict_low=True)
    max_rank_drop_val = _validate_finite_float(max_rank_drop, "max_rank_drop", min_value=0.0, max_value=2.0)
    max_rel_frob_rep_val = _validate_finite_float(max_rel_frob_rep, "max_rel_frob_rep", min_value=0.0, strict_low=True)

    n_rep = len(orig_repeats)
    n_xf = len(xform_runs)
    if n_rep < 3 or n_xf < 1:
        return {
            "passed": False,
            "reason": "insufficient_repeats",
            "error": f"Stage 2 requires R>=3 same-frame repeats and Q>=1 transformed runs (got R={n_rep}, Q={n_xf}).",
        }
    if isinstance(shots, (bool, np.bool_)) or not isinstance(shots, (int, np.integer)) or int(shots) < 1000:
        return {
            "passed": False,
            "reason": "insufficient_shots",
            "error": f"Stage 2 requires integer shots >= 1000 (got {shots!r}).",
        }
    shots_int = int(shots)

    # Strictly reject complex or bool score arrays before numeric coercion.
    raw_orig_arrs = [
        _as_real_float_array(v, f"orig_repeats[{i}]", reject_bool=True) for i, v in enumerate(orig_repeats)
    ]
    raw_xf_arrs = [_as_real_float_array(v, f"xform_runs[{i}]", reject_bool=True) for i, v in enumerate(xform_runs)]

    if (
        raw_orig_arrs[0].ndim != 1
        or raw_orig_arrs[0].shape[0] < 1
        or any(v.ndim != 1 or v.shape != raw_orig_arrs[0].shape for v in raw_orig_arrs)
        or any(v.ndim != 1 or v.shape != raw_orig_arrs[0].shape for v in raw_xf_arrs)
    ):
        return {
            "passed": False,
            "reason": "shape_mismatch",
            "error": "Stage-2 score vectors must be non-empty 1D arrays of uniform length across repeats and transforms.",
        }
    n_res = int(raw_orig_arrs[0].shape[0])

    if not (all(np.all(np.isfinite(v)) for v in raw_orig_arrs) and all(np.all(np.isfinite(v)) for v in raw_xf_arrs)):
        return {"passed": False, "reason": "nonfinite_scores", "error": "Non-finite score values in Stage 2."}

    intra_block_max_err = 0.0
    intra_block_max_rel_err = 0.0
    if block_ids is not None:
        if isinstance(block_ids, np.ndarray):
            raw_b = block_ids
            if raw_b.ndim != 1 or raw_b.shape[0] != n_res:
                return {
                    "passed": False,
                    "reason": "shape_mismatch",
                    "error": f"Stage-2 block_ids shape {raw_b.shape} != expected ({n_res},).",
                }
            if raw_b.dtype == object:
                elem_list = raw_b.tolist()
                if not all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in elem_list):
                    return {
                        "passed": False,
                        "reason": "invalid_block_ids",
                        "error": "Stage-2 block_ids must contain strict non-bool integers.",
                    }
                try:
                    b_arr = np.asarray([int(x) for x in elem_list], dtype=np.int64)
                except OverflowError as exc:
                    return {
                        "passed": False,
                        "reason": "invalid_block_ids",
                        "error": f"Invalid Stage-2 block_ids: {exc}",
                    }
            elif not np.issubdtype(raw_b.dtype, np.integer):
                return {
                    "passed": False,
                    "reason": "invalid_block_ids",
                    "error": (
                        f"Stage-2 block_ids must have integer dtype (not float/bool/NaN), got dtype={raw_b.dtype}."
                    ),
                }
            else:
                if raw_b.dtype == np.uint64 and bool(np.any(raw_b > np.iinfo(np.int64).max)):
                    return {
                        "passed": False,
                        "reason": "invalid_block_ids",
                        "error": "Stage-2 block_ids uint64 values exceed int64 range.",
                    }
                b_arr = raw_b.astype(np.int64)
        else:
            if not isinstance(block_ids, Sequence) or isinstance(block_ids, (str, bytes)):
                return {
                    "passed": False,
                    "reason": "invalid_block_ids",
                    "error": f"Stage-2 block_ids must be a 1D integer sequence, got {type(block_ids).__name__}.",
                }
            raw_seq = list(block_ids)
            if any(isinstance(x, (list, tuple, np.ndarray)) for x in raw_seq):
                return {
                    "passed": False,
                    "reason": "shape_mismatch",
                    "error": "Stage-2 block_ids must be 1D.",
                }
            if len(raw_seq) != n_res:
                return {
                    "passed": False,
                    "reason": "shape_mismatch",
                    "error": f"Stage-2 block_ids shape ({len(raw_seq)},) != expected ({n_res},).",
                }
            if not all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in raw_seq):
                return {
                    "passed": False,
                    "reason": "invalid_block_ids",
                    "error": "Stage-2 block_ids must contain strict non-bool integers.",
                }
            try:
                b_arr = np.asarray([int(x) for x in raw_seq], dtype=np.int64)
            except OverflowError as exc:
                return {
                    "passed": False,
                    "reason": "invalid_block_ids",
                    "error": f"Invalid Stage-2 block_ids: {exc}",
                }
        uniq_blocks = np.unique(b_arr)
        m_units = int(uniq_blocks.size)
        orig_u = np.empty((n_rep, m_units), dtype=np.float64)
        xf_u = np.empty((n_xf, m_units), dtype=np.float64)
        raw_scale = max((float(np.max(np.abs(a))) if a.size > 0 else 0.0) for a in (*raw_orig_arrs, *raw_xf_arrs))
        if not math.isfinite(raw_scale):
            return {
                "passed": False,
                "reason": "nonfinite_scores",
                "error": "Non-finite score scale in Stage 2.",
            }
        raw_disp = max(float(np.ptp(a / raw_scale)) for a in (*raw_orig_arrs, *raw_xf_arrs)) if raw_scale > 0.0 else 0.0
        if not math.isfinite(raw_disp):
            return {
                "passed": False,
                "reason": "nonfinite_scores",
                "error": "Non-finite score dispersion in Stage 2.",
            }

        def _scaled_mean(vals: np.ndarray) -> float:
            v_scale = float(np.max(np.abs(vals))) if vals.size > 0 else 0.0
            if not math.isfinite(v_scale):
                return float("inf")
            if v_scale == 0.0:
                return 0.0
            if 1e-100 <= v_scale <= 1e100:
                return float(np.mean(vals))
            vals_s = vals / v_scale
            with np.errstate(over="ignore", invalid="ignore"):
                mean_s = float(vals_s[0]) + float(np.mean(vals_s - vals_s[0]))
                mean_v = mean_s * v_scale
            return mean_v

        for bi, b_val in enumerate(uniq_blocks):
            idx = np.flatnonzero(b_arr == b_val)
            for r_i in range(n_rep):
                vals = raw_orig_arrs[r_i][idx]
                mean_val = _scaled_mean(vals)
                if raw_scale > 0.0:
                    rel_ptp = float(np.ptp(vals / raw_scale))
                    ptp_val = (
                        float(np.ptp(vals)) if (1e-100 <= raw_scale <= 1e100) else _rescale_finite(rel_ptp, raw_scale)
                    )
                    if not math.isfinite(rel_ptp):
                        return {
                            "passed": False,
                            "reason": "nonfinite_scores",
                            "error": "Non-finite intra-block dispersion in Stage 2.",
                        }
                    intra_block_max_rel_err = max(intra_block_max_rel_err, rel_ptp)
                    intra_block_max_err = max(intra_block_max_err, ptp_val)
                orig_u[r_i, bi] = mean_val
            for q_i in range(n_xf):
                vals = raw_xf_arrs[q_i][idx]
                mean_val = _scaled_mean(vals)
                if raw_scale > 0.0:
                    rel_ptp = float(np.ptp(vals / raw_scale))
                    ptp_val = (
                        float(np.ptp(vals)) if (1e-100 <= raw_scale <= 1e100) else _rescale_finite(rel_ptp, raw_scale)
                    )
                    if not math.isfinite(rel_ptp):
                        return {
                            "passed": False,
                            "reason": "nonfinite_scores",
                            "error": "Non-finite intra-block dispersion in Stage 2.",
                        }
                    intra_block_max_rel_err = max(intra_block_max_rel_err, rel_ptp)
                    intra_block_max_err = max(intra_block_max_err, ptp_val)
                xf_u[q_i, bi] = mean_val
    else:
        raw_disp = 0.0
        orig_u = np.vstack(raw_orig_arrs)
        xf_u = np.vstack(raw_xf_arrs)
        m_units = int(orig_u.shape[1])

    if not (np.all(np.isfinite(orig_u)) and np.all(np.isfinite(xf_u))):
        return {"passed": False, "reason": "nonfinite_scores", "error": "Non-finite score values in Stage 2."}

    # Normalize intra-block tie tolerance against across-residue signal
    # dispersion (raw_disp = max ptp(a / raw_scale)) with a 16 * eps float64 rounding floor
    # (~3.55e-15) so large constant offsets (e.g. 1e10 + s, 1e11 + s) cannot mask 0.5%–5%
    # intra-block tie breaks while 1e-15 relative IEEE-754 rounding still passes cleanly.
    intra_block_tol = max(1e-6 * raw_disp, 16.0 * float(np.finfo(np.float64).eps))
    if intra_block_max_rel_err > intra_block_tol:
        return {
            "passed": False,
            "reason": "intra_block_tie_broken",
            "intra_block_max_err": float(intra_block_max_err),
            "intra_block_max_rel_err": float(intra_block_max_rel_err),
            "error": (
                f"Intra-block lifting tie broken "
                f"(max_rel_err={intra_block_max_rel_err:.3e} > tol={intra_block_tol:.3e}, "
                f"max_err={intra_block_max_err:.3e})."
            ),
        }

    # Scale-normalize scores before squaring/variance so large finite scales (e.g. 1e200)
    # never overflow to Inf/NaN and silently bypass Stage-2 variance & NSR gates.
    u_scale = max(float(np.max(np.abs(orig_u))), float(np.max(np.abs(xf_u))))
    if not math.isfinite(u_scale) or u_scale <= 0.0:
        return {
            "passed": False,
            "reason": "degenerate_constant_signal",
            "error": "Degenerate constant mean score across Stage-2 repeats.",
        }
    orig_u_s = orig_u / u_scale
    xf_u_s = xf_u / u_scale

    mean_orig_s = orig_u_s[0] + np.mean(orig_u_s - orig_u_s[0:1], axis=0)
    mean_orig = np.mean(orig_u, axis=0) if (1e-100 <= u_scale <= 1e100) else (mean_orig_s * u_scale)
    sig_std_s = float(np.std(mean_orig_s))
    if not math.isfinite(sig_std_s) or sig_std_s <= 1e-12:
        return {
            "passed": False,
            "reason": "degenerate_constant_signal",
            "error": "Degenerate constant mean score across Stage-2 repeats.",
        }

    v_j_s = np.var(orig_u_s, axis=0, ddof=1)
    sigma_pool_sq_s = float(np.mean(v_j_s))
    if not (np.all(np.isfinite(v_j_s)) and math.isfinite(sigma_pool_sq_s)):
        return {
            "passed": False,
            "reason": "nonfinite_stage2_stats",
            "error": "Non-finite Stage-2 repeat variance statistics.",
        }
    sigma_pool_s = math.sqrt(max(sigma_pool_sq_s, 0.0))
    nsr_rep = sigma_pool_s / sig_std_s
    if not math.isfinite(nsr_rep):
        return {
            "passed": False,
            "reason": "nonfinite_stage2_stats",
            "nsr_rep": None,
            "error": "Non-finite Stage-2 noise-to-signal ratio.",
        }
    if not (nsr_rep <= max_nsr_val):
        return {
            "passed": False,
            "reason": "noise_to_signal_ceiling_exceeded",
            "nsr_rep": float(nsr_rep),
            "error": f"Same-frame noise-to-signal ratio {nsr_rep:.4f} > {max_nsr_val:.2f}.",
        }

    tau0_s = max(1e-6 * sig_std_s, 2.0 * sig_std_s / float(shots_int))
    tau0_sq_s = tau0_s * tau0_s

    v_mod_s = (d0_val * sigma_pool_sq_s + float(n_rep - 1) * v_j_s) / (d0_val + float(n_rep - 1))
    v_eff_s = np.maximum(v_mod_s, v_j_s)
    df_t = d0_val + float(n_rep - 1)
    t_crit = float(t_dist.ppf(1.0 - alpha_t_val / (2.0 * float(m_units) * float(n_xf)), df=df_t))

    v_max_s = float(np.max(v_j_s)) if v_j_s.size > 0 else 0.0
    if v_max_s > 0.0 and math.isfinite(v_max_s):
        v_rel = v_j_s / v_max_s
        v_sq_sum = float(np.sum(v_rel**2))
        m_eff = float((float(np.sum(v_rel)) ** 2) / v_sq_sum) if v_sq_sum > 1e-24 else float(m_units)
    else:
        m_eff = float(m_units)
    df1_eff = max(1.0, min(float(m_units), m_eff))
    df2_eff = max(float(n_rep - 1), min(float(m_units * (n_rep - 1)), m_eff * float(n_rep - 1)))
    f_crit = float(f_dist.ppf(1.0 - alpha_f_val / float(n_xf), dfn=df1_eff, dfd=df2_eff))

    rep_rhos = [_safe_spearman(orig_u_s[a], orig_u_s[b]) for a in range(n_rep) for b in range(a + 1, n_rep)]
    min_rep_rho = min(rep_rhos) if rep_rhos else 1.0

    max_f_ratio = 0.0
    max_t_stat = 0.0
    min_xf_rho = 1.0
    max_abs_drift = 0.0
    for q_i in range(n_xf):
        diff_s = xf_u_s[q_i] - mean_orig_s
        with np.errstate(over="ignore", invalid="ignore"):
            diff_raw = (xf_u[q_i] - mean_orig) if (1e-100 <= u_scale <= 1e100) else (diff_s * u_scale)
        q_abs_drift = float(np.max(np.abs(diff_raw))) if np.all(np.isfinite(diff_raw)) else float("inf")
        max_abs_drift = max(max_abs_drift, q_abs_drift)
        mse_xf_s = float(np.mean(diff_s**2))
        denom_f_s = (1.0 + 1.0 / float(n_rep)) * max(sigma_pool_sq_s, tau0_sq_s)
        f_ratio_q = (mse_xf_s / denom_f_s) if denom_f_s > 0.0 else (0.0 if mse_xf_s == 0.0 else float("inf"))
        max_f_ratio = max(max_f_ratio, f_ratio_q)

        se_j_s = np.sqrt((1.0 + 1.0 / float(n_rep)) * np.maximum(v_eff_s, tau0_sq_s))
        t_stat_q = float(np.max(np.abs(diff_s) / se_j_s)) if np.all(se_j_s > 0.0) else float("inf")
        max_t_stat = max(max_t_stat, t_stat_q)
        min_xf_rho = min(min_xf_rho, _safe_spearman(xf_u_s[q_i], mean_orig_s))

    score_stats_finite = all(
        math.isfinite(x)
        for x in (
            nsr_rep,
            max_f_ratio,
            f_crit,
            max_t_stat,
            t_crit,
            min_xf_rho,
            min_rep_rho,
            max_abs_drift,
        )
    )
    score_passed = bool(
        score_stats_finite
        and (max_f_ratio <= f_crit)
        and (max_t_stat <= t_crit)
        and (min_xf_rho >= min_rep_rho - max_rank_drop_val)
    )

    cmat_result: dict[str, Any] | None = None
    cmat_passed = True
    if (orig_cmats is not None) != (xform_cmats is not None):
        cmat_passed = False
        cmat_result = {"passed": False, "error": "connectivity_matrix presence mismatch in Stage 2."}
    elif orig_cmats is not None and xform_cmats is not None:
        if len(orig_cmats) != n_rep or len(xform_cmats) != n_xf:
            cmat_passed = False
            cmat_result = {"passed": False, "error": "connectivity_matrix count mismatch in Stage 2."}
        else:
            o_mats = [_as_real_float_array(m, f"orig_cmats[{i}]", reject_bool=True) for i, m in enumerate(orig_cmats)]
            x_mats = [_as_real_float_array(m, f"xform_cmats[{i}]", reject_bool=True) for i, m in enumerate(xform_cmats)]
            first_shape = o_mats[0].shape
            if (
                first_shape != (n_res, n_res)
                or any(m.shape != first_shape for m in o_mats)
                or any(m.shape != first_shape for m in x_mats)
            ):
                cmat_passed = False
                cmat_result = {
                    "passed": False,
                    "reason": "cmat_shape_mismatch",
                    "max_abs_cmat_drift": None,
                    "error": (
                        f"connectivity_matrix shape mismatch in Stage 2 "
                        f"(expected ({n_res}, {n_res}), got {first_shape})."
                    ),
                }
            elif not (
                all(bool(np.all(np.isfinite(m))) for m in o_mats) and all(bool(np.all(np.isfinite(m))) for m in x_mats)
            ):
                cmat_passed = False
                cmat_result = {
                    "passed": False,
                    "reason": "nonfinite_cmat",
                    "max_abs_cmat_drift": None,
                    "error": "Non-finite connectivity_matrix values (including diagonal) in Stage 2.",
                }
            else:
                n_dim = first_shape[0]
                off = ~np.eye(n_dim, dtype=bool)
                c_scale_full = max(float(np.max(np.abs(m))) for m in (*o_mats, *x_mats)) if n_dim > 0 else 0.0
                if not math.isfinite(c_scale_full):
                    max_cmat_abs = float("inf")
                elif c_scale_full == 0.0:
                    max_cmat_abs = 0.0
                elif 1e-100 <= c_scale_full <= 1e100:
                    with np.errstate(over="ignore", invalid="ignore"):
                        c_mean = np.mean(o_mats, axis=0)
                        c_abs_diffs = [
                            float(np.max(np.abs(cm - c_mean))) if np.all(np.isfinite(cm - c_mean)) else float("inf")
                            for cm in x_mats
                        ]
                    max_cmat_abs = max(c_abs_diffs) if c_abs_diffs else 0.0
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        o_full_s = [m / c_scale_full for m in o_mats]
                        c_mean_full_s = o_full_s[0] + np.mean([m - o_full_s[0] for m in o_full_s], axis=0)
                        c_abs_diffs = []
                        for cm in x_mats:
                            diff_cm = (cm / c_scale_full - c_mean_full_s) * c_scale_full
                            c_abs_diffs.append(
                                float(np.max(np.abs(diff_cm))) if np.all(np.isfinite(diff_cm)) else float("inf")
                            )
                    max_cmat_abs = max(c_abs_diffs) if c_abs_diffs else 0.0

                c_scale_off = max(float(np.max(np.abs(m[off]))) for m in (*o_mats, *x_mats)) if np.any(off) else 0.0
                o_off_s: list[np.ndarray] = []
                x_off_s: list[np.ndarray] = []
                c_mean_off_s = np.empty(0, dtype=np.float64)
                offdiag_mean_rms_s = 0.0
                if c_scale_off > 0.0 and math.isfinite(c_scale_off):
                    o_off_s = [m[off] / c_scale_off for m in o_mats]
                    x_off_s = [m[off] / c_scale_off for m in x_mats]
                    c_mean_off_s = np.mean(o_off_s, axis=0)
                    offdiag_mean_rms_s = math.sqrt(float(np.mean(c_mean_off_s**2))) if c_mean_off_s.size > 0 else 0.0

                # Scale-safe diagonal repeatability + zero-mean canceling-noise + drift gate.
                diag_o = np.vstack([np.diag(m) for m in o_mats])
                diag_x = np.vstack([np.diag(m) for m in x_mats])
                diag_scale_all = (
                    max(float(np.max(np.abs(diag_o))), float(np.max(np.abs(diag_x)))) if diag_o.size > 0 else 0.0
                )
                diag_reason: str | None = None
                diag_err: str | None = None
                if not math.isfinite(diag_scale_all):
                    rep_diag_rms_r = float("inf")
                    xf_diag_max = float("inf")
                    diag_thresh_r = float("inf")
                    diag_thresh = float("inf")
                    diag_passed = False
                    diag_reason = "nonfinite_cmat"
                    diag_err = "Non-finite Stage-2 connectivity_matrix diagonal scale."
                elif diag_scale_all == 0.0:
                    rep_diag_rms_r = 0.0
                    xf_diag_max = 0.0
                    diag_thresh_r = 1e-6
                    diag_thresh = 1e-6
                    diag_passed = True
                else:
                    diag_o_s = diag_o / diag_scale_all
                    diag_x_s = diag_x / diag_scale_all
                    diag_mean_s = np.mean(diag_o_s, axis=0)
                    diag_dev_o_s = diag_o_s - diag_mean_s[None, :]
                    diag_dev_x_s = diag_x_s - diag_mean_s[None, :]
                    if not (np.all(np.isfinite(diag_dev_o_s)) and np.all(np.isfinite(diag_dev_x_s))):
                        rep_diag_rms_r = float("inf")
                        xf_diag_max = float("inf")
                        diag_thresh_r = float("inf")
                        diag_thresh = float("inf")
                        diag_passed = False
                        diag_reason = "nonfinite_cmat"
                        diag_err = "Non-finite Stage-2 connectivity_matrix diagonal dispersion."
                    else:
                        rep_diag_rms_s = math.sqrt(
                            float(np.mean(diag_dev_o_s**2)) * (float(n_rep) / float(max(1, n_rep - 1)))
                        )
                        xf_diag_max_s = float(np.max(np.abs(diag_dev_x_s))) if diag_dev_x_s.size > 0 else 0.0
                        xf_diag_max = _rescale_finite(xf_diag_max_s, diag_scale_all)
                        diag_mean_rms_s = math.sqrt(float(np.mean(diag_mean_s**2))) if diag_mean_s.size > 0 else 0.0
                        diag_mean_norm_s = float(np.linalg.norm(diag_mean_s))
                        ref_scale = max(
                            diag_scale_all,
                            c_scale_off if math.isfinite(c_scale_off) else 0.0,
                        )
                        diag_ratio = (diag_scale_all / ref_scale) if ref_scale > 0.0 else 1.0
                        rep_diag_rms_r = rep_diag_rms_s * diag_ratio
                        xf_diag_max_r = xf_diag_max_s * diag_ratio
                        if diag_mean_norm_s <= 1e-12:
                            # Diagonal mean vanished (possible canceling repeat noise!).
                            # Normalize against max(diag_scale_all, c_scale_off) so floating-point
                            # zero-diagonal noise (e.g. 1e-15 vs c_scale_off=1.0) passes while
                            # small-scale diagonal SE(3) violations or canceling noise fail closed.
                            diag_thresh_r = 1e-6
                            diag_thresh = _rescale_finite(diag_thresh_r, ref_scale) if ref_scale > 0.0 else 1e-6
                            diag_rep_ok = bool(math.isfinite(rep_diag_rms_r) and rep_diag_rms_r <= 1e-12)
                            diag_xf_ok = bool(math.isfinite(xf_diag_max_r) and xf_diag_max_r <= 1e-6)
                            diag_passed = bool(diag_rep_ok and diag_xf_ok)
                            if not diag_rep_ok:
                                diag_reason = "cmat_diag_zero_mean_repeat_noise"
                                diag_err = (
                                    "Stage-2 connectivity_matrix diagonal mean vanished despite "
                                    f"non-zero repeat noise (rep_diag_rms_rel={rep_diag_rms_r:.3e} > 1e-12)."
                                )
                            elif not diag_xf_ok:
                                diag_reason = "cmat_diag_drift"
                                diag_err = (
                                    "Stage-2 connectivity_matrix diagonal drift exceeded tolerance "
                                    f"(xf_diag_max_rel={xf_diag_max_r:.3e} > 1e-6)."
                                )
                        else:
                            diag_mean_rms_r = diag_mean_rms_s * diag_ratio
                            offdiag_mean_rms_r = (
                                offdiag_mean_rms_s * (c_scale_off / ref_scale)
                                if c_scale_off > 0.0 and math.isfinite(c_scale_off)
                                else 0.0
                            )
                            diag_scale_r = max(diag_mean_rms_r, offdiag_mean_rms_r)
                            diag_thresh_r = max(1e-6, 6.0 * rep_diag_rms_r)
                            diag_thresh = (
                                _rescale_finite(diag_thresh_r, ref_scale)
                                if math.isfinite(diag_thresh_r)
                                else float("inf")
                            )
                            diag_rep_ok = bool(
                                diag_scale_r > 0.0
                                and math.isfinite(rep_diag_rms_r)
                                and rep_diag_rms_r <= max_rel_frob_rep_val * diag_scale_r
                            )
                            diag_xf_ok = bool(
                                math.isfinite(rep_diag_rms_r)
                                and math.isfinite(diag_thresh_r)
                                and math.isfinite(xf_diag_max_r)
                                and xf_diag_max_r <= diag_thresh_r
                            )
                            diag_passed = bool(diag_rep_ok and diag_xf_ok)
                            if not diag_rep_ok:
                                diag_rel_ratio = rep_diag_rms_r / diag_scale_r if diag_scale_r > 0.0 else float("inf")
                                diag_reason = "cmat_diag_repeatability_exceeded"
                                diag_err = (
                                    "Stage-2 connectivity_matrix diagonal repeat noise exceeded ceiling "
                                    f"(rep_diag_rms/diag_scale={diag_rel_ratio:.4f} > {max_rel_frob_rep:.2f})."
                                )
                            elif not diag_xf_ok:
                                diag_reason = "cmat_diag_drift"
                                diag_err = (
                                    "Stage-2 connectivity_matrix diagonal invariance failed "
                                    f"(xf_diag_max={xf_diag_max:.3e} > diag_thresh={diag_thresh:.3e})."
                                )

                if not math.isfinite(c_scale_off):
                    cmat_passed = False
                    cmat_result = {
                        "passed": False,
                        "reason": "nonfinite_cmat",
                        "max_abs_cmat_drift": None,
                        "error": "Non-finite Stage-2 connectivity_matrix scale.",
                    }
                elif c_scale_off == 0.0:
                    cmat_passed = bool(math.isfinite(max_cmat_abs) and diag_passed)
                    cmat_result = {
                        "passed": cmat_passed,
                        "rep_rms_rel_frob": 0.0 if cmat_passed else None,
                        "max_xf_rel_frob": 0.0 if cmat_passed else None,
                        "max_abs_cmat_drift": (round(max_cmat_abs, 6) if math.isfinite(max_cmat_abs) else None),
                        "error": (
                            None
                            if cmat_passed
                            else (diag_err or "Stage-2 connectivity_matrix diagonal invariance failed.")
                        ),
                    }
                    if not cmat_passed and diag_reason is not None:
                        cmat_result["reason"] = diag_reason
                else:
                    norm_mean_s = float(np.linalg.norm(c_mean_off_s))
                    n_off = max(1, int(n_dim * (n_dim - 1)))
                    inv_sqrt_n_off = 1.0 / math.sqrt(float(n_off))
                    rep_pair_sq_s = [
                        (float(np.linalg.norm(o_off_s[a] - o_off_s[b])) * inv_sqrt_n_off) ** 2
                        for a in range(n_rep)
                        for b in range(a + 1, n_rep)
                    ]
                    rep_rms_abs_s = math.sqrt(float(np.mean(rep_pair_sq_s)) / 2.0) if rep_pair_sq_s else 0.0
                    # Unified 1e-15 diag/offdiag boundary matching metrics.validate_connectivity_matrix
                    # Unified 1e-15 diag/offdiag boundary: only true float64 machine-rounding off-diagonals (<= 1e-15 * diag)
                    # are exempt from full off-diagonal repeatability/SE(3) enforcement.
                    near_zero_off_vs_diag = bool(
                        diag_scale_all > 0.0 and math.isfinite(diag_scale_all) and c_scale_off <= 1e-15 * diag_scale_all
                    )

                    if norm_mean_s <= 1e-12 or near_zero_off_vs_diag:
                        # Off-diagonal mean vanished (possible canceling repeat noise!) OR
                        # off-diagonal entries are float64 machine-rounding noise relative to diagonal.
                        # Scale down by diag_scale_all ONLY when near_zero_off_vs_diag is True;
                        # real off-diagonal signal (> 1e-15 * diag) whose repeat mean vanished
                        # MUST be judged strictly at its own scale (off_ratio = 1.0).
                        if near_zero_off_vs_diag:
                            off_ref = max(
                                c_scale_off,
                                diag_scale_all if math.isfinite(diag_scale_all) else 0.0,
                            )
                            off_ratio = (c_scale_off / off_ref) if off_ref > 0.0 else 0.0
                        else:
                            off_ratio = 1.0
                        rep_rms_rel = rep_rms_abs_s * off_ratio
                        xf_off_max_r = (
                            max(float(np.max(np.abs(x - c_mean_off_s))) for x in x_off_s) if x_off_s else 0.0
                        ) * off_ratio
                        rep_noise_ok = bool(math.isfinite(rep_rms_rel) and rep_rms_rel <= 1e-12)
                        xf_off_ok = bool(math.isfinite(xf_off_max_r) and xf_off_max_r <= 1e-6)
                        cmat_passed = bool(rep_noise_ok and xf_off_ok and math.isfinite(max_cmat_abs) and diag_passed)
                        cmat_err: str | None = None
                        cmat_reason: str | None = None
                        if not rep_noise_ok:
                            cmat_reason = "cmat_zero_mean_repeat_noise"
                            cmat_err = (
                                "Stage-2 connectivity_matrix off-diagonal mean vanished despite "
                                f"non-zero repeat noise (rep_rms_rel={rep_rms_rel:.3e} > 1e-12)."
                            )
                        elif not xf_off_ok:
                            cmat_reason = "cmat_invariance_failed"
                            cmat_err = (
                                "Stage-2 connectivity_matrix off-diagonal drift exceeded tolerance "
                                f"(xf_off_max_rel={xf_off_max_r:.3e} > 1e-6)."
                            )
                        elif not diag_passed:
                            cmat_reason = diag_reason or "cmat_diag_drift"
                            cmat_err = diag_err or "Stage-2 connectivity_matrix diagonal invariance failed."
                        elif not math.isfinite(max_cmat_abs):
                            cmat_reason = "nonfinite_cmat"
                            cmat_err = "Non-finite Stage-2 connectivity_matrix drift."
                        cmat_result = {
                            "passed": cmat_passed,
                            "rep_rms_rel_frob": 0.0 if rep_noise_ok else None,
                            "max_xf_rel_frob": 0.0 if cmat_passed else None,
                            "max_abs_cmat_drift": (round(max_cmat_abs, 6) if math.isfinite(max_cmat_abs) else None),
                        }
                        if cmat_reason is not None:
                            cmat_result["reason"] = cmat_reason
                        if cmat_err is not None:
                            cmat_result["error"] = cmat_err
                    else:
                        rep_frobs: list[float] = []
                        rep_c_rhos: list[float] = []
                        for a in range(n_rep):
                            for b in range(a + 1, n_rep):
                                rep_frobs.append(float(np.linalg.norm(o_off_s[a] - o_off_s[b]) / norm_mean_s))
                                rep_c_rhos.append(_safe_spearman(o_off_s[a], o_off_s[b]))
                        rep_rms_single = math.sqrt(float(np.mean([x * x for x in rep_frobs])) / 2.0)
                        min_c_rep_rho = min(rep_c_rhos) if rep_c_rhos else 1.0
                        frob_thresh = max(1e-6, 2.2 * math.sqrt(1.0 + 1.0 / float(n_rep)) * rep_rms_single)
                        xf_frobs = [float(np.linalg.norm(xm - c_mean_off_s) / norm_mean_s) for xm in x_off_s]
                        xf_c_rhos = [_safe_spearman(xm, c_mean_off_s) for xm in x_off_s]
                        all_cmat_finite = (
                            math.isfinite(rep_rms_single)
                            and math.isfinite(frob_thresh)
                            and math.isfinite(max_cmat_abs)
                            and math.isfinite(rep_diag_rms_r)
                            and math.isfinite(diag_thresh_r)
                            and all(math.isfinite(v) for v in xf_frobs)
                            and all(math.isfinite(v) for v in xf_c_rhos)
                        )
                        if not all_cmat_finite:
                            cmat_passed = False
                            cmat_result = {
                                "passed": False,
                                "reason": "nonfinite_cmat",
                                "max_abs_cmat_drift": None,
                                "error": "Non-finite Stage-2 connectivity_matrix summary metrics.",
                            }
                        else:
                            max_xf_frob = max(xf_frobs)
                            min_xf_c_rho = min(xf_c_rhos)
                            cmat_passed = bool(
                                (rep_rms_single <= max_rel_frob_rep_val)
                                and (max_xf_frob <= frob_thresh)
                                and (min_xf_c_rho >= min_c_rep_rho - max_rank_drop_val)
                                and diag_passed
                            )
                            cmat_result = {
                                "passed": cmat_passed,
                                "rep_rms_rel_frob": round(rep_rms_single, 6),
                                "frob_thresh": round(frob_thresh, 6),
                                "max_xf_rel_frob": round(max_xf_frob, 6),
                                "min_rep_rho": round(min_c_rep_rho, 4),
                                "min_xf_rho": round(min_xf_c_rho, 4),
                                "max_abs_cmat_drift": round(max_cmat_abs, 6),
                            }
                            if not diag_passed:
                                if diag_reason is not None:
                                    cmat_result["reason"] = diag_reason
                                cmat_result["error"] = (
                                    diag_err
                                    or "Stage-2 connectivity_matrix diagonal invariance failed "
                                    f"(xf_diag_max={xf_diag_max:.3e} > diag_thresh={diag_thresh:.3e})."
                                )

    passed = bool(score_passed and cmat_passed)
    err: str | None = None
    if not score_stats_finite:
        err = "Non-finite Stage-2 score equivalence statistics."
    elif not score_passed:
        err = (
            f"Stage-2 score equivalence failed (F={max_f_ratio:.3f}/{f_crit:.3f}, "
            f"T={max_t_stat:.3f}/{t_crit:.3f}, rho={min_xf_rho:.4f}/{min_rep_rho:.4f})."
        )
    elif not cmat_passed:
        err = (
            str(cmat_result["error"])
            if isinstance(cmat_result, dict) and cmat_result.get("error")
            else "Stage-2 connectivity_matrix equivalence failed."
        )

    def _safe_round(val: float, ndigits: int) -> float | None:
        return round(val, ndigits) if math.isfinite(val) else None

    return {
        "passed": passed,
        "M_units": m_units,
        "R_repeats": n_rep,
        "Q_transforms": n_xf,
        "shots": shots_int,
        "intra_block_max_err": float(intra_block_max_err) if math.isfinite(intra_block_max_err) else None,
        "nsr_rep": _safe_round(nsr_rep, 5),
        "max_f_ratio": _safe_round(max_f_ratio, 4),
        "f_crit": _safe_round(f_crit, 4),
        "max_t_stat": _safe_round(max_t_stat, 4),
        "t_crit": _safe_round(t_crit, 4),
        "min_xf_rho": _safe_round(min_xf_rho, 4),
        "min_rep_rho": _safe_round(min_rep_rho, 4),
        "max_abs_score_drift": float(max_abs_drift) if math.isfinite(max_abs_drift) else None,
        "cmat_stage2": cmat_result,
        "error": err,
    }


def run_se3_permutation_invariance_check(
    solver: AllostericSolver,
    structure: CleanedStructure,
    graph: GraphBundle,
    entry: BenchmarkEntry,
    orig_scores: np.ndarray,
    *,
    orig_cmat: Any = _CMAT_UNSET,
    orig_block_assignments: np.ndarray | None = None,
    seed: int,
    n_rotations: int = 2,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Verify SE(3) + permutation invariance on BOTH scores and ``connectivity_matrix``.

    - ``strict_deterministic`` (default): requires ``max_abs_score_drift <= 1e-6`` AND
      simultaneous row/column matrix drift ``max|P^T C_xf P - C_orig| <= 1e-6``.
    - ``hardware_two_stage`` (stochastic quantum hardware/simulators only):
      Stage 1 checks deterministic ``PreMeasurementArtifact`` invariance to ``<= 1e-6``;
      Stage 2 runs R=3 same-frame repeats vs Q transformed frames through
      ``verify_stage2_hardware_invariance``.
    """
    meta = SolverMetadata.model_validate(solver.metadata)
    effective_ortho = list(entry.orthosteric_residues) if meta.uses_orthosteric_seed else []
    n_rot = max(1, int(n_rotations))

    # Resolve orig_cmat if omitted by a legacy direct caller
    resolved_orig_cmat: np.ndarray | None = None if orig_cmat is _CMAT_UNSET else orig_cmat
    cmat_presence_strict = orig_cmat is not _CMAT_UNSET

    if meta.invariance_mode == "hardware_two_stage":
        shots = _extract_shots_from_provenance(meta.hardware_provenance)
        if meta.quantum_execution_mode not in STOCHASTIC_QUANTUM_MODES or shots < 1000:
            return {
                "target_id": entry.target_id,
                "n_chains": len(structure.chains),
                "n_rotations": n_rot,
                "invariance_mode": "hardware_two_stage",
                "max_abs_score_drift": None,
                "max_abs_cmat_drift": None,
                "cmat_checked": False,
                "passed": False,
                "error": ("hardware_two_stage requires stochastic quantum_execution_mode and shots >= 1000."),
            }
        if not isinstance(solver, QuantumPreMeasurementAuditable):
            return {
                "target_id": entry.target_id,
                "n_chains": len(structure.chains),
                "n_rotations": n_rot,
                "invariance_mode": "hardware_two_stage",
                "max_abs_score_drift": None,
                "max_abs_cmat_drift": None,
                "cmat_checked": False,
                "passed": False,
                "error": (
                    "invariance_mode='hardware_two_stage' requires solver to implement "
                    "QuantumPreMeasurementAuditable.build_premeasurement_artifact(...)."
                ),
            }

        try:
            orig_art = solver.build_premeasurement_artifact(structure, graph, list(effective_ortho), seed=seed)
            stage1_checks: list[dict[str, Any]] = []
            orig_repeats: list[np.ndarray] = [np.asarray(orig_scores, dtype=np.float64)]
            block_ids = orig_block_assignments

            # If a direct caller omitted orig_cmat (_CMAT_UNSET), fetch baseline cmat once
            # so Stage-2 orig_cmats always matches len(orig_repeats) == 3 and never skips cmat checks.
            if not cmat_presence_strict:
                base_out_ref = run_solver_with_watchdog(
                    solver,
                    structure,
                    graph,
                    list(effective_ortho),
                    seed=seed,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                )
                base_val = SolverOutput.model_validate(base_out_ref)
                _, resolved_orig_cmat = align_solver_output(structure, base_val)
                if block_ids is None:
                    block_ids = align_block_assignments(structure, base_val)
                cmat_presence_strict = True

            orig_cmats: list[np.ndarray] | None = (
                [np.asarray(resolved_orig_cmat, dtype=np.float64)] if resolved_orig_cmat is not None else None
            )

            # Collect 2 additional same-frame repeats (R = 3 total) with independent hardware seeds
            for rep_i in range(2):
                rep_out = run_solver_with_watchdog(
                    solver,
                    structure,
                    graph,
                    list(effective_ortho),
                    seed=seed + 10001 + rep_i,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                )
                rep_val = SolverOutput.model_validate(rep_out)
                rep_sc, rep_cm = align_solver_output(structure, rep_val)
                if block_ids is None:
                    block_ids = align_block_assignments(structure, rep_val)
                orig_repeats.append(rep_sc)
                if rep_cm is not None:
                    if orig_cmats is None:
                        if cmat_presence_strict:
                            return {
                                "target_id": entry.target_id,
                                "n_chains": len(structure.chains),
                                "n_rotations": n_rot,
                                "invariance_mode": "hardware_two_stage",
                                "max_abs_score_drift": None,
                                "max_abs_cmat_drift": None,
                                "cmat_checked": True,
                                "passed": False,
                                "error": "Inconsistent connectivity_matrix presence across Stage-2 repeats.",
                            }
                        orig_cmats = [rep_cm]
                    else:
                        orig_cmats.append(rep_cm)
                elif orig_cmats is not None:
                    return {
                        "target_id": entry.target_id,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": True,
                        "passed": False,
                        "error": "Inconsistent connectivity_matrix presence across Stage-2 repeats.",
                    }

            xform_runs: list[np.ndarray] = []
            xform_cmats: list[np.ndarray] | None = [] if orig_cmats is not None else None
            for rot_idx in range(n_rot):
                new_struct, new_graph, _, inv_perm = make_se3_permuted_bundle(
                    structure, graph, seed=seed, rot_idx=rot_idx
                )
                xf_art = solver.build_premeasurement_artifact(new_struct, new_graph, list(effective_ortho), seed=seed)
                stage1_checks.append(verify_premeasurement_artifact_invariance(orig_art, xf_art))

                xf_out = run_solver_with_watchdog(
                    solver,
                    new_struct,
                    new_graph,
                    list(effective_ortho),
                    seed=seed + 20001 + rot_idx,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                )
                xf_val = SolverOutput.model_validate(xf_out)
                xf_sc, xf_cm = align_solver_output(new_struct, xf_val)
                xform_runs.append(xf_sc[inv_perm])
                if xform_cmats is not None:
                    if xf_cm is None:
                        return {
                            "target_id": entry.target_id,
                            "n_chains": len(structure.chains),
                            "n_rotations": n_rot,
                            "invariance_mode": "hardware_two_stage",
                            "max_abs_score_drift": None,
                            "max_abs_cmat_drift": None,
                            "cmat_checked": True,
                            "passed": False,
                            "error": "connectivity_matrix missing on transformed Stage-2 frame.",
                        }
                    xform_cmats.append(xf_cm[np.ix_(inv_perm, inv_perm)])
                elif xf_cm is not None:
                    return {
                        "target_id": entry.target_id,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": True,
                        "passed": False,
                        "error": "connectivity_matrix unexpectedly appeared on transformed Stage-2 frame.",
                    }

            s1_passed = all(bool(c.get("passed")) for c in stage1_checks)
            s1_drifts = [
                float(c["max_abs_artifact_drift"]) for c in stage1_checks if c.get("max_abs_artifact_drift") is not None
            ]
            s1_summary = {
                "passed": s1_passed,
                "artifact_kind": orig_art.artifact_kind,
                "max_abs_artifact_drift": max(s1_drifts) if s1_drifts else None,
                "error": next((c["error"] for c in stage1_checks if c.get("error")), None),
            }
            s2_summary = verify_stage2_hardware_invariance(
                orig_repeats,
                xform_runs,
                shots=shots,
                block_ids=block_ids,
                orig_cmats=orig_cmats,
                xform_cmats=xform_cmats,
            )
            passed = bool(s1_passed and s2_summary.get("passed"))
            cmat_s2 = s2_summary.get("cmat_stage2")
            return {
                "target_id": entry.target_id,
                "n_chains": len(structure.chains),
                "n_rotations": n_rot,
                "invariance_mode": "hardware_two_stage",
                "stage1": s1_summary,
                "stage2": s2_summary,
                "max_abs_score_drift": s2_summary.get("max_abs_score_drift"),
                "max_abs_cmat_drift": (cmat_s2.get("max_abs_cmat_drift") if isinstance(cmat_s2, dict) else None),
                "cmat_checked": bool(orig_cmats is not None and isinstance(cmat_s2, dict)),
                "passed": passed,
                "error": s1_summary.get("error") or s2_summary.get("error"),
            }
        except Exception as exc:
            return {
                "target_id": entry.target_id,
                "n_chains": len(structure.chains),
                "n_rotations": n_rot,
                "invariance_mode": "hardware_two_stage",
                "max_abs_score_drift": None,
                "max_abs_cmat_drift": None,
                "cmat_checked": False,
                "passed": False,
                "error": str(exc),
            }

    # Strict deterministic invariance (all classical, ML/DL, hybrid, and deterministic quantum solvers)
    max_drift = 0.0
    max_cmat_drift: float | None = 0.0 if resolved_orig_cmat is not None else None
    cmat_checked = resolved_orig_cmat is not None

    for rot_idx in range(n_rot):
        new_struct, new_graph, _, inv_perm = make_se3_permuted_bundle(structure, graph, seed=seed, rot_idx=rot_idx)
        try:
            out = run_solver_with_watchdog(
                solver,
                new_struct,
                new_graph,
                list(effective_ortho),
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
            )
            validated = SolverOutput.model_validate(out)
            xform_scores_in_new_order, xform_cmat_in_new_order = align_solver_output(new_struct, validated)
            xform_scores_orig_order = xform_scores_in_new_order[inv_perm]
            with np.errstate(over="ignore", invalid="ignore"):
                drift = float(np.max(np.abs(xform_scores_orig_order - orig_scores)))
            if not math.isfinite(drift):
                return {
                    "target_id": entry.target_id,
                    "n_chains": len(structure.chains),
                    "n_rotations": n_rot,
                    "invariance_mode": "strict_deterministic",
                    "max_abs_score_drift": None,
                    "max_abs_cmat_drift": None,
                    "cmat_checked": cmat_checked,
                    "passed": False,
                    "error": "Non-finite score drift",
                }
            max_drift = max(max_drift, drift)

            # Simultaneously check N x N connectivity_matrix SE(3)+permutation invariance.
            if not cmat_presence_strict and resolved_orig_cmat is None and xform_cmat_in_new_order is not None:
                # Legacy caller omitted orig_cmat; fetch baseline cmat once to close blind spot.
                base_out_ref = run_solver_with_watchdog(
                    solver,
                    structure,
                    graph,
                    list(effective_ortho),
                    seed=seed,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                )
                _, resolved_orig_cmat = align_solver_output(structure, SolverOutput.model_validate(base_out_ref))
                cmat_presence_strict = True
                if resolved_orig_cmat is not None:
                    max_cmat_drift = 0.0
                    cmat_checked = True

            if (resolved_orig_cmat is None) != (xform_cmat_in_new_order is None):
                return {
                    "target_id": entry.target_id,
                    "n_chains": len(structure.chains),
                    "n_rotations": n_rot,
                    "invariance_mode": "strict_deterministic",
                    "max_abs_score_drift": max_drift,
                    "max_abs_cmat_drift": None,
                    "cmat_checked": True,
                    "passed": False,
                    "error": "connectivity_matrix presence mismatch across SE(3)+permuted frames.",
                }
            if resolved_orig_cmat is not None and xform_cmat_in_new_order is not None:
                cmat_checked = True
                xform_cmat_orig = xform_cmat_in_new_order[np.ix_(inv_perm, inv_perm)]
                with np.errstate(over="ignore", invalid="ignore"):
                    c_drift = float(np.max(np.abs(xform_cmat_orig - resolved_orig_cmat)))
                if not math.isfinite(c_drift):
                    return {
                        "target_id": entry.target_id,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "strict_deterministic",
                        "max_abs_score_drift": max_drift,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": True,
                        "passed": False,
                        "error": "Non-finite connectivity_matrix drift",
                    }
                max_cmat_drift = max(float(max_cmat_drift or 0.0), c_drift)
        except Exception as exc:
            return {
                "target_id": entry.target_id,
                "n_chains": len(structure.chains),
                "n_rotations": n_rot,
                "invariance_mode": "strict_deterministic",
                "max_abs_score_drift": None,
                "max_abs_cmat_drift": None,
                "cmat_checked": cmat_checked,
                "passed": False,
                "error": str(exc),
            }

    score_ok = bool(math.isfinite(max_drift) and max_drift <= 1e-6)
    cmat_ok = bool((max_cmat_drift is None) or (math.isfinite(max_cmat_drift) and max_cmat_drift <= 1e-6))
    err_out: str | None = None
    if not score_ok:
        err_out = f"SE(3)+permutation score drift {max_drift:.3e} > 1e-6"
    elif not cmat_ok and max_cmat_drift is not None:
        err_out = f"SE(3)+permutation connectivity_matrix drift {max_cmat_drift:.3e} > 1e-6"

    return {
        "target_id": entry.target_id,
        "n_chains": len(structure.chains),
        "n_rotations": n_rot,
        "invariance_mode": "strict_deterministic",
        "max_abs_score_drift": max_drift,
        "max_abs_cmat_drift": max_cmat_drift,
        "cmat_checked": cmat_checked,
        "passed": bool(score_ok and cmat_ok),
        "error": err_out,
    }


__all__ = [
    "align_block_assignments",
    "align_solver_output",
    "make_se3_permuted_bundle",
    "run_se3_permutation_invariance_check",
    "verify_premeasurement_artifact_invariance",
    "verify_stage2_hardware_invariance",
]
