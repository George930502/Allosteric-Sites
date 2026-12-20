"""Tests for evalpipe.invariance: SE(3)+permutation alignment, Stage-1 artifacts, and Stage-2 hardware gates."""

from __future__ import annotations

import json
import math
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from evalpipe.contract import (
    PreMeasurementArtifact,
    SolverMetadata,
    SolverOutput,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle, load_and_clean_structure
from evalpipe.invariance import (
    _safe_spearman,
    align_block_assignments,
    align_solver_output,
    make_se3_permuted_bundle,
    run_se3_permutation_invariance_check,
    verify_premeasurement_artifact_invariance,
    verify_stage2_hardware_invariance,
)
from evalpipe.manifests import load_manifest
from evalpipe.models import BenchmarkEntry
from evalpipe.runner import evaluate_solver


def test_align_solver_output_and_make_se3_permuted_bundle_properties(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """align_solver_output verifies key bijection and aligns scores/cmat; make_se3_permuted_bundle preserves geometry."""
    struct, graph = make_synthetic_struct_and_graph(n=10, radius=14.0, cif_path="/disk/orig.cif")
    keys = [r.key for r in struct.residues]
    meta = SolverMetadata(
        solver_name="align_probe",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    # Permuted keys align scores and connectivity_matrix back to canonical structure order
    perm = [9, 2, 7, 0, 5, 1, 8, 3, 6, 4]
    canon_scores = np.arange(10, dtype=np.float64) * 0.25
    canon_cmat = np.abs(np.arange(10, dtype=np.float64)[:, None] - np.arange(10, dtype=np.float64)[None, :])
    out_perm = SolverOutput(
        target_id=struct.pdb_id,
        residue_keys=[keys[i] for i in perm],
        residue_scores=[float(canon_scores[i]) for i in perm],
        connectivity_matrix=canon_cmat[np.ix_(perm, perm)].tolist(),
        metadata=meta,
    )
    scores_al, cmat_al = align_solver_output(struct, out_perm)
    np.testing.assert_allclose(scores_al, canon_scores, atol=1e-15)
    assert cmat_al is not None
    np.testing.assert_allclose(cmat_al, canon_cmat, atol=1e-15)

    # Wrong length, duplicate keys, and missing keys raise ValueError
    out_short = SolverOutput.model_construct(
        target_id=struct.pdb_id,
        residue_keys=keys[:-1],
        residue_scores=[0.1] * 9,
        metadata=meta,
    )
    with pytest.raises(ValueError, match="expected 10"):
        align_solver_output(struct, out_short)

    out_dup = SolverOutput.model_construct(
        target_id=struct.pdb_id,
        residue_keys=[keys[0], keys[0], *keys[2:]],
        residue_scores=[0.1] * 10,
        metadata=meta,
    )
    with pytest.raises(ValueError, match="duplicate residue_key"):
        align_solver_output(struct, out_dup)

    out_missing = SolverOutput.model_construct(
        target_id=struct.pdb_id,
        residue_keys=["Z:999", *keys[1:]],
        residue_scores=[0.1] * 10,
        metadata=meta,
    )
    with pytest.raises(ValueError, match="missing 1 expected keys"):
        align_solver_output(struct, out_missing)

    # make_se3_permuted_bundle strips cif_path and preserves rigid pairwise distances & graph weights
    x_struct, x_graph, perm_b, inv_perm_b = make_se3_permuted_bundle(struct, graph, seed=42, rot_idx=0)
    assert x_struct.cif_path == "<in-memory-transformed>"
    assert [r.key for r in x_struct.residues] == [keys[int(i)] for i in perm_b]
    np.testing.assert_allclose(x_struct.ca_dmat[np.ix_(inv_perm_b, inv_perm_b)], struct.ca_dmat, atol=1e-12)
    recomputed_dmat = np.linalg.norm(x_struct.ca_coords[:, None, :] - x_struct.ca_coords[None, :, :], axis=-1)
    np.testing.assert_allclose(recomputed_dmat, x_struct.ca_dmat, atol=1e-11)
    np.testing.assert_allclose(x_graph.weight_matrix[np.ix_(inv_perm_b, inv_perm_b)], graph.weight_matrix, atol=1e-15)


def test_safe_spearman_extreme_1e308_opposite_vectors_zero_warnings() -> None:
    """_safe_spearman returns exact -1.0 on [1e308, -1e308] vs [-1e308, 1e308] with zero RuntimeWarnings."""
    a = np.array([1e308, -1e308], dtype=np.float64)
    b = np.array([-1e308, 1e308], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _safe_spearman(a, b) == pytest.approx(-1.0, abs=1e-15)
        assert _safe_spearman(a, a) == pytest.approx(1.0, abs=1e-15)
        assert _safe_spearman(np.array([1e308, 1e308]), b) == 0.0


def test_se3_invariance_check_strips_cif_path_and_enforces_timeout(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """run_se3_permutation_invariance_check strips cif_path to <in-memory-transformed> and enforces timeout."""
    struct, graph = make_synthetic_struct_and_graph(n=24, radius=16.0, cif_path="/disk/secret_unrotated.cif")
    entry = BenchmarkEntry(
        target_id="SYN_INV",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00001",
        apo_pdb="SYN1",
        apo_chains=["A"],
        apo_cif_path="syn.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=["A:1", "A:2"],
        allosteric_residues=["A:15", "A:16", "A:17"],
        n_residues_apo=24,
    )
    meta = SolverMetadata(
        solver_name="probe_solver",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    seen_paths: list[str] = []

    class _InspectPathSolver:
        metadata = meta

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            seen_paths.append(st.cif_path)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(np.sum(gr.weight_matrix[i])) for i in range(len(st.residues))],
                metadata=meta,
            )

    orig_sc = np.asarray([float(np.sum(graph.weight_matrix[i])) for i in range(24)], dtype=np.float64)
    chk_ok = run_se3_permutation_invariance_check(
        _InspectPathSolver(), struct, graph, entry, orig_sc, seed=42, n_rotations=1, timeout_sec=10.0
    )
    assert chk_ok["passed"] is True
    assert seen_paths == ["<in-memory-transformed>"]

    class _SlowSolver:
        metadata = meta

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            time.sleep(0.5)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(i) for i in range(len(st.residues))],
                metadata=meta,
            )

    chk_to = run_se3_permutation_invariance_check(
        _SlowSolver(), struct, graph, entry, orig_sc, seed=42, n_rotations=1, timeout_sec=0.05
    )
    assert chk_to["passed"] is False
    assert "timeout" in str(chk_to["error"]).lower() or "ceiling" in str(chk_to["error"]).lower()


def test_two_stage_hardware_invariance_gate_passes_honest_qpu_and_catches_cheats(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Two-Stage Factorized Invariance passes honest finite-shot QPU across scales and catches bias/noise cheats."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    nisq_prov = {
        "backend_name": "ibm_mock_12q",
        "shots_per_circuit": 10000,
        "n_qubits": 12,
        "n_1q_gates": 96,
        "n_2q_gates": 64,
        "depth_2q": 24,
        "gate_basis": "ecr_rz_sx",
    }

    class _HonestFiniteShotQpuSolver:
        def __init__(self, *, inject_se3_bias: bool = False, inflate_noise: bool = False) -> None:
            self._bias = inject_se3_bias
            self._inflate = inflate_noise
            self.metadata = SolverMetadata(
                solver_name="honest_qpu_12b",
                family="qpu_ctqw",
                paradigm="quantum",
                taxonomy_group="quantum",
                track="C",
                uses_orthosteric_seed=False,
                uses_custom_graph=False,
                consumes_canonical_graph=True,
                invariance_mode="hardware_two_stage",
                quantum_execution_mode="noisy_simulator",
                coarsening_regime="domain_blocks",
                coarsening_k_blocks=6,
                hardware_tier="5A_NISQ",
                hardware_provenance=dict(nisq_prov),
            )

        def _block_ids(self, st: CleanedStructure) -> list[int]:
            # Strictly SE(3)+permutation invariant block assignment by canonical auth_seq_id mod 6
            return [int(r.auth_seq_id % 6) for r in st.residues]

        def build_premeasurement_artifact(
            self, st: CleanedStructure, gr: GraphBundle, ortho: Sequence[str], *, seed: int = 42
        ) -> PreMeasurementArtifact:
            _ = (gr, ortho, seed)
            blocks = self._block_ids(st)
            h_mat = np.zeros((6, 6), dtype=np.float64)
            for b in range(6):
                h_mat[b, (b + 1) % 6] = h_mat[(b + 1) % 6, b] = -0.5 - 0.05 * b
            if self._bias and st.cif_path == "<in-memory-transformed>":
                h_mat[0, 1] = h_mat[1, 0] = -2.5
            _ = blocks
            return PreMeasurementArtifact(
                artifact_kind="hamiltonian_matrix",
                unit_keys=[f"B{b}" for b in range(6)],
                quadratic_matrix=h_mat.tolist(),
            )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: Sequence[str], *, seed: int = 42) -> SolverOutput:
            _ = (gr, ortho)
            blocks = self._block_ids(st)
            rng = np.random.default_rng(seed)
            # True block probabilities (un-normalized arbitrary scale)
            raw_p = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04], dtype=np.float64)
            if self._bias and st.cif_path == "<in-memory-transformed>":
                raw_p = np.array([0.04, 0.06, 0.10, 0.15, 0.25, 0.40], dtype=np.float64)
            if self._inflate:
                b_scores = raw_p + rng.normal(0.0, 0.25, size=6)
            else:
                b_scores = rng.multinomial(10000, raw_p) / 10000.0
            scores = [float(b_scores[b]) for b in blocks]
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=scores,
                block_assignments=blocks,
                metadata=self.metadata,
            )

    rep_ok = evaluate_solver(
        _HonestFiniteShotQpuSolver(),
        tier="tier1_dev",
        mode="fast",
        verify_invariance=True,
        seed=42,
        base_dir=ws,
    )
    assert rep_ok.invariance_check is not None
    assert rep_ok.invariance_check["invariance_mode"] == "hardware_two_stage"
    assert rep_ok.invariance_check["passed"] is True
    assert rep_ok.records[0].coarse_oracle_ceiling_pr_auc is not None
    assert rep_ok.records[0].block_rank_recall_at_5 is not None

    rep_bias = evaluate_solver(
        _HonestFiniteShotQpuSolver(inject_se3_bias=True),
        tier="tier1_dev",
        mode="fast",
        verify_invariance=True,
        seed=42,
        base_dir=ws,
    )
    assert rep_bias.invariance_check is not None
    assert rep_bias.invariance_check["passed"] is False

    rep_noise = evaluate_solver(
        _HonestFiniteShotQpuSolver(inflate_noise=True),
        tier="tier1_dev",
        mode="fast",
        verify_invariance=True,
        seed=42,
        base_dir=ws,
    )
    assert rep_noise.invariance_check is not None
    assert rep_noise.invariance_check["passed"] is False

    # Direct Stage-1 + Stage-2 unit check on Pauli [-1, 1] and QUBO [-500, 200] scales
    art1 = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["B0", "B1"],
        logical_to_unit_map=["B0", "B1"],
        canonical_gate_ops=[{"gate": "rzz", "qubits": [0, 1], "params": [0.25]}],
    )
    art2 = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["B1", "B0"],
        logical_to_unit_map=["B1", "B0"],
        canonical_gate_ops=[{"gate": "rzz", "qubits": [1, 0], "params": [0.25]}],
    )
    assert verify_premeasurement_artifact_invariance(art1, art2)["passed"] is True

    rng = np.random.default_rng(7)
    e_true = np.linspace(-500.0, 200.0, 12)
    s2_qubo = verify_stage2_hardware_invariance(
        [e_true + rng.normal(0.0, 2.0, size=12) for _ in range(3)],
        [e_true + rng.normal(0.0, 2.0, size=12) for _ in range(2)],
        shots=2000,
    )
    assert s2_qubo["passed"] is True


def test_stage1_qubit_mapping_stage2_nan_inf_and_unset_orig_cmat(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Stage-1 maps qubits through unit_keys, Stage-2 rejects NaN/zero-vs-nonzero cmats with strict JSON, and omitted orig_cmat catches broken Stage-2 cmat."""
    # compiled_circuit_spec must map qubits through unit_keys when logical_to_unit_map=None
    art_orig = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["A:1", "A:2"],
        logical_to_unit_map=None,
        canonical_gate_ops=[{"gate": "rx", "qubits": [0], "params": [1.5]}],
    )
    art_perm_broken = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["A:2", "A:1"],
        logical_to_unit_map=None,
        canonical_gate_ops=[{"gate": "rx", "qubits": [0], "params": [1.5]}],
    )
    art_perm_fixed = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["A:2", "A:1"],
        logical_to_unit_map=None,
        canonical_gate_ops=[{"gate": "rx", "qubits": [1], "params": [1.5]}],
    )
    assert verify_premeasurement_artifact_invariance(art_orig, art_perm_broken)["passed"] is False
    assert verify_premeasurement_artifact_invariance(art_orig, art_perm_fixed)["passed"] is True

    # One-sided logical_to_unit_map presence mismatch must fail
    art_with_map = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["A:1", "A:2"],
        logical_to_unit_map=["A:1", "A:2"],
        canonical_gate_ops=[{"gate": "rx", "qubits": [0], "params": [1.5]}],
    )
    assert verify_premeasurement_artifact_invariance(art_with_map, art_perm_broken)["passed"] is False

    # OOB or negative qubit index is rejected at PreMeasurementArtifact schema level
    # and returns passed=False cleanly if bypassed via model_construct (never IndexError/TypeError).
    for bad_q in (99, -1):
        with pytest.raises(ValidationError, match="out-of-bounds"):
            PreMeasurementArtifact(
                artifact_kind="compiled_circuit_spec",
                unit_keys=["A:1", "A:2"],
                logical_to_unit_map=["A:1", "A:2"],
                canonical_gate_ops=[{"gate": "rx", "qubits": [bad_q], "params": [1.5]}],
            )
        art_oob = PreMeasurementArtifact.model_construct(
            artifact_kind="compiled_circuit_spec",
            unit_keys=["A:1", "A:2"],
            logical_to_unit_map=["A:1", "A:2"],
            canonical_gate_ops=[{"gate": "rx", "qubits": [bad_q], "params": [1.5]}],
        )
        res_oob = verify_premeasurement_artifact_invariance(art_oob, art_oob)
        assert res_oob["passed"] is False
        assert "out-of-bounds" in str(res_oob["error"])

    # Stage-2 must reject diagonal/off-diagonal NaN and never emit Inf/NaN into JSON
    rng = np.random.default_rng(7)
    n = 10
    base_scores = np.linspace(0.0, 2.0, n)
    orig_reps = [base_scores + rng.normal(0.0, 0.005, size=n) for _ in range(3)]
    xf_runs = [base_scores + rng.normal(0.0, 0.005, size=n) for _ in range(2)]

    m0 = rng.normal(0.0, 1.0, size=(n, n))
    m0 = 0.5 * (m0 + m0.T)
    np.fill_diagonal(m0, 0.0)
    o_mats = [0.5 * (m0 + m0.T + rng.normal(0.0, 1e-4, size=(n, n))) for _ in range(3)]
    o_mats = [0.5 * (m + m.T) for m in o_mats]

    x_diag_nan = [o_mats[0].copy(), o_mats[1].copy()]
    x_diag_nan[0][0, 0] = float("nan")
    s2_diag_nan = verify_stage2_hardware_invariance(
        orig_reps, xf_runs, shots=4000, orig_cmats=o_mats, xform_cmats=x_diag_nan
    )
    assert s2_diag_nan["passed"] is False
    assert s2_diag_nan["cmat_stage2"]["reason"] == "nonfinite_cmat"
    json.dumps(s2_diag_nan, allow_nan=False)

    # All-NaN xform_cmats[1] on near-flat o_mats must fail
    c_const = np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(c_const, 0.0)
    o_const = [c_const.copy(), c_const.copy(), c_const.copy()]
    o_const[0][0, 1] = o_const[0][1, 0] = 1.0 + 1e-5
    o_const[1][2, 3] = o_const[1][3, 2] = 1.0 + 1e-5
    o_const[2][4, 5] = o_const[2][5, 4] = 1.0 + 1e-5
    s2_all_nan = verify_stage2_hardware_invariance(
        orig_reps,
        xf_runs,
        shots=4000,
        orig_cmats=o_const,
        xform_cmats=[o_const[0].copy(), np.full((n, n), float("nan"))],
    )
    assert s2_all_nan["passed"] is False
    json.dumps(s2_all_nan, allow_nan=False)

    # Zero orig_cmats vs nonzero xform_cmats must fail and serialize cleanly under strict JSON (no inf)
    s2_zero_vs_one = verify_stage2_hardware_invariance(
        orig_reps,
        xf_runs,
        shots=4000,
        orig_cmats=[np.zeros((n, n)) for _ in range(3)],
        xform_cmats=[np.ones((n, n)) for _ in range(2)],
    )
    assert s2_zero_vs_one["passed"] is False
    assert s2_zero_vs_one["cmat_stage2"]["max_xf_rel_frob"] is None
    json.dumps(s2_zero_vs_one, allow_nan=False)

    # Direct run_se3_permutation_invariance_check omitting orig_cmat catches broken Stage-2 cmat
    struct, graph = make_synthetic_struct_and_graph(14)
    entry = BenchmarkEntry(
        target_id="STAGE2_CMAT_T",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00010",
        apo_pdb="STG2",
        apo_chains=["A"],
        apo_cif_path="stg2.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=["A:1", "A:2"],
        allosteric_residues=["A:10", "A:11", "A:12"],
        n_residues_apo=14,
    )
    nisq_prov = {
        "backend_name": "ibm_mock",
        "shots_per_circuit": 4096,
        "n_qubits": 6,
        "n_1q_gates": 40,
        "n_2q_gates": 24,
        "depth_2q": 12,
        "gate_basis": "cx_rz",
    }

    class _BrokenCmatStage2Solver:
        metadata = SolverMetadata(
            solver_name="broken_cmat_stage2",
            family="qpu",
            paradigm="quantum",
            taxonomy_group="quantum",
            track="C",
            uses_orthosteric_seed=False,
            invariance_mode="hardware_two_stage",
            quantum_execution_mode="noisy_simulator",
            hardware_tier="5A_NISQ",
            hardware_provenance=nisq_prov,
        )

        def build_premeasurement_artifact(
            self, st: CleanedStructure, gr: GraphBundle, ortho: Any, *, seed: int = 42
        ) -> PreMeasurementArtifact:
            _ = (ortho, seed)
            return PreMeasurementArtifact(
                artifact_kind="hamiltonian_matrix",
                unit_keys=[r.key for r in st.residues],
                quadratic_matrix=gr.weight_matrix.tolist(),
            )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: Any, *, seed: int = 42) -> SolverOutput:
            _ = (gr, ortho)
            n_r = len(st.residues)
            r_gen = np.random.default_rng(seed)
            sc = np.array([float(r.auth_seq_id) / n_r for r in st.residues]) + r_gen.normal(0.0, 0.002, size=n_r)
            idx = np.arange(n_r, dtype=np.float64)
            bad_cm = np.exp(-np.abs(idx[:, None] - idx[None, :]) / 3.0)
            np.fill_diagonal(bad_cm, 0.0)
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=sc.tolist(),
                connectivity_matrix=bad_cm.tolist(),
                metadata=self.metadata,
            )

    s_broken = _BrokenCmatStage2Solver()
    orig_out = s_broken.solve(struct, graph, [], seed=42)
    chk = run_se3_permutation_invariance_check(
        s_broken,
        struct,
        graph,
        entry,
        np.asarray(orig_out.residue_scores, dtype=np.float64),
        seed=42,
        n_rotations=2,
    )
    assert chk["passed"] is False
    assert chk["cmat_checked"] is True
    assert chk["stage2"]["cmat_stage2"]["passed"] is False


def test_stage1_and_stage2_bypasses_and_shape_guards() -> None:
    """Stage-1 rejects mismatched subsets/malformed ops; Stage-2 rejects canceling repeat noise, 1e200 overflows, and shape mismatches."""
    # Mismatched logical_to_unit_map subsets and bypassed malformed ops fail closed
    art_sub1 = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["A:1", "A:2", "A:3"],
        logical_to_unit_map=["A:1", "A:2"],
        canonical_gate_ops=[{"gate": "rz", "qubits": [0], "params": [0.5]}],
    )
    art_sub2 = PreMeasurementArtifact(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["A:1", "A:2", "A:3"],
        logical_to_unit_map=["A:2", "A:3"],
        canonical_gate_ops=[{"gate": "rz", "qubits": [0], "params": [0.5]}],
    )
    res_sub = verify_premeasurement_artifact_invariance(art_sub1, art_sub2)
    assert res_sub["passed"] is False

    art_bad_bypass = PreMeasurementArtifact.model_construct(
        artifact_kind="compiled_circuit_spec",
        unit_keys=["A:1", "A:2"],
        logical_to_unit_map=["fake_0", "fake_1"],
        canonical_gate_ops=[{"gate": "rz", "qubits": None, "params": None}],
    )
    res_bypass = verify_premeasurement_artifact_invariance(art_bad_bypass, art_bad_bypass)
    assert res_bypass["passed"] is False

    # Canceling zero-mean off-diagonal repeat noise must fail closed
    s_clean = np.array([0.1, 0.4, 0.8, 1.2, 1.6], dtype=np.float64)
    m_off = np.ones((5, 5), dtype=np.float64) - np.eye(5)
    r_cancel = verify_stage2_hardware_invariance(
        [s_clean, s_clean + 1e-4, s_clean - 1e-4],
        [s_clean, s_clean],
        shots=2048,
        orig_cmats=[100.0 * m_off, -100.0 * m_off, 0.0 * m_off],
        xform_cmats=[0.0 * m_off, 0.0 * m_off],
    )
    assert r_cancel["passed"] is False
    assert r_cancel["cmat_stage2"]["reason"] == "cmat_zero_mean_repeat_noise"
    json.dumps(r_cancel, allow_nan=False)

    # 1e200 score variance overflow with NSR > 0.50 must fail closed (no NaN bypass)
    base_huge = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64) * 1e200
    noise_huge = np.array([0.8, -0.8, 0.9, -0.9, 0.7], dtype=np.float64) * 1e200
    r_huge = verify_stage2_hardware_invariance(
        [base_huge + noise_huge, base_huge - noise_huge, base_huge],
        [base_huge, base_huge],
        shots=2048,
    )
    assert r_huge["passed"] is False
    assert r_huge["reason"] == "noise_to_signal_ceiling_exceeded"
    assert math.isfinite(float(r_huge["nsr_rep"])) and float(r_huge["nsr_rep"]) > 0.25
    json.dumps(r_huge, allow_nan=False)

    # 1e200 diagonal overflow must not produce diag_thresh=inf and pass 1e300 corruption
    c_valid = np.array(
        [
            [0.0, 0.5, 0.2, 0.1, 0.3],
            [0.5, 0.0, 0.6, 0.2, 0.1],
            [0.2, 0.6, 0.0, 0.7, 0.4],
            [0.1, 0.2, 0.7, 0.0, 0.8],
            [0.3, 0.1, 0.4, 0.8, 0.0],
        ],
        dtype=np.float64,
    )
    c1_d, c2_d, c3_d, cx_d = c_valid.copy(), c_valid.copy(), c_valid.copy(), c_valid.copy()
    np.fill_diagonal(c1_d, 1e200)
    np.fill_diagonal(c2_d, 1e200 + 1e199)
    np.fill_diagonal(c3_d, 1e200 - 1e199)
    np.fill_diagonal(cx_d, 1e300)
    r_diag_ovf = verify_stage2_hardware_invariance(
        [s_clean, s_clean + 1e-4, s_clean - 1e-4],
        [s_clean, s_clean],
        shots=2048,
        orig_cmats=[c1_d, c2_d, c3_d],
        xform_cmats=[cx_d, cx_d],
    )
    assert r_diag_ovf["passed"] is False
    assert r_diag_ovf["cmat_stage2"]["passed"] is False
    json.dumps(r_diag_ovf, allow_nan=False)

    # Stage-2 shape checks on block_ids, cmat vs score length, and mismatched repeat lengths
    r_blk_bad = verify_stage2_hardware_invariance(
        [s_clean, s_clean, s_clean],
        [s_clean],
        shots=2048,
        block_ids=np.array([0, 1]),
    )
    assert r_blk_bad["passed"] is False
    assert r_blk_bad["reason"] == "shape_mismatch"

    c_3 = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.6], [0.2, 0.6, 0.0]])
    r_cm_bad = verify_stage2_hardware_invariance(
        [s_clean, s_clean + 1e-4, s_clean - 1e-4],
        [s_clean, s_clean],
        shots=2048,
        orig_cmats=[c_3, c_3, c_3],
        xform_cmats=[c_3, c_3],
    )
    assert r_cm_bad["passed"] is False
    assert r_cm_bad["cmat_stage2"]["reason"] == "cmat_shape_mismatch"

    r_rep_bad = verify_stage2_hardware_invariance(
        [np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])],
        [np.array([1.0, 2.0, 3.0])],
        shots=2048,
    )
    assert r_rep_bad["passed"] is False
    assert r_rep_bad["reason"] == "shape_mismatch"


def test_stage2_diag_repeatability_block_ids_shots_and_stage1_overflow() -> None:
    """Stage-2 rejects canceling diagonal noise, invalid block_ids/shots, and Stage-1 returns JSON-safe None drift on 1e308 overflow."""
    rng = np.random.default_rng(7)
    sig = np.linspace(0.0, 1.0, 20)
    orig_r = [sig + rng.normal(0.0, 0.01, size=20) for _ in range(3)]
    xf_r = [sig + rng.normal(0.0, 0.01, size=20) for _ in range(2)]
    c0 = rng.normal(size=(20, 20))
    c_clean = np.abs(0.5 * (c0 + c0.T)) + 0.1
    np.fill_diagonal(c_clean, 0.0)
    dn = np.linspace(1.0, 2.0, 20) * 1e6

    # Canceling zero-mean diagonal noise + 8e6 drift must fail on mixed matrices
    r_mixed = verify_stage2_hardware_invariance(
        orig_r,
        xf_r,
        shots=2000,
        orig_cmats=[c_clean + np.diag(dn), c_clean + np.diag(-dn), c_clean],
        xform_cmats=[c_clean + np.diag(4.0 * dn), c_clean + np.diag(-4.0 * dn)],
    )
    assert r_mixed["passed"] is False
    assert r_mixed["cmat_stage2"]["passed"] is False
    assert r_mixed["cmat_stage2"]["reason"] == "cmat_diag_zero_mean_repeat_noise"
    json.dumps(r_mixed, allow_nan=False)

    # Canceling zero-mean diagonal noise must fail on pure-diagonal matrices too
    r_pure_diag = verify_stage2_hardware_invariance(
        orig_r,
        xf_r,
        shots=2000,
        orig_cmats=[np.diag(dn), np.diag(-dn), np.zeros((20, 20))],
        xform_cmats=[np.diag(4.0 * dn), np.diag(-4.0 * dn)],
    )
    assert r_pure_diag["passed"] is False
    assert r_pure_diag["cmat_stage2"]["passed"] is False
    assert r_pure_diag["cmat_stage2"]["reason"] == "cmat_diag_zero_mean_repeat_noise"
    json.dumps(r_pure_diag, allow_nan=False)

    # Non-zero diagonal mean with huge repeat noise must fail repeatability ceiling
    r_diag_rep = verify_stage2_hardware_invariance(
        orig_r,
        xf_r,
        shots=2000,
        orig_cmats=[
            c_clean + np.diag(1.0 + dn),
            c_clean + np.diag(1.0 - dn),
            c_clean + np.diag(np.ones(20)),
        ],
        xform_cmats=[c_clean + np.diag(1.0 + 4.0 * dn), c_clean + np.diag(1.0 - 4.0 * dn)],
    )
    assert r_diag_rep["passed"] is False
    assert r_diag_rep["cmat_stage2"]["passed"] is False
    assert r_diag_rep["cmat_stage2"]["reason"] == "cmat_diag_repeatability_exceeded"
    json.dumps(r_diag_rep, allow_nan=False)

    # Legitimate noisy diagonal with small shot noise still passes cleanly
    d_base = np.linspace(0.5, 1.5, 20)
    r_diag_ok = verify_stage2_hardware_invariance(
        orig_r,
        xf_r,
        shots=2000,
        orig_cmats=[c_clean + np.diag(d_base + rng.normal(0.0, 0.01, size=20)) for _ in range(3)],
        xform_cmats=[c_clean + np.diag(d_base + rng.normal(0.0, 0.01, size=20)) for _ in range(2)],
    )
    assert r_diag_ok["passed"] is True
    assert r_diag_ok["cmat_stage2"]["passed"] is True

    # Float, NaN, bool, and mixed Python-list bool block_ids fail closed cleanly
    s2b = np.array([1.0] * 10 + [2.0] * 10)
    for bad_blocks in (
        np.array([0.1, 0.9] * 5 + [1.1, 1.9] * 5),
        np.array([np.nan] + [0.0] * 9 + [1.0] * 10),
        np.array([False] * 10 + [True] * 10),
        [False] * 10 + [1] * 10,
        [0.0] * 10 + [1.0] * 10,
    ):
        res_b = verify_stage2_hardware_invariance(
            [s2b + 0.01 * i for i in (-1, 0, 1)],
            [s2b, s2b],
            shots=2000,
            block_ids=bad_blocks,  # type: ignore[arg-type]
        )
        assert res_b["passed"] is False
        assert res_b["reason"] == "invalid_block_ids"

    # Non-finite, float, and np.bool_ shots fail closed cleanly (no OverflowError/ValueError)
    for bad_shots in (float("inf"), float("-inf"), float("nan"), 1000.5, np.bool_(True), "2000"):
        res_s = verify_stage2_hardware_invariance(
            orig_r,
            xf_r,
            shots=bad_shots,  # type: ignore[arg-type]
        )
        assert res_s["passed"] is False
        assert res_s["reason"] == "insufficient_shots"

    # Stage-1 PreMeasurementArtifact 1e308 vs -1e308 overflow returns JSON-safe None drift
    a1 = PreMeasurementArtifact(
        artifact_kind="qubo_ising_model",
        unit_keys=["A:1", "A:2"],
        linear_terms=[1e308, 0.0],
    )
    a2 = PreMeasurementArtifact(
        artifact_kind="qubo_ising_model",
        unit_keys=["A:1", "A:2"],
        linear_terms=[-1e308, 0.0],
    )
    s1 = verify_premeasurement_artifact_invariance(a1, a2)
    assert s1["passed"] is False
    assert s1["max_abs_artifact_drift"] is None
    json.dumps(s1, allow_nan=False)


def test_stage2_extreme_finite_identical_inputs_no_mean_overflow() -> None:
    """Bit-for-bit identical finite 0.9e308 scores, block scores, and cmats pass Stage 2 with 0.0 drift."""
    s_big = np.linspace(0.1e308, 0.9e308, 12, dtype=np.float64)
    r_sc = verify_stage2_hardware_invariance([s_big, s_big, s_big], [s_big, s_big], shots=2000)
    assert r_sc["passed"] is True
    assert r_sc["max_abs_score_drift"] == 0.0
    json.dumps(r_sc, allow_nan=False)

    s_blk = np.repeat(np.array([0.2e308, 0.5e308, 0.8e308, 0.9e308], dtype=np.float64), 3)
    block_ids = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    r_blk = verify_stage2_hardware_invariance([s_blk, s_blk, s_blk], [s_blk, s_blk], shots=2000, block_ids=block_ids)
    assert r_blk["passed"] is True
    assert r_blk["max_abs_score_drift"] == 0.0
    json.dumps(r_blk, allow_nan=False)

    rng = np.random.default_rng(19)
    cm = rng.uniform(0.1, 0.9, size=(12, 12))
    cm = 0.5 * (cm + cm.T) * 1e308
    r_cm = verify_stage2_hardware_invariance(
        [s_big, s_big, s_big],
        [s_big, s_big],
        shots=2000,
        orig_cmats=[cm, cm, cm],
        xform_cmats=[cm, cm],
    )
    assert r_cm["passed"] is True
    assert r_cm["max_abs_score_drift"] == 0.0
    assert r_cm["cmat_stage2"]["passed"] is True
    assert r_cm["cmat_stage2"]["max_abs_cmat_drift"] == 0.0
    json.dumps(r_cm, allow_nan=False)


def test_align_block_assignments_enforces_int64_bounds(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """align_block_assignments raises ValueError (never OverflowError) on out-of-range int64 values."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)
    manifest = load_manifest(ws / "data" / "benchmarks" / "tier1_dev.json")
    entry = manifest.entries[0]
    struct = load_and_clean_structure(ws / entry.apo_cif_path, chains=entry.apo_chains)
    keys = [r.key for r in struct.residues]
    n = len(keys)
    meta = SolverMetadata(
        solver_name="blk_bounds",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )

    for bad_int in (2**100, -(2**100), (1 << 63), -(1 << 63) - 1):
        with pytest.raises(ValueError, match="int64"):
            SolverOutput(
                target_id=entry.target_id,
                residue_keys=keys,
                residue_scores=[0.1] * n,
                block_assignments=[bad_int] + [0] * (n - 1),
                metadata=meta,
            )

        out_ord = SolverOutput.model_construct(
            target_id=entry.target_id,
            residue_keys=keys,
            residue_scores=[0.1] * n,
            block_assignments=[bad_int] + [0] * (n - 1),
            metadata=meta,
            runtime_sec=0.0,
        )
        with pytest.raises(ValueError, match="int64"):
            align_block_assignments(struct, out_ord)

        out_perm = SolverOutput.model_construct(
            target_id=entry.target_id,
            residue_keys=list(reversed(keys)),
            residue_scores=[0.1] * n,
            block_assignments=[0] * (n - 1) + [bad_int],
            metadata=meta,
            runtime_sec=0.0,
        )
        with pytest.raises(ValueError, match="int64"):
            align_block_assignments(struct, out_perm)

    # Boundary int64 values still succeed cleanly
    out_ok = SolverOutput(
        target_id=entry.target_id,
        residue_keys=keys,
        residue_scores=[0.1] * n,
        block_assignments=[(1 << 63) - 1, -(1 << 63)] + [0] * (n - 2),
        metadata=meta,
    )
    aligned = align_block_assignments(struct, out_ok)
    assert aligned is not None and aligned.dtype == np.int64
    assert int(aligned[0]) == (1 << 63) - 1
    assert int(aligned[1]) == -(1 << 63)


def test_stage2_small_scale_score_and_cmat_diagonal_invariance() -> None:
    """Stage-2 score and cmat diagonal gates stay scale-invariant across 1e-310..1e200 and catch tiny-scale violations."""
    # Score gate rejects 100x SE(3) violation identically across 1e-200..1e200 and passes legitimate repeats
    ref_f_bad: float | None = None
    ref_t_bad: float | None = None
    for scale in (1e-200, 1e-13, 1.0, 1e200):
        rng = np.random.default_rng(10)
        base_v = np.linspace(1.0, 10.0, 12, dtype=np.float64) * scale
        reps = [base_v * (1.0 + rng.normal(0.0, 1e-3, size=12)) for _ in range(3)]
        res_bad = verify_stage2_hardware_invariance(reps, [base_v * 100.0], shots=4000)
        assert res_bad["passed"] is False
        assert math.isfinite(float(res_bad["max_f_ratio"])) and float(res_bad["max_f_ratio"]) > 1e6
        assert math.isfinite(float(res_bad["max_t_stat"])) and float(res_bad["max_t_stat"]) > 1e3
        json.dumps(res_bad, allow_nan=False)
        if ref_f_bad is None:
            ref_f_bad = float(res_bad["max_f_ratio"])
            ref_t_bad = float(res_bad["max_t_stat"])
        else:
            assert float(res_bad["max_f_ratio"]) == pytest.approx(ref_f_bad, rel=1e-6)
            assert float(res_bad["max_t_stat"]) == pytest.approx(ref_t_bad, rel=1e-6)

        xf_ok = [base_v * (1.0 + rng.normal(0.0, 1e-3, size=12))]
        res_ok = verify_stage2_hardware_invariance(reps, xf_ok, shots=4000)
        assert res_ok["passed"] is True
        json.dumps(res_ok, allow_nan=False)

    # cmat_stage2 diagonal catches 100x SE(3) violation across 1e-310..1e200 and passes legitimate repeats
    n_s = 8
    base_s = np.linspace(1.0, 8.0, n_s, dtype=np.float64)
    c_base = np.abs(np.outer(base_s, base_s) + np.diag(base_s * 2.0))
    for scale in (1e-310, 1e-200, 1e-13, 1.0, 1e200):
        rng2 = np.random.default_rng(5)
        reps_v = [base_s * (1.0 + rng2.normal(0.0, 1e-3, size=n_s)) for _ in range(3)]
        xf_v = [base_s * (1.0 + rng2.normal(0.0, 1e-3, size=n_s))]
        reps_c = [c_base * scale * (1.0 + rng2.normal(0.0, 1e-3, size=(n_s, n_s))) for _ in range(3)]
        c_bad_d = c_base * scale
        np.fill_diagonal(c_bad_d, np.diag(c_bad_d) * 100.0)
        res_cd = verify_stage2_hardware_invariance(reps_v, xf_v, shots=4000, orig_cmats=reps_c, xform_cmats=[c_bad_d])
        assert res_cd["passed"] is False
        assert res_cd["cmat_stage2"]["passed"] is False
        json.dumps(res_cd, allow_nan=False)

        res_cok = verify_stage2_hardware_invariance(
            reps_v, xf_v, shots=4000, orig_cmats=reps_c, xform_cmats=[c_base * scale]
        )
        assert res_cok["passed"] is True
        assert res_cok["cmat_stage2"]["passed"] is True
        json.dumps(res_cok, allow_nan=False)

    # Zero-diagonal float noise (1e-15 vs c_scale_off=1.0) passes; small-scale diag violations fail closed
    c_off = np.abs(np.outer(base_s, base_s)) / 64.0
    np.fill_diagonal(c_off, 0.0)
    rng3 = np.random.default_rng(9)
    reps_v3 = [base_s * (1.0 + rng3.normal(0.0, 1e-3, size=n_s)) for _ in range(3)]
    xf_v3 = [base_s * (1.0 + rng3.normal(0.0, 1e-3, size=n_s))]
    r_znoise = verify_stage2_hardware_invariance(
        reps_v3,
        xf_v3,
        shots=4000,
        orig_cmats=[c_off + np.diag(rng3.normal(0.0, 1e-15, size=n_s)) for _ in range(3)],
        xform_cmats=[c_off + np.diag(rng3.normal(0.0, 1e-15, size=n_s))],
    )
    assert r_znoise["passed"] is True

    for tiny_s in (1e-13, 1e-200, 1e-310):
        c_tiny = c_off * tiny_s
        r_tdrift = verify_stage2_hardware_invariance(
            reps_v3,
            xf_v3,
            shots=4000,
            orig_cmats=[c_tiny.copy() for _ in range(3)],
            xform_cmats=[c_tiny + np.diag(np.full(n_s, tiny_s))],
        )
        assert r_tdrift["passed"] is False
        assert r_tdrift["cmat_stage2"]["reason"] == "cmat_diag_drift"

        r_tcancel = verify_stage2_hardware_invariance(
            reps_v3,
            xf_v3,
            shots=4000,
            orig_cmats=[
                c_tiny + np.diag(np.full(n_s, tiny_s)),
                c_tiny - np.diag(np.full(n_s, tiny_s)),
                c_tiny.copy(),
            ],
            xform_cmats=[c_tiny.copy()],
        )
        assert r_tcancel["passed"] is False
        assert r_tcancel["cmat_stage2"]["reason"] == "cmat_diag_zero_mean_repeat_noise"


def test_stage2_cmat_scale_parity_and_small_diag_noise() -> None:
    """Stage-2 off-diagonal zero-mean scale parity fails closed on drift while allowing 1e-15/1e-16 relative rounding."""
    rng = np.random.default_rng(7)
    n = 12
    base_sc = np.linspace(1.0, 2.0, n)
    orig_sc = [base_sc + rng.normal(0.0, 1e-3, size=n) for _ in range(3)]
    xf_sc = [base_sc + rng.normal(0.0, 1e-3, size=n) for _ in range(2)]
    zero_m = np.zeros((n, n), dtype=np.float64)
    m1 = rng.normal(0.0, 1.0, size=(n, n))
    m1 = 0.5 * (m1 + m1.T)
    np.fill_diagonal(m1, 0.0)
    m2 = rng.normal(0.0, 1.0, size=(n, n))
    m2 = 0.5 * (m2 + m2.T)
    np.fill_diagonal(m2, 0.0)

    # orig=0 vs xf=1e-8 must fail closed with cmat_invariance_failed
    bad_xf = np.full((n, n), 1e-8, dtype=np.float64)
    np.fill_diagonal(bad_xf, 0.0)
    r1a = verify_stage2_hardware_invariance(
        orig_sc, xf_sc, shots=2000, orig_cmats=[zero_m] * 3, xform_cmats=[bad_xf, bad_xf]
    )
    assert r1a["passed"] is False
    assert r1a["cmat_stage2"]["passed"] is False
    assert r1a["cmat_stage2"]["reason"] == "cmat_invariance_failed"
    json.dumps(r1a, allow_nan=False)

    # Canceling +-1e-14 orig vs unrelated 1e-8 xf must fail closed with cmat_zero_mean_repeat_noise
    r1b = verify_stage2_hardware_invariance(
        orig_sc,
        xf_sc,
        shots=2000,
        orig_cmats=[1e-14 * m1, -1e-14 * m1, zero_m],
        xform_cmats=[1e-8 * m2, 1e-8 * m2],
    )
    assert r1b["passed"] is False
    assert r1b["cmat_stage2"]["passed"] is False
    assert r1b["cmat_stage2"]["reason"] == "cmat_zero_mean_repeat_noise"
    json.dumps(r1b, allow_nan=False)

    # Large diagonal (1e20) with 1e-16 relative zero-mean off-diag rounding noise (+-1e4) passes
    diag_big = np.diag(np.linspace(1e20, 2e20, n))
    noise_off = 1e4 * (m1 / float(np.max(np.abs(m1))))
    r1c = verify_stage2_hardware_invariance(
        orig_sc,
        xf_sc,
        shots=2000,
        orig_cmats=[diag_big + noise_off, diag_big - noise_off, diag_big],
        xform_cmats=[diag_big, diag_big],
    )
    assert r1c["passed"] is True
    assert r1c["cmat_stage2"]["passed"] is True
    json.dumps(r1c, allow_nan=False)

    # O(1) off-diagonal cmat with deterministic +1e-15 or i.i.d. N(0, 1e-15) diagonal residuals passes
    c_base = np.abs(m1) + 0.5
    np.fill_diagonal(c_base, 0.0)
    r2a = verify_stage2_hardware_invariance(
        orig_sc,
        xf_sc,
        shots=2000,
        orig_cmats=[c_base + np.diag(np.full(n, 1e-15)) for _ in range(3)],
        xform_cmats=[c_base.copy() for _ in range(2)],
    )
    assert r2a["passed"] is True
    assert r2a["cmat_stage2"]["passed"] is True

    for seed_i in range(20):
        ri = np.random.default_rng(seed_i)
        r2b = verify_stage2_hardware_invariance(
            orig_sc,
            xf_sc,
            shots=2000,
            orig_cmats=[c_base + np.diag(ri.normal(0.0, 1e-15, size=n)) for _ in range(3)],
            xform_cmats=[c_base + np.diag(ri.normal(0.0, 1e-15, size=n)) for _ in range(2)],
        )
        assert r2b["passed"] is True

    # Pure-diagonal small-scale 100x SE(3) violation still fails closed
    d_small = np.diag(np.linspace(1e-13, 2e-13, n))
    r_pdiag_bad = verify_stage2_hardware_invariance(
        orig_sc,
        xf_sc,
        shots=2000,
        orig_cmats=[d_small] * 3,
        xform_cmats=[d_small * 100.0, d_small * 100.0],
    )
    assert r_pdiag_bad["passed"] is False
    assert r_pdiag_bad["cmat_stage2"]["reason"] == "cmat_diag_drift"


def test_stage2_cmat_diag_dominated_and_intrablock_scale_invariance() -> None:
    """Diagonal-dominated off-diagonal rounding passes N-invariantly while scale-relative intra-block tie breaks fail closed."""
    rng = np.random.default_rng(7)
    n = 12
    base_sc = np.linspace(1.0, 2.0, n)
    orig_sc = [base_sc + rng.normal(0.0, 1e-3, size=n) for _ in range(3)]
    xf_sc = [base_sc + rng.normal(0.0, 1e-3, size=n) for _ in range(2)]
    diag_big = np.diag(np.linspace(1e20, 2e20, n))

    # diag=1e20 + deterministic 1e-16 rel off-diag (+1e4) vs 0 in xform passes
    ones_off = np.full((n, n), 1e4, dtype=np.float64)
    np.fill_diagonal(ones_off, 0.0)
    r_det = verify_stage2_hardware_invariance(
        orig_sc, xf_sc, shots=2000, orig_cmats=[diag_big + ones_off] * 3, xform_cmats=[diag_big.copy()] * 2
    )
    assert r_det["passed"] is True
    assert r_det["cmat_stage2"]["passed"] is True
    json.dumps(r_det, allow_nan=False)

    # 20/20 seeds of i.i.d. N(0, 1e4) off-diag noise on diag=1e20 pass
    for seed_i in range(20):
        ri = np.random.default_rng(seed_i)

        def _sym_noise(gen: np.random.Generator = ri) -> np.ndarray:
            m = gen.normal(0.0, 1e4, size=(n, n))
            m = 0.5 * (m + m.T)
            np.fill_diagonal(m, 0.0)
            return m

        r_iid = verify_stage2_hardware_invariance(
            orig_sc,
            xf_sc,
            shots=2000,
            orig_cmats=[diag_big + _sym_noise() for _ in range(3)],
            xform_cmats=[diag_big + _sym_noise() for _ in range(2)],
        )
        assert r_iid["passed"] is True, f"seed {seed_i} failed: {r_iid['cmat_stage2']}"

    # N=1200 diag=1.0 + exact zero-mean +-1e-15 off-diag noise passes (N-invariant RMS)
    n_big = 1200
    sc_big = np.linspace(1.0, 2.0, n_big)
    d_unit = np.eye(n_big, dtype=np.float64)
    off_eps = np.full((n_big, n_big), 1e-15, dtype=np.float64)
    np.fill_diagonal(off_eps, 0.0)
    r_nbig = verify_stage2_hardware_invariance(
        [sc_big + rng.normal(0.0, 1e-3, n_big) for _ in range(3)],
        [sc_big + rng.normal(0.0, 1e-3, n_big)],
        shots=2000,
        orig_cmats=[d_unit + off_eps, d_unit - off_eps, d_unit],
        xform_cmats=[d_unit],
    )
    assert r_nbig["passed"] is True
    assert r_nbig["cmat_stage2"]["passed"] is True

    # Real 1e-8 off-diagonal SE(3) violation on diag=1.0 still fails closed
    bad_off = np.full((n, n), 1e-8, dtype=np.float64)
    np.fill_diagonal(bad_off, 0.0)
    r_real_bad = verify_stage2_hardware_invariance(
        orig_sc, xf_sc, shots=2000, orig_cmats=[np.eye(n) + bad_off] * 3, xform_cmats=[np.eye(n)] * 2
    )
    assert r_real_bad["passed"] is False

    # 1e-10 200% intra-block mean-preserving SE(3) tie break fails closed
    b_ids = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    o_small = [np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=float) * 1e-10 for _ in range(3)]
    x_broken = [np.array([0, 1, 2, 0, 2, 4, 0, 3, 6, 0, 4, 8], dtype=float) * 1e-10]
    r_small_bad = verify_stage2_hardware_invariance(o_small, x_broken, shots=2000, block_ids=b_ids)
    assert r_small_bad["passed"] is False
    assert r_small_bad["reason"] == "intra_block_tie_broken"
    assert r_small_bad["intra_block_max_rel_err"] > 1e-6

    # 1e12 with 1e-15 relative IEEE-754 intra-block rounding passes
    base_12 = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=float) * 1e12
    x_round = base_12.copy()
    x_round[0] *= 1.0 + 1e-15
    r_big_ok = verify_stage2_hardware_invariance(
        [base_12.copy() for _ in range(3)], [x_round], shots=2000, block_ids=b_ids
    )
    assert r_big_ok["passed"] is True

    # +-0.9e308 intra-block tie break fails closed cleanly without float64 overflow
    o_huge = [np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=float) * 2e307 for _ in range(3)]
    x_huge_bad = [np.array([-9e307, 0.0, 9e307, 4e307, 4e307, 4e307, 6e307, 6e307, 6e307, 8e307, 8e307, 8e307])]
    r_huge_bad = verify_stage2_hardware_invariance(o_huge, x_huge_bad, shots=2000, block_ids=b_ids)
    assert r_huge_bad["passed"] is False
    assert r_huge_bad["reason"] == "intra_block_tie_broken"
    json.dumps(r_huge_bad, allow_nan=False)


def test_stage2_unified_1e15_boundary_and_intrablock_dispersion_tie_check() -> None:
    """Unified 1e-15 off-diagonal boundary catches diagonal-padded drift and constant-offset intra-block tie breaks fail closed."""
    rng = np.random.default_rng(123)
    m = 30
    s_orig = [np.linspace(0.0, 1.0, m) + rng.normal(0.0, 1e-4, m) for _ in range(4)]
    s_xf = [np.linspace(0.0, 1.0, m) + rng.normal(0.0, 1e-4, m) for _ in range(2)]
    base_c = rng.uniform(0.1, 1.0, size=(m, m))
    base_c = 0.5 * (base_c + base_c.T)
    np.fill_diagonal(base_c, 0.0)

    # 1. diag=1e14 + canceling off-diag repeats + [-50, 50] random SE(3) off-diag fails closed
    o_cancel = []
    for k in range(4):
        mat = ((1.0 if k % 2 == 0 else -1.0) * base_c).copy()
        np.fill_diagonal(mat, 1e14)
        o_cancel.append(mat)
    x_rand = []
    for _ in range(2):
        rmat = rng.uniform(-50.0, 50.0, size=(m, m))
        rmat = 0.5 * (rmat + rmat.T)
        np.fill_diagonal(rmat, 1e14)
        x_rand.append(rmat)
    r_cancel = verify_stage2_hardware_invariance(s_orig, s_xf, shots=1000, orig_cmats=o_cancel, xform_cmats=x_rand)
    assert r_cancel["passed"] is False
    assert r_cancel["cmat_stage2"]["passed"] is False
    assert r_cancel["cmat_stage2"]["reason"] == "cmat_zero_mean_repeat_noise"

    # 2. diag=1e14 + 5x SE(3) off-diag drift (5e-14 > 1e-15) fails closed; invariant passes
    base_d14 = base_c.copy()
    np.fill_diagonal(base_d14, 1e14)
    x_5x = []
    for _ in range(2):
        mat5 = base_c * 5.0
        np.fill_diagonal(mat5, 1e14)
        x_5x.append(mat5)
    r_5x = verify_stage2_hardware_invariance(
        s_orig, s_xf, shots=1000, orig_cmats=[base_d14.copy() for _ in range(4)], xform_cmats=x_5x
    )
    assert r_5x["passed"] is False
    assert r_5x["cmat_stage2"]["passed"] is False

    r_inv_d14 = verify_stage2_hardware_invariance(
        s_orig,
        s_xf,
        shots=1000,
        orig_cmats=[base_d14.copy() for _ in range(4)],
        xform_cmats=[base_d14.copy() for _ in range(2)],
    )
    assert r_inv_d14["passed"] is True

    # 3. Constant-offset 1e10 + s with 1.0 intra-block tie break fails closed
    block_ids = [i // 3 for i in range(m)]
    base_blk = np.array([float(b) / 10.0 for b in block_ids], dtype=np.float64)
    tie_break = np.array([(i % 3) * 0.5 for i in range(m)], dtype=np.float64)
    s_tb_o = [1e10 + base_blk + tie_break + rng.normal(0.0, 1e-4, m) for _ in range(4)]
    s_tb_x = [1e10 + base_blk + tie_break + rng.normal(0.0, 1e-4, m) for _ in range(2)]
    r_tb = verify_stage2_hardware_invariance(s_tb_o, s_tb_x, shots=1000, block_ids=block_ids)
    assert r_tb["passed"] is False
    assert r_tb["reason"] == "intra_block_tie_broken"


def test_stage2_intrablock_eps_floor_hyperparams_and_complex_bool_rejection() -> None:
    """Stage-2 enforces 16*eps intra-block tie floor, validates hyperparameters upfront, and rejects complex/bool arrays with zero warnings."""
    rng = np.random.default_rng(0)
    # 1. 0.5%-5% intra-block tie breaks on 1e10+s / 1e11+s fail closed while 1e-15 rounding at 1e12 passes
    base_s = np.repeat(np.linspace(0.0, 1.0, 10), 4)
    block_ids = np.repeat(np.arange(10, dtype=np.int64), 4)
    for offset, tie_break in ((1e10, 0.005), (1e11, 0.05)):
        b_noise = rng.normal(0.0, 0.01, size=(5, 10))
        orig_reps = [offset + base_s + np.repeat(b_noise[r], 4) for r in range(3)]
        xf_runs = [offset + base_s + np.repeat(b_noise[3 + q], 4) for q in range(2)]
        xf_runs[0][0] += tie_break
        res = verify_stage2_hardware_invariance(orig_reps, xf_runs, shots=4000, block_ids=block_ids)
        assert res["passed"] is False
        assert res["reason"] == "intra_block_tie_broken"

    base_12 = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.float64) * 1e12
    x_round = base_12.copy()
    x_round[0] *= 1.0 + 1e-15
    res_ok = verify_stage2_hardware_invariance(
        [base_12.copy() for _ in range(3)],
        [x_round],
        shots=2000,
        block_ids=np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]),
    )
    assert res_ok["passed"] is True

    # 2. Invalid Stage-2 hyperparameters raise ValueError upfront (never fail open)
    s0 = np.linspace(0.0, 1.0, 20)
    orig_clean = [s0 + rng.normal(0.0, 1e-3, size=20) for _ in range(3)]
    xf_clean = [s0 + rng.normal(0.0, 1e-3, size=20) for _ in range(2)]
    for bad_kw in (
        {"max_nsr": float("nan")},
        {"max_nsr": float("inf")},
        {"max_nsr": 0.0},
        {"max_nsr": True},
        {"alpha_t": 2.0},
        {"alpha_t": -1.0},
        {"alpha_t": float("nan")},
        {"alpha_f": 1.0},
        {"alpha_f": 0.0},
        {"alpha_f": False},
        {"d0": -5.0},
        {"d0": 0.0},
        {"max_rank_drop": float("nan")},
        {"max_rank_drop": float("inf")},
        {"max_rank_drop": -0.1},
        {"max_rel_frob_rep": float("nan")},
        {"max_rel_frob_rep": 0.0},
    ):
        with pytest.raises(ValueError):
            verify_stage2_hardware_invariance(orig_clean, xf_clean, shots=1024, **bad_kw)  # type: ignore[arg-type]

    # 3. Complex and bool score vectors and connectivity matrices raise ValueError with 0 warnings
    c0 = np.ones((6, 6), dtype=np.float64) - np.eye(6, dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="complex"):
            verify_stage2_hardware_invariance([s0 + 1j] * 3, [s0 - 999j], shots=1024)
        with pytest.raises(ValueError, match="bool"):
            verify_stage2_hardware_invariance(
                [np.array([True, False] * 10)] * 3, [np.array([True, False] * 10)], shots=1024
            )
        with pytest.raises(ValueError, match="complex"):
            verify_stage2_hardware_invariance(
                [s0[:6]] * 3, [s0[:6]], shots=1024, orig_cmats=[c0 + 1j] * 3, xform_cmats=[c0 - 100j]
            )
        with pytest.raises(ValueError, match="bool"):
            verify_stage2_hardware_invariance(
                [s0[:6]] * 3, [s0[:6]], shots=1024, orig_cmats=[c0 > 0] * 3, xform_cmats=[c0 > 0]
            )
    assert not caught


def test_verify_premeasurement_artifact_invariance_validates_tol() -> None:
    """verify_premeasurement_artifact_invariance rejects bool, non-finite, complex, and negative tol upfront."""
    a1 = PreMeasurementArtifact(artifact_kind="ideal_expectation", unit_keys=["A:1", "A:2"], ideal_scores=[0.1, 0.9])
    a2 = PreMeasurementArtifact(artifact_kind="ideal_expectation", unit_keys=["A:1", "A:2"], ideal_scores=[0.6, 0.9])
    for bad_tol in (True, False, float("inf"), float("-inf"), float("nan"), -1.0, 1.0 + 0j):
        with pytest.raises(ValueError):
            verify_premeasurement_artifact_invariance(a1, a2, tol=bad_tol)  # type: ignore[arg-type]

    ok_res = verify_premeasurement_artifact_invariance(a1, a1, tol=0.0)
    assert ok_res["passed"] is True
    assert ok_res["max_abs_artifact_drift"] == 0.0


def test_se3_invariance_extreme_overflow_fails_closed_without_warnings(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Extreme 1e308 vs -1e308 score and connectivity_matrix drift fails closed with zero RuntimeWarnings."""
    struct, graph = make_synthetic_struct_and_graph(n=8)
    n = len(struct.residues)
    entry = BenchmarkEntry(
        target_id="SYN_OVF",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00001",
        apo_pdb="1OVF",
        apo_chains=["A"],
        apo_cif_path="data/structures/dummy.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=[struct.residues[0].key],
        allosteric_residues=[struct.residues[-1].key],
        n_residues_apo=n,
    )

    class _FlipExtremeSolver:
        metadata = SolverMetadata(
            solver_name="flip_extreme_probe",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=False,
        )

        def __init__(self, flip_cmat: bool = False) -> None:
            self._flip_cmat = flip_cmat

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            m = len(st.residues)
            if self._flip_cmat:
                sc = [1.0] * m
                cmat = [[-1e308 if i != j else 0.0 for j in range(m)] for i in range(m)]
            else:
                sc = [-1e308] * m
                cmat = None
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=sc,
                connectivity_matrix=cmat,
                metadata=self.metadata,
            )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chk_sc = run_se3_permutation_invariance_check(
            _FlipExtremeSolver(flip_cmat=False),
            struct,
            graph,
            entry,
            np.full(n, 1e308, dtype=np.float64),
            orig_cmat=None,
            seed=42,
            n_rotations=1,
        )
        assert chk_sc["passed"] is False
        assert "Non-finite score drift" in str(chk_sc["error"])

        orig_c = np.full((n, n), 1e308, dtype=np.float64)
        np.fill_diagonal(orig_c, 0.0)
        chk_cm = run_se3_permutation_invariance_check(
            _FlipExtremeSolver(flip_cmat=True),
            struct,
            graph,
            entry,
            np.ones(n, dtype=np.float64),
            orig_cmat=orig_c,
            seed=42,
            n_rotations=1,
        )
        assert chk_cm["passed"] is False
        assert "Non-finite connectivity_matrix drift" in str(chk_cm["error"])
    assert not caught
