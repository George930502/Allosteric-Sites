"""Unit, circuit-equivalence, and integration tests mirroring ``src/allostery/quantum/quantum_walks.py`` 1-to-1."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable

import numpy as np
import pytest
from scipy.linalg import expm

from allostery._shared import degrade_structure_to_r3
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from allostery.quantum import (
    QUANTUM_SOLVER_REGISTRY,
    QUANTUM_SOLVERS,
    CTQWRINMohtashimSolver,
)
from allostery.quantum.quantum_walks import (
    build_ctqw_elementary_circuit_ops,
    build_mohtashim_rin_adjacency,
    compile_ctqw_qiskit_circuit,
    compile_uniform_prefix_state_prep,
    compute_ctqw_eq17_pinching,
    decompose_pauli_basis,
    estimate_ctqw_elementary_resources,
    simulate_elementary_circuit_statevector,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph
from evalpipe.models import ResidueInfo, ResolutionTier

_ELEMENTARY_GATES: frozenset[str] = frozenset({"rz", "sx", "x", "cx"})


def test_quantum_registry_and_metadata_contract() -> None:
    assert tuple(QUANTUM_SOLVER_REGISTRY) == QUANTUM_SOLVERS
    assert len(QUANTUM_SOLVERS) >= 1
    assert "ctqw_rin_mohtashim" in QUANTUM_SOLVERS
    assert QUANTUM_SOLVER_REGISTRY["ctqw_rin_mohtashim"] is CTQWRINMohtashimSolver

    solver = CTQWRINMohtashimSolver()
    assert isinstance(solver, AllostericSolver)
    meta = SolverMetadata.model_validate(solver.metadata)
    assert meta.solver_name == "ctqw_rin_mohtashim"
    assert meta.paradigm == "quantum"
    assert meta.taxonomy_group == "quantum"
    assert meta.track == "B"
    assert meta.uses_orthosteric_seed is False
    assert meta.uses_custom_graph is True
    assert meta.consumes_canonical_graph is False
    assert meta.uses_external_ml is False
    assert meta.r3_policy == "native_ca"
    assert meta.invariance_mode == "strict_deterministic"
    assert meta.quantum_execution_mode == "subspace_reference_sim"
    assert meta.hardware_tier == "5B_Early_FTQC"
    assert meta.raw_native_se3_drift == pytest.approx(0.0)
    assert meta.hardware_provenance is not None
    assert meta.hardware_provenance["opaque_multi_qubit_unitary"] is False
    for key in (
        "n_qubits",
        "n_1q_gates",
        "n_2q_gates",
        "depth_2q",
        "gate_basis",
        "data_loading_2q_gates",
        "evolution_2q_gates",
    ):
        assert key in meta.hardware_provenance


def test_multichain_overlapping_resseq_and_icodes_no_collision(
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    """Fix upstream bare-resseq collision & missing inter-chain contacts on oligomers."""
    # Two chains A and B with IDENTICAL resseq (100, 100A, 101) placed within 6 A across chains
    specs = [
        ("A", 100, "", np.array([0.0, 0.0, 0.0])),
        ("A", 100, "A", np.array([3.8, 0.0, 0.0])),
        ("A", 101, "", np.array([7.0, 1.5, 0.0])),
        ("B", 100, "", np.array([0.0, 5.2, 0.0])),
        ("B", 100, "A", np.array([3.8, 5.2, 0.0])),
        ("B", 101, "", np.array([7.0, 6.7, 0.0])),
    ]
    residues: list[ResidueInfo] = []
    ca_pts = np.vstack([p for _, _, _, p in specs])
    dmat = np.linalg.norm(ca_pts[:, None, :] - ca_pts[None, :, :], axis=-1)
    for ch, seq_id, ic, pt in specs:
        key = f"{ch}:{seq_id}{ic}"
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_id,
                ins_code=ic,
                comp="ALA",
                ca_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                cb_or_centroid_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                rsasa=0.5,
                ca_neighbors_10a=4,
            )
        )
    struct = CleanedStructure(
        pdb_id="SYN_OLIGO",
        cif_path="syn_oligo.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Overlapping resseq + icode dimer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_pts,
        cb_coords=ca_pts.copy(),
        rsasa_array=np.full(len(residues), 0.5),
        ca_neighbors_10a_array=np.full(len(residues), 4, dtype=np.int64),
        z_b_array=np.zeros(len(residues)),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", ca_pts[i])] for i in range(len(residues))],
    )
    graph = build_structural_graph(struct)
    solver = CTQWRINMohtashimSolver()
    out1 = SolverOutput.model_validate(solver.solve(struct, graph, [], seed=42))
    assert len(out1.residue_scores) == 6
    assert sum(out1.residue_scores) == pytest.approx(1.0, abs=1e-12)
    assert out1.connectivity_matrix is not None
    C1 = np.asarray(out1.connectivity_matrix, dtype=np.float64)
    # Inter-chain contacts must yield nonzero cross-chain transition probabilities
    assert float(np.max(C1[:3, 3:])) > 0.0
    assert out1.compute_breakdown is not None
    assert out1.compute_breakdown["n_qubits"] == 3
    assert out1.compute_breakdown["subspace_dim"] == 6
    assert out1.compute_breakdown["n_edges"] > 4

    # SE(3) + permutation invariance on BOTH scores AND connectivity_matrix
    x_struct, x_graph, inv_perm = se3_permute(struct, graph, seed=123)
    out2 = SolverOutput.model_validate(solver.solve(x_struct, x_graph, [], seed=42))
    s1 = np.asarray(out1.residue_scores, dtype=np.float64)
    s2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
    C2 = np.asarray(out2.connectivity_matrix, dtype=np.float64)[np.ix_(inv_perm, inv_perm)]
    assert float(np.max(np.abs(s1 - s2))) <= 1e-6
    assert float(np.max(np.abs(C1 - C2))) <= 1e-6


def test_eq17_degenerate_subspace_pinching_matches_long_time_unitary_and_is_basis_invariant() -> None:
    """Exact Eq. (17) projector pinching handles spectral degeneracies where naive Eq. (18) fails."""
    # Asymmetric-spoke C4-symmetric 8-node graph: exact 2-fold degenerate eigenvalues
    # 4 inner ring nodes (0..3) + 4 outer leaf nodes (4..7) with identical weights per symmetry orbit
    A = np.zeros((8, 8), dtype=np.float64)
    ring_w = 0.06
    spoke_w = 0.09
    diag_w = 0.02
    for i in range(4):
        j = (i + 1) % 4
        A[i, j] = A[j, i] = ring_w
        A[i, i + 4] = A[i + 4, i] = spoke_w
    A[0, 2] = A[2, 0] = diag_w
    A[1, 3] = A[3, 1] = diag_w

    scores, T_q, stats = compute_ctqw_eq17_pinching(A)
    assert stats["n_degenerate_eigenspaces"] >= 1
    assert stats["max_degeneracy"] >= 2
    assert float(np.sum(scores)) == pytest.approx(1.0, abs=1e-12)
    # By exact C4 symmetry, all 4 inner nodes must have identical score and all 4 outer nodes identical
    assert np.allclose(scores[:4], scores[0], atol=1e-12)
    assert np.allclose(scores[4:], scores[4], atol=1e-12)
    assert not math.isclose(scores[0], scores[4], rel_tol=1e-3)

    # Verify against direct unitary time-average (1/L) sum_t |<i|exp(-i A t)|psi0>|^2 over long window
    psi0 = np.full(8, 1.0 / math.sqrt(8.0), dtype=np.complex128)
    times = np.linspace(0.0, 2000.0, 800)
    accum = np.zeros(8, dtype=np.float64)
    for t_val in times:
        psi_t = expm(-1j * float(t_val) * A) @ psi0
        accum += np.abs(psi_t) ** 2
    cesaro = accum / float(len(times))
    assert float(np.max(np.abs(scores - cesaro))) < 2e-3

    # Exact permutation invariance on BOTH scores and T_q under degenerate spectrum
    rng = np.random.default_rng(77)
    perm = rng.permutation(8)
    inv_perm = np.argsort(perm)
    scores_p, T_q_p, _ = compute_ctqw_eq17_pinching(A[np.ix_(perm, perm)])
    assert float(np.max(np.abs(scores_p[inv_perm] - scores))) <= 1e-12
    assert float(np.max(np.abs(T_q_p[np.ix_(inv_perm, inv_perm)] - T_q))) <= 1e-12


def test_uniform_prefix_state_prep_exact_all_k_le_16() -> None:
    """Shukla-Vedula binary-prefix compiler prepares |psi0> to <=1e-12 in native {rz, sx, x, cx}."""
    for n in range(1, 17):
        q = max(1, math.ceil(math.log2(max(n, 2))))
        ops = compile_uniform_prefix_state_prep(n, q)
        gate_set = {op["gate"] for op in ops}
        assert gate_set <= _ELEMENTARY_GATES
        if n >= 2:
            assert "sx" in gate_set
        cx_count = sum(1 for op in ops if op["gate"] == "cx")
        assert cx_count <= 3 * q
        psi = simulate_elementary_circuit_statevector(q, ops)
        target = np.zeros(1 << q, dtype=np.complex128)
        target[:n] = 1.0 / math.sqrt(float(n))
        overlap = complex(np.vdot(target, psi))
        assert abs(overlap) == pytest.approx(1.0, abs=1e-12)
        phase = overlap / abs(overlap)
        assert float(np.max(np.abs(psi / phase - target))) <= 1e-12
        assert float(np.max(np.abs(np.abs(psi) ** 2 - np.abs(target) ** 2))) <= 1e-12

    # Exact native {rz, sx, x, cx} 1q & 2q state-prep gate accounting
    expected_native_prep = {
        2: (3, 0),
        3: (20, 1),
        156: (106, 9),
        298: (135, 11),
    }
    for n_val, (exp_1q, exp_2q) in expected_native_prep.items():
        res = estimate_ctqw_elementary_resources(
            n_val,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            trotter_steps=1,
        )
        assert res["gate_basis"] == ["rz", "sx", "x", "cx"]
        assert res["state_prep_1q_gates"] == exp_1q
        assert res["state_prep_2q_gates"] == exp_2q
        assert res["n_1q_gates"] == exp_1q
        assert res["n_2q_gates"] == exp_2q


def test_ctqw_biological_residue_ordering_eliminates_lexicographic_cx_inflation(
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    """Biological (chain, auth_seq_id, ins_code, key) ordering avoids lexicographic CX inflation."""
    from allostery._shared import canonical_permutation

    n_res = 16
    coords = _make_polypeptide_ca_coords(n_res, seed=404)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    # Build residues in scrambled order with 1- and 2-digit auth_seq_id ("A:1".."A:16")
    # so lexicographic sort puts "A:10".."A:16" before "A:2" whereas biological sort preserves 1..16
    bio_residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            ins_code="",
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=4,
        )
        for i in range(n_res)
    ]
    struct = CleanedStructure(
        pdb_id="SYN_BIO",
        cif_path="syn_bio.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Biological ordering check",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=bio_residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n_res, 0.5),
        ca_neighbors_10a_array=np.full(n_res, 4, dtype=np.int64),
        z_b_array=np.zeros(n_res),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(bio_residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n_res)],
    )
    graph = build_structural_graph(struct)
    solver = CTQWRINMohtashimSolver(trotter_steps=10)
    out = SolverOutput.model_validate(solver.solve(struct, graph, [], seed=42))
    assert out.compute_breakdown is not None

    # Compare solver's evolution_2q_gates against direct biological vs lexicographic indexing
    A_bio = build_mohtashim_rin_adjacency(dmat, cutoff_A=8.0)
    u_bio, v_bio = np.where(np.triu(A_bio > 0.0, k=1))
    res_bio = estimate_ctqw_elementary_resources(n_res, u_bio, v_bio, trotter_steps=10)

    lex_order, _ = canonical_permutation([r.key for r in bio_residues])
    A_lex = build_mohtashim_rin_adjacency(dmat[np.ix_(lex_order, lex_order)], cutoff_A=8.0)
    u_lex, v_lex = np.where(np.triu(A_lex > 0.0, k=1))
    res_lex = estimate_ctqw_elementary_resources(n_res, u_lex, v_lex, trotter_steps=10)

    assert out.compute_breakdown["evolution_2q_gates"] == res_bio["evolution_2q_gates"]
    assert res_bio["evolution_2q_gates"] < res_lex["evolution_2q_gates"]

    # Exact SE(3) + permutation invariance on scores, connectivity_matrix, AND gate counts
    x_struct, x_graph, inv_perm = se3_permute(struct, graph, seed=808)
    out_x = SolverOutput.model_validate(solver.solve(x_struct, x_graph, [], seed=42))
    assert out_x.compute_breakdown is not None
    assert out_x.compute_breakdown["evolution_2q_gates"] == out.compute_breakdown["evolution_2q_gates"]
    assert out_x.compute_breakdown["n_2q_gates"] == out.compute_breakdown["n_2q_gates"]
    s1 = np.asarray(out.residue_scores, dtype=np.float64)
    s2 = np.asarray(out_x.residue_scores, dtype=np.float64)[inv_perm]
    C1 = np.asarray(out.connectivity_matrix, dtype=np.float64)
    C2 = np.asarray(out_x.connectivity_matrix, dtype=np.float64)[np.ix_(inv_perm, inv_perm)]
    assert float(np.max(np.abs(s1 - s2))) <= 1e-12
    assert float(np.max(np.abs(C1 - C2))) <= 1e-12


def _make_polypeptide_ca_coords(n_nodes: int, seed: int) -> np.ndarray:
    """Generate realistic steric-free Cα-like 3D coordinates (3.8 A helix/turn with >=3.5 A separation)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n_nodes, dtype=np.float64)
    # Gently curved 3D helix/coil with 2.3 A radius, 1.5 A/res rise, ~3.8 A sequential spacing
    x = 2.6 * np.cos(1.7 * idx) + 0.25 * rng.normal(size=n_nodes)
    y = 2.6 * np.sin(1.7 * idx) + 0.25 * rng.normal(size=n_nodes)
    z = 1.6 * idx + 0.2 * np.sin(0.5 * idx)
    return np.column_stack([x, y, z])


@pytest.mark.parametrize(("n_nodes", "trotter_steps"), [(4, 8), (7, 12), (9, 12), (12, 16), (16, 20)])
def test_k_le_16_elementary_circuit_equivalence_to_exact_unitary(
    n_nodes: int,
    trotter_steps: int,
) -> None:
    """K <= 16 regression: elementary 1q+CX circuit matches exact e^{-i A_p t}|psi0> to <= 1e-6."""
    coords = _make_polypeptide_ca_coords(n_nodes, seed=2026 + n_nodes)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    A = build_mohtashim_rin_adjacency(dmat, cutoff_A=8.0)

    q = max(1, math.ceil(math.log2(max(n_nodes, 2))))
    dim = 1 << q
    A_pad = np.zeros((dim, dim), dtype=np.float64)
    A_pad[:n_nodes, :n_nodes] = A

    # Pauli expansion reconstructs A_pad exactly
    pauli_terms = decompose_pauli_basis(A_pad)
    assert len(pauli_terms) > 0

    t_val = 1.25
    psi0 = np.zeros(dim, dtype=np.complex128)
    psi0[:n_nodes] = 1.0 / math.sqrt(float(n_nodes))
    psi_exact = expm(-1j * t_val * A_pad) @ psi0
    probs_exact = np.abs(psi_exact) ** 2

    q_out, ops = build_ctqw_elementary_circuit_ops(A, t_val, trotter_steps=trotter_steps)
    assert q_out == q
    assert all(op["gate"] in _ELEMENTARY_GATES for op in ops)

    psi_circ = simulate_elementary_circuit_statevector(q_out, ops)
    probs_circ = np.abs(psi_circ) ** 2

    assert float(np.max(np.abs(probs_circ - probs_exact))) <= 1e-6
    if n_nodes < dim:
        assert float(np.sum(probs_circ[n_nodes:])) <= 1e-9

    # Resource breakdown sanity check
    u_idx, v_idx = np.where(np.triu(A > 0.0, k=1))
    res = estimate_ctqw_elementary_resources(n_nodes, u_idx, v_idx, trotter_steps=10)
    assert res["n_qubits"] == q
    assert res["subspace_dim"] == n_nodes
    assert res["hilbert_dim"] == dim
    assert res["opaque_multi_qubit_unitary"] is False
    assert res["n_2q_gates"] == res["data_loading_2q_gates"] + res["evolution_2q_gates"]


@pytest.mark.skipif(
    importlib.util.find_spec("qiskit") is None,
    reason="qiskit not installed in offline base environment",
)
def test_k_le_16_qiskit_and_aer_statevector_circuit_equivalence() -> None:
    """When qiskit is installed, verify elementary QuantumCircuit + Statevector/Aer parity <= 1e-6."""
    from qiskit.quantum_info import Statevector

    n_nodes = 9  # Oxytocin size (q = 4 qubits, 7 padded states)
    coords = _make_polypeptide_ca_coords(n_nodes, seed=9)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    A = build_mohtashim_rin_adjacency(dmat, cutoff_A=8.0)

    t_val = 1.25
    qc = compile_ctqw_qiskit_circuit(A, t_val, trotter_steps=24)
    # Strictly elementary 1q/CX gates — ZERO opaque unitary gates!
    assert set(qc.count_ops().keys()) <= _ELEMENTARY_GATES

    sv_qiskit = np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)
    probs_qiskit = np.abs(sv_qiskit) ** 2

    dim = 1 << qc.num_qubits
    A_pad = np.zeros((dim, dim), dtype=np.float64)
    A_pad[:n_nodes, :n_nodes] = A
    psi0 = np.zeros(dim, dtype=np.complex128)
    psi0[:n_nodes] = 1.0 / math.sqrt(float(n_nodes))
    probs_exact = np.abs(expm(-1j * t_val * A_pad) @ psi0) ** 2

    q_out, ops = build_ctqw_elementary_circuit_ops(A, t_val, trotter_steps=24)
    probs_ref = np.abs(simulate_elementary_circuit_statevector(q_out, ops)) ** 2

    assert float(np.max(np.abs(probs_qiskit - probs_ref))) <= 1e-12
    assert float(np.max(np.abs(probs_qiskit - probs_exact))) <= 1e-6

    if importlib.util.find_spec("qiskit_aer") is not None:
        from qiskit_aer import AerSimulator

        qc_aer = qc.copy()
        qc_aer.save_statevector()
        sim = AerSimulator(method="statevector")
        sv_aer = np.asarray(sim.run(qc_aer).result().get_statevector(), dtype=np.complex128)
        probs_aer = np.abs(sv_aer) ** 2
        assert float(np.max(np.abs(probs_aer - probs_exact))) <= 1e-6


def test_ctqw_rin_mohtashim_r3_native_parity_and_invariance(
    make_synthetic_protein: Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]],
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    struct, graph, ortho = make_synthetic_protein(n_res=20)
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=0.5)

    solver = CTQWRINMohtashimSolver()
    out_r1 = SolverOutput.model_validate(solver.solve(struct, graph, ortho, seed=42))
    out_r3 = SolverOutput.model_validate(solver.solve(r3_struct, r3_graph, ortho, seed=42))

    # Cα-only native: R1 and R3 outputs must be bit-for-bit identical
    assert np.allclose(out_r1.residue_scores, out_r3.residue_scores, atol=1e-12)
    assert out_r1.connectivity_matrix is not None and out_r3.connectivity_matrix is not None
    assert np.allclose(out_r1.connectivity_matrix, out_r3.connectivity_matrix, atol=1e-12)

    # SE(3) + permutation invariance on R3
    x_r3, x_r3_graph, inv_perm = se3_permute(r3_struct, r3_graph, seed=55)
    out_x = SolverOutput.model_validate(solver.solve(x_r3, x_r3_graph, ortho, seed=42))
    s1 = np.asarray(out_r3.residue_scores, dtype=np.float64)
    s2 = np.asarray(out_x.residue_scores, dtype=np.float64)[inv_perm]
    C1 = np.asarray(out_r3.connectivity_matrix, dtype=np.float64)
    C2 = np.asarray(out_x.connectivity_matrix, dtype=np.float64)[np.ix_(inv_perm, inv_perm)]
    assert float(np.max(np.abs(s1 - s2))) <= 1e-6
    assert float(np.max(np.abs(C1 - C2))) <= 1e-6


@pytest.mark.requires_structures
def test_tier1_dev_ctqw_rin_mohtashim_integration(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    struct, graph, ortho = reference_structure_r1
    solver = CTQWRINMohtashimSolver()
    out1 = SolverOutput.model_validate(solver.solve(struct, graph, ortho, seed=42))
    s1 = np.asarray(out1.residue_scores, dtype=np.float64)
    C1 = np.asarray(out1.connectivity_matrix, dtype=np.float64)
    assert len(s1) == len(struct.residues)
    assert float(np.std(s1)) > 0.0
    assert out1.compute_breakdown is not None
    assert out1.compute_breakdown["subspace_dim"] == len(struct.residues)
    assert out1.compute_breakdown["n_qubits"] == math.ceil(math.log2(len(struct.residues)))

    x_struct, x_graph, inv_perm = se3_permute(struct, graph, seed=99)
    out2 = SolverOutput.model_validate(solver.solve(x_struct, x_graph, ortho, seed=42))
    s2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
    C2 = np.asarray(out2.connectivity_matrix, dtype=np.float64)[np.ix_(inv_perm, inv_perm)]
    assert float(np.max(np.abs(s1 - s2))) <= 1e-6
    assert float(np.max(np.abs(C1 - C2))) <= 1e-6


def test_decompose_pauli_basis_handles_1x1_and_validates_square_2d_shape() -> None:
    """1x1 (q=0) Pauli expansion works cleanly and non-square/non-2D inputs raise ValueError."""
    assert decompose_pauli_basis(np.array([[2.5]])) == [("", 2.5)]
    assert decompose_pauli_basis(np.array([[-1.25 + 0.0j]])) == [("", -1.25)]
    assert decompose_pauli_basis(np.array([[0.0]])) == []
    assert decompose_pauli_basis(np.array([[1e-16]]), tol=1e-13) == []

    for bad in (np.zeros((2, 4)), np.zeros((4, 2)), np.zeros((4,)), np.zeros((2, 2, 2))):
        with pytest.raises(ValueError, match="square 2D"):
            decompose_pauli_basis(bad)

    with pytest.raises(ValueError, match="power of 2"):
        decompose_pauli_basis(np.zeros((0, 0)))
    with pytest.raises(ValueError, match="power of 2"):
        decompose_pauli_basis(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="q <= 5"):
        decompose_pauli_basis(np.zeros((64, 64)))


def test_ctqw_matrix_helpers_reject_non_square_or_non_2d_inputs() -> None:
    """CTQW matrix helpers validate 2D square shape instead of broadcasting or raising IndexError."""
    bad_inputs = (
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array(1.0),
        np.zeros((2, 4)),
        np.zeros((4, 2)),
        np.zeros((2, 2, 2)),
    )
    for bad in bad_inputs:
        with pytest.raises(ValueError, match="square 2D"):
            build_ctqw_elementary_circuit_ops(bad, t=1.0, trotter_steps=1)
        with pytest.raises(ValueError, match="square 2D"):
            build_mohtashim_rin_adjacency(bad)
        with pytest.raises(ValueError, match="square 2D"):
            compute_ctqw_eq17_pinching(bad)

    with pytest.raises(ValueError, match="1 <= n <= 16"):
        build_ctqw_elementary_circuit_ops(np.zeros((0, 0)), t=1.0)
    with pytest.raises(ValueError, match="1 <= n <= 16"):
        build_ctqw_elementary_circuit_ops(np.zeros((17, 17)), t=1.0)

    # Empty 2D (0, 0) matrices still work cleanly for adjacency and Eq. (17) pinching
    assert build_mohtashim_rin_adjacency(np.zeros((0, 0))).shape == (0, 0)
    scores_0, T_q_0, stats_0 = compute_ctqw_eq17_pinching(np.zeros((0, 0)))
    assert scores_0.shape == (0,) and T_q_0.shape == (0, 0) and stats_0["max_degeneracy"] == 0
