"""Unit and Layer-B fidelity tests for ``allostery.dl.geometric_gnn`` (3D GNN solvers).

Offline tests verify registry completeness, metadata honesty, leakage-clean target
declarations, tensor/parser invariants, multi-chain mapping, and R3 rejection without
requiring external checkpoints or mmCIF downloads (runs in ``make check-ci``).
Real-model tests are marked ``@pytest.mark.requires_structures``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from allostery._learned_shared import (
    REPO_ROOT,
    degrade_structure_to_r3,
    measure_raw_vs_canonical_se3_drift,
    ml_env_python,
)
from allostery.dl import DEEP_LEARNING_SOLVER_REGISTRY, DEEP_LEARNING_SOLVERS
from allostery.dl.geometric_gnn import (
    PESTO_LIGAND_CHANNEL,
    GrASPSolver,
    PeSToSolver,
    PocketMinerSolver,
    UniSite3DSolver,
    VNEGNNSolver,
    aggregate_grasp_surface_probs_to_residues,
    build_pocketminer_backbone_tensors,
    extract_pesto_ligand_scores,
    group_chains_for_vnegnn,
)
from allostery.interface import AllostericSolver
from evalpipe.hygiene import CleanedStructure, build_structural_graph, load_and_clean_structure
from evalpipe.models import ResidueInfo, ResolutionTier, format_residue_key


def _make_synthetic_structure(
    *,
    r3_ca_only: bool = False,
    multichain: bool = False,
) -> CleanedStructure:
    """Create a small deterministic synthetic CleanedStructure for offline unit tests."""
    specs = [
        ("A", 10, "ALA", np.array([0.0, 0.0, 0.0])),
        ("A", 11, "GLY", np.array([3.8, 0.2, 0.1])),
        ("A", 12, "SER", np.array([7.5, -0.3, 0.5])),
    ]
    if multichain:
        specs.extend(
            [
                ("B", 10, "LEU", np.array([0.0, 10.0, 0.0])),
                ("B", 11, "ASP", np.array([3.8, 10.2, 0.1])),
            ]
        )

    residues: list[ResidueInfo] = []
    ca_coords: list[np.ndarray] = []
    cb_coords: list[np.ndarray] = []
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []

    for chain, seq_id, comp, ca in specs:
        key = format_residue_key(chain, seq_id, "")
        cb = ca + np.array([0.0, 1.5, 0.0])
        residues.append(
            ResidueInfo(
                key=key,
                chain=chain,
                auth_seq_id=seq_id,
                ins_code="",
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(cb[0]), float(cb[1]), float(cb[2])),
            )
        )
        ca_coords.append(ca)
        cb_coords.append(cb)
        if r3_ca_only:
            heavy_atoms_by_idx.append([("CA", "C", ca.copy())])
        else:
            heavy_atoms_by_idx.append(
                [
                    ("N", "N", ca + np.array([-1.2, 0.3, 0.0])),
                    ("CA", "C", ca.copy()),
                    ("C", "C", ca + np.array([1.2, -0.2, 0.1])),
                    ("O", "O", ca + np.array([1.5, -1.1, 0.2])),
                    ("CB", "C", cb.copy()),
                ]
            )

    ca_arr = np.asarray(ca_coords, dtype=np.float64)
    cb_arr = np.asarray(cb_coords, dtype=np.float64)
    dmat = cdist(ca_arr, ca_arr)
    n = len(residues)
    return CleanedStructure(
        pdb_id="SYNTH",
        cif_path="synthetic.cif",
        chains=sorted({r.chain for r in residues}),
        method="X-RAY DIFFRACTION",
        resolution_A=1.8 if not r3_ca_only else 4.2,
        title="Synthetic test protein",
        resolution_tier=ResolutionTier.R3 if r3_ca_only else ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_arr,
        cb_coords=cb_arr,
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=(dmat < 10.0).sum(axis=1).astype(np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )


# ---------------------------------------------------------------------------
# Offline metadata & contract tests (run in make check-ci)
# ---------------------------------------------------------------------------


def test_deep_learning_registry_completeness() -> None:
    assert tuple(DEEP_LEARNING_SOLVER_REGISTRY) == DEEP_LEARNING_SOLVERS
    assert len(DEEP_LEARNING_SOLVER_REGISTRY) == 13
    for name in ("pocketminer", "pesto", "grasp", "vn_egnn", "unisite_3d", "af2bind"):
        assert name in DEEP_LEARNING_SOLVER_REGISTRY


@pytest.mark.parametrize(
    ("cls", "expected_name", "expected_source", "expected_r3", "expected_r3_policy"),
    [
        (PocketMinerSolver, "pocketminer", "MD_Trajectory_Labels", False, "unsupported"),
        (PeSToSolver, "pesto", "BioLiP_PDB_114k", False, "unsupported"),
        (GrASPSolver, "grasp", "Crystal_Holo_scPDB2017", False, "unsupported"),
        (VNEGNNSolver, "vn_egnn", "Crystal_Holo_scPDB2017", True, "native_ca"),
        (UniSite3DSolver, "unisite_3d", "UniSite_DS_UniProt_CrossStructure", False, "unsupported"),
    ],
)
def test_geometric_gnn_solver_metadata_contract(
    cls: type[AllostericSolver],
    expected_name: str,
    expected_source: str,
    expected_r3: bool,
    expected_r3_policy: str,
) -> None:
    solver = cls()
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == expected_name
    assert meta.paradigm == "ml_dl"
    assert meta.taxonomy_group == "deep_learning"
    assert meta.track == "B"
    assert meta.uses_external_ml is True
    assert meta.uses_custom_graph is True
    assert meta.uses_orthosteric_seed is False
    assert meta.training_source == expected_source
    assert meta.r3_policy == expected_r3_policy
    assert meta.hyperparameters["R3_ca_compatible"] is expected_r3
    assert "checkpoint_sha256" in meta.hyperparameters
    assert isinstance(meta.hyperparameters["checkpoint_sha256"], dict)
    assert len(meta.hyperparameters["checkpoint_sha256"]) >= 1


def test_pocketminer_backbone_tensors_units_and_r3_fallback() -> None:
    struct_r1 = _make_synthetic_structure(r3_ca_only=False)
    x_nm, seq_ids, mask, order = build_pocketminer_backbone_tensors(struct_r1)
    assert x_nm.shape == (1, 3, 4, 3)
    assert seq_ids.shape == (1, 3)
    assert mask.shape == (1, 3)
    assert np.all(mask == 1.0)
    assert order == [0, 1, 2]
    # Verify Angstrom -> nanometer conversion on CA (slot 1)
    np.testing.assert_allclose(x_nm[0, 1, 1, :], struct_r1.ca_coords[1] / 10.0, atol=1e-6)

    # R3 Cα-only: N/C/O slots safely fall back to CA with finite mask=1
    struct_r3 = _make_synthetic_structure(r3_ca_only=True)
    x_r3, _, mask_r3, _ = build_pocketminer_backbone_tensors(struct_r3)
    assert np.all(np.isfinite(x_r3))
    assert np.all(mask_r3 == 1.0)
    for slot in (0, 2, 3):
        np.testing.assert_allclose(x_r3[0, :, slot, :], x_r3[0, :, 1, :], atol=1e-7)


def test_extract_pesto_ligand_scores_sink_stripping() -> None:
    rng = np.random.default_rng(7)
    probs_exact = rng.uniform(0.0, 1.0, size=(5, 5))
    out_exact = extract_pesto_ligand_scores(probs_exact, expected_n_residues=5)
    np.testing.assert_allclose(out_exact, probs_exact[:, PESTO_LIGAND_CHANNEL])

    # Trailing sink row (N_res + 1) stripped cleanly
    probs_with_sink = np.vstack([probs_exact, np.full((1, 5), 0.99)])
    out_stripped = extract_pesto_ligand_scores(probs_with_sink, expected_n_residues=5)
    np.testing.assert_allclose(out_stripped, probs_exact[:, PESTO_LIGAND_CHANNEL])

    with pytest.raises(ValueError, match="mismatch"):
        extract_pesto_ligand_scores(probs_exact, expected_n_residues=3)

    bad = probs_exact.copy()
    bad[0, PESTO_LIGAND_CHANNEL] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        extract_pesto_ligand_scores(bad, expected_n_residues=5)


def test_aggregate_grasp_surface_probs_multichain_collision_free() -> None:
    struct = _make_synthetic_structure(multichain=True)
    all_coords = []
    for atoms in struct.heavy_atoms_by_idx:
        for _an, _el, xyz in atoms:
            all_coords.append(xyz)
    coords_arr = np.vstack(all_coords)

    surf_idx = np.array([0, 4, 15], dtype=np.int64)
    surf_probs = np.array([0.25, 0.82, 0.61], dtype=np.float64)

    res_scores = aggregate_grasp_surface_probs_to_residues(
        coords_arr, surf_idx, surf_probs, struct
    )
    assert res_scores.shape == (5,)
    assert res_scores[0] == pytest.approx(0.82)
    assert res_scores[1] == pytest.approx(0.0)
    assert res_scores[3] == pytest.approx(0.61)


def test_group_chains_for_vnegnn_multichain() -> None:
    struct = _make_synthetic_structure(multichain=True)
    chains, ca_coords, order = group_chains_for_vnegnn(struct, canonical_order=True)
    assert len(chains) == 2
    assert chains[0][0] == "A" and chains[0][1] == "AGS"
    assert chains[1][0] == "B" and chains[1][1] == "LD"
    assert ca_coords.shape == (5, 3)
    assert order == [0, 1, 2, 3, 4]


def test_vnegnn_raw_seg_logits_no_float32_sigmoid_underflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: extreme negative DiceLoss seg_logits must NOT underflow to 0.0."""
    import subprocess

    from allostery.dl import geometric_gnn as ggnn

    # Verify worker script emits raw seg_logits without float32 torch.sigmoid underflow
    assert "torch.sigmoid(seg_logits" not in ggnn._VNEGNN_WORKER_SCRIPT

    struct = _make_synthetic_structure(r3_ca_only=False)
    graph = build_structural_graph(struct)
    extreme_logits = np.array([-450.0, -200.0, 10.0], dtype=np.float64)

    def _fake_run_script(
        python_exe: object,
        script_source: str,
        tmpdir: object,
        *,
        env: object,
        timeout: float | None = None,
        label: str,
    ) -> subprocess.CompletedProcess[str]:
        del python_exe, script_source, env, timeout, label
        np.savez(
            REPO_ROOT / str(tmpdir) / "vnegnn_out.npz",
            seg_logits=extreme_logits,
            seg_probs=extreme_logits,
            vn_conf=np.full(8, 0.5, dtype=np.float64),
        )
        return subprocess.CompletedProcess(["python"], 0, "", "")

    monkeypatch.setattr(ggnn, "_run_subprocess_script", _fake_run_script)
    out = VNEGNNSolver().solve(struct, graph, [], seed=42)
    scores = np.asarray(out.residue_scores, dtype=np.float64)
    assert scores.tolist() == pytest.approx([-450.0, -200.0, 10.0])
    assert scores[0] != 0.0 and scores[1] != 0.0
    assert scores[0] < scores[1] < scores[2]
    assert float(np.ptp(scores)) > 400.0


def test_all_atom_solvers_reject_r3_cleanly_offline() -> None:
    struct_r3 = _make_synthetic_structure(r3_ca_only=True)
    graph_r3 = build_structural_graph(struct_r3)
    with pytest.raises(RuntimeError, match="all-atom"):
        PeSToSolver().solve(struct_r3, graph_r3, [], seed=42)
    with pytest.raises(RuntimeError, match="all-atom"):
        GrASPSolver().solve(struct_r3, graph_r3, [], seed=42)


# ---------------------------------------------------------------------------
# Real-model Layer B & SE(3) invariance tests (require local structures + envs)
# ---------------------------------------------------------------------------


def _load_1btl_or_skip() -> CleanedStructure:
    cif = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
    if not cif.exists():
        pytest.skip("Layer B 1BTL.cif not present locally")
    return load_and_clean_structure(cif)


@pytest.mark.requires_structures
@pytest.mark.parametrize(
    ("cls", "env_name", "r3_ok"),
    [
        (PocketMinerSolver, "ml_tf2", False),
        (PeSToSolver, "ml_torch", False),
        (GrASPSolver, "ml_torch", False),
        (VNEGNNSolver, "ml_torch", True),
    ],
)
def test_geometric_gnn_real_model_1btl_se3_and_r3(
    cls: type[AllostericSolver],
    env_name: str,
    r3_ok: bool,
) -> None:
    if not ml_env_python(env_name).exists():
        pytest.skip(f"ML environment {env_name} not provisioned")

    struct = _load_1btl_or_skip()
    graph = build_structural_graph(struct)

    raw_solver = cls(canonicalize_se3=False)
    canon_solver = cls(canonicalize_se3=True)

    out = canon_solver.solve(struct, graph, [], seed=42)
    arr = np.asarray(out.residue_scores, dtype=np.float64)
    assert arr.shape == (len(struct.residues),)
    assert np.all(np.isfinite(arr))
    assert float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0
    assert float(np.std(arr)) > 1e-3

    drift = measure_raw_vs_canonical_se3_drift(
        lambda st: raw_solver.solve(st, graph, [], seed=42),
        lambda st: canon_solver.solve(st, graph, [], seed=42),
        struct,
        seed=42,
    )
    assert drift["canonical_passed"] is True
    assert drift["canonicalized_se3_drift"] <= 1e-6

    struct_r3, graph_r3 = degrade_structure_to_r3(struct)
    if r3_ok:
        r3_out = canon_solver.solve(struct_r3, graph_r3, [], seed=42)
        r3_arr = np.asarray(r3_out.residue_scores, dtype=np.float64)
        assert r3_arr.shape == (len(struct.residues),)
        assert np.all(np.isfinite(r3_arr))
    else:
        with pytest.raises(RuntimeError):
            canon_solver.solve(struct_r3, graph_r3, [], seed=42)
