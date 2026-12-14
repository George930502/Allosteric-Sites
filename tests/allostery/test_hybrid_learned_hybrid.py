"""Unit and integration tests for allostery.hybrid.learned_hybrid.

Mirrors ``src/allostery/hybrid/learned_hybrid.py`` 1-to-1, testing all 5 active
learned-hybrid solvers (``AlloPredSolver``, ``DeepPocketSolver``, ``MEFAlloSiteSolver``,
``DeepAlloSolver``, ``IFSiteSolver``) and the ``HYBRID_SOLVER_REGISTRY``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._learned_shared import (
    REPO_ROOT,
    apply_se3_permutation,
    degrade_structure_to_r3,
    measure_raw_vs_canonical_se3_drift,
    ml_env_python,
    ml_tool_path,
)
from allostery.classical import CLASSICAL_SOLVER_REGISTRY
from allostery.hybrid import (
    ALL_HYBRID_SOLVERS,
    HYBRID_ACTIVE_SOLVERS,
    HYBRID_SOLVER_REGISTRY,
)
from allostery.hybrid.classical_hybrid import write_sequential_cleaned_pdb
from allostery.hybrid.learned_hybrid import (
    AlloPredSolver,
    DeepAlloSolver,
    DeepPocketSolver,
    IFSiteSolver,
    MEFAlloSiteSolver,
    build_backbone_coords_per_chain,
    deterministic_fpocket_volume,
    map_allopred_pocket_scores,
    parse_deeppocket_payload,
    parse_fpocket_19_features,
    parse_fpocket_pocket_residues,
    parse_mef_allosite_payload,
    project_pocket_scores_to_residues,
)
from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.models import ResidueInfo, ResolutionTier


def _make_synthetic_structure(
    n_residues: int = 12,
    *,
    tier: ResolutionTier = ResolutionTier.R1,
    chain_id: str = "AAA",
) -> tuple[CleanedStructure, GraphBundle]:
    """Build a deterministic synthetic helical protein structure + GraphBundle."""
    residues: list[ResidueInfo] = []
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    ca_list: list[np.ndarray] = []
    cb_list: list[np.ndarray] = []

    comps = ["ALA", "LEU", "VAL", "PHE", "GLU", "LYS", "ASP", "ARG", "SER", "THR", "TYR", "TRP"]
    for i in range(n_residues):
        theta = i * 1.75
        ca = np.array([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * i], dtype=np.float64)
        cb = ca + np.array([1.2 * np.cos(theta), 1.2 * np.sin(theta), 0.2], dtype=np.float64)
        n_atom = ca + np.array([-0.7, 0.4, -0.5], dtype=np.float64)
        c_atom = ca + np.array([0.7, -0.4, 0.5], dtype=np.float64)
        o_atom = c_atom + np.array([0.0, 0.9, 0.3], dtype=np.float64)
        comp = comps[i % len(comps)]
        key = f"{chain_id}:{i + 10}"
        residues.append(
            ResidueInfo(
                key=key,
                chain=chain_id,
                auth_seq_id=i + 10,
                ins_code="",
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(cb[0]), float(cb[1]), float(cb[2])),
                rsasa=0.4,
                ca_neighbors_10a=4,
            )
        )
        ca_list.append(ca)
        cb_list.append(cb)
        if tier == ResolutionTier.R3:
            heavy_atoms_by_idx.append([("CA", "C", ca)])
        else:
            heavy_atoms_by_idx.append(
                [
                    ("N", "N", n_atom),
                    ("CA", "C", ca),
                    ("C", "C", c_atom),
                    ("O", "O", o_atom),
                    ("CB", "C", cb),
                ]
            )

    ca_coords = np.vstack(ca_list)
    cb_coords = np.vstack(cb_list)
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_dmat = np.sqrt(np.sum(diff * diff, axis=-1))

    struct = CleanedStructure(
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=[chain_id],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8 if tier != ResolutionTier.R3 else 5.0,
        title="Synthetic test helix",
        resolution_tier=tier,
        b_factor_valid=tier != ResolutionTier.R3,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=np.full(n_residues, 0.4, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n_residues, 4, dtype=np.int64),
        z_b_array=np.zeros(n_residues, dtype=np.float64),
        ca_dmat=ca_dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )
    graph = build_structural_graph(struct)
    return struct, graph


def _make_two_chain_structure(*, r3_ca_only: bool = False) -> tuple[CleanedStructure, GraphBundle]:
    specs = [
        ("B", 10, "", "ALA", np.array([0.0, 0.0, 0.0])),
        ("B", 11, "", "MSE", np.array([3.8, 0.4, 0.1])),
        ("A", 5, "", "SER", np.array([10.0, 2.0, -1.0])),
        ("A", 6, "", "TPO", np.array([13.6, 3.1, -0.4])),
        ("A", 7, "", "SEC", np.array([17.1, 1.9, 0.5])),
        ("A", 8, "", "GLY", np.array([20.5, 3.4, 1.2])),
    ]
    residues: list[ResidueInfo] = []
    heavy_atoms: list[list[tuple[str, str, np.ndarray]]] = []
    ca_coords = np.zeros((len(specs), 3), dtype=np.float64)

    for i, (ch, seq_id, icode, comp, ca) in enumerate(specs):
        key = f"{ch}:{seq_id}{icode}"
        ca_coords[i] = ca
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_id,
                ins_code=icode,
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                rsasa=0.5,
                ca_neighbors_10a=2,
                z_b=0.0,
            )
        )
        if r3_ca_only:
            heavy_atoms.append([("CA", "C", ca.copy())])
        else:
            heavy_atoms.append(
                [
                    ("N", "N", ca + np.array([-1.2, 0.8, 0.0])),
                    ("CA", "C", ca.copy()),
                    ("C", "C", ca + np.array([1.3, -0.7, 0.2])),
                    ("O", "O", ca + np.array([1.8, -1.7, 0.4])),
                ]
            )

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    n = len(specs)
    struct = CleanedStructure(
        pdb_id="SYN2",
        cif_path="synthetic.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic two-chain protein",
        resolution_tier=ResolutionTier.R3 if r3_ca_only else ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=ca_coords.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 2, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms,
    )
    return struct, build_structural_graph(struct)


# ---------------------------------------------------------------------------
# Offline registry & metadata contract tests
# ---------------------------------------------------------------------------


def test_hybrid_registry_and_metadata_contracts() -> None:
    expected_active = (
        "essa_fpocket",
        "apop",
        "bio3d_nma_cna",
        "allopred",
        "deeppocket",
        "mef_allosite",
        "deepallo",
        "ifsite",
    )
    assert expected_active == HYBRID_ACTIVE_SOLVERS
    assert expected_active == ALL_HYBRID_SOLVERS
    assert tuple(HYBRID_SOLVER_REGISTRY) == expected_active
    assert "bio3d_nma_cna" not in CLASSICAL_SOLVER_REGISTRY

    ap = AlloPredSolver()
    dp = DeepPocketSolver()
    mef = MEFAlloSiteSolver()
    da = DeepAlloSolver()
    ifs = IFSiteSolver()

    for solver, expected_subtype in (
        (ap, "H-CM"),
        (dp, "H-CD"),
        (mef, "H-MD"),
        (da, "H-MD"),
        (ifs, "H-MD"),
    ):
        assert isinstance(solver, AllostericSolver)
        assert solver.metadata.paradigm == "hybrid_prior"
        assert solver.metadata.taxonomy_group == "hybrid"
        assert solver.metadata.hybrid_subtype == expected_subtype
        assert solver.metadata.track == "B"
        assert solver.metadata.uses_custom_graph is True
        assert solver.metadata.uses_external_ml is True
        assert solver.metadata.r3_policy == "unsupported"

    assert ap.metadata.solver_name == "allopred"
    assert ap.metadata.family == "physics_ml_hybrid"
    assert ap.metadata.uses_orthosteric_seed is True
    assert ap.metadata.training_source == "Crystal_Holo_ASD"
    assert ap.metadata.leakage_clean_targets is not None

    assert dp.metadata.solver_name == "deeppocket"
    assert dp.metadata.uses_orthosteric_seed is False
    assert dp.metadata.uses_se3_canonicalization is True
    assert dp._timeout_sec == pytest.approx(900.0)

    assert mef.metadata.solver_name == "mef_allosite"
    assert mef.metadata.uses_orthosteric_seed is False
    assert mef.metadata.uses_se3_canonicalization is True
    assert mef.metadata.hyperparameters["n_ensemble_models"] == 12
    assert mef._timeout_sec == pytest.approx(900.0)

    assert da.metadata.solver_name == "deepallo"
    assert da.metadata.uses_orthosteric_seed is False
    assert da.metadata.training_source == "ASD2023_ProtBert_BFD_AutoGluon"
    assert "btaf294" in da.metadata.hyperparameters["citation"]
    assert da.metadata.leakage_clean_targets is not None

    assert ifs.metadata.solver_name == "ifsite"
    assert ifs.metadata.uses_orthosteric_seed is False
    assert ifs.metadata.training_source == "Inverse_Folding_ESM_IF1_BindingMOAD_LightGBM"
    assert "s13321-024-00821-4" in ifs.metadata.hyperparameters["citation"]
    assert "multi_chain_continuous_adaptation" in ifs.metadata.hyperparameters
    assert ifs.metadata.leakage_clean_targets is not None


def test_deeppocket_and_mef_allosite_r3_and_offline_parsers(tmp_path: Path) -> None:
    r3_struct, r3_graph = _make_synthetic_structure(n_residues=6, tier=ResolutionTier.R3, chain_id="A")
    with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2"):
        DeepPocketSolver().solve(r3_struct, r3_graph, [])
    with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2"):
        MEFAlloSiteSolver().solve(r3_struct, r3_graph, [])

    r1_struct, _ = _make_synthetic_structure(n_residues=6, tier=ResolutionTier.R1, chain_id="A")
    rmap = write_sequential_cleaned_pdb(r1_struct, tmp_path / "syn.pdb")

    dp_payload = {
        "n_pockets": 2,
        "pockets": [
            {
                "rank": 1,
                "pocket_id": 2,
                "probability": 0.85,
                "segmented_residues": [["A", 1], ["A", 2]],
                "fpocket_residues": [["A", 1]],
            },
            {
                "rank": 2,
                "pocket_id": 1,
                "probability": 0.30,
                "segmented_residues": [],
                "fpocket_residues": [["A", 2], ["A", 5]],
            },
        ],
    }
    dp_scores = parse_deeppocket_payload(dp_payload, rmap, len(r1_struct.residues))
    assert np.all(np.isfinite(dp_scores))
    assert dp_scores[rmap[0]["idx"]] == pytest.approx(0.85)
    assert dp_scores[rmap[1]["idx"]] == pytest.approx(0.85)  # max across pockets
    assert dp_scores[rmap[4]["idx"]] == pytest.approx(0.30)  # fallback to fpocket_residues
    assert dp_scores[rmap[3]["idx"]] == pytest.approx(0.0)

    mef_payload = {
        "n_pockets": 2,
        "pockets": [
            {"pocket_id": 1, "probability": 0.72, "residues": [["A", 3], ["A", 4]]},
            {"pocket_id": 2, "probability": 0.25, "residues": [["A", 4], ["A", 6]]},
        ],
    }
    mef_scores = parse_mef_allosite_payload(mef_payload, rmap, len(r1_struct.residues))
    assert np.all(np.isfinite(mef_scores))
    assert mef_scores[rmap[2]["idx"]] == pytest.approx(0.72)
    assert mef_scores[rmap[3]["idx"]] == pytest.approx(0.72)
    assert mef_scores[rmap[5]["idx"]] == pytest.approx(0.25)
    assert mef_scores[rmap[0]["idx"]] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Offline unit tests: AlloPred, DeepAllo, IFSite
# ---------------------------------------------------------------------------


def test_allopred_r3_rejection_empty_seed_and_mapping() -> None:
    r3_struct, r3_graph = _make_synthetic_structure(n_residues=8, tier=ResolutionTier.R3, chain_id="A")
    with pytest.raises(RuntimeError, match="Tier R3"):
        AlloPredSolver().solve(r3_struct, r3_graph, ["A:10"])

    r1_struct, r1_graph = _make_synthetic_structure(n_residues=8, tier=ResolutionTier.R1, chain_id="A")
    out = AlloPredSolver().solve(r1_struct, r1_graph, [])
    validated = SolverOutput.model_validate(out)
    assert validated.residue_scores == [0.0] * 8

    pos = map_allopred_pocket_scores([0.95, 0.40], [[0, 1], [1, 2]], 5)
    assert pos[0] == pytest.approx(0.95)
    assert pos[1] == pytest.approx(0.95)
    assert pos[2] == pytest.approx(0.40)
    assert pos[3] == pytest.approx(0.0)
    assert pos[4] == pytest.approx(0.0)

    neg = map_allopred_pocket_scores([0.20, -0.50], [[0], [2]], 4)
    assert neg[0] == pytest.approx(0.20)
    assert neg[2] == pytest.approx(-0.50)
    assert neg[1] < neg[2]
    assert neg[3] < neg[2]

    empty = map_allopred_pocket_scores([], [], 4)
    assert np.allclose(empty, 0.0)
    with pytest.raises(ValueError, match="must match"):
        map_allopred_pocket_scores([0.5], [[0], [1]], 4)


def test_deepallo_helpers_and_r3_rejection() -> None:
    sample_info = (
        "Pocket 1 :\n"
        "\tScore : \t0.222\n"
        "\tDruggability Score : \t0.221\n"
        "\tNumber of Alpha Spheres : \t68\n"
        "\tTotal SASA : \t180.5\n"
        "\tPolar SASA : \t90.1\n"
        "\tApolar SASA : \t90.4\n"
        "\tVolume : \t684.7\n"
        "\tMean local hydrophobic density : \t22.5\n"
        "\tMean alpha sphere radius : \t3.9\n"
        "\tMean alp. sph. solvent access : \t0.45\n"
        "\tApolar alpha sphere proportion : \t0.51\n"
        "\tHydrophobicity score: \t12.3\n"
        "\tVolume score: \t3.4\n"
        "\tPolarity score: \t8\n"
        "\tCharge score : \t1\n"
        "\tProportion of polar atoms: \t40.0\n"
        "\tAlpha sphere density : \t6.1\n"
        "\tCent. of mass - Alpha Sphere max dist: \t14.2\n"
        "\tFlexibility : \t0.0\n"
        "\n"
    )
    feats = parse_fpocket_19_features(sample_info)
    assert len(feats) == 1 and len(feats[0]) == 19
    assert feats[0][0] == pytest.approx(0.222)
    assert feats[0][6] == pytest.approx(684.7)

    pocket_pdb = (
        "ATOM      1  N   SER A   5      10.000   2.000  -1.000  1.00  0.00           N  \n"
        "ATOM      2  CA  SER A   5      11.000   2.000  -1.000  1.00  0.00           C  \n"
        "ATOM      3  CA  ALA B  10       0.000   0.000   0.000  1.00  0.00           C  \n"
    )
    lookup = {("A", 5, ""): 2, ("B", 10, ""): 0}
    assert parse_fpocket_pocket_residues(pocket_pdb, lookup) == [0, 2]

    scores = project_pocket_scores_to_residues(6, [0.15, 0.72, float("nan")], [[0, 2], [2, 3], [4]])
    assert scores.tolist() == pytest.approx([0.15, 0.0, 0.72, 0.72, 0.0, 0.0])

    pqr_a = (
        "ATOM      1  STP STP     1       0.000   0.000   0.000  0.00  4.60\n"
        "ATOM      2  STP STP     1       2.000   0.000   0.000  0.00  4.60\n"
    )
    pqr_b = (
        "ATOM      2  STP STP     1       2.000   0.000   0.000  0.00  4.60\n"
        "ATOM      1  STP STP     1       0.000   0.000   0.000  0.00  4.60\n"
    )
    vol_a = deterministic_fpocket_volume(pqr_a, n_samples=10_000, seed=42)
    vol_b = deterministic_fpocket_volume(pqr_b, n_samples=10_000, seed=42)
    assert vol_a == vol_b and vol_a > 100.0
    assert deterministic_fpocket_volume("") == 0.0

    s_r3, g_r3 = _make_two_chain_structure(r3_ca_only=True)
    with pytest.raises(RuntimeError, match="R3"):
        DeepAlloSolver().solve(s_r3, g_r3, [], seed=42)


def test_ifsite_backbone_coords_and_r3_rejection() -> None:
    s_r1, _ = _make_two_chain_structure(r3_ca_only=False)
    chains_r1 = build_backbone_coords_per_chain(s_r1)
    assert len(chains_r1) == 2
    assert all(not c["used_virtual_nc"] for c in chains_r1)
    assert np.asarray(chains_r1[0]["coords"]).shape == (4, 3, 3)

    s_r3, g_r3 = _make_two_chain_structure(r3_ca_only=True)
    chains_r3 = build_backbone_coords_per_chain(s_r3)
    assert all(c["used_virtual_nc"] for c in chains_r3)
    c_a = np.asarray(chains_r3[0]["coords"], dtype=np.float64)
    assert np.all(np.isfinite(c_a))
    assert np.allclose(np.linalg.norm(c_a[:, 0, :] - c_a[:, 1, :], axis=-1), 1.458, atol=1e-4)
    assert np.allclose(np.linalg.norm(c_a[:, 2, :] - c_a[:, 1, :], axis=-1), 1.525, atol=1e-4)

    s_r3_rot, _, _ = apply_se3_permutation(s_r3, seed=123)
    c_a_rot = np.asarray(build_backbone_coords_per_chain(s_r3_rot)[0]["coords"], dtype=np.float64)
    d_orig = np.linalg.norm(c_a.reshape(-1, 3)[:, None, :] - c_a.reshape(-1, 3)[None, :, :], axis=-1)
    d_rot = np.linalg.norm(c_a_rot.reshape(-1, 3)[:, None, :] - c_a_rot.reshape(-1, 3)[None, :, :], axis=-1)
    assert float(np.max(np.abs(d_orig - d_rot))) < 1e-4

    with pytest.raises(RuntimeError, match="R3"):
        IFSiteSolver().solve(s_r3, g_r3, [], seed=42)


# ---------------------------------------------------------------------------
# Structure-dependent real-model integration tests
# ---------------------------------------------------------------------------


def _load_1btl() -> tuple[CleanedStructure, GraphBundle]:
    cif = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
    if not cif.exists():
        pytest.skip("Layer B 1BTL.cif not present locally")
    struct = load_and_clean_structure(cif)
    return struct, build_structural_graph(struct)


def _assert_se3_invariance(solver: Any, struct: CleanedStructure, graph: GraphBundle) -> np.ndarray:
    out_orig = solver.solve(struct, graph, [], seed=42)
    orig = np.asarray(out_orig.residue_scores, dtype=np.float64)
    assert orig.shape == (len(struct.residues),)
    assert np.all(np.isfinite(orig))
    assert float(np.std(orig)) > 0.0

    struct_p, _perm, inv_perm = apply_se3_permutation(struct, seed=42)
    graph_p = build_structural_graph(struct_p)
    out_perm = solver.solve(struct_p, graph_p, [], seed=42)
    realigned = np.asarray(out_perm.residue_scores, dtype=np.float64)[inv_perm]
    drift = float(np.max(np.abs(orig - realigned)))
    assert drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={drift:.3e} > 1e-6"
    return orig


@pytest.mark.requires_structures
def test_real_allopred_on_tier1_sample_and_se3_invariance() -> None:
    if not ml_tool_path("envs/biophys/bin/fpocket").exists() or not ml_tool_path("bin/svm_classify").exists():
        pytest.skip("Local .tools/ AlloPred binaries not provisioned")

    manifest = json.loads((REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8"))
    r1_monomers = [
        e
        for e in manifest["entries"]
        if (REPO_ROOT / e["apo_cif_path"]).exists()
        and (e.get("apo_resolution_A") or 99.0) <= 2.5
        and len(e.get("apo_chains", [])) == 1
        and e.get("archetype") == "compact_globular"
    ]
    entry = min(r1_monomers, key=lambda e: int(e.get("n_residues_apo") or 9999))
    struct = load_and_clean_structure(REPO_ROOT / entry["apo_cif_path"])
    graph = build_structural_graph(struct)
    ortho_keys = list(entry["orthosteric_residues"])

    canon_solver = AlloPredSolver(canonicalize=True)
    raw_solver = AlloPredSolver(canonicalize=False)
    out = SolverOutput.model_validate(canon_solver.solve(struct, graph, ortho_keys, seed=42))
    arr = np.asarray(out.residue_scores, dtype=np.float64)
    assert arr.shape == (len(struct.residues),)
    assert np.all(np.isfinite(arr))
    assert float(np.max(arr)) > float(np.min(arr))

    drift = measure_raw_vs_canonical_se3_drift(
        lambda s: raw_solver.solve(s, graph, ortho_keys, seed=42),
        lambda s: canon_solver.solve(s, graph, ortho_keys, seed=42),
        struct,
        seed=42,
    )
    assert drift["canonical_passed"] is True
    assert drift["canonicalized_se3_drift"] <= 1e-6


@pytest.mark.requires_structures
def test_real_ifsite_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_torch").exists() or not ml_tool_path("repos/binding-sites/models").exists():
        pytest.skip("IFSite toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = IFSiteSolver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0 and float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(s_r3, g_r3, [], seed=42)


@pytest.mark.requires_structures
def test_real_deepallo_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_deepallo").exists() or not ml_tool_path("models/deepallo/automl").exists():
        pytest.skip("DeepAllo toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = DeepAlloSolver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0 and float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(s_r3, g_r3, [], seed=42)
