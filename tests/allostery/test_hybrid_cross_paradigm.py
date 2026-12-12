"""Unit and integration tests for allostery.hybrid.cross_paradigm.

Mirrors ``src/allostery/hybrid/cross_paradigm.py`` 1-to-1, testing all 4 quarantined
cross-paradigm reference solvers (``AlloPredSolver``, ``DeepAlloSolver``,
``IFSiteSolver``, ``COVIBPaperFaithfulSolver``) and the ``HYBRID_SOLVER_REGISTRY``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._learned_shared import (
    REPO_ROOT,
    apply_se3_permutation,
    biophys_python_path,
    degrade_structure_to_r3,
    measure_raw_vs_canonical_se3_drift,
    ml_env_python,
    ml_tool_path,
    resolve_tool,
)
from allostery.classical import CLASSICAL_SOLVER_REGISTRY
from allostery.hybrid import (
    ALL_HYBRID_SOLVERS,
    CROSS_PARADIGM_ACTIVE_SOLVERS,
    CROSS_PARADIGM_POSTMORTEM_SOLVERS,
    HYBRID_SOLVER_REGISTRY,
)
from allostery.hybrid.cross_paradigm import (
    AlloPredSolver,
    COVIBOpenSolver,
    COVIBPaperFaithfulSolver,
    DeepAlloSolver,
    IFSiteSolver,
    build_backbone_coords_per_chain,
    deterministic_fpocket_volume,
    map_allopred_pocket_scores,
    parse_fpocket_19_features,
    parse_fpocket_pocket_residues,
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
    assert CROSS_PARADIGM_ACTIVE_SOLVERS == ("allopred", "deepallo", "ifsite")
    assert CROSS_PARADIGM_POSTMORTEM_SOLVERS == ("covib_allatom_zigzag_fpocket",)
    assert ALL_HYBRID_SOLVERS == (
        "allopred",
        "deepallo",
        "ifsite",
        "covib_allatom_zigzag_fpocket",
    )
    assert tuple(HYBRID_SOLVER_REGISTRY) == ALL_HYBRID_SOLVERS
    assert "covib_allatom_zigzag_fpocket" not in CLASSICAL_SOLVER_REGISTRY
    assert COVIBOpenSolver is COVIBPaperFaithfulSolver

    ap = AlloPredSolver()
    da = DeepAlloSolver()
    ifs = IFSiteSolver()
    cov = COVIBPaperFaithfulSolver(cache_dir=None)

    for solver in (ap, da, ifs, cov):
        assert isinstance(solver, AllostericSolver)
        assert solver.metadata.taxonomy_group == "cross_paradigm"
        assert solver.metadata.track == "B"
        assert solver.metadata.uses_custom_graph is True
        assert solver.metadata.uses_external_ml is True
        assert solver.metadata.r3_policy == "unsupported"

    assert ap.metadata.solver_name == "allopred"
    assert ap.metadata.family == "cross_paradigm"
    assert ap.metadata.uses_orthosteric_seed is True
    assert ap.metadata.training_source == "Crystal_Holo_ASD"
    assert ap.metadata.leakage_clean_targets is not None

    assert da.metadata.solver_name == "deepallo"
    assert da.metadata.uses_orthosteric_seed is False
    assert da.metadata.training_source == "ASD_Release_201909_AS_ProtBert_AutoGluon"
    assert da.metadata.leakage_clean_targets is not None

    assert ifs.metadata.solver_name == "ifsite"
    assert ifs.metadata.uses_orthosteric_seed is False
    assert ifs.metadata.training_source == "Inverse_Folding_ESM_IF1_BindingMOAD_LightGBM"
    assert ifs.metadata.leakage_clean_targets is not None

    assert cov.metadata.solver_name == "covib_allatom_zigzag_fpocket"
    assert cov.metadata.paradigm == "hybrid_prior"
    assert cov.metadata.uses_orthosteric_seed is False
    assert cov.metadata.hyperparameters["status"] == "quarantined_deprecated_cf01_cf02"


# ---------------------------------------------------------------------------
# Offline unit tests: AlloPred, DeepAllo, IFSite, COVIB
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


def test_covib_r3_fallback_and_mocked_subprocess_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    struct_r3, graph_r3 = _make_synthetic_structure(n_residues=14, tier=ResolutionTier.R3)
    xform_r3, _perm, inv_perm = apply_se3_permutation(struct_r3, seed=99)
    graph_r3_x = build_structural_graph(xform_r3)

    solver_r3 = COVIBPaperFaithfulSolver(n_conformers=12, n_modes=6, cache_dir=None)
    out1 = SolverOutput.model_validate(solver_r3.solve(struct_r3, graph_r3, ["AAA:10", "AAA:11"], seed=42))
    out2 = SolverOutput.model_validate(solver_r3.solve(xform_r3, graph_r3_x, ["AAA:10", "AAA:11"], seed=42))
    s1 = np.asarray(out1.residue_scores, dtype=np.float64)
    s2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
    assert np.max(np.abs(s1 - s2)) <= 1e-6

    struct, graph = _make_synthetic_structure(n_residues=6, chain_id="AAA")
    calls = {"count": 0}

    def fake_run(cmd: list[str], cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls["count"] += 1
        Path(cmd[-1]).write_text(json.dumps({"scores": [0.1, 0.2, 0.8, 0.3, 0.0, 0.5]}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    solver = COVIBPaperFaithfulSolver(
        n_conformers=10,
        cache_dir=tmp_path / "covib_cache",
        python_bin=tmp_path / "python",
        fpocket_bin=tmp_path / "fpocket",
    )
    res1 = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10"], seed=42))
    assert calls["count"] == 1
    assert res1.residue_scores == pytest.approx([0.1, 0.2, 0.8, 0.3, 0.0, 0.5])

    xform_s, _p, inv_p = apply_se3_permutation(struct, seed=55)
    res2 = SolverOutput.model_validate(solver.solve(xform_s, build_structural_graph(xform_s), ["AAA:10"], seed=42))
    assert calls["count"] == 1
    assert np.allclose(np.asarray(res2.residue_scores)[inv_p], res1.residue_scores)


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


def _covib_tools_available() -> bool:
    try:
        resolve_tool("fpocket")
        return biophys_python_path().exists()
    except FileNotFoundError:
        return False


@pytest.mark.requires_structures
@pytest.mark.skipif(not _covib_tools_available(), reason="Local .tools/ OpenMM/fpocket not installed")
def test_real_covib_on_tier1_sample_with_invariance_and_r3(tmp_path: Path) -> None:
    from evalpipe.models import BenchmarkEntry
    from evalpipe.runner import _run_se3_permutation_invariance_check

    manifest = json.loads((REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8"))
    entry_dict = min(
        (
            e
            for e in manifest["entries"]
            if len(e["apo_chains"]) == 1 and (e.get("apo_resolution_A") or 99.0) <= 3.0
        ),
        key=lambda e: e["n_residues_apo"],
    )
    entry = BenchmarkEntry.model_validate(entry_dict)
    struct = load_and_clean_structure(REPO_ROOT / entry.apo_cif_path, entry.apo_chains)
    graph = build_structural_graph(struct)

    solver = COVIBPaperFaithfulSolver(
        n_conformers=4,
        n_lanczos_modes=20,
        n_modes=8,
        n_zig_steps=2,
        min_iterations=10,
        cache_dir=tmp_path / "covib_cache",
    )
    out = SolverOutput.model_validate(solver.solve(struct, graph, entry.orthosteric_residues, seed=42))
    scores = np.asarray(out.residue_scores, dtype=np.float64)
    assert len(scores) == len(struct.residues)
    assert float(np.std(scores)) > 0.0
    inv = _run_se3_permutation_invariance_check(solver, struct, graph, entry, scores, seed=42)
    assert inv["passed"] is True, f"{solver.metadata.solver_name} failed invariance: {inv}"

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    r3_solver = COVIBPaperFaithfulSolver(n_conformers=6, cache_dir=None)
    out_r3 = SolverOutput.model_validate(r3_solver.solve(s_r3, g_r3, entry.orthosteric_residues, seed=42))
    inv_r3 = _run_se3_permutation_invariance_check(
        r3_solver, s_r3, g_r3, entry, np.asarray(out_r3.residue_scores, dtype=np.float64), seed=42
    )
    assert inv_r3["passed"] is True, f"{r3_solver.metadata.solver_name} failed R3 invariance: {inv_r3}"
