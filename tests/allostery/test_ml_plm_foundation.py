"""Unit and real-model fidelity tests for M3/M4 pLM & Foundation Model solvers.

Mirrors ``src/allostery/ml/plm_foundation.py`` 1-to-1:
- Offline tests (default ``make check-ci``) validate metadata, leakage-clean target
  lists, sequence extraction, sliding-window coverage (>1022 aa), fpocket 19-feature
  parsing, pocket-to-residue projection, R3 virtual backbone SE(3)-equivariance, and
  DeepAllo R3 rejection without requiring ``.tools/`` or mmCIF structures.
- ``@pytest.mark.requires_structures`` tests run real-model Layer B checks on ``1BTL``,
  SE(3)+permutation invariance (``<= 1e-6``), and R3 Cα-only behavior strictly
  sequentially (respecting the 24 GB RAM guard for ProtT5-XL and ESM2-3B).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery.interface import AllostericSolver
from allostery.ml._shared import (
    REPO_ROOT,
    apply_se3_permutation,
    degrade_structure_to_r3,
    ml_env_python,
    ml_tool_path,
)
from allostery.ml.plm_foundation import (
    BindEmbed21Solver,
    CryptoBenchSolver,
    DeepAlloSolver,
    IFSiteSolver,
    build_backbone_coords_per_chain,
    compute_sliding_windows,
    deterministic_fpocket_volume,
    extract_canonical_chain_sequences,
    parse_fpocket_19_features,
    parse_fpocket_pocket_residues,
    project_pocket_scores_to_residues,
    three_to_one,
)
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.models import ResidueInfo, ResolutionTier

# ---------------------------------------------------------------------------
# Synthetic offline structure fixture
# ---------------------------------------------------------------------------


def _make_synthetic_structure(
    *,
    r3_ca_only: bool = False,
) -> tuple[CleanedStructure, GraphBundle]:
    """Create a tiny two-chain deterministic CleanedStructure for offline unit tests."""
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
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic test protein",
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
    graph = build_structural_graph(struct)
    return struct, graph


# ---------------------------------------------------------------------------
# Offline metadata & contract tests (run in make check-ci)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("solver_cls", "expected_name", "expected_source", "expected_clean_n", "expected_r3"),
    [
        (BindEmbed21Solver, "bindembed21", "PLM_Pretrained", 19, True),
        (DeepAlloSolver, "deepallo", "PLM_Pretrained", 6, False),
        (CryptoBenchSolver, "cryptobench", "CryptoBench_ApoHolo", 16, True),
        (IFSiteSolver, "ifsite", "PLM_Pretrained", 10, True),
    ],
)
def test_solver_metadata_and_protocol(
    solver_cls: type[Any],
    expected_name: str,
    expected_source: str,
    expected_clean_n: int,
    expected_r3: bool,
) -> None:
    solver = solver_cls()
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == expected_name
    assert meta.paradigm == "ml_dl"
    assert meta.track == "B"
    assert meta.uses_external_ml is True
    assert meta.uses_custom_graph is True
    assert meta.uses_orthosteric_seed is False
    assert meta.training_source == expected_source
    assert meta.leakage_clean_targets is not None
    assert len(meta.leakage_clean_targets) == expected_clean_n
    assert meta.hyperparameters["R3_ca_compatible"] is expected_r3
    assert meta.hyperparameters["canonicalized_for_se3"] is True


def test_three_to_one_and_canonical_chain_sequences() -> None:
    assert three_to_one("ALA") == "A"
    assert three_to_one("MSE") == "M"
    assert three_to_one("TPO") == "T"
    assert three_to_one("SEC", replace_rare_with_x=True) == "X"
    assert three_to_one("SEC", replace_rare_with_x=False) == "U"
    assert three_to_one("UNK") == "X"

    struct, _ = _make_synthetic_structure()
    chains = extract_canonical_chain_sequences(struct, replace_rare_with_x=True)
    assert [c["chain"] for c in chains] == ["A", "B"]
    assert chains[0]["sequence"] == "STXG"
    assert chains[0]["orig_indices"] == [2, 3, 4, 5]
    assert chains[1]["sequence"] == "AM"
    assert chains[1]["orig_indices"] == [0, 1]

    # Permutation invariance of canonical sequence extraction
    xform, perm, _inv_perm = apply_se3_permutation(struct, seed=77)
    chains_p = extract_canonical_chain_sequences(xform, replace_rare_with_x=True)
    assert [c["chain"] for c in chains_p] == ["A", "B"]
    assert [c["sequence"] for c in chains_p] == ["STXG", "AM"]
    for c_orig, c_perm in zip(chains, chains_p):
        mapped_back = [int(perm[i]) for i in c_perm["orig_indices"]]
        assert mapped_back == c_orig["orig_indices"]


def test_sliding_windows_short_and_long_chains() -> None:
    assert compute_sliding_windows(0) == []
    assert compute_sliding_windows(263) == [(0, 263)]
    assert compute_sliding_windows(1022) == [(0, 1022)]

    for length in (1023, 1500, 2500):
        windows = compute_sliding_windows(length, max_window=1022, stride=512)
        assert len(windows) >= 2
        covered = np.zeros(length, dtype=np.int64)
        for s, e in windows:
            assert 0 <= s < e <= length
            assert (e - s) <= 1022
            covered[s:e] += 1
        assert np.all(covered >= 1)


def test_parse_fpocket_19_features_and_projection() -> None:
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
    assert len(feats) == 1
    assert len(feats[0]) == 19
    assert feats[0][0] == pytest.approx(0.222)
    assert feats[0][1] == pytest.approx(0.221)
    assert feats[0][6] == pytest.approx(684.7)

    pocket_pdb = (
        "ATOM      1  N   SER A   5      10.000   2.000  -1.000  1.00  0.00           N  \n"
        "ATOM      2  CA  SER A   5      11.000   2.000  -1.000  1.00  0.00           C  \n"
        "ATOM      3  CA  ALA B  10       0.000   0.000   0.000  1.00  0.00           C  \n"
    )
    lookup = {("A", 5, ""): 2, ("B", 10, ""): 0}
    res_idxs = parse_fpocket_pocket_residues(pocket_pdb, lookup)
    assert res_idxs == [0, 2]

    scores = project_pocket_scores_to_residues(
        6,
        [0.15, 0.72, float("nan")],
        [[0, 2], [2, 3], [4]],
    )
    assert scores.tolist() == pytest.approx([0.15, 0.0, 0.72, 0.72, 0.0, 0.0])


def test_backbone_coords_r1_and_r3_se3_equivariance() -> None:
    s_r1, _ = _make_synthetic_structure(r3_ca_only=False)
    chains_r1 = build_backbone_coords_per_chain(s_r1)
    assert len(chains_r1) == 2
    assert all(not c["used_virtual_nc"] for c in chains_r1)
    assert np.asarray(chains_r1[0]["coords"]).shape == (4, 3, 3)

    # R3 C-alpha-only virtual N/C reconstruction must preserve bond lengths & SE(3) distances
    s_r3, _ = _make_synthetic_structure(r3_ca_only=True)
    chains_r3 = build_backbone_coords_per_chain(s_r3)
    assert all(c["used_virtual_nc"] for c in chains_r3)
    c_a = np.asarray(chains_r3[0]["coords"], dtype=np.float64)
    assert np.all(np.isfinite(c_a))
    d_n_ca = np.linalg.norm(c_a[:, 0, :] - c_a[:, 1, :], axis=-1)
    d_ca_c = np.linalg.norm(c_a[:, 2, :] - c_a[:, 1, :], axis=-1)
    assert np.allclose(d_n_ca, 1.458, atol=1e-4)
    assert np.allclose(d_ca_c, 1.525, atol=1e-4)

    # Check SE(3) equivariance of reconstructed coordinates (pairwise internal distances invariant)
    s_r3_rot, _, _ = apply_se3_permutation(s_r3, seed=123)
    chains_r3_rot = build_backbone_coords_per_chain(s_r3_rot)
    c_a_rot = np.asarray(chains_r3_rot[0]["coords"], dtype=np.float64)
    flat_orig = c_a.reshape(-1, 3)
    flat_rot = c_a_rot.reshape(-1, 3)
    dmat_orig = np.linalg.norm(flat_orig[:, None, :] - flat_orig[None, :, :], axis=-1)
    dmat_rot = np.linalg.norm(flat_rot[:, None, :] - flat_rot[None, :, :], axis=-1)
    assert float(np.max(np.abs(dmat_orig - dmat_rot))) < 1e-4


def test_deepallo_rejects_r3_cleanly_offline() -> None:
    s_r3, g_r3 = _make_synthetic_structure(r3_ca_only=True)
    solver = DeepAlloSolver()
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(s_r3, g_r3, [], seed=42)


def test_deterministic_fpocket_volume_invariance() -> None:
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
    assert vol_a == vol_b
    assert vol_a > 100.0
    assert deterministic_fpocket_volume("") == 0.0


# ---------------------------------------------------------------------------
# Real-model Layer B, SE(3)+permutation, and R3 tests (sequential for 24 GB RAM)
# ---------------------------------------------------------------------------


def _load_1btl() -> tuple[CleanedStructure, GraphBundle]:
    cif: Path = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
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
def test_real_ifsite_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_torch").exists() or not ml_tool_path("repos/binding-sites/models").exists():
        pytest.skip("IFSite toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = IFSiteSolver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    out_r3 = solver.solve(s_r3, g_r3, [], seed=42)
    r3_arr = np.asarray(out_r3.residue_scores, dtype=np.float64)
    assert np.all(np.isfinite(r3_arr))
    assert float(np.std(r3_arr)) > 0.0


@pytest.mark.requires_structures
def test_real_deepallo_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_deepallo").exists() or not ml_tool_path("models/deepallo/automl").exists():
        pytest.skip("DeepAllo toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = DeepAlloSolver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(s_r3, g_r3, [], seed=42)


@pytest.mark.requires_structures
def test_real_bindembed21_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_torch").exists() or not ml_tool_path("repos/bindPredict/trained_models").exists():
        pytest.skip("BindEmbed21 toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = BindEmbed21Solver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    out_r3 = solver.solve(s_r3, g_r3, [], seed=42)
    r3_arr = np.asarray(out_r3.residue_scores, dtype=np.float64)
    assert float(np.max(np.abs(orig - r3_arr))) <= 1e-6


@pytest.mark.requires_structures
def test_real_cryptobench_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_tf2").exists() or not ml_tool_path("models/cryptobench/best_trained").exists():
        pytest.skip("CryptoBench toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = CryptoBenchSolver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    out_r3 = solver.solve(s_r3, g_r3, [], seed=42)
    r3_arr = np.asarray(out_r3.residue_scores, dtype=np.float64)
    assert float(np.max(np.abs(orig - r3_arr))) <= 1e-6
