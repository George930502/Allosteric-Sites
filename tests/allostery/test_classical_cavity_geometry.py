"""Unit and integration tests for allostery.classical.cavity_geometry."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery.classical._shared import (
    adfr_tool_path,
    biophys_python_path,
    canonicalize_se3_structure,
    degrade_structure_to_r3,
    resolve_tool,
    structure_coord_hash,
    write_cleaned_pdb,
)
from allostery.classical.cavity_geometry import (
    AutoSiteSolver,
    FPocketVolumeSolver,
    GHECOMSolver,
    PyKVFinderSolver,
    parse_autosite_output_dir,
    parse_fpocket_output_dir,
    parse_fpocket_volume_dir,
    parse_ghecom_res_file,
    parse_pykvfinder_output_json,
)
from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph, load_and_clean_structure
from evalpipe.models import ResidueInfo, ResolutionTier

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _se3_permute(
    structure: CleanedStructure,
    graph: GraphBundle,
    *,
    seed: int = 123,
) -> tuple[CleanedStructure, GraphBundle, np.ndarray]:
    """Apply a random proper SO(3) rotation + translation + residue permutation."""
    n = len(structure.residues)
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    trans = np.array([15.2, -9.8, 22.4], dtype=np.float64)
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)

    def _xf(pt: np.ndarray) -> np.ndarray:
        return pt @ q.T + trans

    new_res = []
    for old_i in perm:
        r = structure.residues[int(old_i)]
        ca_n = _xf(np.asarray(r.ca_xyz, dtype=np.float64))
        cb_n = _xf(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
        new_res.append(
            r.model_copy(
                update={
                    "ca_xyz": (float(ca_n[0]), float(ca_n[1]), float(ca_n[2])),
                    "cb_or_centroid_xyz": (float(cb_n[0]), float(cb_n[1]), float(cb_n[2])),
                }
            )
        )
    new_heavy = [
        [(a, el, _xf(xyz)) for a, el, xyz in structure.heavy_atoms_by_idx[int(old_i)]]
        for old_i in perm
    ]
    new_struct = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path=structure.cif_path,
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=new_res,
        ca_coords=_xf(structure.ca_coords[perm]),
        cb_coords=_xf(structure.cb_coords[perm]),
        rsasa_array=structure.rsasa_array[perm].copy(),
        ca_neighbors_10a_array=structure.ca_neighbors_10a_array[perm].copy(),
        z_b_array=structure.z_b_array[perm].copy(),
        ca_dmat=structure.ca_dmat[np.ix_(perm, perm)].copy(),
        key_to_idx={r.key: idx for idx, r in enumerate(new_res)},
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
    return new_struct, new_graph, inv_perm


# ---------------------------------------------------------------------------
# Structure-free unit tests
# ---------------------------------------------------------------------------


def test_cavity_geometry_protocol_and_metadata_compliance() -> None:
    solvers: list[Any] = [
        FPocketVolumeSolver(),
        GHECOMSolver(),
        PyKVFinderSolver(),
        AutoSiteSolver(),
    ]
    for solver in solvers:
        assert isinstance(solver, AllostericSolver)
        meta = solver.metadata
        assert meta.paradigm == "classical_physics"
        assert meta.taxonomy_group == "classical"
        assert meta.track == "B"
        assert meta.uses_custom_graph is True
        assert meta.uses_external_ml is False
        assert meta.uses_orthosteric_seed is False
        assert meta.r3_policy == "unsupported"
        assert meta.uses_se3_canonicalization is True

    assert "HEADER 10" in FPocketVolumeSolver().metadata.hyperparameters["score_field"]
    assert AutoSiteSolver().metadata.hyperparameters["uses_force_field"] is True
    assert "v_buriedness_sq_div_rg" in AutoSiteSolver().metadata.hyperparameters["score_aggregation"]
    assert PyKVFinderSolver().metadata.hyperparameters["score_aggregation"] == "max_over_lining_cavities_of_volume"
    assert PyKVFinderSolver().metadata.hyperparameters["r3_compatible"] is False
    assert AutoSiteSolver().metadata.hyperparameters["r3_compatible"] is False


def test_canonicalize_se3_c4_homotetramer_degenerate_pca_invariance() -> None:
    """CF-03: verify <= 1e-10 A coordinate drift on a C4-symmetric homotetramer with degenerate PCA."""
    rng = np.random.default_rng(7)
    mono = rng.normal(scale=6.0, size=(20, 3)) + np.array([15.0, 0.0, 0.0])
    coords: list[np.ndarray] = []
    residues: list[ResidueInfo] = []
    chains = ["A", "B", "C", "D"]
    for c_i, ch in enumerate(chains):
        ang = c_i * np.pi / 2.0
        rot_z = np.array(
            [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]]
        )
        for r_i, pt in enumerate(mono @ rot_z.T):
            coords.append(pt)
            residues.append(
                ResidueInfo(
                    key=f"{ch}:{r_i + 1}",
                    chain=ch,
                    auth_seq_id=r_i + 1,
                    ins_code="",
                    comp="ALA",
                    ca_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    cb_or_centroid_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    rsasa=0.5,
                    ca_neighbors_10a=5,
                )
            )
    ca = np.asarray(coords, dtype=np.float64)
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    c4_struct = CleanedStructure(
        pdb_id="SYN_C4",
        cif_path="syn_c4.cif",
        chains=chains,
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic C4 homotetramer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=ca.copy(),
        rsasa_array=np.full(len(residues), 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(len(residues), 5, dtype=np.int64),
        z_b_array=np.zeros(len(residues), dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", ca[i])] for i in range(len(residues))],
    )
    c4_graph = build_structural_graph(c4_struct)
    rot_struct, _, inv_perm = _se3_permute(c4_struct, c4_graph, seed=42)
    c0 = canonicalize_se3_structure(c4_struct)
    c1 = canonicalize_se3_structure(rot_struct)
    max_drift = float(np.max(np.abs(c1.ca_coords[inv_perm] - c0.ca_coords)))
    assert max_drift <= 1e-10, f"Degenerate PCA C4 drift={max_drift:.3e} A"


def test_se3_canonicalization_and_coord_hash_invariance(tmp_path: Path) -> None:
    struct, graph = _make_synthetic_structure(n_residues=12, chain_id="AAA")
    xform_struct, _, _ = _se3_permute(struct, graph, seed=77)

    assert structure_coord_hash(struct) == structure_coord_hash(xform_struct)

    pdb1 = tmp_path / "p1.pdb"
    pdb2 = tmp_path / "p2.pdb"
    write_cleaned_pdb(canonicalize_se3_structure(struct), pdb1)
    write_cleaned_pdb(canonicalize_se3_structure(xform_struct), pdb2)
    assert pdb1.read_text(encoding="utf-8") == pdb2.read_text(encoding="utf-8")
    assert "HETATM" not in pdb1.read_text(encoding="utf-8")


def test_cavity_geometry_r3_incompatibility_raises_clean_runtime_error() -> None:
    struct, graph = _make_synthetic_structure(n_residues=10, tier=ResolutionTier.R3)
    for solver in (FPocketVolumeSolver(), GHECOMSolver(), PyKVFinderSolver(), AutoSiteSolver()):
        with pytest.raises(RuntimeError, match="R3"):
            solver.solve(struct, graph, ["AAA:10"], seed=42)


def test_fpocket_volume_solver_mocked_subprocess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    struct, graph = _make_synthetic_structure(n_residues=8, chain_id="AAA")

    def fake_run(cmd: list[str], cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pdb_path = Path(cmd[cmd.index("-f") + 1])
        pdir = Path(cwd) / f"{pdb_path.stem}_out" / "pockets"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "pocket1_atm.pdb").write_text(
            "HEADER 0  - Pocket Score                      : 0.4500\n"
            "HEADER 1  - Drug Score                        : 0.8800\n"
            "HEADER 10 - Pocket volume (convex hull)       : 185.5000\n"
            "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n"
            "ATOM      2  CA  LEU A  11       1.000   0.000   0.000  1.00  0.00           C\n",
            encoding="utf-8",
        )
        (pdir / "pocket2_atm.pdb").write_text(
            "HEADER 0  - Pocket Score                      : 0.2000\n"
            "HEADER 1  - Drug Score                        : 0.3100\n"
            "HEADER 10 - Pocket volume (convex hull)       : 92.2500\n"
            "ATOM      1  CA  LEU A  11       1.000   0.000   0.000  1.00  0.00           C\n"
            "ATOM      2  CA  VAL A  12       2.000   0.000   0.000  1.00  0.00           C\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    solver = FPocketVolumeSolver(fpocket_bin=tmp_path / "fpocket")
    out = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10"], seed=42))
    assert out.connectivity_matrix is None
    assert out.residue_scores[0] == pytest.approx(185.5)
    assert out.residue_scores[1] == pytest.approx(185.5)
    assert out.residue_scores[2] == pytest.approx(92.25)
    assert out.residue_scores[3] == pytest.approx(0.0)


def test_ghecom_solver_mocked_subprocess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    struct, graph = _make_synthetic_structure(n_residues=6, chain_id="AAA")

    def fake_run(cmd: list[str], cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ores = Path(cwd) / cmd[cmd.index("-ores") + 1]
        ores.write_text(
            "#TITLE Pocket invRinacc value for residues\n"
            "  10  A ALA  50.0  3.0  5  0  42.50  10.0\n"
            "  12  A VAL  40.0  2.5  7  0  75.25  20.0\n",
            encoding="utf-8",
        )
        # Real ghecom exits with status 1 on normal completion
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    solver = GHECOMSolver(ghecom_bin=tmp_path / "ghecom")
    out = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10"], seed=42))
    assert out.connectivity_matrix is None
    assert out.residue_scores[0] == pytest.approx(42.50)
    assert out.residue_scores[1] == pytest.approx(0.0)
    assert out.residue_scores[2] == pytest.approx(75.25)


def test_cavity_parsers_handle_missing_files_gracefully(tmp_path: Path) -> None:
    drug, pocket, n_p = parse_fpocket_output_dir(tmp_path / "missing_out", [], 4)
    assert n_p == 0 and np.all(drug == 0.0) and np.all(pocket == 0.0)
    vol, n_v = parse_fpocket_volume_dir(tmp_path / "missing_out", [], 4)
    assert n_v == 0 and np.all(vol == 0.0)
    g_scores = parse_ghecom_res_file(tmp_path / "missing.res", [], 4)
    assert np.all(g_scores == 0.0)


def test_pykvfinder_and_autosite_parsers_unit(tmp_path: Path) -> None:
    struct, _ = _make_synthetic_structure(n_residues=6, chain_id="A")
    rmap = write_cleaned_pdb(struct, tmp_path / "syn2.pdb")
    n = len(struct.residues)

    # 1. pyKVFinder parser (HF-03: official Guerra 2021 cavity volume, zero invented depth multiplier)
    scores_kv = parse_pykvfinder_output_json(
        {
            "volume": {"KAA": 40.0, "KAB": 10.0},
            "avg_depth": {"KAA": 1.5, "KAB": 0.5},
            "residues": {"KAA": [["12", "A", "VAL"], ["13", "A", "PHE"]], "KAB": [["12", "A", "VAL"]]},
        },
        rmap,
        n,
    )
    assert pytest.approx(scores_kv[2], abs=1e-9) == 40.0
    assert pytest.approx(scores_kv[3], abs=1e-9) == 40.0
    assert scores_kv[0] == 0.0

    # 2. AutoSite parser
    as_dir = tmp_path / "as_out"
    as_dir.mkdir()
    (as_dir / "syn1_summary.csv").write_text(
        "Cluster,e,v,rg,epv,buriedness,score\n1,-50.0,100.0,3.0,-0.5,0.8,35.5\n",
        encoding="utf-8",
    )
    x, y, z = struct.ca_coords[4]
    (as_dir / "syn1_cl_001.pdb").write_text(
        f"ATOM      1  C   FP      1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.50           C\n",
        encoding="utf-8",
    )
    scores_as = parse_autosite_output_dir(as_dir, "syn1", struct, contact_cutoff_A=4.5)
    assert pytest.approx(scores_as[4], abs=1e-9) == 35.5


def test_pykvfinder_and_autosite_mocked_subprocess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    struct, graph = _make_synthetic_structure(n_residues=6, chain_id="A")
    ortho = [struct.residues[0].key]
    fake_bin = tmp_path / "fake_tool"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    # 1. Mock PyKVFinderSolver
    def _fake_kv_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_json = Path(cmd[4])
        out_json.write_text(
            json.dumps({"ncav": 1, "volume": {"KAA": 25.0}, "avg_depth": {"KAA": 1.0}, "residues": {"KAA": [["11", "A", "LEU"]]}}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_kv_run)
    out_kv = PyKVFinderSolver(biophys_python=fake_bin).solve(struct, graph, ortho)
    assert pytest.approx(out_kv.residue_scores[1], abs=1e-9) == 25.0

    # 2. Mock AutoSiteSolver
    def _fake_as_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cwd = Path(kwargs["cwd"])
        if "-A" in cmd:
            (cwd / "syn1.pdbqt").write_text("ATOM 1 CA ALA A 10 0.0 0.0 0.0\n", encoding="utf-8")
        else:
            out_dir = Path(cmd[cmd.index("-o") + 1])
            (out_dir / "syn1_summary.csv").write_text(
                "Cluster,e,v,rg,epv,buriedness,score\n1,-40.0,80.0,2.5,-0.5,0.8,22.5\n",
                encoding="utf-8",
            )
            (out_dir / "syn1_cl_001.pdb").write_text(
                "ATOM      1  C   FP      1       0.000   0.000   0.000  1.00  0.50           C\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_as_run)
    out_as = AutoSiteSolver(prepare_receptor_bin=fake_bin, autosite_bin=fake_bin).solve(struct, graph, ortho)
    assert len(out_as.residue_scores) == 6


# ---------------------------------------------------------------------------
# Real-tool integration tests
# ---------------------------------------------------------------------------


def _fpocket_ghecom_available() -> bool:
    try:
        resolve_tool("ghecom")
        resolve_tool("fpocket")
        return True
    except FileNotFoundError:
        return False


def _pykv_autosite_available() -> bool:
    try:
        return biophys_python_path().exists() and adfr_tool_path("autosite").exists()
    except FileNotFoundError:
        return False


@pytest.mark.requires_structures
@pytest.mark.skipif(not _fpocket_ghecom_available(), reason="Local .tools/ fpocket/ghecom not installed")
def test_real_fpocket_and_ghecom_on_tier1_sample_with_invariance_and_r3() -> None:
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

    for solver in (FPocketVolumeSolver(), GHECOMSolver()):
        out = SolverOutput.model_validate(solver.solve(struct, graph, entry.orthosteric_residues, seed=42))
        scores = np.asarray(out.residue_scores, dtype=np.float64)
        assert len(scores) == len(struct.residues)
        assert float(np.std(scores)) > 0.0
        inv = _run_se3_permutation_invariance_check(solver, struct, graph, entry, scores, seed=42)
        assert inv["passed"] is True, f"{solver.metadata.solver_name} failed invariance: {inv}"

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    for r3_fail in (FPocketVolumeSolver(), GHECOMSolver()):
        with pytest.raises(RuntimeError):
            r3_fail.solve(s_r3, g_r3, entry.orthosteric_residues, seed=42)


@pytest.mark.requires_structures
@pytest.mark.parametrize("solver_cls", [PyKVFinderSolver, AutoSiteSolver])
def test_real_pykvfinder_and_autosite_se3_permutation_invariance(solver_cls: type[Any]) -> None:
    if not _pykv_autosite_available():
        pytest.skip("External pyKVFinder/AutoSite toolchains not installed in .tools/")
    cif = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
    if not cif.exists():
        pytest.skip("Layer B 1BTL.cif not present locally")
    struct = load_and_clean_structure(cif)
    graph = build_structural_graph(struct)
    ortho = [k for k in ("A:70", "A:73", "A:130", "A:166", "A:234") if k in struct.key_to_idx]

    solver = solver_cls()
    out_orig = solver.solve(struct, graph, ortho, seed=42)
    assert len(out_orig.residue_scores) == len(struct.residues)
    assert float(np.std(out_orig.residue_scores)) > 0.0

    struct_p, graph_p, inv_perm = _se3_permute(struct, graph, seed=2026)
    out_perm = solver.solve(struct_p, graph_p, ortho, seed=42)
    realigned = np.asarray(out_perm.residue_scores, dtype=np.float64)[inv_perm]
    orig_arr = np.asarray(out_orig.residue_scores, dtype=np.float64)
    max_drift = float(np.max(np.abs(orig_arr - realigned)))
    assert max_drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={max_drift:.3e} > 1e-6"
