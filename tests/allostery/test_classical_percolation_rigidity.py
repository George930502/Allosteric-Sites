"""Unit and integration tests for allostery.classical.percolation_rigidity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery.classical._shared import (
    biophys_python_path,
    degrade_structure_to_r3,
    resolve_tool,
    write_cleaned_pdb,
)
from allostery.classical.percolation_rigidity import (
    FrustratometerSolver,
    OhmDetrendedSolver,
    OhmSolver,
    ProFlexRigiditySolver,
    parse_frustratometer_5adens_file,
    parse_frustratometer_configurational_file,
    parse_proflex_flex_pdb,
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


def test_percolation_rigidity_protocol_and_metadata_compliance() -> None:
    solvers: list[Any] = [
        OhmSolver(),
        OhmDetrendedSolver(),
        FrustratometerSolver(),
        ProFlexRigiditySolver(),
    ]
    for solver in solvers:
        assert isinstance(solver, AllostericSolver)
        meta = solver.metadata
        assert meta.paradigm == "classical_physics"
        assert meta.track == "B"
        assert meta.uses_custom_graph is True
        assert meta.uses_external_ml is False

    assert OhmSolver().metadata.uses_orthosteric_seed is True
    assert OhmSolver().metadata.hyperparameters["alpha"] == 4.5
    assert OhmDetrendedSolver().metadata.uses_orthosteric_seed is True
    assert FrustratometerSolver().metadata.uses_orthosteric_seed is False
    assert FrustratometerSolver().metadata.hyperparameters["uses_force_field"] is True
    assert "5adens" in FrustratometerSolver().metadata.hyperparameters["scoring"]
    assert ProFlexRigiditySolver().metadata.solver_name == "proflex_rigidity"
    assert ProFlexRigiditySolver().metadata.hyperparameters["r3_compatible"] is False


def test_percolation_rigidity_r3_incompatibility_raises_clean_runtime_error() -> None:
    struct, graph = _make_synthetic_structure(n_residues=10, tier=ResolutionTier.R3)
    for solver in (FrustratometerSolver(), ProFlexRigiditySolver()):
        with pytest.raises(RuntimeError, match="R3"):
            solver.solve(struct, graph, ["AAA:10"], seed=42)


def test_ohm_r3_native_fallback_and_invariance() -> None:
    struct, graph = _make_synthetic_structure(n_residues=14, tier=ResolutionTier.R3)
    xform_struct, xform_graph, inv_perm = _se3_permute(struct, graph, seed=99)

    for solver in (OhmSolver(rounds=300), OhmDetrendedSolver(rounds=300)):
        out1 = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10", "AAA:11"], seed=42))
        out2 = SolverOutput.model_validate(solver.solve(xform_struct, xform_graph, ["AAA:10", "AAA:11"], seed=42))
        s1 = np.asarray(out1.residue_scores, dtype=np.float64)
        s2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
        assert np.max(np.abs(s1 - s2)) <= 1e-6


def test_ohm_solver_mocked_subprocess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    struct, graph = _make_synthetic_structure(n_residues=6, chain_id="AAA")

    def fake_run(cmd: list[str], cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        work = Path(cwd)
        if "-oi" in cmd:
            ind_p = work / cmd[cmd.index("-oi") + 1]
            mat_p = work / cmd[cmd.index("-oc") + 1]
            ind_p.write_text(
                "\n".join(f"{k + 1} 1/A {10 + k}/ALA" for k in range(6)) + "\n",
                encoding="utf-8",
            )
            mat_lines = ["6 6"] + [" ".join("0.5" if i != j else "0" for j in range(6)) for i in range(6)]
            mat_p.write_text("\n".join(mat_lines) + "\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) > 1 and cmd[1] == "aci":
            # Verify apo.mat was NOT destructively zeroed on |i-j|=1
            mat_txt = (work / cmd[2]).read_text(encoding="utf-8")
            assert "0 0.5 0.5" in mat_txt
            nodes_p = work / cmd[4]
            # Index 5 is unreached (1.0 in diffuse.cpp + 1e-5 in mdist -> must be zeroed to 0.0)
            nodes_p.write_text("0.0 0.9 0.7 0.5 0.3 1.0\n", encoding="utf-8")
            if "-mdist" in cmd:
                mdist_p = work / cmd[cmd.index("-mdist") + 1]
                mdist_p.write_text("1.0 0.4 0.3 0.2 0.1 0.00001\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) > 1 and cmd[1] == "all":
            corr_p = work / cmd[3]
            rows = ["6 6"] + [" ".join(f"{0.1 * (i + j):.2f}" for j in range(6)) for i in range(6)]
            corr_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    solver = OhmSolver(ohm_contacts_bin=tmp_path / "ohm-contacts", ohm_diffuse_bin=tmp_path / "ohm")
    out = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10"], seed=42))
    assert out.residue_scores == pytest.approx([0.0, 0.9, 0.7, 0.5, 0.3, 0.0])
    assert out.connectivity_matrix is not None
    mat = np.asarray(out.connectivity_matrix)
    assert mat.shape == (6, 6)
    assert np.allclose(mat, mat.T)
    assert np.allclose(np.diag(mat), 0.0)


def test_frustratometer_5adens_non_alphabetical_multichain_remap(tmp_path: Path) -> None:
    """Regression test for upstream pytorch_frustratometer write_5adens omitting chain_id_map.

    Verifies exact inversion of sorted-unique PDB_CHAIN_IDS[k] mapping across:
    - F,G,H,I (9HWK-like): upstream emits A,B,C,D -> remapped back to F,G,H,I
    - B,J (6S9I-like): upstream emits A,B -> remapped back to B,J (no drop/shift)
    - A,C,B,D in non-alphabetical PDB order (2HIG/3PFP/7BSK-like): upstream np.unique sorts
      to A,B,C,D and emits A,C,B,D -> identity mapping with zero B<->C swap
    - Z,C,M in non-alphabetical order: upstream np.unique sorts to C,M,Z and emits C,A,B
      -> remapped back to Z,C,M
    - Authentic PDB chain IDs (F,G,H,I) already present -> preserved verbatim
    """
    from allostery.classical.percolation_rigidity import parse_frustratometer_5adens_file

    header = (
        "Res ChainRes Total nHighlyFrst nNeutrallyFrst nMinimallyFrst "
        "relHighlyFrustrated relNeutralFrustrated relMinimallyFrustrated\n"
    )

    # 1. F, G, H, I (upstream emits A, B, C, D)
    rmap_fghi = [
        {"pdb_chain": ch, "resseq": 10, "icode": "", "idx": i}
        for i, ch in enumerate(["F", "G", "H", "I"])
    ]
    p_fghi = tmp_path / "fghi_5adens"
    p_fghi.write_text(
        header
        + "10 A 10 2 5 3 0.200 0.500 0.300\n"
        + "10 B 10 5 3 2 0.500 0.300 0.200\n"
        + "10 C 10 7 2 1 0.700 0.200 0.100\n"
        + "10 D 10 9 1 0 0.900 0.100 0.000\n",
        encoding="utf-8",
    )
    scores_fghi = parse_frustratometer_5adens_file(p_fghi, rmap_fghi, 4)
    assert scores_fghi.tolist() == pytest.approx([2.0, 5.0, 7.0, 9.0])

    # 2. B, J (upstream emits A, B)
    rmap_bj = [
        {"pdb_chain": "B", "resseq": 10, "icode": "", "idx": 0},
        {"pdb_chain": "J", "resseq": 10, "icode": "", "idx": 1},
    ]
    p_bj = tmp_path / "bj_5adens"
    p_bj.write_text(
        header + "10 A 10 3 4 3 0.300 0.400 0.300\n10 B 10 8 1 1 0.800 0.100 0.100\n",
        encoding="utf-8",
    )
    scores_bj = parse_frustratometer_5adens_file(p_bj, rmap_bj, 2)
    assert scores_bj.tolist() == pytest.approx([3.0, 8.0])

    # 3. A, C, B, D in non-alphabetical PDB appearance order (zero B<->C swap!)
    rmap_acbd = [
        {"pdb_chain": ch, "resseq": 10, "icode": "", "idx": i}
        for i, ch in enumerate(["A", "C", "B", "D"])
    ]
    p_acbd = tmp_path / "acbd_5adens"
    p_acbd.write_text(
        header
        + "10 A 10 1 5 4 0.100 0.500 0.400\n"
        + "10 C 10 6 2 2 0.600 0.200 0.200\n"
        + "10 B 10 4 3 3 0.400 0.300 0.300\n"
        + "10 D 10 8 1 1 0.800 0.100 0.100\n",
        encoding="utf-8",
    )
    scores_acbd = parse_frustratometer_5adens_file(p_acbd, rmap_acbd, 4)
    assert scores_acbd.tolist() == pytest.approx([1.0, 6.0, 4.0, 8.0])

    # 4. Z, C, M in non-alphabetical order (np.unique -> C, M, Z => C->A, M->B, Z->C)
    rmap_zcm = [
        {"pdb_chain": ch, "resseq": 10, "icode": "", "idx": i}
        for i, ch in enumerate(["Z", "C", "M"])
    ]
    p_zcm = tmp_path / "zcm_5adens"
    p_zcm.write_text(
        header
        + "10 C 10 9 1 0 0.900 0.100 0.000\n"
        + "10 A 10 2 5 3 0.200 0.500 0.300\n"
        + "10 B 10 5 3 2 0.500 0.300 0.200\n",
        encoding="utf-8",
    )
    scores_zcm = parse_frustratometer_5adens_file(p_zcm, rmap_zcm, 3)
    assert scores_zcm.tolist() == pytest.approx([9.0, 2.0, 5.0])

    # 5. Authentic PDB chain IDs (F, G, H, I) preserved verbatim if already mapped
    p_fghi_real = tmp_path / "fghi_real_5adens"
    p_fghi_real.write_text(
        header
        + "10 F 10 2 5 3 0.200 0.500 0.300\n"
        + "10 G 10 5 3 2 0.500 0.300 0.200\n"
        + "10 H 10 7 2 1 0.700 0.200 0.100\n"
        + "10 I 10 9 1 0 0.900 0.100 0.000\n",
        encoding="utf-8",
    )
    scores_fghi_real = parse_frustratometer_5adens_file(p_fghi_real, rmap_fghi, 4)
    assert scores_fghi_real.tolist() == pytest.approx([2.0, 5.0, 7.0, 9.0])


def test_frustratometer_solver_mocked_subprocess_and_polarity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    struct, graph = _make_synthetic_structure(n_residues=6, chain_id="AAA")

    def fake_run(cmd: list[str], cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_dir = Path(cmd[4])
        fdir = out_dir / "apo.done" / "FrustrationData"
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "apo.pdb_configurational_5adens").write_text(
            "Res ChainRes Total nHighlyFrst nNeutrallyFrst nMinimallyFrst "
            "relHighlyFrustrated relNeutralFrustrated relMinimallyFrustrated\n"
            "10 A 10 4 4 2 0.400 0.400 0.200\n"
            "11 A 10 0 3 7 0.000 0.300 0.700\n"
            "13 A 8 3 3 2 0.375 0.375 0.250\n"
            "14 A 8 1 2 5 0.125 0.250 0.625\n",
            encoding="utf-8",
        )
        (fdir / "apo.pdb_configurational").write_text(
            "Res1 Res2 ChainRes1 ChainRes2 DensityRes1 DensityRes2 AA1 AA2 NativeEnergy DecoyEnergy SDEnergy FrstIndex Welltype FrstState\n"
            "10 13 A A 3.0 3.0 A F -1.0 -2.0 0.5 -1.800 short highly\n"
            "11 14 A A 3.0 3.0 L E -2.5 -1.0 0.5  1.500 short minimally\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    solver = FrustratometerSolver(python_bin=tmp_path / "python")
    out = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10"], seed=42))
    assert out.residue_scores[0] == pytest.approx(4.0)
    assert out.residue_scores[1] == pytest.approx(0.0)
    assert out.residue_scores[3] == pytest.approx(3.0)
    assert out.residue_scores[4] == pytest.approx(1.0)
    assert out.residue_scores[0] > out.residue_scores[1]
    assert out.connectivity_matrix is not None
    mat = np.asarray(out.connectivity_matrix)
    assert mat[0, 3] == pytest.approx(1.8)
    assert mat[3, 0] == pytest.approx(1.8)
    assert mat[1, 4] == pytest.approx(0.0)


def test_frustratometer_parsers_handle_missing_files_gracefully(tmp_path: Path) -> None:
    f_dens = parse_frustratometer_5adens_file(tmp_path / "missing_5adens", [], 4)
    assert np.all(f_dens == 0.0)
    f_scores, f_mat = parse_frustratometer_configurational_file(tmp_path / "missing_conf", [], 4)
    assert np.all(f_scores == 0.0) and f_mat.shape == (4, 4)


def test_proflex_parser_unit(tmp_path: Path) -> None:
    struct, _ = _make_synthetic_structure(n_residues=6, chain_id="A")
    rmap = write_cleaned_pdb(struct, tmp_path / "syn2.pdb")
    n = len(struct.residues)
    # b = (f + 1) * 49.5 -> b=99.0 => +1.0, b=0.0 => -1.0, b=49.5 => 0.0
    flex_pdb = tmp_path / "syn2_H_flex_0001.pdb"
    flex_pdb.write_text(
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00 99.00\n"
        "ATOM      2  H   ALA A  10       0.000   0.000   1.000  1.00  0.00\n"
        "ATOM      3  CA  LEU A  11       1.000   0.000   0.000  1.00 49.50\n"
        "ATOM      4  CA  VAL A  12       2.000   0.000   0.000  1.00  0.00\n",
        encoding="utf-8",
    )
    scores_pf = parse_proflex_flex_pdb(flex_pdb, rmap, n)
    assert pytest.approx(scores_pf[0], abs=1e-6) == 1.0
    assert pytest.approx(scores_pf[1], abs=1e-6) == 0.0
    assert pytest.approx(scores_pf[2], abs=1e-6) == -1.0


def test_proflex_solver_mocked_subprocess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    struct, graph = _make_synthetic_structure(n_residues=6, chain_id="A")
    ortho = [struct.residues[0].key]
    fake_bin = tmp_path / "fake_tool"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    def _fake_pf_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cwd = Path(kwargs["cwd"])
        if "-NOFLIP" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n",
                "",
            )
        (cwd / "syn1_H_flex_0001.pdb").write_text(
            "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00 74.25\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_pf_run)
    out_pf = ProFlexRigiditySolver(proflex_bin=fake_bin, reduce_bin=fake_bin, proflex_home=tmp_path).solve(
        struct, graph, ortho
    )
    assert pytest.approx(out_pf.residue_scores[0], abs=1e-6) == 0.5


# ---------------------------------------------------------------------------
# Real-tool integration tests
# ---------------------------------------------------------------------------


def _ohm_frust_tools_available() -> bool:
    try:
        resolve_tool("ohm")
        resolve_tool("ohm-contacts")
        return biophys_python_path().exists()
    except FileNotFoundError:
        return False


def _proflex_available() -> bool:
    try:
        return resolve_tool("proflex").exists()
    except FileNotFoundError:
        return False


@pytest.mark.requires_structures
@pytest.mark.skipif(not _ohm_frust_tools_available(), reason="Local .tools/ Ohm/Frustratometer not installed")
def test_real_ohm_and_frustratometer_on_tier1_sample_with_invariance_and_r3() -> None:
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

    solvers: list[Any] = [
        OhmSolver(rounds=1000, corr_rounds=50),
        OhmDetrendedSolver(rounds=1000, corr_rounds=50),
        FrustratometerSolver(ndecoys=20000),
    ]
    for solver in solvers:
        out = SolverOutput.model_validate(solver.solve(struct, graph, entry.orthosteric_residues, seed=42))
        scores = np.asarray(out.residue_scores, dtype=np.float64)
        assert len(scores) == len(struct.residues)
        assert float(np.std(scores)) > 0.0
        inv = _run_se3_permutation_invariance_check(solver, struct, graph, entry, scores, seed=42)
        assert inv["passed"] is True, f"{solver.metadata.solver_name} failed invariance: {inv}"

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    for r3_ok in (OhmSolver(rounds=300), OhmDetrendedSolver(rounds=300)):
        out_r3 = SolverOutput.model_validate(r3_ok.solve(s_r3, g_r3, entry.orthosteric_residues, seed=42))
        inv_r3 = _run_se3_permutation_invariance_check(
            r3_ok, s_r3, g_r3, entry, np.asarray(out_r3.residue_scores, dtype=np.float64), seed=42
        )
        assert inv_r3["passed"] is True, f"{r3_ok.metadata.solver_name} failed R3 invariance: {inv_r3}"

    with pytest.raises(RuntimeError):
        FrustratometerSolver().solve(s_r3, g_r3, entry.orthosteric_residues, seed=42)


@pytest.mark.requires_structures
def test_real_proflex_se3_permutation_invariance() -> None:
    if not _proflex_available():
        pytest.skip("External ProFlex toolchain not installed in .tools/")
    cif = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
    if not cif.exists():
        pytest.skip("Layer B 1BTL.cif not present locally")
    struct = load_and_clean_structure(cif)
    graph = build_structural_graph(struct)
    ortho = [k for k in ("A:70", "A:73", "A:130", "A:166", "A:234") if k in struct.key_to_idx]

    solver = ProFlexRigiditySolver()
    out_orig = solver.solve(struct, graph, ortho, seed=42)
    assert len(out_orig.residue_scores) == len(struct.residues)
    assert float(np.std(out_orig.residue_scores)) > 0.0

    struct_p, graph_p, inv_perm = _se3_permute(struct, graph, seed=2026)
    out_perm = solver.solve(struct_p, graph_p, ortho, seed=42)
    realigned = np.asarray(out_perm.residue_scores, dtype=np.float64)[inv_perm]
    orig_arr = np.asarray(out_orig.residue_scores, dtype=np.float64)
    max_drift = float(np.max(np.abs(orig_arr - realigned)))
    assert max_drift <= 1e-6, f"proflex_rigidity SE(3)+perm drift={max_drift:.3e} > 1e-6"
