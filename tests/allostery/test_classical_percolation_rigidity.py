"""Unit and integration tests for allostery.classical.percolation_rigidity."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._shared import (
    REPO_ROOT,
    biophys_python_path,
    degrade_structure_to_r3,
    resolve_tool,
)
from allostery.classical import (
    CLASSICAL_ABLATION_SOLVER_REGISTRY,
    CLASSICAL_SOLVER_REGISTRY,
    percolation_rigidity,
)
from allostery.classical.percolation_rigidity import (
    FrustratometerSolver,
    OhmDetrendedSolver,
    OhmSolver,
    _parse_ohm_matrix,
    parse_frustratometer_5adens_file,
    parse_frustratometer_configurational_file,
)
from allostery.interface import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph, load_and_clean_structure
from evalpipe.models import ResolutionTier

# ---------------------------------------------------------------------------
# Structure-free unit tests
# ---------------------------------------------------------------------------


def test_percolation_rigidity_protocol_and_metadata_compliance() -> None:
    solvers: list[Any] = [
        OhmSolver(),
        OhmDetrendedSolver(),
        FrustratometerSolver(),
    ]
    for solver in solvers:
        assert isinstance(solver, AllostericSolver)
        meta = solver.metadata
        assert meta.paradigm == "classical_physics"
        assert meta.taxonomy_group == "classical"
        assert meta.track == "B"
        assert meta.uses_custom_graph is True
        assert meta.uses_external_ml is False
        assert meta.r3_policy == "unsupported"
        assert meta.uses_se3_canonicalization is True
        assert meta.raw_native_se3_drift is not None
        assert meta.hyperparameters["r3_compatible"] is False

    assert OhmSolver().metadata.uses_orthosteric_seed is True
    assert OhmSolver().metadata.hyperparameters["alpha"] == 4.5
    assert OhmSolver().metadata.raw_native_se3_drift == pytest.approx(1.25)
    assert "upstream_layer_c_note" in OhmSolver().metadata.hyperparameters
    assert OhmDetrendedSolver().metadata.uses_orthosteric_seed is True
    assert OhmDetrendedSolver().metadata.raw_native_se3_drift == pytest.approx(1.1213)
    assert FrustratometerSolver().metadata.uses_orthosteric_seed is False
    assert FrustratometerSolver().metadata.hyperparameters["uses_force_field"] is True
    assert FrustratometerSolver().metadata.raw_native_se3_drift == pytest.approx(11.0)
    assert "5adens" in FrustratometerSolver().metadata.hyperparameters["scoring"]

    # Retired rigidity solver must not exist in registries or module exports
    assert "proflex_rigidity" not in CLASSICAL_SOLVER_REGISTRY
    assert "proflex_rigidity" not in CLASSICAL_ABLATION_SOLVER_REGISTRY
    assert "ProFlexRigiditySolver" not in dir(percolation_rigidity)


def test_percolation_rigidity_r3_incompatibility_raises_clean_runtime_error(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=10, tier=ResolutionTier.R3, chain_id="AAA")
    for solver in (OhmSolver(), OhmDetrendedSolver(), FrustratometerSolver()):
        with pytest.raises(RuntimeError, match="R3"):
            solver.solve(struct, graph, ["AAA:10"], seed=42)

    # Also guard C-alpha-only structures even if resolution_tier is marked R1
    r1_struct, _ = make_synthetic_structure(n_residues=10, tier=ResolutionTier.R1, chain_id="AAA")
    ca_only_struct, ca_only_graph = degrade_structure_to_r3(r1_struct)
    for solver in (OhmSolver(), OhmDetrendedSolver(), FrustratometerSolver()):
        with pytest.raises(RuntimeError, match="R3"):
            solver.solve(ca_only_struct, ca_only_graph, ["AAA:10"], seed=42)


def test_ohm_solver_mocked_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=6, chain_id="AAA")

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


@pytest.mark.parametrize("with_header", [True, False])
def test_ohm_parse_matrix_preserves_2d_indexing_and_header_when_partial_lookup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
    with_header: bool,
) -> None:
    """_parse_ohm_matrix preserves (M, M) indexing and M M header when len(ohm_to_orig) != M."""
    ref_mat = np.arange(1, 26, dtype=np.float64).reshape(5, 5)
    body_lines = [" ".join(f"{v:.1f}" for v in row) for row in ref_mat]
    mat_p = tmp_path / f"mat_{with_header}.corr"
    mat_p.write_text(
        ("\n".join(["5 5", *body_lines]) if with_header else "\n".join(body_lines)) + "\n",
        encoding="utf-8",
    )

    # Passing n_expected=4 for a 5x5 matrix must NOT crash on '5 5' header or scramble rows via ravel()
    parsed = _parse_ohm_matrix(mat_p, n_expected=4)
    assert parsed.shape == (5, 5)
    assert np.allclose(parsed, ref_mat, atol=1e-12)
    assert parsed[1].tolist() == pytest.approx([6.0, 7.0, 8.0, 9.0, 10.0])

    # Raw 2x2 integer matrices without header must NOT be misidentified as a header
    raw_2x2 = tmp_path / "raw_2x2.corr"
    raw_2x2.write_text("2 2\n3 4\n", encoding="utf-8")
    parsed_2x2 = _parse_ohm_matrix(raw_2x2, n_expected=2)
    assert parsed_2x2.shape == (2, 2)
    assert np.allclose(parsed_2x2, [[2.0, 2.0], [3.0, 4.0]], atol=1e-12)

    # Headerless 2x2 int "1 2\n3 4" must NOT strip row 0 as a (1, 2) header
    raw_12_34 = tmp_path / "raw_12_34.corr"
    raw_12_34.write_text("1 2\n3 4\n", encoding="utf-8")
    parsed_12_34 = _parse_ohm_matrix(raw_12_34, n_expected=2)
    assert parsed_12_34.shape == (2, 2)
    assert np.allclose(parsed_12_34, [[1.0, 2.0], [3.0, 4.0]], atol=1e-12)

    # Wrapped headered 2x2 "2 2\n0.0 0.7 0.7 0.0" must reshape cleanly to (2, 2)
    wrapped_2x2 = tmp_path / "wrapped_2x2.corr"
    wrapped_2x2.write_text("2 2\n0.0 0.7 0.7 0.0\n", encoding="utf-8")
    parsed_wrapped = _parse_ohm_matrix(wrapped_2x2, n_expected=2)
    assert parsed_wrapped.shape == (2, 2)
    assert np.allclose(parsed_wrapped, [[0.0, 0.7], [0.7, 0.0]], atol=1e-12)

    # Standard headered 2x2 matrix must also parse cleanly
    hdr_2x2 = tmp_path / "hdr_2x2.corr"
    hdr_2x2.write_text("2 2\n0.0 0.7\n0.7 0.0\n", encoding="utf-8")
    parsed_hdr_2x2 = _parse_ohm_matrix(hdr_2x2, n_expected=2)
    assert parsed_hdr_2x2.shape == (2, 2)
    assert np.allclose(parsed_hdr_2x2, [[0.0, 0.7], [0.7, 0.0]], atol=1e-12)

    # End-to-end OhmSolver remapping when Ohm indexes 5 residues (1..5) and residue 3 is unmapped
    struct, graph = make_synthetic_structure(n_residues=4, chain_id="AAA")
    sym_5x5 = np.zeros((5, 5), dtype=np.float64)
    sym_5x5[0, 4] = sym_5x5[4, 0] = 0.85  # Ohm indices 1 <-> 5 -> orig 0 <-> 3
    sym_5x5[1, 3] = sym_5x5[3, 1] = 0.42  # Ohm indices 2 <-> 4 -> orig 1 <-> 2
    sym_5x5[0, 2] = sym_5x5[2, 0] = 0.99  # Unmapped Ohm index 3 -> must NOT leak into orig matrix

    def fake_run(cmd: list[str], cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        work = Path(cwd)
        if "-oi" in cmd:
            ind_p = work / cmd[cmd.index("-oi") + 1]
            mat_out = work / cmd[cmd.index("-oc") + 1]
            # Ohm 1-based indices 1,2,4,5 map to orig resseq 10,11,12,13; index 3 is an unmapped residue 999
            ind_p.write_text(
                "1 1/A 10/ALA\n2 1/A 11/ALA\n3 1/A 999/ALA\n4 1/A 12/ALA\n5 1/A 13/ALA\n",
                encoding="utf-8",
            )
            mat_out.write_text("5 5\n" + "\n".join("0 0 0 0 0" for _ in range(5)) + "\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) > 1 and cmd[1] == "aci":
            (work / cmd[4]).write_text("0.1 0.2 0.9 0.4 0.8\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) > 1 and cmd[1] == "all":
            corr_p = work / cmd[3]
            lines = [" ".join(f"{v:.4f}" for v in row) for row in sym_5x5]
            if with_header:
                lines = ["5 5", *lines]
            corr_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    solver = OhmSolver(ohm_contacts_bin=tmp_path / "ohm-contacts", ohm_diffuse_bin=tmp_path / "ohm")
    out = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10"], seed=42))
    assert out.residue_scores == pytest.approx([0.1, 0.2, 0.4, 0.8])
    assert out.connectivity_matrix is not None
    c_mat = np.asarray(out.connectivity_matrix, dtype=np.float64)
    assert c_mat.shape == (4, 4)
    assert c_mat[0, 3] == pytest.approx(0.85)
    assert c_mat[3, 0] == pytest.approx(0.85)
    assert c_mat[1, 2] == pytest.approx(0.42)
    assert c_mat[2, 1] == pytest.approx(0.42)
    assert c_mat[0, 1] == pytest.approx(0.0)
    assert c_mat[0, 2] == pytest.approx(0.0)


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
    rmap_fghi = [{"pdb_chain": ch, "resseq": 10, "icode": "", "idx": i} for i, ch in enumerate(["F", "G", "H", "I"])]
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
    rmap_acbd = [{"pdb_chain": ch, "resseq": 10, "icode": "", "idx": i} for i, ch in enumerate(["A", "C", "B", "D"])]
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
    rmap_zcm = [{"pdb_chain": ch, "resseq": 10, "icode": "", "idx": i} for i, ch in enumerate(["Z", "C", "M"])]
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
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=6, chain_id="AAA")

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


@pytest.mark.requires_structures
@pytest.mark.skipif(not _ohm_frust_tools_available(), reason="Local .tools/ Ohm/Frustratometer not installed")
def test_real_ohm_and_frustratometer_on_tier1_sample_with_invariance_and_r3() -> None:
    from evalpipe.invariance import run_se3_permutation_invariance_check
    from evalpipe.models import BenchmarkEntry

    manifest = json.loads((REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8"))
    entry_dict = min(
        (e for e in manifest["entries"] if len(e["apo_chains"]) == 1 and (e.get("apo_resolution_A") or 99.0) <= 3.0),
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
        inv = run_se3_permutation_invariance_check(solver, struct, graph, entry, scores, seed=42)
        assert inv["passed"] is True, f"{solver.metadata.solver_name} failed invariance: {inv}"

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    for r3_fail in (OhmSolver(rounds=300), OhmDetrendedSolver(rounds=300), FrustratometerSolver()):
        with pytest.raises(RuntimeError):
            r3_fail.solve(s_r3, g_r3, entry.orthosteric_residues, seed=42)
