"""Unit and integration tests for allostery.classical.cavity_geometry."""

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
    write_cleaned_pdb,
)
from allostery.classical import cavity_geometry
from allostery.classical._physics_math import adfr_tool_path
from allostery.classical.cavity_geometry import (
    AutoSiteSolver,
    FPocketVolumeSolver,
    GHECOMSolver,
    PyKVFinderSolver,
    parse_autosite_output_dir,
    parse_fpocket_volume_dir,
    parse_ghecom_res_file,
    parse_pykvfinder_output_json,
)
from allostery.interface import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph, load_and_clean_structure
from evalpipe.models import ResolutionTier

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
        assert meta.raw_native_se3_drift is not None

    fp_meta = FPocketVolumeSolver().metadata
    assert fp_meta.hyperparameters["tool"] == "fpocket 4.2.3"
    assert fp_meta.raw_native_se3_drift == pytest.approx(0.0149)
    assert "HEADER 10" in fp_meta.hyperparameters["score_field"]

    gh_meta = GHECOMSolver().metadata
    assert gh_meta.raw_native_se3_drift == pytest.approx(100.0)

    kv_meta = PyKVFinderSolver().metadata
    assert kv_meta.raw_native_se3_drift == pytest.approx(123.34)
    assert "hydrophobicity_scale" not in kv_meta.hyperparameters
    assert kv_meta.hyperparameters["include_depth"] is False
    assert kv_meta.hyperparameters["include_hydropathy"] is False
    assert kv_meta.hyperparameters["score_aggregation"] == "max_over_lining_cavities_of_volume"
    assert kv_meta.hyperparameters["r3_compatible"] is False

    as_meta = AutoSiteSolver().metadata
    assert as_meta.raw_native_se3_drift == pytest.approx(39.9733)
    assert as_meta.hyperparameters["uses_force_field"] is True
    assert "AutoGrid 4.2.7" in as_meta.hyperparameters["force_field_note"]
    assert "v_buriedness_sq_div_rg" in as_meta.hyperparameters["score_aggregation"]
    assert as_meta.hyperparameters["r3_compatible"] is False


def test_cavity_geometry_r3_incompatibility_raises_clean_runtime_error(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=10, tier=ResolutionTier.R3, chain_id="AAA")
    for solver in (FPocketVolumeSolver(), GHECOMSolver(), PyKVFinderSolver(), AutoSiteSolver()):
        with pytest.raises(RuntimeError, match="R3"):
            solver.solve(struct, graph, ["AAA:10"], seed=42)


def test_fpocket_volume_solver_mocked_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=8, chain_id="AAA")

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


def test_ghecom_solver_mocked_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=6, chain_id="AAA")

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
    vol, n_v = parse_fpocket_volume_dir(tmp_path / "missing_out", [], 4)
    assert n_v == 0 and np.all(vol == 0.0)
    g_scores = parse_ghecom_res_file(tmp_path / "missing.res", [], 4)
    assert np.all(g_scores == 0.0)


def test_pykvfinder_and_autosite_parsers_unit(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=6, chain_id="A")
    rmap = write_cleaned_pdb(struct, tmp_path / "syn2.pdb")
    n = len(struct.residues)

    # 1. pyKVFinder parser: official Guerra (2021) cavity volume
    scores_kv = parse_pykvfinder_output_json(
        {
            "volume": {"KAA": 40.0, "KAB": 10.0},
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


def test_pykvfinder_and_autosite_mocked_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=6, chain_id="A")
    ortho = [struct.residues[0].key]
    fake_bin = tmp_path / "fake_tool"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    # 1. Mock PyKVFinderSolver
    def _fake_kv_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_json = Path(cmd[4])
        out_json.write_text(
            json.dumps(
                {
                    "ncav": 1,
                    "volume": {"KAA": 25.0},
                    "avg_depth": {"KAA": 1.0},
                    "residues": {"KAA": [["11", "A", "LEU"]]},
                }
            ),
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

    # 3. Verify canonicalize_se3=False forwards preserve_order=True to write_cleaned_pdb
    observed_preserve: list[bool] = []
    orig_write = cavity_geometry.write_cleaned_pdb

    def spy_write(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        observed_preserve.append(bool(kwargs.get("preserve_order", False)))
        return orig_write(*args, **kwargs)

    monkeypatch.setattr(cavity_geometry, "write_cleaned_pdb", spy_write)
    monkeypatch.setattr(subprocess, "run", _fake_kv_run)
    PyKVFinderSolver(biophys_python=fake_bin, canonicalize_se3=False).solve(struct, graph, ortho)
    PyKVFinderSolver(biophys_python=fake_bin, canonicalize_se3=True).solve(struct, graph, ortho)
    assert observed_preserve == [True, False]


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

    for solver in (FPocketVolumeSolver(), GHECOMSolver()):
        out = SolverOutput.model_validate(solver.solve(struct, graph, entry.orthosteric_residues, seed=42))
        scores = np.asarray(out.residue_scores, dtype=np.float64)
        assert len(scores) == len(struct.residues)
        assert float(np.std(scores)) > 0.0
        inv = run_se3_permutation_invariance_check(solver, struct, graph, entry, scores, seed=42)
        assert inv["passed"] is True, f"{solver.metadata.solver_name} failed invariance: {inv}"

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    for r3_fail in (FPocketVolumeSolver(), GHECOMSolver()):
        with pytest.raises(RuntimeError):
            r3_fail.solve(s_r3, g_r3, entry.orthosteric_residues, seed=42)


@pytest.mark.requires_structures
@pytest.mark.parametrize("solver_cls", [PyKVFinderSolver, AutoSiteSolver])
def test_real_pykvfinder_and_autosite_se3_permutation_invariance(
    solver_cls: type[Any],
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    if not _pykv_autosite_available():
        pytest.skip("External pyKVFinder/AutoSite toolchains not installed in .tools/")
    struct, graph, ortho = reference_structure_r1

    solver = solver_cls()
    out_orig = solver.solve(struct, graph, ortho, seed=42)
    assert len(out_orig.residue_scores) == len(struct.residues)
    assert float(np.std(out_orig.residue_scores)) > 0.0

    struct_p, graph_p, inv_perm = se3_permute(struct, graph, seed=2026)
    out_perm = solver.solve(struct_p, graph_p, ortho, seed=42)
    realigned = np.asarray(out_perm.residue_scores, dtype=np.float64)[inv_perm]
    orig_arr = np.asarray(out_orig.residue_scores, dtype=np.float64)
    max_drift = float(np.max(np.abs(orig_arr - realigned)))
    assert max_drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={max_drift:.3e} > 1e-6"
