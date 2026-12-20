"""Unit and integration tests mirroring ``src/allostery/ml/pocket_descriptors.py`` 1-to-1."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._ml_runtime import (
    get_model_checkpoint_sha256,
    measure_raw_vs_canonical_se3_drift,
    ml_tool_path,
)
from allostery._shared import write_cleaned_pdb
from allostery.interface import AllostericSolver, SolverOutput
from allostery.ml import (
    ML_SOLVER_REGISTRY,
    TRADITIONAL_ML_SOLVER_REGISTRY,
    TRADITIONAL_ML_SOLVERS,
    pocket_descriptors,
)
from allostery.ml.pocket_descriptors import (
    FPocketDrugScoreSolver,
    FPocketPocketScoreSolver,
    P2RankSolver,
    _resolve_p2rank_java_home,
    parse_fpocket_drug_scores,
    parse_fpocket_pocket_scores,
    parse_p2rank_residues_csv,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


def test_parse_fpocket_pocket_scores_negative_pls_sentinel(tmp_path: Path) -> None:
    """Regression test: negative HEADER 0 PLS pockets must NOT clip into 0.0 background."""
    rmap = [{"pdb_chain": "A", "resseq": 10 + i, "icode": "", "idx": i} for i in range(6)]
    out_dir = tmp_path / "neg_out"
    pdir = out_dir / "pockets"
    pdir.mkdir(parents=True)

    (pdir / "pocket1_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : 0.420\n"
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    (pdir / "pocket2_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : -0.250\n"
        "ATOM      1  CA  LEU A  11       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  VAL A  12       2.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    (pdir / "pocket3_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : -0.989\n"
        "ATOM      1  CA  VAL A  12       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  PHE A  13       3.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )

    scores, n_pockets = parse_fpocket_pocket_scores(out_dir, rmap, 6)
    assert n_pockets == 3
    expected_bg = -0.989 - 1.0
    assert scores[0] == pytest.approx(0.42)
    assert scores[1] == pytest.approx(-0.25)
    assert scores[2] == pytest.approx(-0.25)
    assert scores[3] == pytest.approx(-0.989)
    assert scores[4] == pytest.approx(expected_bg)
    assert scores[5] == pytest.approx(expected_bg)
    assert scores[0] > scores[1] > scores[3] > scores[4]

    pos_dir = tmp_path / "pos_out"
    (pos_dir / "pockets").mkdir(parents=True)
    (pos_dir / "pockets" / "pocket1_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : 0.750\n"
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    pos_scores, n_pos = parse_fpocket_pocket_scores(pos_dir, rmap, 6)
    assert n_pos == 1
    assert pos_scores[0] == pytest.approx(0.75)
    assert pos_scores[1] == pytest.approx(0.0)


def test_traditional_ml_registry_and_metadata_contracts() -> None:
    assert TRADITIONAL_ML_SOLVER_REGISTRY is ML_SOLVER_REGISTRY
    assert tuple(TRADITIONAL_ML_SOLVER_REGISTRY) == TRADITIONAL_ML_SOLVERS
    assert len(TRADITIONAL_ML_SOLVER_REGISTRY) >= 1
    for name in ("fpocket", "fpocket_drug_score", "p2rank"):
        assert name in TRADITIONAL_ML_SOLVER_REGISTRY

    fp_pls = FPocketPocketScoreSolver()
    fp = FPocketDrugScoreSolver()
    pr = P2RankSolver()

    for solver in (fp_pls, fp, pr):
        assert isinstance(solver, AllostericSolver)
        assert solver.metadata.paradigm == "ml_dl"
        assert solver.metadata.taxonomy_group == "traditional_ml"
        assert solver.metadata.family == "pocket_descriptors"
        assert solver.metadata.track == "B"
        assert solver.metadata.uses_external_ml is True
        assert solver.metadata.uses_orthosteric_seed is False
        assert solver.metadata.r3_policy == "unsupported"
        assert solver.metadata.hyperparameters["canonicalized_for_se3"] is True

    assert fp_pls.metadata.solver_name == "fpocket"
    assert fp_pls.metadata.training_source == "FPocket423_5FeatureLinear_LigandPockets"
    assert fp_pls.metadata.hyperparameters["tool"] == "fpocket 4.2.3"
    assert "pscoring.c:241-247" in fp_pls.metadata.hyperparameters["upstream_layer_c_note"]
    assert fp_pls.metadata.raw_native_se3_drift == pytest.approx(0.1212)
    assert fp_pls.metadata.raw_native_se3_drift != fp.metadata.raw_native_se3_drift
    assert fp_pls.metadata.hyperparameters["checkpoint_sha256"] == get_model_checkpoint_sha256("fpocket")
    assert fp_pls.metadata.leakage_clean_targets is not None
    assert len(fp_pls.metadata.leakage_clean_targets) == 12
    assert "12/27" in fp_pls.metadata.hyperparameters["leakage_audit_note"]
    assert "post-2010" in fp_pls.metadata.hyperparameters["leakage_audit_note"]

    assert fp.metadata.solver_name == "fpocket_drug_score"
    assert fp.metadata.training_source == "Crystal_Holo_DCD_NRDD_3DescriptorLogistic"
    assert fp.metadata.hyperparameters["tool"] == "fpocket 4.2.3"
    assert "pscoring.c:271-287" in fp.metadata.hyperparameters["upstream_layer_c_note"]
    assert fp.metadata.raw_native_se3_drift == pytest.approx(0.1294)
    assert fp.metadata.leakage_clean_targets is not None
    assert len(fp.metadata.leakage_clean_targets) == 12
    assert "12/27" in fp.metadata.hyperparameters["leakage_audit_note"]
    assert "post-2010" in fp.metadata.hyperparameters["leakage_audit_note"]

    assert pr.metadata.solver_name == "p2rank"
    assert pr.metadata.training_source == "Crystal_Holo_CHEN11"
    assert "bfactor" in pr.metadata.hyperparameters["upstream_layer_c_note"]
    assert pr.metadata.leakage_clean_targets is not None
    assert len(pr.metadata.leakage_clean_targets) == 25
    assert "25/27" in pr.metadata.hyperparameters["leakage_audit_note"]
    assert "18/27" in pr.metadata.hyperparameters["leakage_audit_note"]


def test_traditional_ml_solvers_reject_r3(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    r3_struct, r3_graph = make_synthetic_structure(n_residues=8, tier=ResolutionTier.R3)
    for solver in (FPocketPocketScoreSolver(), FPocketDrugScoreSolver(), P2RankSolver()):
        with pytest.raises(RuntimeError, match="Tier R3"):
            solver.solve(r3_struct, r3_graph, ["A:10"])


def test_parse_fpocket_scores_distinguishes_header_0_and_header_1(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=6, chain_id="A")
    pdb_path = tmp_path / "syn1.pdb"
    residue_map = write_cleaned_pdb(struct, pdb_path)

    out_dir = tmp_path / "syn1_out"
    pockets_dir = out_dir / "pockets"
    pockets_dir.mkdir(parents=True)

    (pockets_dir / "pocket1_atm.pdb").write_text(
        "\n".join(
            [
                "HEADER 0  - Pocket Score                      : 0.9900",
                "HEADER 1  - Drug Score                        : 0.2500",
                "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C",
                "ATOM      2  CA  LEU A  11       0.000   0.000   1.500  1.00  0.00           C",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (pockets_dir / "pocket2_atm.pdb").write_text(
        "\n".join(
            [
                "HEADER 0  - Pocket Score                      : 0.1000",
                "HEADER 1  - Drug Score                        : 0.7200",
                "ATOM      3  CA  LEU A  11       0.000   0.000   1.500  1.00  0.00           C",
                "ATOM      4  CA  VAL A  12       0.000   0.000   3.000  1.00  0.00           C",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    pocket_scores, n_pockets_pls = parse_fpocket_pocket_scores(out_dir, residue_map, len(struct.residues))
    assert n_pockets_pls == 2
    assert pocket_scores[0] == pytest.approx(0.99)
    assert pocket_scores[1] == pytest.approx(0.99)
    assert pocket_scores[2] == pytest.approx(0.10)

    drug_scores, n_pockets = parse_fpocket_drug_scores(out_dir, residue_map, len(struct.residues))
    assert n_pockets == 2
    assert drug_scores[0] == pytest.approx(0.25)
    assert drug_scores[1] == pytest.approx(0.72)
    assert drug_scores[2] == pytest.approx(0.72)
    assert drug_scores[3] == pytest.approx(0.0)


def test_parse_p2rank_residues_csv(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=5, chain_id="A")
    pdb_path = tmp_path / "syn1.pdb"
    residue_map = write_cleaned_pdb(struct, pdb_path)

    csv_path = tmp_path / "syn1.pdb_residues.csv"
    csv_path.write_text(
        "\n".join(
            [
                "  chain, residue_label, residue_name, score, zscore, probability, pocket",
                "  A,   10, ALA,  0.3113,  -0.2060,   0.0149, 0",
                "  A,   12, VAL,  5.1200,   2.4000,   0.6420, 1",
                "  A,   14, GLU,  1.2000,   0.5000,   0.1250, 2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    scores = parse_p2rank_residues_csv(csv_path, residue_map, len(struct.residues))
    assert scores[0] == pytest.approx(0.0149)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(0.6420)
    assert scores[3] == pytest.approx(0.0)
    assert scores[4] == pytest.approx(0.1250)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("chain, residue_label, score\nA, 10, 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="probability"):
        parse_p2rank_residues_csv(bad_csv, residue_map, len(struct.residues))


def test_traditional_ml_preserve_order_and_java_home_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, graph = make_synthetic_structure(n_residues=6, chain_id="A")
    observed_preserve: list[bool] = []
    orig_write = pocket_descriptors.write_cleaned_pdb

    def spy_write(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        observed_preserve.append(bool(kwargs.get("preserve_order", False)))
        return orig_write(*args, **kwargs)

    def fake_run_fpocket(pdb_path: Path, **kwargs: Any) -> Path:
        out_dir = pdb_path.parent / f"{pdb_path.stem}_out"
        (out_dir / "pockets").mkdir(parents=True, exist_ok=True)
        return out_dir

    def fake_p2rank_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pdb_path = Path(cmd[cmd.index("-f") + 1])
        out_dir = Path(cmd[cmd.index("-o") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{pdb_path.name}_residues.csv").write_text(
            "chain, residue_label, residue_name, score, zscore, probability, pocket\nA, 10, ALA, 1.0, 0.5, 0.5, 1\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(pocket_descriptors, "write_cleaned_pdb", spy_write)
    monkeypatch.setattr(pocket_descriptors, "run_fpocket", fake_run_fpocket)
    monkeypatch.setattr(subprocess, "run", fake_p2rank_run)

    fake_prank = tmp_path / "prank"
    fake_prank.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_java_home = tmp_path / "jdk"
    (fake_java_home / "bin").mkdir(parents=True)
    (fake_java_home / "bin" / "java").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    FPocketPocketScoreSolver(canonicalize_se3=False).solve(struct, graph, [])
    FPocketDrugScoreSolver(canonicalize_se3=False).solve(struct, graph, [])
    P2RankSolver(prank_bin=fake_prank, java_home=fake_java_home, canonicalize_se3=False).solve(struct, graph, [])
    P2RankSolver(prank_bin=fake_prank, java_home=fake_java_home, canonicalize_se3=True).solve(struct, graph, [])
    assert observed_preserve == [True, True, True, False]

    # Native Linux JAVA_HOME fallback when .tools/envs/ml_java is absent
    monkeypatch.setattr(pocket_descriptors, "ml_tool_path", lambda rel: tmp_path / "missing" / rel)
    monkeypatch.setenv("JAVA_HOME", str(fake_java_home))
    assert _resolve_p2rank_java_home() == fake_java_home


@pytest.mark.requires_structures
def test_traditional_ml_real_solvers_on_tier1_sample_and_se3_invariance(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
) -> None:
    if not ml_tool_path("envs/biophys/bin/fpocket").exists():
        pytest.skip("Local .tools/ ML binaries not provisioned")

    struct, graph, ortho_keys = reference_structure_r1
    for scls in (FPocketPocketScoreSolver, FPocketDrugScoreSolver, P2RankSolver):
        canon_solver = scls(canonicalize_se3=True)
        raw_solver = scls(canonicalize_se3=False)

        out = canon_solver.solve(struct, graph, ortho_keys, seed=42)
        validated = SolverOutput.model_validate(out)
        arr = np.asarray(validated.residue_scores, dtype=np.float64)
        assert arr.shape == (len(struct.residues),)
        assert np.all(np.isfinite(arr))
        assert float(np.max(arr)) > float(np.min(arr))

        drift = measure_raw_vs_canonical_se3_drift(
            lambda s, rs=raw_solver: rs.solve(s, graph, ortho_keys, seed=42),
            lambda s, cs=canon_solver: cs.solve(s, graph, ortho_keys, seed=42),
            struct,
            seed=42,
        )
        assert drift["canonical_passed"] is True
        assert drift["canonicalized_se3_drift"] <= 1e-6
