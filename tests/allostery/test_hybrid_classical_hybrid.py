"""Unit and integration tests mirroring ``src/allostery/hybrid/classical_hybrid.py`` 1-to-1."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._shared import biophys_python_path, write_sequential_cleaned_pdb
from allostery.hybrid import classical_hybrid as ch
from allostery.hybrid.classical_hybrid import (
    APOPSolver,
    ESSAFPocketSolver,
    parse_apop_payload,
    parse_essa_fpocket_payload,
)
from allostery.interface import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


def test_hcc_solvers_metadata_and_contract() -> None:
    essa = ESSAFPocketSolver()
    apop = APOPSolver()

    for solver, expected_name in ((essa, "essa_fpocket"), (apop, "apop")):
        assert isinstance(solver, AllostericSolver)
        meta = solver.metadata
        assert meta.solver_name == expected_name
        assert meta.paradigm == "hybrid_prior"
        assert meta.taxonomy_group == "hybrid"
        assert meta.hybrid_subtype == "H-CC"
        assert meta.hardware_tier == "classical_cpu_gpu"
        assert meta.track == "B"
        assert meta.uses_orthosteric_seed is False
        assert meta.uses_custom_graph is True
        assert meta.uses_external_ml is False
        assert meta.r3_policy == "unsupported"
        assert meta.uses_se3_canonicalization is True
        assert meta.raw_native_se3_drift is not None and meta.raw_native_se3_drift > 0.0
        assert meta.hyperparameters["uses_fpocket_ml_score"] is False
        assert "FPocket 4.2.3" in meta.hyperparameters["tool"]
        assert solver._timeout_sec is None
    assert "Kumar, Kaynak, Dorman, Doruker & Jernigan (2023)" in apop.metadata.hyperparameters["citation"]
    assert "10.1093/bioinformatics/btad275" in apop.metadata.hyperparameters["citation"]

    disclosures = apop.metadata.hyperparameters["upstream_disclosures"]
    assert all("m1_d3" not in k for k in apop.metadata.hyperparameters)
    assert "allostery_py_170_197" in disclosures
    assert "allostery_py_219_227" in disclosures
    assert "allostery_py_220_225" in disclosures


def test_hcc_solvers_reject_r3(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    r3, graph = make_synthetic_structure(n_residues=5, tier=ResolutionTier.R3, multichain=True)
    for solver in (ESSAFPocketSolver(), APOPSolver()):
        with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2|heavy"):
            solver.solve(r3, graph, [])


def test_sequential_pdb_and_offline_parsers(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=5, tier=ResolutionTier.R1, multichain=True, with_icodes=True)
    pdb_path = tmp_path / "seq.pdb"
    rmap = write_sequential_cleaned_pdb(struct, pdb_path)
    assert len(rmap) == len(struct.residues)
    pairs = [(r["pdb_chain"], r["resseq"]) for r in rmap]
    assert len(set(pairs)) == len(rmap)
    assert all(r["icode"] == "" for r in rmap)

    essa_payload = {
        "n_pockets": 2,
        "ranked_pockets": [
            {
                "rank": 1,
                "pocket_id": 2,
                "essa_max": 2.4,
                "essa_med": 1.1,
                "lhd_zscore": 0.8,
                "residues": [[rmap[0]["pdb_chain"], rmap[0]["resseq"], ""]],
            },
            {
                "rank": 2,
                "pocket_id": 1,
                "essa_max": -0.5,
                "essa_med": -0.6,
                "lhd_zscore": float("nan"),
                "residues": [[rmap[3]["pdb_chain"], rmap[3]["resseq"], ""]],
            },
        ],
    }
    s_essa = parse_essa_fpocket_payload(essa_payload, rmap, len(struct.residues))
    assert np.all(np.isfinite(s_essa))
    assert s_essa[rmap[0]["idx"]] > s_essa[rmap[3]["idx"]] > 0.0
    assert s_essa[rmap[2]["idx"]] == 0.0

    apop_payload = {
        "n_pockets": 2,
        "pockets": [
            {
                "pocket_file": "pocket1_atm.pdb",
                "pocket_key": "pocket1",
                "apop_score": 1.25,
                "residues": [f"{rmap[1]['resseq']}{rmap[1]['pdb_chain']}"],
            },
            {
                "pocket_file": "pocket2_atm.pdb",
                "pocket_key": "pocket2",
                "apop_score": -1.10,
                "residues": [f"{rmap[4]['resseq']}{rmap[4]['pdb_chain']}"],
            },
        ],
    }
    s_apop = parse_apop_payload(apop_payload, rmap, len(struct.residues))
    assert np.all(np.isfinite(s_apop))
    assert s_apop[rmap[1]["idx"]] > s_apop[rmap[4]["idx"]] > 0.0
    assert s_apop[rmap[2]["idx"]] == 0.0

    assert np.all(parse_essa_fpocket_payload({"ranked_pockets": []}, rmap, 5) == 0.0)
    assert np.all(parse_apop_payload({"pockets": []}, rmap, 5) == 0.0)


def test_essa_fpocket_5mo4_prody_rankpockets_rounding_parity(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """parse_essa_fpocket_payload matches ProDy ESSA.rankPockets() rounding."""
    assert "write_sequential_cleaned_pdb" not in ch.__all__
    struct, _ = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R1, chain_id="A")
    rmap = write_sequential_cleaned_pdb(struct, tmp_path / "syn.pdb")

    # Exact 5MO4 Top-1 case where unrounded essa_max reversed ProDy's Pocket 1 vs Pocket 27:
    # round(2.7916, 1) == round(2.8440, 1) == 2.8, so LHD z-score MUST break the tie -> P1 > P25 > P27.
    payload_5mo4 = {
        "n_pockets": 4,
        "ranked_pockets": [
            {
                "rank": 1,
                "pocket_id": 1,
                "essa_max": 2.7916,
                "essa_med": 1.40,
                "lhd_zscore": 3.4291,
                "residues": [[rmap[0]["pdb_chain"], rmap[0]["resseq"], ""]],
            },
            {
                "rank": 2,
                "pocket_id": 25,
                "essa_max": 2.7916,
                "essa_med": 1.10,
                "lhd_zscore": 0.7282,
                "residues": [[rmap[1]["pdb_chain"], rmap[1]["resseq"], ""]],
            },
            {
                "rank": 3,
                "pocket_id": 27,
                "essa_max": 2.8440,
                "essa_med": 1.05,
                "lhd_zscore": 0.0979,
                "residues": [[rmap[2]["pdb_chain"], rmap[2]["resseq"], ""]],
            },
            {
                "rank": 4,
                "pocket_id": 9,
                "essa_max": 2.9600,  # rounds to 3.0 -> strictly beats 2.8 tier even with huge negative LHD
                "essa_med": 0.90,
                "lhd_zscore": -1000.0,
                "residues": [[rmap[3]["pdb_chain"], rmap[3]["resseq"], ""]],
            },
        ],
    }
    scores = parse_essa_fpocket_payload(payload_5mo4, rmap, len(struct.residues))
    assert scores[rmap[3]["idx"]] > scores[rmap[0]["idx"]] > scores[rmap[1]["idx"]] > scores[rmap[2]["idx"]] > 0.0
    assert scores[rmap[4]["idx"]] == 0.0


def test_hcc_preserve_order_respects_canonicalize_flag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """canonicalize_se3=False forwards preserve_order=True on H-CC solvers."""
    import json
    import subprocess

    struct, graph = make_synthetic_structure(n_residues=4, tier=ResolutionTier.R1, chain_id="A")
    fake_py = tmp_path / "python"
    fake_fp = tmp_path / "fpocket"
    fake_apop_repo = tmp_path / "apop_repo"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_fp.write_text("#!/bin/sh\n", encoding="utf-8")
    (fake_apop_repo / "src").mkdir(parents=True)
    (fake_apop_repo / "src" / "allostery.py").write_text("# stub\n", encoding="utf-8")

    seen_preserve: list[bool] = []
    orig_write = ch.write_cleaned_pdb

    def _spy_write(s: CleanedStructure, pdb_path: Path, **kwargs: Any) -> Any:
        seen_preserve.append(bool(kwargs.get("preserve_order", False)))
        return orig_write(s, pdb_path, **kwargs)

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        out_json = Path(cmd[-1])
        if out_json.name == "essa_fpocket_out.json":
            out_json.write_text(json.dumps({"n_pockets": 0, "ranked_pockets": []}), encoding="utf-8")
        else:
            out_json.write_text(json.dumps({"n_pockets": 0, "pockets": []}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ch, "write_cleaned_pdb", _spy_write)
    monkeypatch.setattr(ch.subprocess, "run", _fake_run)

    ESSAFPocketSolver(biophys_python=fake_py, fpocket_bin=fake_fp, canonicalize_se3=False).solve(struct, graph, [])
    ESSAFPocketSolver(biophys_python=fake_py, fpocket_bin=fake_fp, canonicalize_se3=True).solve(struct, graph, [])
    APOPSolver(
        apop_repo=fake_apop_repo,
        biophys_python=fake_py,
        fpocket_bin=fake_fp,
        canonicalize_se3=False,
    ).solve(struct, graph, [])
    APOPSolver(
        apop_repo=fake_apop_repo,
        biophys_python=fake_py,
        fpocket_bin=fake_fp,
        canonicalize_se3=True,
    ).solve(struct, graph, [])

    assert seen_preserve == [True, False, True, False]


@pytest.mark.requires_structures
def test_hcc_solvers_layer_b_invariance(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    se3_permute: Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]],
) -> None:
    if not biophys_python_path().exists():
        pytest.skip("Isolated biophys env not provisioned locally")

    struct, graph, _ortho = reference_structure_r1
    xform, xform_graph, inv_perm = se3_permute(struct, graph, seed=42)

    for solver in (ESSAFPocketSolver(), APOPSolver()):
        out1 = SolverOutput.model_validate(solver.solve(struct, graph, [], seed=42))
        out2 = SolverOutput.model_validate(solver.solve(xform, xform_graph, [], seed=42))
        arr1 = np.asarray(out1.residue_scores, dtype=np.float64)
        arr2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
        assert np.all(np.isfinite(arr1))
        assert float(np.ptp(arr1)) > 1e-6
        drift = float(np.max(np.abs(arr2 - arr1)))
        assert drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={drift:.3e} > 1e-6"
