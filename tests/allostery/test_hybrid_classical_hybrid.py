"""Unit and integration tests mirroring ``src/allostery/hybrid/classical_hybrid.py`` 1-to-1."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from allostery._shared import biophys_python_path, write_sequential_cleaned_pdb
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
        assert meta.track == "B"
        assert meta.uses_orthosteric_seed is False
        assert meta.uses_custom_graph is True
        assert meta.uses_external_ml is False
        assert meta.r3_policy == "unsupported"
        assert meta.uses_se3_canonicalization is True
        assert meta.hyperparameters["uses_fpocket_ml_score"] is False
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
    struct, _ = make_synthetic_structure(
        n_residues=5, tier=ResolutionTier.R1, multichain=True, with_icodes=True
    )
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
