"""Unit and integration tests for allostery.hybrid.classical_hybrid.

Mirrors ``src/allostery/hybrid/classical_hybrid.py`` 1-to-1, verifying offline
metadata compliance, parser logic, 1-pocket NaN guards, R3 rejection, sequential
PDB numbering without insertion-code collisions, and live Layer B (``1BTL`` / ``3CHY``)
SE(3)+permutation invariance for ``ESSAFPocketSolver`` and ``APOPSolver``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from allostery._learned_shared import apply_se3_permutation
from allostery.classical._shared import REPO_ROOT, biophys_python_path
from allostery.hybrid.classical_hybrid import (
    APOPSolver,
    ESSAFPocketSolver,
    parse_apop_payload,
    parse_essa_fpocket_payload,
    write_sequential_cleaned_pdb,
)
from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, build_structural_graph, load_and_clean_structure
from evalpipe.models import ResidueInfo, ResolutionTier


def _make_synthetic_structure(
    *,
    tier: ResolutionTier = ResolutionTier.R1,
    with_icodes: bool = False,
) -> CleanedStructure:
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.2, 0.0],
            [11.4, 0.0, 0.5],
            [15.2, 0.3, 0.2],
        ],
        dtype=np.float64,
    )
    residues: list[ResidueInfo] = []
    heavy: list[list[tuple[str, str, np.ndarray]]] = []
    seq_ids = [100, 100, 101, 102, 103] if with_icodes else [1, 2, 3, 4, 5]
    icodes = ["", "A", "", "", ""] if with_icodes else ["", "", "", "", ""]
    for i in range(len(coords)):
        pt = coords[i]
        ch = "A" if i < 3 else "A-2"
        key = f"{ch}:{seq_ids[i]}{icodes[i]}"
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_ids[i],
                ins_code=icodes[i],
                comp="ALA",
                ca_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                cb_or_centroid_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                rsasa=0.5,
                ca_neighbors_10a=4,
            )
        )
        if tier == ResolutionTier.R3:
            heavy.append([("CA", "C", pt)])
        else:
            heavy.append(
                [
                    ("N", "N", pt + np.array([-0.5, 0.0, 0.0])),
                    ("CA", "C", pt),
                    ("C", "C", pt + np.array([0.5, 0.0, 0.0])),
                    ("O", "O", pt + np.array([0.5, 0.5, 0.0])),
                    ("CB", "C", pt + np.array([0.0, 0.8, 0.0])),
                ]
            )
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    return CleanedStructure(
        pdb_id="SYN_HCC",
        cif_path="syn_hcc.cif",
        chains=["A", "A-2"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0 if tier != ResolutionTier.R3 else None,
        title="Synthetic H-CC",
        resolution_tier=tier,
        b_factor_valid=tier == ResolutionTier.R1,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(len(coords), 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(len(coords), 4, dtype=np.int64),
        z_b_array=np.zeros(len(coords), dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy,
    )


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

    # Verify M1-D3 upstream bug disclosure on APOP
    disclosures = apop.metadata.hyperparameters["m1_d3_upstream_disclosures"]
    assert "allostery_py_170_197" in disclosures
    assert "allostery_py_219_227" in disclosures
    assert "allostery_py_220_225" in disclosures


def test_hcc_solvers_reject_r3() -> None:
    r3 = _make_synthetic_structure(tier=ResolutionTier.R3)
    graph = build_structural_graph(r3)
    for solver in (ESSAFPocketSolver(), APOPSolver()):
        with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2|heavy"):
            solver.solve(r3, graph, [])


def test_sequential_pdb_and_offline_parsers(tmp_path: Path) -> None:
    struct = _make_synthetic_structure(tier=ResolutionTier.R1, with_icodes=True)
    pdb_path = tmp_path / "seq.pdb"
    rmap = write_sequential_cleaned_pdb(struct, pdb_path)
    assert len(rmap) == len(struct.residues)
    # All (pdb_chain, resseq) pairs must be unique with empty icode
    pairs = [(r["pdb_chain"], r["resseq"]) for r in rmap]
    assert len(set(pairs)) == len(rmap)
    assert all(r["icode"] == "" for r in rmap)

    # ESSA+FPocket parser: preserves ESSA_max ranking, shifts negative ESSA > 0, handles 1-pocket NaN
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

    # APOP parser: shifts negative z-score averages > 0, preserves ranking, handles 1-pocket 0.0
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

    # Empty pocket payloads return finite zeros
    assert np.all(parse_essa_fpocket_payload({"ranked_pockets": []}, rmap, 5) == 0.0)
    assert np.all(parse_apop_payload({"pockets": []}, rmap, 5) == 0.0)


@pytest.mark.requires_structures
def test_hcc_solvers_layer_b_invariance() -> None:
    """Day-1 Gate 3 & 4 check on Layer B non-holdout 1BTL (TEM-1 beta-lactamase)."""
    cif = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
    if not cif.exists() or not biophys_python_path().exists():
        pytest.skip("Layer B 1BTL.cif or biophys env not provisioned locally")

    struct = load_and_clean_structure(cif, chains=["A"])
    graph = build_structural_graph(struct)
    xform, _perm, inv_perm = apply_se3_permutation(struct, seed=42)
    xform_graph = build_structural_graph(xform)

    for solver in (ESSAFPocketSolver(), APOPSolver()):
        out1 = SolverOutput.model_validate(solver.solve(struct, graph, [], seed=42))
        out2 = SolverOutput.model_validate(solver.solve(xform, xform_graph, [], seed=42))
        arr1 = np.asarray(out1.residue_scores, dtype=np.float64)
        arr2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
        assert np.all(np.isfinite(arr1))
        assert float(np.ptp(arr1)) > 1e-6
        drift = float(np.max(np.abs(arr2 - arr1)))
        assert drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={drift:.3e} > 1e-6"
