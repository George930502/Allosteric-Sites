"""Unit and integration tests for scripts/reference_biochemistry_r1.py and scripts/litpipe_merge_curation.py."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import litpipe_merge_curation as mc
import reference_biochemistry_r1 as ab

# ---------------------------------------------------------------------------
# 1. B-Factor & Z-score edge cases
# ---------------------------------------------------------------------------


def test_zscore_zero_variance_no_nan() -> None:
    vals = np.array([20.0, 20.0, 20.0, 20.0], dtype=np.float64)
    z, mean, std, zero_var = ab.zscore_values(vals)
    assert zero_var is True
    assert mean == pytest.approx(20.0)
    assert std == 0.0
    assert np.all(np.isfinite(z))
    assert np.all(z == 0.0)


def test_zscore_empty_array() -> None:
    z, mean, std, zero_var = ab.zscore_values(np.array([], dtype=np.float64))
    assert z.size == 0
    assert mean == 0.0
    assert std == 0.0
    assert zero_var is True


def test_zscore_standard_distribution() -> None:
    vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    z, mean, std, zero_var = ab.zscore_values(vals)
    assert zero_var is False
    assert mean == pytest.approx(25.0)
    assert std == pytest.approx(np.std(vals))
    assert float(np.mean(z)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(z)) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Physicochemical heavy-atom interaction classification
# ---------------------------------------------------------------------------


def _make_residue(
    chain: str,
    seq: int,
    comp: str,
    ca_xyz: tuple[float, float, float],
    atoms: list[tuple[str, str, tuple[float, float, float]]],
) -> ab.ResidueRecord:
    heavy = tuple((name, el, np.asarray(xyz, dtype=np.float64)) for name, el, xyz in atoms)
    return ab.ResidueRecord(
        chain=chain,
        seq=seq,
        comp=comp,
        ca_xyz=np.asarray(ca_xyz, dtype=np.float64),
        ca_b=20.0,
        sidechain_b=22.0,
        heavy_atoms=heavy,
    )


def test_interaction_network_classes_and_covalent_exclusion() -> None:
    # Res 0 (LYS, seq 1) and Res 1 (ASP, seq 2): sequential |i-j| == 1 -> MUST be excluded from non-covalent classes
    # Res 2 (ASP, seq 10): salt bridge + H-bond to Res 0 (LYS, seq 1)
    # Res 3 (LEU, seq 20) & Res 4 (VAL, seq 30): hydrophobic C-C <= 4.5 A
    # Res 5 (PHE, seq 40) & Res 6 (PHE, seq 50): aromatic ring centroids <= 5.5 A
    r0 = _make_residue(
        "A", 1, "LYS", (0.0, 0.0, 0.0),
        [("CA", "C", (0.0, 0.0, 0.0)), ("NZ", "N", (2.0, 0.0, 0.0))],
    )
    r1 = _make_residue(
        "A", 2, "ASP", (3.8, 0.0, 0.0),
        [("CA", "C", (3.8, 0.0, 0.0)), ("OD1", "O", (2.5, 0.0, 0.0))],  # very close to r0, but |seq|==1
    )
    r2 = _make_residue(
        "A", 10, "ASP", (0.0, 5.0, 0.0),
        [("CA", "C", (0.0, 5.0, 0.0)), ("OD1", "O", (2.0, 3.0, 0.0))],  # dist to r0 NZ = 3.0 A (H-bond + salt bridge)
    )
    r3 = _make_residue(
        "A", 20, "LEU", (20.0, 0.0, 0.0),
        [("CA", "C", (20.0, 0.0, 0.0)), ("CD1", "C", (22.0, 0.0, 0.0))],
    )
    r4 = _make_residue(
        "A", 30, "VAL", (26.0, 0.0, 0.0),
        [("CA", "C", (26.0, 0.0, 0.0)), ("CG1", "C", (25.8, 0.0, 0.0))],  # dist to r3 CD1 = 3.8 A (hydrophobic)
    )
    ring1 = [
        ("CG", "C", (40.0, 0.0, 0.0)),
        ("CD1", "C", (41.4, 0.0, 0.0)),
        ("CD2", "C", (40.0, 1.4, 0.0)),
        ("CE1", "C", (41.4, 1.4, 0.0)),
        ("CE2", "C", (40.7, 2.1, 0.0)),
        ("CZ", "C", (40.7, -0.7, 0.0)),
    ]
    ring2 = [(n, el, (x, y, z + 4.0)) for n, el, (x, y, z) in ring1]  # centroid separation = 4.0 A <= 5.5 A
    r5 = _make_residue("A", 40, "PHE", (38.0, 0.0, 0.0), [("CA", "C", (38.0, 0.0, 0.0)), *ring1])
    r6 = _make_residue("A", 50, "PHE", (38.0, 0.0, 4.0), [("CA", "C", (38.0, 0.0, 4.0)), *ring2])

    net = ab.build_interaction_network([r0, r1, r2, r3, r4, r5, r6])
    edges = net["edges"]

    # Sequential pair (0, 1) must NOT appear in non-covalent edges
    assert (0, 1) not in edges
    # (0, 2) must be both H-bond and salt bridge
    assert (0, 2) in edges
    assert edges[(0, 2)]["hbond"] >= 1
    assert edges[(0, 2)]["salt_bridge"] >= 1
    # (3, 4) must be hydrophobic only
    assert (3, 4) in edges
    assert edges[(3, 4)]["hydrophobic"] >= 1
    assert edges[(3, 4)]["hbond"] == 0
    # (5, 6) must be aromatic
    assert (5, 6) in edges
    assert edges[(5, 6)]["aromatic"] >= 1


# ---------------------------------------------------------------------------
# 3. Exact Kirchhoff spanning-tree thermostatistics vs brute-force enumeration
# ---------------------------------------------------------------------------


def test_kirchhoff_triangle_exact_against_bruteforce() -> None:
    # 3-node triangle with distinct edge energies e01, e12, e02
    e01, e12, e02 = -1.2, -2.5, -0.7
    eps = np.array(
        [
            [0.0, e01, e02],
            [e01, 0.0, e12],
            [e02, e12, 0.0],
        ],
        dtype=np.float64,
    )
    # All 3 spanning trees of K3: {01,12}, {01,02}, {12,02}
    tree_energies = np.array([e01 + e12, e01 + e02, e12 + e02], dtype=np.float64)

    for beta in [0.2, 1.0, 2.0]:
        w = np.where(eps < 0.0, np.exp(-beta * eps), 0.0)
        state = ab.compute_kirchhoff_state(w, beta=beta, eps=eps)

        # Brute-force canonical ensemble
        boltz = np.exp(-beta * tree_energies)
        z_exact = float(np.sum(boltz))
        probs = boltz / z_exact
        u_exact = float(np.sum(probs * tree_energies))
        var_e = float(np.sum(probs * (tree_energies - u_exact) ** 2))
        cv_exact = (beta**2) * var_e
        f_exact = -math.log(z_exact) / beta
        s_exact = math.log(z_exact) + beta * u_exact

        assert state["log_Z"] == pytest.approx(math.log(z_exact), rel=1e-6)
        assert state["F_free_energy"] == pytest.approx(f_exact, rel=1e-6)
        assert state["U_internal_energy"] == pytest.approx(u_exact, rel=1e-5)
        assert state["U_exact_bp"] == pytest.approx(u_exact, rel=1e-6)
        assert state["S_entropy"] == pytest.approx(s_exact, rel=1e-5)
        assert state["Cv_heat_capacity"] == pytest.approx(cv_exact, rel=1e-4)
        # Burton-Pemantle sum(p_e) == N - 1 == 2
        assert state["burton_pemantle_sum_pe"] == pytest.approx(2.0, abs=1e-8)

        # Verify each individual edge inclusion probability p_e = w_e * R_e
        R = state["_R"]
        p01_exact = float(probs[0] + probs[1])
        p12_exact = float(probs[0] + probs[2])
        p02_exact = float(probs[1] + probs[2])
        assert float(w[0, 1] * R[0, 1]) == pytest.approx(p01_exact, abs=1e-10)
        assert float(w[1, 2] * R[1, 2]) == pytest.approx(p12_exact, abs=1e-10)
        assert float(w[0, 2] * R[0, 2]) == pytest.approx(p02_exact, abs=1e-10)


def test_kirchhoff_disconnected_graph_raises() -> None:
    w = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match=r"disconnected|singular"):
        ab.compute_kirchhoff_state(w, beta=1.0)


def test_kirchhoff_geometric_entropy_positive_and_exact_when_logz_negative() -> None:
    # Weights w_e = 1 / d^2 << 1 give log_Z < 0, but true Shannon entropy S = -sum P(T) ln P(T) > 0
    w = np.array(
        [
            [0.0, 1.0 / 16.0, 1.0 / 36.0],
            [1.0 / 16.0, 0.0, 1.0 / 25.0],
            [1.0 / 36.0, 1.0 / 25.0, 0.0],
        ],
        dtype=np.float64,
    )
    state = ab.compute_kirchhoff_state(w, beta=1.0, eps=None)
    assert state["log_Z"] < 0.0
    # Brute-force spanning tree probabilities on K3
    tree_w = np.array([w[0, 1] * w[1, 2], w[0, 1] * w[0, 2], w[1, 2] * w[0, 2]], dtype=np.float64)
    probs = tree_w / np.sum(tree_w)
    s_exact = float(-np.sum(probs * np.log(probs)))
    assert state["S_entropy"] > 0.0
    assert state["S_entropy"] == pytest.approx(s_exact, rel=1e-6)


def test_kirchhoff_invalid_beta_and_small_beta() -> None:
    w = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    eps = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="beta"):
        ab.compute_kirchhoff_state(w, beta=0.0)
    with pytest.raises(ValueError, match="beta"):
        ab.compute_kirchhoff_state(w, beta=-0.5)
    # Very small beta < default delta_beta=1e-4 must not evaluate negative beta
    small_w = np.where(eps < 0.0, np.exp(-1e-5 * eps), 0.0)
    st = ab.compute_kirchhoff_state(small_w, beta=1e-5, eps=eps)
    assert math.isfinite(st["U_internal_energy"])
    assert math.isfinite(st["Cv_heat_capacity"])


def test_long_range_cation_pi_beyond_16A_ca_cutoff() -> None:
    # Extended ARG (CA at x=0, NH1 at x=7.4) and TRP (CA at x=17.5, ring centroid at x=12.5)
    # CA-CA = 17.5 A > 16.0 A, but NH1-to-centroid = 5.1 A <= 5.5 A (valid cation-pi)
    r_arg = _make_residue(
        "A", 10, "ARG", (0.0, 0.0, 0.0),
        [("CA", "C", (0.0, 0.0, 0.0)), ("NH1", "N", (7.4, 0.0, 0.0))],
    )
    ring = [
        ("CG", "C", (12.5, 0.0, 0.0)),
        ("CD1", "C", (13.0, 0.5, 0.0)),
        ("CD2", "C", (12.0, -0.5, 0.0)),
        ("CE2", "C", (12.5, 0.0, 0.5)),
        ("CE3", "C", (12.5, 0.0, -0.5)),
    ]
    r_trp = _make_residue("A", 50, "TRP", (17.5, 0.0, 0.0), [("CA", "C", (17.5, 0.0, 0.0)), *ring])
    net = ab.build_interaction_network([r_arg, r_trp])
    assert (0, 1) in net["edges"]
    assert net["edges"][(0, 1)]["aromatic"] >= 1


def test_insertion_codes_do_not_collide(tmp_path: Path) -> None:
    cif_text = """data_TEST
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_alt_id
_atom_site.pdbx_PDB_model_num
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM C CA ALA A 100 ? . 1 0.0 0.0 0.0 20.0
ATOM C CA GLY A 100 A . 1 3.8 0.0 0.0 25.0
"""
    cif = tmp_path / "ins.cif"
    cif.write_text(cif_text, encoding="utf-8")
    atoms = ab.parse_mmcif_atoms(cif)
    residues = ab.extract_residues(atoms, chains=["A"])
    assert len(residues) == 2
    assert [(r.seq, r.ins_code, r.comp) for r in residues] == [(100, "", "ALA"), (100, "A", "GLY")]


# ---------------------------------------------------------------------------
# 4. Mann-Whitney U and AUROC edge cases
# ---------------------------------------------------------------------------


def test_mann_whitney_u_edge_cases() -> None:
    perfect = ab.mann_whitney_u_and_auroc([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    assert perfect["auroc"] == pytest.approx(1.0)
    assert perfect["p_two_sided"] < 0.1

    inverted = ab.mann_whitney_u_and_auroc([1.0, 2.0, 3.0], [10.0, 11.0, 12.0])
    assert inverted["auroc"] == pytest.approx(0.0)

    tied = ab.mann_whitney_u_and_auroc([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert tied["auroc"] == pytest.approx(0.5)
    assert tied["p_two_sided"] == pytest.approx(1.0)

    empty = ab.mann_whitney_u_and_auroc([], [1.0, 2.0])
    assert empty["auroc"] == pytest.approx(0.5)
    assert empty["p_two_sided"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Real mmCIF integration tests (4OBE KRAS & 5TBY Myosin)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_real_mmcif_kras_kirchhoff_and_bp_identity() -> None:
    cif = ROOT / "data/structures/pdb_00004obe.cif"
    assert cif.is_file()
    atoms = ab.parse_mmcif_atoms(cif)
    residues = ab.extract_residues(atoms, chains=["B"])
    assert len(residues) == 170

    net = ab.build_interaction_network(residues)
    assert net["edge_class_totals"]["hbond_edges"] > 100
    assert net["edge_class_totals"]["hydrophobic_edges"] > 100

    kb = ab.run_kirchhoff_benchmark_for_target(
        "4OBE",
        residues,
        net,
        betas=[0.2, 1.0, 2.0],
        orthosteric=ab.KRAS_ORTHOSTERIC,
        allosteric_distal=ab.KRAS_ALLOSTERIC_DISTAL,
    )
    for model_key in ("geometric", "physicochemical"):
        for entry in kb[model_key]["beta_sweep"]:
            assert entry["burton_pemantle_sum_pe"] == pytest.approx(169.0, abs=1e-6)
            assert entry["S_entropy"] > 0.0
            assert entry["Cv_heat_capacity"] >= 0.0
            assert entry["U_internal_energy"] == pytest.approx(entry["U_exact_bp"], abs=1e-3)
            enr = entry["coupling_enrichment"]["inv_mean_resistance_enrichment"]
            assert 0.0 <= enr["auroc"] <= 1.0
            assert 0.0 <= enr["p_two_sided"] <= 1.0


@pytest.mark.requires_structures
def test_real_mmcif_5tby_and_6c1h_bfactors_finite() -> None:
    for pid in ("5TBY", "6C1H"):
        cif = ROOT / f"data/structures/pdb_0000{pid.lower()}.cif"
        atoms = ab.parse_mmcif_atoms(cif)
        b_res = ab.analyze_b_factors_for_structure(pid, atoms)
        for ch_stats in b_res["chains"].values():
            for k, v in ch_stats.items():
                if isinstance(v, float):
                    assert math.isfinite(v), f"Non-finite B-factor stat {pid}.{k}={v}"


# ---------------------------------------------------------------------------
# 6. Upgraded merge_curation.py tests
# ---------------------------------------------------------------------------


def test_merge_curation_validation_dedup_and_biophysics_slice(tmp_path: Path) -> None:
    # Create a mock workspace with one real file on disk
    dl = tmp_path / "data/downloads/paper1"
    dl.mkdir(parents=True)
    real_pdf = dl / "main.pdf"
    real_pdf.write_text("dummy pdf content", encoding="utf-8")

    out_dir = tmp_path / "curation_outputs"
    out_dir.mkdir()

    # Valid Phase 2 record
    p2_rec = {
        "paper_id": "doi:10.1000/shared",
        "title": "Phase 2 Paper",
        "year": 2024,
        "pillar": "P1_Allostery_ENM",
        "paradigm": "classical_physics_enm",
        "provenance": {
            "paper_id": "doi:10.1000/shared",
            "file_path": "data/downloads/paper1/main.pdf",
            "target_text": "Valid quote from Phase 2.",
        },
    }
    # Duplicate paper_id (different case) in Wave 2 -> primary Wave 1 record must be preserved
    dup_b1_rec = {
        "paper_id": "DOI:10.1000/SHARED",
        "title": "Duplicate in B1",
        "year": 2024,
        "pillar": "B1_Ensemble_Thermodynamics",
        "paradigm": "statistical_thermodynamics_ensemble",
        "provenance": {
            "paper_id": "DOI:10.1000/SHARED",
            "file_path": "data/downloads/paper1/main.pdf",
            "target_text": "Duplicate quote.",
        },
    }
    # Valid distinct biophysics record
    b2_rec = {
        "paper_id": "doi:10.1000/kirchhoff",
        "title": "Kirchhoff Spanning-Tree Paper",
        "year": 2025,
        "pillar": "B2_Topology_Kirchhoff_Modes",
        "paradigm": "graph_thermostatistics_kirchhoff",
        "provenance": {
            "paper_id": "doi:10.1000/kirchhoff",
            "file_path": "data/downloads/paper1/main.pdf",
            "target_text": "Spanning-tree partition function.",
        },
    }
    # Invalid records: traversal path, missing file (when verify_local_files=True), empty target_text
    bad_traversal = {
        "paper_id": "doi:10.1000/bad1",
        "pillar": "B3_Physicochemical_Networks_Frustration",
        "provenance": {"file_path": "../escape.pdf", "target_text": "x"},
    }
    bad_missing = {
        "paper_id": "doi:10.1000/bad2",
        "pillar": "B3_Physicochemical_Networks_Frustration",
        "provenance": {"file_path": "data/downloads/nonexistent.pdf", "target_text": "x"},
    }
    bad_empty_quote = {
        "paper_id": "doi:10.1000/bad3",
        "pillar": "B4_Disorder_Evolution_Target_Biochemistry",
        "provenance": {"file_path": "data/downloads/paper1/main.pdf", "target_text": "   "},
    }

    (out_dir / "a_dup.json").write_text(json.dumps([dup_b1_rec]), encoding="utf-8")
    (out_dir / "b_p2.json").write_text(json.dumps([p2_rec]), encoding="utf-8")
    (out_dir / "c_b2.json").write_text(json.dumps([b2_rec]), encoding="utf-8")
    (out_dir / "d_bad.json").write_text(json.dumps([bad_traversal, bad_missing, bad_empty_quote]), encoding="utf-8")

    # With verify_local_files=True, missing file is rejected alongside traversal and empty quote
    summary = mc.merge_curation_outputs(out_dir=out_dir, root=tmp_path, verify_local_files=True)
    assert summary["total_curated_records"] == 2
    assert summary["by_wave"]["wave2_biophysics"] == 1
    assert summary["duplicate_paper_ids"] == ["doi:10.1000/shared"]
    assert len(summary["invalid_files"]) == 3

    unified = json.loads((out_dir / "curated_literature_dataset.json").read_text(encoding="utf-8"))
    assert [r["pillar"] for r in unified] == ["P1_Allostery_ENM", "B2_Topology_Kirchhoff_Modes"]
    assert unified[0]["secondary_pillars"] == ["B1_Ensemble_Thermodynamics"]

    # Default mode (verify_local_files=False) passes without local PDFs on disk,
    # and preserves existing canonical records even after shard files are removed.
    for shard in ("a_dup.json", "b_p2.json", "c_b2.json", "d_bad.json"):
        (out_dir / shard).unlink()
    real_pdf.unlink()
    summary_ci = mc.merge_curation_outputs(out_dir=out_dir, root=tmp_path, verify_local_files=False)
    assert summary_ci["total_curated_records"] == 2
    assert summary_ci["invalid_files"] == []

    # Custom output path inside out_dir must also be idempotent across repeated runs
    custom_final = out_dir / "custom_unified.json"
    s1 = mc.merge_curation_outputs(out_dir=out_dir, root=tmp_path, final_path=custom_final)
    s2 = mc.merge_curation_outputs(out_dir=out_dir, root=tmp_path, final_path=custom_final)
    assert s1["total_curated_records"] == 2
    assert s2["total_curated_records"] == 2


def test_merge_curation_methodology_and_discovery_waves(tmp_path: Path) -> None:
    out_dir = tmp_path / "curation_outputs"
    out_dir.mkdir()

    m1_rec = {
        "paper_id": "doi:10.1093/bioinformatics/btae745",
        "title": "CryptoBench",
        "year": 2025,
        "pillar": "M1_Benchmark_Datasets_Deleaking",
        "provenance": {
            "paper_id": "doi:10.1093/bioinformatics/btae745",
            "source_api": "OpenAlex",
            "doi_url": "https://doi.org/10.1093/bioinformatics/btae745",
        },
    }
    d1_rec = {
        "paper_id": "doi:10.1038/s41586-022-04940-6",
        "title": "Practical Quantum Advantage in Quantum Simulation",
        "year": 2022,
        "pillar": "D1_Quantum_Verification_Dequantization",
        "provenance": {
            "paper_id": "doi:10.1038/s41586-022-04940-6",
            "source": "Europe PMC REST API (live verified)",
        },
    }
    e1_rec = {
        "paper_id": "doi:10.1038/s41592-023-02151-z",
        "doi": "10.1038/s41592-023-02151-z",
        "title": "Metrics reloaded",
        "year": 2024,
        "pillar": "E1",
        "source": "openalex_api_live",
    }
    (out_dir / "dropin.json").write_text(
        json.dumps({"papers": [d1_rec, m1_rec, e1_rec]}),
        encoding="utf-8",
    )

    summary = mc.merge_curation_outputs(out_dir=out_dir, root=tmp_path)
    assert summary["total_curated_records"] == 3
    assert summary["invalid_files"] == []
    assert summary["by_wave"]["wave2_methodology"] == 1
    assert summary["by_wave"]["wave2_discovery"] == 1
    assert summary["by_wave"]["wave4_evaluation_neutrality"] == 1

    unified = json.loads((out_dir / "curated_literature_dataset.json").read_text(encoding="utf-8"))
    assert [r["pillar"] for r in unified] == [
        "M1_Benchmark_Datasets_Deleaking",
        "D1_Quantum_Verification_Dequantization",
        "E1_Metric_Neutrality_Prevalence_Bias",
    ]
