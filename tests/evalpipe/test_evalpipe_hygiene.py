"""Tests for evalpipe.models and evalpipe.hygiene deterministic structural preprocessing & guardrails."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evalpipe.hygiene import (
    CleanedStructure,
    align_to_canonical_sequence,
    build_structural_graph,
    compute_preprocessing_covariates,
    compute_rsasa,
    downgrade_structure_to_r3_synthetic,
    extract_partner_contacts,
    load_alphafold_plddt,
    load_and_clean_structure,
    parse_mmcif_atoms,
)
from evalpipe.manifests import (
    align_sequences_nw,
    compute_sequence_identity,
    compute_tm_score,
    extract_ca_and_sequence,
)
from evalpipe.models import ResidueInfo, ResolutionTier, format_residue_key

ROOT_DIR = Path(__file__).resolve().parents[2]
STRUCT_DIR = ROOT_DIR / "data" / "structures"
BENCH_STRUCT_DIR = ROOT_DIR / "data" / "benchmarks" / "structures"
AF_DIR = STRUCT_DIR / "alphafold"


def _assert_finite_structure_and_graph(struct, graph) -> None:
    assert np.all(np.isfinite(struct.ca_coords))
    assert np.all(np.isfinite(struct.cb_coords))
    assert np.all(np.isfinite(struct.rsasa_array))
    assert np.all(np.isfinite(struct.z_b_array))
    assert np.all(np.isfinite(struct.ca_dmat))
    assert np.all(np.isfinite(graph.eps_matrix))
    assert np.all(np.isfinite(graph.weight_matrix))
    assert np.allclose(graph.eps_matrix, graph.eps_matrix.T)
    assert np.allclose(graph.weight_matrix, graph.weight_matrix.T)
    assert np.all(np.diag(graph.weight_matrix) == 0.0)


@pytest.mark.requires_structures
def test_real_4obe_r1_xray_and_gdp_contacts() -> None:
    cif = STRUCT_DIR / "pdb_00004obe.cif"
    s = load_and_clean_structure(cif, chains=["B"])
    g = build_structural_graph(s, beta=0.5)

    assert s.pdb_id == "4OBE"
    assert len(s.residues) == 170
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is True
    assert float(np.std(s.z_b_array)) > 0.5
    assert "GDP" in s.stripped_het_counts
    assert "MG" in s.stripped_het_counts
    assert "HOH" in s.stripped_het_counts
    assert g.heavy_atom_edge_count > 300
    assert g.edge_class_counts["hbond"] > 0
    assert g.edge_class_counts["hydrophobic"] > 0
    _assert_finite_structure_and_graph(s, g)

    # GDP contacts
    gdp = extract_partner_contacts(cif, protein_chains=["B"], ligand_comps=["GDP"], cutoff=4.5)
    assert len(gdp["residue_keys"]) >= 15
    assert "B:12" in gdp["residue_keys"]
    assert "B:16" in gdp["residue_keys"]
    assert gdp["partner_centroid"] is not None
    assert gdp["partner_coords"].shape[1] == 3

    # Burial-safe surface filter retains 100% of KRAS Switch-II distal pocket
    sw2 = [f"B:{r}" for r in (58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103)]
    p90 = float(np.percentile(s.ca_neighbors_10a_array, 90))
    surf_mask = (s.rsasa_array >= 0.05) | (s.ca_neighbors_10a_array <= p90)
    retained = sum(bool(surf_mask[s.key_to_idx[k]]) for k in sw2)
    assert retained == len(sw2)


@pytest.mark.requires_structures
def test_real_1opl_r1_xray_and_myristoyl_retention() -> None:
    cif = STRUCT_DIR / "pdb_00001opl.cif"
    s = load_and_clean_structure(cif, chains=["A"])
    g = build_structural_graph(s, beta=0.5)

    assert s.pdb_id == "1OPL"
    assert len(s.residues) == 451
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is True
    assert "MYR" in s.stripped_het_counts
    assert "P16" in s.stripped_het_counts
    assert g.heavy_atom_edge_count > 500
    _assert_finite_structure_and_graph(s, g)

    # Burial-safe surface filter retains >= 90% of BCR-ABL1 Myristoyl pocket
    myr = [
        f"A:{r}"
        for r in (
            351, 356, 359, 360, 363, 448, 451, 452, 453, 454,
            456, 481, 482, 483, 484, 487, 512, 521, 525, 529,
        )
    ]
    p90 = float(np.percentile(s.ca_neighbors_10a_array, 90))
    surf_mask = (s.rsasa_array >= 0.05) | (s.ca_neighbors_10a_array <= p90)
    retention = sum(bool(surf_mask[s.key_to_idx[k]]) for k in myr) / len(myr)
    assert retention >= 0.90


@pytest.mark.requires_structures
def test_real_5tby_r3_guardrail_blocks_heavy_atoms_and_fake_bfactors() -> None:
    cif = STRUCT_DIR / "pdb_00005tby.cif"
    s = load_and_clean_structure(cif, chains=["A"], max_seq=780)
    g = build_structural_graph(s, beta=0.5)

    assert s.pdb_id == "5TBY"
    assert len(s.residues) == 775
    assert s.resolution_tier == ResolutionTier.R3
    assert s.b_factor_valid is False
    assert np.all(s.z_b_array == 0.0)
    assert g.heavy_atom_edge_count == 0
    assert np.any(g.eps_matrix != 0.0)
    assert int(np.sum(g.weight_matrix > 0.0)) > 0
    assert g.edge_class_counts["ca_exponential"] > 0
    bb_upper = np.triu(g.backbone_mask, k=1)
    nc_upper = np.triu(g.noncovalent_mask, k=1)
    active = g.backbone_mask | g.noncovalent_mask
    assert float(g.weight_matrix[bb_upper].min()) > 1.0 > float(g.weight_matrix[nc_upper].max())
    assert np.allclose(g.weight_matrix[active], np.exp(-g.beta * g.eps_matrix[active]), atol=1e-12)
    _assert_finite_structure_and_graph(s, g)


@pytest.mark.requires_structures
def test_real_6c1h_r2_guardrail_cg_cbeta_and_bfactor_ban() -> None:
    cif = STRUCT_DIR / "pdb_00006c1h.cif"
    s = load_and_clean_structure(cif, chains=["A"])
    g = build_structural_graph(s, beta=0.5)

    assert s.pdb_id == "6C1H"
    assert s.resolution_tier == ResolutionTier.R2
    assert s.resolution_A == pytest.approx(3.9, abs=0.05)
    assert s.b_factor_valid is False
    assert np.all(s.z_b_array == 0.0)
    assert g.heavy_atom_edge_count == 0
    assert g.edge_class_counts["cg_cbeta"] > 0
    assert int(np.sum(g.eps_matrix < 0.0)) > 0
    assert int(np.sum(g.weight_matrix > 0.0)) > 0
    _assert_finite_structure_and_graph(s, g)


@pytest.mark.requires_structures
def test_real_9gz2_r1_cryoem_disables_bfactors() -> None:
    """High-resolution cryo-EM structure (9GZ2) runs at R1 geometry while disabling B-factors."""
    cif = BENCH_STRUCT_DIR / "pdb_00009gz2.cif"
    s = load_and_clean_structure(cif, chains=["A"])
    g = build_structural_graph(s, beta=1.0)

    assert s.pdb_id == "9GZ2"
    assert "ELECTRON" in s.method.upper()
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is False
    assert np.all(s.z_b_array == 0.0)
    _assert_finite_structure_and_graph(s, g)


@pytest.mark.requires_structures
def test_real_1nkp_dna_contacts_stripping_and_sifts_mapping() -> None:
    cif = STRUCT_DIR / "pdb_00001nkp.cif"
    s = load_and_clean_structure(cif, chains=["A", "B"])
    g = build_structural_graph(s, beta=0.5)

    assert s.pdb_id == "1NKP"
    assert len(s.residues) == 171
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is True
    for nt in ("DA", "DT", "DC", "DG"):
        assert nt in s.stripped_het_counts
    _assert_finite_structure_and_graph(s, g)

    # SIFTS canonical mapping for shifted numbering
    res_a900 = s.residues[s.key_to_idx["A:900"]]
    assert res_a900.uniprot_id == "P01106"
    assert res_a900.canonical_seq_id == 353
    res_b202 = s.residues[s.key_to_idx["B:202"]]
    assert res_b202.uniprot_id == "P61244"
    assert res_b202.canonical_seq_id == 23

    # Pre-stripping DNA contacts on chains F-J
    dna = extract_partner_contacts(
        cif,
        protein_chains=["A", "B"],
        partner_chains=["F", "G", "H", "J"],
        cutoff=4.5,
    )
    assert len(dna["residue_keys"]) >= 20
    assert any(k.startswith("A:") for k in dna["residue_keys"])
    assert any(k.startswith("B:") for k in dna["residue_keys"])
    assert dna["partner_centroid"] is not None


def test_synthetic_insertion_codes_altloc_modified_aa_and_cryoem_r1_ban(tmp_path: Path) -> None:
    cif_text = """data_9TST
_entry.id 9TST
_exptl.method 'ELECTRON MICROSCOPY'
_em_3d_reconstruction.resolution 2.90
_struct.title 'Synthetic Cryo-EM R1 test with insertion codes, altLoc, MSE'
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM N  N  . ALA A 100 ? 0.0 0.0 0.0 1.00 35.0 1
ATOM C  CA . ALA A 100 ? 1.5 0.0 0.0 1.00 35.0 1
ATOM C  CB . ALA A 100 ? 1.5 1.5 0.0 1.00 35.0 1
ATOM H  H  . ALA A 100 ? 0.0 0.5 0.5 1.00 35.0 1
ATOM C  CA A VAL A 100 A 5.3 0.0 0.0 0.80 42.0 1
ATOM C  CA B VAL A 100 A 9.9 9.9 9.9 0.20 42.0 1
ATOM C  CB A VAL A 100 A 5.3 1.5 0.0 0.80 42.0 1
HETATM C CA . MSE A 101 ? 9.1 0.0 0.0 1.00 50.0 1
HETATM SE SE . MSE A 101 ? 9.1 2.0 0.0 1.00 50.0 1
HETATM O O . HOH A 500 ? 20.0 20.0 20.0 1.00 25.0 1
ATOM C  CA . ALA A 100 ? 50.0 50.0 50.0 1.00 35.0 2
"""
    cif_file = tmp_path / "synthetic_9tst.cif"
    cif_file.write_text(cif_text, encoding="utf-8")

    s = load_and_clean_structure(cif_file, chains=["A"])
    g = build_structural_graph(s, beta=0.5)

    assert s.pdb_id == "9TST"
    assert [r.key for r in s.residues] == ["A:100", "A:100A", "A:101"]
    assert [r.comp for r in s.residues] == ["ALA", "VAL", "MET"]
    # altLoc A (x=5.3) chosen over altLoc B (x=9.9); model 2 ignored; H ignored
    assert s.residues[1].ca_xyz == pytest.approx((5.3, 0.0, 0.0))
    assert "HOH" in s.stripped_het_counts
    # Backbone connects A:100 -> A:100A -> A:101
    assert bool(g.backbone_mask[0, 1]) is True
    assert bool(g.backbone_mask[1, 2]) is True
    # Cryo-EM at 2.90 A is Tier R1, but B-factor is HARD-BANNED!
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is False
    assert np.all(s.z_b_array == 0.0)
    _assert_finite_structure_and_graph(s, g)

    # Needleman-Wunsch fallback when _struct_ref_seq is absent
    nw_map = align_to_canonical_sequence(cif_file, s.residues, canonical_sequences={"A": "GGAVMGG"})
    assert nw_map["A:100"][1] == 3
    assert nw_map["A:100A"][1] == 4
    assert nw_map["A:101"][1] == 5


@pytest.mark.requires_structures
def test_alphafold_plddt_and_determinism() -> None:
    plddt_kras = load_alphafold_plddt("P01116", alphafold_dir=AF_DIR)
    assert len(plddt_kras) == 189
    assert 0.0 <= plddt_kras[1] <= 100.0
    assert plddt_kras[12] > 90.0

    cif = STRUCT_DIR / "pdb_00004obe.cif"
    s1 = load_and_clean_structure(cif, chains=["B"])
    s2 = load_and_clean_structure(cif, chains=["B"])
    g1 = build_structural_graph(s1, beta=0.5)
    g2 = build_structural_graph(s2, beta=0.5)

    assert np.array_equal(s1.ca_coords, s2.ca_coords)
    assert np.array_equal(s1.rsasa_array, s2.rsasa_array)
    assert np.array_equal(s1.z_b_array, s2.z_b_array)
    assert np.array_equal(g1.eps_matrix, g2.eps_matrix)
    assert np.array_equal(g1.weight_matrix, g2.weight_matrix)
    assert format_residue_key("A", 100, "A") == "A:100A"
    assert format_residue_key("B", 61, "?") == "B:61"


@pytest.mark.requires_structures
def test_f02_tm_score_asymmetric_fold_and_1s1m_4obe() -> None:
    """Permanent regression lock for F-02: multi-length dense fragment seeding + L_min DP + 12 iters."""
    # Synthetic length-asymmetric fold homology: 120-aa 3D fold embedded in 650-aa multidomain chain
    t = np.linspace(0.0, 12.0 * np.pi, 120)
    small_fold = np.column_stack(
        [
            8.0 * np.cos(t) + 0.15 * t,
            8.0 * np.sin(t) + 2.5 * np.sin(0.25 * t),
            1.6 * t + 3.0 * np.cos(0.3 * t),
        ]
    )
    rng = np.random.default_rng(7)
    n_flank_l, n_flank_r = 310, 220
    flank_l = np.cumsum(rng.normal(0.0, 2.2, size=(n_flank_l, 3)), axis=0) - np.array([120.0, 80.0, 60.0])
    flank_r = np.cumsum(rng.normal(0.0, 2.2, size=(n_flank_r, 3)), axis=0) + np.array([140.0, 90.0, 110.0])
    rot = Rotation.random(random_state=17).as_matrix()
    shift = np.array([25.0, -40.0, 18.5])
    embedded = small_fold @ rot.T + shift
    big_multidomain = np.vstack([flank_l, embedded, flank_r])

    tm_big_small = compute_tm_score(big_multidomain, small_fold)
    tm_small_big = compute_tm_score(small_fold, big_multidomain)
    assert tm_big_small >= 0.90
    assert tm_small_big >= 0.90

    # SE(3) invariance <= 1e-12
    rot2 = Rotation.random(random_state=99).as_matrix()
    tm_se3 = compute_tm_score(big_multidomain @ rot2.T + np.array([-11.0, 7.5, 33.2]), small_fold)
    assert abs(tm_big_small - tm_se3) <= 1e-12

    # Real cross-tier leakage pair: 1S1M (1070 aa) vs 4OBE (170 aa)
    cif_1s1m = next(
        (p for p in (BENCH_STRUCT_DIR / "pdb_00001s1m.cif", STRUCT_DIR / "pdb_00001s1m.cif") if p.exists()),
        None,
    )
    cif_4obe = STRUCT_DIR / "pdb_00004obe.cif"
    if cif_1s1m is not None and cif_4obe.exists():
        c_1s1m, s_1s1m, _ = extract_ca_and_sequence(cif_1s1m, ["A", "B"])
        c_4obe, s_4obe, _ = extract_ca_and_sequence(cif_4obe, ["B"])
        tm_real = compute_tm_score(c_1s1m, c_4obe, seq_a=s_1s1m, seq_b=s_4obe)
        assert tm_real >= 0.58
        tm_real_rot = compute_tm_score(c_1s1m @ rot2.T + shift, c_4obe, seq_a=s_1s1m, seq_b=s_4obe)
        assert abs(tm_real - tm_real_rot) <= 1e-12


@pytest.mark.requires_structures
def test_f07_tier_r3_covalent_hierarchy_and_eps_consistency() -> None:
    """Permanent regression lock for F-07: R3 w = exp(-beta * eps) with strict backbone > noncovalent."""
    cif = STRUCT_DIR / "pdb_00005tby.cif"
    s = load_and_clean_structure(cif, chains=["A"], max_seq=780)
    assert s.resolution_tier == ResolutionTier.R3
    assert s.b_factor_valid is False
    assert np.all(s.z_b_array == 0.0)

    for beta in (0.5, 1.0):
        g = build_structural_graph(s, beta=beta)
        bb = np.triu(g.backbone_mask, k=1)
        nc = np.triu(g.noncovalent_mask, k=1)
        active = g.backbone_mask | g.noncovalent_mask

        assert g.heavy_atom_edge_count == 0
        assert np.allclose(g.eps_matrix[bb], -1.5, atol=1e-12)
        assert np.all(g.eps_matrix[nc] > 0.0)
        assert float(g.weight_matrix[bb].min()) > 1.0 > float(g.weight_matrix[nc].max())
        assert np.allclose(g.weight_matrix[active], np.exp(-beta * g.eps_matrix[active]), atol=1e-12)
        assert np.all(g.weight_matrix[~active] == 0.0)
        assert np.all(g.eps_matrix[~active] == 0.0)


def test_f10_altloc_highest_occupancy_beats_label_a(tmp_path: Path) -> None:
    """Permanent regression lock for F-10: altLoc='B' (occ=0.65) beats 'A' (occ=0.35), deterministic tie-break."""
    cif_text = """data_9ALT
_entry.id 9ALT
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 1.80
_struct.title 'Synthetic altLoc occupancy tie-break test'
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM C CA A VAL A 1 ? 9.0 0.0 0.0 0.35 20.0 1
ATOM C CA B VAL A 1 ? 9.5 0.0 0.0 0.65 20.0 1
ATOM C CB B VAL A 1 ? 9.5 1.5 0.0 0.65 20.0 1
ATOM C CA B ALA A 2 ? 13.0 0.0 0.0 0.50 22.0 1
ATOM C CA A ALA A 2 ? 12.8 0.0 0.0 0.50 22.0 1
ATOM C CA A GLY A 3 ? 16.0 0.0 0.0 0.50 24.0 1
ATOM C CA . GLY A 3 ? 16.5 0.0 0.0 0.50 24.0 1
ATOM C CA B SER A 4 ? 20.0 0.0 0.0 0.40 26.0 1
"""
    cif_file = tmp_path / "synthetic_altloc.cif"
    cif_file.write_text(cif_text, encoding="utf-8")

    atoms = parse_mmcif_atoms(cif_file)
    by_res_atom = {(a["asym"], a["seq"], a["atom"]): a for a in atoms}
    # B (occ=0.65) beats A (occ=0.35)
    assert by_res_atom[("A", 1, "CA")]["alt"] == "B"
    assert by_res_atom[("A", 1, "CA")]["xyz"] == pytest.approx((9.5, 0.0, 0.0))
    # B-only atom retained
    assert ("A", 1, "CB") in by_res_atom
    assert ("A", 4, "CA") in by_res_atom
    # Tied occupancy: A beats B alphabetically
    assert by_res_atom[("A", 2, "CA")]["alt"] == "A"
    assert by_res_atom[("A", 2, "CA")]["xyz"] == pytest.approx((12.8, 0.0, 0.0))
    # Tied occupancy: '.' beats A
    assert by_res_atom[("A", 3, "CA")]["alt"] == "."
    assert by_res_atom[("A", 3, "CA")]["xyz"] == pytest.approx((16.5, 0.0, 0.0))

    s = load_and_clean_structure(cif_file, chains=["A"])
    assert len(s.residues) == 4
    assert s.residues[0].ca_xyz == pytest.approx((9.5, 0.0, 0.0))


@pytest.mark.requires_structures
def test_f13_rsasa_300pt_rotation_variance() -> None:
    """Permanent regression lock for F-13: 300-point Fibonacci sphere keeps SO(3) rotation delta < 0.035."""
    cif = STRUCT_DIR / "pdb_00004obe.cif"
    s = load_and_clean_structure(cif, chains=["B"])
    comps = [r.comp for r in s.residues]
    base_rsasa = compute_rsasa(comps, s.heavy_atoms_by_idx)

    max_delta = 0.0
    for seed in (101, 202, 303, 404, 505):
        rot = Rotation.random(random_state=seed).as_matrix()
        rot_atoms = [[(nm, el, xyz @ rot.T) for nm, el, xyz in atoms] for atoms in s.heavy_atoms_by_idx]
        rot_rsasa = compute_rsasa(comps, rot_atoms)
        max_delta = max(max_delta, float(np.max(np.abs(rot_rsasa - base_rsasa))))

    assert max_delta < 0.035


def test_f17_nw_iy_ix_symmetry() -> None:
    """Permanent regression lock for F-17: symmetric Ix <-> Iy gap transitions in align_sequences_nw."""
    pairs_ab, matches_ab = align_sequences_nw(
        "AAAAACCCCC", "DDDDDAAAAA", match_score=2, mismatch_score=-2, gap_open=-1, gap_extend=-1
    )
    pairs_ba, matches_ba = align_sequences_nw(
        "DDDDDAAAAA", "AAAAACCCCC", match_score=2, mismatch_score=-2, gap_open=-1, gap_extend=-1
    )
    assert matches_ab == matches_ba == 5
    assert len(pairs_ab) == len(pairs_ba) == 5

    # Pure gap-to-gap switch symmetry
    _, m1 = align_sequences_nw("CC", "GG", match_score=2, mismatch_score=-10, gap_open=-1, gap_extend=-1)
    _, m2 = align_sequences_nw("GG", "CC", match_score=2, mismatch_score=-10, gap_open=-1, gap_extend=-1)
    assert m1 == m2 == 0
    assert compute_sequence_identity("AAAAACCCCC", "DDDDDAAAAA") == compute_sequence_identity(
        "DDDDDAAAAA", "AAAAACCCCC"
    )


def test_preprocessing_covariates_and_synthetic_r1_to_r3(tmp_path: Path) -> None:
    """Pure unit test for Protocol v3.4 compute_preprocessing_covariates and downgrade_structure_to_r3_synthetic."""
    cif_content = """data_SYNTH
_entry.id SYNTH
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 1.80
_struct.title 'Synthetic R1 test protein with chain break, metal, cofactor, cosolvent, and extra chain'
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_alt_id
_atom_site.occupancy
_atom_site.pdbx_PDB_model_num
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM C CA ALA A 1 ? . 1.0 1 0.0 0.0 0.0 20.0
ATOM C CB ALA A 1 ? . 1.0 1 0.0 1.5 0.0 21.0
ATOM C CA ARG A 2 ? . 1.0 1 3.8 0.0 0.0 24.0
ATOM N NH1 ARG A 2 ? . 1.0 1 3.8 2.0 0.0 25.0
ATOM C CA ASP A 3 ? . 1.0 1 7.6 0.0 0.0 28.0
ATOM O OD1 ASP A 3 ? . 1.0 1 7.6 2.0 0.0 29.0
ATOM C CA LEU A 6 ? . 1.0 1 15.0 0.0 0.0 32.0
ATOM C CB LEU A 6 ? . 1.0 1 15.0 1.5 0.0 33.0
ATOM C CA VAL A 7 ? . 1.0 1 18.8 0.0 0.0 36.0
ATOM C CB VAL A 7 ? . 1.0 1 18.8 1.5 0.0 37.0
ATOM C CA ALA B 1 ? . 1.0 1 50.0 0.0 0.0 22.0
HETATM MG MG MG A 201 ? . 1.0 1 2.0 0.0 0.0 18.0
HETATM C C1 ATP A 202 ? . 1.0 1 2.0 2.0 0.0 18.0
HETATM C C1 GOL A 203 ? . 1.0 1 18.8 3.0 0.0 30.0
HETATM S S SO4 A 204 ? . 1.0 1 15.0 3.0 0.0 30.0
HETATM O O HOH A 301 ? . 1.0 1 18.8 2.0 0.0 30.0
"""
    cif_file = tmp_path / "synth_r1.cif"
    cif_file.write_text(cif_content, encoding="utf-8")

    s = load_and_clean_structure(cif_file, chains=["A"])
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is True

    cov = compute_preprocessing_covariates(
        s,
        cif_file,
        allosteric_keys=["A:6", "A:7"],
        orthosteric_keys=["A:1", "A:2"],
        entry_notes="monomer chain A",
        homolog_cluster="P00001",
    )
    assert cov["assembly_truncated"] is True
    assert cov["stripped_metals"] == ["MG"]
    assert cov["stripped_cofactors"] == ["ATP"]
    assert cov["stripped_metal_or_cofactor"] is True
    assert cov["apo_organic_cosolvents_4p5A"] == ["GOL"]
    assert cov["apo_inorganic_ions_4p5A"] == ["SO4"]
    assert cov["has_organic_cosolvent_in_pocket"] is True
    assert cov["n_chain_breaks"] == 1
    assert cov["has_chain_break_within_8A_allo"] is True
    assert cov["has_chain_break_within_8A_ortho"] is True
    assert cov["homolog_cluster"] == "P00001"
    assert cov["resolution_tier"] == "R1"

    r3_s, r3_g = downgrade_structure_to_r3_synthetic(s, beta=0.5)
    assert r3_s.resolution_tier == ResolutionTier.R3
    assert r3_s.b_factor_valid is False
    assert np.all(r3_s.z_b_array == 0.0)
    assert all(len(atoms) == 1 and atoms[0][0] == "CA" for atoms in r3_s.heavy_atoms_by_idx)
    assert r3_g.resolution_tier == ResolutionTier.R3
    assert r3_g.heavy_atom_edge_count == 0
    _assert_finite_structure_and_graph(r3_s, r3_g)
    bb_w = r3_g.weight_matrix[r3_g.backbone_mask]
    nc_w = r3_g.weight_matrix[r3_g.noncovalent_mask]
    assert bb_w.size > 0 and nc_w.size > 0
    assert float(np.min(bb_w)) > float(np.max(nc_w))

def test_fh3_r1_backbone_energy_harmonized_and_no_double_count() -> None:
    """F-H3: Tier R1 backbone eps is exactly -1.5 (no -0.5 baseline double-count) and beta=0.5."""
    # Build a small 8-residue R1 structure with backbone spacing 3.8 A and non-covalent contacts.
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [7.6, 3.8, 0.0],
            [3.8, 3.8, 0.0],
            [0.0, 3.8, 0.0],
            [0.0, 7.6, 0.0],
            [3.8, 7.6, 0.0],
        ],
        dtype=np.float64,
    )
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=4,
        )
        for i in range(8)
    ]
    struct = CleanedStructure(
        pdb_id="SYNR1",
        cif_path="synr1.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic R1",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(8, 0.5),
        ca_neighbors_10a_array=np.full(8, 4.0),
        z_b_array=np.zeros(8),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(8)],
    )
    g = build_structural_graph(struct)
    assert g.beta == 0.5
    bb_eps = g.eps_matrix[g.backbone_mask]
    assert bb_eps.size > 0
    assert np.allclose(bb_eps, -1.5, atol=1e-12)
    bb_w = g.weight_matrix[g.backbone_mask]
    nc_w = g.weight_matrix[g.noncovalent_mask]
    assert np.allclose(bb_w, math.exp(0.75), atol=1e-12)
    assert float(np.median(bb_w) / np.median(nc_w)) < 5.0



def test_fh8_mse_to_met_renames_atom_se_to_sd(tmp_path: Path) -> None:
    """F-H8: Remapping MSE -> MET renames both element SE->S and atom name SE->SD."""
    cif_text = """data_TESTMSE
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 1.90
_struct.title 'Synthetic MSE atom rename test'
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM N N . ALA A 1 ? 0.0 0.0 0.0 1.00 20.0 1
ATOM C CA . ALA A 1 ? 1.5 0.0 0.0 1.00 22.0 1
HETATM C CA . MSE A 2 ? 5.3 0.0 0.0 1.00 25.0 1
HETATM C CG . MSE A 2 ? 5.3 1.5 0.0 1.00 28.0 1
HETATM SE SE . MSE A 2 ? 5.3 3.3 0.0 1.00 30.0 1
HETATM C CE . MSE A 2 ? 6.8 4.0 0.0 1.00 32.0 1
"""
    cif_path = tmp_path / "mse_test.cif"
    cif_path.write_text(cif_text, encoding="utf-8")

    s = load_and_clean_structure(cif_path, chains=["A"])
    assert len(s.residues) == 2
    assert s.residues[1].comp == "MET"
    met_atoms = s.heavy_atoms_by_idx[1]
    atom_names = [name for name, _, _ in met_atoms]
    elements = [elem for _, elem, _ in met_atoms]
    assert "SD" in atom_names
    assert "SE" not in atom_names
    assert "S" in elements
    assert "SE" not in elements


# ---------------------------------------------------------------------------
# Protocol v3.4 Regression Tests (H-01, H-13, H-21)
# ---------------------------------------------------------------------------


def test_h01_headerless_asm1_fallback_resolution_and_tier_classification(tmp_path: Path) -> None:
    """H-01: Headerless _asm1.cif with full sidechains classifies via fallback_resolution_A (or R2 without fallback), never R3."""
    from evalpipe.hygiene import classify_resolution_tier

    # Direct classify_resolution_tier contract
    assert classify_resolution_tier(None, "Full-atom biological assembly", 0.92) == ResolutionTier.R2
    assert classify_resolution_tier(None, "Homology model of X", 0.95) == ResolutionTier.R3
    assert classify_resolution_tier(None, "C-alpha only trace", 0.0) == ResolutionTier.R3
    assert classify_resolution_tier(1.78, "X-ray assembly", 0.92) == ResolutionTier.R1
    assert classify_resolution_tier(1.78, "C-alpha trace", 0.0) == ResolutionTier.R3
    assert classify_resolution_tier(3.70, "EM assembly", 0.92) == ResolutionTier.R2
    assert classify_resolution_tier(5.50, "Low-res EM", 0.92) == ResolutionTier.R3

    # Minimal headerless _asm1.cif (no _refine / _em_3d_reconstruction resolution)
    cif_all_atom = """data_1ASM
_entry.id 1ASM
_exptl.method 'X-RAY DIFFRACTION'
_struct.title 'Headerless biological assembly'
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM N N  . ASP A 1 ? 0.0 0.0 0.0 1.00 22.0 1
ATOM C CA . ASP A 1 ? 1.5 0.0 0.0 1.00 24.0 1
ATOM C CB . ASP A 1 ? 1.5 1.5 0.0 1.00 26.0 1
ATOM O OD1 . ASP A 1 ? 1.5 3.0 0.0 1.00 28.0 1
ATOM N N  . LYS A 2 ? 4.5 0.0 0.0 1.00 32.0 1
ATOM C CA . LYS A 2 ? 5.3 0.0 0.0 1.00 34.0 1
ATOM C CB . LYS A 2 ? 5.3 1.5 0.0 1.00 36.0 1
ATOM N NZ . LYS A 2 ? 3.5 3.0 0.0 1.00 38.0 1
ATOM N N  . LYS A 5 ? 0.5 5.5 0.0 1.00 42.0 1
ATOM C CA . LYS A 5 ? 1.5 6.0 0.0 1.00 44.0 1
ATOM C CB . LYS A 5 ? 1.5 4.8 0.0 1.00 46.0 1
ATOM N NZ . LYS A 5 ? 1.5 3.8 0.0 1.00 48.0 1
"""
    asm_path = tmp_path / "pdb_00001asm_asm1.cif"
    asm_path.write_text(cif_all_atom, encoding="utf-8")

    # 1. With fallback_resolution_A=1.78 -> Tier R1, rSASA > 0, heavy-atom edges > 0
    s_r1 = load_and_clean_structure(asm_path, chains=["A"], fallback_resolution_A=1.78)
    g_r1 = build_structural_graph(s_r1, beta=0.5)
    assert s_r1.resolution_tier == ResolutionTier.R1
    assert s_r1.resolution_A == pytest.approx(1.78)
    assert bool(np.any(s_r1.rsasa_array > 0.0))
    assert g_r1.heavy_atom_edge_count > 0

    # 2. With fallback_resolution_A=3.70 -> Tier R2, rSASA > 0
    s_r2 = load_and_clean_structure(asm_path, chains=["A"], fallback_resolution_A=3.70)
    assert s_r2.resolution_tier == ResolutionTier.R2
    assert bool(np.any(s_r2.rsasa_array > 0.0))

    # 3. Without fallback_resolution_A -> conservative Tier R2 (NOT R3!)
    s_nofb = load_and_clean_structure(asm_path, chains=["A"])
    assert s_nofb.resolution_tier == ResolutionTier.R2
    assert bool(np.any(s_nofb.rsasa_array > 0.0))

    # 4. C-alpha only headerless CIF -> Tier R3 even with fallback_resolution_A=1.78
    cif_ca_only = """data_1CAO
_entry.id 1CAO
_exptl.method 'X-RAY DIFFRACTION'
_struct.title 'C-alpha only trace'
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM C CA . ALA A 1 ? 0.0 0.0 0.0 1.00 20.0 1
ATOM C CA . VAL A 2 ? 3.8 0.0 0.0 1.00 25.0 1
"""
    ca_path = tmp_path / "ca_only.cif"
    ca_path.write_text(cif_ca_only, encoding="utf-8")
    s_ca = load_and_clean_structure(ca_path, chains=["A"], fallback_resolution_A=1.78)
    assert s_ca.resolution_tier == ResolutionTier.R3
    assert np.all(s_ca.rsasa_array == 0.0)


def test_h13_backbone_mask_enforces_ca_dist_le_4p5() -> None:
    """H-13: _build_backbone_mask rejects consecutive auth_seq_id with Cα-Cα > 4.5 Å chain break."""
    from evalpipe.hygiene import _build_backbone_mask

    coords = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [8.69, 0.0, 0.0]], dtype=np.float64)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{seq}",
            chain="A",
            auth_seq_id=seq,
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=2,
        )
        for i, seq in enumerate((331, 332, 333))
    ]
    bb = _build_backbone_mask(residues, ca_dmat=dmat)
    assert bool(bb[0, 1]) is True  # 3.80 A <= 4.5 A
    assert bool(bb[1, 2]) is False  # 4.89 A > 4.5 A chain break (e.g. 4AVA A:332-A:333)
    # Also verify fallback without explicit ca_dmat
    bb_no_dmat = _build_backbone_mask(residues)
    assert np.array_equal(bb, bb_no_dmat)


def test_h21_synthetic_r3_downgrade_strips_cif_path() -> None:
    """H-21: downgrade_structure_to_r3_synthetic sets cif_path='<in-memory-r3>' so disk CIF cannot leak."""
    coords = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0]], dtype=np.float64)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=0.6,
            ca_neighbors_10a=2,
        )
        for i in range(3)
    ]
    s = CleanedStructure(
        pdb_id="ORIG",
        cif_path="/path/to/original_r1.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.5,
        title="Original R1",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(3, 0.6),
        ca_neighbors_10a_array=np.full(3, 2, dtype=np.int64),
        z_b_array=np.zeros(3),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(3)],
    )
    r3_s, r3_g = downgrade_structure_to_r3_synthetic(s)
    assert r3_s.cif_path == "<in-memory-r3>"
    assert r3_s.resolution_tier == ResolutionTier.R3
    assert r3_g.heavy_atom_edge_count == 0


def test_v050_degrade_structure_to_r2_strips_sidechains_beyond_cb() -> None:
    """Protocol v3.4 (Blind Spot #5): degrade_structure_to_r2 retains backbone+Cbeta, strips beyond Cbeta, and exercises R2 graph."""
    from evalpipe.hygiene import (
        build_structural_graph,
        degrade_structure_to_r2,
        downgrade_structure_to_r2_synthetic,
    )

    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [5.0, 4.5, 0.0],
        ],
        dtype=np.float64,
    )
    cb_pts = [
        coords[0] + np.array([0.0, 1.5, 0.0]),  # LYS CB
        coords[1].copy(),                        # GLY (no CB)
        coords[2] + np.array([0.0, 1.5, 0.0]),  # ASP CB
        coords[3] + np.array([0.0, -1.5, 0.0]), # ARG CB
    ]
    comps = ["LYS", "GLY", "ASP", "ARG"]
    heavy_atoms = [
        [
            ("N", "N", coords[0] + np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", coords[0]),
            ("C", "C", coords[0] + np.array([1.2, 0.0, 0.0])),
            ("O", "O", coords[0] + np.array([1.2, -1.0, 0.0])),
            ("CB", "C", cb_pts[0]),
            ("CG", "C", cb_pts[0] + np.array([0.0, 1.5, 0.0])),
            ("NZ", "N", cb_pts[0] + np.array([0.0, 4.5, 0.0])),
        ],
        [
            ("N", "N", coords[1] + np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", coords[1]),
            ("C", "C", coords[1] + np.array([1.2, 0.0, 0.0])),
            ("O", "O", coords[1] + np.array([1.2, -1.0, 0.0])),
        ],
        [
            ("N", "N", coords[2] + np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", coords[2]),
            ("C", "C", coords[2] + np.array([1.2, 0.0, 0.0])),
            ("O", "O", coords[2] + np.array([1.2, -1.0, 0.0])),
            ("CB", "C", cb_pts[2]),
            ("CG", "C", cb_pts[2] + np.array([0.0, 1.5, 0.0])),
            ("OD1", "O", cb_pts[2] + np.array([0.5, 2.5, 0.0])),
            ("OD2", "O", cb_pts[2] + np.array([-0.5, 2.5, 0.0])),
        ],
        [
            ("N", "N", coords[3] + np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", coords[3]),
            ("C", "C", coords[3] + np.array([1.2, 0.0, 0.0])),
            ("O", "O", coords[3] + np.array([1.2, -1.0, 0.0])),
            ("CB", "C", cb_pts[3]),
            ("CZ", "C", cb_pts[3] + np.array([0.0, -3.5, 0.0])),
        ],
    ]
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp=comps[i],
            ca_xyz=tuple(coords[i].tolist()),
            cb_or_centroid_xyz=tuple(cb_pts[i].tolist()),
            ca_b=25.0 + i,
            z_b=float(i - 1.5),
            rsasa=0.7,
            ca_neighbors_10a=3,
        )
        for i in range(4)
    ]
    s_r1 = CleanedStructure(
        pdb_id="SYNR2",
        cif_path="/path/to/r1.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="R1 test",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=np.asarray(cb_pts, dtype=np.float64),
        rsasa_array=np.full(4, 0.7),
        ca_neighbors_10a_array=np.full(4, 3, dtype=np.int64),
        z_b_array=np.array([-1.5, -0.5, 0.5, 1.5]),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms,
    )

    r2 = degrade_structure_to_r2(s_r1)
    assert r2.resolution_tier == ResolutionTier.R2
    assert r2.cif_path == "<in-memory-r2>"
    assert r2.b_factor_valid is False
    assert np.all(r2.z_b_array == 0.0)
    assert np.all(np.isfinite(r2.rsasa_array))
    assert np.any(r2.rsasa_array > 0.0)

    # Sidechains beyond CB (CG, NZ, OD1, OD2, CZ) must be stripped; backbone + CB retained
    kept_names = [{a[0] for a in atoms} for atoms in r2.heavy_atoms_by_idx]
    assert kept_names[0] == {"N", "CA", "C", "O", "CB"}
    assert kept_names[1] == {"N", "CA", "C", "O"}  # GLY has no CB
    assert kept_names[2] == {"N", "CA", "C", "O", "CB"}
    assert kept_names[3] == {"N", "CA", "C", "O", "CB"}
    assert np.allclose(r2.cb_coords[0], cb_pts[0])
    assert np.allclose(r2.cb_coords[1], coords[1])  # GLY uses CA

    # Verify R2 Cbeta graph branch executes cleanly
    r2_graph = build_structural_graph(r2, beta=0.5)
    assert r2_graph.resolution_tier == ResolutionTier.R2
    assert r2_graph.heavy_atom_edge_count == 0
    assert r2_graph.edge_class_counts.get("cg_cbeta", 0) > 0

    r2_s2, r2_g2 = downgrade_structure_to_r2_synthetic(s_r1, beta=0.5)
    assert r2_s2.resolution_tier == ResolutionTier.R2
    assert np.allclose(r2_g2.weight_matrix, r2_graph.weight_matrix)


@pytest.mark.requires_structures
def test_h01_tier1_dev_zero_r3_misclassifications() -> None:
    """H-01 integration lock: all 25 v1.1 tier1_dev targets (incl. _asm1.cif) classify as R1/R2 (25 R1, 0 R3)."""
    from evalpipe.manifests import load_manifest

    manifest = load_manifest(ROOT_DIR / "data" / "benchmarks" / "tier1_dev.json")
    tiers: list[ResolutionTier] = []
    for entry in manifest.entries:
        s = load_and_clean_structure(
            ROOT_DIR / entry.apo_cif_path,
            chains=entry.apo_chains,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        tiers.append(s.resolution_tier)
        assert bool(np.any(s.rsasa_array > 0.0)), f"{entry.target_id} had zero rSASA!"
    assert tiers.count(ResolutionTier.R3) == 0
    assert tiers.count(ResolutionTier.R1) + tiers.count(ResolutionTier.R2) == len(manifest.entries)
    assert tiers.count(ResolutionTier.R1) == len(manifest.entries)
