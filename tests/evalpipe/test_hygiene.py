"""Tests for evalpipe.hygiene deterministic structural preprocessing, degradation, and guardrails."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evalpipe.hygiene import (
    CleanedStructure,
    _build_backbone_mask,
    align_to_canonical_sequence,
    build_structural_graph,
    classify_resolution_tier,
    compute_preprocessing_covariates,
    compute_rsasa,
    degrade_structure_to_r2,
    degrade_structure_to_r3,
    downgrade_structure_to_r2_synthetic,
    downgrade_structure_to_r3_synthetic,
    extract_partner_contacts,
    load_alphafold_plddt,
    load_and_clean_structure,
    load_and_clean_structure_with_atoms,
    parse_mmcif_atoms,
)
from evalpipe.manifests import load_manifest
from evalpipe.models import ResidueInfo, ResolutionTier


def _assert_finite_structure_and_graph(struct: CleanedStructure, graph: Any) -> None:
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
def test_real_4obe_r1_xray_and_gdp_contacts(repo_paths: dict[str, Path]) -> None:
    cif = repo_paths["struct_dir"] / "pdb_00004obe.cif"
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

    gdp = extract_partner_contacts(cif, protein_chains=["B"], ligand_comps=["GDP"], cutoff=4.5)
    assert len(gdp["residue_keys"]) >= 15
    assert "B:12" in gdp["residue_keys"]
    assert "B:16" in gdp["residue_keys"]
    assert gdp["partner_centroid"] is not None
    assert gdp["partner_coords"].shape[1] == 3

    sw2 = [f"B:{r}" for r in (58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103)]
    p90 = float(np.percentile(s.ca_neighbors_10a_array, 90))
    surf_mask = (s.rsasa_array >= 0.05) | (s.ca_neighbors_10a_array <= p90)
    assert sum(bool(surf_mask[s.key_to_idx[k]]) for k in sw2) == len(sw2)


@pytest.mark.requires_structures
def test_real_1opl_r1_xray_and_myristoyl_retention(repo_paths: dict[str, Path]) -> None:
    cif = repo_paths["struct_dir"] / "pdb_00001opl.cif"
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

    myr = [
        f"A:{r}"
        for r in (
            351,
            356,
            359,
            360,
            363,
            448,
            451,
            452,
            453,
            454,
            456,
            481,
            482,
            483,
            484,
            487,
            512,
            521,
            525,
            529,
        )
    ]
    p90 = float(np.percentile(s.ca_neighbors_10a_array, 90))
    surf_mask = (s.rsasa_array >= 0.05) | (s.ca_neighbors_10a_array <= p90)
    retention = sum(bool(surf_mask[s.key_to_idx[k]]) for k in myr) / len(myr)
    assert retention >= 0.90


@pytest.mark.requires_structures
def test_real_5tby_r3_guardrail_blocks_heavy_atoms_and_fake_bfactors(repo_paths: dict[str, Path]) -> None:
    cif = repo_paths["struct_dir"] / "pdb_00005tby.cif"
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
    assert float(g.weight_matrix[bb_upper].min()) > float(g.weight_matrix[nc_upper].max()) > 1.0
    assert np.all(g.eps_matrix[active] < 0.0)
    assert np.allclose(g.weight_matrix[active], np.exp(-g.beta * g.eps_matrix[active]), atol=1e-12)
    _assert_finite_structure_and_graph(s, g)


@pytest.mark.requires_structures
def test_real_6c1h_r2_guardrail_cg_cbeta_and_bfactor_ban(repo_paths: dict[str, Path]) -> None:
    cif = repo_paths["struct_dir"] / "pdb_00006c1h.cif"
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
def test_real_9gz2_r1_cryoem_disables_bfactors(repo_paths: dict[str, Path]) -> None:
    cif = repo_paths["bench_struct_dir"] / "pdb_00009gz2.cif"
    s = load_and_clean_structure(cif, chains=["A"])
    g = build_structural_graph(s, beta=1.0)

    assert s.pdb_id == "9GZ2"
    assert "ELECTRON" in s.method.upper()
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is False
    assert np.all(s.z_b_array == 0.0)
    _assert_finite_structure_and_graph(s, g)


@pytest.mark.requires_structures
def test_real_1nkp_dna_contacts_stripping_and_sifts_mapping(repo_paths: dict[str, Path]) -> None:
    cif = repo_paths["struct_dir"] / "pdb_00001nkp.cif"
    s = load_and_clean_structure(cif, chains=["A", "B"])
    g = build_structural_graph(s, beta=0.5)

    assert s.pdb_id == "1NKP"
    assert len(s.residues) == 171
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is True
    for nt in ("DA", "DT", "DC", "DG"):
        assert nt in s.stripped_het_counts
    _assert_finite_structure_and_graph(s, g)

    res_a900 = s.residues[s.key_to_idx["A:900"]]
    assert res_a900.uniprot_id == "P01106"
    assert res_a900.canonical_seq_id == 353
    res_b202 = s.residues[s.key_to_idx["B:202"]]
    assert res_b202.uniprot_id == "P61244"
    assert res_b202.canonical_seq_id == 23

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
    assert s.residues[1].ca_xyz == pytest.approx((5.3, 0.0, 0.0))
    assert "HOH" in s.stripped_het_counts
    assert bool(g.backbone_mask[0, 1]) is True
    assert bool(g.backbone_mask[1, 2]) is True
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is False
    assert np.all(s.z_b_array == 0.0)
    _assert_finite_structure_and_graph(s, g)

    nw_map = align_to_canonical_sequence(cif_file, s.residues, canonical_sequences={"A": "GGAVMGG"})
    assert nw_map["A:100"][1] == 3
    assert nw_map["A:100A"][1] == 4
    assert nw_map["A:101"][1] == 5


@pytest.mark.requires_structures
def test_alphafold_plddt_and_determinism(repo_paths: dict[str, Path]) -> None:
    plddt_kras = load_alphafold_plddt("P01116", alphafold_dir=repo_paths["af_dir"])
    assert len(plddt_kras) == 189
    assert 0.0 <= plddt_kras[1] <= 100.0
    assert plddt_kras[12] > 90.0

    cif = repo_paths["struct_dir"] / "pdb_00004obe.cif"
    s1 = load_and_clean_structure(cif, chains=["B"])
    s2 = load_and_clean_structure(cif, chains=["B"])
    g1 = build_structural_graph(s1, beta=0.5)
    g2 = build_structural_graph(s2, beta=0.5)

    assert np.array_equal(s1.ca_coords, s2.ca_coords)
    assert np.array_equal(s1.rsasa_array, s2.rsasa_array)
    assert np.array_equal(s1.z_b_array, s2.z_b_array)
    assert np.array_equal(g1.eps_matrix, g2.eps_matrix)
    assert np.array_equal(g1.weight_matrix, g2.weight_matrix)


def test_alphafold_plddt_version_agnostic_glob_picks_latest_version(tmp_path: Path) -> None:
    """load_alphafold_plddt resolves any AF-*-F1-model_vN.cif and prefers the highest version."""
    base_cif = """data_AF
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
ATOM C CA . ALA A 1 ? 0.0 0.0 0.0 1.00 {b1:.2f} 1
ATOM C CA . GLY A 2 ? 3.8 0.0 0.0 1.00 {b2:.2f} 1
"""
    (tmp_path / "AF-Q99999-F1-model_v4.cif").write_text(base_cif.format(b1=70.0, b2=75.0), encoding="utf-8")
    (tmp_path / "AF-Q99999-F1-model_v10.cif").write_text(base_cif.format(b1=92.5, b2=88.0), encoding="utf-8")
    plddt = load_alphafold_plddt("Q99999", alphafold_dir=tmp_path)
    assert plddt == {1: pytest.approx(92.5), 2: pytest.approx(88.0)}


@pytest.mark.requires_structures
def test_tier_r3_covalent_hierarchy_and_eps_consistency(repo_paths: dict[str, Path]) -> None:
    """Tier R3 obeys w = exp(-beta * eps) with strict backbone > noncovalent ordering."""
    cif = repo_paths["struct_dir"] / "pdb_00005tby.cif"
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
        assert np.all(g.eps_matrix[nc] < 0.0)
        assert float(g.weight_matrix[bb].min()) > float(g.weight_matrix[nc].max()) > 1.0
        assert np.allclose(g.weight_matrix[active], np.exp(-beta * g.eps_matrix[active]), atol=1e-12)
        assert np.all(g.weight_matrix[~active] == 0.0)
        assert np.all(g.eps_matrix[~active] == 0.0)


def test_altloc_highest_occupancy_beats_label_a(tmp_path: Path) -> None:
    """altLoc with highest occupancy wins over label 'A', with deterministic alphabetical tie-breaking."""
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
    assert by_res_atom[("A", 1, "CA")]["alt"] == "B"
    assert by_res_atom[("A", 1, "CA")]["xyz"] == pytest.approx((9.5, 0.0, 0.0))
    assert ("A", 1, "CB") in by_res_atom
    assert ("A", 4, "CA") in by_res_atom
    assert by_res_atom[("A", 2, "CA")]["alt"] == "A"
    assert by_res_atom[("A", 2, "CA")]["xyz"] == pytest.approx((12.8, 0.0, 0.0))
    assert by_res_atom[("A", 3, "CA")]["alt"] == "."
    assert by_res_atom[("A", 3, "CA")]["xyz"] == pytest.approx((16.5, 0.0, 0.0))

    s = load_and_clean_structure(cif_file, chains=["A"])
    assert len(s.residues) == 4
    assert s.residues[0].ca_xyz == pytest.approx((9.5, 0.0, 0.0))


@pytest.mark.requires_structures
def test_rsasa_300pt_rotation_variance(repo_paths: dict[str, Path]) -> None:
    """300-point Fibonacci sphere Shrake-Rupley keeps SO(3) rotation delta < 0.035."""
    cif = repo_paths["struct_dir"] / "pdb_00004obe.cif"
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


def test_preprocessing_covariates_single_pass_load_and_synthetic_r3(tmp_path: Path) -> None:
    """load_and_clean_structure_with_atoms, declarative truncation detection, and synthetic R1->R3 degradation."""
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

    s, raw_atoms = load_and_clean_structure_with_atoms(cif_file, chains=["A"])
    assert s.resolution_tier == ResolutionTier.R1
    assert s.b_factor_valid is True
    assert len(raw_atoms) > 0

    cov = compute_preprocessing_covariates(
        s,
        cif_file,
        allosteric_keys=["A:6", "A:7"],
        orthosteric_keys=["A:1", "A:2"],
        entry_notes="monomer chain A; truncated residues 1-500",
        homolog_cluster="P00001",
        raw_atoms=raw_atoms,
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

    r3_only = degrade_structure_to_r3(s)
    r3_s, r3_g = downgrade_structure_to_r3_synthetic(s, beta=0.5)
    assert r3_only.resolution_tier == ResolutionTier.R3
    assert r3_only.cif_path == "<in-memory-r3>"
    assert np.all(r3_only.rsasa_array == 0.0)
    assert r3_s.resolution_tier == ResolutionTier.R3
    assert r3_s.b_factor_valid is False
    assert np.all(r3_s.z_b_array == 0.0)
    assert np.all(r3_s.rsasa_array == 0.0)
    assert all(len(atoms) == 1 and atoms[0][0] == "CA" for atoms in r3_s.heavy_atoms_by_idx)
    assert r3_g.resolution_tier == ResolutionTier.R3
    assert r3_g.heavy_atom_edge_count == 0
    _assert_finite_structure_and_graph(r3_s, r3_g)
    bb_w = r3_g.weight_matrix[r3_g.backbone_mask]
    nc_w = r3_g.weight_matrix[r3_g.noncovalent_mask]
    assert bb_w.size > 0 and nc_w.size > 0
    assert float(np.min(bb_w)) > float(np.max(nc_w))


def test_r1_backbone_energy_harmonized_and_no_double_count() -> None:
    """Tier R1 backbone eps is exactly -1.5 with default beta=0.5."""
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
        ca_neighbors_10a_array=np.full(8, 4, dtype=np.int64),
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


def test_mse_to_met_renames_atom_se_to_sd(tmp_path: Path) -> None:
    """Remapping MSE -> MET renames both element SE->S and atom name SE->SD."""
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


def test_headerless_asm1_fallback_resolution_and_tier_classification(tmp_path: Path) -> None:
    """Headerless _asm1.cif with sidechains classifies via fallback_resolution_A (or R2), never R3."""
    assert classify_resolution_tier(None, "Full-atom biological assembly", 0.92) == ResolutionTier.R2
    assert classify_resolution_tier(None, "Homology model of X", 0.95) == ResolutionTier.R3
    assert classify_resolution_tier(None, "C-alpha only trace", 0.0) == ResolutionTier.R3
    assert classify_resolution_tier(1.78, "X-ray assembly", 0.92) == ResolutionTier.R1
    assert classify_resolution_tier(1.78, "C-alpha trace", 0.0) == ResolutionTier.R3
    assert classify_resolution_tier(3.70, "EM assembly", 0.92) == ResolutionTier.R2
    assert classify_resolution_tier(5.50, "Low-res EM", 0.92) == ResolutionTier.R3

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

    s_r1 = load_and_clean_structure(asm_path, chains=["A"], fallback_resolution_A=1.78)
    g_r1 = build_structural_graph(s_r1, beta=0.5)
    assert s_r1.resolution_tier == ResolutionTier.R1
    assert s_r1.resolution_A == pytest.approx(1.78)
    assert bool(np.any(s_r1.rsasa_array > 0.0))
    assert g_r1.heavy_atom_edge_count > 0

    s_r2 = load_and_clean_structure(asm_path, chains=["A"], fallback_resolution_A=3.70)
    assert s_r2.resolution_tier == ResolutionTier.R2
    assert bool(np.any(s_r2.rsasa_array > 0.0))

    s_nofb = load_and_clean_structure(asm_path, chains=["A"])
    assert s_nofb.resolution_tier == ResolutionTier.R2
    assert bool(np.any(s_nofb.rsasa_array > 0.0))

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


def test_backbone_mask_enforces_ca_dist_le_4p5() -> None:
    """_build_backbone_mask rejects consecutive auth_seq_id pairs separated by > 4.5 A."""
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
    assert bool(bb[0, 1]) is True
    assert bool(bb[1, 2]) is False
    assert np.array_equal(bb, _build_backbone_mask(residues))


def test_synthetic_r3_downgrade_strips_cif_path() -> None:
    """downgrade_structure_to_r3_synthetic sets cif_path='<in-memory-r3>' and zeros rSASA."""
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
    assert np.all(r3_s.rsasa_array == 0.0)
    assert r3_g.heavy_atom_edge_count == 0


def test_degrade_structure_to_r2_strips_sidechains_beyond_cb() -> None:
    """degrade_structure_to_r2 retains backbone+CB, strips distal sidechain atoms, and builds R2 graph."""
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
        coords[0] + np.array([0.0, 1.5, 0.0]),
        coords[1].copy(),
        coords[2] + np.array([0.0, 1.5, 0.0]),
        coords[3] + np.array([0.0, -1.5, 0.0]),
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

    kept_names = [{a[0] for a in atoms} for atoms in r2.heavy_atoms_by_idx]
    assert kept_names[0] == {"N", "CA", "C", "O", "CB"}
    assert kept_names[1] == {"N", "CA", "C", "O"}
    assert kept_names[2] == {"N", "CA", "C", "O", "CB"}
    assert kept_names[3] == {"N", "CA", "C", "O", "CB"}
    assert np.allclose(r2.cb_coords[0], cb_pts[0])
    assert np.allclose(r2.cb_coords[1], coords[1])

    r2_graph = build_structural_graph(r2, beta=0.5)
    assert r2_graph.resolution_tier == ResolutionTier.R2
    assert r2_graph.heavy_atom_edge_count == 0
    assert r2_graph.edge_class_counts.get("cg_cbeta", 0) > 0

    r2_s2, r2_g2 = downgrade_structure_to_r2_synthetic(s_r1, beta=0.5)
    assert r2_s2.resolution_tier == ResolutionTier.R2
    assert np.allclose(r2_g2.weight_matrix, r2_graph.weight_matrix)


@pytest.mark.requires_structures
def test_tier1_dev_zero_r3_misclassifications(repo_paths: dict[str, Path]) -> None:
    """All 27 v1.3 tier1_dev targets (including biological assemblies) classify as R1 with non-zero rSASA."""
    root = repo_paths["root"]
    manifest = load_manifest(repo_paths["bench_dir"] / "tier1_dev.json")
    tiers: list[ResolutionTier] = []
    for entry in manifest.entries:
        s = load_and_clean_structure(
            root / entry.apo_cif_path,
            chains=entry.apo_chains,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        tiers.append(s.resolution_tier)
        assert bool(np.any(s.rsasa_array > 0.0)), f"{entry.target_id} had zero rSASA!"
    assert tiers.count(ResolutionTier.R3) == 0
    assert tiers.count(ResolutionTier.R1) == len(manifest.entries)


def test_graph_bundle_with_weights_rebuilds_eps_and_noncovalent_mask(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """GraphBundle.with_weights synchronizes weight_matrix, eps_matrix, and noncovalent_mask."""
    _, graph = make_synthetic_struct_and_graph(n=12)
    orig_eps = graph.eps_matrix.copy()
    orig_nc = graph.noncovalent_mask.copy()

    # Construct a rewired symmetric non-backbone weight matrix
    w_new = np.where(graph.backbone_mask, graph.weight_matrix, 0.0)
    w_new[0, 8] = w_new[8, 0] = 2.5
    w_new[2, 10] = w_new[10, 2] = 1.8
    rebuilt = graph.with_weights(w_new)

    assert np.array_equal(graph.eps_matrix, orig_eps)  # original immutable
    assert np.array_equal(graph.noncovalent_mask, orig_nc)
    assert bool(rebuilt.noncovalent_mask[0, 8]) is True
    assert bool(rebuilt.noncovalent_mask[2, 10]) is True
    assert int(np.sum(rebuilt.noncovalent_mask)) == 4  # 2 undirected edges
    assert rebuilt.eps_matrix[0, 8] == pytest.approx(-math.log(2.5) / graph.beta)
    assert rebuilt.eps_matrix[2, 10] == pytest.approx(-math.log(1.8) / graph.beta)
    active = rebuilt.backbone_mask | rebuilt.noncovalent_mask
    assert np.allclose(rebuilt.weight_matrix[active], np.exp(-rebuilt.beta * rebuilt.eps_matrix[active]), atol=1e-12)
    assert np.all(rebuilt.eps_matrix[~active] == 0.0)


def test_rsasa_strict_so3_invariance_and_r3_stabilizing_eps_sign(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Local SO(3)-equivariant rSASA frame gives <1e-10 drift under arbitrary rotations; R3 eps < 0."""
    struct, _ = make_synthetic_struct_and_graph(n=18)
    comps = [r.comp for r in struct.residues]
    base_rsasa = compute_rsasa(comps, struct.heavy_atoms_by_idx)

    for seed in (11, 22, 33):
        rot = Rotation.random(random_state=seed).as_matrix()
        shift = np.array([15.0, -9.2, 4.7], dtype=np.float64)
        rot_atoms = [[(nm, el, xyz @ rot.T + shift) for nm, el, xyz in atoms] for atoms in struct.heavy_atoms_by_idx]
        rot_rsasa = compute_rsasa(comps, rot_atoms)
        drift = float(np.max(np.abs(rot_rsasa - base_rsasa)))
        assert drift < 1e-10, f"SO(3) rSASA drift {drift:.3e} >= 1e-10"

    _, r3_g = downgrade_structure_to_r3_synthetic(struct, beta=0.5)
    active = r3_g.backbone_mask | r3_g.noncovalent_mask
    assert np.any(r3_g.noncovalent_mask)
    assert np.all(r3_g.eps_matrix[active] < 0.0)
    assert (
        float(r3_g.weight_matrix[r3_g.backbone_mask].min())
        > float(r3_g.weight_matrix[r3_g.noncovalent_mask].max())
        > 1.0
    )


def test_sec_pyl_modified_aa_retention_and_native_r2_cb_parity(tmp_path: Path) -> None:
    """SEC->CYS (SE->SG/S) & PYL->LYS are retained; native R2 cb_coords matches degraded R2."""
    cif_text = """data_SECPYL
_entry.id SECPYL
_exptl.method 'ELECTRON MICROSCOPY'
_em_3d_reconstruction.resolution 4.00
_struct.title 'Native R2 test with SEC and PYL'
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
HETATM C CA . SEC A 1 ? 0.0 0.0 0.0 1.00 30.0 1
HETATM C CB . SEC A 1 ? 0.0 1.5 0.0 1.00 30.0 1
HETATM SE SE . SEC A 1 ? 0.0 3.3 0.0 1.00 30.0 1
HETATM C CA . PYL A 2 ? 3.8 0.0 0.0 1.00 30.0 1
HETATM C CB . PYL A 2 ? 3.8 1.5 0.0 1.00 30.0 1
HETATM C CG . PYL A 2 ? 3.8 3.0 0.0 1.00 30.0 1
HETATM N NZ . PYL A 2 ? 3.8 6.5 0.0 1.00 30.0 1
ATOM   C CA . GLY A 3 ? 7.6 0.0 0.0 1.00 30.0 1
"""
    cif_p = tmp_path / "sec_pyl_r2.cif"
    cif_p.write_text(cif_text, encoding="utf-8")

    s_r2 = load_and_clean_structure(cif_p, chains=["A"])
    assert s_r2.resolution_tier == ResolutionTier.R2
    assert [r.comp for r in s_r2.residues] == ["CYS", "LYS", "GLY"]
    sec_atoms = {nm: el for nm, el, _ in s_r2.heavy_atoms_by_idx[0]}
    assert sec_atoms.get("SG") == "S"
    assert "SE" not in sec_atoms
    # Native R2 prefers CB atom (not distal sidechain centroid!) matching degrade_structure_to_r2
    assert np.allclose(s_r2.cb_coords[1], [3.8, 1.5, 0.0])
    assert np.allclose(s_r2.cb_coords[2], [7.6, 0.0, 0.0])
    s_deg = degrade_structure_to_r2(s_r2)
    assert np.allclose(s_r2.cb_coords, s_deg.cb_coords)


def test_r3_cutoff_default_and_with_weights_heavy_count_and_backbone_regressions(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Verify R3 C-alpha cutoff default (10.0 A) and GraphBundle.with_weights invariants."""
    import inspect

    assert inspect.signature(build_structural_graph).parameters["ca_cutoff_r3"].default == 10.0

    # Identity with_weights on R1 preserves heavy_atom_edge_count (never inflates with Cα baseline edges)
    struct, graph = make_synthetic_struct_and_graph(n=18)
    assert graph.resolution_tier == ResolutionTier.R1
    id_rebuilt = graph.with_weights(graph.weight_matrix)
    assert id_rebuilt.heavy_atom_edge_count == graph.heavy_atom_edge_count

    # Zeroing a backbone edge in new_weight_matrix clears backbone_mask even with preserve_backbone=True
    bb_i, bb_j = np.where(np.triu(graph.backbone_mask, k=1))
    assert bb_i.size > 0
    i0, j0 = int(bb_i[0]), int(bb_j[0])
    w_drop_bb = graph.weight_matrix.copy()
    w_drop_bb[i0, j0] = w_drop_bb[j0, i0] = 0.0
    rebuilt_drop = graph.with_weights(w_drop_bb, preserve_backbone=True)
    assert bool(rebuilt_drop.backbone_mask[i0, j0]) is False
    assert bool(rebuilt_drop.backbone_mask[j0, i0]) is False
    assert rebuilt_drop.weight_matrix[i0, j0] == 0.0
    assert rebuilt_drop.eps_matrix[i0, j0] == 0.0
    assert rebuilt_drop.edge_class_counts["backbone"] == graph.edge_class_counts["backbone"] - 1
    assert struct.pdb_id is not None

    # build_structural_graph rejects bool beta (must not coerce True -> 1.0)
    with pytest.raises(ValueError, match="beta"):
        build_structural_graph(struct, beta=True)  # type: ignore[arg-type]


def test_graph_bundle_with_weights_extreme_scale_no_overflow(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """GraphBundle.with_weights symmetrizes 0.9e308 overflow-safely without inf/neginf eps."""
    _, graph = make_synthetic_struct_and_graph(n=16)
    w_huge = np.zeros((16, 16), dtype=np.float64)
    w_huge[0, 1] = w_huge[1, 0] = 0.9e308
    g_huge = graph.with_weights(w_huge)
    assert np.all(np.isfinite(g_huge.weight_matrix))
    assert np.all(np.isfinite(g_huge.eps_matrix))
    assert g_huge.weight_matrix[0, 1] == pytest.approx(0.9e308, rel=1e-12)
    assert g_huge.eps_matrix[0, 1] < 0.0


def test_graph_bundle_with_weights_rejects_complex_and_bool(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """GraphBundle.with_weights strictly rejects complex and bool weight matrices."""
    import warnings

    _, graph = make_synthetic_struct_and_graph(n=10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="complex"):
            graph.with_weights(np.ones((10, 10), dtype=np.complex128) + 1j)
        with pytest.raises(ValueError, match="bool"):
            graph.with_weights(np.ones((10, 10), dtype=bool))
    assert not caught
