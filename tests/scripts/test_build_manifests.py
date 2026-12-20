"""Unit tests for scripts/build_manifests.py."""

from __future__ import annotations

import ast
import inspect
import json
import re
from datetime import datetime
from pathlib import Path

import build_manifests as bm
import numpy as np
import pytest

from evalpipe import DATASET_VERSION
from evalpipe.hygiene import load_and_clean_structure
from evalpipe.manifests import verify_manifest_hashes
from evalpipe.models import BenchmarkEntry, TierManifest

ROOT = Path(__file__).resolve().parents[2]

_ISO8601_UTC_Z_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

_SYNTHETIC_ATOM_SITE_HEADER = (
    "data_SYN\nloop_\n"
    "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
    "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
    "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
    "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
    "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
)


def _write_synthetic_ca_pair_cifs(
    base_dir: Path,
    *,
    n_residues: int = 19,
    include_b: bool = True,
) -> tuple[Path, Path | None]:
    """Write minimal distinct-sequence synthetic CA mmCIF files ``1aaa`` (and optionally ``1bbb``)."""
    struct_dir = base_dir / "data" / "benchmarks" / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)
    cif_a = struct_dir / "pdb_00001aaa.cif"
    rows_a = "\n".join(
        f"ATOM {i} C CA . ALA A {i} ? {i * 3.8:.1f} 0.0 0.0 1.0 20.0 {i} A 1" for i in range(1, n_residues + 1)
    )
    cif_a.write_text(_SYNTHETIC_ATOM_SITE_HEADER + rows_a + "\n", encoding="utf-8")

    if not include_b:
        return cif_a, None

    cif_b = struct_dir / "pdb_00001bbb.cif"
    rows_b = "\n".join(
        f"ATOM {i} C CA . GLY A {i} ? 0.0 {i * 3.8:.1f} 0.0 1.0 20.0 {i} A 1" for i in range(1, n_residues + 1)
    )
    cif_b.write_text(_SYNTHETIC_ATOM_SITE_HEADER + rows_b + "\n", encoding="utf-8")
    return cif_a, cif_b


def _make_entry(
    target_id: str,
    *,
    tier: str = "tier1_dev",
    stratum: str = "preformed",
    uniprot_id: str = "P12345",
    apo_pdb: str = "1ABC",
    apo_chains: list[str] | None = None,
    apo_resolution_A: float = 2.0,
    holo_pdb: str | None = "1ABD",
    holo_chains: list[str] | None = None,
    allosteric_ligand_comp: str | None = "DRG",
    orthosteric_residues: list[str] | None = None,
    allosteric_residues: list[str] | None = None,
    allosteric_sites: list[list[str]] | None = None,
    homolog_cluster: str = "1.10.10.10",
    pocket_rmsd_A: float = 0.8,
    n_residues_apo: int = 400,
    is_control: bool = False,
) -> BenchmarkEntry:
    return BenchmarkEntry(
        target_id=target_id,
        tier=tier,  # type: ignore[arg-type]
        stratum=stratum,  # type: ignore[arg-type]
        archetype="compact_globular",
        uniprot_id=uniprot_id,
        apo_pdb=apo_pdb,
        apo_chains=apo_chains or ["A"],
        apo_cif_path=f"data/benchmarks/structures/pdb_0000{apo_pdb.lower()}.cif",
        apo_resolution_A=apo_resolution_A,
        holo_pdb=holo_pdb,
        holo_chains=holo_chains if holo_chains is not None else (["A"] if holo_pdb else []),
        holo_cif_path=f"data/benchmarks/structures/pdb_0000{holo_pdb.lower()}.cif" if holo_pdb else None,
        holo_resolution_A=2.0 if holo_pdb else None,
        allosteric_ligand_comp=allosteric_ligand_comp,
        orthosteric_residues=orthosteric_residues if orthosteric_residues is not None else ["A:10", "A:11"],
        allosteric_residues=allosteric_residues if allosteric_residues is not None else ["A:50", "A:51"],
        allosteric_sites=allosteric_sites,
        homolog_cluster=homolog_cluster,
        pocket_rmsd_A=pocket_rmsd_A,
        n_residues_apo=n_residues_apo,
        is_control=is_control,
    )


def test_cli_defaults_and_version_neutral_flags(tmp_path: Path) -> None:
    """CLI parser exposes version-neutral flags (--dry-run, --plan, --lock-plan) with safe defaults."""
    assert hasattr(bm, "build_manifests")
    assert hasattr(bm, "run_dry_run")
    assert hasattr(bm, "lock_plan")
    assert hasattr(bm, "_audit_manifest_entry")

    args = bm.parse_args([])
    assert args.max_rigid_negatives == 14
    assert args.write_locked is False
    assert args.dry_run is False
    assert args.plan is None
    assert args.lock_plan is None

    plan_file = tmp_path / "plan.json"
    parsed_dry = bm.parse_args(["--dry-run", "--plan", str(plan_file)])
    assert parsed_dry.dry_run is True
    assert parsed_dry.plan == plan_file

    parsed_lock = bm.parse_args(["--lock-plan", str(plan_file), "--write-locked"])
    assert parsed_lock.lock_plan == plan_file
    assert parsed_lock.write_locked is True

    sig = inspect.signature(bm.run_dry_run)
    assert "plan_path" in sig.parameters


def test_check_ligand_purity_blocks_solvents_lipids_and_out_of_range_mw() -> None:
    ok_solv, reason_solv = bm.check_ligand_purity("GOL")
    assert ok_solv is False
    assert "SOLVENT" in reason_solv

    ok_lip, reason_lip = bm.check_ligand_purity("PLM")
    assert ok_lip is False
    assert "LIPID" in reason_lip

    ok_mw, reason_mw = bm.check_ligand_purity("DRG", {"formula_weight": 1500.0})
    assert ok_mw is False
    assert "MW_HIGH" in reason_mw

    ok_good, reason_good = bm.check_ligand_purity("DRG", {"formula_weight": 350.0})
    assert ok_good is True
    assert reason_good == "OK"


def test_redact_holdout_pair_protects_tier2_holdout() -> None:
    pair = {
        "tier_a": "tier1_dev",
        "target_a": "1SUG_1T49_892",
        "tier_b": "tier2_holdout",
        "target_b": "SECRET_ID",
    }
    redacted = bm._redact_holdout_pair(pair)
    assert redacted is not None
    assert redacted["target_a"] == "1SUG_1T49_892"
    assert redacted["target_b"] == "REDACTED_TIER2_HOLDOUT"
    assert "SECRET_ID" not in str(redacted)


def test_main_refuses_overwrite_locked_dir_without_flag(tmp_path: Path) -> None:
    dummy_pool = tmp_path / "pool.json"
    dummy_pool.write_text("[]", encoding="utf-8")
    assert bm.main(["--candidate-pool", str(dummy_pool)]) == 2
    assert bm.main(["--lock-plan", str(dummy_pool)]) == 2
    assert bm.main([]) == 2


def test_kabsch_rmsd_uses_public_evalpipe_kabsch_and_zero_private_imports() -> None:
    """kabsch_rmsd delegates to public evalpipe.manifests.kabsch_weighted with zero private imports."""
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [3.8, 3.8, 0.0],
            [0.0, 3.8, 2.5],
        ],
        dtype=np.float64,
    )
    theta = 0.85
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    transformed = pts @ rot.T + np.array([12.5, -7.2, 4.1])
    assert bm.kabsch_rmsd(pts, transformed) == pytest.approx(0.0, abs=1e-12)
    assert bm.kabsch_rmsd(pts[:2], transformed[:2]) == 0.0

    perturbed = transformed.copy()
    perturbed[0] += np.array([0.0, 0.0, 2.0])
    assert bm.kabsch_rmsd(pts, perturbed) > 0.1

    bm_src = (ROOT / "scripts" / "build_manifests.py").read_text(encoding="utf-8")
    tree = ast.parse(bm_src)
    private_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(("evalpipe._", "allostery._")):
                private_imports.append(ast.unparse(node))
            elif node.module.startswith(("evalpipe", "allostery")):
                for alias in node.names:
                    if alias.name.startswith("_"):
                        private_imports.append(ast.unparse(node))
    assert private_imports == [], f"Private evalpipe/allostery imports found: {private_imports}"
    assert bm.MANIFEST_VERSION == DATASET_VERSION


def test_merge_overlapping_sites_and_duplicate_site_invariant_gate() -> None:
    """Near-duplicate mapped sites (JI >= 0.50) merge cleanly and fail invariant checks if unmerged."""
    site_a = [f"A:{i}" for i in range(10, 25)]  # 15 residues
    site_a_dup = [f"A:{i}" for i in range(10, 24)]  # 14/15 = 0.933 Jaccard
    site_b = [f"B:{i}" for i in range(10, 25)]
    merged_sites, merged_rmsds = bm.merge_overlapping_sites([(site_a, 1.50), (site_a_dup, 1.60), (site_b, 1.55)])
    assert len(merged_sites) == 2
    assert len(merged_rmsds) == 2
    assert set(merged_sites[0]) == set(site_a) or set(merged_sites[1]) == set(site_a)

    bad_entry = _make_entry(
        "DUP_SITE_TEST",
        allosteric_residues=sorted(set(site_a) | set(site_b)),
        allosteric_sites=[site_a, site_a_dup, site_b],
    )
    fails = bm.check_entry_site_invariants(bad_entry)
    assert "DUPLICATE_OVERLAPPING_SITES" in fails


def test_deduplicate_entry_residue_lists_and_reject_duplicate_keys() -> None:
    """Residue key lists (e.g. 1NB4_2DXS_JTP orthosteric_residues) must never contain duplicates."""
    raw = {
        "orthosteric_residues": ["A:10", "A:10", "A:2", "A:2"],
        "allosteric_residues": ["A:50", "A:50", "A:51"],
        "allosteric_residues_distal": ["A:51", "A:50", "A:50"],
        "allosteric_sites": [["A:50", "A:51", "A:50"]],
        "known_secondary_allosteric_residues": ["A:80", "A:80"],
    }
    cleaned = bm.deduplicate_entry_residue_lists(raw)
    assert cleaned["orthosteric_residues"] == ["A:2", "A:10"]
    assert cleaned["allosteric_residues"] == ["A:50", "A:51"]
    assert cleaned["allosteric_sites"] == [["A:50", "A:51"]]

    dup_entry = _make_entry(
        "DUP_KEY_TEST",
        orthosteric_residues=["A:10", "A:10"],
        allosteric_residues=["A:50", "A:51"],
        allosteric_sites=[["A:50", "A:51"]],
    )
    assert "DUP_RESIDUE_KEYS_ORTHOSTERIC_RESIDUES" in bm.check_entry_site_invariants(dup_entry)


def test_orthosteric_reference_pdb_requires_peer_reviewed_citation() -> None:
    """Unpublished or preprint orthosteric reference PDBs (e.g. 7ILM) MUST fail G-E1B."""
    assert bm.extract_ortho_pdb_from_notes("ortho=7ILM(RNA, n=16); allo=7UXZ(GKP)") == "7ILM"
    assert bm.extract_ortho_pdb_from_notes("ortho=uniprot_active_site(ACT, n=8)") is None

    pub_meta = {
        "rcsb_primary_citation": {
            "journal_abbrev": "J. Mol. Biol.",
            "pdbx_database_id_DOI": "10.1016/j.jmb.2020.01.001",
            "pdbx_database_id_PubMed": 12345678,
        }
    }
    unpub_ortho_meta = {
        "rcsb_primary_citation": {
            "journal_abbrev": "To be published",
            "pdbx_database_id_DOI": None,
            "pdbx_database_id_PubMed": None,
        }
    }
    ok, reason = bm.check_peer_reviewed_and_non_catalytic(
        pub_meta,
        pub_meta,
        ortho_meta=unpub_ortho_meta,
        require_ortho_peer_reviewed=True,
        require_holo=True,
    )
    assert ok is False
    assert "G-E1B_ORTHO_" in reason

    ok_good, reason_good = bm.check_peer_reviewed_and_non_catalytic(
        pub_meta,
        pub_meta,
        ortho_meta=pub_meta,
        require_ortho_peer_reviewed=True,
        require_holo=True,
    )
    assert ok_good is True
    assert reason_good == "OK"


def test_rigid_negative_purity_mutations_toxin_and_resolution_matching() -> None:
    """Reject mutated rigid apos, organic/oligosaccharide holos, toxins, and resolution confounders."""
    apo_atoms = {f"A:{i}": {"CA": np.array([float(i), 0.0, 0.0])} for i in range(1, 101)}
    wt_seq = "A" * 100
    mut_seq = "A" * 19 + "K" + "A" * 80  # Mutation at position 20 (inside [1, 100], catches N41K at pos 20)

    # 1. Zero terminal grace on rigid negatives catches mutation at pos 20
    mut_meta = {
        "struct": {"title": "Wild-type enzyme structure"},
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {
                    "auth_asym_ids": ["A"],
                    "uniprot_ids": ["P13717"],
                },
                "entity_poly": {"pdbx_seq_one_letter_code_can": mut_seq},
                "rcsb_polymer_entity_align": [
                    {
                        "reference_database_accession": "P13717",
                        "aligned_regions": [{"entity_beg_seq_id": 1, "ref_beg_seq_id": 1, "length": 100}],
                    }
                ],
                "rcsb_polymer_entity": {"pdbx_description": "Extracellular endonuclease"},
            }
        ],
        "nonpolymer_entities": [],
    }
    ok_mut, reason_mut = bm.check_wt_apo_and_ligand_free_chains(
        mut_meta,
        apo_atoms,
        ["A"],
        "P13717",
        [],
        uniprot_sequence=wt_seq,
        max_internal_mutations=0,
        is_rigid_negative=True,
    )
    assert ok_mut is False
    assert "G-E2B_MULTI_INTERNAL_MUTS" in reason_mut

    # 2. Strict metals-only ban catches holo oligosaccharide BEM+MAW+SO4 (like RIGID_9FHY)
    oligo_meta = {
        "struct": {"title": "Polysaccharide lyase complex"},
        "polymer_entities": [],
        "nonpolymer_entities": [
            {"nonpolymer_comp": {"chem_comp": {"id": "BEM", "formula_weight": 194.1, "name": "Mannuronic acid"}}}
        ],
    }
    ok_oligo, reason_oligo = bm.check_wt_apo_and_ligand_free_chains(
        oligo_meta, apo_atoms, ["A"], "A0A173Y4C9", [], is_rigid_negative=True
    )
    assert ok_oligo is False
    assert "G-E2B_RIGID_NON_METAL_HETATM" in reason_oligo

    # 3. Conformational toxin/serpin ban catches pesticidal pore-forming toxin (like RIGID_8BEZ)
    toxin_meta = {
        "struct": {"title": "Crystal structure of Tpp49Aa1 pesticidal protein"},
        "polymer_entities": [],
        "nonpolymer_entities": [],
    }
    ok_tox, reason_tox = bm.check_wt_apo_and_ligand_free_chains(
        toxin_meta, apo_atoms, ["A"], "A7WK53", [], is_rigid_negative=True
    )
    assert ok_tox is False
    assert "G-E2B_RIGID_CONFORMATIONAL_TOXIN_OR_SERPIN" in reason_tox

    # 4. Single-study ban on rigid negatives
    clean_meta = {"struct": {"title": "Clean rigid enzyme"}, "polymer_entities": [], "nonpolymer_entities": []}
    ok_pub, reason_pub = bm.check_wt_apo_and_ligand_free_chains(
        clean_meta,
        apo_atoms,
        ["A"],
        "P05089",
        [],
        is_rigid_negative=True,
        distinct_publication_count=1,
    )
    assert ok_pub is False
    assert "G-E4B_RIGID_SINGLE_STUDY" in reason_pub

    # 5. Resolution matching gate rejects confounded high-res rigid panel and passes matched panel
    prim = [_make_entry(f"P{i}", apo_resolution_A=r) for i, r in enumerate([1.8, 2.0, 2.1, 2.2, 2.4, 2.6])]
    conf_neg = [
        _make_entry(
            f"N{i}",
            tier="aux_rigid_negatives",
            stratum="rigid_negative",
            apo_resolution_A=r,
            holo_pdb=None,
            allosteric_ligand_comp=None,
            orthosteric_residues=[],
            allosteric_residues=[],
            is_control=True,
        )
        for i, r in enumerate([1.05, 1.10, 1.20, 1.30, 1.50, 1.60])
    ]
    matched_neg = [
        _make_entry(
            f"M{i}",
            tier="aux_rigid_negatives",
            stratum="rigid_negative",
            apo_resolution_A=r,
            holo_pdb=None,
            allosteric_ligand_comp=None,
            orthosteric_residues=[],
            allosteric_residues=[],
            is_control=True,
        )
        for i, r in enumerate([1.75, 2.05, 2.10, 2.20, 2.35, 2.55])
    ]
    ok_conf, stats_conf = bm.check_rigid_panel_resolution_matching(prim, conf_neg)
    assert ok_conf is False
    assert stats_conf["mwu_p"] <= 0.10

    ok_match, stats_match = bm.check_rigid_panel_resolution_matching(prim, matched_neg)
    assert ok_match is True
    assert stats_match["mwu_p"] > 0.10
    assert abs(stats_match["auroc_primary_gt_rigid"] - 0.50) <= 0.15


def test_within_tier_redundancy_catches_cluster_collisions(tmp_path: Path) -> None:
    """Within-tier CATH/homolog_cluster collisions (like 1B4A vs 1E2X) MUST be caught."""
    _write_synthetic_ca_pair_cifs(tmp_path, n_residues=24)

    e1 = _make_entry("1AAA_1AAD_LIG", uniprot_id="P11111", apo_pdb="1AAA", homolog_cluster="1.10.10.10")
    e2 = _make_entry("1BBB_1BBD_LIG", uniprot_id="P22222", apo_pdb="1BBB", homolog_cluster="1.10.10.10")
    manifest = TierManifest(
        tier="tier1_dev",
        version=DATASET_VERSION,
        created_utc="2026-12-17T00:00:00Z",
        n_entries=2,
        entries=[e1, e2],
    )

    res = bm.audit_within_tier_redundancy(
        {"tier1_dev": manifest},
        check_tiers=("tier1_dev",),
        base_dir=tmp_path,
        max_workers=1,
    )
    assert res["passed"] is False
    assert len(res["per_tier"]["tier1_dev"]["cluster_collisions"]) == 1
    assert res["per_tier"]["tier1_dev"]["cluster_collisions"][0]["cluster"] == "1.10.10.10"


def test_covalent_multi_ccd_ligand_merging_preserves_full_contacts() -> None:
    """Covalently bonded multi-CCD ligands (e.g. FadR COA+MYR at 1.78 A) merge into one instance."""
    holo_res_atoms = {
        # 4 residues contacting COA
        "A:10": {"CA": np.array([0.0, 3.5, 0.0])},
        "A:11": {"CA": np.array([1.0, 3.5, 0.0])},
        "A:12": {"CA": np.array([2.0, 3.5, 0.0])},
        "A:13": {"CA": np.array([3.0, 3.5, 0.0])},
        # 3 residues contacting MYR acyl tail far from COA
        "A:50": {"CA": np.array([10.0, 3.5, 0.0])},
        "A:51": {"CA": np.array([11.0, 3.5, 0.0])},
        "B:118": {"CA": np.array([12.0, 3.5, 0.0])},
    }
    holo_hetatms = [
        # COA atoms at x = 0..4
        ("COA", "A", "301", np.array([0.0, 0.0, 0.0])),
        ("COA", "A", "301", np.array([2.0, 0.0, 0.0])),
        ("COA", "A", "301", np.array([4.0, 0.0, 0.0])),
        # MYR covalently bonded to COA at 1.78 A (x = 5.78..12.0)
        ("MYR", "A", "302", np.array([5.78, 0.0, 0.0])),
        ("MYR", "A", "302", np.array([9.0, 0.0, 0.0])),
        ("MYR", "A", "302", np.array([12.0, 0.0, 0.0])),
        # Excluded water near COA
        ("HOH", "A", "401", np.array([1.0, 1.5, 0.0])),
    ]
    insts_merged = bm.extract_holo_ligand_instances(
        holo_res_atoms, holo_hetatms, "COA", cutoff=4.5, merge_covalent=True
    )
    assert len(insts_merged) == 1
    assert set(insts_merged[0]["contacts"]) == {"A:10", "A:11", "A:12", "A:13", "A:50", "A:51", "B:118"}
    assert "MYR:A:302" in insts_merged[0]["merged_components"]

    # Without covalent merge, MYR-only contacts (A:50, A:51, B:118) would be dropped
    insts_unmerged = bm.extract_holo_ligand_instances(
        holo_res_atoms, holo_hetatms, "COA", cutoff=4.5, merge_covalent=False
    )
    assert len(insts_unmerged) == 1
    assert set(insts_unmerged[0]["contacts"]) == {"A:10", "A:11", "A:12", "A:13"}


def test_symmetric_multichain_mapping_and_assembly1_selection(tmp_path: Path) -> None:
    """Multi-chain symmetry mapping recovers all 4/4 homotetramer sites and picks assembly_id == '1'."""

    def _build_tetramer_rows(chains_spec: list[tuple[str, float, float]]) -> str:
        rows: list[str] = []
        aid = 1
        for ch, y0, z0 in chains_spec:
            for seq in range(1, 13):
                x0 = seq * 3.8
                for aname, sym, dx, dy, dz in (
                    ("N", "N", -0.8, 0.4, 0.3),
                    ("CA", "C", 0.0, 0.0, 0.0),
                    ("C", "C", 0.8, -0.4, 0.5),
                ):
                    rows.append(
                        f"ATOM {aid} {sym} {aname} . ALA {ch} {seq} ? {x0 + dx:.2f} {y0 + dy:.2f} {z0 + dz:.2f} 1.0 20.0 {seq} {ch} 1"
                    )
                    aid += 1
        return "\n".join(rows) + "\n"

    apo_cif = tmp_path / "apo_asm1.cif"
    holo_cif = tmp_path / "holo_asm1.cif"
    apo_cif.write_text(
        _SYNTHETIC_ATOM_SITE_HEADER
        + _build_tetramer_rows([("A", 0.0, 0.0), ("B", 4.5, 0.0), ("A-2", 0.0, 40.0), ("B-2", 4.5, 40.0)]),
        encoding="utf-8",
    )
    holo_cif.write_text(
        _SYNTHETIC_ATOM_SITE_HEADER
        + _build_tetramer_rows([("A", 0.0, 0.0), ("B", 4.5, 0.0), ("C", 0.0, 40.0), ("D", 4.5, 40.0)]),
        encoding="utf-8",
    )
    apo_parsed = bm.parse_cif_full(apo_cif, chains=["A", "B", "A-2", "B-2"])
    holo_parsed = bm.parse_cif_full(holo_cif, chains=["A", "B", "C", "D"])
    insts = [
        {
            "comp": "SER",
            "contacts": ["A:8", "A:9", "A:10", "B:11"],
            "contacts_by_chain": {"A": ["A:8", "A:9", "A:10"], "B": ["B:11"]},
        },
        {
            "comp": "SER",
            "contacts": ["B:8", "B:9", "B:10", "A:11"],
            "contacts_by_chain": {"B": ["B:8", "B:9", "B:10"], "A": ["A:11"]},
        },
        {
            "comp": "SER",
            "contacts": ["C:8", "C:9", "C:10", "D:11"],
            "contacts_by_chain": {"C": ["C:8", "C:9", "C:10"], "D": ["D:11"]},
        },
        {
            "comp": "SER",
            "contacts": ["D:8", "D:9", "D:10", "C:11"],
            "contacts_by_chain": {"D": ["D:8", "D:9", "D:10"], "C": ["C:11"]},
        },
    ]
    mapped = bm.map_holo_site_symmetrically(
        apo_cif,
        ["A", "B", "A-2", "B-2"],
        holo_cif,
        ["A", "B", "C", "D"],
        insts,
        apo_parsed["res_atoms"],
        holo_parsed["res_atoms"],
        min_seq_id=0.70,
    )
    assert len(mapped["sites"]) == 4
    assert len(mapped["mapped_residues"]) == 16

    unsorted_meta = {
        "assemblies": [
            {
                "rcsb_assembly_container_identifiers": {"assembly_id": "2"},
                "rcsb_assembly_info": {"polymer_entity_instance_count": 6},
                "rcsb_struct_symmetry": [{"stoichiometry": ["A6"]}],
            },
            {
                "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                "rcsb_struct_symmetry": [{"stoichiometry": ["A2"]}],
            },
        ]
    }
    assert bm._extract_asm1_stoich(unsorted_meta) == ("A2", 2)


def test_locked_non_holdout_manifest_invariants() -> None:
    """Verify locked non-holdout manifests and redacted leakage_audit.json satisfy all structural invariants."""
    bdir = ROOT / "data" / "benchmarks"
    hashes = json.loads((bdir / "manifest_hashes.json").read_text(encoding="utf-8"))
    assert len(hashes) == 5
    for key in (
        "data/benchmarks/tier1_dev.json",
        "data/benchmarks/tier2_holdout.json",
        "data/benchmarks/tier3_challenge.json",
        "data/benchmarks/aux_rigid_negatives.json",
        "data/benchmarks/aux_kinase_allostery.json",
    ):
        assert key in hashes

    # Strictly inspect ONLY non-holdout manifests (NEVER read tier2_holdout.json or tier3_challenge.json)
    m_t1 = bm.load_manifest(bdir / "tier1_dev.json")
    m_rig = bm.load_manifest(bdir / "aux_rigid_negatives.json")
    m_kin = bm.load_manifest(bdir / "aux_kinase_allostery.json")

    assert m_t1.version == DATASET_VERSION
    assert m_t1.n_entries == 27
    assert sum(1 for e in m_t1.entries if e.stratum == "cryptic") == 10
    assert sum(1 for e in m_t1.entries if e.stratum == "preformed") == 17
    t1_by_id = {e.target_id: e for e in m_t1.entries}
    assert "1B4A_1B4B_ARG" not in t1_by_id
    assert "7DE1_7UXZ_GKP" not in t1_by_id
    assert len(t1_by_id["1YGY_3DC2_SER"].allosteric_sites or []) == 4
    assert len(t1_by_id["1YGY_3DC2_SER"].allosteric_residues) == 48
    assert t1_by_id["1YGY_3DC2_SER"].stratum == "cryptic"
    assert len(t1_by_id["1E2X_1H9G_COA"].allosteric_residues) == 54
    assert len(t1_by_id["1NB4_2DXS_JTP"].orthosteric_residues) == 15
    assert t1_by_id["2BTZ_6LIL_EGX"].n_residues_apo == 714
    assert t1_by_id["5IL2_9RS1_A1JI8"].n_residues_apo == 487
    assert len({e.homolog_cluster for e in m_t1.entries}) == 27
    for e in m_t1.entries:
        assert bm.check_entry_site_invariants(e) == []

    assert m_rig.version == DATASET_VERSION
    assert m_rig.n_entries == 11
    rig_by_id = {e.target_id: e for e in m_rig.entries}
    rig_ids = set(rig_by_id)
    assert not (rig_ids & {"RIGID_9FHY_A0A173Y4C9", "RIGID_8BEZ_A7WK53", "RIGID_1QL0_P13717"})
    assert rig_by_id["RIGID_1O8I_P11073"].n_residues_apo == 352
    for rid in ("RIGID_1FTR_Q49610", "RIGID_9HS0_Q89EJ6", "RIGID_4D8G_O84835"):
        sn = rig_by_id[rid].scope_note or ""
        assert "pubs=" in sn
        assert "metals-only" in sn
        assert "ROAD=0" in sn
        assert "resolution-matched" in sn
    ok_sz, _ = bm.check_rigid_panel_size_matching(m_rig.entries)
    ok_res, res_diag = bm.check_rigid_panel_resolution_matching(m_t1.entries, m_rig.entries)
    assert ok_sz is True
    assert ok_res is True
    assert res_diag["mwu_p"] > 0.10
    assert abs(res_diag["auroc_primary_gt_rigid"] - 0.50) <= 0.15

    assert m_kin.version == DATASET_VERSION
    assert m_kin.n_entries == 18
    kin_by_id = {e.target_id: e for e in m_kin.entries}
    assert kin_by_id["KIN_SRC_1FMK_1Y57_MPZ"].n_residues_apo == 438
    assert kin_by_id["KIN_GSK3B_1GNG_4PTG_2WG"].holo_chains == ["A", "B"]
    assert kin_by_id["KIN_IGF1R_1M7N_3LW0_CCX"].holo_chains == ["A", "B", "C", "D"]
    assert len(kin_by_id["KIN_IGF1R_1M7N_3LW0_CCX"].known_secondary_allosteric_residues) == 14
    assert kin_by_id["KIN_MET_3Q6U_3F66_IHX"].holo_chains == ["A", "B"]
    assert kin_by_id["KIN_AMPKa2_2H6D_6B1U_CG7"].holo_chains == ["A", "C"]
    assert len({e.uniprot_id for e in m_kin.entries}) == 18
    assert "P00519" not in {e.uniprot_id for e in m_kin.entries}
    for e in m_kin.entries:
        assert bm.check_entry_site_invariants(e) == []

    audit = json.loads((bdir / "leakage_audit.json").read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["n_violations"] == 0
    assert audit["within_tier_redundancy"]["passed"] is True
    assert audit["within_tier_redundancy"]["n_violations"] == 0
    assert audit["aux_kinase_isolation"]["passed"] is True
    assert audit["aux_kinase_isolation"]["tier3_uniprot_overlap"] == 0
    assert audit["aux_kinase_isolation"]["primary_rigid_seq_tm_violations"] == 0
    assert audit["max_seq_id_pair"]["target_b"] == "REDACTED_TIER2_HOLDOUT"
    assert audit["max_tm_score_pair"]["target_b"] == "REDACTED_TIER2_HOLDOUT"


def test_leakage_audit_provenance_stamper_and_disk_passed() -> None:
    """Leakage audit provenance helper stamps schema_version, dataset_version, and UTC Z timestamp."""
    stamped = bm._stamp_leakage_audit_provenance(
        {"n_pairs_checked": 42, "n_violations": 0, "passed": True},
        generated_utc="2026-12-20T00:00:00Z",
    )
    assert list(stamped.keys())[:3] == ["schema_version", "dataset_version", "generated_utc"]
    assert stamped["schema_version"] == "leakage_audit_v1"
    assert stamped["dataset_version"] == DATASET_VERSION == "1.3"
    assert _ISO8601_UTC_Z_RE.match(stamped["generated_utc"]) is not None
    assert datetime.fromisoformat(stamped["generated_utc"].replace("Z", "+00:00")).tzinfo is not None
    assert stamped["passed"] is True

    audit_path = ROOT / "data" / "benchmarks" / "leakage_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["passed"] is True


def test_parse_cif_full_drops_ca_less_stubs_and_maps_modified_aa(tmp_path: Path) -> None:
    """parse_cif_full drops CA-less stubs and retains MODIFIED_AA_MAP (SEP/PTR) matching evalpipe.hygiene."""
    cif = tmp_path / "syn_ca_mod.cif"
    cif.write_text(
        _SYNTHETIC_ATOM_SITE_HEADER + "ATOM 1 N N . ALA A 1 ? 0.0 0.0 0.0 1.0 20.0 1 A 1\n"
        "ATOM 2 C CA . ALA A 1 ? 1.4 0.0 0.0 1.0 20.0 1 A 1\n"
        "ATOM 3 C C . ALA A 1 ? 2.4 1.0 0.0 1.0 20.0 1 A 1\n"
        "ATOM 4 N N . VAL A 2 ? 3.8 0.0 0.0 1.0 20.0 2 A 1\n"
        "HETATM 5 N N . SEP A 3 ? 6.0 0.0 0.0 1.0 20.0 3 A 1\n"
        "HETATM 6 C CA . SEP A 3 ? 7.4 0.0 0.0 1.0 20.0 3 A 1\n"
        "HETATM 7 P P . SEP A 3 ? 7.4 2.0 0.0 1.0 20.0 3 A 1\n"
        "HETATM 8 N N . PTR A 4 ? 10.0 0.0 0.0 1.0 20.0 4 A 1\n"
        "HETATM 9 C CA . PTR A 4 ? 11.4 0.0 0.0 1.0 20.0 4 A 1\n"
        "HETATM 10 C CZ . PTR A 4 ? 11.4 3.0 0.0 1.0 20.0 4 A 1\n"
        "HETATM 11 C C1 . GOL A 501 ? 25.0 0.0 0.0 1.0 20.0 501 A 1\n",
        encoding="utf-8",
    )
    parsed = bm.parse_cif_full(cif, chains=["A"])
    cleaned = load_and_clean_structure(cif, chains=["A"], fallback_resolution_A=2.0)

    assert len(parsed["res_atoms"]) == len(cleaned.residues) == 3
    assert "A:2" not in parsed["res_atoms"]  # CA-less VAL stub dropped
    assert "A:3" in parsed["res_atoms"]
    assert "A:4" in parsed["res_atoms"]
    assert parsed["res_comp"]["A:3"] == "SER"
    assert parsed["res_comp"]["A:4"] == "TYR"
    het_comps = {c for c, _, _, _ in parsed["hetatms"]}
    assert het_comps == {"GOL"}


def test_wt_apo_mutation_grace_window_docstring_matches_bounds() -> None:
    """check_wt_apo_and_ligand_free_chains docstring matches the (min_obs + 15)..(max_obs - 10) window."""
    doc = bm.check_wt_apo_and_ligand_free_chains.__doc__ or ""
    assert "(min_obs + 15) <= pos <= (max_obs - 10)" in doc
    assert "(min_obs + 5)" not in doc


def test_rel_str_returns_relative_inside_base_and_resolved_outside(tmp_path: Path) -> None:
    """rel_str() returns relative POSIX inside base_dir and falls back to resolved POSIX outside base_dir."""
    inside_repo = bm.REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json"
    assert bm.rel_str(inside_repo) == "data/benchmarks/tier1_dev.json"

    external = tmp_path / "external_out" / "tier1_dev.json"
    assert bm.rel_str(external) == external.resolve().as_posix()

    custom_base = tmp_path / "custom_root"
    child = custom_base / "sub" / "manifest.json"
    sibling = tmp_path / "other_root" / "manifest.json"
    assert bm.rel_str(child, base_dir=custom_base) == "sub/manifest.json"
    assert bm.rel_str(sibling, base_dir=custom_base) == sibling.resolve().as_posix()


def test_lock_plan_emits_verifiable_relative_hashes_and_audit_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """lock_plan() emits relative keys that verify True and stamps provenance on leakage_audit.json."""
    fake_repo = tmp_path / "fake_repo"
    fake_bench = fake_repo / "data" / "benchmarks"
    fake_bench.mkdir(parents=True)
    ext_out = tmp_path / "external_manifests_out"
    in_repo_out = fake_repo / "data" / "benchmarks_locked"

    def _make_manifest(tier: str, target_id: str, uniprot: str, is_neg: bool = False) -> TierManifest:
        entry = _make_entry(
            target_id,
            tier=tier,
            stratum="rigid_negative" if is_neg else "preformed",
            uniprot_id=uniprot,
            holo_pdb=None if is_neg else "1ABD",
            allosteric_ligand_comp=None if is_neg else "DRG",
            orthosteric_residues=[] if is_neg else ["A:10", "A:11"],
            allosteric_residues=[] if is_neg else ["A:50", "A:51"],
            is_control=is_neg,
        )
        return TierManifest(
            tier=tier,  # type: ignore[arg-type]
            version=DATASET_VERSION,
            created_utc="2026-12-19T00:00:00Z",
            n_entries=1,
            entries=[entry],
        )

    m_t1 = _make_manifest("tier1_dev", "SYN_T1", "P10001")
    m_t2 = _make_manifest("tier2_holdout", "SYN_T2", "P10002")
    m_t3 = _make_manifest("tier3_challenge", "SYN_T3", "P10003")
    m_rn = _make_manifest("aux_rigid_negatives", "SYN_RN", "P10004", is_neg=True)
    m_kin = _make_manifest("aux_kinase_allostery", "SYN_KIN", "P10005")

    (fake_bench / "tier3_challenge.json").write_text(m_t3.model_dump_json(indent=2) + "\n", encoding="utf-8")
    plan_path = tmp_path / "syn_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "tier1_dev": m_t1.model_dump(mode="json"),
                "tier2_holdout": m_t2.model_dump(mode="json"),
                "aux_rigid_negatives": m_rn.model_dump(mode="json"),
                "aux_kinase_allostery": m_kin.model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(bm, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(bm, "BENCH_DIR", fake_bench)
    monkeypatch.setattr(bm, "_stage_cif_to_struct_dir", lambda rel, *a, **k: rel)
    monkeypatch.setattr(bm, "fetch_rcsb_entry_metadata", lambda pdbs: {})
    monkeypatch.setattr(bm, "fetch_uniprot_domain_annotations", lambda ups: {})
    monkeypatch.setattr(bm, "_audit_manifest_entry", lambda *a, **k: [])
    monkeypatch.setattr(bm, "check_rigid_panel_size_matching", lambda entries: (True, {}))
    monkeypatch.setattr(
        bm,
        "check_rigid_panel_resolution_matching",
        lambda prim, rig: (
            True,
            {
                "mwu_p": 0.5,
                "auroc_primary_gt_rigid": 0.5,
                "primary_median_res_A": 2.0,
                "rigid_median_res_A": 2.0,
            },
        ),
    )
    monkeypatch.setattr(
        bm,
        "parallel_audit_cross_tier_leakage",
        lambda *a, **k: {
            "n_pairs_checked": 1,
            "n_violations": 0,
            "max_seq_id": 0.1,
            "max_tm_score": 0.2,
            "passed": True,
            "violations": [],
            "per_tier_counts": {},
        },
    )
    monkeypatch.setattr(
        bm,
        "audit_within_tier_redundancy",
        lambda *a, **k: {"passed": True, "n_violations": 0, "per_tier": {}},
    )

    # 1. External --output-dir outside REPO_ROOT -> sibling-relative keys, 5/5 True under verify_manifest_hashes
    bm.lock_plan(plan_path=plan_path, output_dir=ext_out, struct_dir=tmp_path / "structs", max_workers=1)
    ext_hp = ext_out / "manifest_hashes.json"
    ext_hashes = json.loads(ext_hp.read_text(encoding="utf-8"))
    assert set(ext_hashes.keys()) == {
        "tier1_dev.json",
        "tier2_holdout.json",
        "tier3_challenge.json",
        "aux_rigid_negatives.json",
        "aux_kinase_allostery.json",
    }
    assert all(not Path(k).is_absolute() for k in ext_hashes)
    res_default = verify_manifest_hashes(ext_hp)
    res_base = verify_manifest_hashes(ext_hp, base_dir=ext_out)
    assert len(res_default) == 5 and all(res_default.values())
    assert len(res_base) == 5 and all(res_base.values())

    ext_audit = json.loads((ext_out / "leakage_audit.json").read_text(encoding="utf-8"))
    assert ext_audit["schema_version"] == "leakage_audit_v1"
    assert ext_audit["dataset_version"] == DATASET_VERSION
    assert _ISO8601_UTC_Z_RE.match(ext_audit["generated_utc"]) is not None
    assert ext_audit["passed"] is True

    # 2. In-repo --output-dir -> repo-relative keys, 5/5 True under verify_manifest_hashes(..., base_dir=fake_repo)
    bm.lock_plan(plan_path=plan_path, output_dir=in_repo_out, struct_dir=tmp_path / "structs", max_workers=1)
    in_hp = in_repo_out / "manifest_hashes.json"
    in_hashes = json.loads(in_hp.read_text(encoding="utf-8"))
    assert all(k.startswith("data/benchmarks_locked/") for k in in_hashes)
    res_in = verify_manifest_hashes(in_hp, base_dir=fake_repo)
    assert len(res_in) == 5 and all(res_in.values())


def test_build_manifests_audits_and_redacts_before_writing_disk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """build_manifests audits/redacts/asserts BEFORE disk writes; within-tier redacts UNIPROT: clusters."""
    _write_synthetic_ca_pair_cifs(tmp_path, n_residues=19)
    e1 = _make_entry(
        "SECRET_T2_A",
        tier="tier2_holdout",
        uniprot_id="Q9SECRET",
        apo_pdb="1AAA",
        homolog_cluster="UNIPROT:Q9SECRET",
        n_residues_apo=19,
    ).model_copy(
        update={
            "apo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
            "holo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
        }
    )
    e2 = e1.model_copy(
        update={
            "target_id": "SECRET_T2_B",
            "apo_pdb": "1BBB",
            "apo_cif_path": "data/benchmarks/structures/pdb_00001bbb.cif",
        }
    )
    m_t2 = TierManifest(
        tier="tier2_holdout",
        version=DATASET_VERSION,
        created_utc="2026-12-19T00:00:00Z",
        n_entries=2,
        entries=[e1, e2],
    )
    within = bm.audit_within_tier_redundancy(
        {"tier2_holdout": m_t2},
        check_tiers=("tier2_holdout",),
        base_dir=tmp_path,
        max_workers=1,
    )
    cc = within["per_tier"]["tier2_holdout"]["cluster_collisions"]
    assert len(cc) == 1
    assert cc[0]["cluster"] == "REDACTED_TIER2_HOLDOUT"
    assert cc[0]["targets"] == ["REDACTED_TIER2_HOLDOUT", "REDACTED_TIER2_HOLDOUT"]
    assert "Q9SECRET" not in json.dumps(within)

    # build_manifests() redacts audit['violations'] and asserts n_violations==0 BEFORE writing any files
    out_dir = tmp_path / "out_leaky"
    struct_dir = tmp_path / "structs_leaky"
    pool_path = tmp_path / "pool.json"
    pool_path.write_text("[]\n", encoding="utf-8")

    empty_t3 = TierManifest(
        tier="tier3_challenge",
        version=DATASET_VERSION,
        created_utc="2026-12-19T00:00:00Z",
        n_entries=0,
        entries=[],
    )
    captured_audit: dict[str, object] = {}

    def _leaky_audit(*a: object, **k: object) -> dict[str, object]:
        audit_obj: dict[str, object] = {
            "n_pairs_checked": 1,
            "n_violations": 1,
            "max_seq_id": 0.99,
            "max_tm_score": 0.99,
            "max_seq_id_pair": {
                "tier_a": "tier1_dev",
                "target_a": "PUB_T1",
                "tier_b": "tier2_holdout",
                "target_b": "SECRET_T2_LEAK",
            },
            "max_tm_score_pair": {
                "tier_a": "tier2_holdout",
                "target_a": "SECRET_T2_LEAK",
                "tier_b": "tier1_dev",
                "target_b": "PUB_T1",
            },
            "violations": [
                {
                    "tier_a": "tier1_dev",
                    "target_a": "PUB_T1",
                    "tier_b": "tier2_holdout",
                    "target_b": "SECRET_T2_LEAK",
                    "reason": "both",
                }
            ],
            "passed": False,
        }
        captured_audit["obj"] = audit_obj
        return audit_obj

    monkeypatch.setattr(bm, "build_tier3_manifest", lambda **k: (empty_t3, {}))
    monkeypatch.setattr(bm, "fetch_rcsb_entry_metadata", lambda *a, **k: {})
    monkeypatch.setattr(bm, "fetch_uniprot_domain_annotations", lambda *a, **k: {})
    monkeypatch.setattr(bm, "check_rigid_panel_size_matching", lambda *a, **k: (True, {}))
    monkeypatch.setattr(bm, "parallel_audit_cross_tier_leakage", _leaky_audit)

    with pytest.raises(RuntimeError, match="Cross-tier leakage detected: n_violations=1"):
        bm.build_manifests(
            candidate_pool_path=pool_path,
            rigid_negatives_paths=[],
            output_dir=out_dir,
            struct_dir=struct_dir,
            max_workers=1,
            allow_download=False,
            skip_rcsb_myosin_check=True,
            preserve_tier3_verbatim=False,
            inherit_uniprot_caths=False,
            min_pooled_primary=0,
            min_cryptic_per_split=0,
        )

    assert list(out_dir.iterdir()) == []
    audit_after = captured_audit["obj"]
    assert isinstance(audit_after, dict)
    assert "SECRET_T2_LEAK" not in json.dumps(audit_after)
    assert audit_after["violations"][0]["target_b"] == "REDACTED_TIER2_HOLDOUT"


def test_parse_cif_full_handles_unbalanced_quotes_in_unobs_loop(tmp_path: Path) -> None:
    """_pdbx_unobs_or_zero_occ_residues falls back safely on unbalanced quotes like 5'A."""
    cif_q = tmp_path / "apostrophe.cif"
    cif_q.write_text(
        "data_SYN\nloop_\n"
        "_pdbx_unobs_or_zero_occ_residues.PDB_model_num\n"
        "_pdbx_unobs_or_zero_occ_residues.auth_asym_id\n"
        "_pdbx_unobs_or_zero_occ_residues.auth_comp_id\n"
        "_pdbx_unobs_or_zero_occ_residues.auth_seq_id\n"
        "1 A 5'A 10\n",
        encoding="utf-8",
    )
    parsed = bm.parse_cif_full(cif_q)
    assert ("A", 10, "5'A") in parsed["unobs_residues"]


def test_mmcif_row_tokenizer_handles_multiple_internal_apostrophes(tmp_path: Path) -> None:
    """_tokenize_mmcif_row prevents column merging on multiple unquoted internal apostrophes."""
    assert bm._tokenize_mmcif_row("1 1 A 5'A 10 A 5'A 10") == ["1", "1", "A", "5'A", "10", "A", "5'A", "10"]
    assert bm._tokenize_mmcif_row("covale1 covale A LIG1 301 C5' A LIG2 302 O3'") == [
        "covale1",
        "covale",
        "A",
        "LIG1",
        "301",
        "C5'",
        "A",
        "LIG2",
        "302",
        "O3'",
    ]
    assert bm._tokenize_mmcif_row("""1 '5'-monophosphate' "C5'" 'A100G, B200C'""") == [
        "1",
        "5'-monophosphate",
        "C5'",
        "A100G, B200C",
    ]

    cif = tmp_path / "double_apos.cif"
    cif.write_text(
        "data_TEST\n"
        "loop_\n"
        "_pdbx_unobs_or_zero_occ_residues.id\n"
        "_pdbx_unobs_or_zero_occ_residues.PDB_model_num\n"
        "_pdbx_unobs_or_zero_occ_residues.auth_asym_id\n"
        "_pdbx_unobs_or_zero_occ_residues.auth_comp_id\n"
        "_pdbx_unobs_or_zero_occ_residues.auth_seq_id\n"
        "_pdbx_unobs_or_zero_occ_residues.label_asym_id\n"
        "_pdbx_unobs_or_zero_occ_residues.label_comp_id\n"
        "_pdbx_unobs_or_zero_occ_residues.label_seq_id\n"
        "1 1 A 5'A 10 A 5'A 10\n"
        "loop_\n"
        "_struct_conn.id\n"
        "_struct_conn.conn_type_id\n"
        "_struct_conn.ptnr1_auth_asym_id\n"
        "_struct_conn.ptnr1_auth_comp_id\n"
        "_struct_conn.ptnr1_auth_seq_id\n"
        "_struct_conn.ptnr1_label_atom_id\n"
        "_struct_conn.ptnr2_auth_asym_id\n"
        "_struct_conn.ptnr2_auth_comp_id\n"
        "_struct_conn.ptnr2_auth_seq_id\n"
        "_struct_conn.ptnr2_label_atom_id\n"
        "covale1 covale A LIG1 301 C5' A LIG2 302 O3'\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.occupancy\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "HETATM C C5' C5' DA B 1 ? . 1.0 1 1.0 2.0 3.0\n",
        encoding="utf-8",
    )
    parsed = bm.parse_cif_full(cif)
    assert parsed["unobs_residues"] == [("A", 10, "5'A")]
    assert parsed["covale_het_links"] == [(("LIG1", "A", "301"), ("LIG2", "A", "302"))]
    assert len(parsed["nucleic_atoms"]) == 1

    cif_mut = tmp_path / "mut_apos.cif"
    cif_mut.write_text(
        "data_TEST\n"
        "loop_\n"
        "_entity_poly.entity_id\n"
        "_entity_poly.col1\n"
        "_entity_poly.col2\n"
        "_entity_poly.pdbx_mutation\n"
        "1 5'A 3'B A100G\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_mut) == {"1": "A100G"}


def test_holdout_pair_and_stripped_uniprot_cluster_redaction(tmp_path: Path) -> None:
    """_redact_holdout_pair redacts tier3_challenge and within-tier audit strips and redacts UNIPROT: clusters."""
    p_t3 = bm._redact_holdout_pair(
        {"tier_a": "tier1_dev", "target_a": "PUB_T1", "tier_b": "tier3_challenge", "target_b": "SECRET_T3"}
    )
    assert p_t3 is not None
    assert p_t3["target_a"] == "PUB_T1"
    assert p_t3["target_b"] == "REDACTED_TIER3_CHALLENGE"

    p_both = bm._redact_holdout_pair(
        {"tier_a": "tier3_challenge", "target_a": "SECRET_T3", "tier_b": "tier2_holdout", "target_b": "SECRET_T2"}
    )
    assert p_both is not None
    assert p_both["target_a"] == "REDACTED_TIER3_CHALLENGE"
    assert p_both["target_b"] == "REDACTED_TIER2_HOLDOUT"

    _write_synthetic_ca_pair_cifs(tmp_path, n_residues=19)
    e1 = _make_entry(
        "FAKE_T2_1",
        tier="tier2_holdout",
        uniprot_id="P88888",
        apo_pdb="1AAA",
        homolog_cluster=" UNIPROT:P88888 ",
        n_residues_apo=19,
    ).model_copy(
        update={
            "apo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
            "holo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
        }
    )
    e2 = e1.model_copy(
        update={
            "target_id": "FAKE_T2_2",
            "apo_pdb": "1BBB",
            "apo_cif_path": "data/benchmarks/structures/pdb_00001bbb.cif",
        }
    )
    m_t2 = TierManifest(
        tier="tier2_holdout",
        version=DATASET_VERSION,
        created_utc="2026-12-20T00:00:00Z",
        n_entries=2,
        entries=[e1, e2],
    )
    within = bm.audit_within_tier_redundancy(
        {"tier2_holdout": m_t2},
        check_tiers=("tier2_holdout",),
        base_dir=tmp_path,
        max_workers=1,
    )
    cc = within["per_tier"]["tier2_holdout"]["cluster_collisions"]
    assert cc == [
        {
            "cluster": "REDACTED_TIER2_HOLDOUT",
            "count": 2,
            "targets": ["REDACTED_TIER2_HOLDOUT", "REDACTED_TIER2_HOLDOUT"],
        }
    ]
    assert "P88888" not in json.dumps(within)


def test_parse_cif_entity_mutations_handles_kv_wrapped_loops_and_semicolons(tmp_path: Path) -> None:
    """parse_cif_entity_mutations parses _entity.pdbx_mutation across kv, wrapped loops, and ;...; blocks."""
    cif_wrapped = tmp_path / "wrapped_entity.cif"
    cif_wrapped.write_text(
        "data_TEST\n"
        "#\n"
        "loop_\n"
        "_entity.id\n"
        "_entity.type\n"
        "_entity.pdbx_description\n"
        "_entity.pdbx_mutation\n"
        "1 polymer\n"
        "'Engineered mutant kinase'\n"
        "YES\n"
        "2 water water ?\n"
        "#\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_wrapped) == {"1": "YES"}
    ok, reason = bm.check_wt_apo_and_ligand_free_chains(
        apo_meta=None,
        apo_chains=["A"],
        target_uniprot="P12345",
        apo_atoms={"A:10": {"CA": np.array([0.0, 0.0, 0.0])}, "A:50": {"CA": np.array([5.0, 0.0, 0.0])}},
        allo_keys=["A:10"],
        apo_au_cif=cif_wrapped,
    )
    assert ok is False
    assert reason == "G-E2B_UNANNOTATED_APO_MUTATION(YES)"

    cif_kv = tmp_path / "kv_semicolon.cif"
    cif_kv.write_text(
        "data_KV\n_entity.pdbx_mutation\n;E27A,\nK76N\n;\n_entity.id 3\n#\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_kv) == {"3": "E27A, K76N"}

    cif_loop_semi = tmp_path / "loop_semicolon.cif"
    cif_loop_semi.write_text(
        "data_SEMI\n"
        "loop_\n"
        "_entity.id\n"
        "_entity.pdbx_description\n"
        "_entity.pdbx_mutation\n"
        "1\n"
        ";Long protein\n"
        "description with _entity.pdbx_mutation text\n"
        ";\n"
        ";D382N,\n"
        "K29R\n"
        ";\n"
        "2 'Water' ?\n"
        "#\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_loop_semi) == {"1": "D382N, K29R"}

    cif_both = tmp_path / "both_tags.cif"
    cif_both.write_text(
        "data_BOTH\n"
        "_entity_poly.entity_id 1\n"
        "_entity_poly.pdbx_mutation 'A1G'\n"
        "_entity.id 1\n"
        "_entity.pdbx_mutation 'Y23M'\n"
        "#\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_both) == {"1": "Y23M"}


@pytest.mark.requires_structures
def test_parse_cif_entity_mutations_on_real_rcsb_structures() -> None:
    """parse_cif_entity_mutations extracts real RCSB _entity.pdbx_mutation entries."""
    expected = [
        ("pdb_00001opl.cif", "1", "D382N, K29R, E29D"),
        ("pdb_00001na7.cif", "1", "E27A, K76N"),
        ("pdb_00001m14.cif", "1", "E666G, P667S, L668H, T669M, P670A"),
        ("pdb_00001vqq.cif", "1", "Y23M"),
        ("pdb_00002y9q.cif", "2", "YES"),
    ]
    for fname, eid, substr in expected:
        p = ROOT / "data" / "benchmarks" / "structures" / fname
        if not p.exists():
            p = ROOT / "data" / "structures" / fname
        assert p.exists(), f"Missing structure {fname}"
        muts = bm.parse_cif_entity_mutations(p)
        assert eid in muts and substr in muts[eid], f"{fname}: got {muts}"


def test_blind_tier_redacts_all_cluster_labels_and_script_has_no_bare_asserts(tmp_path: Path) -> None:
    """audit_within_tier_redundancy redacts ALL cluster strings on blind tiers; zero bare asserts in script."""
    bm_src = (ROOT / "scripts" / "build_manifests.py").read_text(encoding="utf-8")
    assert_lines = [n.lineno for n in ast.walk(ast.parse(bm_src)) if isinstance(n, ast.Assert)]
    assert assert_lines == [], f"Bare assert statements found in scripts/build_manifests.py: {assert_lines}"

    _write_synthetic_ca_pair_cifs(tmp_path, n_residues=19)
    e_t3_a = _make_entry(
        "SYN_T3_A",
        tier="tier3_challenge",
        uniprot_id="P00519",
        apo_pdb="1AAA",
        homolog_cluster="TIER3:P00519",
        n_residues_apo=19,
    ).model_copy(
        update={
            "apo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
            "holo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
        }
    )
    e_t3_b = e_t3_a.model_copy(
        update={
            "target_id": "SYN_T3_B",
            "apo_pdb": "1BBB",
            "apo_cif_path": "data/benchmarks/structures/pdb_00001bbb.cif",
        }
    )
    e_t2_a = _make_entry(
        "SYN_T2_A",
        tier="tier2_holdout",
        uniprot_id="Q99999",
        apo_pdb="1AAA",
        homolog_cluster="CATH:3.40.50.300",
        n_residues_apo=19,
    ).model_copy(
        update={
            "apo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
            "holo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
        }
    )
    e_t2_b = e_t2_a.model_copy(
        update={
            "target_id": "SYN_T2_B",
            "uniprot_id": "Q88888",
            "apo_pdb": "1BBB",
            "apo_cif_path": "data/benchmarks/structures/pdb_00001bbb.cif",
        }
    )
    m_t3 = TierManifest(
        tier="tier3_challenge",
        version=DATASET_VERSION,
        created_utc="2026-12-20T00:00:00Z",
        n_entries=2,
        entries=[e_t3_a, e_t3_b],
    )
    m_t2 = TierManifest(
        tier="tier2_holdout",
        version=DATASET_VERSION,
        created_utc="2026-12-20T00:00:00Z",
        n_entries=2,
        entries=[e_t2_a, e_t2_b],
    )

    res = bm.audit_within_tier_redundancy(
        {"tier3_challenge": m_t3, "tier2_holdout": m_t2},
        check_tiers=("tier3_challenge", "tier2_holdout"),
        base_dir=tmp_path,
        max_workers=1,
    )
    t3_cc = res["per_tier"]["tier3_challenge"]["cluster_collisions"]
    t2_cc = res["per_tier"]["tier2_holdout"]["cluster_collisions"]
    assert t3_cc == [
        {
            "cluster": "REDACTED_TIER3_CHALLENGE",
            "count": 2,
            "targets": ["REDACTED_TIER3_CHALLENGE", "REDACTED_TIER3_CHALLENGE"],
        }
    ]
    assert t2_cc == [
        {
            "cluster": "REDACTED_TIER2_HOLDOUT",
            "count": 2,
            "targets": ["REDACTED_TIER2_HOLDOUT", "REDACTED_TIER2_HOLDOUT"],
        }
    ]
    dumped = json.dumps(res)
    assert "P00519" not in dumped
    assert "CATH:3.40.50.300" not in dumped


def test_star_mmcif_grammar_handles_inline_comments_keywords_and_case(tmp_path: Path) -> None:
    """STAR/mmCIF tokenizer and parse_cif_entity_mutations handle inline/interior #, keywords, and case."""
    assert bm._tokenize_mmcif_row("1 polymer C12S # engineered variant") == ["1", "polymer", "C12S"]
    assert bm._tokenize_mmcif_row("1 polymer 'mutant #1' C12S # trailing comment") == [
        "1",
        "polymer",
        "mutant #1",
        "C12S",
    ]
    assert bm._tokenize_mmcif_row("  # whole line comment") == []

    cif_inline = tmp_path / "inline_comment.cif"
    cif_inline.write_text(
        "data_TEST\n"
        "loop_\n"
        "# comment between loop_ and header tags\n"
        "\n"
        "_entity.id\n"
        "_entity.type\n"
        "_entity.pdbx_mutation\n"
        "1 polymer C12S # engineered\n"
        "# interior comment line inside loop_\n"
        "2 polymer D45A\n"
        "stop_\n"
        "3 polymer E99K\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_inline) == {"1": "C12S", "2": "D45A"}

    cif_prefix = tmp_path / "kw_prefix.cif"
    cif_prefix.write_text(
        "data_TEST\n"
        "loop_\n"
        "_entity.id\n"
        "_entity.pdbx_description\n"
        "_entity.pdbx_mutation\n"
        "1\n"
        "global_regulator_protein\n"
        "C12S\n"
        "2\n"
        "stop_codon_factor\n"
        "D45A\n"
        "global_\n"
        "3 ignored_after_global E99K\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_prefix) == {"1": "C12S", "2": "D45A"}

    cif_kv_case = tmp_path / "kv_case.cif"
    cif_kv_case.write_text(
        "DATA_TEST\n"
        "_Entity.ID 2 # chain B\n"
        "_ENTITY.PDBX_MUTATION\n"
        "\n"
        "# comment before semicolon value\n"
        ";C12S,\n"
        "D45A\n"
        ";\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_kv_case) == {"2": "C12S, D45A"}

    cif_loop_case = tmp_path / "loop_case.cif"
    cif_loop_case.write_text(
        "DATA_CASE\nLOOP_\n_Entity.id\n_Entity.PDBX_MUTATION\n1 K10A\n",
        encoding="utf-8",
    )
    assert bm.parse_cif_entity_mutations(cif_loop_case) == {"1": "K10A"}


def test_heteromer_label_to_auth_seq_map_keys_per_entity(tmp_path: Path) -> None:
    """_parse_label_to_auth_seq_map keys by entity_id so heteromer entity offsets never collide."""
    cif_het = tmp_path / "heteromer.cif"
    cif_het.write_text(
        "data_HET\n"
        "loop_\n"
        "_pdbx_poly_seq_scheme.asym_id\n"
        "_pdbx_poly_seq_scheme.entity_id\n"
        "_pdbx_poly_seq_scheme.seq_id\n"
        "_pdbx_poly_seq_scheme.pdb_seq_num\n"
        "A 1 1 1\n"
        "A 1 50 50\n"
        "A 1 100 100\n"
        "B 2 1 101\n"
        "B 2 50 150\n"
        "B 2 100 200\n"
        "#\n",
        encoding="utf-8",
    )
    lmap = bm._parse_label_to_auth_seq_map(cif_het)
    assert lmap["1"][50] == 50
    assert lmap["2"][50] == 150

    apo_atoms = {f"B:{i}": {"CA": np.array([float(i), 0.0, 0.0])} for i in range(101, 201)}
    apo_meta = {
        "struct": {"title": "Heteromer complex"},
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {
                    "entity_id": "1",
                    "auth_asym_ids": ["A"],
                    "uniprot_ids": ["P11111"],
                },
                "rcsb_polymer_entity": {"pdbx_description": "Subunit alpha"},
                "entity_poly": {"rcsb_sample_sequence_length": 100},
            },
            {
                "rcsb_polymer_entity_container_identifiers": {
                    "entity_id": "2",
                    "auth_asym_ids": ["B"],
                    "uniprot_ids": ["P22222"],
                },
                "rcsb_polymer_entity": {"pdbx_description": "Subunit beta"},
                "entity_poly": {"rcsb_sample_sequence_length": 100},
                "rcsb_polymer_entity_feature": [
                    {
                        "type": "MUTATION",
                        "feature_positions": [{"beg_seq_id": 50}, {"beg_seq_id": 51}],
                    }
                ],
            },
        ],
    }
    ok, reason = bm.check_wt_apo_and_ligand_free_chains(
        apo_meta=apo_meta,
        apo_atoms=apo_atoms,
        apo_chains=["B"],
        target_uniprot="P22222",
        allo_keys=["B:150"],
        apo_au_cif=cif_het,
        max_internal_mutations=0,
    )
    assert ok is False
    assert "150" in reason

    cif_min = tmp_path / "minimal_no_eid.cif"
    cif_min.write_text(
        "data_MIN\nloop_\n_pdbx_poly_seq_scheme.seq_id\n_pdbx_poly_seq_scheme.pdb_seq_num\n1 11\n2 12\n",
        encoding="utf-8",
    )
    assert bm._parse_label_to_auth_seq_map(cif_min) == {"*": {1: 11, 2: 12}}


@pytest.mark.requires_structures
def test_real_5il2_heteromer_preserves_distinct_entity_offsets() -> None:
    """Real 5IL2 heteromer maps Entity 1 (+368) and Entity 2 (+108) offsets distinctly."""
    p5 = ROOT / "data" / "benchmarks" / "structures" / "pdb_00005il2.cif"
    if not p5.exists():
        p5 = ROOT / "data" / "structures" / "pdb_00005il2.cif"
    assert p5.exists(), "Missing pdb_00005il2.cif"
    lmap = bm._parse_label_to_auth_seq_map(p5)
    assert {"1", "2"}.issubset(lmap.keys())
    offs_1 = {auth - lbl for lbl, auth in lmap["1"].items()}
    offs_2 = {auth - lbl for lbl, auth in lmap["2"].items()}
    assert offs_1 == {368}
    assert offs_2 == {108}


def test_audit_within_tier_redundancy_redacts_by_manifest_tier(tmp_path: Path) -> None:
    """audit_within_tier_redundancy redacts holdout manifests even under non-canonical dict keys."""
    _write_synthetic_ca_pair_cifs(tmp_path, n_residues=19, include_b=False)
    e1 = _make_entry(
        "SECRET_HO_1",
        tier="tier2_holdout",
        uniprot_id="QSECRET1",
        apo_pdb="1AAA",
        homolog_cluster="CATH:9.99.99.99",
        n_residues_apo=19,
    ).model_copy(
        update={
            "apo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
            "holo_cif_path": "data/benchmarks/structures/pdb_00001aaa.cif",
        }
    )
    e2 = e1.model_copy(update={"target_id": "SECRET_HO_2"})
    m_ho = TierManifest(
        tier="tier2_holdout",
        version=DATASET_VERSION,
        created_utc="2026-12-20T00:00:00Z",
        n_entries=2,
        entries=[e1, e2],
    )
    res = bm.audit_within_tier_redundancy(
        {"holdout_alias": m_ho},
        check_tiers=("holdout_alias",),
        base_dir=tmp_path,
        max_workers=1,
    )
    dumped = json.dumps(res)
    for forbidden in ("SECRET_HO_1", "SECRET_HO_2", "QSECRET1", "CATH:9.99.99.99"):
        assert forbidden not in dumped
    per = res["per_tier"]["holdout_alias"]
    assert per["cluster_collisions"][0]["cluster"] == "REDACTED_TIER2_HOLDOUT"
    assert per["uniprot_collisions"][0]["uniprot_id"] == "REDACTED_TIER2_HOLDOUT"
    assert per["seq_tm_violations"][0]["target_a"] == "REDACTED_TIER2_HOLDOUT"
