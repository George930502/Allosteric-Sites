"""Tests for evalpipe.manifests: SHA-256 locks, biological gates, TM-score leakage audit, and alignment."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evalpipe.hygiene import extract_partner_contacts, parse_mmcif_atoms
from evalpipe.manifests import (
    AA3_TO_1,
    align_sequences_nw,
    audit_cross_tier_leakage,
    compute_sequence_identity,
    compute_sha256,
    compute_tm_score,
    extract_ca_and_sequence,
    load_manifest,
    verify_manifest_hashes,
)
from evalpipe.models import BenchmarkEntry, TierManifest, format_residue_key

RES_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+:-?\d+[A-Za-z]?$")

SOLVENT_AND_BUFFERS = {
    "HOH",
    "DOD",
    "WAT",
    "SO4",
    "PO4",
    "ACT",
    "GOL",
    "EDO",
    "PEG",
    "PGE",
    "1PE",
    "2PE",
    "P6G",
    "PG4",
    "P4G",
    "MPD",
    "DMS",
    "MES",
    "EPE",
    "TRS",
    "CIT",
    "TAR",
    "SRT",
    "FMT",
    "ACY",
    "BME",
    "DTT",
    "DTD",
    "DTV",
    "IMD",
    "NO3",
    "CO3",
    "SCN",
    "AZI",
    "CL",
    "NA",
    "K",
    "MG",
    "CA",
    "ZN",
    "MN",
    "FE",
    "FE2",
    "CU",
    "NI",
    "CO",
    "BR",
    "IOD",
    "F",
    "CS",
    "RB",
    "SR",
    "BA",
    "CD",
    "HG",
    "PB",
    "PT",
    "AU",
    "NH4",
    "SUL",
    "UNX",
    "UNL",
    "IPA",
    "EOH",
    "MOH",
    "ACE",
    "NME",
    "TLA",
    "MLI",
    "FLC",
    "SIN",
    "SUC",
    "TRE",
    "BCT",
    "CAC",
    "ARS",
    "HED",
    "PE4",
    "PE8",
    "P33",
    "7PE",
    "C8E",
    "OGA",
    "TAM",
    "BIS",
    "HEP",
    "MOPS",
    "PG0",
    "AE3",
    "BU2",
    "QXB",
    "PRO",
    "NHE",
    "BTB",
    "B3P",
    "POP",
    "ACN",
    "MTN",
    "MBR",
    "EMC",
    "MLT",
    "MSE",
    "SEP",
    "TPO",
    "PTR",
    "CSO",
    "KCX",
    "LLP",
    "M3L",
    "MLY",
    "OXY",
    "CO2",
}

CATALYTIC_COFACTORS = {
    "ATP",
    "ADP",
    "AMP",
    "ANP",
    "ACP",
    "AGS",
    "APC",
    "AT4",
    "GTP",
    "GDP",
    "GMP",
    "GNP",
    "GCP",
    "GSP",
    "G2P",
    "NAD",
    "NAI",
    "NAP",
    "NDP",
    "NHD",
    "ADJ",
    "CNA",
    "FAD",
    "FMN",
    "FADH",
    "RBF",
    "SAM",
    "SAH",
    "SFG",
    "PLP",
    "PMP",
    "PYR",
    "HEM",
    "HEC",
    "HEA",
    "HEB",
    "HDD",
    "DHE",
    "F43",
    "COA",
    "ACO",
    "SCA",
    "MCO",
    "HMG",
    "CAA",
    "UDP",
    "UTP",
    "UMP",
    "U5P",
    "UPG",
    "UD1",
    "UD2",
    "CTP",
    "CDP",
    "CMP",
    "TTP",
    "TDP",
    "TMP",
    "DTP",
    "DGT",
    "TPP",
    "THM",
    "B12",
    "CNC",
    "PQQ",
    "MGD",
    "MOE",
    "BTN",
    "THF",
    "DHF",
    "FOL",
    "5M4",
    "FFO",
    "GSH",
    "GSS",
    "ASC",
    "UBQ",
    "MQ7",
    "UQ1",
    "UQ2",
    "VO4",
    "ALF",
    "BEF",
    "AF3",
    "MGF",
}

LIPIDS_AND_DETERGENTS = {
    "OLA",
    "OLC",
    "CLR",
    "MYR",
    "PLM",
    "STE",
    "LMT",
    "BOG",
    "DDM",
    "OG",
    "LDAO",
    "LDA",
    "C8E",
    "HTG",
    "BNG",
    "DMU",
    "UMQ",
    "PEF",
    "PC1",
    "PTY",
    "P1O",
    "POV",
    "PLX",
    "D10",
    "D12",
    "HEX",
    "OCT",
    "DEC",
    "UND",
    "DAO",
    "LAU",
    "PAM",
    "ACD",
    "EPA",
    "DHA",
    "LIN",
    "MPG",
    "16A",
    "FES",
    "CHS",
    "CHD",
    "DXC",
    "GCA",
    "TDC",
    "CH1",
    "Y01",
    "EGC",
    "RWB",
}

ALLO_HARD_BLOCKLIST = SOLVENT_AND_BUFFERS | CATALYTIC_COFACTORS | LIPIDS_AND_DETERGENTS

ASD_FEEDBACK_ALLOWLIST = {
    ("P9WMN1", "HIS"),
    ("G7JFL4", "HIS"),
    ("P9WNX3", "SER"),
    ("Q5FAK7", "ARG"),
    ("Q01217", "ARG"),
    ("P23368", "FUM"),
    ("O57693", "G1P"),
    ("O00757", "AMP"),
    ("O97193", "AMP"),
}


def _collect_heavy_and_hetatm(
    cif_path: Path,
    chains: list[str],
) -> tuple[dict[str, list[np.ndarray]], list[tuple[str, np.ndarray]]]:
    """Collect polymer heavy-atom coordinates by residue key and non-water HETATM heavy atoms."""
    chain_set = set(chains)
    res_pts: dict[str, list[np.ndarray]] = {}
    hetatms: list[tuple[str, np.ndarray]] = []
    for atom in parse_mmcif_atoms(cif_path):
        grp = atom["group"]
        comp = atom["comp"]
        ch = atom["asym"]
        xyz = np.asarray(atom["xyz"], dtype=np.float64)
        if grp == "HETATM" and comp != "MSE":
            if comp not in ("HOH", "DOD", "WAT"):
                hetatms.append((comp, xyz))
            continue
        if comp not in AA3_TO_1 or ch not in chain_set:
            continue
        key = format_residue_key(ch, int(atom["seq"]), str(atom["ins_code"]))
        res_pts.setdefault(key, []).append(xyz)
    return res_pts, hetatms


def _cluster_res_pts_spatial(
    res_pts: dict[str, list[np.ndarray]],
    keys: list[str],
    *,
    cutoff: float = 8.0,
) -> list[list[str]]:
    """Group spatially contiguous residues (<= cutoff A heavy-atom min distance) into per-site clusters."""
    valid = sorted({k for k in keys if res_pts.get(k)})
    if not valid:
        return []
    pts_list = [np.asarray(res_pts[k], dtype=np.float64) for k in valid]
    centers = [p.mean(axis=0) for p in pts_list]
    adj: list[list[int]] = [[] for _ in valid]
    for i in range(len(valid)):
        pi = pts_list[i]
        ci = centers[i]
        for j in range(i + 1, len(valid)):
            if float(np.linalg.norm(ci - centers[j])) > cutoff + 16.0:
                continue
            dmin = float(np.min(np.linalg.norm(pi[:, None, :] - pts_list[j][None, :, :], axis=-1)))
            if dmin <= cutoff:
                adj[i].append(j)
                adj[j].append(i)
    visited = [False] * len(valid)
    clusters: list[list[str]] = []
    for start in range(len(valid)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[str] = []
        while stack:
            cur = stack.pop()
            comp.append(valid[cur])
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        clusters.append(sorted(comp))
    return clusters


def test_manifest_hashes_and_pydantic_parsing(repo_paths: dict[str, Path]) -> None:
    bench_dir = repo_paths["bench_dir"]
    hashes_path = bench_dir / "manifest_hashes.json"
    assert hashes_path.exists()
    verdict = verify_manifest_hashes(hashes_path, base_dir=repo_paths["root"])
    assert len(verdict) == 5
    assert all(verdict.values()), f"Hash mismatch: {verdict}"

    for rel_path in sorted(verdict.keys()):
        mp = repo_paths["root"] / rel_path
        m = load_manifest(mp)
        assert isinstance(m, TierManifest)
        assert m.tier == mp.stem
        assert m.n_entries == len(m.entries)
        assert len(compute_sha256(mp)) == 64


def test_exact_tier_counts_strata_and_archetype_coverage(repo_paths: dict[str, Path]) -> None:
    bench_dir = repo_paths["bench_dir"]
    min_reqs = {
        "tier1_dev": (20, 10, 6),
        "tier2_holdout": (20, 10, 6),
    }
    all_target_ids: set[str] = set()
    all_uniprots: set[str] = set()
    total_primary = 0

    for tname, (min_tot, min_pre, min_cry) in min_reqs.items():
        m = load_manifest(bench_dir / f"{tname}.json")
        assert m.n_entries >= min_tot, f"{tname}: expected >= {min_tot}, got {m.n_entries}"
        total_primary += m.n_entries
        pre = [e for e in m.entries if e.stratum == "preformed"]
        cry = [e for e in m.entries if e.stratum == "cryptic"]
        assert len(pre) >= min_pre, f"{tname}: expected >= {min_pre} preformed, got {len(pre)}"
        assert len(cry) >= min_cry, f"{tname}: expected >= {min_cry} cryptic, got {len(cry)}"

        archetypes = {e.archetype for e in m.entries}
        assert len(archetypes) >= 3, f"{tname}: expected >= 3 archetypes, got {archetypes}"

        for e in m.entries:
            assert e.target_id not in all_target_ids, f"Duplicate target_id {e.target_id}"
            all_target_ids.add(e.target_id)
            assert e.uniprot_id not in all_uniprots, f"Duplicate UniProt {e.uniprot_id} across tiers"
            all_uniprots.add(e.uniprot_id)

            assert e.holo_cif_path is not None
            assert e.apo_resolution_A is not None and e.apo_resolution_A <= 5.0
            assert e.holo_resolution_A is not None and e.holo_resolution_A <= 5.0
            assert len(e.orthosteric_residues) >= 4
            assert len(e.allosteric_residues) >= 5
            assert set(e.orthosteric_residues).isdisjoint(set(e.allosteric_residues))
            assert all(RES_KEY_RE.match(k) for k in e.orthosteric_residues)
            assert all(RES_KEY_RE.match(k) for k in e.allosteric_residues)

    assert total_primary >= 50, f"Expected >= 50 clean v1.3 primary entries, got {total_primary}"

    aux = load_manifest(bench_dir / "aux_rigid_negatives.json")
    assert aux.n_entries == 11
    assert all(e.stratum == "rigid_negative" for e in aux.entries)

    kinase = load_manifest(bench_dir / "aux_kinase_allostery.json")
    assert kinase.n_entries == 18
    assert all(e.stratum in {"preformed", "cryptic"} for e in kinase.entries)


@pytest.mark.requires_structures
def test_primary_tier_cif_files_exist_locally(repo_paths: dict[str, Path]) -> None:
    """Verify fetched apo/holo mmCIF files exist on disk for all primary benchmark tiers."""
    root = repo_paths["root"]
    bench_dir = repo_paths["bench_dir"]
    for tname in ("tier1_dev", "tier2_holdout"):
        m = load_manifest(bench_dir / f"{tname}.json")
        for e in m.entries:
            assert (root / e.apo_cif_path).exists(), f"Missing apo CIF {e.apo_cif_path}"
            assert e.holo_cif_path is not None and (root / e.holo_cif_path).exists(), (
                f"Missing holo CIF {e.holo_cif_path}"
            )


@pytest.mark.requires_structures
def test_biological_precommit_gates_zero_bypass(repo_paths: dict[str, Path]) -> None:
    """Verify all biological pre-commit gates across primary benchmark tiers."""
    root = repo_paths["root"]
    bench_dir = repo_paths["bench_dir"]
    for tname in ("tier1_dev", "tier2_holdout"):
        m = load_manifest(bench_dir / f"{tname}.json")
        for idx, e in enumerate(m.entries):
            label = e.target_id if tname == "tier1_dev" else f"{tname}[{idx}]"
            lig = (e.allosteric_ligand_comp or "").upper()
            assert (
                lig not in ALLO_HARD_BLOCKLIST
                or (e.uniprot_id, lig) in ASD_FEEDBACK_ALLOWLIST
                or e.modulator_class == "endogenous_metabolite"
            ), f"{label}: blocklisted ligand without ASD allowlist or endogenous_metabolite tag"
            for field_text in (e.scope_note, e.notes):
                if "CryptoBench" in field_text:
                    assert "CryptoBench_Distal" in field_text and "8-Gate verified" in field_text, (
                        f"{label}: raw unverified CryptoBench provenance forbidden in primary tiers"
                    )

            if e.archetype == "obligate_dimer_ppi":
                assert len(e.apo_chains) >= 2, f"{label}: obligate_dimer_ppi must load >= 2 chains"
                assert "assembly=Monomer" not in e.scope_note, f"{label}: Monomer mislabeled as obligate_dimer_ppi"
            if e.archetype == "large_multidomain":
                assert e.n_residues_apo >= 450, f"{label}: large_multidomain has n_residues_apo={e.n_residues_apo}"

            assert e.pocket_rmsd_A is not None
            assert e.pocket_rmsd_A <= 15.0, f"{label}: pocket_rmsd_A={e.pocket_rmsd_A} > 15.0 A"
            if e.stratum == "cryptic":
                assert e.pocket_rmsd_A >= 2.0, f"{label}: cryptic entry has RMSD={e.pocket_rmsd_A} < 2.0 A"
            else:
                assert e.pocket_rmsd_A < 2.0, f"{label}: preformed entry has RMSD={e.pocket_rmsd_A} >= 2.0 A"

            # Direct on-disk 3D distal separation & true-apo cleanliness using per-site centroids
            res_pts, hetatms = _collect_heavy_and_hetatm(root / e.apo_cif_path, e.apo_chains)
            o_pts = np.array([xyz for k in e.orthosteric_residues for xyz in res_pts.get(k, [])], dtype=np.float64)
            a_pts = np.array([xyz for k in e.allosteric_residues for xyz in res_pts.get(k, [])], dtype=np.float64)
            assert len(o_pts) > 0 and len(a_pts) > 0, f"{label}: missing apo coordinates"
            min_heavy = float(np.linalg.norm(o_pts[:, None, :] - a_pts[None, :, :], axis=-1).min())
            o_sites = _cluster_res_pts_spatial(res_pts, list(e.orthosteric_residues), cutoff=8.0)
            a_sites = (
                [list(s) for s in e.allosteric_sites]
                if e.allosteric_sites
                else _cluster_res_pts_spatial(res_pts, list(e.allosteric_residues), cutoff=8.0)
            )
            o_centroids = [
                np.mean([xyz for k in s for xyz in res_pts.get(k, [])], axis=0)
                for s in o_sites
                if any(res_pts.get(k) for k in s)
            ]
            a_centroids = [
                np.mean([xyz for k in s for xyz in res_pts.get(k, [])], axis=0)
                for s in a_sites
                if any(res_pts.get(k) for k in s)
            ]
            if o_centroids and a_centroids:
                centroid_dist = float(
                    min(min(float(np.linalg.norm(ac - oc)) for oc in o_centroids) for ac in a_centroids)
                )
            else:
                centroid_dist = float(np.linalg.norm(o_pts.mean(axis=0) - a_pts.mean(axis=0)))
            assert min_heavy >= 6.0, f"{label}: min_heavy={min_heavy:.3f} < 6.0 A"
            assert centroid_dist >= 10.0, f"{label}: centroid_dist={centroid_dist:.3f} < 10.0 A"

            contams = sorted(
                {
                    comp
                    for comp, xyz in hetatms
                    if comp not in SOLVENT_AND_BUFFERS and float(np.min(np.linalg.norm(a_pts - xyz, axis=-1))) <= 5.0
                }
            )
            assert not contams, f"{label}: non-buffer HETATM in apo allosteric pocket: {contams}"


@pytest.mark.requires_structures
def test_tier3_challenge_targets_and_controls(repo_paths: dict[str, Path]) -> None:
    root = repo_paths["root"]
    bench_dir = repo_paths["bench_dir"]
    m = load_manifest(bench_dir / "tier3_challenge.json")
    by_id = {e.target_id: e for e in m.entries}

    kras = by_id["KRAS_G12C_official"]
    assert kras.apo_pdb == "4OBE" and kras.holo_pdb == "6OIM" and kras.allosteric_ligand_comp == "MOV"
    assert len(kras.allosteric_residues) >= 18
    assert kras.allosteric_residues_distal is not None and len(kras.allosteric_residues_distal) == 14
    assert len(kras.orthosteric_residues) >= 15

    abl = by_id["BCR_ABL1_official"]
    assert abl.apo_pdb == "1OPL" and abl.holo_pdb == "5MO4" and abl.allosteric_ligand_comp == "AY7"
    assert abl.n_residues_apo == 451
    assert "+19" in abl.scope_note
    assert "holo_memory_caveat" in abl.scope_note and "2G1T" in abl.scope_note

    abl_empty = by_id["BCR_ABL1_control_empty_apo"]
    assert abl_empty.is_control is True
    assert abl_empty.uniprot_id == "P00519"
    assert abl_empty.stratum == "cryptic"
    assert abl_empty.pocket_rmsd_A is not None and abl_empty.pocket_rmsd_A >= 2.0
    assert abl_empty.apo_resolution_A is not None and abl_empty.apo_resolution_A <= 3.0
    assert (root / abl_empty.apo_cif_path).exists()
    empty_txt = (root / abl_empty.apo_cif_path).read_text(encoding="utf-8", errors="ignore")
    assert " MYR " not in empty_txt and " AY7 " not in empty_txt

    abl_kd = by_id["BCR_ABL1_control_kinase_only"]
    assert abl_kd.is_control is True
    assert "242-513" in abl_kd.scope_note
    assert 200 <= abl_kd.n_residues_apo <= 280

    myo = by_id["MYH7_official_5TBY"]
    assert myo.apo_pdb == "5TBY" and myo.holo_pdb == "6C1H"
    assert myo.n_residues_apo == 775

    myo_ctrl = by_id["MYH7_control_atomic_9I8P"]
    assert myo_ctrl.is_control is True
    assert myo_ctrl.stratum == "preformed"
    assert myo_ctrl.pocket_rmsd_A is not None and myo_ctrl.pocket_rmsd_A < 2.0
    assert myo_ctrl.apo_pdb == "9I8P" and myo_ctrl.holo_pdb == "9GZ2"
    assert myo_ctrl.allosteric_ligand_comp == "XB2"
    assert (root / myo_ctrl.apo_cif_path).exists()
    assert myo_ctrl.holo_cif_path is not None and (root / myo_ctrl.holo_cif_path).exists()
    xb2_contacts = extract_partner_contacts(root / myo_ctrl.holo_cif_path, ["A"], ligand_comps=["XB2"], cutoff=4.5)[
        "residue_keys"
    ]
    assert len(xb2_contacts) >= 10
    assert len(myo_ctrl.allosteric_residues) >= 10

    myc = by_id["MYC_MAX_blind_1NKP"]
    assert myc.stratum == "blind" and myc.apo_pdb == "1NKP" and myc.apo_chains == ["A", "B"]
    assert myc.n_residues_apo == 171
    assert myc.allosteric_residues == []
    live_dna_seed = extract_partner_contacts(
        root / myc.apo_cif_path, ["A", "B"], partner_chains=["F", "G", "H", "J"], cutoff=4.5
    )["residue_keys"]
    assert myc.orthosteric_residues == live_dna_seed
    assert len(myc.orthosteric_residues) >= 20


def test_zero_cross_tier_leakage_audit_and_rcsb_log(repo_paths: dict[str, Path]) -> None:
    audit_path = repo_paths["bench_dir"] / "leakage_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["n_violations"] == 0
    assert audit["n_pairs_checked"] >= 800
    assert audit["max_seq_id"] < 0.30
    assert audit["max_tm_score"] < 0.50

    if "rcsb_tier3_myosin_verification" in audit:
        rcsb_log = audit["rcsb_tier3_myosin_verification"]
        for pid in ("9I8P", "31GZ", "9GZ2", "4DB1", "5N69", "8QYP"):
            assert pid in rcsb_log
            assert "http_status" in rcsb_log[pid]


@pytest.mark.requires_structures
def test_seq_id_tm_score_and_leakage_detector_unit(repo_paths: dict[str, Path]) -> None:
    root = repo_paths["root"]
    bench_dir = repo_paths["bench_dir"]

    assert compute_sequence_identity("ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWY") == 1.0
    assert compute_sequence_identity("AAAAAAAAAA", "CCCCCCCCCC") == 0.0
    assert 0.45 <= compute_sequence_identity("ACDEFGHIKL", "ACDEFZZZZZ") <= 0.55

    coords, seq, _ = extract_ca_and_sequence(root / "data/structures/pdb_00004obe.cif", ["B"])
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = coords @ rot.T + np.array([15.0, -22.0, 8.5])
    tm_self = compute_tm_score(coords, rotated, seq_a=seq, seq_b=seq)
    assert tm_self > 0.999

    p_1s1m = bench_dir / "structures" / "pdb_00001s1m.cif"
    assert p_1s1m.exists()
    c_1s1m, s_1s1m, _ = extract_ca_and_sequence(p_1s1m, ["A", "B"])
    tm_1s1m_4obe = compute_tm_score(c_1s1m, coords, seq_a=s_1s1m, seq_b=seq)
    assert tm_1s1m_4obe >= 0.58, f"Expected exact TM(1S1M, 4OBE) >= 0.58, got {tm_1s1m_4obe}"

    p_2qll = bench_dir / "structures" / "pdb_00002qll.cif"
    assert p_2qll.exists()
    c_2qll, s_2qll, _ = extract_ca_and_sequence(p_2qll, ["A"])
    tm_2qll_4obe = compute_tm_score(c_2qll, coords, seq_a=s_2qll, seq_b=seq)
    assert tm_2qll_4obe >= 0.55, f"Expected exact TM(2QLL, 4OBE) >= 0.55, got {tm_2qll_4obe}"
    tm_2qll_rot = compute_tm_score(c_2qll, rotated, seq_a=s_2qll, seq_b=seq)
    assert abs(tm_2qll_4obe - tm_2qll_rot) <= 1e-12

    t3 = load_manifest(bench_dir / "tier3_challenge.json")
    kras_entry = next(e for e in t3.entries if e.target_id == "KRAS_G12C_official")
    fake_m1 = TierManifest(tier="tier1_dev", created_utc="2026-01-01T00:00:00Z", n_entries=1, entries=[kras_entry])
    fake_m2 = TierManifest(tier="tier2_holdout", created_utc="2026-01-01T00:00:00Z", n_entries=1, entries=[kras_entry])
    leaky_audit = audit_cross_tier_leakage({"tier1_dev": fake_m1, "tier2_holdout": fake_m2}, base_dir=root)
    assert leaky_audit["passed"] is False
    assert leaky_audit["n_violations"] == 1
    assert leaky_audit["max_seq_id"] == 1.0
    assert leaky_audit["max_tm_score"] > 0.99


@pytest.mark.requires_structures
def test_tm_score_asymmetric_fold_and_1s1m_4obe(repo_paths: dict[str, Path]) -> None:
    """Multi-length fragment seeding recovers embedded folds with <= 1e-12 SE(3) invariance."""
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

    rot2 = Rotation.random(random_state=99).as_matrix()
    tm_se3 = compute_tm_score(big_multidomain @ rot2.T + np.array([-11.0, 7.5, 33.2]), small_fold)
    assert abs(tm_big_small - tm_se3) <= 1e-12

    cif_1s1m = next(
        (
            p
            for p in (
                repo_paths["bench_struct_dir"] / "pdb_00001s1m.cif",
                repo_paths["struct_dir"] / "pdb_00001s1m.cif",
            )
            if p.exists()
        ),
        None,
    )
    cif_4obe = repo_paths["struct_dir"] / "pdb_00004obe.cif"
    if cif_1s1m is not None and cif_4obe.exists():
        c_1s1m, s_1s1m, _ = extract_ca_and_sequence(cif_1s1m, ["A", "B"])
        c_4obe, s_4obe, _ = extract_ca_and_sequence(cif_4obe, ["B"])
        tm_real = compute_tm_score(c_1s1m, c_4obe, seq_a=s_1s1m, seq_b=s_4obe)
        assert tm_real >= 0.58
        tm_real_rot = compute_tm_score(c_1s1m @ rot2.T + shift, c_4obe, seq_a=s_1s1m, seq_b=s_4obe)
        assert abs(tm_real - tm_real_rot) <= 1e-12


def test_align_sequences_nw_gap_transition_symmetry() -> None:
    """Affine-gap Needleman-Wunsch preserves exact Ix <-> Iy gap transition symmetry."""
    pairs_ab, matches_ab = align_sequences_nw(
        "AAAAACCCCC", "DDDDDAAAAA", match_score=2, mismatch_score=-2, gap_open=-1, gap_extend=-1
    )
    pairs_ba, matches_ba = align_sequences_nw(
        "DDDDDAAAAA", "AAAAACCCCC", match_score=2, mismatch_score=-2, gap_open=-1, gap_extend=-1
    )
    assert matches_ab == matches_ba == 5
    assert len(pairs_ab) == len(pairs_ba) == 5

    _, m1 = align_sequences_nw("CC", "GG", match_score=2, mismatch_score=-10, gap_open=-1, gap_extend=-1)
    _, m2 = align_sequences_nw("GG", "CC", match_score=2, mismatch_score=-10, gap_open=-1, gap_extend=-1)
    assert m1 == m2 == 0
    assert compute_sequence_identity("AAAAACCCCC", "DDDDDAAAAA") == compute_sequence_identity(
        "DDDDDAAAAA", "AAAAACCCCC"
    )


def test_sequence_aligned_rmsd_stratum_consistency(repo_paths: dict[str, Path]) -> None:
    """All preformed tier1_dev targets have pocket_rmsd_A < 2.0 A and cryptic >= 2.0 A."""
    t1 = load_manifest(repo_paths["bench_dir"] / "tier1_dev.json")
    for e in t1.entries:
        if e.pocket_rmsd_A is None:
            continue
        if e.stratum == "preformed":
            assert e.pocket_rmsd_A < 2.0, f"{e.target_id}: preformed pocket_rmsd_A={e.pocket_rmsd_A}"
        elif e.stratum == "cryptic":
            assert e.pocket_rmsd_A >= 2.0, f"{e.target_id}: cryptic pocket_rmsd_A={e.pocket_rmsd_A}"


def test_extract_ca_altloc_occupancy_tiebreak(tmp_path: Path) -> None:
    """extract_ca_and_sequence selects highest occupancy altLoc with deterministic tie-breaking."""
    cif_text = (
        "data_TEST\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM CA A ALA A 1 ? 1.0 1.0 1.0 0.35 1\n"
        "ATOM CA B ALA A 1 ? 9.0 9.0 9.0 0.65 1\n"
        "ATOM CA B GLY A 2 ? 2.0 2.0 2.0 0.50 1\n"
        "ATOM CA A GLY A 2 ? 8.0 8.0 8.0 0.50 1\n"
        "ATOM CA A VAL A 3 ? 3.0 3.0 3.0 0.50 1\n"
        "ATOM CA . VAL A 3 ? 7.0 7.0 7.0 0.50 1\n"
        "#\n"
    )
    cif_file = tmp_path / "altloc_test.cif"
    cif_file.write_text(cif_text, encoding="utf-8")

    coords, seq, keys = extract_ca_and_sequence(cif_file, ["A"])
    assert seq == "AGV"
    assert keys == ["A:1", "A:2", "A:3"]
    assert np.allclose(coords[0], [9.0, 9.0, 9.0])
    assert np.allclose(coords[1], [8.0, 8.0, 8.0])
    assert np.allclose(coords[2], [7.0, 7.0, 7.0])


def test_tm_score_normalization_and_length_ratio_leakage_guard(tmp_path: Path) -> None:
    """compute_tm_score(normalize='min'|'avg'|'max') and length-ratio guard in audit_cross_tier_leakage."""
    t_small = np.linspace(0.0, 20.0, 40)
    small_coords = np.stack([2.3 * np.cos(t_small), 2.3 * np.sin(t_small), 1.5 * t_small], axis=1)

    t_ext = np.linspace(20.5, 100.0, 160)
    ext_coords = np.stack(
        [15.0 + 4.0 * np.cos(t_ext), 15.0 + 4.0 * np.sin(t_ext), 1.8 * t_ext],
        axis=1,
    )
    large_coords = np.vstack([small_coords, ext_coords])

    tm_min = compute_tm_score(small_coords, large_coords, normalize="min")
    tm_avg = compute_tm_score(small_coords, large_coords, normalize="avg")
    tm_max = compute_tm_score(small_coords, large_coords, normalize="max")
    assert tm_min >= 0.90
    assert tm_max <= tm_avg <= tm_min
    assert tm_avg < 0.50

    def _write_cif(path: Path, coords: np.ndarray, comp: str) -> None:
        lines = [
            "data_SYN",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.pdbx_PDB_model_num",
        ]
        for idx, (x, y, z) in enumerate(coords, start=1):
            lines.append(f"ATOM CA . {comp} A {idx} ? {x:.3f} {y:.3f} {z:.3f} 1.00 1")
        lines.append("#")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    c_small = tmp_path / "small.cif"
    c_large = tmp_path / "large.cif"
    c_comp = tmp_path / "comp.cif"
    _write_cif(c_small, small_coords, "ALA")
    _write_cif(c_large, large_coords, "GLY")
    _write_cif(c_comp, small_coords + 0.1, "VAL")

    def _mk_manifest(tier: str, tid: str, cif_p: Path, n_res: int) -> TierManifest:
        return TierManifest(
            tier=tier,
            created_utc="2026-12-11T00:00:00Z",
            n_entries=1,
            entries=[
                BenchmarkEntry(
                    target_id=tid,
                    tier=tier,  # type: ignore[arg-type]
                    stratum="preformed",
                    archetype="compact_globular",
                    uniprot_id=f"P{n_res:05d}",
                    apo_pdb=tid[:4].upper(),
                    apo_chains=["A"],
                    apo_cif_path=str(cif_p),
                    apo_resolution_A=2.0,
                    orthosteric_residues=["A:1", "A:2"],
                    allosteric_residues=["A:10", "A:11"],
                    n_residues_apo=n_res,
                )
            ],
        )

    res_mismatch = audit_cross_tier_leakage(
        {
            "tier1_dev": _mk_manifest("tier1_dev", "SMAL_1", c_small, 40),
            "tier2_holdout": _mk_manifest("tier2_holdout", "LARG_1", c_large, 200),
        }
    )
    assert res_mismatch["passed"] is True
    assert res_mismatch["n_violations"] == 0

    res_same = audit_cross_tier_leakage(
        {
            "tier1_dev": _mk_manifest("tier1_dev", "SMAL_1", c_small, 40),
            "tier2_holdout": _mk_manifest("tier2_holdout", "COMP_1", c_comp, 40),
        }
    )
    assert res_same["passed"] is False
    assert res_same["n_violations"] == 1
    assert res_same["violations"][0]["reason"] == "tm_score"


def test_verify_manifest_hashes_supports_flat_and_nested_formats(tmp_path: Path) -> None:
    sample = tmp_path / "data" / "benchmarks" / "tier1_dev.json"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text('{"tier": "tier1_dev"}', encoding="utf-8")
    digest = compute_sha256(sample)

    flat_path = tmp_path / "flat.json"
    flat_path.write_text(json.dumps({"data/benchmarks/tier1_dev.json": digest}), encoding="utf-8")
    assert verify_manifest_hashes(flat_path, base_dir=tmp_path) == {"data/benchmarks/tier1_dev.json": True}

    nested_path = tmp_path / "nested.json"
    nested_payload: dict[str, Any] = {"files": {"data/benchmarks/tier1_dev.json": digest}}
    nested_path.write_text(json.dumps(nested_payload), encoding="utf-8")
    assert verify_manifest_hashes(nested_path, base_dir=tmp_path) == {"data/benchmarks/tier1_dev.json": True}


def test_verify_manifest_hashes_explicit_base_dir_never_falls_back(
    tmp_path: Path,
    repo_paths: dict[str, Path],
) -> None:
    """verify_manifest_hashes(hp, base_dir=empty_dir) must return False for missing files."""
    real_hashes = (repo_paths["bench_dir"] / "manifest_hashes.json").read_text(encoding="utf-8")
    empty_dir = tmp_path / "empty_workspace"
    empty_dir.mkdir()
    hp = empty_dir / "manifest_hashes.json"
    hp.write_text(real_hashes, encoding="utf-8")

    verdict = verify_manifest_hashes(hp, base_dir=empty_dir)
    assert len(verdict) >= 4
    assert all(ok is False for ok in verdict.values())


def test_verify_manifest_hashes_blocks_abs_traversal_and_directory_entries(
    tmp_path: Path,
    repo_paths: dict[str, Path],
) -> None:
    """verify_manifest_hashes rejects absolute paths, '..' escapes, and directories cleanly."""
    import os

    real_t1 = (repo_paths["bench_dir"] / "tier1_dev.json").resolve()
    t1_sha = compute_sha256(real_t1)
    sandbox = (tmp_path / "sandbox").resolve()
    sandbox.mkdir()

    # 1. Absolute path escape -> False
    hf_abs = sandbox / "h_abs.json"
    hf_abs.write_text(json.dumps({"files": {str(real_t1): t1_sha}}), encoding="utf-8")
    assert verify_manifest_hashes(hf_abs, base_dir=sandbox) == {str(real_t1): False}

    # 2. '..' relative traversal escape -> False
    rel_esc = os.path.relpath(real_t1, sandbox)
    hf_rel = sandbox / "h_rel.json"
    hf_rel.write_text(json.dumps({"files": {rel_esc: t1_sha}}), encoding="utf-8")
    assert verify_manifest_hashes(hf_rel, base_dir=sandbox) == {rel_esc: False}

    # 3. Directory entry -> False (never IsADirectoryError)
    (sandbox / "subdir").mkdir()
    hf_dir = sandbox / "h_dir.json"
    hf_dir.write_text(json.dumps({"files": {"subdir": "0" * 64}}), encoding="utf-8")
    assert verify_manifest_hashes(hf_dir, base_dir=sandbox) == {"subdir": False}

    # 4. Symlink pointing outside base_dir -> False
    outside = tmp_path / "outside.json"
    outside.write_text('{"x": 1}', encoding="utf-8")
    out_sha = compute_sha256(outside)
    link = sandbox / "escape_link.json"
    link.symlink_to(outside)
    hf_sym = sandbox / "h_sym.json"
    hf_sym.write_text(json.dumps({"files": {"escape_link.json": out_sha}}), encoding="utf-8")
    assert verify_manifest_hashes(hf_sym, base_dir=sandbox) == {"escape_link.json": False}


def test_verify_manifest_hashes_rejects_embedded_nul_byte_cleanly(tmp_path: Path) -> None:
    """Manifest path key with embedded NUL byte returns False instead of raising ValueError."""
    sandbox = (tmp_path / "nul_box").resolve()
    sandbox.mkdir()
    ok_file = sandbox / "ok.json"
    ok_file.write_text('{"ok": true}\n', encoding="utf-8")
    ok_sha = compute_sha256(ok_file)

    hf = sandbox / "manifest_hashes.json"
    hf.write_text(
        json.dumps({"files": {"ok.json": ok_sha, "ok\x00evil.json": "0" * 64}}),
        encoding="utf-8",
    )
    assert verify_manifest_hashes(hf, base_dir=sandbox) == {
        "ok.json": True,
        "ok\x00evil.json": False,
    }
    assert verify_manifest_hashes(hf) == {
        "ok.json": True,
        "ok\x00evil.json": False,
    }


def test_verify_manifest_hashes_malformed_json_and_tm_score_nonfinite(tmp_path: Path) -> None:
    """verify_manifest_hashes returns {} on JSON list (CLI exit 1) & compute_tm_score raises ValueError on NaN/Inf."""
    from typer.testing import CliRunner

    from evalpipe.cli import app
    from evalpipe.manifests import kabsch_weighted

    for payload in ("[]", '{"files": []}', '"not_a_dict"'):
        bad_hf = tmp_path / "bad_hashes.json"
        bad_hf.write_text(payload, encoding="utf-8")
        assert verify_manifest_hashes(bad_hf, base_dir=tmp_path) == {}
        res = CliRunner().invoke(app, ["verify-manifests", "--hashes-path", str(bad_hf)])
        assert res.exit_code == 1
        assert isinstance(res.exception, SystemExit)

    nan_coords = np.array([[0.0, 0.0, 0.0], [1.0, np.nan, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    ok_coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    inf_coords = ok_coords.copy()
    inf_coords[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        compute_tm_score(nan_coords, ok_coords)
    with pytest.raises(ValueError, match="finite"):
        compute_tm_score(ok_coords, inf_coords)
    with pytest.raises(ValueError, match="finite"):
        kabsch_weighted(nan_coords, ok_coords)


def test_manifests_reject_duplicate_json_keys(tmp_path: Path) -> None:
    """verify_manifest_hashes and load_manifest fail closed on duplicate JSON object keys."""
    t_file = tmp_path / "t.json"
    t_file.write_text("{}", encoding="utf-8")
    good_sha = compute_sha256(t_file)

    hp = tmp_path / "manifest_hashes.json"
    hp.write_text(
        f'{{"files": {{"t.json": "0000bad", "t.json": "{good_sha}"}}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        verify_manifest_hashes(hp, base_dir=tmp_path)

    dup_manifest = tmp_path / "dup_tier.json"
    dup_manifest.write_text(
        '{"tier": "tier1_dev", "tier": "tier1_dev", "created_utc": "2026-01-01T00:00:00Z", "n_entries": 0, "entries": []}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        load_manifest(dup_manifest)


def test_kabsch_and_tm_score_reject_complex_and_bool() -> None:
    """kabsch_weighted and compute_tm_score strictly reject complex and bool inputs."""
    import warnings

    from evalpipe.manifests import kabsch_weighted

    ok = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    cplx = ok.astype(np.complex128) + 1j
    b_arr = np.array([[True, False, False], [False, True, False], [False, False, True], [True, True, False]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="complex"):
            kabsch_weighted(cplx, ok)
        with pytest.raises(ValueError, match="bool"):
            kabsch_weighted(b_arr, ok)
        with pytest.raises(ValueError, match="bool"):
            kabsch_weighted(ok, ok, weights=np.array([True, False, True, False]))
        with pytest.raises(ValueError, match="complex"):
            compute_tm_score(cplx, ok)
        with pytest.raises(ValueError, match="bool"):
            compute_tm_score(b_arr, ok)
    assert not caught


def test_entry_seq_bounds_resolves_explicit_and_declared_ranges() -> None:
    """Public entry_seq_bounds prefers explicit fields and falls back to declarative notes."""
    from evalpipe.manifests import entry_seq_bounds

    base_kw: dict[str, Any] = dict(
        target_id="SEQ_TEST",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00001",
        apo_pdb="1AAA",
        apo_chains=["A"],
        apo_cif_path="data/structures/pdb_00001aaa.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=["A:1"],
        allosteric_residues=["A:10"],
        n_residues_apo=100,
    )
    e_explicit = BenchmarkEntry(**base_kw, min_seq=50, max_seq=250)
    assert entry_seq_bounds(e_explicit) == (50, 250)

    e_note = BenchmarkEntry(**base_kw, scope_note="Kinase domain residues 242-513 only")
    assert entry_seq_bounds(e_note) == (242, 513)

    e_year = BenchmarkEntry(**base_kw, scope_note="Published (1998-2055) reference")
    assert entry_seq_bounds(e_year) == (None, None)

    e_none = BenchmarkEntry(**base_kw)
    assert entry_seq_bounds(e_none) == (None, None)
