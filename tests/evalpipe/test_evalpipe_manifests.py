"""Tests for benchmark manifests, SHA-256 locks, biological gates, TM-score leakage audit, and Tier 3 controls."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from evalpipe.hygiene import extract_partner_contacts
from evalpipe.manifests import (
    AA3_TO_1,
    audit_cross_tier_leakage,
    compute_sequence_identity,
    compute_sha256,
    compute_tm_score,
    extract_ca_and_sequence,
    load_manifest,
    verify_manifest_hashes,
)
from evalpipe.models import TierManifest, format_residue_key

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "data" / "benchmarks"
RES_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+:-?\d+[A-Za-z]?$")
ALL_ARCHETYPES = {
    "compact_globular",
    "cryptic_rearranged",
    "large_multidomain",
    "obligate_dimer_ppi",
}

SOLVENT_AND_BUFFERS = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "ACT", "GOL", "EDO", "PEG", "PGE",
    "1PE", "2PE", "P6G", "PG4", "P4G", "MPD", "DMS", "MES", "EPE", "TRS",
    "CIT", "TAR", "SRT", "FMT", "ACY", "BME", "DTT", "DTD", "DTV", "IMD",
    "NO3", "CO3", "SCN", "AZI", "CL", "NA", "K", "MG", "CA", "ZN", "MN",
    "FE", "FE2", "CU", "NI", "CO", "BR", "IOD", "F", "CS", "RB", "SR",
    "BA", "CD", "HG", "PB", "PT", "AU", "NH4", "SUL", "UNX", "UNL", "IPA",
    "EOH", "MOH", "ACE", "NME", "TLA", "MLI", "FLC", "SIN", "SUC", "TRE",
    "BCT", "CAC", "ARS", "HED", "PE4", "PE8", "P33", "7PE", "C8E", "OGA",
    "TAM", "BIS", "HEP", "MOPS", "PG0", "AE3", "BU2", "QXB", "PRO", "NHE",
    "BTB", "B3P", "POP", "ACN", "MTN", "MBR", "EMC", "MLT", "MSE", "SEP", "TPO", "PTR",
    "CSO", "KCX", "LLP", "M3L", "MLY", "OXY", "CO2",
}

CATALYTIC_COFACTORS = {
    "ATP", "ADP", "AMP", "ANP", "ACP", "AGS", "APC", "AT4",
    "GTP", "GDP", "GMP", "GNP", "GCP", "GSP", "G2P",
    "NAD", "NAI", "NAP", "NDP", "NHD", "ADJ", "CNA",
    "FAD", "FMN", "FADH", "RBF",
    "SAM", "SAH", "SFG",
    "PLP", "PMP", "PYR",
    "HEM", "HEC", "HEA", "HEB", "HDD", "DHE", "F43",
    "COA", "ACO", "SCA", "MCO", "HMG", "CAA",
    "UDP", "UTP", "UMP", "U5P", "UPG", "UD1", "UD2",
    "CTP", "CDP", "CMP", "TTP", "TDP", "TMP", "DTP", "DGT",
    "TPP", "THM", "B12", "CNC", "PQQ", "MGD", "MOE", "BTN",
    "THF", "DHF", "FOL", "5M4", "FFO",
    "GSH", "GSS", "ASC", "UBQ", "MQ7", "UQ1", "UQ2",
    "VO4", "ALF", "BEF", "AF3", "MGF",
}

LIPIDS_AND_DETERGENTS = {
    "OLA", "OLC", "CLR", "MYR", "PLM", "STE", "LMT", "BOG", "DDM", "OG",
    "LDAO", "LDA", "C8E", "HTG", "BNG", "DMU", "UMQ", "PEF", "PC1", "PTY",
    "P1O", "POV", "PLX", "D10", "D12", "HEX", "OCT", "DEC", "UND", "DAO",
    "LAU", "PAM", "ACD", "EPA", "DHA", "LIN", "MPG", "16A", "FES", "CHS",
    "CHD", "DXC", "GCA", "TDC", "CH1", "Y01", "EGC", "RWB",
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


def _parse_heavy_and_hetatm(
    cif_path: Path,
    chains: list[str],
) -> tuple[dict[str, list[np.ndarray]], list[tuple[str, np.ndarray]]]:
    """Parse polymer heavy-atom coordinates by residue key and non-water HETATM heavy atoms."""
    chain_set = set(chains)
    res_pts: dict[str, list[np.ndarray]] = {}
    hetatms: list[tuple[str, np.ndarray]] = []
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_atom_site."):
                idx = {c: k for k, c in enumerate(cols)}
                i_grp = idx.get("_atom_site.group_PDB")
                i_sym = idx.get("_atom_site.type_symbol")
                i_cmp = idx.get("_atom_site.auth_comp_id", idx.get("_atom_site.label_comp_id"))
                i_ch = idx.get("_atom_site.auth_asym_id", idx.get("_atom_site.label_asym_id"))
                i_seq = idx.get("_atom_site.auth_seq_id", idx.get("_atom_site.label_seq_id"))
                i_ins = idx.get("_atom_site.pdbx_PDB_ins_code")
                i_alt = idx.get("_atom_site.label_alt_id")
                i_mod = idx.get("_atom_site.pdbx_PDB_model_num")
                i_x = idx.get("_atom_site.Cartn_x")
                i_y = idx.get("_atom_site.Cartn_y")
                i_z = idx.get("_atom_site.Cartn_z")
                ncols = len(cols)
                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln == "loop_" or ln.startswith(("#", "_", "data_")):
                        break
                    i += 1
                    parts = ln.split()
                    if len(parts) < ncols:
                        continue
                    if i_mod is not None and parts[i_mod] not in ("1", ".", "?"):
                        continue
                    if i_alt is not None and parts[i_alt] not in (".", "?", "A"):
                        continue
                    if i_sym is not None and parts[i_sym].upper() in ("H", "D"):
                        continue
                    grp = parts[i_grp] if i_grp is not None else "ATOM"
                    comp = parts[i_cmp].strip('"') if i_cmp is not None else ""
                    ch = parts[i_ch].strip('"') if i_ch is not None else ""
                    try:
                        xyz = np.array(
                            [float(parts[i_x]), float(parts[i_y]), float(parts[i_z])],
                            dtype=np.float64,
                        )
                    except (TypeError, ValueError):
                        continue
                    if grp == "HETATM" and comp != "MSE":
                        if comp not in ("HOH", "DOD", "WAT"):
                            hetatms.append((comp, xyz))
                        continue
                    if comp not in AA3_TO_1 or ch not in chain_set:
                        continue
                    try:
                        seq_int = int(parts[i_seq])
                    except (TypeError, ValueError):
                        continue
                    ins_raw = parts[i_ins] if i_ins is not None else ""
                    key = format_residue_key(ch, seq_int, ins_raw)
                    res_pts.setdefault(key, []).append(xyz)
                break
        i += 1
    return res_pts, hetatms


def test_manifest_hashes_and_pydantic_parsing() -> None:
    hashes_path = BENCH_DIR / "manifest_hashes.json"
    assert hashes_path.exists()
    verdict = verify_manifest_hashes(hashes_path, base_dir=ROOT)
    assert len(verdict) == 4
    assert all(verdict.values()), f"Hash mismatch: {verdict}"

    for name in ("tier1_dev", "tier2_holdout", "tier3_challenge", "aux_rigid_negatives"):
        mp = BENCH_DIR / f"{name}.json"
        m = load_manifest(mp)
        assert isinstance(m, TierManifest)
        assert m.tier == name
        assert m.n_entries == len(m.entries)
        assert len(compute_sha256(mp)) == 64


def test_exact_tier_counts_strata_and_4_archetype_coverage() -> None:
    min_reqs = {
        "tier1_dev": (20, 10, 6),
        "tier2_holdout": (20, 10, 6),
    }
    all_target_ids: set[str] = set()
    all_uniprots: set[str] = set()
    total_primary = 0

    for tname, (min_tot, min_pre, min_cry) in min_reqs.items():
        m = load_manifest(BENCH_DIR / f"{tname}.json")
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

    assert total_primary >= 45, f"Expected >= 45 clean v1.1 primary entries, got {total_primary}"

    aux = load_manifest(BENCH_DIR / "aux_rigid_negatives.json")
    assert aux.n_entries >= 10
    assert all(e.stratum == "rigid_negative" for e in aux.entries)


@pytest.mark.requires_structures
def test_primary_tier_cif_files_exist_locally() -> None:
    """Verify fetched apo/holo mmCIF files exist on disk for all primary benchmark tiers."""
    for tname in ("tier1_dev", "tier2_holdout"):
        m = load_manifest(BENCH_DIR / f"{tname}.json")
        for e in m.entries:
            assert (ROOT / e.apo_cif_path).exists(), f"Missing apo CIF {e.apo_cif_path}"
            assert e.holo_cif_path is not None and (ROOT / e.holo_cif_path).exists(), (
                f"Missing holo CIF {e.holo_cif_path}"
            )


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


@pytest.mark.requires_structures
def test_biological_precommit_gates_zero_bypass() -> None:
    """Permanent regression lock for all 6 Layer 2 biological pre-commit gates (F-01, F-09)."""
    for tname in ("tier1_dev", "tier2_holdout"):
        m = load_manifest(BENCH_DIR / f"{tname}.json")
        for idx, e in enumerate(m.entries):
            label = e.target_id if tname == "tier1_dev" else f"{tname}[{idx}]"
            lig = (e.allosteric_ligand_comp or "").upper()
            # Gate 1: Zero blocklisted ligands without explicit ASD feedback-effector allowlist or endogenous_metabolite tag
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

            # Gate 4: Biological assembly & multidomain consistency
            if e.archetype == "obligate_dimer_ppi":
                assert len(e.apo_chains) >= 2, f"{label}: obligate_dimer_ppi must load >= 2 chains"
                assert "assembly=Monomer" not in e.scope_note, f"{label}: Monomer mislabeled as obligate_dimer_ppi"
            if e.archetype == "large_multidomain":
                assert e.n_residues_apo >= 450, f"{label}: large_multidomain has n_residues_apo={e.n_residues_apo}"

            # Gate 5: Stratum <-> Kabsch pocket RMSD consistency & <= 15.0 A sanity
            assert e.pocket_rmsd_A is not None
            assert e.pocket_rmsd_A <= 15.0, f"{label}: pocket_rmsd_A={e.pocket_rmsd_A} > 15.0 A"
            if e.stratum == "cryptic":
                assert e.pocket_rmsd_A >= 2.0, f"{label}: cryptic entry has RMSD={e.pocket_rmsd_A} < 2.0 A"
            else:
                assert e.pocket_rmsd_A < 2.0, f"{label}: preformed entry has RMSD={e.pocket_rmsd_A} >= 2.0 A"

            # Gate 2 & Gate 3: Direct on-disk 3D distal separation & true-apo cleanliness
            # Bug 4 fix: per-site / per-subunit centroid distance prevents symmetric oligomer collapse.
            res_pts, hetatms = _parse_heavy_and_hetatm(ROOT / e.apo_cif_path, e.apo_chains)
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

            # Gate 3: Zero non-buffer/non-ion HETATM <= 5.0 A of allosteric_residues in apo
            contams = sorted(
                {
                    comp
                    for comp, xyz in hetatms
                    if comp not in SOLVENT_AND_BUFFERS and float(np.min(np.linalg.norm(a_pts - xyz, axis=-1))) <= 5.0
                }
            )
            assert not contams, f"{label}: non-buffer HETATM in apo allosteric pocket: {contams}"


@pytest.mark.requires_structures
def test_tier3_challenge_targets_and_controls() -> None:
    m = load_manifest(BENCH_DIR / "tier3_challenge.json")
    by_id = {e.target_id: e for e in m.entries}

    # 1. KRAS G12C dual full (21 aa) & distal Switch-II core (14 aa)
    kras = by_id["KRAS_G12C_official"]
    assert kras.apo_pdb == "4OBE" and kras.holo_pdb == "6OIM" and kras.allosteric_ligand_comp == "MOV"
    assert len(kras.allosteric_residues) >= 18
    assert kras.allosteric_residues_distal is not None and len(kras.allosteric_residues_distal) == 14
    assert len(kras.orthosteric_residues) >= 15

    # 2. BCR-ABL1 official + empty-pocket apo control + kinase-only scope ablation (F-08)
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
    assert (ROOT / abl_empty.apo_cif_path).exists()
    empty_txt = (ROOT / abl_empty.apo_cif_path).read_text(encoding="utf-8", errors="ignore")
    assert " MYR " not in empty_txt and " AY7 " not in empty_txt

    abl_kd = by_id["BCR_ABL1_control_kinase_only"]
    assert abl_kd.is_control is True
    assert "242-513" in abl_kd.scope_note
    assert 200 <= abl_kd.n_residues_apo <= 280

    # 3. Cardiac beta-Myosin official 5TBY + atomic Tier R1 9I8P -> 9GZ2 XB2 control (D4=A preformed)
    myo = by_id["MYH7_official_5TBY"]
    assert myo.apo_pdb == "5TBY" and myo.holo_pdb == "6C1H"
    assert myo.n_residues_apo == 775

    myo_ctrl = by_id["MYH7_control_atomic_9I8P"]
    assert myo_ctrl.is_control is True
    assert myo_ctrl.stratum == "preformed"
    assert myo_ctrl.pocket_rmsd_A is not None and myo_ctrl.pocket_rmsd_A < 2.0
    assert myo_ctrl.apo_pdb == "9I8P" and myo_ctrl.holo_pdb == "9GZ2"
    assert myo_ctrl.allosteric_ligand_comp == "XB2"
    assert (ROOT / myo_ctrl.apo_cif_path).exists()
    assert myo_ctrl.holo_cif_path is not None and (ROOT / myo_ctrl.holo_cif_path).exists()
    xb2_contacts = extract_partner_contacts(
        ROOT / myo_ctrl.holo_cif_path, ["A"], ligand_comps=["XB2"], cutoff=4.5
    )["residue_keys"]
    assert len(xb2_contacts) >= 10
    assert len(myo_ctrl.allosteric_residues) >= 10

    # 4. Blind c-Myc/Max 1NKP locked pre-strip E-box DNA F-J seed
    myc = by_id["MYC_MAX_blind_1NKP"]
    assert myc.stratum == "blind" and myc.apo_pdb == "1NKP" and myc.apo_chains == ["A", "B"]
    assert myc.n_residues_apo == 171
    assert myc.allosteric_residues == []
    live_dna_seed = extract_partner_contacts(
        ROOT / myc.apo_cif_path, ["A", "B"], partner_chains=["F", "G", "H", "J"], cutoff=4.5
    )["residue_keys"]
    assert myc.orthosteric_residues == live_dna_seed
    assert len(myc.orthosteric_residues) >= 20


def test_zero_cross_tier_leakage_audit_and_rcsb_log() -> None:
    audit_path = BENCH_DIR / "leakage_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["n_violations"] == 0
    assert audit["n_pairs_checked"] >= 800
    assert audit["max_seq_id"] < 0.30
    assert audit["max_tm_score"] < 0.50

    # Live RCSB verification log for Myosin accessions (when recorded)
    if "rcsb_tier3_myosin_verification" in audit:
        rcsb_log = audit["rcsb_tier3_myosin_verification"]
        for pid in ("9I8P", "31GZ", "9GZ2", "4DB1", "5N69", "8QYP"):
            assert pid in rcsb_log
            assert "http_status" in rcsb_log[pid]


@pytest.mark.requires_structures
def test_seq_id_tm_score_and_leakage_detector_unit() -> None:
    # Exact sequence identity unit checks
    assert compute_sequence_identity("ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWY") == 1.0
    assert compute_sequence_identity("AAAAAAAAAA", "CCCCCCCCCC") == 0.0
    assert 0.45 <= compute_sequence_identity("ACDEFGHIKL", "ACDEFZZZZZ") <= 0.55

    # Exact TM-score rotational/translational invariance on real 4OBE C-alpha coordinates
    coords, seq, _ = extract_ca_and_sequence(ROOT / "data/structures/pdb_00004obe.cif", ["B"])
    theta = 0.7
    R = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = coords @ R.T + np.array([15.0, -22.0, 8.5])
    tm_self = compute_tm_score(coords, rotated, seq_a=seq, seq_b=seq)
    assert tm_self > 0.999

    # F-02 regression: exact TM(1S1M, 4OBE) >= 0.58 and TM(2QLL, 4OBE) >= 0.55 + SE(3) invariance
    p_1s1m = BENCH_DIR / "structures" / "pdb_00001s1m.cif"
    assert p_1s1m.exists()
    c_1s1m, s_1s1m, _ = extract_ca_and_sequence(p_1s1m, ["A", "B"])
    tm_1s1m_4obe = compute_tm_score(c_1s1m, coords, seq_a=s_1s1m, seq_b=seq)
    assert tm_1s1m_4obe >= 0.58, f"Expected exact TM(1S1M, 4OBE) >= 0.58, got {tm_1s1m_4obe}"

    p_2qll = BENCH_DIR / "structures" / "pdb_00002qll.cif"
    assert p_2qll.exists()
    c_2qll, s_2qll, _ = extract_ca_and_sequence(p_2qll, ["A"])
    tm_2qll_4obe = compute_tm_score(c_2qll, coords, seq_a=s_2qll, seq_b=seq)
    assert tm_2qll_4obe >= 0.55, f"Expected exact TM(2QLL, 4OBE) >= 0.55, got {tm_2qll_4obe}"
    tm_2qll_rot = compute_tm_score(c_2qll, rotated, seq_a=s_2qll, seq_b=seq)
    assert abs(tm_2qll_4obe - tm_2qll_rot) <= 1e-12, (
        f"SE(3) invariance violated: |{tm_2qll_4obe} - {tm_2qll_rot}| > 1e-12"
    )

    # Verify audit_cross_tier_leakage catches a synthetic cross-tier duplicate
    t3 = load_manifest(BENCH_DIR / "tier3_challenge.json")
    kras_entry = next(e for e in t3.entries if e.target_id == "KRAS_G12C_official")
    fake_m1 = TierManifest(tier="tier1_dev", created_utc="2026-01-01T00:00:00Z", n_entries=1, entries=[kras_entry])
    fake_m2 = TierManifest(tier="tier2_holdout", created_utc="2026-01-01T00:00:00Z", n_entries=1, entries=[kras_entry])
    leaky_audit = audit_cross_tier_leakage({"tier1_dev": fake_m1, "tier2_holdout": fake_m2}, base_dir=ROOT)
    assert leaky_audit["passed"] is False
    assert leaky_audit["n_violations"] == 1
    assert leaky_audit["max_seq_id"] == 1.0
    assert leaky_audit["max_tm_score"] > 0.99


def test_f09_sequence_aligned_rmsd_stratum_consistency() -> None:
    """Permanent F-09 regression: all preformed tier1_dev targets have pocket_rmsd_A < 2.0 A and cryptic >= 2.0 A."""
    t1 = load_manifest(BENCH_DIR / "tier1_dev.json")
    for e in t1.entries:
        if e.pocket_rmsd_A is None:
            continue
        if e.stratum == "preformed":
            assert e.pocket_rmsd_A < 2.0, (
                f"{e.target_id}: preformed target has pocket_rmsd_A={e.pocket_rmsd_A} >= 2.0 A"
            )
        elif e.stratum == "cryptic":
            assert e.pocket_rmsd_A >= 2.0, (
                f"{e.target_id}: cryptic target has pocket_rmsd_A={e.pocket_rmsd_A} < 2.0 A"
            )


def test_l1_new_01_extract_ca_altloc_occupancy_tiebreak(tmp_path: Path) -> None:
    """Permanent L1-NEW-01 regression: extract_ca_and_sequence harmonizes altLoc occupancy tie-breaking with hygiene.py."""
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
    assert np.allclose(coords[0], [9.0, 9.0, 9.0]), f"Expected altLoc B (occ=0.65), got {coords[0]}"
    assert np.allclose(coords[1], [8.0, 8.0, 8.0]), f"Expected altLoc A on equal occ tie, got {coords[1]}"
    assert np.allclose(coords[2], [7.0, 7.0, 7.0]), f"Expected altLoc '.' on equal occ tie, got {coords[2]}"


def test_tm_score_normalization_and_length_ratio_leakage_guard(tmp_path: Path) -> None:
    """Option B TM length-ratio fix: compute_tm_score(normalize='min'|'avg'|'max') and audit_cross_tier_leakage."""
    from evalpipe.manifests import audit_cross_tier_leakage
    from evalpipe.models import BenchmarkEntry

    # Build a 40-aa helix embedded inside a 200-aa structure (len_ratio = 0.20 < 0.50)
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

    # 1) Mismatched length (len_ratio=0.20 < 0.50, tm_avg < 0.50, seq_id=0): must NOT flag violation
    res_mismatch = audit_cross_tier_leakage(
        {
            "tier1_dev": _mk_manifest("tier1_dev", "SMAL_1", c_small, 40),
            "tier2_holdout": _mk_manifest("tier2_holdout", "LARG_1", c_large, 200),
        }
    )
    assert res_mismatch["passed"] is True
    assert res_mismatch["n_violations"] == 0

    # 2) Comparable length (len_ratio=1.0 >= 0.50, tm_min >= 0.50, seq_id=0): MUST flag violation
    res_same = audit_cross_tier_leakage(
        {
            "tier1_dev": _mk_manifest("tier1_dev", "SMAL_1", c_small, 40),
            "tier2_holdout": _mk_manifest("tier2_holdout", "COMP_1", c_comp, 40),
        }
    )
    assert res_same["passed"] is False
    assert res_same["n_violations"] == 1
    assert res_same["violations"][0]["reason"] == "tm_score"

