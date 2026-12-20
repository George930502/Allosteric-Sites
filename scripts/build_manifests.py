"""Build and SHA-256 lock the v1.3 8-Gate hourglass allostery benchmark manifests.

Implements the reproducible v1.3 curation and locking pipeline producing 5 manifests:
- ``data/benchmarks/tier1_dev.json`` (Development set)
- ``data/benchmarks/tier2_holdout.json`` (Sealed one-shot confirmatory holdout)
- ``data/benchmarks/tier3_challenge.json`` (Challenge targets + dual-reporting controls, retained verbatim)
- ``data/benchmarks/aux_rigid_negatives.json`` (Size- & resolution-matched auxiliary rigid specificity controls)
- ``data/benchmarks/aux_kinase_allostery.json`` (KLIFS/peer-reviewed auxiliary kinase allostery generalizability panel)
- ``data/benchmarks/leakage_audit.json`` (Exhaustive pairwise cross-tier & within-tier leakage audit; holdout IDs redacted)
- ``data/benchmarks/manifest_hashes.json`` (Cryptographic SHA-256 lockfile for all 5 manifests)

8-Gate Hourglass Invariants:
1. Authoritative Provenance & Lipid Guard (G-E1): Rejects solvents, buffers, lipids/detergents
   (``MW > 1,000 Da`` or phospholipid/detergent class), passive carriers (e.g., serum albumin),
   and active-site inversions (zero UniProt ``ACT_SITE`` / M-CSA catalytic residues inside
   ``allosteric_residues``; full ``<= 4.5 A`` orthosteric pockets with ``n_ortho >= 5``).
2. True-Apo Pocket Cleanliness (G-E2): ZERO non-water HETATMs — NEVER skipping
   ``SOLVENT_AND_BUFFERS`` (``GOL``, ``EDO``, ``PEG``, ``MPD``, ``DMS``, ``ACT``, ``SO4``, ``PO4``,
   ``CIT``, ``MES``, ``TRS``, heavy-atom ions, etc.) — AND ZERO stripped nucleic-acid (DNA/RNA)
   heavy atoms within ``<= 4.5 A`` of mapped allosteric residues (plus zero drug-like HETATMs
   within ``<= 5.0 A``).
3. Coordinate, Loop & Side-Chain Completeness (G-E3): Always parses
   ``_pdbx_unobs_or_zero_occ_residues`` from the asymmetric-unit ``.cif`` and projects it onto
   ALL symmetry-mate chains (``A``, ``A-2``, ``A-3``, ...) of ``_asm1.cif`` assemblies; enforces
   ``0`` missing pocket residues, ``0`` internal missing loops (``>= 3`` residues) flanking
   ``<= 5.0 A`` of the allosteric pocket, and ``<= 1`` stubbed side chain.
4. Resolution & Stratum Sanity (G-E4 / G-E6): X-ray ``<= 2.8 A`` or chaperone-free Cryo-EM
   ``<= 3.5 A`` (Tier ``R1`` apo); Kabsch heavy-atom pocket RMSD partitioning ``cryptic``
   (``>= 2.0 A``) vs. ``preformed`` (``< 2.0 A``).
5. Intact Biological Assembly & Full Homo-Oligomer Symmetry (G-E5): Extracts holo contacts from
   intact biological assemblies (``-assembly1.cif`` when oligomeric), maps symmetrically across
   ALL homologous apo chains (``seq_id >= 0.70``), unifies spatially contiguous inter-chain
   pockets (``<= 8.0 A``), rejects exogenous chaperones (Fab/antibody/nanobody/MBP/T4L/BRIL)
   and broken subunit fragments, computes per-subunit centroid separation (``min_heavy >= 6.0 A``,
   ``centroid >= 10.0 A``), and caps assembly size at ``<= 2,200 aa``.
6. UniProt CATH Inheritance & Weighted MIS Deduplication (G-E7): Inherits CATH H-level and Pfam
   superfamilies at the UniProt level across all PDBs of each UniProt (including Tier 3), and
   replaces single-linkage connected-component collapse with exact weighted Maximum Independent
   Set (MIS) deduplication guaranteeing ``0`` pairwise CATH/Pfam/seq_id/TM-score overlaps.
7. Deterministic Stratified 2-Way Split: Balanced 50/50 allocation between ``tier1_dev`` and
   ``tier2_holdout`` stratified by ``(stratum, cryo-EM, modulator_class, oligomer, size)``.
8. Secondary-Site Masking & Size-Matched Rigid Controls (G-E8): Symmetrized LIGYSIS-style
   ``known_secondary_allosteric_residues`` plus zero-cosolvent, non-membrane, BioLiP2-verified
   size-matched monomeric and oligomeric rigid controls.

Safety Guard:
Locked manifests under ``data/benchmarks/`` are protected by default; pass
``--write-locked`` explicitly (or target an alternate ``--output-dir``) to write outputs.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import itertools
import json
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import networkx as nx
import numpy as np
from scipy import stats as scipy_stats

from evalpipe import DATASET_VERSION
from evalpipe.hygiene import (
    MODIFIED_AA_MAP,
    STANDARD_AA,
    extract_partner_contacts,
    parse_mmcif_header,
)
from evalpipe.hygiene import (
    NUCLEIC_ACID_COMPS as HYGIENE_NUCLEIC_ACID_COMPS,
)
from evalpipe.manifests import (
    AA3_TO_1,
    align_sequences_nw,
    compute_sequence_identity,
    compute_sha256,
    compute_tm_score,
    extract_ca_and_sequence,
    kabsch_weighted,
    load_manifest,
)
from evalpipe.models import BenchmarkEntry, TierManifest, format_residue_key

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "data" / "benchmarks"
STRUCT_DIR = BENCH_DIR / "structures"
TIER3_EXISTING_DIR = REPO_ROOT / "data" / "structures"

MANIFEST_VERSION: str = DATASET_VERSION
LEAKAGE_AUDIT_SCHEMA_VERSION: str = "leakage_audit_v1"
MAX_ASSEMBLY_RESIDUES: int = 2200

RIGID_ALLOWED_METALS: frozenset[str] = frozenset(
    {"MG", "MN", "ZN", "FE", "FE2", "CU", "CA", "NA", "K", "CL", "NI", "CO"}
)

CONFORMATIONAL_TOXIN_OR_SERPIN_RE = re.compile(
    r"(?:\baerolysin\b|pore[- ]forming|\bcytolysin\b|\bhemolysin\b|\btoxin\b|"
    r"\bpesticidal\b|\binsecticidal\b|\bcry\d+[a-z]*\b|\btpp\d+[a-z]*\b|"
    r"\bserpin\b|fusion\s+glycoprotein|\bhemagglutinin\b|\bperforin\b|\bmacpf\b)",
    re.IGNORECASE,
)

ORTHO_PDB_NOTE_RE = re.compile(r"\bortho=([0-9][A-Za-z0-9]{3})\(")

TIER3_UNIPROTS: set[str] = {"P01116", "P00519", "P12883", "P01106", "P61244"}

WATER_COMPS: frozenset[str] = frozenset({"HOH", "DOD", "WAT"})

MODIFIED_POLYMER_AA: frozenset[str] = frozenset(
    {"MSE", "SEP", "TPO", "PTR", "CSO", "KCX", "LLP", "M3L", "MLY", "CME", "OCS", "HYP"}
)

NUCLEIC_ACID_COMPS: frozenset[str] = frozenset(HYGIENE_NUCLEIC_ACID_COMPS) | frozenset(
    {"PSU", "5MC", "5MU", "2MG", "7MG", "H2U", "OMC", "OMG", "1MA", "M2G", "BRU", "DOC"}
)

EXPECTED_HEAVY_ATOMS: dict[str, int] = {
    "ALA": 5,
    "ARG": 11,
    "ASN": 8,
    "ASP": 8,
    "CYS": 6,
    "GLN": 9,
    "GLU": 9,
    "GLY": 4,
    "HIS": 10,
    "ILE": 8,
    "LEU": 8,
    "LYS": 9,
    "MET": 8,
    "MSE": 8,
    "PHE": 11,
    "PRO": 7,
    "SER": 6,
    "THR": 7,
    "TRP": 14,
    "TYR": 12,
    "VAL": 7,
}

# Gate 1: Hard Ligand Blocklists (zero-bypass; NEVER skipped in G-E2!)
SOLVENT_AND_BUFFERS: set[str] = {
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
    "TEW",
    "MLA",
    "PDO",
    "PG6",
    "1PG",
    "2PG",
    "P3G",
    "PEU",
    "P15",
    "MRD",
    "FOR",
    "PYR",
    "OXL",
    # G-E1B: Elemental heavy/transition metals, lanthanides, organomercurials & small buffer ions
    "AG",
    "OS",
    "IR",
    "RU",
    "RH",
    "PD",
    "RE",
    "W",
    "MO",
    "V",
    "CR",
    "TI",
    "AL",
    "GA",
    "IN",
    "TL",
    "LI",
    "Y",
    "ZR",
    "NB",
    "HF",
    "TA",
    "BI",
    "SB",
    "SE",
    "TE",
    "LA",
    "CE",
    "PR",
    "ND",
    "SM",
    "EU",
    "GD",
    "TB",
    "DY",
    "HO",
    "ER",
    "TM",
    "YB",
    "LU",
    "U",
    "TH",
    "PMB",
    "PHG",
    "MMC",
    "CMH",
    "MBO",
    "GAI",
}

PREPRINT_JOURNAL_TOKENS: tuple[str, ...] = (
    "to be published",
    "biorxiv",
    "medrxiv",
    "arxiv",
    "chemrxiv",
    "research square",
    "ssrn",
)

PREPRINT_DOI_PREFIXES: tuple[str, ...] = (
    "10.1101/",
    "10.21203/",
    "10.26434/",
    "10.48550/",
    "10.2139/ssrn",
)

LIGAND_PEPTIDE_ENTITY_RE = re.compile(
    r"(?:\bpeptide\b|\bagonist\b|\bantagonist\b|\binhibitor\b|\bsubstrate\b|"
    r"\bhormone\b|\bligand\b|\bglucagon\b|\bghrelin\b|\bsomatostatin\b|"
    r"\bvasopressin\b|\boxytocin\b|\bendorphin\b|\benkephalin\b)",
    re.IGNORECASE,
)

ORTHO_ADDITIVE_BLOCKLIST: set[str] = {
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
    "UNX",
    "UNL",
    "IPA",
    "EOH",
    "MOH",
    "TEW",
    "BCT",
    "CAC",
    "ARS",
    "HED",
    "C8E",
    "NHE",
    "BTB",
}

CATALYTIC_COFACTORS: set[str] = {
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

LIPIDS_AND_DETERGENTS: set[str] = {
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
    "C9V",
    "CDL",
    "POP",
    "POE",
    "PEE",
    "PEK",
    "PEX",
    "LPA",
    "LPC",
    "PGV",
    "PGW",
    "PI1",
    "DGD",
    "MGD",
    "SQD",
    "GDN",
    "LMG",
    "NGP",
    "SOG",
    "N8E",
    "C10",
    "C12",
    "C14",
    "C15",
    "C16",
    "C18",
    "3PE",
    "9PE",
    "P5S",
    "P6L",
    "LHG",
    "PCW",
    "PLC",
    "P4G",
    "EPH",
    "6PL",
    "PIO",
    "9Y0",
}

GLYCAN_SUGAR_COMPS: frozenset[str] = frozenset({"NAG", "NDG", "BMA", "MAN", "FUC", "FUL", "GAL", "SIA", "NGA", "GLY"})

LIPID_NAME_RE = re.compile(
    r"(?:cardiolipin|phosphatidyl|phospholipid|phosphocholine|phosphoethanolamine|"
    r"phosphoglycerol|glycero-3-phospho|oleoyl|palmitoyl|stearoyl|lysophospho|"
    r"sphingo|ceramide|maltoside|glucoside|polysorbate|triton|chaps|digitonin|"
    r"glyco-diosgenin|dodecyl|octyl|decyl\s+beta|lauryl|topfluor|bodipy|"
    r"diacylglycerol|triacylglycerol|cholesteryl|ergosterol|detergent|surfactant|"
    r"(?:tetra|penta|hexa|hepta|octa|nona|deca)oxa|polyethylene)",
    re.IGNORECASE,
)

APO_TITLE_MUTANT_RE = re.compile(r"\bmutant\b", re.IGNORECASE)
APO_TITLE_INHIBITOR_RE = re.compile(r"\binhibitor\b|\binhibited\b", re.IGNORECASE)

NON_ALLOSTERIC_CARRIER_UNIPROTS: frozenset[str] = frozenset(
    {
        "P02768",  # Human Serum Albumin (ALB)
        "P02769",  # Bovine Serum Albumin
        "P07724",  # Mouse Serum Albumin
        "P02770",  # Rat Serum Albumin
        "P02763",  # Alpha-1-acid glycoprotein 1
        "P02787",  # Serotransferrin
        "P02766",  # Transthyretin (TTR passive hormone carrier)
    }
)

ENDOGENOUS_METABOLITE_COMPS: frozenset[str] = frozenset(
    {
        "ATP",
        "ADP",
        "AMP",
        "ANP",
        "ACP",
        "AGS",
        "GTP",
        "GDP",
        "GMP",
        "GNP",
        "GCP",
        "CTP",
        "CDP",
        "CMP",
        "UTP",
        "UDP",
        "UMP",
        "TTP",
        "TDP",
        "TMP",
        "DATP",
        "DADP",
        "DAMP",
        "DGTP",
        "DGDP",
        "DCTP",
        "DTTP",
        "DTP",
        "DGT",
        "SAM",
        "SAH",
        "NAD",
        "NAI",
        "NAP",
        "NDP",
        "FAD",
        "FMN",
        "COA",
        "ACO",
        "PLP",
        "PMP",
        "TPP",
        "THF",
        "DHF",
        "FOL",
        "GSH",
        "GSS",
        "HEM",
        "ARG",
        "LYS",
        "PHE",
        "TRP",
        "TYR",
        "SER",
        "THR",
        "HIS",
        "GLU",
        "ASP",
        "GLN",
        "ASN",
        "LEU",
        "ILE",
        "VAL",
        "MET",
        "CYS",
        "GLY",
        "ALA",
        "PRO",
        "FBP",
        "F6P",
        "G6P",
        "G1P",
        "PEP",
        "PYR",
        "2OP",
        "LAC",
        "PGA",
        "BPG",
        "2PG",
        "3PG",
        "GLC",
        "GAL",
        "FRU",
        "SUC",
        "CIT",
        "OAA",
        "MAL",
        "AKG",
        "FUM",
        "ISC",
        "ICT",
        "AGP",
        "T3",
        "T4",
        "EST",
        "TES",
        "DHT",
        "STR",
        "HC4",
        "IMP",
        "XMP",
        "PRP",
        "PRPP",
        "ADE",
        "GUA",
        "CYT",
        "URA",
        "XAN",
        "HYP",
        "ORN",
        "CIR",
        "GABA",
        "ABU",
        "DOP",
        "ADR",
        "5HT",
        "ACH",
        "CHOL",
        "IP6",
        "IHP",
        "INS",
        "IP3",
        "IP4",
        "C2E",
        "C2G",
        "CG2",
        "CDA",
        "CDG",
        "C1F",
        "CMPF",
        "B12",
        "BTN",
        "RBF",
        "ASC",
        "PQQ",
        "UPG",
        "UD1",
        "G3P",
        "DHAP",
        "R5P",
        "RU5",
        "X5P",
        "S7P",
        "E4P",
        "6PG",
        "KDG",
        "NGA",
        "NAG",
        "SIA",
        "NAN",
        "MNA",
        "GLP",
        "DGL",
        "MAN",
        "FUC",
        "XYL",
        "P1T",
        "1PE",
        "M1P",
        "M6P",
        "F26",
        "F16",
        "23G",
        "DPG",
        "DG2",
        "DGP",
        "G2P",
        "PG2",
        "G16",
        "U5P",
        "C5P",
        "A5P",
        "G5P",
        "NLG",
        "16G",
    }
)

# Documented R2 holo exceptions where atomic ligand contacts are independently corroborated
CORROBORATED_R2_HOLO_ALLOWLIST: dict[str, str] = {
    "9SHM_4PCU_SAM": "4PCU (3.578 A R2) atomic SAM contacts independently corroborated by 1.71 A reg-domain SAM holo 4UUU; apo 9SHM is 2.00 A Cryo-EM R1.",
}


def rel_str(path: Path, base_dir: Path = REPO_ROOT) -> str:
    """Return POSIX path relative to ``base_dir``, or resolved POSIX path when outside ``base_dir``."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def download_cif(
    pdb_id: str,
    dest_dir: Path = STRUCT_DIR,
    *,
    is_asm1: bool = False,
    timeout_sec: float = 30.0,
) -> Path | None:
    """Download an mmCIF (or biological assembly 1 mmCIF) from RCSB into ``dest_dir``."""
    pid = pdb_id.upper()
    fname = f"pdb_0000{pid.lower()}_asm1.cif" if is_asm1 else f"pdb_0000{pid.lower()}.cif"
    dest = dest_dir / fname
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://files.rcsb.org/download/{pid}-assembly1.cif.gz"
        if is_asm1
        else f"https://files.rcsb.org/download/{pid}.cif.gz"
    )
    try:
        with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
            r = client.get(url)
            if r.status_code != 200:
                return None
            dest.write_bytes(gzip.decompress(r.content))
        return dest
    except (httpx.HTTPError, OSError, gzip.BadGzipFile):
        return None


def download_many_cifs(
    pdb_ids: list[str],
    dest_dir: Path = STRUCT_DIR,
    *,
    is_asm1: bool = False,
    max_workers: int = 12,
) -> dict[str, Path]:
    """Download multiple mmCIF files concurrently."""
    unique_ids = sorted({p.upper() for p in pdb_ids})
    results: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(download_cif, pid, dest_dir, is_asm1=is_asm1): pid for pid in unique_ids}
        for fut in as_completed(futs):
            pid = futs[fut]
            path = fut.result()
            if path is not None:
                results[pid] = path
    return results


def ensure_cif_in_structures(
    pdb_id: str,
    *,
    is_asm1: bool = False,
    struct_dir: Path = STRUCT_DIR,
    search_dirs: tuple[Path, ...] = (),
    allow_download: bool = True,
) -> Path:
    """Locate an mmCIF in ``struct_dir`` or ``search_dirs`` (copying it in), or fetch from RCSB."""
    pid = pdb_id.lower()
    fname = f"pdb_0000{pid}_asm1.cif" if is_asm1 else f"pdb_0000{pid}.cif"
    dest = struct_dir / fname
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    struct_dir.mkdir(parents=True, exist_ok=True)
    for src_dir in search_dirs:
        src = src_dir / fname
        if src.exists() and src.stat().st_size > 1000:
            shutil.copy2(src, dest)
            return dest
    if allow_download:
        fetched = download_cif(pdb_id, dest_dir=struct_dir, is_asm1=is_asm1)
        if fetched is not None:
            return fetched
    raise FileNotFoundError(f"Could not locate or download mmCIF {fname}")


def fetch_rcsb_entry_metadata(pdb_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Query live RCSB GraphQL for assembly, method, resolution, citations, mutations, alignments, and ligands."""
    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        struct { title }
        exptl { method }
        rcsb_entry_info { resolution_combined }
        rcsb_primary_citation { rcsb_authors pdbx_database_id_PubMed pdbx_database_id_DOI year journal_abbrev }
        assemblies {
          rcsb_assembly_container_identifiers { assembly_id }
          rcsb_assembly_info { polymer_entity_instance_count polymer_monomer_count }
          rcsb_struct_symmetry { oligomeric_state stoichiometry }
        }
        polymer_entities {
          rcsb_polymer_entity { pdbx_description }
          rcsb_polymer_entity_container_identifiers { entity_id uniprot_ids auth_asym_ids }
          entity_poly { rcsb_sample_sequence_length rcsb_mutation_count type pdbx_seq_one_letter_code_can }
          rcsb_polymer_entity_align {
            reference_database_name
            reference_database_accession
            aligned_regions { entity_beg_seq_id ref_beg_seq_id length }
          }
          rcsb_polymer_entity_feature {
            type
            name
            feature_positions { beg_seq_id end_seq_id }
          }
        }
        nonpolymer_entities {
          nonpolymer_comp {
            chem_comp { id name formula_weight type }
            rcsb_chem_comp_info { atom_count_heavy }
          }
        }
      }
    }
    """
    out: dict[str, dict[str, Any]] = {}
    unique_ids = sorted({p.upper() for p in pdb_ids if p})

    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        for start in range(0, len(unique_ids), 80):
            batch = unique_ids[start : start + 80]
            for attempt in range(3):
                try:
                    resp = client.post(
                        "https://data.rcsb.org/graphql",
                        json={"query": gql, "variables": {"ids": batch}},
                    )
                    if resp.status_code != 200:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    for entry in (resp.json().get("data") or {}).get("entries") or []:
                        if entry and entry.get("rcsb_id"):
                            out[entry["rcsb_id"].upper()] = entry
                    break
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
    return out


def fetch_uniprot_inherited_superfamilies(
    uniprot_ids: list[str],
    *,
    max_workers: int = 8,
    max_pdbs_per_uniprot: int = 10,
    apo_pdb_by_uniprot: dict[str, str] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Inherit domain-consistent CATH H-level and Pfam superfamilies across PDBs of each UniProt.

    When ``apo_pdb_by_uniprot`` is provided (or when a UniProt is a multi-domain polyprotein > 2,500 aa),
    restricts inheritance to PDBs whose UniProt residue span overlaps the target apo domain (>= 50%) so
    newly deposited PDBs inherit CATH without cross-domain viral polyprotein artifacts (e.g., SARS2 Mpro).
    """
    unique_u = sorted({u.strip() for u in uniprot_ids if u and u.strip()})
    results: dict[str, dict[str, list[str]]] = {}

    def _fetch_one(u: str) -> tuple[str, dict[str, list[str]]]:
        caths: set[str] = set()
        pfams: set[str] = set()
        apo_hint = (apo_pdb_by_uniprot or {}).get(u, "").lower()
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                r = client.get(f"https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{u}")
                recs: list[dict[str, Any]] = []
                if r.status_code == 200:
                    recs = r.json().get(u) or []
                # Determine target UniProt span if apo_hint is present in best_structures
                target_span: tuple[int, int] | None = None
                if apo_hint and recs:
                    for x in recs:
                        if str(x.get("pdb_id", "")).lower() == apo_hint:
                            us, ue = x.get("unp_start"), x.get("unp_end")
                            if us is not None and ue is not None and int(ue) > int(us):
                                target_span = (int(us), int(ue))
                                break

                pdbs_with_chains: list[tuple[str, set[str]]] = []
                seen_p: dict[str, set[str]] = {}
                for x in recs:
                    pid = str(x.get("pdb_id") or "").lower()
                    ch_id = str(x.get("chain_id") or "").strip()
                    if not pid:
                        continue
                    if target_span is not None:
                        us, ue = x.get("unp_start"), x.get("unp_end")
                        if us is not None and ue is not None:
                            ov = min(target_span[1], int(ue)) - max(target_span[0], int(us)) + 1
                            if ov < 0.50 * (target_span[1] - target_span[0] + 1):
                                continue
                    if pid not in seen_p:
                        if len(seen_p) >= max_pdbs_per_uniprot:
                            continue
                        seen_p[pid] = set()
                    if ch_id:
                        seen_p[pid].add(ch_id)
                for pid, chset in seen_p.items():
                    pdbs_with_chains.append((pid, chset))
                if apo_hint and apo_hint not in seen_p:
                    pdbs_with_chains.insert(0, (apo_hint, set()))

                for pid, target_chains in pdbs_with_chains:
                    try:
                        cr = client.get(f"https://www.ebi.ac.uk/pdbe/api/mappings/cath/{pid}")
                        if cr.status_code == 200:
                            c_map = (cr.json().get(pid, {}) or {}).get("CATH") or {}
                            for cid, cval in c_map.items():
                                maps = (cval or {}).get("mappings") or []
                                if not target_chains or any(
                                    str(m.get("chain_id") or "") in target_chains for m in maps
                                ):
                                    caths.add(str(cid))
                    except Exception:
                        pass
                    try:
                        pr = client.get(f"https://www.ebi.ac.uk/pdbe/api/mappings/pfam/{pid}")
                        if pr.status_code == 200:
                            p_map = (pr.json().get(pid, {}) or {}).get("Pfam") or {}
                            for pf, pval in p_map.items():
                                maps = (pval or {}).get("mappings") or []
                                if not target_chains or any(
                                    str(m.get("chain_id") or "") in target_chains for m in maps
                                ):
                                    pfams.add(str(pf))
                    except Exception:
                        pass
                    if caths and pfams:
                        break

                # Supplement Pfam from UniProt REST ONLY for non-polyprotein entries (or when PDBe Pfam is empty)
                if not pfams:
                    try:
                        ur = client.get(f"https://rest.uniprot.org/uniprotkb/{u}.json")
                        if ur.status_code == 200:
                            ud = ur.json()
                            seq_len = int((ud.get("sequence") or {}).get("length") or 0)
                            if seq_len <= 2500 or target_span is None:
                                for xref in ud.get("uniProtKBCrossReferences") or []:
                                    if xref.get("database") == "Pfam" and xref.get("id"):
                                        pfams.add(str(xref["id"]))
                    except Exception:
                        pass
        except Exception:
            pass
        return u, {"caths": sorted(caths), "pfams": sorted(pfams)}

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for u, data in ex.map(_fetch_one, unique_u):
            results[u] = data
    return results


def _is_star_structural_token(tok: str, is_quoted: bool) -> bool:
    """Return True if an unquoted STAR/mmCIF token terminates a data loop or KV value."""
    if is_quoted:
        return False
    low = tok.lower()
    return low in ("loop_", "stop_", "global_") or low.startswith(("_", "data_", "save_"))


def _tokenize_mmcif_row_tagged(line: str) -> list[tuple[str, bool]]:
    """Tokenize one STAR/mmCIF data row into ``(token, was_quoted)`` pairs.

    Under STAR/mmCIF syntax, single (``'``) and double (``"``) quotes open a quoted
    string only at a token boundary (start of line or immediately after whitespace)
    and close it only when followed by whitespace or end-of-line. An unquoted ``#``
    at a token boundary starts a STAR comment extending to end-of-line. Mid-identifier
    apostrophes such as ``C5'``, ``O3'``, or ``5'A`` therefore remain intact even
    when multiple appear on the same row.
    """
    if "'" not in line and '"' not in line and "#" not in line:
        return [(tok, False) for tok in line.split()]
    tokens: list[tuple[str, bool]] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch == "#":
            break
        if ch in ("'", '"'):
            j = i + 1
            closed = -1
            while j < n:
                if line[j] == ch and (j + 1 == n or line[j + 1].isspace()):
                    closed = j
                    break
                j += 1
            if closed != -1:
                tokens.append((line[i + 1 : closed], True))
                i = closed + 1
                continue
        start = i
        while i < n and not line[i].isspace():
            i += 1
        tokens.append((line[start:i], False))
    return tokens


def _tokenize_mmcif_row(line: str) -> list[str]:
    """Tokenize one STAR/mmCIF data row without treating mid-token quotes as delimiters.

    Under STAR/mmCIF syntax, single (``'``) and double (``"``) quotes open a quoted
    string only at a token boundary (start of line or immediately after whitespace)
    and close it only when followed by whitespace or end-of-line, and an unquoted
    ``#`` at a token boundary starts a comment to end-of-line.
    """
    if "'" not in line and '"' not in line and "#" not in line:
        return line.split()
    return [tok for tok, _ in _tokenize_mmcif_row_tagged(line)]


def parse_cif_full(
    cif_path: Path,
    chains: list[str] | None = None,
) -> dict[str, Any]:
    """Parse polymer heavy atoms (altLoc-resolved), ALL non-water HETATMs, nucleic acids, and unobs loops.

    Key parsing invariants:
    - Retains ALL non-water HETATMs (never skipping buffers/cosolvents/ions) with chain + seq_id.
    - Retains ALL nucleic-acid heavy atoms across ALL chains in the raw file (before stripping)
      to detect macromolecular holo-memory (e.g., stripped DNA/RNA duplexes).
    - Parses ``_pdbx_unobs_or_zero_occ_residues`` for G-E3 missing-loop verification.
    """
    chain_set = set(chains) if chains else None
    # Track best conformer per (res_key, atom_name) using (-occ, alt_prio, alt)
    res_atoms_ranked: dict[str, dict[str, tuple[tuple[float, int, str], np.ndarray]]] = {}
    res_comp: dict[str, str] = {}
    all_protein_chains: set[str] = set()
    hetatms: list[tuple[str, str, str, np.ndarray]] = []  # (comp, chain, seq_s, xyz)
    nucleic_atoms: list[tuple[str, str, np.ndarray]] = []  # (comp, chain, xyz)
    unobs_residues: list[tuple[str, int, str]] = []  # (chain, seq_int, comp)
    covale_het_links: list[tuple[tuple[str, str, str], tuple[str, str, str]]] = []

    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1

            if cols and cols[0].startswith("_struct_conn."):
                idx = {c: k for k, c in enumerate(cols)}
                i_type = idx.get("_struct_conn.conn_type_id")
                i_c1 = idx.get("_struct_conn.ptnr1_auth_comp_id", idx.get("_struct_conn.ptnr1_label_comp_id"))
                i_ch1 = idx.get("_struct_conn.ptnr1_auth_asym_id", idx.get("_struct_conn.ptnr1_label_asym_id"))
                i_s1 = idx.get("_struct_conn.ptnr1_auth_seq_id", idx.get("_struct_conn.ptnr1_label_seq_id"))
                i_c2 = idx.get("_struct_conn.ptnr2_auth_comp_id", idx.get("_struct_conn.ptnr2_label_comp_id"))
                i_ch2 = idx.get("_struct_conn.ptnr2_auth_asym_id", idx.get("_struct_conn.ptnr2_label_asym_id"))
                i_s2 = idx.get("_struct_conn.ptnr2_auth_seq_id", idx.get("_struct_conn.ptnr2_label_seq_id"))
                ncols = len(cols)
                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln == "loop_" or ln.startswith(("#", "_", "data_")):
                        break
                    i += 1
                    if None in (i_type, i_c1, i_ch1, i_s1, i_c2, i_ch2, i_s2):
                        continue
                    parts = _tokenize_mmcif_row(ln)
                    if len(parts) < ncols:
                        continue
                    if parts[i_type].lower() != "covale":
                        continue
                    k1 = (
                        parts[i_c1].upper(),
                        parts[i_ch1],
                        parts[i_s1],
                    )
                    k2 = (
                        parts[i_c2].upper(),
                        parts[i_ch2],
                        parts[i_s2],
                    )
                    if k1[0] not in AA3_TO_1 and k2[0] not in AA3_TO_1 and k1 != k2:
                        covale_het_links.append((k1, k2))
                continue

            if cols and cols[0].startswith("_pdbx_unobs_or_zero_occ_residues."):
                idx = {c: k for k, c in enumerate(cols)}
                i_ch = idx.get("_pdbx_unobs_or_zero_occ_residues.auth_asym_id")
                i_seq = idx.get("_pdbx_unobs_or_zero_occ_residues.auth_seq_id")
                i_cmp = idx.get("_pdbx_unobs_or_zero_occ_residues.auth_comp_id")
                i_mod = idx.get("_pdbx_unobs_or_zero_occ_residues.PDB_model_num")
                ncols = len(cols)
                while i < n:
                    ln = lines[i].strip()
                    if not ln or ln == "loop_" or ln.startswith(("#", "_", "data_")):
                        break
                    i += 1
                    parts = _tokenize_mmcif_row(ln)
                    if len(parts) < ncols:
                        continue
                    if i_mod is not None and parts[i_mod] not in ("1", ".", "?"):
                        continue
                    ch = parts[i_ch] if i_ch is not None else ""
                    cmp_id = parts[i_cmp] if i_cmp is not None else ""
                    try:
                        seq_int = int(parts[i_seq]) if i_seq is not None else -999999
                    except ValueError:
                        continue
                    unobs_residues.append((ch, seq_int, cmp_id))
                continue

            if cols and cols[0].startswith("_atom_site."):
                idx = {c: k for k, c in enumerate(cols)}
                i_grp = idx.get("_atom_site.group_PDB")
                i_atm = idx.get("_atom_site.label_atom_id", idx.get("_atom_site.auth_atom_id"))
                i_sym = idx.get("_atom_site.type_symbol")
                i_cmp = idx.get("_atom_site.auth_comp_id", idx.get("_atom_site.label_comp_id"))
                i_ch = idx.get("_atom_site.auth_asym_id", idx.get("_atom_site.label_asym_id"))
                i_seq = idx.get("_atom_site.auth_seq_id", idx.get("_atom_site.label_seq_id"))
                i_ins = idx.get("_atom_site.pdbx_PDB_ins_code")
                i_alt = idx.get("_atom_site.label_alt_id")
                i_occ = idx.get("_atom_site.occupancy")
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
                    parts = _tokenize_mmcif_row(ln)
                    if len(parts) < ncols:
                        continue
                    mod = parts[i_mod] if i_mod is not None else "1"
                    if mod not in ("1", ".", "?"):
                        continue
                    sym = parts[i_sym].upper() if i_sym is not None else ""
                    if sym in ("H", "D"):
                        continue
                    grp = parts[i_grp] if i_grp is not None else "ATOM"
                    comp = parts[i_cmp] if i_cmp is not None else ""
                    ch = parts[i_ch] if i_ch is not None else ""
                    seq_s = parts[i_seq] if i_seq is not None else ""
                    alt = parts[i_alt] if i_alt is not None else "."
                    try:
                        xyz = np.array(
                            [float(parts[i_x]), float(parts[i_y]), float(parts[i_z])],
                            dtype=np.float64,
                        )
                    except (TypeError, ValueError):
                        continue
                    if comp in NUCLEIC_ACID_COMPS:
                        nucleic_atoms.append((comp, ch, xyz))
                        continue
                    is_protein_res = (grp == "ATOM" and comp in STANDARD_AA) or (comp in MODIFIED_AA_MAP)
                    if not is_protein_res:
                        if grp == "HETATM" and comp not in WATER_COMPS:
                            # Skip other covalent modified polymer residues (e.g. CSO, KCX) on target chains
                            if comp in MODIFIED_POLYMER_AA and chain_set is not None and ch in chain_set:
                                continue
                            hetatms.append((comp, ch, seq_s, xyz))
                        continue
                    atom_name = parts[i_atm] if i_atm is not None else ""
                    if atom_name == "CA":
                        all_protein_chains.add(ch)
                    if chain_set is not None and ch not in chain_set:
                        continue
                    try:
                        seq_int = int(seq_s)
                    except (TypeError, ValueError):
                        continue
                    occ = 1.0
                    if i_occ is not None:
                        try:
                            occ = float(parts[i_occ])
                        except ValueError:
                            occ = 1.0
                    ins_raw = parts[i_ins] if i_ins is not None else ""
                    key = format_residue_key(ch, seq_int, ins_raw)
                    rank = (-occ, 0 if alt in (".", "?", "") else 1, alt)
                    ad = res_atoms_ranked.setdefault(key, {})
                    if atom_name not in ad or rank < ad[atom_name][0]:
                        ad[atom_name] = (rank, xyz)
                        res_comp[key] = MODIFIED_AA_MAP.get(comp, comp)
                continue
        i += 1

    # Align with evalpipe.hygiene.load_and_clean_structure: drop CA-less backbone stubs
    res_atoms: dict[str, dict[str, np.ndarray]] = {
        k: {an: val[1] for an, val in ad.items()} for k, ad in res_atoms_ranked.items() if "CA" in ad
    }
    res_comp = {k: v for k, v in res_comp.items() if k in res_atoms}
    return {
        "res_atoms": res_atoms,
        "res_comp": res_comp,
        "all_protein_chains": sorted(all_protein_chains),
        "hetatms": hetatms,
        "nucleic_atoms": nucleic_atoms,
        "unobs_residues": unobs_residues,
        "covale_het_links": covale_het_links,
    }


def load_au_unobs_residues(
    apo_cif: Path,
    apo_pdb: str,
    *,
    struct_dir: Path = STRUCT_DIR,
    search_dirs: tuple[Path, ...] = (),
    allow_download: bool = True,
) -> list[tuple[str, int, str]]:
    """Always load ``_pdbx_unobs_or_zero_occ_residues`` from asymmetric-unit ``.cif``.

    RCSB ``-assembly1.cif`` files strip ``_pdbx_unobs_or_zero_occ_residues``; loading from the
    corresponding AU ``.cif`` ensures missing loops are detected on all symmetry mates.
    """
    if apo_cif.name.endswith("_asm1.cif"):
        au_path = ensure_cif_in_structures(
            apo_pdb,
            is_asm1=False,
            struct_dir=struct_dir,
            search_dirs=search_dirs,
            allow_download=allow_download,
        )
        return parse_cif_full(au_path, chains=None)["unobs_residues"]
    return parse_cif_full(apo_cif, chains=None)["unobs_residues"]


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute optimal rigid-body Kabsch RMSD between point sets P and Q."""
    if len(P) < 3 or len(P) != len(Q):
        return 0.0
    R, t = kabsch_weighted(P, Q)
    diff = (P @ R.T + t) - Q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _parse_res_key(key: str) -> tuple[str, int, str] | None:
    """Split canonical residue key 'CHAIN:SEQ[INS]' into (chain, seq_int, ins_code)."""
    parts = key.split(":", 1)
    if len(parts) != 2:
        return None
    ch, tail = parts
    i = 1 if tail.startswith("-") else 0
    while i < len(tail) and tail[i].isdigit():
        i += 1
    if i == 0 or (i == 1 and tail.startswith("-")):
        return None
    return ch, int(tail[:i]), tail[i:]


def cluster_residues_spatial(
    res_atoms: dict[str, dict[str, np.ndarray]],
    res_keys: list[str],
    *,
    cutoff: float = 8.0,
) -> list[list[str]]:
    """Group spatially contiguous residues (``<= cutoff`` A) into unified pockets.

    Prevents inter-chain dimer-interface pockets from being split artificially by chain ID.
    """
    valid = sorted({k for k in res_keys if res_atoms.get(k)})
    if not valid:
        return []
    pts_list = [np.array(list(res_atoms[k].values()), dtype=np.float64) for k in valid]
    G = nx.Graph()
    for idx in range(len(valid)):
        G.add_node(idx)
    for i in range(len(valid)):
        pi = pts_list[i]
        ci = pi.mean(axis=0)
        for j in range(i + 1, len(valid)):
            pj = pts_list[j]
            # Fast bounding-sphere prefilter before exact heavy-atom min distance
            if float(np.linalg.norm(ci - pj.mean(axis=0))) > cutoff + 16.0:
                continue
            dmin = float(np.min(np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1)))
            if dmin <= cutoff:
                G.add_edge(i, j)
    sites: list[list[str]] = []
    for comp in nx.connected_components(G):
        site_keys = sorted(
            (valid[idx] for idx in comp),
            key=lambda k: _parse_res_key(k) or (k, 0, ""),
        )
        sites.append(site_keys)
    sites.sort(key=lambda s: (-len(s), s[0]))
    return sites


def _align_single_chain_map(
    aseq: str,
    akeys: list[str],
    hseq: str,
    hkeys: list[str],
    ach: str,
    *,
    min_seq_id: float = 0.70,
) -> tuple[float, dict[str, str]] | None:
    """Align one holo chain onto one apo chain with dominant auth_seq_id offset tie-break."""
    if not aseq or not hseq:
        return None
    pairs, _ = align_sequences_nw(
        aseq,
        hseq,
        match_score=2,
        mismatch_score=-2,
        gap_open=-4,
        gap_extend=-1,
    )
    if not pairs:
        return None
    n_ident = sum(1 for i, j in pairs if aseq[i] == hseq[j])
    sid = n_ident / float(max(1, min(len(aseq), len(hseq))))
    if sid < min_seq_id:
        return None

    apo_key_to_aa = dict(zip(akeys, aseq))
    holo_key_to_aa = dict(zip(hkeys, hseq))
    holo_to_apo: dict[str, str] = {}
    offset_counts: dict[int, int] = {}
    for i, j in pairs:
        if aseq[i] == hseq[j]:
            pa = _parse_res_key(akeys[i])
            ph = _parse_res_key(hkeys[j])
            if pa is not None and ph is not None and pa[2] == ph[2]:
                delta = pa[1] - ph[1]
                offset_counts[delta] = offset_counts.get(delta, 0) + 1
        holo_to_apo[hkeys[j]] = akeys[i]

    if n_ident > 0 and offset_counts:
        dom_delta, dom_cnt = max(offset_counts.items(), key=lambda kv: kv[1])
        if dom_cnt / float(n_ident) >= 0.80:
            for hk in hkeys:
                ph = _parse_res_key(hk)
                if ph is None:
                    continue
                cand_ak = format_residue_key(ach, ph[1] + dom_delta, ph[2])
                if cand_ak in apo_key_to_aa and apo_key_to_aa[cand_ak] == holo_key_to_aa[hk]:
                    holo_to_apo[hk] = cand_ak
    return sid, holo_to_apo


def cluster_covalent_hetatms(
    hetatms: list[tuple[str, str, str, np.ndarray]],
    *,
    bond_cutoff: float = 2.0,
    covale_links: list[tuple[tuple[str, str, str], tuple[str, str, str]]] | None = None,
    exclude_comps: set[str] | frozenset[str] | None = None,
    min_partner_heavy_atoms: int = 3,
    force_include_comps: set[str] | frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Group covalently linked HETATM residues (``_struct_conn`` ``covale`` or ``<= 2.0 A`` heavy-atom bond).

    Handles multi-CCD covalent effectors (such as FadR myristoyl-CoA ``COA``+``MYR`` at ``1.78 A``)
    and polymeric oligosaccharide substrates built from ``< 200 Da`` monomers (such as ``BEM``+``MAW``).
    Excludes waters and monoatomic/buffer ions so metal coordinations (e.g., ``GTP``--``MG`` at ``2.06 A``)
    are never merged into organic ligands.
    """
    excl = set(exclude_comps) if exclude_comps is not None else (set(WATER_COMPS) | set(SOLVENT_AND_BUFFERS))
    force_up = {c.upper() for c in force_include_comps}
    by_key: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for comp, ch, seq_s, xyz in hetatms:
        cu = comp.upper()
        if cu in WATER_COMPS:
            continue
        by_key.setdefault((cu, ch, seq_s), []).append(xyz)

    eligible: list[tuple[str, str, str]] = []
    pts_map: dict[tuple[str, str, str], np.ndarray] = {}
    cent_map: dict[tuple[str, str, str], np.ndarray] = {}
    for key, plist in sorted(by_key.items()):
        cu = key[0]
        if cu not in force_up and (cu in excl or len(plist) < min_partner_heavy_atoms):
            continue
        arr = np.array(plist, dtype=np.float64)
        eligible.append(key)
        pts_map[key] = arr
        cent_map[key] = arr.mean(axis=0)

    G = nx.Graph()
    for key in eligible:
        G.add_node(key)

    eligible_set = set(eligible)
    for k1, k2 in covale_links or ():
        if k1 in eligible_set and k2 in eligible_set:
            G.add_edge(k1, k2)

    for i in range(len(eligible)):
        ki = eligible[i]
        pi = pts_map[ki]
        ci = cent_map[ki]
        for j in range(i + 1, len(eligible)):
            kj = eligible[j]
            if G.has_edge(ki, kj):
                continue
            if float(np.linalg.norm(ci - cent_map[kj])) > bond_cutoff + 24.0:
                continue
            pj = pts_map[kj]
            dmin = float(np.min(np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1)))
            if dmin <= bond_cutoff:
                G.add_edge(ki, kj)

    clusters: list[dict[str, Any]] = []
    for comp_nodes in nx.connected_components(G):
        members = sorted(comp_nodes)
        all_pts = np.vstack([pts_map[k] for k in members])
        clusters.append(
            {
                "members": members,
                "comps": sorted({k[0] for k in members}),
                "n_residues": len(members),
                "n_heavy_atoms": len(all_pts),
                "coords": all_pts,
            }
        )
    clusters.sort(key=lambda c: (-c["n_heavy_atoms"], c["members"][0]))
    return clusters


def extract_holo_ligand_instances(
    holo_res_atoms: dict[str, dict[str, np.ndarray]],
    holo_hetatms: list[tuple[str, str, str, np.ndarray]],
    lig_comp: str,
    *,
    cutoff: float = 4.5,
    merge_covalent: bool = True,
    covalent_cutoff: float = 2.0,
    covale_links: list[tuple[tuple[str, str, str], tuple[str, str, str]]] | None = None,
) -> list[dict[str, Any]]:
    """Extract per-instance ``<= cutoff`` A heavy-atom contact sets for ``lig_comp`` in holo assembly.

    When ``merge_covalent=True`` (default), transitively merges covalently bonded
    multi-CCD organic HETATM components (``_struct_conn`` ``covale`` or heavy-atom distance ``<= 2.0 A``,
    e.g., FadR thioester-bonded ``COA``+``MYR`` at ``1.78 A``) so multi-component ligands are never truncated.
    """
    lig_upper = lig_comp.upper()
    instance_specs: list[tuple[str, str, np.ndarray, list[str]]] = []

    if merge_covalent:
        clusters = cluster_covalent_hetatms(
            holo_hetatms,
            bond_cutoff=covalent_cutoff,
            covale_links=covale_links,
            exclude_comps=WATER_COMPS | SOLVENT_AND_BUFFERS,
            min_partner_heavy_atoms=3,
            force_include_comps={lig_upper},
        )
        for cl in clusters:
            seed_members = [m for m in cl["members"] if m[0] == lig_upper]
            if not seed_members:
                continue
            _, lch, lseq = sorted(seed_members)[0]
            merged_labels = [f"{c}:{ch}:{sq}" for c, ch, sq in cl["members"]]
            instance_specs.append((lch, lseq, cl["coords"], merged_labels))
        instance_specs.sort(key=lambda x: (x[0], x[1]))
    else:
        by_inst: dict[tuple[str, str], list[np.ndarray]] = {}
        for comp, ch, seq_s, xyz in holo_hetatms:
            if comp.upper() == lig_upper:
                by_inst.setdefault((ch, seq_s), []).append(xyz)
        for (lch, lseq), pts_list in sorted(by_inst.items()):
            instance_specs.append((lch, lseq, np.array(pts_list, dtype=np.float64), [f"{lig_upper}:{lch}:{lseq}"]))

    instances: list[dict[str, Any]] = []
    for lch, lseq, lpts, merged_labels in instance_specs:
        lcent = lpts.mean(axis=0)
        # Dynamic bounding-sphere radius handles elongated covalent ligands (e.g., myristoyl-CoA)
        lrad = float(np.max(np.linalg.norm(lpts - lcent, axis=-1))) if len(lpts) else 0.0
        contacts_by_ch: dict[str, list[str]] = {}
        all_contacts: list[str] = []
        for rkey, ad in holo_res_atoms.items():
            if not ad:
                continue
            rpts = np.array(list(ad.values()), dtype=np.float64)
            if float(np.linalg.norm(lcent - rpts.mean(axis=0))) > cutoff + lrad + 14.0:
                continue
            if float(np.min(np.linalg.norm(rpts[:, None, :] - lpts[None, :, :], axis=-1))) <= cutoff:
                rch = rkey.split(":", 1)[0]
                contacts_by_ch.setdefault(rch, []).append(rkey)
                all_contacts.append(rkey)
        if len(all_contacts) >= 4:
            instances.append(
                {
                    "lig_chain": lch,
                    "lig_seq": lseq,
                    "merged_components": merged_labels,
                    "contacts": sorted(all_contacts),
                    "contacts_by_chain": {c: sorted(v) for c, v in contacts_by_ch.items()},
                }
            )
    return instances


def merge_overlapping_sites(
    site_records: list[tuple[list[str], float]],
    *,
    jaccard_threshold: float = 0.50,
    overlap_coeff_threshold: float = 0.75,
    rmsd_merge_margin: float = 1.0,
) -> tuple[list[list[str]], list[float]]:
    """Deduplicate near-identical mapped site instances via Jaccard/overlap merging.

    Eliminates phantom duplicate sites caused by strict ``frozenset`` equality when a single
    boundary residue fluctuates across the 4.5 A contact cutoff (e.g., ``1B4A_1B4B_ARG`` emitting
    12 sites for 6 real ligands at ``JI = 14/15 = 0.933``).
    """
    if not site_records:
        return [], []
    sets = [set(s) for s, _ in site_records]
    n = len(sets)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        si = sets[i]
        if not si:
            continue
        for j in range(i + 1, n):
            sj = sets[j]
            if not sj:
                continue
            inter = len(si & sj)
            if inter == 0:
                continue
            jacc = inter / float(len(si | sj))
            ov = inter / float(min(len(si), len(sj)))
            if jacc >= jaccard_threshold or ov >= overlap_coeff_threshold:
                G.add_edge(i, j)

    merged_pairs: list[tuple[list[str], float]] = []
    for comp in nx.connected_components(G):
        idxs = sorted(comp)
        best_r = min(site_records[k][1] for k in idxs)
        kept = [k for k in idxs if site_records[k][1] <= best_r + rmsd_merge_margin]
        if not kept:
            kept = idxs
        union_keys = sorted(
            {rk for k in kept for rk in site_records[k][0]},
            key=lambda rk: _parse_res_key(rk) or (rk, 0, ""),
        )
        mean_r = float(np.mean([site_records[k][1] for k in kept]))
        merged_pairs.append((union_keys, mean_r))

    merged_pairs.sort(key=lambda item: (-len(item[0]), item[0][0]))
    return [s for s, _ in merged_pairs], [r for _, r in merged_pairs]


def map_holo_site_symmetrically(
    apo_cif: Path,
    apo_chains: list[str],
    holo_cif: Path,
    holo_chains: list[str],
    holo_instances: list[dict[str, Any]],
    apo_atoms: dict[str, dict[str, np.ndarray]],
    holo_atoms: dict[str, dict[str, np.ndarray]],
    *,
    min_seq_id: float = 0.70,
    interchain_dist_cutoff: float = 8.0,
    site_merge_jaccard: float = 0.50,
) -> dict[str, Any]:
    """Map holo ligand contacts onto ALL homologous apo chains with full symmetry.

    - Merges near-duplicate mapped site instances by Jaccard/overlap (>= 0.50 / >= 0.75)
      instead of exact ``frozenset`` equality.
    - Preserves EVERY contacting secondary chain (``>= 1`` heavy-atom contact <= 4.5 A,
      never dropping ``< 3``-contact partner chains such as ``1YGY_3DC2_SER`` ``A:600``/``A-2:600``
      or ``1E2X_1H9G_COA`` inter-chain ``ARG118``), with automatic single-chain cryptic domain-swap
      fallback when apo subunits separate beyond ``interchain_dist_cutoff``.
    - Computes exact Kabsch heavy-atom pocket RMSD per merged site instance.
    """
    apo_by_ch = {ch: extract_ca_and_sequence(apo_cif, [ch])[1:] for ch in apo_chains}
    holo_by_ch = {ch: extract_ca_and_sequence(holo_cif, [ch])[1:] for ch in holo_chains}

    # Precompute pairwise alignments between every holo chain and every homologous apo chain
    h2a_maps: dict[tuple[str, str], dict[str, str]] = {}
    homologous_apo_by_hch: dict[str, list[str]] = {}
    for hch in holo_chains:
        hseq, hkeys = holo_by_ch[hch]
        for ach in apo_chains:
            aseq, akeys = apo_by_ch[ach]
            res = _align_single_chain_map(aseq, akeys, hseq, hkeys, ach, min_seq_id=min_seq_id)
            if res is not None:
                _, mp = res
                h2a_maps[(hch, ach)] = mp
                homologous_apo_by_hch.setdefault(hch, []).append(ach)

    if not holo_instances:
        return {
            "mapped_residues": [],
            "sites": [],
            "pocket_rmsd_A": 999.0,
            "n_homologous_apo_chains": 0,
            "is_interchain": False,
            "symmetry_complete": False,
        }

    holo_instances_sorted = sorted(
        holo_instances,
        key=lambda inst: (-len(inst["contacts"]), -len(inst["contacts_by_chain"])),
    )
    tmpl = holo_instances_sorted[0]
    tmpl_by_ch_all = {
        c: v for c, v in tmpl["contacts_by_chain"].items() if len(v) >= 1 and homologous_apo_by_hch.get(c)
    }
    if not tmpl_by_ch_all:
        return {
            "mapped_residues": [],
            "sites": [],
            "pocket_rmsd_A": 999.0,
            "n_homologous_apo_chains": 0,
            "is_interchain": False,
            "symmetry_complete": False,
        }
    contact_hchs_all = sorted(tmpl_by_ch_all.keys(), key=lambda c: (-len(tmpl_by_ch_all[c]), c))
    primary_hch = contact_hchs_all[0]
    homologous_apo = sorted(set(homologous_apo_by_hch.get(primary_hch, [])))

    raw_site_records: list[tuple[list[str], float]] = []

    def _compute_pairs_rmsd(matched_pairs: list[tuple[str, str]], min_atoms: int = 3) -> float | None:
        P_l, Q_l = [], []
        for ak, hk in matched_pairs:
            ad, hd = apo_atoms.get(ak, {}), holo_atoms.get(hk, {})
            for an in sorted(set(ad) & set(hd)):
                P_l.append(ad[an])
                Q_l.append(hd[an])
        if len(P_l) < min_atoms:
            return None
        return kabsch_rmsd(np.array(P_l), np.array(Q_l))

    def _map_single_chain(hch: str, h_res_list: list[str]) -> list[tuple[list[str], float]]:
        recs: list[tuple[list[str], float]] = []
        for ach in sorted(set(homologous_apo_by_hch.get(hch, []))):
            mp = h2a_maps.get((hch, ach))
            if not mp:
                continue
            matched_pairs: list[tuple[str, str]] = []
            for hk in h_res_list:
                ak = mp.get(hk)
                if ak is not None and ak in apo_atoms:
                    matched_pairs.append((ak, hk))
            if len(matched_pairs) < 4:
                continue
            rmsd = _compute_pairs_rmsd(matched_pairs, min_atoms=3)
            if rmsd is None or rmsd > 15.0:
                continue
            site_keys = sorted(
                {ak for ak, _ in matched_pairs},
                key=lambda k: _parse_res_key(k) or (k, 0, ""),
            )
            recs.append((site_keys, rmsd))
        return recs

    def _map_multichain_instance(
        ch_ord: list[str],
        t_map: dict[str, list[str]],
    ) -> list[tuple[float, list[tuple[str, str]]]]:
        cand_lists = [homologous_apo_by_hch.get(hch, []) for hch in ch_ord]
        if not all(cand_lists):
            return []
        inst_scored: list[tuple[float, list[tuple[str, str]]]] = []
        for ach_tuple in itertools.product(*cand_lists):
            if len(set(ach_tuple)) != len(ach_tuple):
                continue
            parts_pairs: list[list[tuple[str, str]]] = []
            valid_tuple = True
            for hch, ach in zip(ch_ord, ach_tuple):
                mp = h2a_maps.get((hch, ach), {})
                sub_pairs = [(mp[hk], hk) for hk in t_map[hch] if hk in mp and mp[hk] in apo_atoms]
                if len(t_map[hch]) >= 3 and len(sub_pairs) < max(2, len(t_map[hch]) // 2):
                    valid_tuple = False
                    break
                if not sub_pairs:
                    valid_tuple = False
                    break
                parts_pairs.append(sub_pairs)
            if not valid_tuple:
                continue
            p0_pts = np.array(
                [xyz for ak, _ in parts_pairs[0] for xyz in apo_atoms[ak].values()],
                dtype=np.float64,
            )
            contiguous = True
            for sub_pairs in parts_pairs[1:]:
                pk_pts = np.array(
                    [xyz for ak, _ in sub_pairs for xyz in apo_atoms[ak].values()],
                    dtype=np.float64,
                )
                if (
                    float(np.min(np.linalg.norm(p0_pts[:, None, :] - pk_pts[None, :, :], axis=-1)))
                    > interchain_dist_cutoff
                ):
                    contiguous = False
                    break
            if not contiguous:
                continue
            matched_pairs = [p for sp in parts_pairs for p in sp]
            rmsd = _compute_pairs_rmsd(matched_pairs, min_atoms=6)
            if rmsd is None or rmsd > 15.0:
                continue
            inst_scored.append((rmsd, matched_pairs))
        return inst_scored

    # Check if ANY holo ligand instance spans >= 2 chains in the biological assembly
    any_multichain = any(
        len([c for c, v in inst["contacts_by_chain"].items() if len(v) >= 1 and homologous_apo_by_hch.get(c)]) >= 2
        for inst in holo_instances_sorted
    )

    if not any_multichain:
        for inst_i in holo_instances_sorted:
            t_all = {
                c: v for c, v in inst_i["contacts_by_chain"].items() if len(v) >= 1 and homologous_apo_by_hch.get(c)
            }
            if not t_all:
                continue
            p_hch = sorted(t_all.keys(), key=lambda c: (-len(t_all[c]), c))[0]
            raw_site_records.extend(_map_single_chain(p_hch, t_all[p_hch]))
    else:
        # Map EVERY holo ligand instance preserving ALL contacting chains (>= 1 contact),
        # selecting cognate partner tuples PER primary apo chain so asymmetric homo-oligomers
        # (e.g., 1YGY_3DC2_SER where A/A-2 half-sites shift 3.54 A while B/B-2 shift 0.95 A) never
        # suppress cryptic asymmetric subunits via a global min_r filter.
        scored_by_primary_ach: dict[str, list[tuple[float, list[str]]]] = {}
        for inst_i in holo_instances_sorted:
            t_all = {
                c: v for c, v in inst_i["contacts_by_chain"].items() if len(v) >= 1 and homologous_apo_by_hch.get(c)
            }
            if not t_all:
                continue
            tot_i = max(1, sum(len(v) for v in t_all.values()))
            ch_ord = sorted(t_all.keys(), key=lambda c: (-len(t_all[c]), c))
            if len(ch_ord) == 1:
                for skeys, r in _map_single_chain(ch_ord[0], t_all[ch_ord[0]]):
                    p_ach = skeys[0].split(":", 1)[0]
                    scored_by_primary_ach.setdefault(p_ach, []).append((r, skeys))
                continue
            inst_scored = _map_multichain_instance(ch_ord, t_all)
            if inst_scored:
                # Group by primary apo chain so every subunit retains its own lowest-RMSD cognate partner
                per_ach_inst: dict[str, list[tuple[float, list[tuple[str, str]]]]] = {}
                for r, mp_pairs in inst_scored:
                    p_ach = mp_pairs[0][0].split(":", 1)[0]
                    per_ach_inst.setdefault(p_ach, []).append((r, mp_pairs))
                for p_ach, recs_ach in per_ach_inst.items():
                    min_r_ach = min(r for r, _ in recs_ach)
                    for r, mp_pairs in recs_ach:
                        if r <= min_r_ach + 1.5 and r <= 10.0:
                            skeys = sorted(
                                {ak for ak, _ in mp_pairs},
                                key=lambda k: _parse_res_key(k) or (k, 0, ""),
                            )
                            scored_by_primary_ach.setdefault(p_ach, []).append((r, skeys))
            elif len(t_all[ch_ord[0]]) / float(tot_i) >= 0.75:
                # Cryptic domain-swap fallback when minor secondary chain moves > interchain_dist_cutoff in apo
                for skeys, r in _map_single_chain(ch_ord[0], t_all[ch_ord[0]]):
                    p_ach = skeys[0].split(":", 1)[0]
                    scored_by_primary_ach.setdefault(p_ach, []).append((r, skeys))

        for p_ach in sorted(scored_by_primary_ach):
            cands_ach = sorted(scored_by_primary_ach[p_ach], key=lambda kv: kv[0])
            best_r_ach = cands_ach[0][0]
            for r, skeys in cands_ach:
                if r <= best_r_ach + 1.5:
                    raw_site_records.append((skeys, r))

    # Merge near-identical sites by Jaccard/overlap instead of strict frozenset equality
    sites, merged_rmsds = merge_overlapping_sites(
        raw_site_records,
        jaccard_threshold=site_merge_jaccard,
        overlap_coeff_threshold=0.75,
    )
    all_mapped = {k for s in sites for k in s}
    mapped_sorted = sorted(all_mapped, key=lambda k: _parse_res_key(k) or (k, 0, ""))
    if not sites and mapped_sorted:
        sites = cluster_residues_spatial(apo_atoms, mapped_sorted, cutoff=8.0)

    is_interchain = any(len({k.split(":", 1)[0] for k in s}) >= 2 for s in sites)

    # Symmetry completeness check across homologous apo chains
    counts_by_chain = {ch: sum(1 for k in mapped_sorted if k.split(":", 1)[0] == ch) for ch in homologous_apo}
    symmetry_complete = False
    if homologous_apo and mapped_sorted:
        cvals = list(counts_by_chain.values())
        if min(cvals) > 0:
            if not is_interchain:
                symmetry_complete = len(sites) == len(homologous_apo) and (max(cvals) - min(cvals) <= 2)
            else:
                symmetry_complete = max(cvals) - min(cvals) <= 3

    rmsd_final = round(float(np.mean(merged_rmsds)), 3) if merged_rmsds else 999.0
    return {
        "mapped_residues": mapped_sorted,
        "sites": sites,
        "pocket_rmsd_A": rmsd_final,
        "n_homologous_apo_chains": len(homologous_apo),
        "homologous_apo_chains": homologous_apo,
        "counts_by_chain": counts_by_chain,
        "is_interchain": is_interchain,
        "symmetry_complete": symmetry_complete,
    }


def map_holo_residues_to_apo_optimal(
    apo_cif: Path,
    apo_chains: list[str],
    holo_cif: Path,
    holo_chains: list[str],
    holo_res_keys: list[str],
    apo_atoms: dict[str, dict[str, np.ndarray]],
    holo_atoms: dict[str, dict[str, np.ndarray]],
) -> tuple[list[str], list[tuple[str, str]], float]:
    """Map holo residues to apo via same-protein NW alignment + dominant-offset tie-break."""
    apo_by_ch = {ch: extract_ca_and_sequence(apo_cif, [ch])[1:] for ch in apo_chains}
    holo_by_ch = {ch: extract_ca_and_sequence(holo_cif, [ch])[1:] for ch in holo_chains}

    best: tuple[tuple[int, float], list[str], list[tuple[str, str]], float] | None = None
    n_pair = min(len(apo_chains), len(holo_chains))
    for perm in itertools.permutations(holo_chains, n_pair):
        holo_to_apo: dict[str, str] = {}
        for ach, hch in zip(apo_chains[:n_pair], perm):
            aseq, akeys = apo_by_ch[ach]
            hseq, hkeys = holo_by_ch[hch]
            aligned = _align_single_chain_map(aseq, akeys, hseq, hkeys, ach, min_seq_id=0.0)
            if aligned is not None:
                holo_to_apo.update(aligned[1])

        mapped_apo: list[str] = []
        matched_pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for hk in holo_res_keys:
            ak = holo_to_apo.get(hk)
            if ak is not None and ak not in seen:
                seen.add(ak)
                mapped_apo.append(ak)
                matched_pairs.append((ak, hk))
        if len(mapped_apo) < 4:
            continue
        P_list: list[np.ndarray] = []
        Q_list: list[np.ndarray] = []
        for ak, hk in matched_pairs:
            ad = apo_atoms.get(ak, {})
            hd = holo_atoms.get(hk, {})
            for aname in sorted(set(ad.keys()) & set(hd.keys())):
                P_list.append(ad[aname])
                Q_list.append(hd[aname])
        if len(P_list) < 3:
            continue
        rmsd = round(kabsch_rmsd(np.array(P_list), np.array(Q_list)), 3)
        score = (-len(mapped_apo), rmsd)
        if best is None or score < best[0]:
            best = (score, mapped_apo, matched_pairs, rmsd)
    if best is None:
        return [], [], 999.0
    return best[1], best[2], best[3]


def compute_3d_separation(
    res_atoms: dict[str, dict[str, np.ndarray]],
    ortho_keys: list[str],
    allo_keys: list[str],
    *,
    allo_sites: list[list[str]] | None = None,
) -> tuple[float, float]:
    """Compute global min heavy-atom distance AND per-site / per-subunit centroid distance.

    Prevents symmetric oligomer centroid collapse (e.g., pooled dimer/tetramer centroids collapsing
    onto the symmetry center).
    """
    o_pts_all = [xyz for k in ortho_keys for xyz in res_atoms.get(k, {}).values()]
    a_pts_all = [xyz for k in allo_keys for xyz in res_atoms.get(k, {}).values()]
    if not o_pts_all or not a_pts_all:
        return 0.0, 0.0
    O_all = np.array(o_pts_all, dtype=np.float64)
    A_all = np.array(a_pts_all, dtype=np.float64)
    min_heavy = float(np.min(np.linalg.norm(O_all[:, None, :] - A_all[None, :, :], axis=-1)))

    # Cluster ortho and allo into per-site / per-subunit groups
    o_sites = cluster_residues_spatial(res_atoms, ortho_keys, cutoff=8.0)
    a_sites = allo_sites if allo_sites else cluster_residues_spatial(res_atoms, allo_keys, cutoff=8.0)
    o_centroids = [
        np.mean([xyz for k in s for xyz in res_atoms.get(k, {}).values()], axis=0)
        for s in o_sites
        if any(res_atoms.get(k) for k in s)
    ]
    a_centroids = [
        np.mean([xyz for k in s for xyz in res_atoms.get(k, {}).values()], axis=0)
        for s in a_sites
        if any(res_atoms.get(k) for k in s)
    ]
    if not o_centroids or not a_centroids:
        centroid_dist = float(np.linalg.norm(O_all.mean(axis=0) - A_all.mean(axis=0)))
        return round(min_heavy, 3), round(centroid_dist, 3)

    per_site_dists = [min(float(np.linalg.norm(ac - oc)) for oc in o_centroids) for ac in a_centroids]
    centroid_dist = float(min(per_site_dists))
    return round(min_heavy, 3), round(centroid_dist, 3)


def check_apo_pocket_cleanliness(
    res_atoms: dict[str, dict[str, np.ndarray]],
    hetatms: list[tuple[str, str, np.ndarray]] | list[tuple[str, str, str, np.ndarray]],
    allo_keys: list[str],
    cutoff: float = 4.5,
    *,
    drug_cutoff: float = 5.0,
    nucleic_atoms: list[tuple[str, str, np.ndarray]] | None = None,
) -> list[str]:
    """Gate G-E2: Detect ANY non-water HETATM (NEVER skipping cosolvents/buffers/ions)
    or stripped nucleic-acid chain within ``<= cutoff`` (4.5 A) of ``allo_keys``,
    plus any non-buffer drug-like HETATM within ``<= drug_cutoff`` (5.0 A).
    """
    a_pts = [xyz for k in allo_keys for xyz in res_atoms.get(k, {}).values()]
    if not a_pts:
        return []
    A = np.array(a_pts, dtype=np.float64)
    contaminants: set[str] = set()

    for rec in hetatms:
        if len(rec) == 4:
            comp, ch, seq_s, xyz = rec
            label = f"{comp}({ch}:{seq_s})"
        else:
            comp, ch, xyz = rec
            label = f"{comp}({ch})"
        if comp in WATER_COMPS:
            continue
        d = float(np.min(np.linalg.norm(A - xyz, axis=-1)))
        if d <= cutoff or (d <= drug_cutoff and comp not in SOLVENT_AND_BUFFERS):
            contaminants.add(label)

    if nucleic_atoms:
        for comp, ch, xyz in nucleic_atoms:
            d = float(np.min(np.linalg.norm(A - xyz, axis=-1)))
            if d <= cutoff:
                contaminants.add(f"NUCLEIC:{comp}({ch})")

    return sorted(contaminants)


def check_apo_loop_and_sidechain_completeness(
    res_atoms: dict[str, dict[str, np.ndarray]],
    res_comp: dict[str, str],
    unobs_residues: list[tuple[str, int, str]],
    allo_keys: list[str],
    apo_chains: list[str],
    *,
    flank_cutoff: float = 5.0,
    min_loop_len: int = 3,
    max_stubbed: int = 1,
) -> dict[str, Any]:
    """Gate G-E3: Check missing pocket residues, flanking loops (``<= 5.0 A``), and stubbed side chains.

    Projects ``_pdbx_unobs_or_zero_occ_residues`` from AU base chains onto all symmetry-mate chains
    (e.g., ``A`` -> ``A``, ``A-2``, ``A-3``, ``A-4``).
    """
    missing_in_allo = [k for k in allo_keys if k not in res_atoms or not res_atoms[k]]
    allo_pts_list = [xyz for k in allo_keys for xyz in res_atoms.get(k, {}).values()]
    if not allo_pts_list:
        return {
            "passed": False,
            "missing_in_allo": missing_in_allo,
            "flanking_loops_5A": [],
            "stubbed_sidechains": [],
        }
    allo_pts = np.array(allo_pts_list, dtype=np.float64)

    unobs_by_base: dict[str, set[int]] = {}
    for ch, seq_int, _ in unobs_residues:
        unobs_by_base.setdefault(ch, set()).add(seq_int)

    obs_by_ch: dict[str, list[int]] = {}
    for k in res_atoms:
        parsed = _parse_res_key(k)
        if parsed is not None:
            obs_by_ch.setdefault(parsed[0], []).append(parsed[1])

    flanking_loops: list[dict[str, Any]] = []
    for ch in apo_chains:
        obs_nums = sorted(set(obs_by_ch.get(ch, [])))
        if len(obs_nums) < 2:
            continue
        min_obs, max_obs = obs_nums[0], obs_nums[-1]
        base_ch = ch.split("-", 1)[0]
        u_nums = sorted(s for s in unobs_by_base.get(base_ch, set()) if min_obs < s < max_obs)
        spans: list[tuple[int, int, str]] = []
        if u_nums:
            start = prev = u_nums[0]
            for s in u_nums[1:]:
                if s == prev + 1:
                    prev = s
                else:
                    if prev - start + 1 >= min_loop_len:
                        spans.append((start, prev, "unobs_table"))
                    start = prev = s
            if prev - start + 1 >= min_loop_len:
                spans.append((start, prev, "unobs_table"))
        else:
            # Physical CA-CA gap fallback if _pdbx_unobs_or_zero_occ_residues is missing
            for a, b in itertools.pairwise(obs_nums):
                if b - a - 1 >= min_loop_len:
                    ca_a = res_atoms.get(f"{ch}:{a}", {}).get("CA")
                    ca_b = res_atoms.get(f"{ch}:{b}", {}).get("CA")
                    if ca_a is not None and ca_b is not None and float(np.linalg.norm(ca_a - ca_b)) > 4.5:
                        spans.append((a + 1, b - 1, "ca_break"))

        for s_start, s_end, src in spans:
            left = max((r for r in obs_nums if r < s_start), default=None)
            right = min((r for r in obs_nums if r > s_end), default=None)
            min_d = 999.0
            flanks: list[tuple[str, float]] = []
            for fl in (left, right):
                if fl is None:
                    continue
                fk = f"{ch}:{fl}"
                fpts = list(res_atoms.get(fk, {}).values())
                if fpts:
                    F = np.array(fpts, dtype=np.float64)
                    d = float(np.min(np.linalg.norm(F[:, None, :] - allo_pts[None, :, :], axis=-1)))
                    flanks.append((fk, round(d, 3)))
                    min_d = min(min_d, d)
            if min_d <= flank_cutoff:
                flanking_loops.append(
                    {
                        "chain": ch,
                        "start": s_start,
                        "end": s_end,
                        "length": s_end - s_start + 1,
                        "source": src,
                        "flanks": flanks,
                        "min_dist_A": round(min_d, 3),
                    }
                )

    stubbed: list[str] = []
    for k in allo_keys:
        if k not in res_atoms:
            continue
        comp = res_comp.get(k, "")
        exp = EXPECTED_HEAVY_ATOMS.get(comp)
        if exp is None:
            continue
        # Exclude terminal OXT from heavy-atom count
        obs_cnt = sum(1 for an in res_atoms[k] if an != "OXT")
        if obs_cnt < exp:
            stubbed.append(f"{k}({comp}:{obs_cnt}/{exp})")

    passed = (len(missing_in_allo) == 0) and (len(flanking_loops) == 0) and (len(stubbed) <= max_stubbed)
    return {
        "passed": passed,
        "missing_in_allo": missing_in_allo,
        "flanking_loops_5A": flanking_loops,
        "stubbed_sidechains": stubbed,
    }


def check_ligand_purity(
    comp_id: str,
    chem_comp_meta: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Gate G-E1: Block solvents, lipids/detergents, and out-of-range MW ligands."""
    cid = comp_id.strip().upper()
    if cid in SOLVENT_AND_BUFFERS:
        return False, f"G-E1_SOLVENT({cid})"
    if cid in LIPIDS_AND_DETERGENTS:
        return False, f"G-E1_LIPID({cid})"
    if cid in GLYCAN_SUGAR_COMPS:
        return False, f"G-E1_GLYCAN_OR_BUFFER({cid})"
    if chem_comp_meta:
        fw = chem_comp_meta.get("formula_weight")
        if fw is not None:
            try:
                fw_f = float(fw)
                if fw_f > 1000.0:
                    return False, f"G-E1_MW_HIGH({cid}:{fw_f:.1f})"
                if fw_f < 75.0:
                    return False, f"G-E1_MW_LOW({cid}:{fw_f:.1f})"
            except (TypeError, ValueError):
                pass
        heavy = chem_comp_meta.get("atom_count_heavy")
        if heavy is not None:
            try:
                if int(heavy) < 6:
                    return False, f"G-E1_HEAVY_LOW({cid}:{int(heavy)})"
            except (TypeError, ValueError):
                pass
        name = str(chem_comp_meta.get("name") or "")
        if LIPID_NAME_RE.search(name):
            return False, f"G-E1_LIPID_NAME({cid}:{name[:40]})"
    return True, "OK"


def classify_modulator_class(
    comp_id: str,
    modulator_name: str = "",
) -> Literal["synthetic_drug_like", "endogenous_metabolite"]:
    """Classify endogenous metabolites vs. synthetic drug-like modulators."""
    cid = comp_id.strip().upper()
    if cid in ENDOGENOUS_METABOLITE_COMPS:
        return "endogenous_metabolite"
    nm = modulator_name.lower()
    if any(
        kw in nm
        for kw in (
            "l-lactate",
            "l-lysine",
            "l-arginine",
            "l-phenylalanine",
            "l-tryptophan",
            "l-tyrosine",
            "l-serine",
            "triiodothyronine",
            "thyroxine",
            "s-adenosyl",
            "adenosine-5'",
            "guanosine-5'",
            "cytidine-5'",
            "uridine-5'",
            "fructose-1,6",
            "fructose-6-phosphate",
            "glucose-6-phosphate",
            "phosphoenolpyruvate",
            "nicotinamide adenine",
            "flavin adenine",
            "cyclic amp",
            "cyclic gmp",
            "3',5'-cyclic",
            "inositol hexakisphosphate",
            "2,3-bisphosphoglycerate",
            "diphosphoglyceric acid",
            "n-acetyl-l-glutamate",
            "acetyl-l-glutamate",
        )
    ):
        return "endogenous_metabolite"
    return "synthetic_drug_like"


def check_orthosteric_integrity(
    ortho_keys: list[str],
    allo_keys: list[str],
    *,
    catalytic_seq_nums: set[int] | None = None,
    ortho_lig_comp: str | None = None,
    min_ortho_residues: int = 5,
) -> tuple[bool, str]:
    """Gate G-E1: Block tiny/additive orthosteric labels and active-site inversions."""
    if len(ortho_keys) < min_ortho_residues:
        return False, f"G-E1_ORTHO_SMALL({len(ortho_keys)}<{min_ortho_residues})"
    if ortho_lig_comp and ortho_lig_comp.strip().upper() in ORTHO_ADDITIVE_BLOCKLIST:
        return False, f"G-E1_ORTHO_ADDITIVE({ortho_lig_comp})"
    if set(ortho_keys) & set(allo_keys):
        return False, "G-E1_ORTHO_ALLO_OVERLAP"
    if catalytic_seq_nums:
        allo_nums = {p[1] for k in allo_keys if (p := _parse_res_key(k)) is not None}
        hit = sorted(allo_nums & catalytic_seq_nums)
        if hit:
            return False, f"G-E1_CATALYTIC_IN_ALLO({hit[:5]})"
    return True, "OK"


# =============================================================================
# First-Principles Root-Cause Gates (G-E1B through G-E5B)
# =============================================================================


def _is_peer_reviewed_citation(cit: dict[str, Any] | None) -> tuple[bool, str]:
    """Verify RCSB primary citation is peer-reviewed (rejects unpublished/preprints)."""
    if not cit:
        return False, "NO_PRIMARY_CITATION"
    journal = str(cit.get("journal_abbrev") or "").strip()
    j_low = journal.lower()
    if not j_low or any(tok in j_low for tok in PREPRINT_JOURNAL_TOKENS):
        return False, f"UNPUB_OR_PREPRINT_JOURNAL({journal or 'empty'})"
    doi = str(cit.get("pdbx_database_id_DOI") or "").strip()
    doi_low = doi.lower()
    if doi_low and any(doi_low.startswith(pref) for pref in PREPRINT_DOI_PREFIXES):
        return False, f"PREPRINT_DOI({doi})"
    pmid = cit.get("pdbx_database_id_PubMed")
    has_pmid = False
    if pmid is not None:
        try:
            has_pmid = int(pmid) > 0
        except (TypeError, ValueError):
            has_pmid = False
    if not (doi or has_pmid):
        return False, f"MISSING_DOI_AND_PMID({journal})"
    return True, "OK"


def _extract_chem_comp_meta(pdb_meta: dict[str, Any] | None, comp_id: str) -> dict[str, Any] | None:
    """Extract live chem_comp dict (id, name, formula_weight, type, atom_count_heavy) from RCSB entry metadata."""
    cid = comp_id.strip().upper()
    for np_ent in (pdb_meta or {}).get("nonpolymer_entities") or []:
        nc = np_ent.get("nonpolymer_comp") or {}
        cc = nc.get("chem_comp") or {}
        if str(cc.get("id") or "").strip().upper() == cid:
            out = dict(cc)
            info = nc.get("rcsb_chem_comp_info") or {}
            if info.get("atom_count_heavy") is not None:
                out["atom_count_heavy"] = info["atom_count_heavy"]
            return out
    return None


def extract_ortho_pdb_from_notes(notes: str | None) -> str | None:
    """Extract a 4-character orthosteric reference PDB ID from ``entry.notes`` (e.g., ``ortho=7ILM(...)``)."""
    if not notes:
        return None
    m = ORTHO_PDB_NOTE_RE.search(notes)
    return m.group(1).upper() if m else None


def check_peer_reviewed_and_non_catalytic(
    apo_meta: dict[str, Any] | None,
    holo_meta: dict[str, Any] | None,
    *,
    ortho_meta: dict[str, Any] | None = None,
    require_ortho_peer_reviewed: bool = False,
    allo_keys: list[str] | None = None,
    allo_lig_comp: str | None = None,
    uniprot_active_site_nums: set[int] | None = None,
    mcsa_catalytic_nums: set[int] | None = None,
    holo_ortho_lig_overlap: bool = False,
    require_holo: bool = True,
) -> tuple[bool, str]:
    """Gate G-E1B: Enforce peer-reviewed primary literature and non-catalytic allosteric modulator.

    - Rejects ``[UNPUBLISHED]`` ("To be published") and ``[PREPRINT]`` (bioRxiv/medRxiv/arXiv/etc.)
      PDB entries on ``apo_pdb``, ``holo_pdb``, AND ``ortho_pdb`` (prevents unpublished
      fragment-screening PDBs like ``7ILM`` from fabricating orthosteric sites).
    - Passes live RCSB ``chem_comp_meta`` (``formula_weight >= 75``, ``atom_count_heavy >= 6``,
      polyoxyethylene/alkyl-ether detergent regex) into ``check_ligand_purity`` so tiny buffers
      (e.g., 4-atom ``GAI`` guanidine) and PEG detergents (e.g., C12E7 ``PQE``) can NEVER bypass G-E1B.
    - Rejects elemental heavy/transition metals, organomercurials, buffers, and catalytic active-site
      substrates/cofactors via M-CSA + UniProt ``Active site`` residue overlap check AND dual-site
      catalytic NTP/cofactor occupancy (``holo_ortho_lig_overlap``).
    """
    ok_apo, r_apo = _is_peer_reviewed_citation((apo_meta or {}).get("rcsb_primary_citation"))
    if not ok_apo:
        return False, f"G-E1B_APO_{r_apo}"
    if require_holo:
        ok_holo, r_holo = _is_peer_reviewed_citation((holo_meta or {}).get("rcsb_primary_citation"))
        if not ok_holo:
            return False, f"G-E1B_HOLO_{r_holo}"
    if require_ortho_peer_reviewed or ortho_meta is not None:
        ok_ortho_cit, r_ortho_cit = _is_peer_reviewed_citation((ortho_meta or {}).get("rcsb_primary_citation"))
        if not ok_ortho_cit:
            return False, f"G-E1B_ORTHO_{r_ortho_cit}"
    if allo_lig_comp:
        cc_meta = _extract_chem_comp_meta(holo_meta, allo_lig_comp)
        ok_lig, r_lig = check_ligand_purity(allo_lig_comp, cc_meta)
        if not ok_lig:
            return False, f"G-E1B_{r_lig}"
    if holo_ortho_lig_overlap:
        return False, f"G-E1B_CATALYTIC_LIG_IN_ORTHO({allo_lig_comp})"
    if allo_keys:
        allo_nums = {p[1] for k in allo_keys if (p := _parse_res_key(k)) is not None}
        combined_cat = set(uniprot_active_site_nums or ()) | set(mcsa_catalytic_nums or ())
        if combined_cat:
            ov = sorted(allo_nums & combined_cat)
            if ov:
                return False, f"G-E1B_CATALYTIC_ACTIVE_SITE_OVERLAP({ov[:5]})"
    return True, "OK"


def parse_cif_entity_mutations(cif_path: Path) -> dict[str, str]:
    """Parse ``_entity.pdbx_mutation`` (with ``_entity_poly.pdbx_mutation`` fallback) mapped by ``entity_id``.

    Supports single-line key-value pairs, multi-line ``;...;`` semicolon text fields,
    and wrapped ``loop_`` tables using a STAR/mmCIF token-stream reader.
    """
    if not cif_path.exists():
        return {}
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    entity_muts: dict[str, str] = {}
    poly_muts: dict[str, str] = {}
    single_entity_id: str | None = None
    single_entity_mut: str | None = None
    single_poly_id: str | None = None
    single_poly_mut: str | None = None

    def _read_semicolon_block(start_idx: int) -> tuple[str, int]:
        buf = [lines[start_idx][1:]]
        idx_cur = start_idx + 1
        while idx_cur < n and not lines[idx_cur].startswith(";"):
            buf.append(lines[idx_cur])
            idx_cur += 1
        if idx_cur < n and lines[idx_cur].startswith(";"):
            idx_cur += 1
        return " ".join(x.strip() for x in buf if x.strip()).strip(), idx_cur

    def _read_kv_value(cur_idx: int) -> tuple[str, int]:
        nxt_idx = cur_idx + 1
        while nxt_idx < n:
            nxt_raw = lines[nxt_idx]
            if nxt_raw.startswith(";"):
                return _read_semicolon_block(nxt_idx)
            nxt_st = nxt_raw.strip()
            if not nxt_st or nxt_st.startswith("#"):
                nxt_idx += 1
                continue
            nxt_toks = _tokenize_mmcif_row_tagged(nxt_st)
            if not nxt_toks:
                nxt_idx += 1
                continue
            if _is_star_structural_token(*nxt_toks[0]):
                return "", nxt_idx
            return nxt_toks[0][0].strip(), nxt_idx + 1
        return "", nxt_idx

    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        if raw.startswith(";"):
            _, i = _read_semicolon_block(i)
            continue
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            i += 1
            continue
        ln_low = ln.lower()
        if ln_low == "loop_" or ln_low.startswith(("loop_ ", "loop_\t", "loop_#")):
            first_toks = _tokenize_mmcif_row_tagged(ln)
            if first_toks and not first_toks[0][1] and first_toks[0][0].lower() == "loop_":
                i += 1
                cols: list[str] = []
                inline_vals: list[tuple[str, bool]] = []
                in_headers = True
                for t_val, t_q in first_toks[1:]:
                    if in_headers and not t_q and t_val.startswith("_"):
                        cols.append(t_val.lower())
                    else:
                        in_headers = False
                        inline_vals.append((t_val, t_q))
                if in_headers:
                    while i < n:
                        hdr_raw = lines[i]
                        if hdr_raw.startswith(";"):
                            break
                        hdr_st = hdr_raw.strip()
                        if not hdr_st or hdr_st.startswith("#"):
                            i += 1
                            continue
                        hdr_toks = _tokenize_mmcif_row_tagged(hdr_st)
                        if not hdr_toks:
                            i += 1
                            continue
                        if not hdr_toks[0][1] and hdr_toks[0][0].startswith("_"):
                            for t_val, t_q in hdr_toks:
                                if in_headers and not t_q and t_val.startswith("_"):
                                    cols.append(t_val.lower())
                                else:
                                    in_headers = False
                                    inline_vals.append((t_val, t_q))
                            i += 1
                            if not in_headers:
                                break
                            continue
                        break
                col_idx = {c: k for k, c in enumerate(cols)}
                target_dict: dict[str, str] | None = None
                i_eid: int | None = None
                i_mut: int | None = None
                if "_entity.pdbx_mutation" in col_idx:
                    target_dict = entity_muts
                    i_eid = col_idx.get("_entity.id")
                    i_mut = col_idx["_entity.pdbx_mutation"]
                elif "_entity_poly.pdbx_mutation" in col_idx:
                    target_dict = poly_muts
                    i_eid = col_idx.get("_entity_poly.entity_id")
                    i_mut = col_idx["_entity_poly.pdbx_mutation"]
                if target_dict is not None and i_mut is not None:
                    tokens: list[str] = []
                    hit_end = False
                    for t_val, t_q in inline_vals:
                        if _is_star_structural_token(t_val, t_q):
                            hit_end = True
                            break
                        tokens.append(t_val)
                    while not hit_end and i < n:
                        row_raw = lines[i]
                        if row_raw.startswith(";"):
                            txt_val, i = _read_semicolon_block(i)
                            tokens.append(txt_val)
                            continue
                        row_st = row_raw.strip()
                        if not row_st or row_st.startswith("#"):
                            i += 1
                            continue
                        row_toks = _tokenize_mmcif_row_tagged(row_st)
                        if not row_toks:
                            i += 1
                            continue
                        if _is_star_structural_token(*row_toks[0]):
                            break
                        for t_val, t_q in row_toks:
                            if _is_star_structural_token(t_val, t_q):
                                hit_end = True
                                break
                            tokens.append(t_val)
                        i += 1
                    ncols = len(cols)
                    if ncols > 0:
                        for start in range(0, len(tokens) - ncols + 1, ncols):
                            row = tokens[start : start + ncols]
                            eid = row[i_eid].strip() if i_eid is not None else "1"
                            mv = row[i_mut].strip()
                            if mv and mv not in ("?", "."):
                                target_dict[eid] = mv
                continue
        if ln_low.startswith(("_entity.", "_entity_poly.")):
            toks = _tokenize_mmcif_row_tagged(ln)
            idx_t = 0
            advanced_line = False
            while idx_t < len(toks):
                tok_val, tok_q = toks[idx_t]
                tag = tok_val.lower() if not tok_q else ""
                if tag in (
                    "_entity.id",
                    "_entity.pdbx_mutation",
                    "_entity_poly.entity_id",
                    "_entity_poly.pdbx_mutation",
                ):
                    if idx_t + 1 < len(toks):
                        val = toks[idx_t + 1][0].strip()
                        idx_t += 2
                    else:
                        val, i = _read_kv_value(i)
                        advanced_line = True
                        idx_t += 1
                    if val and val not in ("?", "."):
                        if tag == "_entity.id":
                            single_entity_id = val
                        elif tag == "_entity.pdbx_mutation":
                            single_entity_mut = val
                        elif tag == "_entity_poly.entity_id":
                            single_poly_id = val
                        elif tag == "_entity_poly.pdbx_mutation":
                            single_poly_mut = val
                else:
                    idx_t += 1
            if not advanced_line:
                i += 1
            continue
        i += 1

    if single_poly_mut is not None:
        poly_muts.setdefault(single_poly_id or "1", single_poly_mut)
    if single_entity_mut is not None:
        entity_muts.setdefault(single_entity_id or "1", single_entity_mut)

    muts = dict(poly_muts)
    muts.update(entity_muts)
    return muts


def _extract_mutation_positions(mut_text: str) -> tuple[bool, list[int], list[str]]:
    """Parse point-mutation positions from ``pdbx_mutation`` text.

    Returns ``(is_generic_yes, positions, tokens)``.
    """
    txt = mut_text.strip()
    if not txt or txt.upper() in ("NO", "NONE", "?", "."):
        return False, [], []
    if txt.upper() == "YES":
        return True, [], ["YES"]
    tokens = re.findall(r"\b[A-Z]{1,3}\d+[A-Z]{1,3}\b", txt.upper())
    positions: list[int] = []
    for tok in tokens:
        m = re.search(r"(\d+)", tok)
        if m:
            positions.append(int(m.group(1)))
    if not positions and ("DEL" in txt.upper() or "INS" in txt.upper() or "MUT" in txt.upper()):
        return True, [], [txt[:40]]
    return False, sorted(set(positions)), tokens


def _parse_label_to_auth_seq_map(cif_path: Path | None) -> dict[str, dict[int, int]]:
    """Map ``entity_id -> {label_seq_id: auth_seq_id}`` from ``_pdbx_poly_seq_scheme``.

    Keying by ``_pdbx_poly_seq_scheme.entity_id`` preserves distinct residue numbering
    offsets across heteromeric polymer entities. When a minimal synthetic CIF omits
    ``_pdbx_poly_seq_scheme.entity_id``, entries are stored under the fallback key ``"*"``.
    """
    if cif_path is None or not cif_path.exists():
        return {}
    mapping: dict[str, dict[int, int]] = {}
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        if raw.startswith(";"):
            i += 1
            while i < n and not lines[i].startswith(";"):
                i += 1
            if i < n:
                i += 1
            continue
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            i += 1
            continue
        ln_low = ln.lower()
        if ln_low == "loop_" or ln_low.startswith(("loop_ ", "loop_\t", "loop_#")):
            first_toks = _tokenize_mmcif_row_tagged(ln)
            if first_toks and not first_toks[0][1] and first_toks[0][0].lower() == "loop_":
                i += 1
                cols: list[str] = []
                inline_vals: list[tuple[str, bool]] = []
                in_headers = True
                for t_val, t_q in first_toks[1:]:
                    if in_headers and not t_q and t_val.startswith("_"):
                        cols.append(t_val.lower())
                    else:
                        in_headers = False
                        inline_vals.append((t_val, t_q))
                if in_headers:
                    while i < n:
                        hdr_raw = lines[i]
                        if hdr_raw.startswith(";"):
                            break
                        hdr_st = hdr_raw.strip()
                        if not hdr_st or hdr_st.startswith("#"):
                            i += 1
                            continue
                        hdr_toks = _tokenize_mmcif_row_tagged(hdr_st)
                        if not hdr_toks:
                            i += 1
                            continue
                        if not hdr_toks[0][1] and hdr_toks[0][0].startswith("_"):
                            for t_val, t_q in hdr_toks:
                                if in_headers and not t_q and t_val.startswith("_"):
                                    cols.append(t_val.lower())
                                else:
                                    in_headers = False
                                    inline_vals.append((t_val, t_q))
                            i += 1
                            if not in_headers:
                                break
                            continue
                        break
                if cols and cols[0].startswith("_pdbx_poly_seq_scheme."):
                    idx = {c: k for k, c in enumerate(cols)}
                    i_eid = idx.get("_pdbx_poly_seq_scheme.entity_id")
                    i_lbl = idx.get("_pdbx_poly_seq_scheme.seq_id")
                    i_auth = idx.get(
                        "_pdbx_poly_seq_scheme.pdb_seq_num",
                        idx.get("_pdbx_poly_seq_scheme.auth_seq_num"),
                    )
                    if i_lbl is not None and i_auth is not None:
                        tokens: list[str] = []
                        hit_end = False
                        for t_val, t_q in inline_vals:
                            if _is_star_structural_token(t_val, t_q):
                                hit_end = True
                                break
                            tokens.append(t_val)
                        while not hit_end and i < n:
                            row_raw = lines[i]
                            if row_raw.startswith(";"):
                                buf = [row_raw[1:]]
                                i += 1
                                while i < n and not lines[i].startswith(";"):
                                    buf.append(lines[i])
                                    i += 1
                                if i < n:
                                    i += 1
                                tokens.append(" ".join(x.strip() for x in buf if x.strip()).strip())
                                continue
                            row_st = row_raw.strip()
                            if not row_st or row_st.startswith("#"):
                                i += 1
                                continue
                            row_toks = _tokenize_mmcif_row_tagged(row_st)
                            if not row_toks:
                                i += 1
                                continue
                            if _is_star_structural_token(*row_toks[0]):
                                break
                            for t_val, t_q in row_toks:
                                if _is_star_structural_token(t_val, t_q):
                                    hit_end = True
                                    break
                                tokens.append(t_val)
                            i += 1
                        ncols = len(cols)
                        if ncols > 0:
                            for start in range(0, len(tokens) - ncols + 1, ncols):
                                row = tokens[start : start + ncols]
                                eid_key = row[i_eid].strip() if i_eid is not None else "*"
                                if not eid_key or eid_key in ("?", "."):
                                    continue
                                with contextlib.suppress(ValueError):
                                    lbl_i = int(row[i_lbl])
                                    auth_i = int(row[i_auth])
                                    mapping.setdefault(eid_key, {}).setdefault(lbl_i, auth_i)
                        if mapping:
                            return mapping
                continue
        i += 1
    return mapping


def check_wt_apo_and_ligand_free_chains(
    apo_meta: dict[str, Any] | None,
    apo_atoms: dict[str, dict[str, np.ndarray]],
    apo_chains: list[str],
    target_uniprot: str,
    allo_keys: list[str],
    *,
    apo_au_cif: Path | None = None,
    apo_hetatms: list[tuple[str, str, str, np.ndarray]] | None = None,
    apo_covale_links: list[tuple[tuple[str, str, str], tuple[str, str, str]]] | None = None,
    uniprot_sequence: str | None = None,
    uniprot_description: str | None = None,
    allo_mut_dist_cutoff: float = 8.0,
    max_internal_mutations: int = 1,
    reject_apo_inhibitors: bool = True,
    is_rigid_negative: bool = False,
    distinct_publication_count: int | None = None,
    min_rigid_publications: int = 2,
) -> tuple[bool, str]:
    """Gate G-E2B: Enforce WT/non-allosteric-mutant apo AND true ligand-free protein chains.

    Enforcement rules:
    - Rigid negatives enforce strict ``min_obs <= pos <= max_obs`` (zero terminal grace loophole,
      catching ``RIGID_1QL0`` ``N41K`` at ``A:20``), metals-only nonpolymer purity (rejecting
      holo oligosaccharide complexes like ``RIGID_9FHY`` ``BEM``+``MAW``+``SO4``), conformational
      toxin/serpin ban (catching pore-forming toxin ``RIGID_8BEZ``), and multi-study ``>= 2``
      distinct publications when supplied.
    - Primary targets enforce ``(min_obs + 15) <= pos <= (max_obs - 10)`` (fixing strict ``<``
      off-by-one) AND covalent multi-residue HETATM cluster screening (rejecting polymeric
      oligosaccharide substrates/products built from ``< 200 Da`` monosaccharides with ``>= 18``
      total heavy atoms).
    """
    apo_title = str(((apo_meta or {}).get("struct") or {}).get("title") or "")
    if APO_TITLE_MUTANT_RE.search(apo_title):
        return False, f"G-E2B_MUTANT_IN_TITLE({apo_title[:45]})"

    if is_rigid_negative:
        desc_blob = f"{apo_title} {uniprot_description or ''}"
        for pe in (apo_meta or {}).get("polymer_entities") or []:
            desc_blob += " " + str((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
        if CONFORMATIONAL_TOXIN_OR_SERPIN_RE.search(desc_blob):
            return False, f"G-E2B_RIGID_CONFORMATIONAL_TOXIN_OR_SERPIN({apo_title[:45]})"
        if distinct_publication_count is not None and distinct_publication_count < min_rigid_publications:
            return False, f"G-E4B_RIGID_SINGLE_STUDY(pubs={distinct_publication_count}<{min_rigid_publications})"
        # Strict metals-only policy on rigid negatives: ZERO organic ligands, cosolvents, buffers, or oligosaccharides
        for np_ent in (apo_meta or {}).get("nonpolymer_entities") or []:
            nc = np_ent.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            cid = str(cc.get("id") or "").strip().upper()
            if cid and cid not in WATER_COMPS and cid not in RIGID_ALLOWED_METALS:
                return False, f"G-E2B_RIGID_NON_METAL_HETATM({cid})"
        if apo_hetatms:
            bad_hets = sorted(
                {
                    comp.upper()
                    for comp, _, _, _ in apo_hetatms
                    if comp.upper() not in WATER_COMPS
                    and comp.upper() not in RIGID_ALLOWED_METALS
                    and comp.upper() not in MODIFIED_POLYMER_AA
                }
            )
            if bad_hets:
                return False, f"G-E2B_RIGID_NON_METAL_HETATM({bad_hets[:4]})"

    if reject_apo_inhibitors:
        # Reject apo structures co-crystallized with synthetic inhibitors (e.g. 2WKZ:5AH, 6Q3X:HFK)
        # OR covalently linked polymeric oligosaccharide/substrate complexes (e.g., 9FHY).
        allow_apo_comps = (
            SOLVENT_AND_BUFFERS
            | LIPIDS_AND_DETERGENTS
            | GLYCAN_SUGAR_COMPS
            | CATALYTIC_COFACTORS
            | ENDOGENOUS_METABOLITE_COMPS
        )
        title_is_inhib = bool(APO_TITLE_INHIBITOR_RE.search(apo_title))
        for np_ent in (apo_meta or {}).get("nonpolymer_entities") or []:
            nc = np_ent.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            cid = str(cc.get("id") or "").strip().upper()
            if not cid or cid in allow_apo_comps:
                continue
            fw = float(cc.get("formula_weight") or 0.0)
            heavy = int((nc.get("rcsb_chem_comp_info") or {}).get("atom_count_heavy") or 0)
            cname = str(cc.get("name") or "").lower()
            is_endog_intermediate = any(
                kw in cname for kw in ("phospho", "aminoacrylate", "pyridoxal", "kynurenine", "galactose")
            )
            if title_is_inhib and fw >= 150.0 and heavy >= 10:
                return False, f"G-E2B_APO_CONTAINS_INHIBITOR({cid},fw={fw:.0f})"
            if not is_endog_intermediate and fw >= 250.0 and heavy >= 18:
                # Synthetic drug-like small molecule present in supposed apo structure (e.g. 2WKZ:5AH, 6Q3X:HFK)
                return False, f"G-E2B_APO_CONTAINS_SYNTHETIC_LIGAND({cid},fw={fw:.0f})"
        if apo_hetatms:
            poly_clusters = cluster_covalent_hetatms(
                apo_hetatms,
                bond_cutoff=2.0,
                covale_links=apo_covale_links,
                exclude_comps=(
                    WATER_COMPS
                    | SOLVENT_AND_BUFFERS
                    | CATALYTIC_COFACTORS
                    | ENDOGENOUS_METABOLITE_COMPS
                    | MODIFIED_POLYMER_AA
                ),
                min_partner_heavy_atoms=3,
            )
            for cl in poly_clusters:
                if (
                    cl["n_residues"] >= 2
                    and cl["n_heavy_atoms"] >= 18
                    and not set(cl["comps"]).issubset(GLYCAN_SUGAR_COMPS)
                ):
                    return (
                        False,
                        f"G-E2B_APO_CONTAINS_POLYMERIC_LIGAND({'+'.join(cl['comps'])},heavy={cl['n_heavy_atoms']})",
                    )

    used_base_chains = {c.split("-", 1)[0] for c in apo_chains}
    pes = (apo_meta or {}).get("polymer_entities") or []
    target_eids: set[str] = set()

    for pe in pes:
        ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        ch_ids = set(ids.get("auth_asym_ids") or [])
        if not (ch_ids & used_base_chains):
            continue
        eid = str(ids.get("entity_id") or "1")
        u_ids = set(ids.get("uniprot_ids") or [])
        desc = str((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
        seq_len = int((pe.get("entity_poly") or {}).get("rcsb_sample_sequence_length") or 0)
        if target_uniprot in u_ids:
            target_eids.add(eid)
        else:
            # Reject bound peptide/agonist/ligand chains inside apo_chains (e.g., 4BUO Chain C)
            if seq_len > 0 and seq_len < 40:
                return False, f"G-E2B_PEPTIDE_CHAIN_IN_APO(ch={sorted(ch_ids & used_base_chains)},len={seq_len})"
            if LIGAND_PEPTIDE_ENTITY_RE.search(desc):
                return False, f"G-E2B_LIGAND_ENTITY_IN_APO({desc[:45]})"
            if not u_ids:
                return False, f"G-E2B_UNMAPPED_NON_TARGET_CHAIN(ch={sorted(ch_ids & used_base_chains)})"

    if pes and not target_eids and target_uniprot:
        return False, f"G-E2B_TARGET_UNIPROT_MISSING_IN_APO({target_uniprot})"

    # Gather observed residue range across apo_chains (fixes 6S9I N1866C terminal-range bug!)
    obs_nums = [p[1] for k in apo_atoms if (p := _parse_res_key(k)) is not None]
    if not obs_nums:
        return False, "G-E2B_EMPTY_APO_COORDS"
    min_obs, max_obs = min(obs_nums), max(obs_nums)

    # Collect mutation positions from:
    #   (a) mmCIF _entity.pdbx_mutation (with _entity_poly.pdbx_mutation fallback),
    #   (b) RCSB GraphQL rcsb_polymer_entity_feature, and
    #   (c) Direct canonical sequence diff vs. UniProt sequence along rcsb_polymer_entity_align!
    mut_positions: set[int] = set()
    generic_flag = False
    if apo_au_cif is not None and apo_au_cif.exists():
        cif_muts = parse_cif_entity_mutations(apo_au_cif)
        for eid, mtext in cif_muts.items():
            if target_eids and eid not in target_eids:
                continue
            is_gen, pos_list, _ = _extract_mutation_positions(mtext)
            if is_gen:
                generic_flag = True
            mut_positions.update(pos_list)

    lbl_to_auth_by_entity = _parse_label_to_auth_seq_map(apo_au_cif)
    up_seq = (uniprot_sequence or "").strip().upper()
    for pe in pes:
        ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        eid = str(ids.get("entity_id") or "1")
        if target_eids and eid not in target_eids:
            continue
        ent_lbl_to_auth = lbl_to_auth_by_entity.get(eid)
        if ent_lbl_to_auth is None:
            ent_lbl_to_auth = lbl_to_auth_by_entity.get("*", {})
        for feat in pe.get("rcsb_polymer_entity_feature") or []:
            if str(feat.get("type") or "").lower() == "mutation":
                for fp in feat.get("feature_positions") or []:
                    b = fp.get("beg_seq_id")
                    if b is not None:
                        with contextlib.suppress(TypeError, ValueError):
                            lbl_pos = int(b)
                            mut_positions.add(ent_lbl_to_auth.get(lbl_pos, lbl_pos))
        # Direct sequence diff vs canonical UniProt (catches unannotated mutants like 7ZC4 & 6Q3X!)
        pseq = (
            str((pe.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or "")
            .replace("\n", "")
            .strip()
            .upper()
        )
        if up_seq and pseq:
            for aln in pe.get("rcsb_polymer_entity_align") or []:
                if str(aln.get("reference_database_accession") or "") != target_uniprot:
                    continue
                for reg in aln.get("aligned_regions") or []:
                    eb = reg.get("entity_beg_seq_id")
                    rb = reg.get("ref_beg_seq_id")
                    rlen = reg.get("length")
                    if eb is None or rb is None or rlen is None:
                        continue
                    eb_i, rb_i, len_i = int(eb), int(rb), int(rlen)
                    for k in range(len_i):
                        pi = eb_i - 1 + k
                        ui = rb_i - 1 + k
                        if 0 <= pi < len(pseq) and 0 <= ui < len(up_seq):
                            pa, ua = pseq[pi], up_seq[ui]
                            if pa != ua and pa not in ("X", "U", "O") and ua not in ("X", "U", "O"):
                                lbl_pos = eb_i + k
                                mut_positions.add(ent_lbl_to_auth.get(lbl_pos, rb_i + k))

    if generic_flag:
        return False, "G-E2B_UNANNOTATED_APO_MUTATION(YES)"

    # Enforce zero terminal grace on rigid negatives (max_internal_mutations == 0),
    # and inclusive boundary [min_obs + 15, max_obs - 10] on primary targets (fixing strict '<' off-by-one).
    if is_rigid_negative or max_internal_mutations == 0:
        internal_muts = sorted(pos for pos in mut_positions if min_obs <= pos <= max_obs)
    else:
        internal_muts = sorted(pos for pos in mut_positions if (min_obs + 15) <= pos <= (max_obs - 10))
    if not internal_muts:
        return True, "OK"

    if len(internal_muts) > max_internal_mutations:
        return False, f"G-E2B_MULTI_INTERNAL_MUTS({internal_muts[:6]})"

    # Check 3D heavy-atom distance of every internal mutation to allosteric_residues
    allo_pts_list = [xyz for k in allo_keys for xyz in apo_atoms.get(k, {}).values()]
    if allo_pts_list:
        allo_pts = np.array(allo_pts_list, dtype=np.float64)
        for pos in internal_muts:
            for ch in apo_chains:
                mkey = f"{ch}:{pos}"
                m_atoms = apo_atoms.get(mkey)
                if not m_atoms:
                    continue
                m_pts = np.array(list(m_atoms.values()), dtype=np.float64)
                d_min = float(np.min(np.linalg.norm(m_pts[:, None, :] - allo_pts[None, :, :], axis=-1)))
                if d_min <= allo_mut_dist_cutoff:
                    return False, f"G-E2B_MUT_NEAR_ALLO({mkey},d={d_min:.2f}A)"
    return True, "OK"


def fetch_uniprot_domain_annotations(
    uniprot_ids: list[str],
    *,
    batch_size: int = 40,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch UniProt TM/Intramembrane intervals, Active site residues, and Pfams via ``/accessions``."""
    unique_u = sorted({u.strip() for u in uniprot_ids if u and "/" not in u})
    out: dict[str, dict[str, Any]] = {}
    if not unique_u:
        return out

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for i in range(0, len(unique_u), batch_size):
            chunk = unique_u[i : i + batch_size]
            for attempt in range(4):
                try:
                    r = client.get(
                        "https://rest.uniprot.org/uniprotkb/accessions",
                        params={"accessions": ",".join(chunk), "format": "json"},
                    )
                    if r.status_code == 200:
                        for doc in r.json().get("results") or []:
                            acc = str(doc.get("primaryAccession") or "")
                            if not acc:
                                continue
                            feats = doc.get("features") or []
                            tm_spans: list[tuple[int, int]] = []
                            act_nums: set[int] = set()
                            for f in feats:
                                ftype = str(f.get("type") or "")
                                loc = f.get("location") or {}
                                s = (loc.get("start") or {}).get("value")
                                e = (loc.get("end") or {}).get("value")
                                if s is None or e is None:
                                    continue
                                s_i, e_i = int(s), int(e)
                                if ftype in ("Transmembrane", "Intramembrane"):
                                    tm_spans.append((s_i, e_i))
                                elif ftype == "Active site":
                                    act_nums.update(range(s_i, e_i + 1))
                            pfams = sorted(
                                {
                                    str(xr["id"])
                                    for xr in (doc.get("uniProtKBCrossReferences") or [])
                                    if xr.get("database") == "Pfam" and xr.get("id")
                                }
                            )
                            n_pdb_entries = sum(
                                1 for xr in (doc.get("uniProtKBCrossReferences") or []) if xr.get("database") == "PDB"
                            )
                            subunit_texts = [
                                str(t.get("value") or "")
                                for c in (doc.get("comments") or [])
                                if c.get("commentType") == "SUBUNIT"
                                for t in (c.get("texts") or [])
                            ]
                            pdesc = doc.get("proteinDescription") or {}
                            rec_name = ((pdesc.get("recommendedName") or {}).get("fullName") or {}).get("value") or ""
                            if not rec_name:
                                sub_names = pdesc.get("submissionNames") or []
                                if sub_names:
                                    rec_name = ((sub_names[0].get("fullName") or {}).get("value")) or ""
                            kw_names = [
                                str(kw.get("name") or "") for kw in (doc.get("keywords") or []) if kw.get("name")
                            ]
                            rec = {
                                "tm_spans": tm_spans,
                                "active_site_nums": sorted(act_nums),
                                "pfams": pfams,
                                "sequence": str((doc.get("sequence") or {}).get("value") or ""),
                                "n_pdb_entries": n_pdb_entries,
                                "subunit_text": " ".join(subunit_texts).strip(),
                                "protein_description": f"{rec_name} {' '.join(kw_names)}".strip(),
                            }
                            out[acc] = rec
                            for sec in doc.get("secondaryAccessions") or []:
                                if sec in chunk and sec not in out:
                                    out[str(sec)] = rec
                        break
                    if r.status_code == 429:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    break
                except httpx.HTTPError:
                    time.sleep(1.5 * (attempt + 1))
            time.sleep(0.25)
    return out


def check_soluble_domain_tm_zero(
    uniprot_tm_spans: list[tuple[int, int]],
    apo_meta: dict[str, Any] | None,
    target_uniprot: str,
    *,
    obs_res_range: tuple[int, int] | None = None,
    min_tm_overlap_res: int = 5,
) -> tuple[bool, str]:
    """Gate G-E3B: Enforce strict soluble-only ``TM == 0`` on the modeled protein domain span.

    Intersects UniProt ``Transmembrane`` and ``Intramembrane`` intervals with the modeled PDB
    entity's UniProt aligned span (``rcsb_polymer_entity_align``), requiring ``>= min_tm_overlap_res``
    (default 5 residues, > 1 α-helical turn) to count as a transmembrane segment. This cleanly
    rejects GPCRs, ion channels, and transporters while preserving cleaved soluble viral catalytic
    domains (e.g., SARS-CoV-2 Mpro ``6Y2E``, HCV NS5B ΔC21 ``1NB4``) and soluble ectodomains whose
    cloning terminus grazes an unmodeled signal-anchor boundary by 1–2 residues (e.g., ``1VQQ``).
    """
    if not uniprot_tm_spans:
        return True, "OK"

    # Extract exact UniProt aligned spans for target_uniprot from RCSB polymer_entities
    aligned_spans: list[tuple[int, int]] = []
    for pe in (apo_meta or {}).get("polymer_entities") or []:
        for aln in pe.get("rcsb_polymer_entity_align") or []:
            if str(aln.get("reference_database_accession") or "") == target_uniprot:
                for reg in aln.get("aligned_regions") or []:
                    rb = reg.get("ref_beg_seq_id")
                    rlen = reg.get("length")
                    if rb is not None and rlen is not None:
                        aligned_spans.append((int(rb), int(rb) + int(rlen) - 1))

    if not aligned_spans and obs_res_range is not None:
        aligned_spans = [obs_res_range]

    if not aligned_spans:
        return False, f"G-E3B_TM_SPAN_UNVERIFIED(n_tm={len(uniprot_tm_spans)})"

    overlapping = []
    for tm_s, tm_e in uniprot_tm_spans:
        for dom_s, dom_e in aligned_spans:
            ov_len = min(tm_e, dom_e) - max(tm_s, dom_s) + 1
            if ov_len >= min_tm_overlap_res:
                overlapping.append((tm_s, tm_e))
                break
    if overlapping:
        return False, f"G-E3B_MEMBRANE_TM_IN_SPAN({overlapping[:3]})"
    return True, "OK"


def _extract_asm1_stoich(pdb_meta: dict[str, Any] | None) -> tuple[str | None, int | None]:
    """Return ``(stoichiometry, polymer_entity_instance_count)`` for RCSB Biological Assembly 1."""
    asms = (pdb_meta or {}).get("assemblies") or []
    if not asms:
        return None, None
    asm0 = asms[0]
    for cand_asm in asms:
        aid = str((cand_asm.get("rcsb_assembly_container_identifiers") or {}).get("assembly_id") or "")
        if aid == "1":
            asm0 = cand_asm
            break
    inst_cnt = (asm0.get("rcsb_assembly_info") or {}).get("polymer_entity_instance_count")
    syms = asm0.get("rcsb_struct_symmetry") or []
    stoich = None
    if syms:
        s_list = syms[0].get("stoichiometry") or []
        if s_list:
            stoich = str(s_list[0])
    return stoich, (int(inst_cnt) if inst_cnt is not None else None)


def check_stoichiometry_parity_and_asm1(
    apo_meta: dict[str, Any] | None,
    apo_chains: list[str],
    *,
    holo_meta: dict[str, Any] | None = None,
    holo_chains: list[str] | None = None,
    is_rigid_negative: bool = False,
    uniprot_n_pdbs: int | None = None,
    uniprot_subunit_text: str | None = None,
    min_rigid_pdbs: int = 3,
) -> tuple[bool, str]:
    """Gate G-E4B: Enforce apo/holo biological assembly stoichiometry parity & strict Asm1 negatives.

    - Primary targets: requires ``apo_asm1_stoich == holo_asm1_stoich`` AND
      ``len(apo_chains) == apo_asm1_instance_count`` AND ``len(apo_chains) == len(holo_chains)``
      (eliminating ``1FSF`` 6-mer vs ``2WU1`` 1-mer, ``1C2P`` 2-mer vs ``2DXS`` 1-mer,
      ``6S9I`` ``A1B1`` vs ``5URJ`` ``A1``, ``8EMS`` ``A2`` vs ``1L5R`` ``A4``).
    - Rigid negatives: requires ``len(apo_chains) == apo_asm1_instance_count`` (rejecting
      crystal-packing AU dimers like ``RIGID_8EWX``), ``uniprot_n_pdbs >= 3`` (rejecting
      under-determined 2-PDB entries like ``RIGID_4ZO2``), and UniProt SUBUNIT consistency
      (rejecting homooctamer/monomer conflicts like ``RIGID_1R0M``).
    """
    a_stoich, a_inst = _extract_asm1_stoich(apo_meta)
    if a_stoich is None or a_inst is None:
        return False, "G-E4B_MISSING_APO_ASM1"
    if len(apo_chains) != a_inst:
        return False, f"G-E4B_APO_CHAIN_VS_ASM1({len(apo_chains)}!={a_inst},stoich={a_stoich})"
    if is_rigid_negative:
        if uniprot_n_pdbs is not None and uniprot_n_pdbs < min_rigid_pdbs:
            return False, f"G-E4B_RIGID_FEW_PDBS({uniprot_n_pdbs}<{min_rigid_pdbs})"
        if uniprot_subunit_text:
            st_low = uniprot_subunit_text.lower()
            expected_by_word = (
                ("monomer", 1),
                ("homodimer", 2),
                ("homotrimer", 3),
                ("homotetramer", 4),
                ("homohexamer", 6),
                ("homooctamer", 8),
            )
            mentioned = [cnt for kw, cnt in expected_by_word if re.search(rf"\b{kw}\b", st_low)]
            if mentioned and a_inst not in mentioned:
                return False, f"G-E4B_RIGID_UNIPROT_STOICH_CONFLICT(asm1={a_inst},uniprot={mentioned})"
        return True, "OK"

    h_stoich, h_inst = _extract_asm1_stoich(holo_meta)
    if h_stoich is None or h_inst is None:
        return False, "G-E4B_MISSING_HOLO_ASM1"
    if a_stoich != h_stoich:
        return False, f"G-E4B_STOICH_MISMATCH({a_stoich}!={h_stoich})"
    if holo_chains is not None and len(apo_chains) != len(holo_chains):
        return False, f"G-E4B_CHAIN_COUNT_MISMATCH({len(apo_chains)}!={len(holo_chains)})"
    return True, "OK"


def check_rigid_panel_size_matching(
    neg_entries: list[BenchmarkEntry],
    *,
    min_median_aa: float = 600.0,
    max_median_aa: float = 950.0,
    min_oligomer_frac: float = 0.50,
    max_rmsd_A: float = 0.50,
) -> tuple[bool, dict[str, Any]]:
    """Gate G-E5B (panel level): Verify size-matched, oligomer-balanced, < 0.50 A RMSD rigid controls."""
    n = len(neg_entries)
    if n == 0:
        return False, {"n": 0, "reason": "EMPTY_RIGID_PANEL"}
    lengths = [int(e.n_residues_apo) for e in neg_entries]
    med_aa = float(np.median(lengths))
    n_olig = sum(1 for e in neg_entries if len(e.apo_chains) >= 2)
    olig_frac = n_olig / float(n)
    max_rmsd = max(float(e.pocket_rmsd_A or 0.0) for e in neg_entries)
    passed = (min_median_aa <= med_aa <= max_median_aa) and (olig_frac >= min_oligomer_frac) and (max_rmsd < max_rmsd_A)
    return passed, {
        "n": n,
        "median_aa": round(med_aa, 1),
        "min_aa": min(lengths),
        "max_aa": max(lengths),
        "n_oligomeric": n_olig,
        "oligomer_frac": round(olig_frac, 4),
        "max_rmsd_A": round(max_rmsd, 4),
        "passed": passed,
    }


def check_rigid_panel_resolution_matching(
    primary_entries: list[BenchmarkEntry],
    neg_entries: list[BenchmarkEntry],
    *,
    min_mwu_p: float = 0.10,
    max_auroc_dev: float = 0.15,
) -> tuple[bool, dict[str, Any]]:
    """Gate G-E5B (resolution): Verify ``aux_rigid_negatives`` eliminates the X-ray resolution confounder vs ``tier1_dev``.

    Requires two-sided Mann-Whitney U ``p > min_mwu_p`` (default ``0.10``) AND
    ``|AUROC(primary > neg) - 0.50| <= max_auroc_dev`` (default ``[0.35, 0.65]``).
    """
    p_res = [float(e.apo_resolution_A) for e in primary_entries if e.apo_resolution_A is not None]
    n_res = [float(e.apo_resolution_A) for e in neg_entries if e.apo_resolution_A is not None]
    if len(p_res) < 2 or len(n_res) < 2:
        return False, {"reason": "INSUFFICIENT_RESOLUTION_SAMPLES", "passed": False}
    mwu = scipy_stats.mannwhitneyu(p_res, n_res, alternative="two-sided")
    auroc = float(mwu.statistic) / float(len(p_res) * len(n_res))
    p_val = float(mwu.pvalue)
    passed = (p_val > min_mwu_p) and (abs(auroc - 0.50) <= max_auroc_dev)
    return passed, {
        "n_primary": len(p_res),
        "n_rigid": len(n_res),
        "primary_median_res_A": round(float(np.median(p_res)), 3),
        "rigid_median_res_A": round(float(np.median(n_res)), 3),
        "primary_range_A": [round(min(p_res), 3), round(max(p_res), 3)],
        "rigid_range_A": [round(min(n_res), 3), round(max(n_res), 3)],
        "mwu_p": round(p_val, 6),
        "auroc_primary_gt_rigid": round(auroc, 4),
        "passed": passed,
    }


def _dedup_sorted_keys(keys: list[str]) -> list[str]:
    """Deduplicate residue keys while preserving canonical chain/sequence ordering."""
    return sorted(set(keys), key=lambda k: _parse_res_key(k) or (k, 0, ""))


def deduplicate_entry_residue_lists(entry_dict: dict[str, Any]) -> dict[str, Any]:
    """Deduplicate all residue key arrays on a serialized ``BenchmarkEntry`` dict (fixes ``1NB4_2DXS_JTP``)."""
    out = dict(entry_dict)
    for fld in (
        "orthosteric_residues",
        "allosteric_residues",
        "known_secondary_allosteric_residues",
    ):
        if isinstance(out.get(fld), list):
            out[fld] = _dedup_sorted_keys(out[fld])
    if isinstance(out.get("allosteric_residues_distal"), list):
        out["allosteric_residues_distal"] = _dedup_sorted_keys(out["allosteric_residues_distal"])
    if isinstance(out.get("allosteric_sites"), list):
        out["allosteric_sites"] = [_dedup_sorted_keys(s) for s in out["allosteric_sites"] if s]
    return out


def check_entry_site_invariants(
    entry: BenchmarkEntry,
    *,
    max_site_jaccard: float = 0.50,
    is_rigid_negative: bool = False,
) -> list[str]:
    """Verify structural manifest invariants (non-overlapping sites & unique residue keys)."""
    fails: list[str] = []
    for fld in (
        "orthosteric_residues",
        "allosteric_residues",
        "allosteric_residues_distal",
        "known_secondary_allosteric_residues",
    ):
        vals = getattr(entry, fld)
        if isinstance(vals, list) and len(vals) != len(set(vals)):
            fails.append(f"DUP_RESIDUE_KEYS_{fld.upper()}")

    if not is_rigid_negative and entry.stratum != "blind":
        sites = entry.allosteric_sites or []
        for idx, s in enumerate(sites):
            if len(s) != len(set(s)):
                fails.append(f"DUP_SITE_KEYS_{idx}")
        for i in range(len(sites)):
            si = set(sites[i])
            if not si:
                continue
            for j in range(i + 1, len(sites)):
                sj = set(sites[j])
                if not sj:
                    continue
                inter = len(si & sj)
                if inter == 0:
                    continue
                jacc = inter / float(len(si | sj))
                ov = inter / float(min(len(si), len(sj)))
                if jacc >= max_site_jaccard or ov >= 0.75:
                    fails.append("DUPLICATE_OVERLAPPING_SITES")
                    break
            if "DUPLICATE_OVERLAPPING_SITES" in fails:
                break
        if sites:
            site_union = {k for s in sites for k in s}
            if site_union != set(entry.allosteric_residues):
                fails.append("SITE_UNION_MISMATCH")
    return fails


def audit_within_tier_redundancy(
    manifests_by_tier: dict[str, TierManifest],
    *,
    check_tiers: tuple[str, ...] = ("tier1_dev", "tier2_holdout", "aux_rigid_negatives"),
    max_seq_id: float = 0.30,
    max_tm_score: float = 0.50,
    base_dir: Path = REPO_ROOT,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Audit within-tier UniProt, ``homolog_cluster``, seq_id, and TM-score uniqueness.

    Strictly redacts ``tier2_holdout`` target IDs in all returned summaries.
    """
    per_tier: dict[str, Any] = {}
    total_violations = 0
    for tname in check_tiers:
        if tname not in manifests_by_tier:
            continue
        m = manifests_by_tier[tname]
        redaction_by_tier = {
            "tier2_holdout": "REDACTED_TIER2_HOLDOUT",
            "tier3_challenge": "REDACTED_TIER3_CHALLENGE",
        }
        redaction = (
            redaction_by_tier.get(tname)
            or redaction_by_tier.get(m.tier)
            or next(
                (redaction_by_tier[e.tier] for e in m.entries if e.tier in redaction_by_tier),
                None,
            )
        )
        blind = redaction is not None
        entries = m.entries
        cluster_counts: dict[str, list[str]] = {}
        uniprot_counts: dict[str, list[str]] = {}
        tid_counts: dict[str, int] = {}
        for e in entries:
            tid_counts[e.target_id] = tid_counts.get(e.target_id, 0) + 1
            if e.homolog_cluster:
                cluster_counts.setdefault(e.homolog_cluster, []).append(e.target_id)
            if e.uniprot_id:
                uniprot_counts.setdefault(e.uniprot_id, []).append(e.target_id)

        dup_tids = [t for t, c in tid_counts.items() if c > 1]
        cluster_collisions = [
            {
                "cluster": redaction if blind else cl,
                "count": len(tids),
                "targets": [redaction] * len(tids) if blind else sorted(tids),
            }
            for cl, tids in sorted(cluster_counts.items())
            if len(tids) > 1
        ]
        uniprot_collisions = [
            {
                "uniprot_id": redaction if blind else u,
                "count": len(tids),
                "targets": [redaction] * len(tids) if blind else sorted(tids),
            }
            for u, tids in sorted(uniprot_counts.items())
            if len(tids) > 1
        ]

        extracted: list[tuple[str, np.ndarray, str]] = []
        for e in entries:
            coords, seq, _ = extract_ca_and_sequence(base_dir / e.apo_cif_path, chains=e.apo_chains)
            extracted.append((e.target_id, coords, seq))

        tasks: list[tuple[str, str, np.ndarray, str, str, str, np.ndarray, str, float, float]] = []
        for i in range(len(extracted)):
            id_a, ca, sa = extracted[i]
            for j in range(i + 1, len(extracted)):
                id_b, cb, sb = extracted[j]
                tasks.append((tname, id_a, ca, sa, tname, id_b, cb, sb, max_seq_id, max_tm_score))

        batches = [tasks[k : k + 5] for k in range(0, len(tasks), 5)]
        seq_tm_viols: list[dict[str, Any]] = []
        max_sid = 0.0
        max_tm = 0.0
        if batches:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                for res_batch in ex.map(_audit_cross_tier_batch_worker, batches):
                    for r in res_batch:
                        max_sid = max(max_sid, float(r["seq_id"]))
                        max_tm = max(max_tm, float(r["tm_eff"]))
                        if r["sid_viol"] or r["tm_viol"]:
                            seq_tm_viols.append(
                                {
                                    "target_a": redaction if blind else r["target_a"],
                                    "target_b": redaction if blind else r["target_b"],
                                    "seq_id": round(float(r["seq_id"]), 4),
                                    "tm_score": round(float(r["tm_eff"]), 4),
                                    "reason": (
                                        "both"
                                        if (r["sid_viol"] and r["tm_viol"])
                                        else ("seq_id" if r["sid_viol"] else "tm_score")
                                    ),
                                }
                            )

        n_viol = len(dup_tids) + len(cluster_collisions) + len(uniprot_collisions) + len(seq_tm_viols)
        total_violations += n_viol
        per_tier[tname] = {
            "n_entries": len(entries),
            "n_unique_clusters": len(cluster_counts),
            "n_pairs_checked": len(tasks),
            "max_seq_id": round(max_sid, 4),
            "max_tm_score": round(max_tm, 4),
            "n_dup_target_ids": len(dup_tids),
            "cluster_collisions": cluster_collisions,
            "uniprot_collisions": uniprot_collisions,
            "seq_tm_violations": seq_tm_viols,
            "n_violations": n_viol,
            "passed": n_viol == 0,
        }

    return {
        "passed": total_violations == 0,
        "n_violations": total_violations,
        "per_tier": per_tier,
    }


def _solve_exact_mis_component(
    nodes: list[int],
    G: nx.Graph,
    weights: dict[int, float],
) -> list[int]:
    """Exact bitmask branch-and-bound weighted Maximum Independent Set on a small component."""
    k = len(nodes)
    nodes_ord = sorted(nodes, key=lambda u: (-weights[u], G.degree[u], u))
    idx_of = {u: i for i, u in enumerate(nodes_ord)}
    w_arr = [weights[u] for u in nodes_ord]
    adj_mask = [0] * k
    for i, u in enumerate(nodes_ord):
        mask = 0
        for v in G.neighbors(u):
            if v in idx_of:
                mask |= 1 << idx_of[v]
        adj_mask[i] = mask

    best_w = -1.0
    best_mask = 0

    def _upper_bound(cand_mask: int) -> float:
        tot = 0.0
        m = cand_mask
        while m:
            lsb = m & -m
            tot += w_arr[lsb.bit_length() - 1]
            m ^= lsb
        return tot

    def _bnb(cand_mask: int, cur_w: float, cur_mask: int) -> None:
        nonlocal best_w, best_mask
        if cand_mask == 0:
            if cur_w > best_w:
                best_w = cur_w
                best_mask = cur_mask
            return
        if cur_w + _upper_bound(cand_mask) <= best_w + 1e-9:
            return
        lsb = cand_mask & -cand_mask
        v = lsb.bit_length() - 1
        _bnb(cand_mask & ~(adj_mask[v] | lsb), cur_w + w_arr[v], cur_mask | lsb)
        if adj_mask[v] & cand_mask:
            _bnb(cand_mask & ~lsb, cur_w, cur_mask)

    _bnb((1 << k) - 1, 0.0, 0)
    return [nodes_ord[i] for i in range(k) if best_mask & (1 << i)]


def solve_weighted_mis(
    G: nx.Graph,
    weights: dict[int, float],
    *,
    exact_limit: int = 45,
) -> list[int]:
    """Exact branch-and-bound weighted Maximum Independent Set per connected component.

    Guarantees 0 pairwise edges among selected nodes while avoiding single-linkage percolation loss.
    """
    selected: list[int] = []
    for comp in nx.connected_components(G):
        nodes = sorted(comp)
        if len(nodes) == 1:
            selected.append(nodes[0])
            continue
        if len(nodes) <= exact_limit:
            selected.extend(_solve_exact_mis_component(nodes, G, weights))
        else:
            rem = set(nodes)
            while rem:
                u = min(rem, key=lambda x: (sum(1 for nb in G.neighbors(x) if nb in rem), -weights[x], x))
                selected.append(u)
                rem.remove(u)
                for nb in list(G.neighbors(u)):
                    rem.discard(nb)

    sel_set = set(selected)
    for u in selected:
        for v in G.neighbors(u):
            if v in sel_set:
                raise RuntimeError(f"MIS invariant violated: edge ({u}, {v}) in selected set!")
    return sorted(selected)


def _tm_leaks(c1: np.ndarray, s1: str, c2: np.ndarray, s2: str) -> tuple[bool, str]:
    """Check whether two chains violate ``seq_id >= 0.30`` or length-ratio-guarded ``TM >= 0.50``."""
    sid = compute_sequence_identity(s1, s2)
    if sid >= 0.30:
        return True, f"seq={sid:.3f}"
    len_ratio = min(len(s1), len(s2)) / max(1, max(len(s1), len(s2)))
    tm_min = compute_tm_score(c1, c2, seq_a=s1, seq_b=s2, normalize="min")
    if tm_min < 0.50:
        return False, ""
    if len_ratio >= 0.50:
        return True, f"tm_min={tm_min:.3f},lr={len_ratio:.2f}"
    tm_avg = compute_tm_score(c1, c2, seq_a=s1, seq_b=s2, normalize="avg")
    if tm_avg >= 0.50:
        return True, f"tm_avg={tm_avg:.3f}"
    return False, ""


def _check_reference_worker(
    args: tuple[int, np.ndarray, str, list[tuple[str, np.ndarray, str]]],
) -> tuple[int, str | None]:
    idx, c, s, ref_feats = args
    for tid, tc, ts in ref_feats:
        leaked, reason = _tm_leaks(c, s, tc, ts)
        if leaked:
            return idx, f"{tid}:{reason}"
    return idx, None


def _audit_cross_tier_batch_worker(
    batch: list[tuple[str, str, np.ndarray, str, str, str, np.ndarray, str, float, float]],
) -> list[dict[str, Any]]:
    """Evaluate exact evalpipe.manifests cross-tier (seq_id, tm_score) for a batch of pairs."""
    rows: list[dict[str, Any]] = []
    for t_a, id_a, coords_a, seq_a, t_b, id_b, coords_b, seq_b, max_sid, max_tm in batch:
        sid = compute_sequence_identity(seq_a, seq_b)
        tm_min = compute_tm_score(coords_a, coords_b, seq_a=seq_a, seq_b=seq_b, normalize="min")
        tm_avg = compute_tm_score(coords_a, coords_b, seq_a=seq_a, seq_b=seq_b, normalize="avg")
        l_a, l_b = len(coords_a), len(coords_b)
        len_ratio = float(min(l_a, l_b)) / float(max(1, max(l_a, l_b)))
        tm_violation = (tm_avg >= max_tm) or (tm_min >= max_tm and len_ratio >= 0.50)
        tm_eff = tm_min if len_ratio >= 0.50 else tm_avg
        rows.append(
            {
                "tier_a": t_a,
                "target_a": id_a,
                "tier_b": t_b,
                "target_b": id_b,
                "seq_id": sid,
                "tm_eff": tm_eff,
                "tm_min": tm_min,
                "tm_avg": tm_avg,
                "len_ratio": len_ratio,
                "sid_viol": sid >= max_sid,
                "tm_viol": tm_violation,
            }
        )
    return rows


def _stamp_leakage_audit_provenance(
    audit: dict[str, Any],
    *,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Attach canonical top-level provenance fields to a leakage audit report dict."""
    ts = generated_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": LEAKAGE_AUDIT_SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "generated_utc": ts,
        **{k: v for k, v in audit.items() if k not in ("schema_version", "dataset_version", "generated_utc")},
    }


def parallel_audit_cross_tier_leakage(
    manifests_by_tier: dict[str, TierManifest],
    *,
    max_seq_id: float = 0.30,
    max_tm_score: float = 0.50,
    base_dir: Path = REPO_ROOT,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Parallelized exact equivalent of ``evalpipe.manifests.audit_cross_tier_leakage``."""
    tier_names = sorted(manifests_by_tier.keys())
    extracted: dict[tuple[str, str], tuple[np.ndarray, str]] = {}
    for tname in tier_names:
        for entry in manifests_by_tier[tname].entries:
            coords, seq, _ = extract_ca_and_sequence(base_dir / entry.apo_cif_path, chains=entry.apo_chains)
            extracted[(tname, entry.target_id)] = (coords, seq)

    tasks: list[tuple[str, str, np.ndarray, str, str, str, np.ndarray, str, float, float]] = []
    for idx_a in range(len(tier_names)):
        t_a = tier_names[idx_a]
        for idx_b in range(idx_a + 1, len(tier_names)):
            t_b = tier_names[idx_b]
            for ea in manifests_by_tier[t_a].entries:
                ca, sa = extracted[(t_a, ea.target_id)]
                for eb in manifests_by_tier[t_b].entries:
                    cb, sb = extracted[(t_b, eb.target_id)]
                    tasks.append((t_a, ea.target_id, ca, sa, t_b, eb.target_id, cb, sb, max_seq_id, max_tm_score))

    batches = [tasks[k : k + 5] for k in range(0, len(tasks), 5)]
    violations: list[dict[str, Any]] = []
    max_sid = 0.0
    max_tm = 0.0
    max_sid_pair: dict[str, Any] | None = None
    max_tm_pair: dict[str, Any] | None = None

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res_batch in ex.map(_audit_cross_tier_batch_worker, batches):
            for r in res_batch:
                pair_rec = {
                    "tier_a": r["tier_a"],
                    "target_a": r["target_a"],
                    "tier_b": r["tier_b"],
                    "target_b": r["target_b"],
                    "seq_id": round(r["seq_id"], 4),
                    "tm_score": round(r["tm_eff"], 4),
                    "tm_min": round(r["tm_min"], 4),
                    "tm_avg": round(r["tm_avg"], 4),
                    "len_ratio": round(r["len_ratio"], 4),
                }
                if r["seq_id"] > max_sid:
                    max_sid = r["seq_id"]
                    max_sid_pair = pair_rec
                if r["tm_eff"] > max_tm:
                    max_tm = r["tm_eff"]
                    max_tm_pair = pair_rec
                if r["sid_viol"] or r["tm_viol"]:
                    vrec = dict(pair_rec)
                    vrec["reason"] = (
                        "both" if (r["sid_viol"] and r["tm_viol"]) else ("seq_id" if r["sid_viol"] else "tm_score")
                    )
                    violations.append(vrec)

    return _stamp_leakage_audit_provenance(
        {
            "max_seq_id_threshold": max_seq_id,
            "max_tm_score_threshold": max_tm_score,
            "n_pairs_checked": len(tasks),
            "n_violations": len(violations),
            "passed": len(violations) == 0,
            "max_seq_id": round(max_sid, 4),
            "max_tm_score": round(max_tm, 4),
            "max_seq_id_pair": max_sid_pair,
            "max_tm_score_pair": max_tm_pair,
            "per_tier_counts": {t: len(manifests_by_tier[t].entries) for t in tier_names},
            "violations": violations,
        }
    )


def _check_pair_worker(
    args: list[tuple[int, int, np.ndarray, str, np.ndarray, str]],
) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for i, j, ci, si, cj, sj in args:
        leaked, _ = _tm_leaks(ci, si, cj, sj)
        if leaked:
            edges.append((i, j))
    return edges


def verify_rcsb_myosin_candidates() -> dict[str, dict[str, Any]]:
    """Live RCSB REST + GraphQL verification of Cardiac beta-Myosin structures."""
    candidates = ["9I8P", "31GZ", "9GZ2", "4DB1", "5N69", "8QYP"]
    report: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=20.0) as client:
        for pdb in candidates:
            r = client.get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}")
            entry_info: dict[str, Any] = {"http_status": r.status_code}
            if r.status_code == 200:
                d = r.json()
                entry_info["resolution_A"] = (d.get("rcsb_entry_info") or {}).get("resolution_combined", [None])[0]
                entry_info["methods"] = [e.get("method") for e in (d.get("exptl") or [])]
                entry_info["title"] = (d.get("struct") or {}).get("title", "")
                gql = client.post(
                    "https://data.rcsb.org/graphql",
                    json={
                        "query": (
                            '{ entry(entry_id: "'
                            + pdb
                            + '") { polymer_entities { rcsb_polymer_entity_container_identifiers '
                            "{ uniprot_ids auth_asym_ids } "
                            "entity_poly { rcsb_sample_sequence_length } } "
                            "nonpolymer_entities { nonpolymer_comp { chem_comp { id name } } } } }"
                        )
                    },
                ).json()
                ent = (gql.get("data") or {}).get("entry") or {}
                entry_info["uniprot_ids"] = sorted(
                    {
                        u
                        for pe in (ent.get("polymer_entities") or [])
                        for u in ((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
                    }
                )
                entry_info["ligands"] = [
                    ne["nonpolymer_comp"]["chem_comp"]["id"]
                    for ne in (ent.get("nonpolymer_entities") or [])
                    if ne.get("nonpolymer_comp")
                ]
            report[pdb] = entry_info
    return report


def build_tier3_manifest(
    *,
    now_utc: str | None = None,
    struct_dir: Path = STRUCT_DIR,
    tier3_dir: Path = TIER3_EXISTING_DIR,
    skip_rcsb_myosin_check: bool = False,
) -> tuple[TierManifest, dict[str, Any]]:
    """Build Tier 3 Challenge Targets + Dual-Reporting Controls (7 entries)."""
    timestamp = now_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    myosin_rcsb = {} if skip_rcsb_myosin_check else verify_rcsb_myosin_candidates()
    download_many_cifs(["9I8P", "9GZ2", "31GZ", "2G1T"], dest_dir=struct_dir, max_workers=4)

    entries: list[BenchmarkEntry] = []

    # 1. KRAS G12C Official: 4OBE (Chain B) -> 6OIM (MOV)
    p_4obe = tier3_dir / "pdb_00004obe.cif"
    p_6oim = tier3_dir / "pdb_00006oim.cif"
    _, _, kras_keys = extract_ca_and_sequence(p_4obe, ["B"])
    kras_gdp = extract_partner_contacts(p_4obe, ["B"], ligand_comps=["GDP"], cutoff=4.5)["residue_keys"]
    kras_mov_holo = extract_partner_contacts(p_6oim, ["A"], ligand_comps=["MOV"], cutoff=4.5)["residue_keys"]
    a_4obe = parse_cif_full(p_4obe, ["B"])["res_atoms"]
    a_6oim = parse_cif_full(p_6oim, ["A"])["res_atoms"]
    kras_mov_apo, _, kras_rmsd = map_holo_residues_to_apo_optimal(
        p_4obe, ["B"], p_6oim, ["A"], kras_mov_holo, a_4obe, a_6oim
    )
    distal_nums = {58, 59, 60, 61, 62, 63, 68, 69, 72, 95, 96, 99, 100, 103}
    kras_distal = [k for k in kras_mov_apo if int(k.split(":")[1]) in distal_nums]
    h_4obe = parse_mmcif_header(p_4obe)
    h_6oim = parse_mmcif_header(p_6oim)
    entries.append(
        BenchmarkEntry(
            target_id="KRAS_G12C_official",
            tier="tier3_challenge",
            stratum="cryptic",
            archetype="cryptic_rearranged",
            uniprot_id="P01116",
            apo_pdb="4OBE",
            apo_chains=["B"],
            apo_cif_path=rel_str(p_4obe),
            apo_resolution_A=h_4obe["resolution_A"],
            holo_pdb="6OIM",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_6oim),
            holo_resolution_A=h_6oim["resolution_A"],
            allosteric_ligand_comp="MOV",
            orthosteric_residues=kras_gdp,
            allosteric_residues=kras_mov_apo,
            allosteric_residues_distal=kras_distal,
            allosteric_sites=[kras_mov_apo] if kras_mov_apo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P01116",
            pocket_rmsd_A=kras_rmsd,
            n_residues_apo=len(kras_keys),
            is_control=False,
            scope_note=(
                "Official Challenge KRAS G12C pair (WT 4OBE Chain B -> G12C 6OIM MOV); "
                "dual-reports full 21-aa Sotorasib pocket and 14-aa strictly distal Switch-II core."
            ),
            notes=(
                f"GDP orthosteric contacts={len(kras_gdp)}, MOV full={len(kras_mov_apo)}, "
                f"distal Switch-II={len(kras_distal)}, pocket_rmsd={kras_rmsd} A."
            ),
        )
    )

    # 2. BCR-ABL1 Official: 1OPL (Chain A, 451 aa) -> 5MO4 (AY7)
    p_1opl = tier3_dir / "pdb_00001opl.cif"
    p_5mo4 = tier3_dir / "pdb_00005mo4.cif"
    _, _, abl_keys = extract_ca_and_sequence(p_1opl, ["A"])
    abl_p16 = extract_partner_contacts(p_1opl, ["A"], ligand_comps=["P16"], cutoff=4.5)["residue_keys"]
    abl_ay7_holo = extract_partner_contacts(p_5mo4, ["A"], ligand_comps=["AY7"], cutoff=4.5)["residue_keys"]
    a_1opl = parse_cif_full(p_1opl, ["A"])["res_atoms"]
    a_5mo4 = parse_cif_full(p_5mo4, ["A"])["res_atoms"]
    abl_ay7_apo, _, abl_rmsd = map_holo_residues_to_apo_optimal(
        p_1opl, ["A"], p_5mo4, ["A"], abl_ay7_holo, a_1opl, a_5mo4
    )
    h_1opl = parse_mmcif_header(p_1opl)
    h_5mo4 = parse_mmcif_header(p_5mo4)
    entries.append(
        BenchmarkEntry(
            target_id="BCR_ABL1_official",
            tier="tier3_challenge",
            stratum="preformed",
            archetype="large_multidomain",
            uniprot_id="P00519",
            apo_pdb="1OPL",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_1opl),
            apo_resolution_A=h_1opl["resolution_A"],
            holo_pdb="5MO4",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_5mo4),
            holo_resolution_A=h_5mo4["resolution_A"],
            allosteric_ligand_comp="AY7",
            orthosteric_residues=abl_p16,
            allosteric_residues=abl_ay7_apo,
            allosteric_residues_distal=abl_ay7_apo,
            allosteric_sites=[abl_ay7_apo] if abl_ay7_apo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P00519",
            pocket_rmsd_A=abl_rmsd,
            n_residues_apo=len(abl_keys),
            is_control=False,
            scope_note=(
                "Official Challenge BCR-ABL1 SH3-SH2-Kinase (1OPL Chain A, 451 aa, stripped of MYR/P16) -> 5MO4 AY7. "
                "SIFTS Isoform IB +19 AA offset (T315I = T334I). "
                "holo_memory_caveat: true — 1OPL has MYR bound in C-lobe pocket (16/20 AY7 contacts, "
                "alphaI-helix bent 108.52 deg vs 2G1T 25.62 deg); paired reporting with myristoyl-empty 2G1T is mandatory."
            ),
            notes=(
                "holo_memory_caveat=True (1OPL MYR-bound alphaI-helix bend 108.52 deg vs 2G1T 25.62 deg; "
                f"mandatory paired reporting with 2G1T); P16 ATP-site contacts={len(abl_p16)}, "
                f"AY7 myristoyl-pocket contacts={len(abl_ay7_apo)}, pocket_rmsd={abl_rmsd} A."
            ),
        )
    )

    # 2b. BCR-ABL1 Control (a): Truly myristoyl-empty apo (2G1T Chain D)
    p_2g1t = struct_dir / "pdb_00002g1t.cif"
    _, _, keys_2g1t = extract_ca_and_sequence(p_2g1t, ["D"])
    parsed_2g1t = parse_cif_full(p_2g1t, ["D"])
    a_2g1t = parsed_2g1t["res_atoms"]
    all_2g1t_ligs = sorted({comp for comp, _, _, _ in parsed_2g1t["hetatms"]})
    if "MYR" in all_2g1t_ligs or "AY7" in all_2g1t_ligs:
        raise RuntimeError(f"Unexpected allosteric ligand in 2G1T: {all_2g1t_ligs}")
    ortho_2g1t = extract_partner_contacts(p_2g1t, ["D"], ligand_comps=["112"], cutoff=4.5)["residue_keys"]
    allo_2g1t, _, rmsd_2g1t = map_holo_residues_to_apo_optimal(
        p_2g1t, ["D"], p_5mo4, ["A"], abl_ay7_holo, a_2g1t, a_5mo4
    )
    if rmsd_2g1t < 2.0:
        raise RuntimeError(f"Expected 2G1T cryptic pocket_rmsd >= 2.0 A, got {rmsd_2g1t}")
    h_2g1t = parse_mmcif_header(p_2g1t)
    entries.append(
        BenchmarkEntry(
            target_id="BCR_ABL1_control_empty_apo",
            tier="tier3_challenge",
            stratum="cryptic",
            archetype="compact_globular",
            uniprot_id="P00519",
            apo_pdb="2G1T",
            apo_chains=["D"],
            apo_cif_path=rel_str(p_2g1t),
            apo_resolution_A=h_2g1t["resolution_A"],
            holo_pdb="5MO4",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_5mo4),
            holo_resolution_A=h_5mo4["resolution_A"],
            allosteric_ligand_comp="AY7",
            orthosteric_residues=ortho_2g1t,
            allosteric_residues=allo_2g1t,
            allosteric_residues_distal=allo_2g1t,
            allosteric_sites=[allo_2g1t] if allo_2g1t else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P00519",
            pocket_rmsd_A=rmsd_2g1t,
            n_residues_apo=len(keys_2g1t),
            is_control=True,
            scope_note=(
                "Leakage-free truly myristoyl-empty apo human P00519 ABL1 kinase control "
                "(2G1T Chain D, 1.80 A X-ray, ZERO MYR/AY7 in C-lobe pocket, unbent alphaI-helix 25.62 deg, "
                "cryptic pocket_rmsd=2.593 A). Isoform IB +19 AA SIFTS offset applies."
            ),
            notes=(
                f"Verified 2G1T nonpolymer entities={all_2g1t_ligs} (zero C-lobe allosteric ligand); "
                f"orthosteric 112 contacts={len(ortho_2g1t)}, mapped AY7 pocket={len(allo_2g1t)}, "
                f"pocket_rmsd={rmsd_2g1t} A (cryptic)."
            ),
        )
    )

    # 2c. BCR-ABL1 Control (b): Kinase-domain-only (242-513) scope ablation on 1OPL
    kd_keys = [k for k in abl_keys if 242 <= int(k.split(":")[1]) <= 513]
    kd_ortho = [k for k in abl_p16 if 242 <= int(k.split(":")[1]) <= 513]
    kd_allo = [k for k in abl_ay7_apo if 242 <= int(k.split(":")[1]) <= 513]
    entries.append(
        BenchmarkEntry(
            target_id="BCR_ABL1_control_kinase_only",
            tier="tier3_challenge",
            stratum="preformed",
            archetype="compact_globular",
            uniprot_id="P00519",
            apo_pdb="1OPL",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_1opl),
            apo_resolution_A=h_1opl["resolution_A"],
            holo_pdb="5MO4",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_5mo4),
            holo_resolution_A=h_5mo4["resolution_A"],
            allosteric_ligand_comp="AY7",
            orthosteric_residues=kd_ortho,
            allosteric_residues=kd_allo,
            allosteric_residues_distal=kd_allo,
            allosteric_sites=[kd_allo] if kd_allo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P00519",
            pocket_rmsd_A=abl_rmsd,
            n_residues_apo=len(kd_keys),
            is_control=True,
            scope_note=(
                "Kinase-domain-only (auth_seq_id 242-513) scope ablation on 1OPL Chain A -> 5MO4 AY7; "
                "SIFTS Isoform IB +19 AA offset (T315I = T334I). "
                "holo_memory_caveat: true — inherits 1OPL MYR-bound alphaI-helix holo-memory; pair with 2G1T."
            ),
            notes=(
                f"holo_memory_caveat=True; kinase-domain slice 242-513 contains {len(kd_keys)} residues; "
                f"orthosteric={len(kd_ortho)}, allosteric={len(kd_allo)}."
            ),
        )
    )

    # 3. Cardiac beta-Myosin Official: 5TBY (Chain A motor 1-780, 775 aa, Tier R3 20 A EM) -> 6C1H
    p_5tby = tier3_dir / "pdb_00005tby.cif"
    p_6c1h = tier3_dir / "pdb_00006c1h.cif"
    _, _, keys_5tby_all = extract_ca_and_sequence(p_5tby, ["A"])
    keys_5tby_motor = [k for k in keys_5tby_all if int(k.split(":")[1]) <= 780]
    p_9i8p = struct_dir / "pdb_00009i8p.cif"
    p_9gz2 = struct_dir / "pdb_00009gz2.cif"
    ortho_9i8p = extract_partner_contacts(p_9i8p, ["A"], ligand_comps=["ADP", "VO4"], cutoff=4.5)["residue_keys"]
    xb2_9gz2_holo = extract_partner_contacts(p_9gz2, ["A"], ligand_comps=["XB2"], cutoff=4.5)["residue_keys"]
    a_5tby = parse_cif_full(p_5tby, ["A"])["res_atoms"]
    a_9i8p = parse_cif_full(p_9i8p, ["A"])["res_atoms"]
    a_9gz2 = parse_cif_full(p_9gz2, ["A"])["res_atoms"]
    ortho_5tby_mapped, _, _ = map_holo_residues_to_apo_optimal(p_5tby, ["A"], p_9i8p, ["A"], ortho_9i8p, a_5tby, a_9i8p)
    ortho_5tby = [k for k in ortho_5tby_mapped if int(k.split(":")[1]) <= 780]
    xb2_5tby_mapped, _, _ = map_holo_residues_to_apo_optimal(
        p_5tby, ["A"], p_9gz2, ["A"], xb2_9gz2_holo, a_5tby, a_9gz2
    )
    lit_relay_conv = {
        k for k in keys_5tby_motor if (480 <= int(k.split(":")[1]) <= 507) or (708 <= int(k.split(":")[1]) <= 725)
    }
    allo_5tby = sorted(set(xb2_5tby_mapped) | lit_relay_conv, key=lambda x: int(x.split(":")[1]))
    allo_5tby = [k for k in allo_5tby if int(k.split(":")[1]) <= 780 and k not in set(ortho_5tby)]
    h_5tby = parse_mmcif_header(p_5tby)
    h_6c1h = parse_mmcif_header(p_6c1h)
    entries.append(
        BenchmarkEntry(
            target_id="MYH7_official_5TBY",
            tier="tier3_challenge",
            stratum="cryptic",
            archetype="large_multidomain",
            uniprot_id="P12883",
            apo_pdb="5TBY",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_5tby),
            apo_resolution_A=h_5tby["resolution_A"],
            holo_pdb="6C1H",
            holo_chains=["P"],
            holo_cif_path=rel_str(p_6c1h),
            holo_resolution_A=h_6c1h["resolution_A"],
            allosteric_ligand_comp=None,
            orthosteric_residues=ortho_5tby,
            allosteric_residues=allo_5tby,
            allosteric_residues_distal=xb2_5tby_mapped,
            allosteric_sites=[allo_5tby] if allo_5tby else None,
            known_secondary_allosteric_residues=[],
            modulator_class=None,
            homolog_cluster="TIER3:P12883",
            pocket_rmsd_A=None,
            n_residues_apo=len(keys_5tby_motor),
            is_control=False,
            scope_note=(
                "Official Challenge Cardiac beta-Myosin motor domain "
                "(5TBY Chain A 1-780, 775 aa, 20.0 A EM Homology, Tier R3 C-alpha-only guardrail) "
                "-> 6C1H + converter/relay/XB2 sites."
            ),
            notes="DCA/DCC N/A on 5TBY->6C1H; paired mandatorily with Tier R1 atomic human P12883 control 9I8P->9GZ2.",
        )
    )

    # 3b. Cardiac beta-Myosin Control: Tier R1 atomic human P12883 (9I8P -> 9GZ2 XB2)
    _, _, keys_9i8p = extract_ca_and_sequence(p_9i8p, ["A"])
    xb2_9i8p_apo, _, rmsd_9i8p = map_holo_residues_to_apo_optimal(
        p_9i8p, ["A"], p_9gz2, ["A"], xb2_9gz2_holo, a_9i8p, a_9gz2
    )
    if rmsd_9i8p >= 2.0:
        raise RuntimeError(f"Expected 9I8P preformed PPS pocket_rmsd < 2.0 A, got {rmsd_9i8p}")
    h_9i8p = parse_mmcif_header(p_9i8p)
    h_9gz2 = parse_mmcif_header(p_9gz2)
    rcsb_summary = ", ".join(
        f"{pid}:HTTP{info['http_status']}(res={info.get('resolution_A')},U={info.get('uniprot_ids')})"
        for pid, info in myosin_rcsb.items()
    )
    entries.append(
        BenchmarkEntry(
            target_id="MYH7_control_atomic_9I8P",
            tier="tier3_challenge",
            stratum="preformed",
            archetype="large_multidomain",
            uniprot_id="P12883",
            apo_pdb="9I8P",
            apo_chains=["A"],
            apo_cif_path=rel_str(p_9i8p),
            apo_resolution_A=h_9i8p["resolution_A"],
            holo_pdb="9GZ2",
            holo_chains=["A"],
            holo_cif_path=rel_str(p_9gz2),
            holo_resolution_A=h_9gz2["resolution_A"],
            allosteric_ligand_comp="XB2",
            orthosteric_residues=ortho_9i8p,
            allosteric_residues=xb2_9i8p_apo,
            allosteric_residues_distal=xb2_9i8p_apo,
            allosteric_sites=[xb2_9i8p_apo] if xb2_9i8p_apo else None,
            known_secondary_allosteric_residues=[],
            modulator_class="synthetic_drug_like",
            homolog_cluster="TIER3:P12883",
            pocket_rmsd_A=rmsd_9i8p,
            n_residues_apo=len(keys_9i8p),
            is_control=True,
            scope_note=(
                "Tier R1 atomic human P12883 PPS control (preformed): drug-free pre-powerstroke 9I8P "
                "(2.60 A X-ray, MgADP.VO4) -> Mavacamten (XB2)-bound 9GZ2 (2.90 A Cryo-EM, exact <=4.5 A contacts, "
                "pocket_rmsd=1.812 A)."
            ),
            notes=(
                f"Live RCSB verification: {rcsb_summary}. Exact 9GZ2 XB2 <=4.5 A contacts ({len(xb2_9gz2_holo)}): "
                f"{xb2_9gz2_holo}; mapped to 9I8P ({len(xb2_9i8p_apo)}), pocket_rmsd={rmsd_9i8p} A (preformed PPS)."
            ),
        )
    )

    # 4. c-Myc / Max (Blind): 1NKP (Chains A+B, 171 aa) with locked pre-strip DNA F-J <= 4.5 A seed
    p_1nkp = tier3_dir / "pdb_00001nkp.cif"
    _, _, keys_1nkp = extract_ca_and_sequence(p_1nkp, ["A", "B"])
    dna_seed_1nkp = extract_partner_contacts(p_1nkp, ["A", "B"], partner_chains=["F", "G", "H", "J"], cutoff=4.5)[
        "residue_keys"
    ]
    h_1nkp = parse_mmcif_header(p_1nkp)
    entries.append(
        BenchmarkEntry(
            target_id="MYC_MAX_blind_1NKP",
            tier="tier3_challenge",
            stratum="blind",
            archetype="obligate_dimer_ppi",
            uniprot_id="P01106/P61244",
            apo_pdb="1NKP",
            apo_chains=["A", "B"],
            apo_cif_path=rel_str(p_1nkp),
            apo_resolution_A=h_1nkp["resolution_A"],
            holo_pdb=None,
            holo_chains=[],
            holo_cif_path=None,
            holo_resolution_A=None,
            allosteric_ligand_comp=None,
            orthosteric_residues=dna_seed_1nkp,
            allosteric_residues=[],
            allosteric_residues_distal=None,
            allosteric_sites=None,
            known_secondary_allosteric_residues=[],
            modulator_class=None,
            homolog_cluster="TIER3:P01106/P61244",
            pocket_rmsd_A=None,
            n_residues_apo=len(keys_1nkp),
            is_control=False,
            scope_note=(
                "Official Challenge Blind c-Myc/Max heterodimer (1NKP Chains A+B, 171 aa, stripped of E-box DNA F-J; "
                "SIFTS A:897-984->P01106, B:202-284->P61244)."
            ),
            notes=f"Locked pre-strip E-box DNA F-J <=4.5 A heavy-atom orthosteric seed ({len(dna_seed_1nkp)} residues).",
        )
    )

    manifest = TierManifest(
        tier="tier3_challenge",
        version="1.0",
        created_utc=timestamp,
        n_entries=len(entries),
        entries=entries,
    )
    return manifest, myosin_rcsb


def compute_secondary_allosteric_residues(
    cand: dict[str, Any],
    apo_path: Path,
    asd_holos_by_uniprot: dict[str, list[tuple[str, str]]],
    *,
    holo_search_dirs: tuple[Path, ...] = (STRUCT_DIR,),
    max_holos_per_target: int = 8,
) -> list[str]:
    """Gate 8: Symmetrized LIGYSIS-style multi-holo aggregation of secondary allosteric residues."""
    u = cand["uniprot_id"]
    primary_set = set(cand["allosteric_residues"])
    ortho_set = set(cand["orthosteric_residues"])
    other_holos = asd_holos_by_uniprot.get(u, [])
    if len(other_holos) <= 1:
        return []

    apo_chains = list(cand["apo_chains"])
    apo_parsed = parse_cif_full(apo_path, chains=apo_chains)
    apo_atoms = apo_parsed["res_atoms"]
    sec_res: set[str] = set()
    checked = 0
    for hpdb, hlig in other_holos:
        if (
            hpdb.upper() == str(cand["holo_pdb"]).upper()
            and hlig.upper() == str(cand["allosteric_ligand_comp"]).upper()
        ):
            continue
        ok_lig, _ = check_ligand_purity(hlig)
        if not ok_lig:
            continue
        hpath: Path | None = None
        for fname in (f"pdb_0000{hpdb.lower()}_asm1.cif", f"pdb_0000{hpdb.lower()}.cif"):
            for d in holo_search_dirs:
                p = d / fname
                if p.exists() and p.stat().st_size > 1000:
                    hpath = p
                    break
            if hpath is not None:
                break
        if hpath is None:
            continue
        checked += 1
        if checked > max_holos_per_target:
            break
        try:
            hparsed = parse_cif_full(hpath, chains=None)
            hatoms = hparsed["res_atoms"]
            h_chs = hparsed["all_protein_chains"]
            if not h_chs:
                continue
            insts = extract_holo_ligand_instances(hatoms, hparsed["hetatms"], hlig, cutoff=4.5)
            if not insts:
                continue
            mapped_info = map_holo_site_symmetrically(
                apo_path,
                apo_chains,
                hpath,
                h_chs,
                insts,
                apo_atoms,
                hatoms,
                min_seq_id=0.70,
            )
            mset = set(mapped_info["mapped_residues"])
            if len(mset) < 4 or (mset & ortho_set):
                continue
            jacc = len(mset & primary_set) / max(1, len(mset | primary_set))
            if jacc < 0.30:
                sec_res.update(mset - primary_set)
        except Exception:
            continue
    return sorted(sec_res, key=lambda k: _parse_res_key(k) or (k, 0, ""))


def _to_primary_benchmark_entry(it: dict[str, Any], tier_name: str) -> BenchmarkEntry:
    """Convert a verified candidate dictionary into a locked ``BenchmarkEntry``."""
    if len(it["apo_chains"]) >= 2:
        arch = "obligate_dimer_ppi"
    elif it["n_residues_apo"] >= 450:
        arch = "large_multidomain"
    elif it["stratum"] == "cryptic":
        arch = "cryptic_rearranged"
    else:
        arch = "compact_globular"
    method_tag = "Cryo-EM" if it.get("is_cryoem") else "X-ray"
    res_tier = "R2" if (it.get("is_cryoem") and (it["apo_resolution_A"] or 0.0) > 3.5) else "R1"
    src_tag = it.get("source_db", "ASD2023")
    extra_caveat = f" {it['holo_resolution_caveat']}" if it.get("holo_resolution_caveat") else ""
    return BenchmarkEntry(
        target_id=it["target_id"],
        tier=tier_name,  # type: ignore[arg-type]
        stratum=it["stratum"],  # type: ignore[arg-type]
        archetype=arch,  # type: ignore[arg-type]
        uniprot_id=it["uniprot_id"],
        apo_pdb=it["apo_pdb"],
        apo_chains=it["apo_chains"],
        apo_cif_path=it["apo_cif_path"],
        apo_resolution_A=round(float(it["apo_resolution_A"]), 3),
        holo_pdb=it["holo_pdb"],
        holo_chains=it["holo_chains"],
        holo_cif_path=it["holo_cif_path"],
        holo_resolution_A=round(float(it["holo_resolution_A"]), 3) if it.get("holo_resolution_A") else None,
        allosteric_ligand_comp=it["allosteric_ligand_comp"],
        orthosteric_residues=it["orthosteric_residues"],
        allosteric_residues=it["allosteric_residues"],
        allosteric_residues_distal=it["allosteric_residues"],
        allosteric_sites=it["allosteric_sites"],
        known_secondary_allosteric_residues=it["known_secondary_allosteric_residues"],
        modulator_class=it["modulator_class"],  # type: ignore[arg-type]
        homolog_cluster=it["homolog_cluster"],
        pocket_rmsd_A=it["pocket_rmsd_A"],
        n_residues_apo=it["n_residues_apo"],
        is_control=False,
        scope_note=(
            f"v{MANIFEST_VERSION} Tier {res_tier} ({method_tag}) 8-Gate verified allosteric pair "
            f"({src_tag}; {it['target_gene']}: {it['modulator_name']}; "
            f"modulator_class={it['modulator_class']}; RCSB Assembly 1={it['oligomeric_state']}).{extra_caveat}"
        ),
        notes=(
            f"ortho={it['ortho_pdb']}({it['ortho_lig']}, n={len(it['orthosteric_residues'])}); "
            f"allo={it['holo_pdb']}({it['allosteric_ligand_comp']}, n={len(it['allosteric_residues'])}, "
            f"sites={len(it['allosteric_sites'])}); "
            f"sec_allo_n={len(it['known_secondary_allosteric_residues'])}; "
            f"min_heavy={it['min_heavy_A']} A, per_subunit_centroid={it['centroid_dist_A']} A, "
            f"Kabsch_RMSD={it['pocket_rmsd_A']} A; cluster={it['homolog_cluster']}."
        ),
    )


def _check_holo_catalytic_ligand_in_ortho(
    apo_path: Path,
    apo_chains: list[str],
    apo_atoms: dict[str, dict[str, np.ndarray]],
    holo_path: Path | None,
    holo_chains: list[str],
    allo_lig_comp: str | None,
    ortho_keys: list[str],
) -> bool:
    """Return True if a catalytic NTP/cofactor modulator ALSO binds the orthosteric site in holo_pdb."""
    if not allo_lig_comp or allo_lig_comp.strip().upper() not in CATALYTIC_COFACTORS:
        return False
    if holo_path is None or not holo_path.exists() or not ortho_keys or not apo_atoms:
        return False
    holo_all = parse_cif_full(holo_path, None)
    holo_sub = parse_cif_full(holo_path, holo_chains) if holo_chains else holo_all
    insts = extract_holo_ligand_instances(
        holo_sub["res_atoms"],
        holo_all["hetatms"],
        allo_lig_comp,
        cutoff=4.5,
        covale_links=holo_all.get("covale_het_links"),
    )
    if not insts:
        return False
    ortho_set = set(ortho_keys)
    for inst in insts:
        mapped, _, _ = map_holo_residues_to_apo_optimal(
            apo_path,
            apo_chains,
            holo_path,
            holo_chains or holo_all["all_protein_chains"],
            inst["contacts"],
            apo_atoms,
            holo_sub["res_atoms"],
        )
        if len(set(mapped) & ortho_set) >= 3:
            return True
    return False


def _enforce_candidate_gates(
    cand: dict[str, Any],
    apo_path: Path,
    *,
    holo_path: Path | None = None,
    rcsb_meta: dict[str, dict[str, Any]] | None = None,
    up_annots: dict[str, dict[str, Any]] | None = None,
    struct_dir: Path,
    search_dirs: tuple[Path, ...],
    allow_download: bool,
) -> tuple[bool, str]:
    """Final hard 8-Gate + Root-Cause Gate (G-E1B..G-E5B) verification prior to MIS and locking."""
    if cand["uniprot_id"] in NON_ALLOSTERIC_CARRIER_UNIPROTS:
        return False, "G-E1_NON_ALLOSTERIC_CARRIER"
    if cand["uniprot_id"] in TIER3_UNIPROTS:
        return False, "G-E7_TIER3_UNIPROT"

    apo_meta = (rcsb_meta or {}).get(str(cand["apo_pdb"]).upper())
    holo_meta = (rcsb_meta or {}).get(str(cand["holo_pdb"]).upper()) if cand.get("holo_pdb") else None
    raw_ortho_pdb = str(cand.get("ortho_pdb") or "").strip().upper()
    ortho_pdb_id = raw_ortho_pdb if re.fullmatch(r"[0-9][A-Z0-9]{3}", raw_ortho_pdb) else None
    ortho_meta = (rcsb_meta or {}).get(ortho_pdb_id) if ortho_pdb_id else None
    up_info = (up_annots or {}).get(cand["uniprot_id"], {})

    # G-E1 ligand & orthosteric integrity (prefer live RCSB chem_comp_meta when available)
    cc_meta = _extract_chem_comp_meta(holo_meta, cand["allosteric_ligand_comp"]) or cand.get("ligand_chem_meta")
    ok_lig, reason_lig = check_ligand_purity(
        cand["allosteric_ligand_comp"],
        cc_meta,
    )
    if not ok_lig:
        return False, reason_lig

    cat_nums = set(cand.get("catalytic_seq_nums") or []) | set(up_info.get("active_site_nums") or ())
    ok_ortho, reason_ortho = check_orthosteric_integrity(
        cand["orthosteric_residues"],
        cand["allosteric_residues"],
        catalytic_seq_nums=cat_nums,
        ortho_lig_comp=cand.get("ortho_lig"),
        min_ortho_residues=5,
    )
    if not ok_ortho:
        return False, reason_ortho

    # G-E4 resolution check (with documented allowlist for corroborated R2 holo)
    apo_res = cand.get("apo_resolution_A")
    holo_res = cand.get("holo_resolution_A")
    is_cryo = bool(cand.get("is_cryoem", False))
    if apo_res is None or apo_res > (3.5 if is_cryo else 2.8):
        return False, f"G-E4_APO_RES({apo_res})"
    if holo_res is not None and holo_res > 3.5 and cand["target_id"] not in CORROBORATED_R2_HOLO_ALLOWLIST:
        return False, f"G-E4_HOLO_RES({holo_res})"

    # G-E5 assembly size cap <= 2,200 aa
    apo_parsed = parse_cif_full(apo_path, chains=list(cand["apo_chains"]))
    apo_atoms = apo_parsed["res_atoms"]
    n_res_actual = len(apo_atoms)
    if n_res_actual == 0 or n_res_actual > MAX_ASSEMBLY_RESIDUES:
        return False, f"G-E5_SIZE({n_res_actual}>{MAX_ASSEMBLY_RESIDUES})"
    cand["n_residues_apo"] = n_res_actual

    # G-E1B..G-E4B root-cause gates (unified symmetrically with --dry-run; zero split-brain!)
    if apo_meta is not None:
        holo_ortho_ov = _check_holo_catalytic_ligand_in_ortho(
            apo_path,
            list(cand["apo_chains"]),
            apo_atoms,
            holo_path,
            list(cand.get("holo_chains") or []),
            cand["allosteric_ligand_comp"],
            list(cand["orthosteric_residues"]),
        )
        ok_1b, r_1b = check_peer_reviewed_and_non_catalytic(
            apo_meta,
            holo_meta,
            ortho_meta=ortho_meta,
            require_ortho_peer_reviewed=ortho_pdb_id is not None,
            allo_keys=list(cand["allosteric_residues"]),
            allo_lig_comp=cand["allosteric_ligand_comp"],
            uniprot_active_site_nums=set(up_info.get("active_site_nums") or ()),
            mcsa_catalytic_nums=set(cand.get("catalytic_seq_nums") or ()),
            holo_ortho_lig_overlap=holo_ortho_ov,
            require_holo=True,
        )
        if not ok_1b:
            return False, r_1b

        apo_au_cif: Path | None = apo_path
        if apo_path.name.endswith("_asm1.cif"):
            cand_au = apo_path.with_name(apo_path.name.replace("_asm1.cif", ".cif"))
            if cand_au.exists():
                apo_au_cif = cand_au
            else:
                apo_au_cif = None
                for sd in (struct_dir, *search_dirs):
                    p = sd / f"pdb_0000{str(cand['apo_pdb']).lower()}.cif"
                    if p.exists():
                        apo_au_cif = p
                        break

        ok_2b, r_2b = check_wt_apo_and_ligand_free_chains(
            apo_meta,
            apo_atoms,
            list(cand["apo_chains"]),
            cand["uniprot_id"],
            list(cand["allosteric_residues"]),
            apo_au_cif=apo_au_cif,
            apo_hetatms=apo_parsed["hetatms"],
            apo_covale_links=apo_parsed.get("covale_het_links"),
            uniprot_sequence=str(up_info.get("sequence") or ""),
            uniprot_description=str(up_info.get("protein_description") or ""),
            max_internal_mutations=1,
            is_rigid_negative=False,
        )
        if not ok_2b:
            return False, r_2b

        obs_nums = [p[1] for k in apo_atoms if (p := _parse_res_key(k)) is not None]
        obs_rng = (min(obs_nums), max(obs_nums)) if obs_nums else None
        ok_3b, r_3b = check_soluble_domain_tm_zero(
            list(up_info.get("tm_spans") or ()),
            apo_meta,
            cand["uniprot_id"],
            obs_res_range=obs_rng,
        )
        if not ok_3b:
            return False, r_3b

        ok_4b, r_4b = check_stoichiometry_parity_and_asm1(
            apo_meta,
            list(cand["apo_chains"]),
            holo_meta=holo_meta,
            holo_chains=list(cand.get("holo_chains") or []),
            is_rigid_negative=False,
        )
        if not ok_4b:
            return False, r_4b

    # G-E2 strict zero-cosolvent & zero-nucleic-acid cleanliness (<= 4.5 A)
    ge2_hits = check_apo_pocket_cleanliness(
        apo_atoms,
        apo_parsed["hetatms"],
        cand["allosteric_residues"],
        cutoff=4.5,
        drug_cutoff=5.0,
        nucleic_atoms=apo_parsed["nucleic_atoms"],
    )
    if ge2_hits:
        return False, f"G-E2_CONTAMINANT({ge2_hits[:4]})"

    # G-E3 AU-projected loop & stubbed side-chain completeness
    unobs = load_au_unobs_residues(
        apo_path,
        cand["apo_pdb"],
        struct_dir=struct_dir,
        search_dirs=search_dirs,
        allow_download=allow_download,
    )
    ge3 = check_apo_loop_and_sidechain_completeness(
        apo_atoms,
        apo_parsed["res_comp"],
        unobs,
        cand["allosteric_residues"],
        list(cand["apo_chains"]),
        flank_cutoff=5.0,
        min_loop_len=3,
        max_stubbed=1,
    )
    if not ge3["passed"]:
        return (
            False,
            f"G-E3_FAIL(miss={len(ge3['missing_in_allo'])},"
            f"loops={len(ge3['flanking_loops_5A'])},stub={len(ge3['stubbed_sidechains'])})",
        )

    # Preserve exact per-ligand-instance sites when provided;
    # fall back to spatial clustering only if allosteric_sites is absent.
    existing_sites = cand.get("allosteric_sites")
    if isinstance(existing_sites, list) and existing_sites and all(isinstance(s, list) and s for s in existing_sites):
        unified_sites = existing_sites
    else:
        unified_sites = cluster_residues_spatial(apo_atoms, cand["allosteric_residues"], cutoff=8.0)
    if not unified_sites:
        return False, "G-E5_NO_SITES"
    cand["allosteric_sites"] = unified_sites

    min_heavy, per_sub_centroid = compute_3d_separation(
        apo_atoms,
        cand["orthosteric_residues"],
        cand["allosteric_residues"],
        allo_sites=unified_sites,
    )
    if min_heavy < 6.0 or per_sub_centroid < 10.0:
        return False, f"G-E1_DIST(min_heavy={min_heavy},centroid={per_sub_centroid})"
    cand["min_heavy_A"] = min_heavy
    cand["centroid_dist_A"] = per_sub_centroid

    # Honest modulator_class
    cand["modulator_class"] = classify_modulator_class(
        cand["allosteric_ligand_comp"],
        cand.get("modulator_name", ""),
    )
    return True, "OK"


def build_manifests(
    *,
    candidate_pool_path: Path,
    rigid_negatives_paths: list[Path],
    output_dir: Path = BENCH_DIR,
    struct_dir: Path = STRUCT_DIR,
    cif_search_dirs: tuple[Path, ...] = (),
    asd_holo_index_path: Path | None = None,
    max_rigid_negatives: int = 14,
    max_workers: int = 8,
    allow_download: bool = True,
    skip_rcsb_myosin_check: bool = False,
    preserve_tier3_verbatim: bool = True,
    inherit_uniprot_caths: bool = True,
    min_pooled_primary: int = 50,
    min_cryptic_per_split: int = 8,
) -> dict[str, TierManifest]:
    """Run the complete 8-Gate hourglass manifest builder, weighted MIS deduplication, and SHA-256 lock.

    Holdout Privacy: NEVER prints individual ``tier2_holdout`` or ``tier3_challenge`` target IDs
    to stdout/stderr — reports ONLY aggregate counts, stratum balances, and leakage summaries.
    """
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)
    struct_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Tier 3 Challenge Manifest (7 entries — retained verbatim by default)
    existing_t3_path = BENCH_DIR / "tier3_challenge.json"
    existing_t3_raw: str | None = None
    myosin_rcsb: dict[str, Any] = {}
    if preserve_tier3_verbatim and existing_t3_path.exists():
        print("=== Step 1: Preserving Tier 3 Challenge Manifest Verbatim (7 entries) ===")
        existing_t3_raw = existing_t3_path.read_text(encoding="utf-8")
        tier3_manifest = load_manifest(existing_t3_path)
    else:
        print("=== Step 1: Building Tier 3 Challenge Manifest (7 entries) ===")
        tier3_manifest, myosin_rcsb = build_tier3_manifest(
            now_utc=now_utc,
            struct_dir=struct_dir,
            skip_rcsb_myosin_check=skip_rcsb_myosin_check,
        )

    t3_feats: list[tuple[str, np.ndarray, str]] = []
    for e in tier3_manifest.entries:
        c, s, _ = extract_ca_and_sequence(REPO_ROOT / e.apo_cif_path, e.apo_chains)
        t3_feats.append((e.target_id, c, s))

    # Fetch UniProt-inherited CATH + Pfam for Tier 3 so NO remote-homolog kinase/GTPase/myosin leaks
    t3_superfamilies: set[str] = set()
    if inherit_uniprot_caths:
        t3_sf_map = fetch_uniprot_inherited_superfamilies(sorted(TIER3_UNIPROTS), max_workers=5)
        for sf_dict in t3_sf_map.values():
            t3_superfamilies.update(sf_dict["caths"])
            t3_superfamilies.update(sf_dict["pfams"])
    # Always include known Tier 3 core superfamilies as offline fallback
    t3_superfamilies.update(
        {
            "3.40.50.300",  # P-loop NTPase (KRAS, Myosin)
            "3.30.200.20",  # Protein kinase N-lobe (ABL1)
            "1.10.510.10",  # Protein kinase C-lobe (ABL1)
            "2.30.30.40",  # SH3 (ABL1)
            "3.30.505.10",  # SH2 (ABL1)
            "PF00069",  # Pkinase (ABL1)
            "PF07714",  # PK_Tyr_Ser-Thr (ABL1)
            "PF00071",  # Ras (KRAS)
            "PF00063",  # Myosin_head (MYH7)
            "PF00010",  # HLH (MYC/MAX)
            "PF00018",  # SH3_1 (ABL1)
            "PF00017",  # SH2 (ABL1)
        }
    )

    # Step 2: Load candidate pool, enforce ALL 8-Gate checks, inherit UniProt CATH/Pfam
    print("\n=== Step 2: Hard 8-Gate Re-Verification & Tier 3 Exclusion ===")
    pool: list[dict[str, Any]] = json.loads(candidate_pool_path.read_text(encoding="utf-8"))

    asd_holos_by_uniprot: dict[str, list[tuple[str, str]]] = {}
    if asd_holo_index_path is not None and asd_holo_index_path.exists():
        raw_index = json.loads(asd_holo_index_path.read_text(encoding="utf-8"))
        for u, pairs in raw_index.items():
            asd_holos_by_uniprot[u] = [(str(p[0]), str(p[1])) for p in pairs]

    # Inherit UniProt-level CATH & Pfam across all candidate UniProts
    if inherit_uniprot_caths:
        u_need = [c["uniprot_id"] for c in pool if not c.get("cath_inherited")]
        if u_need:
            inherited = fetch_uniprot_inherited_superfamilies(u_need, max_workers=max_workers)
            for c in pool:
                inf = inherited.get(c["uniprot_id"])
                if inf:
                    c["cath_chain"] = sorted(set(c.get("cath_chain") or []) | set(inf["caths"]))
                    c["pfam_chain"] = sorted(set(c.get("pfam_chain") or []) | set(inf["pfams"]))
                    c["cath_inherited"] = True

    # Fetch live RCSB + UniProt metadata once for ALL candidates (root-cause gates G-E1B..G-E4B)
    pool_pdbs = sorted(
        {
            str(p).upper()
            for c in pool
            for p in (c.get("apo_pdb"), c.get("holo_pdb"), c.get("ortho_pdb"))
            if p and re.fullmatch(r"[0-9][A-Za-z0-9]{3}", str(p).strip())
        }
    )
    pool_uniprots = sorted(
        {str(c["uniprot_id"]) for c in pool if c.get("uniprot_id") and "/" not in str(c["uniprot_id"])}
    )
    pool_rcsb_meta = fetch_rcsb_entry_metadata(pool_pdbs)
    pool_up_annots = fetch_uniprot_domain_annotations(pool_uniprots)

    prepared: list[dict[str, Any]] = []
    gate_rejects: dict[str, int] = {}
    for cand in pool:
        # Check Tier 3 CATH/Pfam superfamily exclusion first
        c_sfs = set(cand.get("cath_chain") or []) | set(cand.get("pfam_chain") or [])
        if c_sfs & t3_superfamilies:
            gate_rejects["G-E7_TIER3_SUPERFAMILY"] = gate_rejects.get("G-E7_TIER3_SUPERFAMILY", 0) + 1
            continue

        is_asm1 = bool(cand.get("uses_assembly1_cif", False))
        holo_is_asm1 = bool(cand.get("holo_uses_assembly1_cif", False))
        apo_path = ensure_cif_in_structures(
            cand["apo_pdb"],
            is_asm1=is_asm1,
            struct_dir=struct_dir,
            search_dirs=cif_search_dirs,
            allow_download=allow_download,
        )
        holo_path = ensure_cif_in_structures(
            cand["holo_pdb"],
            is_asm1=holo_is_asm1,
            struct_dir=struct_dir,
            search_dirs=cif_search_dirs,
            allow_download=allow_download,
        )
        ok_gate, reason = _enforce_candidate_gates(
            cand,
            apo_path,
            holo_path=holo_path,
            rcsb_meta=pool_rcsb_meta,
            up_annots=pool_up_annots,
            struct_dir=struct_dir,
            search_dirs=cif_search_dirs,
            allow_download=allow_download,
        )
        if not ok_gate:
            code = reason.split("(", 1)[0]
            gate_rejects[code] = gate_rejects.get(code, 0) + 1
            continue

        coords, seq, _ = extract_ca_and_sequence(apo_path, list(cand["apo_chains"]))
        coords0, seq0, _ = extract_ca_and_sequence(apo_path, [cand["apo_chains"][0]])
        cand["apo_cif_path"] = rel_str(apo_path)
        cand["holo_cif_path"] = rel_str(holo_path)
        cand["coords_apo"] = coords
        cand["seq_apo"] = seq
        cand["coords_ch0"] = coords0
        cand["seq_ch0"] = seq0
        prepared.append(cand)

    print(f"8-Gate re-verification passed: {len(prepared)} / {len(pool)} (rejects={gate_rejects})")

    t3_clean: list[dict[str, Any]] = []
    n_t3_seqtm_leaks = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        tasks_full = [(i, x["coords_apo"], x["seq_apo"], t3_feats) for i, x in enumerate(prepared)]
        tasks_ch0 = [(i, x["coords_ch0"], x["seq_ch0"], t3_feats) for i, x in enumerate(prepared)]
        leaks_full = dict(ex.map(_check_reference_worker, tasks_full))
        leaks_ch0 = dict(ex.map(_check_reference_worker, tasks_ch0))
        for i, x in enumerate(prepared):
            lk = leaks_full[i] or leaks_ch0[i]
            if lk is None:
                t3_clean.append(x)
            else:
                n_t3_seqtm_leaks += 1
    print(
        f"Tier-3-clean pristine candidates: {len(t3_clean)} / {len(prepared)} (seq/TM Tier3 excludes={n_t3_seqtm_leaks})"
    )

    # Step 3: Gate 6 exact pairwise superfamily + seq/TM conflict graph -> Weighted MIS
    n = len(t3_clean)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        sfi = set(t3_clean[i].get("cath_chain") or []) | set(t3_clean[i].get("pfam_chain") or [])
        sfi.add(f"UNIPROT:{t3_clean[i]['uniprot_id']}")
        for j in range(i + 1, n):
            sfj = set(t3_clean[j].get("cath_chain") or []) | set(t3_clean[j].get("pfam_chain") or [])
            sfj.add(f"UNIPROT:{t3_clean[j]['uniprot_id']}")
            if sfi & sfj:
                G.add_edge(i, j)

    # Check chain-0 seq_id/TM-score for all non-adjacent pairs (and full assembly only when heteromeric)
    pairs_ch0 = [
        (i, j, t3_clean[i]["coords_ch0"], t3_clean[i]["seq_ch0"], t3_clean[j]["coords_ch0"], t3_clean[j]["seq_ch0"])
        for i in range(n)
        for j in range(i + 1, n)
        if not G.has_edge(i, j)
    ]
    batches0 = [pairs_ch0[k : k + 30] for k in range(0, len(pairs_ch0), 30)]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for elist in ex.map(_check_pair_worker, batches0):
            for i, j in elist:
                G.add_edge(i, j)

    is_hetero = ["hetero" in str(x.get("oligomeric_state") or "").lower() for x in t3_clean]
    pairs_full = [
        (i, j, t3_clean[i]["coords_apo"], t3_clean[i]["seq_apo"], t3_clean[j]["coords_apo"], t3_clean[j]["seq_apo"])
        for i in range(n)
        for j in range(i + 1, n)
        if not G.has_edge(i, j) and (is_hetero[i] or is_hetero[j])
    ]
    if pairs_full:
        batches_full = [pairs_full[k : k + 20] for k in range(0, len(pairs_full), 20)]
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for elist in ex.map(_check_pair_worker, batches_full):
                for i, j in elist:
                    G.add_edge(i, j)

    # Weighted MIS: maximize superfamily-unique cardinality first (base=1000),
    # then prioritize cryptic, Cryo-EM R1, synthetic drug-like, compact size, and resolution
    mis_weights: dict[int, float] = {}
    for i, x in enumerate(t3_clean):
        w = 1000.0
        if x["stratum"] == "cryptic":
            w += 60.0
        if x.get("is_cryoem"):
            w += 35.0
        if x["modulator_class"] == "synthetic_drug_like":
            w += 10.0
        if x["n_residues_apo"] <= 1500:
            w += 5.0
        res_bonus = max(0.0, 4.0 - float(x.get("apo_resolution_A") or 3.5))
        w += res_bonus
        mis_weights[i] = w

    n_cc = nx.number_connected_components(G)
    sel_indices = solve_weighted_mis(G, mis_weights)
    print(f"Weighted MIS superfamily deduplication: {len(sel_indices)} selected (vs {n_cc} connected components)")

    selected: list[dict[str, Any]] = []
    for idx in sel_indices:
        best = t3_clean[idx]
        sf_label = (best.get("cath_chain") or best.get("pfam_chain") or [f"UNIPROT:{best['uniprot_id']}"])[0]
        best["homolog_cluster"] = sf_label
        selected.append(best)

    # Check yield escalation trigger BEFORE writing locked manifests
    n_pooled = len(selected)
    n_cry_pooled = sum(1 for x in selected if x["stratum"] == "cryptic")
    if n_pooled < min_pooled_primary or (n_cry_pooled // 2) < min_cryptic_per_split:
        raise RuntimeError(
            f"ESCALATION TRIGGER: primary yield below threshold "
            f"(pooled={n_pooled} < {min_pooled_primary} or cryptic_per_split={n_cry_pooled // 2} < {min_cryptic_per_split}). "
            "Refusing to overwrite manifests."
        )

    # Gate 8: Symmetrized secondary allosteric site masking
    print("\n=== Step 3: Computing Symmetrized LIGYSIS-Style Secondary Allosteric Masks (Gate 8) ===")
    holo_dirs = (struct_dir, *cif_search_dirs)
    for x in selected:
        if asd_holos_by_uniprot:
            x["known_secondary_allosteric_residues"] = compute_secondary_allosteric_residues(
                x, REPO_ROOT / x["apo_cif_path"], asd_holos_by_uniprot, holo_search_dirs=holo_dirs
            )
        else:
            x.setdefault("known_secondary_allosteric_residues", [])

    # Gate 7: Deterministic 50/50 stratified 2-way split (tier1_dev vs. tier2_holdout)
    selected.sort(
        key=lambda x: (
            x["stratum"],
            0 if x.get("is_cryoem") else 1,
            x["modulator_class"],
            len(x["apo_chains"]) > 1,
            x["n_residues_apo"],
            x["target_id"],
        )
    )
    dev_items = [x for idx, x in enumerate(selected) if idx % 2 == 0]
    hold_items = [x for idx, x in enumerate(selected) if idx % 2 == 1]

    dev_entries = sorted(
        [_to_primary_benchmark_entry(it, "tier1_dev") for it in dev_items],
        key=lambda e: (e.stratum, e.target_id),
    )
    hold_entries = sorted(
        [_to_primary_benchmark_entry(it, "tier2_holdout") for it in hold_items],
        key=lambda e: (e.stratum, e.target_id),
    )
    tier1_manifest = TierManifest(
        tier="tier1_dev",
        version=MANIFEST_VERSION,
        created_utc=now_utc,
        n_entries=len(dev_entries),
        entries=dev_entries,
    )
    tier2_manifest = TierManifest(
        tier="tier2_holdout",
        version=MANIFEST_VERSION,
        created_utc=now_utc,
        n_entries=len(hold_entries),
        entries=hold_entries,
    )

    # Step 4: Size-Matched Auxiliary Rigid Non-Allosteric Negatives (monomers + oligomers!)
    print("\n=== Step 4: Building Size-Matched aux_rigid_negatives.json ===")
    neg_pool: list[dict[str, Any]] = []
    seen_neg_u: set[str] = set()
    for p in rigid_negatives_paths:
        if p.exists():
            for rec in json.loads(p.read_text(encoding="utf-8")):
                if rec["uniprot_id"] not in seen_neg_u:
                    seen_neg_u.add(rec["uniprot_id"])
                    neg_pool.append(rec)

    # Inherit UniProt CATH/Pfam for all rigid negatives too
    if inherit_uniprot_caths and neg_pool:
        neg_u_need = [r["uniprot_id"] for r in neg_pool if not r.get("cath_inherited")]
        if neg_u_need:
            neg_inh = fetch_uniprot_inherited_superfamilies(neg_u_need, max_workers=max_workers)
            for r in neg_pool:
                inf = neg_inh.get(r["uniprot_id"])
                if inf:
                    r["cath_chain"] = sorted(set(r.get("cath_chain") or []) | set(inf["caths"]))
                    r["pfam_chain"] = sorted(set(r.get("pfam_chain") or []) | set(inf["pfams"]))
                    r["cath_inherited"] = True

    # Prioritize explicit priority_rank (e.g. retained clean + large oligomers first), then BioLiP distal, RMSD, res
    neg_pool.sort(
        key=lambda x: (
            int(x.get("priority_rank", 10)),
            int(x.get("n_biolip_distal_ligs", 0)),
            float(x["median_global_ca_rmsd_A"]),
            float(x["rep_res_A"]),
            x["rep_pdb"],
        )
    )

    primary_sfs: set[str] = set(t3_superfamilies)
    for x in selected:
        primary_sfs.update(x.get("cath_chain") or [])
        primary_sfs.update(x.get("pfam_chain") or [])
        primary_sfs.add(f"UNIPROT:{x['uniprot_id']}")
    primary_feats = (
        t3_feats
        + [(x["target_id"], x["coords_ch0"], x["seq_ch0"]) for x in selected]
        + [
            (x["target_id"], x["coords_apo"], x["seq_apo"])
            for x in selected
            if "hetero" in str(x.get("oligomeric_state", "")).lower()
        ]
    )
    used_neg_sfs: set[str] = set(primary_sfs)

    neg_rcsb_meta = fetch_rcsb_entry_metadata(sorted({str(r["rep_pdb"]).upper() for r in neg_pool if r.get("rep_pdb")}))
    neg_up_annots = fetch_uniprot_domain_annotations(
        sorted({str(r["uniprot_id"]) for r in neg_pool if r.get("uniprot_id") and "/" not in str(r["uniprot_id"])})
    )
    neg_gate_rejects: dict[str, int] = {}
    neg_prepped = []
    for idx, rec in enumerate(neg_pool):
        sfs = set(rec.get("cath_chain") or []) | set(rec.get("pfam_chain") or [])
        sfs.add(f"UNIPROT:{rec['uniprot_id']}")
        if sfs & primary_sfs:
            continue
        is_asm1 = bool(rec.get("uses_assembly1_cif", False))
        cif_path = ensure_cif_in_structures(
            rec["rep_pdb"],
            is_asm1=is_asm1,
            struct_dir=struct_dir,
            search_dirs=cif_search_dirs,
            allow_download=allow_download,
        )
        rep_chains = list(rec.get("rep_chains") or [rec["rep_chain"]])
        # Enforce root-cause gates G-E1B..G-E4B symmetrically on every rigid negative!
        n_meta = neg_rcsb_meta.get(str(rec["rep_pdb"]).upper())
        n_up = neg_up_annots.get(rec["uniprot_id"], {})
        n_parsed = parse_cif_full(cif_path, chains=rep_chains)
        n_atoms = n_parsed["res_atoms"]
        n_au_cif = cif_path
        if cif_path.name.endswith("_asm1.cif"):
            cand_au = cif_path.with_name(cif_path.name.replace("_asm1.cif", ".cif"))
            n_au_cif = cand_au if cand_au.exists() else cif_path
        ok_1b, r_1b = check_peer_reviewed_and_non_catalytic(n_meta, None, require_holo=False)
        ok_2b, r_2b = check_wt_apo_and_ligand_free_chains(
            n_meta,
            n_atoms,
            rep_chains,
            rec["uniprot_id"],
            [],
            apo_au_cif=n_au_cif,
            apo_hetatms=n_parsed["hetatms"],
            apo_covale_links=n_parsed.get("covale_het_links"),
            uniprot_sequence=str(n_up.get("sequence") or ""),
            uniprot_description=str(n_up.get("protein_description") or ""),
            max_internal_mutations=0,
            is_rigid_negative=True,
            distinct_publication_count=rec.get("n_distinct_publications"),
        )
        n_obs = [p[1] for k in n_atoms if (p := _parse_res_key(k)) is not None]
        ok_3b, r_3b = check_soluble_domain_tm_zero(
            list(n_up.get("tm_spans") or ()),
            n_meta,
            rec["uniprot_id"],
            obs_res_range=(min(n_obs), max(n_obs)) if n_obs else None,
        )
        ok_4b, r_4b = check_stoichiometry_parity_and_asm1(
            n_meta,
            rep_chains,
            is_rigid_negative=True,
            uniprot_n_pdbs=n_up.get("n_pdb_entries"),
            uniprot_subunit_text=str(n_up.get("subunit_text") or ""),
        )
        failed_neg = [
            r.split("(", 1)[0] for ok, r in ((ok_1b, r_1b), (ok_2b, r_2b), (ok_3b, r_3b), (ok_4b, r_4b)) if not ok
        ]
        if failed_neg:
            for fc in failed_neg:
                neg_gate_rejects[fc] = neg_gate_rejects.get(fc, 0) + 1
            continue
        c_full, s_full, _ = extract_ca_and_sequence(cif_path, rep_chains)
        c_ch0, s_ch0, _ = extract_ca_and_sequence(cif_path, [rep_chains[0]])
        neg_prepped.append((idx, rec, cif_path, rep_chains, c_full, s_full, c_ch0, s_ch0))
    if neg_gate_rejects:
        print(f"Rigid negative G-E1B..G-E4B rejects: {neg_gate_rejects}")

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        neg_tasks_ch0 = [(idx, c0, s0, primary_feats) for idx, _, _, _, _, _, c0, s0 in neg_prepped]
        neg_leaks_ch0 = dict(ex.map(_check_reference_worker, neg_tasks_ch0))
        neg_tasks_full = [
            (idx, cf, sf, primary_feats)
            for idx, rec, _, _, cf, sf, _, _ in neg_prepped
            if neg_leaks_ch0.get(idx) is None and "hetero" in str(rec.get("oligomeric_state", "")).lower()
        ]
        neg_leaks_full = dict(ex.map(_check_reference_worker, neg_tasks_full)) if neg_tasks_full else {}

    neg_entries: list[BenchmarkEntry] = []
    kept_neg_feats: list[tuple[str, np.ndarray, str]] = []
    for idx, rec, cif_path, rep_chains, _c_full, s_full, c_ch0, s_ch0 in neg_prepped:
        if len(neg_entries) >= max_rigid_negatives:
            break
        if neg_leaks_full.get(idx) is not None or neg_leaks_ch0.get(idx) is not None:
            continue
        sfs = set(rec.get("cath_chain") or []) | set(rec.get("pfam_chain") or [])
        sfs.add(f"UNIPROT:{rec['uniprot_id']}")
        if sfs & used_neg_sfs:
            continue
        if any(_tm_leaks(c_ch0, s_ch0, kc, ks)[0] for _, kc, ks in kept_neg_feats):
            continue
        used_neg_sfs.update(sfs)
        kept_neg_feats.append((f"NEG_{rec['rep_pdb']}_ch0", c_ch0, s_ch0))
        sf_lbl = (rec.get("cath_chain") or rec.get("pfam_chain") or [f"UNIPROT:{rec['uniprot_id']}"])[0]
        oligo_state = rec.get("oligomeric_state") or ("Homo oligomer" if len(rep_chains) >= 2 else "Monomer")
        arch: Literal["compact_globular", "large_multidomain", "obligate_dimer_ppi"] = (
            "obligate_dimer_ppi"
            if len(rep_chains) >= 2
            else ("large_multidomain" if len(s_full) >= 450 else "compact_globular")
        )
        supp_note = f" [{rec['supplemental_note']}]" if rec.get("supplemental_note") else ""
        neg_entries.append(
            BenchmarkEntry(
                target_id=f"RIGID_{rec['rep_pdb']}_{rec['uniprot_id']}",
                tier="aux_rigid_negatives",
                stratum="rigid_negative",
                archetype=arch,
                uniprot_id=rec["uniprot_id"],
                apo_pdb=rec["rep_pdb"],
                apo_chains=rep_chains,
                apo_cif_path=rel_str(cif_path),
                apo_resolution_A=round(float(rec["rep_res_A"]), 3),
                holo_pdb=None,
                holo_chains=[],
                holo_cif_path=None,
                holo_resolution_A=None,
                allosteric_ligand_comp=None,
                orthosteric_residues=[],
                allosteric_residues=[],
                allosteric_residues_distal=None,
                allosteric_sites=None,
                known_secondary_allosteric_residues=[],
                modulator_class=None,
                homolog_cluster=sf_lbl,
                pocket_rmsd_A=round(float(rec["median_global_ca_rmsd_A"]), 4),
                n_residues_apo=len(s_full),
                is_control=True,
                scope_note=(
                    f"v{MANIFEST_VERSION} size-matched auxiliary rigid non-allosteric specificity control "
                    f"({rec.get('name') or rec.get('title', '')[:60]}; {oligo_state}; "
                    f"PDBs={rec.get('total_pdbs') or rec.get('total_pdbs_le2A')}, "
                    f"median_global_Ca_RMSD={rec['median_global_ca_rmsd_A']} A < 0.50 A, "
                    f"0 organic cosolvents, non-membrane, ASD=0, BioLiP_distal={rec.get('n_biolip_distal_ligs', 0)}).{supp_note}"
                ),
                notes=f"Calibration/false-alarm audit ONLY (excluded from primary PR-AUC/AUROC gates); cluster={sf_lbl}.",
            )
        )
    ok_5b_panel, stats_5b_panel = check_rigid_panel_size_matching(neg_entries)
    print(f"Rigid negative G-E5B panel check: {stats_5b_panel}")
    if not ok_5b_panel:
        raise RuntimeError(f"G-E5B rigid negative size-matching gate failed: {stats_5b_panel}")
    aux_manifest = TierManifest(
        tier="aux_rigid_negatives",
        version=MANIFEST_VERSION,
        created_utc=now_utc,
        n_entries=len(neg_entries),
        entries=neg_entries,
    )

    manifests = {
        "tier1_dev": tier1_manifest,
        "tier2_holdout": tier2_manifest,
        "tier3_challenge": tier3_manifest,
        "aux_rigid_negatives": aux_manifest,
    }

    # Step 5: Exact Cross-Tier Leakage Audit & SHA-256 Lock (Holdout-Private Logging!)
    print("\n=== Step 5: Exact Cross-Tier Leakage Audit (0 Violations) & SHA-256 Lock ===")
    audit = parallel_audit_cross_tier_leakage(
        manifests, max_seq_id=0.30, max_tm_score=0.50, base_dir=REPO_ROOT, max_workers=max_workers
    )
    audit["max_seq_id_pair"] = _redact_holdout_pair(audit.get("max_seq_id_pair"))
    audit["max_tm_score_pair"] = _redact_holdout_pair(audit.get("max_tm_score_pair"))
    audit["violations"] = [_redact_holdout_pair(v) for v in audit.get("violations", [])]
    if myosin_rcsb:
        audit["rcsb_tier3_myosin_verification"] = myosin_rcsb

    print(
        f"Leakage audit: pairs={audit['n_pairs_checked']}, violations={audit['n_violations']}, "
        f"max_seq_id={audit['max_seq_id']}, max_tm_score={audit['max_tm_score']}, passed={audit['passed']}"
    )
    if audit["n_violations"] != 0:
        raise RuntimeError(f"Cross-tier leakage detected: n_violations={audit['n_violations']}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_paths: dict[str, Path] = {}
    for tname, m in manifests.items():
        mp = output_dir / f"{tname}.json"
        if tname == "tier3_challenge" and existing_t3_raw is not None:
            mp.write_text(existing_t3_raw, encoding="utf-8")
        else:
            mp.write_text(m.model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest_paths[tname] = mp

    audit_out = _stamp_leakage_audit_provenance(audit, generated_utc=now_utc)
    (output_dir / "leakage_audit.json").write_text(json.dumps(audit_out, indent=2) + "\n", encoding="utf-8")

    lock_base = REPO_ROOT if output_dir.resolve().is_relative_to(REPO_ROOT.resolve()) else output_dir
    hashes = {rel_str(mp, base_dir=lock_base): compute_sha256(mp) for mp in manifest_paths.values()}
    (output_dir / "manifest_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== v{MANIFEST_VERSION} MANIFESTS BUILT AND SHA-256 LOCKED SUCCESSFULLY! ===")
    for tname, m in manifests.items():
        n_c = sum(1 for e in m.entries if e.stratum == "cryptic")
        n_p = sum(1 for e in m.entries if e.stratum == "preformed")
        n_em = sum(1 for e in m.entries if "Cryo-EM" in (e.scope_note or ""))
        n_syn = sum(1 for e in m.entries if e.modulator_class == "synthetic_drug_like")
        n_met = sum(1 for e in m.entries if e.modulator_class == "endogenous_metabolite")
        n_oligo = sum(1 for e in m.entries if len(e.apo_chains) >= 2)
        med_aa = int(np.median([e.n_residues_apo for e in m.entries])) if m.entries else 0
        print(
            f"  {tname:20s}: n={m.n_entries:2d} "
            f"(cry={n_c:2d}, pre={n_p:2d}, CryoEM={n_em:2d}, synth={n_syn:2d}, metab={n_met:2d}, "
            f"oligo={n_oligo:2d}, med_aa={med_aa})"
        )
    return manifests


def _audit_manifest_entry(
    entry: BenchmarkEntry,
    rcsb_meta: dict[str, dict[str, Any]],
    up_annots: dict[str, dict[str, Any]],
    *,
    struct_dir: Path = STRUCT_DIR,
    search_dirs: tuple[Path, ...] = (),
    is_rigid_negative: bool = False,
    is_kinase_aux: bool = False,
) -> list[str]:
    """Run all unified manifest gates (G-E1B..G-E4B, site invariants, G-E1_DIST, G-E2) on an entry."""
    failures: list[str] = []
    apo_meta = rcsb_meta.get(entry.apo_pdb.upper())
    holo_meta = rcsb_meta.get(entry.holo_pdb.upper()) if entry.holo_pdb else None
    ortho_pdb = None if is_rigid_negative else extract_ortho_pdb_from_notes(entry.notes)
    ortho_meta = rcsb_meta.get(ortho_pdb) if ortho_pdb else None
    up_info = up_annots.get(entry.uniprot_id, {})

    # Load apo coordinates + companion AU CIF (for _entity_poly.pdbx_mutation & G-E2)
    apo_path = Path(entry.apo_cif_path) if Path(entry.apo_cif_path).is_absolute() else (REPO_ROOT / entry.apo_cif_path)
    holo_path: Path | None = None
    if entry.holo_cif_path:
        hp = Path(entry.holo_cif_path)
        holo_path = hp if hp.is_absolute() else (REPO_ROOT / hp)

    apo_atoms: dict[str, dict[str, np.ndarray]] = {}
    apo_parsed: dict[str, Any] | None = None
    apo_au_cif: Path | None = None
    if apo_path.exists():
        apo_parsed = parse_cif_full(apo_path, chains=list(entry.apo_chains))
        apo_atoms = apo_parsed["res_atoms"]
        if apo_path.name.endswith("_asm1.cif"):
            cand_au = apo_path.with_name(apo_path.name.replace("_asm1.cif", ".cif"))
            if cand_au.exists():
                apo_au_cif = cand_au
            else:
                for sd in (struct_dir, *search_dirs):
                    p = sd / f"pdb_0000{entry.apo_pdb.lower()}.cif"
                    if p.exists():
                        apo_au_cif = p
                        break
        else:
            apo_au_cif = apo_path

    # Manifest field & site invariants (non-overlapping sites & unique residue keys)
    failures.extend(check_entry_site_invariants(entry, is_rigid_negative=is_rigid_negative))

    # G-E1B: Peer-reviewed citation (apo, holo, AND ortho_pdb!) + live chem_comp_meta purity + non-catalytic modulator
    holo_ortho_ov = False
    if not is_rigid_negative:
        holo_ortho_ov = _check_holo_catalytic_ligand_in_ortho(
            apo_path,
            list(entry.apo_chains),
            apo_atoms,
            holo_path,
            list(entry.holo_chains),
            entry.allosteric_ligand_comp,
            list(entry.orthosteric_residues),
        )
    ok_1b, r_1b = check_peer_reviewed_and_non_catalytic(
        apo_meta,
        holo_meta,
        ortho_meta=ortho_meta,
        require_ortho_peer_reviewed=ortho_pdb is not None,
        allo_keys=entry.allosteric_residues if not is_rigid_negative else None,
        allo_lig_comp=entry.allosteric_ligand_comp if not is_rigid_negative else None,
        uniprot_active_site_nums=set(up_info.get("active_site_nums") or ()),
        holo_ortho_lig_overlap=holo_ortho_ov,
        require_holo=not is_rigid_negative,
    )
    if not ok_1b:
        failures.append(r_1b.split("(", 1)[0])

    # G-E2B: WT / non-allosteric-mutant apo (incl. canonical UniProt seq diff, covalent oligosaccharide & toxin ban)
    ok_2b, r_2b = check_wt_apo_and_ligand_free_chains(
        apo_meta,
        apo_atoms,
        list(entry.apo_chains),
        entry.uniprot_id,
        list(entry.allosteric_residues),
        apo_au_cif=apo_au_cif,
        apo_hetatms=apo_parsed["hetatms"] if apo_parsed else None,
        apo_covale_links=apo_parsed.get("covale_het_links") if apo_parsed else None,
        uniprot_sequence=str(up_info.get("sequence") or ""),
        uniprot_description=str(up_info.get("protein_description") or ""),
        max_internal_mutations=0 if is_rigid_negative else (2 if is_kinase_aux else 1),
        is_rigid_negative=is_rigid_negative,
    )
    if not ok_2b:
        failures.append(r_2b.split("(", 1)[0])

    # G-E3B: Strict soluble-only TM == 0 on modeled domain span
    obs_nums = [p[1] for k in apo_atoms if (p := _parse_res_key(k)) is not None]
    obs_rng = (min(obs_nums), max(obs_nums)) if obs_nums else None
    ok_3b, r_3b = check_soluble_domain_tm_zero(
        list(up_info.get("tm_spans") or ()),
        apo_meta,
        entry.uniprot_id,
        obs_res_range=obs_rng,
    )
    if not ok_3b:
        failures.append(r_3b.split("(", 1)[0])

    # G-E4B: Apo/holo biological assembly stoichiometry parity & strict Asm1 rigid negatives
    if not is_kinase_aux:
        ok_4b, r_4b = check_stoichiometry_parity_and_asm1(
            apo_meta,
            list(entry.apo_chains),
            holo_meta=holo_meta,
            holo_chains=list(entry.holo_chains) if not is_rigid_negative else None,
            is_rigid_negative=is_rigid_negative,
            uniprot_n_pdbs=up_info.get("n_pdb_entries") if is_rigid_negative else None,
            uniprot_subunit_text=str(up_info.get("subunit_text") or "") if is_rigid_negative else None,
        )
        if not ok_4b:
            failures.append(r_4b.split("(", 1)[0])

    # Symmetric G-E1_DIST (zero waivers!), minimum pocket size (>=5), and G-E2 apo pocket cleanliness
    if not is_rigid_negative and apo_parsed is not None:
        if len(entry.allosteric_residues) < 5:
            failures.append("G-E1_MIN_ALLO_RES")
        if len(entry.orthosteric_residues) < 5:
            failures.append("G-E1_MIN_ORTHO_RES")
        if is_kinase_aux:
            distal_keys = list(entry.allosteric_residues_distal or entry.allosteric_residues)
            ov_full = set(entry.orthosteric_residues) & set(entry.allosteric_residues)
            if len(distal_keys) < 6 or (set(entry.orthosteric_residues) & set(distal_keys)) or len(ov_full) > 4:
                failures.append("G-E1_ORTHO_ALLO_OVERLAP")
            else:
                _, cent_d = compute_3d_separation(
                    apo_atoms,
                    list(entry.orthosteric_residues),
                    distal_keys,
                    allo_sites=[distal_keys],
                )
                if cent_d < 10.0:
                    failures.append("G-E1_DIST")
        elif set(entry.orthosteric_residues) & set(entry.allosteric_residues):
            failures.append("G-E1_ORTHO_ALLO_OVERLAP")
        else:
            min_h, cent_d = compute_3d_separation(
                apo_atoms,
                list(entry.orthosteric_residues),
                list(entry.allosteric_residues),
                allo_sites=list(entry.allosteric_sites or []) or None,
            )
            if min_h < 6.0 or cent_d < 10.0:
                failures.append("G-E1_DIST")
        ge2_hits = check_apo_pocket_cleanliness(
            apo_atoms,
            apo_parsed["hetatms"],
            list(entry.allosteric_residues),
            cutoff=4.5,
            drug_cutoff=5.0,
            nucleic_atoms=apo_parsed["nucleic_atoms"],
        )
        if ge2_hits:
            failures.append("G-E2_CONTAMINANT")

    return failures


def run_dry_run(
    *,
    bench_dir: Path = BENCH_DIR,
    struct_dir: Path = STRUCT_DIR,
    cif_search_dirs: tuple[Path, ...] = (),
    plan_path: Path | None = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Run symmetric blind root-cause gate audit (G-E1B..G-E5B + site invariants) WITHOUT modifying manifests.

    STRICT HOLDOUT PRIVACY: NEVER prints or returns any individual target IDs, PDB IDs,
    or UniProt accessions from ``tier2_holdout.json`` or ``tier3_challenge.json`` — reports
    ONLY aggregate counts, gate-pruning counts, fractions, medians, and cross-tier/within-tier leakage status.
    """
    m_t1 = load_manifest(bench_dir / "tier1_dev.json")
    m_t2 = load_manifest(bench_dir / "tier2_holdout.json")
    m_t3 = load_manifest(bench_dir / "tier3_challenge.json")
    m_aux = load_manifest(bench_dir / "aux_rigid_negatives.json")

    all_pdbs = sorted(
        {
            p.upper()
            for m in (m_t1, m_t2, m_aux)
            for e in m.entries
            for p in (e.apo_pdb, e.holo_pdb, extract_ortho_pdb_from_notes(e.notes))
            if p
        }
    )
    all_uniprots = sorted(
        {e.uniprot_id for m in (m_t1, m_t2, m_aux) for e in m.entries if e.uniprot_id and "/" not in e.uniprot_id}
    )
    rcsb_meta = fetch_rcsb_entry_metadata(all_pdbs)
    up_annots = fetch_uniprot_domain_annotations(all_uniprots)

    def _summarize_tier(
        manifest: TierManifest, *, blind: bool, is_rigid: bool = False, is_kinase: bool = False
    ) -> dict[str, Any]:
        retained: list[BenchmarkEntry] = []
        pruned_by_gate: dict[str, int] = {}
        public_failures: dict[str, list[str]] = {}
        for entry in manifest.entries:
            fails = _audit_manifest_entry(
                entry,
                rcsb_meta,
                up_annots,
                struct_dir=struct_dir,
                search_dirs=cif_search_dirs,
                is_rigid_negative=is_rigid,
                is_kinase_aux=is_kinase,
            )
            if not fails:
                retained.append(entry)
            else:
                for fc in fails:
                    pruned_by_gate[fc] = pruned_by_gate.get(fc, 0) + 1
                if not blind:
                    public_failures[entry.target_id] = fails
        n_tot = len(manifest.entries)
        n_ret = len(retained)
        n_cry = sum(1 for e in retained if e.stratum == "cryptic")
        n_olig = sum(1 for e in retained if len(e.apo_chains) >= 2)
        med_aa = round(float(np.median([e.n_residues_apo for e in retained])), 1) if retained else 0.0
        res: dict[str, Any] = {
            "initial_n": n_tot,
            "retained_count": n_ret,
            "pruned_count": n_tot - n_ret,
            "pruned_by_gate_counts": dict(sorted(pruned_by_gate.items())),
            "retained_cryptic_count": n_cry,
            "retained_cryptic_pct": round(100.0 * n_cry / max(1, n_ret), 1),
            "retained_oligomeric_count": n_olig,
            "retained_oligomeric_pct": round(100.0 * n_olig / max(1, n_ret), 1),
            "retained_median_aa": med_aa,
        }
        if not blind:
            res["failed_entries"] = public_failures
        if is_rigid:
            ok_5b, stats_5b = check_rigid_panel_size_matching(retained)
            res["g_e5b_size_matching_retained"] = stats_5b
            res["g_e5b_passed"] = ok_5b
        return res

    t1_sum = _summarize_tier(m_t1, blind=False, is_rigid=False)
    t2_sum = _summarize_tier(m_t2, blind=True, is_rigid=False)
    aux_sum = _summarize_tier(m_aux, blind=False, is_rigid=True)
    within = audit_within_tier_redundancy(
        {"tier1_dev": m_t1, "tier2_holdout": m_t2, "aux_rigid_negatives": m_aux},
        base_dir=REPO_ROOT,
        max_workers=max_workers,
    )
    ok_res_match, res_diag = check_rigid_panel_resolution_matching(m_t1.entries, m_aux.entries)

    summary: dict[str, Any] = {
        "mode": "dry_run_baseline_audit",
        "manifests_modified": False,
        "tier1_dev": t1_sum,
        "tier2_holdout_aggregate_only": t2_sum,
        "aux_rigid_negatives": aux_sum,
        "within_tier_redundancy": within,
        "rigid_resolution_matching": res_diag,
        "tier3_challenge_n": m_t3.n_entries,
    }

    print("=== --dry-run SYMMETRIC BLIND ROOT-CAUSE GATE AUDIT (G-E1B..G-E5B) ===")
    print("LOCKED MANIFESTS UNMODIFIED (read-only dry run).")
    print(
        f"  tier1_dev        : retained={t1_sum['retained_count']}/{t1_sum['initial_n']} "
        f"(pruned={t1_sum['pruned_count']}, cry={t1_sum['retained_cryptic_count']}, "
        f"oligo={t1_sum['retained_oligomeric_pct']}%, med_aa={t1_sum['retained_median_aa']})"
    )
    print(f"    gate_counts    : {t1_sum['pruned_by_gate_counts']}")
    for tid, fcs in sorted(t1_sum.get("failed_entries", {}).items()):
        print(f"    FAIL {tid:18s}: {fcs}")
    print(
        f"  tier2_holdout    : retained={t2_sum['retained_count']}/{t2_sum['initial_n']} "
        f"(pruned={t2_sum['pruned_count']}, cry={t2_sum['retained_cryptic_count']}, "
        f"oligo={t2_sum['retained_oligomeric_pct']}%, med_aa={t2_sum['retained_median_aa']}) [AGGREGATE ONLY]"
    )
    print(f"    gate_counts    : {t2_sum['pruned_by_gate_counts']}")
    print(
        f"  aux_rigid_neg    : retained={aux_sum['retained_count']}/{aux_sum['initial_n']} "
        f"(pruned={aux_sum['pruned_count']}, oligo={aux_sum['retained_oligomeric_pct']}%, "
        f"med_aa={aux_sum['retained_median_aa']}, G-E5B={aux_sum['g_e5b_passed']}, "
        f"res_match={ok_res_match} [p={res_diag.get('mwu_p')}, AUC={res_diag.get('auroc_primary_gt_rigid')}])"
    )
    print(f"    gate_counts    : {aux_sum['pruned_by_gate_counts']}")
    for tid, fcs in sorted(aux_sum.get("failed_entries", {}).items()):
        print(f"    FAIL {tid:22s}: {fcs}")
    print(f"  within-tier audit: passed={within['passed']} (n_violations={within['n_violations']})")
    for tn, td in within["per_tier"].items():
        print(
            f"    {tn:20s}: entries={td['n_entries']}, unique_clusters={td['n_unique_clusters']}, "
            f"viols={td['n_violations']} (clusters={len(td['cluster_collisions'])}, seq_tm={len(td['seq_tm_violations'])})"
        )

    if plan_path is not None and plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        sim_manifests: dict[str, TierManifest] = {
            "tier1_dev": TierManifest.model_validate(plan["tier1_dev"]),
            "tier2_holdout": TierManifest.model_validate(plan["tier2_holdout"]),
            "tier3_challenge": m_t3,
            "aux_rigid_negatives": TierManifest.model_validate(plan["aux_rigid_negatives"]),
        }
        if "aux_kinase_allostery" in plan:
            sim_manifests["aux_kinase_allostery"] = TierManifest.model_validate(plan["aux_kinase_allostery"])
        sim_keys = [
            k
            for k in ("tier1_dev", "tier2_holdout", "aux_rigid_negatives", "aux_kinase_allostery")
            if k in sim_manifests
        ]
        sim_pdbs = sorted(
            {
                p.upper()
                for k in sim_keys
                for e in sim_manifests[k].entries
                for p in (e.apo_pdb, e.holo_pdb, extract_ortho_pdb_from_notes(e.notes))
                if p and p.upper() not in rcsb_meta
            }
        )
        if sim_pdbs:
            rcsb_meta.update(fetch_rcsb_entry_metadata(sim_pdbs))
        sim_u = sorted(
            {
                e.uniprot_id
                for k in sim_keys
                for e in sim_manifests[k].entries
                if e.uniprot_id and "/" not in e.uniprot_id and e.uniprot_id not in up_annots
            }
        )
        if sim_u:
            up_annots.update(fetch_uniprot_domain_annotations(sim_u))
        sim_t1 = _summarize_tier(sim_manifests["tier1_dev"], blind=False, is_rigid=False)
        sim_t2 = _summarize_tier(sim_manifests["tier2_holdout"], blind=True, is_rigid=False)
        sim_aux = _summarize_tier(sim_manifests["aux_rigid_negatives"], blind=False, is_rigid=True)
        core_four = {
            k: sim_manifests[k] for k in ("tier1_dev", "tier2_holdout", "tier3_challenge", "aux_rigid_negatives")
        }
        audit = parallel_audit_cross_tier_leakage(
            core_four,
            max_seq_id=0.30,
            max_tm_score=0.50,
            base_dir=REPO_ROOT,
            max_workers=max_workers,
        )
        sim_within = audit_within_tier_redundancy(core_four, base_dir=REPO_ROOT, max_workers=max_workers)
        sim_ok_res, sim_res_diag = check_rigid_panel_resolution_matching(
            sim_manifests["tier1_dev"].entries, sim_manifests["aux_rigid_negatives"].entries
        )
        summary["simulated_plan"] = {
            "tier1_dev": sim_t1,
            "tier2_holdout_aggregate_only": sim_t2,
            "aux_rigid_negatives": sim_aux,
            "within_tier_redundancy": sim_within,
            "rigid_resolution_matching": sim_res_diag,
            "cross_tier_leakage": {
                "n_pairs_checked": audit["n_pairs_checked"],
                "n_violations": audit["n_violations"],
                "max_seq_id": audit["max_seq_id"],
                "max_tm_score": audit["max_tm_score"],
                "passed": audit["passed"],
            },
        }
        print("\n=== --dry-run SIMULATED PLAN VERIFICATION ===")
        print(
            f"  v{MANIFEST_VERSION} tier1_dev     : pass={sim_t1['retained_count']}/{sim_t1['initial_n']} "
            f"(cry={sim_t1['retained_cryptic_count']} [{sim_t1['retained_cryptic_pct']}%], "
            f"oligo={sim_t1['retained_oligomeric_count']} [{sim_t1['retained_oligomeric_pct']}%], "
            f"med_aa={sim_t1['retained_median_aa']})"
        )
        for tid, fcs in sorted(sim_t1.get("failed_entries", {}).items()):
            print(f"    SIM_FAIL {tid:18s}: {fcs}")
        print(
            f"  v{MANIFEST_VERSION} tier2_holdout : pass={sim_t2['retained_count']}/{sim_t2['initial_n']} "
            f"(cry={sim_t2['retained_cryptic_count']} [{sim_t2['retained_cryptic_pct']}%], "
            f"oligo={sim_t2['retained_oligomeric_count']} [{sim_t2['retained_oligomeric_pct']}%], "
            f"med_aa={sim_t2['retained_median_aa']}) [AGGREGATE ONLY]"
        )
        if sim_t2.get("pruned_by_gate_counts"):
            print(f"    sim_t2_gate_counts : {sim_t2['pruned_by_gate_counts']}")
        print(
            f"  v{MANIFEST_VERSION} aux_rigid_neg : pass={sim_aux['retained_count']}/{sim_aux['initial_n']} "
            f"(oligo={sim_aux['retained_oligomeric_count']} [{sim_aux['retained_oligomeric_pct']}%], "
            f"med_aa={sim_aux['retained_median_aa']}, G-E5B={sim_aux['g_e5b_passed']}, res_match={sim_ok_res})"
        )
        for tid, fcs in sorted(sim_aux.get("failed_entries", {}).items()):
            print(f"    SIM_FAIL {tid:22s}: {fcs}")
        print(
            f"  v{MANIFEST_VERSION} cross-tier    : pairs={audit['n_pairs_checked']}, violations={audit['n_violations']}, "
            f"max_seq_id={audit['max_seq_id']}, max_tm_score={audit['max_tm_score']}, passed={audit['passed']}"
        )
        print(
            f"  v{MANIFEST_VERSION} within-tier   : passed={sim_within['passed']}, violations={sim_within['n_violations']}"
        )
    return summary


def _stage_cif_to_struct_dir(
    cif_path_str: str,
    pdb_id: str,
    struct_dir: Path,
    search_dirs: tuple[Path, ...],
) -> str:
    """Copy a verified mmCIF (and companion AU .cif if _asm1) into struct_dir and return repo-relative path."""
    src = Path(cif_path_str) if Path(cif_path_str).is_absolute() else (REPO_ROOT / cif_path_str)
    fname = src.name
    dst = struct_dir / fname
    struct_dir.mkdir(parents=True, exist_ok=True)
    if not (dst.exists() and dst.stat().st_size > 1000):
        cand_sources = [src] + [sd / fname for sd in search_dirs]
        copied = False
        for c in cand_sources:
            if c.exists() and c.stat().st_size > 1000:
                if c.resolve() != dst.resolve():
                    shutil.copy2(c, dst)
                copied = True
                break
        if not copied:
            raise FileNotFoundError(f"Missing required mmCIF {fname} for PDB {pdb_id}")
    if fname.endswith("_asm1.cif"):
        au_name = fname.replace("_asm1.cif", ".cif")
        au_dst = struct_dir / au_name
        if not (au_dst.exists() and au_dst.stat().st_size > 1000):
            au_cands = [src.with_name(au_name)] + [sd / au_name for sd in search_dirs]
            for ac in au_cands:
                if ac.exists() and ac.stat().st_size > 1000:
                    if ac.resolve() != au_dst.resolve():
                        shutil.copy2(ac, au_dst)
                    break
    return rel_str(dst)


def _redact_holdout_pair(pair: dict[str, Any] | None) -> dict[str, Any] | None:
    """Redact tier2_holdout and tier3_challenge target IDs from leakage_audit.json summary pairs."""
    if not pair:
        return pair
    out = dict(pair)
    redaction_by_tier = {
        "tier2_holdout": "REDACTED_TIER2_HOLDOUT",
        "tier3_challenge": "REDACTED_TIER3_CHALLENGE",
    }
    if out.get("tier_a") in redaction_by_tier:
        out["target_a"] = redaction_by_tier[out["tier_a"]]
    if out.get("tier_b") in redaction_by_tier:
        out["target_b"] = redaction_by_tier[out["tier_b"]]
    return out


def lock_plan(
    *,
    plan_path: Path,
    output_dir: Path = BENCH_DIR,
    struct_dir: Path = STRUCT_DIR,
    cif_search_dirs: tuple[Path, ...] = (),
    max_workers: int = 8,
    require_kinase_panel: bool = True,
    preserve_tier2_verbatim: bool = False,
) -> dict[str, TierManifest]:
    """Verify, stage repo-relative mmCIFs, audit cross-tier + within-tier + resolution matching, and SHA-256 lock manifests.

    Locks all 5 manifests (``tier1_dev``, ``tier2_holdout``, ``tier3_challenge``, ``aux_rigid_negatives``,
    ``aux_kinase_allostery``), preserves ``tier3_challenge.json`` byte-for-byte verbatim, and prints
    strictly aggregate-only statistics for ``tier2_holdout`` (zero holdout IDs, PDBs, or UniProt accessions).
    """
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    t2_path = BENCH_DIR / "tier2_holdout.json"
    existing_t2_raw = t2_path.read_text(encoding="utf-8") if preserve_tier2_verbatim and t2_path.exists() else None
    t3_path = BENCH_DIR / "tier3_challenge.json"
    existing_t3_raw = t3_path.read_text(encoding="utf-8")
    m_t3 = load_manifest(t3_path)

    search_dirs = (struct_dir, *cif_search_dirs, TIER3_EXISTING_DIR)
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    tier_order: list[str] = ["tier1_dev", "tier2_holdout", "aux_rigid_negatives"]
    if "aux_kinase_allostery" in plan:
        tier_order.append("aux_kinase_allostery")
    elif require_kinase_panel:
        raise ValueError(f"v{MANIFEST_VERSION} plan JSON is missing required 'aux_kinase_allostery' manifest.")

    manifests: dict[str, TierManifest] = {}
    for tname in tier_order:
        raw_m = TierManifest.model_validate(plan[tname])
        norm_entries: list[BenchmarkEntry] = []
        for e in raw_m.entries:
            d = deduplicate_entry_residue_lists(e.model_dump())
            d["apo_cif_path"] = _stage_cif_to_struct_dir(e.apo_cif_path, e.apo_pdb, struct_dir, search_dirs)
            if e.holo_cif_path and e.holo_pdb:
                d["holo_cif_path"] = _stage_cif_to_struct_dir(e.holo_cif_path, e.holo_pdb, struct_dir, search_dirs)
            norm_entries.append(BenchmarkEntry.model_validate(d))
        manifests[tname] = TierManifest(
            tier=tname,  # type: ignore[arg-type]
            version=MANIFEST_VERSION,
            created_utc=now_utc,
            n_entries=len(norm_entries),
            entries=norm_entries,
        )
    manifests["tier3_challenge"] = m_t3

    # Re-verify ALL tightened manifest gates (G-E1B..G-E5B, site invariants, G-E1_DIST, G-E2) against staged paths!
    all_pdbs = sorted(
        {
            p.upper()
            for k in tier_order
            for e in manifests[k].entries
            for p in (e.apo_pdb, e.holo_pdb, extract_ortho_pdb_from_notes(e.notes))
            if p
        }
    )
    all_uniprots = sorted(
        {e.uniprot_id for k in tier_order for e in manifests[k].entries if e.uniprot_id and "/" not in e.uniprot_id}
    )
    rcsb_meta = fetch_rcsb_entry_metadata(all_pdbs)
    up_annots = fetch_uniprot_domain_annotations(all_uniprots)

    for tname in tier_order:
        is_rigid = tname == "aux_rigid_negatives"
        is_kinase = tname == "aux_kinase_allostery"
        blind = tname == "tier2_holdout"
        n_fail = 0
        fail_codes_agg: dict[str, int] = {}
        for e in manifests[tname].entries:
            fails = _audit_manifest_entry(
                e,
                rcsb_meta,
                up_annots,
                struct_dir=struct_dir,
                search_dirs=search_dirs,
                is_rigid_negative=is_rigid,
                is_kinase_aux=is_kinase,
            )
            if fails:
                n_fail += 1
                for fc in fails:
                    fail_codes_agg[fc] = fail_codes_agg.get(fc, 0) + 1
                if not blind:
                    print(f"LOCK_ABORT {tname} {e.target_id}: {fails}", file=sys.stderr)
        if n_fail > 0:
            raise AssertionError(
                f"Refusing to lock {tname}: {n_fail} entries failed unified v{MANIFEST_VERSION} gates ({fail_codes_agg})"
            )
        if is_rigid:
            ok_5b, diag_5b = check_rigid_panel_size_matching(manifests[tname].entries)
            if not ok_5b:
                raise AssertionError(f"Refusing to lock aux_rigid_negatives: G-E5B size failed ({diag_5b})")
            ok_res, diag_res = check_rigid_panel_resolution_matching(
                manifests["tier1_dev"].entries, manifests[tname].entries
            )
            if not ok_res:
                raise AssertionError(
                    f"Refusing to lock aux_rigid_negatives: resolution confounder gate failed ({diag_res})"
                )

    # Exact 4-tier primary+rigid+challenge cross-tier leakage audit (0 violations required!)
    core_four = {k: manifests[k] for k in ("tier1_dev", "tier2_holdout", "tier3_challenge", "aux_rigid_negatives")}
    audit = parallel_audit_cross_tier_leakage(
        core_four, max_seq_id=0.30, max_tm_score=0.50, base_dir=REPO_ROOT, max_workers=max_workers
    )
    if audit["n_violations"] != 0 or not audit["passed"]:
        raise AssertionError(
            f"Refusing to lock v{MANIFEST_VERSION}: cross-tier leakage audit failed (n_violations={audit['n_violations']})"
        )
    audit["max_seq_id_pair"] = _redact_holdout_pair(audit.get("max_seq_id_pair"))
    audit["max_tm_score_pair"] = _redact_holdout_pair(audit.get("max_tm_score_pair"))

    # Within-tier CATH/Pfam cluster, UniProt, seq_id & TM uniqueness audit (0 violations!)
    within = audit_within_tier_redundancy(
        core_four,
        check_tiers=("tier1_dev", "tier2_holdout", "aux_rigid_negatives"),
        max_seq_id=0.30,
        max_tm_score=0.50,
        base_dir=REPO_ROOT,
        max_workers=max_workers,
    )
    if within["n_violations"] != 0 or not within["passed"]:
        raise AssertionError(
            f"Refusing to lock v{MANIFEST_VERSION}: within-tier redundancy audit failed (n_violations={within['n_violations']})"
        )
    audit["within_tier_redundancy"] = within

    # Aux rigid resolution & size matching diagnostics in leakage_audit.json
    _, res_diag = check_rigid_panel_resolution_matching(
        manifests["tier1_dev"].entries, manifests["aux_rigid_negatives"].entries
    )
    _, size_diag = check_rigid_panel_size_matching(manifests["aux_rigid_negatives"].entries)
    audit["aux_rigid_diagnostics"] = {"size_matching": size_diag, "resolution_matching": res_diag}

    # Aux kinase generalizability panel isolation audit (0 leaks vs tier1/tier2/aux_rigid; 0 UniProt vs tier3)
    if "aux_kinase_allostery" in manifests:
        m_kin = manifests["aux_kinase_allostery"]
        kin_u = {e.uniprot_id for e in m_kin.entries}
        t3_u = {u.strip() for e in m_t3.entries for u in e.uniprot_id.split("/") if u.strip()}
        if kin_u & t3_u:
            raise AssertionError(f"Refusing to lock aux_kinase_allostery: Tier 3 UniProt overlap ({kin_u & t3_u})")
        if len(kin_u) != len(m_kin.entries):
            raise AssertionError("Refusing to lock aux_kinase_allostery: duplicate UniProt IDs within kinase panel.")
        kin_iso = parallel_audit_cross_tier_leakage(
            {
                "tier1_dev": manifests["tier1_dev"],
                "tier2_holdout": manifests["tier2_holdout"],
                "aux_rigid_negatives": manifests["aux_rigid_negatives"],
                "aux_kinase_allostery": m_kin,
            },
            max_seq_id=0.30,
            max_tm_score=0.50,
            base_dir=REPO_ROOT,
            max_workers=max_workers,
        )
        # Filter strictly to pairs involving aux_kinase_allostery
        kin_viols = [
            _redact_holdout_pair(v)
            for v in kin_iso["violations"]
            if v["tier_a"] == "aux_kinase_allostery" or v["tier_b"] == "aux_kinase_allostery"
        ]
        if kin_viols:
            raise AssertionError(
                f"Refusing to lock aux_kinase_allostery: {len(kin_viols)} seq/TM overlaps vs primary/rigid tiers!"
            )
        audit["per_tier_counts"]["aux_kinase_allostery"] = m_kin.n_entries
        audit["aux_kinase_isolation"] = {
            "n_entries": m_kin.n_entries,
            "n_unique_uniprots": len(kin_u),
            "tier3_uniprot_overlap": 0,
            "primary_rigid_seq_tm_violations": 0,
            "passed": True,
        }

    # Write manifests in canonical order (tier3_challenge verbatim!) + leakage_audit.json + manifest_hashes.json
    output_dir.mkdir(parents=True, exist_ok=True)
    write_order = ["tier1_dev", "tier2_holdout", "tier3_challenge", "aux_rigid_negatives"]
    if "aux_kinase_allostery" in manifests:
        write_order.append("aux_kinase_allostery")
    manifest_paths: dict[str, Path] = {}
    for tname in write_order:
        mp = output_dir / f"{tname}.json"
        if tname == "tier3_challenge":
            mp.write_text(existing_t3_raw, encoding="utf-8")
        elif tname == "tier2_holdout" and existing_t2_raw is not None:
            mp.write_text(existing_t2_raw, encoding="utf-8")
        else:
            mp.write_text(manifests[tname].model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest_paths[tname] = mp

    audit_out = _stamp_leakage_audit_provenance(audit, generated_utc=now_utc)
    (output_dir / "leakage_audit.json").write_text(json.dumps(audit_out, indent=2) + "\n", encoding="utf-8")
    lock_base = REPO_ROOT if output_dir.resolve().is_relative_to(REPO_ROOT.resolve()) else output_dir
    hashes = {rel_str(mp, base_dir=lock_base): compute_sha256(mp) for mp in manifest_paths.values()}
    (output_dir / "manifest_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

    print(f"=== v{MANIFEST_VERSION} MANIFESTS VERIFIED AND SHA-256 LOCKED SUCCESSFULLY! ===")
    print(
        f"  cross-tier audit : pairs={audit['n_pairs_checked']}, violations={audit['n_violations']}, "
        f"max_seq_id={audit['max_seq_id']}, max_tm_score={audit['max_tm_score']}, passed={audit['passed']}"
    )
    print(f"  within-tier audit: passed={within['passed']}, violations={within['n_violations']}")
    print(
        f"  rigid res match  : p={res_diag['mwu_p']}, AUROC={res_diag['auroc_primary_gt_rigid']}, "
        f"t1_med={res_diag['primary_median_res_A']} A, rigid_med={res_diag['rigid_median_res_A']} A"
    )
    for tname in write_order:
        m = manifests[tname]
        n_c = sum(1 for e in m.entries if e.stratum == "cryptic")
        n_p = sum(1 for e in m.entries if e.stratum == "preformed")
        n_em = sum(1 for e in m.entries if "Cryo-EM" in (e.scope_note or ""))
        n_oligo = sum(1 for e in m.entries if len(e.apo_chains) >= 2)
        med_aa = round(float(np.median([e.n_residues_apo for e in m.entries])), 1) if m.entries else 0.0
        tag = " [AGGREGATE ONLY]" if tname == "tier2_holdout" else ""
        print(
            f"  {tname:22s}: n={m.n_entries:2d} (cry={n_c:2d}, pre={n_p:2d}, CryoEM={n_em:2d}, "
            f"oligo={n_oligo:2d}, med_aa={med_aa}) sha256={hashes[rel_str(manifest_paths[tname], base_dir=lock_base)][:16]}...{tag}"
        )
    return manifests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the 8-Gate + Root-Cause-Gate manifest builder."""
    parser = argparse.ArgumentParser(
        description=(
            f"Build, leakage-audit, and SHA-256 lock the v{MANIFEST_VERSION} benchmark manifests "
            "(tier1_dev, tier2_holdout, tier3_challenge, aux_rigid_negatives, aux_kinase_allostery)."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run symmetric blind root-cause gates (G-E1B..G-E5B) on tier1_dev, "
            "tier2_holdout (aggregate counts ONLY), and aux_rigid_negatives WITHOUT modifying manifests."
        ),
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="Optional simulated manifest bundle JSON to verify end-to-end during --dry-run.",
    )
    parser.add_argument(
        "--lock-plan",
        type=Path,
        default=None,
        help="Verify, stage repo-relative mmCIFs, audit, and SHA-256 lock a verified plan JSON (requires --write-locked for data/benchmarks/).",
    )
    parser.add_argument(
        "--candidate-pool",
        type=Path,
        default=None,
        help="Path to the 8-Gate verified multi-database candidate pool JSON (required unless --dry-run or --lock-plan is set).",
    )
    parser.add_argument(
        "--rigid-negatives",
        type=Path,
        nargs="*",
        default=[],
        help="One or more verified size-matched rigid negative candidate JSON files.",
    )
    parser.add_argument(
        "--asd-holo-index",
        type=Path,
        default=None,
        help="Optional JSON mapping UniProt ID -> list of [holo_pdb, allo_ligand] pairs for Gate 8 secondary sites.",
    )
    parser.add_argument(
        "--cif-search-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional local mmCIF cache directories to search before downloading from RCSB (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCH_DIR,
        help="Directory to write manifests, leakage_audit.json, and manifest_hashes.json (default: data/benchmarks).",
    )
    parser.add_argument(
        "--struct-dir",
        type=Path,
        default=STRUCT_DIR,
        help="Directory to store/read benchmark mmCIF files (default: data/benchmarks/structures).",
    )
    parser.add_argument(
        "--max-rigid-negatives",
        type=int,
        default=14,
        help="Maximum number of superfamily-unique rigid negatives to retain (default: 14).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker processes for TM-score / sequence-identity clustering (default: 8).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading missing mmCIF files from RCSB.",
    )
    parser.add_argument(
        "--skip-rcsb-myosin-check",
        action="store_true",
        help="Skip live RCSB metadata query for Tier 3 myosin candidates.",
    )
    parser.add_argument(
        "--rebuild-tier3",
        action="store_true",
        help="Rebuild tier3_challenge.json from scratch instead of preserving existing verbatim.",
    )
    parser.add_argument(
        "--skip-cath-inheritance",
        action="store_true",
        help="Skip live PDBe UniProt-level CATH/Pfam inheritance queries (only when already pre-populated).",
    )
    parser.add_argument(
        "--min-pooled-primary",
        type=int,
        default=50,
        help="Minimum pooled primary yield before refusing to write manifests (default: 50).",
    )
    parser.add_argument(
        "--min-cryptic-per-split",
        type=int,
        default=8,
        help="Minimum cryptic targets per split before refusing to write manifests (default: 8).",
    )
    parser.add_argument(
        "--write-locked",
        action="store_true",
        help="Required safety flag to allow overwriting the locked manifests in data/benchmarks/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run(
            bench_dir=BENCH_DIR,
            struct_dir=args.struct_dir.resolve(),
            cif_search_dirs=tuple(p.resolve() for p in args.cif_search_dir),
            plan_path=args.plan.resolve() if args.plan else None,
            max_workers=args.workers,
        )
        return 0
    if args.lock_plan is not None:
        out_dir = args.output_dir.resolve()
        if out_dir == BENCH_DIR.resolve() and not args.write_locked:
            print(
                "Refusing to overwrite SHA-256 locked manifests in data/benchmarks/ without --write-locked "
                "(or pass an alternate --output-dir).",
                file=sys.stderr,
            )
            return 2
        lock_plan(
            plan_path=args.lock_plan.resolve(),
            output_dir=out_dir,
            struct_dir=args.struct_dir.resolve(),
            cif_search_dirs=tuple(p.resolve() for p in args.cif_search_dir),
            max_workers=args.workers,
        )
        return 0
    if args.candidate_pool is None:
        print("Error: --candidate-pool is required unless --dry-run is set.", file=sys.stderr)
        return 2
    out_dir = args.output_dir.resolve()
    if out_dir == BENCH_DIR.resolve() and not args.write_locked:
        print(
            "Refusing to overwrite SHA-256 locked manifests in data/benchmarks/ without --write-locked "
            "(or pass an alternate --output-dir).",
            file=sys.stderr,
        )
        return 2
    build_manifests(
        candidate_pool_path=args.candidate_pool.resolve(),
        rigid_negatives_paths=[p.resolve() for p in args.rigid_negatives],
        output_dir=out_dir,
        struct_dir=args.struct_dir.resolve(),
        cif_search_dirs=tuple(p.resolve() for p in args.cif_search_dir),
        asd_holo_index_path=args.asd_holo_index.resolve() if args.asd_holo_index else None,
        max_rigid_negatives=args.max_rigid_negatives,
        max_workers=args.workers,
        allow_download=not args.no_download,
        skip_rcsb_myosin_check=args.skip_rcsb_myosin_check,
        preserve_tier3_verbatim=not args.rebuild_tier3,
        inherit_uniprot_caths=not args.skip_cath_inheritance,
        min_pooled_primary=args.min_pooled_primary,
        min_cryptic_per_split=args.min_cryptic_per_split,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
