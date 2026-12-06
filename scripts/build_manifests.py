"""Build and lock benchmark manifests from curated ASD v4.10 / ASBench pairs & real RCSB mmCIFs.

Zero fabrication and zero raw CryptoBench mixing:
- Every Tier 1 / 2A / 2B pair comes strictly from experimentally verified ASD v4.10 / ASBench
  allosteric modulator entries with explicit orthosteric vs. allosteric provenance.
- Every PDB accession, biological assembly oligomeric state, sequence, coordinate, resolution,
  ligand contact, 3D separation, apo cleanliness, Kabsch pocket RMSD, sequence identity, and
  exact TM-score is verified live from RCSB and downloaded mmCIF files on disk.
- Enforces 6 zero-bypass Layer 2 pre-commit biological gates before locking manifests.
"""

from __future__ import annotations

import gzip
import itertools
import json
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import networkx as nx
import numpy as np

from evalpipe.hygiene import extract_partner_contacts, parse_mmcif_header
from evalpipe.manifests import (
    AA3_TO_1,
    align_sequences_nw,
    audit_cross_tier_leakage,
    compute_sequence_identity,
    compute_sha256,
    compute_tm_score,
    extract_ca_and_sequence,
)
from evalpipe.models import BenchmarkEntry, TierManifest, format_residue_key

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"
STRUCT_DIR = BENCH_DIR / "structures"
TIER3_EXISTING_DIR = ROOT / "data" / "structures"

TIER3_UNIPROTS = {"P01116", "P00519", "P12883", "P01106", "P61244"}

# Gate 1: Hard Ligand Blocklists (zero-bypass)
SOLVENT_AND_BUFFERS: set[str] = {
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

CATALYTIC_COFACTORS: set[str] = {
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

LIPIDS_AND_DETERGENTS: set[str] = {
    "OLA", "OLC", "CLR", "MYR", "PLM", "STE", "LMT", "BOG", "DDM", "OG",
    "LDAO", "LDA", "C8E", "HTG", "BNG", "DMU", "UMQ", "PEF", "PC1", "PTY",
    "P1O", "POV", "PLX", "D10", "D12", "HEX", "OCT", "DEC", "UND", "DAO",
    "LAU", "PAM", "ACD", "EPA", "DHA", "LIN", "MPG", "16A", "FES", "CHS",
    "CHD", "DXC", "GCA", "TDC", "CH1", "Y01", "EGC", "RWB",
}

ALLO_HARD_BLOCKLIST: set[str] = SOLVENT_AND_BUFFERS | CATALYTIC_COFACTORS | LIPIDS_AND_DETERGENTS

# Explicit ASD/ASBench-verified enzyme feedback-effector allowlist: (uniprot_id, ligand_comp)
# ONLY permitted when the orthosteric active site is a distinct catalytic pocket verified in ASD.
ASD_FEEDBACK_ALLOWLIST: set[tuple[str, str]] = {
    ("P9WMN1", "HIS"),  # Mtb ATP-PRTase (hisG): L-histidine feedback inhibitor, AMP catalytic site
    ("G7JFL4", "HIS"),  # M. truncatula ATP-PRTase: L-histidine feedback inhibitor, AMP catalytic site
    ("P9WNX3", "SER"),  # Mtb SerA (PGDH): L-serine feedback inhibitor, HPV catalytic site
    ("Q5FAK7", "ARG"),  # N. gonorrhoeae ArgA (NAGS): L-arginine feedback inhibitor, CoA catalytic site
    ("Q01217", "ARG"),  # Yeast ARG5,6 (NAGK): L-arginine feedback inhibitor, NLG catalytic site
    ("P23368", "FUM"),  # Human ME2 (malic enzyme): fumarate allosteric activator, ATP/NAD catalytic site
    ("O57693", "G1P"),  # T. tenax GAPN: glucose-1-phosphate allosteric activator, NAD catalytic site
    ("O00757", "AMP"),  # Human FBP2 (FBPase-2): AMP allosteric inhibitor, P6P catalytic site
    ("O97193", "AMP"),  # P. falciparum FBPase: AMP allosteric inhibitor, F6P catalytic site
}

# Curated, experimentally verified ASD v4.10 / ASBench allosteric benchmark registry.
# Every entry is re-verified live from RCSB GraphQL + downloaded mmCIF files against all 6 gates.
CURATED_ASD_CANDIDATES: list[dict[str, Any]] = [
    # --- CRYPTIC (14 verified ASD v4.10 / ASBench pairs, pocket_rmsd_A >= 2.0 A) ---
    {"uniprot_id": "P10275", "target_gene": "AR", "source": "ASD_v4.10", "apo_pdb": "1E3G", "apo_chains": ["A"], "holo_pdb": "4K7A", "holo_chains": ["A"], "allo_lig": "MXD", "ortho_pdb": "4K7A", "ortho_chains": ["A"], "ortho_lig": "DHT", "modulator_name": "Minoxidil (BF3 allosteric inhibitor)"},
    {"uniprot_id": "P18031", "target_gene": "PTPN1", "source": "ASBench_CoreDiv", "apo_pdb": "1PA1", "apo_chains": ["A"], "holo_pdb": "1T49", "holo_chains": ["A"], "allo_lig": "892", "ortho_pdb": "1C83", "ortho_chains": ["A"], "ortho_lig": "OAI", "modulator_name": "BB3-class PTP1B allosteric inhibitor (892)"},
    {"uniprot_id": "P9WNX3", "target_gene": "serA", "source": "ASBench_CoreDiv", "apo_pdb": "1YGY", "apo_chains": ["A", "B"], "holo_pdb": "3DC2", "holo_chains": ["A", "B"], "allo_lig": "SER", "ortho_pdb": "3DDN", "ortho_chains": ["A", "B"], "ortho_lig": "HPV", "modulator_name": "L-Serine feedback allosteric inhibitor"},
    {"uniprot_id": "P00636", "target_gene": "FBP1", "source": "ASBench_CoreDiv", "apo_pdb": "2FBP", "apo_chains": ["A", "B"], "holo_pdb": "1KZ8", "holo_chains": ["A", "F"], "allo_lig": "PFE", "ortho_pdb": "1KZ8", "ortho_chains": ["A", "F"], "ortho_lig": "F6P", "modulator_name": "Porcine FBPase-1 AMP-site allosteric inhibitor (PFE)"},
    {"uniprot_id": "Q5FAK7", "target_gene": "argA", "source": "ASD_v4.10", "apo_pdb": "2R98", "apo_chains": ["A"], "holo_pdb": "3D2P", "holo_chains": ["A"], "allo_lig": "ARG", "ortho_pdb": "3D2P", "ortho_chains": ["A"], "ortho_lig": "COA", "modulator_name": "L-Arginine feedback allosteric inhibitor"},
    {"uniprot_id": "P35557", "target_gene": "GCK", "source": "ASD_v4.10", "apo_pdb": "3IDH", "apo_chains": ["A"], "holo_pdb": "3VEY", "holo_chains": ["A"], "allo_lig": "0H5", "ortho_pdb": "3VEY", "ortho_chains": ["A"], "ortho_lig": "AGS", "modulator_name": "Glucokinase allosteric activator (0H5)"},
    {"uniprot_id": "Q2G036", "target_gene": "clpP", "source": "ASD_v4.10", "apo_pdb": "5C90", "apo_chains": ["A", "B"], "holo_pdb": "5DL1", "holo_chains": ["A", "B"], "allo_lig": "5C2", "ortho_pdb": "8E71", "ortho_chains": ["A", "B"], "ortho_lig": "USU", "modulator_name": "ClpP allosteric activator (5C2)"},
    {"uniprot_id": "P09467", "target_gene": "FBP1", "source": "ASD_v4.10", "apo_pdb": "5LDZ", "apo_chains": ["A", "B"], "holo_pdb": "5PZW", "holo_chains": ["A", "B"], "allo_lig": "94J", "ortho_pdb": "1EYI", "ortho_chains": ["A", "B"], "ortho_lig": "F6P", "modulator_name": "Human FBPase-1 AMP-site allosteric inhibitor (94J)"},
    {"uniprot_id": "Q84HF5", "target_gene": "kmo", "source": "ASD_v4.10", "apo_pdb": "6FP0", "apo_chains": ["A"], "holo_pdb": "5Y66", "holo_chains": ["A"], "allo_lig": "7ZR", "ortho_pdb": "5Y66", "ortho_chains": ["A"], "ortho_lig": "FAD", "modulator_name": "KMO allosteric inhibitor (7ZR)"},
    {"uniprot_id": "Q15119", "target_gene": "PDK2", "source": "ASBench_CoreDiv", "apo_pdb": "6LIO", "apo_chains": ["A"], "holo_pdb": "2BU7", "holo_chains": ["A"], "allo_lig": "TF3", "ortho_pdb": "5J71", "ortho_chains": ["A"], "ortho_lig": "P35", "modulator_name": "Nov3r/TF3 PDK2 lipoyl-pocket allosteric inhibitor"},
    {"uniprot_id": "Q5SHL3", "target_gene": "TTHA1717", "source": "ASD_v4.10", "apo_pdb": "6S2V", "apo_chains": ["A"], "holo_pdb": "6S2U", "holo_chains": ["A"], "allo_lig": "GN3", "ortho_pdb": "7OHG", "ortho_chains": ["A"], "ortho_lig": "VE8", "modulator_name": "Allosteric nucleotide regulator (GN3)"},
    {"uniprot_id": "P04062", "target_gene": "GBA", "source": "ASD_v4.10", "apo_pdb": "6TJJ", "apo_chains": ["AAA"], "holo_pdb": "5LVX", "holo_chains": ["A"], "allo_lig": "79B", "ortho_pdb": "9FA3", "ortho_chains": ["A"], "ortho_lig": "A1IBC", "modulator_name": "Glucocerebrosidase allosteric chaperone (79B)"},
    {"uniprot_id": "P49366", "target_gene": "DHPS", "source": "ASD_v4.10", "apo_pdb": "7A6S", "apo_chains": ["A", "B"], "holo_pdb": "6PGR", "holo_chains": ["A", "B"], "allo_lig": "8XY", "ortho_pdb": "9IDT", "ortho_chains": ["A", "B"], "ortho_lig": "A1I2W", "modulator_name": "Human DHPS allosteric inhibitor (8XY)"},
    {"uniprot_id": "P23368", "target_gene": "ME2", "source": "ASBench_CoreDiv", "apo_pdb": "9AYI", "apo_chains": ["A", "B"], "holo_pdb": "1GZ3", "holo_chains": ["A", "B"], "allo_lig": "FUM", "ortho_pdb": "1GZ3", "ortho_chains": ["A", "B"], "ortho_lig": "ATP", "modulator_name": "Fumarate allosteric activator (ME2 dimer interface)"},
    # --- PREFORMED (29 verified ASD v4.10 / ASBench pairs, pocket_rmsd_A < 2.0 A) ---
    {"uniprot_id": "P0DTD1", "target_gene": "Mpro", "source": "ASD_v4.10", "apo_pdb": "12VU", "apo_chains": ["A"], "holo_pdb": "7AXM", "holo_chains": ["A"], "allo_lig": "93J", "ortho_pdb": "12QH", "ortho_chains": ["A"], "ortho_lig": "A1DCQ", "modulator_name": "SARS-CoV-2 Mpro pelitinib allosteric inhibitor (93J)"},
    {"uniprot_id": "P26663", "target_gene": "NS5B", "source": "ASD_v4.10", "apo_pdb": "1C2P", "apo_chains": ["A"], "holo_pdb": "3FRZ", "holo_chains": ["A"], "allo_lig": "AG0", "ortho_pdb": "3FRZ", "ortho_chains": ["A"], "ortho_lig": "AG6", "modulator_name": "HCV NS5B allosteric palm/thumb inhibitor (AG0)"},
    {"uniprot_id": "Q00972", "target_gene": "BCKDK", "source": "ASD_v4.10", "apo_pdb": "1GKX", "apo_chains": ["A"], "holo_pdb": "3TZ5", "holo_chains": ["A"], "allo_lig": "CLT", "ortho_pdb": "3TZ5", "ortho_chains": ["A"], "ortho_lig": "ADP", "modulator_name": "4-phenylbutyrate BCKDK allosteric inhibitor (CLT)"},
    {"uniprot_id": "O57693", "target_gene": "gapN", "source": "ASD_v4.10", "apo_pdb": "1KY8", "apo_chains": ["A"], "holo_pdb": "1UXT", "holo_chains": ["A"], "allo_lig": "G1P", "ortho_pdb": "1UXT", "ortho_chains": ["A"], "ortho_lig": "NAD", "modulator_name": "Glucose-1-phosphate allosteric activator (true apo 1KY8)"},
    {"uniprot_id": "P27443", "target_gene": "ME2_paralog", "source": "ASD_v4.10", "apo_pdb": "1LLQ", "apo_chains": ["A", "B"], "holo_pdb": "1O0S", "holo_chains": ["A", "B"], "allo_lig": "TTN", "ortho_pdb": "1O0S", "ortho_chains": ["A", "B"], "ortho_lig": "NAI", "modulator_name": "Tartronate malic-enzyme allosteric effector (TTN)"},
    {"uniprot_id": "P9WMN1", "target_gene": "hisG", "source": "ASBench_CoreDiv", "apo_pdb": "1NH7", "apo_chains": ["A"], "holo_pdb": "1NH8", "holo_chains": ["A"], "allo_lig": "HIS", "ortho_pdb": "1NH8", "ortho_chains": ["A"], "ortho_lig": "AMP", "modulator_name": "L-Histidine feedback allosteric inhibitor"},
    {"uniprot_id": "P06169", "target_gene": "PDC1", "source": "ASD_v4.10", "apo_pdb": "1PVD", "apo_chains": ["A", "B"], "holo_pdb": "2VK8", "holo_chains": ["A", "B"], "allo_lig": "2OP", "ortho_pdb": "2VK8", "ortho_chains": ["A", "B"], "ortho_lig": "TPP", "modulator_name": "Pyruvate decarboxylase allosteric activator (2OP)"},
    {"uniprot_id": "O60678", "target_gene": "PRMT3", "source": "ASBench_CoreDiv", "apo_pdb": "2FYT", "apo_chains": ["A"], "holo_pdb": "4HSG", "holo_chains": ["A"], "allo_lig": "KTD", "ortho_pdb": "2FYT", "ortho_chains": ["A"], "ortho_lig": "SAH", "modulator_name": "PRMT3 allosteric inhibitor (KTD)"},
    {"uniprot_id": "P0A993", "target_gene": "fbp", "source": "ASBench_CoreDiv", "apo_pdb": "2GQ1", "apo_chains": ["A"], "holo_pdb": "2Q8M", "holo_chains": ["A"], "allo_lig": "BG6", "ortho_pdb": "2Q8M", "ortho_chains": ["A"], "ortho_lig": "AMP", "modulator_name": "Glucose-6-phosphate E. coli FBPase allosteric inhibitor (BG6)"},
    # Excluded in v0.2.1 (F-02): 2QLL_1EM6_CP4 has TM(2QLL, 4OBE) = 0.579 >= 0.50 against Tier 3 KRAS_G12C_official.
    {"uniprot_id": "O92972", "target_gene": "NS5B_1b", "source": "ASD_v4.10", "apo_pdb": "2XHV", "apo_chains": ["A"], "holo_pdb": "4JJU", "holo_chains": ["A"], "allo_lig": "1MB", "ortho_pdb": "1NB6", "ortho_chains": ["A"], "ortho_lig": "UTP", "modulator_name": "HCV NS5B genotype 1b allosteric inhibitor (1MB)"},
    {"uniprot_id": "P21524", "target_gene": "RNR1", "source": "ASD_v4.10", "apo_pdb": "2ZLF", "apo_chains": ["A"], "holo_pdb": "3RSR", "holo_chains": ["A"], "allo_lig": "N5P", "ortho_pdb": "2CVX", "ortho_chains": ["A"], "ortho_lig": "ADP", "modulator_name": "RNR1 specificity-site allosteric modulator (N5P)"},
    {"uniprot_id": "P04995", "target_gene": "sbcB", "source": "ASD_v4.10", "apo_pdb": "3C95", "apo_chains": ["A"], "holo_pdb": "3HL8", "holo_chains": ["A"], "allo_lig": "BBP", "ortho_pdb": "2QXF", "ortho_chains": ["A"], "ortho_lig": "TMP", "modulator_name": "Exonuclease I allosteric inhibitor (BBP)"},
    {"uniprot_id": "Q9H7B4", "target_gene": "SMYD3", "source": "ASD_v4.10", "apo_pdb": "3QWP", "apo_chains": ["A"], "holo_pdb": "6YUH", "holo_chains": ["A"], "allo_lig": "POW", "ortho_pdb": "6YUH", "ortho_chains": ["A"], "ortho_lig": "SAM", "modulator_name": "Diperodon SMYD3 allosteric inhibitor (POW)"},
    {"uniprot_id": "Q9HWY4", "target_gene": "ispA", "source": "ASD_v4.10", "apo_pdb": "3ZCD", "apo_chains": ["A", "B"], "holo_pdb": "3ZOU", "holo_chains": ["A", "B"], "allo_lig": "6H6", "ortho_pdb": "3ZOU", "ortho_chains": ["A", "B"], "ortho_lig": "GPP", "modulator_name": "FPPS allosteric inhibitor (6H6)"},
    {"uniprot_id": "Q01217", "target_gene": "ARG5,6", "source": "ASD_v4.10", "apo_pdb": "3ZZG", "apo_chains": ["A", "B"], "holo_pdb": "3ZZH", "holo_chains": ["A", "B"], "allo_lig": "ARG", "ortho_pdb": "3ZZH", "ortho_chains": ["A", "B"], "ortho_lig": "NLG", "modulator_name": "L-Arginine feedback allosteric inhibitor (NAGK)"},
    {"uniprot_id": "A0A0H3JPA5", "target_gene": "mecA", "source": "ASD_v4.10", "apo_pdb": "4BL2", "apo_chains": ["A"], "holo_pdb": "6Q9N", "holo_chains": ["A"], "allo_lig": "QLN", "ortho_pdb": "6Q9N", "ortho_chains": ["A"], "ortho_lig": "JPP", "modulator_name": "PBP2a allosteric site modulator (QLN)"},
    {"uniprot_id": "P30694", "target_gene": "PPCA", "source": "ASD_v4.10", "apo_pdb": "4BXH", "apo_chains": ["B"], "holo_pdb": "4BXC", "holo_chains": ["A"], "allo_lig": "G6P", "ortho_pdb": "3ZGE", "ortho_chains": ["A"], "ortho_lig": "ASP", "modulator_name": "Glucose-6-phosphate PEPC allosteric activator (G6P)"},
    {"uniprot_id": "P12499", "target_gene": "gag-pol", "source": "ASBench_CoreDiv", "apo_pdb": "4E43", "apo_chains": ["A"], "holo_pdb": "3KF0", "holo_chains": ["A"], "allo_lig": "4DX", "ortho_pdb": "3KF0", "ortho_chains": ["A"], "ortho_lig": "3TL", "modulator_name": "HIV-1 protease exo-site allosteric inhibitor (4DX)"},
    {"uniprot_id": "Q4QDU3", "target_gene": "UGP", "source": "ASD_v4.10", "apo_pdb": "4J18", "apo_chains": ["A"], "holo_pdb": "5NZM", "holo_chains": ["A"], "allo_lig": "9ET", "ortho_pdb": "4M28", "ortho_chains": ["A"], "ortho_lig": "UPC", "modulator_name": "Murrayamine-I UGP allosteric inhibitor (9ET)"},
    {"uniprot_id": "P43235", "target_gene": "CTSK", "source": "ASD_v4.10", "apo_pdb": "4YV8", "apo_chains": ["A"], "holo_pdb": "5JA7", "holo_chains": ["A"], "allo_lig": "6HM", "ortho_pdb": "4X6H", "ortho_chains": ["A"], "ortho_lig": "3XT", "modulator_name": "Cathepsin K allosteric inhibitor (6HM)"},
    {"uniprot_id": "P9WK11", "target_gene": "menD", "source": "ASD_v4.10", "apo_pdb": "5ERX", "apo_chains": ["A"], "holo_pdb": "6O0J", "holo_chains": ["A"], "allo_lig": "DNA", "ortho_pdb": "6O0J", "ortho_chains": ["A"], "ortho_lig": "TPP", "modulator_name": "1,4-dihydroxy-2-naphthoic acid Mtb MenD feedback inhibitor (DNA)"},
    {"uniprot_id": "O00757", "target_gene": "FBP2", "source": "ASD_v4.10", "apo_pdb": "5ET5", "apo_chains": ["A"], "holo_pdb": "3IFC", "holo_chains": ["A"], "allo_lig": "AMP", "ortho_pdb": "3IFC", "ortho_chains": ["A"], "ortho_lig": "P6P", "modulator_name": "AMP allosteric inhibitor of human FBPase-2"},
    {"uniprot_id": "P10253", "target_gene": "GAA", "source": "ASD_v4.10", "apo_pdb": "5NN3", "apo_chains": ["A"], "holo_pdb": "5NN4", "holo_chains": ["A"], "allo_lig": "SC2", "ortho_pdb": "8CB1", "ortho_chains": ["A"], "ortho_lig": "U4X", "modulator_name": "N-acetylcysteine GAA allosteric chaperone (SC2)"},
    {"uniprot_id": "O97193", "target_gene": "FBP", "source": "ASD_v4.10", "apo_pdb": "5OEZ", "apo_chains": ["A", "B"], "holo_pdb": "5OFU", "holo_chains": ["A", "B"], "allo_lig": "AMP", "ortho_pdb": "5OFU", "ortho_chains": ["A", "B"], "ortho_lig": "F6P", "modulator_name": "AMP allosteric inhibitor of P. falciparum FBPase"},
    {"uniprot_id": "Q9NPD8", "target_gene": "UBE2T", "source": "ASD_v4.10", "apo_pdb": "5OJJ", "apo_chains": ["A"], "holo_pdb": "5NGZ", "holo_chains": ["A"], "allo_lig": "2BG", "ortho_pdb": "8JUC", "ortho_chains": ["A"], "ortho_lig": "V23", "modulator_name": "UBE2T allosteric inhibitor (2BG)"},
    {"uniprot_id": "P04746", "target_gene": "AMY2A", "source": "ASD_v4.10", "apo_pdb": "5U3A", "apo_chains": ["A"], "holo_pdb": "4GQQ", "holo_chains": ["A"], "allo_lig": "0XR", "ortho_pdb": "4GQR", "ortho_chains": ["A"], "ortho_lig": "MYC", "modulator_name": "Ethyl caffeate human pancreatic amylase allosteric inhibitor (0XR)"},
    {"uniprot_id": "G7JFL4", "target_gene": "hisG_Mt", "source": "ASD_v4.10", "apo_pdb": "6CZL", "apo_chains": ["A", "B"], "holo_pdb": "6CZM", "holo_chains": ["A", "B"], "allo_lig": "HIS", "ortho_pdb": "6CZM", "ortho_chains": ["A", "B"], "ortho_lig": "AMP", "modulator_name": "L-Histidine feedback allosteric inhibitor (ATP-PRTase)"},
    {"uniprot_id": "P31153", "target_gene": "MAT2A", "source": "ASD_v4.10", "apo_pdb": "6FWB", "apo_chains": ["A", "B"], "holo_pdb": "8P1V", "holo_chains": ["AAA"], "allo_lig": "WIV", "ortho_pdb": "8P1V", "ortho_chains": ["AAA"], "ortho_lig": "SAM", "modulator_name": "Human MAT2A homodimer-interface allosteric inhibitor (WIV)"},
    {"uniprot_id": "P54829", "target_gene": "PTPN5", "source": "ASD_v4.10", "apo_pdb": "9EEX", "apo_chains": ["A"], "holo_pdb": "6H8R", "holo_chains": ["A"], "allo_lig": "FWB", "ortho_pdb": "9EEZ", "ortho_chains": ["A"], "ortho_lig": "A1BHT", "modulator_name": "STEP/PTPN5 allosteric activator (FWB)"},
]


def rel_str(path: Path) -> str:
    """Return POSIX path relative to repo root."""
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def download_cif(pdb_id: str, dest_dir: Path = STRUCT_DIR) -> Path | None:
    """Download an mmCIF file (via .cif.gz) from RCSB into dest_dir."""
    pid = pdb_id.upper()
    dest = dest_dir / f"pdb_0000{pid.lower()}.cif"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://files.rcsb.org/download/{pid}.cif.gz"
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            r = client.get(url)
            if r.status_code != 200:
                return None
            dest.write_bytes(gzip.decompress(r.content))
        return dest
    except (httpx.HTTPError, OSError, gzip.BadGzipFile):
        return None


def download_many_cifs(pdb_ids: list[str], max_workers: int = 12) -> dict[str, Path]:
    """Download multiple mmCIF files concurrently."""
    unique_ids = sorted({p.upper() for p in pdb_ids})
    results: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(download_cif, pid): pid for pid in unique_ids}
        for fut in as_completed(futs):
            pid = futs[fut]
            path = fut.result()
            if path is not None:
                results[pid] = path
    return results


def fetch_rcsb_oligomeric_states(pdb_ids: list[str]) -> dict[str, str]:
    """Query live RCSB GraphQL for biological assembly oligomeric_state of each PDB."""
    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        assemblies {
          rcsb_struct_symmetry { oligomeric_state }
        }
      }
    }
    """
    states: dict[str, str] = {}
    unique_ids = sorted({p.upper() for p in pdb_ids})
    with httpx.Client(timeout=30.0) as client:
        for start in range(0, len(unique_ids), 100):
            batch = unique_ids[start : start + 100]
            res = client.post(
                "https://data.rcsb.org/graphql",
                json={"query": gql, "variables": {"ids": batch}},
            ).json()
            for e in (res.get("data") or {}).get("entries") or []:
                pid = e["rcsb_id"].upper()
                asms = e.get("assemblies") or []
                oligo = "Monomer"
                if asms:
                    syms = asms[0].get("rcsb_struct_symmetry") or []
                    if syms:
                        oligo = syms[0].get("oligomeric_state") or "Monomer"
                states[pid] = oligo
    return states


def parse_heavy_and_hetatm(
    cif_path: Path,
    chains: list[str] | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], list[tuple[str, str, np.ndarray]]]:
    """Parse polymer heavy atoms by residue key and all non-water HETATM heavy atoms."""
    chain_set = set(chains) if chains else None
    res_atoms: dict[str, dict[str, np.ndarray]] = {}
    hetatms: list[tuple[str, str, np.ndarray]] = []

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
                i_atm = idx.get("_atom_site.label_atom_id", idx.get("_atom_site.auth_atom_id"))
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
                    mod = parts[i_mod] if i_mod is not None else "1"
                    if mod not in ("1", ".", "?"):
                        continue
                    alt = parts[i_alt] if i_alt is not None else "."
                    if alt not in (".", "?", "A"):
                        continue
                    sym = parts[i_sym].upper() if i_sym is not None else ""
                    if sym in ("H", "D"):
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
                            hetatms.append((comp, ch, xyz))
                        continue
                    if comp not in AA3_TO_1:
                        continue
                    if chain_set is not None and ch not in chain_set:
                        continue
                    try:
                        seq_int = int(parts[i_seq])
                    except (TypeError, ValueError):
                        continue
                    ins_raw = parts[i_ins] if i_ins is not None else ""
                    key = format_residue_key(ch, seq_int, ins_raw)
                    atom_name = parts[i_atm].strip('"') if i_atm is not None else ""
                    res_atoms.setdefault(key, {}).setdefault(atom_name, xyz)
                break
        i += 1
    return res_atoms, hetatms


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute optimal rigid-body Kabsch RMSD between point sets P and Q."""
    if len(P) < 3 or len(P) != len(Q):
        return 0.0
    P_c = P - P.mean(axis=0)
    Q_c = Q - Q.mean(axis=0)
    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ S @ U.T
    diff = (P_c @ R.T) - Q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _parse_res_key(key: str) -> tuple[str, int, str] | None:
    """Split canonical residue key 'CHAIN:SEQ[INS]' into (chain, seq_int, ins_code)."""
    parts = key.split(":", 1)
    if len(parts) != 2:
        return None
    ch, tail = parts
    i = 0
    if tail.startswith("-"):
        i = 1
    while i < len(tail) and tail[i].isdigit():
        i += 1
    if i == 0 or (i == 1 and tail.startswith("-")):
        return None
    return ch, int(tail[:i]), tail[i:]


def map_holo_residues_to_apo_optimal(
    apo_cif: Path,
    apo_chains: list[str],
    holo_cif: Path,
    holo_chains: list[str],
    holo_res_keys: list[str],
    apo_atoms: dict[str, dict[str, np.ndarray]],
    holo_atoms: dict[str, dict[str, np.ndarray]],
) -> tuple[list[str], list[tuple[str, str]], float]:
    """Map holo residues to apo via same-protein NW alignment + dominant-offset tie-break.

    Uses same-protein affine gap penalties (``match=2, mismatch=-2, gap_open=-4,
    gap_extend=-1``) so short missing loops near termini open clean gaps instead of
    inducing frame shifts, and resolves equal-score flanking-residue ties at missing
    loops via the chain's dominant ``auth_seq_id`` offset when amino-acid identity matches.
    """
    apo_by_ch = {ch: extract_ca_and_sequence(apo_cif, [ch])[1:] for ch in apo_chains}
    holo_by_ch = {ch: extract_ca_and_sequence(holo_cif, [ch])[1:] for ch in holo_chains}

    best: tuple[tuple[int, float], list[str], list[tuple[str, str]], float] | None = None
    n_pair = min(len(apo_chains), len(holo_chains))
    for perm in itertools.permutations(holo_chains, n_pair):
        holo_to_apo: dict[str, str] = {}
        for ach, hch in zip(apo_chains[:n_pair], perm):
            aseq, akeys = apo_by_ch[ach]
            hseq, hkeys = holo_by_ch[hch]
            if not aseq or not hseq:
                continue
            pairs, _ = align_sequences_nw(
                aseq,
                hseq,
                match_score=2,
                mismatch_score=-2,
                gap_open=-4,
                gap_extend=-1,
            )
            # Determine dominant auth_seq_id offset across exact-identity NW pairs
            apo_key_to_aa = dict(zip(akeys, aseq))
            holo_key_to_aa = dict(zip(hkeys, hseq))
            offset_counts: dict[int, int] = {}
            n_ident = 0
            for i, j in pairs:
                if aseq[i] == hseq[j]:
                    n_ident += 1
                    pa = _parse_res_key(akeys[i])
                    ph = _parse_res_key(hkeys[j])
                    if pa is not None and ph is not None and pa[2] == ph[2]:
                        delta = pa[1] - ph[1]
                        offset_counts[delta] = offset_counts.get(delta, 0) + 1
                holo_to_apo[hkeys[j]] = akeys[i]

            # If >= 80% of exact-identity NW pairs share a constant auth_seq_id offset,
            # prefer the exact-offset identical-AA residue (resolves missing-loop ties).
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
) -> tuple[float, float]:
    """Compute minimum heavy-atom distance and centroid distance between ortho and allo sites."""
    o_pts = [xyz for k in ortho_keys for xyz in res_atoms.get(k, {}).values()]
    a_pts = [xyz for k in allo_keys for xyz in res_atoms.get(k, {}).values()]
    if not o_pts or not a_pts:
        return 0.0, 0.0
    O = np.array(o_pts, dtype=np.float64)
    A = np.array(a_pts, dtype=np.float64)
    dmat = np.linalg.norm(O[:, None, :] - A[None, :, :], axis=-1)
    min_heavy = float(dmat.min())
    centroid_dist = float(np.linalg.norm(O.mean(axis=0) - A.mean(axis=0)))
    return round(min_heavy, 3), round(centroid_dist, 3)


def check_apo_pocket_cleanliness(
    res_atoms: dict[str, dict[str, np.ndarray]],
    hetatms: list[tuple[str, str, np.ndarray]],
    allo_keys: list[str],
    cutoff: float = 5.0,
) -> list[str]:
    """Return any non-buffer/non-ion HETATM comp_ids within <= cutoff A of allosteric_residues."""
    a_pts = [xyz for k in allo_keys for xyz in res_atoms.get(k, {}).values()]
    if not a_pts or not hetatms:
        return []
    A = np.array(a_pts, dtype=np.float64)
    contaminants: set[str] = set()
    for comp, _, xyz in hetatms:
        if comp in SOLVENT_AND_BUFFERS:
            continue
        if float(np.min(np.linalg.norm(A - xyz, axis=-1))) <= cutoff:
            contaminants.add(comp)
    return sorted(contaminants)


def verify_rcsb_myosin_candidates() -> dict[str, dict[str, Any]]:
    """Live RCSB REST + GraphQL verification of Myosin candidates."""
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
                            + '") { polymer_entities { rcsb_polymer_entity_container_identifiers { uniprot_ids auth_asym_ids } '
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


def build_tier3_manifest() -> tuple[TierManifest, dict[str, Any]]:
    """Build locked Tier 3 Challenge Targets + Dual-Reporting Controls (F-08, D4=A)."""
    myosin_rcsb = verify_rcsb_myosin_candidates()
    download_many_cifs(["9I8P", "9GZ2", "31GZ", "2G1T"], max_workers=4)

    entries: list[BenchmarkEntry] = []

    # 1. KRAS G12C Official: 4OBE (Chain B) -> 6OIM (MOV)
    p_4obe = TIER3_EXISTING_DIR / "pdb_00004obe.cif"
    p_6oim = TIER3_EXISTING_DIR / "pdb_00006oim.cif"
    _, _, kras_keys = extract_ca_and_sequence(p_4obe, ["B"])
    kras_gdp = extract_partner_contacts(p_4obe, ["B"], ligand_comps=["GDP"], cutoff=4.5)["residue_keys"]
    kras_mov_holo = extract_partner_contacts(p_6oim, ["A"], ligand_comps=["MOV"], cutoff=4.5)["residue_keys"]
    a_4obe, _ = parse_heavy_and_hetatm(p_4obe, ["B"])
    a_6oim, _ = parse_heavy_and_hetatm(p_6oim, ["A"])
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
            pocket_rmsd_A=kras_rmsd,
            n_residues_apo=len(kras_keys),
            is_control=False,
            scope_note="Official Challenge KRAS G12C pair (WT 4OBE Chain B -> G12C 6OIM MOV); dual-reports full 21-aa Sotorasib pocket and 14-aa strictly distal Switch-II core.",
            notes=f"GDP orthosteric contacts={len(kras_gdp)}, MOV full={len(kras_mov_apo)}, distal Switch-II={len(kras_distal)}, pocket_rmsd={kras_rmsd} A.",
        )
    )

    # 2. BCR-ABL1 Official: 1OPL (Chain A, 451 aa) -> 5MO4 (AY7) — F-08 holo_memory_caveat
    p_1opl = TIER3_EXISTING_DIR / "pdb_00001opl.cif"
    p_5mo4 = TIER3_EXISTING_DIR / "pdb_00005mo4.cif"
    _, _, abl_keys = extract_ca_and_sequence(p_1opl, ["A"])
    abl_p16 = extract_partner_contacts(p_1opl, ["A"], ligand_comps=["P16"], cutoff=4.5)["residue_keys"]
    abl_ay7_holo = extract_partner_contacts(p_5mo4, ["A"], ligand_comps=["AY7"], cutoff=4.5)["residue_keys"]
    a_1opl, _ = parse_heavy_and_hetatm(p_1opl, ["A"])
    a_5mo4, _ = parse_heavy_and_hetatm(p_5mo4, ["A"])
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
            pocket_rmsd_A=abl_rmsd,
            n_residues_apo=len(abl_keys),
            is_control=False,
            scope_note=(
                "Official Challenge BCR-ABL1 SH3-SH2-Kinase (1OPL Chain A, 451 aa, stripped of MYR/P16) -> 5MO4 AY7. "
                "SIFTS Isoform IB +19 AA offset (T315I = T334I). "
                "holo_memory_caveat: true — 1OPL has MYR bound in C-lobe pocket (16/20 AY7 contacts, alphaI-helix bent 108.52 deg vs 2G1T 25.62 deg); "
                "paired reporting with myristoyl-empty 2G1T is mandatory."
            ),
            notes=(
                f"holo_memory_caveat=True (1OPL MYR-bound alphaI-helix bend 108.52 deg vs 2G1T 25.62 deg; mandatory paired reporting with 2G1T); "
                f"P16 ATP-site contacts={len(abl_p16)}, AY7 myristoyl-pocket contacts={len(abl_ay7_apo)}, pocket_rmsd={abl_rmsd} A."
            ),
        )
    )

    # 2b. BCR-ABL1 Control (a): Truly myristoyl-empty apo (2G1T Chain D, RMSD=2.593 A -> F-08 cryptic!)
    p_2g1t = STRUCT_DIR / "pdb_00002g1t.cif"
    _, _, keys_2g1t = extract_ca_and_sequence(p_2g1t, ["D"])
    a_2g1t, het_2g1t = parse_heavy_and_hetatm(p_2g1t, ["D"])
    all_2g1t_ligs = sorted({comp for comp, _, _ in het_2g1t})
    assert "MYR" not in all_2g1t_ligs and "AY7" not in all_2g1t_ligs, f"Unexpected allosteric ligand in 2G1T: {all_2g1t_ligs}"
    ortho_2g1t = extract_partner_contacts(p_2g1t, ["D"], ligand_comps=["112"], cutoff=4.5)["residue_keys"]
    allo_2g1t, _, rmsd_2g1t = map_holo_residues_to_apo_optimal(
        p_2g1t, ["D"], p_5mo4, ["A"], abl_ay7_holo, a_2g1t, a_5mo4
    )
    assert rmsd_2g1t >= 2.0, f"Expected 2G1T cryptic pocket_rmsd >= 2.0 A, got {rmsd_2g1t}"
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
            pocket_rmsd_A=rmsd_2g1t,
            n_residues_apo=len(keys_2g1t),
            is_control=True,
            scope_note=(
                "Leakage-free truly myristoyl-empty apo human P00519 ABL1 kinase control "
                "(2G1T Chain D, 1.80 A X-ray, ZERO MYR/AY7 in C-lobe pocket, unbent alphaI-helix 25.62 deg, cryptic pocket_rmsd=2.593 A). "
                "Isoform IB +19 AA SIFTS offset applies."
            ),
            notes=(
                f"Verified 2G1T nonpolymer entities={all_2g1t_ligs} (zero C-lobe allosteric ligand); "
                f"orthosteric 112 contacts={len(ortho_2g1t)}, mapped AY7 pocket={len(allo_2g1t)}, pocket_rmsd={rmsd_2g1t} A (cryptic)."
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
            pocket_rmsd_A=abl_rmsd,
            n_residues_apo=len(kd_keys),
            is_control=True,
            scope_note=(
                "Kinase-domain-only (auth_seq_id 242-513) scope ablation on 1OPL Chain A -> 5MO4 AY7; "
                "SIFTS Isoform IB +19 AA offset (T315I = T334I). "
                "holo_memory_caveat: true — inherits 1OPL MYR-bound alphaI-helix holo-memory; pair with 2G1T."
            ),
            notes=f"holo_memory_caveat=True; kinase-domain slice 242-513 contains {len(kd_keys)} residues; orthosteric={len(kd_ortho)}, allosteric={len(kd_allo)}.",
        )
    )

    # 3. Cardiac beta-Myosin Official: 5TBY (Chain A motor 1-780, 775 aa, Tier R3 20 A EM) -> 6C1H
    p_5tby = TIER3_EXISTING_DIR / "pdb_00005tby.cif"
    p_6c1h = TIER3_EXISTING_DIR / "pdb_00006c1h.cif"
    _, _, keys_5tby_all = extract_ca_and_sequence(p_5tby, ["A"])
    keys_5tby_motor = [k for k in keys_5tby_all if int(k.split(":")[1]) <= 780]
    p_9i8p = STRUCT_DIR / "pdb_00009i8p.cif"
    p_9gz2 = STRUCT_DIR / "pdb_00009gz2.cif"
    ortho_9i8p = extract_partner_contacts(p_9i8p, ["A"], ligand_comps=["ADP", "VO4"], cutoff=4.5)["residue_keys"]
    xb2_9gz2_holo = extract_partner_contacts(p_9gz2, ["A"], ligand_comps=["XB2"], cutoff=4.5)["residue_keys"]
    a_5tby, _ = parse_heavy_and_hetatm(p_5tby, ["A"])
    a_9i8p, _ = parse_heavy_and_hetatm(p_9i8p, ["A"])
    a_9gz2, _ = parse_heavy_and_hetatm(p_9gz2, ["A"])
    ortho_5tby_mapped, _, _ = map_holo_residues_to_apo_optimal(
        p_5tby, ["A"], p_9i8p, ["A"], ortho_9i8p, a_5tby, a_9i8p
    )
    ortho_5tby = [k for k in ortho_5tby_mapped if int(k.split(":")[1]) <= 780]
    xb2_5tby_mapped, _, _ = map_holo_residues_to_apo_optimal(
        p_5tby, ["A"], p_9gz2, ["A"], xb2_9gz2_holo, a_5tby, a_9gz2
    )
    lit_relay_conv = {
        k for k in keys_5tby_motor
        if (480 <= int(k.split(":")[1]) <= 507) or (708 <= int(k.split(":")[1]) <= 725)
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
            pocket_rmsd_A=None,
            n_residues_apo=len(keys_5tby_motor),
            is_control=False,
            scope_note="Official Challenge Cardiac beta-Myosin motor domain (5TBY Chain A 1-780, 775 aa, 20.0 A EM Homology, Tier R3 C-alpha-only guardrail) -> 6C1H + converter/relay/XB2 sites.",
            notes="DCA/DCC N/A on 5TBY->6C1H; paired mandatorily with Tier R1 atomic human P12883 control 9I8P->9GZ2.",
        )
    )

    # 3b. Cardiac beta-Myosin Control: Tier R1 atomic human P12883 (9I8P -> 9GZ2 XB2, RMSD=1.812 A -> D4=A preformed!)
    _, _, keys_9i8p = extract_ca_and_sequence(p_9i8p, ["A"])
    xb2_9i8p_apo, _, rmsd_9i8p = map_holo_residues_to_apo_optimal(
        p_9i8p, ["A"], p_9gz2, ["A"], xb2_9gz2_holo, a_9i8p, a_9gz2
    )
    assert rmsd_9i8p < 2.0, f"Expected 9I8P preformed PPS pocket_rmsd < 2.0 A, got {rmsd_9i8p}"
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
            pocket_rmsd_A=rmsd_9i8p,
            n_residues_apo=len(keys_9i8p),
            is_control=True,
            scope_note=(
                "Tier R1 atomic human P12883 PPS control (D4=A preformed): drug-free pre-powerstroke 9I8P (2.60 A X-ray, MgADP.VO4) "
                "-> Mavacamten (XB2)-bound 9GZ2 (2.90 A Cryo-EM, exact <=4.5 A contacts, pocket_rmsd=1.812 A)."
            ),
            notes=(
                f"Live RCSB verification: {rcsb_summary}. Exact 9GZ2 XB2 <=4.5 A contacts ({len(xb2_9gz2_holo)}): {xb2_9gz2_holo}; "
                f"mapped to 9I8P ({len(xb2_9i8p_apo)}), pocket_rmsd={rmsd_9i8p} A (preformed PPS)."
            ),
        )
    )

    # 4. c-Myc / Max (Blind): 1NKP (Chains A+B, 171 aa) with locked pre-strip DNA F-J <= 4.5 A seed
    p_1nkp = TIER3_EXISTING_DIR / "pdb_00001nkp.cif"
    _, _, keys_1nkp = extract_ca_and_sequence(p_1nkp, ["A", "B"])
    dna_seed_1nkp = extract_partner_contacts(
        p_1nkp, ["A", "B"], partner_chains=["F", "G", "H", "J"], cutoff=4.5
    )["residue_keys"]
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
            pocket_rmsd_A=None,
            n_residues_apo=len(keys_1nkp),
            is_control=False,
            scope_note="Official Challenge Blind c-Myc/Max heterodimer (1NKP Chains A+B, 171 aa, stripped of E-box DNA F-J; SIFTS A:897-984->P01106, B:202-284->P61244).",
            notes=f"Locked pre-strip E-box DNA F-J <=4.5 A heavy-atom orthosteric seed ({len(dna_seed_1nkp)} residues).",
        )
    )

    manifest = TierManifest(
        tier="tier3_challenge",
        version="2.1",
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        n_entries=len(entries),
        entries=entries,
    )
    return manifest, myosin_rcsb


def verify_candidate_zero_bypass(
    cand: dict[str, Any],
    cif_map: dict[str, Path],
    oligo_states: dict[str, str],
) -> dict[str, Any]:
    """Enforce ALL 5 biological/structural pre-commit gates on a single ASD/ASBench candidate.

    Raises ValueError immediately on any gate violation (zero-bypass).
    """
    u = cand["uniprot_id"]
    allo_comp = cand["allo_lig"].upper()
    ortho_comp = cand["ortho_lig"].upper()
    tid = f"{cand['apo_pdb']}_{cand['holo_pdb']}_{allo_comp}"

    # Gate 1: Hard Ligand Blocklist + explicit ASD feedback-effector allowlist
    if allo_comp in ALLO_HARD_BLOCKLIST and (u, allo_comp) not in ASD_FEEDBACK_ALLOWLIST:
        raise ValueError(f"[{tid}] Gate 1 FAIL: allosteric ligand {allo_comp} is blocklisted (not on ASD feedback allowlist)")
    if ortho_comp in SOLVENT_AND_BUFFERS or ortho_comp in LIPIDS_AND_DETERGENTS:
        raise ValueError(f"[{tid}] Gate 1 FAIL: orthosteric ligand {ortho_comp} is a buffer/solvent/lipid/detergent")

    apo_path = cif_map.get(cand["apo_pdb"])
    holo_path = cif_map.get(cand["holo_pdb"])
    ortho_path = cif_map.get(cand["ortho_pdb"])
    if not apo_path or not holo_path or not ortho_path:
        raise ValueError(f"[{tid}] Missing mmCIF file on disk")

    h_apo = parse_mmcif_header(apo_path)
    h_holo = parse_mmcif_header(holo_path)
    res_apo = h_apo.get("resolution_A")
    res_holo = h_holo.get("resolution_A")
    if res_apo is None or res_holo is None or res_apo > 3.0 or res_holo > 3.0:
        raise ValueError(f"[{tid}] Resolution gate FAIL: apo={res_apo}, holo={res_holo}")

    apo_chains = list(cand["apo_chains"])
    holo_chains = list(cand["holo_chains"])
    ortho_chains = list(cand["ortho_chains"])

    coords_apo, seq_apo, _ = extract_ca_and_sequence(apo_path, apo_chains)
    _, seq_apo_ch0, _ = extract_ca_and_sequence(apo_path, [apo_chains[0]])
    _, seq_holo_ch0, _ = extract_ca_and_sequence(holo_path, [holo_chains[0]])
    _, seq_ortho_ch0, _ = extract_ca_and_sequence(ortho_path, [ortho_chains[0]])

    # Domain identity guard (prevents viral polyprotein or multi-domain mismatch)
    sid_holo = compute_sequence_identity(seq_apo_ch0, seq_holo_ch0)
    sid_ortho = compute_sequence_identity(seq_apo_ch0, seq_ortho_ch0)
    if sid_holo < 0.70 or sid_ortho < 0.70:
        raise ValueError(f"[{tid}] Domain identity gate FAIL: seq_id(apo,holo)={sid_holo:.3f}, seq_id(apo,ortho)={sid_ortho:.3f}")

    apo_atoms, apo_hetatms = parse_heavy_and_hetatm(apo_path, apo_chains)
    holo_atoms, _ = parse_heavy_and_hetatm(holo_path, holo_chains)
    ortho_atoms, _ = parse_heavy_and_hetatm(ortho_path, ortho_chains)

    allo_holo = extract_partner_contacts(holo_path, holo_chains, ligand_comps=[allo_comp], cutoff=4.5)["residue_keys"]
    if len(allo_holo) < 5:
        raise ValueError(f"[{tid}] Insufficient allosteric contacts in holo ({len(allo_holo)} < 5)")
    allo_apo, _, rmsd = map_holo_residues_to_apo_optimal(
        apo_path, apo_chains, holo_path, holo_chains, allo_holo, apo_atoms, holo_atoms
    )
    if len(allo_apo) < 5:
        raise ValueError(f"[{tid}] Insufficient mapped allosteric contacts in apo ({len(allo_apo)} < 5)")

    ortho_holo = extract_partner_contacts(ortho_path, ortho_chains, ligand_comps=[ortho_comp], cutoff=4.5)["residue_keys"]
    if len(ortho_holo) < 4:
        raise ValueError(f"[{tid}] Insufficient orthosteric contacts ({len(ortho_holo)} < 4)")
    ortho_apo, _, _ = map_holo_residues_to_apo_optimal(
        apo_path, apo_chains, ortho_path, ortho_chains, ortho_holo, apo_atoms, ortho_atoms
    )
    if len(ortho_apo) < 4:
        raise ValueError(f"[{tid}] Insufficient mapped orthosteric contacts ({len(ortho_apo)} < 4)")

    # Gate 2: Hard 3D Distal Separation Gate
    overlap = set(ortho_apo) & set(allo_apo)
    if overlap:
        raise ValueError(f"[{tid}] Gate 2 FAIL: |ortho ∩ allo| = {len(overlap)} != 0")
    min_heavy, centroid_dist = compute_3d_separation(apo_atoms, ortho_apo, allo_apo)
    if min_heavy < 6.0 or centroid_dist < 10.0:
        raise ValueError(f"[{tid}] Gate 2 FAIL: min_heavy={min_heavy} A (<6.0) or centroid={centroid_dist} A (<10.0)")

    # Gate 3: Hard True-Apo Cleanliness Gate
    contams = check_apo_pocket_cleanliness(apo_atoms, apo_hetatms, allo_apo, cutoff=5.0)
    if contams:
        raise ValueError(f"[{tid}] Gate 3 FAIL: non-buffer HETATM <= 5.0 A in apo allosteric pocket: {contams}")

    # Gate 5: Hard Stratum & RMSD Sanity Gate
    if rmsd > 15.0:
        raise ValueError(f"[{tid}] Gate 5 FAIL: pocket_rmsd_A={rmsd} > 15.0 A (alignment/chain-swap artifact)")
    stratum = "cryptic" if rmsd >= 2.0 else "preformed"

    # Gate 4: Hard Biological Assembly Gate
    oligo = oligo_states.get(cand["apo_pdb"], "Monomer")
    if len(apo_chains) >= 2:
        if oligo == "Monomer":
            raise ValueError(f"[{tid}] Gate 4 FAIL: multi-chain apo_chains={apo_chains} on RCSB Monomer!")
        archetype = "obligate_dimer_ppi"
    elif len(seq_apo) >= 450:
        archetype = "large_multidomain"
    elif stratum == "cryptic":
        archetype = "cryptic_rearranged"
    else:
        archetype = "compact_globular"

    return {
        "target_id": tid,
        "source": cand["source"],
        "stratum": stratum,
        "archetype": archetype,
        "uniprot_id": u,
        "apo_pdb": cand["apo_pdb"],
        "apo_chains": apo_chains,
        "apo_cif_path": rel_str(apo_path),
        "apo_resolution_A": round(float(res_apo), 3),
        "holo_pdb": cand["holo_pdb"],
        "holo_chains": holo_chains,
        "holo_cif_path": rel_str(holo_path),
        "holo_resolution_A": round(float(res_holo), 3),
        "allosteric_ligand_comp": allo_comp,
        "orthosteric_residues": ortho_apo,
        "allosteric_residues": allo_apo,
        "allosteric_residues_distal": allo_apo,
        "pocket_rmsd_A": rmsd,
        "n_residues_apo": len(seq_apo),
        "coords_apo": coords_apo,
        "seq_apo": seq_apo,
        "oligo_state": oligo,
        "min_heavy_A": min_heavy,
        "centroid_dist_A": centroid_dist,
        "scope_note": f"Tier R1 verified allosteric apo-holo pair ({cand['source']}; {cand['target_gene']}: {cand['modulator_name']}; RCSB assembly={oligo}).",
        "notes": (
            f"Source={cand['source']}; ortho={cand['ortho_pdb']}({ortho_comp}, n={len(ortho_apo)}); "
            f"allo={cand['holo_pdb']}({allo_comp}, n={len(allo_apo)}); "
            f"min_heavy={min_heavy} A, centroid={centroid_dist} A, Kabsch_pocket_RMSD={rmsd} A, apo_clean=True."
        ),
    }


def _check_t3_worker(args: tuple[int, np.ndarray, str, list[tuple[str, np.ndarray, str]]]) -> tuple[int, str | None]:
    idx, c, s, t3_feats = args
    for tid, tc, ts in t3_feats:
        sid = compute_sequence_identity(s, ts)
        if sid >= 0.30:
            return idx, f"{tid}:seq={sid:.3f}"
        tm = compute_tm_score(c, tc, seq_a=s, seq_b=ts)
        if tm >= 0.50:
            return idx, f"{tid}:tm={tm:.3f}"
    return idx, None


def _check_pair_worker(args: list[tuple[int, int, np.ndarray, str, np.ndarray, str]]) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for i, j, ci, si, cj, sj in args:
        if compute_sequence_identity(si, sj) >= 0.30 or compute_tm_score(ci, cj, seq_a=si, seq_b=sj) >= 0.50:
            edges.append((i, j))
    return edges


def cluster_and_allocate_d3a(
    verified: list[dict[str, Any]],
    tier3_manifest: TierManifest,
) -> dict[str, list[dict[str, Any]]]:
    """Gate 6: Exact (seq_id < 0.30, TM < 0.50) clustering and balanced D3=A allocation."""
    tier3_feats: list[tuple[str, np.ndarray, str]] = []
    for e in tier3_manifest.entries:
        c, s, _ = extract_ca_and_sequence(ROOT / e.apo_cif_path, e.apo_chains)
        tier3_feats.append((e.target_id, c, s))

    # 1. Filter against Tier 3
    clean: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        tasks = [(i, cand["coords_apo"], cand["seq_apo"], tier3_feats) for i, cand in enumerate(verified)]
        for idx, leak in ex.map(_check_t3_worker, tasks):
            if leak is None:
                clean.append(verified[idx])
            else:
                print(f"  Excluded Tier 3 leak: {verified[idx]['target_id']} -> {leak}")

    # 2. Exact pairwise clustering among remaining candidates
    n = len(clean)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    pairs = [
        (i, j, clean[i]["coords_apo"], clean[i]["seq_apo"], clean[j]["coords_apo"], clean[j]["seq_apo"])
        for i in range(n)
        for j in range(i + 1, n)
    ]
    batches = [pairs[k : k + 30] for k in range(0, len(pairs), 30)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for edge_list in ex.map(_check_pair_worker, batches):
            for i, j in edge_list:
                G.add_edge(i, j)

    # 3. Assign WHOLE connected components to tiers (guarantees 0 cross-tier leakage
    #    at seq_id < 0.30 & TM < 0.50 while maximizing statistical power: tier1>=18,
    #    tier2a>=10, tier2b>=12, >=6/>=3/>=4 cryptic, >=3 preformed, and 4/4 archetypes per tier).
    components = [
        [clean[idx] for idx in sorted(comp)]
        for comp in nx.connected_components(G)
    ]
    components.sort(key=lambda c: (-len(c), min(x["target_id"] for x in c)))

    n_total = len(clean)
    n_pre_all = sum(1 for x in clean if x["stratum"] == "preformed")
    n_cry_all = sum(1 for x in clean if x["stratum"] == "cryptic")
    print(
        f"Tier-3-clean ASD v4.10 pool: total={n_total} (preformed={n_pre_all}, cryptic={n_cry_all}) "
        f"across {len(components)} exact homology components"
    )

    # Target tier sizes: proportional natural-ratio split with statistical power floors
    # (tier1 >= 18 [target 19-20], tier2a >= 10 [target 12], tier2b >= 12 [target 12])
    target_n = {
        "tier2a_checkpoint": max(10, min(12, round(n_total * 12 / 44))),
        "tier2b_holdout": 12,
        "tier1_dev": 0,
    }
    target_n["tier1_dev"] = n_total - target_n["tier2a_checkpoint"] - target_n["tier2b_holdout"]
    min_cry = {"tier1_dev": 5, "tier2a_checkpoint": 3, "tier2b_holdout": 4}
    req_archs = {"compact_globular", "cryptic_rearranged", "large_multidomain", "obligate_dimer_ppi"}

    # Deterministic search over component-to-tier assignments (seed=42) to satisfy ALL constraints
    rng = random.Random(42)
    best_alloc: dict[str, list[dict[str, Any]]] | None = None
    tier_names = ("tier1_dev", "tier2a_checkpoint", "tier2b_holdout")

    for _ in range(400):
        alloc: dict[str, list[dict[str, Any]]] = {t: [] for t in tier_names}
        # Large components (>=3) always placed in tier1_dev first, smaller shuffled deterministically
        large_comps = [c for c in components if len(c) >= 3]
        small_comps = [c for c in components if len(c) < 3]
        rng.shuffle(small_comps)
        for comp in large_comps:
            alloc["tier1_dev"].extend(comp)
        for comp in small_comps:
            # Score each tier by remaining capacity, cryptic need, and missing archetype coverage
            comp_cry = sum(1 for x in comp if x["stratum"] == "cryptic")
            comp_archs = {x["archetype"] for x in comp}

            def _score_tier(
                tname: str,
                cur_alloc: dict[str, list[dict[str, Any]]] = alloc,
                c_len: int = len(comp),
                c_cry: int = comp_cry,
                c_archs: set[str] = comp_archs,
            ) -> tuple[float, float, float]:
                cur = cur_alloc[tname]
                rem_cap = target_n[tname] - len(cur)
                if rem_cap < c_len:
                    return (-1e6 + rem_cap, 0.0, 0.0)
                cur_cry = sum(1 for x in cur if x["stratum"] == "cryptic")
                cry_need = max(0, min_cry[tname] - cur_cry)
                cur_archs = {x["archetype"] for x in cur}
                new_archs = len((req_archs - cur_archs) & c_archs)
                cry_bonus = 3.0 if (c_cry > 0 and cry_need > 0) else 0.0
                return (new_archs * 4.0 + cry_bonus, float(rem_cap), rng.random())

            chosen = max(tier_names, key=_score_tier)
            alloc[chosen].extend(comp)

        # Check all hard statistical & archetype constraints
        ok = True
        for tname in tier_names:
            items = alloc[tname]
            n_c = sum(1 for x in items if x["stratum"] == "cryptic")
            n_p = sum(1 for x in items if x["stratum"] == "preformed")
            archs = {x["archetype"] for x in items}
            if n_c < min_cry[tname] or n_p < 3 or archs != req_archs:
                ok = False
                break
        if ok and len(alloc["tier1_dev"]) >= 18 and len(alloc["tier2a_checkpoint"]) >= 10 and len(alloc["tier2b_holdout"]) >= 12:
            best_alloc = alloc
            break

    if best_alloc is None:
        raise RuntimeError("Failed to find whole-component zero-leakage tier allocation meeting all power & archetype constraints.")

    for tname in tier_names:
        best_alloc[tname].sort(key=lambda x: (x["stratum"], x["archetype"], x["target_id"]))
    return best_alloc


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    STRUCT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Building Tier 3 Challenge Targets + Controls (F-08, D4=A) ===")
    tier3_manifest, myosin_rcsb = build_tier3_manifest()
    print(f"Tier 3 entries: {tier3_manifest.n_entries}")

    print("\n=== Step 2: Downloading Curated ASD v4.10 / ASBench mmCIFs & Biological Assemblies ===")
    need_pdbs = sorted({p for c in CURATED_ASD_CANDIDATES for p in (c["apo_pdb"], c["holo_pdb"], c["ortho_pdb"])})
    cif_map = download_many_cifs(need_pdbs, max_workers=12)
    print(f"Downloaded/cached mmCIFs: {len(cif_map)} / {len(need_pdbs)}")
    apo_pdbs = sorted({c["apo_pdb"] for c in CURATED_ASD_CANDIDATES})
    oligo_states = fetch_rcsb_oligomeric_states(apo_pdbs)
    print(f"Verified RCSB biological assembly states for {len(oligo_states)} apo PDBs")

    print("\n=== Step 3: Enforcing Zero-Bypass Layer 2 Biological Pre-Commit Gates (Gates 1-5) ===")
    verified: list[dict[str, Any]] = []
    for cand in CURATED_ASD_CANDIDATES:
        v = verify_candidate_zero_bypass(cand, cif_map, oligo_states)
        verified.append(v)
    print(f"100% PASSED Gates 1-5: {len(verified)} / {len(CURATED_ASD_CANDIDATES)} curated ASD v4.10 / ASBench pairs")

    print("\n=== Step 4: Exact Zero-Leakage Clustering (Gate 6) & Balanced D3=A Allocation ===")
    tiers_alloc = cluster_and_allocate_d3a(verified, tier3_manifest)

    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifests: dict[str, TierManifest] = {"tier3_challenge": tier3_manifest}
    for tname, items in tiers_alloc.items():
        entries = [
            BenchmarkEntry(
                target_id=it["target_id"],
                tier=tname,  # type: ignore[arg-type]
                stratum=it["stratum"],  # type: ignore[arg-type]
                archetype=it["archetype"],  # type: ignore[arg-type]
                uniprot_id=it["uniprot_id"],
                apo_pdb=it["apo_pdb"],
                apo_chains=it["apo_chains"],
                apo_cif_path=it["apo_cif_path"],
                apo_resolution_A=it["apo_resolution_A"],
                holo_pdb=it["holo_pdb"],
                holo_chains=it["holo_chains"],
                holo_cif_path=it["holo_cif_path"],
                holo_resolution_A=it["holo_resolution_A"],
                allosteric_ligand_comp=it["allosteric_ligand_comp"],
                orthosteric_residues=it["orthosteric_residues"],
                allosteric_residues=it["allosteric_residues"],
                allosteric_residues_distal=it["allosteric_residues_distal"],
                pocket_rmsd_A=it["pocket_rmsd_A"],
                n_residues_apo=it["n_residues_apo"],
                is_control=False,
                scope_note=it["scope_note"],
                notes=it["notes"],
            )
            for it in items
        ]
        manifests[tname] = TierManifest(
            tier=tname,
            version="2.1",
            created_utc=now_utc,
            n_entries=len(entries),
            entries=entries,
        )

    # Write all 4 manifests
    manifest_paths: dict[str, Path] = {}
    for tname in ("tier1_dev", "tier2a_checkpoint", "tier2b_holdout", "tier3_challenge"):
        mp = BENCH_DIR / f"{tname}.json"
        mp.write_text(manifests[tname].model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest_paths[tname] = mp

    # Prune unselected candidate mmCIFs while retaining Tier 3 controls and F-02 regression anchors.
    keep_cifs: set[Path] = {
        (STRUCT_DIR / "pdb_00009i8p.cif").resolve(),
        (STRUCT_DIR / "pdb_00009gz2.cif").resolve(),
        (STRUCT_DIR / "pdb_000031gz.cif").resolve(),
        (STRUCT_DIR / "pdb_00002g1t.cif").resolve(),
        (STRUCT_DIR / "pdb_00001s1m.cif").resolve(),  # Kept for F-02 exact TM(1S1M, 4OBE) regression test
        (STRUCT_DIR / "pdb_00002qll.cif").resolve(),  # Kept for F-02 exact TM(2QLL, 4OBE) regression test
    }
    for m in manifests.values():
        for e in m.entries:
            keep_cifs.add((ROOT / e.apo_cif_path).resolve())
            if e.holo_cif_path:
                keep_cifs.add((ROOT / e.holo_cif_path).resolve())
    removed = 0
    for f in STRUCT_DIR.glob("*.cif"):
        if f.resolve() not in keep_cifs:
            f.unlink()
            removed += 1
    print(f"Pruned {removed} unselected mmCIFs; kept {len(list(STRUCT_DIR.glob('*.cif')))} locked mmCIFs.")

    print("\n=== Step 5: Full Exact Cross-Tier Leakage Audit & SHA-256 Lock ===")
    audit = audit_cross_tier_leakage(manifests, max_seq_id=0.30, max_tm_score=0.50, base_dir=ROOT)
    audit["rcsb_tier3_myosin_verification"] = myosin_rcsb
    (BENCH_DIR / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    hashes = {rel_str(mp): compute_sha256(mp) for mp in manifest_paths.values()}
    (BENCH_DIR / "manifest_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

    print(
        f"Leakage audit: pairs={audit['n_pairs_checked']}, violations={audit['n_violations']}, "
        f"max_seq_id={audit['max_seq_id']}, max_tm_score={audit['max_tm_score']}, passed={audit['passed']}"
    )
    assert audit["n_violations"] == 0, f"Cross-tier leakage detected: {audit['violations'][:5]}"
    print("Stage 0 v0.2.1 manifests and SHA-256 hashes locked successfully!")


if __name__ == "__main__":
    main()
