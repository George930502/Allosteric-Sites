"""Shared Pydantic v2 data models and canonical contracts for evalpipe."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from evalpipe import HARNESS_VERSION

DEFAULT_DATASET_VERSION: str = "1.2"

BenchmarkTier = Literal[
    "tier1_dev",
    "tier2_holdout",
    "tier3_challenge",
    "aux_rigid_negatives",
]

BenchmarkStratum = Literal[
    "preformed",
    "cryptic",
    "blind",
    "rigid_negative",
]

BenchmarkArchetype = Literal[
    "compact_globular",
    "cryptic_rearranged",
    "large_multidomain",
    "obligate_dimer_ppi",
]


def format_residue_key(chain: str, auth_seq_id: int, ins_code: str = "") -> str:
    """Format canonical residue key '<auth_asym_id>:<auth_seq_id><ins_code>'."""
    clean_ins = "" if ins_code in ("", ".", "?") else ins_code.strip()
    return f"{chain}:{auth_seq_id}{clean_ins}"


class ResolutionTier(str, Enum):
    """Resolution-aware structural physics guardrail tier."""

    R1 = "R1"
    R2 = "R2"
    R3 = "R3"


class ResidueInfo(BaseModel):
    """Cleaned, annotated polymer residue record."""

    key: str
    chain: str
    auth_seq_id: int
    ins_code: str = ""
    comp: str
    uniprot_id: str | None = None
    canonical_seq_id: int | None = None
    ca_xyz: tuple[float, float, float]
    cb_or_centroid_xyz: tuple[float, float, float]
    ca_b: float | None = None
    z_b: float = 0.0
    rsasa: float = 0.0
    ca_neighbors_10a: int = 0


class BenchmarkEntry(BaseModel):
    """Single apo/holo benchmark target or scientific control entry."""

    target_id: str
    tier: BenchmarkTier
    stratum: BenchmarkStratum
    archetype: BenchmarkArchetype
    uniprot_id: str
    apo_pdb: str
    apo_chains: list[str]
    apo_cif_path: str
    apo_resolution_A: float | None
    holo_pdb: str | None = None
    holo_chains: list[str] = Field(default_factory=list)
    holo_cif_path: str | None = None
    holo_resolution_A: float | None = None
    allosteric_ligand_comp: str | None = None
    orthosteric_residues: list[str]
    allosteric_residues: list[str]
    allosteric_residues_distal: list[str] | None = None
    allosteric_sites: list[list[str]] | None = None
    known_secondary_allosteric_residues: list[str] = Field(default_factory=list)
    modulator_class: Literal["synthetic_drug_like", "endogenous_metabolite"] | None = None
    homolog_cluster: str | None = None
    pocket_rmsd_A: float | None = None
    n_residues_apo: int
    min_seq: int | None = None
    max_seq: int | None = None
    is_control: bool = False
    scope_note: str = ""
    notes: str = ""


class TierManifest(BaseModel):
    """Locked benchmark tier manifest."""

    tier: str
    version: str = DEFAULT_DATASET_VERSION
    harness_version: str = HARNESS_VERSION
    created_utc: str
    n_entries: int
    entries: list[BenchmarkEntry]


class ProjectedSite(BaseModel):
    """Single predicted distal allosteric site from the standardized Projection Layer."""

    rank: int
    score: float
    centroid_xyz: tuple[float, float, float]
    residue_keys: list[str]
    n_residues: int
    max_diameter_A: float


class ProjectionResult(BaseModel):
    """Full output of the Size-Invariant Standardized Projection Layer."""

    n_total: int
    n_orthosteric_masked: int
    n_surface_eligible: int
    k_cand: int
    used_geodesic: bool
    per_residue_scores: list[float]
    surface_mask: list[bool]
    distal_mask: list[bool]
    sites: list[ProjectedSite]
