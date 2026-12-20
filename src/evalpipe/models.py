"""Shared Pydantic v2 data models and canonical contracts for evalpipe."""

from __future__ import annotations

import contextlib
import json
import math
from enum import Enum
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from evalpipe._validation import (
    loads_json_no_duplicate_keys as _loads_json_no_duplicate_keys,
)
from evalpipe._validation import (
    reject_bool_float_before as _reject_bool_float_before,
)
from evalpipe._validation import (
    reject_bool_float_seq_before as _reject_bool_float_seq_before,
)
from evalpipe._validation import (
    reject_bool_int_before as _reject_bool_int_before,
)
from evalpipe._validation import (
    reject_duplicate_json_keys as _reject_duplicate_json_keys,
)
from evalpipe._validation import (
    validate_finite_float_after as _validate_finite_float_after,
)
from evalpipe._version import DATASET_VERSION, HARNESS_VERSION

DEFAULT_DATASET_VERSION: str = DATASET_VERSION

BenchmarkTier = Literal[
    "tier1_dev",
    "tier2_holdout",
    "tier3_challenge",
    "aux_rigid_negatives",
    "aux_kinase_allostery",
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


class _StrictJsonModel(BaseModel):
    """Pydantic ``BaseModel`` subclass whose ``model_validate_json`` rejects duplicate JSON keys."""

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        **kwargs: Any,
    ) -> Self:
        try:
            text = (
                json_data.decode("utf-8-sig")
                if isinstance(json_data, (bytes, bytearray))
                else json_data.lstrip("\ufeff")
            )
        except UnicodeDecodeError:
            text = ""
        if text:
            with contextlib.suppress(json.JSONDecodeError):
                _loads_json_no_duplicate_keys(text)
        return super().model_validate_json(json_data, **kwargs)


class ResidueInfo(_StrictJsonModel):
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

    @field_validator("auth_seq_id", "canonical_seq_id", "ca_neighbors_10a", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"ResidueInfo.{info.field_name}")

    @field_validator("ca_b", "z_b", "rsasa", mode="before")
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"ResidueInfo.{info.field_name}")

    @field_validator("ca_b", "z_b", "rsasa", mode="after")
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"ResidueInfo.{info.field_name}")

    @field_validator("ca_xyz", "cb_or_centroid_xyz", mode="before")
    @classmethod
    def _reject_bool_xyz_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_seq_before(v, f"ResidueInfo.{info.field_name}")

    @field_validator("ca_xyz", "cb_or_centroid_xyz", mode="after")
    @classmethod
    def _validate_finite_xyz_fields(cls, v: tuple[float, float, float], info: Any) -> tuple[float, float, float]:
        for idx, coord in enumerate(v):
            if not math.isfinite(float(coord)):
                raise ValueError(f"ResidueInfo.{info.field_name}[{idx}] must be finite, got {coord!r}.")
        return v

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> ResidueInfo:
        if self.rsasa < 0.0 or self.rsasa > 1.0:
            raise ValueError(f"ResidueInfo.rsasa must be in [0.0, 1.0], got {self.rsasa!r}.")
        if self.ca_neighbors_10a < 0:
            raise ValueError(f"ResidueInfo.ca_neighbors_10a must be >= 0, got {self.ca_neighbors_10a!r}.")
        if self.ca_b is not None and self.ca_b < 0.0:
            raise ValueError(f"ResidueInfo.ca_b must be >= 0.0, got {self.ca_b!r}.")
        return self


class BenchmarkEntry(_StrictJsonModel):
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
    relay_hub_residues: list[str] = Field(default_factory=list)
    modulator_class: Literal["synthetic_drug_like", "endogenous_metabolite"] | None = None
    homolog_cluster: str | None = None
    pocket_rmsd_A: float | None = None
    n_residues_apo: int
    min_seq: int | None = None
    max_seq: int | None = None
    is_control: bool = False
    scope_note: str = ""
    notes: str = ""

    @field_validator("n_residues_apo", "min_seq", "max_seq", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"BenchmarkEntry.{info.field_name}")

    @field_validator("apo_resolution_A", "holo_resolution_A", "pocket_rmsd_A", mode="before")
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"BenchmarkEntry.{info.field_name}")

    @field_validator("apo_resolution_A", "holo_resolution_A", "pocket_rmsd_A", mode="after")
    @classmethod
    def _validate_finite_float_fields(cls, v: float | None, info: Any) -> float | None:
        return _validate_finite_float_after(v, f"BenchmarkEntry.{info.field_name}")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> BenchmarkEntry:
        if self.apo_resolution_A is not None and self.apo_resolution_A <= 0.0:
            raise ValueError(f"BenchmarkEntry.apo_resolution_A must be > 0.0, got {self.apo_resolution_A!r}.")
        if self.holo_resolution_A is not None and self.holo_resolution_A <= 0.0:
            raise ValueError(f"BenchmarkEntry.holo_resolution_A must be > 0.0, got {self.holo_resolution_A!r}.")
        if self.pocket_rmsd_A is not None and self.pocket_rmsd_A < 0.0:
            raise ValueError(f"BenchmarkEntry.pocket_rmsd_A must be >= 0.0, got {self.pocket_rmsd_A!r}.")
        if self.n_residues_apo < 1:
            raise ValueError(f"BenchmarkEntry.n_residues_apo must be >= 1, got {self.n_residues_apo!r}.")
        if self.min_seq is not None and self.max_seq is not None and self.min_seq > self.max_seq:
            raise ValueError(f"BenchmarkEntry.min_seq ({self.min_seq}) must be <= max_seq ({self.max_seq}).")
        return self


class TierManifest(_StrictJsonModel):
    """Locked benchmark tier manifest."""

    tier: str
    version: str = DEFAULT_DATASET_VERSION
    harness_version: str = HARNESS_VERSION
    created_utc: str
    n_entries: int
    entries: list[BenchmarkEntry]

    @field_validator("n_entries", mode="before")
    @classmethod
    def _reject_bool_n_entries(cls, v: Any) -> Any:
        return _reject_bool_int_before(v, "TierManifest.n_entries")

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> TierManifest:
        if self.n_entries < 0:
            raise ValueError(f"TierManifest.n_entries must be >= 0, got {self.n_entries!r}.")
        if self.n_entries != len(self.entries):
            raise ValueError(
                f"TierManifest.n_entries ({self.n_entries}) must match len(entries) ({len(self.entries)})."
            )
        return self


class ProjectedSite(_StrictJsonModel):
    """Single predicted distal allosteric site from the standardized Projection Layer."""

    rank: int
    score: float
    centroid_xyz: tuple[float, float, float]
    residue_keys: list[str]
    n_residues: int
    max_diameter_A: float

    @field_validator("rank", "n_residues", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"ProjectedSite.{info.field_name}")

    @field_validator("score", "max_diameter_A", mode="before")
    @classmethod
    def _reject_bool_float_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_float_before(v, f"ProjectedSite.{info.field_name}")

    @field_validator("score", "max_diameter_A", mode="after")
    @classmethod
    def _validate_finite_float_fields(cls, v: float, info: Any) -> float:
        res = _validate_finite_float_after(v, f"ProjectedSite.{info.field_name}")
        return float(res) if res is not None else v

    @field_validator("centroid_xyz", mode="before")
    @classmethod
    def _reject_bool_centroid_xyz(cls, v: Any) -> Any:
        return _reject_bool_float_seq_before(v, "ProjectedSite.centroid_xyz")

    @field_validator("centroid_xyz", mode="after")
    @classmethod
    def _validate_finite_centroid_xyz(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        for idx, coord in enumerate(v):
            if not math.isfinite(float(coord)):
                raise ValueError(f"ProjectedSite.centroid_xyz[{idx}] must be finite, got {coord!r}.")
        return v

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> ProjectedSite:
        if self.rank < 1:
            raise ValueError(f"ProjectedSite.rank must be >= 1, got {self.rank!r}.")
        if self.n_residues < 0:
            raise ValueError(f"ProjectedSite.n_residues must be >= 0, got {self.n_residues!r}.")
        if self.n_residues != len(self.residue_keys):
            raise ValueError(
                f"ProjectedSite.n_residues ({self.n_residues}) must match len(residue_keys) ({len(self.residue_keys)})."
            )
        if self.max_diameter_A < 0.0:
            raise ValueError(f"ProjectedSite.max_diameter_A must be >= 0.0, got {self.max_diameter_A!r}.")
        return self


class ProjectionResult(_StrictJsonModel):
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

    @field_validator("n_total", "n_orthosteric_masked", "n_surface_eligible", "k_cand", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, v: Any, info: Any) -> Any:
        return _reject_bool_int_before(v, f"ProjectionResult.{info.field_name}")

    @field_validator("per_residue_scores", mode="before")
    @classmethod
    def _reject_bool_per_residue_scores(cls, v: Any) -> Any:
        return _reject_bool_float_seq_before(v, "ProjectionResult.per_residue_scores")

    @field_validator("per_residue_scores", mode="after")
    @classmethod
    def _validate_finite_per_residue_scores(cls, v: list[float]) -> list[float]:
        for idx, val in enumerate(v):
            if not math.isfinite(float(val)):
                raise ValueError(f"ProjectionResult.per_residue_scores[{idx}] must be finite, got {val!r}.")
        return v

    @model_validator(mode="after")
    def _validate_domain_bounds(self) -> ProjectionResult:
        for fname in ("n_total", "n_orthosteric_masked", "n_surface_eligible", "k_cand"):
            val = int(getattr(self, fname))
            if val < 0:
                raise ValueError(f"ProjectionResult.{fname} must be >= 0, got {val!r}.")
        if self.n_total != len(self.per_residue_scores):
            raise ValueError(
                f"ProjectionResult.n_total ({self.n_total}) must match "
                f"len(per_residue_scores) ({len(self.per_residue_scores)})."
            )
        if len(self.surface_mask) != self.n_total:
            raise ValueError(
                f"ProjectionResult.surface_mask length ({len(self.surface_mask)}) must match n_total ({self.n_total})."
            )
        if len(self.distal_mask) != self.n_total:
            raise ValueError(
                f"ProjectionResult.distal_mask length ({len(self.distal_mask)}) must match n_total ({self.n_total})."
            )
        if self.n_orthosteric_masked > self.n_total:
            raise ValueError(
                f"ProjectionResult.n_orthosteric_masked ({self.n_orthosteric_masked}) must be <= "
                f"n_total ({self.n_total})."
            )
        if self.n_surface_eligible > self.n_total:
            raise ValueError(
                f"ProjectionResult.n_surface_eligible ({self.n_surface_eligible}) must be <= n_total ({self.n_total})."
            )
        if self.k_cand > self.n_surface_eligible:
            raise ValueError(
                f"ProjectionResult.k_cand ({self.k_cand}) must be <= n_surface_eligible ({self.n_surface_eligible})."
            )
        return self


__all__ = [
    "DEFAULT_DATASET_VERSION",
    "BenchmarkArchetype",
    "BenchmarkEntry",
    "BenchmarkStratum",
    "BenchmarkTier",
    "ProjectedSite",
    "ProjectionResult",
    "ResidueInfo",
    "ResolutionTier",
    "TierManifest",
    "_StrictJsonModel",
    "_loads_json_no_duplicate_keys",
    "_reject_duplicate_json_keys",
    "format_residue_key",
]
