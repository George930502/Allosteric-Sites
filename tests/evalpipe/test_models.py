"""Unit tests for evalpipe.models data schemas and canonical key formatting."""

from __future__ import annotations

import evalpipe
from evalpipe import HARNESS_VERSION
from evalpipe.models import (
    BenchmarkEntry,
    ProjectedSite,
    ProjectionResult,
    ResidueInfo,
    ResolutionTier,
    TierManifest,
    format_residue_key,
)


def test_format_residue_key_handles_insertion_codes() -> None:
    assert format_residue_key("A", 100, "A") == "A:100A"
    assert format_residue_key("B", 61, "?") == "B:61"
    assert format_residue_key("A", 12, ".") == "A:12"
    assert format_residue_key("A-2", -5, "") == "A-2:-5"
    assert format_residue_key("A", 42, "  ") == "A:42"


def test_tier_manifest_defaults_match_v12_and_harness_ssot() -> None:
    manifest = TierManifest(tier="tier1_dev", created_utc="2026-01-01T00:00:00Z", n_entries=0, entries=[])
    assert manifest.version == "1.2"
    assert manifest.harness_version == HARNESS_VERSION
    assert evalpipe.__version__ == HARNESS_VERSION
    assert HARNESS_VERSION == "0.5.1"


def test_benchmark_entry_supports_declarative_seq_bounds() -> None:
    entry = BenchmarkEntry(
        target_id="DECL_BOUNDS_TEST",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00001",
        apo_pdb="1AAA",
        apo_chains=["A"],
        apo_cif_path="data/structures/pdb_00001aaa.cif",
        apo_resolution_A=1.8,
        min_seq=242,
        max_seq=513,
        orthosteric_residues=["A:250"],
        allosteric_residues=["A:450"],
        n_residues_apo=272,
    )
    assert entry.min_seq == 242
    assert entry.max_seq == 513

    default_entry = BenchmarkEntry(
        target_id="DECL_DEFAULT_TEST",
        tier="tier1_dev",
        stratum="cryptic",
        archetype="cryptic_rearranged",
        uniprot_id="P00002",
        apo_pdb="1BBB",
        apo_chains=["A"],
        apo_cif_path="data/structures/pdb_00001bbb.cif",
        apo_resolution_A=2.0,
        orthosteric_residues=[],
        allosteric_residues=[],
        n_residues_apo=100,
    )
    assert default_entry.min_seq is None
    assert default_entry.max_seq is None


def test_resolution_tier_residue_info_and_projection_models() -> None:
    res = ResidueInfo(
        key="A:1",
        chain="A",
        auth_seq_id=1,
        comp="ALA",
        ca_xyz=(0.0, 0.0, 0.0),
        cb_or_centroid_xyz=(0.0, 1.5, 0.0),
        rsasa=0.45,
        ca_neighbors_10a=5,
    )
    assert res.key == "A:1"
    assert ResolutionTier.R1.value == "R1"
    assert ResolutionTier.R2.value == "R2"
    assert ResolutionTier.R3.value == "R3"

    site = ProjectedSite(
        rank=1,
        score=2.5,
        centroid_xyz=(1.0, 2.0, 3.0),
        residue_keys=["A:1", "A:2", "A:3"],
        n_residues=3,
        max_diameter_A=8.5,
    )
    proj = ProjectionResult(
        n_total=10,
        n_orthosteric_masked=2,
        n_surface_eligible=7,
        k_cand=7,
        used_geodesic=False,
        per_residue_scores=[0.1] * 10,
        sites=[site],
        distal_mask=[True] * 8 + [False, False],
        surface_mask=[True] * 7 + [False] * 3,
    )
    assert proj.sites[0].n_residues == 3
    assert proj.n_orthosteric_masked == 2
    assert proj.n_surface_eligible == 7
