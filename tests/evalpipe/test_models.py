"""Unit tests for evalpipe.models data schemas and canonical key formatting."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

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


def test_tier_manifest_defaults_match_v13_and_harness_ssot() -> None:
    manifest = TierManifest(tier="tier1_dev", created_utc="2026-01-01T00:00:00Z", n_entries=0, entries=[])
    assert manifest.version == "1.3"
    assert manifest.harness_version == HARNESS_VERSION
    assert evalpipe.__version__ == HARNESS_VERSION
    assert HARNESS_VERSION == "0.6.0"

    kinase_manifest = TierManifest(
        tier="aux_kinase_allostery",
        created_utc="2026-01-01T00:00:00Z",
        n_entries=0,
        entries=[],
    )
    assert kinase_manifest.tier == "aux_kinase_allostery"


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
        relay_hub_residues=["A:300", "A:305"],
        n_residues_apo=272,
    )
    assert entry.min_seq == 242
    assert entry.max_seq == 513
    assert entry.relay_hub_residues == ["A:300", "A:305"]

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
    assert default_entry.relay_hub_residues == []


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


def test_projected_site_and_projection_result_reject_nonfinite_and_bool() -> None:
    """ProjectedSite and ProjectionResult enforce finiteness and non-bool validation."""

    for bad_site_kw in (
        {"score": float("nan")},
        {"score": float("inf")},
        {"score": True},
        {"max_diameter_A": float("nan")},
        {"max_diameter_A": False},
        {"centroid_xyz": (float("inf"), 0.0, 0.0)},
        {"centroid_xyz": (0.0, True, 0.0)},
        {"centroid_xyz": (0.0, 0.0, float("-inf"))},
        {"rank": True},
        {"n_residues": False},
    ):
        base: dict[str, object] = {
            "rank": 1,
            "score": 1.0,
            "centroid_xyz": (1.0, 2.0, 3.0),
            "residue_keys": ["A:1"],
            "n_residues": 1,
            "max_diameter_A": 5.0,
        }
        base.update(bad_site_kw)
        with pytest.raises(ValidationError):
            ProjectedSite(**base)  # type: ignore[arg-type]

    for bad_proj_kw in (
        {"per_residue_scores": [0.1, float("nan")]},
        {"per_residue_scores": [0.1, float("inf")]},
        {"per_residue_scores": [True, 0.2]},
        {"n_total": True},
        {"k_cand": False},
    ):
        base_p: dict[str, object] = {
            "n_total": 2,
            "n_orthosteric_masked": 0,
            "n_surface_eligible": 2,
            "k_cand": 2,
            "used_geodesic": False,
            "per_residue_scores": [0.1, 0.2],
            "surface_mask": [True, True],
            "distal_mask": [True, True],
            "sites": [],
        }
        base_p.update(bad_proj_kw)
        with pytest.raises(ValidationError):
            ProjectionResult(**base_p)  # type: ignore[arg-type]


def test_residue_info_and_benchmark_entry_finite_nonbool_validators() -> None:
    """ResidueInfo and BenchmarkEntry reject NaN, Inf, bool, and complex values on float fields."""

    base_ri: dict[str, object] = {
        "key": "A:1",
        "chain": "A",
        "auth_seq_id": 1,
        "comp": "ALA",
        "ca_xyz": (1.0, 2.0, 3.0),
        "cb_or_centroid_xyz": (1.0, 2.0, 4.0),
        "ca_b": 20.0,
        "z_b": 0.5,
        "rsasa": 0.4,
    }
    for bad_ri in (
        {"ca_xyz": (float("nan"), 2.0, 3.0)},
        {"ca_xyz": (1.0, float("inf"), 3.0)},
        {"ca_xyz": (True, 2.0, 3.0)},
        {"cb_or_centroid_xyz": (1.0, 2.0, float("inf"))},
        {"ca_b": float("nan")},
        {"ca_b": True},
        {"z_b": float("inf")},
        {"rsasa": True},
        {"rsasa": 1.0 + 2j},
    ):
        with pytest.raises(ValidationError):
            ResidueInfo(**{**base_ri, **bad_ri})  # type: ignore[arg-type]
    assert ResidueInfo(**base_ri).rsasa == 0.4  # type: ignore[arg-type]

    base_be: dict[str, object] = {
        "target_id": "T1",
        "tier": "tier1_dev",
        "stratum": "preformed",
        "archetype": "compact_globular",
        "uniprot_id": "P00001",
        "apo_pdb": "1ABC",
        "apo_chains": ["A"],
        "apo_cif_path": "data/structures/pdb_00001abc.cif",
        "apo_resolution_A": 1.8,
        "holo_resolution_A": 2.0,
        "pocket_rmsd_A": 0.5,
        "orthosteric_residues": ["A:1"],
        "allosteric_residues": ["A:10"],
        "n_residues_apo": 20,
    }
    for bad_be in (
        {"apo_resolution_A": float("nan")},
        {"apo_resolution_A": True},
        {"holo_resolution_A": float("inf")},
        {"holo_resolution_A": False},
        {"pocket_rmsd_A": True},
        {"pocket_rmsd_A": float("nan")},
        {"pocket_rmsd_A": 0.5 + 1j},
    ):
        with pytest.raises(ValidationError):
            BenchmarkEntry(**{**base_be, **bad_be})  # type: ignore[arg-type]
    assert BenchmarkEntry(**base_be).apo_resolution_A == 1.8  # type: ignore[arg-type]


def test_models_enforce_domain_bounds() -> None:
    """ResidueInfo, BenchmarkEntry, TierManifest, ProjectedSite, and ProjectionResult enforce domain bounds."""

    base_ri: dict[str, object] = {
        "key": "A:1",
        "chain": "A",
        "auth_seq_id": 1,
        "comp": "ALA",
        "ca_xyz": (0.0, 0.0, 0.0),
        "cb_or_centroid_xyz": (0.0, 1.0, 0.0),
        "ca_b": 0.0,
        "z_b": 0.0,
        "rsasa": 0.5,
        "ca_neighbors_10a": 0,
    }
    assert ResidueInfo(**base_ri).ca_b == 0.0  # type: ignore[arg-type]
    for bad_ri in ({"rsasa": -0.5}, {"rsasa": 2.5}, {"ca_neighbors_10a": -3}, {"ca_b": -10.0}):
        with pytest.raises(ValidationError):
            ResidueInfo(**{**base_ri, **bad_ri})  # type: ignore[arg-type]

    base_be: dict[str, object] = {
        "target_id": "T1",
        "tier": "tier1_dev",
        "stratum": "preformed",
        "archetype": "compact_globular",
        "uniprot_id": "P00001",
        "apo_pdb": "1ABC",
        "apo_chains": ["A"],
        "apo_cif_path": "data/structures/x.cif",
        "apo_resolution_A": 1.8,
        "holo_resolution_A": 2.0,
        "pocket_rmsd_A": 0.0,
        "orthosteric_residues": ["A:1"],
        "allosteric_residues": ["A:10"],
        "n_residues_apo": 20,
        "min_seq": -5,
        "max_seq": 20,
    }
    assert BenchmarkEntry(**base_be).min_seq == -5  # type: ignore[arg-type]
    for bad_be in (
        {"apo_resolution_A": -1.0},
        {"apo_resolution_A": 0.0},
        {"holo_resolution_A": -2.0},
        {"holo_resolution_A": 0.0},
        {"pocket_rmsd_A": -0.5},
        {"n_residues_apo": -5},
        {"n_residues_apo": 0},
        {"min_seq": 100, "max_seq": 10},
    ):
        with pytest.raises(ValidationError):
            BenchmarkEntry(**{**base_be, **bad_be})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        TierManifest(tier="tier1_dev", created_utc="2026-01-01T00:00:00Z", n_entries=-1, entries=[])

    base_ps: dict[str, object] = {
        "rank": 1,
        "score": 1.0,
        "centroid_xyz": (0.0, 0.0, 0.0),
        "residue_keys": ["A:1"],
        "n_residues": 1,
        "max_diameter_A": 0.0,
    }
    assert ProjectedSite(**base_ps).max_diameter_A == 0.0  # type: ignore[arg-type]
    for bad_ps in ({"rank": 0}, {"rank": -1}, {"n_residues": -1}, {"max_diameter_A": -5.0}):
        with pytest.raises(ValidationError):
            ProjectedSite(**{**base_ps, **bad_ps})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ProjectionResult(
            n_total=-1,
            n_orthosteric_masked=0,
            n_surface_eligible=0,
            k_cand=0,
            used_geodesic=False,
            per_residue_scores=[],
            surface_mask=[],
            distal_mask=[],
            sites=[],
        )


def test_models_enforce_cross_field_consistency() -> None:
    """TierManifest, ProjectedSite, and ProjectionResult enforce cross-field count consistency."""

    # TierManifest: n_entries != len(entries)
    with pytest.raises(ValidationError, match="n_entries"):
        TierManifest(tier="tier1_dev", created_utc="2026-01-01T00:00:00Z", n_entries=2, entries=[])

    # ProjectedSite: n_residues != len(residue_keys)
    with pytest.raises(ValidationError, match="n_residues"):
        ProjectedSite(
            rank=1,
            score=1.0,
            centroid_xyz=(0.0, 0.0, 0.0),
            residue_keys=["A:1", "A:2"],
            n_residues=5,
            max_diameter_A=3.0,
        )

    # ProjectionResult cross-field checks
    base_pr: dict[str, object] = {
        "n_total": 3,
        "n_orthosteric_masked": 0,
        "n_surface_eligible": 2,
        "k_cand": 2,
        "used_geodesic": False,
        "per_residue_scores": [0.1, 0.2, 0.3],
        "surface_mask": [True, True, False],
        "distal_mask": [True, True, True],
        "sites": [],
    }
    assert ProjectionResult(**base_pr).k_cand == 2  # type: ignore[arg-type]
    for bad_pr in (
        {"n_total": 5},
        {"surface_mask": [True, True]},
        {"surface_mask": [], "distal_mask": []},
        {"distal_mask": [True]},
        {"n_orthosteric_masked": 99},
        {"n_surface_eligible": 50},
        {"k_cand": 3},
    ):
        with pytest.raises(ValidationError):
            ProjectionResult(**{**base_pr, **bad_pr})  # type: ignore[arg-type]
