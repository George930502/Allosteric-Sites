"""Tests for evalpipe.projection: size-invariant projection, masking, geodesic clustering, and diagnostics."""

from __future__ import annotations

import inspect
import math
import warnings
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from evalpipe.hygiene import CleanedStructure, extract_partner_contacts, load_and_clean_structure
from evalpipe.metrics import evaluate_top5_hits, jaccard_index
from evalpipe.models import ResidueInfo, ResolutionTier
from evalpipe.projection import (
    build_surface_and_distal_mask,
    compute_coarse_block_diagnostics,
    compute_geodesic_distance_matrix,
    compute_k_cand,
    compute_oracle_ceiling_max_ji,
    compute_ortho_exclusion_mask,
    detect_elongated_coiled_coil,
    extract_native_discrete_pocket_sites,
    project_cleaned_structure,
    project_raw_scores_to_residues,
    project_symmetry_collapsed_top5_sites,
    project_to_top5_sites,
)


def test_project_raw_scores_residue_modes() -> None:
    raw = np.array([1.0, 3.0, np.nan, 5.0, np.inf])
    s_raw = project_raw_scores_to_residues(raw, mode="residue")
    assert np.all(np.isfinite(s_raw))
    assert np.allclose(s_raw, [1.0, 3.0, 0.0, 5.0, 0.0])

    s_mm = project_raw_scores_to_residues([2.0, 4.0, 6.0], mode="residue", normalize="minmax")
    assert np.allclose(s_mm, [0.0, 0.5, 1.0])

    s_rank = project_raw_scores_to_residues([10.0, 30.0, 20.0], mode="residue", normalize="rank")
    assert np.allclose(s_rank, [0.0, 1.0, 0.5])

    s_dict = project_raw_scores_to_residues({1: 2.5, 3: 4.0}, mode="residue", n_residues=4)
    assert np.allclose(s_dict, [0.0, 2.5, 0.0, 4.0])


def test_project_raw_scores_edge_degree_norm_and_max() -> None:
    mat = np.zeros((4, 4), dtype=np.float64)
    mat[0, 1] = mat[1, 0] = 2.0
    mat[0, 2] = mat[2, 0] = 4.0
    mat[1, 2] = mat[2, 1] = 6.0
    mat[0, 0] = 999.0

    s_mean = project_raw_scores_to_residues(mat, mode="edge", edge_agg="degree_mean")
    assert np.allclose(s_mean, [3.0, 4.0, 5.0, 0.0])

    s_max = project_raw_scores_to_residues(mat, mode="edge", edge_agg="max")
    assert np.allclose(s_max, [4.0, 6.0, 6.0, 0.0])


def test_project_raw_scores_pocket_overlapping() -> None:
    pockets = [([1, 2, 3], 0.4), ([2, 3, 4], 0.85)]
    s = project_raw_scores_to_residues(pockets, mode="pocket", n_residues=6)
    assert np.allclose(s, [0.0, 0.4, 0.85, 0.85, 0.85, 0.0])


def test_compute_k_cand_scaling() -> None:
    """Compact proteins retain >= 60 slots (5x12-res pockets), large proteins follow 1.3*n^(2/3)."""
    assert compute_k_cand(0) == 0
    assert compute_k_cand(10) == 10
    assert compute_k_cand(14) == 14
    assert compute_k_cand(15) == 15
    assert compute_k_cand(30) == 15
    assert compute_k_cand(77) == 30
    assert compute_k_cand(77) / 77.0 <= 0.40
    assert compute_k_cand(120) == 48
    assert compute_k_cand(150) == 60
    assert compute_k_cand(192) == 60
    assert compute_k_cand(200) == 60
    assert compute_k_cand(451) == math.ceil(1.3 * (451 ** (2.0 / 3.0)))
    assert compute_k_cand(775) == math.ceil(1.3 * (775 ** (2.0 / 3.0)))
    assert (
        compute_k_cand(77)
        < compute_k_cand(120)
        < compute_k_cand(150)
        <= compute_k_cand(200)
        < compute_k_cand(451)
        < compute_k_cand(775)
    )


def test_build_surface_and_distal_mask_and_shared_ortho_exclusion() -> None:
    ca = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [15.0, 0.0, 0.0],
            [30.0, 0.0, 0.0],
        ]
    )
    partner = np.array([[18.5, 0.0, 0.0]])
    rsasa = np.array([0.5, 0.5, 0.5, 0.5])
    neigh = np.array([5, 5, 5, 5])

    ortho_excl = compute_ortho_exclusion_mask(
        4,
        ca,
        ortho_indices=[0],
        ortho_partner_coords=partner,
        ortho_buffer_A=4.5,
    )
    assert ortho_excl.tolist() == [True, False, True, False]

    distal, surface, eligible = build_surface_and_distal_mask(
        ca, None, rsasa, neigh, ortho_indices=[0], ortho_partner_coords=partner, ortho_buffer_A=4.5
    )
    assert distal.tolist() == [False, True, False, True]
    assert surface.tolist() == [True, True, True, True]
    assert eligible.tolist() == [False, True, False, True]

    distal_none, _, eligible_none = build_surface_and_distal_mask(
        ca, None, rsasa, neigh, ortho_indices=[0], ortho_partner_coords=None, ortho_buffer_A=4.5
    )
    assert distal_none.tolist() == [False, True, True, True]
    assert eligible_none.tolist() == [False, True, True, True]


def test_geodesic_distance_separates_non_contacting_strands() -> None:
    chain_a = np.column_stack([np.arange(10) * 3.8, np.zeros(10), np.zeros(10)])
    bridge = np.array([[34.2, 6.0, 0.0]])
    chain_b = np.column_stack([np.arange(9, -1, -1) * 3.8, np.full(10, 12.0), np.zeros(10)])
    coords = np.vstack([chain_a, bridge, chain_b])

    geo = compute_geodesic_distance_matrix(coords, contact_cutoff_A=8.0)
    euclid = cdist(coords, coords)
    assert np.all(np.isfinite(geo))
    assert euclid[0, 20] == pytest.approx(12.0)
    assert geo[0, 20] > 60.0


@pytest.mark.requires_structures
def test_1opl_myristoyl_surface_retention(
    repo_paths: dict[str, Path],
    ref_site_keys: dict[str, list[str]],
) -> None:
    struct = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00001opl.cif", chains=["A"])
    ortho_idx = [struct.key_to_idx[k] for k in ref_site_keys["opl_ortho"] if k in struct.key_to_idx]
    myr_idx = [struct.key_to_idx[k] for k in ref_site_keys["opl_myristoyl"] if k in struct.key_to_idx]
    assert len(myr_idx) == 20

    _distal, surface, eligible = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
    )
    assert float(surface[myr_idx].mean()) >= 0.95
    assert float(eligible[myr_idx].mean()) >= 0.95


@pytest.mark.requires_structures
def test_4obe_switch2_surface_retention(
    repo_paths: dict[str, Path],
    ref_site_keys: dict[str, list[str]],
) -> None:
    """4OBE Switch-II eligible_mask retention is 14/14 (100%)."""
    cif = repo_paths["struct_dir"] / "pdb_00004obe.cif"
    struct = load_and_clean_structure(cif, chains=["B"])
    gdp_contacts = extract_partner_contacts(cif, protein_chains=["B"], ligand_comps=["GDP", "MG"])
    ortho_idx = [struct.key_to_idx[k] for k in ref_site_keys["obe_ortho"] if k in struct.key_to_idx]
    sw2_idx = [struct.key_to_idx[k] for k in ref_site_keys["obe_switch2"] if k in struct.key_to_idx]
    assert len(sw2_idx) == 14

    _distal, surface, eligible = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
        ortho_partner_coords=None,
    )
    assert float(surface[sw2_idx].mean()) == 1.0
    assert int(eligible[sw2_idx].sum()) == 14

    _, _, eligible_partner = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
        ortho_partner_coords=gdp_contacts["partner_coords"],
    )
    assert int(eligible_partner[sw2_idx].sum()) == 14


@pytest.mark.requires_structures
@pytest.mark.parametrize(
    ("cif_name", "chains", "max_seq", "ortho_key_group", "expect_geodesic"),
    [
        ("pdb_00004obe.cif", ["B"], None, "obe_ortho", False),
        ("pdb_00001opl.cif", ["A"], None, "opl_ortho", False),
        ("pdb_00005tby.cif", ["A"], 780, "5tby_proxy", False),
        ("pdb_00001nkp.cif", ["A", "B"], None, "1nkp_proxy", True),
    ],
)
def test_real_structures_projection_invariants(
    repo_paths: dict[str, Path],
    ref_site_keys: dict[str, list[str]],
    cif_name: str,
    chains: list[str],
    max_seq: int | None,
    ortho_key_group: str,
    expect_geodesic: bool,
) -> None:
    ortho_lookup = {
        "obe_ortho": ref_site_keys["obe_ortho"],
        "opl_ortho": ref_site_keys["opl_ortho"],
        "5tby_proxy": ["A:180", "A:181", "A:182", "A:183", "A:184"],
        "1nkp_proxy": ["A:910", "A:914", "B:215", "B:219"],
    }
    struct = load_and_clean_structure(repo_paths["struct_dir"] / cif_name, chains=chains, max_seq=max_seq)
    rng = np.random.default_rng(42)
    raw_scores = rng.uniform(0.0, 1.0, size=len(struct.residues))

    res = project_cleaned_structure(struct, raw_scores, ortho_keys=ortho_lookup[ortho_key_group])
    assert res.n_total == len(struct.residues)
    assert res.k_cand == compute_k_cand(res.n_surface_eligible)
    assert res.used_geodesic is expect_geodesic
    assert detect_elongated_coiled_coil(struct.ca_coords) is expect_geodesic
    assert np.all(np.isfinite(res.per_residue_scores))
    assert 1 <= len(res.sites) <= 5

    centroids = []
    for idx, site in enumerate(res.sites, start=1):
        assert site.rank == idx
        assert site.n_residues >= 3
        assert site.n_residues == len(site.residue_keys)
        assert math.isfinite(site.score)
        assert math.isfinite(site.max_diameter_A)
        assert site.max_diameter_A <= 24.0 + 1e-9
        centroids.append(np.array(site.centroid_xyz, dtype=np.float64))

    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            assert float(np.linalg.norm(centroids[i] - centroids[j])) >= 8.0 - 1e-9


@pytest.mark.requires_structures
def test_planted_signal_recovery_and_zero_percolation(
    repo_paths: dict[str, Path],
    ref_site_keys: dict[str, list[str]],
) -> None:
    """Planted-signal Top-1 JI >= 0.50 on 4OBE and >= 0.70 on 1OPL, with zero percolation on 5TBY."""
    rng = np.random.default_rng(42)

    s4 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00004obe.cif", chains=["B"])
    sw2_idx = [s4.key_to_idx[k] for k in ref_site_keys["obe_switch2"]]
    sc4 = rng.uniform(0.0, 0.1, size=len(s4.residues))
    sc4[sw2_idx] = 1.0
    res4 = project_cleaned_structure(s4, sc4, ortho_keys=ref_site_keys["obe_ortho"])
    assert jaccard_index(res4.sites[0].residue_keys, ref_site_keys["obe_switch2"]) >= 0.50
    assert res4.sites[0].max_diameter_A <= 24.0 + 1e-9

    s1 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00001opl.cif", chains=["A"])
    myr_idx = [s1.key_to_idx[k] for k in ref_site_keys["opl_myristoyl"]]
    sc1 = rng.uniform(0.0, 0.1, size=len(s1.residues))
    sc1[myr_idx] = 1.0
    res1 = project_cleaned_structure(s1, sc1, ortho_keys=ref_site_keys["opl_ortho"])
    assert jaccard_index(res1.sites[0].residue_keys, ref_site_keys["opl_myristoyl"]) >= 0.70
    assert res1.sites[0].max_diameter_A <= 24.0 + 1e-9

    s5 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00005tby.cif", chains=["A"], max_seq=780)
    sc5 = rng.uniform(0.0, 1.0, size=len(s5.residues))
    res5 = project_cleaned_structure(s5, sc5, ortho_keys=["A:180", "A:181", "A:182", "A:183", "A:184"])
    assert 1 <= len(res5.sites) <= 5
    for site in res5.sites:
        assert site.max_diameter_A <= 24.0 + 1e-9
        assert site.n_residues <= 20


@pytest.mark.requires_structures
def test_10seed_gaussian_noise_cohesive_clustering(
    repo_paths: dict[str, Path],
    ref_site_keys: dict[str, list[str]],
) -> None:
    """Cohesive core clustering recovers 4OBE (>= 0.55) and 1OPL (>= 0.75) across 10 noise seeds."""
    obe_full_21 = [
        "B:9",
        "B:10",
        "B:11",
        "B:12",
        "B:13",
        "B:16",
        "B:34",
        *ref_site_keys["obe_switch2"],
    ]
    s4 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00004obe.cif", chains=["B"])
    s1 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00001opl.cif", chains=["A"])
    sw2_idx = [s4.key_to_idx[k] for k in ref_site_keys["obe_switch2"]]
    full_idx = [s4.key_to_idx[k] for k in obe_full_21]
    myr_idx = [s1.key_to_idx[k] for k in ref_site_keys["opl_myristoyl"]]

    for seed in range(10):
        rng = np.random.default_rng(seed)
        sc4_d = rng.normal(0.0, 1.0, size=len(s4.residues))
        sc4_d[sw2_idx] = rng.normal(5.0, 0.2, size=len(sw2_idx))
        res4_d = project_cleaned_structure(s4, sc4_d, ortho_keys=ref_site_keys["obe_ortho"])
        assert jaccard_index(res4_d.sites[0].residue_keys, ref_site_keys["obe_switch2"]) >= 0.55
        assert all(site.max_diameter_A <= 24.0 + 1e-9 for site in res4_d.sites)

        rng_f = np.random.default_rng(seed)
        sc4_f = rng_f.normal(0.0, 1.0, size=len(s4.residues))
        sc4_f[full_idx] = rng_f.normal(5.0, 0.2, size=len(full_idx))
        res4_f = project_cleaned_structure(s4, sc4_f, ortho_keys=ref_site_keys["obe_ortho"])
        assert jaccard_index(res4_f.sites[0].residue_keys, obe_full_21) >= 0.55
        assert all(site.max_diameter_A <= 24.0 + 1e-9 for site in res4_f.sites)

        rng_1 = np.random.default_rng(seed)
        sc1 = rng_1.normal(0.0, 1.0, size=len(s1.residues))
        sc1[myr_idx] = rng_1.normal(5.0, 0.2, size=len(myr_idx))
        res1 = project_cleaned_structure(s1, sc1, ortho_keys=ref_site_keys["opl_ortho"])
        assert jaccard_index(res1.sites[0].residue_keys, ref_site_keys["opl_myristoyl"]) >= 0.75
        assert all(site.max_diameter_A <= 24.0 + 1e-9 for site in res1.sites)

    for const_val in (0.0, 7.5):
        res_c = project_cleaned_structure(
            s4, np.full(len(s4.residues), const_val, dtype=np.float64), ortho_keys=ref_site_keys["obe_ortho"]
        )
        assert np.all(np.isfinite(res_c.per_residue_scores))
        for site in res_c.sites:
            assert math.isfinite(site.score)
            assert math.isfinite(site.max_diameter_A)
            assert site.max_diameter_A <= 24.0 + 1e-9


@pytest.mark.requires_structures
def test_projection_permutation_invariance(
    repo_paths: dict[str, Path],
    ref_site_keys: dict[str, list[str]],
) -> None:
    """project_to_top5_sites is strictly invariant to residue-order permutations even with 50% tied scores."""
    s4 = load_and_clean_structure(repo_paths["struct_dir"] / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    keys = [r.key for r in s4.residues]
    ortho_idx = [s4.key_to_idx[k] for k in ref_site_keys["obe_ortho"] if k in s4.key_to_idx]
    tied_scores = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n)], dtype=np.float64)

    base_proj = project_to_top5_sites(
        tied_scores,
        s4.ca_coords,
        keys,
        heavy_atoms_by_idx=s4.heavy_atoms_by_idx,
        rsasa=s4.rsasa_array,
        ca_neighbors_10a=s4.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
    )

    for seed in (101, 202, 303):
        perm = np.random.default_rng(seed).permutation(n)
        inv_perm = np.empty(n, dtype=int)
        inv_perm[perm] = np.arange(n)

        perm_proj = project_to_top5_sites(
            tied_scores[perm],
            s4.ca_coords[perm],
            [keys[i] for i in perm],
            heavy_atoms_by_idx=[s4.heavy_atoms_by_idx[i] for i in perm],
            rsasa=s4.rsasa_array[perm],
            ca_neighbors_10a=s4.ca_neighbors_10a_array[perm],
            ortho_indices=[int(inv_perm[i]) for i in ortho_idx],
        )
        assert len(perm_proj.sites) == len(base_proj.sites)
        for s_base, s_perm in zip(base_proj.sites, perm_proj.sites, strict=True):
            assert s_perm.residue_keys == s_base.residue_keys
            assert s_perm.score == pytest.approx(s_base.score, abs=1e-12)
            assert jaccard_index(s_perm.residue_keys, s_base.residue_keys) == 1.0


def test_sparse_zero_projection_no_zero_admission_no_chain_a_bias(make_sphere_points: Any) -> None:
    """Sparse non-negative scores cap k_cand at n_positive and exclude zero-scored residues."""
    n_chain = 100
    n = 2 * n_chain
    coords = make_sphere_points(n, radius=24.0)
    keys = [f"A:{i + 1}" for i in range(n_chain)] + [f"B:{i + 1}" for i in range(n_chain)]

    scores = np.zeros(n, dtype=np.float64)
    seed_b = n_chain + 20
    d_from_seed = np.linalg.norm(coords[n_chain:] - coords[seed_b], axis=1)
    pocket_b = n_chain + np.argsort(d_from_seed)[:12]
    scores[pocket_b] = np.linspace(1.0, 2.5, 12)

    proj = project_to_top5_sites(scores=scores, ca_coords=coords, residue_keys=keys, ortho_indices=[0, 1, 2])
    assert proj.k_cand == 12
    assert len(proj.sites) >= 1
    for site in proj.sites:
        assert all(k.startswith("B:") for k in site.residue_keys)
        for k in site.residue_keys:
            assert scores[keys.index(k)] > 0.0

    perm = np.random.default_rng(123).permutation(n)
    proj_perm = project_to_top5_sites(
        scores=scores[perm],
        ca_coords=coords[perm],
        residue_keys=[keys[int(i)] for i in perm],
        ortho_indices=[int(np.where(perm == i)[0][0]) for i in (0, 1, 2)],
    )
    assert proj_perm.k_cand == proj.k_cand
    assert [s.residue_keys for s in proj_perm.sites] == [s.residue_keys for s in proj.sites]


def test_probit_monotone_invariance_and_homodimer_tie_symmetry(make_sphere_points: Any) -> None:
    """Rank-based probit projection is monotone-invariant and admits tied homodimer chains symmetrically."""
    rng = np.random.default_rng(123)
    n = 120
    ca = make_sphere_points(n, radius=20.0)
    keys = [f"A:{i + 1}" for i in range(60)] + [f"B:{i + 1}" for i in range(60)]
    rsasa = np.full(n, 0.5)
    neigh = np.full(n, 5.0)

    z = rng.normal(0.0, 1.0, size=n)
    z[10:20] += 2.5
    ht = np.exp(np.clip(1.5 * z, -10.0, 10.0))
    p_z = project_to_top5_sites(z, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    p_ht = project_to_top5_sites(ht, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    assert [s.residue_keys for s in p_z.sites] == [s.residue_keys for s in p_ht.sites]

    sp0 = np.zeros(n)
    sp0[10:20] = 2.0
    sp0[70:80] = 1.5
    speps = np.where(sp0 == 0.0, 1e-6, sp0)
    p_0 = project_to_top5_sites(sp0, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    p_eps = project_to_top5_sites(speps, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    assert [s.residue_keys for s in p_0.sites] == [s.residue_keys for s in p_eps.sites]

    tied = np.zeros(n)
    tied[10:35] = 1.0
    tied[70:95] = 1.0
    p_tied = project_to_top5_sites(tied, ca, keys, rsasa=rsasa, ca_neighbors_10a=neigh, ortho_indices=[0, 1, 2])
    emitted_keys = [k for s in p_tied.sites for k in s.residue_keys]
    assert sum(1 for k in emitted_keys if k.startswith("A:")) > 0
    assert sum(1 for k in emitted_keys if k.startswith("B:")) > 0


def test_projection_no_50pct_cliff_compact_5pockets_tight_ties_and_chain_symmetry(
    make_sphere_points: Any,
) -> None:
    """Uniform probit eliminates 49%->51% floor cliffs, recovers 5 compact pockets, and interleaves tied chains."""
    n = 200
    coords = make_sphere_points(n, radius=26.0)
    keys = [f"A:{i + 1}" for i in range(n)]
    rng = np.random.default_rng(77)
    base_scores = rng.uniform(0.1, 1.0, size=n)
    order = np.argsort(base_scores)
    s49 = base_scores.copy()
    s49[order[:98]] = 0.0
    s51 = base_scores.copy()
    s51[order[:102]] = 0.0
    p49 = project_to_top5_sites(s49, coords, keys, ortho_indices=())
    p51 = project_to_top5_sites(s51, coords, keys, ortho_indices=())
    assert [s.residue_keys for s in p49.sites] == [s.residue_keys for s in p51.sites]

    n_compact = 150
    c_compact = make_sphere_points(n_compact, radius=25.0)
    k_compact = [f"A:{i + 1}" for i in range(n_compact)]
    centers = np.array(
        [
            [25.0, 0.0, 0.0],
            [-25.0, 0.0, 0.0],
            [0.0, 25.0, 0.0],
            [0.0, -25.0, 0.0],
            [0.0, 0.0, 25.0],
        ],
        dtype=np.float64,
    )
    sc_5p = np.zeros(n_compact, dtype=np.float64)
    used_mask = np.zeros(n_compact, dtype=bool)
    for p_idx, ctr in enumerate(centers):
        dists = np.linalg.norm(c_compact - ctr[None, :], axis=1)
        dists[used_mask] = 1e9
        chosen = np.argsort(dists)[:12]
        used_mask[chosen] = True
        sc_5p[chosen] = 5.0 - 0.5 * p_idx
    p_5p = project_to_top5_sites(sc_5p, c_compact, k_compact, ortho_indices=())
    assert p_5p.k_cand == 60
    assert len(p_5p.sites) == 5

    n_big = 400
    c_big = make_sphere_points(n_big, radius=32.0)
    k_big = [f"A:{i + 1}" for i in range(200)] + [f"B:{i + 1}" for i in range(200)]
    sc_tie = np.zeros(n_big, dtype=np.float64)
    sc_tie[:150] = 1.0
    p_tie = project_to_top5_sites(sc_tie, c_big, k_big, ortho_indices=())
    assert p_tie.k_cand <= compute_k_cand(n_big) + 2

    pocket_coords: list[np.ndarray] = []
    pocket_keys: list[str] = []
    pocket_scores: list[float] = []
    offsets_a = [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [80.0, 0.0, 0.0]]
    offsets_b = [[0.0, 40.0, 0.0], [40.0, 40.0, 0.0], [80.0, 40.0, 0.0]]
    for p_idx, off in enumerate(offsets_a):
        for r_i in range(6):
            pocket_coords.append(np.array(off) + np.array([r_i * 1.5, 0.0, 0.0]))
            pocket_keys.append(f"A:{100 * (p_idx + 1) + r_i}")
            pocket_scores.append(1.0)
    for p_idx, off in enumerate(offsets_b):
        for r_i in range(6):
            pocket_coords.append(np.array(off) + np.array([r_i * 1.5, 0.0, 0.0]))
            pocket_keys.append(f"B:{100 * (p_idx + 1) + r_i}")
            pocket_scores.append(1.0)
    for bg_i in range(120):
        pocket_coords.append(np.array([bg_i * 2.0, -50.0, 0.0]))
        pocket_keys.append(f"A:{900 + bg_i}")
        pocket_scores.append(0.0)
    p_sym = project_to_top5_sites(
        np.asarray(pocket_scores),
        np.vstack(pocket_coords),
        pocket_keys,
        ortho_indices=(),
    )
    assert len(p_sym.sites) == 5
    site_chains = [s.residue_keys[0].split(":")[0] for s in p_sym.sites]
    assert site_chains[:2] == ["A", "B"]


def test_ortho_buffer_default_zero_and_secondary_mask_exclusion() -> None:
    """Default ortho_buffer_A=0.0 and exclude_indices mask secondary allosteric sites."""
    assert inspect.signature(build_surface_and_distal_mask).parameters["ortho_buffer_A"].default == 0.0
    assert inspect.signature(project_to_top5_sites).parameters["ortho_buffer_A"].default == 0.0

    ca = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [15.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    partner = np.array([[0.5, 0.0, 0.0]])
    dmask_default, _, _ = build_surface_and_distal_mask(
        ca, None, np.ones(4), np.zeros(4), ortho_indices=[0], ortho_partner_coords=partner
    )
    assert dmask_default.tolist() == [False, True, True, True]

    coords, keys, scores = [], [], []
    for i in range(5):
        coords.append(np.array([i * 1.5, 0.0, 0.0]))
        keys.append(f"A:{i + 1}")
        scores.append(10.0)
    for i in range(5):
        coords.append(np.array([40.0 + i * 1.5, 0.0, 0.0]))
        keys.append(f"A:{100 + i}")
        scores.append(5.0)
    for i in range(50):
        coords.append(np.array([80.0 + i * 2.0, 10.0, 0.0]))
        keys.append(f"A:{200 + i}")
        scores.append(0.0)

    proj = project_to_top5_sites(
        np.asarray(scores),
        np.vstack(coords),
        keys,
        ortho_indices=(),
        exclude_indices=[0, 1, 2, 3, 4],
    )
    assert not any(proj.distal_mask[i] for i in range(5))
    emitted_keys = {k for s in proj.sites for k in s.residue_keys}
    assert not any(f"A:{i + 1}" in emitted_keys for i in range(5))
    assert proj.sites and set(proj.sites[0].residue_keys) == {f"A:{100 + i}" for i in range(5)}


def test_oracle_ceiling_symmetry_collapsed_and_native_pocket_diagnostics() -> None:
    """Oracle ceiling, symmetry-collapsed Top-5, and native discrete pocket diagnostics."""

    def _build_struct(coords_list: list[np.ndarray], chain_seq: list[tuple[str, int]]) -> CleanedStructure:
        coords = np.vstack(coords_list).astype(np.float64)
        n = coords.shape[0]
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        residues = [
            ResidueInfo(
                key=f"{ch}:{seq}",
                chain=ch,
                auth_seq_id=seq,
                comp="ALA",
                ca_xyz=tuple(coords[i].tolist()),
                cb_or_centroid_xyz=tuple(coords[i].tolist()),
                rsasa=0.7,
                ca_neighbors_10a=4,
            )
            for i, (ch, seq) in enumerate(chain_seq)
        ]
        return CleanedStructure(
            pdb_id="DIAG",
            cif_path="diag.cif",
            chains=sorted({ch for ch, _ in chain_seq}),
            method="X-RAY DIFFRACTION",
            resolution_A=2.0,
            title="Diagnostics test",
            resolution_tier=ResolutionTier.R1,
            b_factor_valid=True,
            b_factor_reason="ok",
            stripped_het_counts={},
            residues=residues,
            ca_coords=coords,
            cb_coords=coords.copy(),
            rsasa_array=np.full(n, 0.7),
            ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
            z_b_array=np.zeros(n),
            ca_dmat=dmat,
            key_to_idx={r.key: i for i, r in enumerate(residues)},
            heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
        )

    elong_coords = [np.array([i * 3.0, 0.0, 0.0]) for i in range(12)]
    elong_cs = [("A", i + 1) for i in range(12)]
    for i in range(60):
        elong_coords.append(np.array([i * 2.0, 50.0, 0.0]))
        elong_cs.append(("A", 100 + i))
    st_elong = _build_struct(elong_coords, elong_cs)
    allo_elong = [f"A:{i + 1}" for i in range(12)]
    ceil_ji = compute_oracle_ceiling_max_ji(st_elong, allo_elong, ortho_keys=())
    assert 0.5 < ceil_ji < 1.0

    disc_scores = np.array([1.0] * 12 + [0.0] * 60, dtype=np.float64)
    nat_sites = extract_native_discrete_pocket_sites(st_elong, disc_scores)
    assert nat_sites is not None
    nat_hits = evaluate_top5_hits(nat_sites, allo_elong)
    assert nat_hits["max_ji_top5"] == pytest.approx(1.0)
    assert nat_hits["top5_hit"] is True

    cont_scores = np.linspace(0.01, 1.0, len(st_elong.residues))
    assert extract_native_discrete_pocket_sites(st_elong, cont_scores) is None

    hex_coords: list[np.ndarray] = []
    hex_cs: list[tuple[str, int]] = []
    hex_scores: list[float] = []
    chains = ["A", "B", "C", "D", "E", "F"]
    for c_idx, ch in enumerate(chains):
        base_x = c_idx * 40.0
        for r in range(5):
            hex_coords.append(np.array([base_x + r * 1.5, 0.0, 0.0]))
            hex_cs.append((ch, r + 1))
            hex_scores.append(10.0)
        for r in range(5):
            hex_coords.append(np.array([base_x + r * 1.5, 25.0, 0.0]))
            hex_cs.append((ch, 20 + r))
            hex_scores.append(5.0)
        for r in range(20):
            hex_coords.append(np.array([base_x + r * 1.5, 60.0, 0.0]))
            hex_cs.append((ch, 100 + r))
            hex_scores.append(0.0)

    st_hex = _build_struct(hex_coords, hex_cs)
    true_sites_hex = [[f"{ch}:{20 + r}" for r in range(5)] for ch in chains]
    true_union_hex = [k for s in true_sites_hex for k in s]
    raw_proj = project_cleaned_structure(st_hex, hex_scores)
    raw_hits = evaluate_top5_hits(raw_proj.sites, true_union_hex, true_sites=true_sites_hex)
    assert raw_hits["top5_hit"] is False

    sym_sites = project_symmetry_collapsed_top5_sites(st_hex, hex_scores)
    sym_hits = evaluate_top5_hits(sym_sites, true_union_hex, true_sites=true_sites_hex)
    assert sym_hits["top5_hit"] is True
    assert sym_hits["max_ji_top5"] == pytest.approx(1.0)


def test_coarse_block_medoid_numbering_reversal_invariance_and_diagnostics(
    make_sphere_points: Any,
) -> None:
    """Per-chain-component 15 A medoid tie-breaking gives 0.0 numbering-reversal drift on coarse blocks."""
    n = 160
    coords = make_sphere_points(n, radius=24.0)
    # Partition into K=8 spatial blocks
    rng = np.random.default_rng(17)
    centers = coords[rng.choice(n, size=8, replace=False)]
    block_ids = np.argmin(cdist(coords, centers), axis=1)
    # Assign block-level tied scores (top block = 10.0, others lower)
    block_scores = np.array([10.0 - float(b) for b in range(8)], dtype=np.float64)
    scores = block_scores[block_ids]

    keys_fwd = [f"A:{i + 1}" for i in range(n)]
    keys_rev = [f"A:{10000 - i}" for i in range(n)]
    fwd_to_rev = dict(zip(keys_fwd, keys_rev, strict=True))

    allo_fwd = [keys_fwd[i] for i in np.flatnonzero(block_ids == 0)[:10]]
    allo_rev = [fwd_to_rev[k] for k in allo_fwd]

    p_fwd = project_to_top5_sites(scores, coords, keys_fwd, ortho_indices=())
    p_rev = project_to_top5_sites(scores, coords, keys_rev, ortho_indices=())
    h_fwd = evaluate_top5_hits(p_fwd.sites, allo_fwd)
    h_rev = evaluate_top5_hits(p_rev.sites, allo_rev)
    assert abs(float(h_fwd["max_ji_top5"]) - float(h_rev["max_ji_top5"])) <= 1e-12
    # Exact same residue indices selected regardless of forward vs reversed numbering!
    idx_fwd = [[keys_fwd.index(k) for k in s.residue_keys] for s in p_fwd.sites]
    idx_rev = [[keys_rev.index(k) for k in s.residue_keys] for s in p_rev.sites]
    assert idx_fwd == idx_rev

    # Build structure once for coarse block diagnostics and native discrete pocket checks
    dmat = cdist(coords, coords)
    residues = [
        ResidueInfo(
            key=keys_fwd[i],
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=tuple(coords[i].tolist()),
            cb_or_centroid_xyz=tuple(coords[i].tolist()),
            rsasa=0.0 if i < 12 else 0.7,
            ca_neighbors_10a=50 if i < 12 else 3,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="BLK8",
        cif_path="blk8.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Coarse block test",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.array([r.rsasa for r in residues], dtype=np.float64),
        ca_neighbors_10a_array=np.array([r.ca_neighbors_10a for r in residues], dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    # Coarse block diagnostics: top block contains all positives -> recall@5 == 1.0 & high oracle PR-AUC
    oracle_pr, recall5 = compute_coarse_block_diagnostics(struct, scores, block_ids.tolist(), allo_fwd)
    assert recall5 == pytest.approx(1.0)
    assert oracle_pr is not None and oracle_pr > 0.3

    # Repaired extract_native_discrete_pocket_sites enforces surface mask & max_components_per_level=1
    buried_only_scores = np.zeros(n, dtype=np.float64)
    buried_only_scores[:12] = 10.0  # All buried (rsasa=0, high neighbors)
    exposed_cluster = [int(i) for i in np.argsort(dmat[40]) if i >= 12][:8]
    buried_only_scores[exposed_cluster] = 5.0  # Contiguous exposed surface cluster
    nat = extract_native_discrete_pocket_sites(struct, buried_only_scores)
    assert nat is not None and len(nat) >= 1
    emitted = {k for s in nat for k in s.residue_keys}
    # Buried residues (indices 0..11) MUST NOT leak into native discrete sites!
    assert emitted.isdisjoint({keys_fwd[i] for i in range(12)})
    assert set(exposed_cluster) == {keys_fwd.index(k) for k in nat[0].residue_keys}


def test_projection_subtolerance_jitter_and_scale_invariance(make_sphere_points: Any) -> None:
    """Sub-tolerance 1e-14 jitter preserves 15A medoid ties; 1e-13 and 1e7 scaling is exact."""
    n = 160
    coords = make_sphere_points(n, radius=24.0)
    rng = np.random.default_rng(17)
    centers = coords[rng.choice(n, size=8, replace=False)]
    block_ids = np.argmin(cdist(coords, centers), axis=1)
    block_scores = np.array([10.0 - float(b) for b in range(8)], dtype=np.float64)
    scores_exact = block_scores[block_ids]
    keys = [f"A:{i + 1}" for i in range(n)]

    p_exact = project_to_top5_sites(scores_exact, coords, keys, ortho_indices=())
    p_jit1 = project_to_top5_sites(
        scores_exact + np.random.default_rng(101).uniform(-1e-14, 1e-14, size=n),
        coords,
        keys,
        ortho_indices=(),
    )
    p_jit2 = project_to_top5_sites(
        scores_exact + np.random.default_rng(202).uniform(-1e-14, 1e-14, size=n),
        coords,
        keys,
        ortho_indices=(),
    )
    assert [s.residue_keys for s in p_exact.sites] == [s.residue_keys for s in p_jit1.sites]
    assert [s.residue_keys for s in p_exact.sites] == [s.residue_keys for s in p_jit2.sites]

    # Positive scale invariance across 20 orders of magnitude (1e-13 and 1e+7)
    base = np.random.default_rng(7).uniform(0.0, 1.0, size=120)
    base[10:20] = 2.0
    c_small = make_sphere_points(120, radius=20.0)
    k_small = [f"A:{i + 1}" for i in range(120)]
    p_base = project_to_top5_sites(base, c_small, k_small, ortho_indices=())
    p_tiny = project_to_top5_sites(base * 1e-13, c_small, k_small, ortho_indices=())
    p_huge = project_to_top5_sites(base * 1e7, c_small, k_small, ortho_indices=())
    assert len(p_base.sites) == len(p_tiny.sites) == len(p_huge.sites) == 5
    assert p_base.k_cand == p_tiny.k_cand == p_huge.k_cand
    assert [s.residue_keys for s in p_base.sites] == [s.residue_keys for s in p_tiny.sites]
    assert [s.residue_keys for s in p_base.sites] == [s.residue_keys for s in p_huge.sites]


def test_projection_shift_edge_list_3x3_and_exclude_none_regressions(
    make_sphere_points: Any,
) -> None:
    """Verify +1e7 shift invariance, 3-edge list vs 3x3 matrix disambiguation, and exclude_indices=None handling."""
    n = 80
    coords = make_sphere_points(n, radius=20.0)
    dmat = cdist(coords, coords)
    keys = [f"A:{i + 1}" for i in range(n)]
    residues = [
        ResidueInfo(
            key=keys[i],
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=tuple(coords[i].tolist()),
            cb_or_centroid_xyz=tuple(coords[i].tolist()),
            rsasa=0.6,
            ca_neighbors_10a=4,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="SHFT",
        cif_path="shft.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Shift test",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.6, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )

    # Continuous scores shifted by +1e7 MUST still return None (not collapse to 1 discrete site)
    cont_scores = np.linspace(0.0, 0.009, n)
    assert extract_native_discrete_pocket_sites(struct, cont_scores, ortho_keys=["A:1", "A:2"]) is None
    assert extract_native_discrete_pocket_sites(struct, cont_scores + 1e7, ortho_keys=["A:1", "A:2"]) is None

    # Discrete 3-level scores shifted by +1e7 preserve exact same sites
    disc_scores = np.zeros(n, dtype=np.float64)
    c1 = np.argsort(dmat[15])[:8]
    c2 = np.argsort(dmat[40])[:8]
    c3 = np.argsort(dmat[65])[:8]
    disc_scores[c1] = 0.008
    disc_scores[c2] = 0.005
    disc_scores[c3] = 0.002
    nat_raw = extract_native_discrete_pocket_sites(struct, disc_scores, ortho_keys=["A:1", "A:2"])
    nat_shift = extract_native_discrete_pocket_sites(struct, disc_scores + 1e7, ortho_keys=["A:1", "A:2"])
    assert nat_raw is not None and nat_shift is not None
    assert [s.residue_keys for s in nat_shift] == [s.residue_keys for s in nat_raw]

    # 3-edge tuple list with n_residues=3 is NOT misinterpreted as a 3x3 matrix,
    # non-square list[list] edge lists still project as edge lists, and (3, 3) list[list] projects as a matrix.
    edge_tuples = [(0, 1, 2.0), (1, 2, 4.0), (0, 2, 6.0)]
    np.testing.assert_allclose(
        project_raw_scores_to_residues(edge_tuples, mode="edge", n_residues=3),
        [4.0, 3.0, 5.0],
    )
    edge_lists_nonsquare = [[0, 1, 2.0], [1, 2, 4.0]]
    np.testing.assert_allclose(
        project_raw_scores_to_residues(edge_lists_nonsquare, mode="edge", n_residues=3),
        [2.0, 3.0, 4.0],
    )
    mat_3x3 = np.array([[0.0, 2.0, 6.0], [2.0, 0.0, 4.0], [6.0, 4.0, 0.0]])
    np.testing.assert_allclose(
        project_raw_scores_to_residues(mat_3x3, mode="edge", n_residues=3),
        [4.0, 3.0, 5.0],
    )

    # build_surface_and_distal_mask handles exclude_indices=None cleanly
    d_none, s_none, e_none = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        ortho_indices=[0, 1],
        exclude_indices=None,
    )
    d_empty, s_empty, e_empty = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        ortho_indices=[0, 1],
        exclude_indices=(),
    )
    assert np.array_equal(d_none, d_empty)
    assert np.array_equal(s_none, s_empty)
    assert np.array_equal(e_none, e_empty)


def test_projection_tuple_of_tuples_3x3_matrix_not_misclassified_as_edges() -> None:
    """(3, 3) tuple-of-tuples float or symmetric-zero-diag matrices project as matrices, not edge lists."""
    # Float tuple-of-tuples 3x3 matrix
    mat_float_tot = ((0.0, 2.0, 4.0), (2.0, 0.0, 6.0), (4.0, 6.0, 0.0))
    np.testing.assert_allclose(
        project_raw_scores_to_residues(mat_float_tot, mode="edge", n_residues=3),
        [3.0, 4.0, 5.0],
    )

    # Integer symmetric zero-diagonal tuple-of-tuples 3x3 matrix (including small entries in 0..2)
    mat_int_tot = ((0, 2, 4), (2, 0, 6), (4, 6, 0))
    np.testing.assert_allclose(
        project_raw_scores_to_residues(mat_int_tot, mode="edge", n_residues=3),
        [3.0, 4.0, 5.0],
    )
    mat_small_int_tot = ((0, 1, 2), (1, 0, 2), (2, 2, 0))
    np.testing.assert_allclose(
        project_raw_scores_to_residues(mat_small_int_tot, mode="edge", n_residues=3),
        [1.5, 1.5, 2.0],
    )

    # Genuine tuple-of-tuples edge-triple list still projects as edges
    edge_tot = ((0, 1, 2.0), (1, 2, 4.0), (0, 2, 6.0))
    np.testing.assert_allclose(
        project_raw_scores_to_residues(edge_tot, mode="edge", n_residues=3),
        [4.0, 3.0, 5.0],
    )


def test_projection_extreme_float64_scale_and_3x3_sym_nonzero_diag_tuples() -> None:
    """Extreme ±1e308 / 0.5e308 projection scale invariance and 3x3 symmetric tuple-of-tuples matrices."""
    # minmax normalization on [-1e308, 0.0, 1e308] returns exact finite [0.0, 0.5, 1.0]
    mm = project_raw_scores_to_residues(np.array([-1e308, 0.0, 1e308]), mode="residue", normalize="minmax")
    assert np.all(np.isfinite(mm))
    np.testing.assert_allclose(mm, [0.0, 0.5, 1.0], atol=1e-12)

    # project_to_top5_sites, cluster_score, extract_native_discrete_pocket_sites,
    # and compute_coarse_block_diagnostics remain finite and scale-invariant at 1e308 / 0.5e308
    n = 30
    ca = np.array(
        [[float(i % 5) * 3.8, float(i // 5) * 3.8, 0.5 * math.sin(i)] for i in range(n)],
        dtype=np.float64,
    )
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    keys = [f"A:{i + 1}" for i in range(n)]
    struct = CleanedStructure(
        pdb_id="EXT30",
        cif_path="<mem>",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="ext",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=False,
        b_factor_reason="n",
        stripped_het_counts={},
        residues=[
            ResidueInfo(
                key=keys[i],
                chain="A",
                auth_seq_id=i + 1,
                comp="ALA",
                ca_xyz=tuple(ca[i].tolist()),
                cb_or_centroid_xyz=tuple(ca[i].tolist()),
                rsasa=0.6,
                ca_neighbors_10a=4,
            )
            for i in range(n)
        ],
        ca_coords=ca,
        cb_coords=ca.copy(),
        rsasa_array=np.full(n, 0.6),
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={keys[i]: i for i in range(n)},
        heavy_atoms_by_idx=[[("CA", "C", ca[i].copy())] for i in range(n)],
    )

    base_s = np.linspace(-1.0, 1.0, n)
    p_norm = project_to_top5_sites(base_s, ca, keys)
    p_big = project_to_top5_sites(base_s * 1e308, ca, keys)
    assert len(p_big.sites) == len(p_norm.sites) >= 1
    assert [s.residue_keys for s in p_big.sites] == [s.residue_keys for s in p_norm.sites]
    assert all(math.isfinite(s.score) for s in p_big.sites)

    p_half = project_to_top5_sites(np.linspace(0.1, 0.5, n) * 1e308, ca, keys)
    assert len(p_half.sites) >= 1
    assert all(math.isfinite(s.score) and s.score > 0.0 for s in p_half.sites)

    nat_norm = extract_native_discrete_pocket_sites(struct, np.array([-1.0] * 20 + [1.0] * 10))
    nat_big = extract_native_discrete_pocket_sites(struct, np.array([-1e308] * 20 + [1e308] * 10))
    assert nat_norm is not None and nat_big is not None
    assert [s.residue_keys for s in nat_big] == [s.residue_keys for s in nat_norm]

    blocks = [i // 6 for i in range(n)]
    cb_norm = compute_coarse_block_diagnostics(struct, np.linspace(0.1, 0.5, n), blocks, allo_keys=keys[-6:])
    cb_big = compute_coarse_block_diagnostics(struct, np.linspace(0.1, 0.5, n) * 1e308, blocks, allo_keys=keys[-6:])
    assert cb_big == pytest.approx(cb_norm, abs=1e-12)

    # (3, 3) symmetric non-zero-diagonal tuple-of-tuples int matrices match ndarray & list[list]
    for mat_tot in (
        ((1, 1, 0), (1, 1, 1), (0, 1, 1)),
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((2, 1, 0), (1, 2, 1), (0, 1, 2)),
    ):
        expected = project_raw_scores_to_residues(np.array(mat_tot), mode="edge", n_residues=3)
        np.testing.assert_allclose(project_raw_scores_to_residues(mat_tot, mode="edge", n_residues=3), expected)
        np.testing.assert_allclose(project_raw_scores_to_residues(mat_tot, mode="edge", n_residues=None), expected)
        np.testing.assert_allclose(
            project_raw_scores_to_residues([list(r) for r in mat_tot], mode="edge", n_residues=3), expected
        )


def test_projection_3x3_container_semantics_and_sym_float_diag_tuples() -> None:
    """(3, 3) list[list] and symmetric float-diagonal tuple matrices match np.ndarray."""
    # 1. Symmetric (3, 3) tuple-of-tuples matrix with float diagonal entry matches ndarray
    m_sym_fdiag = ((1, 2, 1), (2, 1, 0), (1, 0, 0.5))
    exp_sym = project_raw_scores_to_residues(np.array(m_sym_fdiag, dtype=float), mode="edge", n_residues=3)
    np.testing.assert_allclose(project_raw_scores_to_residues(m_sym_fdiag, mode="edge", n_residues=3), exp_sym)
    np.testing.assert_allclose(project_raw_scores_to_residues(m_sym_fdiag, mode="edge", n_residues=None), exp_sym)

    # 2. Asymmetric (3, 3) list-of-lists matrix matches ndarray (never misclassified as 3-edge list)
    m_asym_list = [[1, 2, 3.5], [0, 1, 2.5], [2, 0, 1.5]]
    exp_asym = project_raw_scores_to_residues(np.array(m_asym_list, dtype=float), mode="edge", n_residues=3)
    np.testing.assert_allclose(project_raw_scores_to_residues(m_asym_list, mode="edge", n_residues=3), exp_asym)
    np.testing.assert_allclose(project_raw_scores_to_residues(m_asym_list, mode="edge", n_residues=None), exp_asym)

    # 3. Genuine 3-edge 3-tuple sequences still project as edge-triple lists
    edges = [(0, 1, 2.5), (1, 2, 3.5), (0, 2, 4.5)]
    np.testing.assert_allclose(
        project_raw_scores_to_residues(edges, mode="edge", n_residues=3),
        [3.5, 3.0, 4.0],
    )
    np.testing.assert_allclose(
        project_raw_scores_to_residues(tuple(edges), mode="edge", n_residues=3),
        [3.5, 3.0, 4.0],
    )


def test_edge_mode_strict_container_semantics_and_coarse_block_validation(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Edge-mode ndarray/list[tuple] validation and coarse-block assignment integer guards."""
    # Symmetric-looking list[tuple] 3-edge list MUST parse as edges, NEVER as a 3x3 matrix
    triples_sym = [(0, 1, 2.0), (1, 2, 0.0), (2, 0, 1.0)]
    np.testing.assert_allclose(
        project_raw_scores_to_residues(triples_sym, mode="edge", n_residues=3),
        [1.5, 1.0, 0.5],
    )

    # np.ndarray is exclusively a dense square (N, N) matrix (no fall-through to edge loop)
    bad_nd_nonsquare = np.array(
        [[0.2, 1.8, 10.0], [1.1, 2.9, 20.0], [2.4, 3.7, 30.0], [3.1, 4.9, 40.0], [0.0, 4.0, 50.0]]
    )
    with pytest.raises(ValueError, match="2D square"):
        project_raw_scores_to_residues(bad_nd_nonsquare, mode="edge", n_residues=5)

    bad_nd_1d = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="2D square"):
        project_raw_scores_to_residues(bad_nd_1d, mode="edge", n_residues=3)

    bad_nd_mismatch = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    with pytest.raises(ValueError, match="n_residues"):
        project_raw_scores_to_residues(bad_nd_mismatch, mode="edge", n_residues=5)

    # Edge-list loop strictly rejects bool/float indices, bool weights, and malformed entries
    for bad_edges in (
        [(True, False, 5.0)],
        [(0, np.bool_(True), 5.0)],
        [(0.7, 1.9, 5.0)],
        [(0, 1, True)],
        [(0, 1)],
        [(True, False, 1.0), (False, True, 2.0), (True, True, 3.0)],
    ):
        with pytest.raises(ValueError):
            project_raw_scores_to_residues(bad_edges, mode="edge", n_residues=3)

    # compute_coarse_block_diagnostics rejects bools, floats, and int64 overflow with ValueError
    struct, _ = make_synthetic_struct_and_graph(n=20)
    sc = np.linspace(0.0, 1.0, 20)
    allo = [struct.residues[-1].key, struct.residues[-2].key]
    for bad_blocks in (
        [2**63] + [0] * 19,
        [-(2**63) - 1] + [0] * 19,
        [i % 2 == 0 for i in range(20)],
        np.array([i % 2 == 0 for i in range(20)], dtype=bool),
        [0.5] * 20,
    ):
        with pytest.raises(ValueError):
            compute_coarse_block_diagnostics(struct, sc, bad_blocks, allo_keys=allo)  # type: ignore[arg-type]


def test_projection_rejects_bool_inputs_in_edge_residue_and_pocket_modes() -> None:
    """Reject bool/np.bool_ elements in dense edge, tuple-edge, residue, and pocket inputs."""
    # Edge mode: tuple[tuple] 3x3 with bool endpoint (no dense fallback) + bool ndarray + bool nested lists
    for bad_edge in (
        ((True, 1, 0.5), (1, 2, 0.7), (0, 2, 0.3)),
        np.array([[False, True], [True, False]], dtype=bool),
        [[False, True], [True, False]],
        np.array([[0.0, np.bool_(True)], [np.bool_(True), 0.0]], dtype=object),
    ):
        n_res = 3 if len(bad_edge) == 3 else 2
        with pytest.raises(ValueError, match="bool"):
            project_raw_scores_to_residues(bad_edge, mode="edge", n_residues=n_res)  # type: ignore[arg-type]

    # Residue mode: bool ndarray, list, dict key/val
    for bad_res in (
        np.array([True, False], dtype=bool),
        [True, False],
        [0.5, np.bool_(True)],
        {True: 0.5},
        {0: True},
    ):
        with pytest.raises(ValueError, match="bool"):
            project_raw_scores_to_residues(bad_res, mode="residue", n_residues=2)  # type: ignore[arg-type]

    # Pocket mode: bool score or bool residue index
    with pytest.raises(ValueError, match="bool"):
        project_raw_scores_to_residues([([0, 1], True)], mode="pocket", n_residues=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        project_raw_scores_to_residues([([True, 1], 0.5)], mode="pocket", n_residues=3)  # type: ignore[arg-type]


def test_projection_rejects_bool_scores_and_deque_iterables(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Reject bool arrays, lists, deques, and generators in project_to_top5_sites and related projection APIs."""
    ca = np.column_stack([np.arange(6, dtype=float) * 3.8, np.zeros(6), np.zeros(6)])
    keys = [f"A:{i + 1}" for i in range(6)]
    for bad_scores in (
        np.array([True, False, True, False, True, False], dtype=bool),
        [True, False, True, False, True, False],
        deque([True, False, True, False, True, False]),
        (x % 2 == 0 for x in range(6)),
    ):
        with pytest.raises(ValueError, match="bool"):
            project_to_top5_sites(bad_scores, ca, keys)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bool"):
        project_raw_scores_to_residues(deque([True, False]), mode="residue", n_residues=2)

    struct, _ = make_synthetic_struct_and_graph(n=10)
    bool_arr = np.array([i % 2 == 0 for i in range(10)], dtype=bool)
    with pytest.raises(ValueError, match="bool"):
        extract_native_discrete_pocket_sites(struct, bool_arr)
    with pytest.raises(ValueError, match="bool"):
        compute_coarse_block_diagnostics(struct, bool_arr, [0] * 10, allo_keys=[struct.residues[-1].key])


def test_projection_rejects_complex_and_bool_inputs() -> None:
    """Projection APIs reject complex and bool inputs cleanly with zero ComplexWarnings."""
    ca = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    keys = ["A:1", "A:2", "A:3", "A:4"]
    s_cplx = np.array([1.0 + 2j, 2.0 + 3j, 3.0 + 4j, 4.0 + 5j])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="complex"):
            project_raw_scores_to_residues(s_cplx, mode="residue")
        with pytest.raises(ValueError, match="complex"):
            project_raw_scores_to_residues(np.eye(4) + 1j * np.ones((4, 4)), mode="edge")
        with pytest.raises(ValueError, match="complex"):
            project_raw_scores_to_residues([([0, 1], 1.0 + 2j)], mode="pocket", n_residues=4)
        with pytest.raises(ValueError, match="complex"):
            project_to_top5_sites(s_cplx, ca, keys)
        with pytest.raises(ValueError, match="complex"):
            project_to_top5_sites([1.0, 2.0, 3.0, 4.0], ca.astype(np.complex128) + 1j, keys)
        with pytest.raises(ValueError, match="bool"):
            project_to_top5_sites([1.0, 2.0, 3.0, 4.0], ca, keys, rsasa=np.array([True, False, True, False]))  # type: ignore[arg-type]
    assert not caught


def test_projection_helpers_reject_complex_bool_and_nonfinite() -> None:
    """Public projection geometry helpers reject complex, bool, and non-finite inputs with zero warnings."""
    ca = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    ca_c = ca.astype(np.complex128) + 1j
    ca_b = np.ones((4, 3), dtype=bool)
    ca_nan = ca.copy()
    ca_nan[0, 0] = np.nan
    r_vec = np.array([0.2, 0.4, 0.6, 0.8])
    b_vec = np.array([True, False, True, False], dtype=bool)
    n_vec = np.array([1, 2, 2, 1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad_ca in (ca_c, ca_b, ca_nan):
            with pytest.raises(ValueError):
                compute_ortho_exclusion_mask(4, bad_ca, [0])  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                build_surface_and_distal_mask(bad_ca, None, r_vec, n_vec, [0])  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                detect_elongated_coiled_coil(bad_ca)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                compute_geodesic_distance_matrix(bad_ca)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bool"):
            build_surface_and_distal_mask(ca, None, b_vec, n_vec, [0])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complex"):
            compute_ortho_exclusion_mask(
                4, ca, [0], ortho_partner_coords=np.array([[1.0 + 1j, 0.0, 0.0]]), ortho_buffer_A=4.0
            )
        with pytest.raises(ValueError, match="finite"):
            compute_ortho_exclusion_mask(
                4, ca, [0], ortho_partner_coords=np.array([[np.nan, 0.0, 0.0]]), ortho_buffer_A=0.0
            )
    assert not caught


def test_projection_hyperparameter_and_k_cand_validation() -> None:
    """project_to_top5_sites validates all clustering hyperparameters and compute_k_cand validates n_surf."""
    coords = np.array([[float(i * 9.5), 0.0, 0.0] for i in range(20)], dtype=np.float64)
    keys = [f"A:{i + 1}" for i in range(20)]
    scores = np.linspace(0.1, 1.0, 20)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad_kw in (
            {"max_diameter_A": float("nan")},
            {"max_diameter_A": 0.0},
            {"max_diameter_A": -5.0},
            {"max_diameter_A": True},
            {"top_m_score_mean": 0},
            {"top_m_score_mean": -1},
            {"top_m_score_mean": True},
            {"min_cluster_size": 0},
            {"min_cluster_size": False},
            {"min_centroid_sep_A": -1.0},
            {"min_centroid_sep_A": float("nan")},
            {"top_k_sites": 0},
            {"top_k_sites": True},
            {"geodesic_cutoff_A": 0.0},
            {"geodesic_cutoff_A": float("inf")},
            {"rsasa_min": 1.5},
            {"rsasa_min": -0.1},
            {"burial_pct": 105.0},
            {"burial_pct": float("nan")},
        ):
            with pytest.raises(ValueError):
                project_to_top5_sites(scores, coords, keys, use_geodesic=False, **bad_kw)  # type: ignore[arg-type]

        for bad_ns in (True, False, -5, 1.5, float("nan")):
            with pytest.raises(ValueError):
                compute_k_cand(bad_ns)  # type: ignore[arg-type]
    assert not caught


def test_projection_secondary_api_hyperparameter_validation(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Secondary public projection APIs strictly validate integer and finite float hyperparameters."""
    struct, _ = make_synthetic_struct_and_graph(n=20)
    n = len(struct.residues)
    scores = np.linspace(0.1, 1.0, n)
    allo = [struct.residues[-1].key, struct.residues[-2].key]

    # project_raw_scores_to_residues rejects bool/negative/non-int n_residues
    for bad_n in (True, False, -1, 2.5):
        with pytest.raises(ValueError, match="n_residues"):
            project_raw_scores_to_residues([1.0, 2.0], mode="residue", n_residues=bad_n)  # type: ignore[arg-type]

    # project_symmetry_collapsed_top5_sites rejects invalid top_k_sites and symmetry_overlap_ji
    for bad_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="top_k_sites"):
            project_symmetry_collapsed_top5_sites(struct, scores, top_k_sites=bad_k)  # type: ignore[arg-type]
    for bad_ji in (float("nan"), float("inf"), -0.1, 1.1, True):
        with pytest.raises(ValueError, match="symmetry_overlap_ji"):
            project_symmetry_collapsed_top5_sites(
                struct,
                scores,
                symmetry_overlap_ji=bad_ji,  # type: ignore[arg-type]
            )

    # extract_native_discrete_pocket_sites rejects invalid pocket/cutoff/level hyperparameters
    for bad_kw in (
        {"min_pocket_size": 0},
        {"min_pocket_size": True},
        {"component_cutoff_A": -5.0},
        {"component_cutoff_A": 0.0},
        {"component_cutoff_A": float("nan")},
        {"component_cutoff_A": True},
        {"max_distinct_levels": 0},
        {"max_components_per_level": 0},
        {"top_k_sites": 0},
        {"ortho_buffer_A": -1.0},
        {"ortho_buffer_A": float("nan")},
    ):
        with pytest.raises(ValueError):
            extract_native_discrete_pocket_sites(struct, scores, **bad_kw)  # type: ignore[arg-type]

    # compute_coarse_block_diagnostics rejects non-positive/bool top_k_blocks
    for bad_k_blocks in (0, -2, True, False, 1.5):
        with pytest.raises(ValueError, match="top_k_blocks"):
            compute_coarse_block_diagnostics(
                struct,
                scores,
                [0] * n,
                allo_keys=allo,
                top_k_blocks=bad_k_blocks,  # type: ignore[arg-type]
            )
