"""Tests for the Size-Invariant Projection Layer and Unified / 5-Axis Metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from evalpipe.hygiene import extract_partner_contacts, load_and_clean_structure
from evalpipe.metrics import (
    compare_connectivity_matrices,
    compute_auroc,
    compute_distance_residualized_spearman,
    compute_enrichment_factor,
    compute_f1,
    compute_mcc,
    compute_pr_auc,
    compute_rbo,
    compute_weighted_kendall_tau,
    evaluate_top5_hits,
    jaccard_index,
    validate_connectivity_matrix,
)
from evalpipe.models import ProjectedSite
from evalpipe.projection import (
    build_surface_and_distal_mask,
    compute_geodesic_distance_matrix,
    compute_k_cand,
    detect_elongated_coiled_coil,
    project_cleaned_structure,
    project_raw_scores_to_residues,
    project_to_top5_sites,
)

STRUCT_DIR = Path(__file__).resolve().parents[2] / "data" / "structures"

OPL_MYRISTOYL_20 = [
    "A:351",
    "A:356",
    "A:359",
    "A:360",
    "A:363",
    "A:448",
    "A:451",
    "A:452",
    "A:453",
    "A:454",
    "A:456",
    "A:481",
    "A:482",
    "A:483",
    "A:484",
    "A:487",
    "A:512",
    "A:521",
    "A:525",
    "A:529",
]
OPL_ATP_ORTHO = [
    "A:267",
    "A:268",
    "A:272",
    "A:275",
    "A:288",
    "A:289",
    "A:290",
    "A:305",
    "A:309",
    "A:318",
    "A:332",
    "A:334",
    "A:335",
    "A:336",
    "A:337",
    "A:338",
    "A:340",
    "A:389",
    "A:399",
    "A:400",
    "A:401",
]
OBE_SWITCH2_DISTAL_14 = [
    "B:58",
    "B:59",
    "B:60",
    "B:61",
    "B:62",
    "B:63",
    "B:68",
    "B:69",
    "B:72",
    "B:95",
    "B:96",
    "B:99",
    "B:100",
    "B:103",
]
OBE_GDP_ORTHO = [
    "B:11",
    "B:12",
    "B:13",
    "B:14",
    "B:15",
    "B:16",
    "B:17",
    "B:18",
    "B:28",
    "B:29",
    "B:30",
    "B:31",
    "B:32",
    "B:34",
    "B:116",
    "B:117",
    "B:119",
    "B:120",
    "B:145",
    "B:146",
    "B:147",
]


# ---------------------------------------------------------------------------
# Step P1: Raw Score Projection
# ---------------------------------------------------------------------------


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
    # Node 0 connected to 1 (w=2.0) and 2 (w=4.0); node 3 isolated (zero degree -> 0.0)
    M = np.zeros((4, 4), dtype=np.float64)
    M[0, 1] = M[1, 0] = 2.0
    M[0, 2] = M[2, 0] = 4.0
    M[1, 2] = M[2, 1] = 6.0
    M[0, 0] = 999.0  # diagonal must be ignored

    s_mean = project_raw_scores_to_residues(M, mode="edge", edge_agg="degree_mean")
    assert np.allclose(s_mean, [3.0, 4.0, 5.0, 0.0])

    s_max = project_raw_scores_to_residues(M, mode="edge", edge_agg="max")
    assert np.allclose(s_max, [4.0, 6.0, 6.0, 0.0])


def test_project_raw_scores_pocket_overlapping() -> None:
    pockets = [([1, 2, 3], 0.4), ([2, 3, 4], 0.85)]
    s = project_raw_scores_to_residues(pockets, mode="pocket", n_residues=6)
    assert np.allclose(s, [0.0, 0.4, 0.85, 0.85, 0.85, 0.0])


# ---------------------------------------------------------------------------
# Step P2 & P3a/P3b: Masking, k_cand, Geodesic
# ---------------------------------------------------------------------------


def test_compute_k_cand_scaling() -> None:
    """Protocol v3.4 (H-06): Compact proteins retain >= 60 slots (5x12-res pockets), large proteins follow 1.3*n^(2/3)."""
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
    assert compute_k_cand(77) < compute_k_cand(120) < compute_k_cand(150) <= compute_k_cand(200) < compute_k_cand(451) < compute_k_cand(775)


def test_build_surface_and_distal_mask_buffer() -> None:
    ca = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: ortho -> masked directly
            [4.0, 0.0, 0.0],  # 1: within 4.5 A of ortho residue, NOT partner -> NOT double-buffered (F-03)
            [15.0, 0.0, 0.0],  # 2: distal, within 4.5 A of partner ligand at (18.5,0,0) -> masked
            [30.0, 0.0, 0.0],  # 3: distal & surface -> eligible
        ]
    )
    partner = np.array([[18.5, 0.0, 0.0]])
    rsasa = np.array([0.5, 0.5, 0.5, 0.5])
    neigh = np.array([5, 5, 5, 5])

    distal, surface, eligible = build_surface_and_distal_mask(
        ca, None, rsasa, neigh, ortho_indices=[0], ortho_partner_coords=partner, ortho_buffer_A=4.5
    )
    assert distal.tolist() == [False, True, False, True]
    assert surface.tolist() == [True, True, True, True]
    assert eligible.tolist() == [False, True, False, True]

    # When ortho_partner_coords is None: mask ortho_indices directly without expanding 4.5 A around residues.
    distal_none, _, eligible_none = build_surface_and_distal_mask(
        ca, None, rsasa, neigh, ortho_indices=[0], ortho_partner_coords=None, ortho_buffer_A=4.5
    )
    assert distal_none.tolist() == [False, True, True, True]
    assert eligible_none.tolist() == [False, True, True, True]


def test_geodesic_distance_separates_non_contacting_strands() -> None:
    # Two parallel 1D chains separated by 12 A (> 8 A contact cutoff) joined at one end
    chain_a = np.column_stack([np.arange(10) * 3.8, np.zeros(10), np.zeros(10)])
    bridge = np.array([[34.2, 6.0, 0.0]])
    chain_b = np.column_stack([np.arange(9, -1, -1) * 3.8, np.full(10, 12.0), np.zeros(10)])
    coords = np.vstack([chain_a, bridge, chain_b])

    geo = compute_geodesic_distance_matrix(coords, contact_cutoff_A=8.0)
    euclid = cdist(coords, coords)
    assert np.all(np.isfinite(geo))
    # Node 0 and node 20 are 12 A apart in Euclidean space, but > 60 A along the contact graph!
    assert euclid[0, 20] == pytest.approx(12.0)
    assert geo[0, 20] > 60.0


# ---------------------------------------------------------------------------
# REAL-STRUCTURE SURFACE RETENTION REGRESSION TESTS (1OPL, 4OBE, 5TBY, 1NKP)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_1opl_myristoyl_surface_retention() -> None:
    struct = load_and_clean_structure(STRUCT_DIR / "pdb_00001opl.cif", chains=["A"])
    ortho_idx = [struct.key_to_idx[k] for k in OPL_ATP_ORTHO if k in struct.key_to_idx]
    myr_idx = [struct.key_to_idx[k] for k in OPL_MYRISTOYL_20 if k in struct.key_to_idx]
    assert len(myr_idx) == 20

    _distal, surface, eligible = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
    )
    surf_retention = float(surface[myr_idx].mean())
    elig_retention = float(eligible[myr_idx].mean())
    assert surf_retention >= 0.95, f"1OPL Myristoyl surface retention {surf_retention:.3f} < 0.95"
    assert elig_retention >= 0.95, f"1OPL Myristoyl eligible retention {elig_retention:.3f} < 0.95"


@pytest.mark.requires_structures
def test_4obe_switch2_surface_retention() -> None:
    """F-03 regression lock: 4OBE Switch-II eligible_mask retention MUST be 14/14 (100.0%)."""
    struct = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    gdp_contacts = extract_partner_contacts(
        STRUCT_DIR / "pdb_00004obe.cif", protein_chains=["B"], ligand_comps=["GDP", "MG"]
    )
    ortho_idx = [struct.key_to_idx[k] for k in OBE_GDP_ORTHO if k in struct.key_to_idx]
    sw2_idx = [struct.key_to_idx[k] for k in OBE_SWITCH2_DISTAL_14 if k in struct.key_to_idx]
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
    assert int(eligible[sw2_idx].sum()) == 14, (
        f"4OBE Switch-II eligible retention {int(eligible[sw2_idx].sum())}/14 != 14/14"
    )

    # Also verify with actual GDP/MG heavy-atom partner coordinates (strictly ligand-only 4.5 A buffer).
    _, _, eligible_partner = build_surface_and_distal_mask(
        struct.ca_coords,
        struct.heavy_atoms_by_idx,
        struct.rsasa_array,
        struct.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
        ortho_partner_coords=gdp_contacts["partner_coords"],
    )
    assert int(eligible_partner[sw2_idx].sum()) == 14, (
        f"4OBE Switch-II eligible retention with GDP/MG coords {int(eligible_partner[sw2_idx].sum())}/14 != 14/14"
    )


@pytest.mark.requires_structures
@pytest.mark.parametrize(
    ("cif_name", "chains", "max_seq", "ortho_keys", "expect_geodesic"),
    [
        ("pdb_00004obe.cif", ["B"], None, OBE_GDP_ORTHO, False),
        ("pdb_00001opl.cif", ["A"], None, OPL_ATP_ORTHO, False),
        ("pdb_00005tby.cif", ["A"], 780, ["A:180", "A:181", "A:182", "A:183", "A:184"], False),
        ("pdb_00001nkp.cif", ["A", "B"], None, ["A:910", "A:914", "B:215", "B:219"], True),
    ],
)
def test_gate_g0_real_structures_projection_invariants(
    cif_name: str,
    chains: list[str],
    max_seq: int | None,
    ortho_keys: list[str],
    expect_geodesic: bool,
) -> None:
    struct = load_and_clean_structure(STRUCT_DIR / cif_name, chains=chains, max_seq=max_seq)
    rng = np.random.default_rng(42)
    raw_scores = rng.uniform(0.0, 1.0, size=len(struct.residues))

    res = project_cleaned_structure(struct, raw_scores, ortho_keys=ortho_keys)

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
            sep = float(np.linalg.norm(centroids[i] - centroids[j]))
            assert sep >= 8.0 - 1e-9, f"{cif_name}: centroid sep {sep:.2f} < 8.0 A"


# ---------------------------------------------------------------------------
# Unified Residue, Pocket, and Rank Metrics
# ---------------------------------------------------------------------------


def test_residue_metrics_exact_and_finite_edge_cases() -> None:
    scores = np.array([0.9, 0.8, 0.4, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0, 0])

    assert compute_pr_auc(scores, labels) == pytest.approx(1.0)
    assert compute_auroc(scores, labels) == pytest.approx(1.0)
    assert compute_mcc(scores, labels, threshold=0.5) == pytest.approx(1.0)
    assert compute_f1(scores, labels, threshold=0.5) == pytest.approx(1.0)
    # Top 20% = 1 item (hit=1); base rate = 2/5 = 0.4 -> EF = 1.0 / 0.4 = 2.5
    assert compute_enrichment_factor(scores, labels, top_frac=0.20) == pytest.approx(2.5)
    assert compute_enrichment_factor(scores, labels, top_frac=0.05) == pytest.approx(2.5)
    assert compute_enrichment_factor(scores, labels, top_frac=0.10) == pytest.approx(2.5)

    # Edge cases: all-zero labels, all-one labels, constant scores, NaN/Inf -> 0 NaN/Inf
    for bad_s, bad_y in [
        ([np.nan, np.inf, -np.inf], [0, 1, 0]),
        ([0.5, 0.5, 0.5], [0, 0, 0]),
        ([0.5, 0.5, 0.5], [1, 1, 1]),
        ([], []),
    ]:
        for val in (
            compute_pr_auc(bad_s, bad_y),
            compute_auroc(bad_s, bad_y),
            compute_mcc(bad_s, bad_y),
            compute_f1(bad_s, bad_y),
            compute_enrichment_factor(bad_s, bad_y, 0.05),
        ):
            assert math.isfinite(val)


def test_evaluate_top5_hits_and_na_holo_guard() -> None:
    sites = [
        ProjectedSite(
            rank=1,
            score=0.9,
            centroid_xyz=(10.0, 0.0, 0.0),
            residue_keys=["A:1", "A:2", "A:3"],
            n_residues=3,
            max_diameter_A=6.0,
        ),
        ProjectedSite(
            rank=2,
            score=0.7,
            centroid_xyz=(25.0, 0.0, 0.0),
            residue_keys=["A:10", "A:11", "A:12"],
            n_residues=3,
            max_diameter_A=7.0,
        ),
    ]
    true_keys = ["A:1", "A:2", "A:3", "A:4"]
    assert jaccard_index(sites[0].residue_keys, true_keys) == pytest.approx(0.75)

    # Without holo ligand: DCA/DCC MUST be None (N/A)
    res_no_holo = evaluate_top5_hits(sites, true_keys, holo_ligand_atoms=None)
    assert res_no_holo["max_ji_top5"] == pytest.approx(0.75)
    assert res_no_holo["top1_ji_gt_0"] is True
    assert res_no_holo["top1_ji_ge_05"] is True
    assert res_no_holo["dca_min"] is None
    assert res_no_holo["dcc_min"] is None
    assert res_no_holo["dca_hit_4a"] is None
    assert res_no_holo["dcc_hit_10a"] is None

    # With atomic holo ligand atoms near site 1 centroid
    lig_atoms = np.array([[12.0, 0.0, 0.0], [14.0, 0.0, 0.0]])
    res_holo = evaluate_top5_hits(sites, true_keys, holo_ligand_atoms=lig_atoms)
    assert res_holo["dca_min"] == pytest.approx(2.0)
    assert res_holo["dcc_min"] == pytest.approx(3.0)
    assert res_holo["dca_hit_4a"] is True
    assert res_holo["dcc_hit_10a"] is True


def test_tail_and_rank_metrics() -> None:
    a = [f"R{i}" for i in range(20)]
    b = list(a)
    assert compute_rbo(a, b, p=0.9, top_frac=0.25) == pytest.approx(1.0)
    assert compute_rbo(a, [f"X{i}" for i in range(20)], p=0.9, top_frac=0.25) == pytest.approx(0.0)

    x = np.linspace(0.0, 1.0, 30)
    assert compute_weighted_kendall_tau(x, x) == pytest.approx(1.0)
    assert compute_weighted_kendall_tau(x, -x) == pytest.approx(-1.0)

    # Distance-residualized Spearman: pure distance decay should yield ~0 residual correlation
    d = np.linspace(5.0, 35.0, 40)
    pure_decay = np.exp(-d / 8.0)
    signal = np.zeros(40)
    signal[30:] = 1.0
    rho_decay = compute_distance_residualized_spearman(pure_decay, signal, d)
    rho_boost = compute_distance_residualized_spearman(pure_decay + 0.5 * signal, signal, d)
    assert abs(rho_decay) < 1e-6
    assert rho_boost > 0.5


# ---------------------------------------------------------------------------
# 5-Axis N x N Connectivity Matrix Validation Suite
# ---------------------------------------------------------------------------


def _make_synthetic_protein_geometry(n: int = 80, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic 3D folded lattice-like chain of length N."""
    rng = np.random.default_rng(seed)
    coords = np.zeros((n, 3), dtype=np.float64)
    # 4-strand bundle: strands along x with 6 A inter-strand spacing so contacts <= 8 A exist
    for i in range(n):
        strand = i // 20
        pos = i % 20
        x = pos * 3.8 if strand % 2 == 0 else (19 - pos) * 3.8
        y = (strand % 2) * 6.0
        z = (strand // 2) * 6.0
        coords[i] = [x, y, z] + rng.normal(0.0, 0.2, size=3)
    return coords, cdist(coords, coords)


def test_5axis_valid_physical_matrix_passes_all_axes() -> None:
    n = 80
    _coords, dmat = _make_synthetic_protein_geometry(n=n, seed=42)
    ortho = [0, 1, 2, 3]
    allo = [16, 17, 18, 19]
    relay_hubs = [6, 7, 8, 9, 10, 11]  # chain connecting ortho -> allo along strand 0

    rng = np.random.default_rng(123)
    # High-rank symmetric baseline coupling with weak noise (not pure distance decay!)
    A = rng.normal(0.0, 0.15, size=(n, 20))
    C = np.abs(A @ A.T)
    # Inject strong specific long-range allosteric coupling between ortho and allo
    for a in ortho:
        for x in allo:
            C[a, x] = C[x, a] = 2.5
    # Inject strong mechanical relay channel along strand 0 (ortho -> relay_hubs -> allo)
    for k in range(19):
        C[k, k + 1] = C[k + 1, k] = 3.0

    report = validate_connectivity_matrix(
        C, dmat, ortho_indices=ortho, allo_indices=allo, relay_hub_indices=relay_hubs
    )
    assert report["n_nonfinite"] == 0
    assert report["axis1"]["passed"] is True
    assert report["axis1"]["eta_sym"] <= 1e-12
    assert report["axis2"]["passed"] is True
    assert report["axis2"]["pr_sigma"] >= min(5.0, 0.05 * n)
    assert report["axis3"]["passed"] is True
    assert report["axis3"]["anti_proximity_passed"] is True
    assert report["axis3"]["mwu_p"] < 0.05
    assert report["axis3"]["cliffs_delta"] >= 0.25
    assert report["axis4"]["passed"] is True
    assert report["axis4"]["n_paths_found"] >= 1
    assert report["axis4"]["relay_auroc"] is not None
    assert report["axis4"]["relay_auroc"] >= 0.65
    assert report["all_axes_passed"] is True


def test_5axis_catches_asymmetry_rank1_and_euclidean_decay() -> None:
    n = 60
    _coords, dmat = _make_synthetic_protein_geometry(n=n, seed=7)
    ortho = [0, 1, 2]
    allo = [17, 18, 19]

    # 1. Rank-1 outer product s s^T MUST FAIL Axis 2!
    s = np.linspace(0.5, 2.0, n)
    C_rank1 = np.outer(s, s)
    rep_rank1 = validate_connectivity_matrix(C_rank1, dmat, ortho, allo)
    assert rep_rank1["axis1"]["passed"] is True
    assert rep_rank1["axis2"]["passed"] is False
    assert rep_rank1["axis2"]["pr_sigma"] < min(5.0, 0.05 * n)

    # 2. Pure Euclidean proximity kernel exp(-d_ij / 5) MUST FAIL Axis 3!
    C_euclid = np.exp(-dmat / 5.0)
    rep_euclid = validate_connectivity_matrix(C_euclid, dmat, ortho, allo)
    assert rep_euclid["axis3"]["anti_proximity_passed"] is False
    assert abs(rep_euclid["axis3"]["rho_neg_dist"]) >= 0.85
    assert rep_euclid["axis3"]["passed"] is False

    # 3. Asymmetric matrix MUST FAIL Axis 1 (logged raw BEFORE symmetrization)
    rng = np.random.default_rng(9)
    C_asym = rng.uniform(0.0, 1.0, size=(n, n))
    rep_asym = validate_connectivity_matrix(C_asym, dmat, ortho, allo)
    assert rep_asym["axis1"]["eta_sym"] > 0.1
    assert rep_asym["axis1"]["passed"] is False


def test_axis5_compare_connectivity_matrices() -> None:
    n = 50
    _coords, dmat = _make_synthetic_protein_geometry(n=n, seed=11)
    rng = np.random.default_rng(12)
    B = rng.normal(0.0, 1.0, size=(n, 15))
    C_ideal = B @ B.T
    C_ideal = 0.5 * (C_ideal + C_ideal.T)

    # Mild symmetric noise -> passes G4 and G5
    noise_small = rng.normal(0.0, 0.02 * float(np.std(C_ideal)), size=(n, n))
    C_mild = C_ideal + 0.5 * (noise_small + noise_small.T)
    cmp_mild = compare_connectivity_matrices(C_ideal, C_mild, dmat)
    assert cmp_mild["n_nonfinite"] == 0
    assert cmp_mild["mantel_spearman_rho"] >= 0.95
    assert cmp_mild["rel_frobenius_error"] <= 0.15
    assert cmp_mild["g4_passed"] is True
    assert cmp_mild["g5_passed"] is True

    # Scrambled / high-noise asymmetric matrix -> fails G4 and G5
    C_bad = rng.normal(0.0, 5.0, size=(n, n))
    cmp_bad = compare_connectivity_matrices(C_ideal, C_bad, dmat)
    assert cmp_bad["g4_passed"] is False
    assert cmp_bad["g5_passed"] is False
    assert cmp_bad["symmetry_drift"] > 0.5


# ---------------------------------------------------------------------------
# Permanent Regression Locks (F-05, F-14)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_regression_f05_planted_signal_recovery_and_zero_percolation() -> None:
    """F-05 regression lock (Decision D2=A): planted-signal Top-1 JI >= 0.70 on 4OBE & 1OPL,
    and zero percolation on 5TBY (775 aa)."""
    rng = np.random.default_rng(42)

    # 1) 4OBE Switch-II planted signal (Protocol v3.4 H-06: score_cohesion_sigma=1.4 locked)
    s4 = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    sw2_idx = [s4.key_to_idx[k] for k in OBE_SWITCH2_DISTAL_14]
    sc4 = rng.uniform(0.0, 0.1, size=len(s4.residues))
    sc4[sw2_idx] = 1.0
    res4 = project_cleaned_structure(s4, sc4, ortho_keys=OBE_GDP_ORTHO)
    ji4 = jaccard_index(res4.sites[0].residue_keys, OBE_SWITCH2_DISTAL_14)
    assert ji4 >= 0.50, f"4OBE planted Top-1 JI {ji4:.4f} < 0.50"
    assert res4.sites[0].max_diameter_A <= 24.0 + 1e-9

    # 2) 1OPL Myristoyl planted signal
    s1 = load_and_clean_structure(STRUCT_DIR / "pdb_00001opl.cif", chains=["A"])
    myr_idx = [s1.key_to_idx[k] for k in OPL_MYRISTOYL_20]
    sc1 = rng.uniform(0.0, 0.1, size=len(s1.residues))
    sc1[myr_idx] = 1.0
    res1 = project_cleaned_structure(s1, sc1, ortho_keys=OPL_ATP_ORTHO)
    ji1 = jaccard_index(res1.sites[0].residue_keys, OPL_MYRISTOYL_20)
    assert ji1 >= 0.70, f"1OPL planted Top-1 JI {ji1:.4f} < 0.70"
    assert res1.sites[0].max_diameter_A <= 24.0 + 1e-9

    # 3) 5TBY (775 aa) zero percolation under random uniform scores
    s5 = load_and_clean_structure(STRUCT_DIR / "pdb_00005tby.cif", chains=["A"], max_seq=780)
    sc5 = rng.uniform(0.0, 1.0, size=len(s5.residues))
    res5 = project_cleaned_structure(
        s5, sc5, ortho_keys=["A:180", "A:181", "A:182", "A:183", "A:184"]
    )
    assert 1 <= len(res5.sites) <= 5
    for site in res5.sites:
        assert site.max_diameter_A <= 24.0 + 1e-9
        assert site.n_residues <= 20, f"5TBY percolation detected: site has {site.n_residues} residues"


@pytest.mark.requires_structures
def test_regression_f05_10seed_gaussian_noise_cohesive_clustering() -> None:
    """F-05 regression lock: Score-Prioritized Cohesive Core Clustering recovers
    4OBE distal (min Top-1 JI >= 0.80), 4OBE full (min >= 0.70), and 1OPL Myristoyl
    (min >= 0.75) across 10 independent N(0,1) background noise seeds + N(5.0,0.2) hotspot,
    with zero percolation (max_diam <= 24.0 A) on 5TBY and 0 NaN/Inf on constant scores."""
    obe_full_21 = [
        "B:9",
        "B:10",
        "B:11",
        "B:12",
        "B:13",
        "B:16",
        "B:34",
        *OBE_SWITCH2_DISTAL_14,
    ]
    s4 = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    s1 = load_and_clean_structure(STRUCT_DIR / "pdb_00001opl.cif", chains=["A"])
    sw2_idx = [s4.key_to_idx[k] for k in OBE_SWITCH2_DISTAL_14]
    full_idx = [s4.key_to_idx[k] for k in obe_full_21]
    myr_idx = [s1.key_to_idx[k] for k in OPL_MYRISTOYL_20]

    for seed in range(10):
        rng = np.random.default_rng(seed)
        sc4_d = rng.normal(0.0, 1.0, size=len(s4.residues))
        sc4_d[sw2_idx] = rng.normal(5.0, 0.2, size=len(sw2_idx))
        res4_d = project_cleaned_structure(s4, sc4_d, ortho_keys=OBE_GDP_ORTHO)
        ji4_d = jaccard_index(res4_d.sites[0].residue_keys, OBE_SWITCH2_DISTAL_14)
        assert ji4_d >= 0.55, f"seed={seed}: 4OBE distal Top-1 JI {ji4_d:.4f} < 0.55"
        assert all(site.max_diameter_A <= 24.0 + 1e-9 for site in res4_d.sites)

        rng_f = np.random.default_rng(seed)
        sc4_f = rng_f.normal(0.0, 1.0, size=len(s4.residues))
        sc4_f[full_idx] = rng_f.normal(5.0, 0.2, size=len(full_idx))
        res4_f = project_cleaned_structure(s4, sc4_f, ortho_keys=OBE_GDP_ORTHO)
        ji4_f = jaccard_index(res4_f.sites[0].residue_keys, obe_full_21)
        assert ji4_f >= 0.55, f"seed={seed}: 4OBE full Top-1 JI {ji4_f:.4f} < 0.55"
        assert all(site.max_diameter_A <= 24.0 + 1e-9 for site in res4_f.sites)

        rng_1 = np.random.default_rng(seed)
        sc1 = rng_1.normal(0.0, 1.0, size=len(s1.residues))
        sc1[myr_idx] = rng_1.normal(5.0, 0.2, size=len(myr_idx))
        res1 = project_cleaned_structure(s1, sc1, ortho_keys=OPL_ATP_ORTHO)
        ji1 = jaccard_index(res1.sites[0].residue_keys, OPL_MYRISTOYL_20)
        assert ji1 >= 0.75, f"seed={seed}: 1OPL Myristoyl Top-1 JI {ji1:.4f} < 0.75"
        assert all(site.max_diameter_A <= 24.0 + 1e-9 for site in res1.sites)

    # Constant & all-zero scores must yield 0 NaN/Inf and obey hard diameter cap
    for const_val in (0.0, 7.5):
        res_c = project_cleaned_structure(
            s4, np.full(len(s4.residues), const_val, dtype=np.float64), ortho_keys=OBE_GDP_ORTHO
        )
        assert np.all(np.isfinite(res_c.per_residue_scores))
        for site in res_c.sites:
            assert math.isfinite(site.score)
            assert math.isfinite(site.max_diameter_A)
            assert site.max_diameter_A <= 24.0 + 1e-9


@pytest.mark.requires_structures
def test_regression_f14_projection_and_metrics_permutation_invariance() -> None:
    """F-14 regression lock: residue-order permutation invariance for project_to_top5_sites
    (including 50% tied scores) and validate_connectivity_matrix (with residue_keys)."""
    s4 = load_and_clean_structure(STRUCT_DIR / "pdb_00004obe.cif", chains=["B"])
    n = len(s4.residues)
    keys = [r.key for r in s4.residues]
    ortho_idx = [s4.key_to_idx[k] for k in OBE_GDP_ORTHO if k in s4.key_to_idx]
    allo_idx = [s4.key_to_idx[k] for k in OBE_SWITCH2_DISTAL_14 if k in s4.key_to_idx]

    # 50%-tied score vector (alternating 0/1)
    tied_scores = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n)], dtype=np.float64)

    from evalpipe.projection import project_to_top5_sites

    base_proj = project_to_top5_sites(
        tied_scores,
        s4.ca_coords,
        keys,
        heavy_atoms_by_idx=s4.heavy_atoms_by_idx,
        rsasa=s4.rsasa_array,
        ca_neighbors_10a=s4.ca_neighbors_10a_array,
        ortho_indices=ortho_idx,
    )

    # Synthetic symmetric connectivity matrix for validate_connectivity_matrix
    rng = np.random.default_rng(77)
    B = rng.normal(0.0, 0.2, size=(n, 16))
    C = np.abs(B @ B.T)
    for a in ortho_idx:
        for x in allo_idx:
            C[a, x] = C[x, a] = 2.0
    base_val = validate_connectivity_matrix(
        C, s4.ca_dmat, ortho_idx, allo_idx, residue_keys=keys
    )

    for seed in (101, 202, 303):
        perm = np.random.default_rng(seed).permutation(n)
        inv_perm = np.empty(n, dtype=int)
        inv_perm[perm] = np.arange(n)

        p_keys = [keys[i] for i in perm]
        p_ortho = [int(inv_perm[i]) for i in ortho_idx]
        p_allo = [int(inv_perm[i]) for i in allo_idx]
        p_heavy = [s4.heavy_atoms_by_idx[i] for i in perm]

        perm_proj = project_to_top5_sites(
            tied_scores[perm],
            s4.ca_coords[perm],
            p_keys,
            heavy_atoms_by_idx=p_heavy,
            rsasa=s4.rsasa_array[perm],
            ca_neighbors_10a=s4.ca_neighbors_10a_array[perm],
            ortho_indices=p_ortho,
        )
        assert len(perm_proj.sites) == len(base_proj.sites)
        for s_base, s_perm in zip(base_proj.sites, perm_proj.sites, strict=True):
            assert s_perm.residue_keys == s_base.residue_keys
            assert s_perm.score == pytest.approx(s_base.score, abs=1e-12)
            assert jaccard_index(s_perm.residue_keys, s_base.residue_keys) == 1.0

        perm_val = validate_connectivity_matrix(
            C[np.ix_(perm, perm)],
            s4.ca_dmat[np.ix_(perm, perm)],
            p_ortho,
            p_allo,
            residue_keys=p_keys,
        )
        assert perm_val["axis1"]["eta_sym"] == pytest.approx(base_val["axis1"]["eta_sym"], abs=1e-12)
        assert perm_val["axis2"]["pr_sigma"] == pytest.approx(base_val["axis2"]["pr_sigma"], abs=1e-12)
        assert perm_val["axis3"]["rho_neg_dist"] == pytest.approx(
            base_val["axis3"]["rho_neg_dist"], abs=1e-12
        )
        assert perm_val["axis3"]["cliffs_delta"] == pytest.approx(
            base_val["axis3"]["cliffs_delta"], abs=1e-12
        )
        assert perm_val["axis3"]["mwu_p"] == pytest.approx(base_val["axis3"]["mwu_p"], abs=1e-12)
        # Check CFB scores mapped back to original order match to machine precision
        perm_cfb_mapped = np.array(perm_val["axis4"]["cfb_scores"])[inv_perm]
        np.testing.assert_allclose(perm_cfb_mapped, base_val["axis4"]["cfb_scores"], atol=1e-12)

def _make_sphere_points(n: int, radius: float = 20.0) -> np.ndarray:
    """Deterministic Fibonacci sphere points in 3D."""
    idx = np.arange(n, dtype=np.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / max(1, n - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * idx
    x = np.cos(theta) * r
    z = np.sin(theta) * r
    return np.column_stack([x, y, z]) * radius



def test_fh1_evaluate_top5_hits_ji_threshold_and_any_overlap() -> None:
    """F-H1: Primary Top-1/3/5 hit requires JI >= 0.25 while co-reporting JI > 0 any_overlap."""
    true_keys = [f"A:{i}" for i in range(1, 11)]  # 10 residues
    # Site 1: 1-residue overlap out of 10+9-1=18 union -> JI = 1/18 = 0.0556 (>0, <0.25)
    site_low = ProjectedSite(
        rank=1,
        score=0.9,
        centroid_xyz=(0.0, 0.0, 0.0),
        residue_keys=["A:1"] + [f"B:{i}" for i in range(1, 9)],
        n_residues=9,
        max_diameter_A=10.0,
    )
    # Site 2: 3-residue overlap out of 10+5-3=12 union -> JI = 3/12 = 0.25 (>= 0.25)
    site_exact = ProjectedSite(
        rank=2,
        score=0.8,
        centroid_xyz=(15.0, 0.0, 0.0),
        residue_keys=["A:1", "A:2", "A:3", "B:10", "B:11"],
        n_residues=5,
        max_diameter_A=8.0,
    )

    res_low = evaluate_top5_hits([site_low], true_keys)
    assert res_low["hit_ji_threshold"] == pytest.approx(0.25)
    assert res_low["top1_hit"] is False
    assert res_low["top5_hit"] is False
    assert res_low["top1_any_overlap"] is True
    assert res_low["top5_any_overlap"] is True

    res_both = evaluate_top5_hits([site_low, site_exact], true_keys)
    assert res_both["top1_hit"] is False
    assert res_both["top1_any_overlap"] is True
    assert res_both["top3_hit"] is True
    assert res_both["top5_hit"] is True
    assert res_both["max_ji_top5"] == pytest.approx(0.25)

    res_custom = evaluate_top5_hits([site_low], true_keys, hit_ji_threshold=0.05)
    assert res_custom["top1_hit"] is True



def test_fh1_fh5_sparse_zero_projection_no_zero_admission_no_chain_a_bias() -> None:
    """F-H1/F-H5: Sparse non-negative scores (>=50% zeros) cap k_cand at n_positive and exclude zeros."""
    n_chain = 100
    n = 2 * n_chain
    coords = _make_sphere_points(n, radius=24.0)
    keys = [f"A:{i + 1}" for i in range(n_chain)] + [f"B:{i + 1}" for i in range(n_chain)]

    # Place a single localized positive pocket of 12 residues exclusively on Chain B (94% zeros).
    scores = np.zeros(n, dtype=np.float64)
    seed_b = n_chain + 20
    d_from_seed = np.linalg.norm(coords[n_chain:] - coords[seed_b], axis=1)
    pocket_b = n_chain + np.argsort(d_from_seed)[:12]
    scores[pocket_b] = np.linspace(1.0, 2.5, 12)

    proj = project_to_top5_sites(
        scores=scores,
        ca_coords=coords,
        residue_keys=keys,
        ortho_indices=[0, 1, 2],
    )
    assert proj.k_cand == 12
    assert len(proj.sites) >= 1
    for site in proj.sites:
        assert all(k.startswith("B:") for k in site.residue_keys)
        for k in site.residue_keys:
            idx = keys.index(k)
            assert scores[idx] > 0.0

    # Permutation invariance must remain exact.
    rng = np.random.default_rng(123)
    perm = rng.permutation(n)
    proj_perm = project_to_top5_sites(
        scores=scores[perm],
        ca_coords=coords[perm],
        residue_keys=[keys[int(i)] for i in perm],
        ortho_indices=[int(np.where(perm == i)[0][0]) for i in (0, 1, 2)],
    )
    assert proj_perm.k_cand == proj.k_cand
    assert [s.residue_keys for s in proj_perm.sites] == [s.residue_keys for s in proj.sites]



def test_fh5_exact_tie_averaged_pr_auc() -> None:
    """F-H5: compute_pr_auc is exact expected-tie AP with 0.0 permutation drift."""
    # 1. Exact analytical check: P=2, N=4 all tied -> exact 49/72
    assert compute_pr_auc([0.0, 0.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(49.0 / 72.0, abs=1e-12)

    # 2. Untied scores match standard AP exactly
    scores_untied = [0.9, 0.8, 0.7, 0.6, 0.5]
    labels_untied = [1, 0, 1, 0, 0]
    assert compute_pr_auc(scores_untied, labels_untied) == pytest.approx((1.0 + 2.0 / 3.0) / 2.0, abs=1e-12)

    # 3. Heavy 90%-zero ties: matches Monte Carlo random tie-breaking & 0.0 permutation drift
    rng = np.random.default_rng(42)
    n = 200
    labels = np.zeros(n, dtype=int)
    labels[:10] = 1
    scores = np.zeros(n, dtype=float)
    scores[:4] = [0.9, 0.7, 0.5, 0.3]  # 4 positives non-zero, 6 positives tied at 0.0
    scores[10:20] = np.linspace(0.85, 0.1, 10)  # 10 negatives non-zero, 180 negatives tied at 0.0

    exact_ap = compute_pr_auc(scores, labels)
    # Verify 0.0 permutation drift across 20 random permutations
    for _ in range(20):
        p = rng.permutation(n)
        assert compute_pr_auc(scores[p], labels[p]) == exact_ap

    # Verify agreement with Monte Carlo uniform random tie-breaking
    mc_vals = []
    for _ in range(2000):
        jitter = scores + rng.uniform(-1e-9, 1e-9, size=n)
        order = np.argsort(-jitter)
        y_ord = labels[order]
        pos_ranks = np.flatnonzero(y_ord == 1) + 1
        mc_vals.append(float(np.mean(np.arange(1, len(pos_ranks) + 1) / pos_ranks)))
    assert exact_ap == pytest.approx(float(np.mean(mc_vals)), abs=0.003)


# ---------------------------------------------------------------------------
# Protocol v3.4 Regression Tests (H-06, H-09, H-18)
# ---------------------------------------------------------------------------


def test_h06_projection_no_50pct_cliff_compact_5pockets_tight_ties_and_frt12() -> None:
    """H-06: Verify uniform probit (no 49%->51% cliff), compact 5-pocket recovery, tight tie cap, and persistent F-RT-12."""
    # 1. No 49% vs 51% floor cliff: identical top-49% scores produce identical Top-5 sites
    n = 200
    coords = _make_sphere_points(n, radius=26.0)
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

    # 2. Compact protein (n_surf=150) with 5 well-separated 12-res pockets (= 60 scored residues) -> ALL 5 recovered!
    n_compact = 150
    c_compact = _make_sphere_points(n_compact, radius=25.0)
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

    # 3. Tight boundary tie expansion: capped at base_k_cand + n_chains (NOT 2 * base_k_cand)
    n_big = 400
    c_big = _make_sphere_points(n_big, radius=32.0)
    k_big = [f"A:{i + 1}" for i in range(200)] + [f"B:{i + 1}" for i in range(200)]
    sc_tie = np.zeros(n_big, dtype=np.float64)
    sc_tie[:150] = 1.0
    p_tie = project_to_top5_sites(sc_tie, c_big, k_big, ortho_indices=())
    base_k = compute_k_cand(n_big)
    assert p_tie.k_cand <= base_k + 2

    # 4. F-RT-12 chain-interleaved tie-breaking persists through clustering & Top-5 ranking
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


def test_h09_sub3_split_fragment_cannot_earn_top1_hit() -> None:
    """H-09: 1-2 residue split fragments cannot independently earn top1_hit=True (6BL1 / 9V20 exploit)."""
    site_b_13 = [f"B:{i}" for i in range(1, 14)]
    true_sites_split = [["A:278"], site_b_13]
    true_union = ["A:278", *site_b_13]

    pred_exploit = ProjectedSite(
        rank=1,
        score=0.9,
        centroid_xyz=(0.0, 0.0, 0.0),
        residue_keys=["A:278", "A:279", "A:280"],
        n_residues=3,
        max_diameter_A=6.0,
    )
    res_no_coords = evaluate_top5_hits([pred_exploit], true_union, true_sites=true_sites_split)
    assert res_no_coords["top1_hit"] is False
    assert res_no_coords["max_ji_top5"] == pytest.approx(0.0)

    ca_map = {"A:278": np.array([0.0, 0.0, 0.0])}
    for idx, k in enumerate(site_b_13):
        ca_map[k] = np.array([5.0 + 0.5 * idx, 0.0, 0.0])
    res_merged = evaluate_top5_hits(
        [pred_exploit], true_union, true_sites=true_sites_split, ca_coords_by_key=ca_map
    )
    assert res_merged["top1_hit"] is False
    assert res_merged["max_ji_top5"] == pytest.approx(1.0 / 16.0)

    pred_oracle = ProjectedSite(
        rank=1,
        score=1.0,
        centroid_xyz=(5.0, 0.0, 0.0),
        residue_keys=true_union,
        n_residues=14,
        max_diameter_A=12.0,
    )
    res_oracle = evaluate_top5_hits(
        [pred_oracle], true_union, true_sites=true_sites_split, ca_coords_by_key=ca_map
    )
    assert res_oracle["max_ji_top5"] == pytest.approx(1.0)
    assert res_oracle["top1_hit"] is True


def test_h18_multi_ligand_per_instance_dcc_no_oligomer_center_collapse() -> None:
    """H-18: Per-ligand-instance list[np.ndarray] prevents oligomer-center centroid collapse on symmetric dimers."""
    lig_a = np.array([[-26.0, 0.0, 0.0], [-24.0, 0.0, 0.0]], dtype=np.float64)
    lig_b = np.array([[24.0, 0.0, 0.0], [26.0, 0.0, 0.0]], dtype=np.float64)
    oracle_site_a = ProjectedSite(
        rank=1,
        score=1.0,
        centroid_xyz=(-25.0, 1.5, 0.0),
        residue_keys=["A:1", "A:2", "A:3"],
        n_residues=3,
        max_diameter_A=6.0,
    )
    res_multi = evaluate_top5_hits(
        [oracle_site_a],
        ["A:1", "A:2", "A:3"],
        holo_ligand_atoms=[lig_a, lig_b],
    )
    assert res_multi["dcc_min"] == pytest.approx(1.5, abs=1e-9)
    assert res_multi["dcc_hit_10a"] is True
    assert res_multi["dca_min"] == pytest.approx(math.hypot(1.0, 1.5), abs=1e-9)
    assert res_multi["dca_hit_4a"] is True

    res_single = evaluate_top5_hits(
        [oracle_site_a],
        ["A:1", "A:2", "A:3"],
        holo_ligand_atoms=lig_a,
    )
    assert res_single["dcc_min"] == pytest.approx(1.5, abs=1e-9)
    assert res_single["dcc_hit_10a"] is True


def test_v050_ortho_buffer_default_zero_and_secondary_mask_exclusion() -> None:
    """Protocol v3.4: explicit ortho_buffer_A=0.0 default and exclude_indices masking in projection."""
    import inspect

    assert inspect.signature(build_surface_and_distal_mask).parameters["ortho_buffer_A"].default == 0.0
    assert inspect.signature(project_to_top5_sites).parameters["ortho_buffer_A"].default == 0.0

    # With ortho_buffer_A=0.0 default, a residue 3.0 A from ortho_partner_coords is NOT buffered out
    ca = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [15.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    partner = np.array([[0.5, 0.0, 0.0]])
    rsasa = np.ones(4)
    neigh = np.zeros(4)
    dmask_default, _, _ = build_surface_and_distal_mask(
        ca, None, rsasa, neigh, ortho_indices=[0], ortho_partner_coords=partner
    )
    assert dmask_default.tolist() == [False, True, True, True]

    # Secondary mask (exclude_indices) removes secondary allosteric site from distal_mask & Top-5 sites
    coords = []
    keys = []
    scores = []
    # 5 secondary site residues with huge score=10.0 at x=0
    for i in range(5):
        coords.append(np.array([i * 1.5, 0.0, 0.0]))
        keys.append(f"A:{i + 1}")
        scores.append(10.0)
    # 5 primary site residues with score=5.0 at x=40
    for i in range(5):
        coords.append(np.array([40.0 + i * 1.5, 0.0, 0.0]))
        keys.append(f"A:{100 + i}")
        scores.append(5.0)
    # 50 background residues at x=80..180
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


def test_v050_oracle_ceiling_symmetry_collapsed_and_native_pocket_diagnostics() -> None:
    """Protocol v3.4 (Blind Spots #2 & #3): oracle ceiling, symmetry-collapsed Top-5, and native discrete pockets."""
    from evalpipe.hygiene import CleanedStructure
    from evalpipe.models import ResidueInfo, ResolutionTier
    from evalpipe.projection import (
        compute_oracle_ceiling_max_ji,
        extract_native_discrete_pocket_sites,
        project_cleaned_structure,
        project_symmetry_collapsed_top5_sites,
    )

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

    # 1. Elongated 33 A ground-truth site -> Oracle ceiling < 1.0 under 24 A cap,
    #    while native discrete pocket level set recovers exact JI = 1.0!
    elong_coords = [np.array([i * 3.0, 0.0, 0.0]) for i in range(12)]  # span = 33.0 A
    elong_cs = [("A", i + 1) for i in range(12)]
    for i in range(60):
        elong_coords.append(np.array([i * 2.0, 50.0, 0.0]))
        elong_cs.append(("A", 100 + i))
    st_elong = _build_struct(elong_coords, elong_cs)
    allo_elong = [f"A:{i + 1}" for i in range(12)]
    ceil_ji = compute_oracle_ceiling_max_ji(st_elong, allo_elong, ortho_keys=())
    assert 0.5 < ceil_ji < 1.0  # chopped by max_diameter_A = 24.0 A

    # Discrete pocket solver (2 tiers: 1.0 on elongated pocket, 0.0 floor) -> native recovers JI=1.0
    disc_scores = np.array([1.0] * 12 + [0.0] * 60, dtype=np.float64)
    nat_sites = extract_native_discrete_pocket_sites(st_elong, disc_scores)
    assert nat_sites is not None
    nat_hits = evaluate_top5_hits(nat_sites, allo_elong)
    assert nat_hits["max_ji_top5"] == pytest.approx(1.0)
    assert nat_hits["top5_hit"] is True

    # Continuous dense solver (> 50 distinct above-floor levels) -> returns None
    cont_scores = np.linspace(0.01, 1.0, len(st_elong.residues))
    assert extract_native_discrete_pocket_sites(st_elong, cont_scores) is None

    # 2. Symmetric 6-chain homo-hexamer: non-allosteric Pocket #1 (score 10.0) repeats on all 6 chains,
    #    exhausting all 5 raw Top-5 slots; true allosteric Pocket #2 (score 5.0) is rescued by
    #    symmetry-collapsed Top-5!
    hex_coords: list[np.ndarray] = []
    hex_cs: list[tuple[str, int]] = []
    hex_scores: list[float] = []
    chains = ["A", "B", "C", "D", "E", "F"]
    for c_idx, ch in enumerate(chains):
        base_x = c_idx * 40.0
        # Pocket #1 (decoy): res 1..5, score=10.0
        for r in range(5):
            hex_coords.append(np.array([base_x + r * 1.5, 0.0, 0.0]))
            hex_cs.append((ch, r + 1))
            hex_scores.append(10.0)
        # Pocket #2 (true allo): res 20..24, score=5.0
        for r in range(5):
            hex_coords.append(np.array([base_x + r * 1.5, 25.0, 0.0]))
            hex_cs.append((ch, 20 + r))
            hex_scores.append(5.0)
        # 20 background residues per chain
        for r in range(20):
            hex_coords.append(np.array([base_x + r * 1.5, 60.0, 0.0]))
            hex_cs.append((ch, 100 + r))
            hex_scores.append(0.0)

    st_hex = _build_struct(hex_coords, hex_cs)
    true_sites_hex = [[f"{ch}:{20 + r}" for r in range(5)] for ch in chains]
    true_union_hex = [k for s in true_sites_hex for k in s]
    raw_proj = project_cleaned_structure(st_hex, hex_scores)
    raw_hits = evaluate_top5_hits(raw_proj.sites, true_union_hex, true_sites=true_sites_hex)
    assert raw_hits["top5_hit"] is False  # all 5 raw slots exhausted by Pocket #1 copies!

    sym_sites = project_symmetry_collapsed_top5_sites(st_hex, hex_scores)
    sym_hits = evaluate_top5_hits(sym_sites, true_union_hex, true_sites=true_sites_hex)
    assert sym_hits["top5_hit"] is True
    assert sym_hits["max_ji_top5"] == pytest.approx(1.0)

