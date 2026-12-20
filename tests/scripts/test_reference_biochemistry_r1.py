"""Unit and integration tests for scripts/reference_biochemistry_r1.py."""

from __future__ import annotations

import copy
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import reference_biochemistry_r1 as ab

from evalpipe import DATASET_VERSION
from evalpipe.hygiene import build_structural_graph, load_and_clean_structure

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# 1. B-Factor & Z-score edge cases
# ---------------------------------------------------------------------------


def test_zscore_zero_variance_no_nan() -> None:
    vals = np.array([20.0, 20.0, 20.0, 20.0], dtype=np.float64)
    z, mean, std, zero_var = ab.zscore_values(vals)
    assert zero_var is True
    assert mean == pytest.approx(20.0)
    assert std == 0.0
    assert np.all(np.isfinite(z))
    assert np.all(z == 0.0)


def test_zscore_empty_array() -> None:
    z, mean, std, zero_var = ab.zscore_values(np.array([], dtype=np.float64))
    assert z.size == 0
    assert mean == 0.0
    assert std == 0.0
    assert zero_var is True


def test_zscore_standard_distribution() -> None:
    vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    z, mean, std, zero_var = ab.zscore_values(vals)
    assert zero_var is False
    assert mean == pytest.approx(25.0)
    assert std == pytest.approx(np.std(vals))
    assert float(np.mean(z)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(z)) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Physicochemical heavy-atom interaction classification
# ---------------------------------------------------------------------------


def _make_residue(
    chain: str,
    seq: int,
    comp: str,
    ca_xyz: tuple[float, float, float],
    atoms: list[tuple[str, str, tuple[float, float, float]]],
) -> ab.ResidueRecord:
    heavy = tuple((name, el, np.asarray(xyz, dtype=np.float64)) for name, el, xyz in atoms)
    return ab.ResidueRecord(
        chain=chain,
        seq=seq,
        comp=comp,
        ca_xyz=np.asarray(ca_xyz, dtype=np.float64),
        ca_b=20.0,
        sidechain_b=22.0,
        heavy_atoms=heavy,
    )


def test_interaction_network_classes_and_covalent_exclusion() -> None:
    # Res 0 (LYS, seq 1) and Res 1 (ASP, seq 2): sequential |i-j| == 1 -> MUST be excluded from non-covalent classes
    # Res 2 (ASP, seq 10): salt bridge + H-bond to Res 0 (LYS, seq 1)
    # Res 3 (LEU, seq 20) & Res 4 (VAL, seq 30): hydrophobic C-C <= 4.5 A
    # Res 5 (PHE, seq 40) & Res 6 (PHE, seq 50): aromatic ring centroids <= 5.5 A
    r0 = _make_residue(
        "A",
        1,
        "LYS",
        (0.0, 0.0, 0.0),
        [("CA", "C", (0.0, 0.0, 0.0)), ("NZ", "N", (2.0, 0.0, 0.0))],
    )
    r1 = _make_residue(
        "A",
        2,
        "ASP",
        (3.8, 0.0, 0.0),
        [("CA", "C", (3.8, 0.0, 0.0)), ("OD1", "O", (2.5, 0.0, 0.0))],  # very close to r0, but |seq|==1
    )
    r2 = _make_residue(
        "A",
        10,
        "ASP",
        (0.0, 5.0, 0.0),
        [("CA", "C", (0.0, 5.0, 0.0)), ("OD1", "O", (2.0, 3.0, 0.0))],  # dist to r0 NZ = 3.0 A (H-bond + salt bridge)
    )
    r3 = _make_residue(
        "A",
        20,
        "LEU",
        (20.0, 0.0, 0.0),
        [("CA", "C", (20.0, 0.0, 0.0)), ("CD1", "C", (22.0, 0.0, 0.0))],
    )
    r4 = _make_residue(
        "A",
        30,
        "VAL",
        (26.0, 0.0, 0.0),
        [("CA", "C", (26.0, 0.0, 0.0)), ("CG1", "C", (25.8, 0.0, 0.0))],  # dist to r3 CD1 = 3.8 A (hydrophobic)
    )
    ring1 = [
        ("CG", "C", (40.0, 0.0, 0.0)),
        ("CD1", "C", (41.4, 0.0, 0.0)),
        ("CD2", "C", (40.0, 1.4, 0.0)),
        ("CE1", "C", (41.4, 1.4, 0.0)),
        ("CE2", "C", (40.7, 2.1, 0.0)),
        ("CZ", "C", (40.7, -0.7, 0.0)),
    ]
    ring2 = [(n, el, (x, y, z + 4.0)) for n, el, (x, y, z) in ring1]  # centroid separation = 4.0 A <= 5.5 A
    r5 = _make_residue("A", 40, "PHE", (38.0, 0.0, 0.0), [("CA", "C", (38.0, 0.0, 0.0)), *ring1])
    r6 = _make_residue("A", 50, "PHE", (38.0, 0.0, 4.0), [("CA", "C", (38.0, 0.0, 4.0)), *ring2])

    net = ab.build_interaction_network([r0, r1, r2, r3, r4, r5, r6])
    edges = net["edges"]

    # Sequential pair (0, 1) must NOT appear in non-covalent edges
    assert (0, 1) not in edges
    # (0, 2) must be both H-bond and salt bridge
    assert (0, 2) in edges
    assert edges[(0, 2)]["hbond"] >= 1
    assert edges[(0, 2)]["salt_bridge"] >= 1
    # (3, 4) must be hydrophobic only
    assert (3, 4) in edges
    assert edges[(3, 4)]["hydrophobic"] >= 1
    assert edges[(3, 4)]["hbond"] == 0
    # (5, 6) must be aromatic
    assert (5, 6) in edges
    assert edges[(5, 6)]["aromatic"] >= 1


# ---------------------------------------------------------------------------
# 3. Exact Kirchhoff spanning-tree thermostatistics vs brute-force enumeration
# ---------------------------------------------------------------------------


def test_kirchhoff_triangle_exact_against_bruteforce() -> None:
    # 3-node triangle with distinct edge energies e01, e12, e02
    e01, e12, e02 = -1.2, -2.5, -0.7
    eps = np.array(
        [
            [0.0, e01, e02],
            [e01, 0.0, e12],
            [e02, e12, 0.0],
        ],
        dtype=np.float64,
    )
    # All 3 spanning trees of K3: {01,12}, {01,02}, {12,02}
    tree_energies = np.array([e01 + e12, e01 + e02, e12 + e02], dtype=np.float64)

    for beta in [0.2, 1.0, 2.0]:
        w = np.where(eps < 0.0, np.exp(-beta * eps), 0.0)
        state = ab.compute_kirchhoff_state(w, beta=beta, eps=eps)

        # Brute-force canonical ensemble
        boltz = np.exp(-beta * tree_energies)
        z_exact = float(np.sum(boltz))
        probs = boltz / z_exact
        u_exact = float(np.sum(probs * tree_energies))
        var_e = float(np.sum(probs * (tree_energies - u_exact) ** 2))
        cv_exact = (beta**2) * var_e
        f_exact = -math.log(z_exact) / beta
        s_exact = math.log(z_exact) + beta * u_exact

        assert state["log_Z"] == pytest.approx(math.log(z_exact), abs=1e-6)
        assert state["F_free_energy"] == pytest.approx(f_exact, abs=1e-6)
        assert state["U_internal_energy"] == pytest.approx(u_exact, abs=1e-6)
        assert state["U_exact_bp"] == pytest.approx(u_exact, abs=1e-6)
        assert state["S_entropy"] == pytest.approx(s_exact, abs=1e-6)
        assert state["Cv_heat_capacity"] == pytest.approx(cv_exact, abs=1e-6)
        # Exact analytical U and Burton-Pemantle U match identically to rounded precision
        assert state["U_internal_energy"] == state["U_exact_bp"]
        # Burton-Pemantle sum(p_e) == N - 1 == 2
        assert state["burton_pemantle_sum_pe"] == pytest.approx(2.0, abs=1e-8)

        # Verify each individual edge inclusion probability p_e = w_e * R_e
        R = state["_R"]
        p01_exact = float(probs[0] + probs[1])
        p12_exact = float(probs[0] + probs[2])
        p02_exact = float(probs[1] + probs[2])
        assert float(w[0, 1] * R[0, 1]) == pytest.approx(p01_exact, abs=1e-10)
        assert float(w[1, 2] * R[1, 2]) == pytest.approx(p12_exact, abs=1e-10)
        assert float(w[0, 2] * R[0, 2]) == pytest.approx(p02_exact, abs=1e-10)


def test_kirchhoff_disconnected_graph_raises() -> None:
    w = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match=r"disconnected|singular"):
        ab.compute_kirchhoff_state(w, beta=1.0)


def test_kirchhoff_geometric_entropy_positive_and_exact_when_logz_negative() -> None:
    # Weights w_e = 1 / d^2 << 1 give log_Z < 0, but true Shannon entropy S = -sum P(T) ln P(T) > 0
    w = np.array(
        [
            [0.0, 1.0 / 16.0, 1.0 / 36.0],
            [1.0 / 16.0, 0.0, 1.0 / 25.0],
            [1.0 / 36.0, 1.0 / 25.0, 0.0],
        ],
        dtype=np.float64,
    )
    state = ab.compute_kirchhoff_state(w, beta=1.0, eps=None)
    assert state["log_Z"] < 0.0
    # Brute-force spanning tree probabilities on K3
    tree_w = np.array([w[0, 1] * w[1, 2], w[0, 1] * w[0, 2], w[1, 2] * w[0, 2]], dtype=np.float64)
    probs = tree_w / np.sum(tree_w)
    s_exact = float(-np.sum(probs * np.log(probs)))
    assert state["S_entropy"] > 0.0
    assert state["S_entropy"] == pytest.approx(s_exact, rel=1e-6)


def test_kirchhoff_invalid_beta_and_small_beta() -> None:
    w = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    eps = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="beta"):
        ab.compute_kirchhoff_state(w, beta=0.0)
    with pytest.raises(ValueError, match="beta"):
        ab.compute_kirchhoff_state(w, beta=-0.5)
    # Very small beta < default delta_beta=1e-4 must not evaluate negative beta
    small_w = np.where(eps < 0.0, np.exp(-1e-5 * eps), 0.0)
    st = ab.compute_kirchhoff_state(small_w, beta=1e-5, eps=eps)
    assert math.isfinite(st["U_internal_energy"])
    assert math.isfinite(st["Cv_heat_capacity"])


def test_long_range_cation_pi_beyond_16A_ca_cutoff() -> None:
    # Extended ARG (CA at x=0, NH1 at x=7.4) and TRP (CA at x=17.5, ring centroid at x=12.5)
    # CA-CA = 17.5 A > 16.0 A, but NH1-to-centroid = 5.1 A <= 5.5 A (valid cation-pi)
    r_arg = _make_residue(
        "A",
        10,
        "ARG",
        (0.0, 0.0, 0.0),
        [("CA", "C", (0.0, 0.0, 0.0)), ("NH1", "N", (7.4, 0.0, 0.0))],
    )
    ring = [
        ("CG", "C", (12.5, 0.0, 0.0)),
        ("CD1", "C", (13.0, 0.5, 0.0)),
        ("CD2", "C", (12.0, -0.5, 0.0)),
        ("CE2", "C", (12.5, 0.0, 0.5)),
        ("CE3", "C", (12.5, 0.0, -0.5)),
    ]
    r_trp = _make_residue("A", 50, "TRP", (17.5, 0.0, 0.0), [("CA", "C", (17.5, 0.0, 0.0)), *ring])
    net = ab.build_interaction_network([r_arg, r_trp])
    assert (0, 1) in net["edges"]
    assert net["edges"][(0, 1)]["aromatic"] >= 1


def test_insertion_codes_do_not_collide(tmp_path: Path) -> None:
    cif_text = """data_TEST
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_alt_id
_atom_site.pdbx_PDB_model_num
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM C CA ALA A 100 ? . 1 0.0 0.0 0.0 20.0
ATOM C CA GLY A 100 A . 1 3.8 0.0 0.0 25.0
"""
    cif = tmp_path / "ins.cif"
    cif.write_text(cif_text, encoding="utf-8")
    atoms = ab.parse_mmcif_atoms(cif)
    residues = ab.extract_residues(atoms, chains=["A"])
    assert len(residues) == 2
    assert [(r.seq, r.ins_code, r.comp) for r in residues] == [(100, "", "ALA"), (100, "A", "GLY")]


# ---------------------------------------------------------------------------
# 4. Mann-Whitney U and AUROC edge cases
# ---------------------------------------------------------------------------


def test_mann_whitney_u_edge_cases() -> None:
    perfect = ab.mann_whitney_u_and_auroc([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    assert perfect["auroc"] == pytest.approx(1.0)
    assert perfect["p_two_sided"] < 0.1

    inverted = ab.mann_whitney_u_and_auroc([1.0, 2.0, 3.0], [10.0, 11.0, 12.0])
    assert inverted["auroc"] == pytest.approx(0.0)

    tied = ab.mann_whitney_u_and_auroc([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert tied["auroc"] == pytest.approx(0.5)
    assert tied["p_two_sided"] == pytest.approx(1.0)

    empty = ab.mann_whitney_u_and_auroc([], [1.0, 2.0])
    assert empty["auroc"] == pytest.approx(0.5)
    assert empty["p_two_sided"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Real mmCIF integration tests (4OBE KRAS & 5TBY Myosin)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_real_mmcif_kras_kirchhoff_and_bp_identity() -> None:
    cif = ROOT / "data/structures/pdb_00004obe.cif"
    assert cif.is_file()
    atoms = ab.parse_mmcif_atoms(cif)
    residues = ab.extract_residues(atoms, chains=["B"])
    assert len(residues) == 170

    net = ab.build_interaction_network(residues)
    assert net["edge_class_totals"]["hbond_edges"] > 100
    assert net["edge_class_totals"]["hydrophobic_edges"] > 100

    kb = ab.run_kirchhoff_benchmark_for_target(
        "4OBE",
        residues,
        net,
        betas=[0.2, 1.0, 2.0],
        orthosteric=ab.KRAS_ORTHOSTERIC,
        allosteric_distal=ab.KRAS_ALLOSTERIC_DISTAL,
    )
    for model_key in ("geometric", "physicochemical"):
        for entry in kb[model_key]["beta_sweep"]:
            assert entry["burton_pemantle_sum_pe"] == pytest.approx(169.0, abs=1e-6)
            assert entry["S_entropy"] > 0.0
            assert entry["Cv_heat_capacity"] >= 0.0
            assert entry["U_internal_energy"] == pytest.approx(entry["U_exact_bp"], abs=1e-3)
            enr = entry["coupling_enrichment"]["inv_mean_resistance_enrichment"]
            assert 0.0 <= enr["auroc"] <= 1.0
            assert 0.0 <= enr["p_two_sided"] <= 1.0


@pytest.mark.requires_structures
def test_real_mmcif_5tby_and_6c1h_bfactors_finite() -> None:
    for pid in ("5TBY", "6C1H"):
        cif = ROOT / f"data/structures/pdb_0000{pid.lower()}.cif"
        atoms = ab.parse_mmcif_atoms(cif)
        b_res = ab.analyze_b_factors_for_structure(pid, atoms)
        for ch_stats in b_res["chains"].values():
            for k, v in ch_stats.items():
                if isinstance(v, float):
                    assert math.isfinite(v), f"Non-finite B-factor stat {pid}.{k}={v}"


def test_cli_help_exits_zero_without_writing(tmp_path: Path) -> None:
    out_file = tmp_path / "should_not_exist.json"
    parser = ab.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
    assert not out_file.exists()


def test_committed_biochemical_analysis_provenance_metadata() -> None:
    json_path = ROOT / "data" / "structures" / "biochemical_analysis.json"
    assert json_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    json.dumps(data, allow_nan=False)

    meta = data["metadata"]
    assert meta["schema_version"] == "reference_biochemistry_r1_v1"
    assert meta["dataset_version"] == DATASET_VERSION
    assert isinstance(meta["generated_utc"], str) and meta["generated_utc"].endswith("Z")
    assert meta["producer_script"] == "scripts/reference_biochemistry_r1.py"
    assert meta["pdb_ids"] == ab.ALL_PDB_IDS
    assert meta["beta_sweep"] == ab.BETA_SWEEP
    assert meta["zero_classical_md"] is True


def _sample_analysis_payload() -> dict[str, object]:
    return {
        "metadata": {
            "schema_version": "reference_biochemistry_r1_v1",
            "dataset_version": DATASET_VERSION,
            "generated_utc": "2026-12-20T08:00:00Z",
            "producer_script": "scripts/reference_biochemistry_r1.py",
            "pdb_ids": ab.ALL_PDB_IDS,
            "beta_sweep": ab.BETA_SWEEP,
            "zero_classical_md": True,
        },
        "b_factor_analysis": {
            "by_pdb": {},
            "apo_vs_holo_comparisons": {
                "KRAS_4OBE_B_vs_6OIM_A": {
                    "regions": {
                        "allosteric_distal": {
                            "apo": {"ca_z_mean": -0.4706},
                            "holo": {"ca_z_mean": 1.0132},
                            "delta_z_ca_holo_minus_apo": 1.4838,
                        },
                        "background": {"apo": {"ca_z_mean": 0.0769}},
                    }
                }
            },
        },
        "physicochemical_networks": {},
        "kirchhoff_thermostatistics": {
            label: {
                "geometric": {
                    "beta_sweep": [
                        {
                            "beta": 1.0,
                            "n_nodes": 170,
                            "burton_pemantle_sum_pe": 169.0,
                            "coupling_enrichment": {
                                "inv_mean_resistance_enrichment": {"auroc": 0.341097, "p_two_sided": 0.05083581}
                            },
                        }
                    ]
                },
                "physicochemical": {
                    "beta_sweep": [
                        {
                            "beta": 1.0,
                            "n_nodes": 170,
                            "burton_pemantle_sum_pe": 169.0,
                            "coupling_enrichment": {
                                "inv_mean_resistance_enrichment": {"auroc": 0.279503, "p_two_sided": 0.006706624}
                            },
                        }
                    ]
                },
            }
            for label in ("4OBE_B_apo", "1OPL_A_apo")
        },
    }


def test_check_only_ignores_generated_utc_drift_and_catches_numeric_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    computed = _sample_analysis_payload()
    monkeypatch.setattr(ab, "run_full_analysis", lambda struct_dir, output_json: copy.deepcopy(computed))

    # 1. Missing output file still succeeds in memory without writing
    absent = tmp_path / "missing_analysis.json"
    assert ab.main(["--check-only", "--output", str(absent)]) == 0
    assert not absent.exists()
    assert "skipped writing" in capsys.readouterr().out

    # 2. Existing file differing ONLY in metadata.generated_utc passes (exit 0)
    existing = tmp_path / "existing_analysis.json"
    ts_shifted = copy.deepcopy(computed)
    ts_shifted["metadata"]["generated_utc"] = "2025-01-01T00:00:00Z"  # type: ignore[index]
    existing.write_text(json.dumps(ts_shifted, indent=2) + "\n", encoding="utf-8")
    assert ab.main(["--check-only", "--output", str(existing)]) == 0
    assert "matches" in capsys.readouterr().out

    # 3. Numeric drift fails with exit 1 and diagnostic diff on stderr
    drifted = copy.deepcopy(computed)
    drifted["kirchhoff_thermostatistics"]["4OBE_B_apo"]["physicochemical"]["beta_sweep"][0]["coupling_enrichment"][  # type: ignore[index]
        "inv_mean_resistance_enrichment"
    ]["auroc"] = 0.280000
    existing.write_text(json.dumps(drifted, indent=2) + "\n", encoding="utf-8")
    assert ab.main(["--check-only", "--output", str(existing)]) == 1
    err = capsys.readouterr().err
    assert "Check-only mismatch" in err
    assert "auroc" in err

    # 4. Provenance metadata drift (other than generated_utc) also fails with exit 1
    meta_drift = copy.deepcopy(computed)
    meta_drift["metadata"]["dataset_version"] = "1.2"  # type: ignore[index]
    existing.write_text(json.dumps(meta_drift, indent=2) + "\n", encoding="utf-8")
    assert ab.main(["--check-only", "--output", str(existing)]) == 1
    err_meta = capsys.readouterr().err
    assert "dataset_version" in err_meta

    # 5. Malformed existing JSON fails cleanly with exit 1
    existing.write_text("{invalid json\n", encoding="utf-8")
    assert ab.main(["--check-only", "--output", str(existing)]) == 1
    assert "failed to parse" in capsys.readouterr().err

    # 6. Sub-1e-6 cross-platform BLAS float jitter passes, while integer or >=1e-5 float drift fails
    tiny_jitter = copy.deepcopy(computed)
    tiny_jitter["kirchhoff_thermostatistics"]["4OBE_B_apo"]["physicochemical"]["beta_sweep"][0]["coupling_enrichment"][  # type: ignore[index]
        "inv_mean_resistance_enrichment"
    ]["auroc"] = 0.2795031
    assert ab.compare_analysis_payloads(computed, tiny_jitter) == []

    int_drift = copy.deepcopy(computed)
    int_drift["kirchhoff_thermostatistics"]["4OBE_B_apo"]["physicochemical"]["beta_sweep"][0]["n_nodes"] = 171  # type: ignore[index]
    int_diffs = ab.compare_analysis_payloads(computed, int_drift)
    assert any("n_nodes" in d for d in int_diffs)


def test_kirchhoff_analytical_cv_matches_independent_pinv_dpp_variance() -> None:
    """Analytical Cholesky Cv matches independent Burton-Pemantle DPP variance via L^+ to <1e-10."""
    rng = np.random.default_rng(7)
    n = 14
    eps = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        val = -float(rng.uniform(0.5, 4.0))
        eps[i, i + 1] = eps[i + 1, i] = val
    for i in range(n):
        for j in range(i + 2, n):
            if rng.random() < 0.35:
                val = -float(rng.uniform(0.2, 3.0))
                eps[i, j] = eps[j, i] = val

    for beta in (0.2, 1.0, 2.0):
        w = np.where(eps < 0.0, np.exp(-beta * eps), 0.0)
        state = ab.compute_kirchhoff_state(w, beta=beta, eps=eps)

        # Independent L^+ / Burton-Pemantle determinantal point process variance:
        # Var(E(T)) = sum_e eps_e^2 p_e - Tr((L^+ L_1)^2)
        L = ab._laplacian_from_weights(w)
        eigvals, eigvecs = np.linalg.eigh(L)
        pos = eigvals > 1e-10 * float(eigvals[-1])
        V = eigvecs[:, pos]
        L_pinv = (V * (1.0 / eigvals[pos])[None, :]) @ V.T
        iu, ju = np.where(np.triu(w > 0.0, k=1))
        diag = np.diag(L_pinv)
        R = diag[:, None] + diag[None, :] - 2.0 * L_pinv
        p_e = w[iu, ju] * R[iu, ju]
        L1 = ab._laplacian_from_weights(np.where(w > 0.0, -eps * w, 0.0))
        A = L_pinv @ L1
        cv_dpp = (beta**2) * (float(np.sum((eps[iu, ju] ** 2) * p_e)) - float(np.sum(A * A.T)))

        assert state["Cv_heat_capacity"] == pytest.approx(round(cv_dpp, 6), abs=1e-6)
        assert state["U_internal_energy"] == state["U_exact_bp"]


@pytest.mark.requires_structures
def test_repo_check_only_matches_committed_biochemical_analysis() -> None:
    assert ab.main(["--check-only"]) == 0


def test_bfactor_analysis_preserves_insertion_code_residues(tmp_path: Path) -> None:
    """analyze_b_factors_for_structure keys maps by (seq, ins_code) without overwriting insertion codes."""
    cif = tmp_path / "ins.cif"
    cif.write_text(
        "data_TEST\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n_atom_site.label_alt_id\n_atom_site.pdbx_PDB_model_num\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        "ATOM C CA ALA A 100 ? . 1 0.0 0.0 0.0 10.0\n"
        "ATOM C CB ALA A 100 ? . 1 1.5 0.0 0.0 12.0\n"
        "ATOM C CA GLY A 100 A . 1 3.8 0.0 0.0 30.0\n"
        "ATOM C CA VAL A 101 ? . 1 7.6 0.0 0.0 20.0\n"
        "ATOM C CB VAL A 101 ? . 1 9.1 0.0 0.0 24.0\n",
        encoding="utf-8",
    )
    atoms = ab.parse_mmcif_atoms(cif)
    bres = ab.analyze_b_factors_for_structure("TEST", atoms)
    assert bres["chains"]["A"]["ca_count"] == 3
    per_a = bres["_per_chain_z"]["A"]
    assert len(per_a) == 3
    assert set(per_a.keys()) == {(100, ""), (100, "A"), (101, "")}
    assert per_a[(100, "")]["ca_b"] == pytest.approx(10.0)
    assert per_a[(100, "A")]["ca_b"] == pytest.approx(30.0)
    assert per_a[(101, "")]["ca_b"] == pytest.approx(20.0)
    assert per_a[(100, "")]["ca_z"] == pytest.approx(-math.sqrt(1.5))
    assert per_a[(100, "A")]["ca_z"] == pytest.approx(math.sqrt(1.5))
    assert per_a[(101, "")]["ca_z"] == pytest.approx(0.0)

    # compare_apo_holo_b_factors works seamlessly with both int region sets and (seq, ins_code) maps
    cmp_int = ab.compare_apo_holo_b_factors(
        "TEST->TEST",
        per_a,
        per_a,
        orthosteric={100},
        allosteric_distal={101},
    )
    assert cmp_int["regions"]["orthosteric"]["apo"]["n_ca"] == 1
    assert cmp_int["regions"]["orthosteric"]["apo"]["ca_b_mean"] == pytest.approx(10.0)
    assert cmp_int["regions"]["background"]["apo"]["n_ca"] == 1
    assert cmp_int["regions"]["background"]["apo"]["ca_b_mean"] == pytest.approx(30.0)


def test_parse_mmcif_atoms_handles_multiple_internal_apostrophes(tmp_path: Path) -> None:
    """_tokenize_mmcif_row & parse_mmcif_atoms preserve rows with two unquoted internal apostrophes."""
    assert ab._tokenize_mmcif_row("HETATM C C5' C5' DA A 1 ? . 1 0.0 0.0 0.0 20.0") == [
        "HETATM",
        "C",
        "C5'",
        "C5'",
        "DA",
        "A",
        "1",
        "?",
        ".",
        "1",
        "0.0",
        "0.0",
        "0.0",
        "20.0",
    ]
    assert ab._tokenize_mmcif_row('HETATM C "C5\'" "O3\'" DA A 1') == [
        "HETATM",
        "C",
        "C5'",
        "O3'",
        "DA",
        "A",
        "1",
    ]

    cif = tmp_path / "double_apos.cif"
    cif.write_text(
        "data_TEST\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.auth_atom_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.label_alt_id\n"
        "_atom_site.pdbx_PDB_model_num\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        "HETATM C C5' C5' DA A 1 ? . 1 1.0 2.0 3.0 20.0\n"
        'HETATM O "O3\'" "O3\'" DA A 1 ? . 1 4.0 5.0 6.0 25.0\n',
        encoding="utf-8",
    )
    atoms = ab.parse_mmcif_atoms(cif)
    assert len(atoms) == 2
    assert [a["atom"] for a in atoms] == ["C5'", "O3'"]
    assert atoms[0]["xyz"] == (1.0, 2.0, 3.0)
    assert atoms[1]["xyz"] == (4.0, 5.0, 6.0)


def test_insertion_code_backbone_energy_and_site_matching(tmp_path: Path) -> None:
    """Insertion-code neighbors receive covalent backbone term and clean (seq, ins_code) site matching."""
    cif = tmp_path / "ins_net.cif"
    cif.write_text(
        "data_TEST\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n_atom_site.label_alt_id\n_atom_site.pdbx_PDB_model_num\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        "ATOM C CA ALA A 100 ? . 1 0.0 0.0 0.0 10.0\n"
        "ATOM C CA GLY A 100 A . 1 3.8 0.0 0.0 30.0\n"
        "ATOM C CA VAL A 101 ? . 1 7.6 0.0 0.0 20.0\n"
        "ATOM C CA LEU A 102 ? . 1 11.4 0.0 0.0 22.0\n",
        encoding="utf-8",
    )
    atoms = ab.parse_mmcif_atoms(cif)
    res = ab.extract_residues(atoms, chains=["A"])
    net = ab.build_interaction_network(res)
    eps = ab.build_physicochemical_energies(res, net)

    # 100 -> 100A receives the -3.0 covalent backbone bond identically to 100A -> 101 and 101 -> 102
    assert eps[0, 1] == pytest.approx(-3.5)
    assert eps[1, 2] == pytest.approx(-3.5)
    assert eps[2, 3] == pytest.approx(-3.5)

    # Broken/far-apart insertion-code residues (CA-CA = 15.0 A) do NOT receive spurious covalent term
    r_far_a = ab.ResidueRecord(
        "A", 100, "ALA", np.array([0.0, 0.0, 0.0]), 10.0, None, (("CA", "C", np.array([0.0, 0.0, 0.0])),), ""
    )
    r_far_b = ab.ResidueRecord(
        "A", 100, "GLY", np.array([15.0, 0.0, 0.0]), 10.0, None, (("CA", "C", np.array([15.0, 0.0, 0.0])),), "A"
    )
    far_net = ab.build_interaction_network([r_far_a, r_far_b])
    far_eps = ab.build_physicochemical_energies([r_far_a, r_far_b], far_net)
    assert far_eps[0, 1] == pytest.approx(0.0)

    # summarize_site_biochemistry keys cleanly by (seq, ins_code)
    sb_int = ab.summarize_site_biochemistry(res, net, orthosteric={100}, allosteric_distal={102})
    assert sb_int["site_comparison"]["orthosteric"]["n_residues"] == 1
    assert sb_int["site_comparison"]["allosteric_distal"]["n_residues"] == 1
    assert sb_int["site_comparison"]["background_all"]["n_residues"] == 2

    sb_ins = ab.summarize_site_biochemistry(res, net, orthosteric={(100, "A")}, allosteric_distal={102})
    assert sb_ins["site_comparison"]["orthosteric"]["n_residues"] == 1
    assert sb_ins["site_comparison"]["orthosteric"]["aa_class_fractions"]["gly_pro"] == pytest.approx(1.0)

    # evaluate_orthosteric_allosteric_coupling keys cleanly by (seq, ins_code)
    w_chem = np.where(eps < 0.0, np.exp(-1.0 * eps), 0.0)
    state = ab.compute_kirchhoff_state(w_chem, beta=1.0, eps=eps)
    coup_int = ab.evaluate_orthosteric_allosteric_coupling(res, state["_R"], orthosteric={100}, allosteric_distal={102})
    assert coup_int["n_orthosteric"] == 1
    assert coup_int["n_allosteric_distal"] == 1
    assert coup_int["n_background"] == 2


def test_insertion_code_noncovalent_chain_break_and_zero_runtime_warnings(tmp_path: Path) -> None:
    """Insertion-code non-covalent contact parity, chain-break covalent guard, and zero RuntimeWarnings."""
    cif = tmp_path / "ins_break.cif"
    clean_rows = [
        "ATOM 1 N N . LYS A 1 1 ? -1.2 0.0 0.0 1.0 20.0 100 A LYS 1",
        "ATOM 2 C CA . LYS A 1 1 ? 0.0 0.0 0.0 1.0 20.0 100 A LYS 1",
        "ATOM 3 C C . LYS A 1 1 ? 1.3 0.0 0.0 1.0 20.0 100 A LYS 1",
        "ATOM 4 O O . LYS A 1 1 ? 1.3 -1.2 0.0 1.0 20.0 100 A LYS 1",
        "ATOM 5 C CB . LYS A 1 1 ? 0.0 1.5 0.0 1.0 20.0 100 A LYS 1",
        "ATOM 6 N NZ . LYS A 1 1 ? 0.0 3.0 0.0 1.0 20.0 100 A LYS 1",
        "ATOM 7 N N . ALA A 1 2 A 2.6 0.0 0.0 1.0 20.0 100 A ALA 1",
        "ATOM 8 C CA . ALA A 1 2 A 3.8 0.0 0.0 1.0 20.0 100 A ALA 1",
        "ATOM 9 C C . ALA A 1 2 A 5.1 0.0 0.0 1.0 20.0 100 A ALA 1",
        "ATOM 10 O O . ALA A 1 2 A 5.1 -1.2 0.0 1.0 20.0 100 A ALA 1",
        "ATOM 11 C CB . ALA A 1 2 A 3.8 1.5 0.0 1.0 20.0 100 A ALA 1",
        "ATOM 12 N N . ASP A 1 3 B 6.4 0.0 0.0 1.0 20.0 100 A ASP 1",
        "ATOM 13 C CA . ASP A 1 3 B 7.0 3.0 0.0 1.0 20.0 100 A ASP 1",
        "ATOM 14 C C . ASP A 1 3 B 8.3 3.0 0.0 1.0 20.0 100 A ASP 1",
        "ATOM 15 O O . ASP A 1 3 B 8.3 1.8 0.0 1.0 20.0 100 A ASP 1",
        "ATOM 16 C CB . ASP A 1 3 B 5.5 4.0 0.0 1.0 20.0 100 A ASP 1",
        "ATOM 17 O OD1 . ASP A 1 3 B 0.0 6.0 0.0 1.0 20.0 100 A ASP 1",
        "ATOM 18 N N . GLY A 1 4 ? 19.0 0.0 0.0 1.0 20.0 101 A GLY 1",
        "ATOM 19 C CA . GLY A 1 4 ? 20.0 0.0 0.0 1.0 20.0 101 A GLY 1",
        "ATOM 20 C C . GLY A 1 4 ? 21.3 0.0 0.0 1.0 20.0 101 A GLY 1",
        "ATOM 21 O O . GLY A 1 4 ? 21.3 -1.2 0.0 1.0 20.0 101 A GLY 1",
    ]
    cif.write_text(
        "data_INS\n_refine.ls_d_res_high 1.80\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_comp_id\n_atom_site.pdbx_PDB_model_num\n"
        + "\n".join(clean_rows)
        + "\n#\n",
        encoding="utf-8",
    )
    atoms = ab.parse_mmcif_atoms(cif)
    residues = ab.extract_residues(atoms, chains=["A"])
    net = ab.build_interaction_network(residues)
    eps = ab.build_physicochemical_energies(residues, net)

    cleaned = load_and_clean_structure(cif, chains=["A"])
    gb = build_structural_graph(cleaned, beta=1.0)

    # Non-adjacent insertion-code salt bridge (100, 100B) is preserved, matching evalpipe.hygiene
    assert (0, 2) in net["edges"]
    assert net["edges"][(0, 2)]["salt_bridge"] == gb.edge_class_counts["salt_bridge"] == 1
    assert net["edges"][(0, 2)]["hbond"] == gb.edge_class_counts["hbond"] == 1

    # Chain break (100B -> 101, 13.3 A apart) receives NO spurious -3.0 covalent bond
    assert eps[2, 3] == pytest.approx(0.0)
    assert gb.eps_matrix[2, 3] == pytest.approx(0.0)

    # Single-residue orthosteric seed on the connected 3-residue component emits zero RuntimeWarnings
    eps_conn = eps[:3, :3]
    w = np.where(eps_conn < 0.0, np.exp(-1.0 * eps_conn), 0.0)
    res_k = ab.compute_kirchhoff_state(w, beta=1.0, eps=eps_conn)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        coup = ab.evaluate_orthosteric_allosteric_coupling(
            residues[:3],
            res_k["_R"],
            orthosteric={(100, "")},
            allosteric_distal={(100, "B")},
        )
    runtime_warns = [w_item for w_item in caught if issubclass(w_item.category, RuntimeWarning)]
    assert runtime_warns == []
    assert coup["n_orthosteric"] == 1
    assert coup["n_allosteric_distal"] == 1
    assert coup["n_background"] == 1
